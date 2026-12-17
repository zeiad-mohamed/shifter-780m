#include "platform.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace plat {

namespace {
[[noreturn]] void fail(const char *what, const std::filesystem::path &path) {
  throw std::runtime_error(std::string(what) + " " + path.string());
}
} // namespace

MappedFile::MappedFile(MappedFile &&o) noexcept
    : base_(std::exchange(o.base_, nullptr)), size_(std::exchange(o.size_, 0)),
      file_(std::exchange(o.file_, -1)), mapping_(std::exchange(o.mapping_, 0)) {}

MappedFile &MappedFile::operator=(MappedFile &&o) noexcept {
  if (this != &o) {
    reset();
    base_ = std::exchange(o.base_, nullptr);
    size_ = std::exchange(o.size_, 0);
    file_ = std::exchange(o.file_, -1);
    mapping_ = std::exchange(o.mapping_, 0);
  }
  return *this;
}

MappedFile::~MappedFile() { reset(); }

#ifdef _WIN32

namespace {
HANDLE as_handle(std::intptr_t v) { return reinterpret_cast<HANDLE>(v); }
std::intptr_t from_handle(HANDLE h) { return reinterpret_cast<std::intptr_t>(h); }
const std::intptr_t invalidFile = from_handle(INVALID_HANDLE_VALUE);

HANDLE open_read(const std::filesystem::path &path, DWORD flags) {
  return CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | flags, nullptr);
}
} // namespace

namespace {
// Live mappings and, for each, a second handle that reads the same file
// unbuffered (see read_uncached in platform.hpp).
struct Mapped {
  const uint8_t *base;
  std::size_t size;
  HANDLE direct;
};
std::mutex mappedMutex;
std::vector<Mapped> mappedFiles;
constexpr std::size_t directAlign = 4096;     // a multiple of every common sector size
constexpr std::size_t directBounce = 8u << 20;
} // namespace

MappedFile::MappedFile(const std::filesystem::path &path) {
  // Opened before the mapping exists: with no other user of the file, an
  // unbuffered open also makes Windows drop what the cache holds of it.
  HANDLE direct = INVALID_HANDLE_VALUE;
  if (const char *e = std::getenv("SHIFTER_CACHED_LOAD"); !(e && e[0] && e[0] != '0'))
    direct = open_read(path, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN);
  HANDLE f = open_read(path, FILE_FLAG_SEQUENTIAL_SCAN);
  if (f == INVALID_HANDLE_VALUE) {
    if (direct != INVALID_HANDLE_VALUE)
      CloseHandle(direct);
    fail("cannot open", path);
  }
  struct CloseDirect { // on any failure below
    HANDLE &h;
    bool armed = true;
    ~CloseDirect() {
      if (armed && h != INVALID_HANDLE_VALUE)
        CloseHandle(h);
    }
  } closeDirect{direct};
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(f, &sz) || sz.QuadPart <= 0) {
    CloseHandle(f);
    fail("cannot size", path);
  }
  HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m) {
    CloseHandle(f);
    fail("cannot map", path);
  }
  void *p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
  if (!p) {
    CloseHandle(m);
    CloseHandle(f);
    fail("cannot map", path);
  }
  base_ = static_cast<const uint8_t *>(p);
  size_ = std::size_t(sz.QuadPart);
  file_ = from_handle(f);
  mapping_ = from_handle(m);
  closeDirect.armed = false;
  std::lock_guard<std::mutex> lock(mappedMutex);
  mappedFiles.push_back({base_, size_, direct});
}

void MappedFile::reset() noexcept {
  if (base_) {
    std::lock_guard<std::mutex> lock(mappedMutex);
    for (std::size_t i = 0; i < mappedFiles.size(); ++i)
      if (mappedFiles[i].base == base_) {
        if (mappedFiles[i].direct != INVALID_HANDLE_VALUE)
          CloseHandle(mappedFiles[i].direct);
        mappedFiles.erase(mappedFiles.begin() + std::ptrdiff_t(i));
        break;
      }
  }
  if (base_)
    UnmapViewOfFile(base_);
  if (mapping_)
    CloseHandle(as_handle(mapping_));
  if (file_ != -1 && file_ != invalidFile)
    CloseHandle(as_handle(file_));
  base_ = nullptr;
  size_ = 0;
  file_ = -1;
  mapping_ = 0;
}

void MappedFile::drop_cache(std::size_t off, std::size_t len) const {
  if (!base_ || off >= size_ || len == 0)
    return;
  len = std::min(len, size_ - off);
  // Unlocking a range that is not locked fails, and as a documented side
  // effect removes its pages from the working set. They stay on the standby
  // list, which Windows reclaims on demand, like a dropped page cache.
  VirtualUnlock(const_cast<uint8_t *>(base_) + off, len);
}

bool read_uncached(void *dst, const void *src, std::size_t n) {
  // Small reads are not worth a disk round trip and do not fill the cache.
  if (n < (1u << 20))
    return false;
  std::lock_guard<std::mutex> lock(mappedMutex);
  const auto *s = static_cast<const uint8_t *>(src);
  const Mapped *m = nullptr;
  for (const Mapped &c : mappedFiles)
    if (s >= c.base && s + n <= c.base + c.size)
      m = &c;
  if (!m || m->direct == INVALID_HANDLE_VALUE)
    return false;
  // Unbuffered reads need an aligned buffer, offset and length: read whole
  // aligned blocks into a bounce buffer and copy out the part asked for.
  static void *bounce = VirtualAlloc(nullptr, directBounce, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (!bounce)
    return false;
  const uint64_t off = uint64_t(s - m->base);
  std::size_t done = 0;
  while (done < n) {
    const uint64_t at = off + done, block = at / directAlign * directAlign;
    const std::size_t skip = std::size_t(at - block);
    const std::size_t want = std::min<std::size_t>(directBounce, (skip + (n - done) + directAlign - 1) / directAlign * directAlign);
    OVERLAPPED ov{};
    ov.Offset = DWORD(block & 0xFFFFFFFFu);
    ov.OffsetHigh = DWORD(block >> 32);
    DWORD got = 0;
    if (!ReadFile(m->direct, bounce, DWORD(want), &got, &ov) || got <= skip) {
      // Whatever went wrong, the mapping still has the bytes.
      std::memcpy(static_cast<char *>(dst) + done, s + done, n - done);
      return true;
    }
    const std::size_t take = std::min<std::size_t>(got - skip, n - done);
    std::memcpy(static_cast<char *>(dst) + done, static_cast<const char *>(bounce) + skip, take);
    done += take;
  }
  return true;
}

namespace {
// One event per thread for overlapped reads; the low bit keeps completions
// off any I/O completion port.
struct ReadEvent {
  HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  ~ReadEvent() {
    if (h)
      CloseHandle(h);
  }
};
} // namespace

RandomReadFile::RandomReadFile(const std::filesystem::path &path) {
  // Overlapped, so the I/O manager does not serialize concurrent readers on
  // the file object as it does for a synchronous handle.
  HANDLE f = open_read(path, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS);
  if (f == INVALID_HANDLE_VALUE)
    fail("cannot open", path);
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(f, &sz)) {
    CloseHandle(f);
    fail("cannot size", path);
  }
  file_ = from_handle(f);
  size_ = uint64_t(sz.QuadPart);
}

RandomReadFile::~RandomReadFile() {
  if (file_ != -1 && file_ != invalidFile)
    CloseHandle(as_handle(file_));
}

void RandomReadFile::read_exact(void *buf, std::size_t n, uint64_t off) const {
  thread_local ReadEvent ev;
  if (!ev.h)
    throw std::runtime_error("cannot create read event");
  std::size_t done = 0;
  while (done < n) {
    OVERLAPPED ov{};
    const uint64_t at = off + done;
    ov.Offset = DWORD(at & 0xFFFFFFFFu);
    ov.OffsetHigh = DWORD(at >> 32);
    ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<std::uintptr_t>(ev.h) | 1u);
    const DWORD want = DWORD(std::min<std::size_t>(n - done, 1u << 30));
    DWORD got = 0;
    BOOL ok = ReadFile(as_handle(file_), static_cast<char *>(buf) + done, want, &got, &ov);
    if (!ok && GetLastError() == ERROR_IO_PENDING)
      ok = GetOverlappedResult(as_handle(file_), &ov, &got, TRUE);
    if (!ok || got == 0)
      throw std::runtime_error("read failed at offset " + std::to_string(off));
    done += got;
  }
}

std::filesystem::path cache_dir() {
  // _wgetenv keeps non-ASCII profile names intact whatever the code page.
  const wchar_t *local = _wgetenv(L"LOCALAPPDATA");
  if (local && local[0])
    return std::filesystem::path(local) / "shifter-780m";
  const wchar_t *profile = _wgetenv(L"USERPROFILE");
  if (profile && profile[0])
    return std::filesystem::path(profile) / "AppData" / "Local" / "shifter-780m";
  return {};
}

#else // POSIX

MappedFile::MappedFile(const std::filesystem::path &path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0)
    fail("cannot open", path);
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    fail("cannot size", path);
  }
  void *m = ::mmap(nullptr, std::size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
  if (m == MAP_FAILED) {
    ::close(fd);
    fail("cannot map", path);
  }
  base_ = static_cast<const uint8_t *>(m);
  size_ = std::size_t(st.st_size);
  file_ = fd;
}

void MappedFile::reset() noexcept {
  if (base_)
    ::munmap(const_cast<uint8_t *>(base_), size_);
  if (file_ >= 0)
    ::close(int(file_));
  base_ = nullptr;
  size_ = 0;
  file_ = -1;
  mapping_ = 0;
}

void MappedFile::drop_cache(std::size_t off, std::size_t len) const {
  if (file_ < 0 || off >= size_ || len == 0)
    return;
  len = std::min(len, size_ - off);
#if defined(POSIX_FADV_DONTNEED)
  ::posix_fadvise(int(file_), off_t(off), off_t(len), POSIX_FADV_DONTNEED);
#endif
}

RandomReadFile::RandomReadFile(const std::filesystem::path &path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0)
    fail("cannot open", path);
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    fail("cannot size", path);
  }
  file_ = fd;
  size_ = uint64_t(st.st_size);
}

RandomReadFile::~RandomReadFile() {
  if (file_ >= 0)
    ::close(int(file_));
}

void RandomReadFile::read_exact(void *buf, std::size_t n, uint64_t off) const {
  std::size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(int(file_), static_cast<char *>(buf) + done, n - done, off_t(off + done));
    if (r < 0 && errno == EINTR)
      continue;
    if (r <= 0)
      throw std::runtime_error("read failed at offset " + std::to_string(off));
    done += std::size_t(r);
  }
}

bool read_uncached(void *, const void *, std::size_t) { return false; }

std::filesystem::path cache_dir() {
  const char *xdg = std::getenv("XDG_CACHE_HOME");
  if (xdg && xdg[0])
    return std::filesystem::path(xdg) / "shifter-780m";
  const char *home = std::getenv("HOME");
  if (home && home[0])
    return std::filesystem::path(home) / ".cache" / "shifter-780m";
  return {};
}

#endif

} // namespace plat
