// OS layer: the few things the engine needs from the host that are not in the
// C++ standard library. POSIX (Linux) and Win32 implementations live in
// platform.cpp; nothing here is on the per-token GPU path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace plat {

// Read-only mapping of a whole file (mmap / MapViewOfFile). Throws
// std::runtime_error when the file cannot be opened or mapped.
class MappedFile {
public:
  MappedFile() = default;
  explicit MappedFile(const std::filesystem::path &path);
  ~MappedFile();
  MappedFile(MappedFile &&o) noexcept;
  MappedFile &operator=(MappedFile &&o) noexcept;
  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;

  const uint8_t *data() const { return base_; }
  std::size_t size() const { return size_; }
  explicit operator bool() const { return base_ != nullptr; }

  // Best-effort hint that [off, off + len) is not needed again soon, so the
  // OS can give the pages back (page cache on Linux, working set on Windows).
  void drop_cache(std::size_t off, std::size_t len) const;

private:
  void reset() noexcept;
  const uint8_t *base_ = nullptr;
  std::size_t size_ = 0;
  std::intptr_t file_ = -1;    // fd, or HANDLE
  std::intptr_t mapping_ = 0;  // Win32 file-mapping HANDLE
};

// Positional reads that many threads may issue at once on one file (pread /
// overlapped ReadFile), so parallel readers spread across NVMe queues.
class RandomReadFile {
public:
  RandomReadFile() = default;
  explicit RandomReadFile(const std::filesystem::path &path);
  ~RandomReadFile();
  RandomReadFile(const RandomReadFile &) = delete;
  RandomReadFile &operator=(const RandomReadFile &) = delete;

  uint64_t size() const { return size_; }
  // Reads exactly n bytes at off or throws std::runtime_error.
  void read_exact(void *buf, std::size_t n, uint64_t off) const;

private:
  std::intptr_t file_ = -1;
  uint64_t size_ = 0;
};

// Copies n bytes at src, which lie inside a live MappedFile, straight from
// the file without going through the OS file cache. Returns false when src is
// not inside a mapping or the platform has no use for it, and the caller
// copies from memory instead.
//
// Windows only. A model read through its mapping stays in the file cache,
// and Windows hands out free memory before it reclaims cache: with the cache
// holding as many GiB as the model, the GPU buffers allocated last are left
// with whatever physical memory remains. On a machine whose memory modules
// differ in size, that is the part running single-channel, at half the
// bandwidth. Linux gives page cache back as soon as anything asks for memory.
bool read_uncached(void *dst, const void *src, std::size_t n);

// Per-user cache directory for this program, or empty when the environment
// names none: $XDG_CACHE_HOME/shifter-780m or ~/.cache/shifter-780m on POSIX,
// %LOCALAPPDATA%\shifter-780m on Windows.
std::filesystem::path cache_dir();

} // namespace plat
