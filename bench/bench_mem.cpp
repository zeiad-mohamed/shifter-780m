// Memory probe (Vulkan, mem_probe.comp): GPU read bandwidth of every 256 MiB
// of N GiB of GPU memory. On an APU all of it is system DRAM, so a region
// that reads at about half the rate of the rest sits on memory that runs
// single-channel (mismatched modules) and anything placed there is slow.
//   build/bench_mem [GiB, default 16]
#include "../src/vk.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

struct Push {
  uint64_t buf, outp;
  uint32_t stride, pad;
};

int main(int argc, char **argv) try {
  const int gib = argc > 1 ? std::atoi(argv[1]) : 16;
  vk::Gpu gpu;
  auto pipe = gpu.pipeline("build/spv/mem_probe.spv", sizeof(Push));
  const uint64_t piece = 256ull << 20, wgBytes = 256 * 64;
  vk::Buffer out = gpu.alloc(piece / wgBytes * 4, "out");
  std::vector<vk::Buffer> bufs;
  std::vector<double> rates;
  for (int i = 0; i < gib; ++i) {
    bufs.push_back(gpu.alloc(std::size_t(1) << 30, "probe"));
    if (std::getenv("HOLD_S")) std::fflush(stdout);
    gpu.fill_zero(bufs.back());
  }
  for (int i = 0; i < gib; ++i) {
    std::printf("GiB %2d:", i);
    for (int q = 0; q < 4; ++q) {
      Push p{bufs[i].address + q * piece, out.address, 64, 0};
      const int reps = 8;
      gpu.begin();
      gpu.dispatch(pipe, p, uint32_t(piece / wgBytes));
      gpu.barrier();
      gpu.write_ts(0);
      for (int r = 0; r < reps; ++r) { gpu.dispatch(pipe, p, uint32_t(piece / wgBytes)); gpu.barrier(); }
      gpu.write_ts(1);
      gpu.submit_wait();
      double ms = gpu.read_ts(2)[1] / 1e6 / reps;
      rates.push_back(double(piece) / (ms * 1e6));
      std::printf(" %5.1f", rates.back());
    }
    std::printf("  GB/s\n");
  }
  if (const char *h = std::getenv("HOLD_S")) { // keep the memory while an outside tool looks at it
    std::fflush(stdout);
    std::this_thread::sleep_for(std::chrono::seconds(std::atoi(h)));
  }
  std::sort(rates.begin(), rates.end());
  const double best = rates.back();
  long slow = std::count_if(rates.begin(), rates.end(), [&](double r) { return r < 0.75 * best; });
  std::printf("fastest %.1f GB/s, median %.1f GB/s, slowest %.1f GB/s; %ld of %zu pieces (%.1f GiB) below 75%% of the fastest\n",
              best, rates[rates.size() / 2], rates.front(), slow, rates.size(), slow * 0.25);
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
