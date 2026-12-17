// Cost of a tiny dispatch + compute barrier (outlier_union with T = 0), with
// and without timestamps between them.
#include "../src/vk.hpp"
#include <cstdio>
int main() {
  vk::Gpu gpu;
  std::fprintf(stderr, "init\n");
  vk::Buffer b = gpu.alloc(1 << 20, "b");
  std::fprintf(stderr, "alloc\n");
  struct { uint64_t a8, ucols; uint32_t T, K; } un{b.address, b.address + 65536, 0, 2048};
  auto pipe = gpu.pipeline("build/spv/outlier_union.spv", 24);
  for (int mode = 0; mode < 3; ++mode) {
    const int n = 500;
    gpu.begin();
    gpu.write_ts(0);
    for (int i = 0; i < n; ++i) {
      gpu.dispatch(pipe, un, 1);
      if (mode >= 1) gpu.barrier();
      // One query per write: a query written twice without a reset never
      // becomes available on AMD's Windows driver and the read below hangs.
      if (mode == 2) gpu.write_ts(uint32_t(1 + i));
    }
    const uint32_t last = mode == 2 ? uint32_t(n + 1) : 1u;
    gpu.write_ts(last);
    std::fprintf(stderr, "recorded\n");
    gpu.submit_wait();
    std::fprintf(stderr, "done\n");
    auto ts = gpu.read_ts(last + 1);
    std::fprintf(stderr, "%s: %.1f us per dispatch\n", mode == 0 ? "dispatch only" : mode == 1 ? "dispatch+barrier" : "dispatch+barrier+timestamp",
                ts[last] / 1e3 / n);
  }
}
