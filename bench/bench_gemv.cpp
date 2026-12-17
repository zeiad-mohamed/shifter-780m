// Decode GEMV microbenchmark (Vulkan, gemv_i8.comp): streaming rate of the
// dense INT8 projection at decode shapes. "warm" repeats one matrix, "cold"
// walks 48 different matrices spread through a large buffer, as a decode step
// walks the layers.
//   build/bench_gemv [SPV]
#include "../src/vk.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

struct GemvI8Push {
  uint64_t w, a8, scaleOut, out_, sel;
  uint32_t K, rows, a8Stride, outStride;
};

int main(int argc, char **argv) try {
  const char *spv = argc > 1 ? argv[1] : "build/spv/gemv_i8.spv";
  vk::Gpu gpu;
  const uint32_t K = 2304, layers = 48;
  const uint64_t stride = 40ull << 20; // bytes between the layers' matrices
  vk::Buffer wb = gpu.alloc(layers * stride, "w");
  gpu.fill_zero(wb);
  std::vector<uint8_t> rec(4608, 0);
  const float scale = 1.0f;
  std::memcpy(rec.data(), &scale, 4);
  vk::Buffer ab = gpu.alloc(rec.size(), "a8"), sb = gpu.alloc(std::size_t(1) << 20, "so"), yb = gpu.alloc(std::size_t(1) << 20, "y");
  gpu.upload(ab, 0, rec.data(), rec.size());
  gpu.fill_zero(sb);
  auto pipe = gpu.pipeline(spv, sizeof(GemvI8Push));
  std::printf("%-22s %10s %10s %10s\n", "shape", "MiB", "warm GB/s", "cold GB/s");
  for (uint32_t rows : {1024u, 2304u, 3072u, 16384u}) {
    double rate[2];
    for (int cold = 0; cold < 2; ++cold) {
      const int reps = 4;
      gpu.begin();
      for (uint32_t l = 0; l < layers; ++l) {
        GemvI8Push p{wb.address + (cold ? l * stride : 0), ab.address, sb.address, yb.address, 0, K, rows, 0, 0};
        gpu.dispatch(pipe, p, (rows + 3) / 4);
        gpu.barrier();
      }
      gpu.write_ts(0);
      for (int r = 0; r < reps; ++r)
        for (uint32_t l = 0; l < layers; ++l) {
          GemvI8Push p{wb.address + (cold ? l * stride : 0), ab.address, sb.address, yb.address, 0, K, rows, 0, 0};
          gpu.dispatch(pipe, p, (rows + 3) / 4);
          gpu.barrier();
        }
      gpu.write_ts(1);
      gpu.submit_wait();
      double ms = gpu.read_ts(2)[1] / 1e6 / (reps * layers);
      rate[cold] = double(rows) * K / (ms * 1e6);
    }
    std::printf("%6u x %-13u %10.1f %10.1f %10.1f\n", rows, K, double(rows) * K / 1048576.0, rate[0], rate[1]);
  }
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
