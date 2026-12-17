// DSpark fold microbenchmark (Vulkan, dspark_fold_argmax.comp): the drafter's
// 200,058 x 256 INT8 fold GEMV with fused bias, softcap and per-workgroup
// argmax, at engine shape; the argmax is checked against the CPU.
//   build/bench_fold [SPV]
#include "../src/vk.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

struct FoldArgmaxPush {
  uint64_t w, a8, scaleOut, base, foldBias, logitsOut, wgVal, wgSum, wgIdx;
  uint32_t K, vocabRows, needPeak;
  float softcap;
};

int main(int argc, char **argv) try {
  const char *spv = argc > 1 ? argv[1] : "build/spv/dspark_fold_argmax.spv";
  vk::Gpu gpu;
  const uint32_t rows = 200058, K = 256, numWg = (rows + 15) / 16;
  std::mt19937 rng(11);
  std::uniform_int_distribution<int> d(-127, 127);
  std::vector<int8_t> w(std::size_t(rows) * K);
  for (auto &x : w) x = int8_t(d(rng));
  std::vector<uint8_t> rec(512 + K, 0);
  const float scale = 1.0f / 4096.0f;
  std::memcpy(rec.data(), &scale, 4);
  for (uint32_t k = 0; k < K; ++k) rec[512 + k] = uint8_t(int8_t(d(rng)));
  // Outliers of the quantised input (up to 32 columns handled in FP32), as the
  // engine's records have: OUTLIERS=n, default 16.
  const uint32_t nOut = std::getenv("OUTLIERS") ? uint32_t(std::atoi(std::getenv("OUTLIERS"))) : 16;
  std::vector<uint32_t> oc(nOut);
  std::vector<float> ov(nOut);
  for (uint32_t k = 0; k < nOut; ++k) {
    oc[k] = (k * 37u + 5u) % K;
    ov[k] = float(d(rng)) / 8192.0f;
    std::memcpy(&rec[8 + 4 * k], &oc[k], 4);
    std::memcpy(&rec[136 + 4 * k], &ov[k], 4);
  }
  std::memcpy(&rec[4], &nOut, 4);
  std::vector<uint16_t> so(rows, 0x3F80); // bf16 1.0
  std::vector<float> base(rows), bias(rows);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  for (uint32_t r = 0; r < rows; ++r) { base[r] = u(rng); bias[r] = u(rng); }
  // PREALLOC_GIB=n: fill n GiB of GPU memory first, as a loaded model would.
  std::vector<vk::Buffer> ballast;
  for (int i = 0, n = std::getenv("PREALLOC_GIB") ? std::atoi(std::getenv("PREALLOC_GIB")) : 0; i < n; ++i) {
    ballast.push_back(gpu.alloc(std::size_t(1) << 30, "ballast"));
    gpu.fill_zero(ballast.back());
  }
  vk::Buffer wb = gpu.alloc(w.size(), "w"), ab = gpu.alloc(rec.size(), "a8"), sb = gpu.alloc(so.size() * 2, "so"),
             bb = gpu.alloc(base.size() * 4, "base"), fb = gpu.alloc(bias.size() * 4, "bias"),
             lb = gpu.alloc(std::size_t(rows) * 4, "logits"), vb = gpu.alloc(std::size_t(numWg) * 4, "wgVal"),
             smb = gpu.alloc(std::size_t(numWg) * 4, "wgSum"), ib = gpu.alloc(std::size_t(numWg) * 4, "wgIdx");
  gpu.upload(wb, 0, w.data(), w.size());
  gpu.upload(ab, 0, rec.data(), rec.size());
  gpu.upload(sb, 0, so.data(), so.size() * 2);
  gpu.upload(bb, 0, base.data(), base.size() * 4);
  gpu.upload(fb, 0, bias.data(), bias.size() * 4);
  auto pipe = gpu.pipeline(spv, sizeof(FoldArgmaxPush));
  // LOOP_S=n: keep the GPU busy for n seconds and print the step time once a
  // second, to see whether sustained load is throttled.
  if (const char *ls = std::getenv("LOOP_S")) {
    FoldArgmaxPush p{wb.address, ab.address, sb.address, bb.address, fb.address, 0,
                     vb.address, smb.address, ib.address, K, rows, 1u, 30.0f};
    double elapsed = 0, acc = 0;
    int n = 0, sec = 0;
    while (elapsed < std::atof(ls) * 1e3) {
      gpu.begin();
      gpu.write_ts(0);
      for (int r = 0; r < 50; ++r) { gpu.dispatch(pipe, p, numWg); gpu.barrier(); }
      gpu.write_ts(1);
      gpu.submit_wait();
      double ms = gpu.read_ts(2)[1] / 1e6;
      elapsed += ms; acc += ms; n += 50;
      if (int(elapsed / 1000) > sec) { sec = int(elapsed / 1000); std::printf("t=%2d s  %7.3f ms/step\n", sec, acc / n); acc = 0; n = 0; }
    }
    return 0;
  }
  for (int mode = 0; mode < 2; ++mode) {
    // mode 0: draft step (peak only); mode 1: logits written as in --check-mtp.
    FoldArgmaxPush p{wb.address, ab.address, sb.address, bb.address, fb.address, mode ? lb.address : 0,
                     vb.address, smb.address, ib.address, K, rows, 1u, 30.0f};
    const int reps = 21;
    gpu.begin();
    for (int r = 0; r < 3; ++r) { gpu.dispatch(pipe, p, numWg); gpu.barrier(); }
    gpu.write_ts(0);
    for (int r = 0; r < reps; ++r) { gpu.dispatch(pipe, p, numWg); gpu.barrier(); }
    gpu.write_ts(1);
    gpu.submit_wait();
    double ms = gpu.read_ts(2)[1] / 1e6 / reps;
    std::vector<float> val(numWg);
    std::vector<uint32_t> idx(numWg);
    gpu.download(vb, 0, val.data(), val.size() * 4);
    gpu.download(ib, 0, idx.data(), idx.size() * 4);
    long bad = 0;
    for (uint32_t g = 0; g < numWg; g += 7) {
      float best = -1e30f;
      uint32_t bi = 0;
      for (uint32_t r = g * 16; r < std::min(rows, g * 16 + 16); ++r) {
        long acc = 0;
        for (uint32_t k = 0; k < K; ++k) acc += long(w[std::size_t(r) * K + k]) * int8_t(rec[512 + k]);
        float sparse = 0;
        for (uint32_t k = 0; k < nOut; ++k) sparse += float(w[std::size_t(r) * K + oc[k]]) * ov[k];
        float v = base[r] + (float(acc) * scale + sparse) + bias[r];
        v = 30.0f * std::tanh(v / 30.0f);
        if (v > best) { best = v; bi = r; }
      }
      if (idx[g] != bi || std::fabs(val[g] - best) > 1e-3f * (1 + std::fabs(best))) ++bad;
    }
    std::printf("fold %-6s %ux%u  %u outliers  %7.3f ms/step  %5.1f GB/s  %s\n", mode ? "logits" : "peak", rows, K, nOut, ms,
                double(rows) * K / (ms * 1e6), bad ? "MISMATCH" : "ok");
  }
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
