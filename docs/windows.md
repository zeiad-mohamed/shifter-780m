# Windows

`shifter-780m` builds with MSVC and runs on Windows 11 x64 with AMD's own
Vulkan driver. Inkling-2-Mini and Qwen3.6 load, decode and serve. Decode is
within 5-10% of the published Linux figures; **prefill is not** (0.5-0.65x),
and on Windows speculative decoding does not always reproduce plain greedy
output token for token. See [Measured on Windows](#measured-on-windows) for
the numbers and what is open.

- **Prebuilt package:** [Quick start](#quick-start-with-the-prebuilt-package), no compiler needed
- **Getting started:** [`../README.md`](../README.md)
- **Engine internals:** [`../ARCHITECTURE.md`](../ARCHITECTURE.md) · [`../PERFORMANCE.md`](../PERFORMANCE.md)

---

## What carries over, and what depends on the driver

The engine's speed comes from the compute shaders, and those are compiled to
SPIR-V that is byte-for-byte the same on both systems. What differs is
everything underneath them.

| What makes it fast | On Windows |
|---|---|
| Integer checkpoints (`SQ4/5/6`, `SHI4`, `int8-channel`, EXL3) that keep decode near the DDR5 bandwidth ceiling | Same files, same bytes on the GPU |
| WMMA kernels through `VK_KHR_cooperative_matrix` (INT8 and FP16, `16x16x16`, wave32) | Needs AMD's driver to expose the extension on the 780M with both matrix types. `engine --doctor` reports it |
| Kernel tuning for RDNA3: LDS layouts, register pressure, wave occupancy, prefetch placement | Tuned against RADV's ACO compiler. AMD's Windows driver has a different compiler, so per-kernel speed can go either way. Has to be measured |
| No descriptor sets (64-bit buffer addresses in push constants), few barriers, several layers per submission | Same code |
| Sparse paged KV, four-tier prefix cache, pipeline cache | Same code; cache lives in `%LOCALAPPDATA%\shifter-780m` |
| Lossless speculative decoding (MTP / DSpark) | Same code |
| Parallel engram reads spread over NVMe queues | Overlapped `ReadFile`, so readers are not serialized on the file handle |
| Low-priority async-compute queue, CPU nice +10 | `VK_KHR_global_priority` when the driver offers it; `BELOW_NORMAL` priority class |

### The shared-memory limit

Four shaders declare more than 32 KiB of workgroup shared memory (LDS):

| Shader | Shared memory | Used for |
|---|---:|---|
| `gdn_rec_b` | 59,520 B | Prefill GDN recurrence (Qwen3.6, Qwen4) |
| `qwen4_qsa_fa` | 55,552 B | Qwen4 sparse-attention prefill |
| `attn_fa` | 55,296 B | Prefill FlashAttention (Qwen3.6, Qwen4) |
| `fit_rows` | 49,184 B | Checkpoint converter only |

RADV allows 64 KiB. AMD's open-source Vulkan driver, which shares its code with
the Windows driver, caps `maxComputeSharedMemorySize` at 32,768 B
([`vk_physical_device.cpp`](https://github.com/GPUOpen-Drivers/xgl/blob/master/icd/api/vk_physical_device.cpp)).
Whether the installed Windows driver reports the same value is the first thing
`engine --doctor` tells you.

If it does, the engine refuses to create those pipelines and says which limit
was exceeded, because running past a device limit is undefined behaviour.
Inkling-2-Mini does not use any of the four, and every other kernel fits in
32 KiB at the batch sizes the engine uses. For Qwen3.6 and Qwen4 there are two
ways forward:

- `SHIFTER_ALLOW_OVER_LIMIT=1` creates the pipelines anyway. The hardware has
  64 KiB of LDS per workgroup, so this may work, but it is outside the Vulkan
  spec. On the test machine Qwen3.6 and Qwen4 (EXL3) load and run this way,
  and `attn_fa` matches its reference in the microbenchmark; `gdn_rec_b` and
  `qwen4_qsa_fa` have no such check yet. `scripts\serve-qwen36.ps1` and
  `serve-qwen4*.ps1` set it unless you set it to `0` first.
- Re-tile the three kernels to fit 32 KiB. That changes their occupancy and
  needs tuning on the hardware; it is not done.

---

## Measured on Windows

One machine: Ryzen 7 PRO 8845HS, Radeon 780M, 24 + 16 GB DDR5-5600, 16 GB UMA
frame buffer, AMD driver 26.11.2 (LLPC), MSVC 19.44. The Linux column is the
published figure from [`../PERFORMANCE.md`](../PERFORMANCE.md) and
[`inkling2.md`](inkling2.md), taken on a different machine with the same GPU.
There is no Linux measurement on the test machine itself.

| What | Linux (published) | Windows | Ratio |
|---|---:|---:|---:|
| Inkling-2-Mini decode, short context | 18.9 tok/s | 18.0 tok/s | 0.95 |
| Inkling-2-Mini decode at 4K | 17.6 tok/s | 16.6 tok/s | 0.94 |
| Inkling-2-Mini prefill, 4,000 tokens | 702-715 tok/s | 446 tok/s | 0.63 |
| DSpark `markov.fold` at 4K | 4.81 ms | 4.9-5.0 ms | 0.97 |
| Qwen3.6 decode, short context | 27.4 tok/s | 24.7 tok/s | 0.90 |
| Qwen3.6 decode at 8K | 25.8 tok/s | 23.2 tok/s | 0.90 |
| Qwen3.6 prefill, 8,000 tokens | 1,168 tok/s | 616-625 tok/s | 0.53 |
| Qwen3.6 decode + MTP (`K=3`, 65K), 1K markdown | 49.7 tok/s | 41.3 tok/s | 0.83 |
| Qwen4 EXL3 `4.17bpw` decode at 4K | 24.1 tok/s | 22.3 tok/s | 0.93 |
| Qwen4 EXL3 `4.17bpw` prefill, 8,000 tokens | 995 tok/s | 487-495 tok/s | 0.49 |

Qwen3.6 needs `SHIFTER_ALLOW_OVER_LIMIT=1` (see above). The MTP row uses 1,000
tokens of this repository's markdown, not upstream's prompt file, and tokens
per round depend on the text. The Qwen4 rows also need the override. They were
measured on driver 26.12.1 against the figures in [`qwen4.md`](qwen4.md), and
without the n-gram table, which skips its disk lookups and makes them slightly
optimistic. The Qwen4 SHI4 checkpoint has not been run.

Qwen3.6 prefill by stage (8,000 tokens, `--spec-k 3 --timing`, GPU time):

| Stage | Linux | Windows | Windows / Linux |
|---|---:|---:|---:|
| `gdn.in` | 1.47 s | 2.77 s | 1.88 |
| `moe.gateup` | 1.27 s | 2.23 s | 1.76 |
| `attn.core` | 0.78 s | 1.79 s | 2.30 |
| `moe.down` | 0.90 s | 1.56 s | 1.73 |
| `gdn.out` | 0.50 s | 0.90 s | 1.81 |
| `gdn.rec` | 0.44 s | 0.81 s | 1.83 |
| `attn.in` | 0.40 s | 0.75 s | 1.87 |
| `attn.out` | 0.16 s | 0.30 s | 1.88 |
| `combine_moe` | 0.25 s | 0.29 s | 1.16 |
| `moe.quant1` | 0.22 s | 0.25 s | 1.11 |
| total | 7.02 s | 12.54 s | 1.79 |

What was found:

- **Driver limits.** `maxComputeSharedMemorySize` is 32,768 B and one
  allocation is capped at 2 GiB, as expected from AMD's source. The chunked
  allocation path works: 17-22 GiB models load across two heaps.
- **A compiler crash.** LLPC crashes (access violation in `amdvlk64.dll`) while
  compiling `attn_dec_b`, `inkling_attn_b` and `qwen4_qsa_attn_b`. Starting
  their O accumulators from a run-time zero avoids it; CMake does that on
  Windows with `-DSHIFTER_LLPC=1` (`SHIFTER_LLPC_WORKAROUNDS`). Without the
  define the SPIR-V is byte-identical to the Linux build.
- **Memory placement mattered more than any kernel** for decode and the
  drafter: see [Where the model lands in memory](#where-the-model-lands-in-memory).
- **Prefill: every WMMA stage is slower by about the same factor**, whichever
  kernel it uses, while the memory-bound stages are near parity (table
  above). It is not throttling: `bench_gemm_vk` holds its speed over 15 s of
  continuous load.
- **`gemm_i8` is as fast as on Linux in isolation, not inside the engine.**
  Run continuously at the engine's 4,096-token chunk it reaches 6.7-7.3 TOPS
  (`TM=128 SW=2 T=4096 REPS=20 LOOPS=3`). Inside the engine the same
  projections take 1.6x as long. About a quarter of the kernel's time is the
  outlier correction at the end of each tile: skipping it (timing only) takes
  `gemm_i8` from 4.28 s to 3.24 s on the 8K prompt. A first-use effect is ruled
  out, since issuing each dispatch twice gives the same time twice. The
  allocation path, the FP16 output variant and slow memory are ruled out too.
- **Why `attn_fa` is slow.** Under LLPC the matrix loads from workgroup shared
  memory are the bottleneck, not register spills or load-to-use latency. An
  experimental variant that loads K and V tiles straight from the caches runs
  in 89 ms per 8K layer instead of 165 ms (Linux: 70-75 ms), uses 28,672 B of
  shared memory (inside the limit) and matches the reference. It is not in the
  tree yet.
- **`gemm_sq128` compiles to the same loop** under both compilers (same WMMA
  and shared-memory load counts); LLPC keeps 196 registers live per wave
  where ACO keeps 128. Whether that costs occupancy is not established.

### Correctness on Windows

- **The one-token path matches the reference.** Against `tools/sqref.py`
  (float64, `--mode a8`) the residual after each of the first three Qwen3.6
  layers agrees to about 1e-7 for every token of a 12-token prompt, except
  where one quantized activation rounds the other way in float32 (one of
  2,048 codes, a 6e-5 change in the layer output). Later layers drift as
  those differences and the FP16 attention accumulate.
- **The batched paths agree less well than upstream reports.** Qwen3.6
  `--check-decode` gives KL 9e-3 at 512 tokens of real text (upstream: 7.6e-5
  at 1K), and `--check-verify` gives per-token KL of 4e-3 to 8e-3 with the top
  token differing at some positions. Which kernel is responsible is not known.
- **So MTP is not guaranteed to reproduce greedy decoding on Windows.** On
  1K and 8K prompts the two outputs were identical for 26 and 78 tokens and
  then diverged. On `"The capital of France is"`, MTP continues
  `" Paris, a city renowned for its rich"` as upstream documents; plain decode
  continues `"...for its iconic landmarks"`.
- **Inkling-2-Mini:** `--check-verify` on real text keeps the same top token
  for every batch size 2-8 (KL up to 9e-3); `--check-decode` at 512 tokens
  gives KL between 5e-3 and 3e-2 from run to run with the same top token.

`--check-decode --trace FILE` prints, per layer, how far the batched path's
residual is from the one-token path's, and `--prefill --trace FILE` writes the
batched path's residuals so `tools/trace_compare.py` can be pointed at either.

---

## Quick start with the prebuilt package

The release page of this repository has `shifter-780m-windows-x64.zip`: the
engine, the compiled shaders, the microbenchmarks, `serve.py` and the docs. It
needs AMD's driver and nothing else to run the engine; `serve.py` needs
Python.

```powershell
Expand-Archive shifter-780m-windows-x64.zip .
cd shifter-780m-windows-x64
build\engine.exe --doctor                # driver limits against the kernels' needs

# Python side, for serve.py and model downloads
uv venv .venv
uv pip install --python .venv\Scripts\python.exe numpy "tokenizers<1" jinja2 pillow huggingface_hub
.venv\Scripts\hf.exe download chrisjaustin/Inkling-2-Mini-SHI4-GGUF --local-dir models\inkling2
.\scripts\serve-inkling.ps1              # http://127.0.0.1:8000/v1
```

The engine alone, without Python (`--ids` takes token IDs, or `@file` with a
comma-separated list, since a long prompt does not fit on a Windows command
line):

```powershell
build\engine.exe --model models\inkling2\Inkling-2-Mini-SHI4.gguf --ids 760,6511,314,9338,369 --gen 32
```

The package is built by `scripts\package-windows.ps1` (Release, static MSVC
runtime, so no Visual C++ redistributable is needed).

---

## Requirements

- AMD Software: Adrenalin Edition, recent enough to offer Vulkan 1.3 and
  `VK_KHR_cooperative_matrix` on the Radeon 780M.
- [Vulkan SDK](https://vulkan.lunarg.com/) (headers, loader, `glslc`), CMake 3.20+, Ninja.
- A C++20 compiler. MSVC 19.44 (Visual Studio 2022 Build Tools) builds the
  tree without changes; MinGW-w64 GCC cross-compiles it. clang-cl is untested.
- Python 3 with the packages from the README. `tokenizers` 1.0 removed an API
  `serve.py` uses, so install `"tokenizers<1"`.

### Memory

Windows gives an integrated GPU its dedicated segment (the UMA frame buffer
size from the BIOS) plus shared memory of up to half of system RAM. A model
has to fit in the sum. `engine --doctor` prints each heap and its budget.

| Model | Resident | Fits, by that rule |
|---|---:|---|
| Inkling-2-Mini | ~17 GiB | 48 GB RAM or more, or 32 GB with an 8 GB UMA frame buffer (8 + 12 shared) |
| Qwen3.6 / Qwen4 | ~22-23 GiB | 64 GB RAM, or 32-40 GB with a 16 GB UMA frame buffer (16 + 8-12 shared, little headroom at 32 GB) |

The 40 GB test machine with an 8 GB frame buffer reported heaps of 15.78, 7.89
and 0.25 GiB, and Inkling's 17 GiB loaded across the first two. With a 16 GB
frame buffer it reports 18.69 GiB device-local and 9.22 GiB host-visible, and
Qwen3.6 (22.2 GiB) fits.

#### Where the model lands in memory

GPU buffers are ordinary system memory, and not all of it is equally fast.
With two modules of different size (24 + 16 GB on the test machine) part of
the memory runs single-channel, and the GPU reads it at half the bandwidth
(about 40 instead of 80 GB/s). Windows hands out free memory before it
reclaims file cache. A model read through its mapping stays in the file cache
on the fast memory, and the buffers allocated last (all of the prefill
activations, the drafter) get the slow part: prefill's memory-bound stages and
the whole drafter then run at half speed.

The engine therefore reads weights on Windows with unbuffered I/O, which
keeps the model out of the file cache. `SHIFTER_CACHED_LOAD=1` goes back to
reading through the mapping. To see what a machine does:

- `SHIFTER_PROBE_MEM=build\spv` times a GPU read of every buffer after the
  first step and lists the ones in slow memory.
- `build\bench_mem 20` does the same for 20 GiB of fresh allocations.

Matched modules do not have a slow part to begin with. A larger UMA frame
buffer is not enough by itself: with 16 GB and the old loading path, 2.5 of
17 GiB still landed in slow memory.

The driver also limits one allocation (2 GiB in AMD's source). Larger buffers
are split over several allocations behind one sparse-bound buffer.

---

## Build

```powershell
git clone https://github.com/zeiad-mohamed/shifter-780m.git
cd shifter-780m

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build                      # build\engine.exe + build\spv\*.spv

uv venv .venv
uv pip install --python .venv\Scripts\python.exe numpy "tokenizers<1" jinja2 pillow huggingface_hub
```

`-DSHIFTER_BUILD_CONVERTERS=ON` also builds the SHI4 checkpoint converters.
The HSA / native INT4 path (`make WITH_HSA=1`) is Linux-only.

Download a model as in the README (`.venv\Scripts\hf.exe download ...`), then:

```powershell
build\engine.exe --doctor                # driver limits against the kernels' needs
.\scripts\serve-inkling.ps1              # or serve-qwen4.ps1, serve-qwen4-exl3.ps1, serve-qwen36.ps1
```

`serve-qwen4-exl3.ps1` takes the model folder from `$env:MODEL` (default
`models\qwen4-exl3-4.17bpw`). Qwen4 also needs its n-gram table, a separate
21.76 GB download; without it the answers turn into nonsense after a few
words, so the launcher stops and prints the download command.

On a laptop that also has a discrete GPU the engine picks the AMD integrated
one. `SHIFTER_GPU` overrides that with a device index or part of its name.

---

## Verify speed against Linux

The same machine, the same build tree layout, one recording per system:

```sh
# Linux
python tools/bench_parity.py --out results/parity-linux.json
```

```powershell
# Windows
python tools\bench_parity.py --out results\parity-windows.json
python tools\bench_parity.py --compare results\parity-linux.json results\parity-windows.json
```

This runs the exact-reference kernel microbenchmarks (INT8 and SQ GEMMs, MoE,
prefill FlashAttention, decode attention) and lists every figure that is more
than 5% slower. Add `--model M.gguf --ids-file ids.txt` on both systems, with
the same token IDs, to time end-to-end prefill and decode.

Correctness on a new driver, before any timing:

```powershell
build\engine.exe --model models\Qwen3.6-35B-A3B-SQ4.gguf --ids 760,6511,314,9338,369 --gen 32
build\engine.exe --model models\Qwen3.6-35B-A3B-SQ4.gguf --ids <ids> --prefill --check-decode
```

The first must continue as the Linux build does; the second compares batched
prefill against token-at-a-time decode ([`../PERFORMANCE.md`](../PERFORMANCE.md) lists the expected KL).

To exercise the Windows driver's limits on Linux, on the real GPU:

```sh
SHIFTER_MAX_SHARED_BYTES=32768 SHIFTER_MAX_ALLOC_MIB=2048 build/engine --doctor
```

---

## Windows-specific settings

| Variable | Effect |
|---|---|
| `SHIFTER_GPU` | Vulkan device to use: enumeration index or part of the device name |
| `SHIFTER_ALLOW_OVER_LIMIT=1` | Create pipelines that exceed a device limit instead of refusing |
| `SHIFTER_MAX_SHARED_BYTES`, `SHIFTER_MAX_ALLOC_MIB` | Lower the two limits, to emulate another driver |
| `SHIFTER_CACHED_LOAD=1` | Read weights through the file cache, as on Linux |
| `SHIFTER_PROBE_MEM=<spv dir>` | Report the read bandwidth of the memory behind every buffer |
| `SHIFTER_PROFILE=1` | Print GPU time per kernel at exit (any platform) |
| `SHIFTER_DUMP_ALLOC=1` | Print the memory types and where each allocation went (any platform) |

Things to watch that Linux does not have:

- **`ENGINE_GPU_QUEUE=gfx` does not work.** Long submissions on the graphics
  queue end in a device-lost error; the default compute queue is fine.
- **GPU timeout (TDR).** Windows resets a GPU that does not respond within
  about 2 seconds. Prefill submits `--layers-per-submit` layers (default 2) of
  a `--chunk` (default 4096) at a time. If long prompts end in a device-lost
  error, lower either one.
