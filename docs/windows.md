# Windows

`shifter-780m` builds with MSVC and runs on Windows 11 x64. Inkling-2-Mini
loads, serves and answers correctly through `serve.py`. **It is not yet as fast
as on Linux**, and Qwen3.6 / Qwen4 prefill is blocked by a driver limit. See
[Measured on Windows](#measured-on-windows) for the numbers and what is open.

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
  spec. Check the output with `--check-decode` and the microbenchmarks'
  reference comparisons before trusting it.
- Re-tile the three kernels to fit 32 KiB. That changes their occupancy and
  needs tuning on the hardware; it is not done.

---

## Measured on Windows

One machine: Ryzen 7 PRO 8845HS, Radeon 780M, 24 + 16 GB DDR5-5600, AMD driver
26.11.2 (LLPC), MSVC 19.44. The Linux column is the published figure from
[`../PERFORMANCE.md`](../PERFORMANCE.md) and [`inkling2.md`](inkling2.md),
taken on a different machine, so ratios near 0.9 may be hardware.

| What | Linux (published) | Windows |
|---|---:|---:|
| `gemm_i8` 128x128, `gdn.in` / `attn.in` | 6.57 / 5.62 TOPS | 5.9 / 5.1 TOPS |
| MoE GEMMs, gate-up / down | 4.04 / 2.53 TOPS | 3.4 / 2.0 TOPS |
| `attn_fa`, 8K, one layer | 70.1-75.4 ms | 165 ms (needs `SHIFTER_ALLOW_OVER_LIMIT=1`) |
| Inkling-2-Mini decode, short context / at 4K | 18.9 / 17.6 tok/s | 18.0 / 16.6 tok/s |
| Inkling-2-Mini prefill, 4,000 tokens | 702-715 tok/s | 446 tok/s |
| DSpark `markov.fold` at 4K | 4.81 ms | 4.9-5.0 ms |

The three Inkling rows are with a 16 GB UMA frame buffer and uncached model
loading (see "Where the model lands in memory").

What was found:

- **Driver limits.** `maxComputeSharedMemorySize` is 32,768 B and one
  allocation is capped at 2 GiB, as expected from AMD's source. The chunked
  allocation path works: Inkling's 17 GiB loads across two heaps.
- **A compiler crash.** LLPC crashes (access violation in `amdvlk64.dll`) while
  compiling `attn_dec_b`, `inkling_attn_b` and `qwen4_qsa_attn_b`. Starting
  their O accumulators from a run-time zero avoids it; CMake does that on
  Windows with `-DSHIFTER_LLPC=1` (`SHIFTER_LLPC_WORKAROUNDS`). Without the
  define the SPIR-V is byte-identical to the Linux build.
- **Why `attn_fa` is slow.** Under LLPC the matrix loads from workgroup shared
  memory are the bottleneck, not register spills or load-to-use latency. An
  experimental variant that loads K and V tiles straight from the caches runs
  in 89 ms per layer, uses 28,672 B of shared memory (inside the limit) and
  matches the reference. It is not in the tree yet; `gdn_rec_b` and
  `qwen4_qsa_fa` need the same kind of work, and so do Inkling's prefill
  kernels.
- **Where prefill time goes.** Decode and the drafter are memory-bound and
  land within a few percent of Linux. Prefill is compute-bound and is not:
  the int8 and SHI4 GEMMs and the FP16 attention kernels are slower under
  LLPC. `SHIFTER_PROFILE=1` prints the time per kernel.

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
| Qwen3.6 / Qwen4 | ~22-23 GiB | 64 GB RAM, or 32 GB with a 16 GB UMA frame buffer (16 + 8 shared, little headroom) |

The 40 GB test machine reported heaps of 15.78, 7.89 and 0.25 GiB; Inkling's
17 GiB loaded across the first two.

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

Matched modules do not have a slow part to begin with.

The driver also limits one allocation (2 GiB in AMD's source). Larger buffers
are split over several allocations behind one sparse-bound buffer.

---

## Build

```powershell
git clone https://github.com/busterwood/shifter-780m.git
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
