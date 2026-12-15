# Windows

`shifter-780m` builds and starts on Windows 10/11 x64. The host side (file
mapping, engram reads, caches, server, build) is ported and tested. **Speed on
Windows has not been measured**: the kernels have only ever run on Mesa RADV,
and one driver limit described below may block three of them. Run the two
checks in [Verify speed](#verify-speed-against-linux) before relying on it.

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

## Requirements

- AMD Software: Adrenalin Edition, recent enough to offer Vulkan 1.3 and
  `VK_KHR_cooperative_matrix` on the Radeon 780M.
- [Vulkan SDK](https://vulkan.lunarg.com/) (headers, loader, `glslc`), CMake 3.20+, Ninja.
- A C++20 compiler. MinGW-w64 GCC is the tested one (cross-compiled, run under
  Wine). MSVC and clang-cl are untested.
- Python 3 with the packages from the README.

### Memory

Windows gives an integrated GPU its dedicated segment (the UMA frame buffer
size from the BIOS) plus shared memory of up to half of system RAM. A model
has to fit in the sum. `engine --doctor` prints each heap and its budget.

| Model | Resident | Fits, by that rule |
|---|---:|---|
| Inkling-2-Mini | ~17 GiB | 48 GB RAM or more, or 32 GB with an 8 GB UMA frame buffer (8 + 12 shared) |
| Qwen3.6 / Qwen4 | ~22-23 GiB | 64 GB RAM, or 32 GB with a 16 GB UMA frame buffer (16 + 8 shared, little headroom) |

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
uv pip install --python .venv\Scripts\python.exe numpy tokenizers jinja2 pillow huggingface_hub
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

One thing to watch that Linux does not have:

- **GPU timeout (TDR).** Windows resets a GPU that does not respond within
  about 2 seconds. Prefill submits `--layers-per-submit` layers (default 2) of
  a `--chunk` (default 4096) at a time. If long prompts end in a device-lost
  error, lower either one.
