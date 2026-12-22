# Muse-Glimmer 1.5 30B on AMD RDNA 3 — Strata HIP, tuned llama.cpp Vulkan & ROCm HIP

> **Attribution & Scope (Read First)**
> Almost all of the inference engine code here is **upstream work** — credits upfront:
> - **Strata `v0.2.38` (`strata-glimmer.exe`, fastest path below at `145.02 tok/s`):** **100% upstream [Strata](https://github.com/Niko1221/Strata)** prebuilt Windows ROCm 10.2.0 HIP binary (**0 lines of our code**). Our contribution: Windows benchmarking and flag discovery (`--prefill-chunk 1024 --kv q4_0 --kv-swa q8_0 --suffix 0`).
> - **`llama.cpp` Vulkan (`+456 / -334` lines across 3 files):** upstream **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) plus **backported upstream PRs** — narrow-N `cm1` int8 tiles + env hooks (PR #34507 / issue #34078) and `cm1` int8 MMQ shader optimizations (PR #32395), rebased onto `f35cbcac1` (build 13501).
> - **`llama.cpp` ROCm HIP patch (`rocm/patches/0001-mmvq-rdna3-q4k-iq4xs-nw8-r2.patch`):** **`+6` lines of our own C++/HIP** in `ggml/src/ggml-cuda/mmvq.cu` (`nwarps=8, rows=2` for `RDNA3_0` `Q4_K`/`IQ4_XS` decode, exact greedy MD5 parity).
> - **Models:** **Unsloth** (`UD-Q4_K_XL` / `DFlash Q4_K_M` / `mmproj Q8_0`) and **AtomicChat** (`IQ4_XS`).

[Current Windows builds, AtomicChat and Unsloth profiles, results and credits](NATIVE.md). Earlier measurements below use different workloads.

## Verified results (latest — RX 7900 XT 20 GB, Windows 11)

### Strata `v0.2.38` (`strata-glimmer.exe`, ROCm 10.2.0 HIP, `UD-Q4_K_XL` + DFlash `k=15`)

Chat-templated `repo_bench.py` prompts (`reasoning_effort=low`, `max_tokens=1024`, `--prefill-chunk 1024`, exact Muse Glimmer Jinja template):

| Config | `code` (1024 tok) | `en` (story) | `tech` (B-tree) | `pp512` (prefill) |
| :--- | ---: | ---: | ---: | ---: |
| `llama-server` ROCm *(previous best, `repo_bench.py`)* | `107.8 eff / 129.3 vis` | — | — | `979.7` |
| Strata `v0.2.38` `--kv q8_0 --suffix 0` | **`113.92 tok/s`** | `45.55 tok/s` | `69.89 tok/s` | **`919.9`** |
| Strata `v0.2.38` `--kv q4_0 --kv-swa q8_0 --suffix 0` | **`145.02 tok/s`** *(+34.5% eff)* | **`50.59 tok/s`** | **`71.66 tok/s`** | **`919.9`** |
| Strata `v0.2.38` `--kv q4_0 --kv-swa q8_0 --suffix auto` | `116.14 tok/s` | `50.90 tok/s` | `65.48 tok/s` | `919.9` |

*(Notes: `q4_0` KV shifts greedy trajectory slightly vs `q8_0`; `--suffix 0` beats `--suffix auto` on both `code` and `tech`. Raw `palindrome` hit `103.37` w/ `q8_0 --suffix auto`, **`115.92`** w/ `--kv q4_0 --kv-swa q8_0 --suffix 0`, **`115.51`** w/ `--kv nvfp4 --suffix 0`; `plain --suffix 0`: `42.24 tok/s`. `AtomicChat IQ4_XS`: `pp512 600.3`, plain `39.53`, DFlash `k=15` **`99.05 tok/s`**. `--prefill-chunk` sweep (`pp512`): `256 → 712.4`, `512 → 907.6`, **`1024 → 919.9 tok/s`**.)*

### `llama.cpp` HIP `MMVQ_PARAMETERS_RDNA3_0` Patch (`+6` lines, `rocm/patches/`)

Upstream `RDNA3_0` fell through to `nwarps=1, rows=1` for `Q4_K` and `IQ4_XS` (`ggml_cuda_prefetch_l2` is a no-op on HIP). Promoting `nwarps=8, rows=2` (`ncols_dst=1`, RX 7900 XT `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 2`):

| Model | `nw1/r1` (stock) | **`nw8/r2` (patched)** | Change | Greedy 128-tok MD5 Parity |
| :--- | ---: | ---: | ---: | :---: |
| `UD-Q4_K_XL` | `38.66 ± 0.03` | **`40.40–40.43 tok/s`** (`pp512 961.3`) | **`+4.6%`** | Exact (`9899e101a4db244984fe132b95def012`) |
| `AtomicChat IQ4_XS` | `40.86 ± 0.01` | **`41.35–41.37 tok/s`** (`pp512 1015–1022`) | **`+1.2%`** | Exact (`89b3f3243690c397ea8144b4ddcfeb`) |

---

## Earlier `llama.cpp` Vulkan & Stock ROCm Results

Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`
(from `unsloth/Muse-Glimmer-1.5-30B-GGUF`).

Testbed: **Radeon RX 7900 XT** 20 GB (RDNA 3, 84 CU, ~800 GB/s GDDR6, 96 MB Infinity Cache) over USB4, with a
**Radeon 8060S** iGPU (RDNA 3.5, 40 CU, unified memory) for comparison; Windows 11, AMD driver 32.0.32031.5009.

### Vulkan (stock b13494 -> tuned build, RX 7900 XT, `-fa on`)

| Metric | Stock | Tuned | Change |
| --- | ---: | ---: | --- |
| Prefill pp512 (tok/s) | 687.3 | **854.7** | **+24.5 %** |
| Prefill pp2048 (tok/s) | 672-693 | **830.5** (ub 512) / **843.4** (ub 1024) | +21.8-23.6 % |
| Plain decode tg128 (tok/s) | 41.0 | 41.0 | unchanged (same-session A/B) |
| Speculative DFlash decode, warm (tok/s) | ~50-55 (n_max 7) | **90.5** (n_max 12) | ~+70-80 % |
| 8060S iGPU prefill pp512 / decode (tok/s) | 298.9 / 14.5 | **360.5 / 14.4** | +21 % prefill |

### ROCm HIP (stock llama.cpp HIP build, RX 7900 XT)

| Metric | ROCm HIP |
| --- | ---: |
| Prefill pp512 / pp2048 (tok/s) | **979.7 / 994.2** |
| Plain decode tg128 (tok/s) | 38.5 |
| Speculative DFlash decode, warm (tok/s) | **92.8** (n_max 11) |
| 8060S iGPU prefill pp512 / decode (tok/s) | 406.5 / 14.1 |

See the [three-prompt eGPU sweep](BENCHMARKS.md#rx-7900-xt-egpu-draft-sweep) for the effect of confidence thresholds, draft-cache precision, and backend choice. It includes greedy token agreement with a plain run for each backend. Both launch scripts register the API model as `muse-glimmer-30b`.

[AtomicChat IQ4_XS](ATOMICCHAT.md) has its own vision and DFlash2 results. The fine-tune uses the separate `muse-glimmer-30b-uncensored` API name.

### Against the hardware ceiling

- **Plain decode** is memory-bandwidth bound: 15.686 GB of weights streamed per token -> **47.9 tok/s** at the measured
  effective 752 GB/s packed-weight rate (51.0 at 800 GB/s nominal; 49.0 at a 769 GB/s measured read). Plain decode at
  41-42 tok/s is **85-88 % of the effective ceiling** (80-82 % of nominal). It did not get faster in this round: the
  remaining ~2.5-3 ms/token is non-matvec dispatch/norm/attention, and every tested config lever was neutral or worse.
- **Prefill** is compute bound: ~55.7 GFLOP/token -> 855 tok/s = **47.6 TFLOPS** = 46 % of the nominal fp16 peak
  (103.2 TFLOPS) and **86 % of ROCm's 55.4 TFLOPS** (994 tok/s). The remaining gap is AMD's Vulkan shader compiler
  versus the ROCm HIP path.
- **Speculative decode (DFlash)** at 90.5 tok/s = **2.15x plain**, amortizing the weight read over ~5 accepted tokens
  per round; it is compute bound on the verify batch, not bandwidth bound.
- 100 % bandwidth was not reached. These are the honest results after the full knob sweep in `BENCHMARKS.md`.

## What was done (recipe summary)

1. **Model shape and baseline.** 52 layers (13 global + 39 sliding-window attention), hidden 6656, FFN 19968, 32 Q /
   2 KV heads, head_dim 128, vocab 202048, all matmuls Q4_K. Stock Vulkan: 687 tok/s prefill, 42 plain decode,
   ~50-55 DFlash (n_max 7).
2. **Ceilings + microbenchmarks.** `test-backend-ops perf` on q4_K MUL_MAT (m=4096, k=14336, n=512) went
   34.40 -> 41.42 TFLOPS (+20.4 %), matching the full-model prefill gain. (n=1 fits the 96 MB Infinity Cache and is
   not a VRAM bandwidth measure.)
3. **Patch 1 — narrow-N cm1 int8 MMQ tiles.** Speculative verify runs N = draft length + 1 columns; the cm1 int8 path
   only had 32/64-column tiles, so batches of 9-16 columns wasted more than half the tile (verify batch 13 fell to
   ~45 tok/s while batch 8 ran ~76). Added 16x16 (N <= 16) and 64x32 (17 <= N <= 32) tiles with the shared-memory
   check, plus the `GGML_VK_MMV_MAX_COLS` and `GGML_VK_MMVQ_ROWS` env hooks.
4. **Patch 2 — cm1 int8 MMQ shader (upstream PR #32395).** Load-only A prefetch, aligned dword A loads, K-quant decode
   at LDS store, inline L2 scheduling, tight 4-byte `x_range` and fixed shared-memory accounting -> **+25 % prefill**.
5. **Runtime fixes.** `GGML_VK_DISABLE_CODEGEN=1` skips runtime shaderc codegen (~5 min first-run JIT on a source
   build and unstable speculative timing; pp/tg unchanged within noise). An MSVC build with a draft model needs
   `-fit off` (otherwise 0xC0000005 in `common_fit_params`).
6. **Speculative draft length re-swept.** `n_max` 7 -> 12: 90.5 vs 75.8 tok/s, and also best on a lower-acceptance
   prompt (60.9 vs 57.0 at n=11). Stock builds must stay at 7 (45.7 tok/s at n=12).
7. **Correctness gates.** `test-backend-ops test -b Vulkan1 -o MUL_MAT -p type_a=q4_K` -> **137/137 OK**; greedy
   The original 128-token check matched stock and tuned builds in both modes and matched plain with DFlash on that prompt. The wider sweep records prompt-dependent differences. Vision and DFlash passed the smoke test together.

## Quick start (Windows, PowerShell 5.1)

Requirements: Visual Studio 2022/2026 Build Tools with the C++ workload (`vswhere` installed), CMake, Ninja, Git,
Python 3.10+. The build script generates `vulkan-1.lib` from the system `vulkan-1.dll` and clones Vulkan-Headers, so
no Vulkan SDK is needed (or pass `-VulkanSdk`).

`@powershell
# 1. build the tuned Vulkan binaries -> bin\
.\vulkan\build.ps1

# 2. benchmark
.\vulkan\bench.ps1 -ModelsDir D:\models\Muse-Glimmer-1.5-30B-GGUF

# backend correctness test (sets GGML_VK_DISABLE_CODEGEN=1 for you)
$env:GGML_VK_DISABLE_CODEGEN = "1"
.\bin\test-backend-ops.exe test -b Vulkan1 -o MUL_MAT -p type_a=q4_K

# 3. serve (131k context, q8_0 KV, optional vision + DFlash draft)
.\vulkan\run.ps1 -ModelsDir D:\models\Muse-Glimmer-1.5-30B-GGUF -Ctx 131072 -KV q8_0 -Vision -Draft -DraftNMax 12
`@

Equivalent manual launch (with `GGML_VK_DISABLE_CODEGEN=1`):

`@
bin\llama-server.exe -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --host 127.0.0.1 --port 8080 -dev Vulkan1 -ngl 99 -fa on
  --jinja -np 1 -c 131072 -ctk q8_0 -ctv q8_0 --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
  -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-type draft-dflash --spec-draft-n-max 12
  --n-gpu-layers-draft 99 -fit off
`@

- 1M context on a 20 GB card: drop `--mmproj` / `-md`, use `-c 1048576 -ctk q4_0 -ctv q4_0 -fit off` (measured ~19.2 GiB).
- Device indices: run `bin\llama-server.exe --list-devices`; on the testbed `Vulkan1` = RX 7900 XT, `Vulkan0` = 8060S.
- `-ub 1024` adds ~1.6 % at pp2048 (text-only deep prefill); keep 512 when vision + draft are on at 131k.
- Warm speculative servers before timing (first measured rep is often 5-15 % faster) and report acceptance counts.
- `scripts\dflash_bench.py` runs the warm speculative sweep for a given `--nmax --dev --exe`.

## ROCm HIP path

Stock `llama.cpp` HIP is faster at prefill and slightly faster at DFlash on this model, at the cost of plain decode.
No source patch is required for the measured numbers. See `rocm/README.md`, `rocm/bench.ps1` and `rocm/run.ps1`.
In short: ROCm 7.x runtime `bin` directory on `PATH` (or `-RocmBin`), a `llama.cpp` Windows ROCm build in
`bin-rocm\`, `-dev ROCm0` (select by name with `--list-devices`), `--spec-draft-n-max 11`, warm up before timing.

## Repository layout

`@
README.md                 results, recipe, quick start
BENCHMARKS.md             full numbers: llama-bench, decode A/B, DFlash sweeps, knob sweep, ceilings
vulkan/
  build.ps1               clone pinned llama.cpp, apply patches, configure + build with MSVC/Ninja, copy bin\
  run.ps1                 launch llama-server with the tuned flags
  bench.ps1               llama-bench prefill/decode
  patches/
    0001-vulkan-env-hooks-and-narrow-N-cm1-tiles.patch
    0002-vulkan-cm1-mmq-shader-pr32395.patch
  shaders/
    mul_mmq_cm1.comp          patched shader (reference copy)
    mul_mmq_cm1_funcs.glsl    patched shader helpers (reference copy)
rocm/
  README.md               ROCm HIP recipe and numbers
  run.ps1                 launch llama-server with ROCm flags
  bench.ps1               llama-bench with ROCm device
scripts/
  dflash_bench.py         warm speculative bench (n_max sweep, acceptance counts)
  compare_servers.py      greedy MD5 gate: stock vs tuned, plain vs DFlash
`@

## Verification

- `GGML_VK_DISABLE_CODEGEN=1 test-backend-ops.exe test -b Vulkan1 -o MUL_MAT -p type_a=q4_K`: **137/137 OK**.
- `scripts/compare_servers.py`: 128-token greedy completion at temperature 0, seed 1: stock and tuned content MD5
  identical for plain and DFlash on that probe. The multi-prompt sweep records cases where DFlash output diverged from plain.
- Vision smoke (131k q8_0 KV + mmproj + DFlash n_max 12): image described correctly; 48-token reply 130.5 tok/s
  (draft 43/48 accepted, mean length 11.75); 96-token run 108 tok/s.

## What was not tested / left open

- Plain decode above ~41 tok/s on Vulkan: ~2.5-3 ms/token non-matvec overhead; no exact-safe lever found in this round.
- `-ub 1024` with vision + DFlash at 131k (VRAM not verified; text-only deep prefill verified).
- A custom ROCm/HIP source build (only the prebuilt ROCm binary was measured); an independent non-llama.cpp token
  reference for this architecture.
- A persistent disk Vulkan pipeline cache or a bundled glslc to enable codegen fusions without runtime JIT.

## Upstream credits

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): engine; base commit `f35cbcac1` (build 13501).
- Upstream llama.cpp work: PR #34507 / issue #34078 (narrow-N cm1 int8 MMQ tiles) and PR #32395 (cm1 int8 MMQ
  performance gap between AMD shader compilers). The patches here are a re-based snapshot with minor additions
  (environment hooks) and are not authored from scratch.
- [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF): GGUF quantizations.

## License

MIT, see [LICENSE](LICENSE). Upstream `llama.cpp` remains under its own MIT license.
