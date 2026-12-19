# Benchmarks

All numbers on the testbed unless noted: Windows 11, AMD proprietary driver 32.0.32031.5009, Radeon RX 7900 XT
(84 CU, 20 GB, 96 MB Infinity Cache), Muse-Glimmer 1.5 30B `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15.686 GB).
Vulkan runs use `GGML_VK_DISABLE_CODEGEN=1` and `-fa on -ngl 99`.

## 1. llama-bench (RX 7900 XT, r=2)

| Build / config | pp512 (tok/s) | pp2048 (tok/s) | tg128 (tok/s) |
| --- | ---: | ---: | ---: |
| Stock b13494 Vulkan | 687.3 | 672-693 | 42.05 (earlier session) |
| Tuned Vulkan, ub 512 | **854.7** | 830.5 | 41.04 |
| Tuned Vulkan, ub 1024 | **856.2** | **843.4** | 41.02 |
| ROCm prebuilt (ub 1024) | 979.7 | 994.2 | 38.51 |
| 8060S iGPU tuned Vulkan (pp512 / decode) | 360.5 | - | 14.42 |
| 8060S iGPU stock Vulkan | 298.9 | - | 14.52 |
| 8060S iGPU stock ROCm | 406.5 | - | 14.06 |

Microbench `test-backend-ops` q4_K MUL_MAT (m=4096, k=14336, n=512): **34.40 -> 41.42 TFLOPS (+20.4 %)**.
n=1 runs in 24.0 us (4.9 TF) on a 59 KB weight slice that fits the 96 MB Infinity Cache; it is not a VRAM
bandwidth measurement.

## 2. Plain decode A/B (same session, alternating, `llama-bench -p 0 -n 128 -r 5`)

| Run | Build | tg128 (tok/s) |
| --- | --- | ---: |
| 1 | tuned | 40.96 ± 0.07 |
| 2 | stock | 40.97 ± 0.07 |
| 3 | tuned | 40.98 ± 0.04 |
| 4 | stock | 41.02 ± 0.03 |

Plain decode is identical between builds. The 42.05 stock figure from an earlier session was GPU-state drift, not a
difference between builds.

## 3. DFlash speculative warm bench

`scripts/dflash_bench.py`: 256 generated tokens, temperature 0, seed 1, `cache_prompt false`, median of reps 1..n
(the first measured rep is often 5-15 % faster); values in tok/s.

Prompt 1: "Write a Python function that checks whether a string is a palindrome, then explain how it works."

| n_max | Tuned Vulkan | Before PR #32395 shader (narrow tiles only) | ROCm prebuilt |
| ---: | ---: | ---: | ---: |
| 4 | 70.2 | - | - |
| 5 | 74.3 | - | - |
| 6 | 74.0 | - | - |
| 7 | 75.8 | 76.0 | 89.6 |
| 8 | 86.5 | - | - |
| 9 | 88.5 | 55.0 | 90.8 |
| 10 | 87.0 | 54.7 | 90.8 |
| 11 | 88.8 | 55.7 | **92.8** |
| 12 | **90.5** | 56.7 | 79.6 |
| 13 | 87.0 | - | 92.5 |
| 14 | 79.3 | - | - |
| 15 | 80.3 | 50.9 | 88.5 |

Prompt 2 ("Explain in detail how TCP congestion control works, including slow start, congestion avoidance, and fast
recovery."): tuned Vulkan n7 50.5, n9 57.5, n11 57.0, **n12 60.9** -> n_max 12 is best on both prompts.

Notes:
- Stock b13494 must not use n_max 12: verify batch 13 lands in the old 32-column GEMM tile (45.7 tok/s). Stock safe
  depth is 7.
- Warm-up matters: a cold first ROCm+DFlash request read 48.9 tok/s while warm ROCm is ~90-93. Report acceptance
  counts with the rate (e.g. draft accepted 195/410 vs 190/451 changes with prompt and rep).
- Draft block size is 16 (n_extract 5), so n_max 12 gives verify batches <= 13, all inside the 16x16 narrow tile.

## 4. Knob sweep (tuned Vulkan, p512 / p2048 / n64, r=1)

| Change | pp512 | pp2048 | tg64 | Verdict |
| --- | ---: | ---: | ---: | --- |
| baseline tuned, codegen on | 686.2 | 671.8 | 41.90 | 5-min JIT startup |
| baseline tuned, codegen off | 684.6 | 671.0 | 41.03 | reference |
| `GGML_VK_DISABLE_FUSION=1` | 674.9 | 660.4 | 40.04 | drop |
| `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` | 687.8 | 672.2 | 40.86 | neutral |
| `GGML_VK_MMVQ_ROWS=4` | 684.7 | 670.6 | 39.94 | drop |
| `GGML_VK_MMVQ_ROWS=2` | 685.9 | 670.7 | 40.64 | drop |
| `-ub 256` | 653.2 | 634.6 | 41.03 | drop |
| `-ub 1024` | 686.1 | 692.4 | 41.05 | +1.6 % pp2048 only |
| `-fa off` | 677.8 | 656.1 | 40.77 | keep `-fa on` |
| `mul_mat_vec_max_cols` 8 -> 16 | - | - | - | n_max 8: 73.4 vs narrow-tile n9 88.5; reverted to 8 |
| ROCm `GGML_CUDA_MMQ_PREC=q4/q8` | ~978-994 | ~992-994 | 38.4 | no effect (FP4 only) |

## 5. Ceilings

| Metric | Value | Basis |
| --- | ---: | --- |
| Decode ceiling at 800 GB/s nominal | 51.0 tok/s | 15.686 GB / 800 GB/s |
| Decode ceiling at 769 GB/s measured read | 49.0 tok/s | HIP 512 MiB read reference |
| Decode ceiling at 752 GB/s effective matvec | **47.9 tok/s** | packed-weight matvec; 20.86 ms/token |
| Plain decode achieved | 41-42 tok/s | **85-88 %** effective, 80-82 % nominal |
| Prefill nominal fp16 peak | 103.2 TFLOPS | 84 CU RDNA 3 |
| Tuned Vulkan prefill | 47.6 TFLOPS | 855 tok/s x 55.7 GFLOP/token = **46 %** nominal |
| ROCm prefill | 55.4 TFLOPS | 994 tok/s = 54 % nominal; tuned Vulkan is **86 %** of ROCm |
| DFlash tuned | 90.5 tok/s | 2.15x plain; compute bound on verify batch |

The remaining plain-decode gap is ~2.5-3 ms/token of non-matvec work (dispatch, norms, attention, sampler); the
remaining prefill gap is AMD Vulkan shader compiler codegen vs ROCm HIP.
