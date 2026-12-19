# ROCm HIP path (RX 7900 XT / Radeon 8060S)

Measured with the stock `llama.cpp` Windows ROCm prebuilt (b13494, ROCm 7.x runtime) on the same GGUF and driver
32.0.32031.5009. **No source patch is required** for these numbers: upstream's HIP backend already reaches the best
prefill on this model. The Vulkan patches in `../vulkan/patches` are what this repository adds.

## Numbers (RX 7900 XT, `-fa on -ngl 99`)

| Metric | ROCm HIP | (Tuned Vulkan, for comparison) |
| --- | ---: | ---: |
| Prefill pp512 (tok/s) | **979.7** | 854.7 |
| Prefill pp2048 (tok/s) | **994.2** | 830.5 (ub 512) / 843.4 (ub 1024) |
| Plain decode tg128 (tok/s) | 38.51 | **41.0** |
| DFlash warm decode (tok/s) | **92.8** (n_max 11) | 90.5 (n_max 12) |
| 8060S iGPU prefill pp512 / decode (tok/s) | 406.5 / 14.06 | 360.5 / 14.42 |

ROCm wins prefill by ~16 % and DFlash marginally; Vulkan wins plain decode (~6 %). ROCm prefill is **55.4 TFLOPS**
= 54 % of the 103.2 TFLOPS nominal fp16 peak (86 % is the tuned-Vulkan-to-ROCm ratio).

## Requirements and setup

1. Install the ROCm 7.x Windows runtime (the `_rocm_sdk_devel` package or a system ROCm install). The runtime
   `bin` directory must be on `PATH`; `rocm/run.ps1` accepts `-RocmBin <dir>` to prepend it.
2. Download a `llama.cpp` Windows ROCm build (or build it with `-DGGML_HIP=ON` for your GPU arch, e.g. `gfx1100`),
   unzip it into `bin-rocm\` at the repository root, or pass `-Exe <path\to\llama-server.exe>`.
3. Select the GPU by name, not by index: run `llama-server.exe --list-devices`; on the testbed `ROCm0` = RX 7900 XT,
   `ROCm1` = 8060S. Pass `-Device ROCm0` (or the index for your system).

## Launch recipe

`@powershell
# 131k context, q8_0 KV, vision + DFlash draft (n_max 11 for ROCm)
.\rocm\run.ps1 -ModelsDir D:\models\Muse-Glimmer-1.5-30B-GGUF -RocmBin <rocm-runtime-bin> -Device ROCm0 -Ctx 131072 -KV q8_0 -Vision -Draft -DraftNMax 11
`@

Manual flags:

`@
llama-server.exe -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --alias muse-glimmer-30b --host 127.0.0.1 --port 8080 -dev ROCm0 -ngl 99 -fa on
  --jinja -np 1 -c 131072 -ctk q8_0 -ctv q8_0 --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
  -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-type draft-dflash --spec-draft-n-max 11
  --n-gpu-layers-draft 99 --spec-draft-device ROCm0 -fit off
`@

## DFlash n_max on ROCm

Warm sweep on prompt 1: n7 89.6, n9 90.8, n10 90.8, **n11 92.8**, n12 79.6 (first rep 93.0, later draft_n larger),
n13 92.5, n15 88.5 tok/s. Use `-DraftNMax 11` on ROCm.

## Notes

- Warm the server before timing: the first ROCm+DFlash request read 48.9 tok/s (cold), warm is 90-93 tok/s.
- `GGML_CUDA_MMQ_PREC=q4` / `q8` had no effect on this model (FP4-only path).
- `-fit off` is accepted by the measured b13494 build and kept in the scripts for consistency; the MSVC `-fit off`
  crash workaround is only needed for the source build in `../vulkan`.
- A custom ROCm source build was not tested; the numbers above come from the prebuilt ROCm binary.
