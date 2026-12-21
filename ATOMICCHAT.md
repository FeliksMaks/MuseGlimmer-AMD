# AtomicChat Muse-Glimmer IQ4_XS on the RX 7900 XT

[Current Windows builds, AtomicChat and Unsloth profiles, results and credits](NATIVE.md). Earlier measurements below use different workloads.

Weights: [AtomicChat Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/tree/bf8fdd74c85fb5203b6e015733f1a7621be8ac7d).

| File | Bytes | SHA-256 |
|---|---:|---|
| `Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf` | 15,218,454,048 | `858bb9a45458b1e81eb45352596f79bca67a1d6d27cd64717c951260ee70365d` |
| `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf` | 3,849,174,048 | `c59b3318db3e93dda9c60a651b4fcbff81451540946b5ee46ea1dfe1a8d146c7` |

The tested 20 GiB eGPU recipe uses the smaller Muse Q8_0 projector and the original Muse Q4_K_M DFlash2 checkpoint. Both worked with the AtomicChat weights through `/v1/chat/completions` at 131,072 tokens allocated. The publisher's F16 projector was downloaded and checksum-verified. The speed results below use Q8_0 vision weights.

| Engine and draft setting | Code | Prose | Facts |
|---|---:|---:|---:|
| ROCm plain | 14.65 | 14.67 | 14.74 |
| ROCm DFlash width 1 | 31.41 | 29.50 | 29.95 |
| ROCm DFlash width 11 | 24.03 | 13.89 | 18.80 |
| Tuned Vulkan plain | 39.51 | 39.72 | 39.84 |
| Tuned Vulkan DFlash width 1 | 47.46 | 41.52 | 46.52 |
| Tuned Vulkan DFlash width 12, Q8_0 draft KV | 31.15 | 44.34 | 56.53 |

Rates are tokens/s. The Vulkan plain and width-1 pair each generated 96 greedy tokens, and the other configurations generated 128. Temperature was 0 and target KV was Q8_0. The width-11 ROCm row is the median of two runs. Other rows are one short screening run. Vision used a colored-shapes fixture and a short answer prefix. Actual text prompts were short. A filled 131K context was outside this test.

The original Muse DFlash2 checkpoint works, but its best width changes on this fine-tune. Width 1 improved all three medians on both backends and matched the plain code token stream. Prose and facts diverged from plain. Vulkan width 1 is the balanced 20 GiB recipe. Width 12 led the factual screen and was slower on the code screen, with different output lengths between the two runs. Use plain decode where exact agreement with a plain greedy reference is required.

## Run a short check

Use the actual device name listed by `llama-server --list-devices`. The example uses the tuned Vulkan build and an explicitly selected eGPU. Substitute the corresponding ROCm device and executable to compare. Remove the draft flags for a plain run.

```powershell
$env:GGML_VK_DISABLE_CODEGEN = '1'
llama-server.exe -m 'Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf' --alias muse-glimmer-30b-uncensored `
  --host 127.0.0.1 --port 8080 -dev Vulkan1 -ngl 99 -fa on --jinja -np 1 `
  -c 131072 -ctk q8_0 -ctv q8_0 -ub 512 -fit off `
  --mmproj 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf' --mmproj-device Vulkan1 `
  -md 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf' --spec-type draft-dflash --spec-draft-n-max 1 `
  --n-gpu-layers-draft 99 --spec-draft-device Vulkan1
```

`scripts/dflash_bench.py` accepts `--model-file`, `--draft-file`, `--alias`, and `--reference` for a matched prompt and a local plain token receipt. Use `--` before additional server flags such as the projector and target KV types.
