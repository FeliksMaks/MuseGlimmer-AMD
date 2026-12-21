# Muse on Windows · RX 7900 XT 20 GiB

Download [the release](https://github.com/FeliksMaks/MuseGlimmer-AMD/releases/tag/muse-native-1) and extract the Vulkan archive into bin. For HIP extract the [official llama.cpp b13494 ROCm Windows archive](https://github.com/ggml-org/llama.cpp/releases/download/b13494/llama-b13494-bin-win-rocm-10.0-x64.zip) into bin-rocm. Its upstream SHA-256 is e045edf10a3ea5c164d053541a40f9eb3c2a57ea7cf238cb7cf9759178037b11. Keep each server with its own DLLs. Select the card using each server's --list-devices. The examples assume ROCm0 and Vulkan1. Supply your own weights.

The Vulkan archive contains the tuned 5ab4f0a8f build from the two patches in this repository. Local source prefixes in diagnostic strings were replaced with same-length placeholders. The HIP recipe uses stock 22089e2be. The local experimental HIP rebuild regressed on AtomicChat and is excluded. No new HIP kernel speedup is claimed.

Place the Unsloth target, Q8_0 projector and Q4_K_M DFlash checkpoint in models. For AtomicChat pass the separate IQ4_XS file. Run one command at a time from the source checkout.

~~~powershell
./rocm/run.ps1 -Device ROCm0 -Vision -Draft -Ubatch 512
./rocm/run.ps1 -Device ROCm0 -Vision -Draft -Ubatch 512 -AtomicModel ./models/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf
./vulkan/run.ps1 -Device Vulkan1 -Vision -Draft -Ubatch 512
./vulkan/run.ps1 -Device Vulkan1 -Vision -Draft -Ubatch 512 -AtomicModel ./models/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf -DraftNMax 4
~~~

AtomicChat Vulkan defaults to width 1. Width 4 is opt-in. The server binds to loopback with alias muse-glimmer-30b. Leave native caching enabled for interactive use.

## Short screens in tokens/s

Windows, one GPU, flash attention, one slot, 131072 allocated context, Q8_0 KV, vision smoke, greedy 96-token generations. Prefill and long decode use 5396 uncached input tokens. Code and prose decode use 20 and 15 input tokens. These are individual warmed screens. Different continuations affect draft acceptance.

| Target | Backend | Width | Prefill | Long decode | Code | Prose |
|---|---|---:|---:|---:|---:|---:|
| AtomicChat IQ4_XS | ROCm | 4 | 919.5 | 57.8 | 81.4 | 48.0 |
| AtomicChat IQ4_XS | Vulkan release check | 4 | 779.6 | 70.7 | 81.2 | 40.4 |
| Unsloth UD-Q4_K_XL | ROCm | 11 | 893.3 | 73.2 | 111.0 | 46.6 |
| Unsloth UD-Q4_K_XL | Vulkan | 12 | 770.9 | 58.0 | 106.6 | 43.3 |

The packaged Vulkan server passed vision and matched all three earlier AtomicChat Vulkan token sequences. Unsloth Vulkan was measured before diagnostic path cleanup. Experimental -DraftPMin 0.35 on Unsloth ROCm gave 49.8 prose and 111.8 code with matching tokens in a single run. Long output changed. Microbatch 1024 gained under 2% prefill on both models and changed long outputs. Neither experiment changes defaults.

## Attribution and scope

- [llama.cpp](https://github.com/ggml-org/llama.cpp) provides the engine, multimodal support and DFlash implementation. Vulkan rebases [vnassar’s narrow tile work](https://github.com/ggml-org/llama.cpp/pull/34507) and [Alex-JP-93’s shader optimizations](https://github.com/ggml-org/llama.cpp/pull/32395). [illien-dev’s report](https://github.com/ggml-org/llama.cpp/issues/34078) motivated small-batch tuning. Local contributions include environment controls, integration, workload tests and launch profiles.
- [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) and [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) supplied GGUF variants. No model files are redistributed.
- [Hyperflare](https://github.com/aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare) inspired wider draft tests. [7900 XTX experiments](https://github.com/jarojarojaro-jaro/7900-xtx/tree/main/muse-glimmer-1.5-30b) informed direct Q8 attention and mask trials. Neither implementation ships here. [NeuralSplice](https://github.com/joshuaswarren/neuralsplice) informed a separate advisory experiment. No NPU acceleration was used.

Vulkan ZIP SHA-256 

    693440f9e899a86857edebd7f0cfcfe16e87dbdf9be4b0507554ec1b5302eaa7
