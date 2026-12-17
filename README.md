# Qwen4-35B-A3B on one NVIDIA V100

The [runtime profile](profile.json) averaged **308.31 tokens/s decode** and **3,121.63 tokens/s prefill** on four short coding prompts.

**This is a configuration-only release.** The measurements used a modified PolyStrata `strata-poly` engine and a repacked checkpoint. Stock PolyStrata lacks the custom kernels and memory layout needed for this result. This branch includes the settings and this guide. It contains no engine, patches, weights or prompts.

## What ran

| Component | Measured configuration |
| --- | --- |
| Hardware | One 32 GB Tesla V100 (SM 70), 250 W, Linux, CUDA 12.9 |
| Model | Qwen4-35B-A3B, two GGUF shards repacked from Unsloth UD-Q4_K_XL |
| Weights | Q4_0 routed experts, Q8_0 dense projections, FP16 token embeddings, IQ4_NL Engram table |
| KV cache | 1,048,576 Q4_0 cells in VRAM, zero host KV cells |
| Experts | All 10,496 routed experts in VRAM, including the draft layer |
| Prompt processing | 4,096 tokens per batch, 1,664 MiB VRAM reserve |
| Generation | One request at a time, greedy (`temperature=0`, `top_k=1`), native MTP with a four-token verification window |
| Draft vocabulary | 98,304 rows for the first proposal, 65,536 for continuation |

The engine used a compact GPU cache, a packed exact output head, and custom Volta kernels for projections, expert routing and recurrent state updates. The draft layer came from the checkpoint. No external draft model was loaded.

## Using the profile

`profile.json` records the engine arguments and all 176 environment settings. Only the working directory and model path have been made relative. The CUDA library path is `/usr/local/cuda-12.9/lib64`. Adapt that path if your installation differs.

For a compatible build, put the executable and both GGUF shards beside the JSON file. This example starts the engine's local line protocol over standard input and output. It opens no HTTP port.

```sh
python3 -c '
import json, os
from pathlib import Path

profile = json.loads(Path("profile.json").read_text())
os.chdir(profile["cwd"])
env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
env.update(profile["env"])
os.execve("./strata-poly", ["./strata-poly", "--serve", *profile["args"]], env)
'
```

Check startup output for `1048576 cells in VRAM, 0 in pinned RAM`, `10496 of 10496 routed experts in VRAM` and `packed exact greedy head allocated`. A smaller allocation, a pressure warning or CPU offload changes the comparison.

## How speed was measured

Each of eight fresh processes ran four prefixed warm-ups of 144 generated tokens each. The measured prompts had 1,389, 2,873, 3,219 and 4,004 input tokens, zero prefix reuse and 256 generated tokens each. The rates above are the means of the eight four-prompt medians. Decode medians ranged from 307.21 to 309.37 tokens/s. All 1,024 output IDs in each suite matched greedy generation with drafting disabled on the same checkpoint.

Separate context checks matched 64 output IDs after both 65,519 and 1,048,512 input tokens. The headline rates apply only to the short prompts.

## SHA-256 identifiers

The first hash identifies this portable JSON file. The other hashes identify the measured executable and repacked model files for comparison.

```text
2fc3cd80ff30faf0f5e069fa6e6bbfaf9f1f59d5f8a81471e0c83674bec41f92  profile.json
7f39959b0e8c90a618b77db86110797265bb2973d585bbfd30e954a1ad8cf252  strata-poly
88d796f77172ab232eafcdececa8f2de4d75fcae0b77b6c0ad9395be3a1a2cf9  qwen4-w4-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  qwen4-w4-00002-of-00002.gguf
```
