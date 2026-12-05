# Shared TFQ expert projection on B70 XMX

When four decode rows use the same packed expert, the candidate can reuse the panel across rows on XMX. The one-B70 experiment used four simultaneous requests with the same 512-token prompt, a warmed prefix, and 96 greedy output tokens per request. The aggregate decode rate rose 7.3%. Solo decode stayed at about 31.2 tok/s.

| Arm | Cold TTFT (s) | Warm solo (tok/s) | Four requests (tok/s) | Common overlap (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Baseline A1 | 2.63 | 31.20 | 70.81 | 72.72 |
| Candidate B1 | 2.36 | 31.16 | 75.87 | 78.11 |
| Candidate B2 | 2.35 | 31.18 | 75.92 | 78.15 |
| Baseline A2 | 2.35 | 31.17 | 70.70 | 72.61 |
| Baseline median | 2.49 | 31.19 | 70.76 | 72.67 |
| Candidate median | 2.35 | 31.17 | 75.90 | 78.13 |

Every output hash matched. The BMG-G31 device contract passed all 40 kernel checks and detected all 27 planted failures. The contract includes rows with different activations and different expert owners. The serving measurements cover a single repeated prompt on TP1.

## Reproduce

Build `xpu-native` for the baseline `8f7ae24a3ac4367b38cb45ce595753324ebdc34f` and candidate `85871d669e6704ee21aab4c47584cb26418eed6c`. The contract build includes test fixes through `d0df768e430ebd7f0ad76dcb6e7137ca5dfcb5d1`. Both runtime arms used the Micro-2.00 checkpoint revision in the samples, stored on local NVMe. Keep `XPU_TP` unset and restart the server for every arm.

```sh
XPU_FLASHNEXT_WARM=0 XPU_MTP=0 XPU_CHUNK=64 XPU_CHUNK_SOLO=64 \
  zig-out/xpu/bin/tensorfold-native serve "$CHECKPOINT" --name b70-tfq \
  --tp 1 --context 768 --parallel 4 --prompt-cache-gib 3 \
  --host 127.0.0.1 --port 8080 --no-drafts
```

Check the first case in `../micro-vulkan-greedy.json`. Then use `tools/bench_concurrent.py` to stream prompt IDs `[(j * 7919 + n * 17 + 13) % 200000 for j in range(n)]` at `n = 512`, with temperature 0, seed 1234 and 96 output tokens. Send the first uncached request, one warm solo request and a warm group of four. The full-window rate covers the decode span across requests. The overlap rate counts tokens during the interval when all four requests are decoding.

[ABBA serving samples](serving-samples.json) · [Device contract summary](contract.txt)
