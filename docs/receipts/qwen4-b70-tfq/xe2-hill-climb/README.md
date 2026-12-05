# Qwen4 TFQ dense kernels on Arc Pro B70

The four-row prefill kernel reuses a dense weight panel across prompt rows. Splitting the dense projection into K panels increases decode parallelism and preserves the original accumulation order. Both changes run on the native Level Zero backend.

## 2,048-token serving workload

The baseline is the integrated TFQ build at `8f7ae24a3ac4367b38cb45ce595753324ebdc34f`. The combined runtime is `ff33c46ac4b775d8a6e337df33f2c93d548a9894`. The serving harness recorded `ec766bdff19b3e60cd07e15abca6adf1ebd663c7` from the checkout when writing its receipts. Only the XPU contract test changed between those two revisions. The receipts include binary digests and exact checkpoint revisions.

| Pack | TP | Cold TTFT (s) | Warm solo (tok/s) | Four requests (tok/s) | Common overlap (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Micro-2.00 | 1 | 7.54 | 36.06 | 68.75 | 71.54 |
| Micro-2.00 | 2 | 6.16 | 37.81 | 74.64 | 79.79 |
| Micro-2.00 | 4 | 5.83 | 38.07 | 74.51 | 83.77 |
| Compact-2.50 | 2 | 6.49 | 37.72 | 73.88 | 78.91 |
| Balanced-3.00 | 4 | 6.48 | 37.47 | 72.71 | 82.69 |
| Pro-4.00 | 2 | 8.18 | 37.18 | 72.14 | 77.71 |
| Ultra-4.50 | 4 | 6.42 | 37.46 | 72.66 | 81.69 |

Among the matched Micro baseline runs, solo decode was 30.57, 31.84 and 31.95 tok/s at TP=1, 2 and 4. The combined run used one warm solo request and one four-request group per cell. The baseline used two of each and reports their medians. Every combined cell matched the pack's short independent Vulkan greedy fixture. Where the baseline grid covers the same pack and rank count, the 96-token continuation also matched.

Four independent TP1 Micro servers reached 144.66 tok/s aggregate over four warm requests, up from 122.44 tok/s before the dense changes. The tuned run verified four distinct devices, with about 13.13 GiB resident on each from process accounting. The TP4 run reached 74.51 tok/s for four requests inside one server. Both layouts returned the same token IDs.

## Isolating the changes

Each arm restarted the server on the same B70 with Micro at TP1. The table uses the median of two baseline observations and two candidate observations per experiment.

| Change | Cold TTFT (s) | Warm solo (tok/s) | Four requests (tok/s) |
| --- | ---: | ---: | ---: |
| Four-row dense prefill | 9.64 → 7.55 | 30.56 → 30.57 | 66.63 → 66.42 |
| K-panel dense projection | 9.20 → 9.19 | 30.58 → 36.09 | 66.65 → 68.75 |
| Single-row XMX expert projection | 9.20 → 9.20 | 30.56 → 30.07 | 66.65 → 62.12 |
| SLM panel reuse | 9.20 → 9.11 | 30.58 → 30.62 | 66.65 → 66.77 |
| SIMD16 projection | 9.20 → 10.82 | 30.58 → 29.97 | 66.61 → 62.76 |

The BMG-G31 contract passed all 41 kernel checks and detected all 29 planted failures. VTune rejected GPU metrics collection on this workstation. The experiments used Level Zero events, compiler output and device contracts for diagnosis.

The TP1 touched-weight estimate is 4.70 GB per Ultra step and 4.37 GB per Micro step, including 4.04 GB of dense BF16 data in either pack. At the measured 600 GB/s, the weight-only floors are 7.84 and 7.28 ms. Optimized TP1 Micro averaged about 27.73 ms per warm decode token. The weight estimate excludes dispatch, recurrent state, KV, shared history and Engram reads.

A separate one-request Vulkan smoke run used the same 327 input tokens and returned the same 24 greedy output IDs as Level Zero. It measured 3.70 tok/s decode against 31.16 tok/s on Level Zero. Vulkan engine prefill was 71.57 s. The Level Zero client observed 1.50 s to first token. The Vulkan diagnostic build used published lower-rate constants and logged no cooperative-matrix path.

## Reproduce

Use the native `xpu-native` build on Linux with Arc Pro B70 cards and the checkpoint revision in the sample on local NVMe. Keep `XPU_TP` unset. Launch with the required rank count in `TP`.

```sh
XPU_FLASHNEXT_WARM=0 XPU_MTP=0 XPU_CHUNK=64 XPU_CHUNK_SOLO=64 \
  zig-out/xpu/bin/tensorfold-native serve "$CHECKPOINT" --name b70-tfq \
  --tp "$TP" --context 2304 --parallel 4 --prompt-cache-gib 3 \
  --host 127.0.0.1 --port 8080 --no-drafts
```

Use `tools/bench_concurrent.py` to send streaming completions. Check the first case from the local `<pack>-vulkan-greedy.json` fixture before timing. Use prompt IDs `[(j * 7919 + n * 17 + 13) % 200000 for j in range(n)]` at `n = 2048`, with temperature 0, seed 1234 and 96 output tokens. After the first uncached completion, send the same prompt once by itself and four times together. The full-window rate covers the decode span across requests. The overlap rate counts tokens during the interval when all four requests are decoding.

[Serving samples and exploratory controls](serving-samples.json) · [Replica samples](replica-samples.json) · [Matched Vulkan decode](vulkan-sample.json) · [Device contract summary](contract.txt)
