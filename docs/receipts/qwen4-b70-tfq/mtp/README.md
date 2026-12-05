# Native Qwen4 TFQ prediction on Arc Pro B70

The embedded MTP head on the tuned native XPU server is enabled with `XPU_MTP=1`. It reads the release's BF16 prediction layer and uses the packed target to verify each proposed token. Engram stays host-mapped. The rank-local vocabulary slice is shared with the target output head. The measured depth was two. Leaving the setting unset selects plain TFQ, and `--no-drafts` overrides the environment setting. [Tracking issue](https://github.com/ashhart/TensorFold/issues/6488)

## Served correctness

The fixture covers the release chat, a cold and resumed solo completion and four distinct cold and resumed concurrent completions. Each token hash matched the same-pack Vulkan reference and the prior plain native run. Each retained prompt reported precisely its input length minus one cached token. The context was 512 tokens with four slots, 64-row chunks and a 3 GiB per-rank prefix-cache budget. The per-tier counts below are accepted/proposed across eleven requests per configuration. The raw receipts include TTFT, decoding rate, prefix lengths, output hashes and speculative counts per request. [All configurations](qualification.json)

| Pack | TP1 accepted/proposed | TP2 | TP4 | GiB/card at TP1 / TP2 / TP4 |
|---|---:|---:|---:|---:|
| Ultra | [80/96](ultra-tp1.json) | [80/96](ultra-tp2.json) | [80/96](ultra-tp4.json) | 24.01 / 14.26 / 9.40 |
| Pro | [86/97](pro-tp1.json) | [81/86](pro-tp2.json) | [90/102](pro-tp4.json) | 22.12 / 13.32 / 8.92 |
| Balanced | [83/89](balanced-tp1.json) | [82/90](balanced-tp2.json) | [84/94](balanced-tp4.json) | 18.37 / 11.44 / 7.99 |
| Compact | [51/60](compact-tp1.json) | [84/92](compact-tp2.json) | [84/93](compact-tp4.json) | 16.49 / 10.50 / 7.51 |
| Micro | [80/92](micro-tp1.json) | [78/90](micro-tp2.json) | [41/45](micro-tp4.json) | 14.61 / 9.56 / 7.03 |

Ultra also passed same-seed sampled replay at temperature 0.7 with 32 output tokens on 2, 3 and 4 simultaneous requests. The project client compared concurrent output with the same request alone and the alone output with the serial override. Each rank configuration produced 18 concurrent matches and the four-stream cells recorded overlapping decode. The serial overrides proposed zero tokens. The default and the server-wide disable control both passed the eleven greedy fixtures with zero proposals. [Sampled TP1](ultra-sampled-tp1.json) · [TP2](ultra-sampled-tp2.json) · [TP4](ultra-sampled-tp4.json) · [Default](ultra-unset-tp4.json) · [Server override](ultra-no-drafts-tp4.json)

## TP4 decode and concurrency

The serving comparison alternates the per-request draft flag off, on, on, off on one MTP-loaded server. The project code and chat prompts each request 256 greedy tokens, at one and four simultaneous requests. Each cell averages two measured arms. A four-request arm uses the same prompt on each stream. Rates cover the interval from the first output to the last output, counting subsequent tokens. All four concurrent streams overlapped. Every output hash matched across request modes. The 4,096-token setting is server capacity. Each prompt in this comparison is short. [Raw ABBA responses and counters](ultra-tp4-abba.json) · [Client](compare_drafting.py)

| Prompt | Streams | Plain tok/s | MTP tok/s | Change |
|---|---:|---:|---:|---:|
| code | 1 | 31.5 | 56.1 | +78.1% |
| code | 4 | 79.2 | 80.7 | +1.8% |
| chat | 1 | 31.6 | 48.9 | +54.8% |
| chat | 4 | 79.9 | 72.6 | -9.1% |

The separate three-repetition project benchmark compared to the tuned plain server. Solo code measured 32.3 → 55.9 tok/s and chat 32.3 → 48.8 tok/s. Four-request aggregate code measured 79.5 → 80.3 tok/s and chat 80.3 → 72.4 tok/s. The medians within the common overlap interval were 83.9 → 84.9 and 83.9 → 75.3 tok/s respectively. The four-stream chat regression keeps this follow-up experimental. [Plain decode](../expert-decode/tp4-standard-decode.json) · [Plain shared](../expert-decode/tp4-standard-concurrent.json) · [MTP decode](ultra-tp4-bench_openai.json) · [MTP shared](ultra-tp4-bench_concurrent.json)

## TP4 decode at context

The standalone native engine used only the embedded head to propose tokens in this test. It compared the verified greedy continuation against serial output on each synthetic prompt. The fixture asks for 64 tokens. The runner times tokens emitted after the first and can finish its final speculative window. Prefill uses cumulative engine timings and 256-row chunks. The MTP prefill column includes absorption by the prediction layer. These one-run numbers are workload-specific. [Native engine output](ultra-head-only-tp4.txt)

| Prompt tokens | Plain prefill tok/s | With MTP prefill tok/s | Plain decode tok/s | MTP decode tok/s | Accepted/proposed |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 267.6 | 262.9 | 30.8 | 52.0 | 40/42 |
| 8,192 | 261.4 | 256.2 | 29.0 | 33.0 | 23/47 |
| 16,384 | 258.8 | 253.4 | 30.1 | 48.9 | 35/44 |

## Reproduction

Use the tuned integration with native source `e2a30a156` on Linux, Zig 0.17.0, Intel ocloc 26.27.039122 and 32 GiB BMG G31 cards on PCIe. Each rank's JSON contains the pinned pack revision. The initial standard runs and early fixture runs used the same operators and explicit opt-in before the final geometry and default checks. The ABBA arms ran on the published source. The same-pack greedy fixture rechecks the target; the source-only head sweep checks speculative output against serial. The B70 device contract covers its registered kernels and the host suite checks the release geometry and format-specific opt-in. [Native build recipe](../README.md#build-and-serve)

From the TensorFold root, set `PACK` to the NVMe path for the Ultra release and start the native server under the GPU guard. For the fixture use a fresh server with context 512. For the ABBA comparison start a fresh server with context 4096. The server and clients run in separate shells.

```sh
XPU_MTP=1 XPU_MTP_DEPTH=2 XPU_CHUNK=64 XPU_CHUNK_SOLO=64 XPU_FLASHNEXT_WARM=0 \
  bash tools/zig/xpu_guard.sh 1200 zig-out/xpu/bin/tensorfold-native serve "$PACK" \
  --name native-ultra --host 127.0.0.1 --port 8080 --tp 4 --context 512 --parallel 4 --prompt-cache-gib 3
```

```sh
python3 tools/bench_qwen4_tfq_ultra.py http://127.0.0.1:8080 native-ultra \
  --require-drafts --output fixture.json
python3 docs/receipts/qwen4-b70-tfq/mtp/compare_drafting.py http://127.0.0.1:8080 native-ultra \
  --output abba.json
XPU_TP=4 XPU_MTP=1 XPU_MTP_DEPTH=2 XPU_CTX=16512 XPU_CHUNK=256 \
  bash tools/zig/xpu_guard.sh 900 zig-out/bin/xpu-flashnext "$PACK" --bench=2048,8192,16384 64
```
