# Paired dense prefill on four Arc Pro B70s

Qwen4-35B-A3B TFQ Ultra 4.50 `TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw@76b5c11840f0abd833ff81c7cdd431837a848249`. Linux BMG-G31, four 32 GiB cards, Level Zero, PCIe, Zig 0.17.0 and ocloc 26.27.039122. Both builds use the official calibrated pack from NVMe, 64-row prompt chunks, greedy plain serving and disabled drafting.

The four arms ran in A–B–B–A order under the same exclusive GPU lock. Each arm started a fresh server. The serving baseline is `819a2dcbdb563c101d4266d178c4945fa00bf2ea` and the candidate source is `455dcfa5529035d3435b7fcbae7a2ac170219763`.

The candidate loads one BF16 weight panel for two prompt rows. Each row uses the same FMA order and output rounding. Even chunks with at least 32 rows use the paired kernel. Decode and partial tails use the existing dispatch.

| Arm | Mean 2,048-token cold TTFT (s) | Effective input tok/s | Decode tok/s |
|---|---:|---:|---:|
| A1 | 11.379 | 180.0 | 18.10 |
| B1 | 7.839 | 261.2 | 18.01 |
| B2 | 8.042 | 254.7 | 18.55 |
| A2 | 10.985 | 186.4 | 18.56 |

Each arm generated 16 tokens from a 129-token input and then from two identical 2,048-token inputs. The prefix cache was disabled. Counts and hashes matched across all four arms. Both 2,048-token replies also matched the original cache-disabled release receipt.

```sh
XPU_MTP=0 XPU_CHUNK=64 XPU_CHUNK_SOLO=64 XPU_FLASHNEXT_WARM=0 tensorfold-native serve "$ULTRA" --name b70-ultra --tp 4 --context 4096 --parallel 1 --prompt-cache-gib 0 --host 127.0.0.1 --port 8080 --no-drafts
python3 tools/bench_xpu_context.py http://127.0.0.1:8080 b70-ultra --lengths 129 2048 2048 --tokens 16 --output arm.json
```

Build both servers with the [Ultra build recipe](../README.md#build-and-serve) and run each client against its loaded server. The model-free XPU contract tested BF16 and FP32 stores and caught the shifted-column controls.

```text
SUMMARY bmg-g31 0xe223 34 kernels: 34 pass gates 1-4, 0 fail, 0 known findings; 23 controls: 23 red as planted, 0 missed; 0 limit problems; gates 10723 ms, limits 1 ms
```

[A1](A1.json) · [B1](B1.json) · [B2](B2.json) · [A2](A2.json) · [Machine-readable result](summary.json)

## Extended hardware benchmarks

The standalone paired dense candidate completed the full cache-disabled 65,536-token-capacity sweep on TP4. Each input generated 16 tokens and matched the baseline count and hash. Effective input throughput includes time to the first generated token.

| Input tokens | Baseline TTFT (s) | Candidate TTFT (s) | TTFT change | Effective input tok/s, baseline → candidate | Decode tok/s, baseline → candidate |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 11.30 | 7.75 | -31.5% | 181.2 → 264.4 | 18.18 → 18.53 |
| 8,192 | 49.37 | 36.06 | -27.0% | 165.9 → 227.2 | 18.30 → 17.55 |
| 32,768 | 194.15 | 141.65 | -27.0% | 168.8 → 231.3 | 18.26 → 17.49 |
| 65,504 | 381.26 | 280.25 | -26.5% | 171.8 → 233.7 | 17.32 → 17.33 |

Run the same server with `--context 65536 --parallel 1 --prompt-cache-gib 0` and the context client with `--lengths 2048 8192 32768 65504 --tokens 16`.

[Cold context data](tp4-cold-context.json)
