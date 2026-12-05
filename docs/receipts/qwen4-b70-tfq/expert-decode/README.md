# Packed expert decode on four Arc Pro B70s

Qwen4-35B-A3B TFQ Ultra 4.50 `TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw@76b5c11840f0abd833ff81c7cdd431837a848249`. Linux BMG-G31, four 32 GiB cards, Level Zero, PCIe, Zig 0.17.0 and ocloc 26.27.039122. Both builds use the official calibrated pack from NVMe, 64-row prompt chunks, greedy plain serving and disabled drafting.

The four arms ran in A–B–B–A order under the same exclusive GPU lock. Each arm started a fresh server. The serving baseline is `819a2dcbdb563c101d4266d178c4945fa00bf2ea` and the candidate source is `6e682814154b3e75d5b6bcbcdb97c65a0e1be93f`.

The candidate computes the 64 block dots independently for each owned expert slot. It then accumulates them using the serial projection’s scale order and FP32 FMAs. Gate, up, down, non-local slots and the replicated shared expert are exercised. The change applies to one through four rows.

| Arm | Resumed solo decode tok/s | Four-request aggregate tok/s | Four-way common overlap tok/s |
|---|---:|---:|---:|
| A1 | 18.75 | 37.35 | 52.08 |
| B1 | 32.21 | 48.21 | 70.59 |
| B2 | 32.21 | 48.55 | 70.37 |
| A2 | 18.77 | 37.67 | 52.03 |

Each arm matched all 11 independent same-pack token streams, including short release chat, cold and resumed completions, and four simultaneous requests. Reproduce with the checked-in Ultra fixture. The full four-request aggregate includes staggered prefill and request completion. The steady rate covers only simultaneous decode.

```sh
XPU_MTP=0 XPU_CHUNK=64 XPU_CHUNK_SOLO=64 XPU_FLASHNEXT_WARM=0 tensorfold-native serve "$ULTRA" --name b70-ultra --tp 4 --context 512 --parallel 4 --prompt-cache-gib 3 --host 127.0.0.1 --port 8080 --no-drafts
python3 tools/bench_qwen4_tfq_ultra.py http://127.0.0.1:8080 b70-ultra --output arm.json
```

Build both servers with the [Ultra build recipe](../README.md#build-and-serve) and run each client against its loaded server. The model-free XPU contract also checks both output stores and shifted-column controls for the paired dense variant, or the serial packed projection and zeroed-code and zeroed-scale controls for the expert variant.

```text
SUMMARY bmg-g31 0xe223 35 kernels: 35 pass gates 1-4, 0 fail, 0 known findings; 23 controls: 23 red as planted, 0 missed; 0 limit problems; gates 10640 ms, limits 0 ms
```

[A1](A1.json) · [B1](B1.json) · [B2](B2.json) · [A2](A2.json) · [Machine-readable result](summary.json)
