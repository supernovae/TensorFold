# Grouped TFQ expert projections on Arc Pro B70

For 5–16 target rows, the native XPU path groups up to four slots routed to the same expert. A SIMD16 XMX workgroup unpacks each panel once per group. The existing finish kernel applies scales and accumulates each slot in the established FP32 order.

## Kernel checks on the review branch

The review patch is `022ea1a6ebed981c3927ab2663224fe587004082` on the packed-expert base `5e3d4019666028469007f36217a4b815c79d9a7d`. The release pack is Qwen4-35B-A3B TFQ Ultra 4.50 at `76b5c11840f0abd833ff81c7cdd431837a848249`. The host uses Zig 0.17.0, Linux 7.3.0-11-generic and Intel ocloc 26.27.039122. Each PCIe B70 has 32 GiB VRAM and PCI ID `8086:e223`.

The gate, up and down projections matched the serial bytes at every width from 1 through 16. The fixture uses distinct routed and shared packed panels and includes non-local slots. The planted empty group plan first failed the 5-row comparison. Both new kernels reported zero spills on the B70. The contract runner exited 0.

```text
SUMMARY bmg-g31 0xe223 35 kernels: 35 pass gates 1-4, 0 fail, 0 known findings; 24 controls: 24 red as planted, 0 missed; 0 limit problems; gates 11876 ms, limits 0 ms
```

## Native Ultra serving on the review patch

All 33 greedy streams across TP1, TP2 and TP4 matched the independent Ultra Vulkan fixture and its expected cache counts. Each rank count exercises a release prompt, cold and resumed solo, and cold and resumed four-request groups. [TP1](review-grouped-tp1.json) · [TP2](review-grouped-tp2.json) · [TP4](review-grouped-tp4.json)

On the single TP1 before/after comparison, resumed solo measured 30.07 → 30.09 tok/s, four-request aggregate measured 56.95 → 56.98 tok/s, and cold solo TTFT measured 2.275 → 2.221 s. [TP1 baseline](review-baseline-tp1.json)

Use the existing [Ultra client](../../../../../tools/bench_qwen4_tfq_ultra.py) and the pinned release tokenizer bundle under `share/tensorfold/tokenizers/qwen4-ultra/` alongside the native executable's `bin` directory. Build with `zig build xpu-native tf-xpu-contract-run -Doptimize=ReleaseFast -Dxpu-contract=true -Dxpu-device=bmg -Dngen-include="$NGEN" -Dxpu-qwen4-tfq-experimental=true -Dxpu-qwen4-fp8-experimental=true`.

```sh
XPU_MTP=0 XPU_CHUNK=64 XPU_CHUNK_SOLO=64 XPU_FLASHNEXT_WARM=0 tensorfold-native \
  serve "$ULTRA" --name b70-ultra --tp "$TP" --context 512 --parallel 4 \
  --prompt-cache-gib 3 --host 127.0.0.1 --port 8080 --no-drafts
python3 tools/bench_qwen4_tfq_ultra.py http://127.0.0.1:8080 b70-ultra --output arm.json
```

## DFlash2 integration experiment

These rates are from the separate experimental TFQ + DFlash2 builds `142154ab4d64e91e3bea895ffed658a10c02ddf0` (baseline) and `a35f61921` (expert grouping), with one B70. Both builds use the same local BF16 drafter and XMX draft projections. The review patch above carries the grouped expert kernels.

| Target and workload | Baseline tok/s | Grouped tok/s |
| --- | ---: | ---: |
| Micro 2.00, 2K solo | 95.0 | 122.8 |
| Micro 2.00, 16K solo | 97.1 | 119.3 |
| Ultra 4.50, 2K solo | 95.0 | 122.8 |
| Micro 2.00, four warm requests, aggregate | 121.7 | 164.2 |
| Micro 2.00, four warm requests, common overlap | 130.2 | 177.2 |

The shared experiment primes four different fixed 512-token prompts. Each warm request reuses 511 prefix tokens and generates 96 tokens. The median comes from four warm groups per arm across two servers in A–B–B–A order. Every drafted completion matched its plain greedy control. The solo trials generate 128 tokens, with matching token hashes and acceptance counts on both arms. The 16K values compare adjacent runs. [Shared records](integration-drafted.json) · [Solo records](integration-solo.json)

Run the [shared benchmark client](bench_drafted.py) from the TensorFold root on each experimental binary. It uses the existing `tools/bench_concurrent.py` client. Supply the local model pack and drafter paths.

```sh
bash tools/zig/xpu_guard.sh 145 python3 docs/receipts/qwen4-b70-tfq/expert-decode/grouped/bench_drafted.py \
  "$BINARY" "$MICRO" arm.json --drafter "$DRAFTER"
```
