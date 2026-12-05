# Qwen4 FP8 sparse-attention prefill on four Arc Pro B70s

For each 64-token tile, one GPU scores the Qwen Sparse Attention indexer and selects the blocks used by all four ranks. Its peers copy the ordered token IDs, key counts and sparse flags over PCIe. Each rank still computes attention for its own query heads. The native Level Zero path uses the existing score, select and attention kernels. It applies to Qwen4 FP8 TP=4 prompt chunks with at least 256 rows and at least 8,192 preceding tokens.

## Cold time to first token

Both servers used Engram/PLE, BF16 DFlash2, a 65,536-token context and four available slots. The prefix cache was disabled. The client sent identical token IDs and measured until the first streamed output token. Each server first handled an unscored 512-token request. Each scored request produced 256 tokens with the SHA-256 of its plain greedy reference. The table gives the median of two sweeps per build using 4,096-row solo chunks. Rates divide prompt length by client TTFT. [Raw HTTP samples, event timings and hashes](samples.json)

| Prompt tokens | Parent TTFT, s | Sharded TTFT, s | TTFT reduction | Sharded prompt tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 0.601 | 0.604 | -0.5% | 3,390 |
| 8,192 | 2.462 | 2.443 | +0.8% | 3,353 |
| 16,384 | 5.076 | 4.921 | +3.1% | 3,330 |
| 32,768 | 10.586 | 9.972 | +5.8% | 3,286 |
| 65,152 | 22.295 | 20.246 | +9.2% | 3,218 |

The GPUs were exclusive to each server. Host builds and tests ran during part of the repeated sweeps. The initial single-sweep pair gave 21.93 and 20.03 s at 65,152 tokens. At 2K and 8K the server uses the local indexer, and the small timing differences are within observed run variation.

At the standard 2,048-row solo setting, one paired sweep measured parent and candidate TTFTs of 5.25 and 5.23 s at 16,384 tokens, 10.91 and 10.41 s at 32,768 tokens, 23.09 and 21.11 s at 65,152 tokens. All six completions matched the plain reference.

## What the GPUs did

| Per-GPU activity, ms | Parent | Sharded |
| --- | ---: | ---: |
| Indexer scores | 121.6–124.3 | 28.6–29.0 |
| Block selection | 59.0–60.3 | 14.4–14.7 |
| Score + select | 180.7–184.6 | 43.0–43.6 |
| Head-local sparse attention | 154.0–157.5 | 152.9–156.2 |
| Attention merge | 21.1–21.4 | 21.1–21.6 |
| Receiving selected indices | — | 5.9–6.2 |

Each GPU launched 160 score kernels and 160 selection kernels across ten layers, down from 640 of each. The tiled exchange received 480 tiles per GPU, about 252.4 MB. At the nominal 63 GB/s one-direction PCIe 5.0 ×16 payload ceiling, those bytes alone take 4.0 ms. The measured tile copies moved 41–43 GB/s per GPU. Event durations exclude the producer barrier and command submission.

The original 88–93 ms figure came from a 2,048-row chunk following 32K tokens. The event table here covers a 4,096-row chunk at the same offset, summed over ten sparse layers on each GPU. Ranges span the four ranks. These kernels run concurrently across ranks. Their durations cannot be added across devices to estimate request time. Scoring examines more blocks as the prefix grows, while a row still sends at most 512 selected blocks plus its unfinished trailing block. At 57,344 preceding tokens, rank 0 spent 278.0 ms scoring and selecting on the parent and 66.4 ms on the sharded build, plus 6.0 ms in peer copies.

Three one-run probes on the initial implementation measured 20.03 s for one tile at a time, 20.05 s for one bulk copy per peer per layer, 20.16 s for 16-bit block IDs decoded inside attention. The tiled implementation uses 8.52 MiB of scratch per rank at 4,096 rows. The bulk implementation takes 32.1 MiB. The packed experiment reduced index payload eightfold and introduced two specialized kernels. The single-tile exchange had the lowest observed 65K TTFT and uses the existing kernels.

## Output and serving checks

On all four consumers, a diagnostic run recomputed the local indexer for each tile at 32,768 preceding tokens (4,096 rows) and 61,440 preceding tokens (3,712 rows). Across all ten sparse layers it matched every key count, sparse flag and all 640,099,840 ordered token IDs. The live BMG-G31 kernel contract passed all 28 kernels. All 17 negative controls failed as planted, with zero launch-limit findings.

With a retained 16,384-token prefix, six groups per concurrency level measured 226.0 tok/s solo, 322.8 tok/s across four requests and 333.3 tok/s during their common overlap. Median solo cache-hit TTFT was 26.3 ms. All 30 warm continuations matched the plain 256-token reference. The sharding condition applies to prompt processing.

Eight prompts around chunk boundaries matched across fresh draft, resumed draft and plain generation, including 8,447, 8,448 and 8,449 tokens around the minimum sharded tail. Across four text fixtures at 8,447–9,021 tokens, the parent and candidate were compared separately with DFlash2 on and off at temperatures 0 and 0.7, seed 1234. The 64-token replies matched across builds and matched plain generation at each temperature. Their four simultaneous greedy completions matched the corresponding serial plain streams. TP=2 passed the 256-token plain reference checks at 8K, 16K and 32K using the per-rank indexer.

With the cache disabled, four distinct 16,384-token prompts arrived together. The median time from the first request sent to the last stream's first token was 24.63 s on the parent and 24.04 s on the candidate across three groups each. Submission order rotated across groups. Each of the 24 replies matched its prompt's serial plain output.

## Reproduction

The parent is `728175a3a` and the measured implementation is `3cfc07e84`. This machine has a Threadripper PRO 9965WX, 91 GiB of system memory, four 32 GiB Intel Arc Pro B70s and NVMe checkpoint storage. The server ran Linux 7.3.0-11-generic. The target and drafter revisions and both executable SHA-256 values are in the JSON. The build uses Zig 0.17.0, the Intel offline compiler and Level Zero driver 26.27.39122.14 for BMG and oneDNN ngen headers.

```sh
zig build xpu-native -Doptimize=ReleaseFast -Dxpu-device=bmg \
  -Docloc=/usr/bin/ocloc -Dngen-include="$NGEN_INCLUDE" -Dxpu-qwen4-fp8-experimental=true
export XPU_FLASHNEXT_WARM=1 XPU_CHUNK=64 XPU_CHUNK_SOLO=4096
export XPU_DFLASH2_BATCH_PEERS=1 XPU_DFLASH2_REUSE_STREAMS=1
export XPU_DFLASH2_WIDE_VERIFY=1 XPU_DFLASH2_VERIFY_NARROW=1
zig-out/xpu/bin/tensorfold-native serve "$TARGET" --drafter "$DRAFTER" --tp 4 \
  --context 65536 --parallel 4 --prompt-cache-gib 0 --name qwen4-b70 --host 127.0.0.1 --port 8080
```

From a second shell run `python3 docs/receipts/qwen4-b70-qsa/bench.py http://127.0.0.1:8080` against each server. The script checks the plain reference hash at each length. Add `--shared --reps 3` for four simultaneous cold 16K prompts. Set `XPU_CHUNK_SOLO=2048` on both servers to reproduce the default chunk-size comparison. To collect GPU events, use the diagnostic build and send the 65,152-token request. In a separate run, set `TF_QSA_COMPARE=1` before starting that build to recompute each received tile on the consuming GPU and check it before attention. Timestamp and correctness runs are excluded from the TTFT table. [Diagnostic source](https://github.com/supernovae/TensorFold/commit/8b4471ecc9ef2de3cd1606d8103bcf7536c13fc5)
