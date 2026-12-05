# Gated DeltaNet occupancy on the updated standard pack

The benchmark used the unmodified prompt pack and client from upstream main `218bbbe809`, including the long greedy logprobs challenge. Both binaries include the FP8 reader, shared-lane scheduler and logprobs implementation. The candidate adds gated deltanet occupancy. The hardware was four Arc Pro B70s, native Level Zero, 65,536-token context, four available lanes and the official FP8 target with Engram. No external drafter was loaded.

| TP=4 metric | Matched parent | Candidate |
|---|---:|---:|
| Mean standard-pack decode (tok/s) | 74.180 | 74.132 |
| Long logprobs challenge, last round (tok/s) | 74.132 | 74.038 |
| Tokens on that challenge | 16384 | 16384 |

All 5 completion hashes matched across both arms. The alternate seed produced a different hash. Base-to-base variation was 0.19%. The receipt records the exact source and binary digests, mirrored order, token counts, cached tokens and time to first token per challenge. The standard pack primarily measures decode. Full-length cold prefill timings are in the [dedicated receipt](../cold-ttft.json).

```sh
python3 tools/perf_receipt.py verify docs/receipts/qwen4-b70-gdn/logprobs-pack/perf-receipt.json --allow-no-speedup
```

The upstream main merge base at this revision cannot load the FP8 target on XPU. These measurements are on the matched fork branches, pending the upstream reader and logprob prerequisites.
