# Qwen4 FP8 prefill and shared decode on Arc Pro B70

The native Level Zero server ran Qwen4-35B-A3B FP8 W8A16 with Engram/PLE and the causal BF16 DFlash2 drafter on four 32 GiB B70s. All scored solo cold completions matched the 256-token greedy plain reference for that prompt. [Raw timings, token hashes, draft counters and input fingerprints](samples.json)

## Cold prompt to first token

TTFT is wall time in seconds from sending a local streaming completion to receiving the first token. Prompt throughput divides input tokens by TTFT. Server initialization is excluded. The prefix cache was disabled and each timed request reported zero cached tokens.

| Prompt tokens | Prior stack, control | GDN only | GDN + 4,096 rows | Rebased control | Rebased candidate | Candidate prompt tok/s | TTFT reduction on rebased stack |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 0.660 | 0.598 | 0.601 | 0.661 | 0.601 | 3,406 | 9.0% |
| 8,192 | 2.807 | 2.544 | 2.432 | 2.809 | 2.431 | 3,370 | 13.5% |
| 16,384 | 5.752 | 5.244 | 5.022 | 5.759 | 5.020 | 3,264 | 12.8% |
| 32,768 | 11.915 | 10.890 | 10.456 | 11.942 | 10.461 | 3,132 | 12.4% |
| 65,152 | 25.063 | 23.025 | 22.123 | 25.122 | 22.121 | 2,945 | 11.9% |

The initial control is the median of independent runs before and after the candidates. The GDN-only arm has one run. The 4,096-row arm has two runs per length. The final two columns of timings come from a fresh process for each arm on upstream base `2866350d5`, with control `b84059ff4` and candidate `0ba783a2e`. This control includes the local Qwen4 FP8 and DFlash2 support required to serve the checkpoint. The earlier control was `d05d2ad45` and the initial integrated GDN was `57127ef7b`. The wider probe ran the production code of `b8f46508c` before removal of the shared-verification timer. Each process received an unscored 512-token request before the cold sweep.

TP=2 also ran the wider probe at 8,192, 16,384 and 32,768 tokens, all exact. Its TTFTs were 3.675, 7.602, 15.789 seconds respectively. This TP=2 run has no matched control here.

## Four simultaneous requests

Four distinct 8,192-token prompts arrived together with cache disabled and 64 output tokens requested per stream. Each reply matched the plain result for its own prompt. One group per arm gives a check of shared behavior. The solo row setting applies when the scheduler admits a solo prefill.

| Build | Earliest TTFT, s | Median TTFT, s | Latest TTFT, s |
| --- | ---: | ---: | ---: |
| rebased-control | 2.826 | 13.624 | 18.871 |
| rebased-head | 2.448 | 10.860 | 17.409 |

The rebased candidate also served a retained 16,384-token prefix with a 4 GiB cache. Across six groups per concurrency level it measured **227.1 tok/s solo**, **324.2 tok/s across the four requests** and **334.4 tok/s during their common overlap**. The median solo cache-hit TTFT was 0.026 s. Each of the 30 warm replies matched the plain reference. DFlash2 accepted 1,303 of 1,328 proposed tokens solo and 4,852 of 4,949 in the four-request groups. A previous narrow-mixer experiment reached 342.6 tok/s during four-way overlap. It used a different stream-buffer configuration. Separate 4,095-, 4,096-, 4,097- and 8,195-token prompts matched across cold draft, cache-hit draft and plain runs for 64 output tokens.

## Reproduction

Build the native XPU server using Zig 0.17.0, the Intel compiler and the oneDNN ngen headers. Use the build options below. The target, drafter and binary digests appear in the JSON. This machine ran Linux 7.3.0-11-generic and used NVMe model storage. Each server had exclusive access to its GPUs.

```sh
zig build xpu-native -Doptimize=ReleaseFast -Dxpu-device=bmg \
  -Docloc=/usr/bin/ocloc -Dngen-include="$NGEN_INCLUDE" -Dxpu-qwen4-fp8-experimental=true
export XPU_FLASHNEXT_WARM=1 XPU_CHUNK=64 XPU_CHUNK_SOLO=4096
export XPU_DFLASH2_BATCH_PEERS=1 XPU_DFLASH2_REUSE_STREAMS=1
export XPU_DFLASH2_WIDE_VERIFY=1 XPU_DFLASH2_VERIFY_NARROW=1
zig-out/xpu/bin/tensorfold-native serve "$TARGET" --drafter "$DRAFTER" --tp 4 \
  --context 65536 --parallel 4 --prompt-cache-gib 0 --name qwen4-b70 --host 127.0.0.1 --port 8080
```

Use `XPU_CHUNK_SOLO=2048` on the control. The default stays at 2,048 on the candidate. The server copies and projects only the last 2,048 draft tap rows of a wide chunk. It computes the target state over every input row.

From the repository root, the existing stream collector reproduces one scored cold request with the exact input IDs and request body.

```python
import sys
sys.path.insert(0, "tools")
import bench_concurrent as bench

n = 16384
ids = [(j * 7919 + n * 17 + 13) % 200000 for j in range(n)]
item = {"name": f"context-{n}", "kind": "completion", "prompt": ids}
r = bench.stream("http://127.0.0.1:8080", "qwen4-b70", item, 256, 0, 1234)
assert r["complete"] and r["cached_tokens"] == 0 and r["prompt_tokens"] == n
print(r["ttft_s"], n / r["ttft_s"], r["token_sha256"])
```

For the four cold streams add `37 * stream_index` before the modulus, use `n = 8192` and request 64 tokens with `bench.together`. The warm run used the same 16K prompt on all four streams, a single cold primer and alternating solo/four-request groups.

## Qualification and remaining time

The 65,536-context cache-on server peaked at 35.9 GiB process RSS. The largest sampled Xe DRM resident allocation was 16.9 GiB on one GPU during the warm workload.

The live BMG-G31 contract passed 28 kernels, with 17 controls failing as planted and zero launch-limit findings. The GDN fixture checks FP32 recurrent state and output against the original kernel, including the 4,096-row prompt shapes on both rank geometries. These are hardware measurements on a fork integration branch. Upstream performance-receipt and model-support review remain separate.

Earlier Level Zero timings on the original TP=4 path attributed 177–184 ms per rank to sparse attention and indexing for a 2,048-row chunk following 32K tokens, of which the replicated indexer took 88–93 ms. The gated residual mixer took 131–136 ms. These are targets for another profile of the new build. Aggregate memory bandwidth alone cannot determine the prefill ceiling for these kernels.
