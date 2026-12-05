# Four-B70 rank-scaling audit

This audit compares the native Level Zero Qwen4 FP8 W8A16 target with Engram and the BF16 RadixArk DFlash2 drafter on two and four Arc Pro B70s. The warm benchmark used a 16,384-token retained prefix and 256 generated tokens per request. The native baseline was `4ce69ac27423a7db5f4d5863a29d8f5bdd321413`; the binary SHA-256 was `c37e72b5113bc1bea0f8eb6772514c83d9198ed43fea691e650188a557b62e16`. Four-request total covers the whole group. Common overlap measures the interval during which all four streams produced tokens.

## Baseline and topology

| TP | Plain solo tok/s | DFlash2 solo | Four requests, total | Four requests, during overlap |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 64.9 | 192.6 | 226.6 | 257.8 |
| 4 | 74.2 | 228.3 | 232.4 | 293.7 |

All 12 directed Level Zero peer-access checks passed. The Threadripper PRO 9965WX exposed one NUMA node and all 48 logical CPUs. Root and upstream ports reported PCIe 5.0 ×16. Endpoint sysfs fields disagreed with those readings. Measured bulk peer copies reached 53.7–57.3 GB/s. The launch environment had no CCL, ZE, UR or SYCL overrides. The measured runtime uses TensorFold FP32 peer collectives and ordered Level Zero command lists.

Ready-buffer reductions used 80 operations per sample and seven samples. The TP=2 measurement covered all six physical pairs.

| FP32 bytes per partial | Native paired TP=2 | Native TP=4 |
| ---: | ---: | ---: |
| 16,384 | 4.64 µs | 8.45 µs |
| 32,768 | 5.19 µs | 9.57 µs |
| 131,072 | 9.42 µs | 16.59 µs |
| 1,048,576 | 46.23 µs | 63.61 µs |

## Placement and profiled stages

The target has 30 Gated DeltaNet layers and 10 sparse-attention layers. Routed expert parallelism already assigns 128 whole experts to each TP=2 rank and 64 to each TP=4 rank. The shared expert is tensor-sharded. At TP=4 each KV head appears on two ranks. Residual mixing and the original sparse indexer repeat on each rank. The 19.07 GiB Engram table is file-backed host memory. A batch of 16 looked-up BF16 rows send 64 KiB to each rank. The original five-layer drafter runs on rank zero, with target taps after layers 19, 23, 27, 31 and 35.

VTune 2026.7 rejected both `gpu-hotspots` and `xpu-offload` on this Threadripper host as an unsupported microarchitecture. The table uses ten warmed submissions per stage and rank and Level Zero device timestamps. Host enqueue spans overlap device execution. The difference between the GPU command span and timed kernels includes dependency waits. The rows should not be summed as independent wall-clock intervals.

| Stage, rank zero medians | TP=2 | TP=4 |
| --- | ---: | ---: |
| Solo target window | 25.33 ms at 7 rows | 19.33 ms at 6 rows |
| Four-stream target window | 44.07 ms at 16 rows | 36.20 ms at 16 rows |
| Routed MoE dispatch/projections/combine, shared GPU | 19.38 ms | 11.94 ms |
| GDN including projections, shared GPU | 4.59 ms | 3.41 ms |
| QSA indexer, shared GPU | 2.43 ms | 2.47 ms |
| QSA attention and projections, shared GPU | 3.35 ms | 2.71 ms |
| Residual mixing, shared GPU | 6.16 ms | 6.20 ms |
| FP32 all-reduce kernels, shared GPU | 0.60 ms | 0.92 ms |
| Timestamped GPU commands, shared | 38.52 ms | 29.25 ms |
| GPU span minus timestamped commands, shared | 5.53 ms | 6.94 ms |
| Host Level Zero append, shared | 3.41 ms | 3.61 ms |
| Host Engram lookup, shared | 0.232 ms | 0.249 ms |
| Rank-zero final logits fence/readback, shared | 0.521 ms | 0.589 ms |
| Solo draft | 8.95 ms | 8.96 ms |
| Four-stream draft | 14.26 ms | 14.26 ms |
| Four-stream vocabulary head and top-16 filter GPU | 2.79 ms | 2.78 ms |
| Four-stream CPU selector | 0.048 ms | 0.044 ms |
| Keep/rollback and draft tap absorption, per shared stream | 0.665 ms | 1.060 ms |
| Timestamped rollback kernels, per shared stream | 0.080 ms | 0.085 ms |

## Interventions

Distributing independent draft requests across peers improved four-request throughput. Reusing draft buffers reduced time until the last stream received its first token from 0.932 to 0.216 seconds in the matched reuse comparison. A wider shared verification window improved throughput with the narrow mixer. The test that also substituted the narrow MoE kernel lost throughput. The [peer change](https://github.com/supernovae/TensorFold/pull/2) and [verification change](https://github.com/supernovae/TensorFold/pull/3) have separate fork reviews.

| Shared kernel geometry | Median observed rows | Median target wall | Warm four total | Warm four overlap |
| --- | ---: | ---: | ---: | ---: |
| Wide mixer and wide MoE | 22.5 | 75.84 ms | 217.12 tok/s | 266.69 tok/s |
| Narrow mixer | 20 | **43.60 ms** | **255.85 tok/s** | **342.60 tok/s** |
| Narrow MoE | 22.5 | 80.35 ms | 212.55 tok/s | 256.49 tok/s |
| Narrow mixer and MoE | 19 | 44.09 ms | 253.22 tok/s | 337.18 tok/s |

| TP=4 with peers and reused buffers | Solo tok/s | Four total tok/s | Four overlap tok/s | Median target rows / wall |
| --- | ---: | ---: | ---: | --- |
| 16-row control | 230.34 | 312.26 | 326.00 | 16 / 35.74 ms |
| Up to 32 rows and narrow mixer | 228.91 | **324.45** | **336.41** | 20 / 43.52 ms |

## Bandwidth

The checksummed 512 MiB device streaming-read probe reached 599.9–600.5 GB/s across the four cards when each card ran independently. The byte model below counts replicated dense weights, sharded weights and the duplicated two KV heads. Its balanced-routing assumption treats active weights as one read per verification window. Dependencies, cache reuse, repeated loads and skew change actual traffic.

| Verify shape | Ideal GB read per rank, TP=2 / TP=4 | Ideal ms at 608 GB/s, TP=2 / TP=4 | Ideal ms at 550 GB/s, TP=2 / TP=4 |
| --- | --- | --- | --- |
| One row | 3.210 / 2.010 | 5.28 / 3.31 | 5.84 / 3.65 |
| 16 rows | 9.123 / 4.966 | 15.01 / 8.17 | 16.59 / 9.03 |
| 32 rows | 12.984 / 6.897 | 21.36 / 11.34 | 23.61 / 12.54 |

The 16-row target profile measured 44.07 ms on two ranks and 36.20 ms on four, against modeled lower bounds of 15.01 and 8.17 ms at 608 GB/s. Speculative output tok/s includes several accepted tokens per target step and cannot be compared directly with the plain single-token bandwidth bound. [Intel B70 specifications](https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html)

## Later cold prefill measurements

On the isolated 2,048-row plain target, GDN reduced 65,152-token cold TTFT from 24.843 to 22.848 s. Separately, distributing QSA reduced it from 24.843 to 22.869 s. On the integrated four-card FP8/DFlash2 path with GDN and 4,096-row chunks on both sides, QSA reduced TTFT from 22.295 to 20.246 s (3,218 effective prompt tok/s). Three cold four-request groups at 16K reached their last first token in a median of 24.63 s on the parent and 24.04 s on the candidate. The same candidate measured 226.0 tok/s solo, 322.8 aggregate and 333.3 during common overlap on a warm 16K prefix. [GDN and its isolated receipt](https://github.com/ashhart/TensorFold/pull/6433) · [QSA and its isolated receipt](https://github.com/ashhart/TensorFold/pull/6432) · [Full-stack hashes and method](https://github.com/ashhart/TensorFold/issues/6413#issuecomment-7431908471)
