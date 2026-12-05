# Native Qwen4 TFQ Ultra kernel profile on Arc Pro B70

On four 32 GiB B70s the largest cost in a 64-row prompt chunk was the dense BF16 projection. For a single token it was the packed routed/shared expert projection. These measurements use the target's official TFQ Ultra checkpoint, the normal HTTP serving lane, Engram, 64-row prompt chunks and plain greedy generation. The baseline runtime is `819a2dcbdb56`.

| TP4 workload | Rows in forward pass | Wall ms | Dense BF16 ms | Packed expert projection ms | Hyperconnection down ms | Hyperconnection up/mix ms |
|---|---:|---:|---:|---:|---:|---:|
| Prefill | 64 | 333.62 | 201.46 | 63.98 | 13.22 | 17.98 |
| Solo decode | 1 | 53.69 | 12.07 | 24.86 | 10.56 | 1.98 |
| Four simultaneous decodes | 4 | 67.70 | 20.42 | 25.15 | 10.12 | 3.57 |

Time values are medians across ten warm stage executions. Kernel times are rank-zero Level Zero timestamp durations, grouped by kernel identity or calling stage. Wall time covers the synchronized stage across all ranks. With 64 rows the dense projections took 201.42–203.07 ms across the four cards. All 120 stage/rank records had valid timestamp events. Timestamp instrumentation and end-of-stage synchronization can perturb kernel launch timing. Use the uninstrumented [serving receipt](../README.md) for throughput.

The Vulkan-referenced HTTP client matched all 11 individual greedy stream outcomes on the instrumented runtime. The first prompt is 30 tokens and the five workload prompts contain 327–329 tokens. The profiling gate records up to ten 64-row input chunks after prompt position 64, ten solo decode steps at position 330 or later, and ten four-lane single-token rounds after the same position threshold. It excludes model loading and the short release prompt.

Build and launch the source from this diagnostic branch using the Ultra receipt's options. Set `XPU_TP_AUDIT=1` on the server. Run the documented Ultra fixture client on a fresh server with four slots and `--tp 4`; kernel timestamps are written in its standard error. GPU Hotspots and XPU Offload in VTune 2026.7 previously refused this Threadripper host, so the timers use the Level Zero kernel timestamp API directly.

[Raw timestamp records](tp4-stage-events.txt) · [Per-rank medians](tp4-medians.json) · [Independent token comparisons](tp4-client.json)

## TP2 comparison on the same host

Both TP2 ranks recorded ten samples for each stage and all 60 stage/rank records had valid device events. All eleven greedy stream outcomes matched the same Ultra reference. In the 64-row prefill chunk, the rank-zero expert projection declined from 96.55 ms on TP2 to 63.98 ms on TP4. Replicated dense BF16 time was 201.91 and 201.46 ms, respectively. For solo decode, expert projection took 24.98 ms on TP2 and 24.86 ms on TP4, and the hyperconnection down projection took 10.54 and 10.56 ms. Adding two ranks left the durations of those two single-row kernels nearly unchanged on this fixture.

| Rank-zero stage | TP2 wall ms | TP4 wall ms | TP2 dense BF16 ms | TP4 dense BF16 ms | TP2 packed project ms | TP4 packed project ms |
|---|---:|---:|---:|---:|---:|---:|
| Prefill, 64 rows | 368.40 | 333.62 | 201.91 | 201.46 | 96.55 | 63.98 |
| Solo, 1 row | 53.50 | 53.69 | 12.52 | 12.07 | 24.98 | 24.86 |
| Shared, 4 rows | 67.88 | 67.70 | 22.28 | 20.42 | 25.55 | 25.15 |

[TP2 raw stage records](tp2-stage-events.txt) · [TP2 per-rank medians](tp2-medians.json) · [TP2 independent token comparisons](tp2-client.json)
