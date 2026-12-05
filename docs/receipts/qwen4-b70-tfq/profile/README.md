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
