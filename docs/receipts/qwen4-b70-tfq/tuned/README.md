# Qwen4 native TFQ serving on B70 with paired prefill and split expert decode

Native Level Zero on one, two and four Intel Arc Pro B70s, Linux BMG-G31, 32 GiB per card on PCIe. The local combined build `c6e00371d3e30f95d8822d209b5318f0b52052dd` uses the original packed experts and the 38.1 GiB host-mapped Engram table. Each rank owns complete routed experts. The dense prefill kernel reuses weights across two rows. The expert decode kernels split exact integer dots and preserve the serial FP32 FMA order.

All 165 greedy stream responses matched the same-pack Vulkan references across the five checkpoints and three GPU counts. Each run used the six release cases, a 512-token context, four slots, 64-row chunks, a 3 GiB prefix cache and disabled drafting. The table reports the resumed completion and four resumed requests. Aggregate covers their full elapsed time. Steady covers the common decode interval.

| Pack | Cards | Baseline solo tok/s | Tuned solo tok/s | Tuned four aggregate tok/s | Tuned four steady tok/s | GiB/card |
|---|---:|---:|---:|---:|---:|---:|
| [Ultra](ultra-tp1.json) | 1 | 18.56 | 30.15 | 56.99 | 67.30 | 22.40 |
| [Ultra](ultra-tp2.json) | 2 | 18.72 | 32.04 | 56.83 | 71.84 | 13.41 |
| [Ultra](ultra-tp4.json) | 4 | 18.77 | 32.22 | 48.28 | 70.41 | 8.93 |
| [Pro](pro-tp1.json) | 1 | 18.40 | 30.15 | 56.90 | 66.94 | 20.52 |
| [Pro](pro-tp2.json) | 2 | 18.55 | 32.05 | 57.50 | 74.31 | 12.47 |
| [Pro](pro-tp4.json) | 4 | 18.53 | 32.24 | 48.64 | 70.16 | 8.45 |
| [Balanced](balanced-tp1.json) | 1 | 18.41 | 30.05 | 56.36 | 64.80 | 16.77 |
| [Balanced](balanced-tp2.json) | 2 | 18.55 | 32.02 | 56.67 | 72.62 | 10.59 |
| [Balanced](balanced-tp4.json) | 4 | 18.51 | 32.27 | 48.36 | 69.28 | 7.51 |
| [Compact](compact-tp1.json) | 1 | 19.27 | 30.92 | 57.36 | 65.89 | 14.89 |
| [Compact](compact-tp2.json) | 2 | 19.45 | 32.33 | 57.57 | 72.00 | 9.65 |
| [Compact](compact-tp4.json) | 4 | 19.48 | 32.59 | 48.71 | 69.89 | 7.04 |
| [Micro](micro-tp1.json) | 1 | 19.44 | 31.21 | 58.40 | 67.71 | 13.01 |
| [Micro](micro-tp2.json) | 2 | 19.63 | 32.49 | 58.04 | 74.86 | 8.71 |
| [Micro](micro-tp4.json) | 4 | 19.64 | 32.68 | 48.79 | 71.63 | 6.56 |

## Ultra across context lengths

One loaded server per rank count, 65,536-token capacity, four slots, a 6 GiB prefix cache and 16 generated tokens. Each cold request had zero cached input. Every resumed request consumed all but the final input token from cache. Cold, resumed and all four shared hashes agreed with the original native implementation.

| Cards | Input | Cold TTFT (s) | Effective input tok/s | Cold solo decode tok/s | Resumed TTFT (s) | Resumed solo tok/s | Four aggregate tok/s | Four steady tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [2](ultra-tp2-contexts.json) | 16,384 | 78.84 | 207.8 | 29.83 | 0.036 | 31.11 | 36.12 | 71.24 |
| [2](ultra-tp2-contexts.json) | 65,504 | 320.28 | 204.5 | 30.29 | 0.044 | 30.26 | 33.93 | 66.91 |
| [4](ultra-tp4-contexts.json) | 16,384 | 71.31 | 229.7 | 29.97 | 0.036 | 31.32 | 26.00 | 76.72 |
| [4](ultra-tp4-contexts.json) | 65,504 | 292.45 | 224.0 | 29.94 | 0.046 | 30.49 | 25.42 | 70.27 |

## Reproduce

Follow the [native build and tokenizer recipe](../README.md#build-and-serve). Set `CHECKPOINT` to the supplied release directory. For the short fixture pass `--context 512 --prompt-cache-gib 3`. The longer comparison uses the commands below. Choose `--tp 2` or `--tp 4` for the context sweep.

```sh
XPU_CHUNK=64 XPU_CHUNK_SOLO=64 XPU_MTP=0 XPU_FLASHNEXT_WARM=0 tensorfold-native serve "$CHECKPOINT" --name b70-tfq --tp 4 --parallel 4 --context 65536 --prompt-cache-gib 6 --host 127.0.0.1 --port 8080 --no-drafts
python3 tools/bench_xpu_context.py http://127.0.0.1:8080 b70-tfq --lengths 16384 65504 --tokens 16 --resume --output context.json
```

[Isolated prefill comparison](https://github.com/supernovae/TensorFold/pull/7) · [Isolated expert decode comparison](https://github.com/supernovae/TensorFold/pull/8) · [Per-pack source reviews](https://github.com/ashhart/TensorFold/issues/6427)

```text
SUMMARY bmg-g31 0xe223 37 kernels: 37 pass gates 1-4, 0 fail, 0 known findings; 25 controls: 25 red as planted, 0 missed; 0 limit problems; gates 11512 ms, limits 0 ms
```

## Measured card power

The Xe driver exposes a card energy counter in microjoules. Each entry below divides its change by elapsed wall time around the complete request group, including TTFT and generation. Values are the means across the active cards in PCI bus order. The JSON includes all four individual counters, including unused cards at TP2. Power caps are the configured board limits read from the driver.

| Cards | Input | Cold request (W/card) | Resumed solo (W/card) | Four resumed (W/card) | Cap (W/card) |
|---:|---:|---:|---:|---:|---:|
| [2](ultra-tp2-energy.json) | 16,384 | 218.5 | 149.0 | 137.2 | 230 |
| [2](ultra-tp2-energy.json) | 65,504 | 221.0 | 148.8 | 136.0 | 230 |
| [4](ultra-tp4-energy.json) | 16,384 | 202.3 | 141.4 | 101.0 | 230 |
| [4](ultra-tp4-energy.json) | 65,504 | 207.4 | 142.8 | 106.1 | 230 |

Measurements use the same server and client command above. The sampler reads the counters before and after each call to the repository context client. The short resumed rows include request scheduling.

## Draft setting on the native target

The TFQ checkpoints contain a one-layer MTP module. The B70 TFQ backend currently uses plain target decode. The table below uses the original Ultra runtime `4cf8193276f2283de8b2a1eca414864ce3617a05` on four cards. Both launches omitted `--no-drafts`. All 22 stream outputs, lengths and cached-prefix counts matched the explicit plain baseline and the independent Ultra fixture.

| Setting | Reported mode | Matching streams |
|---|---|---:|
| [Default, `XPU_MTP` unset](ultra-tp4-mtp-default.json) | `plain decode`, `drafts: none` | 11/11 |
| [`XPU_MTP=1`](ultra-tp4-mtp-requested.json) | `plain decode`, `drafts: none` | 11/11 |

[Upstream review and reproduction settings](https://github.com/ashhart/TensorFold/pull/6454#issuecomment-7437884365) · [Native TFQ MTP qualification](https://github.com/ashhart/TensorFold/issues/6488)

## Current build check

After integrating the published pack branches and both performance changes on the landed shared lane, source `42a80e11605f508c7c249fe71f2c16a3735de42a` passed 101/101 build steps and 42/42 focused tests. The live kernel contract passed all 37 checks and detected all 25 planted faults. A fresh four-card server matched the independent reference in all 11 Ultra and all 11 Micro streams, including cache hits. [Build and hardware record](current-build.json) · [Ultra streams](ultra-tp4-current.json) · [Micro streams](micro-tp4-current.json)

## Published pack branches after the checkpoint checker landed

All five builds below include the upstream FP8 geometry and Engram checker. Each pack passed the 40 sidecar pins, 30,840 expert projection records and all 32 Engram chunkings. Each four-card native server replayed 11 greedy requests covering fresh, shared and retained prefixes. Every token hash, output length and cache count matched the pack reference and its preceding native release.

| Pack | PR source | Native build | Fresh TP4 results |
|---|---|---|---|
| Ultra | [#6454 at b5988064de](https://github.com/supernovae/TensorFold/commit/b5988064def8b21e45e81ea5860c69c5d7c31ea0) | 101 steps, 40 tests | [11/11](ultra-pr-tp4.json) |
| Pro | [#6464 at ccf18ee9fb](https://github.com/supernovae/TensorFold/commit/ccf18ee9fb662e2091cd3de5e4cc3e041ae550bf) | 101 steps, 42 tests | [11/11](pro-pr-tp4.json) |
| Balanced | [#6470 at 29ca715f5a](https://github.com/supernovae/TensorFold/commit/29ca715f5a4c562c759507385c8c7374da505a42) | 101 steps, 42 tests | [11/11](balanced-pr-tp4.json) |
| Compact | [#6476 at e75552d236](https://github.com/supernovae/TensorFold/commit/e75552d236ccebc9580bbb82de790b64a6577518) | 101 steps, 42 tests | [11/11](compact-pr-tp4.json) |
| Micro | [#6479 at c6b0f2739a](https://github.com/supernovae/TensorFold/commit/c6b0f2739a7e1d7cea479d731c7161918e93e35a) | 101 steps, 42 tests | [11/11](micro-pr-tp4.json) |

The Ultra build also validated all 30,720 official FP8 expert matrices, their FP32 block-scale headers and all 32 Engram chunkings. Its device contract produced the following record.

```text
SUMMARY bmg-g31 0xe223 32 kernels: 32 pass gates 1-4, 0 fail, 0 known findings; 21 controls: 21 red as planted, 0 missed; 0 limit problems; gates 11384 ms, limits 0 ms
```

The later native MTP experiment uses the same tuned plain server as its control. [Embedded TFQ MTP on B70](../mtp/README.md)
