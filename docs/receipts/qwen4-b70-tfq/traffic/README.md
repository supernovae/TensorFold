# Qwen4 TFQ solo decode weight traffic on four PCIe B70s

The table gives the expected bytes on the busiest rank for one target token, assuming each selected matrix streams once from GDDR6 and the eight routed experts are chosen uniformly without replacement at each layer. It uses the actual header of every packed expert projection across all 40 layers. The shared expert is replicated. The time estimate uses 600 GB/s, the device's measured streaming-read throughput on this system.

| Pack | TP1 GB | TP1 ms | TP2 GB | TP2 ms | TP4 GB | TP4 ms |
|---|---:|---:|---:|---:|---:|---:|
| Ultra 4.50 | 4.703 | 7.84 | 3.909 | 6.52 | 3.512 | 5.85 |
| Pro 4.00 | 4.633 | 7.72 | 3.870 | 6.45 | 3.489 | 5.81 |
| Balanced 3.00 | 4.507 | 7.51 | 3.807 | 6.35 | 3.457 | 5.76 |
| Compact 2.50 | 4.436 | 7.39 | 3.768 | 6.28 | 3.433 | 5.72 |
| Micro 2.00 | 4.365 | 7.28 | 3.728 | 6.21 | 3.410 | 5.68 |

Each packed projection contributes its training-time weight payload, block scales and both calibration vectors. The selected dense traffic includes DeltaNet QKV, Z and output projections, the sparse-attention query, the attention and MoE hyperconnection input-mix down/up weights, and each rank's share of the vocabulary head. These dense tensors have identical stored shapes and sizes in the five packs. At TP4 they account for 3.27 GB of the rows above. The difference in this partial traffic from Ultra to Micro is about 0.10 GB per token at TP4. A pack's advertised bits per expert weight cannot predict an equal reduction in whole-model time.

The calculation excludes the remaining projections, KV and recurrent state, transfers, host Engram lookups, kernel launch and unpacking cost. The actual router can put unequal work on the four devices, and caching can change device-memory reads. These assumptions describe selected weight traffic rather than the end-to-end latency of a served request. [Inventory and per-rank values](selected-weight-traffic.json)

The standalone Level Zero probe used a checksummed, random 512 MiB input. At 256 workgroups the four devices sustained medians of 599.86, 600.21, 600.41 and 600.48 GB/s across 11 timed reads per device. The probe times one card at a time. [Measured bandwidth](stream-read.txt)

From the repository root, set `PACKS` to the directory containing the original release folders. The estimator reads only the tensor headers.

```sh
python3 tools/zig/qwen4_tfq_weight_traffic.py "$PACKS/Ultra-4.50" "$PACKS/Pro-4.00" \
  "$PACKS/Balanced-3.00" "$PACKS/Compact-2.50" "$PACKS/Micro-2.00"
```

To build the read probe using the project's Zig and Intel ocloc, use a temporary output directory. The four-card run uses the project's GPU guard.

```sh
repo="$PWD"
out=$(mktemp -d)
cp docs/receipts/qwen4-b70-tfq/traffic/memory-read.{cl,zig} "$out/"
(cd "$out" && ocloc compile -file memory-read.cl -device 0xe223 -options '-cl-std=CL2.0' \
  -output memory-read -output_no_suffix)
zig build-exe -O ReleaseFast -lc --dep ze -Mroot="$out/memory-read.zig" \
  --dep sys -Mze="$repo/zig/src/xpu/ze.zig" -Msys="$repo/zig/src/platform/sys.zig" \
  -femit-bin="$out/memory-read"
bash tools/zig/xpu_guard.sh 180 "$out/memory-read"
```
