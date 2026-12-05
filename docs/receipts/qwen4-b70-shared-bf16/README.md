# Qwen4 FP8 shared gate/up on one Arc Pro B70

The released FP8 checkpoint stores the gate and up matrices of all 40 target shared experts in BF16. The TP2 and TP4 rank-local widths are 256 and 128. This probe runs the stock `fn_moe_sh_up_1` with null scale pointers and the actual first layer's rank-zero weights, using the kernel image built from `7a4d3d441`. It times repeated access to the same buffers on one card. The server traverses forty layers and has a different cache working set. [Discussion](https://github.com/ashhart/TensorFold/issues/6317#issuecomment-7439018183)

| Width | R1 | R2 | R4 | R7 | R16 |
|---|---:|---:|---:|---:|---:|
| 256 | 9.79 | 9.79 | 9.79 | 9.90 | 10.63 |
| 128 | 9.74 | 9.58 | 9.79 | 9.79 | 9.69 |

Each cell is the median, in microseconds per launch, of three warm runs on BMG G31 (0xe223). Each run uses ten blocks of 100 Level Zero event times per cell. The program checks for finite, nonzero output and records the CRC for a single input seed. Raw blocks' median ranges and output CRCs appear in [run 1](warm-1.txt), [run 2](warm-2.txt) and [run 3](warm-3.txt).

Set `PACK` to the local Qwen/Qwen4-35B-A3B-FP8 release at `4d35041fcd017a5608bd83bb65388757919d029c` and `IMAGE` to the absolute path of the built BMG `flashnext_fp8.bin`. The extractor verifies all 80 tensor headers and copies two layer-zero panels to the scratch directory. No weights are stored here.

```sh
repo="$PWD"
probe="$repo/docs/receipts/qwen4-b70-shared-bf16"
work=$(mktemp -d)
cp "$probe/probe.zig" "$work/"
(cd "$work" && python3 "$probe/weights.py" "$PACK")
ln -s "$IMAGE" "$work/flashnext_fp8.bin"
zig build-exe -O ReleaseFast -lc --dep ze -Mroot="$work/probe.zig" \
  --dep sys -Mze="$repo/zig/src/xpu/ze.zig" -Msys="$repo/zig/src/platform/sys.zig" \
  -femit-bin="$work/probe"
bash tools/zig/xpu_guard.sh 180 "$work/probe"
```
