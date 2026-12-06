# Qwen4 FP8 DFlash2 on Arc Pro B70

Build the native XPU engine with the experimental Qwen4 FP8 reader enabled. Supply the target and causal BF16 drafter as local checkpoint directories. Pass the drafter with the --drafter option. Use --no-drafts for the plain target control.

The verifier takes up to 16 rows per forward. The shared scheduler budgets candidate rows within that limit, and the backend splits windows into sub-batches when needed. Four full eight-row windows use multiple forwards. Wider verification and peer drafting follow separately.

    zig build xpu-native -Doptimize=ReleaseFast -Dxpu-device=bmg \
      -Dngen-include="$NGEN_INCLUDE" -Dxpu-qwen4-fp8-experimental=true
    zig-out/xpu/bin/tensorfold-native serve "$TARGET" --drafter "$DRAFTER" \
      --tp 4 --parallel 4 --context 65536 --prompt-cache-gib 4 --host 127.0.0.1
