# Reproduce the Intel Vulkan reference for Qwen4 TFQ

This diagnostic build starts at TensorFold release source `2a55485618e2`. The B70 projection probe covers all ten published TFP6 rates with two activation/output types, calibration controls and buffer guards. The diagnostic engine emits individual input and output token IDs. The production XPU branches do not use this code.

From the root of this checkout, provide Zig from `.zig-version`, Vulkan headers, GLSlang and the Intel Vulkan driver. `GLSLANG` optionally selects a compiler executable. Use an absolute path for the shader output directory.

```sh
out="$PWD/zig-out/qwen4-vulkan-reference"
bash tools/zig/build_qwen4_vulkan_reference.sh "$out"
zig build -Doptimize=ReleaseFast -Dvulkan=true \
  -Dqwen4-ultra-shaders="$out/serve" \
  vulkan-tfq6-host-test vulkan-tfq6-probe-build vulkan-qwen4-standalone-build
bash tools/zig/xpu_guard.sh 180 zig-out/bin/tf-vulkan-tfq6-probe "$out/probe"
```

If the headers are outside the system include path, pass `-Dvulkan-include=PATH` pointing to the directory containing `vulkan/` and `vk_video/`. The tokenizer directory is the `share/tensorfold/tokenizers/qwen4-ultra` directory in the TensorFold 1.3.10 release bundle. Supply the exact publisher checkpoint on disk and the original Ultra input fixture from the [XPU Ultra receipt](https://github.com/supernovae/TensorFold/blob/819a2dcbdb563c101d4266d178c4945fa00bf2ea/docs/receipts/qwen4-b70-tfq/ultra-vulkan-greedy.json).

```sh
bash tools/zig/xpu_guard.sh 1200 zig-out/bin/vulkan_tf serve "$pack" \
  --name tfq-reference --host 127.0.0.1 --port 18345 --device 0 \
  --qwen4-tokenizer "$tokenizer" --max-context 512 --budget-gib 32 2>"$out/server.log"
```

From a second terminal, set `checkpoint_revision` to `TensorFold/model@40-character-commit` for the pack being served. All six input-token hashes and all six generation lengths must match the original fixture. To reproduce from saved stderr, omit both `--base` and `--model` and supply a log containing exactly one run.

```sh
python3 tools/zig/capture_qwen4_vulkan_reference.py \
  --base http://127.0.0.1:18345 --model tfq-reference \
  --fixture "$ultra_fixture" --checkpoint "$checkpoint_revision" \
  --log "$out/server.log" --output "$out/greedy.json"
```

The rate extension reproduced all 88 greedy output token IDs across the original six Ultra release inputs. Capturing a different pack uses that pack's own generated tokens. Compare that fixture with the native HTTP server using the fixture option of the XPU benchmark.
