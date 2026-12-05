#!/usr/bin/env bash
# Compile the Qwen4 Vulkan serving images and independent TFQ6 probe images.
set -eu
output=${1:?pass an output directory}
compiler=${GLSLANG:-glslangValidator}
src=$(cd "$(dirname "$0")/../../zig/kernels/vulkan" && pwd)
mkdir -p "$output/serve" "$output/probe"

shader() {
    local image=$1 source=$2
    shift 2
    "$compiler" -V --target-env vulkan1.2 -S comp "-I$src" "$@" "$src/$source.comp" -o "$output/$image.spv"
}

for name in argreduce_chunk argreduce_combine finite_logits; do
    shader "serve/$name" "$name"
done
shader serve/dense qwen4_bf16_projection
for group in hc ple gdn qsa; do
    case $group in
        hc) parts=(sum norm mix activation writeback swiglu) ;;
        ple) parts=(gate conv) ;;
        gdn) parts=(prepare recurrence output) ;;
        qsa) parts=(prepare pool score select parts merge) ;;
    esac
    for part in "${parts[@]}"; do
        shader "serve/${group}_$part" "qwen4_$group" "-DQ4_${group^^}_${part^^}=1"
    done
done
shader serve/route qwen4_moe -DQWEN4_ROUTE=1
shader serve/mix qwen4_moe -DQWEN4_MIX=1
shader serve/expert_act qwen4_moe -DQWEN4_TFQ6_SWIGLU=1
shader serve/tfq6_prepare_bf16 tfq6_a8_prepare
shader serve/tfq6_prepare_f32 tfq6_a8_prepare -DACT_F32=1
shader serve/tfq6_project_f32 tfq6_a8_project
shader serve/tfq6_project_bf16 tfq6_a8_project -DOUT_BF16=1
for dtype in bf16 f32; do
    cp "$output/serve/tfq6_prepare_$dtype.spv" "$output/probe/prep-$dtype.spv"
    cp "$output/serve/tfq6_project_$dtype.spv" "$output/probe/project-$dtype.spv"
done
shader probe/prep-control tfq6_a8_prepare -DTFQ6_CONTROL_SKIP_SU=1
shader probe/project-control tfq6_a8_project -DTFQ6_CONTROL_SKIP_SV=1
