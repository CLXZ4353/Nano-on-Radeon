#!/bin/sh
# Compile every Vulkan kernel (src/vulkan/shaders/*.comp) to SPIR-V. Usage: tools/gen_spirv.sh [absolute out dir]
# (default src/vulkan/spv, which is committed; tests/backend.rs checks that it is up to date).
set -e
cd "$(dirname "$0")/../src/vulkan/shaders"
out=${1:-../spv}
mkdir -p "$out"
for f in *.comp; do glslc --target-env=vulkan1.3 -O -o "$out/${f%.comp}.spv" "$f"; done
# The kernels that use `double` again without it (`-DNO_FP64`, see common.glsl), for devices without shaderFloat64.
for n in nemo_prompt_read attn_merge ink_clip kv_store norm_gate qsa_pool quant_q8 quant_xq rms_norm rope_neox situ_q vit_rope; do
    glslc --target-env=vulkan1.3 -O -DNO_FP64 -o "$out/${n}_nofp64.spv" "$n.comp"
done
glslc --target-env=vulkan1.3 -O -DNEMO_FIXED -o "$out/nemo_gdp_fixed.spv" nemo_gdp.comp
glslc --target-env=vulkan1.3 -O -DNEMO_TQ2 -o "$out/nemo_tq2.spv" moe_gemv_f.comp
glslc --target-env=vulkan1.3 -O -DNEMO_RELU -o "$out/nemo_relu_h.spv" hadamard.comp
for n in nemo_kv nemo_attn nemo_scores nemo_attend; do
    glslc --target-env=vulkan1.3 -O -DNEMO_HALF -o "$out/${n}_half.spv" "$n.comp"
done
glslc --target-env=vulkan1.3 -O -DREDUCE -o "$out/nemo_reduce.spv" nemo_split.comp
glslc --target-env=vulkan1.3 -O -DKEYS=16 -o "$out/nemo_scores_chunk16.spv" nemo_scores_chunk.comp
glslc --target-env=vulkan1.3 -O -DNEMO_WAVE32 -o "$out/nemo_select_wave32.spv" nemo_select.comp
glslc --target-env=vulkan1.3 -O -DNEMO_WAVE32 -DSELECT_THREADS=1024 -o "$out/nemo_select_wide.spv" nemo_select.comp
