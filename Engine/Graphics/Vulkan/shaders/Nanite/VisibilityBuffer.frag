#version 450 core

// T4.6.5 part 17.3 — Vulkan port of EngineTest/shaders/VisibilityBuffer.metal
// Fragment stage. Source fn is `main`; -e renames the SPIR-V entry point to
// `visibility_fragment_shader`.
// R32_UINT: 24-bit cluster-map index and one-based local triangle. Zero is clear.

layout(location = 0) in VSOut {
    vec4 position;
    float depth;
    flat uint cluster_id;
    flat uint primitive_id;
} IN;

layout(location = 0) out uint out_visibility;

void main() {
    out_visibility = (IN.cluster_id << 8u) | (IN.primitive_id + 1u);
}
