#version 450 core

// T4.6.5 part 17.3 — Vulkan port of EngineTest/shaders/VisibilityBuffer.metal
// Fragment stage. Source fn is `main`; -e renames the SPIR-V entry point to
// `visibility_fragment_shader`.
// R32_UINT: 24-bit cluster-map index and one-based local triangle. Zero is clear.

#ifdef PRIMAL_SURFACE_MATERIAL
#extension GL_GOOGLE_include_directive : require
layout(location = 4) in vec2 uv;
layout(location = 5) flat in uint material_id;
layout(set = 0, binding = 9) readonly buffer MaterialBuffer {
    uint material_words[];
};
#define SURFACE_WORDS material_words
#include "WorldSurfaceMaterial.glsl"
#endif

layout(location = 0) in VSOut {
    vec4 position;
    float depth;
    flat uint cluster_id;
    flat uint primitive_id;
} IN;

layout(location = 0) out uint out_visibility;

void main() {
#ifdef PRIMAL_SURFACE_MATERIAL
    uint record = surfaceRecord(material_id);
    if (record != 0u) {
        uint base = material_id * 12u;
        vec2 scale = uintBitsToFloat(uvec2(material_words[base + 9u], material_words[base + 10u]));
        if (!surfaceCovered(record, uv * scale)) discard;
    }
#endif
    out_visibility = (IN.cluster_id << 8u) | (IN.primitive_id + 1u);
}
