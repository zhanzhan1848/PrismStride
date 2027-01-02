/**
 * @file ShadowDepth.metal
 * @brief Depth-only vertex pulling shader for shadow map rasterization.
 *
 * This shader renders visible clusters (produced by ShadowCulling.metal)
 * into a shadow depth map using vertex pulling. It reads the visible_cluster
 * list, looks up geometry data, and outputs transformed positions using the
 * light's view-projection matrix.
 *
 * Called via DrawIndirect with:
 *   - vertex_count = 126 * 3 (max triangles per cluster)
 *   - instance_count = visible_cluster_count
 *
 * No fragment shader needed (depth-only pass).
 */

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Struct definitions matching GlobalSDFVoxelization.metal
// ============================================================================

struct InstanceData {
    float4x4 world_matrix;
    float4x4 inverse_world_matrix;
    uint geometry_id;
    uint material_id;
    uint cluster_start;
    uint cluster_count;
    uint cluster_map_base;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    packed_float3 bounds_center;
    float bounds_radius;           // offset 172 — matches CPU InstanceData layout
    uint _pad_br[4];               // 16 bytes padding to reach 192 total
};

struct MeshletData {
    uint vertex_offset;
    uint triangle_offset;
    uint vertex_count;
    uint triangle_count;
    float cone_apex[3];
    float cone_axis[3];
    float cone_cutoff;
    float center[3];
    float radius;
    uint _pad;
};


// ============================================================================
// Uniforms
// ============================================================================

struct ShadowDepthUniforms {
    float light_view_projection[16];
    uint visible_cluster_count;
    uint padding[3];
};

// ============================================================================
// Vertex Shader
// ============================================================================

struct ShadowDepthVertexOut {
    float4 position [[position]];
};

vertex ShadowDepthVertexOut shadow_depth_vs(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],

    constant ShadowDepthUniforms& uniforms [[buffer(0)]],
    device const uint* visible_clusters [[buffer(1)]],
    device const InstanceData* instances [[buffer(3)]],
    device const MeshletData* meshlets [[buffer(4)]],
    device const uint* meshlet_vertex_indices [[buffer(5)]],
    device const uchar* meshlet_triangle_indices [[buffer(6)]],
    device const packed_float3* vertex_positions [[buffer(7)]]
) {
    ShadowDepthVertexOut out;

    // Decode triangle from vertexID
    uint triangle_index = vertexID / 3;
    uint vertex_in_triangle = vertexID % 3;

    // instanceID indexes into visible_clusters[] pairs (inst_idx, meshlet_idx).
    uint inst_idx = visible_clusters[instanceID * 2u + 0u];
    uint meshlet_idx = visible_clusters[instanceID * 2u + 1u];

    // Thread-local copy of instance data
    InstanceData inst = instances[inst_idx];

    // Thread-local copy of meshlet data
    MeshletData meshlet = meshlets[meshlet_idx];

    // Check triangle index bounds
    if (triangle_index >= meshlet.triangle_count) {
        // Out of bounds - output position behind camera
        out.position = float4(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    // Read meshlet triangle indices (uchar) → get 3 local vertex indices
    uint tri_offset = meshlet.triangle_offset + triangle_index * 3;
    uint local_vertex_idx = meshlet_triangle_indices[tri_offset + vertex_in_triangle];

    // Map local→global via meshlet_vertex_indices
    uint global_vertex_idx = meshlet_vertex_indices[meshlet.vertex_offset + local_vertex_idx];

    // Get local-space position
    float3 local_pos = float3(vertex_positions[global_vertex_idx]);

    // Reconstruct float4x4 manually to guarantee 100% correct packing
    float4x4 lightVP = float4x4(
        float4(uniforms.light_view_projection[0], uniforms.light_view_projection[1], uniforms.light_view_projection[2], uniforms.light_view_projection[3]),
        float4(uniforms.light_view_projection[4], uniforms.light_view_projection[5], uniforms.light_view_projection[6], uniforms.light_view_projection[7]),
        float4(uniforms.light_view_projection[8], uniforms.light_view_projection[9], uniforms.light_view_projection[10], uniforms.light_view_projection[11]),
        float4(uniforms.light_view_projection[12], uniforms.light_view_projection[13], uniforms.light_view_projection[14], uniforms.light_view_projection[15])
    );

    // Transform: local → world → light clip space
    float4 world_pos = inst.world_matrix * float4(local_pos, 1.0f);
    out.position = lightVP * world_pos;

    // Depth bias: push shadow map depth slightly farther from the light.
    // In Metal Z=[0,1] space, adding to Z makes depth larger (= farther from light).
    // This gives front-facing surfaces a margin in the shadow comparison,
    // preventing self-shadowing (shadow acne) without requiring back-face culling.
    out.position.z += 0.001;

    return out;
}

struct ShadowMaskVertexOut {
    float4 position [[position]];
    float2 uv;
    uint material_id [[flat]];
};

vertex ShadowMaskVertexOut shadow_mask_vs(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    constant ShadowDepthUniforms& uniforms [[buffer(0)]],
    device const uint* visible_clusters [[buffer(1)]],
    device const InstanceData* instances [[buffer(3)]],
    device const MeshletData* meshlets [[buffer(4)]],
    device const uint* meshlet_vertex_indices [[buffer(5)]],
    device const uchar* meshlet_triangle_indices [[buffer(6)]],
    device const packed_float3* vertex_positions [[buffer(7)]],
    device const uint* elements [[buffer(8)]]
) {
    ShadowMaskVertexOut out;
    out.uv = float2(0.0f);
    out.material_id = 0u;

    uint triangle_index = vertexID / 3u;
    uint vertex_in_triangle = vertexID % 3u;

    uint inst_idx = visible_clusters[instanceID * 2u + 0u];
    uint meshlet_idx = visible_clusters[instanceID * 2u + 1u];
    InstanceData inst = instances[inst_idx];
    MeshletData meshlet = meshlets[meshlet_idx];

    if (triangle_index >= meshlet.triangle_count) {
        out.position = float4(0.0f, 0.0f, 2.0f, 1.0f);
        return out;
    }

    uint tri_offset = meshlet.triangle_offset + triangle_index * 3u;
    uint local_vertex_idx = meshlet_triangle_indices[tri_offset + vertex_in_triangle];
    uint global_vertex_idx = meshlet_vertex_indices[meshlet.vertex_offset + local_vertex_idx];
    float3 local_pos = float3(vertex_positions[global_vertex_idx]);

    float4x4 lightVP = float4x4(
        float4(uniforms.light_view_projection[0], uniforms.light_view_projection[1], uniforms.light_view_projection[2], uniforms.light_view_projection[3]),
        float4(uniforms.light_view_projection[4], uniforms.light_view_projection[5], uniforms.light_view_projection[6], uniforms.light_view_projection[7]),
        float4(uniforms.light_view_projection[8], uniforms.light_view_projection[9], uniforms.light_view_projection[10], uniforms.light_view_projection[11]),
        float4(uniforms.light_view_projection[12], uniforms.light_view_projection[13], uniforms.light_view_projection[14], uniforms.light_view_projection[15])
    );

    float4 world_pos = inst.world_matrix * float4(local_pos, 1.0f);
    out.position = lightVP * world_pos;
    out.position.z += 0.001f;

    uint offset = global_vertex_idx * 6u + 4u;
    out.uv = float2(as_type<float>(elements[offset]), 1.0f - as_type<float>(elements[offset + 1u]));
    out.material_id = (inst.material_id == 0xFFFFFFFFu) ? 0u : inst.material_id;
    return out;
}

static inline uint smSurfaceRecord(device const uint* words, uint wordCount, uint id) {
    if (wordCount < 4u || words[wordCount - 4u] != 0x534d4154u || words[wordCount - 3u] != 1u ||
        id >= words[wordCount - 2u]) return 0u;
    uint index = words[wordCount - 1u] + 12u * id;
    return (index + 12u <= wordCount - 4u && (words[index] & 1u) != 0u) ? index : 0u;
}

static inline float4 smSurfaceTexel(device const uint* words, uint offset, int2 pixel, int2 size) {
    int2 p = (pixel % size + size) % size;
    uint packed = words[offset + uint(p.y * size.x + p.x)];
    return float4(
        float(packed & 0xffu) / 255.0f,
        float((packed >> 8u) & 0xffu) / 255.0f,
        float((packed >> 16u) & 0xffu) / 255.0f,
        float((packed >> 24u) & 0xffu) / 255.0f);
}

static inline float4 smSurfaceTexture(device const uint* words, uint field, float2 uv) {
    uint offset = words[field];
    int2 size = int2(words[field + 1u], words[field + 2u]);
    if (size.x == 0 || size.y == 0) return float4(1.0f);
    float2 pixel = fract(uv) * float2(size) - 0.5f;
    int2 p = int2(floor(pixel));
    float2 w = fract(pixel);
    return mix(mix(smSurfaceTexel(words, offset, p, size), smSurfaceTexel(words, offset, p + int2(1, 0), size), w.x),
               mix(smSurfaceTexel(words, offset, p + int2(0, 1), size), smSurfaceTexel(words, offset, p + int2(1, 1), size), w.x), w.y);
}

fragment void shadow_mask_fs(
    ShadowMaskVertexOut in [[stage_in]],
    constant ShadowDepthUniforms& uniforms [[buffer(0)]],
    device const uint* material_words [[buffer(9)]]
) {
    uint id = in.material_id;
    uint record = smSurfaceRecord(material_words, uniforms.padding[0], id);
    if (record != 0u && (material_words[record] & 2u) != 0u) {
        float2 scale = float2(as_type<float>(material_words[id * 12u + 9u]),
                              as_type<float>(material_words[id * 12u + 10u]));
        float alpha = as_type<float>(material_words[record + 4u]) * smSurfaceTexture(material_words, record + 9u, in.uv * scale).a;
        if (alpha < as_type<float>(material_words[record + 5u])) {
            discard_fragment();
        }
    }
}
