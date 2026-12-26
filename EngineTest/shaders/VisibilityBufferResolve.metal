#include <metal_stdlib>
using namespace metal;

// Debug resolve colors the cluster directly. The meshlet buffer has no instance map.
struct ClusterData {
    uint cluster_id;
    float3 center;
    float radius;
    uint primitive_count;
    uint vertex_offset;
    uint index_offset;
};

struct DrawConstants {
    float4x4 view_matrix;
    float4x4 proj_matrix;
    float4x4 world_matrix;
    uint view_width;
    uint view_height;
    uint meshlet_count;
    uint padding;
};

// Main compute shader entry point for visibility buffer resolve
kernel void ComputeMain(
    texture2d<uint> visibility_buffer [[texture(0)]],
    texture2d<float> depth_buffer [[texture(1)]],
    texture2d<float, access::write> output_color [[texture(2)]],
    constant DrawConstants& constants [[buffer(0)]],
    device const ClusterData* clusters [[buffer(1)]],
    uint2 global_id [[thread_position_in_grid]])
{
    uint2 texture_size(output_color.get_width(), output_color.get_height());
    if (global_id.x >= texture_size.x || global_id.y >= texture_size.y) {
        return;
    }

    // Read visibility buffer entry
    uint visibility_data = visibility_buffer.read(global_id).r;

    // Read depth
    float depth = depth_buffer.read(global_id).r;

    // Default background color (blue for debugging)
    float4 final_color = float4(0.0, 0.2, 0.4, 1.0);

    if (visibility_data != 0u && depth < 1.0) {
        uint cluster_id = visibility_data >> 8u;
        float cluster_color = float((cluster_id * 2654435761u) >> 24u) / 255.0;
        final_color = float4(cluster_color, 0.5, 1.0 - cluster_color, 1.0);

        // Add some depth-based shading
        float depth_shading = 1.0 - depth;
        final_color.rgb *= depth_shading;
    }

    // Write final color
    output_color.write(final_color, global_id);
}