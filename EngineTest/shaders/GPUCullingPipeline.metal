#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Data Structures matching GPU memory layout
// ============================================================================

// RenderSceneSnapshot::InstanceData, 192 bytes; bounds at 160 and 176.
struct InstanceData {
    float4x4 world_matrix;                    // 64 bytes at offset 0
    float4x4 inverse_world_matrix;            // 64 bytes at offset 64
    uint geometry_id;                        // 4 bytes at offset 128
    uint material_id;                        // 4 bytes at offset 132
    uint cluster_start;                      // 4 bytes at offset 136
    uint cluster_count;                      // 4 bytes at offset 140
    uint cluster_map_base;                   // 4 bytes at offset 144
    uint meshlet_base;                      // 4 bytes at offset 148
    uint padding1;                           // 4 bytes at offset 152 (extra padding for 16-byte alignment)
    uint source_instance_index;               // 4 bytes at offset 156 (extra padding for alignment)
    packed_float3 bounds_center;             // 12 bytes at offset 160
    uint bounds_center_padding;              // 4 bytes at offset 172 (padding to match C++ 16-byte simd_float3)
    float bounds_radius;                     // 4 bytes at offset 176
    uint bounds_padding[2];                  // 8 bytes at offset 180
    uint bounds_padding2;                    // 4 bytes at offset 188 → Total 192 ✓
};

// Cluster Reference (16 bytes) - matches RenderSceneSnapshot::ClusterRef
struct ClusterRef {
    uint geometry_id;
    uint cluster_index;
    uint meshlet_id;      // NEW: Index into global meshlet array
    uint padding;
};

// Meshlet Data (64 bytes) - matches RHIMeshlet structure with Normal Cone
// 🔥 CRITICAL FIX: Match CPU-side RHIMeshlet layout EXACTLY (紧凑布局，无额外对齐)
// CPU RHIMeshlet使用 f32[3] 数组 (12 bytes)，不是 math::v3 (16 bytes)
struct MeshletData {
    uint vertex_offset;              // 4 bytes - offset 0
    uint triangle_offset;            // 4 bytes - offset 4
    uint vertex_count;               // 4 bytes - offset 8
    uint triangle_count;             // 4 bytes - offset 12

    // 🔥 FIX: CPU用 f32[3] (12 bytes)，不是 math::v3 (16 bytes)
    // 直接用数组访问，不需要packed_float3
    float cone_apex[3];              // 12 bytes - offset 16 (匹配CPU的 f32 cone_apex[3])
    float cone_axis[3];             // 12 bytes - offset 28 (匹配CPU的 f32 cone_axis[3])
    float cone_cutoff;               // 4 bytes - offset 40  (匹配CPU的 f32 cone_cutoff)
    float center[3];                 // 12 bytes - offset 44 (匹配CPU的 f32 center[3])
    float radius;                    // 4 bytes - offset 56  (匹配CPU的 f32 radius)
    uint padding;                    // 4 bytes - offset 60  (匹配CPU的 u32 padding)

    // Total: 64 bytes - 必须精确匹配 RHIMeshlet
};

// Bounding Sphere for culling
struct BoundingSphere {
    packed_float3 center;
    float radius;
};

// Culling Uniforms - camera and configuration data
// Using float4 for camera_position to match C++ v4 alignment
struct CullingUniforms {
    float4x4 view_matrix;
    float4x4 projection_matrix;
    float4x4 view_projection_matrix;
    float4 camera_position;  // Changed from float3 to float4 for alignment
    float near_plane;
    float far_plane;
    uint frame_index;
    uint enable_occlusion_culling;
    uint enable_lod_selection;
    uint enable_small_object_culling;
    float small_object_threshold;
    float lod_bias;
    uint max_lod_levels;
    uint instance_count;
    uint cluster_count;
    uint force_pass_all; // 🔥 DEBUG: Force all geometry to pass culling
    uint enable_debug_output; // 🔥 DEBUG: Enable debug output
    // 与 CPU CullingConstants（GPUCullingPipeline.h）尾部字段逐位对齐：
    uint total_meshlet_count;   // zero when the current geometry pair is unavailable
    float view_forward_sign;    // +1 = +Z forward（LH, MetalCamera），-1 = -Z forward（RH）
    uint global_cluster_base;   // Stage 6 converts validated local IDs to draw IDs.
    uint packed_batch;          // One invocation per row of the validated map.
    float clip_guard_x;
    float clip_guard_y;
};

// Intermediate visibility results (progressive filtering)
struct InstanceVisibility {
    uint is_visible;
    uint instance_index;
    uint lod_level;
    uint distance_rank;
};

struct ClusterVisibility {
    uint is_visible;
    uint cluster_index;
    uint instance_index;
    uint lod_level;
    uint frame_index;
    // 🔥 NEW: Add cluster bounds for HZB occlusion culling
    packed_float3 cluster_center;
    float cluster_radius;
    uint padding[3];
};
static_assert(sizeof(ClusterVisibility) == 12 * sizeof(uint), "cluster visibility stride");

// Cone-based frustum representation (more efficient for tile-based culling)
struct ConeFrustum {
    float3 cone_direction;  // Direction from camera through tile center
    float unit_radius;      // Radius of cone at unit distance
    float min_depth;        // Minimum depth for this tile
    float max_depth;        // Maximum depth for this tile
};

// Debug culling data structure
struct CullingDebugData {
    float view_space_z;           // Z value in view space
    float bounds_radius;          // Object bounding radius
    float distance_to_camera;     // Distance from camera
    uint is_visible;              // Visibility result
    uint instance_id;             // Instance identifier
    uint cluster_id;              // Cluster identifier
    uint culling_reason;          // Why it was culled (0=frustum, 1=distance, 2=none, 3=backface)
    uint culling_plane;           // 🔥 NEW: Which plane caused culling (0=left, 1=right, 2=bottom, 3=top, 4=near, 5=far, 0xFFFFFFFF=none)
    float plane_distances[6];     // 🔥 NEW: Distance to each frustum plane for debugging

    // 🔥 NEW: Backface culling specific data
    uint meshlet_id;              // Meshlet ID for backface culling
    float backface_cos_angle;     // Cosine of angle between view dir and cone axis
    float backface_cutoff;        // Cone cutoff value for debugging
    uint is_backface_culled;      // Whether backface culling was triggered (0=no, 1=yes)
};

// ============================================================================
// Helper Functions
// ============================================================================

// ============================================================================
// Constants
// ============================================================================
constant uint MAX_INSTANCES = 100000;
constant uint MAX_CLUSTERS = 1000000; // GPUCullingPipeline::FitsDispatch
constant uint MAX_DEBUG_ENTRIES = 1000;
constant uint STAGE1_DEBUG_OFFSET = 0;           // Stage 1 uses indices 0-499
constant uint STAGE4_DEBUG_OFFSET = 500;         // Stage 4 uses indices 500-999
constant uint STAGE_DEBUG_COUNT = 500;           // 500 entries per stage

// More efficient cone-based intersection test (based on CullLights.hlsl approach)
bool intersect_cone_frustum(BoundingSphere sphere, ConeFrustum cone_frustum) {
    // Depth range culling (faster rejection)
    // In view space (Metal): looking down -Z, near is closer to 0, far is more negative
    // Objects should be within [near, far] range
    float sphere_near = float3(sphere.center).z - sphere.radius;
    float sphere_far = float3(sphere.center).z + sphere.radius;

    // Convert cone_frustum depths to view space (cone_frustum.min_depth is near, max_depth is far)
    // In Metal view space: near ~ -0.1, far ~ -1000 (looking down -Z)
    float view_near = -cone_frustum.min_depth;  // Convert to view space
    float view_far = -cone_frustum.max_depth;   // Convert to view space

    // Check if sphere is completely outside the depth range
    if (sphere_near < view_far || sphere_far > view_near) {
        return false;
    }

    // Cone-based intersection test (more efficient than 6-plane test)
    // Project sphere center onto the cone's perpendicular direction
    float3 center_f3 = float3(sphere.center);
    float3 sphere_rejection = center_f3 - dot(center_f3, cone_frustum.cone_direction) * cone_frustum.cone_direction;
    float dist_sq = dot(sphere_rejection, sphere_rejection);

    // Calculate effective radius at the sphere's distance
    // Use absolute distance since we're looking down -Z axis in view space
    float distance_along_cone = abs(center_f3.z);
    
    // RELAXED CULLING: Increase effective radius significantly (e.g., 2.0x) to prevent edge flickering during camera movement
    float relaxed_multiplier = 2.0; 
    float effective_radius = distance_along_cone * cone_frustum.unit_radius + (sphere.radius * relaxed_multiplier);
    float radius_sq = effective_radius * effective_radius;

    return dist_sq <= radius_sq;
}

// Convert traditional frustum to cone representation for whole screen
ConeFrustum create_screen_cone_frustum(float4x4 projection_matrix, float near_plane, float far_plane) {
    ConeFrustum cone;
    cone.cone_direction = float3(0, 0, 1); // Looking down +Z axis in view space

    // Calculate the field of view from projection matrix
    float tan_half_fov_y = 1.0f / projection_matrix[1][1];
    float tan_half_fov_x = 1.0f / projection_matrix[0][0];
    float max_half_fov = max(tan_half_fov_x, tan_half_fov_y);

    // Unit radius is the radius of the cone at unit distance
    cone.unit_radius = max_half_fov;

    cone.min_depth = near_plane;
    cone.max_depth = far_plane;

    return cone;
}

// Calculate screen space size for small object culling
float calculate_screen_size(float3 world_position, float bounding_radius,
                           float3 camera_position, float4x4 projection_matrix) {
    float distance = length(world_position - camera_position);
    if (distance < 0.001) return 1.0; // Avoid division by zero

    float screen_size = bounding_radius / distance;

    // Adjust by field of view (approximate)
    float fov_factor = 2.0 * abs(projection_matrix[1][1]); // 2.0 * tan(fov/2)
    screen_size *= fov_factor;

    return screen_size;
}

// Select LOD level based on distance and screen space error
uint select_lod_level(float distance, float screen_space_error, float lod_bias, uint max_lod_levels) {
    float threshold = lod_bias;

    for (uint lod = 0; lod < max_lod_levels - 1; lod++) {
        if (screen_space_error < threshold) {
            return lod;
        }
        threshold *= 2.0; // Each LOD level allows 2x more error
    }

    return max_lod_levels - 1;
}

// ============================================================================
// Stage 0: Complete Buffer Reset (Clear all GPU buffers for fresh frame)
// ============================================================================

kernel void stage0_reset_all_buffers(
    device atomic_uint* visible_counter [[buffer(5)]],
    device atomic_uint* cluster_visibility_counter [[buffer(9)]], // NEW: Counter for cluster visibility
    device InstanceVisibility* instance_visibility [[buffer(1)]],
    device ClusterVisibility* cluster_visibility [[buffer(4)]],
    device uint* visible_cluster_list [[buffer(6)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]])
{
    uint idx = global_id.x;

    // Clear atomic counters (only first thread does this)
    if (idx == 0) {
        atomic_store_explicit(visible_counter, 0, memory_order_relaxed);
        atomic_store_explicit(cluster_visibility_counter, 0, memory_order_relaxed); // NEW: Reset cluster visibility counter
    }

    // Clear instance visibility buffer
    // Each thread handles one instance
    if (idx < uniforms.instance_count && idx < MAX_INSTANCES) {
        instance_visibility[idx].is_visible = 0;
        instance_visibility[idx].instance_index = 0;
        instance_visibility[idx].lod_level = 0;
        instance_visibility[idx].distance_rank = 0;
    }

    // Clear cluster visibility buffer (compact range: cluster_count)
    if (idx < uniforms.cluster_count && idx < MAX_CLUSTERS) {
        cluster_visibility[idx].is_visible = 0;
        cluster_visibility[idx].cluster_index = 0xFFFFFFFF; // Invalid cluster index
        cluster_visibility[idx].instance_index = 0;
        cluster_visibility[idx].lod_level = 0;
        cluster_visibility[idx].frame_index = 0xFFFFFFFF; // Invalid frame index to prevent stale data usage
    }

    // CRITICAL FIX: Ensure visible_cluster_list is properly cleared
    // This prevents stale data from being used in rendering
    if (idx < uniforms.cluster_count && idx < MAX_CLUSTERS) {
        visible_cluster_list[2*idx] = visible_cluster_list[2*idx+1] = 0; // Clear to 0, not 0xFFFFFFFF
    }
}

// ============================================================================
// Stage 1: Instance-Level Frustum Culling
// ============================================================================

kernel void stage1_instance_frustum_culling(
    device const InstanceData* instances [[buffer(0)]],
    device InstanceVisibility* instance_visibility [[buffer(1)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    device CullingDebugData* debug_buffer [[buffer(10)]],
    device atomic_uint* cluster_visibility_counter [[buffer(9)]], // Reuse cluster visibility counter as debug counter
    uint3 global_id [[thread_position_in_grid]])
{
    uint instance_id = global_id.x;

    if (instance_id >= uniforms.instance_count || instance_id >= MAX_INSTANCES) {
        return;
    }

    // 🔥 FIX: Re-enable frustum culling with CORRECTED implementation
    // Transform to view space for frustum testing
    float3 bounds_center = instances[instance_id].bounds_center;
    float bounds_radius = instances[instance_id].bounds_radius;
    float4 view_center_4 = uniforms.view_matrix * float4(bounds_center, 1.0);

    // [PassDebugView 排查] 统一两种相机 forward 约定：view_forward_sign=+1
    // （LH，MetalCamera::createLookToLH）时 view z 正值在前方；-1（RH，
    // CreateLookAtMatrix）时负值在前方。z' 恒为"前方为正"。
    float view_z = view_center_4.z * uniforms.view_forward_sign;

    // 🔥 CORRECTED: Basic near/far plane check considering object radius
    // z' > 0 = in front of camera（两种约定统一后）
    // Near plane culling: only cull if object's closest point is BEHIND the camera
    // Objects that cross the camera plane (partially in front) should still be visible
    if (view_z + bounds_radius < 0.0) {
        // Entire object is behind camera (farthest point is still behind camera)

        // 🔥 DEBUG: Record culled objects for debugging
        if (uniforms.enable_debug_output) {
            uint debug_idx = atomic_fetch_add_explicit(cluster_visibility_counter, 1, memory_order_relaxed);
            debug_idx = STAGE1_DEBUG_OFFSET + (debug_idx % STAGE_DEBUG_COUNT);

            if (debug_idx < MAX_DEBUG_ENTRIES) {
                float distance_to_camera = length(bounds_center - uniforms.camera_position.xyz);
                debug_buffer[debug_idx].view_space_z = view_center_4.z;
                debug_buffer[debug_idx].bounds_radius = bounds_radius;
                debug_buffer[debug_idx].distance_to_camera = distance_to_camera;
                debug_buffer[debug_idx].is_visible = 0;
                debug_buffer[debug_idx].instance_id = instance_id;
                debug_buffer[debug_idx].cluster_id = 0xFFFFFFFF;
                debug_buffer[debug_idx].culling_reason = 0; // Frustum
                debug_buffer[debug_idx].culling_plane = 4; // Near plane
                for (int p = 0; p < 6; p++) {
                    debug_buffer[debug_idx].plane_distances[p] = 0.0;
                }
            }
        }

        instance_visibility[instance_id].is_visible = 0;
        instance_visibility[instance_id].instance_index = instance_id;
        instance_visibility[instance_id].lod_level = 0;
        instance_visibility[instance_id].distance_rank = 0;
        return;
    }

    if (view_z > uniforms.far_plane + bounds_radius) {
        // Entire object is beyond far plane (center is further than far_plane + radius)

        // 🔥 DEBUG: Record culled objects for debugging
        if (uniforms.enable_debug_output) {
            uint debug_idx = atomic_fetch_add_explicit(cluster_visibility_counter, 1, memory_order_relaxed);
            debug_idx = STAGE1_DEBUG_OFFSET + (debug_idx % STAGE_DEBUG_COUNT);

            if (debug_idx < MAX_DEBUG_ENTRIES) {
                float distance_to_camera = length(bounds_center - uniforms.camera_position.xyz);
                debug_buffer[debug_idx].view_space_z = view_center_4.z;
                debug_buffer[debug_idx].bounds_radius = bounds_radius;
                debug_buffer[debug_idx].distance_to_camera = distance_to_camera;
                debug_buffer[debug_idx].is_visible = 0;
                debug_buffer[debug_idx].instance_id = instance_id;
                debug_buffer[debug_idx].cluster_id = 0xFFFFFFFF;
                debug_buffer[debug_idx].culling_reason = 0; // Frustum
                debug_buffer[debug_idx].culling_plane = 5; // Far plane
                for (int p = 0; p < 6; p++) {
                    debug_buffer[debug_idx].plane_distances[p] = 0.0;
                }
            }
        }

        instance_visibility[instance_id].is_visible = 0;
        instance_visibility[instance_id].instance_index = instance_id;
        instance_visibility[instance_id].lod_level = 0;
        instance_visibility[instance_id].distance_rank = 0;
        return;
    }

    // Match WGSL's conservative near/far test. World-space side planes
    // evaluated on view-space XY lose depth and reject visible instances.
    // The rasterizer clips the sides. HZB still runs on expanded clusters.
    // If we get here, object is visible
    instance_visibility[instance_id].is_visible = 1;
    instance_visibility[instance_id].instance_index = instance_id;
    instance_visibility[instance_id].lod_level = 0;
    float distance_z = max(0.0, view_z);
    instance_visibility[instance_id].distance_rank = (uint)(distance_z * 100.0);

    // 🔥 DEBUG: Record ALL instances (both visible and culled) for Stage 1 analysis
    if (uniforms.enable_debug_output) {
        // Get atomic counter index for Stage 1 debug data
        uint debug_idx = atomic_fetch_add_explicit(cluster_visibility_counter, 1, memory_order_relaxed);

        // Apply Stage 1 offset so it doesn't conflict with Stage 4
        debug_idx = STAGE1_DEBUG_OFFSET + (debug_idx % STAGE_DEBUG_COUNT);

        // Limit debug output to prevent buffer overflow
        if (debug_idx < MAX_DEBUG_ENTRIES) {
            // Calculate distance to camera using world space positions
            float distance_to_camera = length(bounds_center - uniforms.camera_position.xyz);

            // Write debug data for ALL objects (visible ones reach here, culled ones returned above)
            debug_buffer[debug_idx].view_space_z = view_center_4.z;
            debug_buffer[debug_idx].bounds_radius = bounds_radius;
            debug_buffer[debug_idx].distance_to_camera = distance_to_camera;
            debug_buffer[debug_idx].is_visible = 1; // Only visible objects reach this code
            debug_buffer[debug_idx].instance_id = instance_id;
            debug_buffer[debug_idx].cluster_id = 0xFFFFFFFF;
            debug_buffer[debug_idx].culling_reason = 2; // None (reached here = not culled)
            debug_buffer[debug_idx].culling_plane = 0xFFFFFFFF; // None

            for (int p = 0; p < 4; p++) debug_buffer[debug_idx].plane_distances[p] = 0.0f;
            debug_buffer[debug_idx].plane_distances[4] = view_z;
            debug_buffer[debug_idx].plane_distances[5] = uniforms.far_plane - view_z;
        }
    }
}

// ============================================================================
// Stage 2: Distance & Small Object Culling
// ============================================================================

kernel void stage2_distance_small_object_culling(
    device const InstanceData* instances [[buffer(0)]],
    device InstanceVisibility* instance_visibility [[buffer(1)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]])
{
    uint instance_id = global_id.x;

    if (instance_id >= uniforms.instance_count || instance_id >= MAX_INSTANCES) {
        return;
    }

    // Distance & Small Object Culling disabled in this debug version
    // Just copy visibility and set distance rank
    
    // Skip if already culled
    if (instance_visibility[instance_id].is_visible == 0) {
        return;
    }

    device const InstanceData& instance = instances[instance_id];

    // Transform bounds to view space for distance calculation
    float3 bounds_center = instance.bounds_center;
    float4 view_center_4 = uniforms.view_matrix * float4(bounds_center, 1.0);

    // Calculate distance rank for LOD selection (using view space Z, which is negative in Metal)
    instance_visibility[instance_id].distance_rank = (uint)(max(0.0, -view_center_4.z) * 10.0); // Quantize for sorting
}

// ============================================================================
// Stage 3: LOD Selection
// ============================================================================

kernel void stage3_lod_selection(
    device const InstanceData* instances [[buffer(0)]],
    device InstanceVisibility* instance_visibility [[buffer(1)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]])
{
    uint instance_id = global_id.x;

    if (instance_id >= uniforms.instance_count || instance_id >= MAX_INSTANCES) {
        return;
    }

    if (!uniforms.enable_lod_selection) {
        instance_visibility[instance_id].lod_level = 0;
        return;
    }

    // Skip if already culled
    if (instance_visibility[instance_id].is_visible == 0) {
        return;
    }

    device const InstanceData& instance = instances[instance_id];

    // Transform bounds to world space (bounds_center is already in world space)
    float3 bounds_center = instance.bounds_center;
    float3 world_center = bounds_center;

    // Calculate distance and screen space error
    float distance = length(world_center - uniforms.camera_position.xyz);
    float screen_space_error = 100.0 / max(distance, 0.001); // Simplified SSE

    // Select LOD level
    uint lod_level = select_lod_level(distance, screen_space_error,
                                     uniforms.lod_bias, uniforms.max_lod_levels);

    // CRITICAL: Ensure LOD level is valid to prevent out-of-bounds indexing later
    if (lod_level >= uniforms.max_lod_levels) {
        lod_level = uniforms.max_lod_levels - 1;
    }

    instance_visibility[instance_id].lod_level = lod_level;
}

// ============================================================================
// Stage 4: Cluster-Level Expansion & Culling
// ============================================================================

inline float4 magnitude_bound(float4x4 m, float4 p) {
    return abs(m[0])*p.x + abs(m[1])*p.y + abs(m[2])*p.z + abs(m[3])*p.w;
}

kernel void stage4_cluster_expansion(
    device const InstanceVisibility* instance_visibility [[buffer(1)]],
    device const InstanceData* instances [[buffer(0)]],
    device const MeshletData* meshlets [[buffer(11)]], // NEW: Global meshlet buffer for backface culling
    device ClusterVisibility* cluster_visibility [[buffer(4)]],
    device atomic_uint* cluster_visibility_counter [[buffer(9)]],
    device CullingDebugData* debug_buffer [[buffer(10)]], // Add debug buffer
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]])
{
    // A packed batch owns one slot per cluster. Rejected rows stay clear from
    // Stage 0 until the stable Stage 6 scan. Ordinary draws may lack a map.
    const bool batch = uniforms.packed_batch != 0;
    uint first_instance = 0;
    uint end_instance = min(uniforms.instance_count, MAX_INSTANCES);
    uint write_pos = 0;
    if (batch) {
        if (global_id.x >= uniforms.cluster_count) return;
        uint high = end_instance;
        while (first_instance + 1u < high) {
            uint mid = (first_instance + high) / 2u;
            if (instances[mid].cluster_start <= global_id.x) first_instance = mid;
            else high = mid;
        }
        end_instance = first_instance + 1u;
        write_pos = global_id.x;
    } else if (global_id.x != 0) {
        return;
    }

    const bool force_pass = uniforms.force_pass_all != 0;
    uint debug_write_pos = 0;
    for (uint instance_id = first_instance; instance_id < end_instance; instance_id++) {
        if (!force_pass && instance_visibility[instance_id].is_visible == 0) {
            continue;
        }

        device const InstanceData& instance = instances[instance_id];
        const uint lod_level = force_pass ? 0u : instance_visibility[instance_id].lod_level;
        const uint cluster_count = instance.cluster_count;
        const uint global_cluster_base = instance.cluster_map_base;
        if (global_cluster_base > uniforms.cluster_count ||
            cluster_count > uniforms.cluster_count - global_cluster_base) {
            continue;
        }

        const uint first = batch ? global_id.x : global_cluster_base;
        const uint end = batch ? global_id.x + 1u : global_cluster_base + cluster_count;
        for (uint flat_id = first; flat_id < end; flat_id++) {
            float3 cluster_world_center = float3(instance.bounds_center);
            float cluster_bounds_radius = instance.bounds_radius;
            bool cluster_visible = true;
            int cluster_culling_plane_idx = -1;
            uint actual_meshlet_id = 0xffffffffu;
            float backface_cos_angle_val = 0.0;
            float backface_cutoff_val = 0.0;

            const uint meshlet_id = instance.meshlet_base + (flat_id - global_cluster_base);
            if (uniforms.total_meshlet_count != 0u) {
                if (meshlet_id < uniforms.total_meshlet_count) {
                    actual_meshlet_id = meshlet_id;
                    const device MeshletData& meshlet = meshlets[meshlet_id];
                    const float3 center(meshlet.center[0], meshlet.center[1], meshlet.center[2]);
                    const float4 world_center = instance.world_matrix * float4(center, 1.0);
                    // Bound clip X, Y and W directly from the verified local
                    // radius, independent of the scale and handedness of W.
                    const float r = as_type<float>(meshlet.padding);
                    if (batch && !force_pass && uniforms.clip_guard_x > 0.0f && r > 0.0f) {
                        const float4 clip = uniforms.projection_matrix * (uniforms.view_matrix * world_center);
                        const float4x4 rows = transpose(uniforms.view_projection_matrix * instance.world_matrix);
                        // Match the WGSL bound before world/eye translation cancellation.
                        const float4 world_bound = magnitude_bound(instance.world_matrix, float4(abs(center) + r, 1.f));
                        const float4 view_bound = magnitude_bound(uniforms.view_matrix, world_bound);
                        const float4 error = (32.f / 8388608.f) * magnitude_bound(uniforms.projection_matrix, view_bound);
                        const float dw = r * length(rows[3].xyz) + error.w;
                        const float2 dxy = r * float2(length(rows[0].xyz), length(rows[1].xyz)) + error.xy;
                        const float2 guard(uniforms.clip_guard_x, uniforms.clip_guard_y);
                        if (clip.w > dw && any(abs(clip.xy) > guard * (clip.w + dw) + dxy)) continue;
                    }
                    cluster_world_center = world_center.xyz;
                    const float3 x = instance.world_matrix[0].xyz;
                    const float3 y = instance.world_matrix[1].xyz;
                    const float3 z = instance.world_matrix[2].xyz;
                    const float max_scale = sqrt(max(dot(x, x), max(dot(y, y), dot(z, z))));
                    cluster_bounds_radius = meshlet.radius * max_scale;
                }
            }

            // Match WGSL/HLSL. Projected side planes cannot be evaluated
            // against view-space XY with the depth discarded.
            const float4 view_center = uniforms.view_matrix * float4(cluster_world_center, 1.0);
            const float depth = view_center.z * uniforms.view_forward_sign;
            if (!force_pass && depth > uniforms.far_plane + cluster_bounds_radius) {
                cluster_visible = false;
                cluster_culling_plane_idx = 5;
            }

            // Draw uses CullMode::None for double-sided geometry. A normal
            // cone cannot reject its back faces before rasterization.
            if (!force_pass && uniforms.enable_debug_output) {
                if (actual_meshlet_id < uniforms.total_meshlet_count) {
                    const device MeshletData& meshlet = meshlets[actual_meshlet_id];
                    const float3 axis(meshlet.cone_axis[0], meshlet.cone_axis[1], meshlet.cone_axis[2]);
                    if (length(axis) > 0.001f) {
                        const float3 world_axis = normalize((instance.world_matrix * float4(axis, 0.0f)).xyz);
                        backface_cos_angle_val = dot(normalize(cluster_world_center - uniforms.camera_position.xyz), world_axis);
                    }
                    backface_cutoff_val = meshlet.cone_cutoff;
                }
                const uint culling_reason = cluster_visible ? 2u : 0u;

                // Write debug data for this cluster - use Stage 4 offset to avoid conflicts with Stage 1
                uint debug_idx = STAGE4_DEBUG_OFFSET + (debug_write_pos % STAGE_DEBUG_COUNT);

                if (debug_idx < MAX_DEBUG_ENTRIES) {
                    debug_buffer[debug_idx].view_space_z = view_center.z;
                    debug_buffer[debug_idx].bounds_radius = cluster_bounds_radius;
                    debug_buffer[debug_idx].distance_to_camera = abs(view_center.z);
                    debug_buffer[debug_idx].is_visible = cluster_visible ? 1 : 0; // 🔥 FIX: Use actual visibility
                    debug_buffer[debug_idx].instance_id = instance_id;
                    debug_buffer[debug_idx].cluster_id = flat_id;
                    debug_buffer[debug_idx].culling_reason = culling_reason;

                    // 🔥 FIX: Include frustum plane info for cluster-level frustum culling
                    debug_buffer[debug_idx].culling_plane = cluster_culling_plane_idx >= 0 ? cluster_culling_plane_idx : 0xFFFFFFFF;

                    // Only the far plane participates in Stage 4.
                    for (int p = 0; p < 5; p++) {
                        debug_buffer[debug_idx].plane_distances[p] = 0.0f;
                    }
                    debug_buffer[debug_idx].plane_distances[5] = uniforms.far_plane - depth;

                    debug_buffer[debug_idx].meshlet_id = actual_meshlet_id;
                    debug_buffer[debug_idx].backface_cos_angle = backface_cos_angle_val;
                    debug_buffer[debug_idx].backface_cutoff = backface_cutoff_val;
                    debug_buffer[debug_idx].is_backface_culled = 0;

                    debug_write_pos++;
                }
            }

            if (cluster_visible) {  // 🔥 FIX: Use actual culling result instead of hardcoded true
                if (write_pos >= uniforms.cluster_count || write_pos >= MAX_CLUSTERS) {
                    // Don't break here - let debug recording continue for remaining clusters
                    // Just skip writing to visibility buffer
                    continue;
                }

                // Mark as visible for now - occlusion culling can disable later if needed

                cluster_visibility[write_pos].is_visible = 1;
                cluster_visibility[write_pos].cluster_index = meshlet_id;
                cluster_visibility[write_pos].instance_index = batch ? instance.source_instance_index : instance_id;
                cluster_visibility[write_pos].lod_level = lod_level;
                cluster_visibility[write_pos].frame_index = uniforms.frame_index;
                cluster_visibility[write_pos].cluster_center = packed_float3(cluster_world_center);  // 🔥 NEW: Store cluster center
                cluster_visibility[write_pos].cluster_radius = cluster_bounds_radius; // 🔥 NEW: Store cluster radius

                write_pos++;
            }
        }
    }

    if (global_id.x == 0) {
        atomic_store_explicit(cluster_visibility_counter, batch ? uniforms.cluster_count : write_pos, memory_order_relaxed);
    }
}

// ============================================================================
// Stage 5: HZB occlusion culling
// ============================================================================

kernel void stage5_occlusion_culling(
    device ClusterVisibility* cluster_visibility [[buffer(4)]],
    texture2d<float, access::read> hzb_texture [[texture(8)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    device atomic_uint* cluster_visibility_counter [[buffer(9)]],
    uint3 global_id [[thread_position_in_grid]])
{
    const uint index = global_id.x;
    if (index >= atomic_load_explicit(cluster_visibility_counter, memory_order_relaxed) ||
        !uniforms.enable_occlusion_culling || !cluster_visibility[index].is_visible) return;

    const float3 center = float3(cluster_visibility[index].cluster_center);
    const float radius = cluster_visibility[index].cluster_radius;
    const float4 clip = uniforms.view_projection_matrix * float4(center, 1.0f);
    const float4x4 rows = transpose(uniforms.view_projection_matrix);
    const float3 rw = rows[3].xyz;
    const float minW = clip.w - radius * length(rw);
    if (!(radius > 0.0f && minW > 1e-5f)) return;

    // Bound the perspective divide over the sphere, keeping z and w correlated.
    const float3 ndc = clip.xyz / clip.w;
    const float3 extent = (radius / minW) * float3(
        length(rows[0].xyz - ndc.x * rw),
        length(rows[1].xyz - ndc.y * rw),
        length(rows[2].xyz - ndc.z * rw));
    const float nearest = ndc.z - extent.z - 1e-5f;
    if (!(nearest > 0.0f && nearest < 1.0f)) return;

    const float2 uv = ndc.xy * float2(0.5f, -0.5f) + 0.5f;
    const float2 uvMin = uv - extent.xy * 0.5f;
    const float2 uvMax = uv + extent.xy * 0.5f;
    if (!(all(uvMin >= 0.0f) && all(uvMax <= 1.0f))) return;

    // Include one pixel of raster jitter. Coarser min-depth mips cannot prove
    // full coverage, so keep large footprints and test smaller ones at mip 0.
    const uint2 dims(hzb_texture.get_width(), hzb_texture.get_height());
    const uint2 lo = uint2(max(floor(uvMin * float2(dims)) - 1.0f, 0.0f));
    const uint2 hi = min(uint2(ceil(uvMax * float2(dims))) + 1u, dims);
    const uint2 size = hi - lo;
    if (size.x * size.y > 2048u) return;

    const uint2 mid = min(uint2(uv * float2(dims)), dims - 1u);
    if (!(hzb_texture.read(mid, 0).r < nearest)) return;
    for (uint y = lo.y; y < hi.y; ++y)
        for (uint x = lo.x; x < hi.x; ++x)
            if (!(hzb_texture.read(uint2(x, y), 0).r < nearest)) return;

    cluster_visibility[index].is_visible = 0;
}

// ============================================================================
// Stage 6: Visible List Compaction
// ============================================================================

kernel void stage6_compact_visible_list(
    device const InstanceData* instances [[buffer(0)]],
    device const InstanceVisibility* instance_visibility [[buffer(1)]],
    device const ClusterVisibility* cluster_visibility [[buffer(4)]],
    device atomic_uint* visible_counter [[buffer(5)]],
    device uint* visible_cluster_list [[buffer(6)]],
    device atomic_uint* cluster_visibility_counter [[buffer(9)]], // Use the counter from Stage 4
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]])
{
    uint idx = global_id.x;
    
    // Get the total number of clusters produced by Stage 4
    uint total_clusters = atomic_load_explicit(cluster_visibility_counter, memory_order_relaxed);
    
    if (idx >= total_clusters || idx >= uniforms.cluster_count || idx >= MAX_CLUSTERS) {
        return;
    }

    // Check visibility conditions
    // Note: cluster_visibility buffer is already packed by Stage 4,
    // so we iterate over the first 'total_clusters' elements.
    bool is_visible = cluster_visibility[idx].is_visible != 0;

    // 🔥 CRITICAL FIX: Validate cluster index more carefully
    // 0 is a valid cluster index, 0xFFFFFFFF is invalid
    bool has_valid_index = cluster_visibility[idx].cluster_index != 0xFFFFFFFF;

    // Additional validation: ensure cluster_index is within reasonable bounds
    bool has_safe_index = uniforms.total_meshlet_count == 0 || cluster_visibility[idx].cluster_index < uniforms.total_meshlet_count;

    if (is_visible && has_valid_index && has_safe_index) {
        // Reserve space in the output list
        uint write_pos = atomic_fetch_add_explicit(visible_counter, 1, memory_order_relaxed);

        // Safety check to prevent buffer overflow
        if (write_pos < uniforms.cluster_count && write_pos < MAX_CLUSTERS) {
            visible_cluster_list[2*write_pos] = cluster_visibility[idx].instance_index;
            visible_cluster_list[2*write_pos+1] = cluster_visibility[idx].cluster_index;
        }
    }
}

// Mirrors the Vulkan entry. Exactly one 64-lane group owns the whole
// packed input. No lane can return before both prefix barriers.
kernel void stage6_compact_stable(
    device const ClusterVisibility* rows [[buffer(4)]],
    device atomic_uint* visible_counter [[buffer(5)]],
    device uint* visible_cluster_list [[buffer(6)]],
    device const atomic_uint* cluster_visibility_counter [[buffer(9)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint lane [[thread_index_in_threadgroup]])
{
    threadgroup uint offsets[64];
    uint total = min(atomic_load_explicit(cluster_visibility_counter, memory_order_relaxed),
                     min(uniforms.cluster_count, MAX_CLUSTERS));
    uint width = (total + 63u) / 64u;
    uint first = lane * width;
    uint limit = min(first + width, total);
    uint count = 0;
    for (uint i = first; i < limit; ++i) {
        if (rows[i].is_visible && rows[i].cluster_index < (uniforms.total_meshlet_count ? uniforms.total_meshlet_count : 0xffffffffu)) ++count;
    }
    offsets[lane] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint prefix = 0;
        for (uint j = 0; j < 64; ++j) {
            uint n = offsets[j];
            offsets[j] = prefix;
            prefix += n;
        }
        atomic_store_explicit(visible_counter, prefix, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dst = offsets[lane];
    for (uint i = first; i < limit; ++i) {
        uint id = rows[i].cluster_index;
        if (rows[i].is_visible && id < (uniforms.total_meshlet_count ? uniforms.total_meshlet_count : 0xffffffffu)) {
            visible_cluster_list[2*dst] = rows[i].instance_index;
            visible_cluster_list[2*dst+1] = id;
            ++dst;
        }
    }
}

// ============================================================================
// Stage 7: Build Indirect Commands
// ============================================================================

struct IndirectDrawCommand {
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};

kernel void stage7_build_indirect_commands(
    device const atomic_uint* visible_counter [[buffer(5)]],
    device const uint* visible_cluster_list [[buffer(6)]],
    device IndirectDrawCommand* indirect_commands [[buffer(7)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]])
{
    // Only first thread builds the command
    if (global_id.x != 0) {
        return;
    }

    // CRITICAL: Ensure we read the final value from Stage 6
    // Use memory_order_relaxed since host-side barriers handle synchronization
    uint visible_count = atomic_load_explicit(visible_counter, memory_order_relaxed);

    // Stage 6 emits one entry per visible cluster.
    IndirectDrawCommand cmd;
    cmd.vertex_count = 384;
    cmd.instance_count = min(visible_count, uniforms.cluster_count);
    cmd.first_vertex = 0;
    cmd.first_instance = 0;

    indirect_commands[0] = cmd;
}
