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
    uint meshlet_base;                       // 4 bytes at offset 148 (meta1.y)
    uint padding1;                           // 4 bytes at offset 152 (extra padding for 16-byte alignment)
    uint source_instance_index;               // 4 bytes at offset 156 (extra padding for alignment)
    packed_float3 bounds_center;             // 12 bytes at offset 160
    uint bounds_center_padding;              // 4 bytes at offset 172 (padding to match C++ 16-byte simd_float3)
    float bounds_radius;                     // 4 bytes at offset 176
    uint culling_flags;                      // 4 bytes at offset 180
    uint bounds_padding;                     // 4 bytes at offset 184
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
    uint reserved;
    uint total_meshlet_count;   // zero when the current geometry pair is unavailable
    float view_forward_sign;    // +1 = +Z forward（LH, MetalCamera），-1 = -Z forward（RH）
    uint b1_flags;              // Stage B1 bitmask: bit0=parallel, bit1=5-buckets, bit2=max-HZB
    uint hzb_dilation_px;       // Stage B1 motion dilation in half-res HZB pixels
    uint global_cluster_base;   // Stage 6 converts validated local IDs to draw IDs.
    uint packed_batch;          // One invocation per row of the validated map.
    float clip_guard_x;
    float clip_guard_y;
    uint pad[2];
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
    uint reserved;
    uint tri_bucket;
    uint culling_flags;
};
static_assert(sizeof(ClusterVisibility) == 12 * sizeof(uint), "cluster visibility stride");

// Frustum Planes for culling (traditional method)
struct FrustumPlanes {
    float4 planes[6]; // left, right, top, bottom, near, far
};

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
constant uint MAX_COMPACT_WORKGROUPS = 256u;
constant uint CULL_FLAG_PARALLEL_EXPAND      = 1u;
constant uint CULL_FLAG_DRAW_BUCKETS         = 2u;
constant uint INSTANCE_SKIP_HZB = 0x2u;
constant uint CULL_FLAG_CONSERVATIVE_MAX_HZB = 4u;
constant uint CULL_FLAG_MULTI_WG_COMPACT     = 8u;
constant uint MAX_DEBUG_ENTRIES = 1000;
constant uint STAGE1_DEBUG_OFFSET = 0;           // Stage 1 uses indices 0-499
constant uint STAGE4_DEBUG_OFFSET = 500;         // Stage 4 uses indices 500-999
constant uint STAGE_DEBUG_COUNT = 500;           // 500 entries per stage

float4 normalize_plane(float4 plane) {
    float3 normal = plane.xyz;
    float len = sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
    if (len > 1e-6f) {
        return float4(normal / len, plane.w / len);
    }
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

// Stage B1: True Gribb-Hartmann world-space frustum planes extracted from ROWS of VP
// for [0, 1] clip Z (valid for both LH +Z and RH -Z cameras).
FrustumPlanes extract_frustum_planes_gh(float4x4 vp) {
    float4 r0 = float4(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    float4 r1 = float4(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    float4 r2 = float4(vp[0].z, vp[1].z, vp[2].z, vp[3].z);
    float4 r3 = float4(vp[0].w, vp[1].w, vp[2].w, vp[3].w);
    FrustumPlanes frustum;
    frustum.planes[0] = normalize_plane(r3 + r0); // Left
    frustum.planes[1] = normalize_plane(r3 - r0); // Right
    frustum.planes[2] = normalize_plane(r3 + r1); // Bottom
    frustum.planes[3] = normalize_plane(r3 - r1); // Top
    frustum.planes[4] = normalize_plane(r2);      // Near
    frustum.planes[5] = normalize_plane(r3 - r2); // Far
    return frustum;
}

bool sphere_in_frustum_gh(float3 center, float radius, FrustumPlanes frustum) {
    for (uint i = 0u; i < 6u; ++i) {
        float4 p = frustum.planes[i];
        if (dot(p.xyz, p.xyz) > 0.25f) {
            if (dot(p.xyz, center) + p.w < -radius) {
                return false;
            }
        }
    }
    return true;
}

uint compute_tri_bucket(uint tri_count) {
    if (tri_count <= 8u)  return 0u;
    if (tri_count <= 16u) return 1u;
    if (tri_count <= 32u) return 2u;
    if (tri_count <= 64u) return 3u;
    return 4u;
}

// Extract frustum planes from view-projection matrix for WORLD-SPACE culling
// 🔥 FINAL ATTEMPT: Use traditional row-wise extraction without transpose
FrustumPlanes extract_frustum_planes(float4x4 view_projection_matrix) {
    FrustumPlanes frustum;

    // 🔥 BACK TO WORKING: Use column-based extraction that was working before
    float4x4 vp = view_projection_matrix;

    // Access columns directly
    float4 col0 = vp[0]; // First column
    float4 col1 = vp[1]; // Second column
    float4 col2 = vp[2]; // Third column
    float4 col3 = vp[3]; // Fourth column

    // Standard extraction without negation
    frustum.planes[0] = normalize_plane(col3 + col0); // Left
    frustum.planes[1] = normalize_plane(col3 - col0); // Right
    frustum.planes[2] = normalize_plane(col3 + col1); // Bottom
    frustum.planes[3] = normalize_plane(col3 - col1); // Top
    frustum.planes[4] = normalize_plane(col3 + col2); // Near
    frustum.planes[5] = normalize_plane(col3 - col2); // Far

    return frustum;
}

// Test sphere against frustum planes with proper tolerance
// 🔥 DEBUG VERSION: Returns which plane caused culling for debugging
int test_sphere_frustum_debug(BoundingSphere sphere, FrustumPlanes frustum, float debug_distances[6]) {
    // 🔥 FIX: Use depth-based relative tolerance
    // In view space, we care about Z depth for tolerance calculation
    float depth = abs(sphere.center.z); // Distance from camera in depth
    float relative_tolerance = max(0.5, depth * 0.02); // 2% of depth, minimum 0.5
    float effective_radius = sphere.radius + relative_tolerance;

    // Test all 6 planes with the corrected formulas
    for (int i = 0; i < 6; i++) {
        float4 plane = frustum.planes[i];

        // Skip invalid planes
        float3 normal = plane.xyz;
        float normal_length = length(normal);

        if (normal_length < 0.001) {
            debug_distances[i] = 0.0;
            continue;
        }

        // Calculate distance from sphere center to plane
        float distance = dot(float4(float3(sphere.center), 1.0), plane);
        debug_distances[i] = distance; // Store distance for debugging

        // 🔥 BACK TO ORIGINAL: Use standard culling logic
        // For outward-pointing planes: distance < -effective_radius means outside frustum
        if (distance < -effective_radius) {
            return i; // Return which plane caused culling
        }
    }

    return -1; // No culling
}

// Non-debug version for performance
bool test_sphere_frustum(BoundingSphere sphere, FrustumPlanes frustum) {
    // 🔥 FIX: Use depth-based relative tolerance
    float depth = abs(sphere.center.z); // Distance from camera in depth
    float relative_tolerance = max(0.5, depth * 0.02); // 2% of depth, minimum 0.5
    float effective_radius = sphere.radius + relative_tolerance;

    // Test all 6 planes with the corrected formulas
    for (int i = 0; i < 6; i++) {
        float4 plane = frustum.planes[i];

        // Skip invalid planes
        float3 normal = plane.xyz;
        float normal_length = length(normal);

        if (normal_length < 0.001) {
            continue;
        }

        // Calculate distance from sphere center to plane
        float distance = dot(float4(float3(sphere.center), 1.0), plane);

        // 🔥 BACK TO ORIGINAL: Use standard culling logic
        if (distance < -effective_radius) {
            return false;
        }
    }

    return true;
}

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

// Normal Cone backface culling test
// meshopt convention: cone_axis points along average face normal (outward)
// cone_cutoff = sin(half_angle) of normal cone
// Cull when dot(view_dir, cone_axis_world) >= cone_cutoff + radius/dist
bool is_backface_culled(
    const device MeshletData& meshlet,
    float3 meshlet_center_world,
    float3 camera_position_ws,
    float4x4 world_matrix,
    float meshlet_world_radius)
{
    // Transform cone_axis from local to world space (rotation only)
    float3 cone_axis_local = float3(meshlet.cone_axis[0], meshlet.cone_axis[1], meshlet.cone_axis[2]);
    float axis_len = length(cone_axis_local);
    if (axis_len < 0.001f) return false;
    float3 cone_axis_world = normalize((world_matrix * float4(cone_axis_local, 0.0f)).xyz);

    float3 view_dir = meshlet_center_world - camera_position_ws;
    float dist = length(view_dir);
    if (dist < 1e-6f) return false;
    view_dir /= dist;

    float dp = dot(view_dir, cone_axis_world);

    // Conservative: add radius/distance + safety margin
    float cutoff = meshlet.cone_cutoff + meshlet_world_radius / dist + 0.1f;

    return dp >= cutoff; // true = backfacing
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
        atomic_store_explicit(&visible_counter[0], 0, memory_order_relaxed);
        atomic_store_explicit(cluster_visibility_counter, 0, memory_order_relaxed);
        if ((uniforms.b1_flags & CULL_FLAG_DRAW_BUCKETS) != 0u) {
            for (uint b = 1u; b < 12u; ++b) {
                atomic_store_explicit(&visible_counter[b], 0, memory_order_relaxed);
            }
        }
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
        visible_cluster_list[idx * 2u + 0u] = 0;
        visible_cluster_list[idx * 2u + 1u] = 0;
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

    if ((uniforms.b1_flags & CULL_FLAG_PARALLEL_EXPAND) != 0u) {
        bool culled = false;
        if (uniforms.force_pass_all == 0u) {
            FrustumPlanes planes = extract_frustum_planes_gh(uniforms.view_projection_matrix);
            if (!sphere_in_frustum_gh(bounds_center, bounds_radius, planes)) {
                culled = true;
            }
        }
        instance_visibility[instance_id].is_visible = culled ? 0u : 1u;
        instance_visibility[instance_id].instance_index = instance_id;
        instance_visibility[instance_id].lod_level = 0u;
        instance_visibility[instance_id].distance_rank = culled ? 0u : uint(max(0.0f, view_z) * 100.0f);
        return;
    }

    // 🔥 FIX: Use very conservative tolerance to avoid false positives
    float conservative_tolerance = 2.0; // Fixed large tolerance for safety
    float effective_radius = bounds_radius + conservative_tolerance;

    // Extract view-space frustum planes
    FrustumPlanes view_frustum = extract_frustum_planes(uniforms.view_projection_matrix);

    // Test against side planes only (skip near/far as we already tested them)
    for (int i = 0; i < 4; i++) { // Only test Left, Right, Bottom, Top
        float4 plane = view_frustum.planes[i];
        float3 normal = plane.xyz;
        float normal_length = length(normal);

        if (normal_length < 0.001) continue;

        // 🔥 FIX: For side planes in view space, only use XY coordinates
        // Create a 3D point with Z=0 for side plane testing (since side planes are perpendicular to Z axis)
        float3 view_pos_xy_only = float3(view_center_4.xy, 0.0);
        float distance = dot(float4(view_pos_xy_only, 1.0), plane);

        // Conservative culling check - only cull if clearly outside
        if (distance < -effective_radius * 2.0) { // Extra safety factor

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
                    debug_buffer[debug_idx].culling_plane = i; // Which side plane caused culling

                    // Calculate all plane distances for debugging
                    for (int p = 0; p < 6; p++) {
                        float4 current_plane = view_frustum.planes[p];
                        if (p < 4) { // Side planes use XY only
                            float3 current_view_pos_xy = float3(view_center_4.xy, 0.0);
                            debug_buffer[debug_idx].plane_distances[p] = dot(float4(current_view_pos_xy, 1.0), current_plane);
                        } else { // Near/Far planes use full XYZ
                            debug_buffer[debug_idx].plane_distances[p] = dot(float4(view_center_4.xyz, 1.0), current_plane);
                        }
                    }
                }
            }

            instance_visibility[instance_id].is_visible = 0;
            instance_visibility[instance_id].instance_index = instance_id;
            instance_visibility[instance_id].lod_level = 0;
            instance_visibility[instance_id].distance_rank = 0;
            return;
        }
    }

    // If we get here, object is visible
    instance_visibility[instance_id].is_visible = 1;
    instance_visibility[instance_id].instance_index = instance_id;
    instance_visibility[instance_id].lod_level = 0;
    float distance_z = max(0.0, -view_center_4.z);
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

            // 🔥 DEBUG: Calculate plane distances for analysis even if not culled
            FrustumPlanes view_frustum = extract_frustum_planes(uniforms.view_projection_matrix);

            // Calculate distances to all 6 planes for debugging
            for (int p = 0; p < 6; p++) {
                float4 plane = view_frustum.planes[p];

                // For side planes, use XY only
                if (p < 4) { // Left, Right, Bottom, Top
                    float3 view_pos_xy_only = float3(view_center_4.xy, 0.0);
                    debug_buffer[debug_idx].plane_distances[p] = dot(float4(view_pos_xy_only, 1.0), plane);
                } else { // Near, Far
                    debug_buffer[debug_idx].plane_distances[p] = dot(float4(view_center_4.xyz, 1.0), plane);
                }
            }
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

static inline uint find_instance_for_cluster(device const InstanceData* instances,
                                             uint flat_id, uint inst_count) {
    uint lo = 0u;
    uint hi = inst_count;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        uint start = instances[mid].cluster_start;
        uint count = instances[mid].cluster_count;
        if (flat_id < start) {
            hi = mid;
        } else if (flat_id >= start + count) {
            lo = mid + 1u;
        } else {
            return mid;
        }
    }
    return 0xFFFFFFFFu;
}

inline float4 magnitude_bound(float4x4 m, float4 p) {
    return abs(m[0])*p.x + abs(m[1])*p.y + abs(m[2])*p.z + abs(m[3])*p.w;
}

kernel void stage4_cluster_expansion(
    device const InstanceVisibility* instance_visibility [[buffer(1)]],
    device const InstanceData* instances [[buffer(0)]],
    device const MeshletData* meshlets [[buffer(11)]], // Global meshlet buffer for backface culling
    device ClusterVisibility* cluster_visibility [[buffer(4)]],
    device atomic_uint* cluster_visibility_counter [[buffer(9)]],
    device CullingDebugData* debug_buffer [[buffer(10)]], // Add debug buffer
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]])
{
    if (uniforms.packed_batch != 0 || (uniforms.b1_flags & CULL_FLAG_PARALLEL_EXPAND) == 0) {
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
                    cluster_visibility[write_pos].tri_bucket = meshlet_id < uniforms.total_meshlet_count ?
                        compute_tri_bucket(meshlets[meshlet_id].triangle_count) : 4u;
                    cluster_visibility[write_pos].culling_flags = instance.culling_flags;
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
        return;
    }
    const bool force_pass = uniforms.force_pass_all != 0;

    // Stage B1: Parallel 1-thread-per-cluster culling + bucket tagging (zero cluster_map).
    if ((uniforms.b1_flags & CULL_FLAG_PARALLEL_EXPAND) != 0u) {
        const uint flat_id = global_id.x;
        if (flat_id == 0u) {
            atomic_store_explicit(cluster_visibility_counter, uniforms.cluster_count, memory_order_relaxed);
        }
        if (flat_id >= uniforms.cluster_count || flat_id >= MAX_CLUSTERS) {
            return;
        }
        if (uniforms.total_meshlet_count == 0u) {
            cluster_visibility[flat_id].is_visible = 0u;
            return;
        }

        const uint capped_insts = min(uniforms.instance_count, MAX_INSTANCES);
        const uint instance_id = find_instance_for_cluster(instances, flat_id, capped_insts);
        if (instance_id >= capped_insts) {
            cluster_visibility[flat_id].is_visible = 0u;
            return;
        }
        device const InstanceData& instance = instances[instance_id];
        const uint meshlet_idx = instance.meshlet_base + (flat_id - instance.cluster_start);
        if (meshlet_idx >= uniforms.total_meshlet_count) {
            cluster_visibility[flat_id].is_visible = 0u;
            return;
        }

        uint lod_level = 0u;
        if (!force_pass) {
            if (instance_visibility[instance_id].is_visible == 0u) {
                cluster_visibility[flat_id].is_visible = 0u;
                return;
            }
            lod_level = instance_visibility[instance_id].lod_level;
        }

        device const MeshletData& meshlet = meshlets[meshlet_idx];
        const float3 local_center(meshlet.center[0], meshlet.center[1], meshlet.center[2]);
        const float3 world_center = (instance.world_matrix * float4(local_center, 1.0f)).xyz;
        const float3 x = instance.world_matrix[0].xyz;
        const float3 y = instance.world_matrix[1].xyz;
        const float3 z = instance.world_matrix[2].xyz;
        const float max_scale = sqrt(max(dot(x, x), max(dot(y, y), dot(z, z))));
        const float world_radius = meshlet.radius * max_scale;

        if (!force_pass) {
            const float4 view_center = uniforms.view_matrix * float4(world_center, 1.0f);
            if (view_center.z * uniforms.view_forward_sign > uniforms.far_plane + world_radius) {
                cluster_visibility[flat_id].is_visible = 0u;
                return;
            }
            FrustumPlanes planes = extract_frustum_planes_gh(uniforms.view_projection_matrix);
            if (!sphere_in_frustum_gh(world_center, world_radius, planes)) {
                cluster_visibility[flat_id].is_visible = 0u;
                return;
            }
            // Normal cone backface cull only for valid non-mirrored single-sided cones.
            const float det3 = dot(cross(x, y), z);
            if (det3 > 0.0f && meshlet.radius > 0.01f && meshlet.cone_cutoff < 0.99f) {
                if (is_backface_culled(meshlet, world_center, uniforms.camera_position.xyz,
                                       instance.world_matrix, world_radius)) {
                    cluster_visibility[flat_id].is_visible = 0u;
                    return;
                }
            }
        }

        cluster_visibility[flat_id].is_visible = 1u;
        cluster_visibility[flat_id].cluster_index = meshlet_idx;
        cluster_visibility[flat_id].culling_flags = instance.culling_flags;
        cluster_visibility[flat_id].instance_index = instance_id;
        cluster_visibility[flat_id].lod_level = lod_level;
        cluster_visibility[flat_id].frame_index = uniforms.frame_index;
        cluster_visibility[flat_id].cluster_center = world_center;
        cluster_visibility[flat_id].cluster_radius = world_radius;
        cluster_visibility[flat_id].tri_bucket = compute_tri_bucket(meshlet.triangle_count);
        return;
    }

}

// Stage 5: Occlusion Culling (HZB) - Basic Implementation
// ============================================================================

// HZB occlusion culling helper function
bool is_occluded_by_hzb_basic(
    float3 cluster_center,
    float cluster_radius,
    float4x4 view_projection_matrix,
    texture2d<float> hzb_texture,
    constant CullingUniforms& uniforms)
{
    // Transform cluster center to screen space
    float4 clip_pos = view_projection_matrix * float4(cluster_center, 1.0);

    // Check if cluster is behind camera
    if (clip_pos.w <= 0.0) {
        return false; // Behind camera, assume visible (conservative)
    }

    // Perspective divide to get NDC coordinates
    float2 ndc = clip_pos.xy / clip_pos.w;

    // Convert NDC to texture coordinates [0, 1]
    float2 texture_coords = float2(ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5);

    // Check if texture coordinates are valid
    if (texture_coords.x < 0.0 || texture_coords.x > 1.0 ||
        texture_coords.y < 0.0 || texture_coords.y > 1.0) {
        return false; // Outside screen bounds, assume visible
    }

    // Get texture dimensions
    uint width = hzb_texture.get_width(0);  // Base mip level
    uint height = hzb_texture.get_height(0);

    // Convert to pixel coordinates
    uint2 pixel_pos = uint2(texture_coords.x * width, texture_coords.y * height);

    // Sample HZB texture (mip level 0 for now - can be optimized with higher mips)
    float hzb_depth = hzb_texture.read(pixel_pos, 0).r;

    // Calculate cluster depth in screen space
    // In clip space, z is in [-1, 1] for OpenGL, [0, 1] for Vulkan/Metal
    float cluster_depth = clip_pos.z / clip_pos.w;

    // Conservative occlusion test
    // If HZB depth is significantly closer than cluster depth, cluster is occluded
    // Use a small bias to avoid false positives due to numerical precision
    float depth_bias = 0.001;

    // HZB stores MAX depth, so if HZB depth < cluster depth - bias, cluster is behind something
    return hzb_depth < (cluster_depth - depth_bias);
}

// Advanced HZB occlusion culling with mip level selection
bool is_occluded_by_hzb_advanced(
    float3 cluster_center,
    float cluster_radius,
    float4x4 view_projection_matrix,
    texture2d<float> hzb_texture,
    constant CullingUniforms& uniforms)
{
    // Transform cluster center to screen space
    float4 clip_pos = view_projection_matrix * float4(cluster_center, 1.0);

    // Check if cluster is behind camera
    if (clip_pos.w <= 0.0) {
        return false; // Behind camera, assume visible (conservative)
    }

    // Perspective divide to get NDC coordinates
    float2 ndc = clip_pos.xy / clip_pos.w;

    // Convert NDC to texture coordinates [0, 1]
    float2 texture_coords = float2(ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5);

    // Check if texture coordinates are valid
    if (texture_coords.x < 0.0 || texture_coords.x > 1.0 ||
        texture_coords.y < 0.0 || texture_coords.y > 1.0) {
        return false; // Outside screen bounds, assume visible
    }

    // Calculate screen-space radius to determine appropriate mip level
    // Approximate screen-space diameter
    float screen_space_radius = cluster_radius / clip_pos.w;

    // Select mip level based on screen-space size
    // Larger objects use lower mips (higher resolution), smaller objects use higher mips
    uint max_mips = hzb_texture.get_num_mip_levels();
    uint selected_mip = 0;

    // Simple mip level selection: log2 of screen size
    if (screen_space_radius < 0.01) {
        selected_mip = min(max_mips - 1, uint(4));  // Small objects -> high mip
    } else if (screen_space_radius < 0.05) {
        selected_mip = min(max_mips - 1, uint(3));
    } else if (screen_space_radius < 0.1) {
        selected_mip = min(max_mips - 1, uint(2));
    } else if (screen_space_radius < 0.2) {
        selected_mip = min(max_mips - 1, uint(1));
    } else {
        selected_mip = 0;  // Large objects -> base mip
    }

    // Get texture dimensions for selected mip level
    uint mip_width = hzb_texture.get_width(selected_mip);
    uint mip_height = hzb_texture.get_height(selected_mip);

    // Convert to pixel coordinates at selected mip level
    uint2 pixel_pos = uint2(texture_coords.x * mip_width, texture_coords.y * mip_height);

    // Sample HZB texture at selected mip level
    float hzb_depth = hzb_texture.read(pixel_pos, selected_mip).r;

    // Calculate cluster depth in screen space
    float cluster_depth = clip_pos.z / clip_pos.w;

    // Conservative occlusion test with adaptive bias
    // Use larger bias for higher mips (coarser depth values)
    float adaptive_bias = 0.001 + (selected_mip * 0.0005);

    return hzb_depth < (cluster_depth - adaptive_bias);
}

kernel void stage5_occlusion_culling(
    device ClusterVisibility* cluster_visibility [[buffer(4)]],  // Removed const to allow modification
    texture2d<float> hzb_texture [[texture(8)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    device atomic_uint* cluster_visibility_counter [[buffer(9)]], // For debug stats
    uint3 global_id [[thread_position_in_grid]])
{
    uint cluster_idx = global_id.x;

    if (cluster_idx >= uniforms.cluster_count || cluster_idx >= MAX_CLUSTERS) { // Safety limit
        return;
    }

    // Skip if already culled or occlusion culling disabled
    if (cluster_visibility[cluster_idx].is_visible == 0 || !uniforms.enable_occlusion_culling ||
        (cluster_visibility[cluster_idx].culling_flags & INSTANCE_SKIP_HZB) != 0u) {
        return;
    }

    // 🔥 CONSERVATIVE HZB OCCLUSION CULLING - Prevents false positives and flickering
    // This implementation is much more conservative to avoid visual artifacts

    // Transform cluster center to screen space
    float3 cluster_center = float3(cluster_visibility[cluster_idx].cluster_center);
    float cluster_radius = cluster_visibility[cluster_idx].cluster_radius;

    // Stage B1: Conservative 8-corner sphere-AABB vs half-res MAX-HZB 2x2 test.
    if ((uniforms.b1_flags & CULL_FLAG_CONSERVATIVE_MAX_HZB) != 0u) {
        const float3 view_center = (uniforms.view_matrix * float4(cluster_center, 1.0f)).xyz;
        const float z_fwd = view_center.z * uniforms.view_forward_sign;
        if (z_fwd - cluster_radius <= max(uniforms.near_plane, 1e-4f)) {
            return;
        }

        float2 ndc_min = float2(1e30f);
        float2 ndc_max = float2(-1e30f);
        float min_depth = 1.0f;
        for (uint corner = 0u; corner < 8u; ++corner) {
            const float sx = (corner & 1u) ? cluster_radius : -cluster_radius;
            const float sy = (corner & 2u) ? cluster_radius : -cluster_radius;
            const float sz = (corner & 4u) ? cluster_radius : -cluster_radius;
            const float4 c = uniforms.projection_matrix * float4(view_center + float3(sx, sy, sz), 1.0f);
            if (c.w <= 1e-5f) {
                return;
            }
            const float inv_w = 1.0f / c.w;
            const float3 ndc_c = c.xyz * inv_w;
            ndc_min = min(ndc_min, ndc_c.xy);
            ndc_max = max(ndc_max, ndc_c.xy);
            min_depth = min(min_depth, ndc_c.z);
        }

        // Metal framebuffer has top-left origin: NDC +Y -> UV 0, NDC -Y -> UV 1.
        float2 uv_min = float2(ndc_min.x * 0.5f + 0.5f, 0.5f - ndc_max.y * 0.5f);
        float2 uv_max = float2(ndc_max.x * 0.5f + 0.5f, 0.5f - ndc_min.y * 0.5f);
        if (uv_max.x < 0.0f || uv_min.x > 1.0f || uv_max.y < 0.0f || uv_min.y > 1.0f) {
            return;
        }
        uv_min = clamp(uv_min, float2(0.0f), float2(1.0f));
        uv_max = clamp(uv_max, float2(0.0f), float2(1.0f));

        const uint num_mips = hzb_texture.get_num_mip_levels();
        if (num_mips == 0u) return;
        const uint max_mip = num_mips - 1u;
        const float2 hzb0_dims = float2(hzb_texture.get_width(0), hzb_texture.get_height(0));
        const float dil = float(uniforms.hzb_dilation_px);
        const float2 px_min = max(float2(0.0f), floor(uv_min * hzb0_dims) - float2(dil));
        const float2 px_max = min(hzb0_dims - float2(1.0f), floor(uv_max * hzb0_dims) + float2(dil));
        uv_min = px_min / hzb0_dims;
        uv_max = (px_max + float2(0.999f)) / hzb0_dims;

        const float span = max(px_max.x - px_min.x + 1.0f, px_max.y - px_min.y + 1.0f);
        uint mip = (span > 1.0f) ? uint(floor(log2(span - 1.0f))) : 0u;
        mip = min(mip, max_mip);

        uint2 mip_dims = uint2(hzb_texture.get_width(mip), hzb_texture.get_height(mip));
        uint2 t_max_lim = uint2(mip_dims.x > 0u ? mip_dims.x - 1u : 0u,
                                mip_dims.y > 0u ? mip_dims.y - 1u : 0u);
        uint2 t_min = min(uint2(floor(uv_min * float2(mip_dims))), t_max_lim);
        uint2 t_max = min(uint2(floor(uv_max * float2(mip_dims))), t_max_lim);

        if ((t_max.x - t_min.x > 1u || t_max.y - t_min.y > 1u) && mip < max_mip) {
            mip += 1u;
            mip_dims = uint2(hzb_texture.get_width(mip), hzb_texture.get_height(mip));
            t_max_lim = uint2(mip_dims.x > 0u ? mip_dims.x - 1u : 0u,
                              mip_dims.y > 0u ? mip_dims.y - 1u : 0u);
            t_min = min(uint2(floor(uv_min * float2(mip_dims))), t_max_lim);
            t_max = min(uint2(floor(uv_max * float2(mip_dims))), t_max_lim);
        }
        if (t_max.x - t_min.x > 1u || t_max.y - t_min.y > 1u) {
            return;
        }

        const float d00 = hzb_texture.read(uint2(t_min.x, t_min.y), mip).r;
        const float d10 = hzb_texture.read(uint2(t_max.x, t_min.y), mip).r;
        const float d01 = hzb_texture.read(uint2(t_min.x, t_max.y), mip).r;
        const float d11 = hzb_texture.read(uint2(t_max.x, t_max.y), mip).r;
        const float max_hzb = max(max(d00, d10), max(d01, d11));

        if (min_depth > max_hzb + 1e-5f) {
            cluster_visibility[cluster_idx].is_visible = 0u;
        }
        return;
    }

    float4 clip_pos = uniforms.view_projection_matrix * float4(cluster_center, 1.0);

    // Check if cluster is behind camera
    if (clip_pos.w <= 0.0) {
        return; // Behind camera, assume visible (conservative)
    }

    // Perspective divide to get NDC coordinates
    float2 ndc = clip_pos.xy / clip_pos.w;

    // Convert NDC to texture coordinates [0, 1]
    float2 texture_coords = float2(ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5);

    // Check if cluster is outside screen bounds
    if (texture_coords.x < 0.0 || texture_coords.x > 1.0 ||
        texture_coords.y < 0.0 || texture_coords.y > 1.0) {
        return; // Outside screen bounds, assume visible (conservative)
    }

    // 🔥 CONSERVATIVE FILTER 1: Screen space size threshold
    // Only perform HZB testing on clusters that occupy sufficient screen space
    float screen_space_radius = cluster_radius / clip_pos.w;
    const float min_screen_space_threshold = 0.08;  // 8% of screen width

    if (screen_space_radius < min_screen_space_threshold) {
        return; // Skip HZB for small clusters - they're too prone to false positives
    }

    // 🔥 SMART HZB MIPMAP SELECTION - Prevent near-camera false occlusion
    // When camera is close to geometry, use higher resolution HZB (lower mip levels)
    // When camera is far, can use lower resolution HZB (higher mip levels)

    float camera_distance = length(cluster_center - uniforms.camera_position.xyz);

    // Dynamic mip level selection based on camera distance
    // Close objects = low mip level (high res), Far objects = high mip level (low res)
    uint selected_mip = 0;
    if (camera_distance < 5.0) {
        selected_mip = 0;  // Very close - use highest resolution
    } else if (camera_distance < 15.0) {
        selected_mip = 1;  // Close range - high resolution
    } else if (camera_distance < 30.0) {
        selected_mip = 2;  // Medium range - medium resolution
    } else {
        selected_mip = 3;  // Far range - can use lower resolution
    }

    // Safety check: don't exceed available mip levels
    uint max_mips = hzb_texture.get_num_mip_levels();
    selected_mip = min(selected_mip, max_mips - 1);

    // Get texture dimensions for selected mip level
    uint width = hzb_texture.get_width(selected_mip);
    uint height = hzb_texture.get_height(selected_mip);

    // Convert to pixel coordinates at selected mip level
    uint2 pixel_pos = uint2(texture_coords.x * width, texture_coords.y * height);

    // Sample HZB texture at selected mip level
    float hzb_depth = hzb_texture.read(pixel_pos, selected_mip).r;

    // Calculate cluster depth in screen space
    float cluster_depth = clip_pos.z / clip_pos.w;

    // 🔥 DYNAMIC CONSERVATIVE BIAS - Adjust based on distance and mip level
    // Near objects need more conservative bias to prevent false occlusion
    // Far objects can use less conservative bias for better culling
    float distance_conservative_factor = 1.0;
    if (camera_distance < 10.0) {
        distance_conservative_factor = 2.0;  // Near objects: extra conservative
    } else if (camera_distance < 25.0) {
        distance_conservative_factor = 1.5;  // Mid range: moderately conservative
    } else {
        distance_conservative_factor = 1.0;  // Far objects: normal conservativeness
    }

    // Also adjust bias based on mip level (higher mip = more conservative due to lower precision)
    float mip_conservative_factor = 1.0 + (selected_mip * 0.2);

    // 🔥 CONSERVATIVE FILTER 2: Ultra-conservative depth bias
    // Use much larger bias to prevent false occlusion
    float base_conservative_bias = 0.02;  // 20x larger than original
    float radius_based_bias = cluster_radius * 0.15;  // Scale with cluster size

    // Apply dynamic conservative factors
    float total_conservative_bias = base_conservative_bias * distance_conservative_factor * mip_conservative_factor;
    total_conservative_bias += radius_based_bias;

    bool occluded = hzb_depth < (cluster_depth - total_conservative_bias);

    if (occluded) {
        // 🔥 ADDITIONAL CONSERVATIVE CHECK: Only cull if definitely occluded
        // This extra check helps prevent flickering in borderline cases
        float depth_difference = cluster_depth - hzb_depth;

        // 🔥 SPECIAL HANDLING FOR NEAR-CAMERA WALLS
        // When camera is very close to geometry, be extra conservative
        float dynamic_min_occlusion = 0.1;  // Default minimum depth difference
        if (camera_distance < 8.0) {
            dynamic_min_occlusion = 0.3;  // Near camera: require 3x larger depth difference
        } else if (camera_distance < 20.0) {
            dynamic_min_occlusion = 0.2;  // Mid range: require 2x larger depth difference
        }

        // Require significant depth difference to consider occlusion
        if (depth_difference > dynamic_min_occlusion) {
            // 🔥 FINAL SAFETY CHECK: For very close objects, verify HZB reliability
            if (camera_distance < 5.0 && selected_mip > 0) {
                // Near camera but using lower mip HZB - skip to be safe
                // This prevents the wall issue you described
                return;
            }

            // Mark cluster as occluded
            cluster_visibility[cluster_idx].is_visible = 0;

            // Binding 9 is the Stage 4 input length. Occlusion only changes
            // the row predicate. Increasing the length would expose stale rows.
        }
    }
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

    // Additional validation: ensure meshlet/cluster index is within bounds
    const uint id_limit = (uniforms.total_meshlet_count != 0u) ? uniforms.total_meshlet_count : 0xffffffffu;
    bool has_safe_index = cluster_visibility[idx].cluster_index < id_limit;

    if (is_visible && has_valid_index && has_safe_index) {
        // Reserve space in the output list
        uint write_pos = atomic_fetch_add_explicit(visible_counter, 1, memory_order_relaxed);

        // Safety check to prevent buffer overflow
        if (write_pos < uniforms.cluster_count && write_pos < MAX_CLUSTERS) {
            visible_cluster_list[write_pos * 2u + 0u] = cluster_visibility[idx].instance_index;
            visible_cluster_list[write_pos * 2u + 1u] = cluster_visibility[idx].cluster_index;
        }
    }
}

// Shared lane counts serve all three scans. Only the per-group totals and
// their exclusive prefixes cross threadgroups via Stage 7.
kernel void stage6_compact_stable(
    device const ClusterVisibility* rows [[buffer(4)]],
    device atomic_uint* visible_counter [[buffer(5)]],
    device uint* visible_cluster_list [[buffer(6)]],
    device const atomic_uint* cluster_visibility_counter [[buffer(9)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 wgid [[threadgroup_position_in_grid]])
{
    uint total = min(atomic_load_explicit(cluster_visibility_counter, memory_order_relaxed),
                     min(uniforms.cluster_count, MAX_CLUSTERS));
    const uint id_limit = (uniforms.total_meshlet_count != 0u) ? uniforms.total_meshlet_count : 0xffffffffu;

    threadgroup uint wg_counts[64 * 5];
    // Stage B1: Multi-WG parallel deterministic 5-bucket compaction (up to 256 WGs x 64 lanes).
    if ((uniforms.b1_flags & CULL_FLAG_MULTI_WG_COMPACT) != 0u) {
        const uint num_groups = min(MAX_COMPACT_WORKGROUPS, max(1u, (uniforms.cluster_count + 63u) / 64u));
        const uint wg = wgid.x;
        if (wg >= num_groups) {
            return;
        }
        const uint wg_width = (total + num_groups - 1u) / num_groups;
        const uint wg_start = wg * wg_width;
        const uint wg_end = min(wg_start + wg_width, total);
        const uint wg_len = (wg_end > wg_start) ? (wg_end - wg_start) : 0u;
        const uint lane_width = (wg_len + 63u) / 64u;
        const uint first = wg_start + lane * lane_width;
        const uint limit = min(first + lane_width, wg_end);

        uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u;
        for (uint i = first; i < limit; ++i) {
            uint id = rows[i].cluster_index;
            if (rows[i].is_visible && id < id_limit) {
                uint b = min(rows[i].tri_bucket, 4u);
                if (b == 0u) ++c0;
                else if (b == 1u) ++c1;
                else if (b == 2u) ++c2;
                else if (b == 3u) ++c3;
                else ++c4;
            }
        }
        const uint sbase = lane * 5u;
        wg_counts[sbase + 0u] = c0;
        wg_counts[sbase + 1u] = c1;
        wg_counts[sbase + 2u] = c2;
        wg_counts[sbase + 3u] = c3;
        wg_counts[sbase + 4u] = c4;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint phase = atomic_load_explicit(&visible_counter[11u], memory_order_relaxed);
        if (lane == 0u) {
            if (phase == 0u) {
                for (uint b = 0u; b < 5u; ++b) {
                    uint sum = 0u;
                    for (uint l = 0u; l < 64u; ++l) {
                        sum += wg_counts[l * 5u + b];
                    }
                    atomic_store_explicit(&visible_counter[16u + wg * 5u + b], sum, memory_order_relaxed);
                }
            } else {
                for (uint b = 0u; b < 5u; ++b) {
                    uint base_off = atomic_load_explicit(&visible_counter[16u + wg * 5u + b], memory_order_relaxed);
                    for (uint l = 0u; l < 64u; ++l) {
                        uint slot = l * 5u + b;
                        uint n = wg_counts[slot];
                        wg_counts[slot] = base_off;
                        base_off += n;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (phase == 0u || first >= wg_end) {
            return;
        }
        uint d0 = wg_counts[sbase + 0u];
        uint d1 = wg_counts[sbase + 1u];
        uint d2 = wg_counts[sbase + 2u];
        uint d3 = wg_counts[sbase + 3u];
        uint d4 = wg_counts[sbase + 4u];
        for (uint i = first; i < limit; ++i) {
            uint id = rows[i].cluster_index;
            if (rows[i].is_visible && id < id_limit) {
                uint inst_id = rows[i].instance_index;
                uint b = min(rows[i].tri_bucket, 4u);
                if (b == 0u) { visible_cluster_list[d0 * 2u + 0u] = inst_id; visible_cluster_list[d0 * 2u + 1u] = id; ++d0; }
                else if (b == 1u) { visible_cluster_list[d1 * 2u + 0u] = inst_id; visible_cluster_list[d1 * 2u + 1u] = id; ++d1; }
                else if (b == 2u) { visible_cluster_list[d2 * 2u + 0u] = inst_id; visible_cluster_list[d2 * 2u + 1u] = id; ++d2; }
                else if (b == 3u) { visible_cluster_list[d3 * 2u + 0u] = inst_id; visible_cluster_list[d3 * 2u + 1u] = id; ++d3; }
                else { visible_cluster_list[d4 * 2u + 0u] = inst_id; visible_cluster_list[d4 * 2u + 1u] = id; ++d4; }
            }
        }
        return;
    }

    uint width = (total + 63u) / 64u;
    uint first = lane * width;
    uint limit = min(first + width, total);

    // Stage B1: 5-bucket deterministic compaction.
    if ((uniforms.b1_flags & CULL_FLAG_DRAW_BUCKETS) != 0u) {
        uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u;
        for (uint i = first; i < limit; ++i) {
            uint id = rows[i].cluster_index;
            if (rows[i].is_visible && id < id_limit) {
                uint b = min(rows[i].tri_bucket, 4u);
                if (b == 0u) ++c0;
                else if (b == 1u) ++c1;
                else if (b == 2u) ++c2;
                else if (b == 3u) ++c3;
                else ++c4;
            }
        }
        uint sbase = lane * 5u;
        wg_counts[sbase + 0u] = c0;
        wg_counts[sbase + 1u] = c1;
        wg_counts[sbase + 2u] = c2;
        wg_counts[sbase + 3u] = c3;
        wg_counts[sbase + 4u] = c4;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0u) {
            uint running = 0u;
            for (uint b = 0u; b < 5u; ++b) {
                uint bucket_base = running;
                uint b_sum = 0u;
                for (uint l = 0u; l < 64u; ++l) {
                    uint slot = l * 5u + b;
                    uint n = wg_counts[slot];
                    wg_counts[slot] = bucket_base + b_sum;
                    b_sum += n;
                }
                atomic_store_explicit(&visible_counter[1u + b], b_sum, memory_order_relaxed);
                atomic_store_explicit(&visible_counter[6u + b], bucket_base, memory_order_relaxed);
                running += b_sum;
            }
            atomic_store_explicit(&visible_counter[0u], running, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d0 = wg_counts[sbase + 0u];
        uint d1 = wg_counts[sbase + 1u];
        uint d2 = wg_counts[sbase + 2u];
        uint d3 = wg_counts[sbase + 3u];
        uint d4 = wg_counts[sbase + 4u];
        for (uint i = first; i < limit; ++i) {
            uint id = rows[i].cluster_index;
            if (rows[i].is_visible && id < id_limit) {
                uint inst_id = rows[i].instance_index;
                uint b = min(rows[i].tri_bucket, 4u);
                if (b == 0u) { visible_cluster_list[d0 * 2u + 0u] = inst_id; visible_cluster_list[d0 * 2u + 1u] = id; ++d0; }
                else if (b == 1u) { visible_cluster_list[d1 * 2u + 0u] = inst_id; visible_cluster_list[d1 * 2u + 1u] = id; ++d1; }
                else if (b == 2u) { visible_cluster_list[d2 * 2u + 0u] = inst_id; visible_cluster_list[d2 * 2u + 1u] = id; ++d2; }
                else if (b == 3u) { visible_cluster_list[d3 * 2u + 0u] = inst_id; visible_cluster_list[d3 * 2u + 1u] = id; ++d3; }
                else { visible_cluster_list[d4 * 2u + 0u] = inst_id; visible_cluster_list[d4 * 2u + 1u] = id; ++d4; }
            }
        }
        return;
    }

    uint count = 0;
    for (uint i = first; i < limit; ++i) {
        if (rows[i].is_visible && rows[i].cluster_index < id_limit) ++count;
    }
    wg_counts[lane] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint prefix = 0;
        for (uint j = 0; j < 64; ++j) {
            uint n = wg_counts[j];
            wg_counts[j] = prefix;
            prefix += n;
        }
        atomic_store_explicit(&visible_counter[0], prefix, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dst = wg_counts[lane];
    for (uint i = first; i < limit; ++i) {
        uint id = rows[i].cluster_index;
        if (rows[i].is_visible && id < id_limit) {
            visible_cluster_list[dst * 2u + 0u] = rows[i].instance_index;
            visible_cluster_list[dst * 2u + 1u] = id;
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
    device atomic_uint* visible_counter [[buffer(5)]],
    device const uint* visible_cluster_list [[buffer(6)]],
    device IndirectDrawCommand* indirect_commands [[buffer(7)]],
    constant CullingUniforms& uniforms [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]])
{
    // Only first thread builds the command
    if (global_id.x != 0) {
        return;
    }

    if ((uniforms.b1_flags & CULL_FLAG_MULTI_WG_COMPACT) != 0u) {
        const uint num_groups = min(MAX_COMPACT_WORKGROUPS, max(1u, (uniforms.cluster_count + 63u) / 64u));
        const uint kBucketVerts[5] = { 24u, 48u, 96u, 192u, 384u };
        uint running = 0u;
        for (uint b = 0u; b < 5u; ++b) {
            uint bucket_base = running;
            uint b_sum = 0u;
            for (uint wg = 0u; wg < num_groups; ++wg) {
                uint slot = 16u + wg * 5u + b;
                uint n = atomic_load_explicit(&visible_counter[slot], memory_order_relaxed);
                atomic_store_explicit(&visible_counter[slot], bucket_base + b_sum, memory_order_relaxed);
                b_sum += n;
            }
            uint offset = min(bucket_base, uniforms.cluster_count);
            uint count = min(b_sum, uniforms.cluster_count - offset);
            atomic_store_explicit(&visible_counter[1u + b], count, memory_order_relaxed);
            atomic_store_explicit(&visible_counter[6u + b], offset, memory_order_relaxed);
            IndirectDrawCommand cmd;
            cmd.vertex_count = kBucketVerts[b];
            cmd.instance_count = count;
            cmd.first_vertex = 0u;
            cmd.first_instance = offset;
            indirect_commands[b] = cmd;
            running += count;
        }
        atomic_store_explicit(&visible_counter[0u], running, memory_order_relaxed);
        atomic_store_explicit(&visible_counter[11u], 1u, memory_order_relaxed);
        return;
    }

    if ((uniforms.b1_flags & CULL_FLAG_DRAW_BUCKETS) != 0u) {
        const uint kBucketVerts[5] = { 24u, 48u, 96u, 192u, 384u };
        for (uint b = 0u; b < 5u; ++b) {
            uint offset = min(atomic_load_explicit(&visible_counter[6u + b], memory_order_relaxed),
                              uniforms.cluster_count);
            uint count = min(atomic_load_explicit(&visible_counter[1u + b], memory_order_relaxed),
                             uniforms.cluster_count - offset);
            IndirectDrawCommand cmd;
            cmd.vertex_count = kBucketVerts[b];
            cmd.instance_count = count;
            cmd.first_vertex = 0u;
            cmd.first_instance = offset;
            indirect_commands[b] = cmd;
        }
        return;
    }

    // CRITICAL: Ensure we read the final value from Stage 6
    // Use memory_order_relaxed since host-side barriers handle synchronization
    uint visible_count = atomic_load_explicit(&visible_counter[0], memory_order_relaxed);

    // Stage 6 emits one entry per visible cluster.
    IndirectDrawCommand cmd;
    cmd.vertex_count = 384;
    cmd.instance_count = min(visible_count, uniforms.cluster_count);
    cmd.first_vertex = 0;
    cmd.first_instance = 0;

    indirect_commands[0] = cmd;
}
