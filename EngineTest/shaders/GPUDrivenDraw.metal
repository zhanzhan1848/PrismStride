#include <metal_stdlib>
using namespace metal;

// GPU-Driven Nanite Rendering using Meshlet Storage Buffers
// Data flow: Meshlet Buffers -> Regular Draw (384 vertices, meshletCount instances)
// Reference: GeometryDebugPass.cpp lines 716-774

// 🔥 NEW: InstanceData structure (matches CPU-side InstanceData)
// 192 bytes total, 16-byte aligned
struct InstanceData {
    float4x4 world_matrix;              // 64 bytes - offsets 0-63
    float4x4 inverse_world_matrix;      // 64 bytes - offsets 64-127
    uint geometry_id;                   // 4 bytes - offset 128
    uint material_id;                   // 4 bytes - offset 132 🔥 Material ID!
    uint cluster_start;                 // 4 bytes - offset 136
    uint cluster_count;                 // 4 bytes - offset 140
    uint cluster_map_base;              // 4 bytes - offset 144
    uint padding;                       // 4 bytes - offset 148
    uint padding1;                      // 4 bytes - offset 152
    uint padding2;                      // 4 bytes - offset 156
    float3 bounds_center;               // 16 bytes - offsets 160-175 (CPU simd::float3)
    float bounds_radius;                // 4 bytes - offset 176
    uint bounds_padding[2];             // 8 bytes - offsets 180-187
    uint bounds_padding2;               // 4 bytes - offset 188
};

static_assert(sizeof(InstanceData) == 192, "GPU-driven CPU/MSL instance stride");
static_assert(__builtin_offsetof(InstanceData, bounds_radius) == 176, "Instance bounds ABI");

// 🔥 NEW: Material data structure (matches CPU-side MaterialData)
struct ClusterMaterial {
    uint albedo_texture_idx;
    uint normal_texture_idx;
    uint orm_texture_idx;
    float albedo_tint[3];
    float metallic_factor;
    float roughness_factor;
    float normal_scale;
    float uv_scale[2];  // 🔥 NEW: UV scaling for texture repetition
    uint flags;
};

// GBuffer output structure
struct GBufferOutput {
    float4 albedo [[color(0)]];
    float4 normal [[color(1)]];
    float4 orm    [[color(2)]];
    float2 velocity [[color(3)]];
};

struct GBufferSurfaceOutput {
    float4 albedo   [[color(0)]];
    float4 normal   [[color(1)]];
    float4 orm      [[color(2)]];
    float2 velocity [[color(3)]];
    float4 emission [[color(4)]];
};

// Constants per draw
struct DrawConstants {
    // --- Existing fields (DO NOT REORDER) ---
    float4x4 view_matrix;
    float4x4 proj_matrix;
    float4x4 world_matrix; // Unused in indirect path (fetched from buffer)
    uint view_width;
    uint view_height;
    uint meshlet_count;
    uint world_materials;
    // --- New fields appended at end ---
    float4x4 prev_view_matrix;
    float4x4 prev_proj_matrix;
    uint has_prev_frame;
    uint debug_mode;
    uint surface_word_count;
    uint padding2;
    float2 jitter;
    float2 prev_jitter;
};
static_assert(sizeof(DrawConstants) == 368, "GPU-driven CPU/MSL draw constants stride");
static_assert(__builtin_offsetof(DrawConstants, jitter) == 352, "Raster jitter ABI");

struct ClusterMap {
    uint globalMeshletIndex;
    uint instanceIndex;
    uint materialID;  // 🔥 NEW: Per-cluster material ID
    uint padding;     // Maintain 16-byte alignment
};

float3 UnpackNormal(uint packed, uint colorTSign = 0x02000000u, bool worldMaterials = false) {
    float2 f = float2((packed >> 16) & 0xFFFF, packed & 0xFFFF);
    f = f * (2.0 / 65535.0) - 1.0;
    float d = dot(f, f);
    if (d > 1.0f) {
        // Rounding XY to UNORM16 can raise length squared to
        // (1 + sqrt(2)/65535)^2. Keep the direction at the equator.
        if (worldMaterials && d <= 1.000044f) return normalize(float3(f, 0.0f));
        return float3(0.0f, 0.0f, 1.0f);
    }
    float z = sqrt(max(0.0f, 1.0f - d));
    if ((colorTSign & 0x02000000u) == 0u) z = -z;
    return float3(f.x, f.y, z);
}

// The qualified tangent asset uses bit 2 for T.z, independently of N.z.
// Quantization may move a unit tangent just outside the XY disk: preserve
// its in-plane direction, matching the frozen Vulkan tangent-frame shader.
float3 UnpackTangent(uint packed, uint colorTSign) {
    float2 xy = float2(packed >> 16u, packed & 65535u) * (2.0f / 65535.0f) - 1.0f;
    if (dot(xy, xy) > 1.0f) return normalize(float3(xy, 0.0f));
    float3 tangent = UnpackNormal(packed);
    if ((colorTSign & 0x04000000u) == 0u) tangent.z = -tangent.z;
    return tangent;
}

// Meshlet structure (matches RHIMeshlet)
struct Meshlet {
    uint vertex_offset;
    uint triangle_offset;
    uint vertex_count;
    uint triangle_count;

    // Additional fields matching C++ rhi::RHIMeshlet (64 bytes total)
    packed_float3 cone_apex;
    packed_float3 cone_axis;
    float cone_cutoff;
    packed_float3 center;
    float radius;
    uint padding;
};

// 🔥 Vertex element structure - 24 bytes with padding
struct VertexElement {
    uint colorTSign;     // 4 bytes
    uint normal;         // 4 bytes (stored as uint, unpacked to vec2)
    uint tangent;        // 4 bytes (stored as uint, unpacked to vec2)
    uint padding;        // 4 bytes (padding for alignment)
    float2 uv;           // 8 bytes
    // Total: 4+4+4+4+8 = 24 bytes
};

struct VertexOut {
    float4 position [[position]];
    float faceSign [[flat]];

    // 🔥 NEW: Material sampling fields
    float2 uv;
    float3 normal;   // World-space normal
    float3 tangent;  // World-space tangent
    float3 bitangent;// World-space bitangent (calculated)
    float3 worldPosition; // Used to derive a winding-independent visible-face normal

    // 🎨 Material ID (for material sampling)
    uint materialID [[flat]]; // Will be used to index material data

    // Velocity buffer: current and previous clip-space positions
    float4 currentPos;    // Current frame clip-space position
    float4 previousPos;   // Previous frame clip-space position
};

// GPU-Driven Vertex Shader - reads from storage buffers
// Buffer layout:
// 0=DrawConstants
// 1=Meshlets
// 2=MeshletVertices
// 3=MeshletTriangles
// 4=Positions
// 5=CompactClusterIDs (From Culling)
// 6=ClusterMap (ClusterID -> MeshletID/InstanceID)
// 7=InstanceData (InstanceID -> Full Instance Data including material_id) 🔥 CHANGED
// 8=Elements (Normal, Tangent, UV)
// 9=MaterialData (MaterialID -> Texture indices)
vertex VertexOut gpu_driven_vertex_shader(
    constant DrawConstants& uniforms [[buffer(0)]],           // Camera
    constant Meshlet* meshlets [[buffer(1)]],               // Global Meshlet data
    constant uint* meshlet_vertices [[buffer(2)]],         // Global vertex indices
    device const uchar* meshlet_triangles [[buffer(3)]],       // Local vertex indices (uchar)
    device const packed_float3* positions [[buffer(4)]],        // Global Position data
    device const uint* compact_cluster_ids [[buffer(5)]],       // Visible cluster IDs
    constant ClusterMap* cluster_map [[buffer(6)]],         // Cluster mapping
    constant InstanceData* instance_data [[buffer(7)]],     // 🔥 CHANGED: Full Instance Data
    device const VertexElement* elements [[buffer(8)]],      // Vertex elements (Normal, Tangent, UV)
    constant uint* material_words [[buffer(9)]],              // 12 words per material
    uint vertexID [[vertex_id]],                            // Vertex ID within meshlet (0..383)
    uint instanceID [[instance_id]])                         // Indirect Draw Instance ID (0..VisibleClusterCount)
{
    VertexOut out;
    
    // 1. Get Global Cluster ID from Compact List
    uint globalClusterID = compact_cluster_ids[instanceID];

    // 2. Map to Global Meshlet and Instance Index
    ClusterMap map = cluster_map[globalClusterID];
    uint globalMeshletIndex = map.globalMeshletIndex;
    uint instanceIndex = map.instanceIndex;
    uint materialID = map.materialID;

    // Get InstanceData for transform
    InstanceData instance = instance_data[instanceIndex];

    Meshlet meshlet = meshlets[globalMeshletIndex];

    // 3. Vertex Pulling
    uint actualTriangles = meshlet.triangle_count;
    uint actualVertexCount = actualTriangles * 3;

    // Check if this vertexID is valid for the actual meshlet size
    if (vertexID >= actualVertexCount) {
        // Emit degenerate geometry for padding vertices
        out.position = float4(0.0, 0.0, 0.0, 0.0);
        out.faceSign = 1.0f;
        return out;
    }

    // Safe array access - get local vertex index from meshlet triangles
    uchar localVertIdx = meshlet_triangles[meshlet.triangle_offset + vertexID];

    // Get global vertex index from meshlet_vertices buffer
    uint vertIdx = meshlet_vertices[meshlet.vertex_offset + localVertIdx];

    // Get position and element data
    float3 pos = positions[vertIdx];
    VertexElement element = elements[vertIdx];

    // Unpack Normal and Tangent
    float3 normal = UnpackNormal(element.normal, element.colorTSign, uniforms.world_materials != 0u);
    float3 tangent = UnpackTangent(element.tangent, element.colorTSign);

    // t_sign byte (high byte of colorTSign):
    //   bit 0 = tangent handedness (1 = negative)
    //   bit 1 = normal Z-sign (1 = positive Z)
    //   bit 2 = tangent Z-sign (1 = positive Z)
    uint t_sign = (element.colorTSign >> 24) & 0xFF;
    float tangentSign = (t_sign & 0x01) ? -1.0 : 1.0;

    // UV coordinates (flip Y axis for Metal texture coordinate system)
    float2 uv = float2(element.uv.x, 1.0 - element.uv.y);

    // 4. Transform using instance world matrix
    float4 worldPos = instance.world_matrix * float4(pos, 1.0);
    float4 viewPos = uniforms.view_matrix * worldPos;
    out.position = uniforms.proj_matrix * viewPos;
    out.position.xy += uniforms.jitter * out.position.w;

    // Compute current and previous clip-space positions for velocity
    out.currentPos = out.position;  // Already computed as current frame position

    // Previous frame clip position (for velocity)
    if (uniforms.has_prev_frame) {
        out.previousPos = uniforms.prev_proj_matrix * (uniforms.prev_view_matrix * worldPos);
        out.previousPos.xy += uniforms.prev_jitter * out.previousPos.w;
    } else {
        out.previousPos = out.currentPos;
    }

    // Transform normal/tangent to world space
    float3x3 normalMatrix = float3x3(
        instance.world_matrix[0].xyz,
        instance.world_matrix[1].xyz,
        instance.world_matrix[2].xyz
    );

    // Transform Normal and Tangent
    float3 worldNormal = normalize(normalMatrix * normal);
    float3 worldTangent = normalize(normalMatrix * tangent);
    if (materialID != 0xFFFFFFFFu && (material_words[12u * materialID + 11u] & 8u)) {
        // Normals are covectors. A reflected basis also reverses UV handedness.
        worldNormal = normalize((transpose(instance.inverse_world_matrix) * float4(normal, 0.0f)).xyz);
        if (determinant(normalMatrix) < 0.0f) tangentSign = -tangentSign;
    }

    // Degenerate check FIRST: if tangent is parallel to normal, rebuild frame
    if (abs(dot(worldTangent, worldNormal)) > 0.999) {
        float3 up = abs(worldNormal.y) < 0.999 ? float3(1, 0, 0) : float3(0, 1, 0);
        worldTangent = normalize(cross(up, worldNormal));
    } else {
        // Gram-Schmidt: ensure tangent is orthogonal to normal (safe now)
        worldTangent = normalize(worldTangent - dot(worldTangent, worldNormal) * worldNormal);
    }

    float3 worldBitangent = cross(worldNormal, worldTangent) * tangentSign;

    // Output material data
    out.materialID = materialID;
    out.uv = uv;
    out.normal = worldNormal;
    out.tangent = worldTangent;
    out.bitangent = worldBitangent;
    out.worldPosition = worldPos.xyz;
    // Metal's screen Y points down. The sign of cross(dPdy, dPdx) is
    // fixed by the camera basis and projection, even across folded cloth.
    const float3x3 viewBasis(uniforms.view_matrix[0].xyz, uniforms.view_matrix[1].xyz,
                            uniforms.view_matrix[2].xyz);
    const float forward = uniforms.proj_matrix[2].w != 0.0f ? uniforms.proj_matrix[2].w : viewPos.z;
    const float orientation = determinant(viewBasis) * uniforms.proj_matrix[0].x *
                              uniforms.proj_matrix[1].y * forward;
    out.faceSign = orientation > 0.0f ? -1.0f : 1.0f;

    return out;
}

// 🔥 NEW: Fragment shader with texture sampling and normal mapping
fragment GBufferOutput gpu_driven_fragment_shader(
    VertexOut in [[stage_in]],
    constant DrawConstants& uniforms [[buffer(0)]],
    constant uint* material_words [[buffer(9)]],                // 12 words/material (48-byte CPU stride)
    texture2d_array<float> albedo_textures [[texture(10)]],     // Albedo texture array (binding 10)
    texture2d_array<float> normal_textures [[texture(11)]],     // Normal texture array (binding 11)
    texture2d_array<float> orm_textures [[texture(12)]],        // ORM texture array (binding 12)
    texture2d_array<float> albedo_page [[texture(14)]],
    texture2d_array<float> normal_page [[texture(15)]],
    texture2d_array<float> orm_page [[texture(16)]],
    sampler texture_sampler [[sampler(13)]])                     // Texture sampler (binding 13)
{
    GBufferOutput out;

    // Decode the fixed CPU layout explicitly. MSL gives structures containing
    // C arrays a different stride, so typed ClusterMaterial indexing corrupts
    // every record after material 0 on Metal.
    const uint material_base = in.materialID * 12u;
    const uint albedo_texture_idx = material_words[material_base + 0u];
    const uint normal_texture_idx = material_words[material_base + 1u];
    const uint orm_texture_idx = material_words[material_base + 2u];
    const float3 albedo_tint = float3(
        as_type<float>(material_words[material_base + 3u]),
        as_type<float>(material_words[material_base + 4u]),
        as_type<float>(material_words[material_base + 5u]));
    const float metallic_factor = as_type<float>(material_words[material_base + 6u]);
    const float roughness_factor = as_type<float>(material_words[material_base + 7u]);
    const float normal_scale = as_type<float>(material_words[material_base + 8u]);
    const float2 uv_scale = float2(
        as_type<float>(material_words[material_base + 9u]),
        as_type<float>(material_words[material_base + 10u]));
    const uint material_flags = material_words[material_base + 11u];

    // Honor the bound material sampler, including the Sponza anisotropy setting.

    // Get texture array size
    const bool albedo_extra = (material_flags & (1u << 24u)) != 0u;
    const uint albedo_array_size = albedo_extra ? albedo_page.get_array_size() : albedo_textures.get_array_size();

    // 🔥 NEW: Apply UV scaling for texture repetition
    float2 scaled_uv = in.uv * uv_scale;
    // Frozen Vulkan samples albedo with explicit derivatives computed before
    // the material-index branch. Keep the same footprint for mip/anisotropy.
    const float2 albedo_dx = dfdx(scaled_uv);
    const float2 albedo_dy = dfdy(scaled_uv);

    // Sample albedo texture
    float4 albedo_sample = float4(1.0, 1.0, 1.0, 1.0);

    if (albedo_texture_idx != 0xFFFFFFFF && albedo_texture_idx < albedo_array_size) {
        albedo_sample = albedo_extra
            ? albedo_page.sample(texture_sampler, scaled_uv, albedo_texture_idx, gradient2d(albedo_dx, albedo_dy))
            : albedo_textures.sample(texture_sampler, scaled_uv, albedo_texture_idx, gradient2d(albedo_dx, albedo_dy));
    }

    // Apply albedo tint
    float3 baseColor = albedo_sample.rgb * albedo_tint;

    out.albedo = float4(baseColor, 1.0);

    float3 sourceN = normalize(in.normal);
    float3 T = normalize(in.tangent);
    float handedness = dot(cross(sourceN, T), in.bitangent) < 0.0f ? -1.0f : 1.0f;
    float3 N = sourceN;
    float3 geometricNormal = cross(dfdy(in.worldPosition), dfdx(in.worldPosition)) * in.faceSign;
    if (dot(N, geometricNormal) < 0.0f) N = -N;
    float3 B = normalize(cross(N, T)) * handedness;

    // Normal mapping: sample normal texture if available, otherwise use vertex normal
    const bool normal_extra = (material_flags & (1u << 25u)) != 0u;
    const uint normal_array_size = normal_extra ? normal_page.get_array_size() : normal_textures.get_array_size();

    if (normal_texture_idx != 0xFFFFFFFF && normal_texture_idx < normal_array_size) {
        float3 normalSample = normal_extra
            ? normal_page.sample(texture_sampler, scaled_uv, normal_texture_idx, level(0.0f)).rgb
            : normal_textures.sample(texture_sampler, scaled_uv, normal_texture_idx, level(0.0f)).rgb;

        // Check if normal map has actual data (not flat/black default)
        if (length(normalSample) > 0.1) {
            // Decode tangent-space normal from [0,1] to [-1,1]
            float3 tangentNormal = normalSample * 2.0 - 1.0;

            // Build TBN matrix from vertex tangent frame
            float3x3 TBN = float3x3(T, B, N);

            // Transform to world space and encode to [0,1] for GBuffer
            out.normal = float4(normalize(TBN * tangentNormal) * 0.5 + 0.5, 1.0);
        } else {
            // Normal map exists but is flat/default — use vertex normal
            out.normal = float4(N * 0.5 + 0.5, 1.0);
        }
    } else {
        // No normal texture — use vertex normal
        out.normal = float4(N * 0.5 + 0.5, 1.0);
    }

    // Keep opacity and thin-surface transmission independent of the emission mask.
    if ((material_flags & 4u) && albedo_sample.a < 0.5f) discard_fragment();
    if (material_flags & 2u) out.normal.a = albedo_sample.a;

    // ORM: Sample texture if available, otherwise use material scalar factors
    float occlusion = 1.0;
    float roughness = roughness_factor;
    float metallic = metallic_factor;

    const bool orm_extra = (material_flags & (1u << 26u)) != 0u;
    const uint orm_array_size = orm_extra ? orm_page.get_array_size() : orm_textures.get_array_size();
    if (orm_texture_idx != 0xFFFFFFFF && orm_texture_idx < orm_array_size) {
        float4 orm_sample = orm_extra
            ? orm_page.sample(texture_sampler, scaled_uv, orm_texture_idx, level(0.0f))
            : orm_textures.sample(texture_sampler, scaled_uv, orm_texture_idx, level(0.0f));
        occlusion = orm_sample.r;
        roughness = orm_sample.g;
        metallic = orm_sample.b;
    }

    // MaterialData.flags bits[8:16) carry transmission as UNorm8.  ORM.a is
    // the shared GBuffer transport channel consumed by deferred lighting.
    const float transmission = float((material_flags >> 8u) & 0xFFu) / 255.0f;
    out.orm = float4(occlusion, roughness, metallic, transmission);

    // Calculate velocity (screen-space motion vectors)
    if (uniforms.has_prev_frame) {
        float2 currentNDC = in.currentPos.xy / in.currentPos.w;
        float2 previousNDC = in.previousPos.xy / in.previousPos.w;
        // TAA converts NDC motion to UV; preserve the frozen producer's units.
        out.velocity = currentNDC - previousNDC;
    } else {
        out.velocity = float2(0.0, 0.0);
    }

    return out;
}

static inline uint gdSurfaceRecord(device const uint* words, uint wordCount, uint id) {
    if (wordCount < 4u || words[wordCount - 4u] != 0x534d4154u || words[wordCount - 3u] != 1u ||
        id >= words[wordCount - 2u]) return 0u;
    uint index = words[wordCount - 1u] + 12u * id;
    return (index + 12u <= wordCount - 4u && (words[index] & 1u) != 0u) ? index : 0u;
}

static inline float4 gdSurfaceTexel(device const uint* words, uint offset, int2 pixel, int2 size) {
    int2 p = (pixel % size + size) % size;
    uint packed = words[offset + uint(p.y * size.x + p.x)];
    float4 color = float4(
        float(packed & 0xffu) / 255.0f,
        float((packed >> 8u) & 0xffu) / 255.0f,
        float((packed >> 16u) & 0xffu) / 255.0f,
        float((packed >> 24u) & 0xffu) / 255.0f);
    color.rgb = select(color.rgb / 12.92f, pow((color.rgb + 0.055f) / 1.055f, float3(2.4f)), color.rgb > float3(0.04045f));
    return color;
}

static inline float4 gdSurfaceTexture(device const uint* words, uint field, float2 uv) {
    uint offset = words[field];
    int2 size = int2(words[field + 1u], words[field + 2u]);
    if (size.x == 0 || size.y == 0) return float4(1.0f);
    float2 pixel = fract(uv) * float2(size) - 0.5f;
    int2 p = int2(floor(pixel));
    float2 w = fract(pixel);
    return mix(mix(gdSurfaceTexel(words, offset, p, size), gdSurfaceTexel(words, offset, p + int2(1, 0), size), w.x),
               mix(gdSurfaceTexel(words, offset, p + int2(0, 1), size), gdSurfaceTexel(words, offset, p + int2(1, 1), size), w.x), w.y);
}

static inline bool gdSurfaceCovered(device const uint* words, uint record, float2 uv) {
    return record == 0u || (words[record] & 2u) == 0u ||
        as_type<float>(words[record + 4u]) * gdSurfaceTexture(words, record + 9u, uv).a >= as_type<float>(words[record + 5u]);
}

static inline float3 gdSurfaceEmission(device const uint* words, uint record, float2 uv, bool front) {
    if (record == 0u || (!front && (words[record] & 4u) == 0u)) return float3(0.0f);
    float3 factor = float3(
        as_type<float>(words[record + 1u]),
        as_type<float>(words[record + 2u]),
        as_type<float>(words[record + 3u]));
    return factor * gdSurfaceTexture(words, record + 6u, uv).rgb;
}

fragment GBufferSurfaceOutput gpu_driven_surface_fragment_shader(
    VertexOut in [[stage_in]],
    constant DrawConstants& uniforms [[buffer(0)]],
    device const uint* material_words [[buffer(9)]],
    texture2d_array<float> albedo_textures [[texture(10)]],
    texture2d_array<float> normal_textures [[texture(11)]],
    texture2d_array<float> orm_textures [[texture(12)]],
    texture2d_array<float> albedo_page [[texture(14)]],
    texture2d_array<float> normal_page [[texture(15)]],
    texture2d_array<float> orm_page [[texture(16)]],
    sampler texture_sampler [[sampler(13)]])
{
    GBufferSurfaceOutput out;

    const uint material_base = in.materialID * 12u;
    const uint albedo_texture_idx = material_words[material_base + 0u];
    const uint normal_texture_idx = material_words[material_base + 1u];
    const uint orm_texture_idx = material_words[material_base + 2u];
    const float3 albedo_tint = float3(
        as_type<float>(material_words[material_base + 3u]),
        as_type<float>(material_words[material_base + 4u]),
        as_type<float>(material_words[material_base + 5u]));
    const float metallic_factor = as_type<float>(material_words[material_base + 6u]);
    const float roughness_factor = as_type<float>(material_words[material_base + 7u]);
    const float2 uv_scale = float2(
        as_type<float>(material_words[material_base + 9u]),
        as_type<float>(material_words[material_base + 10u]));
    const uint material_flags = material_words[material_base + 11u];

    float2 scaled_uv = in.uv * uv_scale;
    const float2 albedo_dx = dfdx(scaled_uv);
    const float2 albedo_dy = dfdy(scaled_uv);

    float3 sourceN = normalize(in.normal);
    float3 T = normalize(in.tangent);
    float handedness = dot(cross(sourceN, T), in.bitangent) < 0.0f ? -1.0f : 1.0f;
    float3 N = sourceN;
    float3 geometricNormal = cross(dfdy(in.worldPosition), dfdx(in.worldPosition)) * in.faceSign;
    if (dot(N, geometricNormal) < 0.0f) N = -N;
    float3 B = normalize(cross(N, T)) * handedness;

    const uint surfaceRec = gdSurfaceRecord(material_words, uniforms.surface_word_count, in.materialID);
    const float2 frac_uv = fract(scaled_uv);
    if (!gdSurfaceCovered(material_words, surfaceRec, frac_uv)) {
        discard_fragment();
    }
    out.emission = float4(gdSurfaceEmission(material_words, surfaceRec, frac_uv, dot(sourceN, geometricNormal) >= 0.0f), 1.0f);

    const bool albedo_extra = (material_flags & (1u << 24u)) != 0u;
    const uint albedo_array_size = albedo_extra ? albedo_page.get_array_size() : albedo_textures.get_array_size();
    float4 albedo_sample = float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (albedo_texture_idx != 0xFFFFFFFFu && albedo_texture_idx < albedo_array_size) {
        albedo_sample = albedo_extra
            ? albedo_page.sample(texture_sampler, scaled_uv, albedo_texture_idx, gradient2d(albedo_dx, albedo_dy))
            : albedo_textures.sample(texture_sampler, scaled_uv, albedo_texture_idx, gradient2d(albedo_dx, albedo_dy));
    }
    out.albedo = float4(albedo_sample.rgb * albedo_tint, 1.0f);

    const bool normal_extra = (material_flags & (1u << 25u)) != 0u;
    const uint normal_array_size = normal_extra ? normal_page.get_array_size() : normal_textures.get_array_size();
    if (normal_texture_idx != 0xFFFFFFFFu && normal_texture_idx < normal_array_size) {
        float3 normalSample = normal_extra
            ? normal_page.sample(texture_sampler, scaled_uv, normal_texture_idx, level(0.0f)).rgb
            : normal_textures.sample(texture_sampler, scaled_uv, normal_texture_idx, level(0.0f)).rgb;
        if (length(normalSample) > 0.1f) {
            float3 tangentNormal = normalSample * 2.0f - 1.0f;
            float3x3 TBN = float3x3(T, B, N);
            out.normal = float4(normalize(TBN * tangentNormal) * 0.5f + 0.5f, 1.0f);
        } else {
            out.normal = float4(N * 0.5f + 0.5f, 1.0f);
        }
    } else {
        out.normal = float4(N * 0.5f + 0.5f, 1.0f);
    }

    if ((material_flags & 4u) && albedo_sample.a < 0.5f) discard_fragment();
    if (material_flags & 2u) out.normal.a = albedo_sample.a;

    float occlusion = 1.0f;
    float roughness = roughness_factor;
    float metallic = metallic_factor;
    const bool orm_extra = (material_flags & (1u << 26u)) != 0u;
    const uint orm_array_size = orm_extra ? orm_page.get_array_size() : orm_textures.get_array_size();
    if (orm_texture_idx != 0xFFFFFFFFu && orm_texture_idx < orm_array_size) {
        float4 orm_sample = orm_extra
            ? orm_page.sample(texture_sampler, scaled_uv, orm_texture_idx, level(0.0f))
            : orm_textures.sample(texture_sampler, scaled_uv, orm_texture_idx, level(0.0f));
        occlusion = orm_sample.r;
        roughness = orm_sample.g;
        metallic = orm_sample.b;
    }
    const float transmission = float((material_flags >> 8u) & 0xFFu) / 255.0f;
    out.orm = float4(occlusion, roughness, metallic, transmission);

    if (uniforms.has_prev_frame) {
        float2 currentNDC = in.currentPos.xy / in.currentPos.w;
        float2 previousNDC = in.previousPos.xy / in.previousPos.w;
        out.velocity = currentNDC - previousNDC;
    } else {
        out.velocity = float2(0.0f, 0.0f);
    }

    return out;
}

// Stage 2 uses the same SMAT opacity source as the GBuffer. Keep this
// variant here so both passes use gdSurfaceCovered and the same UV layout.
struct VisibilityMaskConstants {
    float4x4 view_matrix;
    float4x4 proj_matrix;
    float4x4 world_matrix;
    uint view_width, view_height, meshlet_count, surface_word_count;
};

struct VisibilityMaskOut {
    float4 position [[position]];
    float2 uv;
    uint materialID [[flat]];
    uint packedID [[flat]];
};

vertex VisibilityMaskOut visibility_mask_vertex_shader(
    constant VisibilityMaskConstants& camera [[buffer(0)]],
    device const Meshlet* meshlets [[buffer(1)]],
    device const uint* vertices [[buffer(2)]],
    device const uchar* triangles [[buffer(3)]],
    device const packed_float3* positions [[buffer(4)]],
    device const uint* visible [[buffer(5)]],
    device const ClusterMap* clusters [[buffer(6)]],
    device const InstanceData* instances [[buffer(7)]],
    device const VertexElement* elements [[buffer(8)]],
    uint vid [[vertex_id]], uint iid [[instance_id]])
{
    VisibilityMaskOut out{};
    uint cluster = visible[iid];
    ClusterMap map = clusters[cluster];
    Meshlet meshlet = meshlets[map.globalMeshletIndex];
    if (vid >= meshlet.triangle_count * 3u) {
        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
        return out;
    }
    uint index = vertices[meshlet.vertex_offset + triangles[meshlet.triangle_offset + vid]];
    float4 world = instances[map.instanceIndex].world_matrix * float4(float3(positions[index]), 1.0f);
    out.position = camera.proj_matrix * (camera.view_matrix * world);
    out.uv = float2(elements[index].uv.x, 1.0f - elements[index].uv.y);
    out.materialID = map.materialID;
    out.packedID = (cluster << 8u) | (vid / 3u + 1u);
    return out;
}

fragment uint visibility_mask_fragment_shader(
    VisibilityMaskOut in [[stage_in]],
    constant VisibilityMaskConstants& camera [[buffer(0)]],
    device const uint* words [[buffer(9)]])
{
    uint record = gdSurfaceRecord(words, camera.surface_word_count, in.materialID);
    if (record != 0u) {
        uint base = in.materialID * 12u;
        float2 scale = float2(as_type<float>(words[base + 9u]), as_type<float>(words[base + 10u]));
        if (!gdSurfaceCovered(words, record, in.uv * scale)) discard_fragment();
    }
    return in.packedID;
}
