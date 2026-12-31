// Depth-only subset of GPUDrivenDrawWorldOrdered63. The CPU supplies only
// opaque static casters and packs the segment index into the high byte.
struct Camera {
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    jitter: vec2<f32>,
};

struct Instance {
    world: mat4x4<f32>,
    // The global Nanite instance record has a stride of 192 bytes.
    unused: array<vec4<u32>, 8>,
};

struct Meshlet {
    header: vec4<u32>,
    cone: array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> segments: array<u32>;
@group(0) @binding(2) var<storage, read> cluster_map: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> instances: array<Instance>;
@group(0) @binding(4) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(5) var<storage, read> vertex_indices: array<u32>;
@group(0) @binding(6) var<storage, read> triangles: array<u32>;
@group(0) @binding(7) var<storage, read> positions: array<f32>;

// Match the Player vertex stage's order of operations, including jitter.
fn raster_projection(matrix: mat4x4<f32>, jitter: vec2<f32>) -> mat4x4<f32> {
    var proj = matrix;
    for (var col = 0u; col < 4u; col++) {
        let c = proj[col];
        proj[col] = vec4<f32>(c.xy + jitter * c.w, c.zw);
    }
    return proj;
}

@vertex
fn static_occluder_vertex(@builtin(vertex_index) lane: u32,
                          @builtin(instance_index) index: u32) -> @builtin(position) vec4<f32> {
    let encoded = segments[index];
    let cluster = cluster_map[encoded & 0x00ffffffu];
    let header = meshlets[cluster.x].header;
    let vertex = lane + (encoded >> 24u) * 63u;
    if (vertex >= header.w * 3u) { return vec4<f32>(0.0); }

    let byte_offset = header.y + vertex;
    let local = (triangles[byte_offset / 4u] >> ((byte_offset % 4u) * 8u)) & 255u;
    let i = vertex_indices[header.x + local] * 3u;
    let pos = vec3<f32>(positions[i], positions[i+1u], positions[i+2u]);
    let world_pos = instances[cluster.y].world * vec4<f32>(pos, 1.0);
    let view_pos = camera.view * world_pos;
    return raster_projection(camera.projection, camera.jitter) * view_pos;
}
