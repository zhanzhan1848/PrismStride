// GlobalSDFVoxelization.wgsl — Dawn port of Nanite/GlobalSDFVoxelization.metal.
//
// Each thread processes one voxel: walks visible instances, does bounds-cull +
// meshlet-cull + per-triangle point-to-triangle distance, tracks min distance,
// writes the result to the cascade SDF texture as R32_Float.
//
// Dispatch: (resolution, resolution, resolution), workgroup_size = (4, 4, 4).
//
// Bindings (WebGPU — single namespace, no Metal texture/buffer split):
//   0: texture_storage_3d<r32float, write>  — SDF output (cascade)
//   1: uniform CascadeUniforms
//   2: storage<read> array<f32>             — vertex positions (packed_float3, 12 bytes/vertex)
//   3: storage<read> array<MeshletData>     — meshlet descriptors
//   4: storage<read> array<u32>             — meshlet_vertex_indices (u32 per global index)
//   5: storage<read> array<u32>             — meshlet_triangle_indices (u32 per byte; C++ repacks u8→u32)
//   6: storage<read> array<ClusterMap>      — cluster index map
//   7: storage<read> array<InstanceData>    — instance descriptors
//   8: storage<read> array<u32>             — tile offsets and ordered meshlet runs
//   9: storage<read_write> array<u32>       — nearest, second nearest, winning instance

struct CascadeUniforms {
    // xyz = cascade origin, w = voxel_size. Matches C++ CascadeUniformsCB
    // at GlobalSDF.cpp:430-435.
    origin: vec4<f32>,
    // res_x, res_y, res_z, num_instances. vec4<u32> keeps 16-byte uniform stride.
    params: vec4<u32>,
    // x = tiles per axis, y = compact workgroup list offset or zero,
    // z = pair mode (0 normal, 1 build, 2 single, 3 multiple), w = single ID or moved bitset offset.
    tiles: vec4<u32>,
};

// Matches C++ InstanceData (RenderSceneSnapshot.h:19-34, sizeof == 192).
// CRITICAL: C++ uses math::v3 = simd::float3 which has sizeof == 16 (not 12)
// due to 16-byte alignment. bounds_center occupies offsets 160-175 (with 4
// bytes of trailing padding). bounds_radius is at offset 176, NOT 172.
struct InstanceData {
    world_matrix: mat4x4<f32>,           // offset   0
    inverse_world_matrix: mat4x4<f32>,   // offset  64
    meta0: vec4<u32>,                    // offset 128 — geometry_id, material_id, cluster_start, cluster_count
    meta1: vec4<u32>,                    // offset 144 — cluster_map_base, _pad0, _pad1, _pad2
    bounds_center_x: f32,                // offset 160
    bounds_center_y: f32,                // offset 164
    bounds_center_z: f32,                // offset 168
    _pad_after_center: u32,              // offset 172 — padding from simd::float3 16-byte size
    bounds_radius: f32,                  // offset 176
    _pad_br0: u32,                       // offset 180
    _pad_br1: u32,                       // offset 184
    _pad_br2: u32,                       // offset 188
};

// Matches C++ RHIMeshlet (RHIMeshAsset.h:7-19, sizeof == 64). Packed into
// vec4 lanes so each field lands on a 16-byte boundary exactly like the C struct.
struct MeshletData {
    header: vec4<u32>,   // offset  0 — vertex_offset, triangle_offset, vertex_count, triangle_count
    cone0: vec4<f32>,    // offset 16 — cone_apex.xyz, cone_axis.x
    cone1: vec4<f32>,    // offset 32 — cone_axis.yz, cone_cutoff, center.x
    cone2: vec4<f32>,    // offset 48 — center.yz, radius, padding
};

struct ClusterMap {
    data: vec4<u32>,   // globalMeshletIndex, instanceIndex, materialID, _pad
};

// Adapted from GlobalSDFVoxelization.metal:69-113.
fn point_to_triangle_distance(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return length(ap); }

    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return length(bp); }

    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / (d1 - d3);
        return length(ap - v * ab);
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return length(cp); }

    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / (d2 - d6);
        return length(ap - w * ac);
    }

    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return length(b + w * (c - b) - p);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    return length(ap - ab * v - ac * w);
}

@group(0) @binding(0) var sdf_output: texture_storage_3d<r32float, write>;
@group(0) @binding(1) var<uniform> cascade: CascadeUniforms;
@group(0) @binding(2) var<storage, read> vertex_positions: array<f32>;
@group(0) @binding(3) var<storage, read> meshlets: array<MeshletData>;
@group(0) @binding(4) var<storage, read> meshlet_vertex_indices: array<u32>;
@group(0) @binding(5) var<storage, read> meshlet_triangle_indices: array<u32>;
@group(0) @binding(6) var<storage, read> cluster_map: array<ClusterMap>;
@group(0) @binding(7) var<storage, read> instance_data: array<InstanceData>;
@group(0) @binding(8) var<storage, read> voxel_tiles: array<u32>;
@group(0) @binding(9) var<storage, read_write> voxel_pairs: array<u32>;

fn meshlet_distance(meshlet_idx: u32, inst: InstanceData, inst_max_scale: f32,
                    voxel_pos: vec3<f32>, voxel_size: f32, best: f32) -> f32 {
    var min_dist = best;
    let meshlet = meshlets[meshlet_idx];

    // Reconstruct meshlet center & radius (RHIMeshlet.h:7-19).
    // center = (cone1.w, cone2.x, cone2.y), radius = cone2.z.
    let meshlet_center = vec3<f32>(meshlet.cone1.w, meshlet.cone2.x, meshlet.cone2.y);
    let meshlet_radius = meshlet.cone2.z * inst_max_scale;

    // Transform meshlet center to world space.
    let world_center = inst.world_matrix * vec4<f32>(meshlet_center, 1.0);
    let dist_to_meshlet = length(voxel_pos - world_center.xyz) - meshlet_radius;
    if (dist_to_meshlet > voxel_size * 2.0) { return min_dist; }

    let tri_offset = meshlet.header.y;   // bytes (matches metal)
    let tri_count = meshlet.header.w;
    let vert_offset = meshlet.header.x;

    for (var t: u32 = 0u; t < tri_count; t++) {
        // meshlet_triangle_indices is bound as array<u32> but the C++ data
        // is u8 per byte (RHIMeshAsset.h:49 utl::vector<u8>). Read individual
        // bytes via word/shift math — avoids C++ repack.
        let base_byte = tri_offset + t * 3u;
        let w0 = base_byte / 4u;
        let w1 = (base_byte + 1u) / 4u;
        let w2 = (base_byte + 2u) / 4u;
        let i0 = (meshlet_triangle_indices[w0] >> ((base_byte % 4u) * 8u)) & 0xFFu;
        let i1 = (meshlet_triangle_indices[w1] >> (((base_byte + 1u) % 4u) * 8u)) & 0xFFu;
        let i2 = (meshlet_triangle_indices[w2] >> (((base_byte + 2u) % 4u) * 8u)) & 0xFFu;

        let gi0 = meshlet_vertex_indices[vert_offset + i0];
        let gi1 = meshlet_vertex_indices[vert_offset + i1];
        let gi2 = meshlet_vertex_indices[vert_offset + i2];

        // Vertex positions are packed_float3 (12 bytes/vertex) → array<f32> view.
        let lp0 = vec3<f32>(vertex_positions[gi0 * 3u], vertex_positions[gi0 * 3u + 1u], vertex_positions[gi0 * 3u + 2u]);
        let lp1 = vec3<f32>(vertex_positions[gi1 * 3u], vertex_positions[gi1 * 3u + 1u], vertex_positions[gi1 * 3u + 2u]);
        let lp2 = vec3<f32>(vertex_positions[gi2 * 3u], vertex_positions[gi2 * 3u + 1u], vertex_positions[gi2 * 3u + 2u]);

        let wp0 = (inst.world_matrix * vec4<f32>(lp0, 1.0)).xyz;
        let wp1 = (inst.world_matrix * vec4<f32>(lp1, 1.0)).xyz;
        let wp2 = (inst.world_matrix * vec4<f32>(lp2, 1.0)).xyz;

        let d = point_to_triangle_distance(voxel_pos, wp0, wp1, wp2);
        min_dist = min(min_dist, d);
    }
    return min_dist;
}

fn instance_distance(inst_idx: u32, voxel_pos: vec3<f32>, voxel_size: f32, best: f32,
                     tiled: bool, first: u32, count: u32, start: u32, stride: u32) -> f32 {
    var min_dist = best;
    let inst = instance_data[inst_idx];

    // Instance bounding sphere cull (matches metal:159-161).
    let inst_center = vec3<f32>(inst.bounds_center_x, inst.bounds_center_y, inst.bounds_center_z);
    let to_center = voxel_pos - inst_center;
    let dist_to_bounds = length(to_center) - inst.bounds_radius;
    if (dist_to_bounds > voxel_size * 4.0) { return min_dist; }

    // B12: meshlet radius is local-space; scale by the instance's max axis
    // scale so uniformly-scaled instances are not over-culled.
    let inst_max_scale = max(max(length(inst.world_matrix[0].xyz), length(inst.world_matrix[1].xyz)), length(inst.world_matrix[2].xyz));

    if (tiled) {
        for (var c = start; c < count; c += stride) {
            var id = voxel_tiles[first + c];
            let prefix = cascade.tiles.x * cascade.tiles.x * cascade.tiles.x + 1u;
            if (stride == 64u && voxel_tiles[0] > prefix) {
                let address = 6u * (cascade.params.x * cascade.params.y * cascade.params.z + id);
                let lo = bitcast<vec3<f32>>(vec3<u32>(voxel_pairs[address],voxel_pairs[address+1u],voxel_pairs[address+2u]));
                let hi = bitcast<vec3<f32>>(vec3<u32>(voxel_pairs[address+3u],voxel_pairs[address+4u],voxel_pairs[address+5u]));
                let delta = max(max(lo-voxel_pos, voxel_pos-hi), vec3<f32>(0.0));
                if (dot(delta, delta) > min_dist * min_dist) { continue; }
                id = voxel_tiles[prefix + 2u * id + 1u];
            }
            min_dist = meshlet_distance(id, inst, inst_max_scale, voxel_pos, voxel_size, min_dist);
        }
    } else {
        for (var c = 0u; c < inst.meta0.w; c++) {
            min_dist = meshlet_distance(cluster_map[inst.meta0.z + c].data.x, inst, inst_max_scale, voxel_pos, voxel_size, min_dist);
        }
    }
    return min_dist;
}

var<workgroup> closest_distance: atomic<u32>;

@compute @workgroup_size(4, 4, 4)
fn voxelize_sdf(@builtin(global_invocation_id) local_tid: vec3<u32>,
                @builtin(num_workgroups) groups: vec3<u32>,
                @builtin(local_invocation_index) lane: u32) {
    let split_motion = cascade.tiles.y != 0u && groups.y == 64u;
    var tid = local_tid;
    let axis = cascade.tiles.x;
    // Two rows of groups build world bounds from the same GPU-skinned
    // positions as the subsequent distance queries. No pose readback.
    if (cascade.tiles.y != 0u && groups.y == 2u) {
        let i = (local_tid.x / 4u * 2u + local_tid.y / 4u) * 64u + lane;
        let entry = axis * axis * axis + 1u + 2u * i;
        if (entry >= voxel_tiles[0]) { return; }
        let world = instance_data[voxel_tiles[entry]].world_matrix;
        let mesh = meshlets[voxel_tiles[entry+1u]];
        var lo = vec3<f32>(1e30);
        var hi = -lo;
        for (var j = 0u; j < mesh.header.z; j++) {
            let v = 3u * meshlet_vertex_indices[mesh.header.x+j];
            let p = (world * vec4<f32>(vertex_positions[v], vertex_positions[v+1u], vertex_positions[v+2u], 1.0)).xyz;
            lo = min(lo, p);
            hi = max(hi, p);
        }
        let pad = 0.000008 * max(vec3<f32>(1.0), max(abs(lo), abs(hi)));
        let offset = 6u * (cascade.params.x * cascade.params.y * cascade.params.z + i);
        for (var k = 0u; k < 3u; k++) {
            voxel_pairs[offset+k] = bitcast<u32>(lo[k]-pad[k]);
            voxel_pairs[offset+3u+k] = bitcast<u32>(hi[k]+pad[k]);
        }
        return;
    }
    if (cascade.tiles.y != 0u) {
        let cell = voxel_tiles[cascade.tiles.y + local_tid.x / 4u];
        let voxel = local_tid.y / 4u;
        let offset = select(local_tid % 4u, vec3<u32>(voxel % 4u, voxel / 4u % 4u, voxel / 16u), split_motion);
        tid = 4u * vec3<u32>(cell % axis, (cell / axis) % axis, cell / (axis * axis)) + offset;
    }
    let resolution = cascade.params.xyz;
    // Partial edge groups must reach the same barriers as their neighbours.
    let in_bounds = all(tid < resolution);

    let origin = cascade.origin.xyz;
    let voxel_size = cascade.origin.w;
    let num_instances = cascade.params.w;

    let voxel_pos = origin + (vec3<f32>(tid) + 0.5) * voxel_size;

    // B14: far constant must stay BELOW the tracer's out-of-cascade
    // sentinel (1e9) — 1e10 aliased with it and sparse regions read as miss.
    var min_dist = 1.0e6;

    // Keep the full walk separate so its inner loop still uses a direct
    // cluster-map load on MoltenVK.
    if (axis == 0u) {
        if (!in_bounds) { return; }
        for (var i = 0u; i < num_instances; i++) {
            if (min_dist <= 0.0) { break; }
            min_dist = instance_distance(i, voxel_pos, voxel_size, min_dist, false, 0u, 0u, 0u, 1u);
        }
    } else {
        let tile = tid / 4u;
        let cell = tile.x + axis * (tile.y + axis * tile.z);
        var cursor = voxel_tiles[cell];
        var end = voxel_tiles[cell + 1u];
        let base = 6u * (tid.x + resolution.x * (tid.y + resolution.y * tid.z));
        var build_pair = cascade.tiles.z == 1u;
        var static_start = 0xffffffffu;
        var moving_dist = 1.0e6;
        var second_dist = 1.0e6;
        var third_dist = 1.0e6;
        var winner = 0xffffffffu;
        var runner_up = 0xffffffffu;
        var third = 0xffffffffu;
        if (!in_bounds) {
            end = cursor;
        } else if (cascade.tiles.z == 2u) {
            // Remove the moving instance's old contribution, even for an empty tile.
            let other = select(0u, 1u, voxel_pairs[base + 3u] == cascade.tiles.w);
            min_dist = bitcast<f32>(voxel_pairs[base + other]);
        } else if (cascade.tiles.z == 3u) {
            let moving_end = voxel_tiles[cursor];
            static_start = moving_end;
            cursor += 1u;
            // The first unchanged contributor is the exact static minimum.
            // If all moved, the complete run list is still needed.
            for (var k = 0u; k < 3u; k++) {
                let owner = voxel_pairs[base + 3u + k];
                if (owner < num_instances && (voxel_tiles[cascade.tiles.w + owner / 32u] & (1u << (owner % 32u))) != 0u) { continue; }
                min_dist = bitcast<f32>(voxel_pairs[base + k]);
                end = moving_end;
                break;
            }
        }
        while (cursor < end) {
            if (cursor == static_start) {
                if (split_motion && lane != 0u) { break; }
                // All cached owners moved. Repair this voxel from only the
                // static suffix. The mover set cannot shrink until a full build.
                moving_dist = min_dist;
                min_dist = 1.0e6;
                build_pair = true;
            }
            if (select(min_dist, third_dist, build_pair) <= 0.0) { break; }
            let i = voxel_tiles[cursor];
            let count = voxel_tiles[cursor + 1u];
            let best = select(min_dist, 1.0e6, build_pair);
            // Lane zero alone repairs the ordered list of static owners.
            let share = split_motion && !build_pair;
            let dist = instance_distance(i, voxel_pos, voxel_size, best, true, cursor + 2u, count,
                                         select(0u, lane, share), select(1u, 64u, share));
            // Each instance contributes one run. Ties must survive removal of the winner.
            if (build_pair && dist < third_dist) {
                third_dist = max(second_dist, dist);
                third = select(i, runner_up, dist < second_dist);
                if (dist < second_dist) {
                    let first = dist < min_dist;
                    second_dist = select(dist, min_dist, first);
                    runner_up = select(i, winner, first);
                    if (first) { winner = i; }
                }
            }
            min_dist = min(min_dist, dist);
            cursor += count + 2u;
        }
        if (split_motion) {
            // Distances are lengths. Their nonnegative float bits sort as u32.
            // A scalar also avoids emitting ArrayStride on Vulkan Workgroup memory.
            let bits = bitcast<u32>(min(min_dist, moving_dist));
            if (lane == 0u) { atomicStore(&closest_distance, bits); }
            workgroupBarrier();
            atomicMin(&closest_distance, bits);
            workgroupBarrier();
            storageBarrier();
            if (lane != 0u) { return; }
            moving_dist = bitcast<f32>(atomicLoad(&closest_distance));
        }
        if (build_pair && in_bounds) {
            voxel_pairs[base] = bitcast<u32>(min_dist);
            voxel_pairs[base + 1u] = bitcast<u32>(second_dist);
            voxel_pairs[base + 2u] = bitcast<u32>(third_dist);
            voxel_pairs[base + 3u] = winner;
            voxel_pairs[base + 4u] = runner_up;
            voxel_pairs[base + 5u] = third;
        }
        min_dist = min(min_dist, moving_dist);
    }

    if (in_bounds) { textureStore(sdf_output, vec3<i32>(tid), vec4<f32>(min_dist, 0.0, 0.0, 0.0)); }
}
