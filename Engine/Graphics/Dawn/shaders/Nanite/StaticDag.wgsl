// Vulkan Player only. All links are indices in the read-only vec4 table at
// binding 3. The CPU validates the complete table before making it visible.
const DAG_NO_GROUP = 0xffffffffu;

// Project the local box using the absolute row support. Retain uncertain
// boxes, including those touching the eye plane, for Stage 4's sphere test.
fn dag_outside(center: vec3<f32>, extent: vec3<f32>, world: mat4x4<f32>,
               rows: mat4x4<f32>) -> bool {
    let point = world * vec4<f32>(center, 1.0);
    let clip = uniforms.projection_matrix * (uniforms.view_matrix * point);
    let world_bound = magnitude_bound(world, vec4<f32>(abs(center) + extent, 1.0));
    let view_bound = magnitude_bound(uniforms.view_matrix, world_bound);
    let error = (64.0 / 8388608.0) * (magnitude_bound(uniforms.projection_matrix, view_bound) + 1.0);
    let dw = dot(abs(rows[3].xyz), extent) + error.w;
    let dxy = vec2<f32>(dot(abs(rows[0].xyz), extent), dot(abs(rows[1].xyz), extent)) + error.xy;
    let guard = vec2<f32>(uniforms.clip_guard_x, uniforms.clip_guard_y);
    return clip.w < -dw || (clip.w > dw && any(abs(clip.xy) > guard * (clip.w + dw) + dxy));
}

// This is the same decision for both sides of a refinement link. A terminal
// group (including depth producers pinned by the CPU) must always refine.
fn dag_refine(group: u32, world: mat4x4<f32>, scale: f32, limit: f32) -> bool {
    let error = bitcast<f32>(dag[group + 1u].x);
    if (error >= 1.0e30) { return true; }
    let sphere = bitcast<vec4<f32>>(dag[group]);
    let center = (world * vec4<f32>(sphere.xyz, 1.0)).xyz;
    let distance_to_eye = length(center - uniforms.camera_position.xyz) - sphere.w * scale;
    let projection = abs(uniforms.projection_matrix[1].y) * 0.5 * f32(uniforms.static_hzb_size.y);
    return (error * scale / max(distance_to_eye, uniforms.near_plane)) * projection > limit;
}

@compute @workgroup_size(64, 1, 1)
fn stage4_dag_bvh4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let header = dag[0]; // task count, pixel error, first task row, reserved
    // Eight adjacent lanes take the same traversal path. They process
    // distinct members of a group without any shared-memory barriers.
    let index = gid.x / 8u;
    let lane = gid.x % 8u;
    if (index >= header.x) { return; }
    let task = dag[header.z + index];
    let base = uniforms.global_cluster_base;
    let end = base + uniforms.cluster_count;
    let first = max(base, task.z);
    if (first >= min(end, task.z + task.w)) { return; }
    let owner = cluster_map[first - base].instanceIndex;
    if (owner >= uniforms.instance_count || load_instance_vis(owner).is_visible == 0u) { return; }
    let inst = instances[owner];
    if (inst.meta1.y != 2u) { return; }
    let world = inst.world_matrix;
    let rows = transpose(uniforms.view_projection_matrix * world);
    let scale = max(length(world[0].xyz), max(length(world[1].xyz), length(world[2].xyz)));
    let limit = bitcast<f32>(header.y);

    // The four child records of a BVH node are threaded in depth-first
    // order. Missing a child advances past its entire subtree, without a
    // per-invocation stack or an append queue shared between workgroups.
    var pc = task.x;
    while (pc < task.y) {
        let box = dag[pc];
        let size = dag[pc + 1u];
        if (uniforms.clip_guard_x > 0.0 &&
            dag_outside(bitcast<vec3<f32>>(box.xyz), bitcast<vec3<f32>>(size.xyz), world, rows)) {
            pc = box.w;
            continue;
        }
        let refs = dag[pc + 2u].x;
        pc += 3u;
        if (size.w == 0u) { continue; }

        // The loader verifies one owning group per leaf range. All members
        // have the same depth, so zero error can skip a whole parent range
        // even when its simplification happens to have zero residual.
        let groups = dag[dag[refs].w].xy;
        let original = groups.y == DAG_NO_GROUP;
        if (limit <= 0.0) {
            if (!original) { continue; }
        } else if (!dag_refine(groups.x, world, scale, limit)) {
            continue;
        }
        for (var i = lane; i < size.w; i += 8u) {
            let entry = dag[refs + i];
            // One original slot per candidate, including across a split
            // instance. Stage 0 set word 1 to the sentinel in every slot.
            if (entry.x < base || entry.x >= end) { continue; }
            if (!original && dag_refine(dag[entry.w].y, world, scale, limit)) { continue; }
            let row = (entry.x - base) * 12u;
            cluster_visibility[row + 1u] = entry.y;
            cluster_visibility[row + 3u] = entry.z;
        }
    }
}
