// Same biased segment and endpoint tolerance as analyticLocalVisibility.
// The caller has matched this source and the current static layout.
int worldPointCellVisibility(uint base, WorldLightRecord light, vec3 world, vec3 normal) {
    vec3 n, origin;
    if (!lightRayOrigin(world, normal, light.coneBias.y, n, origin)) return -1;
    vec3 segment = light.positionRange.xyz - origin;
    float dist = length(segment);
    if (!lightFinite1(dist) || dist <= 0.0 || dist > light.positionRange.w || dot(n, segment) <= 0.0)
        return -1;
    vec3 a = abs(segment);
    uint z = a.x >= a.y && a.x >= a.z ? 0u : (a.y >= a.z ? 1u : 2u);
    uint face = 2u*z + (segment[z] > 0.0 ? 1u : 0u);
    vec2 uv = -vec2(segment[(z+1u)%3u], segment[(z+2u)%3u]) / a[z];
    uvec2 xy = uvec2(clamp((uv + 1.0) * 64.0, 0.0, 127.0));
    uint cell = base + 2u*((face*128u + xy.y)*128u + xy.x);
    uint span = worldGrid.words[cell];
    uint gates = worldGrid.words[cell+1u];
    vec4 depth = unpackUnorm4x8(gates) * light.positionRange.w;
    uint count = min(span & 31u, a[z]<depth.x ? 8u : a[z]<depth.y ? 16u : a[z]<depth.z ? 24u : 30u);
    uint at = base + (span >> 5);
    // Count 31 marks a continuation. Only receivers past candidate 30
    // need the extra count, depth bounds and final overflow cutoff.
    if ((span & 31u) == 31u && a[z] >= depth.w) {
        gates = worldGrid.words[at-1u];
        depth = unpackUnorm4x8(gates) * light.positionRange.w;
        count = min(gates & 255u, a[z]<depth.y ? 38u : a[z]<depth.z ? 46u : 54u);
    }
    float scale = max(1.0, dist/32.0);
    float limit = dist/scale + 1e-5;
    vec3 scaled = (segment/dist) * scale;
    for (uint k = 0u; k < count; ++k) {
        uint id = worldGrid.words[at+k], owner = id >> 24u;
        if (light.coneBias.w > 0.0 && light.coneBias.w == float(1u+worldDisplayMeshOwner(owner))) continue;
        int hit = worldStaticBranch(owner, geometryBottom.data[id & 0x00ffffffu], origin, scaled, limit);
        if (hit != 1) return hit;
    }
    // A retained blocker is decisive even where the list overflowed.
    if ((gates >> 24u) != 255u && a[z] >= depth.w) return -1;
    return worldMoversClear(origin, scaled, limit, light.coneBias.w) ? 1 : -1;
}
