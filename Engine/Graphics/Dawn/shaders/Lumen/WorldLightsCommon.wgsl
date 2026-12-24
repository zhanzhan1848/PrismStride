// WorldLightsCommon.wgsl — Frozen V5 WorldLights / AnalyticLightVisibility /
// OpaqueSegment / WorldShadowAtlas equations for Dawn Native & Browser WebGPU.
// Binary ABI matches WorldLightSnapshot.h (16B header + 112B records) and
// GeometryFirstHit.h (48B nodes/triangles, 64B instances).
//
// Group 1 binds the shared 5 read-only storage buffers so every consumer stays
// within the WebGPU 1.0 specification floor of 8 storage buffers per stage.

struct GeometryNode {
    lo: vec4<f32>,
    hi: vec4<f32>,
    links: vec4<u32>,
}

struct GeometryTriangle {
    a: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
}

struct GeometryInstance {
    inverse0: vec4<f32>,
    inverse1: vec4<f32>,
    inverse2: vec4<f32>,
    identity: vec4<u32>,
}

struct WorldLightRecord {
    positionRange: vec4<f32>,
    colorIntensity: vec4<f32>,
    directionOuter: vec4<f32>,
    coneBias: vec4<f32>,
    identity: vec4<u32>,
    halfRightArea: vec4<f32>,
    halfUpSides: vec4<f32>,
}

struct WorldLightsBuffer {
    // x: version | (skySamples << 16), y: count, z: geometryReady,
    // w: shadowPages | (rectSampleSideOverride << 16)
    header: vec4<u32>,
    // P4_AUDIT_FIELDS
    words: array<u32>,
}

struct WorldShadowPage {
    vp: mat4x4<f32>,
    owner: vec4<u32>, // snapshot index, full entity ID, cube face, type
}

@group(1) @binding(0) var<storage, read> worldLights: WorldLightsBuffer;
@group(1) @binding(1) var<storage, read> geometryTop: array<GeometryNode>;
@group(1) @binding(2) var<storage, read> geometryBottom: array<GeometryNode>;
@group(1) @binding(3) var<storage, read> geometryTriangles: array<GeometryTriangle>;
@group(1) @binding(4) var<storage, read> geometryInstances: array<GeometryInstance>;

const WL_PI: f32 = 3.141592653589793;

fn wlFinite1(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn wlFinite3(v: vec3<f32>) -> bool {
    return wlFinite1(v.x) && wlFinite1(v.y) && wlFinite1(v.z);
}

fn wlFinite4(v: vec4<f32>) -> bool {
    return wlFinite1(v.x) && wlFinite1(v.y) && wlFinite1(v.z) && wlFinite1(v.w);
}

fn wlDiffOfProducts(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}

fn wlTriangleNormal(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        wlDiffOfProducts(a.y, b.z, a.z, b.y),
        wlDiffOfProducts(a.z, b.x, a.x, b.z),
        wlDiffOfProducts(a.x, b.y, a.y, b.x)
    );
}

fn wlNodeValid(node: GeometryNode) -> bool {
    return wlFinite3(node.lo.xyz) && wlFinite3(node.hi.xyz) && all(node.lo.xyz <= node.hi.xyz);
}

fn wlGeometryBox(node: GeometryNode, o: vec3<f32>, d: vec3<f32>, nearIn: f32, farIn: f32) -> bool {
    var nearT = nearIn;
    var farT = farIn;
    for (var k = 0u; k < 3u; k++) {
        if (d[k] == 0.0) {
            if (o[k] < node.lo[k] || o[k] > node.hi[k]) { return false; }
        } else {
            let a = (node.lo[k] - o[k]) / d[k];
            let b = (node.hi[k] - o[k]) / d[k];
            nearT = max(nearT, min(a, b));
            farT = min(farT, max(a, b));
            if (nearT > farT) { return false; }
        }
    }
    return true;
}

struct WlTriHit {
    status: i32, // -1 unknown, 0 miss, 1 hit
    t: f32,
    u: f32,
    v: f32,
}

fn wlTriangleHit(tri: GeometryTriangle, localOrigin: vec3<f32>, localDirection: vec3<f32>,
                 nearT: f32, farT: f32) -> WlTriHit {
    var res: WlTriHit;
    res.status = -1;
    res.t = farT;
    res.u = 0.0;
    res.v = 0.0;
    if (!wlFinite3(tri.a.xyz) || !wlFinite3(tri.e1.xyz) || !wlFinite3(tri.e2.xyz)) { return res; }
    let p = cross(localDirection, tri.e2.xyz);
    let det = dot(tri.e1.xyz, p);
    if (!wlFinite1(det)) { return res; }
    if (det == 0.0) { res.status = 0; return res; }
    let delta = localOrigin - tri.a.xyz;
    let u = dot(delta, p) / det;
    if (!wlFinite1(u)) { return res; }
    if (u < 0.0 || u > 1.0) { res.status = 0; return res; }
    let q = cross(delta, tri.e1.xyz);
    let v = dot(localDirection, q) / det;
    if (!wlFinite1(v)) { return res; }
    if (v < 0.0 || u + v > 1.0) { res.status = 0; return res; }
    let normal = wlTriangleNormal(tri.e1.xyz, tri.e2.xyz);
    let planeDet = dot(localDirection, normal);
    if (!wlFinite3(normal) || !wlFinite1(planeDet) || planeDet == 0.0) { return res; }
    let t = dot(tri.a.xyz - localOrigin, normal) / planeDet;
    if (!wlFinite1(t)) { return res; }
    if (t < nearT || t > farT) { res.status = 0; return res; }
    res.status = 1;
    res.t = t;
    res.u = u;
    res.v = v;
    return res;
}

// Any-hit opaque segment query against the software BVH.
// Returns 1 = occluded, 0 = clear, -1 = unknown/endpoint/invalid.
fn wlEnvironmentAnyHit(origin: vec3<f32>, direction: vec3<f32>, nearT: f32, farT: f32,
                       skipOwner: u32) -> i32 {
    if (!wlFinite3(origin) || !wlFinite3(direction) || !wlFinite1(nearT) || !wlFinite1(farT) ||
        nearT < 0.0 || farT <= nearT || dot(direction, direction) <= 0.0) {
        return -1;
    }
    let topN = arrayLength(&geometryTop);
    let botN = arrayLength(&geometryBottom);
    let triN = arrayLength(&geometryTriangles);
    let instN = arrayLength(&geometryInstances);
    if (topN == 0u || botN == 0u || triN == 0u || instN == 0u) { return -1; }

    var endpoint = false;
    var topStack: array<u32, 64>;
    var topSize = 1u;
    var topVisited = 0u;
    topStack[0] = 0u;

    loop {
        if (topSize == 0u) { break; }
        if (topVisited >= topN) { return -1; }
        topVisited++;
        topSize--;
        let at = topStack[topSize];
        if (at >= topN) { return -1; }
        let node = geometryTop[at];
        if (!wlNodeValid(node)) { return -1; }
        if (!wlGeometryBox(node, origin, direction, nearT, farT)) { continue; }
        if (node.links.w == 0u) {
            if (topSize + 2u > 64u || node.links.x >= topN || node.links.y >= topN) { return -1; }
            topStack[topSize] = node.links.x; topSize++;
            topStack[topSize] = node.links.y; topSize++;
            continue;
        }
        if (node.links.w != 1u || node.links.z >= instN) { return -1; }
        let inst = geometryInstances[node.links.z];
        if (!wlFinite4(inst.inverse0) || !wlFinite4(inst.inverse1) || !wlFinite4(inst.inverse2)) { return -1; }
        let invDet = dot(inst.inverse0.xyz, cross(inst.inverse1.xyz, inst.inverse2.xyz));
        if (!wlFinite1(invDet) || invDet == 0.0) { return -1; }
        let localO = vec3<f32>(
            dot(inst.inverse0, vec4<f32>(origin, 1.0)),
            dot(inst.inverse1, vec4<f32>(origin, 1.0)),
            dot(inst.inverse2, vec4<f32>(origin, 1.0))
        );
        let localD = vec3<f32>(
            dot(inst.inverse0.xyz, direction),
            dot(inst.inverse1.xyz, direction),
            dot(inst.inverse2.xyz, direction)
        );
        let d2 = dot(localD, localD);
        if (!wlFinite3(localO) || !wlFinite3(localD) || !wlFinite1(d2) || d2 <= 0.0) { return -1; }

        var botStack: array<u32, 64>;
        var botSize = 1u;
        var botVisited = 0u;
        botStack[0] = inst.identity.x;
        loop {
            if (botSize == 0u) { break; }
            if (botVisited >= botN) { return -1; }
            botVisited++;
            botSize--;
            let bi = botStack[botSize];
            if (bi >= botN) { return -1; }
            let b = geometryBottom[bi];
            if (!wlNodeValid(b)) { return -1; }
            if (!wlGeometryBox(b, localO, localD, nearT, farT)) { continue; }
            if (b.links.w == 0u) {
                if (botSize + 2u > 64u || b.links.x >= botN || b.links.y >= botN) { return -1; }
                botStack[botSize] = b.links.x; botSize++;
                botStack[botSize] = b.links.y; botSize++;
                continue;
            }
            if (b.links.z > triN || b.links.w > triN - b.links.z) { return -1; }
            for (var i = 0u; i < b.links.w; i++) {
                let tri = geometryTriangles[b.links.z + i];
                let hit = wlTriangleHit(tri, localO, localD, nearT, farT);
                if (hit.status < 0) { return -1; }
                if (hit.status == 0) { continue; }
                if (hit.t >= farT - 2e-5 && hit.t > nearT + 2e-5 &&
                    skipOwner != 0xffffffffu && inst.identity.y == skipOwner) {
                    continue;
                }
                if (hit.t <= nearT + 2e-5 || hit.t >= farT - 2e-5) {
                    endpoint = true;
                    continue;
                }
                return 1;
            }
        }
    }
    return select(0, -1, endpoint);
}

struct WlClosestHit {
    status: i32,     // -1 unknown, 0 miss, 1 hit
    t: f32,
    owner: u32,
    primitive: u32,
    worldNormal: vec3<f32>,
    bary: vec2<f32>,
    front: bool,
}

// WGSL has no preprocessor. Set false to drain each BLAS before stepping the TLAS.
const PRIMAL_GI_COHERENT_BVH = true;

fn wlClosestBox(n: GeometryNode, o: vec3<f32>, d: vec3<f32>, nearT: f32, farT: f32) -> bool {
    // World and instance directions have already passed the finite check.
    if (PRIMAL_GI_COHERENT_BVH && all(d != vec3<f32>(0.0))) {
        let a = (n.lo.xyz - o) / d;
        let b = (n.hi.xyz - o) / d;
        let t0 = min(a, b);
        let t1 = max(a, b);
        return max(max(max(nearT, t0.x), t0.y), t0.z) <= min(min(min(farT, t1.x), t1.y), t1.z);
    }
    return wlGeometryBox(n, o, d, nearT, farT);
}

// Closest-hit traversal against the software BVH (for 1-bounce world GI).
fn wlGeometryFirstHit(origin: vec3<f32>, direction: vec3<f32>, nearT: f32, farT: f32) -> WlClosestHit {
    var out: WlClosestHit;
    out.status = -1;
    out.t = farT;
    out.owner = 0u;
    out.primitive = 0xffffffffu;
    out.worldNormal = vec3<f32>(0.0, 1.0, 0.0);
    out.bary = vec2<f32>(0.0);
    out.front = true;

    let topN = arrayLength(&geometryTop);
    let botN = arrayLength(&geometryBottom);
    let triN = arrayLength(&geometryTriangles);
    let instN = arrayLength(&geometryInstances);
    if (topN == 0u || botN == 0u || triN == 0u || instN == 0u ||
        !wlFinite3(origin) || !wlFinite3(direction) || !wlFinite1(nearT) || !wlFinite1(farT) ||
        nearT < 0.0 || farT < nearT || dot(direction, direction) == 0.0) {
        return out;
    }

    var bestT = farT;
    var found = false;
    var ts: array<u32, 64>;
    var tp = 1u;
    var topVisited = 0u;
    ts[0] = 0u;

    var bs: array<u32, 64>;
    var bp = 0u;
    var botVisited = 0u;
    var inst: GeometryInstance;
    var localO: vec3<f32>;
    var localD: vec3<f32>;
    var invDet: f32;
    loop {
        if (bp == 0u) {
            if (tp == 0u) { break; }
            if (topVisited >= topN) { out.status = -1; return out; }
            topVisited++;
            tp--;
            let at = ts[tp];
            if (at >= topN) { out.status = -1; return out; }
            let n = geometryTop[at];
            if (!wlNodeValid(n)) { out.status = -1; return out; }
            if (!wlClosestBox(n, origin, direction, nearT, bestT)) { continue; }
            if (n.links.w == 0u) {
                if (tp + 2u > 64u || n.links.x >= topN || n.links.y >= topN) { out.status = -1; return out; }
                ts[tp] = n.links.x; tp++;
                ts[tp] = n.links.y; tp++;
                continue;
            }
            if (n.links.z >= instN) { out.status = -1; return out; }
            inst = geometryInstances[n.links.z];
            localO = vec3<f32>(
                dot(inst.inverse0, vec4<f32>(origin, 1.0)),
                dot(inst.inverse1, vec4<f32>(origin, 1.0)),
                dot(inst.inverse2, vec4<f32>(origin, 1.0))
            );
            localD = vec3<f32>(
                dot(inst.inverse0.xyz, direction),
                dot(inst.inverse1.xyz, direction),
                dot(inst.inverse2.xyz, direction)
            );
            if (!wlFinite3(localO) || !wlFinite3(localD)) { out.status = -1; return out; }
            invDet = dot(inst.inverse0.xyz, cross(inst.inverse1.xyz, inst.inverse2.xyz));
            botVisited = 0u;
            bs[0] = inst.identity.x;
            bp = 1u;
            if (PRIMAL_GI_COHERENT_BVH) { continue; }
        }
        loop {
            if (botVisited >= botN) { out.status = -1; return out; }
            botVisited++;
            bp--;
            let bi = bs[bp];
            if (bi >= botN) { out.status = -1; return out; }
            let b = geometryBottom[bi];
            if (!wlNodeValid(b)) { out.status = -1; return out; }
            if (!wlClosestBox(b, localO, localD, nearT, bestT)) { continue; }
            if (b.links.w == 0u) {
                if (bp + 2u > 64u || b.links.x >= botN || b.links.y >= botN) { out.status = -1; return out; }
                bs[bp] = b.links.x; bp++;
                bs[bp] = b.links.y; bp++;
                continue;
            }
            if (b.links.z > triN || b.links.w > triN - b.links.z) { out.status = -1; return out; }
            for (var i = 0u; i < b.links.w; i++) {
                let tri = geometryTriangles[b.links.z + i];
                let p = cross(localD, tri.e2.xyz);
                let det = dot(tri.e1.xyz, p);
                if (det == 0.0) { continue; }
                let v = localO - tri.a.xyz;
                let u = dot(v, p) / det;
                if (u < 0.0 || u > 1.0) { continue; }
                let q = cross(v, tri.e1.xyz);
                let bary = dot(localD, q) / det;
                let normal = wlTriangleNormal(tri.e1.xyz, tri.e2.xyz);
                let planeDet = dot(localD, normal);
                if (planeDet == 0.0) { out.status = -1; return out; }
                let t = dot(tri.a.xyz - localO, normal) / planeDet;
                if (!wlFinite1(t) || !wlFinite1(u) || !wlFinite1(bary)) { out.status = -1; return out; }
                if (bary < 0.0 || u + bary > 1.0 || t < nearT || t > bestT) { continue; }
                let primitive = bitcast<u32>(tri.a.w);
                if (found && t == bestT && (inst.identity.y > out.owner ||
                    (inst.identity.y == out.owner && primitive >= out.primitive))) { continue; }
                let worldN = vec3<f32>(
                    dot(vec3<f32>(inst.inverse0.x, inst.inverse1.x, inst.inverse2.x), normal),
                    dot(vec3<f32>(inst.inverse0.y, inst.inverse1.y, inst.inverse2.y), normal),
                    dot(vec3<f32>(inst.inverse0.z, inst.inverse1.z, inst.inverse2.z), normal)
                );
                let scale = max(abs(worldN.x), max(abs(worldN.y), abs(worldN.z)));
                if (!wlFinite3(worldN) || scale <= 0.0) { out.status = -1; return out; }
                bestT = t;
                found = true;
                out.t = t;
                out.owner = inst.identity.y;
                out.primitive = primitive;
                out.worldNormal = normalize(worldN / scale);
                out.bary = vec2<f32>(u, bary);
                out.front = (planeDet * invDet) < 0.0;
            }
            continuing {
                break if PRIMAL_GI_COHERENT_BVH || bp == 0u;
            }
        }
    }
    out.status = select(0, 1, found);
    return out;
}

fn wlSceneAvailable(geometryReady: bool) -> bool {
    return geometryReady && arrayLength(&geometryTop) > 0u && arrayLength(&geometryBottom) > 0u &&
           arrayLength(&geometryTriangles) > 0u && arrayLength(&geometryInstances) > 0u;
}

struct WlRayOrigin {
    valid: bool,
    unitNormal: vec3<f32>,
    origin: vec3<f32>,
}

fn wlMakeRayOrigin(p: vec3<f32>, n: vec3<f32>, bias: f32) -> WlRayOrigin {
    var out: WlRayOrigin;
    out.valid = false;
    out.unitNormal = vec3<f32>(0.0, 1.0, 0.0);
    out.origin = p;
    let nLen = length(n);
    if (!wlFinite3(p) || !wlFinite1(nLen) || nLen <= 0.0 || !wlFinite1(bias) || bias < 0.0) { return out; }
    out.unitNormal = n / nLen;
    out.origin = p + out.unitNormal * bias;
    out.valid = wlFinite3(out.origin);
    return out;
}

fn wlSegmentVisibility(origin: vec3<f32>, direction: vec3<f32>, farT: f32, skipOwner: u32) -> i32 {
    let metresPerT = max(1.0, farT / 32.0);
    let hit = wlEnvironmentAnyHit(origin, direction * metresPerT, 0.0, farT / metresPerT + 1e-5, skipOwner);
    return select(1 - hit, -1, hit < 0);
}

fn wlAnalyticLocalVisibility(position: vec3<f32>, geometricNormal: vec3<f32>, lightPosition: vec3<f32>,
                             receiverBias: f32, geometryReady: bool, skipOwner: u32) -> i32 {
    let ro = wlMakeRayOrigin(position, geometricNormal, receiverBias);
    if (!wlSceneAvailable(geometryReady) || !wlFinite3(lightPosition) || !ro.valid) { return -1; }
    if (all(lightPosition == position)) { return -1; }
    if (dot(ro.unitNormal, lightPosition - position) <= 0.0) { return 0; }
    let seg = lightPosition - ro.origin;
    let dist = length(seg);
    if (!wlFinite1(dist) || dist <= 0.0 || dot(seg, ro.unitNormal) <= 0.0) { return -1; }
    return wlSegmentVisibility(ro.origin, seg / dist, dist, skipOwner);
}

fn wlAnalyticDirectionalVisibility(position: vec3<f32>, geometricNormal: vec3<f32>, towardLight: vec3<f32>,
                                   receiverBias: f32, geometryReady: bool) -> i32 {
    let ro = wlMakeRayOrigin(position, geometricNormal, receiverBias);
    let dirLen = length(towardLight);
    if (!wlSceneAvailable(geometryReady) || !wlFinite1(dirLen) || dirLen <= 0.0 || !ro.valid) { return -1; }
    let dir = towardLight / dirLen;
    if (dot(ro.unitNormal, dir) <= 0.0) { return 0; }
    let root = geometryTop[0];
    if (!wlNodeValid(root)) { return -1; }
    let radius = length(max(abs(root.lo.xyz - ro.origin), abs(root.hi.xyz - ro.origin)));
    let farT = radius + max(0.001, radius * 1e-5);
    if (!wlFinite1(farT)) { return -1; }
    return wlSegmentVisibility(ro.origin, dir, farT, 0xffffffffu);
}

// WLM2 and WLG2 follow the N authored records in the same storage range.
// All offsets below address 32-bit words after the header (and optional audit).
fn wlWords4(at: u32) -> vec4<u32> {
    return vec4<u32>(worldLights.words[at], worldLights.words[at + 1u],
                     worldLights.words[at + 2u], worldLights.words[at + 3u]);
}

fn wlRecord(index: u32) -> WorldLightRecord {
    let base = index * 28u;
    return WorldLightRecord(bitcast<vec4<f32>>(wlWords4(base)),
                            bitcast<vec4<f32>>(wlWords4(base + 4u)),
                            bitcast<vec4<f32>>(wlWords4(base + 8u)),
                            bitcast<vec4<f32>>(wlWords4(base + 12u)),
                            wlWords4(base + 16u),
                            bitcast<vec4<f32>>(wlWords4(base + 20u)),
                            bitcast<vec4<f32>>(wlWords4(base + 24u)));
}

fn wlAnalyticCount() -> u32 {
    if ((worldLights.header.x & 0xffffu) != 2u) { return 0u; }
    return min(worldLights.header.y, arrayLength(&worldLights.words) / 28u);
}

struct WorldLightCandidates {
    count: u32,
    route: u32, // 0 full, 1 grid, 2 overflow, 3 damaged, 4 outside or imprecise
    first: u32,
    localEnd: u32,
    globalFirst: u32,
    globalEnd: u32,
}

fn wlFull(count: u32, route: u32) -> WorldLightCandidates {
    return WorldLightCandidates(count, route, 0u, 0u, 0u, 0u);
}

// Advance through two disjoint lists in the same order as the full light table.
fn wlCandidateIndex(list: ptr<function, WorldLightCandidates>, ordinal: u32) -> u32 {
    if ((*list).route != 1u) { return ordinal; }
    let g = (*list).globalFirst;
    let l = (*list).first;
    if (g < (*list).globalEnd && (l == (*list).localEnd || worldLights.words[g] < worldLights.words[l])) {
        (*list).globalFirst++;
        return worldLights.words[g];
    }
    (*list).first++;
    return worldLights.words[l];
}

fn wlCandidates(p: vec3<f32>) -> WorldLightCandidates {
    let count = wlAnalyticCount();
    let size = arrayLength(&worldLights.words);
    let trailer = count * 28u;
    if (size == trailer || count == 0u) { return wlFull(count, 0u); }

    let bad = wlFull(count, 3u);
    let grid = trailer + 10u;
    let header = 52u;
    if (size < grid + header) { return bad; }
    let words = size - grid;
    if (any(wlWords4(trailer) != vec4<u32>(0x574c4d32u, 1u, words, count)) ||
        any(wlWords4(grid) != vec4<u32>(0x574c4732u, 1u, words, count)) ||
        worldLights.words[grid + 4u] != 4u || worldLights.words[grid + 5u] != 16u) { return bad; }
    // Table version, light snapshot and scene epoch are independent 64-bit pairs.
    for (var i = 0u; i < 6u; i++) {
        if (worldLights.words[trailer + 4u + i] != worldLights.words[grid + 10u + i]) { return bad; }
    }

    let cap = worldLights.words[grid + 6u];
    let globals = worldLights.words[grid + 7u];
    let globalCount = worldLights.words[grid + 8u];
    let firstCell = bitcast<f32>(worldLights.words[grid + 9u]);
    let layerWords = 4096u * (2u + cap);
    if (cap == 0u || cap > 256u || globals != header + 4u * layerWords ||
        globals > words || globalCount != words - globals || globalCount > count ||
        !wlFinite1(firstCell) || firstCell <= 0.0) { return bad; }

    for (var level = 0u; level < 4u; level++) {
        let d = grid + 16u + level * 9u;
        let origin = bitcast<vec3<i32>>(wlWords4(d).xyz);
        let metres = bitcast<vec3<f32>>(wlWords4(d + 3u).xyz);
        let inv = bitcast<f32>(worldLights.words[d + 6u]);
        let dir = worldLights.words[d + 7u];
        let slots = worldLights.words[d + 8u];
        let width = firstCell * f32(1u << level);
        if (dir != header + level * layerWords || slots != dir + 8192u ||
            any(origin > vec3<i32>(2147483631)) || any(metres != vec3<f32>(origin) * width) ||
            inv != 1.0 / width || !(inv > 0.0)) { return bad; }
        let q = p * inv;
        if (!wlFinite3(q) || any(abs(q) >= vec3<f32>(8388608.0))) { return wlFull(count, 4u); }
        let c = vec3<i32>(floor(q));
        if (any(c < origin) || any(c >= origin + vec3<i32>(16))) { continue; }

        let ring = bitcast<vec3<u32>>(c) & vec3<u32>(15u);
        let slot = ring.x | (ring.y << 4u) | (ring.z << 8u);
        let hashes = bitcast<vec3<u32>>(c) * vec3<u32>(73856093u, 19349663u, 83492791u);
        let cell = grid + dir + 2u * slot;
        if (worldLights.words[cell + 1u] != (hashes.x ^ hashes.y ^ hashes.z)) { return bad; }
        let n = worldLights.words[cell];
        if (n == 0xffffffffu) { return wlFull(count, 2u); }
        if (n > cap || n > count - globalCount) { return bad; }

        // Check the entire merge before adding light, so a bad last index cannot double-count.
        let first = grid + slots + slot * cap;
        let list = WorldLightCandidates(n + globalCount, 1u, first, first + n, grid + globals, size);
        var cursor = list;
        var previous = 0u;
        for (var i = 0u; i < list.count; i++) {
            let index = wlCandidateIndex(&cursor, i);
            if (index >= count || (i != 0u && index <= previous)) { return bad; }
            previous = index;
        }
        return list;
    }
    return wlFull(count, 4u);
}

fn wlRectSampleSide() -> u32 {
    let ov = worldLights.header.w >> 16u;
    return select(8u, clamp(ov, 2u, 8u), ov > 0u);
}

fn wlShadowPageCount() -> u32 {
    return worldLights.header.w & 0xffffu;
}

fn wlLightSampleCount(index: u32) -> u32 {
    if (index >= wlAnalyticCount()) { return 0u; }
    let side = wlRectSampleSide();
    return select(1u, side * side, worldLights.words[index * 28u + 17u] == 3u);
}

struct WlLightSample {
    valid: bool,
    L: vec3<f32>,
    incoming: vec3<f32>,
}

// Pure BVH analytic light sample evaluation (used by AnalyticLightVisibility,
// SurfaceCache, WorldBounceReference, and as fallback for DeferredLighting).
fn wlSampleLightBVH(index: u32, sampleIndex: u32, world: vec3<f32>, normal: vec3<f32>) -> WlLightSample {
    var out: WlLightSample;
    out.valid = false;
    out.L = vec3<f32>(0.0, 1.0, 0.0);
    out.incoming = vec3<f32>(0.0);
    if (index >= wlAnalyticCount()) { return out; }

    let light = wlRecord(index);
    let ltype = light.identity.y;
    var attenuation = 1.0;
    var source = light.positionRange.xyz;
    let rectSide = wlRectSampleSide();
    let rectCount = rectSide * rectSide;

    if (ltype == 3u) {
        let cell = vec2<f32>(f32(sampleIndex % rectSide), f32(sampleIndex / rectSide));
        let uv = (cell + vec2<f32>(0.5)) * (2.0 / f32(rectSide)) - 1.0;
        source += uv.x * light.halfRightArea.xyz + uv.y * light.halfUpSides.xyz;
    }

    var L: vec3<f32>;
    if (ltype == 0u) {
        if (dot(light.directionOuter.xyz, light.directionOuter.xyz) < 1e-12) { return out; }
        L = -normalize(light.directionOuter.xyz);
    } else {
        let delta = source - world;
        let d2 = dot(delta, delta);
        let radius = light.positionRange.w;
        if (d2 <= 1e-12 || (radius > 0.0 && d2 >= radius * radius)) { return out; }
        L = delta * inverseSqrt(d2);
        if (light.identity.w != 0u) {
            attenuation = 1.0 / max(d2, 1e-4);
            if (radius > 0.0) {
                attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / radius);
            }
        } else {
            if (radius <= 0.0) { return out; }
            attenuation = 1.0 - d2 / (radius * radius);
        }
        if (ltype == 3u) {
            var emitCos = dot(normalize(light.directionOuter.xyz), -L);
            emitCos = select(max(emitCos, 0.0), abs(emitCos), light.halfUpSides.w > 0.5);
            attenuation *= emitCos * light.halfRightArea.w / f32(rectCount);
        }
        if (ltype == 2u) {
            if (dot(light.directionOuter.xyz, light.directionOuter.xyz) < 1e-12) { return out; }
            let cosine = dot(normalize(light.directionOuter.xyz), -L);
            let inner = light.coneBias.x;
            let outer = light.directionOuter.w;
            if (inner == outer) {
                attenuation *= select(0.0, 1.0, cosine >= outer);
            } else {
                attenuation *= smoothstep(outer, inner, cosine);
            }
        }
    }

    if (attenuation <= 0.0 || dot(normal, L) <= 0.0 || light.colorIntensity.w <= 0.0) { return out; }

    if (light.identity.z != 0u) {
        let ready = worldLights.header.z == 1u;
        var skipOwner = 0xffffffffu;
        if (ltype == 3u && light.coneBias.w > 0.0) {
            skipOwner = u32(light.coneBias.w) - 1u;
        }
        var vis: i32;
        if (ltype == 0u) {
            vis = wlAnalyticDirectionalVisibility(world, normal, L, light.coneBias.y, ready);
        } else {
            vis = wlAnalyticLocalVisibility(world, normal, source, light.coneBias.y, ready, skipOwner);
        }
        if (vis != 1) { return out; }
    }

    out.valid = true;
    out.L = L;
    out.incoming = light.colorIntensity.rgb * (light.colorIntensity.w * attenuation);
    return out;
}
