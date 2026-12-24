// WorldBounceReference.wgsl — Frozen V5 one-bounce dynamic GI receiver integration
// (cosine + spotlight guided MIS, 8px fine-field phase splitting, 16-phase spacetimeRank64,
// exact depth/normal reuse) for Dawn Native & Browser WebGPU.
// Total storage buffers = 8 (owners, cards, history in group 0 + 5 in group 1),
// strictly <= WebGPU 1.0 specification floor of 8.
// #include "Lumen/WorldLightsCommon.wgsl"

struct BounceView {
    inverseViewProjection: mat4x4<f32>,
    jitter: vec4<f32>, // xy: raster jitter, z: first coarse tile row (normally 0)
    counts: vec4<u32>, // x: cards, y: owners, z: sample count, w: phase flags
    forward: array<mat4x4<f32>, 16>,
    poses: array<vec4<f32>, 16>,
}

struct BounceOwnerMaterial {
    // rgb = linear diffuse albedo fallback (used when no card covers hit), w = doubleSided/flags
    albedoFlags: vec4<f32>,
    // rgb = linear emissive radiance, w = hasCardRange (0 or 1)
    emissiveMeta: vec4<f32>,
    // x = firstCard, y = endCard, z = unused, w = unused
    cardRange: vec4<u32>,
}

struct BounceCard {
    center: vec4<f32>,
    extent: vec4<f32>,
    placement: vec4<u32>, // x: axis | (dir<<8), y: resolution, z: atlas_x, w: atlas_y
    owner: vec4<u32>,     // x: mesh_instance_id
}

struct ReceiverHistory {
    key: vec4<u32>,
    irradiance: vec4<u32>,
}

@group(0) @binding(0) var receiverDepth: texture_depth_2d;
@group(0) @binding(1) var receiverNormal: texture_2d<f32>;
@group(0) @binding(2) var cardDepth: texture_2d<f32>;
@group(0) @binding(3) var cardAlbedo: texture_2d<f32>;
@group(0) @binding(4) var cardNormal: texture_2d<f32>;
@group(0) @binding(5) var outputIrradiance: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<uniform> frame: BounceView;
@group(0) @binding(7) var<storage, read> owners: array<BounceOwnerMaterial>;
@group(0) @binding(8) var<storage, read> cards: array<BounceCard>;
@group(0) @binding(9) var<storage, read_write> history: array<ReceiverHistory>;

var<workgroup> sums: array<vec4<f32>, 64>;
var<workgroup> sharedCounts: array<u32, 64>;
var<workgroup> sharedSpotLane: atomic<u32>;
var<workgroup> guideCone: vec4<f32>;

fn octEncode(n: vec3<f32>) -> vec2<f32> {
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return p * 0.5 + 0.5;
}

fn octDecode(uv: vec2<f32>) -> vec3<f32> {
    let f = uv * 2.0 - 1.0;
    var n = vec3<f32>(f, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0) {
        n = vec3<f32>((1.0 - abs(n.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0)), n.z);
    }
    return normalize(n);
}

fn unitPhase(i: u32) -> f32 {
    return f32(reverseBits(i)) * 2.3283064365386963e-10;
}

fn bayer2x2(p: vec2<u32>) -> u32 {
    let x = p.x & 1u;
    let y = p.y & 1u;
    return ((x ^ y) << 1u) | y;
}

fn bayer4x4(p: vec2<u32>) -> u32 {
    return (bayer2x2(p) << 2u) | bayer2x2(p >> vec2<u32>(1u));
}

fn spacetimeRank64(fxy: vec2<u32>, age: u32) -> u32 {
    return bayer2x2(fxy) + 4u * ((bayer4x4(fxy >> vec2<u32>(1u)) + age) & 15u);
}

fn orientedDirection(axis: vec3<f32>, cosine: f32, angle: f32) -> vec3<f32> {
    let refVec = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(axis.y) < 0.9);
    let tangent = normalize(cross(refVec, axis));
    return axis * cosine + sqrt(max(0.0, 1.0 - cosine * cosine)) *
        (tangent * cos(angle) + cross(axis, tangent) * sin(angle));
}

fn worldAt(pixel: vec2<f32>, depth: f32, dims: vec2<f32>) -> vec3<f32> {
    let ndc = (pixel + 0.5) / dims * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0) - frame.jitter.xy;
    let h = frame.inverseViewProjection * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / h.w;
}

fn receiverPlane(p: vec2<i32>, z: f32, full: vec2<i32>, world: vec3<f32>, fallbackN: vec3<f32>) -> vec3<f32> {
    var axis: array<vec3<f32>, 2>;
    for (var i = 0; i < 2; i++) {
        let d = select(vec2<i32>(0, 1), vec2<i32>(1, 0), i == 0);
        let lo = p - 2 * d;
        let hi = p + 2 * d;
        var left = lo.x >= 0 && lo.y >= 0;
        var right = hi.x < full.x && hi.y < full.y;
        if (!left && !right) { return fallbackN; }
        let zl1 = textureLoad(receiverDepth, clamp(p - d, vec2<i32>(0), full - 1), 0);
        let zl2 = textureLoad(receiverDepth, clamp(lo, vec2<i32>(0), full - 1), 0);
        let zr1 = textureLoad(receiverDepth, clamp(p + d, vec2<i32>(0), full - 1), 0);
        let zr2 = textureLoad(receiverDepth, clamp(hi, vec2<i32>(0), full - 1), 0);
        left = left && zl1 < 1.0 && zl2 < 1.0;
        right = right && zr1 < 1.0 && zr2 < 1.0;
        if (!left && !right) { return fallbackN; }
        let el = abs((z - zl1) - (zl1 - zl2));
        let er = abs((z - zr1) - (zr1 - zr2));
        let useLeft = left && (!right || el < er);
        let pickP = select(hi, lo, useLeft);
        let pickZ = select(zr2, zl2, useLeft);
        axis[i] = worldAt(vec2<f32>(pickP), pickZ, vec2<f32>(full)) - world;
    }
    var plane = cross(axis[0], axis[1]);
    let len2 = dot(plane, plane);
    if (!(len2 > 1e-20)) { return fallbackN; }
    plane = plane * inverseSqrt(len2);
    if (dot(plane, fallbackN) < 0.0) { plane = -plane; }
    return plane;
}

fn spotHitSphere(receiver: vec3<f32>, root: GeometryNode) -> vec4<f32> {
    var selected = 0u;
    var maxWeight = 0.0;
    let count = wlAnalyticCount();
    for (var i = 0u; i < count; i++) {
        let light = wlRecord(i);
        if (light.identity.y != 2u || light.directionOuter.w <= 0.01 || light.directionOuter.w >= 1.0) { continue; }
        let d = light.positionRange.xyz - receiver;
        let w = max(max(light.colorIntensity.r, light.colorIntensity.g), light.colorIntensity.b) *
                light.colorIntensity.a / max(dot(d, d), 0.0001);
        if (w > maxWeight) {
            selected = i;
            maxWeight = w;
        }
    }
    if (maxWeight <= 0.0) { return vec4<f32>(0.0); }
    let light = wlRecord(selected);
    let origin = light.positionRange.xyz;
    let direction = normalize(light.directionOuter.xyz);
    var extent = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01;
    if (light.positionRange.w > 0.0) { extent = min(extent, light.positionRange.w); }
    let hit = wlGeometryFirstHit(origin, direction, 0.0002, extent);
    if (hit.status != 1) { return vec4<f32>(0.0); }
    let cosOuter = light.directionOuter.w;
    let radius2 = hit.t * hit.t * (1.0 - cosOuter * cosOuter) / (cosOuter * cosOuter);
    if (radius2 <= 1e-8) { return vec4<f32>(0.0); }
    return vec4<f32>(origin + hit.t * direction, radius2);
}

fn spotFootprint(receiver: vec3<f32>, root: GeometryNode) -> vec4<f32> {
    let hit = spotHitSphere(receiver, root);
    if (hit.w <= 1e-8) { return vec4<f32>(0.0); }
    let delta = hit.xyz - receiver;
    let dist2 = dot(delta, delta);
    if (dist2 <= hit.w) { return vec4<f32>(0.0); }
    return vec4<f32>(delta * inverseSqrt(dist2), sqrt(max(0.0, 1.0 - hit.w / dist2)));
}

struct HitSurface {
    valid: bool,
    reflectance: vec3<f32>,
    emissive: vec3<f32>,
    normal: vec3<f32>,
}

fn sampleHitSurface(p: vec3<f32>, ray: vec3<f32>, hit: WlClosestHit) -> HitSurface {
    var out: HitSurface;
    out.valid = false;
    out.reflectance = vec3<f32>(0.0);
    out.emissive = vec3<f32>(0.0);
    out.normal = hit.worldNormal;
    if (dot(out.normal, -ray) < 0.0) { out.normal = -out.normal; }

    let ownerCount = min(frame.counts.y, arrayLength(&owners));
    if (hit.owner >= ownerCount) { return out; }
    let mat = owners[hit.owner];
    out.emissive = mat.emissiveMeta.rgb;

    // When Surface Cache cards are populated for this owner, sample card albedo/normal first.
    if (mat.emissiveMeta.w > 0.5 && frame.counts.x > 0u) {
        let limit = min(frame.counts.x, arrayLength(&cards));
        var first = mat.cardRange.x;
        var endIdx = mat.cardRange.y;
        if (endIdx <= first || endIdx > limit) {
            first = 0u;
            endIdx = limit;
        }
        var bestKey = 1e30;
        for (var i = first; i < endIdx; i++) {
            let c = cards[i];
            if (c.owner.x != hit.owner) { continue; }
            let axis = c.placement.x & 255u;
            let sign = select(-1.0, 1.0, ((c.placement.x >> 8u) & 255u) != 0u);
            var cNormal = vec3<f32>(0.0, 0.0, sign);
            if (axis == 0u) { cNormal = vec3<f32>(sign, 0.0, 0.0); }
            else if (axis == 1u) { cNormal = vec3<f32>(0.0, sign, 0.0); }
            if (dot(cNormal, -ray) <= 0.0001) { continue; }
            let local = p - c.center.xyz;
            var uv: vec2<f32>;
            var depthCoord: f32;
            var extDepth: f32;
            if (axis == 0u) {
                uv = vec2<f32>(local.y / max(c.extent.y * 2.0, 1e-5), local.z / max(c.extent.z * 2.0, 1e-5)) + 0.5;
                depthCoord = local.x * sign;
                extDepth = c.extent.x;
            } else if (axis == 1u) {
                uv = vec2<f32>(local.x / max(c.extent.x * 2.0, 1e-5), local.z / max(c.extent.z * 2.0, 1e-5)) + 0.5;
                depthCoord = local.y * sign;
                extDepth = c.extent.y;
            } else {
                uv = vec2<f32>(local.x / max(c.extent.x * 2.0, 1e-5), local.y / max(c.extent.y * 2.0, 1e-5)) + 0.5;
                depthCoord = local.z * sign;
                extDepth = c.extent.z;
            }
            let res = max(c.placement.y & 65535u, 1u);
            let margin = 1.0 / f32(res);
            if (any(uv < vec2<f32>(-margin)) || any(uv > vec2<f32>(1.0 + margin))) { continue; }
            let xy = vec2<i32>(clamp(
                vec2<f32>(f32(c.placement.z), f32(c.placement.w)) + clamp(uv, vec2<f32>(0.0), vec2<f32>(0.9999)) * f32(res),
                vec2<f32>(f32(c.placement.z), f32(c.placement.w)),
                vec2<f32>(f32(c.placement.z + res - 1u), f32(c.placement.w + res - 1u))
            ));
            let ca = textureLoad(cardAlbedo, xy, 0);
            if (ca.a < 0.5) { continue; }
            let cd = textureLoad(cardDepth, xy, 0).r;
            let err = abs(cd - depthCoord);
            if (err > max(0.35, extDepth * 0.5)) { continue; }
            let cn = octDecode(textureLoad(cardNormal, xy, 0).rg);
            if (dot(cn, -ray) <= 0.0) { continue; }
            if (err < bestKey) {
                bestKey = err;
                out.reflectance = ca.rgb;
                out.normal = cn;
                out.valid = true;
            }
        }
        if (out.valid) { return out; }
    }

    // Direct per-instance linear albedo/emissive fallback (exact match for Two-Room & untextured surfaces)
    out.reflectance = mat.albedoFlags.rgb;
    out.valid = true;
    return out;
}

fn incidentRadiance(origin: vec3<f32>, ray: vec3<f32>, farT: f32) -> vec4<f32> {
    let hit = wlGeometryFirstHit(origin, ray, 0.00001, farT);
    if (hit.status == 0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    if (hit.status < 0) { return vec4<f32>(0.0); }

    let p = origin + hit.t * ray;
    let surf = sampleHitSurface(p, ray, hit);
    if (!surf.valid) { return vec4<f32>(0.0); }

    var lightSum = vec3<f32>(0.0);
    if (any(surf.reflectance > vec3<f32>(0.0))) {
        var candidates = wlCandidates(p);
        // P4_AUDIT_BOUNCE
        for (var ordinal = 0u; ordinal < candidates.count; ordinal++) {
            let li = wlCandidateIndex(&candidates, ordinal);
            let sCount = wlLightSampleCount(li);
            for (var s = 0u; s < sCount; s++) {
                let samp = wlSampleLightBVH(li, s, p, surf.normal);
                if (samp.valid) {
                    lightSum += samp.incoming * max(dot(surf.normal, samp.L), 0.0);
                }
            }
        }
    }
    return vec4<f32>(surf.emissive + surf.reflectance * lightSum / WL_PI, 1.0);
}

const PRIMAL_GI_GROUP_AZIMUTH = true;

@compute @workgroup_size(64, 1, 1)
fn world_bounce_reference(
    @builtin(workgroup_id) groupId: vec3<u32>,
    @builtin(local_invocation_index) physicalLane: u32
) {
    var lane = physicalLane;
    // Keep coordinates, phase, history addresses and ray seeds absolute
    // even when the caller issues several dispatches for one integration.
    let tile = vec2<i32>(groupId.xy) + vec2<i32>(0, i32(frame.jitter.z));
    let full = vec2<i32>(textureDimensions(receiverDepth));
    let grid = textureDimensions(outputIrradiance);
    let tileIndex = u32(tile.y) * grid.x + u32(tile.x);
    let phase = frame.counts.w & 0xffu;

    if ((frame.counts.w & 0x200u) != 0u && phase > 0u) {
        // Group even rows before odd rows. Index all history, seeds and reductions by logical lane.
        if (PRIMAL_GI_GROUP_AZIMUTH) {
            lane = (lane & 7u) | ((lane & 24u) << 1u) | ((lane & 32u) >> 2u);
        }
        // Frozen V5 8px fine-field + 16-phase stratified spacetime mode
        let age = phase - 1u;
        let fine = vec2<i32>(grid) * 8;
        let fxy = tile * 8 + vec2<i32>(i32(lane & 7u), i32(lane >> 3u));
        let at = u32(fine.x * fine.y) * age + u32(fxy.y * fine.x + fxy.x);
        let off = vec2<f32>((f32(age) + 0.5) / 16.0, fract(unitPhase(age) + 1.0 / 32.0));
        let fpixel = clamp(vec2<i32>((vec2<f32>(fxy) + off) / vec2<f32>(fine) * vec2<f32>(full)), vec2<i32>(0), full - 1);
        let fdepth = textureLoad(receiverDepth, fpixel, 0);
        let sceneValid = frame.counts.z > 0u && wlSceneAvailable(worldLights.header.z == 1u);
        let laneValid = sceneValid && fdepth < 1.0;

        var fp = vec3<f32>(0.0);
        var fnrm = vec3<f32>(0.0, 1.0, 0.0);
        var packedRawN = 0u;
        var depthBits = 0u;
        var reused = false;
        var laneValue = vec4<f32>(0.0);

        if (lane == 0u) {
            atomicStore(&sharedSpotLane, 64u);
        }
        sums[lane] = vec4<f32>(0.0);
        workgroupBarrier();

        if (laneValid) {
            fp = worldAt(vec2<f32>(fpixel), fdepth, vec2<f32>(full));
            let frawNormal = textureLoad(receiverNormal, fpixel, 0).xyz;
            fnrm = normalize(frawNormal * 2.0 - 1.0);
            packedRawN = pack4x8unorm(vec4<f32>(frawNormal, 1.0));
            depthBits = bitcast<u32>(fdepth);
            var allowReuse = (frame.counts.w & 0x100u) != 0u &&
                at < arrayLength(&history) &&
                history[at].key.w == packedRawN &&
                history[at].irradiance.w == depthBits;
            // P5B_RECEIVER_LOOKUP
            if (allowReuse) {
                reused = true;
                let stored = history[at].irradiance.xy;
                laneValue = vec4<f32>(unpack2x16float(stored.x), unpack2x16float(stored.y));
            } else {
                atomicMin(&sharedSpotLane, lane);
                sums[lane] = vec4<f32>(fp, 1.0);
            }
        } else if (at < arrayLength(&history)) {
            history[at].key = vec4<u32>(0u);
            history[at].irradiance = vec4<u32>(0u);
        }
        workgroupBarrier();

        if (lane == 0u) {
            let spotLane = atomicLoad(&sharedSpotLane);
            if (spotLane < 64u && frame.counts.z < 2048u) {
                guideCone = spotHitSphere(sums[spotLane].xyz, geometryTop[0]);
            } else {
                guideCone = vec4<f32>(0.0);
            }
        }
        workgroupBarrier();

        if (laneValid && !reused) {
            let geom = receiverPlane(fpixel, fdepth, full, fp, fnrm);
            let origin = fp + 0.0002 * fnrm;
            let root = geometryTop[0];
            let farT = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01;
            let refVec = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(fnrm.y) < 0.9);
            let tangent = normalize(cross(refVec, fnrm));
            let bitangent = cross(fnrm, tangent);

            var localCone = vec4<f32>(0.0);
            if (guideCone.w > 1e-8) {
                let delta = guideCone.xyz - fp;
                let dist2 = dot(delta, delta);
                if (dist2 > guideCone.w) {
                    localCone = vec4<f32>(delta * inverseSqrt(dist2), sqrt(max(0.0, 1.0 - guideCone.w / dist2)));
                }
            }
            let guided = localCone.w > 0.0 && localCone.w < 0.999999;

            let count = frame.counts.z;
            let nRays = max(count >> 6u, 1u);
            let b = spacetimeRank64(vec2<u32>(fxy), age);
            var accum = vec4<f32>(0.0);
            for (var k = 0u; k < nRays; k++) {
                let i = min(k * 64u + b, count - 1u);
                if (guided) {
                    let halfCount = max(count >> 1u, 1u);
                    let idx = i % halfCount;
                    let r = (f32(idx) + 0.5) / f32(halfCount);
                    let azimuth = (fract(f32(idx) * 0.61803398875) +
                                   select(0.618033989, 0.137, i < halfCount)) * 2.0 * WL_PI;
                    let ray = select(
                        orientedDirection(localCone.xyz, mix(1.0, localCone.w, r), azimuth),
                        orientedDirection(fnrm, sqrt(1.0 - r), azimuth),
                        i < halfCount
                    );
                    let cosPDF = max(0.0, dot(fnrm, ray)) / WL_PI;
                    let conePDF = select(0.0, 1.0 / (2.0 * WL_PI * (1.0 - localCone.w)), dot(localCone.xyz, ray) >= localCone.w);
                    if (cosPDF > 0.0) {
                        accum += incidentRadiance(origin, ray, farT) * (2.0 * cosPDF / (cosPDF + conePDF));
                    }
                } else {
                    let r2 = (f32(i) + 0.5) / f32(count);
                    let angle = (unitPhase(i) + 0.137) * 2.0 * WL_PI;
                    let ray = fnrm * sqrt(1.0 - r2) + sqrt(r2) * (tangent * cos(angle) + bitangent * sin(angle));
                    accum += incidentRadiance(origin, ray, farT);
                }
            }
            laneValue = accum * vec4<f32>(WL_PI, WL_PI, WL_PI, 1.0) / f32(nRays);
            if (at < arrayLength(&history)) {
                history[at].key = vec4<u32>(bitcast<u32>(fp.x), bitcast<u32>(fp.y), bitcast<u32>(fp.z), packedRawN);
                history[at].irradiance = vec4<u32>(
                    pack2x16float(laneValue.xy),
                    pack2x16float(laneValue.zw),
                    pack2x16unorm(octEncode(geom)),
                    depthBits
                );
            }
        }

        sums[lane] = select(vec4<f32>(0.0), laneValue, laneValid);
        sharedCounts[lane] = select(0u, 1u, laneValid);
        workgroupBarrier();
        for (var stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < stride) {
                sums[lane] += sums[lane + stride];
                sharedCounts[lane] += sharedCounts[lane + stride];
            }
            workgroupBarrier();
        }
        if (lane == 0u) {
            let cnt = sharedCounts[0];
            textureStore(outputIrradiance, tile, select(vec4<f32>(0.0), sums[0] / f32(cnt), cnt > 0u));
        }
    } else {
        // Direct coarse tile 64-lane reduction mode (uniform control flow for WebGPU workgroupBarrier)
        let uv0 = (vec2<f32>(tile) + 0.5) / vec2<f32>(grid);
        let pixel = min(vec2<i32>(uv0 * vec2<f32>(full)), full - 1);
        let depth = textureLoad(receiverDepth, pixel, 0);
        let address = select(0u, (phase - 1u) * grid.x * grid.y + tileIndex, phase > 0u);
        let validTile = frame.counts.z > 0u && depth < 1.0 && wlSceneAvailable(worldLights.header.z == 1u);

        var p = vec3<f32>(0.0);
        var n = vec3<f32>(0.0, 1.0, 0.0);
        var receiverKey = vec4<u32>(0u);
        var legacyReused = false;
        if (validTile) {
            p = worldAt(vec2<f32>(pixel), depth, vec2<f32>(full));
            let rawNormal = textureLoad(receiverNormal, pixel, 0).xyz;
            n = normalize(rawNormal * 2.0 - 1.0);
            receiverKey = vec4<u32>(bitcast<u32>(depth), bitcast<u32>(rawNormal.x),
                                    bitcast<u32>(rawNormal.y), bitcast<u32>(rawNormal.z));
            legacyReused = phase > 0u && (frame.counts.w & 0x100u) != 0u &&
                           address < arrayLength(&history) && all(history[address].key == receiverKey);
        }

        if (lane == 0u) {
            if (validTile && !legacyReused && frame.counts.z < 2048u) {
                guideCone = spotFootprint(p, geometryTop[0]);
            } else {
                guideCone = vec4<f32>(0.0);
            }
        }
        workgroupBarrier();

        var sum = vec4<f32>(0.0);
        if (validTile && !legacyReused) {
            let origin = p + n * 0.0002;
            let refVec = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.9);
            let tangent = normalize(cross(refVec, n));
            let bitangent = cross(n, tangent);
            let root = geometryTop[0];
            let farT = length(max(abs(root.hi.xyz - origin), abs(root.lo.xyz - origin))) + 0.01;
            let count = frame.counts.z;
            let guided = guideCone.w > 0.0 && guideCone.w < 0.999999;
            for (var i = lane; i < count; i += 64u) {
                if (guided) {
                    let halfCount = count / 2u;
                    let idx = i % halfCount;
                    let r = (f32(idx) + 0.5) / f32(halfCount);
                    let azimuth = (fract(f32(idx) * 0.61803398875) +
                                   select(0.618033989, 0.137, i < halfCount)) * 2.0 * WL_PI;
                    let ray = select(
                        orientedDirection(guideCone.xyz, mix(1.0, guideCone.w, r), azimuth),
                        orientedDirection(n, sqrt(1.0 - r), azimuth),
                        i < halfCount
                    );
                    let cosPDF = max(0.0, dot(n, ray)) / WL_PI;
                    let conePDF = select(0.0, 1.0 / (2.0 * WL_PI * (1.0 - guideCone.w)), dot(guideCone.xyz, ray) >= guideCone.w);
                    if (cosPDF > 0.0) {
                        sum += incidentRadiance(origin, ray, farT) * (2.0 * cosPDF / (cosPDF + conePDF));
                    }
                } else {
                    let r2 = (f32(i) + 0.5) / f32(count);
                    let angle = (unitPhase(i) + 0.137) * 2.0 * WL_PI;
                    let ray = n * sqrt(1.0 - r2) + sqrt(r2) * (tangent * cos(angle) + bitangent * sin(angle));
                    sum += incidentRadiance(origin, ray, farT);
                }
            }
        }
        sums[lane] = sum;
        workgroupBarrier();
        for (var stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { sums[lane] += sums[lane + stride]; }
            workgroupBarrier();
        }
        if (lane == 0u) {
            if (!validTile) {
                textureStore(outputIrradiance, tile, vec4<f32>(0.0));
                if (phase > 0u && address < arrayLength(&history)) {
                    history[address].key.x = 0x7fc00000u;
                }
            } else if (legacyReused) {
                let stored = history[address].irradiance.xy;
                textureStore(outputIrradiance, tile, vec4<f32>(unpack2x16float(stored.x), unpack2x16float(stored.y)));
            } else {
                let value = sums[0] * vec4<f32>(WL_PI, WL_PI, WL_PI, 1.0) / f32(frame.counts.z);
                textureStore(outputIrradiance, tile, value);
                if (phase > 0u && address < arrayLength(&history)) {
                    history[address].key = receiverKey;
                    history[address].irradiance = vec4<u32>(pack2x16float(value.xy), pack2x16float(value.zw), 0u, 0u);
                }
            }
        }
    }
}
