// View matrices and the depth attachment come from the same completed host
// slot. A retained page has the same owner, projection and caster revision.
struct WorldShadowPage {
    mat4 vp;
    uvec4 owner; // snapshot index, full entity ID, cube face, type
};
layout(set=0, binding=WORLD_ATLAS_VIEWS_BINDING, std430) readonly buffer WorldShadowViews {
    WorldShadowPage pages[];
} worldShadowViews;
layout(set=0, binding=WORLD_ATLAS_DEPTH_BINDING) uniform texture2D worldShadowDepth;

int worldAtlasVisibility(uint index, WorldLightRecord light, vec3 world, vec3 normal) {
    // Both paths retain the finite scene query when no valid projection exists.
    vec3 receiver = world + normalize(normal) * light.coneBias.y;
#ifdef PRIMAL_WORLD_SHADOW_MAP
    // Match CreatePointShadowViews, including deterministic ties at cube
    // edges. The receiver offset must be applied before selecting a face.
    vec3 delta = receiver - light.positionRange.xyz;
    vec3 a = abs(delta);
    uint axis = a.x >= a.y && a.x >= a.z ? 0u : a.y >= a.z ? 1u : 2u;
    uint face = 2u * axis + (delta[axis] < 0.0 ? 1u : 0u);
#endif
    uint count = min(worldLights.header.w, uint(worldShadowViews.pages.length()));
    for (uint i=0u; i<count; ++i) {
        WorldShadowPage page = worldShadowViews.pages[i];
        if (page.owner.x != index || page.owner.y != light.identity.x || page.owner.w != light.identity.y)
            continue;
#ifdef PRIMAL_WORLD_SHADOW_MAP
        if (light.identity.y == 1u && page.owner.z != face) continue;
#endif
        vec4 clip = page.vp * vec4(receiver, 1.0);
        if (!(clip.w > 0.0)) continue;
        vec3 ndc = clip.xyz / clip.w;
        vec2 uv = ndc.xy * vec2(0.5,-0.5) + vec2(0.5);
        const int side = 256;
#ifdef PRIMAL_WORLD_SHADOW_MAP
        // Never fetch from a neighboring light's page. An absent page,
        // a near-plane crossing or an invalid projection still uses BVH.
        if (ndc.z < 0.0 || ndc.z > 1.0 || any(greaterThan(abs(ndc.xy), vec2(1.00001)))) continue;
        ivec2 texel = ivec2(i % 4u, i / 4u) * side +
                      clamp(ivec2(uv * float(side)), ivec2(0), ivec2(side - 1));
        return ndc.z > texelFetch(worldShadowDepth, texel, 0).r + 1e-6 ? 0 : 1;
#else
        if (ndc.z <= 0.0 || ndc.z >= 1.0 || any(lessThan(uv, vec2(2.0/side))) ||
            any(greaterThanEqual(uv, vec2(1.0-2.0/side)))) continue;
        ivec2 texel = ivec2(i % 4u, i / 4u) * side + ivec2(uv * float(side));
        float hi = 0.0;
        for (int y=-1; y<=1; ++y) for (int x=-1; x<=1; ++x) {
            float d = texelFetch(worldShadowDepth, texel + ivec2(x,y), 0).r;
            hi = max(hi,d);
        }
        // ShadowDepth.wgsl adds 0.001 to clip-space Z. A fully covered,
        // separated foreground blocker certifies shadow. Decisions around
        // biased/self-depth and subtexel silhouettes fall through to BVH.
        if (ndc.z > hi + 1e-6) return 0;
        // Clear texels cannot prove a finite light segment is clear. Thin
        // occluders can fall between raster samples anywhere along that ray.
        return -1;
#endif
    }
    return -1;
}

// These are the four R32 depth blit outputs of the current CSM render. The
// first metadata word is always bound, including for an absent primary sun.
#include "../Lumen/WorldSunBounds.glsl"
layout(set=0,binding=WORLD_CSM_BINDING+1) uniform texture2D worldSunDepth0;
layout(set=0,binding=WORLD_CSM_BINDING+2) uniform texture2D worldSunDepth1;
layout(set=0,binding=WORLD_CSM_BINDING+3) uniform texture2D worldSunDepth2;
layout(set=0,binding=WORLD_CSM_BINDING+4) uniform texture2D worldSunDepth3;

int worldSunBlocker(texture2D depthMap, vec3 ndc) {
    ivec2 size = textureSize(depthMap,0);
    vec2 uv = ndc.xy * vec2(.5,-.5) + .5;
    ivec2 pixel = ivec2(floor(uv * vec2(size)));
#ifdef PRIMAL_WORLD_SHADOW_MAP
    if (ndc.z < 0.0 || ndc.z > 1.0 || any(greaterThan(abs(ndc.xy), vec2(1.0)))) return -1;
    float z = texelFetch(depthMap, clamp(pixel, ivec2(0), size - 1), 0).r;
    return ndc.z > z + 1e-5 ? 0 : 1;
#else
    if (ndc.z <= 0.0 || ndc.z >= 1.0 || any(lessThan(pixel, ivec2(2))) ||
        any(greaterThanEqual(pixel, size - ivec2(2)))) return -1;
    float furthest = 0.0;
    for (int y=-1; y<=1; ++y) for (int x=-1; x<=1; ++x)
        furthest = max(furthest, texelFetch(depthMap, pixel+ivec2(x,y), 0).r);
    return ndc.z > furthest + 1e-5 ? 0 : -1;
#endif
}

int worldSunVisibility(uint index, WorldLightRecord light, vec3 world, vec3 normal) {
    if (!worldSunOwner(index,light)) return -1;
    vec3 receiver = world + normalize(normal) * light.coneBias.y;
#ifndef PRIMAL_WORLD_SHADOW_MAP
    int bound=worldSunBoundVisibility(receiver,-normalize(light.directionOuter.xyz));
    if (bound>=0) return bound;
    // Raster depth conservatively covers a texel, whereas this query concerns
    // a single receiver ray. A complete projected scene sends unresolved rays
    // back to its exact geometry traversal, including geometric silhouettes.
    if (worldSun.bounds.length()>=5) return -1;
    // Only a fully covered foreground blocker terminates the query. Clear,
    // partial, biased self-depth and outside-coverage samples query the BVH,
    // including casters upstream of the finite orthographic volume.
#endif
    for (uint c=0u; c<min(worldSun.owner.z & 255u, 4u); ++c) {
        vec4 clip = worldSun.vp[c] * vec4(receiver,1.0);
        if (!(clip.w > 0.0)) continue;
        vec3 ndc = clip.xyz / clip.w;
        int v;
        if (c == 0u) v = worldSunBlocker(worldSunDepth0,ndc);
        else if (c == 1u) v = worldSunBlocker(worldSunDepth1,ndc);
        else if (c == 2u) v = worldSunBlocker(worldSunDepth2,ndc);
        else v = worldSunBlocker(worldSunDepth3,ndc);
        if (v >= 0) return v;
    }
    return -1;
}
