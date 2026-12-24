// Explicit scene lights in world metres. The same std430 record and incident
// illumination are consumed by deferred PBR and Surface Cache Lambert shading.
#include "../Lumen/AnalyticLightVisibility.glsl"

#ifdef WORLD_POINT_BOX
bool diClearPoint(vec3 world, vec3 normal, vec3 target, float bias);
#endif

struct WorldLightRecord {
    vec4 positionRange;
    vec4 colorIntensity;
    vec4 directionOuter;
    vec4 coneBias;
    uvec4 identity;
    vec4 halfRightArea;
    vec4 halfUpSides;
};
#ifdef WORLD_SCREEN_SUN_CACHE
int loadWorldSunScreen(uint index, WorldLightRecord light, vec3 world, vec3 normal);
void storeWorldSunScreen(uint index, WorldLightRecord light, vec3 world, vec3 normal, int visibility);
#ifdef PRIMAL_WORLD_SCREEN_AUDIT
void auditWorldSunScreen(uint index, WorldLightRecord light, vec3 world, vec3 normal, vec3 L, int saved, int finalVisibility);
#endif
#endif
layout(set=0, binding=WORLD_TABLE_BINDING, std430) readonly buffer WorldLights {
    uvec4 header; // version, count, geometryReady, reserved
    WorldLightRecord records[];
} worldLights;

#ifdef PRIMAL_WORLD_SHADOW_ATLAS
#include "../Lumen/WorldShadowAtlas.glsl"
#elif defined(WORLD_CSM_BINDING)
#include "../Lumen/WorldSunBounds.glsl"
#endif

#ifdef WORLD_SC_SUN_CACHE
layout(set=0,binding=WORLD_SC_SUN_CACHE,std430) buffer WorldSunCardCache { uvec4 entries[]; } sunCards;
uint scSunIndex=0xffffffffu;
#endif

#ifndef PRIMAL_GI_PAIRED_POINTS
#define PRIMAL_GI_PAIRED_POINTS 1
#endif
#if PRIMAL_GI_PAIRED_POINTS
bool simpleWorldPoint(uint index) {
    uvec4 id = worldLights.records[index].identity;
    return id.y == 1u && id.z == 0u && id.w != 0u;
}
#endif

uint worldAnalyticCount() {
    return (worldLights.header.x & 0xffffu) == 2u
        ? min(worldLights.header.y, uint(worldLights.records.length())) : 0u;
}

bool worldLightOwnsEmitter(uint owner) {
#ifdef GI_SURFACE_TABLE_BINDING
    owner=worldDisplayMeshOwner(owner);
#endif
    for (uint i=0u; i<worldAnalyticCount(); ++i) {
        WorldLightRecord light=worldLights.records[i];
        if (light.identity.y==3u && light.coneBias.z!=0.0 && light.coneBias.w==float(owner+1u)) return true;
    }
    return false;
}

uint worldLightCount() {
    uint count=worldAnalyticCount();
#ifdef GI_SURFACE_TABLE_BINDING
    if (worldSurfaceSnapshot()) count+=hitGeometry.data[2];
#endif
    return count;
}

#ifdef WORLD_GRID_BINDING
#include "../Lumen/WorldLightGrid.glsl"
#endif

#ifdef GI_SURFACE_TABLE_BINDING
const uint meshSampleSide=4u;
vec3 worldEmitterVector(uint base) {
    return uintBitsToFloat(uvec3(hitGeometry.data[base],hitGeometry.data[base+1u],hitGeometry.data[base+2u]));
}
bool worldMeshLightSample(uint idx,uint sampleIndex,vec3 world,vec3 normal,out vec3 L,out vec3 incoming) {
    uint start=hitGeometry.data[3]+idx*16u;
    if (start+15u>=uint(hitGeometry.data.length())) return false;
    uint owner=hitGeometry.data[start], primitive=hitGeometry.data[start+1u];
    if (worldLightOwnsEmitter(owner)) return false;
    float area=uintBitsToFloat(hitGeometry.data[start+3u]);
    vec2 xi=(vec2(sampleIndex%meshSampleSide,sampleIndex/meshSampleSide)+.5)/float(meshSampleSide);
    float root=sqrt(xi.x);
    vec2 bary=vec2(1.-root,root*xi.y);
    vec3 a=worldEmitterVector(start+4u), e1=worldEmitterVector(start+8u), e2=worldEmitterVector(start+12u);
    vec3 target=a+e1*bary.x+e2*bary.y;
    vec3 delta=target-world;
    float d2=dot(delta,delta);
    if (!(d2>1e-8) || area<=0.) return false;
    L=delta*inversesqrt(d2);
    if (dot(normal,L)<=0.) return false;
    float emitCos=dot(cross(e1,e2),-L)/(2.*area);
    uint record; vec2 uv;
    if (!worldSurfaceUV(owner,primitive,bary,record,uv) || record==0u || !surfaceCovered(record,uv)) return false;
    incoming=surfaceEmission(record,uv,emitCos>0.)*(abs(emitCos)*area/(d2*float(meshSampleSide*meshSampleSide)));
    if (!any(greaterThan(incoming,vec3(0)))) return false;
    worldEmitterEndpoint=uvec2(owner,primitive);
    int visible=analyticLocalVisibility(world,normal,target,0.0002,worldLights.header.z==1u);
    worldEmitterEndpoint=uvec2(0xffffffffu);
    return visible==1;
}
#endif

const uint rectSampleSide = 8u;
const uint rectSampleCount = rectSampleSide * rectSampleSide;

uint worldLightSampleCount(uint index) {
#ifdef GI_SURFACE_TABLE_BINDING
    if (index>=worldAnalyticCount()) return meshSampleSide*meshSampleSide;
#endif
    return worldLights.records[index].identity.y == 3u ? rectSampleCount : 1u;
}

#ifdef WORLD_POINT_BOX
// One calibrated, unshadowed point. The caller has already checked its type.
void addUnshadowedPoint(uint i, vec3 world, vec3 normal, inout vec3 irradiance) {
    vec4 pos = worldLights.records[i].positionRange;
    vec3 delta = pos.xyz - world;
    float d2 = dot(delta, delta);
    if (d2 <= 1e-12 || (pos.w > 0.0 && d2 >= pos.w * pos.w)) return;
    float nl = dot(normal, delta * inversesqrt(d2));
    vec4 color = worldLights.records[i].colorIntensity;
    if (nl <= 0.0 || color.w <= 0.0) return;
    float attenuation = 1.0 / max(d2, 1e-4);
    if (pos.w > 0.0) attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / pos.w);
    if (attenuation <= 0.0) return;
    irradiance += color.rgb * (color.w * attenuation) * nl;
#ifdef PRIMAL_P4_LIGHT_AUDIT
    if (auditProbe != 0u) worldGrid.words[auditEntry + 1u] = i | 0x80000000u;
#endif
}
#endif

bool worldLightSample(uint index, uint sampleIndex, vec3 world, vec3 normal, out vec3 L, out vec3 incoming) {
#ifdef GI_SURFACE_TABLE_BINDING
    if (index>=worldAnalyticCount())
        return worldMeshLightSample(index-worldAnalyticCount(),sampleIndex,world,normal,L,incoming);
#endif
#ifdef PRIMAL_WORLD_LIGHT_TEMPORAL
    WorldLightRecord light;
    light.identity = worldLights.records[index].identity;
    light.positionRange = worldLights.records[index].positionRange;
    light.colorIntensity = worldLights.records[index].colorIntensity;
    light.coneBias = worldLights.records[index].coneBias;
    if (light.identity.y != 1u) {
        light.directionOuter = worldLights.records[index].directionOuter;
        light.halfRightArea = worldLights.records[index].halfRightArea;
        light.halfUpSides = worldLights.records[index].halfUpSides;
    }
#else
    WorldLightRecord light = worldLights.records[index];
#endif
#ifdef PRIMAL_P4_LIGHT_AUDIT
    if (sampleIndex == 0u) worldAuditCandidate(index, light.identity.x);
#endif
    uint type = light.identity.y;
    float attenuation = 1.0;
    vec3 source = light.positionRange.xyz;
    if (type == 3u) {
        vec2 cell = vec2(sampleIndex % rectSampleSide, sampleIndex / rectSampleSide);
        vec2 uv = (cell + vec2(0.5)) * (2.0 / float(rectSampleSide)) - 1.0;
        source += uv.x * light.halfRightArea.xyz + uv.y * light.halfUpSides.xyz;
    }
    if (type == 0u) {
        if (dot(light.directionOuter.xyz, light.directionOuter.xyz) < 1e-12) return false;
        L = -normalize(light.directionOuter.xyz);
    } else {
        vec3 delta = source - world;
        float d2 = dot(delta, delta);
        float radius = light.positionRange.w;
        if (d2 <= 1e-12 || (radius > 0.0 && d2 >= radius * radius)) return false;
        L = delta * inversesqrt(d2);
        if (light.identity.w != 0u) {
            // 1 cm inverse-square regularization. Non-positive range disables
            // the distance window for calibrated fixtures and unbounded lights.
            attenuation = 1.0 / max(d2, 1e-4);
            if (radius > 0.0) attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / radius);
        } else {
            if (radius <= 0.0) return false;
            attenuation = 1.0 - d2 / (radius * radius);
        }
        if (type == 3u) {
            float emissionCosine = dot(normalize(light.directionOuter.xyz), -L);
            emissionCosine = light.halfUpSides.w > 0.5 ? abs(emissionCosine) : max(emissionCosine, 0.0);
            attenuation *= emissionCosine * light.halfRightArea.w / float(rectSampleCount);
        }
        if (type == 2u) {
            if (dot(light.directionOuter.xyz, light.directionOuter.xyz) < 1e-12) return false;
            float cosine = dot(normalize(light.directionOuter.xyz), -L);
            float inner = light.coneBias.x;
            float outer = light.directionOuter.w;
            attenuation *= inner == outer ? step(outer, cosine) : smoothstep(outer, inner, cosine);
        }
    }
    if (attenuation <= 0.0 || dot(normal, L) <= 0.0 || light.colorIntensity.w <= 0.0)
        return false;
    if (light.identity.z != 0u) {
        bool ready = worldLights.header.z == 1u;
        int visibility = -1;
#ifdef PRIMAL_WORLD_SHADOW_ATLAS
        #ifdef WORLD_SC_SUN_CACHE
        uint generation=worldSun.owner.z>>8;
        bool cacheSun=type==0u && ready && generation!=0u && worldSunOwner(index,light) &&
                      sunCards.entries.length()>1 && scSunIndex<uint(sunCards.entries.length());
        uvec3 originKey=floatBitsToUint(world+normalize(normal)*light.coneBias.y);
        if(cacheSun) {
            uvec4 saved=sunCards.entries[scSunIndex];
            if((saved.w>>1)==generation && all(equal(saved.xyz,originKey))) visibility=int(saved.w&1u);
            else {
                // This persistent result survives camera and cascade motion. Only
                // certify an actual projected triangle or the complete scene BVH.
                visibility=worldSunBoundVisibility(uintBitsToFloat(originKey),L);
                if (visibility<0) visibility=analyticDirectionalVisibility(world,normal,L,light.coneBias.y,true);
            }
        }
        #endif
        #ifdef WORLD_SCREEN_SUN_CACHE
        bool screenSun=type==0u && ready && (worldSun.owner.z>>8)!=0u && worldSunOwner(index,light);
        if(screenSun) visibility=loadWorldSunScreen(index,light,world,normal);
        #ifdef PRIMAL_WORLD_SCREEN_AUDIT
        int screenAuditSaved=visibility;
        #endif
        #endif
        if (type == 0u && ready && visibility<0
        #ifdef WORLD_SC_SUN_CACHE
            && !cacheSun
        #endif
        ) visibility = worldSunVisibility(index, light, world, normal);
        if ((type == 1u || type == 2u) && ready && worldLights.header.w > 0u)
            visibility = worldAtlasVisibility(index, light, world, normal);
#elif defined(WORLD_CSM_BINDING)
        if (type==0u && ready && worldSunOwner(index,light))
            visibility=worldSunBoundVisibility(world+normalize(normal)*light.coneBias.y,L);
#endif
#if defined(PRIMAL_WORLD_LIGHT_TEMPORAL) || defined(WORLD_POINT_BOX)
        // Leave definitive atlas results and non-point lights alone.
        if (type == 1u && ready && visibility < 0 && diClearPoint(world, normal, source, light.coneBias.y))
            visibility = 1;
#endif
#ifdef WORLD_GRID_AUDIT
        bool wlg1 = !worldGridMetaBound() && worldGrid.words.length()>=20 && worldGrid.words[0]==0x574c4731u;
        bool audit=wlg1 && worldGrid.words[14]==1u;
        #ifdef PRIMAL_WORLD_SHADOW_ATLAS
        if (type==0u && ready && wlg1 && worldGrid.words[14]==2u && worldSunOwner(index,light)) {
            int bounds=worldSunBoundVisibility(world+normalize(normal)*light.coneBias.y,L);
            int exact=analyticDirectionalVisibility(world,normal,L,light.coneBias.y,true);
            atomicAdd(worldGrid.words[15],1u);
            atomicAdd(worldGrid.words[bounds<0 ? 18u : (bounds==1 ? 16u : 17u)],1u);
            if(exact<0) atomicAdd(worldGrid.words[19],1u);
            if(bounds>=0 && exact>=0 && bounds!=exact) atomicAdd(worldGrid.words[7],1u);
        }
        #endif
        if (audit) {
            if (visibility < 0) atomicAdd(worldGrid.words[19],1u);
            else atomicAdd(worldGrid.words[18],1u);
        }
#endif
#ifdef PRIMAL_P4_LIGHT_AUDIT
        worldAuditVisibility(visibility < 0 ? 1u : 0u);
#endif
        if (visibility < 0) {
#ifdef GI_SURFACE_TABLE_BINDING
            if (type==3u && light.coneBias.w>0.0)
                worldEmitterEndpoint=uvec2(uint(light.coneBias.w)-1u,0xffffffffu);
#endif
            visibility = type == 0u
                ? analyticDirectionalVisibility(world, normal, L, light.coneBias.y, ready)
                : analyticLocalVisibility(world, normal, source, light.coneBias.y, ready);
#ifdef GI_SURFACE_TABLE_BINDING
            worldEmitterEndpoint=uvec2(0xffffffffu);
#endif
        }
#ifdef WORLD_GRID_AUDIT
        if (audit && visibility < 0) atomicAdd(worldGrid.words[7],1u);
#endif
        #ifdef WORLD_SCREEN_SUN_CACHE
        #ifdef PRIMAL_WORLD_SCREEN_AUDIT
        if(screenSun) auditWorldSunScreen(index,light,world,normal,L,screenAuditSaved,visibility);
        if(screenSun && visibility>=0) storeWorldSunScreen(index,light,world,normal,visibility);
        #else
        // Deferred shading treats visibility != 1 identically (returns false / unlit).
        // Cache deterministic complete-BVH undetermined (-1) endpoint rays as 0 so
        // silhouette pixels do not re-traverse the full BVH on every stationary frame.
        if(screenSun) storeWorldSunScreen(index,light,world,normal,visibility==1 ? 1 : 0);
        #endif
        #endif
        #ifdef WORLD_SC_SUN_CACHE
        if (cacheSun && visibility>=0) sunCards.entries[scSunIndex]=uvec4(originKey,(generation<<1)|uint(visibility));
        #endif
#ifdef PRIMAL_P4_LIGHT_AUDIT
        if (visibility < 0) worldAuditVisibility(2u);
#endif
        if (visibility != 1) return false;
    }
    incoming = light.colorIntensity.rgb * (light.colorIntensity.w * attenuation);
#ifdef PRIMAL_P4_LIGHT_AUDIT
    // A rectangle can accept several samples. Mark its ordinal just once.
    if (auditProbe != 0u) worldGrid.words[auditEntry + 1u] = index | 0x80000000u;
#endif
    return true;
}
