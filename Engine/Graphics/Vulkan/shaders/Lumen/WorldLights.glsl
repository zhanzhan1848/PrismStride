// Explicit scene lights in world metres. The same std430 record and incident
// illumination are consumed by deferred PBR and Surface Cache Lambert shading.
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

uint worldAnalyticCount() {
    return (worldLights.header.x & 0xffffu) == 2u
        ? min(worldLights.header.y, uint(worldLights.records.length())) : 0u;
}

#include "../Lumen/AnalyticLightVisibility.glsl"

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

void addUnshadowedPoint(uint index, vec3 p, vec3 n, inout vec3 light) {
    vec4 pos = worldLights.records[index].positionRange;
    vec4 color = worldLights.records[index].colorIntensity;
    vec3 delta = pos.xyz - p;
    float d2 = dot(delta, delta);
    if (d2 <= 1e-12 || (pos.w > 0.0 && d2 >= pos.w * pos.w) || color.w <= 0.0) return;
    vec3 L = delta * inversesqrt(d2);
    float nl = dot(n, L);
    if (nl <= 0.0) return;
    float attenuation = 1.0 / max(d2, 1e-4);
    if (pos.w > 0.0) attenuation *= 1.0 - smoothstep(0.8, 1.0, sqrt(d2) / pos.w);
    light += color.rgb * (color.w * attenuation) * nl;
}
#endif

bool worldLightOwnsEmitter(uint owner) {
#ifdef GI_SURFACE_TABLE_BINDING
    owner=worldDisplayMeshOwner(owner);
#endif
    for (uint i=0u; i<worldAnalyticCount(); ++i) {
        WorldLightRecord light=worldLights.records[i];
        if (light.coneBias.z!=0.0 && light.coneBias.w==float(owner+1u)) return true;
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
#ifdef WORLD_STATIC_LIGHT_CELLS
#include "../Lumen/StaticLightCells.glsl"
#endif
#if defined(WORLD_GRID_BINDING) && defined(GI_FRAGMENT_SEGMENTS) && defined(GI_SURFACE_TABLE_BINDING)
bool worldSunBlockerWitness(uint index,WorldLightRecord light,vec3 position,vec3 geometricNormal,vec3 towardLight) {
    if(worldGrid.words.length()<36+2*512*512 || worldGrid.words[0]!=0x53425731u ||
       worldGrid.words[11]!=index || worldGrid.words[12]!=light.identity.x || light.coneBias.w>0.0 ||
       !lightSceneAvailable(worldLights.header.z==1u)) return false;
    vec3 normal,origin;
    if(!lightRayOrigin(position,geometricNormal,light.coneBias.y,normal,origin)) return false;
    float len=length(towardLight);
    if(!lightFinite1(len) || len<=0.) return false;
    vec3 direction=towardLight/len;
    if(dot(normal,direction)<=0.) return false;
    vec3 center=uintBitsToFloat(uvec3(worldGrid.words[20],worldGrid.words[21],worldGrid.words[22]));
    vec3 u=uintBitsToFloat(uvec3(worldGrid.words[27],worldGrid.words[28],worldGrid.words[29]));
    vec3 v=uintBitsToFloat(uvec3(worldGrid.words[30],worldGrid.words[31],worldGrid.words[32]));
    vec2 q=(vec2(dot(origin-center,u),dot(origin-center,v))-
        uintBitsToFloat(uvec2(worldGrid.words[23],worldGrid.words[24])))*
        uintBitsToFloat(uvec2(worldGrid.words[25],worldGrid.words[26]));
    if(any(isnan(q)) || any(isinf(q)) || any(lessThan(q,vec2(0))) || any(greaterThanEqual(q,vec2(512)))) return false;
    uvec2 cell=uvec2(q);
    uint at=36u+2u*(cell.x+512u*cell.y);
    uint slot=worldGrid.words[at],triId=worldGrid.words[at+1u];
    if(slot==0u || slot>uint(geometryInstances.data.length()) || triId>=uint(geometryTriangles.data.length())) return false;
    GeometryInstance inst=geometryInstances.data[slot-1u];
    GeometryTriangle tri=geometryTriangles.data[triId];
    vec3 o=vec3(dot(inst.inverse0,vec4(origin,1)),dot(inst.inverse1,vec4(origin,1)),dot(inst.inverse2,vec4(origin,1)));
    float radius=length(max(abs(geometryTop.data[0].lo.xyz-origin),abs(geometryTop.data[0].hi.xyz-origin)));
    float farT=radius+max(.001,radius*1e-5);
    if(!lightFinite1(farT)) return false;
    float scale=max(1.,farT/32.);
    vec3 scaled=direction*scale;
    vec3 d=vec3(dot(inst.inverse0.xyz,scaled),dot(inst.inverse1.xyz,scaled),dot(inst.inverse2.xyz,scaled));
    float a,b,t,limit=farT/scale+1e-5;
    if(environmentTriangleHit(tri,o,d,0.,limit,a,b,t)!=1 || t<=2e-5 || t>=limit-2e-5) return false;
    return worldHitCoverage(inst.identity.y,floatBitsToUint(tri.a.w),vec2(a,b))==1;
}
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

bool worldLightSample(uint index, uint sampleIndex, vec3 world, vec3 normal, out vec3 L, out vec3 incoming) {
#ifdef GI_SURFACE_TABLE_BINDING
    if (index>=worldAnalyticCount())
        return worldMeshLightSample(index-worldAnalyticCount(),sampleIndex,world,normal,L,incoming);
#endif
    WorldLightRecord light = worldLights.records[index];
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
#elif defined(PRIMAL_WORLD_RECEIVER_CACHE)
        bool screenSun = index == 0u && type == 0u && ready;
        if (screenSun) visibility = loadWorldSunScreen(index, light, world, normal);
#elif defined(WORLD_CSM_BINDING)
        if (type==0u && ready && worldSunOwner(index,light))
            visibility=worldSunBoundVisibility(world+normalize(normal)*light.coneBias.y,L);
#endif
#ifdef WORLD_GRID_AUDIT
        bool audit=worldGrid.words.length()>=20 && worldGrid.words[0]==0x574c4731u && worldGrid.words[14]==1u;
        #ifdef PRIMAL_WORLD_SHADOW_ATLAS
        if (type==0u && ready && worldGrid.words.length()>=20 && worldGrid.words[14]==2u && worldSunOwner(index,light)) {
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
#if defined(SC_RETAINED_SUN) && defined(WORLD_STATIC_LIGHT_CELLS)
        // SBW5 is published for a single sun and, optionally, one point light.
        bool cells = ready && worldGrid.words.length() >= 40 && worldGrid.words[0] == 0x53425735u;
        bool sunCells = cells && type == 0u && index == 0u && light.identity.x == worldGrid.words[12];
        if (cells && type == 1u && index == worldGrid.words[9] && worldGrid.words[8] != 0u)
            visibility = worldPointCellVisibility(worldGrid.words[8], light, world, normal);
#elif defined(WORLD_GRID_BINDING) && defined(GI_FRAGMENT_SEGMENTS) && defined(GI_SURFACE_TABLE_BINDING)
#ifdef WORLD_STATIC_LIGHT_CELLS
        if(visibility<0 && ready && worldGrid.words.length()>=40 && worldGrid.words[0]==0x53425735u) {
            if(type==0u && index==0u && light.identity.x==worldGrid.words[12])
                visibility=worldSunCellVisibility(light,world,normal,L);
            if(type==1u && index==worldGrid.words[9] && worldGrid.words[8]!=0u)
                visibility=worldPointCellVisibility(worldGrid.words[8],light,world,normal);
        } else
#endif
        if(visibility<0 && type==0u && ready && worldSunBlockerWitness(index,light,world,normal,L)) visibility=0;
#endif
        if (visibility < 0) {
#ifdef GI_SURFACE_TABLE_BINDING
            if (light.coneBias.w>0.0)
                worldEmitterEndpoint=type==1u ? uvec2(index,0xfffffffeu) : uvec2(uint(light.coneBias.w)-1u,0xffffffffu);
#endif
            visibility = type == 0u
#if defined(SC_RETAINED_SUN) && defined(WORLD_STATIC_LIGHT_CELLS)
                ? analyticDirectionalVisibility(world, normal, L, light.coneBias.y, ready, sunCells)
#else
                ? analyticDirectionalVisibility(world, normal, L, light.coneBias.y, ready)
#endif
                : analyticLocalVisibility(world, normal, source, light.coneBias.y, ready);
#ifdef WORLD_STATIC_LIGHT_CELLS
            worldSegmentRoot=0u;
#endif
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
        #elif defined(PRIMAL_WORLD_RECEIVER_CACHE)
        // Unknown endpoints never become reusable occluders. Misses finish inline.
        if (screenSun) storeWorldSunScreen(index, light, world, normal, visibility);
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
        if (visibility != 1) return false;
    }
    incoming = light.colorIntensity.rgb * (light.colorIntensity.w * attenuation);
    return true;
}
