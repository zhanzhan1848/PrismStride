// SBW5 is published only for identity static owners, with no masked
// materials. A miss in the table is inconclusive unless the depth bound
// rules out every omitted leaf and this frame's movers miss the segment.
// Cache reads and writes must both miss every mover. Do not narrow the
// subsequent exact query by changing worldSegmentRoot during this check.
bool worldSunMissesMovers(vec3 origin, vec3 scaled, float limit) {
    for (uint i = 0u; i < worldGrid.words[4]; ++i) {
        GeometryNode node = geometryTop.data[worldGrid.words[13u + i]];
        if (geometryClosestBox(node, origin, scaled, 0.0, limit)) return false;
    }
    return true;
}

bool worldMoversClear(vec3 origin, vec3 scaled, float limit, float skipOwner) {
    uint candidate=0xffffffffu;
    for (uint i=0u; i<worldGrid.words[4]; ++i) {
        uint at=worldGrid.words[13u+i];
        GeometryNode node=geometryTop.data[at];
        if (skipOwner>0.0 && skipOwner==float(1u+worldDisplayMeshOwner(geometryInstances.data[node.links.z].identity.y)))
            continue;
        if (!geometryClosestBox(node,origin,scaled,0.0,limit)) continue;
        if (candidate!=0xffffffffu) return false; // Multiple movers need the full root.
        candidate=at;
    }
    if (candidate==0xffffffffu) return true;
    worldSegmentRoot=candidate;
    return false;
}

// SBW5 is restricted to unmasked materials by UploadWorldLightCandidates.
// A valid primitive needs no UV interpolation. Match worldSurfaceUV on
// missing UV data: only a legacy material can still certify an opaque hit.
bool worldStaticCoverageKnown(uint owner, uint primitive) {
    if (!worldSurfaceSnapshot()) return true;
    if (owner >= hitGeometry.data[1]) return false;
    uint i = 4u + 4u * owner;
    if (i + 3u >= uint(hitGeometry.data.length())) return false;
    uint base = hitGeometry.data[i + 1u];
    if (base != 0u && primitive < hitGeometry.data[i + 2u] &&
        base + 6u * primitive + 5u < uint(hitGeometry.data.length())) return true;
    return surfaceRecord(hitGeometry.data[i]) == 0u;
}

int worldStaticNode(uint owner, GeometryNode node, vec3 origin, vec3 scaled, float limit) {
    if (node.links.w==0u) return -1;
    if (!geometryClosestBox(node,origin,scaled,0.0,limit)) return 1;
    for (uint i=0u; i<node.links.w; ++i) {
        GeometryTriangle tri=geometryTriangles.data[node.links.z+i];
        float u,v,t;
        int hit=environmentTriangleHit(tri,origin,scaled,0.0,limit,u,v,t);
        if (hit<0) return -1;
        if (hit==0) continue;
        if (!worldStaticCoverageKnown(owner, floatBitsToUint(tri.a.w))) return -1;
        if (t<=2e-5 || t>=limit-2e-5) return -1;
        return 0;
    }
    return 1;
}

int worldStaticBranch(uint owner, GeometryNode node, vec3 origin, vec3 scaled, float limit) {
    bool pair=node.links.w==0u;
    if (pair && !geometryClosestBox(node,origin,scaled,0.0,limit)) return 1;
    for(uint i=0u; i<(pair ? 2u : 1u); ++i) {
        GeometryNode leaf=node;
        if (pair) leaf=geometryBottom.data[node.links[i]];
        int hit=worldStaticNode(owner,leaf,origin,scaled,limit);
        if(hit!=1)return hit;
    }
    return 1;
}

vec3 worldCellVector(uint at) {
    return uintBitsToFloat(uvec3(worldGrid.words[at],worldGrid.words[at+1u],worldGrid.words[at+2u]));
}

int worldSunCellVisibility(WorldLightRecord light,vec3 world,vec3 normal,vec3 towardLight) {
    vec3 n,origin;
    if (!lightRayOrigin(world,normal,light.coneBias.y,n,origin)) return -1;
    vec3 direction=towardLight/length(towardLight);
    if(dot(n,direction)<=0.0) return 0;
    uint base=worldGrid.words[1];
    GeometryNode root=geometryTop.data[0];
    float envelope=uintBitsToFloat(worldGrid.words[base+12u]);
    if(any(greaterThan(max(abs(origin),max(abs(root.lo.xyz),abs(root.hi.xyz))),vec3(envelope)))) return -1;
    vec3 offset=origin-worldCellVector(base);
    vec2 projected=vec2(dot(offset,worldCellVector(base+3u)),dot(offset,worldCellVector(base+6u)));
    vec2 q=projected*uintBitsToFloat(worldGrid.words[base+13u])+256.0;
    uint side=512u;
    if(any(lessThan(q,vec2(0)))||any(greaterThanEqual(q,vec2(512)))) {
        // Word 14 is an optional level offset. No filtering across the seam.
        uint outer=worldGrid.words[base+14u];
        if (outer==0u) return -1;
        base+=outer;
        side=256u;
        q=projected*uintBitsToFloat(worldGrid.words[base+13u])+128.0;
        if(any(lessThan(q,vec2(0)))||any(greaterThanEqual(q,vec2(256)))) {
            uint farOffset=worldGrid.words[base+14u];
            if (farOffset==0u) return -1;
            base+=farOffset;
            q=projected*uintBitsToFloat(worldGrid.words[base+13u])+128.0;
            if(any(lessThan(q,vec2(0)))||any(greaterThanEqual(q,vec2(256)))) return -1;
        }
    }
    float z=dot(offset,worldCellVector(base+9u));
    uint cell=base+16u+2u*(uint(q.y)*side+uint(q.x));
    float farT=length(max(abs(root.lo.xyz-origin),abs(root.hi.xyz-origin)));
    farT+=max(0.001,farT*1e-5);
    float scale=max(1.0,farT/32.0);
    float limit=farT/scale+1e-5;
    vec3 scaled=direction*scale;
    uint span=worldGrid.words[cell];
    uint at=base+(span>>6u);
    uint count=span&63u;
    float omitted=uintBitsToFloat(worldGrid.words[cell+1u]);
    // Only read the additional depth groups when the original cutoff
    // cannot certify a miss. Older tables have a zero in level word 15.
    if (count==63u && z<=omitted && worldGrid.words[base+15u]==1u) {
        count+=worldGrid.words[at-2u];
        omitted=uintBitsToFloat(worldGrid.words[at-1u]);
    }
    for(uint k=0u;k<count;++k) {
        uint local=k<63u ? k : k-63u;
        if ((local&7u)==0u && z>uintBitsToFloat(worldGrid.words[at++])) break;
        uint id=worldGrid.words[at++];
        GeometryNode node=geometryBottom.data[id&0x00ffffffu];
        bool split=node.links.w==0u;
        if (split && !geometryClosestBox(node,origin,scaled,0.0,limit)) continue;
        for(uint child=0u; child<(split ? 2u : 1u); ++child) {
            GeometryNode branch=node;
            if (split) branch=geometryBottom.data[node.links[child]];
            int hit=worldStaticBranch(id>>24u,branch,origin,scaled,limit);
            if(hit!=1)return hit;
        }
    }
    if (z<=omitted) return -1;
    return worldMoversClear(origin,scaled,limit,0.0) ? 1 : -1;
}

#include "../Lumen/WorldPointCells.glsl"
