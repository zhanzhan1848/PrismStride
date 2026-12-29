// -1 unknown, 0 segment miss, 1 first geometric triangle. Material and
// captured surface qualification are checked separately; never skip it.
#ifdef PRIMAL_DDGI_FAST_BVH
bool geometryBoxInv(GeometryNode n, vec3 o, vec3 d, vec3 invD, bool nonzero,
                    float nearT, float farT, out float tHitNear) {
    if (nonzero) {
        vec3 a = (n.lo.xyz - o) * invD;
        vec3 b = (n.hi.xyz - o) * invD;
        vec3 t0 = min(a, b);
        vec3 t1 = max(a, b);
        float tmin = max(max(nearT, t0.x), max(t0.y, t0.z));
        float tmax = min(min(farT, t1.x), min(t1.y, t1.z));
        tHitNear = tmin;
        return tmin <= tmax;
    }
    for (uint k = 0u; k < 3u; ++k) {
        if (d[k] == 0.0) {
            if (o[k] < n.lo[k] || o[k] > n.hi[k]) { tHitNear = 1e30; return false; }
        } else {
            float a = (n.lo[k] - o[k]) * invD[k];
            float b = (n.hi[k] - o[k]) * invD[k];
            nearT = max(nearT, min(a, b));
            farT  = min(farT,  max(a, b));
            if (nearT > farT) { tHitNear = 1e30; return false; }
        }
    }
    tHitNear = nearT;
    return true;
}

int geometryFirstHit(vec3 o,vec3 d,float nearT,float farT,out float bestT,out uint owner,out uint bestPrimitive,out vec3 firstN,out vec3 firstA,out vec3 firstE1,out vec3 firstE2) {
    firstN=vec3(0);firstA=vec3(0);firstE1=vec3(0);firstE2=vec3(0);bestT=farT; owner=0u; bestPrimitive=0xffffffffu; bool found=false;
    const uint topLen = uint(geometryTop.data.length());
    const uint botLen = uint(geometryBottom.data.length());
    const uint triLen = uint(geometryTriangles.data.length());
    const uint instLen = uint(geometryInstances.data.length());
    if (topLen == 0u) return -1;
    const bool topNonzero = all(notEqual(d, vec3(0.0))) && !any(isnan(d)) && !any(isinf(d));
    const vec3 topInvD = vec3(d.x != 0.0 ? 1.0 / d.x : 0.0,
                              d.y != 0.0 ? 1.0 / d.y : 0.0,
                              d.z != 0.0 ? 1.0 / d.z : 0.0);
    float rootNear;
    if (!geometryBoxInv(geometryTop.data[0], o, d, topInvD, topNonzero, nearT, bestT, rootNear)) return 0;

    uint topVisited=0u;
    uint bestInstIdx = 0u;
    vec3 bestLocalNormal = vec3(0.0);
    uint ts[64]; float tt[64]; uint tp=1u; ts[0]=0u; tt[0]=rootNear;
    while(tp!=0u) {
        if(topVisited++>=topLen) return -1;
        uint at=ts[--tp];
        if (tt[tp] > bestT) continue;
        if(at>=topLen) return -1;
        GeometryNode n=geometryTop.data[at];
        if(n.links.w==0u) {
            uint c0 = n.links.x, c1 = n.links.y;
            if (c0 >= topLen || c1 >= topLen) return -1;
            float t0, t1;
            bool h0 = geometryBoxInv(geometryTop.data[c0], o, d, topInvD, topNonzero, nearT, bestT, t0);
            bool h1 = geometryBoxInv(geometryTop.data[c1], o, d, topInvD, topNonzero, nearT, bestT, t1);
            if (h0 && h1) {
                if (tp + 2u > 64u) return -1;
                if (t0 <= t1) {
                    ts[tp] = c1; tt[tp] = t1; ++tp;
                    ts[tp] = c0; tt[tp] = t0; ++tp;
                } else {
                    ts[tp] = c0; tt[tp] = t0; ++tp;
                    ts[tp] = c1; tt[tp] = t1; ++tp;
                }
            } else if (h0) {
                if (tp + 1u > 64u) return -1;
                ts[tp] = c0; tt[tp] = t0; ++tp;
            } else if (h1) {
                if (tp + 1u > 64u) return -1;
                ts[tp] = c1; tt[tp] = t1; ++tp;
            }
            continue;
        }
        uint curInstIdx = n.links.z;
        if(curInstIdx>=instLen) return -1;
        GeometryInstance inst=geometryInstances.data[curInstIdx];
        vec3 lo=vec3(dot(inst.inverse0,vec4(o,1)),dot(inst.inverse1,vec4(o,1)),dot(inst.inverse2,vec4(o,1)));
        vec3 ld=vec3(dot(inst.inverse0.xyz,d),dot(inst.inverse1.xyz,d),dot(inst.inverse2.xyz,d));
        if(any(isnan(lo))||any(isinf(lo))||any(isnan(ld))||any(isinf(ld))) return -1;
        const bool botNonzero = all(notEqual(ld, vec3(0.0)));
        const vec3 botInvD = vec3(ld.x != 0.0 ? 1.0 / ld.x : 0.0,
                                  ld.y != 0.0 ? 1.0 / ld.y : 0.0,
                                  ld.z != 0.0 ? 1.0 / ld.z : 0.0);
        uint bRoot = inst.identity.x;
        if (bRoot >= botLen) return -1;
        float bRootNear;
        if (!geometryBoxInv(geometryBottom.data[bRoot], lo, ld, botInvD, botNonzero, nearT, bestT, bRootNear)) continue;
        uint bottomVisited=0u;
        uint bs[64]; float bt[64]; uint bp=1u; bs[0]=bRoot; bt[0]=bRootNear;
        while(bp!=0u) {
            if(bottomVisited++>=botLen) return -1;
            at=bs[--bp];
            if (bt[bp] > bestT) continue;
            if(at>=botLen) return -1;
            GeometryNode b=geometryBottom.data[at];
            if(b.links.w==0u) {
                uint c0 = b.links.x, c1 = b.links.y;
                if (c0 >= botLen || c1 >= botLen) return -1;
                float t0, t1;
                bool h0 = geometryBoxInv(geometryBottom.data[c0], lo, ld, botInvD, botNonzero, nearT, bestT, t0);
                bool h1 = geometryBoxInv(geometryBottom.data[c1], lo, ld, botInvD, botNonzero, nearT, bestT, t1);
                if (h0 && h1) {
                    if (bp + 2u > 64u) return -1;
                    if (t0 <= t1) {
                        bs[bp] = c1; bt[bp] = t1; ++bp;
                        bs[bp] = c0; bt[bp] = t0; ++bp;
                    } else {
                        bs[bp] = c0; bt[bp] = t0; ++bp;
                        bs[bp] = c1; bt[bp] = t1; ++bp;
                    }
                } else if (h0) {
                    if (bp + 1u > 64u) return -1;
                    bs[bp] = c0; bt[bp] = t0; ++bp;
                } else if (h1) {
                    if (bp + 1u > 64u) return -1;
                    bs[bp] = c1; bt[bp] = t1; ++bp;
                }
                continue;
            }
            if(b.links.z>triLen || b.links.w>triLen-b.links.z) return -1;
            for(uint i=0u;i<b.links.w;++i) {
                GeometryTriangle tri=geometryTriangles.data[b.links.z+i];
                vec3 p=cross(ld,tri.e2.xyz); float det=dot(tri.e1.xyz,p);
                if(det==0.) continue;
                float invDet = 1.0 / det;
                vec3 v=lo-tri.a.xyz; float u=dot(v,p)*invDet;
                if(isnan(u)||isinf(u)) return -1;
                if(u<0. || u>1.) continue;
                vec3 q=cross(v,tri.e1.xyz); float bary=dot(ld,q)*invDet;
                if(isnan(bary)||isinf(bary)) return -1;
                if(bary<0. || u+bary>1.) continue;
                vec3 normal=geometryTriangleNormal(tri.e1.xyz,tri.e2.xyz);
                float planeDet=dot(ld,normal);
                if(planeDet==0.) return -1;
                float t=dot(tri.a.xyz-lo,normal)/planeDet;
                if(isnan(t)||isinf(t)) return -1;
                if(t<nearT || t>bestT) continue;
                uint primitive=floatBitsToUint(tri.a.w);
                if(found && t==bestT && (inst.identity.y>owner || (inst.identity.y==owner && primitive>=bestPrimitive))) continue;
                owner=inst.identity.y; bestPrimitive=primitive; bestT=t; found=true;
                bestInstIdx = curInstIdx;
                bestLocalNormal = normal;
                firstA=tri.a.xyz;firstE1=tri.e1.xyz;firstE2=tri.e2.xyz;
            }
        }
    }
    if (!found) return 0;
    // Transform & normalize world normal once for the final winning hit.
    GeometryInstance winInst = geometryInstances.data[bestInstIdx];
    vec3 worldN=vec3(
        dot(vec3(winInst.inverse0.x,winInst.inverse1.x,winInst.inverse2.x),bestLocalNormal),
        dot(vec3(winInst.inverse0.y,winInst.inverse1.y,winInst.inverse2.y),bestLocalNormal),
        dot(vec3(winInst.inverse0.z,winInst.inverse1.z,winInst.inverse2.z),bestLocalNormal));
    float normalScale=max(abs(worldN.x),max(abs(worldN.y),abs(worldN.z)));
    if(any(isnan(worldN))||any(isinf(worldN))||normalScale<=0.) return -1;
    firstN=normalize(worldN/normalScale);
    return 1;
}
#else
int geometryFirstHit(vec3 o,vec3 d,float nearT,float farT,out float bestT,out uint owner,out uint bestPrimitive,out vec3 firstN,out vec3 firstA,out vec3 firstE1,out vec3 firstE2) {
    bool topNonzero=SC_GEO_NONZERO_ONLY && all(notEqual(d,vec3(0))) && !any(isnan(d)) && !any(isinf(d));
    firstN=vec3(0);firstA=vec3(0);firstE1=vec3(0);firstE2=vec3(0);bestT=farT; owner=0u; bestPrimitive=0xffffffffu; bool found=false;
    uint topVisited=0u;
    uint ts[64]; uint tp=1u; ts[0]=0u;
    while(tp!=0u) {
        if(topVisited++>=geometryTop.data.length()) return -1;
        uint at=ts[--tp]; if(at>=geometryTop.data.length()) return -1;
        GeometryNode n=geometryTop.data[at];bool topHit;
        if(topNonzero)topHit=geometryBoxNonzero(n,o,d,nearT,bestT);else topHit=geometryBox(n,o,d,nearT,bestT);
        if(!topHit)continue;
        if(n.links.w==0u) { if(tp+2u>64u) return -1; ts[tp++]=n.links.x; ts[tp++]=n.links.y; continue; }
        if(n.links.z>=geometryInstances.data.length()) return -1;
        GeometryInstance inst=geometryInstances.data[n.links.z];
        vec3 lo=vec3(dot(inst.inverse0,vec4(o,1)),dot(inst.inverse1,vec4(o,1)),dot(inst.inverse2,vec4(o,1)));
        // Do not normalize: inverse scaling must preserve world ray parameter.
        vec3 ld=vec3(dot(inst.inverse0.xyz,d),dot(inst.inverse1.xyz,d),dot(inst.inverse2.xyz,d));
        if(any(isnan(lo))||any(isinf(lo))||any(isnan(ld))||any(isinf(ld))) return -1;
        bool bottomNonzero=SC_GEO_NONZERO_ONLY && all(notEqual(ld,vec3(0)));
        uint bottomVisited=0u;
        uint bs[64]; uint bp=1u; bs[0]=inst.identity.x;
        while(bp!=0u) {
            if(bottomVisited++>=geometryBottom.data.length()) return -1;
            at=bs[--bp]; if(at>=geometryBottom.data.length()) return -1;
            GeometryNode b=geometryBottom.data[at];bool bottomHit;
            if(bottomNonzero)bottomHit=geometryBoxNonzero(b,lo,ld,nearT,bestT);else bottomHit=geometryBox(b,lo,ld,nearT,bestT);
            if(!bottomHit)continue;
            if(b.links.w==0u) { if(bp+2u>64u) return -1; bs[bp++]=b.links.x; bs[bp++]=b.links.y; continue; }
            if(b.links.z>geometryTriangles.data.length() || b.links.w>geometryTriangles.data.length()-b.links.z) return -1;
            for(uint i=0u;i<b.links.w;++i) {
                GeometryTriangle tri=geometryTriangles.data[b.links.z+i];
                vec3 p=cross(ld,tri.e2.xyz); float det=dot(tri.e1.xyz,p);
                if(det==0.) continue;
                vec3 v=lo-tri.a.xyz; float u=dot(v,p)/det;
                if(u<0. || u>1.) continue;
                vec3 q=cross(v,tri.e1.xyz); float bary=dot(ld,q)/det;
                // Barycentrics decide containment; solve t from the plane.
                // The triple product e2 dot ((origin-a) cross e1) suffers
                // cancellation on long thin triangles even for interior hits.
                vec3 normal=geometryTriangleNormal(tri.e1.xyz,tri.e2.xyz);
                float planeDet=dot(ld,normal);
                if(planeDet==0.) return -1;
                float t=dot(tri.a.xyz-lo,normal)/planeDet;
                if(isnan(t)||isinf(t)||isnan(bary)||isinf(bary)||isnan(u)||isinf(u)) return -1;
                if(bary<0. || u+bary>1. || t<nearT || t>bestT) continue;
                uint primitive=floatBitsToUint(tri.a.w);
                if(found && t==bestT && (inst.identity.y>owner || (inst.identity.y==owner && primitive>=bestPrimitive))) continue;
                owner=inst.identity.y; bestPrimitive=primitive; bestT=t; found=true;
                // Inverse transpose transforms the local geometric normal;
                // the unnormalized local direction preserves WORLD t.
                vec3 worldN=vec3(
                    dot(vec3(inst.inverse0.x,inst.inverse1.x,inst.inverse2.x),normal),
                    dot(vec3(inst.inverse0.y,inst.inverse1.y,inst.inverse2.y),normal),
                    dot(vec3(inst.inverse0.z,inst.inverse1.z,inst.inverse2.z),normal));
                float normalScale=max(abs(worldN.x),max(abs(worldN.y),abs(worldN.z)));
                if(any(isnan(worldN))||any(isinf(worldN))||normalScale<=0.) return -1;
                firstN=normalize(worldN/normalScale);
                firstA=tri.a.xyz;firstE1=tri.e1.xyz;firstE2=tri.e2.xyz;
            }
        }
    } return found?1:0;
}
#endif
