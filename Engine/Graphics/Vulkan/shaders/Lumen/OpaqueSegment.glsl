// Visibility needs an existential opaque witness, not the nearest triangle.
// The complete/current opaque scene certificate is still required by caller.
// A valid interior witness suffices even if a different branch is irrelevant;
// without such a witness every intersected branch must complete before miss.
bool environmentNodeValid(GeometryNode node) {
    return finite3(node.lo.xyz)&&finite3(node.hi.xyz)&&
        all(lessThanEqual(node.lo.xyz,node.hi.xyz));
}
#ifdef PRIMAL_ENV_FAST_BVH
bool environmentBoxInv(GeometryNode n, vec3 o, vec3 d, vec3 invD, bool nonzero,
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
int environmentTriangleHit(GeometryTriangle triangle,vec3 localOrigin,vec3 localDirection,
                           float nearT,float farT,out float u,out float v,out float t) {
    if(!finite3(triangle.a.xyz)||!finite3(triangle.e1.xyz)||!finite3(triangle.e2.xyz))return -1;
    vec3 p=cross(localDirection,triangle.e2.xyz);float det=dot(triangle.e1.xyz,p);
    if(!finite1(det))return -1;if(det==0.)return 0;
    float invDet=1.0/det;
    vec3 delta=localOrigin-triangle.a.xyz;u=dot(delta,p)*invDet;
    if(!finite1(u))return -1;if(u<0.||u>1.)return 0;
    vec3 q=cross(delta,triangle.e1.xyz);v=dot(localDirection,q)*invDet;
    if(!finite1(v))return -1;if(v<0.||u+v>1.)return 0;
    // Same compensated plane solve as the mature closest helper;
    // only run it after containment, then stop at the first proof.
    vec3 normal=geometryTriangleNormal(triangle.e1.xyz,triangle.e2.xyz);
    float planeDet=dot(localDirection,normal);
    if(!finite3(normal)||!finite1(planeDet)||planeDet==0.)return -1;
    t=dot(triangle.a.xyz-localOrigin,normal)/planeDet;
    if(!finite1(t))return -1;if(t<nearT||t>farT)return 0;
    return 1;
}
int environmentAnyHit(vec3 origin,vec3 direction,float nearT,float farT) {
    if(!finite3(origin)||!finite3(direction)||!finite1(nearT)||!finite1(farT)||
       nearT<0.||farT<=nearT||dot(direction,direction)<=0.)return -1;
    const uint topLen=uint(geometryTop.data.length());
    const uint botLen=uint(geometryBottom.data.length());
    const uint triLen=uint(geometryTriangles.data.length());
    const uint instLen=uint(geometryInstances.data.length());
    if(topLen==0u)return -1;
    const bool topNonzero=all(notEqual(direction,vec3(0.0)));
    const vec3 topInvD=vec3(direction.x!=0.0?1.0/direction.x:0.0,
                            direction.y!=0.0?1.0/direction.y:0.0,
                            direction.z!=0.0?1.0/direction.z:0.0);
    GeometryNode rootNode=geometryTop.data[0];
    if(!environmentNodeValid(rootNode))return -1;
    float rootNear;
    if(!environmentBoxInv(rootNode,origin,direction,topInvD,topNonzero,nearT,farT,rootNear))return 0;

    bool endpoint=false;
    uint topStack[64];uint topSize=1u,topVisited=0u;topStack[0]=0u;
    while(topSize!=0u) {
        if(topVisited++>=topLen)return -1;
        uint at=topStack[--topSize];if(at>=topLen)return -1;
        GeometryNode node=geometryTop.data[at];
        if(node.links.w==0u) {
            uint c0=node.links.x, c1=node.links.y;
            if(c0>=topLen||c1>=topLen)return -1;
            GeometryNode n0=geometryTop.data[c0];
            GeometryNode n1=geometryTop.data[c1];
            if(!environmentNodeValid(n0)||!environmentNodeValid(n1))return -1;
            float t0, t1;
            bool h0=environmentBoxInv(n0,origin,direction,topInvD,topNonzero,nearT,farT,t0);
            bool h1=environmentBoxInv(n1,origin,direction,topInvD,topNonzero,nearT,farT,t1);
            if(h0&&h1) {
                if(topSize+2u>64u)return -1;
                if(t0<=t1){topStack[topSize++]=c1;topStack[topSize++]=c0;}
                else      {topStack[topSize++]=c0;topStack[topSize++]=c1;}
            } else if(h0) {
                if(topSize+1u>64u)return -1;
                topStack[topSize++]=c0;
            } else if(h1) {
                if(topSize+1u>64u)return -1;
                topStack[topSize++]=c1;
            }
            continue;
        }
        if(node.links.w!=1u||node.links.z>=instLen)return -1;
        GeometryInstance instance=geometryInstances.data[node.links.z];
        if(any(isnan(instance.inverse0))||any(isinf(instance.inverse0))||
           any(isnan(instance.inverse1))||any(isinf(instance.inverse1))||
           any(isnan(instance.inverse2))||any(isinf(instance.inverse2)))return -1;
        float inverseDet=dot(instance.inverse0.xyz,cross(instance.inverse1.xyz,instance.inverse2.xyz));
        if(!finite1(inverseDet)||inverseDet==0.)return -1;
        vec3 localOrigin=vec3(dot(instance.inverse0,vec4(origin,1)),
            dot(instance.inverse1,vec4(origin,1)),dot(instance.inverse2,vec4(origin,1)));
        // Preserve WORLD t; inverse-scaled local direction is not normalized.
        vec3 localDirection=vec3(dot(instance.inverse0.xyz,direction),
            dot(instance.inverse1.xyz,direction),dot(instance.inverse2.xyz,direction));
        float directionSquared=dot(localDirection,localDirection);
        if(!finite3(localOrigin)||!finite3(localDirection)||!finite1(directionSquared)||directionSquared<=0.)return -1;
        uint bRoot=instance.identity.x;
        if(bRoot>=botLen)return -1;
        GeometryNode bRootNode=geometryBottom.data[bRoot];
        if(!environmentNodeValid(bRootNode))return -1;
        const bool botNonzero=all(notEqual(localDirection,vec3(0.0)));
        const vec3 botInvD=vec3(localDirection.x!=0.0?1.0/localDirection.x:0.0,
                                localDirection.y!=0.0?1.0/localDirection.y:0.0,
                                localDirection.z!=0.0?1.0/localDirection.z:0.0);
        float bRootNear;
        if(!environmentBoxInv(bRootNode,localOrigin,localDirection,botInvD,botNonzero,nearT,farT,bRootNear))continue;

        uint bottomStack[64];uint bottomSize=1u,bottomVisited=0u;bottomStack[0]=bRoot;
        while(bottomSize!=0u) {
            if(bottomVisited++>=botLen)return -1;
            at=bottomStack[--bottomSize];if(at>=botLen)return -1;
            GeometryNode bottom=geometryBottom.data[at];
            if(bottom.links.w==0u) {
                uint c0=bottom.links.x, c1=bottom.links.y;
                if(c0>=botLen||c1>=botLen)return -1;
                GeometryNode b0=geometryBottom.data[c0];
                GeometryNode b1=geometryBottom.data[c1];
                if(!environmentNodeValid(b0)||!environmentNodeValid(b1))return -1;
                float t0, t1;
                bool h0=environmentBoxInv(b0,localOrigin,localDirection,botInvD,botNonzero,nearT,farT,t0);
                bool h1=environmentBoxInv(b1,localOrigin,localDirection,botInvD,botNonzero,nearT,farT,t1);
                if(h0&&h1) {
                    if(bottomSize+2u>64u)return -1;
                    if(t0<=t1){bottomStack[bottomSize++]=c1;bottomStack[bottomSize++]=c0;}
                    else      {bottomStack[bottomSize++]=c0;bottomStack[bottomSize++]=c1;}
                } else if(h0) {
                    if(bottomSize+1u>64u)return -1;
                    bottomStack[bottomSize++]=c0;
                } else if(h1) {
                    if(bottomSize+1u>64u)return -1;
                    bottomStack[bottomSize++]=c1;
                }
                continue;
            }
            if(bottom.links.z>triLen||bottom.links.w>triLen-bottom.links.z)return -1;
            for(uint i=0u;i<bottom.links.w;++i) {
                GeometryTriangle triangle=geometryTriangles.data[bottom.links.z+i];
                float u,v,t;
                int intersection=environmentTriangleHit(triangle,localOrigin,localDirection,nearT,farT,u,v,t);
                if (intersection<0)return -1;
                if (intersection==0)continue;
#ifdef GI_SURFACE_TABLE_BINDING
                int coverage=worldHitCoverage(instance.identity.y,floatBitsToUint(triangle.a.w),vec2(u,v));
                if (coverage<0) return -1;
                if (coverage==0) continue;
                if (t>=farT-2e-5 && t>nearT+2e-5 &&
                    worldEmitterEndpoint.x!=0xffffffffu) {
                    if (worldEmitterEndpoint.y==0xffffffffu) {
                        if (worldDisplayMeshOwner(instance.identity.y)==worldEmitterEndpoint.x) continue;
                    } else if (worldEmitterEndpoint==uvec2(instance.identity.y,floatBitsToUint(triangle.a.w))) continue;
                }
#endif
                if(t<=nearT+2e-5||t>=farT-2e-5){endpoint=true;continue;}
                return 1;
            }
        }
    }
    return endpoint?-1:0;
}
#else
int environmentTriangleHit(GeometryTriangle triangle,vec3 localOrigin,vec3 localDirection,
                           float nearT,float farT,out float u,out float v,out float t) {
    if(!finite3(triangle.a.xyz)||!finite3(triangle.e1.xyz)||!finite3(triangle.e2.xyz))return -1;
    vec3 p=cross(localDirection,triangle.e2.xyz);float det=dot(triangle.e1.xyz,p);
    if(!finite1(det))return -1;if(det==0.)return 0;
    vec3 delta=localOrigin-triangle.a.xyz;u=dot(delta,p)/det;
    if(!finite1(u))return -1;if(u<0.||u>1.)return 0;
    vec3 q=cross(delta,triangle.e1.xyz);v=dot(localDirection,q)/det;
    if(!finite1(v))return -1;if(v<0.||u+v>1.)return 0;
    // Same compensated plane solve as the mature closest helper;
    // only run it after containment, then stop at the first proof.
    vec3 normal=geometryTriangleNormal(triangle.e1.xyz,triangle.e2.xyz);
    float planeDet=dot(localDirection,normal);
    if(!finite3(normal)||!finite1(planeDet)||planeDet==0.)return -1;
    t=dot(triangle.a.xyz-localOrigin,normal)/planeDet;
    if(!finite1(t))return -1;if(t<nearT||t>farT)return 0;
    return 1;
}
int environmentAnyHit(vec3 origin,vec3 direction,float nearT,float farT) {
    if(!finite3(origin)||!finite3(direction)||!finite1(nearT)||!finite1(farT)||
       nearT<0.||farT<=nearT||dot(direction,direction)<=0.)return -1;
    bool endpoint=false;
    uint topStack[64];uint topSize=1u,topVisited=0u;topStack[0]=0u;
    while(topSize!=0u) {
        if(topVisited++>=geometryTop.data.length())return -1;
        uint at=topStack[--topSize];if(at>=geometryTop.data.length())return -1;
        GeometryNode node=geometryTop.data[at];if(!environmentNodeValid(node))return -1;
        if(!geometryBox(node,origin,direction,nearT,farT))continue;
        if(node.links.w==0u) {
            if(topSize+2u>64u||node.links.x>=geometryTop.data.length()||node.links.y>=geometryTop.data.length())return -1;
            topStack[topSize++]=node.links.x;topStack[topSize++]=node.links.y;continue;
        }
        if(node.links.w!=1u||node.links.z>=geometryInstances.data.length())return -1;
        GeometryInstance instance=geometryInstances.data[node.links.z];
        if(any(isnan(instance.inverse0))||any(isinf(instance.inverse0))||
           any(isnan(instance.inverse1))||any(isinf(instance.inverse1))||
           any(isnan(instance.inverse2))||any(isinf(instance.inverse2)))return -1;
        float inverseDet=dot(instance.inverse0.xyz,cross(instance.inverse1.xyz,instance.inverse2.xyz));
        if(!finite1(inverseDet)||inverseDet==0.)return -1;
        vec3 localOrigin=vec3(dot(instance.inverse0,vec4(origin,1)),
            dot(instance.inverse1,vec4(origin,1)),dot(instance.inverse2,vec4(origin,1)));
        // Preserve WORLD t; inverse-scaled local direction is not normalized.
        vec3 localDirection=vec3(dot(instance.inverse0.xyz,direction),
            dot(instance.inverse1.xyz,direction),dot(instance.inverse2.xyz,direction));
        float directionSquared=dot(localDirection,localDirection);
        if(!finite3(localOrigin)||!finite3(localDirection)||!finite1(directionSquared)||directionSquared<=0.)return -1;
        uint bottomStack[64];uint bottomSize=1u,bottomVisited=0u;bottomStack[0]=instance.identity.x;
        while(bottomSize!=0u) {
            if(bottomVisited++>=geometryBottom.data.length())return -1;
            at=bottomStack[--bottomSize];if(at>=geometryBottom.data.length())return -1;
            GeometryNode bottom=geometryBottom.data[at];if(!environmentNodeValid(bottom))return -1;
            if(!geometryBox(bottom,localOrigin,localDirection,nearT,farT))continue;
            if(bottom.links.w==0u) {
                if(bottomSize+2u>64u||bottom.links.x>=geometryBottom.data.length()||bottom.links.y>=geometryBottom.data.length())return -1;
                bottomStack[bottomSize++]=bottom.links.x;bottomStack[bottomSize++]=bottom.links.y;continue;
            }
            if(bottom.links.z>geometryTriangles.data.length()||bottom.links.w>geometryTriangles.data.length()-bottom.links.z)return -1;
            for(uint i=0u;i<bottom.links.w;++i) {
                GeometryTriangle triangle=geometryTriangles.data[bottom.links.z+i];
                float u,v,t;
                int intersection=environmentTriangleHit(triangle,localOrigin,localDirection,nearT,farT,u,v,t);
                if (intersection<0)return -1;
                if (intersection==0)continue;
#ifdef GI_SURFACE_TABLE_BINDING
                int coverage=worldHitCoverage(instance.identity.y,floatBitsToUint(triangle.a.w),vec2(u,v));
                if (coverage<0) return -1;
                if (coverage==0) continue;
                if (t>=farT-2e-5 && t>nearT+2e-5 &&
                    worldEmitterEndpoint.x!=0xffffffffu) {
                    if (worldEmitterEndpoint.y==0xffffffffu) {
                        if (worldDisplayMeshOwner(instance.identity.y)==worldEmitterEndpoint.x) continue;
                    } else if (worldEmitterEndpoint==uvec2(instance.identity.y,floatBitsToUint(triangle.a.w))) continue;
                }
#endif
                if(t<=nearT+2e-5||t>=farT-2e-5){endpoint=true;continue;}
                return 1;
            }
        }
    }
    return endpoint?-1:0;
}
#endif
