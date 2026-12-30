// Visibility needs an existential opaque witness, not the nearest triangle.
// The complete/current opaque scene certificate is still required by caller.
// A valid interior witness suffices even if a different branch is irrelevant;
// without such a witness every intersected branch must complete before miss.
bool environmentNodeValid(GeometryNode node) {
    return finite3(node.lo.xyz)&&finite3(node.hi.xyz)&&
        all(lessThanEqual(node.lo.xyz,node.hi.xyz));
}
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
// Preserve per-axis division and inclusive bounds, including parallel rays.
#if (defined(GI_FRAGMENT_SEGMENTS) || defined(SC_RETAINED_SUN)) && PRIMAL_GI_COHERENT_BVH && defined(GI_SURFACE_TABLE_BINDING)
#define GI_SEGMENT_BOX geometryClosestBox
#else
#define GI_SEGMENT_BOX geometryBox
#endif
#if defined(WORLD_GRID_BINDING) && defined(GI_SURFACE_TABLE_BINDING) && PRIMAL_GI_COHERENT_BVH && \
    ((defined(PRIMAL_WORLD_RECEIVER_CACHE) && defined(GI_FRAGMENT_SEGMENTS)) || defined(SC_RETAINED_SUN))
#define WORLD_STATIC_LIGHT_CELLS
// A certified clear static segment can leave just one moving TLAS leaf.
uint worldSegmentRoot = 0u;
#else
const uint worldSegmentRoot = 0u;
#endif
int environmentAnyHit(vec3 origin,vec3 direction,float nearT,float farT) {
    if(!finite3(origin)||!finite3(direction)||!finite1(nearT)||!finite1(farT)||
       nearT<0.||farT<=nearT||dot(direction,direction)<=0.)return -1;
    bool endpoint=false;
    uint topStack[64];uint topSize=1u,topVisited=0u;topStack[0]=worldSegmentRoot;
    while(topSize!=0u) {
        if(topVisited++>=geometryTop.data.length())return -1;
        uint at=topStack[--topSize];if(at>=geometryTop.data.length())return -1;
        GeometryNode node=geometryTop.data[at];if(!environmentNodeValid(node))return -1;
        if(!GI_SEGMENT_BOX(node,origin,direction,nearT,farT))continue;
        if(node.links.w==0u) {
            if(topSize+2u>64u||node.links.x>=geometryTop.data.length()||node.links.y>=geometryTop.data.length())return -1;
            topStack[topSize++]=node.links.x;topStack[topSize++]=node.links.y;continue;
        }
        if(node.links.w!=1u||node.links.z>=geometryInstances.data.length())return -1;
        GeometryInstance instance=geometryInstances.data[node.links.z];
#ifdef GI_SURFACE_TABLE_BINDING
        // A point endpoint stores the light index. Repeated casts can share
        // one centre. Only tagged shells at that exact centre may be skipped.
        if (worldEmitterEndpoint.y == 0xfffffffeu) {
            uint owner = worldDisplayMeshOwner(instance.identity.y);
            WorldLightRecord point = worldLights.records[worldEmitterEndpoint.x];
            if (point.coneBias.w == float(owner + 1u)) continue;
            if (all(greaterThanEqual(point.positionRange.xyz,node.lo.xyz)) && all(lessThanEqual(point.positionRange.xyz,node.hi.xyz))) {
                bool sibling = false;
                for (uint j = 0u; j < worldAnalyticCount(); ++j) {
                    WorldLightRecord other = worldLights.records[j];
                    if (other.identity.y == 1u && other.coneBias.w == float(owner + 1u) &&
                        other.positionRange.xyz == point.positionRange.xyz) { sibling = true; break; }
                }
                if (sibling) continue;
            }
        }
#endif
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
            if(!GI_SEGMENT_BOX(bottom,localOrigin,localDirection,nearT,farT))continue;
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
#undef GI_SEGMENT_BOX
