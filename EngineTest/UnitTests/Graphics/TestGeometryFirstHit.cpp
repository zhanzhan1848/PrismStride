#include "Graphics/Utilities/GeometryFirstHit.h"
#include "Graphics/Scene/WorldSurfaceMaterial.h"
#include "Graphics/Lumen/SurfaceCache/SparseUploadRanges.h"
#include "Graphics/Utilities/GeometryBVHStore.h"
#include "Graphics/RHI/Core/FrameSlotCompletion.h"
#include "Graphics/Utilities/ExperimentalSAHMesh.h"
#include "Graphics/RenderPipeline/Modules/InstanceNormalCachePolicy.h"
#include <fstream>
#include <chrono>
#include <iostream>
#include <bit>
using namespace prism;
using namespace prism::graphics;
int main() {
    int tests=0,fail=0;
    auto check=[&](bool ok,const char* name){++tests;if(!ok){++fail;std::cerr<<"FAIL "<<name<<'\n';}};
    {
        // Three independently reused slots may contain different generations.
        const std::vector<u32> source={1,8,9,4,7};
        std::vector<u32> slots[3]={{1,2,3,4,5},{5,4,3,2,1},source};
        const unsigned expectedRanges[]={2,1,0}, expectedRecords[]={3,5,0};
        for (unsigned i=0; i<3; ++i) {
            auto& mirror=slots[i];
            auto gpu=mirror;
            unsigned ranges=0;
            std::size_t written=0;
            const bool ok=lumen::UploadChangedRecords(source,mirror,[&](const void* data,std::size_t bytes,std::size_t offset) {
                ++ranges;
                written+=bytes;
                std::memcpy(reinterpret_cast<unsigned char*>(gpu.data())+offset,data,bytes);
                return true;
            });
            check(ok && ranges==expectedRanges[i] && written==expectedRecords[i]*sizeof(u32) &&
                  gpu==source && mirror==source,"per-slot sparse upload matches full bytes");
        }
        auto mirror=std::vector<u32>{1,2,3,4,5};
        unsigned calls=0;
        check(!lumen::UploadChangedRecords(source,mirror,[&](const void*,std::size_t,std::size_t) {
            return ++calls<2;
        }) && calls==2,"sparse upload reports partial failure");
        mirror={1,2,3};
        std::vector<u32> backing={1,2,3,99,99};
        const auto upload=[&](const void* data,std::size_t bytes,std::size_t offset){
            ++calls;
            std::memcpy(reinterpret_cast<unsigned char*>(backing.data())+offset,data,bytes);
            return true;
        };
        calls=0;
        const std::vector<u32> grown={1,2,8,0,0},shrunk={1,2,8};
        check(lumen::UploadChangedRecords(grown,mirror,upload) && calls==1 && mirror==grown && backing==grown,
              "append zero rows to changed tail without reading past the mirror");
        check(lumen::UploadChangedRecords(shrunk,mirror,upload) && calls==1 && mirror==shrunk,
              "shrinking an unchanged prefix needs no GPU writes");
        backing[3]=42;
        check(lumen::UploadChangedRecords(grown,mirror,upload) && calls==2 && backing==grown,
              "clear stale backing on reactivation");
    }
    check(!InstanceNormalCacheQueryReady(false,false),"cache request without query opt-in stays on original pipeline");
    check(!InstanceNormalCacheQueryReady(false,true),"created query pipeline alone cannot opt in cache");
    check(!InstanceNormalCacheQueryReady(true,false),"query shader/pipeline failure disables cache and setter re-enable");
    check(InstanceNormalCacheQueryReady(true,true),"explicit ready query permits cache admission");
    rhi::RHIMeshAsset mesh{};mesh.num_vertices=3;mesh.num_indices=3;mesh.index_size=4;
    float v[][3]={{-2,-2,0},{2,-2,0},{0,2,0}};u32 indices[]={0,1,2};
    mesh.position_buffer.resize(sizeof(v));std::memcpy(mesh.position_buffer.data(),v,sizeof(v));
    mesh.index_buffer.resize(sizeof(indices));std::memcpy(mesh.index_buffer.data(),indices,sizeof(indices));
    auto blas=ray_geometry::BuildMeshBLAS(mesh);check(bool(blas),"valid BLAS");
    auto sah=ray_geometry::BuildExperimentalSAHMesh(*blas);
    check(sah && sah->geometry_digest==blas->geometry_digest && sah->triangles.size()==1 &&
          std::memcmp(sah->triangles.data(),blas->triangles.data(),sizeof(ray_geometry::Triangle))==0,
          "experimental SAH preserves triangle payload and digest");
    auto badExperimental=*blas; badExperimental.nodes[0].links[2]=99;
    check(!ray_geometry::BuildExperimentalSAHMesh(badExperimental),"experimental SAH rejects invalid leaf");
    auto matrix=[](float x,float y,float z){math::m4x4 m{};math::set_column(m,0,math::v4{x,0,0,0});math::set_column(m,1,math::v4{0,y,0,0});math::set_column(m,2,math::v4{0,0,z,0});math::set_column(m,3,math::v4{0,0,0,1});return m;};
    auto world=matrix(1,1,1),nearWorld=matrix(-2,3,.25);math::set_elem(world,3,2,5);math::set_elem(nearWorld,3,2,2);
    std::vector<ray_geometry::InstanceInput> in{{blas,world,10},{blas,nearWorld,22}};
    ray_geometry::SceneBVH scene;check(scene.Build(in),"scene build");
    check(scene.top.front().lo[2] < 2.f && scene.top.front().hi[2] > 5.f,
          "world bounds expand outward on both sides under fast math");
    check(scene.triangles.size()==1 && scene.bottom.size()==blas->nodes.size(),"shared BLAS");
    {
        // A skewed full binary tree whose pending bound is exactly leaf count:
        // x is a leaf and y is the recursively visited child.
        auto appendComb=[](std::vector<ray_geometry::Node>& nodes, ray_geometry::Node bounds,
                           u32 count,u32 first, auto&& self)->u32 {
            const u32 root=u32(nodes.size()); bounds.links[0]=bounds.links[1]=0;
            bounds.links[2]=first; bounds.links[3]=count==1?1:0; nodes.push_back(bounds);
            if(count>1) {
                const u32 left=self(nodes,bounds,1,first,self);
                const u32 right=self(nodes,bounds,count-1,first+1,self);
                nodes[root].links[0]=left; nodes[root].links[1]=right;
            }
            return root;
        };
        auto make=[&](u32 topLeaves,u32 bottomLeaves) {
            ray_geometry::SceneBVH x;
            appendComb(x.top,scene.top[0],topLeaves,0,appendComb);
            appendComb(x.bottom,scene.bottom[0],bottomLeaves,0,appendComb);
            for(u32 k=0;k<topLeaves;++k) {auto inst=scene.instances[0];inst.root=0;inst.instance_id=k;x.instances.push_back(inst);}
            for(u32 k=0;k<bottomLeaves;++k)x.triangles.push_back(scene.triangles[0]);
            return x;
        };
        auto equalScene=make(2,2);
        auto equal=ray_geometry::TryBuildEqualBoxSidecar(equalScene,1u<<20);
        check(equal && equal->valid && equal->flags[0]==3 && equal->flags[equal->top_count]==3 && equal->payload_hash && equal->flags_hash,
              "equal-box certificate preserves both child bits for TLAS and BLAS");
        check(!ray_geometry::TryBuildEqualBoxSidecar(equalScene,4),"equal-box certificate rejects insufficient storage budget");
        if(equal){auto damaged=*equal;damaged.flags[0]^=1;check(!ray_geometry::EqualBoxSidecarIntact(damaged),"equal-box upload rejects CPU-tampered flags");
            damaged=*equal;damaged.flags.pop_back();check(!ray_geometry::EqualBoxSidecarIntact(damaged),"equal-box upload rejects truncated flags");}
        const u64 sourceHandles[4]={10,11,12,13},sourceSizes[4]={32,48,64,80};
        auto binding=[&](u64 epoch,u64 digest,u32 slot,u64 side,u64 bytes,const u64* handles,const u64* sizes){
            return ray_geometry::EqualBoxBindingMatches(4,9,1,17,23,31,44,sourceHandles,sourceSizes,epoch,digest,slot,17,23,side,bytes,handles,sizes);};
        check(binding(4,9,1,31,44,sourceHandles,sourceSizes),"equal-box slot identity valid");
        check(!binding(5,9,1,31,44,sourceHandles,sourceSizes) && !binding(4,9,2,31,44,sourceHandles,sourceSizes) &&
              !binding(4,9,1,32,44,sourceHandles,sourceSizes) && !binding(4,9,1,31,40,sourceHandles,sourceSizes),"equal-box rejects epoch slot private handle and length changes");
        const u64 changedHandles[4]={10,77,12,13},changedSizes[4]={32,48,64,81};
        check(!binding(4,9,1,31,44,changedHandles,sourceSizes) && !binding(4,9,1,31,44,sourceHandles,changedSizes),"equal-box rejects source changes");
        rhi::FrameSlotCompletion completion;
        check(!completion.CanReuse(1,0),"equal-box upload rejects unknown completion");
        check(completion.Publish(1) && completion.CanReuse(1,0),"equal-box upload permits new completed slot");
        const auto consumed=completion.Serial(1);
        check(!completion.CanReuse(1,consumed),"equal-box upload cannot reuse same completion serial");
        completion.Invalidate();check(!completion.CanReuse(1,0),"equal-box upload rejects invalidated completion");
        check(completion.Publish(2) && !completion.CanReuse(1,consumed),"equal-box upload rejects other completed slot");
        check(completion.Publish(1) && completion.CanReuse(1,consumed),"equal-box upload accepts new matching completion");
        auto signedZero=equalScene;
        for(auto& node:signedZero.top){node.lo[0]=-0.0f;node.hi[0]=1.0f;}
        signedZero.top[signedZero.top[0].links[0]].lo[0]=0.0f;
        auto zeros=ray_geometry::TryBuildEqualBoxSidecar(signedZero,1u<<20);
        check(zeros && !(zeros->flags[0]&1) && (zeros->flags[0]&2),"equal-box certificate distinguishes signed zero");
        auto invalidEqual=equalScene;invalidEqual.top[0].links[0]=u32(invalidEqual.top.size());
        check(!ray_geometry::TryBuildEqualBoxSidecar(invalidEqual,1u<<20),"equal-box certificate rejects invalid source");
        auto mismatchEqual=equalScene;mismatchEqual.bottom[mismatchEqual.bottom[0].links[0]].hi[0]-=.001f;
        check(!ray_geometry::TryBuildEqualBoxSidecar(mismatchEqual,1u<<20),"equal-box certificate rejects undersized triangle leaf");
        auto fits=make(16,32); auto c=ray_geometry::CertifyCompactTraversal(fits);
        check(c.Fits() && c.top_max_pending==16 && c.bottom_max_pending==32,"compact exact stack capacity");
        auto topOver=make(17,1); c=ray_geometry::CertifyCompactTraversal(topOver);
        check(c.valid && !c.Fits() && c.top_max_pending==17,"compact TLAS over capacity");
        auto bottomOver=make(1,33); c=ray_geometry::CertifyCompactTraversal(bottomOver);
        check(c.valid && !c.Fits() && c.bottom_max_pending==33,"compact BLAS over capacity");
        auto roots=make(2,3); const u32 other=appendComb(roots.bottom,scene.bottom[0],4,3,appendComb);
        for(int k=0;k<4;++k)roots.triangles.push_back(scene.triangles[0]); roots.instances[1].root=other;
        c=ray_geometry::CertifyCompactTraversal(roots);
        check(c.Fits() && c.top_max_pending==2 && c.bottom_max_pending==4,"compact independent BLAS roots");
        using OF=ray_geometry::InstanceNormalOwnerFailure;
        constexpr u64 ownerLimit=1ull<<24;
        auto owned=ray_geometry::CertifyInstanceNormalOwners(roots,ownerLimit,ownerLimit);
        check(owned.Valid() && owned.owner.size()==7 && owned.owner_bytes==28 && owned.normal_bytes==112 &&
              owned.owner[0]==0 && owned.owner[2]==0 && owned.owner[3]==1 && owned.owner[6]==1 &&
              owned.source_payload_hash && owned.owner_hash,"owner certificate maps actual multi-root instance indices");
        auto reversed=roots;std::swap(reversed.instances[0],reversed.instances[1]);
        auto swapped=ray_geometry::CertifyInstanceNormalOwners(reversed,ownerLimit,ownerLimit);
        check(swapped.Valid() && swapped.owner[0]==1 && swapped.owner[6]==0 &&
              swapped.source_payload_hash!=owned.source_payload_hash && swapped.owner_hash!=owned.owner_hash,
              "owner indices follow actual reordered instance buffer and identity");
        auto shared=roots;shared.instances[1].root=shared.instances[0].root;
        auto r=ray_geometry::CertifyInstanceNormalOwners(shared,ownerLimit,ownerLimit);
        check(r.failure==OF::SharedRoot && r.owner.empty(),"shared root rejected and publishes no map");
        r=ray_geometry::CertifyInstanceNormalOwners(roots,111,ownerLimit);
        check(r.failure==OF::Budget && r.owner.empty(),"per-buffer capacity rejects oversized normals");
        r=ray_geometry::CertifyInstanceNormalOwners(roots,ownerLimit,419);
        check(r.failure==OF::Budget && r.owner.empty(),"three-slot total budget rejects allocation");
        auto broken=roots;broken.bottom[0].links[0]=0;
        r=ray_geometry::CertifyInstanceNormalOwners(broken,ownerLimit,ownerLimit);
        check(r.failure==OF::InvalidScene && r.owner.empty(),"cycle rejected without published map");
        broken=roots;broken.bottom.back().links[2]=0;
        r=ray_geometry::CertifyInstanceNormalOwners(broken,ownerLimit,ownerLimit);
        check(r.failure==OF::InvalidScene && r.owner.empty(),"overlap and hole rejected without published map");
        broken=roots;broken.bottom.back().links[2]=u32(broken.triangles.size());
        r=ray_geometry::CertifyInstanceNormalOwners(broken,ownerLimit,ownerLimit);
        check(r.failure==OF::InvalidScene && r.owner.empty(),"out-of-range triangle rejected without published map");
        broken=roots;broken.triangles.push_back(broken.triangles[0]);
        r=ray_geometry::CertifyInstanceNormalOwners(broken,ownerLimit,ownerLimit);
        check(r.failure==OF::InvalidScene && r.owner.empty(),"unreferenced triangle rejected without published map");
        auto single=make(1,1);r=ray_geometry::CertifyInstanceNormalOwners(single,ownerLimit,ownerLimit);
        check(r.Valid() && r.owner.size()==1 && r.owner[0]==0,"single-instance owner map");

        const u64 handles[4]={11,12,13,14}, sizes[4]={64,128,192,256};
        const auto cert=ray_geometry::CertifyCompactTraversal(fits);
        auto match=[&](u64 epoch,u64 digest,u32 slot,const u64* h,const u64* n) {
            return ray_geometry::CompactBindingMatches(cert,7,99,1,handles,sizes,epoch,digest,slot,h,n);
        };
        check(match(7,99,1,handles,sizes),"compact slot binding valid");
        check(!match(8,99,1,handles,sizes),"compact same digest scene rebuild stale");
        check(!match(7,99,0,handles,sizes) && !match(7,99,2,handles,sizes),"compact triple slot mismatch");
        check(!match(7,100,1,handles,sizes),"compact digest mismatch");
        u64 altered[4]={11,12,33,14};check(!match(7,99,1,altered,sizes),"compact changed handle mismatch");
        u64 resized[4]={64,128,191,256};check(!match(7,99,1,handles,resized),"compact changed size mismatch");
        auto absent=cert; absent.valid=false;
        check(!ray_geometry::CompactBindingMatches(absent,7,99,1,handles,sizes,7,99,1,handles,sizes),"compact failed upload has no certificate");
        auto upperSource=make(1,8);
        const float offsets[8]={0,100,1,101,2,102,3,103};
        for(auto& n:upperSource.bottom) if(n.links[3]) {
            const auto j=n.links[2]; const float dx=offsets[j];
            n.lo[0]+=dx;n.hi[0]+=dx;upperSource.triangles[j].a[0]+=dx;
        }
        auto rebind=[&](auto&& self,u32 id)->void {auto& n=upperSource.bottom[id]; if(n.links[3])return;
            self(self,n.links[0]);self(self,n.links[1]); const auto& a=upperSource.bottom[n.links[0]];const auto& b=upperSource.bottom[n.links[1]];
            for(u32 k=0;k<3;++k){n.lo[k]=std::min(a.lo[k],b.lo[k]);n.hi[k]=std::max(a.hi[k],b.hi[k]);}};
        rebind(rebind,0);
        ray_geometry::SceneBVH upper;ray_geometry::UpperBVHStats us{};
        const bool built=ray_geometry::BuildUpperSAH16(upperSource,upper,us);
        bool same=built && upper.bottom.size()==upperSource.bottom.size() && upper.instances[0].root==upperSource.instances[0].root &&
            std::memcmp(upper.top.data(),upperSource.top.data(),upper.top.size()*sizeof(ray_geometry::Node))==0 &&
            std::memcmp(upper.triangles.data(),upperSource.triangles.data(),upper.triangles.size()*sizeof(ray_geometry::Triangle))==0 &&
            std::memcmp(upper.instances.data(),upperSource.instances.data(),upper.instances.size()*sizeof(ray_geometry::Instance))==0;
        for(size_t k=0;k<upperSource.bottom.size() && same;++k)if(upperSource.bottom[k].links[3])
            same=std::memcmp(&upper.bottom[k],&upperSource.bottom[k],sizeof(ray_geometry::Node))==0;
        check(same && us.roots_changed>0 && us.candidate_cost<us.original_cost && us.original_payload_hash!=us.candidate_payload_hash,
            "upper SAH preserves root leaves and payload with lower cost");
        const auto oldOwners=ray_geometry::CertifyInstanceNormalOwners(upperSource,ownerLimit,ownerLimit);
        const auto upperOwners=ray_geometry::CertifyInstanceNormalOwners(upper,ownerLimit,ownerLimit);
        check(oldOwners.Valid() && upperOwners.Valid() && oldOwners.owner==upperOwners.owner &&
              oldOwners.owner_hash==upperOwners.owner_hash && oldOwners.source_payload_hash!=upperOwners.source_payload_hash,
              "upper retains complete triangle ownership while topology witness changes");
        ray_geometry::SceneBVH rejected;ray_geometry::UpperBVHStats badStats{};
        auto noSplit=make(1,8);check(!ray_geometry::BuildUpperSAH16(noSplit,rejected,badStats) && rejected.bottom.empty(),"upper degenerate fallback");
        check(!ray_geometry::BuildUpperSAH16(noSplit,rejected,badStats) && rejected.bottom.empty(),"identical bounds cannot fake improvement repeatedly");
        auto coincident=make(1,8);
        const float scales[8]={1,2,3,4,5,6,7,8};
        for(auto& n:coincident.bottom) if(n.links[3]) {
            float scale=scales[n.links[2]];
            n.lo[0]=-2*scale;n.hi[0]=2*scale;n.lo[1]=-2*scale;n.hi[1]=2*scale;
        }
        auto fitParents=[](ray_geometry::SceneBVH& x) {
            auto rec=[&](auto&& self,u32 id)->void {auto& n=x.bottom[id];if(n.links[3])return;self(self,n.links[0]);self(self,n.links[1]);
                const auto& a=x.bottom[n.links[0]];const auto& b=x.bottom[n.links[1]];
                for(u32 k=0;k<3;++k){n.lo[k]=std::min(a.lo[k],b.lo[k]);n.hi[k]=std::max(a.hi[k],b.hi[k]);}};rec(rec,0);
        };
        fitParents(coincident); ray_geometry::SceneBVH c1,c2;ray_geometry::UpperBVHStats t1{},t2{};
        const bool cOk=ray_geometry::BuildUpperSAH16(coincident,c1,t1), cOk2=ray_geometry::BuildUpperSAH16(coincident,c2,t2);
        check(cOk && cOk2 && t1.candidate_cost<t1.original_cost && c1.bottom.size()==c2.bottom.size() &&
            std::memcmp(c1.bottom.data(),c2.bottom.data(),c1.bottom.size()*sizeof(ray_geometry::Node))==0,
            "coincident varying bounds obey cost and deterministic result");
        auto mixed=make(1,8); const float dxs[8]={0,100,0,101,0,102,0,103};
        for(auto& n:mixed.bottom)if(n.links[3]) {u32 j=n.links[2];n.lo[0]+=dxs[j];n.hi[0]+=dxs[j];mixed.triangles[j].a[0]+=dxs[j];}
        fitParents(mixed);ray_geometry::SceneBVH m1,m2;ray_geometry::UpperBVHStats mstats{},mstats2{};
        const bool mixedOk=ray_geometry::BuildUpperSAH16(mixed,m1,mstats), mixedOk2=ray_geometry::BuildUpperSAH16(mixed,m2,mstats2);
        bool mixedPreserved=mixedOk&&mixedOk2&&mstats.candidate_cost<mstats.original_cost && m1.bottom.size()==mixed.bottom.size() &&
            std::memcmp(m1.bottom.data(),m2.bottom.data(),m1.bottom.size()*sizeof(ray_geometry::Node))==0 &&
            std::memcmp(m1.top.data(),mixed.top.data(),mixed.top.size()*sizeof(ray_geometry::Node))==0 &&
            std::memcmp(m1.triangles.data(),mixed.triangles.data(),mixed.triangles.size()*sizeof(ray_geometry::Triangle))==0 &&
            std::memcmp(m1.instances.data(),mixed.instances.data(),mixed.instances.size()*sizeof(ray_geometry::Instance))==0;
        for(size_t k=0;k<mixed.bottom.size() && mixedPreserved;++k)if(mixed.bottom[k].links[3])
            mixedPreserved=std::memcmp(&m1.bottom[k],&mixed.bottom[k],sizeof(ray_geometry::Node))==0;
        check(mixedPreserved,"upper SAH improves with coincident child leaves and preserves payload");
        auto summedArea=[](const ray_geometry::SceneBVH& x) {double sum=0;for(const auto& n:x.bottom)if(!n.links[3]) {
            double a=double(n.hi[0])-n.lo[0],b=double(n.hi[1])-n.lo[1],c=double(n.hi[2])-n.lo[2];sum+=2*(a*b+b*c+c*a);}return sum;};
        check(mixedOk && std::abs(summedArea(mixed)-mstats.original_cost)<1e-9 &&
            std::abs(summedArea(m1)-mstats.candidate_cost)<1e-9,"upper cost matches independent internal area sum");
        auto notFinite=mixed;notFinite.bottom[0].lo[0]=std::bit_cast<float>(0x7f800000u);
        check(!ray_geometry::BuildUpperSAH16(notFinite,rejected,badStats) && rejected.bottom.empty(),"upper rejects nonfinite bound");
        auto malformed=upperSource;malformed.bottom[0].links[0]=u32(malformed.bottom.size());
        check(!ray_geometry::BuildUpperSAH16(malformed,rejected,badStats) && rejected.bottom.empty(),"upper invalid topology fallback");
        auto tooDeep=make(1,64);check(!ray_geometry::BuildUpperSAH16(tooDeep,rejected,badStats) && rejected.bottom.empty(),"upper rejects excessive depth");
        auto upperMatches=[&](u64 epoch,u64 digest,u32 slot,u64 orig,u64 cand,u64 privateHandle,u64 privateSize,const u64* h,const u64* n){
            return ray_geometry::UpperBindingMatches(7,99,1,101,102,42,512,handles,sizes,epoch,digest,slot,orig,cand,privateHandle,privateSize,h,n);};
        check(upperMatches(7,99,1,101,102,42,512,handles,sizes),"upper slot identity valid");
        check(!upperMatches(8,99,1,101,102,42,512,handles,sizes),"upper same digest epoch stale");
        check(!upperMatches(7,99,1,103,102,42,512,handles,sizes),"upper same digest different source payload");
        check(!upperMatches(7,99,1,101,103,42,512,handles,sizes),"upper candidate payload changed");
        check(!upperMatches(7,99,0,101,102,42,512,handles,sizes) && !upperMatches(7,99,2,101,102,42,512,handles,sizes),"upper different frame slots");
        check(!upperMatches(7,99,1,101,102,43,512,handles,sizes) && !upperMatches(7,99,1,101,102,42,513,handles,sizes),"upper private handle and size changed");
        check(!upperMatches(7,99,1,101,102,42,512,altered,sizes) && !upperMatches(7,99,1,101,102,42,512,handles,resized),"upper original handles and sizes changed");
        auto cyclic=fits;cyclic.top[0].links[1]=0;
        check(!ray_geometry::CertifyCompactTraversal(cyclic).valid,"compact rejects cycle");
        auto invalid=fits;invalid.bottom[0].links[0]=u32(invalid.bottom.size());
        check(!ray_geometry::CertifyCompactTraversal(invalid).valid,"compact rejects invalid child");
    }

    float o[]={0,0,0},d[]={0,0,1};ray_geometry::Hit hit;
    check(ray_geometry::Trace(scene,o,d,.05,50,hit)==1 && hit.instance_id==22 && std::abs(hit.t-2)<1e-6 && hit.triangle_id==0,"nearest transformed instance");
    {
        ray_geometry::SceneBVH moving, reference;
        auto poses = in;
        bool reused = false;
        check(moving.BuildMoving(poses, reused) && !reused, "first moving pose packs meshes");
        const auto* nodes = moving.bottom.data();
        const auto* triangles = moving.triangles.data();
        math::set_elem(poses[1].world,3,0,10);
        auto same = [](const auto& a, const auto& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(a[0])) == 0;
        };
        check(reference.Build(poses) && moving.BuildMoving(poses, reused) && reused &&
              moving.bottom.data() == nodes && moving.triangles.data() == triangles &&
              same(moving.top, reference.top) && same(moving.instances, reference.instances) &&
              same(moving.bottom, reference.bottom) && same(moving.triangles, reference.triangles),
              "moving shared mesh matches complete build without repacking");
        float movedOrigin[]{10,0,0};
        check(ray_geometry::Trace(moving,o,d,.05,50,hit)==1 && hit.instance_id==10 &&
              ray_geometry::Trace(moving,movedOrigin,d,.05,50,hit)==1 && hit.instance_id==22,
              "old position clears and mirrored blocker follows its transform");
        poses.push_back({sah, world, 35});
        for (bool adding : {true, false}) {
            if (!adding) poses.pop_back();
            check(reference.Build(poses) && moving.BuildMoving(poses, reused, true) && !reused &&
                  moving.RetainedMeshes().nodes == blas->nodes.size() &&
                  moving.RetainedMeshes().triangles == blas->triangles.size() &&
                  same(moving.top, reference.top) && same(moving.instances, reference.instances) &&
                  same(moving.bottom, reference.bottom) && same(moving.triangles, reference.triangles),
                  "adding or removing a mesh preserves the immutable prefix and matches a full build");
        }
        // A temporary light may follow an animated owner. Only the static
        // prefix is upload-free, even when the pose keeps its packed links.
        auto animated = poses;
        static u32 packBlocks = 0;
        const auto reversePack = [](u32 count, const std::function<void(u32)>& copy) {
            packBlocks += count;
            while (count) copy(--count);
        };
        animated[1].bind_mesh = blas;
        animated[1].mesh = std::make_shared<ray_geometry::MeshBLAS>(*blas);
        check(moving.BuildMoving(animated, reused, true), "seed posed prefix");
        auto changed = std::make_shared<ray_geometry::MeshBLAS>(*blas);
        ++changed->geometry_digest;
        changed->triangles[0].a[0] += .01f;
        changed->nodes[0].hi[0] += .01f;
        animated[1].mesh = changed;
        animated.push_back({sah, world, 35});
        check(moving.BuildMoving(animated, reused, true, reversePack) && !packBlocks && !reused && reference.Build(animated) &&
              moving.RetainedMeshes().nodes == blas->nodes.size() &&
              same(moving.top, reference.top) && same(moving.instances, reference.instances) &&
              same(moving.bottom, reference.bottom) && same(moving.triangles, reference.triangles),
              "rebase added mesh without stale posed geometry");
        {
            // Odd sizes leave a remainder in both arrays. A static owner
            // before this pose also makes every packed link non-local.
            constexpr u32 leaves = 8193;
            auto bind = std::make_shared<ray_geometry::MeshBLAS>();
            bind->geometry_digest = 42;
            bind->nodes.resize(2 * leaves - 1, blas->nodes[0]);
            bind->triangles.resize(leaves, blas->triangles[0]);
            for (u32 i = 0; i < bind->nodes.size(); ++i) {
                auto& links = bind->nodes[i].links;
                if (i < leaves - 1) {
                    links[0] = 2 * i + 1;
                    links[1] = 2 * i + 2;
                    links[3] = 0;
                } else links[2] = i - (leaves - 1);
            }
            auto large = poses;
            large[1].bind_mesh = bind;
            large[1].mesh = std::make_shared<ray_geometry::MeshBLAS>(*bind);
            ray_geometry::SceneBVH packed;
            check(packed.BuildMoving(large, reused, true, reversePack) && !packBlocks, "cold pose packs serially");
            auto moved = std::make_shared<ray_geometry::MeshBLAS>(*bind);
            ++moved->geometry_digest;
            for (auto& node : moved->nodes) { node.lo[2] += 1; node.hi[2] += 1; }
            for (auto& tri : moved->triangles) tri.a[2] += 1;
            large[1].mesh = moved;
            large.push_back({sah, world, 35});
            check(packed.BuildMoving(large, reused, true, reversePack) && !reused && packBlocks == 2 &&
                  reference.Build(large) && same(packed.bottom, reference.bottom) &&
                  same(packed.triangles, reference.triangles) && same(packed.top, reference.top) &&
                  same(packed.instances, reference.instances) && packed.PoseRanges().size() == 1 &&
                  packed.PoseRanges()[0].digest == moved->geometry_digest, "parallel pose followed by spawn");
            check(packed.BuildMoving(large, reused, true, reversePack) && reused && packBlocks == 2,
                  "unchanged pose skips every block");
        }
        poses[1].mesh = sah;
        check(moving.BuildMoving(poses, reused) && !reused && moving.triangles.size()==2,
              "same digest with different packing cannot retain the shared root");
        poses[1].world = matrix(0,1,1);
        check(!moving.BuildMoving(poses, reused) && !reused && moving.top.empty() &&
              moving.BuildMoving(in, reused) && !reused, "invalid pose revokes residency");
    }
    {
        // Move the mirrored instance across both static leaves and beyond the old root.
        auto poses = in;
        poses.push_back({blas, world, 35});
        math::set_elem(poses[2].world, 3, 0, -6);
        math::set_elem(poses[1].world, 3, 0, 12);
        ray_geometry::SceneBVH moving, reference;
        bool reused = false;
        check(moving.BuildMoving(poses, reused, true) && !reused && !moving.RefittedLeaves(),
              "initial refit layout uses a full build");
        std::vector<u64> prefixes(poses.size());
        ray_geometry::SceneSourceDigest(poses, prefixes);
        const auto before = moving.instances;
        math::set_elem(poses[1].world, 3, 0, -12);
        check(reference.Build(poses) && moving.BuildMoving(poses, reused, true) && reused &&
              moving.RefittedLeaves() == 1, "crossing both static leaves only refits one instance");
        check(moving.UnchangedPrefix() == 1 &&
              ray_geometry::SceneSourceDigest(poses, prefixes, moving.UnchangedPrefix()) ==
              ray_geometry::SceneSourceDigest(poses), "refit keeps the full scene key including the unchanged suffix");
        bool stable = moving.instances.size() == before.size();
        for (size_t i = 0; stable && i < before.size(); ++i)
            stable = before[i].instance_id == moving.instances[i].instance_id &&
                     (before[i].instance_id == 22 ||
                      std::memcmp(&before[i], &moving.instances[i], sizeof(before[i])) == 0);
        check(stable, "refit preserves instance slots and static records");
        auto matches = [&](float x, float limit, u32 expected) {
            const float origin[]{x, 0, 0};
            ray_geometry::Hit a, b;
            const int result = ray_geometry::Trace(reference, origin, d, .05f, limit, a);
            return result == (expected == ~0u ? 0 : 1) &&
                   ray_geometry::Trace(moving, origin, d, .05f, limit, b) == result &&
                   a.instance_id == expected && b.instance_id == expected &&
                   a.triangle_id == b.triangle_id && a.t == b.t && a.u == b.u && a.v == b.v;
        };
        check(matches(12, 10, ~0u) && matches(-11, 10, 22) && matches(-11, 1.9f, ~0u) &&
              matches(-6, 10, 35) && matches(0, 10, 10), "refit matches rebuilt hits and segment misses");

        // SMAT mip zero, linear alpha and repeat/bilinear sampling. The moving
        // face has U = (-1.5, 2.5, .5) at its three vertices and constant V.
        WorldSurfaceMaterial cutout;
        cutout.values.masked = true;
        const unsigned char rgba[]{255,255,255,127, 255,255,255,128};
        cutout.opacity.Set(rgba, 2, 1);
        const ray_geometry::HitCoverage coverage = [&](const ray_geometry::Hit& h) {
            if (h.instance_id != 22 || !cutout.values.masked) return 1;
            if (h.triangle_id != 0 || cutout.opacity.rgba.empty()) return -1;
            const float u = -1.5f + 4*h.u + 2*h.v;
            const float pixel = (u - std::floor(u))*2 - .5f;
            const int left = int(std::floor(pixel));
            const auto alpha = [&](int x) { return float(cutout.opacity.rgba[(x+2)%2] >> 24)/255.f; };
            const float a = std::lerp(alpha(left), alpha(left+1), pixel-left);
            return int(cutout.values.opacity*a >= cutout.values.cutoff);
        };
        using Ray = std::array<float,3>;
        auto paired = [&](Ray origin, Ray direction, float limit, u32 owner, float distance, bool front) {
            ray_geometry::Hit a,b;
            const int ra = ray_geometry::Trace(reference, origin.data(), direction.data(), 0, limit, a, coverage);
            const int rb = ray_geometry::Trace(moving, origin.data(), direction.data(), 0, limit, b, coverage);
            if (owner == ~0u) return ra == 0 && rb == 0;
            return ra == 1 && rb == 1 && a.instance_id == owner && b.instance_id == owner &&
                   a.triangle_id == 0 && b.triangle_id == 0 && a.front_facing == front && b.front_facing == front &&
                   a.t == distance && b.t == distance && a.u == b.u && a.v == b.v;
        };
        const auto behind = [](float x) { return x == 0 ? 10u : x == -6 ? 35u : ~0u; };
        float old = -12;
        for (float x : {-6.f, 0.f, 12.f, -12.f}) {
            math::set_elem(poses[1].world, 3, 0, x);
            check(reference.Build(poses) && moving.BuildMoving(poses, reused, true) && reused &&
                  moving.RefittedLeaves() == 1, "one leaf refitted at each pose");
            check(paired({old-.5f,0,0}, {0,0,1}, 10, behind(old), 5, false) &&
                  paired({x-.5f,0,0}, {0,0,1}, 10, 22, 2, true) &&
                  paired({x+.5f,0,0}, {0,0,1}, 10, behind(x), 5, false),
                  "old footprint clears and a hole exposes the receiver or sky");
            constexpr float step = 1.f/4096;
            check(paired({x-1.5f,0,2-step}, {1,0,step}, 2, 22, 1, true) &&
                  paired({x-.5f,0,2+step}, {0,0,-1}, 2*step, 22, step, false) &&
                  paired({x-.5f,0,2+step}, {0,0,-1}, step/2, ~0u, 0, false),
                  "grazing ray and short reverse segments keep world t and winding");
            old = x;
        }
        cutout.opacity = {};
        const float probe[]{old-.5f, 0, 0};
        check(ray_geometry::Trace(reference, probe, d, 0, 10, hit, coverage) == -1 &&
              ray_geometry::Trace(moving, probe, d, 0, 10, hit, coverage) == -1,
              "unavailable mask cannot certify an open segment");
        check(moving.BuildMoving(poses, reused, true) && reused && !moving.RefittedLeaves(),
              "unchanged transforms need no refit");
        std::swap(poses[0], poses[2]);
        check(moving.BuildMoving(poses, reused, true) && !reused && !moving.RefittedLeaves(),
              "reordering inputs rebuilds the leaf mapping");
        poses[1].world = matrix(0,1,1);
        check(!moving.BuildMoving(poses, reused, true) && !reused && moving.top.empty(),
              "singular refit invalidates the old tree");

        // The double triangle hit rounds down, but the float slab entry
        // rounds up. Both equal-distance candidates must reach the ID tie.
        auto plane = std::make_shared<ray_geometry::MeshBLAS>(*blas);
        plane->nodes[0].lo[2] = plane->nodes[0].hi[2] = plane->triangles[0].a[2] = 512;
        poses = {{plane, matrix(1,1,1), 10}, {plane, matrix(1,1,1), 22}};
        math::set_elem(poses[0].world, 3, 0, -.25f);
        math::set_elem(poses[1].world, 3, 0, .25f);
        const bool seeded = moving.BuildMoving(poses, reused, true);
        std::swap(poses[0].world, poses[1].world);
        const float offset[]{0, 0, -.7f}, scaledDirection[]{0, 0, 3};
        check(seeded && moving.BuildMoving(poses, reused, true) && reused && reference.Build(poses) &&
              ray_geometry::Trace(moving, offset, scaledDirection, .05f, 200, hit) == 1 && hit.instance_id == 10 &&
              ray_geometry::Trace(reference, offset, scaledDirection, .05f, 200, hit) == 1 && hit.instance_id == 10,
              "equal-distance tie picks the lower ID regardless of TLAS order");
    }
    auto sahInputs=in; for (auto& entry:sahInputs) entry.mesh=sah;
    ray_geometry::SceneBVH sahScene;
    check(sahScene.Build(sahInputs) && ray_geometry::Trace(sahScene,o,d,.05,50,hit)==1 &&
          hit.instance_id==22 && std::abs(hit.t-2)<1e-6 && hit.triangle_id==0,
          "experimental SAH transformed trace");
    ray_geometry::SceneBVH builtSAHScene;
    check(ray_geometry::BuildExperimentalSAHScene(in,builtSAHScene) &&
          builtSAHScene.triangles.size()==1 && builtSAHScene.instances.size()==2 &&
          ray_geometry::Trace(builtSAHScene,o,d,.05,50,hit)==1 && hit.instance_id==22,
          "experimental scene preserves shared mesh and transformed instance");
    auto incompleteSAH=in; incompleteSAH.push_back({nullptr,world,99});
    check(!ray_geometry::BuildExperimentalSAHScene(incompleteSAH,builtSAHScene) &&
          builtSAHScene.top.empty() && builtSAHScene.bottom.empty(),
          "experimental scene rejects incomplete geometry");
    {
        // Force the parallel scene build, with one shared BLAS and four
        // distinct sources. The order of completion must not affect any byte.
        std::vector<ray_geometry::InstanceInput> inputs, serial;
        for (u32 m = 0; m < 4; ++m) {
            auto source = std::make_shared<ray_geometry::MeshBLAS>(*blas);
            source->geometry_digest = 100 + m;
            source->nodes[0].links[3] = 16384;
            source->triangles.resize(16384);
            for (u32 i = 0; i < 16384; ++i) {
                source->triangles[i] = blas->triangles[0];
                source->triangles[i].a[3] = std::bit_cast<float>(i);
            }
            auto transform = world;
            math::set_elem(transform, 3, 0, float(m));
            inputs.push_back({source, transform, m});
            serial.push_back({ray_geometry::BuildExperimentalSAHMesh(*source), transform, m});
        }
        inputs.push_back({inputs[1].mesh, nearWorld, 9});
        serial.push_back({serial[1].mesh, nearWorld, 9});
        ray_geometry::SceneBVH reference, actual;
        const auto same = [](const auto& a, const auto& b) {
            return a.size() == b.size() && !a.empty() &&
                   !std::memcmp(a.data(), b.data(), a.size() * sizeof(a.front()));
        };
        check(reference.Build(serial) && ray_geometry::BuildExperimentalSAHScene(inputs, actual) &&
              actual.triangles.size() == 65536 && same(actual.top, reference.top) &&
              same(actual.instances, reference.instances) && same(actual.bottom, reference.bottom) &&
              same(actual.triangles, reference.triangles), "parallel scene matches ordered serial packing");
        auto early = std::make_shared<ray_geometry::MeshBLAS>(*inputs[1].mesh);
        auto late = std::make_shared<ray_geometry::MeshBLAS>(*inputs[3].mesh);
        early->triangles.back().a[3] = std::bit_cast<float>(0u);
        late->nodes[0].links[2] = UINT32_MAX;
        inputs[1].mesh = early;
        inputs[3].mesh = late;
        const char* reason = nullptr;
        u64 failed = 0;
        check(!ray_geometry::BuildExperimentalSAHScene(inputs, actual, &reason, &failed) &&
              failed == early->geometry_digest && reason && !std::strcmp(reason, "invalid original triangle identity") &&
              actual.top.empty() && actual.bottom.empty() && actual.triangles.empty() && actual.instances.empty(),
              "parallel failure reports the first invalid input and publishes no partial scene");
    }
    {
        rhi::RHIMeshAsset grid{}; std::vector<float> points; std::vector<u32> ids;
        for (u32 row=0;row<8;++row) for (u32 col=0;col<8;++col) {
            const float x=float(col)*2.f, y=float(row)*2.f;
            for (float value:{x,y,0.f, x+1.f,y,0.f, x,y+1.f,0.f}) points.push_back(value);
            u32 base=u32(ids.size()); ids.push_back(base); ids.push_back(base+1); ids.push_back(base+2);
        }
        grid.num_vertices=u32(points.size()/3); grid.num_indices=u32(ids.size()); grid.index_size=4;
        grid.position_buffer.resize(points.size()*sizeof(float)); std::memcpy(grid.position_buffer.data(),points.data(),grid.position_buffer.size());
        grid.index_buffer.resize(ids.size()*sizeof(u32)); std::memcpy(grid.index_buffer.data(),ids.data(),grid.index_buffer.size());
        auto original=ray_geometry::BuildMeshBLAS(grid); auto optimized=original?ray_geometry::BuildExperimentalSAHMesh(*original):nullptr;
        ray_geometry::SceneBVH a,b; std::vector<ray_geometry::InstanceInput> aa{{original,world,4}},bb{{optimized,world,4}};
        bool equal=optimized && a.Build(aa) && b.Build(bb);
        for (u32 y=0;y<32 && equal;++y) for (u32 x=0;x<32 && equal;++x) {
            float ro[]={float(x)*.5f+.11f,float(y)*.5f+.13f,0.f}; ray_geometry::Hit ha,hb;
            int ra=ray_geometry::Trace(a,ro,d,.05f,50.f,ha), rb=ray_geometry::Trace(b,ro,d,.05f,50.f,hb);
            equal=ra==rb && (ra!=1 || (ha.triangle_id==hb.triangle_id && ha.instance_id==hb.instance_id && ha.t==hb.t));
        }
        check(equal,"experimental SAH 1024 grid rays match original geometry");
    }
    check(ray_geometry::Trace(scene,o,d,3,50,hit)==1 && hit.instance_id==10 && std::abs(hit.t-5)<1e-6,"segment clipping");
    check(ray_geometry::Trace(scene,o,d,.05,1,hit)==0,"proven segment miss");
    float boundary[]={-2,-2,0};check(ray_geometry::Trace(scene,boundary,d,.05,50,hit)==1,"axis-parallel boundary ray");
    check(hit.geometry_digest==blas->geometry_digest,"hit retains SC geometry identity");
    rhi::RHICardBakeData bake{};rhi::ComputeCardBakeDigests(mesh);
    check(mesh.card_bake.geometry_digest==blas->geometry_digest,"BVH and SC share geometry digest");
    auto dir=std::filesystem::temp_directory_path()/ ("primal-bvh-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto blasFile=dir/"mesh.blas",sceneFile=dir/"scene.tlas";
    check(ray_geometry::SaveMeshBLAS(blasFile,*blas),"BLAS saved");
    auto restored=ray_geometry::LoadMeshBLAS(blasFile,blas->geometry_digest);
    check(restored && restored->triangles.size()==1 && std::memcmp(restored->triangles.data(),blas->triangles.data(),48)==0,"BLAS wire roundtrip");
    check(!ray_geometry::LoadMeshBLAS(blasFile,blas->geometry_digest+1),"wrong mesh identity rejected");
    auto corrupt=[&](const std::filesystem::path& path,size_t offset){std::fstream f(path,std::ios::binary|std::ios::in|std::ios::out);f.seekg(offset);char byte=0;f.read(&byte,1);byte^=1;f.seekp(offset);f.write(&byte,1);};
    corrupt(blasFile,80);check(!ray_geometry::LoadMeshBLAS(blasFile,blas->geometry_digest),"BLAS payload corruption rejected");
    check(ray_geometry::SaveMeshBLAS(blasFile,*blas),"atomic replacement repairs corruption");
    corrupt(blasFile,7);check(!ray_geometry::LoadMeshBLAS(blasFile,blas->geometry_digest),"unknown file version rejected");
    ray_geometry::SaveMeshBLAS(blasFile,*blas);std::filesystem::resize_file(blasFile,70);
    check(!ray_geometry::LoadMeshBLAS(blasFile,blas->geometry_digest),"truncation rejected");
    bool loaded=false;
    auto cached=ray_geometry::LoadOrBuildMeshBLAS(mesh,dir,&loaded);check(cached&&!loaded,"cold mesh cache builds");
    cached=ray_geometry::LoadOrBuildMeshBLAS(mesh,dir,&loaded);check(cached&&loaded,"warm mesh cache loads");
    {
        auto paged = mesh;
        paged.element_buffer.resize(3 * 20, 0u);
        rhi::ComputeCardBakeDigests(paged);
        const auto source = [&](size_t written) {
            auto* f = std::tmpfile();
            if (!f) return std::shared_ptr<const rhi::DagVertexPages>{};
            auto file = std::make_shared<rhi::DagPageFile>(f, sizeof(v) + 60);
            const u8 elements[60]{};
            if (std::fwrite(v, 1, sizeof(v), f) != sizeof(v) ||
                std::fwrite(elements, 1, written, f) != written || std::fflush(f))
                return std::shared_ptr<const rhi::DagVertexPages>{};
            return rhi::DagVertexPages::Create(file, 0, sizeof(v), 3, 20);
        };
        paged.position_buffer.clear();
        paged.element_buffer.clear();
        paged.vertex_pages = source(60);
        auto built = ray_geometry::LoadOrBuildMeshBLAS(paged, dir, &loaded);
        check(paged.vertex_pages && built && !loaded && built->geometry_digest == paged.card_bake.geometry_digest &&
              built->triangles.size() == 1 && !std::memcmp(built->triangles.data(), blas->triangles.data(), 48) &&
              paged.position_buffer.empty() && paged.element_buffer.empty(), "cold paged BLAS uses a temporary source");
        paged.vertex_pages = source(59);
        check(paged.vertex_pages && !ray_geometry::BuildMeshBLAS(paged), "short vertex read rejects paged BLAS");
        check(ray_geometry::LoadOrBuildMeshBLAS(paged, dir, &loaded) && loaded,
              "cached paged BLAS uses original digest without materializing vertices");
    }
    for (u32 width : {2u, 4u}) {
        // A mapped legacy index stream can be unaligned and separated by
        // padding. A truncated stream must not materialize any of the arrays.
        constexpr size_t prefix = 5, elements = prefix + sizeof(v), indexStart = elements + 3 * 24 + 3;
        std::vector<u8> wire(indexStart + 3 * width, 0xa5);
        std::memcpy(wire.data() + prefix, v, sizeof(v));
        for (size_t i = 0; i < 3; ++i)
            std::memcpy(wire.data() + indexStart + i * width, &indices[i], width);
        auto file = [&](size_t bytes) -> std::shared_ptr<const rhi::DagPageFile> {
            auto* f = std::tmpfile();
            if (!f) return {};
            auto source = std::make_shared<rhi::DagPageFile>(f, wire.size());
            if (std::fwrite(wire.data(), 1, bytes, f) != bytes || std::fflush(f)) return {};
            return source;
        };
        auto source = file(wire.size());
        auto paged = mesh;
        paged.index_size = width;
        paged.vertex_pages = rhi::DagVertexPages::Create(source, prefix, elements, 3, 24, indexStart, 3, width);
        paged.position_buffer.clear();
        paged.index_buffer.clear();
        paged.card_bake.geometry_digest = rhi::ComputeGeometryDigest(paged, wire.data() + prefix, sizeof(v),
            wire.data() + elements, 3 * 24, wire.data() + indexStart, 3 * width);
        check(paged.vertex_pages &&
              !rhi::DagVertexPages::Create(source, prefix, elements, 3, 24, indexStart - 4, 3, width) &&
              !rhi::DagVertexPages::Create(source, prefix, elements, 3, 24, indexStart + 1, 3, width) &&
              !rhi::DagVertexPages::Create(source, prefix, elements, 3, 24, indexStart, 3, 1),
              "legacy index source validates overlap, extent and stride");
        auto decoded = paged;
        check(rhi::MaterializeVertexBuffers(decoded) && !decoded.vertex_pages &&
              decoded.index_buffer.size() == 3 * width &&
              !std::memcmp(decoded.index_buffer.data(), wire.data() + indexStart, 3 * width) &&
              rhi::ComputeGeometryDigest(decoded) == paged.card_bake.geometry_digest,
              "materialized legacy indices retain wire bytes and geometry identity");
        auto built = ray_geometry::BuildMeshBLAS(paged);
        check(built && built->triangles.size() == 1 &&
              !std::memcmp(built->triangles.data(), blas->triangles.data(), 48) && paged.index_buffer.empty(),
              "file-backed legacy indices preserve cold BLAS without changing registration");
        auto bad = paged;
        bad.num_indices++;
        check(!rhi::MaterializeVertexBuffers(bad), "index count mismatch rejected");
        bad = paged;
        bad.vertex_pages = rhi::DagVertexPages::Create(file(wire.size() - 1), prefix, elements,
                                                     3, 24, indexStart, 3, width);
        check(bad.vertex_pages && !rhi::MaterializeVertexBuffers(bad) && bad.vertex_pages &&
              bad.position_buffer.empty() && bad.element_buffer.empty() && bad.index_buffer.empty(),
              "short index read cannot publish partial geometry");
    }
    auto materialGeometry=mesh;materialGeometry.element_buffer.resize(4);materialGeometry.element_buffer[0]=1;
    auto modified=ray_geometry::LoadOrBuildMeshBLAS(materialGeometry,dir,&loaded);
    check(modified&&!loaded&&modified->geometry_digest!=blas->geometry_digest,"normal/UV source changes invalidate shared SC/BVH identity");
    // R11: 旧用例用 "/dev/null/unwritable" 模拟写失败——该路径只在 POSIX 语义
    // 下必然不可写；Windows 把它当当前盘根相对路径 \dev\null\unwritable，十测
    // 实测该机器 create_directories 成功 → 保存成功 → persisted=true → 断言
    // 翻转失败。改用"把已存在的 BLAS 文件当目录"：两平台上 create_directories
    // 都必然失败，写失败模拟跨平台确定。
    bool persisted=true;auto memoryOnly=ray_geometry::LoadOrBuildMeshBLAS(mesh,blasFile/"unwritable",nullptr,&persisted);
    check(memoryOnly&&!persisted,"write failure keeps valid geometry and reports not persisted");
    u64 source=ray_geometry::SceneSourceDigest(in);
    check(ray_geometry::SaveSceneBVH(sceneFile,scene,source),"two-level scene saved");
    ray_geometry::SceneBVH diskScene;
    check(ray_geometry::LoadSceneBVH(sceneFile,source,diskScene) && diskScene.triangles.size()==1 && diskScene.instances.size()==2,"two-level scene roundtrip preserves sharing");
    check(ray_geometry::Trace(diskScene,o,d,.05,50,hit)==1 && hit.instance_id==22 && hit.geometry_digest==blas->geometry_digest,"loaded two-level nearest and identity");
    check(ray_geometry::LoadOrBuildSceneBVH(in,dir,diskScene,&loaded)&&!loaded,"cold scene cache builds");
    check(ray_geometry::LoadOrBuildSceneBVH(in,dir,diskScene,&loaded)&&loaded,"warm scene cache loads");
    auto changed=in;math::set_elem(changed[0].world,3,2,6);
    check(ray_geometry::SceneSourceDigest(changed)!=source && !ray_geometry::LoadSceneBVH(sceneFile,ray_geometry::SceneSourceDigest(changed),diskScene),"transform invalidates stored TLAS");
    changed=in;changed[0].instance_id=11;
    check(ray_geometry::SceneSourceDigest(changed)!=source,"instance reassignment invalidates TLAS");
    auto invalid=*blas;invalid.nodes[0].links[2]=99;
    check(!ray_geometry::SaveMeshBLAS(dir/"invalid.blas",invalid),"bad leaf range rejected");
    invalid=*blas;invalid.triangles[0].a[3]=std::bit_cast<float>(99u);
    check(!ray_geometry::SaveMeshBLAS(dir/"bad-triangle.blas",invalid),"invalid original triangle identity rejected");
    invalid=*blas;invalid.nodes[0].links[3]=0;invalid.nodes[0].links[0]=0;invalid.nodes[0].links[1]=0;
    check(!ray_geometry::SaveMeshBLAS(dir/"cycle.blas",invalid),"cycle rejected");
    std::filesystem::remove_all(dir);
    // Rotate local Z onto world X, add shear and non-uniform scale.
    auto rotated=matrix(1,1,1);math::set_column(rotated,0,math::v4{0,0,-2,0});math::set_column(rotated,1,math::v4{.3f,3,0,0});math::set_column(rotated,2,math::v4{.25f,0,0,0});math::set_column(rotated,3,math::v4{4,0,0,1});
    in={{blas,rotated,7}};check(scene.Build(in),"rotated sheared scene");
    float dx[]={1,0,0};check(ray_geometry::Trace(scene,o,dx,.05,50,hit)==1 && std::abs(hit.t-4)<1e-6,"inverse ray preserves t");
    auto singular=matrix(0,1,1);in.push_back({blas,singular,8});
    check(!scene.Build(in) && scene.top.empty(),"singular scene fails closed");
    in={{blas,world,1},{nullptr,world,2}};check(!scene.Build(in)&&scene.top.empty(),"missing mesh cannot certify sky");
    indices[2]=3;std::memcpy(mesh.index_buffer.data(),indices,sizeof(indices));check(!ray_geometry::BuildMeshBLAS(mesh),"bad index rejected");
    indices[2]=2;std::memcpy(mesh.index_buffer.data(),indices,sizeof(indices));v[0][0]=std::bit_cast<float>(0x7fc00000u);std::memcpy(mesh.position_buffer.data(),v,sizeof(v));check(!ray_geometry::BuildMeshBLAS(mesh),"nonfinite mesh rejected under fast math");
    check(scene.Build(std::span<const ray_geometry::InstanceInput>(&in[0],1)),"valid scene restores");
    float nanRay[]={std::bit_cast<float>(0x7fc00000u),0,1};check(ray_geometry::Trace(scene,o,nanRay,.05,50,hit)==-1,"invalid ray unknown");
    std::cout<<tests-fail<<'/'<<tests<<" checks passed\n";return fail?1:0;
}
