#include "Graphics/RenderPipeline/Modules/WorldShadowCull.h"

#include <array>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

int main() {
    using namespace prism;
    using namespace prism::graphics;
    using namespace prism::graphics::world_shadow;
    {
        std::array<rhi::RHIMeshlet, 5> headers{};
        std::array<u32, 10> pairs{4,4,3,3,2,2,1,1,0,0};
        for (u32 i = 0; i < 5; ++i) headers[i].triangle_count = 8u << i;
        const auto args = BucketCasters(pairs, headers, true);
        for (u32 i = 0; i < 5; ++i) {
            if (args[4*i] != (24u << i) || args[4*i+1] != 1 || args[4*i+3] != i ||
                pairs[i*2] != i || pairs[i*2+1] != i) return 20;
        }
        const auto single = BucketCasters(pairs, headers, false);
        if (single[0] != 384 || single[1] != 5 || single[5]) return 21;
        if (!ExcludedCaster(17, 17) || ExcludedCaster(17, 18) || ExcludedCaster(~0u, ~0u)) return 22;
    }
    const PointVolume volume = PointVolume::ForLight({0,0,0,10}, .03f, 256);
    const math::v3 axes[]{{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (u32 face = 0; face < 6; ++face)
        if (volume.Faces(axes[face], .01f) != (1u << face)) return 1;
    if (volume.Faces({2,2,0},0) != 5 || volume.Faces({2,2,-2},0) != 37 ||
        volume.Faces({0,0,0},1) != 63 || volume.Faces({5,5.1f,0},.1f) != 5) return 2;
    if (volume.Faces({11,0,0},.1f) || volume.Faces({10.08f,0,0},0) != 1 ||
        !PointVolume::ForLight({0,0,0,0},0,256).Faces({0,0,1000},.5f)) return 3;

    // Every in-range point sampled inside a caster sphere must retain
    // its major-axis face, including translated and edge-crossing casters.
    std::mt19937 rng(267);
    std::uniform_real_distribution<float> pick(-5,5);
    const auto shifted = PointVolume::ForLight({300,-20,30,10},0,256);
    for (int sample = 0; sample < 20000; ++sample) {
        const math::v3 p{pick(rng),pick(rng),pick(rng)};
        const math::v3 offset{pick(rng)*.1f,pick(rng)*.1f,pick(rng)*.1f};
        const auto mask = shifted.Faces(shifted.origin + p + offset, rhi::math::Length(offset));
        u32 face = 0;
        for (u32 f = 1; f < 6; ++f)
            if (rhi::math::Dot(axes[f],p) > rhi::math::Dot(axes[face],p)) face = f;
        if (!(mask & (1u << face))) return 4;
    }

    std::array<InstanceData,3> instances{};
    for (auto& inst : instances) {
        inst.world_matrix = rhi::math::CreateScaleMatrix({-3,2,1});
        inst.bounds_radius = 8;
    }
    instances[0].entity_id = 7;
    instances[0].cluster_count = 1;
    instances[1].entity_id = 0x00100007;
    instances[1].cluster_start = 1;
    instances[1].cluster_count = 3;
    instances[2].cluster_start = 4;
    instances[2].cluster_count = 1;
    instances[2].bounds_center = {100,0,0};
    std::array<rhi::RHIMeshlet,3> meshlets{};
    meshlets[0].center[0] = 1;
    meshlets[1].center[0] = -1;
    meshlets[1].center[1] = 1.4f;
    meshlets[0].padding = meshlets[1].padding = std::bit_cast<u32>(.1f);
    // The absent fifth ID is safe only when the entire last instance is rejected.
    const u32 map[]{0,0};
    using Pair = std::pair<u32,u32>;
    std::vector<Pair> log;
    auto emit = [&](u32 owner, u32 id, u32 mask) { log.emplace_back(instances[owner].cluster_start + id,mask); return true; };
    if (!VisitCasters(instances,map,meshlets,5,&volume,true,7,emit) ||
        log != std::vector<Pair>{{1,2},{2,5},{3,63}}) return 5;
    log.clear();
    const u32 bases[]{0,0,0};
    if (!VisitCasters(instances,bases, {},5,nullptr,true,7,emit) ||
        log != std::vector<Pair>{{1,1},{2,1},{3,1},{4,1}}) return 6;
    instances.back().bounds_center = {0,0,0};
    if (VisitCasters(instances,map,meshlets,5,&volume,true,7,emit)) return 7;
    if (VisitCasters(instances,map,meshlets,4,nullptr,true,7,emit)) return 8;
    if (VisitCasters(instances,map,meshlets,5,nullptr,false,7,[](u32,u32,u32){return false;})) return 9;
    std::array<WorldLightRecord, 2> lights{};
    lights[0].identity[0] = 7;
    lights[0].identity[1] = 1;
    lights[0].identity[2] = 1;
    lights[0].cone_bias.z = 1.f;
    lights[0].position_range = {1, 2, 3, 4};
    if (HasCoincidentEmitter(lights, 0)) return 10;
    lights[1] = lights[0];
    lights[1].identity[0] = 0x00100007;
    lights[1].identity[2] = 0; // The unshadowed shell still occludes its sibling.
    lights[1].position_range.w = 15;
    if (!HasCoincidentEmitter(lights, 0) || !HasCoincidentEmitter(lights, 1)) return 11;
    lights[1].position_range.x = std::nextafter(1.f, 2.f);
    if (HasCoincidentEmitter(lights, 0)) return 12;
    lights[1].position_range.x = 1.f;
    lights[1].cone_bias.z = 0.f;
    if (HasCoincidentEmitter(lights, 0) || HasCoincidentEmitter(lights, 1)) return 13;
    lights[1].cone_bias.z = 1.f;
    lights[1].identity[1] = 3;
    if (HasCoincidentEmitter(lights, 0) || HasCoincidentEmitter(lights, 1)) return 14;
    std::puts("Point shadow faces, range, order, emitter IDs, siblings and invalid streams passed");
}
