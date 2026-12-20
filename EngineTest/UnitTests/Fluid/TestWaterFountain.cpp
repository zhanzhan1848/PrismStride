#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Engine/Fluid/WaterFountain.h"
#include "Engine/Fluid/FluidReferenceQuality.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>

using namespace prism::fluid;

namespace {

bool same_particles(const std::vector<Particle>& a,const std::vector<Particle>& b) {
    if(a.size()!=b.size())return false;
    for(std::size_t i=0;i<a.size();++i)
        if(a[i].position!=b[i].position||a[i].velocity!=b[i].velocity||a[i].massKg!=b[i].massKg)
            return false;
    return true;
}

void test_continuous_bounded_jet_and_recycling() {
    WaterFountain fountain;
    std::string error;
    assert(!fountain.Advance(0.0,error));
    assert(fountain.particle_count()==0 && fountain.time_seconds()==0.0);
    WaterFountainConfig config;
    assert(fountain.Configure(config,error));
    const std::size_t poolCount = fountain.pool_particle_count();
    assert(poolCount > 120 && poolCount < 400);
    assert(fountain.particle_count() == poolCount);

    for (int step = 0; step < 60; ++step) assert(fountain.AdvanceFixedStep(error));
    assert(fountain.step_index() == 60);
    assert(std::abs(fountain.time_seconds() - 0.5) < 1.0e-10);
    assert(fountain.emitted_count() == 60);
    const std::size_t firstJetIndex = poolCount;
    assert(firstJetIndex < fountain.particles().size());
    const float earlyJetHeight = fountain.particles()[firstJetIndex].position[1];
    const float earlyJetRadius = std::hypot(fountain.particles()[firstJetIndex].position[0],
                                            fountain.particles()[firstJetIndex].position[2]);
    float maximumHeight = 0.0f;
    float maximumRadius = 0.0f;
    for (const Particle& particle : fountain.particles()) {
        maximumHeight = std::max(maximumHeight,particle.position[1]);
        maximumRadius = std::max(maximumRadius,std::hypot(particle.position[0],particle.position[2]));
        assert(std::isfinite(particle.position[0]) && std::isfinite(particle.position[1]) &&
               std::isfinite(particle.position[2]));
        assert(particle.position[1] >= fountain.config().particleSpacingMeters * 0.3124f);
    }
    assert(maximumHeight > 1.0f);
    assert(earlyJetRadius > 0.20f);
    assert(maximumRadius > 0.35f);
    assert(fountain.particle_count()==poolCount+60);
    assert(fountain.emission_capacity()==246);

    const auto beforeFailedReconfigure=fountain.particles();
    const auto beforeFailedConfig=fountain.config();
    const double beforeFailedTime=fountain.time_seconds();
    WaterFountainConfig invalidConfig=config;
    invalidConfig.particleSpacingMeters=0.01f;
    assert(!fountain.Configure(invalidConfig,error));
    assert(fountain.config().particleSpacingMeters==beforeFailedConfig.particleSpacingMeters);
    assert(fountain.time_seconds()==beforeFailedTime);
    assert(same_particles(fountain.particles(),beforeFailedReconfigure));

    LiquidSurfaceMeshData mesh;
    assert(fountain.BuildSurface(kFountainSurfaceMesh,mesh,error));
    assert(!mesh.vertices.empty() && !mesh.indices.empty());
    assert(mesh.sampleBounds.maximum[1] > 1.0f);
    std::size_t coveredJetSamples=0;
    float maximumCenterlineDistance=0.0f;
    for(int sample=1;sample<=32;++sample) {
        const float flightTime=0.46f*float(sample)/32.0f;
        const Vec3 centerline{
            config.emissionPositionXMeters+config.horizontalSpeedMetersPerSecond*flightTime,
            config.emissionHeightMeters+config.jetSpeedMetersPerSecond*flightTime-
                0.5f*9.81f*flightTime*flightTime,
            0.0f};
        const auto nearest=[&](const LiquidSurfaceMeshData& data) {
            float closest=std::numeric_limits<float>::max();
            for(const auto& vertex:data.vertices) {
                const float dx=vertex.positionMeters[0]-centerline[0];
                const float dy=vertex.positionMeters[1]-centerline[1];
                const float dz=vertex.positionMeters[2]-centerline[2];
                closest=std::min(closest,std::sqrt(dx*dx+dy*dy+dz*dz));
            }
            return closest;
        };
        const float distance=nearest(mesh);
        maximumCenterlineDistance=std::max(maximumCenterlineDistance,distance);
        coveredJetSamples+=distance<0.12f;
    }
    assert(coveredJetSamples==32);
    assert(maximumCenterlineDistance<0.12f);
    std::printf("fountain surface mesh vertices=%zu triangles=%zu rising-jet coverage=%zu/32 max centerline distance=%.3fm\n",
        mesh.vertices.size(),mesh.indices.size()/3,coveredJetSamples,maximumCenterlineDistance);

    for (int step = 60; step < 420; ++step) assert(fountain.AdvanceFixedStep(error));
    assert(fountain.time_seconds() >= 3.49 && fountain.time_seconds() <= 3.51);
    assert(fountain.emitted_count() == 420);
    assert(fountain.recycled_particle_count() > 0);
    assert(fountain.particle_count() == poolCount + fountain.emission_capacity());
    assert(fountain.particles()[firstJetIndex].position[1] < earlyJetHeight + 0.25f);

    fountain.Reset();
    assert(fountain.particle_count() == 0 && fountain.emitted_count() == 0);
    assert(!fountain.AdvanceFixedStep(error));
}

void test_spacing_and_nozzle_boundary_configuration() {
    WaterFountain fountain;
    WaterFountainConfig boundary;
    boundary.particleSpacingMeters=0.20f;
    boundary.emissionHeightMeters=0.12f;
    std::string error;
    assert(fountain.Configure(boundary,error));
    const float radius=0.3125f*boundary.particleSpacingMeters;
    for(std::size_t i=0;i<fountain.pool_particle_count();++i)
        assert(fountain.particles()[i].position[1]>=radius-1.0e-6f);
    assert(fountain.Advance(0.0,error));
    assert(fountain.step_index()==0 && fountain.emitted_count()==0);
    assert(fountain.Advance(1.0/240.0,error));
    assert(fountain.step_index()==0 && fountain.emitted_count()==0);
    for(int step=0;step<24;++step) assert(fountain.AdvanceFixedStep(error));
    assert(fountain.step_index()==24 && fountain.emitted_count()==1);
    assert(fountain.Advance(1.0/60.0,error));
    assert(fountain.step_index()==26 && fountain.emitted_count()==1);

    LiquidSolver solver;
    LiquidConfig liquid;
    liquid.bounds={{-1.0f,0.0f,-1.0f},{1.0f,2.0f,1.0f}};
    liquid.particleRadiusMeters=0.05f;
    liquid.smoothingRadiusMeters=0.2f;
    assert(solver.Configure(liquid));
    const Particle outside{{0.0f,0.049f,0.0f},{0.0f,0.0f,0.0f},1.0f};
    assert(!solver.AddParticles({outside}));
    assert(solver.AddParticles({{{0.0f,0.05f,0.0f},{0.0f,0.0f,0.0f},1.0f}}));
    const Particle before=solver.particles()[0];
    assert(!solver.SetParticleState(0,outside));
    assert(solver.particles()[0].position==before.position);
}

void test_high_resolution_preserves_fountain_discharge() {
    const auto quality=WaterFountainReferenceResolution(FluidReferenceQuality::High);
    WaterFountain fountain;
    WaterFountainConfig config;
    config.particleSpacingMeters=quality.particleSpacingMeters;
    std::string error;
    assert(fountain.Configure(config,error));
    for(int step=0;step<120;++step) assert(fountain.AdvanceFixedStep(error));
    const double referenceDischarge=120.0*1000.0*0.07*0.07*0.07;
    const double actualDischarge=fountain.emitted_count()*
        fountain.particles().back().massKg;
    assert(std::abs(actualDischarge/referenceDischarge-1.0)<0.005);
    assert(fountain.emission_capacity()>246);

    const auto standard=WaterFountainReferenceResolution(FluidReferenceQuality::Standard);
    WaterFountain standardFountain;
    WaterFountainConfig standardConfig;
    standardConfig.particleSpacingMeters=standard.particleSpacingMeters;
    assert(standardFountain.Configure(standardConfig,error));
    for(int step=0;step<120;++step) assert(standardFountain.AdvanceFixedStep(error));
    LiquidSurfaceMeshData standardMesh,highMesh;
    assert(standardFountain.BuildSurface(standard.surfaceMesh,standardMesh,error));
    assert(fountain.BuildSurface(quality.surfaceMesh,highMesh,error));
    assert(highMesh.vertices.size()>standardMesh.vertices.size());
    assert(highMesh.indices.size()>standardMesh.indices.size());
}

} // namespace

int main() {
    test_continuous_bounded_jet_and_recycling();
    test_spacing_and_nozzle_boundary_configuration();
    test_high_resolution_preserves_fountain_discharge();
    std::puts("Water fountain native checks passed");
    return 0;
}
