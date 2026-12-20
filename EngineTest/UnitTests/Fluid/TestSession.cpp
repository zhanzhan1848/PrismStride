#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Engine/Fluid/FluidSession.h"
#include "Engine/Fluid/LiquidSurfaceMesh.h"

#include <cassert>
#include <cmath>
#include <cstdio>

using namespace prism::fluid;

namespace {
SessionConfig smoke_config() {
    SessionConfig config;
    config.id = "session-smoke";
    config.preset = SessionPreset::smoke;
    config.obstacle = true;
    return config;
}

void test_smoke_fixed_clock_mass_and_reset() {
    FluidSession session;
    std::string error;
    assert(session.Configure(smoke_config(), false, error));
    SessionSnapshot initial;
    assert(session.Sample(initial, error));
    assert(initial.positions.size() == 15);
    assert(initial.totalMassKg > 0.0f);
    for (int i=0;i<1200;++i) assert(session.AdvanceFixedStep(error));
    SessionSnapshot final;
    assert(session.Sample(final, error));
    assert(std::abs(final.seconds - 10.0) < 1e-4);
    assert(std::abs(final.totalMassKg - initial.totalMassKg) < 1e-6f);
    assert(final.massErrorFraction < 1e-5f);
    bool moved = false;
    for (size_t i=0;i<final.positions.size();++i) {
        moved |= final.positions[i] != initial.positions[i];
        assert(final.positions[i][1] >= 0.079f && final.positions[i][1] <= 1.921f);
        assert(std::isfinite(final.densityKgPerM3[i]));
    }
    assert(moved);
    assert(!session.Advance(0.5, error));
    assert(session.seconds() == final.seconds);
    session.Reset();
    assert(!session.configured());
    assert(!session.Sample(final, error));
}

void test_repeatability() {
    FluidSession a, b;
    std::string error;
    assert(a.Configure(smoke_config(), false, error));
    assert(b.Configure(smoke_config(), false, error));
    for (int i=0;i<240;++i) {
        assert(a.AdvanceFixedStep(error));
        assert(b.AdvanceFixedStep(error));
    }
    SessionSnapshot sa, sb;
    assert(a.Sample(sa, error) && b.Sample(sb, error));
    assert(sa.positions == sb.positions);
    assert(sa.velocities == sb.velocities);
    assert(sa.densityKgPerM3 == sb.densityKgPerM3);
}

void test_requested_gpu_reports_cpu_fallback_without_device() {
    auto config = smoke_config();
    config.solverBackend = "gpu";
    FluidSession session;
    std::string error;
    assert(session.Configure(config, false, error));
    SessionSnapshot snapshot;
    assert(session.Sample(snapshot, error));
    assert(snapshot.solverBackend == "cpu");
    assert(snapshot.solverFallbackReason.find("no RHI device") != std::string::npos);
}

void test_fine_water_release_surface_settings_and_topology() {
    SessionConfig config;
    config.id = "water-release-detail-test";
    config.preset = SessionPreset::pour;
    config.liquidBlockSize = 12;
    config.liquidParticleSpacingMeters = 0.04f;
    config.liquidInitialVelocityMetersPerSecond = 1.1f;
    config.liquidSurfaceMesh.cellSizeMeters = 0.018f;
    config.liquidSurfaceMesh.supportRadiusMeters = 0.10f;
    config.liquidSurfaceMesh.isoValue = 0.65f;
    FluidSession session;
    std::string error;
    assert(session.Configure(config, false, error));
    SessionSnapshot initial;
    assert(session.Sample(initial, error));
    assert(initial.positions.size() == 1728);
    assert(std::abs(initial.totalMassKg - 110.592f) < 0.01f);
    assert(initial.liquidSurfaceMesh.cellSizeMeters == config.liquidSurfaceMesh.cellSizeMeters);
    assert(initial.liquidSurfaceMesh.supportRadiusMeters == config.liquidSurfaceMesh.supportRadiusMeters);
    assert(initial.liquidSurfaceMesh.isoValue == config.liquidSurfaceMesh.isoValue);
    LiquidSurfaceMeshData initialMesh;
    assert(BuildLiquidSurfaceMesh(session.liquidParticles(), initial.liquidSurfaceMesh,
                                  initialMesh, &error));
    assert(ValidateClosedLiquidSurface(initialMesh, &error));
    assert(initialMesh.vertices.size() > 5474);

    for (int frame = 0; frame < 30; ++frame) assert(session.AdvanceFixedStep(error));
    SessionSnapshot impact;
    assert(session.Sample(impact, error));
    assert(impact.positions.size() == initial.positions.size());
    assert(impact.positions != initial.positions);
    LiquidSurfaceMeshData impactMesh;
    assert(BuildLiquidSurfaceMesh(session.liquidParticles(), impact.liquidSurfaceMesh,
                                  impactMesh, &error));
    assert(ValidateClosedLiquidSurface(impactMesh, &error));
    std::printf("water release detail particles=%zu vertices=%zu triangles=%zu impactVertices=%zu impactTriangles=%zu\n",
                initial.positions.size(), initialMesh.vertices.size(), initialMesh.indices.size() / 3,
                impactMesh.vertices.size(), impactMesh.indices.size() / 3);
}

void test_drop_impact_pool_layout_and_surface_topology() {
    SessionConfig config;
    config.id = "water-drop-impact-test";
    config.preset = SessionPreset::pour;
    config.liquidSeedLayout = "drop-impact";
    config.liquidBlockSize = 12;
    config.liquidParticleSpacingMeters = 0.035f;
    config.liquidInitialVelocityMetersPerSecond = 0.25f;
    config.liquidPoolRadiusMeters = 0.48f;
    config.liquidPoolDepthMeters = 0.105f;
    config.liquidDropRadiusMeters = 0.14f;
    config.liquidImpactSpeedMetersPerSecond = 1.2f;
    config.liquidSurfaceMesh.cellSizeMeters = 0.018f;
    config.liquidSurfaceMesh.supportRadiusMeters = 0.095f;
    config.liquidSurfaceMesh.isoValue = 0.54f;
    config.obstacle = false;

    FluidSession session;
    std::string error;
    assert(session.Configure(config, false, error));
    SessionSnapshot initial;
    assert(session.Sample(initial, error));
    assert(initial.positions.size() > 2000 && initial.positions.size() < 4000);
    std::size_t lowPoolSamples = 0;
    std::size_t highDropSamples = 0;
    for (const auto& position : initial.positions) {
        if (position[1] < 0.18f) ++lowPoolSamples;
        if (position[1] > 0.3f) ++highDropSamples;
    }
    assert(lowPoolSamples > 1500 && highDropSamples > 200);
    assert(std::abs(initial.totalMassKg - float(initial.positions.size()) * 0.042875f) < 0.05f);

    LiquidSurfaceMeshData initialMesh;
    assert(BuildLiquidSurfaceMesh(session.liquidParticles(), initial.liquidSurfaceMesh,
                                  initialMesh, &error));
    assert(ValidateClosedLiquidSurface(initialMesh, &error));
    for (int step = 0; step < 24; ++step) assert(session.AdvanceFixedStep(error));
    SessionSnapshot impact;
    assert(session.Sample(impact, error));
    assert(impact.positions.size() == initial.positions.size());
    LiquidSurfaceMeshData impactMesh;
    assert(BuildLiquidSurfaceMesh(session.liquidParticles(), impact.liquidSurfaceMesh,
                                  impactMesh, &error));
    assert(ValidateClosedLiquidSurface(impactMesh, &error));
    std::printf("drop impact particles=%zu pool=%zu drop=%zu initial=%zu/%zu impact=%zu/%zu time=%.3fs\n",
        initial.positions.size(), lowPoolSamples, highDropSamples,
        initialMesh.vertices.size(), initialMesh.indices.size()/3,
        impactMesh.vertices.size(), impactMesh.indices.size()/3, impact.seconds);
}
}

int main() {
    test_smoke_fixed_clock_mass_and_reset();
    test_repeatability();
    test_requested_gpu_reports_cpu_fallback_without_device();
    test_fine_water_release_surface_settings_and_topology();
    test_drop_impact_pool_layout_and_surface_topology();
    std::puts("FluidSession native CPU checks passed");
    return 0;
}
