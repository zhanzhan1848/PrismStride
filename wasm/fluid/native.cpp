#include "Fluid/CoupledWaterSphere.h"
#include "Fluid/DamBreak.h"
#include "Fluid/FluidReferenceQuality.h"
#include "Fluid/LiquidDropImpact.h"
#include "Fluid/LiquidSurfaceMesh.h"
#include "Fluid/OceanWaveMesh.h"
#include "Fluid/WaterFountain.h"
#include "Fluid/SmokeOptics.h"
#include "Fluid/SmokeVolumePresets.h"
#include "FluidReferenceCases.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace prism::fluid;

enum class Example { water, explosion, sphere, fountain, ocean, damBreak, trailBurst, clusterBloom };
constexpr double frameSeconds = 1.0 / 30.0;
constexpr float solverStepSeconds = 1.0f / 120.0f;

struct Preview {
    Example example{};
    FluidReferenceQuality quality{FluidReferenceQuality::High};
    unsigned frames{};
    bool ready{};
    LiquidSolver liquid;
    SmokeVolumeField smoke;
    float smokeExtinction{reference_case::mushroom.extinction};
    CoupledWaterSphere coupled;
    WaterFountain fountain;
    OceanWaveMesh ocean;
    LiquidSurfaceMeshData surface;
    LiquidSurfaceMeshConfig meshSettings;
    std::vector<std::uint8_t> densityHeat;
    std::array<unsigned,6> smokeBounds{}; // Half-open voxel bounds of the visible upload.
    std::array<float,8> sphereStats{};
    std::string error;

    bool initializeDrop() {
        const auto resolution = WaterDropReferenceResolution(quality);
        const float dropSpacing = std::max(resolution.particleSpacingMeters, reference_case::liquidParticleSpacingMeters);
        LiquidConfig config;
        const float halfWidth = reference_case::liquidBasinHalfWidthMeters;
        config.bounds = {{-halfWidth,0,-halfWidth},{halfWidth,2.0f,halfWidth}};
        config.smoothingRadiusMeters = 2.0f * dropSpacing;
        config.particleRadiusMeters = 0.3125f * dropSpacing;
        config.maximumStepSeconds = solverStepSeconds;
        if (!liquid.Configure(config)) {
            error = "Could not configure the water basin";
            return false;
        }
        const float mass = config.restDensityKgPerM3 * dropSpacing * dropSpacing * dropSpacing;
        std::vector<Particle> seed;
        // Production water-release dimensions, gravity and impact velocity with a browser sampling budget.
        AppendDropImpactParticles(seed,reference_case::liquidPoolRadiusMeters,
            reference_case::liquidPoolDepthMeters,reference_case::liquidDropRadiusMeters,
            dropSpacing,config.particleRadiusMeters,mass,reference_case::liquidInitialVelocityMetersPerSecond,
            reference_case::liquidImpactSpeedMetersPerSecond, true);
        if (!liquid.AddParticles(seed)) {
            error = "Could not initialize the drop and pool particles";
            return false;
        }
        meshSettings = {std::max(resolution.surfaceMesh.cellSizeMeters,reference_case::liquidSurfaceCellSizeMeters),
            std::max(resolution.surfaceMesh.supportRadiusMeters,reference_case::liquidSurfaceSupportRadiusMeters),
            reference_case::liquidSurfaceIsoValue};
        return true;
    }

    bool initialize(int kind) {
        if (kind < 0 || kind > static_cast<int>(Example::clusterBloom)) {
            error = "Unknown fluid example";
            return false;
        }
        example = static_cast<Example>(kind);
        switch (example) {
        case Example::water:
            if (!initializeDrop()) return false;
            break;
        case Example::explosion:
            if (!initializeSmoke(reference_case::mushroom)) return false;
            break;
        case Example::trailBurst:
            if (!initializeSmoke(reference_case::trailBurst)) return false;
            break;
        case Example::clusterBloom:
            if (!initializeSmoke(reference_case::clusterBloom)) return false;
            break;
        case Example::sphere:
            if (!initializeSphere()) return false;
            break;
        case Example::fountain: {
            const auto resolution = WaterFountainReferenceResolution(quality);
            WaterFountainConfig config;
            config.particleSpacingMeters = resolution.particleSpacingMeters;
            meshSettings = resolution.surfaceMesh;
            if (!fountain.Configure(config, error)) return false;
            break;
        }
        case Example::ocean: {
            const auto config = quality == FluidReferenceQuality::High
                ? kOceanHighQualityMeshConfig : OceanWaveMeshConfig{};
            if (!ocean.Configure(config, error)) return false;
            break;
        }
        case Example::damBreak:
            meshSettings = DamBreakReferenceResolution(quality).surfaceMesh;
            if (!InitializeDamBreak(liquid, DamBreakReferenceResolution(quality).particleSpacingMeters)) {
                error = "Could not seed the dam-break reservoir";
                return false;
            }
            break;
        }
        if (quality == FluidReferenceQuality::High) meshSettings.anisotropyStrength = 0.75f;
        ready = publish(0.0);
        return ready;
    }

    bool initializeSmoke(const reference_case::SmokeCase& recipe) {
        SmokeVolumeField::Config config;
        config.seed = recipe.seed;
        if (!ParseSmokeVolumeStyle(recipe.style, config.style)) {
            error = "Unknown smoke style in the gallery recipe";
            return false;
        }
        config.highFidelity = quality == FluidReferenceQuality::High;
        config.resolutionX = config.highFidelity ? 90 : 45;
        config.resolutionY = config.highFidelity ? 140 : 70;
        config.resolutionZ = config.resolutionX;
        smokeExtinction = recipe.extinction;
        return smoke.Initialize(config, error);
    }

    bool initializeSphere() {
        CoupledWaterSphereConfig config;
        const auto resolution = FloatingSphereReferenceResolution(quality);
        config.particleSpacingMeters = resolution.particleSpacingMeters;
        meshSettings = resolution.surfaceMesh;
        return coupled.Configure(config,error);
    }

    bool advanceSphere() {
        float sphereImpulse = 0.0f, waterImpulse = 0.0f;
        for (unsigned i=0; i<4; ++i) {
            if (!coupled.AdvanceFixedStep(error)) return false;
            const auto& state = coupled.state();
            sphereImpulse += state.sphereHydrodynamicForceNewtons[1]*solverStepSeconds;
            waterImpulse += state.waterReactionImpulseNewtonSeconds[1];
        }
        sphereStats[4] = sphereImpulse / float(frameSeconds);
        sphereStats[5] = waterImpulse / float(frameSeconds);
        return true;
    }

    bool pushSphere() {
        const float impulse = -1.15f*coupled.state().sphereMassKg;
        return coupled.ApplySphereImpulse({0.0f,impulse,0.0f});
    }

    bool publishSphere() {
        const auto& state = coupled.state();
        std::copy(state.spherePositionMeters.begin(),state.spherePositionMeters.end(),sphereStats.begin());
        sphereStats[3] = state.sphereRadiusMeters;
        sphereStats[6] = state.localWaterSurfaceYMeters;
        sphereStats[7] = state.submergedFraction;
        return BuildLiquidSurfaceMesh(coupled.waterParticles(),meshSettings,surface,&error);
    }

    const LiquidSurfaceMeshData& mesh() const {
        return example == Example::ocean ? ocean.data() : surface;
    }

    bool publish(double seconds) {
        if (example == Example::ocean)
            return quality == FluidReferenceQuality::High
                ? ocean.Update(kOceanHighQualityWaves, seconds, error)
                : ocean.Update(kOceanReferenceWaves, seconds, error);
        if (example == Example::fountain)
            return fountain.BuildSurface(meshSettings, surface, error);
        if (example == Example::sphere) return publishSphere();
        if (example == Example::water || example == Example::damBreak)
            return BuildLiquidSurfaceMesh(liquid.particles(),meshSettings,surface,&error);

        const auto& field = smoke.snapshot();
        const auto& optical = field.opticalDensity();
        densityHeat.resize(2 * optical.size());
        const unsigned nx = field.resolutionX, ny = field.resolutionY, nz = field.resolutionZ;
        smokeBounds = {nx, ny, nz, 0, 0, 0};
        std::size_t i = 0;
        for (unsigned z = 0; z < nz; ++z) {
            for (unsigned y = 0; y < ny; ++y) {
                unsigned firstX = nx, endX = 0;
                for (unsigned x = 0; x < nx; ++x, ++i) {
                    const float temperature = field.temperatureKelvin[i];
                    const auto density = byte(FlameScatteringDensity(optical[i], temperature));
                    densityHeat[2*i] = density;
                    densityHeat[2*i+1] = byte((temperature-293.15f)/1600.0f);
                    if (density != 0) {
                        firstX = std::min(firstX, x);
                        endX = x + 1;
                    }
                }
                if (endX == 0) continue;
                smokeBounds[0] = std::min(smokeBounds[0], firstX);
                smokeBounds[1] = std::min(smokeBounds[1], y);
                smokeBounds[2] = std::min(smokeBounds[2], z);
                smokeBounds[3] = std::max(smokeBounds[3], endX);
                smokeBounds[4] = std::max(smokeBounds[4], y + 1);
                smokeBounds[5] = z + 1;
            }
        }
        if (smokeBounds[3] == 0) smokeBounds.fill(0);
        return true;
    }

    static std::uint8_t byte(float normalized) {
        return static_cast<std::uint8_t>(255.0f*std::clamp(normalized,0.0f,1.0f)+0.5f);
    }

    bool simulateFrame() {
        switch (example) {
        case Example::water:
        case Example::damBreak:
            for (unsigned i = 0; i < 4; ++i) {
                if (!liquid.Step(solverStepSeconds)) {
                    error = "The liquid solver rejected its fixed step";
                    return ready = false;
                }
            }
            break;
        case Example::explosion:
        case Example::trailBurst:
        case Example::clusterBloom:
            if (!smoke.Advance(frameSeconds,error)) return ready = false;
            break;
        case Example::sphere:
            if (!advanceSphere()) return ready = false;
            break;
        case Example::fountain:
            if (!fountain.Advance(frameSeconds, error)) return ready = false;
            break;
        case Example::ocean:
            // The wave spectrum is evaluated at the next logical time in publish().
            break;
        }
        ++frames;
        return true;
    }

    bool advance(unsigned count) {
        if (!ready || count == 0 || count > 3) return false;
        for (unsigned i = 0; i < count; ++i) {
            if (!simulateFrame()) return false;
        }
        ready = publish(frames * frameSeconds);
        return ready;
    }

    std::size_t particleCount() const {
        switch (example) {
        case Example::water:
        case Example::damBreak: return liquid.particles().size();
        case Example::sphere: return coupled.waterParticles().size();
        case Example::fountain: return fountain.particle_count();
        default: return 0;
        }
    }
};

static_assert(std::is_standard_layout_v<LiquidSurfaceVertex>);
static_assert(offsetof(LiquidSurfaceVertex,positionMeters) == 0);
static_assert(offsetof(LiquidSurfaceVertex,normal) == 3*sizeof(float));
static_assert(offsetof(LiquidSurfaceVertex,uv) == 6*sizeof(float));
static_assert(offsetof(LiquidSurfaceVertex,normalThicknessMeters) == 8*sizeof(float));
static_assert(sizeof(LiquidSurfaceVertex) == 9*sizeof(float));
static_assert(sizeof(Vec3) == 3*sizeof(float));
Preview preview;

} // namespace

extern "C" {
int fluid_reset_quality(int kind, int high) {
    preview = Preview{};
    preview.quality = high ? FluidReferenceQuality::High : FluidReferenceQuality::Standard;
    return preview.initialize(kind);
}
int fluid_reset(int kind) { return fluid_reset_quality(kind, 1); }
int fluid_step() { return preview.advance(1); }
int fluid_advance(unsigned frames) { return preview.advance(frames); }
unsigned fluid_particle_count() { return static_cast<unsigned>(preview.particleCount()); }
int fluid_push() { return preview.ready && preview.example == Example::sphere && preview.pushSphere(); }
double fluid_time() { return preview.frames * frameSeconds; }
float fluid_extinction() { return preview.smokeExtinction; }
const char* fluid_error() { return preview.error.c_str(); }
const LiquidSurfaceVertex* fluid_vertices() { return preview.mesh().vertices.data(); }
unsigned fluid_vertex_count() { return static_cast<unsigned>(preview.mesh().vertices.size()); }
const std::uint32_t* fluid_indices() { return preview.mesh().indices.data(); }
unsigned fluid_index_count() { return static_cast<unsigned>(preview.mesh().indices.size()); }
const std::uint8_t* fluid_volume() { return preview.densityHeat.data(); }
const Vec3* fluid_material() { return preview.smoke.snapshot().materialOffsetMeters.data(); }
const unsigned* fluid_smoke_bounds() { return preview.smokeBounds.data(); }
unsigned fluid_nx() { return preview.smoke.snapshot().resolutionX; }
unsigned fluid_ny() { return preview.smoke.snapshot().resolutionY; }
unsigned fluid_nz() { return preview.smoke.snapshot().resolutionZ; }
float fluid_floor_clearance() { return preview.coupled.state().sphereFloorClearanceMeters; }
const float* fluid_stats() { return preview.sphereStats.data(); }
}
