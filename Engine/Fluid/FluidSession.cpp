#include "FluidSession.h"
#include "SmokeVolumePresets.h"
#include "Fluid/LiquidDropImpact.h"
#include "Fluid/DamBreak.h"
#include "Fluid/OceanSurface.h"
#include "Graphics/Fluid/FluidCompute.h"
#include "Graphics/Fluid/FluidExtrasCompute.h"

#include "Simulation/SimulationAPI.h"

#ifndef DISABLE_PARTICLE_FX
#include "ParticleFX/core/PfxJson.h"
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>

namespace prism::fluid {
namespace {
constexpr double kDt = FluidSession::FixedTimeStepSeconds();
constexpr float kSolverDt = static_cast<float>(kDt);
constexpr float kSphereRadius = 0.15f;
constexpr float kWaterline = 0.4f;

bool finite3(const Vec3& p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}
constexpr float kParticleRadiusInSpacings = 0.3125f;

bool valid_liquid_settings(const SessionConfig& config) {
    const auto between = [](float value, float low, float high) {
        return value >= low && value <= high;
    };
    const auto& mesh = config.liquidSurfaceMesh;
    const bool layoutFits = config.liquidSeedLayout == "block" ||
        (config.liquidSeedLayout == "drop-impact" &&
         config.liquidPoolRadiusMeters + 2.0f * kParticleRadiusInSpacings * config.liquidParticleSpacingMeters <=
             config.liquidBasinHalfWidthMeters);
    return layoutFits && between(config.liquidParticleSpacingMeters, 0.015f, 0.2f) &&
        between(config.liquidInitialVelocityMetersPerSecond, -10.0f, 10.0f) &&
        between(config.liquidPoolRadiusMeters, 0.15f, 0.6f) && between(config.liquidPoolDepthMeters, 0.04f, 0.3f) &&
        between(config.liquidDropRadiusMeters, 0.05f, 0.25f) && between(config.liquidImpactSpeedMetersPerSecond, 0.0f, 5.0f) &&
        between(mesh.cellSizeMeters, 0.005f, 0.2f) &&
        mesh.supportRadiusMeters > mesh.cellSizeMeters && mesh.supportRadiusMeters <= 0.5f &&
        mesh.isoValue > 0.0f && mesh.isoValue <= 2.0f;
}
#ifndef DISABLE_PARTICLE_FX
template<size_t N>
bool read_float_array(const pfx::json::value* value, std::array<float, N>& result) {
    if (!value || !value->is_array() || value->array_size() != N) return false;
    for (size_t i=0; i<N; ++i) {
        const auto* element = value->array_at(i);
        if (!element->is_number() || !std::isfinite(element->as_f32())) return false;
        result[i] = element->as_f32();
    }
    return true;
}
#endif
}

bool ParseFluidSessionCase(const char* path, SessionConfig& config, std::string& error) {
#ifdef DISABLE_PARTICLE_FX
    (void)path;
    error = "Fluid case JSON support is disabled in this build";
    return false;
#else
    if (!path || !*path) { error = "Choose a fluid case file"; return false; }
    std::error_code ec;
    const auto length = std::filesystem::file_size(std::filesystem::u8path(path), ec);
    if (ec || length > 65536) { error = "Cannot read fluid case (maximum 64 KiB)"; return false; }
    std::string input(static_cast<size_t>(length), '\0');
    std::ifstream stream(std::filesystem::u8path(path), std::ios::binary);
    if (!stream.read(input.data(), static_cast<std::streamsize>(input.size()))) {
        error = "Cannot read fluid case";
        return false;
    }
    const auto parsed = pfx::json::parse(input.data(), input.size());
    if (!parsed.ok || !parsed.root || !parsed.root->is_object()) {
        error = "Invalid case JSON: " + parsed.error;
        return false;
    }
    const auto& root = *parsed.root;
    const auto* version = root.find("schemaVersion");
    const auto* id = root.find("id");
    const auto* preset = root.find("preset");
    if (!version || !version->is_number() || version->as_number() != 1.0 ||
        !id || !id->is_string() || id->as_string().empty() ||
        !preset || !preset->is_string()) {
        error = "Unsupported schemaVersion or missing id/preset";
        return false;
    }
    SessionConfig next{};
    next.id = id->as_string();
    const auto& name = preset->as_string();
    if (name == "smoke") next.preset = SessionPreset::smoke;
    else if (name == "pour") next.preset = SessionPreset::pour;
    else if (name == "dam-break") next.preset = SessionPreset::dam_break;
    else if (name == "fountain") next.preset = SessionPreset::fountain;
    else if (name == "coupled") next.preset = SessionPreset::coupled;
    else if (name == "float") next.preset = SessionPreset::floating_sphere;
    else if (name == "ocean") next.preset = SessionPreset::ocean;
    else if (name == "points") next.preset = SessionPreset::points;
    else if (name == "grid") next.preset = SessionPreset::grid;
    else if (name == "explosion") {
        next.preset = SessionPreset::explosion;
        next.smokeExtinctionM2PerKg = 22.0f;
    }
    else { error = "Choose explosion, smoke, pour, fountain, dam-break, coupled, float, ocean, points or grid"; return false; }
    const bool imported = next.preset == SessionPreset::points || next.preset == SessionPreset::grid;
    auto readString = [&](const char* key, std::string& output) {
        const auto* value = root.find(key);
        if (!value) return true;
        if (!value->is_string() || value->as_string().find('\0') != std::string::npos) return false;
        output = value->as_string();
        return true;
    };
    if (!readString("cache", next.cachePath) || !readString("upAxis", next.upAxis) ||
        !readString("fieldName", next.fieldName) || !readString("fieldUnit", next.fieldUnit) ||
        !readString("liquidSeedLayout", next.liquidSeedLayout) ||
        (next.upAxis != "Y" && next.upAxis != "Z") ||
        (imported && next.cachePath.empty()) ||
        (next.preset == SessionPreset::grid && (next.fieldName.empty() || next.fieldUnit.empty()))) {
        error = "Invalid cache binding, up axis, field name or unit";
        return false;
    }
    const auto number = [&](const char* key, float& out) {
        const auto* value = root.find(key);
        if (!value) return true;
        if (!value->is_number() || !std::isfinite(value->as_f32())) return false;
        out = value->as_f32();
        return true;
    };
    float fps = 30.0f;
    if (!number("fps", fps) || !number("metersPerUnit", next.metersPerUnit) ||
        !number("densityRatio", next.densityRatio) ||
        !number("smokeExtinctionM2PerKg", next.smokeExtinctionM2PerKg) ||
        !number("smokeTimeScale", next.smokeTimeScale) ||
        !number("waterTimeScale", next.waterTimeScale) ||
        !number("flowMetersPerSecond", next.flowMetersPerSecond) ||
        fps <= 0 || (!imported && (fps < 1 || fps > 120 || fps != std::floor(fps) || 120 % unsigned(fps))) ||
        (!imported && (next.upAxis != "Y" || next.metersPerUnit != 1)) ||
        next.metersPerUnit < 1e-6f || next.metersPerUnit > 1e6f ||
        next.densityRatio <= 0 || next.densityRatio >= 1 ||
        next.smokeExtinctionM2PerKg < 0 ||
        next.smokeTimeScale < 0 || next.smokeTimeScale > 4 ||
        next.waterTimeScale < 0 || next.waterTimeScale > 4 ||
        std::abs(next.flowMetersPerSecond) > 10) {
        error = "Invalid scale, fps, densityRatio (0,1), smokeTimeScale/waterTimeScale [0,4], smokeExtinctionM2PerKg (nonnegative m^2/kg), or flow (max 10 m/s). Native cases use meters, Y-up and fps dividing 120 Hz.";
        return false;
    }
    if (!number("liquidBasinHalfWidthMeters", next.liquidBasinHalfWidthMeters) ||
        next.liquidBasinHalfWidthMeters < 0.55f || next.liquidBasinHalfWidthMeters > 4.0f) {
        error = "liquidBasinHalfWidthMeters must be in [0.55, 4] meters";
        return false;
    }
    if (!number("liquidParticleSpacingMeters", next.liquidParticleSpacingMeters) ||
        !number("liquidInitialVelocityMetersPerSecond", next.liquidInitialVelocityMetersPerSecond) ||
        !number("liquidPoolRadiusMeters", next.liquidPoolRadiusMeters) ||
        !number("liquidPoolDepthMeters", next.liquidPoolDepthMeters) ||
        !number("liquidDropRadiusMeters", next.liquidDropRadiusMeters) ||
        !number("liquidImpactSpeedMetersPerSecond", next.liquidImpactSpeedMetersPerSecond) ||
        !number("liquidSurfaceCellSizeMeters", next.liquidSurfaceMesh.cellSizeMeters) ||
        !number("liquidSurfaceSupportRadiusMeters", next.liquidSurfaceMesh.supportRadiusMeters) ||
        !number("liquidSurfaceIsoValue", next.liquidSurfaceMesh.isoValue) ||
        !valid_liquid_settings(next)) {
        error = "Invalid liquid seed layout, particle spacing, pool/drop dimensions, impact speed or surface reconstruction settings";
        return false;
    }
    next.fps = fps;
    if (const auto* size = root.find("liquidBlockSize")) {
        if (!size->is_number() || size->as_number() < 2 || size->as_number() > 12 ||
            std::floor(size->as_number()) != size->as_number()) {
            error = "liquidBlockSize must be an integer between 2 and 12";
            return false;
        }
        next.liquidBlockSize = static_cast<int>(size->as_number());
    }
    if (const auto* patch = root.find("flowMap")) {
        OceanFlowMap map;
        std::array<float,4> bounds;
        const auto* currents = patch->find("currentsXZ");
        if (!patch->is_object() || !read_float_array(patch->find("boundsXZ"), bounds) ||
            !currents || !currents->is_array() || currents->array_size() != 4) {
            error = "flowMap requires boundsXZ [minX,maxX,minZ,maxZ] and four currentsXZ in m/s";
            return false;
        }
        map.minX=bounds[0]; map.maxX=bounds[1]; map.minZ=bounds[2]; map.maxZ=bounds[3];
        for (size_t i=0; i<map.currents.size(); ++i) {
            if (!read_float_array(currents->array_at(i), map.currents[i])) {
                error = "Each flowMap current must contain finite X and Z velocities";
                return false;
            }
        }
        if (!map.valid()) { error = "flowMap requires increasing bounds and speeds within +/-10 m/s"; return false; }
        next.flowMap = map;
    }
    if (const auto* obstacle = root.find("obstacle")) {
        if (!obstacle->is_bool()) { error = "obstacle must be boolean"; return false; }
        next.obstacle = obstacle->as_bool();
    }
    if (const auto* style = root.find("smokeStyle")) {
        if (!style->is_string() || !ParseSmokeVolumeStyle(style->as_string(), next.smokeStyle)) {
            error = "smokeStyle must be mushroom, trail-burst or cluster-bloom";
            return false;
        }
    }
    if (const auto* seed = root.find("smokeSeed")) {
        if (!seed->is_number() || !std::isfinite(seed->as_number()) || seed->as_number() < 0.0 ||
            seed->as_number() > double(std::numeric_limits<std::uint32_t>::max()) ||
            std::floor(seed->as_number()) != seed->as_number()) {
            error = "smokeSeed must be an unsigned 32-bit integer";
            return false;
        }
        next.smokeSeed = static_cast<std::uint32_t>(seed->as_number());
    }
    if (const auto* backend = root.find("solverBackend")) {
        if (!backend->is_string() ||
            (backend->as_string() != "cpu" && backend->as_string() != "gpu")) {
            error = "solverBackend must be cpu or gpu";
            return false;
        }
        next.solverBackend = backend->as_string();
    }
    config = std::move(next);
    return true;
#endif
}

FluidSession::FluidSession() = default;
FluidSession::~FluidSession() { Reset(); }

bool FluidSession::Configure(const SessionConfig& config, bool initializePhysicsWorld,
                             std::string& error, graphics::rhi::RHIDeviceBase* device,
                             bool externalPhysicsClock) {
    Reset();
    if (config.preset == SessionPreset::points || config.preset == SessionPreset::grid) {
        error = "Cache presets are imports, not native simulations";
        return false;
    }
    if (!std::isfinite(config.fps) || config.fps < 1 || config.fps > 120 ||
        config.fps != std::floor(config.fps) || 120 % unsigned(config.fps) || !std::isfinite(config.metersPerUnit) ||
        !std::isfinite(config.densityRatio) || config.densityRatio <= 0 ||
        config.densityRatio >= 1 || !std::isfinite(config.flowMetersPerSecond) ||
        std::abs(config.flowMetersPerSecond) > 10 || (config.flowMap && !config.flowMap->valid()) ||
        config.upAxis != "Y" || config.metersPerUnit != 1.f ||
        !std::isfinite(config.smokeExtinctionM2PerKg) || config.smokeExtinctionM2PerKg < 0 ||
        !std::isfinite(config.smokeTimeScale) || config.smokeTimeScale < 0 || config.smokeTimeScale > 4 ||
        !std::isfinite(config.waterTimeScale) || config.waterTimeScale < 0 || config.waterTimeScale > 4 ||
        (config.solverBackend != "cpu" && config.solverBackend != "gpu")) {
        error = "Invalid native fluid configuration";
        return false;
    }
    if (!std::isfinite(config.liquidBasinHalfWidthMeters) || config.liquidBasinHalfWidthMeters < 0.55f ||
        config.liquidBasinHalfWidthMeters > 4.0f) { error = "Invalid liquid basin half-width"; return false; }
    if (config.liquidBlockSize < 2 || config.liquidBlockSize > 12) {
        error = "liquidBlockSize must be between 2 and 12";
        return false;
    }
    if (!valid_liquid_settings(config)) {
        error = "Invalid liquid seed layout, particle spacing, pool/drop dimensions, impact speed or surface reconstruction settings";
        return false;
    }
    config_ = config;
    gpuDevice_ = device;
    physicsExternallyStepped_ = externalPhysicsClock;
    if (config.preset == SessionPreset::smoke) {
        GasConfig gasConfig;
        gasConfig.container = {{{-1, 0, -1}}, {{1, 2, 1}}};
        gasConfig.fixed_time_step_seconds = kSolverDt;
        gasConfig.gravity_mps2 = {0, 0, 0};
        if (!gas_.initialize(gasConfig) ||
            (config.obstacle && !gas_.set_obstacles({{{{-.25f,.8f,-.25f},{.25f,1.f,.25f}}}}))) {
            error = "Failed to configure smoke solver";
            Reset();
            return false;
        }
        for (int z=-1; z<=1; ++z) for (int x=-2; x<=2; ++x) {
            if (!gas_.add_particle({{x*.13f,.25f,z*.13f},{x*.12f,.05f,z*.07f},
                                    .002f,.08f,303.15f})) {
                error = "Failed to seed smoke particles";
                Reset();
                return false;
            }
        }
        initialMassKg_ = gas_.total_mass_kg();
    } else if (config.preset == SessionPreset::explosion) {
        auto smokeConfig = DesktopSmokeVolumeConfig(config.smokeStyle);
        smokeConfig.seed = config.smokeSeed;
        if (!smokeVolume_.Initialize(smokeConfig,error)) {
            Reset();
            return false;
        }
    } else if (config.preset == SessionPreset::pour) {
        LiquidConfig liquidConfig;
        const float halfWidth = config.liquidBasinHalfWidthMeters;
        liquidConfig.bounds = {{-halfWidth,0.0f,-halfWidth},{halfWidth,2.0f,halfWidth}};
        const float spacing = config.liquidParticleSpacingMeters;
        liquidConfig.smoothingRadiusMeters = 2.0f * spacing;
        liquidConfig.particleRadiusMeters = kParticleRadiusInSpacings * spacing;
        liquidConfig.maximumStepSeconds = kSolverDt;
        if (!liquid_.Configure(liquidConfig)) { error = "Failed to configure liquid solver"; return false; }
        const float particleMass = liquidConfig.restDensityKgPerM3 * spacing * spacing * spacing;
        std::vector<Particle> seed;
        if (config.liquidSeedLayout == "block") {
            const int side = config.liquidBlockSize;
            const float span = float(side - 1) * spacing;
            const float left = std::max(-halfWidth + liquidConfig.particleRadiusMeters, -.27f - span * 0.5f);
            const float back = -span * 0.5f;
            seed.reserve(side * side * side);
            for (int y = 0; y < side; ++y)
                for (int x = 0; x < side; ++x)
                    for (int z = 0; z < side; ++z)
                        seed.push_back({{left+x*spacing,.65f+y*spacing,back+z*spacing},
                                        {config.liquidInitialVelocityMetersPerSecond,0,0},particleMass});
        } else {
            AppendDropImpactParticles(seed,config.liquidPoolRadiusMeters,config.liquidPoolDepthMeters,
                                      config.liquidDropRadiusMeters,spacing,liquidConfig.particleRadiusMeters,
                                      particleMass,config.liquidInitialVelocityMetersPerSecond,
                                      config.liquidImpactSpeedMetersPerSecond);
        }
        if (!liquid_.AddParticles(seed)) { error = "Failed to seed liquid particles"; return false; }
        initialMassKg_ = liquid_.total_mass_kg();
    } else if (config.preset == SessionPreset::dam_break) {
        if (!InitializeDamBreak(liquid_, 0.06f)) {
            error = "Could not initialize the dam-break reservoir";
            return false;
        }
        config_.obstacle = false;
        config_.liquidSurfaceMesh = kFountainSurfaceMesh;
        initialMassKg_ = liquid_.total_mass_kg();
    } else if (config.preset == SessionPreset::fountain) {
        if (!fountain_.Configure({}, error)) return false;
        config_.liquidSurfaceMesh = kFountainSurfaceMesh;
    } else if (config.preset == SessionPreset::coupled) {
        CoupledWaterSphereConfig settings;
        settings.sphereDensityRatio = config.densityRatio;
        if (!coupled_.Configure(settings, error)) return false;
        config_.liquidSurfaceMesh = kFountainSurfaceMesh;
        for (const auto& particle : coupled_.waterParticles()) initialMassKg_ += particle.massKg;
    } else if (config.preset == SessionPreset::floating_sphere) {
        if (initializePhysicsWorld) {
            simulation::settings settings;
            settings.fixed_dt = kSolverDt;
            if (simulation::is_initialized() || !simulation::initialize(settings)) {
                error = "Could not initialize standalone physics world";
                return false;
            }
            ownsPhysicsWorld_ = true;
        } else if (!simulation::is_initialized()) {
            error = "Player float case requires its already initialized physics world";
            return false;
        }
        simulation::body_desc body;
        body.s = simulation::body_desc::shape::sphere;
        body.position = {0, .7f, 0};
        body.half_extents = {kSphereRadius,kSphereRadius,kSphereRadius};
        body.mass = config.densityRatio * 1000 * (4.0f/3.0f) * std::numbers::pi_v<float> *
                    kSphereRadius*kSphereRadius*kSphereRadius;
        sphereBody_ = simulation::body_create(body);
        if (!sphereBody_ || !simulation::body_set_water_surface(sphereBody_, kWaterline, 1000.0f, 4.0f)) {
            error = "Failed to create/register floating sphere";
            Reset();
            return false;
        }
    }
    if (config.solverBackend == "gpu") {
        if (!device) {
            solverFallbackReason_ = "GPU requested but no RHI device is attached; using CPU";
        } else if (config.preset == SessionPreset::floating_sphere) {
            solverFallbackReason_ = "Static-water buoyancy uses the CPU physics world; select coupled for GPU water/body interaction";
        } else {
            gpuBackendActive_ = true;
            solverDeviceName_ = device->GetDeviceInfo().deviceName;
        }
    }
    if (gpuBackendActive_)
        gpuComputeSession_ = std::make_unique<graphics::fluid::FluidComputeSession>();
    if (gpuBackendActive_ && (config.preset == SessionPreset::coupled || config.preset == SessionPreset::ocean))
        gpuExtrasSession_ = std::make_unique<graphics::fluid::FluidExtrasComputeSession>();
    if (config.preset == SessionPreset::ocean && !UpdateOcean(0.0, error)) return false;
    configured_ = true;
    return true;
}

bool FluidSession::SetTimeScales(float smoke, float water, std::string& error) {
    if (!std::isfinite(smoke) || smoke < 0.0f || smoke > 4.0f ||
        !std::isfinite(water) || water < 0.0f || water > 4.0f) {
        error = "Fluid time scales must be finite values in [0, 4]";
        return false;
    }
    config_.smokeTimeScale = smoke;
    config_.waterTimeScale = water;
    return true;
}

bool FluidSession::SetPourSolverDevice(graphics::rhi::RHIDeviceBase* device, std::string& error) {
    if (!configured_ || config_.preset != SessionPreset::pour) {
        error = "Solver switching requires a configured pour session";
        return false;
    }
    const bool useGpu = device != nullptr;
    if (device == gpuDevice_ && gpuBackendActive_ == useGpu) return true;
    gpuComputeSession_ = useGpu ? std::make_unique<graphics::fluid::FluidComputeSession>() : nullptr;
    gpuDevice_ = device;
    gpuBackendActive_ = useGpu;
    gpuStepSucceeded_ = false;
    config_.solverBackend = useGpu ? "gpu" : "cpu";
    solverFallbackReason_.clear();
    solverDeviceName_ = useGpu ? device->GetDeviceInfo().deviceName : "";
    return true;
}

double FluidSession::simulationSeconds() const {
    switch (config_.preset) {
        case SessionPreset::smoke:
        case SessionPreset::explosion:
        case SessionPreset::dam_break:
        case SessionPreset::fountain:
        case SessionPreset::coupled:
        case SessionPreset::pour:
        case SessionPreset::ocean: return domainSimulationSeconds_;
        default: return elapsedSeconds_;
    }
}

bool FluidSession::Advance(double elapsedSeconds, std::string& error) {
    if (!configured_ || !std::isfinite(elapsedSeconds) || elapsedSeconds < 0.0 || elapsedSeconds > 0.25) {
        error = "Invalid or unstable FluidSession elapsed time";
        return false;
    }
    if (config_.preset == SessionPreset::floating_sphere &&
        (!ownsPhysicsWorld_ || physicsExternallyStepped_)) {
        // The borrowed Player world owns its physical clock; never step it here.
        elapsedSeconds_ += elapsedSeconds;
        return true;
    }
    const double total = accumulator_ + elapsedSeconds;
    const unsigned steps = unsigned(std::floor((total + 1e-12) / kDt));
    if (steps > 30) { error = "FluidSession catch-up exceeds 30 fixed steps"; return false; }
    unsigned completedTicks = 0;
    const bool advanced = AdvanceHostTicks(steps, error, completedTicks);
    if (advanced) accumulator_ = std::max(0.0, total - double(completedTicks) * kDt);
    else if (completedTicks) accumulator_ = 0.0;
    return advanced;
}

bool FluidSession::AdvanceFixedStep(std::string& error) {
    unsigned completedTicks = 0;
    return AdvanceHostTicks(1, error, completedTicks) && completedTicks == 1;
}

bool FluidSession::AdvanceHostTicks(unsigned hostTicks, std::string& error,
                                    unsigned& completedTicks) {
    completedTicks = 0;
    if (!configured_) { error = "FluidSession is not configured"; return false; }
    if (hostTicks == 0) return true;

    if (config_.preset == SessionPreset::explosion) {
        // One host tick is at most one SmokeVolume native step at 4x. This
        // avoids hidden partial progress inside a multi-step Advance call and
        // lets every successful field step commit with matching session time.
        const double scaledDt = kDt * config_.smokeTimeScale;
        for (; completedTicks < hostTicks; ++completedTicks) {
            bool advancedOnGpu = false;
            if (scaledDt > 0.0 && gpuBackendActive_) {
                advancedOnGpu = smokeVolume_.AdvanceGpu(*gpuDevice_, scaledDt, error);
                if (!advancedOnGpu) {
                    UseCpuFallback(error);
                    error.clear();
                } else if (smokeVolume_.lastAdvanceUsedGpu()) {
                    gpuStepSucceeded_ = true;
                }
            }
            if (scaledDt > 0.0 && !advancedOnGpu && !smokeVolume_.Advance(scaledDt, error)) {
                elapsedSeconds_ += double(completedTicks) * kDt;
                return false;
            }
            domainSimulationSeconds_ += scaledDt;
        }
        elapsedSeconds_ += double(completedTicks) * kDt;
        return true;
    }

    const double hostTime = double(hostTicks) * kDt;
    if (config_.preset == SessionPreset::ocean || config_.preset == SessionPreset::floating_sphere) {
        if (config_.preset == SessionPreset::ocean) {
            const double target = domainSimulationSeconds_ + hostTime * config_.waterTimeScale;
            if (target != domainSimulationSeconds_ && !UpdateOcean(target, error)) return false;
            domainSimulationSeconds_ = target;
        } else if (ownsPhysicsWorld_ && !physicsExternallyStepped_)
            for (unsigned i = 0; i < hostTicks; ++i) simulation::step_once();
        elapsedSeconds_ += hostTime;
        completedTicks = hostTicks;
        return true;
    }

    const bool activeGas = config_.preset == SessionPreset::smoke;
    const float scale = activeGas ? config_.smokeTimeScale : config_.waterTimeScale;
    const double total = domainAccumulatorSeconds_ + hostTime * scale;
    const unsigned dueSteps = unsigned(std::floor((total + 1e-12) / kDt));
    if (!dueSteps) {
        domainAccumulatorSeconds_ = total;
        elapsedSeconds_ += hostTime;
        completedTicks = hostTicks;
        return true;
    }
    if (config_.preset == SessionPreset::fountain || config_.preset == SessionPreset::coupled) {
        // A host tick can contain up to four water steps. Commit each batch with its clock.
        const bool fountain = config_.preset == SessionPreset::fountain;
        WaterFountain savedFountain;
        CoupledWaterSphere savedCoupled;
        if (dueSteps > 1) {
            if (fountain) savedFountain = fountain_;
            else savedCoupled = coupled_;
        }
        for (unsigned i = 0; i < dueSteps; ++i) {
            if (!AdvanceWaterEffectStep(error)) {
                if (dueSteps > 1) {
                    if (fountain) fountain_ = std::move(savedFountain);
                    else coupled_ = std::move(savedCoupled);
                }
                return false;
            }
        }
        domainAccumulatorSeconds_ = std::max(0.0, total - double(dueSteps) * kDt);
        domainSimulationSeconds_ += double(dueSteps) * kDt;
        elapsedSeconds_ += hostTime;
        completedTicks = hostTicks;
        return true;
    }
    // A failed particle batch keeps the last published solver state and clock.
    GasSolver previousGas;
    LiquidSolver previousLiquid;
    if (activeGas) previousGas = gas_;
    else previousLiquid = liquid_;
    const bool previousGpuActive = gpuBackendActive_;
    const bool previousGpuStepSucceeded = gpuStepSucceeded_;
    const auto previousFallbackReason = solverFallbackReason_;
    const auto previousDeviceName = solverDeviceName_;
    const auto previousObstacles = liquidObstacles_;
    for (unsigned i = 0; i < dueSteps; ++i) {
        const bool ok = activeGas ? AdvanceGasStep(error)
                                  : AdvanceLiquidStep(domainSimulationSeconds_ + double(i + 1) * kDt, error);
        if (ok) continue;
        if (activeGas) gas_ = std::move(previousGas);
        else {
            liquid_ = std::move(previousLiquid);
            liquidObstacles_ = previousObstacles;
        }
        gpuBackendActive_ = previousGpuActive;
        gpuStepSucceeded_ = previousGpuStepSucceeded;
        solverFallbackReason_ = previousFallbackReason;
        solverDeviceName_ = previousDeviceName;
        return false;
    }
    domainAccumulatorSeconds_ = std::max(0.0, total - double(dueSteps) * kDt);
    domainSimulationSeconds_ += double(dueSteps) * kDt;
    elapsedSeconds_ += hostTime;
    completedTicks = hostTicks;
    return true;
}

const std::vector<Particle>& FluidSession::liquidParticles() const {
    if (config_.preset == SessionPreset::fountain) return fountain_.particles();
    if (config_.preset == SessionPreset::coupled) return coupled_.waterParticles();
    return liquid_.particles();
}

void FluidSession::UseCpuFallback(const std::string& reason) {
    solverFallbackReason_ = reason;
    gpuBackendActive_ = false;
    gpuStepSucceeded_ = false;
}

bool FluidSession::AdvanceWaterEffectStep(std::string& error) {
    const bool fountain = config_.preset == SessionPreset::fountain;
    if (gpuBackendActive_) {
        const bool ok = fountain
            ? fountain_.AdvanceFixedStepGpu(*gpuDevice_, *gpuComputeSession_, error)
            : coupled_.AdvanceFixedStepGpu(*gpuDevice_, *gpuComputeSession_, *gpuExtrasSession_, error);
        if (ok) {
            gpuStepSucceeded_ = true;
            return true;
        }
        UseCpuFallback(error);
        error.clear();
    }
    return fountain ? fountain_.AdvanceFixedStep(error) : coupled_.AdvanceFixedStep(error);
}

bool FluidSession::UpdateOcean(double seconds, std::string& error) {
    // Include the smaller CLI sampling window after the full visible water surface.
    static const auto coordinates = [] {
        std::vector<std::array<float,2>> result;
        for (unsigned z=0; z<=OceanPatchCells; ++z) for (unsigned x=0; x<=OceanPatchCells; ++x)
            result.push_back({OceanPatchHalfWidth * (2.0f*x/OceanPatchCells - 1.0f),
                              OceanPatchHalfWidth * (2.0f*z/OceanPatchCells - 1.0f)});
        for (int z=-8; z<=8; ++z) for (int x=-8; x<=8; ++x) result.push_back({x*.22f,z*.22f});
        return result;
    }();
    const auto* flow = config_.flowMap ? &*config_.flowMap : nullptr;
    if (gpuBackendActive_) {
        const auto report = gpuExtrasSession_->DispatchOceanSamples(*gpuDevice_, coordinates, kOceanPresetWaves,
            3.0f, config_.flowMetersPerSecond, 0.0f, seconds, flow, oceanSamples_);
        if (report.success) {
            gpuStepSucceeded_ = true;
            return true;
        }
        UseCpuFallback(report.detail);
    }
    std::vector<OceanSample> next(coordinates.size());
    for (size_t i=0; i<coordinates.size(); ++i) {
        if (!SampleOcean(kOceanPresetWaves, 3, config_.flowMetersPerSecond, 0,
                coordinates[i][0], coordinates[i][1], seconds, next[i], flow)) {
            error = "Ocean surface sample failed";
            return false;
        }
    }
    oceanSamples_ = std::move(next);
    return true;
}

bool FluidSession::AdvanceGasStep(std::string& error) {
    if (gpuBackendActive_) {
        std::vector<GasParticle> output;
        const auto report = gpuComputeSession_->DispatchGasStep(
            *gpuDevice_, gas_.config(), gas_.obstacles(), gas_.particles(), output);
        if (report.status == graphics::fluid::FluidComputeStatus::success) {
            solverDeviceName_ = report.device_name;
            GasSolver candidate;
            const auto gasConfig = gas_.config();
            const auto obstacles = gas_.obstacles();
            bool valid = candidate.initialize(gasConfig) && candidate.set_obstacles(obstacles);
            for (const auto& particle : output) valid = valid && candidate.add_particle(particle);
            if (valid) {
                gas_ = std::move(candidate);
                gpuStepSucceeded_ = true;
                return true;
            }
            solverFallbackReason_ = report.device_name + ": " + report.detail;
            gpuBackendActive_ = false;
            gpuStepSucceeded_ = false;
            if (!gas_.step(kSolverDt)) { error = "GPU gas output invalid and CPU fallback rejected fixed step"; return false; }
            return true;
        }
        solverDeviceName_ = report.device_name;
        solverFallbackReason_ = report.device_name + ": " + report.detail;
        gpuBackendActive_ = false;
        gpuStepSucceeded_ = false;
        if (!gas_.step(kSolverDt)) { error = "GPU gas failed and CPU fallback rejected fixed step"; return false; }
        return true;
    }
    if (!gas_.step(kSolverDt)) { error = "GasSolver rejected fixed step"; return false; }
    return true;
}

bool FluidSession::AdvanceLiquidStep(double simSeconds, std::string& error) {
    liquidObstacles_.clear();
    if (config_.obstacle)
        liquidObstacles_.push_back({{.12f*std::sin(float(simSeconds)),.22f,0},.15f});
    if (!liquid_.SetObstacles(liquidObstacles_)) {
        error = "LiquidSolver rejected obstacle update";
        return false;
    }
    if (gpuBackendActive_) {
        std::vector<Particle> output;
        const auto report = gpuComputeSession_->DispatchLiquidStep(
            *gpuDevice_, liquid_.config(), liquidObstacles_, liquid_.particles(), output);
        if (report.status == graphics::fluid::FluidComputeStatus::success) {
            solverDeviceName_ = report.device_name;
            LiquidSolver candidate;
            const auto liquidConfig = liquid_.config();
            const bool valid = candidate.Configure(liquidConfig) &&
                candidate.SetObstacles(liquidObstacles_) && candidate.AddParticles(output);
            if (valid) {
                liquid_ = std::move(candidate);
                gpuStepSucceeded_ = true;
                return true;
            }
            solverFallbackReason_ = report.device_name + ": " + report.detail;
            gpuBackendActive_ = false;
            gpuStepSucceeded_ = false;
            if (!liquid_.Step(kSolverDt)) { error = "GPU PBF output invalid and CPU fallback rejected fixed step"; return false; }
            return true;
        }
        solverDeviceName_ = report.device_name;
        solverFallbackReason_ = report.device_name + ": " + report.detail;
        gpuBackendActive_ = false;
        gpuStepSucceeded_ = false;
        if (!liquid_.Step(kSolverDt)) { error = "GPU PBF failed and CPU fallback rejected fixed step"; return false; }
        return true;
    }
    if (!liquid_.Step(kSolverDt)) { error = "LiquidSolver rejected fixed step"; return false; }
    return true;
}

bool FluidSession::Sample(SessionSnapshot& snapshot, std::string& error) const {
    if (!configured_) { error = "FluidSession is not configured"; return false; }
    SessionSnapshot next;
    next.seconds = simulationSeconds();
    next.solverBackend = gpuBackendActive_ && gpuStepSucceeded_ ? "gpu" : "cpu";
    next.solverFallbackReason = solverFallbackReason_;
    next.solverDeviceName = solverDeviceName_;
    next.liquidSurfaceMesh = config_.liquidSurfaceMesh;
    if (config_.preset == SessionPreset::smoke) {
        for (const auto& p : gas_.particles()) {
            next.positions.push_back(p.position);
            next.velocities.push_back(p.velocity);
            next.densityKgPerM3.push_back(gas_.sample_density_kg_m3(p.position));
        }
        next.totalMassKg = gas_.total_mass_kg();
    } else if (config_.preset == SessionPreset::explosion) {
        const auto* volume = smokeVolume();
        if (!volume) { error = "Explosion smoke volume is unavailable"; return false; }
        const std::uint64_t generation = smokeVolumeGeneration();
        if (generation != smokeMassGeneration_) {
            const float cellVolume = volume->extentMeters[0] * volume->extentMeters[1] * volume->extentMeters[2] /
                float(volume->resolutionX * volume->resolutionY * volume->resolutionZ);
            smokeMassKg_ = 0.0f;
            for (float density : volume->densityKgPerM3) smokeMassKg_ += density*cellVolume;
            smokeMassGeneration_ = generation;
        }
        next.totalMassKg = smokeMassKg_;
        next.seconds = volume->timeSeconds;
    } else if (HasLiquidSurface(config_.preset)) {
        for (const auto& p : liquidParticles()) {
            next.totalMassKg += p.massKg;
            next.positions.push_back(p.position);
            next.velocities.push_back(p.velocity);
            next.densityKgPerM3.push_back(1000.0f);
        }
        if (config_.preset == SessionPreset::pour && !gpuStepSucceeded_ && domainSimulationSeconds_ > 0.0)
            next.maxDensityError = liquid_.last_max_density_error();
        if (config_.preset == SessionPreset::coupled) {
            next.coupledBody = coupled_.state();
            next.submergedFraction = next.coupledBody->submergedFraction;
        }
    } else if (config_.preset == SessionPreset::floating_sphere) {
        simulation::body_transform transform;
        if (!simulation::body_get_transform(sphereBody_, transform)) {
            error = "Floating body no longer exists";
            return false;
        }
        next.positions.push_back({transform.position.x,transform.position.y,transform.position.z});
        next.velocities.push_back({transform.linear_velocity.x,transform.linear_velocity.y,transform.linear_velocity.z});
        next.orientations.push_back({transform.orientation_euler.x,transform.orientation_euler.y,
                                     transform.orientation_euler.z});
        next.densityKgPerM3.push_back(1000.0f);
        next.totalMassKg = config_.densityRatio * 1000.0f * (4.0f/3.0f) * std::numbers::pi_v<float> *
                           kSphereRadius*kSphereRadius*kSphereRadius;
        next.submergedFraction = ComputeSphereBuoyancy(
            {transform.position.x,transform.position.y,transform.position.z}, kSphereRadius,
            kWaterline, 1000.0f, next.totalMassKg, {0,-9.81f,0}, kSolverDt).submergedFraction;
    } else if (config_.preset == SessionPreset::ocean) {
        for (const auto& sample : std::span<const OceanSample>(oceanSamples_).subspan(oceanSurface().size())) {
            next.positions.push_back(sample.position);
            next.velocities.push_back(sample.velocity);
        }
    }
    if (initialMassKg_ > 0.0f)
        next.massErrorFraction = std::abs(next.totalMassKg - initialMassKg_) / initialMassKg_;
    if (next.positions.size() != next.velocities.size()) {
        error = "Fluid snapshot topology mismatch";
        return false;
    }
    for (const auto& p : next.positions) if (!finite3(p)) { error = "Non-finite position in fluid snapshot"; return false; }
    for (const auto& v : next.velocities) if (!finite3(v)) { error = "Non-finite velocity in fluid snapshot"; return false; }
    snapshot = std::move(next);
    return true;
}

void FluidSession::Reset() {
    configured_ = false;
    if (gpuComputeSession_) {
        gpuComputeSession_->Reset();
        gpuComputeSession_.reset();
    }
    gpuExtrasSession_.reset();
    oceanSamples_.clear();
    fountain_.Reset();
    coupled_.Reset();
    smokeVolume_.Reset();
    if (sphereBody_) {
        simulation::body_clear_water_surface(sphereBody_);
        simulation::body_remove(sphereBody_);
        sphereBody_ = 0;
    }
    if (ownsPhysicsWorld_) {
        simulation::shutdown();
        ownsPhysicsWorld_ = false;
    }
    physicsExternallyStepped_ = false;
    gas_.reset();
    liquid_.Reset();
    elapsedSeconds_ = accumulator_ = 0.0;
    domainAccumulatorSeconds_ = domainSimulationSeconds_ = 0.0;
    smokeMassGeneration_ = 0;
    smokeMassKg_ = 0.0f;
    initialMassKg_ = 0.0f;
    gpuDevice_ = nullptr;
    gpuBackendActive_ = false;
    gpuStepSucceeded_ = false;
    solverFallbackReason_.clear();
    solverDeviceName_.clear();
    liquidObstacles_.clear();
}

} // namespace prism::fluid
