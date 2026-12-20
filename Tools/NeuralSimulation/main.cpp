#include "Observers/Forecast.h"

#include "Engine/Fluid/FluidSession.h"
#include "Engine/Simulation/RuntimeClock.h"
#include "Engine/Simulation/SimulationAPI.h"
#include "Engine/Simulation/SoftBodyCook.h"
#include "Engine/Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace {

namespace fluid = prism::fluid;
namespace sim = prism::simulation;
using namespace prism::neural;
using Clock = sim::RuntimeClock;

constexpr unsigned kSteps = 42;
enum class Mode { Off, On, Fault };

constexpr float kTurnRadians = 2.f * std::numbers::pi_v<float>;

void Require(bool condition, std::string_view reason) {
    if (!condition) throw std::runtime_error(std::string(reason));
}

struct Stamp {
    ObservationOrigin origin;
    u64 world, domain;
    double seconds;
    Observation Bind(std::span<const float> values) const { return {origin, world, domain, seconds, values}; }
};

struct Tracker {
    ForecastSession session;
    std::optional<Stamp> prior;
    std::optional<Forecast> pending;
    std::vector<float> priorValues;
    std::size_t accepted = 0, rejected = 0, faults = 0, samples = 0;
    double sumSquares = 0, worst = 0;

    void Read(const Stamp& current, std::span<const float> values, bool injectFault) {
        if (prior && prior->origin == current.origin && prior->domain == current.domain) return;
        if (pending) {
            ForecastError error;
            if (ForecastSession::Compare(*pending, current.Bind(values), error)) {
                ++accepted;
                samples += error.samples;
                sumSquares += error.rmse * error.rmse * static_cast<double>(error.samples);
                worst = std::max(worst, error.maxAbsolute);
            } else {
                ++rejected;
            }
            pending.reset();
        }
        if (prior && prior->origin == current.origin) {
            Forecast prediction;
            auto features = values;
            std::vector<float> corrupt;
            if (injectFault) {
                corrupt.assign(values.begin(), values.end());
                corrupt.front() = std::numeric_limits<float>::quiet_NaN();
                features = corrupt;
            }
            const auto status = session.Predict(prior->Bind(priorValues), current.Bind(features), prediction);
            if (status) pending = std::move(prediction);
            else if (status.error == Error::NonFinite) ++faults;
            else ++rejected;
        }
        prior = current;
        priorValues.assign(values.begin(), values.end());
    }

    void Report(std::string_view name, double maxRmse) const {
        Require(samples > 0, "observer produced no paired samples");
        const auto rmse = std::sqrt(sumSquares / static_cast<double>(samples));
        std::cout << name << " paired=" << accepted << " rejected=" << rejected << " sample_faults=" << faults
                  << " rmse=" << rmse << " max_absolute=" << worst << '\n';
        Require(rmse <= maxRmse, name);
    }
};

void AddHash(u64& hash, u32 word) { hash = (hash ^ word) * 1099511628211ull; }

void Hash(u64& hash, std::span<const float> values) {
    for (float value : values) {
        Require(std::isfinite(value), "non-finite native state");
        AddHash(hash, std::bit_cast<u32>(value));
    }
}

template<class T>
std::array<float, 3> Array3(const T& v) { return {v.x, v.y, v.z}; }

struct World {
    World() {
        Require(sim::initialize({}), "initialize native Jolt");
        sim::set_running(true);
    }
    ~World() { sim::shutdown(); }
};

struct Cloth {
    sim::soft_id id{};
    u64 generation = 0;
    u32 topology = 0;
    unsigned columns = 0;
    std::vector<u32> anchors;
    std::vector<float> anchorPositions;

    void Create(unsigned width, float offset, bool changeAnchors = false) {
        if (id.value) Require(sim::soft_remove(id) == sim::soft_result::ok, "remove old cloth");
        sim::soft_cloth_cook_desc descriptor{};
        descriptor.nx = width;
        descriptor.ny = 7;
        descriptor.width_m = 0.72f;
        descriptor.height_m = 0.54f;
        descriptor.area_density_kg_m2 = 0.3f;
        descriptor.origin_x = 1.5f + offset;
        descriptor.origin_y = 1.2f;
        descriptor.rest_plane = 0;
        anchors.clear();
        for (u32 x = 0; x < width; ++x)
            if (!changeAnchors || x == 0 || x == width - 1) anchors.push_back(6 * width + x);
        descriptor.fixed_vertices = anchors.data();
        descriptor.fixed_count = static_cast<u32>(anchors.size());
        sim::soft_cooked_cloth cooked{};
        Require(sim::soft_cook_cloth(descriptor, cooked) == sim::soft_cook_error::ok, "cook cloth");
        sim::soft_cloth_create_desc create{};
        create.cooked = &cooked;
        Require(sim::soft_create_cloth(create, id) == sim::soft_result::ok, "create cloth");
        // The pilot authors this regular grid, so its dimensions and anchor set
        // specify the topology. A runtime mesh caller must use its asset digest.
        topology = (width << 1) | unsigned(changeAnchors);
        columns = width;
        ++generation;
        anchorPositions.clear();
    }

    void Reset() {
        Require(sim::soft_reset(id, nullptr) == sim::soft_result::ok, "reset cloth");
        ++generation;
        anchorPositions.clear();
    }

    std::pair<u64, std::vector<float>> Sample() {
        sim::soft_state before{}, after{};
        Require(sim::soft_get_state(id, before) == sim::soft_result::ok, "get native soft state");
        std::vector<float> xyz(3 * before.vertex_count);
        u32 size = 0;
        Require(sim::soft_copy_positions(id, xyz.data(), before.vertex_count, &size) == sim::soft_result::ok &&
                size == before.vertex_count && sim::soft_get_state(id, after) == sim::soft_result::ok &&
                before.reset_epoch == after.reset_epoch && before.completed_step == after.completed_step &&
                before.vertex_count == after.vertex_count && before.triangle_count == after.triangle_count,
                "cloth snapshot changed during read");
        std::vector<float> fixed;
        for (auto anchor : anchors) {
            const auto start = xyz.begin() + 3 * anchor;
            fixed.insert(fixed.end(), start, start + 3);
        }
        if (anchorPositions.empty()) anchorPositions = fixed;
        Require(std::equal(fixed.begin(), fixed.end(), anchorPositions.begin(),
                           [](float a, float b) { return std::abs(a - b) <= 0.002f; }), "fixed anchors moved");
        for (u32 i = 0; i < size; ++i) {
            const auto checkEdge = [&](u32 adjacent, float rest) {
                const auto a = xyz.data() + 3 * i;
                const auto b = xyz.data() + 3 * adjacent;
                const float distance = std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
                Require(std::abs(distance / rest - 1.f) <= 0.30f, "cloth edge strain");
            };
            if ((i + 1) % columns != 0) checkEdge(i + 1, 0.72f / static_cast<float>(columns - 1));
            if (i + columns < size) checkEdge(i + columns, 0.54f / 6.f);
        }
        return {after.completed_step, std::move(xyz)};
    }
};

struct Replay {
    std::vector<u64> commits;
    std::size_t contacts = 0;
    std::size_t softContacts = 0;
    std::size_t fluidFallbacks = 0;
    double waterSeconds = 0;
    double smokeSeconds = 0;
};

Replay Run(unsigned hz, Mode mode) {
    World world;
    sim::body_desc ground;
    ground.m = sim::body_desc::mode::static_body;
    ground.layer = sim::layers::kStatic;
    ground.position.y = -0.2f;
    ground.half_extents = {5.f, 0.2f, 5.f};
    const auto floorId = sim::body_create(ground);
    Require(floorId != 0, "create floor");
    sim::body_desc body;
    body.position.y = 0.65f;
    body.half_extents = {0.2f, 0.2f, 0.2f};
    const auto rigid = sim::body_create(body);
    Require(rigid != 0, "create falling body");

    // Use an X-axis hinge at the centre of mass to exercise a genuine
    // rotation, including the wrap in the public XYZ pose, without contact.
    sim::body_desc rotor = body;
    rotor.position = {-2.f, 1.4f, 0.f};
    rotor.orientation_euler = {std::numbers::pi_v<float> - 0.25f, 0.f, 0.f};
    const auto rotorId = sim::body_create(rotor);
    sim::joint_desc hinge;
    hinge.body_a = floorId;
    hinge.body_b = rotorId;
    hinge.world_anchor = rotor.position;
    hinge.axis = {1.f, 0.f, 0.f};
    hinge.motor = true;
    hinge.motor_speed_deg_sec = 150.f;
    hinge.motor_torque = 10.f;
    Require(rotorId != 0 && sim::joint_create(hinge) != 0, "create rotating body and motor");

    Cloth cloth;
    cloth.Create(8, 0);
    sim::body_desc impact;
    impact.s = sim::body_desc::shape::sphere;
    impact.half_extents = {0.14f, 0.f, 0.f};
    impact.position = {1.85f, 1.64f, 0.38f};
    impact.mass = 0.20f;
    const auto sphere = sim::body_create(impact);
    Require(sphere != 0 && sim::body_set_linear_velocity(sphere, {0.f, 0.f, -2.1f}),
            "create cloth impact case");

    fluid::SessionConfig waterConfig;
    waterConfig.preset = fluid::SessionPreset::pour;
    fluid::FluidSession water;
    std::string message;
    Require(water.Configure(waterConfig, false, message), "configure native water");
    fluid::SmokeVolumeField smoke;
    fluid::SmokeVolumeField::Config smokeConfig;
    smokeConfig.resolutionX = 24;
    smokeConfig.resolutionY = 36;
    smokeConfig.resolutionZ = 24;
    smokeConfig.extentMeters = {6.f, 9.f, 6.f};
    smokeConfig.highFidelity = false;
    Require(smoke.Initialize(smokeConfig, message), "initialize native smoke field");

    Tracker positions, velocities, rotation, clothPoints, waterSurface, waterVelocity, smokeDensity;
    Replay result;
    Clock clock;
    double waterStartMass = 0;
    double timeBeforeFreezeWater = 0, timeBeforeFreezeSmoke = 0;
    double smokeMass = 0;
    float smokeFront = 0;
    double worstRigidAngle = 0;
    std::array<float, 3> previousEuler{};
    float priorRotor = rotor.orientation_euler.x;
    float unwrappedRotor = priorRotor, rotorTravel = 0;
    bool rotorWrapped = false;
    float worstDensityError = 0;
    bool hasDensity = false;
    float lastHeight = 0;
    for (unsigned frame = 0; result.commits.size() < kSteps; ++frame) {
        unsigned due = 1;
        if (hz) {
            const auto delta = std::chrono::nanoseconds{(1'000'000'000 + hz - 1) / hz};
            if (frame == 5) continue; // paused host frame
            due = clock.Advance(frame == 11 ? delta * 4 : delta);
        }
        for (unsigned slot = 0; slot < due && result.commits.size() < kSteps; ++slot) {
            const auto step = static_cast<u64>(result.commits.size() + 1);
            if (step == 9) cloth.Reset();
            if (step == 17) cloth.Create(8, 0.03f, true);
            if (step == 26) cloth.Create(9, 0.03f, true);
            if (step == 29) {
                waterConfig.solverBackend = "gpu";
                Require(water.Configure(waterConfig, false, message), "GPU request with no device must fall back");
            }

            const float rate = step >= 11 && step <= 15 ? 0.f : (step >= 16 && step <= 24 ? 2.f : 1.f);
            Require(water.SetTimeScales(1.f, rate, message), "set water clock");
            sim::step_once();
            Require(water.Advance(Clock::StepSeconds, message) &&
                    smoke.Advance(Clock::StepSeconds * rate, message), "advance native domains");

            sim::body_transform rigidBody{};
            Require(sim::body_get_transform(rigid, rigidBody), "sample rigid state");
            auto [clothStep, points] = cloth.Sample();
            auto center = Array3(rigidBody.position);
            auto velocity = Array3(rigidBody.linear_velocity);
            auto angles = Array3(rigidBody.orientation_euler);
            sim::body_transform rotorPose{};
            Require(sim::body_get_transform(rotorId, rotorPose), "sample rotating body");
            const auto rotorAngles = Array3(rotorPose.orientation_euler);
            Require(std::abs(rotorAngles[1]) < 0.01f && std::abs(rotorAngles[2]) < 0.01f,
                    "rotation left the hinge axis");
            const float rawRotation = rotorAngles[0] - priorRotor;
            rotorWrapped |= std::abs(rawRotation) > std::numbers::pi_v<float>;
            // On a fixed axis this wrapped difference is the shortest
            // quaternion angle with a sign that preserves the time series.
            const float delta = std::remainder(rawRotation, kTurnRadians);
            unwrappedRotor += delta;
            rotorTravel += std::abs(delta);
            priorRotor = rotorAngles[0];
            sim::body_transform spherePose{};
            Require(sim::body_get_transform(sphere, spherePose), "sample the cloth impact body");
            // The symmetric drop has no imposed spin. During free fall the
            // previous attitude is its independent one-step reference.
            if (step > 1 && center[1] > 0.25f) {
                float angleSquared = 0;
                for (unsigned axis = 0; axis < 3; ++axis) {
                    const float difference = std::remainder(angles[axis] - previousEuler[axis], kTurnRadians);
                    angleSquared += difference * difference;
                }
                worstRigidAngle = std::max(worstRigidAngle, std::sqrt(double(angleSquared)));
            }
            previousEuler = angles;

            fluid::SessionSnapshot liquid;
            Require(water.Sample(liquid, message) && !liquid.positions.empty(), "sample native water");
            const auto& volume = smoke.snapshot();
            if (step == 10) {
                timeBeforeFreezeWater = liquid.seconds;
                timeBeforeFreezeSmoke = volume.timeSeconds;
            }
            if (step == 15) Require(timeBeforeFreezeWater == liquid.seconds &&
                                   timeBeforeFreezeSmoke == volume.timeSeconds, "both fluid domains must freeze");
            if (step == 24) Require(liquid.seconds > timeBeforeFreezeWater + 0.25 &&
                                   volume.timeSeconds > timeBeforeFreezeSmoke + 0.25, "both fluid domains must accelerate");
            if (step >= 29) {
                Require(liquid.solverBackend == "cpu" && !liquid.solverFallbackReason.empty(), "report actual fallback device");
                ++result.fluidFallbacks;
            }
            if (step == 1) waterStartMass = liquid.totalMassKg;
            Require(liquid.massErrorFraction < 0.01f && std::abs(liquid.totalMassKg - waterStartMass) < 0.01,
                    "native water mass conservation");
            if (liquid.maxDensityError) {
                hasDensity = true;
                worstDensityError = std::max(worstDensityError, *liquid.maxDensityError);
            }

            // One fixed sampling region encloses this compact fixture.
            // Compare its mean velocity and top surface without particle IDs.
            std::array<float, 3> meanVelocity{};
            float height = 0;
            for (std::size_t i = 0; i < liquid.positions.size(); ++i) {
                const auto& p = liquid.positions[i];
                Require(std::abs(p[0]) <= 1 && p[1] >= 0 && p[1] <= 2 && std::abs(p[2]) <= 1,
                        "water particle left fixed sample region");
                height = std::max(height, p[1]);
                for (unsigned axis = 0; axis < 3; ++axis) meanVelocity[axis] += liquid.velocities[i][axis];
            }
            for (float& value : meanVelocity) value /= static_cast<float>(liquid.positions.size());
            lastHeight = height;

            const auto& density = volume.densityKgPerM3;
            const auto cellVolume = volume.extentMeters[0] * volume.extentMeters[1] * volume.extentMeters[2] /
                                    static_cast<float>(density.size());
            smokeMass = 0;
            smokeFront = volume.originMeters[1];
            for (std::size_t i = 0; i < density.size(); ++i) {
                Require(density[i] >= 0.f, "native smoke density must be nonnegative");
                smokeMass += density[i] * cellVolume;
                if (density[i] > 0.002f) {
                    const auto row = (i / volume.resolutionX) % volume.resolutionY;
                    const float y = volume.originMeters[1] + (static_cast<float>(row) + 0.5f) *
                                    volume.extentMeters[1] / static_cast<float>(volume.resolutionY);
                    smokeFront = std::max(smokeFront, y);
                }
            }

            if (mode != Mode::Off) {
                const bool fault = mode == Mode::Fault && step % 7 == 0;
                const Stamp rigidStamp{{ObservationDomain::Rigid, 1, 1, 1, "jolt-cpu"},
                                       step, step, step * Clock::StepSeconds};
                positions.Read(rigidStamp, center, fault);
                velocities.Read(rigidStamp, velocity, fault);
                const Stamp rotorStamp{{ObservationDomain::Rigid, rotorId, 1, 1, "jolt-cpu"},
                                       step, step, step * Clock::StepSeconds};
                rotation.Read(rotorStamp, {&unwrappedRotor, 1}, fault);
                const Stamp clothStamp{{ObservationDomain::Cloth, 2, cloth.generation, cloth.topology, "jolt-cpu"},
                                       step, clothStep, clothStep * Clock::StepSeconds};
                clothPoints.Read(clothStamp, points, fault);
                const Stamp waterStamp{{ObservationDomain::Water, 3, step >= 29 ? 2u : 1u, 1, liquid.solverBackend},
                                       step, static_cast<u64>(std::llround(liquid.seconds * 120)), liquid.seconds};
                waterSurface.Read(waterStamp, {&height, 1}, fault);
                waterVelocity.Read(waterStamp, meanVelocity, fault);
                const Stamp smokeStamp{{ObservationDomain::Smoke, 4, 1, density.size(), "cpu"},
                                        step, static_cast<u64>(std::llround(volume.timeSeconds * 30)), volume.timeSeconds};
                smokeDensity.Read(smokeStamp, density, fault);
            }

            u64 digest = 14695981039346656037ull;
            Hash(digest, center); Hash(digest, angles); Hash(digest, velocity);
            Hash(digest, rotorAngles); Hash(digest, Array3(rotorPose.position));
            Hash(digest, Array3(spherePose.position)); Hash(digest, Array3(spherePose.linear_velocity));
            AddHash(digest, rigidBody.sleeping);
            Hash(digest, points);
            for (const auto& position : liquid.positions) Hash(digest, position);
            for (const auto& speed : liquid.velocities) Hash(digest, speed);
            Hash(digest, density);
            std::array<sim::contact_event, 64> contacts;
            const auto rigidCount = sim::drain_contacts(contacts.data(), contacts.size());
            for (u32 i = 0; i < rigidCount; ++i) {
                Hash(digest, contacts[i].point);
                AddHash(digest, contacts[i].added);
            }
            std::array<sim::soft_contact_event, 128> softContacts;
            const auto softCount = sim::soft_drain_contacts(softContacts.data(), softContacts.size());
            for (u32 i = 0; i < softCount; ++i) {
                Hash(digest, softContacts[i].point);
                Hash(digest, softContacts[i].normal);
                AddHash(digest, softContacts[i].added);
            }
            AddHash(digest, rigidCount);
            AddHash(digest, softCount);
            result.contacts += rigidCount;
            result.softContacts += softCount;
            result.commits.push_back(digest);
            result.waterSeconds = liquid.seconds;
            result.smokeSeconds = volume.timeSeconds;
        }
    }
    Require(hasDensity && std::isfinite(worstDensityError), "native water density error metric missing");
    Require(smokeMass > 0 && smokeFront > smokeConfig.originMeters[1], "smoke content and front must exist");
    Require(worstRigidAngle < 0.05, "rigid angular replay error");
    Require(rotorWrapped && rotorTravel > 1.f, "motor must exercise a changing and wrapped pose");
    if (mode != Mode::Off) {
        positions.Report("rigid_position_m", 0.06);
        velocities.Report("rigid_velocity_m_per_s", 1.6);
        rotation.Report("rigid_hinge_angle_rad", 0.05);
        clothPoints.Report("cloth_position_m", 0.08);
        waterSurface.Report("water_top_surface_m", 0.15);
        waterVelocity.Report("water_mean_velocity_m_per_s", 1.5);
        smokeDensity.Report("smoke_density_kg_per_m3", 0.12);
        Require(clothPoints.rejected >= 3 && waterSurface.rejected >= 1, "invalidate old domain generations");
        if (mode == Mode::Fault) Require(positions.faults && rotation.faults && clothPoints.faults && waterSurface.faults &&
                                        smokeDensity.faults, "all four observers must see injected failure");
    }
    std::cout << "host_hz=" << hz << " rigid_contacts=" << result.contacts
              << " soft_contacts=" << result.softContacts << " rigid_free_fall_angle_rad=" << worstRigidAngle
              << " rotor_travel_rad=" << rotorTravel << " rotor_wrapped=" << rotorWrapped
              << " water_density_error=" << worstDensityError << " water_surface_m=" << lastHeight
              << " water_seconds=" << result.waterSeconds << " smoke_seconds=" << result.smokeSeconds
              << " smoke_amount_kg=" << smokeMass << " smoke_front_m=" << smokeFront
              << " cpu_fallback_steps=" << result.fluidFallbacks << '\n';
    return result;
}

void CompareFluidDevices(std::string_view backend) {
    namespace rhi = prism::graphics::rhi;
    rhi::DeviceDesc descriptor{};
#if defined(__APPLE__)
    descriptor.platform = rhi::RHIPlatform::Metal;
#elif defined(_WIN32)
    descriptor.platform = rhi::RHIPlatform::D3D12;
#else
    descriptor.platform = rhi::RHIPlatform::Vulkan;
#endif
    if (backend == "vulkan") descriptor.platform = rhi::RHIPlatform::Vulkan;
    else if (backend == "metal") descriptor.platform = rhi::RHIPlatform::Metal;
    else if (backend == "d3d12") descriptor.platform = rhi::RHIPlatform::D3D12;
    else Require(backend.empty(), "expected metal, d3d12 or vulkan");
    std::unique_ptr<rhi::RHIDeviceBase, decltype(&rhi::DestroyRHIDevice)>
        device(rhi::CreateRHIDevice(descriptor), &rhi::DestroyRHIDevice);
    Require(device != nullptr, "GPU device unavailable for water and smoke qualification");
    std::string reason;
    fluid::SessionConfig config;
    config.preset = fluid::SessionPreset::pour;
    fluid::FluidSession reference, candidate;
    Require(reference.Configure(config, false, reason), "configure CPU liquid reference");
    Require(candidate.Configure(config, false, reason), "configure switching liquid candidate");

    Tracker liquidSurface;
    std::size_t waterPairs = 0;
    double worstSurfaceDistance = 0;
    u64 waterEpoch = 1, waterGpuSteps = 0;
    for (u64 step = 1; step <= 16; ++step) {
        const bool gpuExpected = step >= 6 && step <= 12;
        if (step == 6 || step == 13) {
            const bool switched = candidate.SetPourSolverDevice(gpuExpected ? device.get() : nullptr, reason);
            Require(switched, reason);
            ++waterEpoch;
        }
        const float speed = step == 4 || step == 5 ? 0.f : (step == 7 || step == 8 ? 2.f : 1.f);
        const bool advanced = reference.SetTimeScales(1.f, speed, reason) &&
                              candidate.SetTimeScales(1.f, speed, reason) &&
                              reference.Advance(Clock::StepSeconds, reason) &&
                              candidate.Advance(Clock::StepSeconds, reason);
        Require(advanced, reason.empty() ? "native water device advance" : reason);
        fluid::SessionSnapshot cpu, gpu;
        Require(reference.Sample(cpu, reason) && candidate.Sample(gpu, reason), "liquid device samples");
        Require(gpu.solverBackend == (gpuExpected ? "gpu" : "cpu") && gpu.solverFallbackReason.empty(),
                gpu.solverFallbackReason.empty() ? "water produced no GPU result" : gpu.solverFallbackReason);
        waterGpuSteps += gpuExpected;
        Require(std::abs(cpu.seconds - gpu.seconds) < 1e-8 && std::abs(cpu.totalMassKg - gpu.totalMassKg) < 0.01f &&
                cpu.positions.size() == gpu.positions.size() && !cpu.positions.empty(),
                "water device time, particle count or mass differ");
        float cpuHeight = 0.f, gpuHeight = 0.f;
        for (const auto& p : cpu.positions) cpuHeight = std::max(cpuHeight, p[1]);
        for (const auto& p : gpu.positions) {
            Require(std::isfinite(p[1]), "GPU water surface is non-finite");
            gpuHeight = std::max(gpuHeight, p[1]);
        }
        worstSurfaceDistance = std::max(worstSurfaceDistance, std::abs(double(cpuHeight) - gpuHeight));
        liquidSurface.Read({{ObservationDomain::Water, 1, waterEpoch, 1, gpu.solverBackend}, step,
                            static_cast<u64>(std::llround(gpu.seconds * 120)), gpu.seconds}, {&gpuHeight, 1}, false);
        ++waterPairs;
    }
    Require(worstSurfaceDistance < 0.1 && liquidSurface.rejected >= 2, "CPU/GPU liquid surface or generation mismatch");
    liquidSurface.Report("gpu_water_top_m", 0.15);

    fluid::SmokeVolumeField::Config smokeConfig;
    smokeConfig.extentMeters = {6.f, 9.f, 6.f};
    smokeConfig.resolutionX = smokeConfig.resolutionZ = 24;
    smokeConfig.resolutionY = 36;
    fluid::SmokeVolumeField cpuSmoke, dynamicSmoke;
    Require(cpuSmoke.Initialize(smokeConfig, reason) && dynamicSmoke.Initialize(smokeConfig, reason),
            "initialize matching CPU and GPU smoke grids");
    Tracker density;
    double maxFieldRmse = 0;
    u64 gpuSteps = 0, observedEpoch = 0;
    for (u64 step = 1; step <= 16; ++step) {
        const double speed = step == 4 || step == 5 ? 0. : (step == 8 || step == 9 ? 2. : 1.);
        const auto elapsed = speed / 30.0;
        const bool cpuAdvanced = cpuSmoke.Advance(elapsed, reason);
        Require(cpuAdvanced, reason);
        const bool gpu = step >= 6 && step <= 12;
        if (step == 1 || step == 6 || step == 13) ++observedEpoch;
        if (gpu) {
            const bool gpuAdvanced = dynamicSmoke.AdvanceGpu(*device, elapsed, reason);
            Require(gpuAdvanced && dynamicSmoke.lastAdvanceUsedGpu(), reason.empty() ? "smoke produced no GPU step" : reason);
            ++gpuSteps;
        } else {
            Require(dynamicSmoke.Advance(elapsed, reason), "CPU smoke advance after device switch");
        }
        const auto& actual = dynamicSmoke.snapshot();
        const auto& expected = cpuSmoke.snapshot();
        Require(std::abs(actual.timeSeconds - expected.timeSeconds) < 1e-8 &&
                actual.densityKgPerM3.size() == expected.densityKgPerM3.size(), "smoke grid clocks differ");
        double squares = 0;
        for (std::size_t i = 0; i < expected.densityKgPerM3.size(); ++i) {
            const float value = actual.densityKgPerM3[i];
            Require(std::isfinite(value) && value >= 0, "GPU smoke density is invalid");
            const double diff = double(value) - expected.densityKgPerM3[i];
            squares += diff * diff;
        }
        maxFieldRmse = std::max(maxFieldRmse, std::sqrt(squares / static_cast<double>(actual.densityKgPerM3.size())));
        density.Read({{ObservationDomain::Smoke, 2, observedEpoch, actual.densityKgPerM3.size(), gpu ? "gpu" : "cpu"},
                      step, static_cast<u64>(std::llround(actual.timeSeconds * 30)), actual.timeSeconds},
                     actual.densityKgPerM3, false);
    }
    Require(maxFieldRmse < 0.12 && density.rejected >= 2, "CPU/GPU smoke field or generation mismatch");
    density.Report("smoke_device_change_kg_per_m3", 0.12);
    std::cout << "device=" << device->GetDeviceInfo().deviceName << " water_samples=" << waterPairs
              << " water_gpu_steps=" << waterGpuSteps << " water_max_surface_gap_m=" << worstSurfaceDistance
              << " smoke_gpu_steps=" << gpuSteps
              << " smoke_max_device_rmse_kg_per_m3=" << maxFieldRmse << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if ((argc == 2 || argc == 3) && std::string_view(argv[1]) == "--device") {
            CompareFluidDevices(argc == 3 ? argv[2] : "");
            return 0;
        }
        Require(argc == 1, "Usage: neural-simulation [--device [metal|d3d12|vulkan]]");
        const auto baseline = Run(0, Mode::Off);
        Require(baseline.contacts > 0 && baseline.softContacts > 0 && baseline.fluidFallbacks > 0,
                "exercise actual rigid and cloth contact and fluid fallback");
        for (const auto [hz, mode] : {std::pair{30u, Mode::On}, {60u, Mode::Fault}, {120u, Mode::On}}) {
            const auto run = Run(hz, mode);
            Require(run.commits == baseline.commits && run.contacts == baseline.contacts &&
                    run.softContacts == baseline.softContacts && run.waterSeconds == baseline.waterSeconds &&
                    run.smokeSeconds == baseline.smokeSeconds, "native replay diverged with read-only observation");
        }
        std::cout << "PASS 42 matched native commits per cadence with observation enabled, faulted and disabled\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
