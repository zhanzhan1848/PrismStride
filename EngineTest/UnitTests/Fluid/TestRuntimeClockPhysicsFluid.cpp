#include "Engine/Fluid/FluidSession.h"
#include "Engine/Simulation/RuntimeClock.h"
#include "Engine/Simulation/SimulationAPI.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
namespace fluid = prism::fluid;
namespace sim = prism::simulation;
using Clock = sim::RuntimeClock;
using namespace std::chrono;

constexpr int durationSeconds = 4;
constexpr int totalTicks = durationSeconds * 60;

void require(bool condition, const char* detail, int hz = 0, int tick = 0) {
    if (!condition) {
        std::fprintf(stderr, "%d Hz tick %d: %s\n", hz, tick, detail);
        std::exit(EXIT_FAILURE);
    }
}

struct State {
    sim::body_transform falling;
    fluid::SessionSnapshot floating, liquid;
};

class Scene {
public:
    explicit Scene(fluid::SessionConfig config = {}) {
        require(sim::initialize({}), "physics initialization");
        sim::set_running(true);
        sim::body_desc box;
        box.position = {3, 20, 0};
        boxId = sim::body_create(box);
        require(boxId != 0, "falling box creation");

        config.preset = fluid::SessionPreset::floating_sphere;
        require(floating.Configure(config, false, error, nullptr, true), "borrow physics world");
        config.preset = fluid::SessionPreset::pour;
        require(liquid.Configure(config, false, error), "CPU liquid initialization");
    }

    ~Scene() {
        floating.Reset();
        sim::shutdown();
    }

    State sample() const {
        State state;
        std::string sampleError;
        require(sim::body_get_transform(boxId, state.falling), "sample falling box");
        require(floating.Sample(state.floating, sampleError), "sample floating sphere");
        require(liquid.Sample(state.liquid, sampleError), "sample liquid");
        require(state.floating.positions.size() == 1, "expected one floating sphere");
        require(state.liquid.positions.size() == 27, "expected all 27 liquid particles");
        return state;
    }

    void advanceLogic() {
        sim::step(static_cast<float>(Clock::StepSeconds));
        require(floating.Advance(Clock::StepSeconds, error), "advance borrowed fluid clock");
        require(liquid.Advance(Clock::StepSeconds, error), "advance liquid clock");
    }

    void advanceReference() {
        // One default Jolt step applies buoyancy once. Advance the liquid solver
        // explicitly twice; this reference has no host or fluid accumulator.
        sim::step_once();
        require(liquid.AdvanceFixedStep(error), "first reference liquid substep");
        require(liquid.AdvanceFixedStep(error), "second reference liquid substep");
    }

private:
    fluid::FluidSession floating, liquid;
    std::uint64_t boxId = 0;
    std::string error;
};

std::vector<State> referenceTrajectory() {
    Scene scene;
    const State initial = scene.sample();
    std::vector<State> states;
    states.reserve(totalTicks);
    for (int tick = 0; tick < totalTicks; ++tick) {
        scene.advanceReference();
        states.push_back(scene.sample());
    }
    require(states.back().falling.position.y < initial.falling.position.y - 1, "box fell");
    require(states.back().floating.submergedFraction > 0, "sphere entered water");
    require(states.back().liquid.positions != initial.liquid.positions, "liquid moved");
    return states;
}

bool sameVector(const prism::math::v3& a, const prism::math::v3& b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

void verifyExplosionAlongsideGame(const std::vector<State>& gameReference) {
    fluid::SessionConfig config;
    require(config.smokeTimeScale == 1 && config.waterTimeScale == 1, "legacy speed defaults");
    config.preset = fluid::SessionPreset::explosion;
    fluid::FluidSession normal, slow;
    std::string error;
    require(normal.Configure(config, false, error), "reference explosion");
    config.smokeTimeScale = 0.5f;
    require(slow.Configure(config, false, error), "half-speed explosion");
    Scene scene(config);
    const auto firstGeneration = slow.smokeVolumeGeneration();
    int activeTicks = 0;
    for (int tick = 1; tick <= 12; ++tick) {
        // Pause one logic tick before the first 30 Hz volume update.
        if (tick == 4) require(slow.SetTimeScales(0, 1, error), "pause explosion");
        if (tick == 8) require(slow.SetTimeScales(0.5f, 1, error), "resume explosion");
        scene.advanceLogic();
        require(slow.Advance(Clock::StepSeconds, error), "advance half-speed explosion");
        if (tick < 4 || tick >= 8) {
            ++activeTicks;
            require(normal.AdvanceFixedStep(error), "advance reference by half a logic tick");
        }
        const State actual = scene.sample();
        const State& game = gameReference.at(tick - 1);
        require(sameVector(actual.falling.position, game.falling.position) &&
                sameVector(actual.falling.linear_velocity, game.falling.linear_velocity) &&
                actual.floating.positions == game.floating.positions &&
                actual.floating.velocities == game.floating.velocities,
                "game and buoyant bodies retain their normal trajectory", 60, tick);
        require(actual.liquid.positions == game.liquid.positions &&
                actual.liquid.velocities == game.liquid.velocities &&
                std::abs(actual.liquid.seconds - tick * Clock::StepSeconds) < 1e-9,
                "liquid retains normal speed alongside slow smoke", 60, tick);
        require(std::abs(slow.seconds() - tick * Clock::StepSeconds) < 1e-9 &&
                slow.smokeVolumeGeneration() == firstGeneration + activeTicks / 4,
                "game time and smoke generation", 60, tick);
        const auto& volume = *slow.smokeVolume();
        const auto& reference = *normal.smokeVolume();
        require(std::abs(volume.timeSeconds - double(activeTicks / 4) / 30.0) < 1e-9,
                "committed volume sample time", 60, tick);
        if (tick == 3 || tick == 7 || tick == 8 || tick == 12) {
            require(volume.densityKgPerM3 == reference.densityKgPerM3 &&
                    volume.opticalDensity() == reference.opticalDensity() &&
                    volume.temperatureKelvin == reference.temperatureKelvin &&
                    volume.velocityMetersPerSecond == reference.velocityMetersPerSecond &&
                    volume.materialOffsetMeters == reference.materialOffsetMeters,
                    "transport and rendered detail match the unit-speed reference", 60, tick);
        }
    }
}

void requireSameFluidSample(const fluid::FluidSession& actual, const fluid::FluidSession& normal) {
    fluid::SessionSnapshot a, b;
    std::string error;
    require(actual.Sample(a, error) && normal.Sample(b, error), "sample local fluid states");
    require(std::abs(a.seconds - b.seconds) < 1e-9 && a.positions == b.positions &&
            a.velocities == b.velocities && a.densityKgPerM3 == b.densityKgPerM3 &&
            a.maxDensityError == b.maxDensityError, "local fluid matches default-speed reference");
}

void verifyLocalRateChanges(fluid::SessionPreset preset) {
    fluid::SessionConfig config;
    config.preset = preset;
    fluid::FluidSession actual, normal;
    std::string error;
    require(normal.Configure(config, false, error), "initialize default-speed reference");
    const bool gas = preset == fluid::SessionPreset::smoke;
    config.smokeTimeScale = gas ? 0.5f : 0.0f;
    config.waterTimeScale = gas ? 0.0f : 0.5f;
    require(actual.Configure(config, false, error), "configure separate domain speeds");
    // Half a solver step before the pause and another half after resuming.
    require(actual.AdvanceFixedStep(error), "advance half a local step");
    require(actual.SetTimeScales(0, 0, error), "pause fluid domains");
    fluid::SessionSnapshot before, after;
    require(actual.Sample(before, error), "sample before pause");
    require(!actual.SetTimeScales(1, 4.1f, error) &&
            !actual.SetTimeScales(std::numeric_limits<float>::quiet_NaN(), 1, error),
            "reject invalid playback rates atomically");
    require(actual.Advance(0.25, error) && actual.Sample(after, error), "advance while paused");
    require(before.seconds == after.seconds && before.positions == after.positions &&
            before.velocities == after.velocities, "paused time and fluid state remain fixed");
    require(actual.SetTimeScales(config.smokeTimeScale, config.waterTimeScale, error),
            "resume fluid domains");
    require(actual.AdvanceFixedStep(error) && normal.AdvanceFixedStep(error),
            "commit the accumulated local step");
    requireSameFluidSample(actual, normal);
    require(actual.SetTimeScales(gas ? 4 : 0, gas ? 0 : 4, error), "select maximum domain speed");
    require(actual.Advance(0.25, error), "maximum accepted host interval at 4x");
    for (int step = 0; step < 120; ++step)
        require(normal.AdvanceFixedStep(error), "advance unit-speed reference one solver step");
    requireSameFluidSample(actual, normal);
    require(std::abs(actual.seconds() - (0.5 + 2 * fluid::FluidSession::FixedTimeStepSeconds())) < 1e-9,
            "domain rate does not scale host time");
}

void verifyCadence(int hz, const std::vector<State>& reference) {
    Scene scene;
    Clock clock;
    int tick = 0;
    nanoseconds previous{0};
    for (int frame = 1; frame <= hz * durationSeconds; ++frame) {
        // Absolute display deadlines, rounded upwards to the next nanosecond.
        // Per-frame rounding would introduce a fake residual after four seconds.
        const nanoseconds deadline{(frame * 1'000'000'000LL + hz - 1) / hz};
        const unsigned steps = clock.Advance(deadline - previous);
        previous = deadline;
        const unsigned due = frame * 60 / hz - tick;
        require(steps == due, "number of logic steps on this presentation", hz, tick);
        for (unsigned substep = 0; substep < steps; ++substep) {
            scene.advanceLogic();
            const auto& expected = reference.at(tick++);
            const State actual = scene.sample();
            require(sameVector(actual.falling.position, expected.falling.position) &&
                    sameVector(actual.falling.linear_velocity, expected.falling.linear_velocity),
                    "rigid position/velocity", hz, tick);
            require(actual.floating.positions == expected.floating.positions &&
                    actual.floating.velocities == expected.floating.velocities &&
                    actual.floating.submergedFraction == expected.floating.submergedFraction,
                    "buoyancy or duplicate physics step", hz, tick);
            require(actual.liquid.positions == expected.liquid.positions &&
                    actual.liquid.velocities == expected.liquid.velocities &&
                    actual.liquid.maxDensityError == expected.liquid.maxDensityError &&
                    actual.liquid.totalMassKg == expected.liquid.totalMassKg,
                    "liquid positions/velocities/density error/mass", hz, tick);
            const double seconds = tick / 60.0;
            require(std::abs(actual.floating.seconds - seconds) < 1e-9 &&
                    std::abs(actual.liquid.seconds - seconds) < 1e-9,
                    "simulation time", hz, tick);
        }
    }
    require(tick == totalTicks, "four seconds of committed logic", hz, tick);
    std::printf("%d Hz: %d presentations, %d logic steps, rigid/buoyancy/liquid states match direct substeps\n",
                hz, hz * durationSeconds, tick);
}
} // namespace

int main() {
    const auto reference = referenceTrajectory();
    for (const int hz : {30, 60, 120}) verifyCadence(hz, reference);
    verifyExplosionAlongsideGame(reference);
    std::puts("Half-speed explosion matches transport and material fields at two 30 Hz updates; normal water and Jolt match at all 12 logic ticks.");
    for (const auto preset : {fluid::SessionPreset::smoke, fluid::SessionPreset::pour,
                              fluid::SessionPreset::ocean})
        verifyLocalRateChanges(preset);
    std::puts("Particle smoke, liquid and ocean match default-speed samples after pause, fractional resume and 4x catch-up.");
    return 0;
}
