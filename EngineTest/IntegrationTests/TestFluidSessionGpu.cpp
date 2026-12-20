#include "Engine/Fluid/FluidSession.h"
#include "FluidTestDevices.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace prism::fluid;
using namespace prism::graphics::rhi;

namespace {

constexpr unsigned kSimulationSteps = 1200; // 10 s at FluidSession's 120 Hz.
constexpr unsigned kStepsPerRenderFrame = 4; // 30 Hz budget accounting.
constexpr float kSingleStepPositionToleranceMeters = 1.0e-4f;
constexpr float kTenSecondPositionToleranceMeters = 1.0e-2f;
constexpr double kFrameBudgetMilliseconds = 8.0;

using Clock = std::chrono::steady_clock;

struct Domain {
    std::array<float, 3> minimum;
    std::array<float, 3> maximum;
};

struct PresetCase {
    const char* name;
    SessionPreset preset;
    Domain particleCenterBounds;
};

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

double percentile(std::vector<double> samples, double fraction) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const auto index = static_cast<std::size_t>(std::ceil(fraction * samples.size())) - 1;
    return samples[std::min(index, samples.size() - 1)];
}

void count_out_of_bounds(const SessionSnapshot& snapshot, const Domain& domain,
                         std::size_t& outOfBounds) {
    for (const auto& position : snapshot.positions) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            if (position[axis] < domain.minimum[axis] - 1.0e-6f ||
                position[axis] > domain.maximum[axis] + 1.0e-6f) {
                ++outOfBounds;
                break;
            }
        }
    }
}

float max_position_error(const SessionSnapshot& cpu, const SessionSnapshot& gpu) {
    if (cpu.positions.size() != gpu.positions.size()) return std::numeric_limits<float>::max();
    float maximum = 0.0f;
    for (std::size_t i = 0; i < cpu.positions.size(); ++i) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            maximum = std::max(maximum,
                std::abs(cpu.positions[i][axis] - gpu.positions[i][axis]));
        }
    }
    return maximum;
}

std::size_t max_error_particle(const SessionSnapshot& cpu, const SessionSnapshot& gpu) {
    std::size_t result = 0;
    float maximum = -1.0f;
    for (std::size_t i = 0; i < cpu.positions.size(); ++i) {
        float errorSquared = 0.0f;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float d = cpu.positions[i][axis] - gpu.positions[i][axis];
            errorSquared += d * d;
        }
        if (errorSquared > maximum) { maximum = errorSquared; result = i; }
    }
    return result;
}

bool run_case(RHIDeviceBase& device, const PresetCase& testCase) {
    SessionConfig cpuConfig;
    cpuConfig.id = std::string("f4-") + testCase.name + "-cpu";
    cpuConfig.preset = testCase.preset;
    cpuConfig.solverBackend = "cpu";
    SessionConfig gpuConfig = cpuConfig;
    gpuConfig.id = std::string("f4-") + testCase.name + "-gpu";
    gpuConfig.solverBackend = "gpu";

    FluidSession cpu;
    FluidSession gpu;
    std::string error;
    if (!cpu.Configure(cpuConfig, false, error) ||
        !gpu.Configure(gpuConfig, false, error, &device)) {
        std::fprintf(stderr, "[FluidSessionGpu] %s configure failed: %s\n",
                     testCase.name, error.c_str());
        return false;
    }

    SessionSnapshot cpuState, gpuState;
    if (!cpu.Sample(cpuState, error) || !gpu.Sample(gpuState, error) ||
        cpuState.positions.size() != gpuState.positions.size() ||
        cpuState.positions.empty()) {
        std::fprintf(stderr, "[FluidSessionGpu] %s initial state failed: %s\n",
                     testCase.name, error.c_str());
        return false;
    }
    const float initialDifference = max_position_error(cpuState, gpuState);
    if (initialDifference != 0.0f || gpuState.solverFallbackReason.size() != 0) {
        std::fprintf(stderr,
                     "[FluidSessionGpu] %s initial states differ (%.9g m) or GPU setup fell back: %s\n",
                     testCase.name, initialDifference, gpuState.solverFallbackReason.c_str());
        return false;
    }

    std::vector<double> cpuFrameMs;
    std::vector<double> gpuFrameMs;
    std::vector<double> cpuStepMsSamples;
    std::vector<double> gpuStepMsSamples;
    cpuFrameMs.reserve(kSimulationSteps / kStepsPerRenderFrame);
    gpuFrameMs.reserve(kSimulationSteps / kStepsPerRenderFrame);
    cpuStepMsSamples.reserve(kSimulationSteps);
    gpuStepMsSamples.reserve(kSimulationSteps);
    std::size_t outOfBounds = 0;
    float maxDifference = 0.0f;
    float firstStepDifference = 0.0f;
    unsigned firstParityFailureStep = 0;
    std::size_t firstParityFailureParticle = 0;
    Vec3 firstFailureCpuPosition{}, firstFailureGpuPosition{};
    double cpuSolveMs = 0.0;
    double gpuSolveMs = 0.0;
    double cpuFrameAccumMs = 0.0;
    double gpuFrameAccumMs = 0.0;
    std::string gpuDeviceName;
    const auto fixtureStart = Clock::now();

    for (unsigned step = 0; step < kSimulationSteps; ++step) {
        const auto cpuStart = Clock::now();
        if (!cpu.AdvanceFixedStep(error)) {
            std::fprintf(stderr, "[FluidSessionGpu] %s CPU step %u failed: %s\n",
                         testCase.name, step + 1, error.c_str());
            return false;
        }
        const auto cpuEnd = Clock::now();
        const auto gpuStart = Clock::now();
        if (!gpu.AdvanceFixedStep(error)) {
            std::fprintf(stderr, "[FluidSessionGpu] %s GPU-requested step %u failed: %s\n",
                         testCase.name, step + 1, error.c_str());
            return false;
        }
        const auto gpuEnd = Clock::now();

        const double cpuStepMs = milliseconds(cpuEnd - cpuStart);
        const double gpuStepMs = milliseconds(gpuEnd - gpuStart);
        cpuSolveMs += cpuStepMs;
        gpuSolveMs += gpuStepMs;
        cpuStepMsSamples.push_back(cpuStepMs);
        gpuStepMsSamples.push_back(gpuStepMs);
        cpuFrameAccumMs += cpuStepMs;
        gpuFrameAccumMs += gpuStepMs;
        if ((step + 1) % kStepsPerRenderFrame == 0) {
            cpuFrameMs.push_back(cpuFrameAccumMs);
            gpuFrameMs.push_back(gpuFrameAccumMs);
            cpuFrameAccumMs = 0.0;
            gpuFrameAccumMs = 0.0;
        }

        if (!cpu.Sample(cpuState, error) || !gpu.Sample(gpuState, error)) {
            std::fprintf(stderr, "[FluidSessionGpu] %s snapshot %u failed: %s\n",
                         testCase.name, step + 1, error.c_str());
            return false;
        }
        if (gpuState.solverBackend != "gpu" || gpuState.solverDeviceName.empty() ||
            !gpuState.solverFallbackReason.empty()) {
            std::fprintf(stderr,
                         "[FluidSessionGpu] %s step %u did not use GPU (backend=%s, device=%s, fallback=%s)\n",
                         testCase.name, step + 1, gpuState.solverBackend.c_str(),
                         gpuState.solverDeviceName.c_str(), gpuState.solverFallbackReason.c_str());
            return false;
        }
        gpuDeviceName = gpuState.solverDeviceName;
        count_out_of_bounds(cpuState, testCase.particleCenterBounds, outOfBounds);
        count_out_of_bounds(gpuState, testCase.particleCenterBounds, outOfBounds);

        const float difference = max_position_error(cpuState, gpuState);
        maxDifference = std::max(maxDifference, difference);
        if (step == 0) firstStepDifference = difference;
        if ((!std::isfinite(difference) ||
             difference > (step == 0 ? kSingleStepPositionToleranceMeters
                                     : kTenSecondPositionToleranceMeters)) &&
            firstParityFailureStep == 0) {
            firstParityFailureStep = step + 1;
            firstParityFailureParticle = max_error_particle(cpuState, gpuState);
            firstFailureCpuPosition = cpuState.positions[firstParityFailureParticle];
            firstFailureGpuPosition = gpuState.positions[firstParityFailureParticle];
        }
        if ((step + 1) % 120 == 0)
            std::printf("[FluidSessionGpu] preset=%s t=%.3fs stepError=%.9g m maxError=%.9g m\n",
                        testCase.name, (step + 1) / 120.0, difference, maxDifference);
    }

    const double fixtureWallMs = milliseconds(Clock::now() - fixtureStart);
    const double cpuP50 = percentile(cpuFrameMs, 0.50);
    const double cpuP95 = percentile(cpuFrameMs, 0.95);
    const double gpuP50 = percentile(gpuFrameMs, 0.50);
    const double gpuP95 = percentile(gpuFrameMs, 0.95);
    const double cpuStepP50 = percentile(cpuStepMsSamples, 0.50);
    const double cpuStepP95 = percentile(cpuStepMsSamples, 0.95);
    const double gpuStepP50 = percentile(gpuStepMsSamples, 0.50);
    const double gpuStepP95 = percentile(gpuStepMsSamples, 0.95);
    const double pairedFrameP50 = percentile([&] {
        std::vector<double> values(cpuFrameMs.size());
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = cpuFrameMs[i] + gpuFrameMs[i];
        return values;
    }(), 0.50);
    const double pairedFrameP95 = percentile([&] {
        std::vector<double> values(cpuFrameMs.size());
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = cpuFrameMs[i] + gpuFrameMs[i];
        return values;
    }(), 0.95);

    std::printf("[FluidSessionGpu] preset=%s device=%s steps=%u sim=10.000s "
                "maxPosError=%.9g m firstStep=%.9g m firstFailStep=%u particle=%zu "
                "cpu=[%.8g,%.8g,%.8g] gpu=[%.8g,%.8g,%.8g] outOfBounds=%zu\n",
                testCase.name, gpuDeviceName.c_str(), kSimulationSteps,
                maxDifference, firstStepDifference, firstParityFailureStep,
                firstParityFailureParticle,
                firstFailureCpuPosition[0], firstFailureCpuPosition[1], firstFailureCpuPosition[2],
                firstFailureGpuPosition[0], firstFailureGpuPosition[1], firstFailureGpuPosition[2],
                outOfBounds);
    std::printf("[FluidSessionGpu] preset=%s wall: cpuSolve=%.3fms gpuSolve=%.3fms "
                "pairedFixture=%.3fms; per-step ms CPU P50/P95=%.4f/%.4f "
                "GPU P50/P95=%.4f/%.4f; 30Hz/4-step frame ms: "
                "cpu P50/P95=%.3f/%.3f gpu P50/P95=%.3f/%.3f "
                "paired P50/P95=%.3f/%.3f; per-backend frame budget=%.3fms\n",
                testCase.name, cpuSolveMs, gpuSolveMs, fixtureWallMs,
                cpuStepP50, cpuStepP95, gpuStepP50, gpuStepP95,
                cpuP50, cpuP95, gpuP50, gpuP95, pairedFrameP50, pairedFrameP95,
                kFrameBudgetMilliseconds);

    if (outOfBounds != 0 || firstParityFailureStep != 0 ||
        firstStepDifference > kSingleStepPositionToleranceMeters ||
        maxDifference > kTenSecondPositionToleranceMeters ||
        cpuP95 > kFrameBudgetMilliseconds || gpuP95 > kFrameBudgetMilliseconds) {
        std::fprintf(stderr,
                     "[FluidSessionGpu] %s contract failure: position/bounds/frame P95 exceeded frozen contract\n",
                     testCase.name);
        return false;
    }
    return true;
}

bool run_fluid_session_gpu(RHIDeviceBase& device) {
    constexpr PresetCase cases[] = {
        {"smoke", SessionPreset::smoke,
         {{{-0.92f, 0.08f, -0.92f}}, {{0.92f, 1.92f, 0.92f}}}},
        {"pour", SessionPreset::pour,
         {{{-0.975f, 0.025f, -0.975f}}, {{0.975f, 1.975f, 0.975f}}}}
    };
    bool passed = true;
    for (const PresetCase& testCase : cases)
        if (!run_case(device, testCase)) passed = false;
    return passed;
}

} // namespace

int main() { return RunFluidDevices(run_fluid_session_gpu); }
