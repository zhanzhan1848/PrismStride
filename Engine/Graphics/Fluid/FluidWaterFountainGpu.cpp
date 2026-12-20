#include "Fluid/WaterFountain.h"

#include "Graphics/Fluid/FluidCompute.h"

namespace prism::fluid {

bool WaterFountain::AdvanceFixedStepGpu(graphics::rhi::RHIDeviceBase& device,
                                        graphics::fluid::FluidComputeSession& compute,
                                        std::string& error) {
    if (!configured_) {
        error = "Water fountain is not configured";
        return false;
    }

    std::vector<Particle> output;
    const auto report = compute.DispatchLiquidStep(device, solver_.config(), {}, solver_.particles(), output);
    if (report.status != graphics::fluid::FluidComputeStatus::success) {
        error = "GPU fountain PBF failed: " + report.detail;
        return false;
    }

    LiquidSolver candidate;
    if (!candidate.Configure(solver_.config()) || !candidate.AddParticles(output)) {
        error = "GPU fountain PBF output failed CPU state validation";
        return false;
    }

    double nextEmissionAccumulator = emissionAccumulator_ + emissionRateScale_;
    std::uint64_t nextEmittedCount = emittedCount_;
    while (nextEmissionAccumulator + 1.0e-10 >= 1.0) {
        const Particle emitted = MakeFountainParticle(nextEmittedCount);
        if (nextEmittedCount < emissionCapacity_) {
            if (!candidate.AddParticles({emitted})) {
                error = "GPU fountain state could not append an emitted particle";
                return false;
            }
        } else {
            const std::size_t recycled = poolParticleCount_ +
                static_cast<std::size_t>(nextEmittedCount % emissionCapacity_);
            if (!candidate.SetParticleState(recycled, emitted)) {
                error = "GPU fountain state could not recycle an emitted particle";
                return false;
            }
        }
        ++nextEmittedCount;
        nextEmissionAccumulator -= 1.0;
    }

    solver_ = std::move(candidate);
    timeSeconds_ += FixedTimeStepSeconds();
    ++stepIndex_;
    emittedCount_ = nextEmittedCount;
    emissionAccumulator_ = nextEmissionAccumulator;
    error.clear();
    return true;
}

} // namespace prism::fluid
