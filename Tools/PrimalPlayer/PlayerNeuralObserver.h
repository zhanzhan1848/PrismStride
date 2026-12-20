#pragma once

#include "NeuralObservation.h"
#include "Observers/Forecast.h"
#include "Simulation/SoftBodyAbiV1.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <optional>

extern "C" {
std::uint32_t NeuralReadRigidObservationV1(std::uint32_t entity_id, NeuralRigidObservationV1* out);
std::uint32_t NeuralReadFluidObservationV1(NeuralFluidObservationV1* out);
std::uint32_t PhysicsSoftGetStateV1(std::uint64_t soft_id, prism::simulation::soft_abi_v1::SoftBodyStateV1* out);
std::uint32_t PhysicsSoftCopyPositionsV1(std::uint64_t soft_id, float* xyz_world_m,
                                       std::uint32_t capacity_vertices, std::uint32_t* required_vertices);
}

class PlayerNeuralObserver {
public:
    explicit PlayerNeuralObserver(const std::filesystem::path& path) : trace_(path) {
        trace_ << std::setprecision(12)
               << "domain,owner,step,domain_step,seconds,device,status,source_world_step,target_domain_step,samples,rmse,max_absolute\n";
    }

    bool ready() const { return trace_.good(); }

    void NewScene() { histories_.clear(); }

    void Rigid(std::uint64_t step, std::uint32_t entity) {
        using namespace prism::neural;
        NeuralRigidObservationV1 sample{};
        if (!NeuralReadRigidObservationV1(entity, &sample)) {
            Missing(ObservationDomain::Rigid, entity, step);
            return;
        }
        Observe({{ObservationDomain::Rigid, entity, sample.body, 1, "cpu"},
                 step, sample.completed_step, sample.seconds, sample.position_m});
    }

    void Cloth(std::uint64_t step, std::uint64_t softId, double fixedSeconds) {
        using namespace prism::neural;
        prism::simulation::soft_abi_v1::SoftBodyStateV1 first{}, last{};
        if (!PhysicsSoftGetStateV1(softId, &first)) {
            Missing(ObservationDomain::Cloth, softId, step);
            return;
        }
        scratch_.resize(3 * first.vertex_count);
        std::uint32_t count = 0;
        if (!PhysicsSoftCopyPositionsV1(softId, scratch_.data(), first.vertex_count, &count) ||
            !PhysicsSoftGetStateV1(softId, &last) || count != first.vertex_count ||
            first.reset_epoch != last.reset_epoch || first.completed_step != last.completed_step ||
            first.vertex_count != last.vertex_count || first.triangle_count != last.triangle_count) {
            Missing(ObservationDomain::Cloth, softId, step);
            return;
        }
        // This host creates only regular authored grids. A topology change
        // replaces the soft handle; a pose reset changes reset_epoch.
        const auto topology = (u64{first.vertex_count} << 32) | first.triangle_count;
        Observe({{ObservationDomain::Cloth, softId, first.reset_epoch, topology, "cpu"},
                 step, first.completed_step, first.completed_step * fixedSeconds, scratch_});
    }

    void Fluid(std::uint64_t step) {
        using namespace prism::neural;
        NeuralFluidObservationV1 sample{};
        if (!NeuralReadFluidObservationV1(&sample)) {
            Missing(ObservationDomain::Water, 0, step);
            return;
        }
        const bool smoke = sample.kind == 2;
        const auto domain = smoke ? ObservationDomain::Smoke : ObservationDomain::Water;
        Observe({{domain, 0, sample.generation, sample.topology, sample.gpu ? "gpu" : "cpu"},
                 step, sample.completed_step, sample.seconds,
                 std::span<const float>(sample.values, smoke ? 8 : 1)});
    }

    void FinishStep(std::uint64_t step) {
        std::erase_if(histories_, [step](const auto& item) { return item.second.touched != step; });
    }

private:
    struct History {
        prism::neural::ObservationOrigin origin;
        std::uint64_t touched = 0, step = 0, domainStep = 0;
        double seconds = 0;
        std::vector<float> previous;
        std::optional<prism::neural::Forecast> forecast;
    };

    static std::string_view Name(prism::neural::ObservationDomain domain) {
        using prism::neural::ObservationDomain;
        switch (domain) {
            case ObservationDomain::Rigid: return "rigid_position_m";
            case ObservationDomain::Cloth: return "cloth_position_m";
            case ObservationDomain::Water: return "water_surface_m";
            case ObservationDomain::Smoke: return "smoke_density_kg_per_m3";
        }
        return {};
    }

    void Missing(prism::neural::ObservationDomain domain, std::uint64_t owner, std::uint64_t step) {
        histories_.erase({domain, owner});
        trace_ << Name(domain) << ',' << owner << ',' << step << ",,,,unavailable,,,0,,\n";
    }

    void Observe(const prism::neural::Observation& sample) {
        using namespace prism::neural;
        auto& history = histories_[{sample.origin.domain, sample.origin.owner}];
        history.touched = sample.worldStep;
        if (!history.previous.empty() && history.origin == sample.origin && history.domainStep == sample.domainStep)
            return;

        const auto record = [&](std::string_view status, u64 source, u64 target, ForecastError error = {}) {
            trace_ << Name(sample.origin.domain) << ',' << sample.origin.owner << ',' << sample.worldStep
                   << ',' << sample.domainStep << ',' << sample.seconds << ',' << sample.origin.device
                   << ',' << status << ',' << source << ',' << target << ',' << error.samples << ','
                   << error.rmse << ',' << error.maxAbsolute << '\n';
        };
        if (history.forecast) {
            ForecastError error;
            const bool aligned = static_cast<bool>(ForecastSession::Compare(*history.forecast, sample, error));
            record(aligned ? "paired" : "discarded", history.forecast->sourceWorldStep,
                   history.forecast->targetDomainStep, error);
            history.forecast.reset();
        }
        if (!history.previous.empty() && history.origin == sample.origin) {
            const Observation before{history.origin, history.step, history.domainStep, history.seconds, history.previous};
            Forecast predicted;
            if (session_.Predict(before, sample, predicted))
                history.forecast = std::move(predicted);
            else
                record("rejected", sample.worldStep, 0);
        }
        history.origin = sample.origin;
        history.step = sample.worldStep;
        history.domainStep = sample.domainStep;
        history.seconds = sample.seconds;
        history.previous.assign(sample.values.begin(), sample.values.end());
    }

    std::ofstream trace_;
    prism::neural::ForecastSession session_;
    std::vector<float> scratch_;
    std::map<std::pair<prism::neural::ObservationDomain, std::uint64_t>, History> histories_;
};
