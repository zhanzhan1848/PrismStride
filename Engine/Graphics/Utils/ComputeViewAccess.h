#pragma once

#include "../RHI/Core/RHITypes.h"
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace prism::graphics::utils {

// Keep the opt-in immutable from layout construction through submission.
// Only pass owners may identify registers proven read-only in all variants.
inline bool ExactComputeReadsEnabled(rhi::RHIPlatform platform) {
    if (platform != rhi::RHIPlatform::D3D12) return false;
    static const bool enabled = [] {
        const auto* value = std::getenv("PRIMAL_P1_D3D12_EXACT_GI");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

namespace detail {
inline void MarkComputeReads(rhi::DescriptorSetLayoutBinding* bindings, size_t count,
                             std::initializer_list<u32> registers) {
    using namespace rhi;
    for (const u32 reg : registers) {
        DescriptorSetLayoutBinding* match = nullptr;
        for (size_t i = 0; i < count; ++i) {
            auto& b = bindings[i];
            if (b.binding != reg || b.descriptorType == DescriptorType::Sampler ||
                b.descriptorType == DescriptorType::UniformBuffer) continue;
            // A pair of explicit t/u declarations has its own write rules.
            if (match) { match = nullptr; break; }
            match = &b;
        }
        if (!match || match->stageFlags != ShaderStage::Compute || match->descriptorCount != 1 ||
            match->flags != DescriptorBindingFlags::None) continue;
        if (match->descriptorType == DescriptorType::StorageBuffer) {
            match->readonly = true;
        } else if (match->descriptorType != DescriptorType::SampledImage &&
                   match->descriptorType != DescriptorType::SampledDepthImage) {
            continue;
        }
        match->flags = DescriptorBindingFlags::ExactAccess;
    }
}
} // namespace detail

inline void ExactComputeReads(rhi::RHIPlatform platform, rhi::DescriptorSetLayoutBinding* bindings,
                              size_t count, std::initializer_list<u32> registers) {
    if (ExactComputeReadsEnabled(platform)) detail::MarkComputeReads(bindings, count, registers);
}

} // namespace prism::graphics::utils
