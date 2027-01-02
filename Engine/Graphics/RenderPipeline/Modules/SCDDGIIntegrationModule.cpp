#include "SCDDGIIntegrationModule.h"
#include "SCProbeBatchGroup.h"
#include "Graphics/Utilities/CPUStallAudit.h"
#include "Graphics/Lumen/DDGI/LumenDDGIPass.h"
#include "Graphics/Lumen/SurfaceCache/SurfaceCachePass.h"
#include "Graphics/Lumen/SurfaceCache/SurfaceCacheTypes.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "Graphics/Utils/ComputeViewAccess.h"
#include "JobSystem/JobSystem.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <vector>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics {

using namespace rhi;

// ============================================================================
// Descriptor update helper (same pattern as ScreenProbeGIPass)
// ============================================================================

namespace {
constexpr u32 kCardBlockSize = 16;
bool UsesSurfaceValidity(RHIPlatform platform) {
    return platform == RHIPlatform::Vulkan || platform == RHIPlatform::D3D12 ||
           platform == RHIPlatform::Metal;
}

struct DescriptorData {
    u32 binding;
    DescriptorType type;
    ResourceHandle resource;
    u32 count = 1;
};

void UpdateDescriptorSet(RHIDeviceBase* device, DescriptorSetHandle set,
                         const DescriptorData* params, u32 count) {
    std::vector<WriteDescriptorSet> writes(count);
    std::vector<DescriptorImageInfo> imageInfos(count);
    std::vector<DescriptorBufferInfo> bufferInfos(count);

    for (u32 i = 0; i < count; ++i) {
        writes[i].dstSet = set;
        writes[i].dstBinding = params[i].binding;
        writes[i].descriptorCount = params[i].count;
        writes[i].descriptorType = params[i].type;

        if (params[i].type == DescriptorType::UniformBuffer ||
            params[i].type == DescriptorType::StorageBuffer) {
            bufferInfos[i].buffer = params[i].resource;
            bufferInfos[i].offset = 0;
            bufferInfos[i].range = ~0ull;
            writes[i].bufferInfo = &bufferInfos[i];
        } else if (params[i].type == DescriptorType::SampledImage) {
            imageInfos[i].imageView = params[i].resource;
            imageInfos[i].imageLayout = ResourceState::ShaderResource;
            writes[i].imageInfo = &imageInfos[i];
        }
    }
    device->UpdateDescriptorSets(count, writes.data());
}
} // namespace

// ============================================================================
// Initialize — pipelines + descriptor layouts matching the shader contracts:
//   ddgi_card_radiance_avg:           Vulkan flat: texture(0) atlas, buffer(1)
//                                     SurfaceCacheParams, buffer(2) cards,
//                                     buffer(3) card_radiance out; Metal keeps
//                                     buffer(0-2) + texture(0-2).
//   ddgi_probe_irradiance_from_cards: buffer(0) DDGIVolumeData, buffer(1) ranges,
//                                     buffer(2) contribs, buffer(3) card_radiance,
//                                     buffer(4) irradiance hist, buffer(5) irradiance out
// ============================================================================

bool SCDDGIIntegrationModule::Initialize(RHIDeviceBase* device,
                                           ShaderHandle card_radiance_shader,
                                           ShaderHandle probe_irradiance_shader,
                                           u32 render_width, u32 render_height) {
    device_ = device;
    (void)render_width;
    (void)render_height;

    // Vulkan shaders declare flat bindings (image 0, UBO 1, SSBO 2-3); Metal
    // keeps the overlapping texture/buffer namespaces of the original kernels.
    const bool isVk = device->GetPlatform() == RHIPlatform::Vulkan ||
                      device->GetPlatform() == RHIPlatform::D3D12;

    if (card_radiance_shader != handles::INVALID_SHADER) {
        DescriptorSetLayoutBinding bindings[6];
        if (isVk) {
            bindings[0] = {0, DescriptorType::SampledImage,  1, ShaderStage::Compute, nullptr};  // lighting atlas
            bindings[1] = {1, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr};  // SurfaceCacheParams
            bindings[2] = {2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};  // cards
            bindings[3] = {3, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};  // card_radiance (out)
            bindings[4] = {4, DescriptorType::SampledImage,  1, ShaderStage::Compute, nullptr};  // measured material validity
            bindings[5] = {5, DescriptorType::SampledImage,  1, ShaderStage::Compute, nullptr};  // measured surface depth
        } else {
            bindings[0] = {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr};  // SurfaceCacheParams
            bindings[1] = {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};  // cards
            bindings[2] = {2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};  // card_radiance (out)
            bindings[3] = {0, DescriptorType::SampledImage,  1, ShaderStage::Compute, nullptr};  // lighting atlas
            if (device->GetPlatform() == RHIPlatform::Metal) {
                bindings[4] = {1, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
                bindings[5] = {2, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            }
        }
        const u32 cardBindingCount = UsesSurfaceValidity(device->GetPlatform()) ? 6u : 4u;
        utils::ExactComputeReads(device->GetPlatform(), bindings, cardBindingCount, {2});
        card_radiance_set_layout_ = device->CreateDescriptorSetLayout({cardBindingCount, bindings});
        card_radiance_layout_ = device->CreatePipelineLayout({1, &card_radiance_set_layout_});

        ComputePipelineDesc pd{};
        pd.computeShader = card_radiance_shader;
        pd.layout = card_radiance_layout_;
        pd.threadGroupSize = {64, 1, 1};
        card_radiance_pipeline_ = device->CreateComputePipeline(pd);

        for (int i = 0; i < 3; ++i)
            card_radiance_ds_[i] = device->CreateDescriptorSet({card_radiance_set_layout_});
    }

    if (probe_irradiance_shader != handles::INVALID_SHADER) {
        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},  // DDGIVolumeData
            {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},  // ProbeContribRange
            {2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},  // ProbeCardContrib
            {3, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},  // card_radiance
            {4, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},  // irradiance history
            {5, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},  // irradiance output
            // Phase 3（GI 能量所有权修复）: per-probe confidence（float4，[3]=
            // convergence 0→1 ramp）——注入置信门：高置信探针的 SC 注入降为
            // floor 档。PRIMAL_SC_INJECT_SETTLED=0 或 confidence 无效时绑零
            // stand-in → settled=0 → 旧式 0.45 恒档（shader 自门控）。
            {6, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},  // probe confidence
            // P2 二轮（2026-09-18 消融后）: 注入模式 UBO（x = legacy45/gate/
            // coldstart）——coldstart 下已收敛探针注入归零（E2 拥有收敛场）。
            {7, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},  // ScInjectParams
        };
        utils::ExactComputeReads(device->GetPlatform(), bindings, std::size(bindings), {1, 2});
        probe_irradiance_set_layout_ = device->CreateDescriptorSetLayout({8, bindings});
        probe_irradiance_layout_ = device->CreatePipelineLayout({1, &probe_irradiance_set_layout_});

        ComputePipelineDesc pd{};
        pd.computeShader = probe_irradiance_shader;
        pd.layout = probe_irradiance_layout_;
        pd.threadGroupSize = {64, 1, 1};
        probe_irradiance_pipeline_ = device->CreateComputePipeline(pd);

        for (int i = 0; i < 3; ++i)
            probe_irradiance_ds_[i] = device->CreateDescriptorSet({probe_irradiance_set_layout_});
    }

    return true;
}

void SCDDGIIntegrationModule::ReleaseProjectionBuffers() {
    InvalidateAssignment();
    published_rows_.clear();
    // These allocations depend on the grid or card capacity, which can
    // change on a quality rebuild even when the new origin is identical.
    for (auto* handle : {&probe_contrib_range_buf_, &flat_contrib_buf_, &card_radiance_buf_,
                         &confidence_standin_, &card_radiance_staging_, &ddgi_irr_staging_}) {
        if (*handle != handles::INVALID_RESOURCE) device_->DestroyBuffer(*handle);
        *handle = handles::INVALID_RESOURCE;
    }
}

void SCDDGIIntegrationModule::Shutdown() {
    ReleaseProjectionBuffers();
}

// ============================================================================
// Resources — card_radiance uses 16B/card stride: Metal's device float3* array
// indexing has a 16-byte stride, so 12B packing would misalign every card
// after the first (the test harness allocated 12B and got away with it only
// because probe reads clamp by contribution count).
// ============================================================================

struct SCDDGIIntegrationModule::ProjectionBounds {
    static constexpr float limit = std::numeric_limits<float>::max();
    float low[3]{limit, limit, limit}, high[3]{-limit, -limit, -limit};

    void Include(const lumen::SurfaceCacheCard& c, float maxDist) {
        if (!c.resolution) return;
        const float center[]{c.center.x, c.center.y, c.center.z};
        const float halfSize[]{c.extent.x, c.extent.y, c.extent.z};
        for (u32 k = 0; k < 3; ++k) {
            // Include the rectangle epsilon and roundoff at large origins.
            const float extent = std::abs(halfSize[k]);
            const float pad = 0.002f + 8.0f * std::numeric_limits<float>::epsilon() *
                (std::abs(center[k]) + extent + maxDist);
            low[k] = std::min(low[k], center[k] - extent - pad);
            high[k] = std::max(high[k], center[k] + extent + pad);
        }
    }

    // The padded box contains old and new targets as well as all possible
    // hits. The projection distance limits the entire visibility segment.
    bool OutsideSphere(const math::v3& point, float radius) const {
        const float dx = std::max({low[0] - point.x, point.x - high[0], 0.0f});
        const float dy = std::max({low[1] - point.y, point.y - high[1], 0.0f});
        const float dz = std::max({low[2] - point.z, point.z - high[2], 0.0f});
        return dx * dx + dy * dy + dz * dz > radius * radius;
    }

    bool Outside(const math::v3& a, const math::v3& b) const {
        return high[0] < a.x || high[1] < a.y || high[2] < a.z ||
               low[0] > b.x || low[1] > b.y || low[2] > b.z;
    }
};

static float ProjectionDistance(float spacing) { return std::max(spacing * 6.0f, 24.0f); }

bool SCDDGIIntegrationModule::EnsureResources(lumen::LumenDDGIPass* ddgi, lumen::SurfaceCachePass* sc, bool fixedSlots) {
    if (!ddgi || !sc || !ddgi->IsInitialized() || !sc->IsInitialized()) return false;

    if (fixedSlots != fixed_slots_) {
        InvalidateAssignment();
        fixed_slots_ = fixedSlots;
    }
    const auto& generator = sc->GetCardGenerator();
    const auto& cards = generator.GetCards();
    const auto& origin = ddgi->GetVolumeData().ProbeOrigin;
    if (!assignment_cards_.empty() && pending_probe_rebuilds_.empty() &&
        assignment_epoch_ == generator.GetAllocationEpoch() && assignment_cards_.size() == cards.size() &&
        assignment_origin_.x == origin.x && assignment_origin_.y == origin.y && assignment_origin_.z == origin.z)
        return true;
    const auto& params = ddgi->GetParams();
    total_probes_ = params.probe_count_x * params.probe_count_y * params.probe_count_z;
    max_cards_ = generator.GetMaxCardCount();
    if (total_probes_ == 0 || sc->GetCardGenerator().GetCardCount() == 0) return false;

    if (card_radiance_buf_ == handles::INVALID_RESOURCE) {
        BufferDesc radDesc{};
        radDesc.size = (u64)max_cards_ * SC_CARD_BLOCK_COUNT * 16u;
        // One vec4 (xyz=radiance, w=coverage) per 4x4 card block.
        radDesc.type = BufferType::Structured;
        radDesc.usage = GPUMemoryUsage::Dynamic;
        radDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        // CardRadianceAvg writes u3 before ProbeIrradianceFromCards reads t3.
        radDesc.bindFlags = static_cast<u32>(ResourceUsage::UnorderedAccess);
        radDesc.name = "SCDDGI_CardRadiance";
        card_radiance_buf_ = device_->CreateBuffer(radDesc);
        if (card_radiance_buf_ == handles::INVALID_RESOURCE) return false;
    }
    if (probe_contrib_range_buf_ == handles::INVALID_RESOURCE) {
        BufferDesc d{};
        d.size = (u64)total_probes_ * sizeof(SCProbeContribRange);
        d.type = BufferType::Structured;
        d.usage = GPUMemoryUsage::Dynamic;
        d.memoryUsage = GPUMemoryUsage::Dynamic;
        probe_contrib_range_buf_ = device_->CreateBuffer(d);
    }
    if (flat_contrib_buf_ == handles::INVALID_RESOURCE) {
        BufferDesc d{};
        d.size = (u64)total_probes_ * SC_MAX_CONTRIBS_PER_PROBE * sizeof(SCProbeCardContrib);
        d.type = BufferType::Structured;
        d.usage = GPUMemoryUsage::Dynamic;
        d.memoryUsage = GPUMemoryUsage::Dynamic;
        flat_contrib_buf_ = device_->CreateBuffer(d);
    }
    if (sc_params_cb_ == handles::INVALID_RESOURCE) {
        BufferDesc d{};
        d.size = 256;
        d.type = BufferType::Constant;
        d.usage = GPUMemoryUsage::Dynamic;
        d.memoryUsage = GPUMemoryUsage::Dynamic;
        sc_params_cb_ = device_->CreateBuffer(d);
    }
    if (probe_contrib_range_buf_ == handles::INVALID_RESOURCE || flat_contrib_buf_ == handles::INVALID_RESOURCE ||
        sc_params_cb_ == handles::INVALID_RESOURCE) return false;
    for (int i = 0; i < 3; ++i) {
        if (ddgi_vol_cb_[i] == handles::INVALID_RESOURCE) {
            BufferDesc d{};
            d.size = sizeof(lumen::DDGIVolumeData);
            d.type = BufferType::Constant;
            d.usage = GPUMemoryUsage::Dynamic;
            d.memoryUsage = GPUMemoryUsage::Dynamic;
            ddgi_vol_cb_[i] = device_->CreateBuffer(d);
            if (ddgi_vol_cb_[i] == handles::INVALID_RESOURCE) return false;
        }
        if (sc_inject_cb_ == handles::INVALID_RESOURCE) {
            BufferDesc d{};
            d.size = 16;
            d.type = BufferType::Constant;
            d.usage = GPUMemoryUsage::Dynamic;
            d.memoryUsage = GPUMemoryUsage::Dynamic;
            sc_inject_cb_ = device_->CreateBuffer(d);
            if (sc_inject_cb_ == handles::INVALID_RESOURCE) return false;
            // 注入模式（x 分量）：PRIMAL_SC_INJECT_MODE=legacy45|gate|coldstart
            //（默认 coldstart）；PRIMAL_SC_INJECT_SETTLED=0 兼容映射 legacy45。
            float mode = 2.0f;
            if (const char* e = std::getenv("PRIMAL_SC_INJECT_SETTLED")) {
                if (e[0] == '0') mode = 0.0f;
            }
            if (const char* e = std::getenv("PRIMAL_SC_INJECT_MODE")) {
                if (std::strcmp(e, "legacy45") == 0) mode = 0.0f;
                else if (std::strcmp(e, "gate") == 0) mode = 1.0f;
                else if (std::strcmp(e, "coldstart") == 0) mode = 2.0f;
            }
            if (float* m = static_cast<float*>(device_->MapBuffer(sc_inject_cb_))) {
                m[0] = mode; m[1] = 0.0f; m[2] = 0.0f; m[3] = 0.0f;
                device_->UnmapBuffer(sc_inject_cb_);
            } else {
                device_->DestroyBuffer(sc_inject_cb_);
                sc_inject_cb_ = handles::INVALID_RESOURCE;
                return false;
            }
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[SCDDGI] inject mode=" << (mode < 0.5f ? "legacy45"
                    : (mode < 1.5f ? "gate" : "coldstart")) << std::endl;
        }
    }

    // A failed upload can leave mixed generations. Force a complete rebuild
    // before recording any subsequent dispatch, even on layout rollback.
    if (!BuildCardProbeAssignment(cards, generator.GetAllocationEpoch(), {origin.x, origin.y, origin.z},
                                  params.probe_count_x, params.probe_count_y, params.probe_spacing)) {
        InvalidateAssignment();
        return false;
    }
    {
        auto* mapped = static_cast<lumen::SurfaceCacheParams*>(device_->MapBuffer(sc_params_cb_));
        if (!mapped) { InvalidateAssignment(); return false; } // Never dispatch with unknown validity policy/size.
        lumen::SurfaceCacheParams params{};
        params.atlas_size = sc->GetAtlasSize();
        params.page_size = sc->GetPageSize();
        params.max_cards = generator.GetCardCount();
        params.lookup_count = sc->GetCardGenerator().GetLookupCount();
        const char* legacy = std::getenv("PRIMAL_SC_LEGACY_SURFACE");
        params._pad = device_->GetPlatform() == RHIPlatform::Vulkan &&
            legacy && std::strcmp(legacy, "1") == 0 ? 1u : 0u;
        *mapped = params;
        device_->UnmapBuffer(sc_params_cb_);
    }

    return true;
}

// ============================================================================
// CPU contribution builder.  A probe first selects the 4x4 radiance block
// nearest its projection on each card.  We keep only the top 3*N candidates
// by geometric weight, then run the relatively expensive card-rectangle
// segment test on that small set and retain N visible blocks.  This preserves
// the old 40B contribution ABI while making the radiance lookup spatial.
// ============================================================================

bool SCDDGIIntegrationModule::BuildCardProbeAssignment(
    const std::vector<lumen::SurfaceCacheCard>& cards, u32 epoch,
    math::v3 probeOrigin, u32 countX, u32 countY, float probeSpacing) {
    const u32 cardCount = static_cast<u32>(cards.size());
    const bool fixedSlots = fixed_slots_;
    const bool previousGrid = !assignment_cards_.empty() &&
        assignment_origin_.x == probeOrigin.x && assignment_origin_.y == probeOrigin.y &&
        assignment_origin_.z == probeOrigin.z;
    const bool sameLayout = previousGrid && assignment_epoch_ == epoch && assignment_cards_.size() == cards.size();
    if (sameLayout && pending_probe_rebuilds_.empty()) return true;
    const auto enabled = [fixedSlots](const char* key) {
        const char* value = std::getenv(key);
        return value ? std::strcmp(value, "1") == 0 : fixedSlots;
    };
    const bool exactCards = enabled("PRIMAL_SC_EXACT_CARD_CHANGES");
    const bool remapProjections = fixedSlots && exactCards && enabled("PRIMAL_SC_REMAP_PROJECTIONS");
    u32 budget = 192;
    if (const auto* value = std::getenv("PRIMAL_SC_DDGI_REBUILD_BUDGET")) {
        char* end = nullptr;
        const auto parsed = std::strtoul(value, &end, 10);
        if (*value && *value != '-' && !*end && parsed <= UINT32_MAX) budget = static_cast<u32>(parsed);
    }
    const bool budgeted = fixedSlots && previousGrid && budget;
    if (!budgeted) pending_probe_rebuilds_.clear();

    // 3× spacing (9m at 3m spacing) was too tight for interior scenes: probes
    // in one arcade never saw the sunlit nave floor or the opposite (directly
    // lit) wall, so shaded-side probes gathered only their own unlit local
    // cards and DDGI collapsed there. 6× spacing (min 24m) lets the dominant
    // distant emitters into the contribution set; the top-N weight cap keeps
    // the per-probe read budget unchanged.
    const float maxDist = ProjectionDistance(probeSpacing);

    const auto position = [&](u32 p) -> math::v3 {
        return {probeOrigin.x + float(p % countX) * probeSpacing,
                probeOrigin.y + float((p / countX) % countY) * probeSpacing,
                probeOrigin.z + float(p / (countX * countY)) * probeSpacing};
    };
    const u32 stride = exactCards ? 1u : kCardBlockSize;
    constexpr u32 invalidCard = ~0u;
    std::vector<u8> dirtyMask;
    std::vector<u32> relocated;
    std::vector<u8> matched;
    ProjectionBounds changes;
    bool reordered = false;
    if (previousGrid && !sameLayout && (!fixedSlots || budgeted)) {
        const auto sameProjection = [](const auto& a, const auto& b) {
            return a.mesh_instance_id == b.mesh_instance_id && a.axis_direction == b.axis_direction &&
                (a.resolution != 0) == (b.resolution != 0) &&
                a.center.x == b.center.x && a.center.y == b.center.y && a.center.z == b.center.z &&
                a.extent.x == b.extent.x && a.extent.y == b.extent.y && a.extent.z == b.extent.z;
        };
        const auto extent = std::max(cards.size(), assignment_cards_.size());
        for (size_t i = 0; i < extent; ++i) {
            if (i < cards.size() && i < assignment_cards_.size() &&
                sameProjection(cards[i], assignment_cards_[i])) continue;
            if (dirtyMask.empty()) dirtyMask.resize((extent + stride - 1) / stride);
            dirtyMask[i / stride] = 1;
        }
        if (dirtyMask.empty() && pending_probe_rebuilds_.empty()) {
            assignment_epoch_ = epoch;
            return true;
        }
        if (!dirtyMask.empty()) {
            // A shifted rectangle is unchanged geometrically. Pair it once
            // before computing bounds, even when an owner has multiple faces
            // with the same axis and several cards per face.
            if (remapProjections) {
                const auto key = [](const auto& c) {
                    return (u64(c.mesh_instance_id) << 32) | c.axis_direction;
                };
                std::unordered_multimap<u64, u32> byFace;
                for (u32 i = 0; i < assignment_cards_.size(); ++i)
                    if (dirtyMask[i]) byFace.emplace(key(assignment_cards_[i]), i);
                matched.resize(cardCount);
                relocated.resize(assignment_cards_.size(), invalidCard);
                for (u32 i = 0; i < cardCount; ++i) {
                    if (!dirtyMask[i]) continue;
                    auto [it, end] = byFace.equal_range(key(cards[i]));
                    while (it != end && !sameProjection(assignment_cards_[it->second], cards[i])) ++it;
                    if (it == end) continue;
                    relocated[it->second] = i;
                    matched[i] = 1;
                    byFace.erase(it);
                }
            }
            // Non-monotone permutations can change the winner of a weight
            // tie. Re-evaluate those layouts without expanding spatial bounds.
            u32 next = 0;
            for (u32 i = 0; i < assignment_cards_.size(); ++i) {
                const u32 now = !dirtyMask[i / stride] ? i : (relocated.empty() ? invalidCard : relocated[i]);
                if (now == invalidCard) changes.Include(assignment_cards_[i], maxDist);
                else {
                    reordered |= now < next;
                    next = now + 1;
                }
            }
            for (u32 i = 0; i < cardCount; ++i)
                if (dirtyMask[i / stride] && (matched.empty() || !matched[i])) changes.Include(cards[i], maxDist);
        }
    }
    const bool newLayout = !previousGrid || !dirtyMask.empty() || (fixedSlots && !budgeted);
    if (newLayout) {
        ++projection_revision_;
        dump_pending_frame_ = ~0u;
    }
    // Map once on the render thread. Jobs own disjoint 12-entry spans.
    std::vector<SCProbeContribRange> ranges(fixedSlots ? 0 : total_probes_);
    SCProbeContribRange* rowRanges = ranges.data();
    SCProbeCardContrib* rowEntries = nullptr;
    u32 contributionCount = 0;

    struct Candidate {
        SCProbeCardContrib contribution{};
        float weight = 0.0f;
        u32 card = 0;
        float target_x = 0.0f;
        float target_y = 0.0f;
        float target_z = 0.0f;
    };
    constexpr u32 kCandidateLimit = SC_MAX_CONTRIBS_PER_PROBE * 3u;
    // Keep the original card order for equal weights. Each consecutive
    // block bounds both projection targets and potential occluders.
    constexpr u32 blockSize = kCardBlockSize;
    std::vector<ProjectionBounds> blocks((cardCount + blockSize - 1) / blockSize);
    for (u32 c = 0; c < cardCount; ++c)
        blocks[c / blockSize].Include(cards[c], maxDist);

    const bool track = enabled("PRIMAL_SC_REUSE_PROBE_VISIBILITY") && (fixedSlots || !dirtyMask.empty());
    const bool reuse = track && !reordered && !dirtyMask.empty() && visibility_.size() == total_probes_;
    visibility_.resize(track ? total_probes_ : 0);
    const auto changed = [&](u32 card) {
        // Removed tail entries still invalidate cached occluders.
        return card >= cardCount || dirtyMask[exactCards ? card : card / blockSize] != 0;
    };
    std::vector<u32> changedCards;
    u32 unchangedPrefix = cardCount;
    const auto moved = std::count(matched.begin(), matched.end(), u8{1});
    ProjectionBounds additions;
    if (reuse) {
        for (u32 c = 0; c < cardCount; ++c) {
            if (!changed(c)) continue;
            unchangedPrefix = std::min(unchangedPrefix, c);
            if (!matched.empty() && matched[c]) continue;
            changedCards.push_back(c);
            if (exactCards) additions.Include(cards[c], maxDist);
        }
    }
    // Indexed by the previous frame. Never silently reinterpret a removed
    // blocker as a clear ray or as a different rectangle at its former index.
    const auto currentCard = [&](u32 before) {
        if (!changed(before)) return before;
        return before < relocated.size() ? relocated[before] : invalidCard;
    };

    // A moving suffix may contain winners. Reusing the final winners would
    // lose earlier replacements (including equal-weight ties). Checkpoint the
    // exact slot order *before* that suffix instead. Only shrink the boundary
    // while the layout lives. On shrink, a checkpoint with no winners
    // from the removed suffix is still exact: the final insertion into
    // the top slots would necessarily have survived in one of them.
    u32 stableEnd = 0;
    if (track && remapProjections) {
        const u32 first = static_cast<u32>(std::find(dirtyMask.begin(), dirtyMask.end(), u8{1}) - dirtyMask.begin());
        stableEnd = std::min(first, cardCount) / blockSize * blockSize;
        if (reuse && prefix_end_) stableEnd = std::min(stableEnd, prefix_end_);
    }
    if (!reuse || !stableEnd || !prefix_end_) {
        prefix_end_ = stableEnd;
        prefix_rankings_.clear();
        if (stableEnd) prefix_rankings_.resize(total_probes_);
    } else prefix_end_ = stableEnd;

    struct Batch {
        std::vector<SCProbeCardContrib> entries;
        u32 written{};
        u32 visible{}, backfill{}, reused{}, retested{}, full{}, retained{}, proven{};
    };

    constexpr float SH_C0   = 0.282095f;
    constexpr float SH_C1   = 0.488603f;
    constexpr float SH_C2_0 = 1.092548f;
    constexpr float SH_C2_1 = 0.315392f;
    constexpr float SH_C2_2 = 0.546274f;

    constexpr u32 probesPerBatch = 64;
    if (fixedSlots) {
        published_rows_.resize(total_probes_);
        rowRanges = static_cast<SCProbeContribRange*>(device_->MapBuffer(probe_contrib_range_buf_));
        if (!rowRanges) return false;
        rowEntries = static_cast<SCProbeCardContrib*>(device_->MapBuffer(flat_contrib_buf_));
        if (!rowEntries) {
            device_->UnmapBuffer(probe_contrib_range_buf_);
            return false;
        }
    }
    if (budgeted && !dirtyMask.empty()) {
        std::vector<u8> queued(total_probes_);
        for (u32 p : pending_probe_rebuilds_) queued[p] = 1;
        {
            cpu_stall_audit::Scope repair("render.sc_ddgi_repair");
            // Resolve all old IDs once. Each active block then needs one
            // lookup, without a mask check, division by stride or ray test.
            std::vector<u32> remapped(assignment_cards_.size());
            for (u32 i = 0; i < remapped.size(); ++i) remapped[i] = currentCard(i);
            for (u32 p = 0; p < total_probes_; ++p) {
                auto& row = published_rows_[p];
                if (!row.count) continue;
                const u32 start = p * SC_MAX_CONTRIBS_PER_PROBE;
                auto* slots = rowEntries + start;
                u32 kept = 0, visible = 0;
                for (u32 i = 0; i < row.count; ++i) {
                    const u32 block = slots[i].card_index;
                    const u32 card = remapped[block / SC_CARD_BLOCK_COUNT];
                    if (card == invalidCard) continue;
                    if (kept != i) slots[kept] = slots[i];
                    if (card != block / SC_CARD_BLOCK_COUNT)
                        slots[kept].card_index = card * SC_CARD_BLOCK_COUNT + block % SC_CARD_BLOCK_COUNT;
                    visible += i < row.visible;
                    ++kept;
                }
                if (kept != row.count) {
                    std::fill(slots + kept, slots + row.count, SCProbeCardContrib{});
                    row = {static_cast<u8>(kept), static_cast<u8>(visible)};
                    rowRanges[p] = {start, kept};
                    queued[p] = 1;
                }
            }
        }
        cpu_stall_audit::Scope queue("render.sc_ddgi_queue");
        // Compute each key once. Re-evaluation inside a comparator under
        // fast-math can contract one side differently for symmetric probes.
        // Nonnegative IEEE floats sort in bit order, with probe ID breaking ties.
        static_assert(std::numeric_limits<float>::is_iec559);
        std::vector<u64> ordered;
        ordered.reserve(total_probes_);
        for (u32 p = 0; p < total_probes_; ++p) {
            const auto pos = position(p);
            if (!queued[p] && !reordered && changes.OutsideSphere(pos, maxDist)) continue;
            const float x = pos.x - (changes.low[0] + changes.high[0]) * .5f;
            const float y = pos.y - (changes.low[1] + changes.high[1]) * .5f;
            const float z = pos.z - (changes.low[2] + changes.high[2]) * .5f;
            const u32 distance = std::bit_cast<u32>(x*x + y*y + z*z);
            ordered.push_back((u64(distance) << 32) | p);
        }
        std::sort(ordered.begin(), ordered.end());
        pending_probe_rebuilds_.resize(ordered.size());
        std::transform(ordered.begin(), ordered.end(), pending_probe_rebuilds_.begin(),
                       [](u64 key) { return static_cast<u32>(key); });
    }
    const u32 work = budgeted ? std::min(budget, static_cast<u32>(pending_probe_rebuilds_.size())) : total_probes_;
    const u32 count = (work + probesPerBatch - 1) / probesPerBatch;
    std::vector<Batch> batches(count);
    auto assign = [&](u32 probeIdx, std::vector<Candidate>& candidates, Batch& batch) {
        SCProbeContribRange range{fixedSlots ? probeIdx * SC_MAX_CONTRIBS_PER_PROBE :
                                static_cast<u32>(batch.entries.size()), 0};
        const auto probePos = position(probeIdx);

        candidates.clear();
        Candidate* weakest = nullptr;
        const math::v3 low{probePos.x - maxDist, probePos.y - maxDist, probePos.z - maxDist};
        const math::v3 high{probePos.x + maxDist, probePos.y + maxDist, probePos.z + maxDist};
        auto* trace = track ? &visibility_[probeIdx] : nullptr;
        const bool reuseTrace = reuse && trace->revision + 1 == projection_revision_;
        if (trace) trace->revision = projection_revision_;
        // Every eligible target and its entire visibility segment lie inside
        // this cube. Check both old and new rectangles, including removed cards.
        auto retainRow = [&] {
            if (fixedSlots) {
                const auto row = published_rows_[probeIdx];
                batch.visible += row.visible;
                batch.backfill += row.count - row.visible;
            } else {
                range.count = trace->entryCount;
                batch.entries.insert(batch.entries.end(), trace->entries, trace->entries + range.count);
                rowRanges[probeIdx] = range;
                batch.visible += trace->visible;
                batch.backfill += range.count - trace->visible;
            }
            ++batch.retained;
        };
        if (!fixedSlots && reuseTrace &&
            (changes.Outside(low, high) || (exactCards && changes.OutsideSphere(probePos, maxDist)))) {
            retainRow();
            return;
        }
        // Going from block to sparse changes must not admit a changed or
        // removed slot into the retained prefix. Every unchanged card after
        // it was previously rejected and the acceptance threshold only rises.
        const bool rankReuse = reuseTrace &&
            (trace->rankedCount == 0 ||
             *std::max_element(trace->ranked, trace->ranked + trace->rankedCount) < unchangedPrefix);
        const u32 priorCount = rankReuse ? trace->rankedCount : 0u;
        bool sameSlots = exactCards && rankReuse && trace->boundsValid;
        // If all winning slots precede the first change, no later rectangle
        // could have entered the old list: the last such insertion would have
        // survived. Moving rejected rectangles within that suffix cannot change
        // a tie or the monotonically increasing admission threshold.
        const auto retainVisibility = [&] {
            for (u32 i = 0; i < trace->count; ++i) {
                u32 blocker = trace->rays[i].blocker;
                if (blocker != invalidCard && currentCard(blocker) == invalidCard) return false;
            }
            if (moved) {
                for (u32 i = 0; i < trace->count; ++i) {
                    auto& blocker = trace->rays[i].blocker;
                    if (blocker != invalidCard) blocker = currentCard(blocker);
                }
            }
            retainRow();
            ++batch.proven;
            return true;
        };
        if (sameSlots && additions.OutsideSphere(probePos, maxDist) && retainVisibility()) return;
        auto* prefix = !rankReuse && stableEnd ? &prefix_rankings_[probeIdx] : nullptr;
        // Validate lazily, including probes skipped over multiple shrinks.
        if (prefix && prefix->count != invalidCard &&
            std::any_of(prefix->slots, prefix->slots + prefix->count, [stableEnd](u32 c) { return c >= stableEnd; }))
            prefix->count = invalidCard;
        const bool replay = prefix && prefix->count != invalidCard;
        const u32 skip = replay ? stableEnd - prefix->count : 0u;
        const u32 iterations = rankReuse ? priorCount + static_cast<u32>(changedCards.size()) : cardCount - skip;
        for (u32 ordinal = 0; ordinal < iterations; ++ordinal) {
            u32 c = ordinal;
            if (rankReuse) {
                c = ordinal < priorCount ? trace->ranked[ordinal] : changedCards[ordinal - priorCount];
            } else if (replay && ordinal < prefix->count) {
                c = prefix->slots[ordinal];
            } else {
                c += skip;
                if (prefix && !replay && c == stableEnd) {
                    prefix->count = static_cast<u32>(candidates.size());
                    for (u32 i = 0; i < prefix->count; ++i) prefix->slots[i] = candidates[i].card;
                }
                if (c % blockSize == 0 && blocks[c / blockSize].Outside(low, high)) {
                    ordinal += blockSize - 1;
                    continue;
                }
            }
            const auto& card = cards[c];
            if (card.resolution == 0) continue;

            const uint8_t axis = card.axis_direction & 0xFF;
            const uint8_t dir  = (card.axis_direction >> 8) & 0xFF;
            if (axis > 2) continue;

            // Every block lies on this plane, so its facing is independent of
            // the chosen block. Keep the exact angular cutoff below.
            const float side = axis == 0 ? probePos.x - card.center.x :
                               axis == 1 ? probePos.y - card.center.y : probePos.z - card.center.z;
            if (dir ? side <= 0.0f : side >= 0.0f) continue;

            // Project the probe onto the card plane in the two tangential
            // axes.  The clamped projection selects the spatially nearest
            // block, while the block center supplies the actual direction and
            // distance used by the solid-angle estimate.
            float extentU = 0.0f, extentV = 0.0f;
            float relativeU = 0.0f, relativeV = 0.0f;
            if (axis == 0) {
                extentU = card.extent.y; extentV = card.extent.z;
                relativeU = probePos.y - card.center.y;
                relativeV = probePos.z - card.center.z;
            } else if (axis == 1) {
                extentU = card.extent.x; extentV = card.extent.z;
                relativeU = probePos.x - card.center.x;
                relativeV = probePos.z - card.center.z;
            } else {
                extentU = card.extent.x; extentV = card.extent.y;
                relativeU = probePos.x - card.center.x;
                relativeV = probePos.y - card.center.y;
            }
            if (extentU <= 1e-4f || extentV <= 1e-4f) continue;

            const float u = std::clamp(relativeU / (2.0f * extentU) + 0.5f,
                                       0.0f, 0.999999f);
            const float v = std::clamp(relativeV / (2.0f * extentV) + 0.5f,
                                       0.0f, 0.999999f);
            const u32 blockX = std::min<u32>(SC_CARD_BLOCK_GRID - 1u,
                                              static_cast<u32>(u * SC_CARD_BLOCK_GRID));
            const u32 blockY = std::min<u32>(SC_CARD_BLOCK_GRID - 1u,
                                              static_cast<u32>(v * SC_CARD_BLOCK_GRID));
            const u32 blockIndex = blockY * SC_CARD_BLOCK_GRID + blockX;
            const float blockU = ((static_cast<float>(blockX) + 0.5f) /
                                  static_cast<float>(SC_CARD_BLOCK_GRID) - 0.5f) *
                                 (2.0f * extentU);
            const float blockV = ((static_cast<float>(blockY) + 0.5f) /
                                  static_cast<float>(SC_CARD_BLOCK_GRID) - 0.5f) *
                                 (2.0f * extentV);

            float targetX = card.center.x;
            float targetY = card.center.y;
            float targetZ = card.center.z;
            if (axis == 0) { targetY += blockU; targetZ += blockV; }
            else if (axis == 1) { targetX += blockU; targetZ += blockV; }
            else { targetX += blockU; targetY += blockV; }

            const float dx = targetX - probePos.x;
            const float dy = targetY - probePos.y;
            const float dz = targetZ - probePos.z;
            const float dist2 = dx * dx + dy * dy + dz * dz;
            if (dist2 > maxDist * maxDist) continue;

            const float dist = std::sqrt(dist2);
            if (dist < 0.01f) continue;
            const float invDist = 1.0f / dist;
            const float dirX = dx * invDist, dirY = dy * invDist, dirZ = dz * invDist;

            const float normalSign = dir ? 1.0f : -1.0f;
            float normalX = 0.0f, normalY = 0.0f, normalZ = 0.0f;
            if (axis == 0) normalX = normalSign;
            else if (axis == 1) normalY = normalSign;
            else normalZ = normalSign;

            const float NdotL = -(normalX * dirX + normalY * dirY + normalZ * dirZ);
            if (NdotL < 0.01f) continue;

            const float cardArea = 4.0f * extentU * extentV;
            if (cardArea < 0.001f) continue;

            // One spatial block represents this card in the fixed 12-entry
            // probe budget. Keep the card's previous solid-angle energy here;
            // dividing by 16 would silently reduce SC transport by 16x just
            // because its radiance representation became spatially richer.
            const float solidAngle = cardArea / (dist2 + 1.0f);
            // 2026-09-05 物理化归一化（修"GI 平了"）：辐射度投影本形
            // C_j = Σ Ω_i·L_i·Y_j(dir_i)——不带 4π（Y0 基已归一化；旧
            // ×FOUR_PI 在 Ω 过冲时把近距探针的原始 L0 放大 ~1000×，
            // 迫使 shader 侧用平顶门压平，牺牲全部空间对比）。Ω 物理封顶
            // π：探针位于卡片包围盒内时 area/(d²+1) 可非物理地超 4π。
            // NdotL 保留——掠射角下卡片有效投影面积收缩。
            const float solidAngleCapped = std::min(solidAngle, 3.14159265f);
            const float totalWeight = solidAngleCapped * NdotL;
            if (candidates.size() == kCandidateLimit) {
                if (!weakest)
                    weakest = &*std::min_element(candidates.begin(), candidates.end(),
                        [](const Candidate& a, const Candidate& b) { return a.weight < b.weight; });
                if (!(totalWeight > weakest->weight)) continue;
            }

            // Full L0-L2 basis, signs/order matching DDGIUpdateIrradiance's
            // projection (band 6 is the C2_1 zonal term; x/y L1 and yz/xz L2
            // carry the minus signs).
            const float basis[9] = {
                SH_C0,
                -SH_C1 * dirY,
                 SH_C1 * dirZ,
                -SH_C1 * dirX,
                 SH_C2_0 * dirY * dirX,
                -SH_C2_0 * dirY * dirZ,
                 SH_C2_1 * (3.0f * dirZ * dirZ - 1.0f),
                -SH_C2_0 * dirX * dirZ,
                 SH_C2_2 * (dirX * dirX - dirY * dirY)};

            SCProbeCardContrib contrib;
            contrib.card_index = c * SC_CARD_BLOCK_COUNT + blockIndex;
            for (int i = 0; i < 9; ++i) contrib.sh_weights[i] = totalWeight * basis[i];

            if (ordinal >= priorCount) sameSlots = false;
            Candidate candidate;
            candidate.contribution = contrib;
            candidate.weight = totalWeight;
            candidate.card = c;
            candidate.target_x = targetX;
            candidate.target_y = targetY;
            candidate.target_z = targetZ;
            if (candidates.size() < kCandidateLimit) {
                candidates.push_back(candidate);
            } else {
                *weakest = candidate;
                weakest = nullptr;
            }
        }

        // Matching pre-sort slots reproduce all ties. A clear segment cannot
        // gain a blocker outside its bounds and an unchanged blocker suffices
        // even if a nearer one appears. Otherwise rerun ordinary selection.
        constexpr u32 clear = ~0u;
        if (sameSlots && candidates.size() == priorCount &&
            additions.Outside(trace->clearLow, trace->clearHigh) && retainVisibility()) return;
        // An unchanged prefix ends at its last retained insertion. All
        // subsequent unchanged rejected cards still fail the increasing
        // minimum weight. Preserve slot order for equal-weight sort ties.
        if (trace) {
            trace->boundsValid = exactCards;
            if (exactCards) trace->clearLow = trace->clearHigh = probePos;
            trace->rankedCount = static_cast<u32>(candidates.size());
            for (u32 i = 0; i < trace->rankedCount; ++i) trace->ranked[i] = candidates[i].card;
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& z) { return a.weight > z.weight; });

        // Test only the top weighted candidates.  Every blocker is an
        // axis-aligned card rectangle; intersections at either endpoint are
        // ignored so the target card (and a probe starting on a card) cannot
        // self-occlude.  This is O(topCandidates * cardCount), instead of
        // doing a visibility walk for every probe/card pair.
        auto firstBlocker = [&](const Candidate& candidate, bool changedOnly) -> u32 {
            // Cards are conservative boxes and often overlap at the target
            // mesh. Ignore the final 2% of the segment so sibling faces at
            // the destination are not mistaken for intervening occluders.
            constexpr float kEndpointEpsilon = 2e-2f;
            const float sx = candidate.target_x - probePos.x;
            const float sy = candidate.target_y - probePos.y;
            const float sz = candidate.target_z - probePos.z;
            const float segmentLength2 = sx * sx + sy * sy + sz * sz;
            if (segmentLength2 <= 1e-8f) return clear;

            const math::v3 start{std::min(probePos.x, candidate.target_x), std::min(probePos.y, candidate.target_y),
                                 std::min(probePos.z, candidate.target_z)};
            const math::v3 end{std::max(probePos.x, candidate.target_x), std::max(probePos.y, candidate.target_y),
                               std::max(probePos.z, candidate.target_z)};
            if (changedOnly && exactCards && additions.Outside(start, end)) return clear;
            const u32 count = changedOnly ? static_cast<u32>(changedCards.size()) : cardCount;
            for (u32 i = 0; i < count; ++i) {
                const u32 blockerIndex = changedOnly ? changedCards[i] : i;
                // Sparse ordinals are not consecutive card indices. Jumping
                // 16 slots here could skip a changed blocker in a later block.
                if ((!changedOnly || !exactCards) && blockerIndex % blockSize == 0 &&
                    blocks[blockerIndex / blockSize].Outside(start, end)) {
                    i += blockSize - 1;
                    continue;
                }
                if (blockerIndex == candidate.card) continue;
                const auto& blocker = cards[blockerIndex];
                if (blocker.resolution == 0) continue;
                const uint8_t blockerAxis = blocker.axis_direction & 0xFF;
                if (blockerAxis > 2) continue;

                const float segmentAxis = blockerAxis == 0 ? sx :
                                          (blockerAxis == 1 ? sy : sz);
                if (std::abs(segmentAxis) <= 1e-6f) continue;
                const float probeAxis = blockerAxis == 0 ? probePos.x :
                                        (blockerAxis == 1 ? probePos.y : probePos.z);
                const float blockerPlane = blockerAxis == 0 ? blocker.center.x :
                                           (blockerAxis == 1 ? blocker.center.y : blocker.center.z);
                const float t = (blockerPlane - probeAxis) / segmentAxis;
                if (t <= kEndpointEpsilon || t >= 1.0f - kEndpointEpsilon) continue;

                const float hitX = probePos.x + sx * t;
                const float hitY = probePos.y + sy * t;
                const float hitZ = probePos.z + sz * t;
                float du = 0.0f, dv = 0.0f;
                float extentU = 0.0f, extentV = 0.0f;
                if (blockerAxis == 0) {
                    du = hitY - blocker.center.y; dv = hitZ - blocker.center.z;
                    extentU = blocker.extent.y; extentV = blocker.extent.z;
                } else if (blockerAxis == 1) {
                    du = hitX - blocker.center.x; dv = hitZ - blocker.center.z;
                    extentU = blocker.extent.x; extentV = blocker.extent.z;
                } else {
                    du = hitX - blocker.center.x; dv = hitY - blocker.center.y;
                    extentU = blocker.extent.x; extentV = blocker.extent.y;
                }
                constexpr float kRectangleEpsilon = 1e-3f;
                if (std::abs(du) <= extentU + kRectangleEpsilon &&
                    std::abs(dv) <= extentV + kRectangleEpsilon)
                    return blockerIndex;
            }
            return clear;
        };

        // Projection, candidate replacement, sorting and SH arithmetic above
        // remain in their original order. Reuse only a geometrically identical
        // segment (fixed probe, same ordered card rectangle and radiance block).
        const u32 previous = reuseTrace ? trace->count : 0;
        if (trace) trace->count = 0;
        auto isOccluded = [&](const Candidate& candidate) {
            const auto target = candidate.contribution.card_index;
            const u32 index = trace ? trace->count++ : 0;
            if (index < previous &&
                currentCard(trace->rays[index].target / SC_CARD_BLOCK_COUNT) == candidate.card &&
                trace->rays[index].target % SC_CARD_BLOCK_COUNT == target % SC_CARD_BLOCK_COUNT) {
                trace->rays[index].target = target;
                auto& blocker = trace->rays[index].blocker;
                if (blocker == clear) {
                    ++batch.retested;
                    blocker = firstBlocker(candidate, true);
                    return blocker != clear;
                }
                if (const u32 now = currentCard(blocker); now != invalidCard) {
                    blocker = now;
                    ++batch.reused;
                    return true;
                }
            }
            ++batch.full;
            const auto blocker = firstBlocker(candidate, false);
            if (trace) trace->rays[index] = {target, blocker};
            return blocker != clear;
        };

        // Visible blocks always win the fixed probe budget.  Card rectangles
        // are deliberately conservative, though, so treating their CPU test
        // as a binary truth left many probes with only 4-5 contributors and
        // collapsed real SC transport.  If visibility cannot fill the budget,
        // backfill the best occluded candidates at a strongly reduced weight.
        // This keeps visibility meaningful without turning conservative card
        // overlap into false black occlusion.
        // Keep the first blocked candidates in weight order. Backfill never
        // needs more than a probe budget and must not repeat the blocker scan.
        SCProbeCardContrib selected[SC_MAX_CONTRIBS_PER_PROBE];
        const Candidate* blocked[SC_MAX_CONTRIBS_PER_PROBE];
        u32 blockedCount = 0;
        for (const Candidate& candidate : candidates) {
            if (range.count == SC_MAX_CONTRIBS_PER_PROBE) break;
            if (isOccluded(candidate)) {
                if (blockedCount < SC_MAX_CONTRIBS_PER_PROBE) blocked[blockedCount++] = &candidate;
                continue;
            }
            if (exactCards && trace) {
                auto& lo = trace->clearLow;
                auto& hi = trace->clearHigh;
                lo = {std::min(lo.x, candidate.target_x), std::min(lo.y, candidate.target_y),
                      std::min(lo.z, candidate.target_z)};
                hi = {std::max(hi.x, candidate.target_x), std::max(hi.y, candidate.target_y),
                      std::max(hi.z, candidate.target_z)};
            }
            selected[range.count++] = candidate.contribution;
            ++batch.visible;
        }
        const u32 visible = range.count;
        constexpr float kOccludedBackfillWeight = 0.15f;
        for (u32 i = 0; i < blockedCount && range.count < SC_MAX_CONTRIBS_PER_PROBE; ++i) {
            SCProbeCardContrib attenuated = blocked[i]->contribution;
            for (float& shWeight : attenuated.sh_weights)
                shWeight *= kOccludedBackfillWeight;
            selected[range.count++] = attenuated;
            ++batch.backfill;
        }
        if (fixedSlots) {
            // Only the active prefix is read. A shrinking or empty row must
            // publish its new count, without shifting any subsequent probe.
            rowRanges[probeIdx] = range;
            std::copy_n(selected, range.count, rowEntries + range.start);
            std::fill(rowEntries + range.start + range.count,
                      rowEntries + range.start + SC_MAX_CONTRIBS_PER_PROBE, SCProbeCardContrib{});
            published_rows_[probeIdx] = {static_cast<u8>(range.count), static_cast<u8>(visible)};
            batch.written += range.count;
        } else {
            batch.entries.insert(batch.entries.end(), selected, selected + range.count);
            rowRanges[probeIdx] = range;
            if (trace) {
                trace->visible = visible;
                trace->entryCount = range.count;
                std::copy_n(selected, range.count, trace->entries);
            }
        }
    };

    // Wait for every writer before flushing mapped memory or publishing
    // the fallback's batch prefixes, regardless of scheduling order.
    auto build = [&](u32 index) {
        std::vector<Candidate> candidates;
        candidates.reserve(kCandidateLimit);
        const u32 stop = std::min(work, (index + 1) * probesPerBatch);
        if (!fixedSlots)
            batches[index].entries.reserve((stop - index * probesPerBatch) * SC_MAX_CONTRIBS_PER_PROBE);
        for (u32 p = index * probesPerBatch; p < stop; ++p)
            assign(budgeted ? pending_probe_rebuilds_[p] : p, candidates, batches[index]);
    };
    bool success = true;
    using jobsystem::JobSystem;
    static const bool cooperative = [] {
        const char* value = std::getenv("PRIMAL_SC_ASSIGN_P0");
        return !value || std::strcmp(value, "1") == 0;
    }();
    if (count > 1 && JobSystem::IsRunning() && JobSystem::GetWorkerCount()) {
        if (fixedSlots && cooperative) {
            success = SCProbeBatchGroup::Run(assignment_helpers_, count, JobSystem::GetWorkerCount(), build);
        } else {
            const auto jobs = JobSystem::ParallelFor(count, build);
            JobSystem::Wait(jobs);
            success = jobs.IsValid() && !jobs.HasFailed();
        }
    } else {
        for (u32 i = 0; i < count; ++i) build(i);
    }
    if (fixedSlots) {
        device_->UnmapBuffer(flat_contrib_buf_);
        device_->UnmapBuffer(probe_contrib_range_buf_);
    }
    if (!success) return false;
    if (budgeted)
        pending_probe_rebuilds_.erase(pending_probe_rebuilds_.begin(), pending_probe_rebuilds_.begin() + work);
    u32 written = 0;
    u64 visibleContributionCount = 0;
    u64 occludedBackfillCount = 0;
    u64 reused = 0, retested = 0, full = 0, retained = 0, proven = 0;
    for (u32 i = 0; i < count; ++i) {
        const auto& batch = batches[i];
        if (fixedSlots) {
            written += batch.written;
            contributionCount += batch.visible + batch.backfill;
        } else {
            const u32 stop = std::min(total_probes_, (i + 1) * probesPerBatch);
            for (u32 p = i * probesPerBatch; p < stop; ++p)
                ranges[p].start += contributionCount;
            contributionCount += static_cast<u32>(batch.entries.size());
        }
        visibleContributionCount += batch.visible;
        occludedBackfillCount += batch.backfill;
        reused += batch.reused;
        retested += batch.retested;
        full += batch.full;
        retained += batch.retained;
        proven += batch.proven;
    }

    if (!fixedSlots) {
        auto* mapped = static_cast<SCProbeContribRange*>(device_->MapBuffer(probe_contrib_range_buf_));
        if (!mapped) return false;
        memcpy(mapped, ranges.data(), ranges.size() * sizeof(SCProbeContribRange));
        device_->UnmapBuffer(probe_contrib_range_buf_);
    }
    if (!fixedSlots && contributionCount) {
        auto* mapped = static_cast<SCProbeCardContrib*>(device_->MapBuffer(flat_contrib_buf_));
        if (!mapped) return false;
        // The batch prefix offsets already describe the final GPU order.
        for (const auto& batch : batches) {
            if (batch.entries.empty()) continue;
            memcpy(mapped, batch.entries.data(), batch.entries.size() * sizeof(SCProbeCardContrib));
            mapped += batch.entries.size();
        }
        device_->UnmapBuffer(flat_contrib_buf_);
    }
    static const bool audit = [] {
        const auto enabled = [](const char* name) {
            const char* value = std::getenv(name);
            return value && *value && std::strcmp(value, "0") != 0;
        };
        return enabled("PRIMAL_P0_STATS") || enabled("PRIMAL_CPU_STALL_AUDIT") ||
               enabled("PRIMAL_FRAME_TIMING") || enabled("PRIMAL_DDGI_HISTORY_CPU_AUDIT") ||
               enabled("SC_DUMP_CARDS") || enabled("LUMEN_COMPARE_DIR");
    }();
    if (!fixedSlots || !cooperative || audit) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[SC→DDGI] Card→Probe assignment built: " << cardCount << " cards, "
                  << total_probes_ << " probes, " << contributionCount << " contributions (visible="
                  << visibleContributionCount << ", occluded-backfill=" << occludedBackfillCount
                  << ", attenuation=0.15) reused=" << reused << " retested=" << retested
                  << " full=" << full << " retained_probes=" << retained
                  << " proven_rows=" << proven << " exact_cards=" << exactCards << " retest_cards=" << changedCards.size()
                  << " moved_cards=" << moved
                  << " prefix_cards=" << stableEnd
                  << " stride=" << (fixedSlots ? SC_MAX_CONTRIBS_PER_PROBE : 0)
                  << " written=" << (fixedSlots ? written : contributionCount)
                  << " pending=" << pending_probe_rebuilds_.size() << std::endl;
    }
    if (!sameLayout) assignment_cards_ = cards;
    assignment_origin_ = probeOrigin;
    assignment_epoch_ = epoch;
    return true;
}

// ============================================================================
// AddPass — CardRadianceAvg → barrier → ProbeIrradianceFromCards.
// RG setup mirrors the proven test orchestration: read deps on the SC atlas
// AND both DDGI irradiance handles so the RenderGraph orders this pass after
// DDGI's own irradiance update (both write irradiance_buffers_; without the
// edges the two passes can overlap and hang Apple Silicon).
// ============================================================================

void SCDDGIIntegrationModule::AddPass(rendergraph::RenderGraph& graph, const SCDDGIInputs& inputs) {
    if (!inputs.sc_lighting_rg.IsValid() || !inputs.ddgi_pass || !inputs.surface_cache_pass) return;
    if (card_radiance_pipeline_ == handles::INVALID_PIPELINE ||
        probe_irradiance_pipeline_ == handles::INVALID_PIPELINE) return;

    static const bool traceOnce = [] {
        if (std::getenv("SC_DUMP_CARDS")) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[SCDDGI] AddPass active (dump enabled)" << std::endl;
            return true;
        }
        return false;
    }();
    (void)traceOnce;

    struct PassData {};
    // The measured surface inputs participate in the same RG
    // identity as their real capture/LightEval producers, including layouts.
    rendergraph::RGResourceHandle albedoRG{}, depthRG{};
    if (UsesSurfaceValidity(device_->GetPlatform())) {
        albedoRG = graph.ImportResource("SCDDGI_SurfaceAlbedo", inputs.surface_cache_pass->GetAlbedoAtlas());
        depthRG = graph.ImportResource("SCDDGI_SurfaceDepth", inputs.surface_cache_pass->GetDepthAtlas());
    }

    graph.AddPass<PassData>("SC_DDGI_Integration",
        rendergraph::RGPassType::Compute,
        rendergraph::RGPassCategory::Lighting,
        [scRG = inputs.sc_lighting_rg,
         irrRG = inputs.ddgi_irradiance,
         irrHistRG = inputs.ddgi_irradiance_hist, albedoRG, depthRG](PassData&, rendergraph::RenderGraphBuilder& builder) {
            if (scRG.IsValid())
                builder.Read(scRG, ResourceState::ShaderResource);
            if (albedoRG.IsValid()) builder.Read(albedoRG, ResourceState::ShaderResource);
            if (depthRG.IsValid()) builder.Read(depthRG, ResourceState::ShaderResource);
            // Ordering guard: DDGI's update writes these buffers first; this
            // pass read+modifies them (bypasses RG via direct buffer access),
            // and DDGIGIGather reads the result afterwards.
            if (irrRG.IsValid())
                builder.Read(irrRG, ResourceState::ShaderResource);
            if (irrHistRG.IsValid())
                builder.Read(irrHistRG, ResourceState::ShaderResource);
            builder.SideEffect();
        },
        [this, inputs](const PassData&, rendergraph::RenderGraphContext& context) {
            auto cmd = context.cmdBuffer;
            if (!cmd) return;

            auto* ddgi = inputs.ddgi_pass;
            auto* sc = inputs.surface_cache_pass;

            const u32 cardCount = sc->GetCardGenerator().GetCardCount();
            if (cardCount == 0) {
                InvalidateAssignment();
                return;
            }
            static const bool incremental = [] {
                const char* value = std::getenv("PRIMAL_SC_DDGI_INCREMENTAL");
                return !value || std::strcmp(value, "1") == 0;
            }();
            const bool fixedSlots = incremental && inputs.synchronous_frame &&
                                    device_->GetPlatform() == RHIPlatform::Vulkan;
            if (!EnsureResources(ddgi, sc, fixedSlots)) {
                context.Fail();
                return;
            }

            if (fixedSlots)
                cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
                                   AccessFlag::HostWrite, AccessFlag::ShaderRead | AccessFlag::UniformRead);

            // SC_DUMP_CARDS=1 — deferred print of the previous dump's copy.
            if (dump_pending_frame_ != 0xFFFFFFFFu &&
                inputs.frame_index > dump_pending_frame_ + 3u) {
                if (auto* rad = static_cast<const float*>(
                        device_->MapBuffer(card_radiance_staging_))) {
                    const auto& cards = sc->GetCardGenerator().GetCards();
                    const u32 n = dump_card_count_ * SC_CARD_BLOCK_COUNT;
                    std::vector<u32> order(n);
                    for (u32 i = 0; i < n; ++i) order[i] = i;
                    auto lum = [&](u32 i) {
                        return 0.2126f * rad[i * 4 + 0] +
                               0.7152f * rad[i * 4 + 1] +
                               0.0722f * rad[i * 4 + 2];
                    };
                    std::sort(order.begin(), order.end(),
                              [&](u32 a, u32 b) { return lum(a) > lum(b); });
                    u32 litCount = 0;
                    for (u32 i = 0; i < n; ++i) litCount += (lum(i) > 0.05f) ? 1 : 0;
                    // Spread diagnostics: percentiles over lit cards show
                    // whether the field carries sun/shade contrast or has
                    // collapsed to a flat plateau.
                    {
                        std::vector<float> lums;
                        lums.reserve(litCount);
                        for (u32 i = 0; i < n; ++i)
                            if (lum(i) > 0.05f) lums.push_back(lum(i));
                        if (!lums.empty()) {
                            std::sort(lums.begin(), lums.end());
                            auto pct = [&](float p) {
                                return lums[std::min(lums.size() - 1,
                                                     (size_t)(p * (lums.size() - 1)))];
                            };
                            PRIMAL_LOG_STREAM(Error, "Render") << "  spread: p10=" << pct(0.10f)
                                      << " p50=" << pct(0.50f)
                                      << " p90=" << pct(0.90f)
                                      << " max=" << lums.back() << std::endl;
                        }
                    }
                    PRIMAL_LOG_STREAM(Error, "Render") << "[SC_CARDS] frame=" << dump_pending_frame_
                              << " blocks=" << n << " lit(lum>0.05)=" << litCount
                              << " — top 24 by radiance:" << std::endl;
                    for (u32 k = 0; k < n && k < 24; ++k) {
                        const u32 i = order[k];
                        const u32 cardIndex = i / SC_CARD_BLOCK_COUNT;
                        const u32 blockIndex = i % SC_CARD_BLOCK_COUNT;
                        const auto& c = cards[cardIndex];
                        PRIMAL_LOG_STREAM(Error, "Render") << "  #" << k << " card=" << cardIndex
                                  << " block=" << blockIndex
                                  << " center=(" << (int)c.center.x << "," << (int)c.center.y
                                  << "," << (int)c.center.z << ")"
                                  << " axis=" << (c.axis_direction & 0xFF)
                                  << " rgb=(" << rad[i * 4 + 0] << "," << rad[i * 4 + 1]
                                  << "," << rad[i * 4 + 2] << ")"
                                  << " cov=" << rad[i * 4 + 3] << std::endl;
                    }
                    device_->UnmapBuffer(card_radiance_staging_);
                }
                // TEMP: direct map of the live card radiance buffer (staging
                // copy above can lag / hit uninitialized heap on frame 0).
                if (auto* rad = static_cast<const float*>(
                        device_->MapBuffer(card_radiance_buf_))) {
                    u32 n2 = dump_card_count_ * SC_CARD_BLOCK_COUNT;
                    std::vector<float> lums2;
                    lums2.reserve(n2);
                    for (u32 i = 0; i < n2; ++i) {
                        float l = 0.2126f*rad[i*4+0] + 0.7152f*rad[i*4+1] + 0.0722f*rad[i*4+2];
                        if (!std::isnan(l)) lums2.push_back(l);
                    }
                    if (!lums2.empty()) {
                        std::sort(lums2.begin(), lums2.end());
                        PRIMAL_LOG_STREAM(Error, "Render") << "  [live] cards lit(p50>0.05)="
                                  << std::count_if(lums2.begin(), lums2.end(),
                                                   [](float v){ return v > 0.05f; })
                                  << "/" << n2
                                  << " p50=" << lums2[lums2.size()/2]
                                  << " p90=" << lums2[(lums2.size()*9)/10]
                                  << " max=" << lums2.back() << std::endl;
                    }
                    device_->UnmapBuffer(card_radiance_buf_);
                }

                // Probe L0 series (same dump frame): luminance percentiles +
                // NaN/Inf count. Decaying p50 here while cards hold steady
                // localizes an energy drain to the probe update path.
                if (ddgi_irr_staging_ != handles::INVALID_RESOURCE && dump_probe_count_ > 0) {
                    if (auto* irr = static_cast<const float*>(
                            device_->MapBuffer(ddgi_irr_staging_))) {
                        std::vector<float> l0;
                        std::vector<float> l1;
                        l0.reserve(dump_probe_count_);
                        l1.reserve(dump_probe_count_);
                        u32 badCount = 0;
                        for (u32 p = 0; p < dump_probe_count_; ++p) {
                            const float* c0 = irr + (size_t)p * 36;
                            bool bad = false;
                            for (int k = 0; k < 3; ++k)
                                if (std::isnan(c0[k]) || std::isinf(c0[k])) bad = true;
                            if (bad) { ++badCount; continue; }
                            l0.push_back(0.2126f * c0[0] + 0.7152f * c0[1] +
                                         0.0722f * c0[2]);
                            // L1 方向能量（band1-3 幅度均值）——场角向特征标定量。
                            float l1m = 0.0f;
                            for (int b = 1; b <= 3; ++b) {
                                const float* bb = irr + (size_t)p * 36 + b * 4;
                                l1m += std::sqrt(bb[0]*bb[0] + bb[1]*bb[1] + bb[2]*bb[2]);
                            }
                            l1.push_back(l1m / 3.0f);
                        }
                        if (!l0.empty()) {
                            std::sort(l0.begin(), l0.end());
                            std::sort(l1.begin(), l1.end());
                            auto pct1 = [&](float q) {
                                return l1[std::min(l1.size() - 1,
                                                   (size_t)(q * (l1.size() - 1)))];
                            };
                            auto pct = [&](float q) {
                                return l0[std::min(l0.size() - 1,
                                                   (size_t)(q * (l0.size() - 1)))];
                            };
                            PRIMAL_LOG_STREAM(Error, "Render") << "  probes: n=" << l0.size()
                                      << " nan=" << badCount
                                      << " L0lum p10=" << pct(0.10f)
                                      << " p50=" << pct(0.50f)
                                      << " p90=" << pct(0.90f)
                                      << " max=" << l0.back()
                                      << " | L1mag p10=" << pct1(0.10f)
                                      << " p50=" << pct1(0.50f)
                                      << " p90=" << pct1(0.90f) << std::endl;

                            // Full-SH evaluation at the 6 axis normals: a
                            // healthy L0 with oversized L1/L2 can still clamp
                            // to zero after eval (this is what gather/final
                            // pixels actually receive). Buffer layout: 9
                            // consecutive vec3 bands per probe (36 floats).
                            static const math::v3 axes[6] = {
                                {1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
                            std::vector<float> evals;
                            evals.reserve(l0.size());
                            for (u32 p = 0; p < dump_probe_count_; ++p) {
                                const float* sh = irr + (size_t)p * 36;
                                bool bad = false;
                                for (int k = 0; k < 27 && !bad; ++k)
                                    if (std::isnan(sh[k]) || std::isinf(sh[k])) bad = true;
                                if (bad) continue;
                                auto band = [&](int i) -> math::v3 {
                                    return {sh[i * 3], sh[i * 3 + 1], sh[i * 3 + 2]};
                                };
                                float worst = 1e30f;
                                float best = -1e30f;
                                for (int a = 0; a < 6; ++a) {
                                    const math::v3 N = axes[a];
                                    math::v3 e = band(0) * 0.282095f
                                        + band(1) * (-0.488603f * N.y)
                                        + band(2) * (0.488603f * N.z)
                                        + band(3) * (-0.488603f * N.x)
                                        + band(4) * (1.092548f * N.y * N.x)
                                        + band(5) * (-1.092548f * N.y * N.z)
                                        + band(6) * (0.315392f * (3.0f * N.z * N.z - 1.0f))
                                        + band(7) * (-1.092548f * N.x * N.z)
                                        + band(8) * (0.546274f * (N.x * N.x - N.y * N.y));
                                    worst = std::min(worst, 0.2126f * e.x +
                                                     0.7152f * e.y + 0.0722f * e.z);
                                    best = std::max(best, 0.2126f * e.x +
                                                    0.7152f * e.y + 0.0722f * e.z);
                                }
                                evals.push_back(worst);
                            }
                            if (!evals.empty()) {
                                std::sort(evals.begin(), evals.end());
                                size_t mid = evals.size() / 2;
                                PRIMAL_LOG_STREAM(Error, "Render") << "  SHeval(worst axis) p10="
                                          << evals[evals.size() / 10]
                                          << " p50=" << evals[mid]
                                          << " p90=" << evals[evals.size() - 1 - evals.size() / 10]
                                          << std::endl;
                                // TEMP: max OVER axes (positive lobe ceiling) —
                                // huge values here = spikes gather feeds pixels.
                                float maxOverAll = -1e30f;
                                for (float v : evals) maxOverAll = std::max(maxOverAll, v);
                                PRIMAL_LOG_STREAM(Error, "Render") << "  SHeval(axis-max top) p50="
                                          << evals[mid] << " max=" << maxOverAll
                                          << std::endl;
                            }
                        } else {
                            PRIMAL_LOG_STREAM(Error, "Render") << "  probes: ALL " << badCount << " NaN/Inf" << std::endl;
                        }
                        device_->UnmapBuffer(ddgi_irr_staging_);
                    }

                    // TEMP diagnosis: SC shadow visibility samples (was the
                    // SC direct light unshadowed on Metal?).
                    {
                        const u32 asz = sc->GetAtlasSize();
                        if (asz > 0) {
                            u32 idx = (asz / 2) * asz + (asz / 2);
                            PRIMAL_LOG_STREAM(Error, "Render") << "  scShadowVis: pipelineReady="
                                      << sc->DebugShadowPipelineReady()
                                      << " center=" << sc->DebugShadowVisibilityAt(idx)
                                      << " texel0=" << sc->DebugShadowVisibilityAt(0)
                                      << " last=" << sc->DebugShadowVisibilityAt(asz * asz - 1)
                                      << std::endl;
                        }
                    }

                    // TEMP diagnosis: direct map of the (Dynamic/shared) ray
                    // buffer — hit/miss split + radiance & distance percentiles.
                    if (ddgi->GetRayDataBuffer() != handles::INVALID_RESOURCE) {
                        if (auto* rays = static_cast<const float*>(
                                device_->MapBuffer(ddgi->GetRayDataBuffer()))) {
                            const u64 rpp = 64u;
                            const u64 nRays = (u64)dump_probe_count_ * rpp;
                            u64 miss = 0, hit = 0, nanCount = 0;
                            std::vector<float> hitLum, hitDist;
                            std::vector<float> d0v, d1v;
                            for (u64 r = 0; r < nRays; ++r) {
                                const float* e = rays + r * 4;
                                if (std::isnan(e[0]) || std::isnan(e[1]) ||
                                    std::isnan(e[2]) || std::isnan(e[3])) { ++nanCount; continue; }
                                const u64 probe = r / rpp, lane = r % rpp;
                                if (lane == 0 && e[3] > -900.0f) { d0v.push_back(e[3]); continue; }
                                if (lane == 1 && e[3] > -900.0f) { d1v.push_back(e[3]); continue; }
                                if (lane <= 1u) continue;
                                if (e[3] < 0.0f) { ++miss; continue; }
                                ++hit;
                                hitLum.push_back(0.2126f*e[0] + 0.7152f*e[1] + 0.0722f*e[2]);
                                hitDist.push_back(e[3]);
                            }
                            auto qfn2 = [](std::vector<float>& v, float f) {
                                if (v.empty()) return 0.0f;
                                std::sort(v.begin(), v.end());
                                return v[std::min(v.size()-1, (size_t)(f*(v.size()-1)))];
                            };
                            if (!d0v.empty())
                                PRIMAL_LOG_STREAM(Error, "Render") << "  sdf@origin(d0): n=" << d0v.size()
                                          << " p10=" << qfn2(d0v,0.1f) << " p50=" << qfn2(d0v,0.5f)
                                          << " p90=" << qfn2(d0v,0.9f)
                                          << " | sdf@relocated(d1): p50=" << qfn2(d1v,0.5f)
                                          << " p90=" << qfn2(d1v,0.9f) << std::endl;
                            auto qfn = [](std::vector<float>& v, float f) {
                                if (v.empty()) return 0.0f;
                                std::sort(v.begin(), v.end());
                                return v[std::min(v.size()-1, (size_t)(f*(v.size()-1)))];
                            };
                            PRIMAL_LOG_STREAM(Error, "Render") << "  rays: n=" << nRays << " miss=" << miss
                                      << " hit=" << hit << " nan=" << nanCount
                                      << " hitLum p10=" << qfn(hitLum,0.1f)
                                      << " p50=" << qfn(hitLum,0.5f)
                                      << " p90=" << qfn(hitLum,0.9f)
                                      << " | hitDist p10=" << qfn(hitDist,0.1f)
                                      << " p50=" << qfn(hitDist,0.5f)
                                      << " p90=" << qfn(hitDist,0.9f) << std::endl;
                            device_->UnmapBuffer(ddgi->GetRayDataBuffer());
                        }
                    }
                }
                dump_pending_frame_ = 0xFFFFFFFFu;
            }

            // Slot indices follow the render frame count — the same base the
            // DDGI pass and SurfaceCache LightEval used to pick their triple-
            // buffer slots. current_buffer_index only rotates descriptor sets.
            // Phase 1d: 槽位单一事实源 DDGISlotMap.h（writeIndex=本帧 SC 写槽
            // ——本模块在 SC LightEval 之后执行；previousIndex=上一完成帧）。
            const auto scSlots = lumen::DDGISlotsForFrame(inputs.frame_index);
            const u32 frameIdx = scSlots.writeIndex;
            const u32 histIdx = scSlots.previousIndex;
            // Begin() enables only explicitly requested capture ordinals;
            // mature-frame validity needs the same actual inputs as startup.
            const bool compareFrame = lumencompare::enabled;
            auto compare = [&](const char* stage, const char* name, ResourceHandle resource,
                               bool buffer, ResourceState state = ResourceState::UnorderedAccess) {
                if (compareFrame && lumencompare::Selected(stage))
                    lumencompare::Output(device_, cmd, stage, name, resource, buffer, state);
            };
            if (compareFrame && (lumencompare::Selected("SCDDGI.CardAvgInputs") ||
                                 lumencompare::Selected("SCDDGI.CardAvgOutput") ||
                                 lumencompare::Selected("SCDDGI.InjectInputs") ||
                                 lumencompare::Selected("SCDDGI.InjectOutput"))) {
                const auto directory = std::filesystem::path(std::getenv("LUMEN_COMPARE_DIR")) /
                    ("frame-" + std::to_string(lumencompare::ordinal));
                std::filesystem::create_directories(directory);
                std::ofstream meta(directory / "scddgi.json");
                meta << "{\"frame\":" << lumencompare::ordinal << ",\"native_frame\":" << inputs.frame_index
                     << ",\"write_slot\":" << frameIdx << ",\"history_slot\":" << histIdx
                     << ",\"card_count\":" << cardCount << ",\"allocation_epoch\":" << sc->GetCardGenerator().GetAllocationEpoch()
                     << ",\"assignment_card_count\":" << assignment_cards_.size()
                     << ",\"contribution_stride\":" << (fixedSlots ? SC_MAX_CONTRIBS_PER_PROBE : 0)
                     << ",\"blocks_per_card\":" << SC_CARD_BLOCK_COUNT
                     << ",\"radiance_block_count\":" << cardCount * SC_CARD_BLOCK_COUNT
                     << ",\"probe_count\":" << ddgi->GetVolumeData().ProbeCountTotal
                     << ",\"inject_enabled\":" << (std::getenv("SC_INJECT_OFF") ? "false" : "true")
                     << ",\"settled_mode\":" << ((std::getenv("PRIMAL_SC_INJECT_SETTLED") &&
                         std::atoi(std::getenv("PRIMAL_SC_INJECT_SETTLED")) == 0) ? "false" : "true")
                     << ",\"lighting_handle\":" << sc->GetLightingAtlas(frameIdx)
                     << ",\"albedo_handle\":" << sc->GetAlbedoAtlas()
                     << ",\"depth_handle\":" << sc->GetDepthAtlas()
                     << ",\"card_data_handle\":" << sc->GetCardDataBuffer()
                     << ",\"card_params_handle\":" << sc_params_cb_
                     << ",\"current_handle\":" << ddgi->GetIrradianceBufferBySlot(frameIdx)
                     << ",\"history_handle\":" << ddgi->GetIrradianceBufferBySlot(histIdx)
                     << ",\"surface_policy\":\""
                     << ((device_->GetPlatform() == RHIPlatform::Vulkan &&
                          std::getenv("PRIMAL_SC_LEGACY_SURFACE") &&
                          std::strcmp(std::getenv("PRIMAL_SC_LEGACY_SURFACE"), "1") == 0)
                             ? "legacy_energy_validity" :
                         UsesSurfaceValidity(device_->GetPlatform())
                             ? "measured_surface_validity" : "backend_legacy_validity")
                     << "\",\"surface_policy_wire\":"
                     << ((device_->GetPlatform() == RHIPlatform::Vulkan &&
                          std::getenv("PRIMAL_SC_LEGACY_SURFACE") &&
                          std::strcmp(std::getenv("PRIMAL_SC_LEGACY_SURFACE"), "1") == 0) ? 1u : 0u)
                     << ",\"validity\":\"card-data prefix card_count; card-radiance prefix radiance_block_count; contrib-list only ranges[start,count]; measured policy reads actual albedo payload bit7 and finite nonnegative depth; finite black radiance remains valid\"}\n";
            }

            // --- Sub-pass 1: CardRadianceAvg ---
            {
                DescriptorData params[6];
                if (device_->GetPlatform() == RHIPlatform::Vulkan ||
                    device_->GetPlatform() == RHIPlatform::D3D12) {
                    DescriptorData p[] = {
                        {0, DescriptorType::SampledImage,  sc->GetLightingAtlas(frameIdx)},
                        {1, DescriptorType::UniformBuffer, sc_params_cb_},
                        {2, DescriptorType::StorageBuffer, sc->GetCardDataBuffer()},
                        {3, DescriptorType::StorageBuffer, card_radiance_buf_},
                        {4, DescriptorType::SampledImage,  sc->GetAlbedoAtlas()},
                        {5, DescriptorType::SampledImage,  sc->GetDepthAtlas()},
                    };
                    memcpy(params, p, sizeof(p));
                } else {
                    DescriptorData p[] = {
                        {0, DescriptorType::UniformBuffer, sc_params_cb_},
                        {1, DescriptorType::StorageBuffer, sc->GetCardDataBuffer()},
                        {2, DescriptorType::StorageBuffer, card_radiance_buf_},
                        {0, DescriptorType::SampledImage,  sc->GetLightingAtlas(frameIdx)},
                        {1, DescriptorType::SampledImage,  sc->GetAlbedoAtlas()},
                        {2, DescriptorType::SampledImage,  sc->GetDepthAtlas()},
                    };
                    memcpy(params, p, sizeof(p));
                }
                UpdateDescriptorSet(device_, card_radiance_ds_[frameIdx], params,
                    UsesSurfaceValidity(device_->GetPlatform()) ? 6u : 4u);
                compare("SCDDGI.CardAvgInputs", "lighting", sc->GetLightingAtlas(frameIdx), false, ResourceState::ShaderResource);
                compare("SCDDGI.CardAvgInputs", "albedo", sc->GetAlbedoAtlas(), false, ResourceState::ShaderResource);
                compare("SCDDGI.CardAvgInputs", "depth", sc->GetDepthAtlas(), false, ResourceState::ShaderResource);
                compare("SCDDGI.CardAvgInputs", "card-data", sc->GetCardDataBuffer(), true);
                compare("SCDDGI.CardAvgInputs", "params", sc_params_cb_, true);

                cmd->RequireBufferState(card_radiance_buf_, ResourceState::UnorderedAccess);
                cmd->BindComputePipeline(card_radiance_pipeline_);
                const DescriptorSetHandle sets[] = { card_radiance_ds_[frameIdx] };
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, card_radiance_layout_, 0, 1, sets, 0, nullptr);
                const u32 radianceBlockCount = cardCount * SC_CARD_BLOCK_COUNT;
                cmd->Dispatch((radianceBlockCount + 63) / 64, 1, 1);
                // InsertBarrier currently has no Vulkan buffer path.  Publish
                // card_radiance_buf_ explicitly before ProbeIrradiance reads
                // it in the next compute dispatch.
                cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                                   AccessFlag::ShaderWrite, AccessFlag::ShaderRead);
                compare("SCDDGI.CardAvgOutput", "card-radiance", card_radiance_buf_, true);
                compare("SCDDGI.CardAvgOutput", "contrib-ranges", probe_contrib_range_buf_, true);
                compare("SCDDGI.CardAvgOutput", "contrib-list", flat_contrib_buf_, true);
            }

            // Barrier: card_radiance write → read
            {
                ResourceBarrier barrier{};
                barrier.resource = card_radiance_buf_;
                barrier.resourceType = ResourceType::Buffer;
                barrier.beforeState = ResourceState::UnorderedAccess;
                barrier.afterState = ResourceState::ShaderResource;
                barrier.subresource = 0xFFFFFFFF;
                cmd->InsertBarrier(&barrier, 1);
            }

            // SC_DUMP_CARDS=1 — every 90 frames copy the per-card radiance
            // into staging for the deferred print above (answers "which cards
            // actually carry light" without a debugger).
            static const bool dumpCards = [] {
                const char* e = std::getenv("SC_DUMP_CARDS");
                return e && atoi(e) != 0;
            }();
            u32 dumpInterval = 90u;
            if (const char* iv = std::getenv("SC_DUMP_INTERVAL"))
                dumpInterval = (u32)std::max(1, atoi(iv));
            if (dumpCards && inputs.frame_index % dumpInterval == 0u &&
                dump_pending_frame_ == 0xFFFFFFFFu) {
                if (card_radiance_staging_ == handles::INVALID_RESOURCE) {
                    BufferDesc d{};
                    d.size = (u64)max_cards_ * SC_CARD_BLOCK_COUNT * 16u;
                    d.usage = GPUMemoryUsage::Readback;
                    d.memoryUsage = GPUMemoryUsage::Readback;
                    card_radiance_staging_ = device_->CreateBuffer(d);
                }
                if (card_radiance_staging_ != handles::INVALID_RESOURCE) {
                    cmd->CopyBuffer(card_radiance_buf_, card_radiance_staging_,
                                    0, 0,
                                    (u64)cardCount * SC_CARD_BLOCK_COUNT * 16u);
                    dump_pending_frame_ = inputs.frame_index;
                    dump_card_count_ = cardCount;
                }
            }

            // --- Sub-pass 2: ProbeIrradianceFromCards ---
            // TEMP diagnosis: SC_INJECT_OFF=1 mutes the injection to bisect
            // the two-state oscillation (probes then carry only the DDGI
            // trace/update result).
            const u32 totalProbes = ddgi->GetVolumeData().ProbeCountTotal;
            // Match the bounded DDGI producer selection. A missing publication
            // record (including an earlier pass return) is unqualified evidence.
            std::vector<u32> historyProbes;
            const char* selection=std::getenv("DDGI_HISTORY_PROBES");
            if (selection && *selection && device_->GetPlatform()==RHIPlatform::Vulkan &&
                lumencompare::enabled && lumencompare::Selected("DDGI.History")) {
                std::istringstream stream(selection);std::string token;
                bool valid=selection[std::strlen(selection)-1]!=',';
                while (std::getline(stream,token,',')) {
                    if(token.empty()||token.size()>9||token.find_first_not_of("0123456789")!=std::string::npos){valid=false;break;}
                    const auto pid=std::strtoul(token.c_str(),nullptr,10);
                    if(pid>=totalProbes||historyProbes.size()>=16||std::find(historyProbes.begin(),historyProbes.end(),u32(pid))!=historyProbes.end()){valid=false;break;}
                    historyProbes.push_back(u32(pid));
                }
                if(!valid)historyProbes.clear();
            }
            const auto publishHistory=[&](const char* stage) {
                for(u32 pid:historyProbes) lumencompare::BufferSlice(device_,cmd,stage,"sh-"+std::to_string(pid),
                    ddgi->GetIrradianceBufferBySlot(frameIdx),u64(pid)*144u,144u);
            };
            publishHistory("DDGI.History.PreInject");
            if (std::getenv("SC_INJECT_OFF")) {
                // Identity observation only: no injection dispatch or fake writer output.
                compare("SCDDGI.InjectSkipped", "SH-current", ddgi->GetIrradianceBufferBySlot(frameIdx), true);
                compare("SCDDGI.InjectSkipped", "SH-history", ddgi->GetIrradianceBufferBySlot(histIdx), true);
                // Still service the staging dump so the numeric series stays
                // comparable (copy current probe state).
                if (dumpCards && dump_pending_frame_ == inputs.frame_index &&
                    ddgi_irr_staging_ != handles::INVALID_RESOURCE) {
                    cmd->CopyBuffer(ddgi->GetIrradianceBufferBySlot(frameIdx),
                                    ddgi_irr_staging_, 0, 0,
                                    (u64)totalProbes * 9u * 16u);
                }
            } else
            {
                const auto& ddgiVol = ddgi->GetVolumeData();
                auto* vol = static_cast<lumen::DDGIVolumeData*>(device_->MapBuffer(ddgi_vol_cb_[frameIdx]));
                if (!vol) { context.Fail(); return; }
                *vol = ddgiVol;
                device_->UnmapBuffer(ddgi_vol_cb_[frameIdx]);

                // Phase 3: confidence 绑定（binding 6）。PRIMAL_SC_INJECT_
                // SETTLED=0 回滚 → 零 stand-in → settled=0 → 旧式 0.45 恒档。
                static const bool scInjectSettled = [] {
                    const char* e = std::getenv("PRIMAL_SC_INJECT_SETTLED");
                    return !(e && std::atoi(e) == 0);
                }();
                ResourceHandle confBuf = ddgi->GetConfidenceBuffer();
                if (!scInjectSettled || confBuf == handles::INVALID_RESOURCE) {
                    // 零 stand-in（惰性创建一次）：convergence 读 0 = 全探针
                    // 未收敛 = 旧式注入行为。
                    if (confidence_standin_ == handles::INVALID_RESOURCE) {
                        BufferDesc cd{};
                        cd.size = (u64)totalProbes * 16u;
                        cd.type = BufferType::Structured;
                        cd.usage = GPUMemoryUsage::Dynamic;
                        cd.memoryUsage = GPUMemoryUsage::Dynamic;
                        cd.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
                        cd.structured.elementCount = totalProbes;
                        cd.structured.elementStride = 16u;
                        confidence_standin_ = device_->CreateBuffer(cd);
                        if (float* m = static_cast<float*>(device_->MapBuffer(confidence_standin_))) {
                            for (u32 i = 0; i < totalProbes * 4u; ++i) m[i] = 0.0f;
                            device_->UnmapBuffer(confidence_standin_);
                        }
                    }
                    confBuf = confidence_standin_;
                }

                DescriptorData params[8] = {
                    {0, DescriptorType::UniformBuffer, ddgi_vol_cb_[frameIdx]},
                    {1, DescriptorType::StorageBuffer, probe_contrib_range_buf_},
                    {2, DescriptorType::StorageBuffer, flat_contrib_buf_},
                    {3, DescriptorType::StorageBuffer, card_radiance_buf_},
                    {4, DescriptorType::StorageBuffer, ddgi->GetIrradianceBufferBySlot(histIdx)},
                    {5, DescriptorType::StorageBuffer, ddgi->GetIrradianceBufferBySlot(frameIdx)},
                    {6, DescriptorType::StorageBuffer, confBuf},
                    {7, DescriptorType::UniformBuffer, sc_inject_cb_},
                };
                UpdateDescriptorSet(device_, probe_irradiance_ds_[frameIdx], params, 8);
                compare("SCDDGI.InjectInputs", "SH-current", params[5].resource, true);
                compare("SCDDGI.InjectInputs", "SH-history", params[4].resource, true);
                compare("SCDDGI.InjectInputs", "confidence", params[6].resource, true);
                compare("SCDDGI.InjectInputs", "volume", params[0].resource, true);
                compare("SCDDGI.InjectInputs", "params", params[7].resource, true);

                cmd->RequireBufferState(card_radiance_buf_, ResourceState::ShaderResource);
                cmd->RequireBufferState(confBuf, ResourceState::ShaderResource);
                cmd->RequireBufferState(ddgi->GetIrradianceBufferBySlot(histIdx), ResourceState::ShaderResource);
                cmd->RequireBufferState(ddgi->GetIrradianceBufferBySlot(frameIdx), ResourceState::UnorderedAccess);
                cmd->BindComputePipeline(probe_irradiance_pipeline_);
                const DescriptorSetHandle sets[] = { probe_irradiance_ds_[frameIdx] };
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, probe_irradiance_layout_, 0, 1, sets, 0, nullptr);

                // SC-first: every probe collects from the atlas every frame
                // (≤ SC_MAX_CONTRIBS_PER_PROBE card reads each); the SDF trace
                // fills in where SC coverage is thin instead of vice versa.
                cmd->Dispatch((totalProbes + 63) / 64, 1, 1);
                // Publish the injected probe field before the following
                // GIGather/SPGI compute consumers.  ResourceBarrier on these
                // buffers is a no-op in the Vulkan backend today.
                cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                                   AccessFlag::ShaderWrite, AccessFlag::ShaderRead);
                compare("SCDDGI.InjectOutput", "SH-current", params[5].resource, true);

                // Same debug dump frame: copy the just-updated probe L0s so
                // the print can track card vs probe energy separately.
                if (dumpCards && dump_pending_frame_ == inputs.frame_index) {
                    if (ddgi_irr_staging_ == handles::INVALID_RESOURCE) {
                        BufferDesc d{};
                        d.size = (u64)totalProbes * 9u * 16u;
                        d.usage = GPUMemoryUsage::Readback;
                        d.memoryUsage = GPUMemoryUsage::Readback;
                        ddgi_irr_staging_ = device_->CreateBuffer(d);
                    }
                    if (ddgi_irr_staging_ != handles::INVALID_RESOURCE) {
                        cmd->CopyBuffer(ddgi->GetIrradianceBufferBySlot(frameIdx),
                                        ddgi_irr_staging_, 0, 0,
                                        (u64)totalProbes * 9u * 16u);
                        dump_probe_count_ = totalProbes;
                    }
                }
            }

            cmd->RequireBufferState(ddgi->GetIrradianceBufferBySlot(frameIdx), ResourceState::ShaderResource);
            publishHistory("DDGI.History.Publish");
            if(!historyProbes.empty()) {
                lumencompare::Output(device_,cmd,"DDGI.History.Publish","inject-params",sc_inject_cb_,true);
                const auto directory=std::filesystem::path(std::getenv("LUMEN_COMPARE_DIR"))/("frame-"+std::to_string(lumencompare::ordinal));
                std::filesystem::create_directories(directory);
                std::ofstream meta(directory/"ddgi-history-publication.json");
                meta << "{\"native_frame\":" << inputs.frame_index << ",\"write_slot\":" << frameIdx
                     << ",\"history_slot\":" << histIdx << ",\"sh_handle\":" << ddgi->GetIrradianceBufferBySlot(frameIdx)
                     << ",\"injection_dispatched\":" << (std::getenv("SC_INJECT_OFF")?"false":"true")
                     << ",\"valid\":true}\n";
            }

            // Metal publishes one canonical probe field after SC injection.
            //
            // The renderer rotates three physical DDGI buffers.  Leaving only
            // frameIdx updated allows each slot to retain a different temporal
            // trajectory (especially after sparse updates or a frame hitch), so
            // Gather displays three distinct brightness levels in an A/B/C
            // cycle.  Vulkan does not exhibit the issue; keep its established
            // path unchanged and mirror the completed Metal result into the two
            // idle slots.  The next frame therefore starts from the exact prior
            // result regardless of which physical slot it selects.
            if (device_->GetPlatform() == RHIPlatform::Metal &&
                !std::getenv("SC_MIRROR_OFF")) {
                const u64 irradianceBytes = (u64)totalProbes * 9u * 16u;
                cmd->MemoryBarrier(
                    PipelineStage::ComputeShader, PipelineStage::Transfer,
                    AccessFlag::ShaderWrite, AccessFlag::TransferRead);
                for (u32 slot = 0; slot < 3; ++slot) {
                    if (slot == frameIdx) continue;
                    cmd->CopyBuffer(ddgi->GetIrradianceBufferBySlot(frameIdx),
                                    ddgi->GetIrradianceBufferBySlot(slot),
                                    0, 0, irradianceBytes);
                }
                cmd->MemoryBarrier(
                    PipelineStage::Transfer, PipelineStage::ComputeShader,
                    AccessFlag::TransferWrite, AccessFlag::ShaderRead);
            }
        }
    );
}

} // namespace prism::graphics
