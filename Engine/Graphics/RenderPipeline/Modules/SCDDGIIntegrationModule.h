#pragma once

#include "CommonHeaders.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RenderGraph/RenderGraphDefinitions.h"
#include "Graphics/Lumen/SurfaceCache/SurfaceCacheTypes.h"
#include <memory>
#include <vector>

namespace prism::graphics {
namespace rendergraph { class RenderGraph; }
class SCProbeBatchGroup;

namespace lumen { class LumenDDGIPass; class SurfaceCachePass; }

// ============================================================================
// SC → DDGI card→probe projection data (T2.1).
// Layouts must match DDGIProbeIrradianceFromCards.metal / .comp byte-for-byte:
// ProbeCardContrib = 40B tight (card_index + 9 SH weights),
// ProbeContribRange = 8B tight.  card_index is a flattened radiance-block
// index (card * SC_CARD_BLOCK_COUNT + block), not a card index.
// ============================================================================

// Each Surface Cache card is represented by a fixed 4x4 radiance-block grid.
// CardRadianceAvg samples a 2x2 texel footprint per block.  Keep these values
// in one C++ header so the CPU assignment, readback diagnostics, and the GPU
// shaders share the same flattened layout.
constexpr u32 SC_CARD_BLOCK_GRID  = 4;
constexpr u32 SC_CARD_BLOCK_COUNT = SC_CARD_BLOCK_GRID * SC_CARD_BLOCK_GRID;
constexpr u32 SC_CARD_BLOCK_SAMPLES = 2;

struct SCProbeCardContrib {
    u32  card_index;
    float sh_weights[9];   // pre-computed L0-L2 (9-band) SH projection weights
};

struct SCProbeContribRange {
    u32 start;
    u32 count;
};

// L2 projection from discrete card samples needs more than 6 directions to
// stay well-conditioned; 12 top-weight cards per probe keeps it stable.
constexpr u32 SC_MAX_CONTRIBS_PER_PROBE = 12;

static_assert(sizeof(SCProbeCardContrib) == 40 && sizeof(SCProbeContribRange) == 8);

struct SCDDGIInputs {
    lumen::LumenDDGIPass* ddgi_pass = nullptr;
    lumen::SurfaceCachePass* surface_cache_pass = nullptr;

    // Slot base for triple-buffered GPU resources (lighting atlas, DDGI
    // irradiance/confidence/update-list). Must be the SAME counter passed to
    // LumenDDGIPass::AddPass / SurfaceCachePass::AddPass (the render frame
    // count) — the swapchain buffer index can phase-shift against it and
    // would bind slots that were never written this frame.
    u32 frame_index = 0;
    u32 current_buffer_index = 0;  // descriptor-set rotation only
    bool synchronous_frame = false; // owned Render waits for the final submission
    rendergraph::RGResourceHandle sc_lighting_rg;        // SC lighting atlas dependency
    rendergraph::RGResourceHandle ddgi_irradiance;       // ordering guard: DDGI writes first
    rendergraph::RGResourceHandle ddgi_irradiance_hist;  // (this pass read+modifies both)
};

class SCDDGIIntegrationModule {
public:
    bool Initialize(rhi::RHIDeviceBase* device,
                    rhi::ShaderHandle card_radiance_shader,
                    rhi::ShaderHandle probe_irradiance_shader,
                    u32 render_width, u32 render_height);
    void Shutdown();
    // Only after draining the previous grid's submissions.
    void ReleaseProjectionBuffers();
    bool IsInitialized() const {
        return card_radiance_pipeline_ != rhi::handles::INVALID_PIPELINE &&
               probe_irradiance_pipeline_ != rhi::handles::INVALID_PIPELINE;
    }

    void AddPass(rendergraph::RenderGraph& graph, const SCDDGIInputs& inputs);
    void InvalidateAssignment() {
        assignment_cards_.clear();
        pending_probe_rebuilds_.clear();
        visibility_.clear();
        prefix_rankings_.clear();
        prefix_end_ = 0;
        dump_pending_frame_ = 0xFFFFFFFFu; // Pending readback indexes the discarded layout.
    }

private:
    // T2.1: lazily create the card→probe projection buffers and build the
    // CPU-side contribution lists (once per scene — cards and the DDGI grid
    // are static between pass rebuilds).
    bool EnsureResources(lumen::LumenDDGIPass* ddgi, lumen::SurfaceCachePass* sc, bool fixedSlots);
    struct ProjectionBounds;
    friend struct SCDDGIIntegrationTest;
    bool BuildCardProbeAssignment(const std::vector<lumen::SurfaceCacheCard>& cards, u32 epoch,
                                  math::v3 probeOrigin, u32 countX, u32 countY, float probeSpacing);

    rhi::RHIDeviceBase* device_ = nullptr;

    rhi::PipelineHandle card_radiance_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineLayoutHandle card_radiance_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::DescriptorSetLayoutHandle card_radiance_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::DescriptorSetHandle card_radiance_ds_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };

    rhi::PipelineHandle probe_irradiance_pipeline_{rhi::handles::INVALID_PIPELINE};
    rhi::PipelineLayoutHandle probe_irradiance_layout_{rhi::handles::INVALID_PIPELINE_LAYOUT};
    rhi::DescriptorSetLayoutHandle probe_irradiance_set_layout_{rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    rhi::DescriptorSetHandle probe_irradiance_ds_[3]{
        rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET, rhi::handles::INVALID_DESCRIPTOR_SET
    };

    // GPU resources (created on first valid frame — counts come from the passes)
    // UNITS: card_radiance_buf_ = DiffuseOutgoingRadiance（SC lighting_atlas
    // 的卡片分块投影，CardRadianceAvg 产出；ProbeIrradianceFromCards 由此
    // 合成探针 irradiance——注入侧，非能量叠加，见审计 §2.3）。
    // Layout: max_cards_ * SC_CARD_BLOCK_COUNT vec4, xyz=radiance, w=coverage.
    rhi::ResourceHandle card_radiance_buf_{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle probe_contrib_range_buf_{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle flat_contrib_buf_{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle sc_params_cb_{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle ddgi_vol_cb_[3]{
        rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE, rhi::handles::INVALID_RESOURCE
    };
    u32  total_probes_ = 0;
    u32  max_cards_ = 0;
    // Empty until all contribution buffers and the matching parameters are published.
    // Grid dimensions and spacing are fixed at initialization.
    std::vector<lumen::SurfaceCacheCard> assignment_cards_;
    u32 assignment_epoch_ = 0;
    math::v3 assignment_origin_{};
    // The two contribution buffers are single, not descriptor-slot rotated.
    // A published row survives until an overlapping card or the grid changes.
    bool fixed_slots_ = false;
    struct RowCounts { u8 count, visible; };
    std::vector<RowCounts> published_rows_;
    // Fixed slots only. Every queued row is safe to consume while awaiting
    // recomputation. Revision tags prevent reuse across skipped layouts.
    std::vector<u32> pending_probe_rebuilds_;
    u64 projection_revision_ = 0;
    std::weak_ptr<SCProbeBatchGroup> assignment_helpers_;

    // Only retain rays actually tested for a moving layout. A recorded blocker
    // proves occlusion, while an unobstructed ray must check every changed rectangle.
    struct ProbeVisibility {
        u64 revision{};
        struct Ray { u32 target, blocker; };
        Ray rays[SC_MAX_CONTRIBS_PER_PROBE * 3];
        u32 count{};
        // Selection slots before sorting, in the original replacement order.
        u32 ranked[SC_MAX_CONTRIBS_PER_PROBE * 3];
        u32 rankedCount{};
        // Bounds of all previously clear ray segments, including the probe.
        math::v3 clearLow{}, clearHigh{};
        bool boundsValid{};
        // Geometry weights only. The GPU reads this frame's block radiance.
        SCProbeCardContrib entries[SC_MAX_CONTRIBS_PER_PROBE];
        u32 entryCount{}, visible{};
    };
    std::vector<ProbeVisibility> visibility_;
    // Unsorted top slots at the end of a stable, block-aligned prefix.
    // Replay just those slots, then apply the current suffix in card order.
    struct PrefixRanking {
        u32 slots[SC_MAX_CONTRIBS_PER_PROBE * 3];
        u32 count = ~0u;
    };
    std::vector<PrefixRanking> prefix_rankings_;
    u32 prefix_end_ = 0;

    // Phase 3（GI 能量所有权修复）: confidence 零 stand-in——PRIMAL_SC_
    // INJECT_SETTLED=0 或 DDGI confidence 无效时绑定（settled=0 = 旧式注入）。
    rhi::ResourceHandle confidence_standin_{rhi::handles::INVALID_RESOURCE};
    // P2 二轮: 注入模式 UBO（float4，x=mode；PRIMAL_SC_INJECT_MODE 下发）。
    rhi::ResourceHandle sc_inject_cb_{rhi::handles::INVALID_RESOURCE};

    // Debug (SC_DUMP_CARDS=1): staging copy of card_radiance_buf_ + the frame
    // its copy was enqueued; the print happens >=3 frames later so the copy
    // is guaranteed retired (static-scene diagnostics only).
    rhi::ResourceHandle card_radiance_staging_{rhi::handles::INVALID_RESOURCE};
    u32  dump_pending_frame_ = 0xFFFFFFFFu;
    u32  dump_card_count_ = 0;

    // Debug (same env): staging copy of the DDGI irradiance output (probe L0
    // time series — distinguishes "cards drained" from "probes drained").
    rhi::ResourceHandle ddgi_irr_staging_{rhi::handles::INVALID_RESOURCE};
    u32  dump_probe_count_ = 0;
};

} // namespace prism::graphics
