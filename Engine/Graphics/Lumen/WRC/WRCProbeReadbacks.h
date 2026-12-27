#pragma once

#include "Graphics/Lumen/WRC/WRCTypes.h"
#include "Graphics/RHI/Core/FrameSlotCompletion.h"
#include "Graphics/RHI/Core/RHIReadbackRing.h"
#include <string>
#include <utility>
#include "Utilities/Vector.h"

namespace prism::graphics::lumen {

// The priority and diagnostic copies have separate destinations. All copies
// in this submission share the physical slot and its completion receipt.
class WRCProbeReadbacks {
public:
    struct Destinations {
        rhi::ResourceHandle counts{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle funnel{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle bins{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle cardFailures{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle rays{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle probes{rhi::handles::INVALID_RESOURCE};
        rhi::ResourceHandle sh{rhi::handles::INVALID_RESOURCE};
        bool Any() const {
            constexpr auto none = rhi::handles::INVALID_RESOURCE;
            return counts != none || funnel != none || bins != none || cardFailures != none ||
                   rays != none || probes != none || sh != none;
        }
    };
    void Initialize(rhi::RHIDeviceBase& device, u32 total, u32 budget, bool traceStats, bool boundsDump = false);
    void EnableProbeDiagnostics(const WRCRuntimeParams& grid, bool traceStats);
    void Shutdown();
    // Previous scene work must have drained before resetting shared storage.
    void ResetAfterDrain();
    void Begin(u32 slot, const std::string& tag);
    [[nodiscard]] Destinations Record(u32 frame, bool sampleDiagnostics,
                                      const u32* updates = nullptr, bool prefilter = false);
    void Cancel();
    void Commit(u32 slot, bool submitted);
    void CompleteAfterWait(u32 slot, const std::string& tag);
    void OnConfirmedIdle(const std::string& tag);
    void FillUpdateList(u32* list);

    /// 最近一次 GIDebug wrc 通道 dump 的统计（探针有效率/平均亮度）。
    struct DumpStats {
        u32 valid_probes = 0;
        u32 in_geometry_probes = 0;
        u32 total_probes = 0;
        float mean_lum = 0.0f;
        // [P4 2026-09-21 probe-repr-plan] 角向方差（各向异性健康度）——
        // 每探针 64 方向亮度的 var/mean 归一化比率的分布。"单色球"争议的
        // 直接量化：比率 → 0 = 方向信息塌缩（纯 DC）。
        float ang_var_p50 = 0.0f;
        float ang_var_p95 = 0.0f;
        float ang_var_max = 0.0f;
        float mono_fraction = 0.0f;   // var/mean < 0.01 的探针占比
    };
    const DumpStats& GetLastDumpStats() const { return dump_stats_; }
    /// [A2 验收] prefilter SH9 vs 消费端 cos 加权积分的探针级误差统计。
    struct PrefilterCheckStats {
        u32 probes_checked = 0;
        float median_rel_err = 0.0f;   // 探针中位相对误差（验收线 <5%）
        float p95_rel_err = 0.0f;
        float max_rel_err = 0.0f;
        // [P4 2026-09-21] 最差探针定位 + 阈值门（P95>15% 告警）。
        u32 worst_probe = 0xFFFFFFFFu;
        u32 worst_coords[3] = {0, 0, 0};
        bool p95_over_threshold = false;  // P95 > 0.15 告警位
    };
    const PrefilterCheckStats& GetLastPrefilterCheck() const { return prefilter_check_; }

private:
    struct Sample {
        u64 request{}; // zero for diagnostics alone
        u32 frame{};
        bool funnel{}, bins{}, cardFailures{}, rays{}, probes{}, sh{};
    };
    void Read(u32 slot, Sample sample, const std::string& tag, const char* completion);
    void ReportRays(const math::v4* rays, u32 slot, const std::string& receipt) const;
    void ReportProbes(const u32* pd, const std::string& receipt);
    void CheckPrefilter(const u32* pd, const math::v4* sh9, const std::string& receipt);
    void WarnOnce(const char* reason);

    rhi::RHIDeviceBase* device_{};
    rhi::rhi_readback_ring counts_, funnel_, bins_, cardFailures_;
    rhi::rhi_readback_ring rays_, probes_, sh_;
    utl::vector<u32> traced_[rhi::MAX_FRAMES_IN_FLIGHT];
    u32 gridX_{}, gridY_{};
    DumpStats dump_stats_{};
    PrefilterCheckStats prefilter_check_{};
    rhi::FrameSlotReadback<Sample> copies_;
    // Rank once per completed counter copy. Only a partially filled
    // priority window needs a mask while rotating the remaining probes.
    utl::vector<std::pair<u32, u32>> priority_;
    utl::vector<u8> selected_;
    u64 nextRequest_{}, lastCompleted_{};
    u32 total_{}, budget_{}, offset_{};
    u32 slot_{UINT32_MAX}, committedSlot_{UINT32_MAX};
    bool pending_{}, warned_{};
};

} // namespace prism::graphics::lumen
