#pragma once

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
        bool Any() const {
            constexpr auto none = rhi::handles::INVALID_RESOURCE;
            return counts != none || funnel != none || bins != none || cardFailures != none;
        }
    };
    void Initialize(rhi::RHIDeviceBase& device, u32 total, u32 budget, bool traceStats, bool boundsDump = false);
    void Shutdown();
    // Previous scene work must have drained before resetting shared storage.
    void ResetAfterDrain();
    void Begin(u32 slot, const std::string& tag);
    [[nodiscard]] Destinations Record(u32 frame, bool sampleDiagnostics);
    void Cancel();
    void Commit(u32 slot, bool submitted);
    void CompleteAfterWait(u32 slot, const std::string& tag);
    void OnConfirmedIdle(const std::string& tag);
    void FillUpdateList(u32* list);

private:
    struct Sample {
        u64 request{}; // zero for diagnostics alone
        u32 frame{};
        bool funnel{}, bins{}, cardFailures{};
    };
    void Read(u32 slot, Sample sample, const std::string& tag, const char* completion);
    void WarnOnce(const char* reason);

    rhi::RHIDeviceBase* device_{};
    rhi::rhi_readback_ring counts_, funnel_, bins_, cardFailures_;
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
