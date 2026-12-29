#pragma once

// P9.0 / P9C-1 unified lightweight GPU SDF trace audit ring + CPU mirror of
// multi-cascade nested AABB clipping (for unit verification).
//
// Zero-overhead invariant: when PRIMAL_SDF_TRACE_AUDIT != "1", Initialize()
// is a no-op, no audit buffers or audit pipelines are allocated, and zero GPU
// atomics or readbacks occur.

#include "CommonHeaders.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Engine/Common/CoreLogStream.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace primal::graphics::lumen {

inline bool IsSDFTraceAuditEnabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("PRIMAL_SDF_TRACE_AUDIT");
        return e && std::strcmp(e, "1") == 0;
    }();
    return enabled;
}

// 16 x uint32 = 64 bytes — identical layout across DDGI, WRC, ScreenProbeGLSL.
struct SDFTraceAuditCounters {
    static constexpr u32 kWordCount = 16u;
    u32 total_rays = 0;        // [0] valid dispatched rays
    u32 entered_sdf_rays = 0;  // [1] rays entering SDF march loop (0 on BVH bypass)
    u32 total_steps = 0;       // [2] total SDF march loop iterations
    u32 total_sdf_samples = 0; // [3] total SDF field samples (march + bisection)
    u32 exit_hit = 0;          // [4] finite surface hit (>= 0)
    u32 exit_exhausted = 0;    // [5] step budget exhausted (-1)
    u32 exit_out_of_range = 0; // [6] escaped volume / exceeded rayMax (-2)
    u32 exit_aabb_skip = 0;    // [7] skipped before loop by P9C-1 AABB clip
    u32 step_hist[8] = {};     // [8..15]: 0, 1-4, 5-8, 9-16, 17-24, 25-32, 33-47, 48+

    static u32 StepHistogramBucket(u32 steps) {
        if (steps == 0u)  return 0u;
        if (steps <= 4u)  return 1u;
        if (steps <= 8u)  return 2u;
        if (steps <= 16u) return 3u;
        if (steps <= 24u) return 4u;
        if (steps <= 32u) return 5u;
        if (steps <= 47u) return 6u;
        return 7u;
    }

    void Accumulate(const SDFTraceAuditCounters& o) {
        total_rays += o.total_rays;
        entered_sdf_rays += o.entered_sdf_rays;
        total_steps += o.total_steps;
        total_sdf_samples += o.total_sdf_samples;
        exit_hit += o.exit_hit;
        exit_exhausted += o.exit_exhausted;
        exit_out_of_range += o.exit_out_of_range;
        exit_aabb_skip += o.exit_aabb_skip;
        for (u32 i = 0; i < 8u; ++i) step_hist[i] += o.step_hist[i];
    }
};
static_assert(sizeof(SDFTraceAuditCounters) == 64, "SDFTraceAuditCounters must match 16x uint32 GPU layout");

// Triple-buffered non-blocking GPU audit ring. Reads back slot (frameIdx + 1) % 3
// only after that in-flight frame has completed (zero extra GPU wait).
class SDFTraceAuditRing {
public:
    bool Initialize(rhi::RHIDeviceBase* device, const char* pass_name) {
        if (!IsSDFTraceAuditEnabled() || !device) return false;
        device_ = device;
        pass_name_ = pass_name ? pass_name : "SDF";
        for (u32 i = 0; i < 3u; ++i) {
            rhi::BufferDesc desc{};
            desc.size = sizeof(SDFTraceAuditCounters);
            desc.type = rhi::BufferType::Structured;
            desc.usage = rhi::GPUMemoryUsage::Dynamic;
            desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
            desc.bindFlags = static_cast<u32>(rhi::BufferUsageFlags::Storage);
            desc.structured.elementCount = SDFTraceAuditCounters::kWordCount;
            desc.structured.elementStride = sizeof(u32);
            desc.name = "SDFTraceAuditRing";
            buffers_[i] = device_->CreateBuffer(desc);
            if (buffers_[i] == rhi::handles::INVALID_RESOURCE) {
                Shutdown();
                return false;
            }
            ZeroSlot(i);
            pending_[i] = false;
            slot_frame_[i] = 0;
        }
        initialized_ = true;
        return true;
    }

    void Shutdown() {
        if (device_) {
            if (frames_logged_ > 0u) {
                LogSummary("shutdown_total", cumulative_, frames_logged_);
            }
            for (u32 i = 0; i < 3u; ++i) {
                if (buffers_[i] != rhi::handles::INVALID_RESOURCE) {
                    device_->DestroyBuffer(buffers_[i]);
                    buffers_[i] = rhi::handles::INVALID_RESOURCE;
                }
                pending_[i] = false;
            }
        }
        initialized_ = false;
        device_ = nullptr;
    }

    bool IsInitialized() const { return initialized_; }

    // Prepare slot `frameIdx % 3` for GPU writes and harvest the already-finished
    // slot `(frameIdx + 1) % 3` without stalling the GPU.
    rhi::ResourceHandle BeginFrameSlot(u32 frameIdx, u64 absoluteFrame = 0) {
        if (!initialized_) return rhi::handles::INVALID_RESOURCE;
        const u32 slot = frameIdx % 3u;
        const u32 harvestSlot = (slot + 1u) % 3u;
        if (pending_[harvestSlot]) {
            HarvestSlot(harvestSlot);
            pending_[harvestSlot] = false;
        }
        ZeroSlot(slot);
        pending_[slot] = true;
        ++dispatch_seq_;
        slot_frame_[slot] = (absoluteFrame != 0) ? absoluteFrame : dispatch_seq_;
        return buffers_[slot];
    }

    // Explicitly log a non-SDF bypass dispatch (e.g. DDGI measured_geometry BVH)
    // so P9.0 audit never misattributes BVH traversal to SDF stepping.
    void RecordBypassFrame(u64 absoluteFrame, u32 dispatchedRays, const char* reason) {
        if (!IsSDFTraceAuditEnabled()) return;
        SDFTraceAuditCounters c{};
        c.total_rays = dispatchedRays;
        c.entered_sdf_rays = 0u;
        cumulative_.Accumulate(c);
        ++frames_logged_;
        if (frames_logged_ == 1u || (frames_logged_ % 60u) == 0u) {
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[SDF_TRACE_AUDIT] pass=" << (pass_name_.empty() ? "SDF" : pass_name_)
                << " frame=" << absoluteFrame
                << " mode=bypass(" << (reason ? reason : "non_sdf") << ")"
                << " rays=" << c.total_rays
                << " entered_sdf=0 avg_steps=0.00 avg_samples=0.00"
                << " hit=0 exhausted=0 escaped=0 aabb_skip=0"
                << std::endl;
        }
    }

private:
    void ZeroSlot(u32 slot) {
        if (!device_ || buffers_[slot] == rhi::handles::INVALID_RESOURCE) return;
        if (void* ptr = device_->MapBuffer(buffers_[slot])) {
            std::memset(ptr, 0, sizeof(SDFTraceAuditCounters));
            device_->UnmapBuffer(buffers_[slot]);
        }
    }

    void HarvestSlot(u32 slot) {
        if (!device_ || buffers_[slot] == rhi::handles::INVALID_RESOURCE) return;
        SDFTraceAuditCounters c{};
        if (void* ptr = device_->MapBuffer(buffers_[slot])) {
            std::memcpy(&c, ptr, sizeof(SDFTraceAuditCounters));
            device_->UnmapBuffer(buffers_[slot]);
        }
        if (c.total_rays == 0u) return;
        cumulative_.Accumulate(c);
        ++frames_logged_;
        if (frames_logged_ == 1u || (frames_logged_ % 30u) == 0u) {
            LogFrame(slot_frame_[slot], c);
        }
    }

    void LogFrame(u64 frame, const SDFTraceAuditCounters& c) const {
        const double denom = c.entered_sdf_rays > 0u ? double(c.entered_sdf_rays) : 1.0;
        char avgStepsBuf[32], avgSamplesBuf[32];
        std::snprintf(avgStepsBuf, sizeof(avgStepsBuf), "%.2f", double(c.total_steps) / denom);
        std::snprintf(avgSamplesBuf, sizeof(avgSamplesBuf), "%.2f", double(c.total_sdf_samples) / denom);
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[SDF_TRACE_AUDIT] pass=" << pass_name_
            << " frame=" << frame
            << " rays=" << c.total_rays
            << " entered_sdf=" << c.entered_sdf_rays
            << " avg_steps=" << avgStepsBuf
            << " avg_samples=" << avgSamplesBuf
            << " hit=" << c.exit_hit
            << " exhausted=" << c.exit_exhausted
            << " escaped=" << c.exit_out_of_range
            << " aabb_skip=" << c.exit_aabb_skip
            << " hist=[" << c.step_hist[0] << "," << c.step_hist[1] << ","
            << c.step_hist[2] << "," << c.step_hist[3] << ","
            << c.step_hist[4] << "," << c.step_hist[5] << ","
            << c.step_hist[6] << "," << c.step_hist[7] << "]"
            << std::endl;
    }

    void LogSummary(const char* tag, const SDFTraceAuditCounters& c, u64 frames) const {
        const double denom = c.entered_sdf_rays > 0u ? double(c.entered_sdf_rays) : 1.0;
        char avgStepsBuf[32], avgSamplesBuf[32];
        std::snprintf(avgStepsBuf, sizeof(avgStepsBuf), "%.2f", double(c.total_steps) / denom);
        std::snprintf(avgSamplesBuf, sizeof(avgSamplesBuf), "%.2f", double(c.total_sdf_samples) / denom);
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[SDF_TRACE_AUDIT] pass=" << pass_name_
            << " summary=" << tag
            << " frames=" << frames
            << " rays=" << c.total_rays
            << " entered_sdf=" << c.entered_sdf_rays
            << " avg_steps=" << avgStepsBuf
            << " avg_samples=" << avgSamplesBuf
            << " hit=" << c.exit_hit
            << " exhausted=" << c.exit_exhausted
            << " escaped=" << c.exit_out_of_range
            << " aabb_skip=" << c.exit_aabb_skip
            << std::endl;
    }

    rhi::RHIDeviceBase* device_ = nullptr;
    std::string pass_name_;
    bool initialized_ = false;
    rhi::ResourceHandle buffers_[3] = {
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE,
        rhi::handles::INVALID_RESOURCE
    };
    bool pending_[3] = {false, false, false};
    u64 slot_frame_[3] = {0, 0, 0};
    u64 dispatch_seq_ = 0;
    u64 frames_logged_ = 0;
    SDFTraceAuditCounters cumulative_{};
};

// ============================================================================
// P9C-1 Multi-Cascade Nested AABB Clip & Monotonic Selection (CPU reference
// mirror of DDGITraceSDF.comp / WRCTraceSDF.comp for unit testing).
// ============================================================================
struct SDFCascadeBox {
    float origin[3];
    float extent[3];
};

inline bool ClipRayToSDFBoxCPU(const float o[3], const float d[3],
                               const SDFCascadeBox& box, float rayMax,
                               float& tEnter, float& tExit) {
    float t0 = 0.0f;
    float t1 = rayMax;
    for (int a = 0; a < 3; ++a) {
        const float bmin = box.origin[a];
        const float bmax = box.origin[a] + box.extent[a];
        if (std::fabs(d[a]) < 1.0e-12f) {
            if (o[a] < bmin || o[a] >= bmax) {
                tEnter = 0.0f;
                tExit = -1.0f;
                return false;
            }
        } else {
            const float invD = 1.0f / d[a];
            const float a0 = (bmin - o[a]) * invD;
            const float a1 = (bmax - o[a]) * invD;
            t0 = std::max(t0, std::min(a0, a1));
            t1 = std::min(t1, std::max(a0, a1));
            if (t0 > t1) {
                tEnter = 0.0f;
                tExit = -1.0f;
                return false;
            }
        }
    }
    tEnter = t0;
    tExit = t1;
    return true;
}

inline bool IsCascadeContainedCPU(const SDFCascadeBox& inner, const SDFCascadeBox& outer) {
    for (int a = 0; a < 3; ++a) {
        if (inner.origin[a] < outer.origin[a] - 1.0e-5f) return false;
        if (inner.origin[a] + inner.extent[a] > outer.origin[a] + outer.extent[a] + 1.0e-5f) return false;
    }
    return true;
}

inline bool IsPointInsideBoxCPU(const float p[3], const SDFCascadeBox& box) {
    for (int a = 0; a < 3; ++a) {
        const float local = p[a] - box.origin[a];
        if (local < 0.0f || local >= box.extent[a]) return false;
    }
    return true;
}

struct MultiCascadeClipPlan {
    bool anyHit = false;
    bool monotonicOutward = false;
    u32 cascadeCount = 0;
    float unionEnter = 0.0f;
    float unionExit = -1.0f;
    bool hit[3] = {false, false, false};
    float enter[3] = {0.0f, 0.0f, 0.0f};
    float exit[3] = {-1.0f, -1.0f, -1.0f};

    // Select finest cascade active at distance `t`, updating monotonic cursor if active.
    int SelectCascadeAt(float t, u32& minCascade) const {
        if (!anyHit || t > unionExit) return -1;
        if (monotonicOutward) {
            while (minCascade < cascadeCount && t >= exit[minCascade]) {
                ++minCascade;
            }
            return (minCascade < cascadeCount) ? static_cast<int>(minCascade) : -1;
        }
        for (u32 c = 0; c < cascadeCount; ++c) {
            if (hit[c] && t >= enter[c] && t < exit[c]) return static_cast<int>(c);
        }
        return -1;
    }
};

inline MultiCascadeClipPlan BuildMultiCascadeClipPlanCPU(
    const float o[3], const float d[3],
    const SDFCascadeBox* cascades, u32 cc, float rayMax) {
    MultiCascadeClipPlan plan{};
    plan.cascadeCount = std::min(cc, 3u);
    if (plan.cascadeCount == 0u) return plan;

    bool any = false;
    float uEnter = rayMax;
    float uExit = -1.0f;
    for (u32 c = 0; c < plan.cascadeCount; ++c) {
        if (ClipRayToSDFBoxCPU(o, d, cascades[c], rayMax, plan.enter[c], plan.exit[c])) {
            plan.hit[c] = true;
            any = true;
            uEnter = std::min(uEnter, plan.enter[c]);
            uExit = std::max(uExit, plan.exit[c]);
        }
    }
    plan.anyHit = any;
    plan.unionEnter = any ? uEnter : 0.0f;
    plan.unionExit = any ? uExit : -1.0f;

    bool nested = true;
    for (u32 c = 0; c + 1u < plan.cascadeCount; ++c) {
        if (!IsCascadeContainedCPU(cascades[c], cascades[c + 1u])) {
            nested = false;
            break;
        }
    }
    // Only enable strictly monotonic outward cascade switching when cascades
    // are nested AND the ray originates inside cascade 0 (a convex box cannot
    // be re-entered once exited).
    plan.monotonicOutward = any && nested && plan.hit[0] && IsPointInsideBoxCPU(o, cascades[0]);
    return plan;
}

} // namespace primal::graphics::lumen
