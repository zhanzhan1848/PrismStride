/**
 * @file MetalQuery.h
 * @brief Metal 查询堆实现
 * @details 封装 MTLCounterSampleBuffer 实现时间戳和统计查询，并逐类查询设备 counter 采样能力。
 * @author GameEngine VulkanCPP Team
 * @date 2026-01-07
 * @version 0.2.0
 */

#pragma once

#include "MetalCommon.h"
#include "../../Core/RHITypes.h"

namespace prism::graphics::rhi {

/**
 * @brief Metal 查询类型
 */
enum class MetalQueryType {
    Timestamp,  ///< 时间戳查询
    Occlusion,  ///< 遮挡查询 (使用 MTLVisibilityResultMode)
    Statistics  ///< 统计查询 (Metal 部分支持)
};

/**
 * @brief Metal 设备 counter 采样能力逐类查询结果
 */
struct MetalCounterCapabilities {
    bool hasTimestampCounterSet = false;
    bool atStageBoundary = false;
    bool atDrawBoundary = false;
    bool atDispatchBoundary = false;
    bool atBlitBoundary = false;
};

/**
 * @brief Metal 查询堆
 * @details 封装 MTLCounterSampleBuffer
 */
class MetalQueryPool {
public:
    MetalQueryPool(MTL::Device* device, MetalQueryType type, u32 count);
    ~MetalQueryPool();

    /// 逐类查询 Metal 设备的 timestamp counter set 及各采样点能力。
    static MetalCounterCapabilities QueryCapabilities(MTL::Device* device);

    /// 检查单条 Metal 时间戳样本是否有效（排除 0 与 MTL::CounterErrorValue）。
    static bool IsValidTimestampSample(u64 sample) {
        return sample != 0 && sample != MTL::CounterErrorValue;
    }

    MTL::CounterSampleBuffer* GetNativeBuffer() const { return buffer_; }
    MTL::Buffer* GetVisibilityBuffer() const { return visibilityBuffer_; }
    MTL::Buffer* GetTimestampScratchBuffer() const { return timestampScratchBuffer_; }
    MetalQueryType GetType() const { return type_; }
    u32 GetCount() const { return count_; }
    const MetalCounterCapabilities& GetCapabilities() const { return capabilities_; }

    bool GetResults(u32 firstQuery, u32 queryCount, void* data, size_t stride);

private:
    MTL::CounterSampleBuffer* buffer_{nullptr};
    MTL::Buffer* visibilityBuffer_{nullptr};
    MTL::Buffer* timestampScratchBuffer_{nullptr};
    MetalQueryType type_;
    u32 count_;
    MetalCounterCapabilities capabilities_{};
};

} // namespace prism::graphics::rhi
