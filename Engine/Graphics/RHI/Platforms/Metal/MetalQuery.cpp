/**
 * @file MetalQuery.cpp
 * @brief Metal 查询堆实现
 * @author GameEngine VulkanCPP Team
 * @date 2026-01-07
 * @version 0.2.0
 */

#include "MetalQuery.h"
#include <cstring>
#include <iostream>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::rhi {

MetalCounterCapabilities MetalQueryPool::QueryCapabilities(MTL::Device* device) {
    MetalCounterCapabilities caps{};
    if (!device) return caps;

    caps.atStageBoundary = device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary);
    caps.atDrawBoundary = device->supportsCounterSampling(MTL::CounterSamplingPointAtDrawBoundary);
    caps.atDispatchBoundary = device->supportsCounterSampling(MTL::CounterSamplingPointAtDispatchBoundary);
    caps.atBlitBoundary = device->supportsCounterSampling(MTL::CounterSamplingPointAtBlitBoundary);

    NS::Array* counterSets = device->counterSets();
    if (counterSets) {
        NS::String* tsName = NS::String::string("timestamp", NS::UTF8StringEncoding);
        for (NS::UInteger i = 0; i < counterSets->count(); ++i) {
            MTL::CounterSet* set = static_cast<MTL::CounterSet*>(counterSets->object(i));
            if (set && set->name() && set->name()->isEqualToString(tsName)) {
                caps.hasTimestampCounterSet = true;
                break;
            }
        }
    }
    return caps;
}

MetalQueryPool::MetalQueryPool(MTL::Device* device, MetalQueryType type, u32 count)
    : type_(type), count_(count) {
    if (!device || count == 0) return;

    capabilities_ = QueryCapabilities(device);

    if (type == MetalQueryType::Timestamp) {
        if (!capabilities_.hasTimestampCounterSet) {
            PRIMAL_LOG_STREAM(Warn, "RHI")
                << "[MetalQueryPool] Device has no 'timestamp' counter set; GPU encoder timestamps unsupported"
                << std::endl;
            return;
        }

        MTL::CounterSampleBufferDescriptor* desc = MTL::CounterSampleBufferDescriptor::alloc()->init();
        desc->setCounterSet(nullptr);
        desc->setLabel(NS::String::string("Timestamp Query Pool", NS::UTF8StringEncoding));
        desc->setStorageMode(MTL::StorageModeShared);
        desc->setSampleCount(count);

        NS::Array* counterSets = device->counterSets();
        if (counterSets) {
            NS::String* tsName = NS::String::string("timestamp", NS::UTF8StringEncoding);
            for (NS::UInteger i = 0; i < counterSets->count(); ++i) {
                MTL::CounterSet* set = static_cast<MTL::CounterSet*>(counterSets->object(i));
                if (set && set->name() && set->name()->isEqualToString(tsName)) {
                    desc->setCounterSet(set);
                    break;
                }
            }
        }

        NS::Error* error = nullptr;
        buffer_ = device->newCounterSampleBuffer(desc, &error);
        if (error) {
            PRIMAL_LOG_STREAM(Error, "RHI")
                << "Failed to create timestamp query pool: "
                << error->localizedDescription()->utf8String() << std::endl;
        } else if (buffer_ && capabilities_.atStageBoundary &&
                   (!capabilities_.atBlitBoundary || !capabilities_.atDispatchBoundary)) {
            timestampScratchBuffer_ = device->newBuffer(16, MTL::ResourceStorageModePrivate);
            if (timestampScratchBuffer_) {
                timestampScratchBuffer_->setLabel(
                    NS::String::string("Timestamp Stage-Boundary Anchor", NS::UTF8StringEncoding));
            }
        }

        desc->release();
    } else if (type == MetalQueryType::Occlusion) {
        visibilityBuffer_ = device->newBuffer(count * sizeof(u64), MTL::ResourceStorageModeShared);
        if (visibilityBuffer_) {
            visibilityBuffer_->setLabel(NS::String::string("Occlusion Query Pool", NS::UTF8StringEncoding));
        }
    }
}

MetalQueryPool::~MetalQueryPool() {
    if (buffer_) {
        buffer_->release();
        buffer_ = nullptr;
    }
    if (visibilityBuffer_) {
        visibilityBuffer_->release();
        visibilityBuffer_ = nullptr;
    }
    if (timestampScratchBuffer_) {
        timestampScratchBuffer_->release();
        timestampScratchBuffer_ = nullptr;
    }
}

bool MetalQueryPool::GetResults(u32 firstQuery, u32 queryCount, void* data, size_t stride) {
    if (queryCount == 0 || firstQuery + queryCount > count_) return false;
    if (!data || stride < sizeof(u64)) return false;

    if (type_ == MetalQueryType::Timestamp && buffer_) {
        NS::Range range = NS::Range(firstQuery, queryCount);
        NS::Data* resultData = buffer_->resolveCounterRange(range);
        if (!resultData || resultData->length() < static_cast<NS::UInteger>(queryCount * sizeof(u64))) {
            return false;
        }
        const u64* samples = static_cast<const u64*>(resultData->bytes());
        // A single CounterErrorValue would poison the graph's tick bound.
        // Only expose a range after every requested sample is available.
        for (u32 i = 0; i < queryCount; ++i) {
            if (!IsValidTimestampSample(samples[i])) return false;
        }

        if (stride == sizeof(u64)) {
            std::memcpy(data, samples, queryCount * sizeof(u64));
        } else {
            u8* dst = static_cast<u8*>(data);
            for (u32 i = 0; i < queryCount; ++i) {
                std::memcpy(dst, samples + i, sizeof(u64));
                dst += stride;
            }
        }
        return true;
    } else if (type_ == MetalQueryType::Occlusion && visibilityBuffer_) {
        const u8* src = static_cast<const u8*>(visibilityBuffer_->contents()) + firstQuery * sizeof(u64);
        u8* dst = static_cast<u8*>(data);
        for (u32 i = 0; i < queryCount; ++i) {
            std::memcpy(dst, src, sizeof(u64));
            src += sizeof(u64);
            dst += stride;
        }
        return true;
    }

    return false;
}

} // namespace prism::graphics::rhi
