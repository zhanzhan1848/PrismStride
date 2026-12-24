#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace prism::graphics::rhi {

struct DawnLimitValues {
    uint64_t maxBufferSize = 256ull * 1024ull * 1024ull;
    uint64_t maxStorageBufferBindingSize = 128ull * 1024ull * 1024ull;
    uint32_t maxUniformBufferBindingSize = 64u * 1024u;
    uint32_t maxStorageBuffersPerShaderStage = 8u;
    uint32_t maxStorageTexturesPerShaderStage = 8u;
    uint32_t maxTextureDimension3D = 256u;
};

struct DawnLimitClampEntry {
    const char* name = "";
    uint64_t requested = 0;
    uint64_t supported = 0;
};

struct DawnLimitsNegotiationResult {
    DawnLimitValues negotiated{};
    bool capabilityUnsupported = false;
    bool storageTextures8SlotSupported = true;
    bool lowStorageTextureFallbackActive = false;
    std::vector<DawnLimitClampEntry> unsupportedLimits;

    std::string FormatCapabilityUnsupportedLog(const std::string& adapterName) const {
        if (!capabilityUnsupported) {
            return {};
        }
        std::ostringstream oss;
        oss << "[DawnDevice] capability unsupported on adapter '"
            << (adapterName.empty() ? "unknown" : adapterName) << "': ";
        for (size_t i = 0; i < unsupportedLimits.size(); ++i) {
            if (i > 0) oss << "; ";
            const auto& entry = unsupportedLimits[i];
            oss << entry.name << " requested=" << entry.requested
                << " supported=" << entry.supported;
        }
        if (lowStorageTextureFallbackActive) {
            oss << " -> activating low-storage-texture fallback path (<8 slots)";
        }
        return oss.str();
    }
};

inline DawnLimitValues DefaultDesiredDawnLimits() {
    DawnLimitValues desired{};
    desired.maxBufferSize = 256ull * 1024ull * 1024ull;
    desired.maxStorageBufferBindingSize = 128ull * 1024ull * 1024ull;
    desired.maxUniformBufferBindingSize = 64u * 1024u;
    desired.maxStorageBuffersPerShaderStage = 8u;
    desired.maxStorageTexturesPerShaderStage = 8u;
    desired.maxTextureDimension3D = 256u;
    return desired;
}

// Negotiate requiredLimits against adapter-supported limits:
// - Never request a limit greater than what the adapter supports.
// - When the adapter meets or exceeds desired limits (e.g. hardware >= 8 storage textures),
//   keep the adapter's full supported value without downgrading.
// - When the adapter falls short (e.g. SwiftShader maxStorageTexturesPerShaderStage = 4),
//   clamp to adapter's actual limit, record capabilityUnsupported, and activate the
//   low-storage-texture fallback path rather than falsely claiming 8-slot support.
inline DawnLimitsNegotiationResult NegotiateDawnDeviceLimits(
    const DawnLimitValues& adapterLimits,
    const DawnLimitValues& desiredLimits = DefaultDesiredDawnLimits()) {
    DawnLimitsNegotiationResult result{};
    result.negotiated = adapterLimits;

    auto checkU64 = [&](const char* name, uint64_t supported, uint64_t desired, uint64_t& outVal) {
        if (supported < desired) {
            outVal = supported;
            result.capabilityUnsupported = true;
            result.unsupportedLimits.push_back({name, desired, supported});
        } else {
            outVal = supported;
        }
    };

    auto checkU32 = [&](const char* name, uint32_t supported, uint32_t desired, uint32_t& outVal) {
        if (supported < desired) {
            outVal = supported;
            result.capabilityUnsupported = true;
            result.unsupportedLimits.push_back({name, desired, supported});
        } else {
            outVal = supported;
        }
    };

    checkU64("maxBufferSize",
             adapterLimits.maxBufferSize,
             desiredLimits.maxBufferSize,
             result.negotiated.maxBufferSize);
    checkU64("maxStorageBufferBindingSize",
             adapterLimits.maxStorageBufferBindingSize,
             desiredLimits.maxStorageBufferBindingSize,
             result.negotiated.maxStorageBufferBindingSize);
    checkU32("maxUniformBufferBindingSize",
             adapterLimits.maxUniformBufferBindingSize,
             desiredLimits.maxUniformBufferBindingSize,
             result.negotiated.maxUniformBufferBindingSize);
    checkU32("maxStorageBuffersPerShaderStage",
             adapterLimits.maxStorageBuffersPerShaderStage,
             desiredLimits.maxStorageBuffersPerShaderStage,
             result.negotiated.maxStorageBuffersPerShaderStage);
    checkU32("maxStorageTexturesPerShaderStage",
             adapterLimits.maxStorageTexturesPerShaderStage,
             desiredLimits.maxStorageTexturesPerShaderStage,
             result.negotiated.maxStorageTexturesPerShaderStage);
    checkU32("maxTextureDimension3D",
             adapterLimits.maxTextureDimension3D,
             desiredLimits.maxTextureDimension3D,
             result.negotiated.maxTextureDimension3D);

    if (desiredLimits.maxStorageTexturesPerShaderStage >= 8u &&
        adapterLimits.maxStorageTexturesPerShaderStage < 8u) {
        result.storageTextures8SlotSupported = false;
        result.lowStorageTextureFallbackActive = true;
    }

    return result;
}

inline bool IsDawnSoftwareAdapterName(const std::string& adapterName) {
    if (adapterName.empty()) {
        return false;
    }
    std::string lower;
    lower.reserve(adapterName.size());
    for (unsigned char ch : adapterName) {
        lower.push_back(static_cast<char>(std::tolower(ch)));
    }
    static constexpr const char* kSoftwareTokens[] = {
        "swiftshader",
        "llvmpipe",
        "lavapipe",
        "software",
        "basic render",
        "warp",
        "cpu",
    };
    for (const char* token : kSoftwareTokens) {
        if (lower.find(token) != std::string::npos) {
            return true;
        }
    }
    return false;
}

struct DawnQueueWaitPolicy {
    uint32_t timeoutMs = 5000u;
    uint32_t initialSleepMs = 1u;
    uint32_t maxSleepMs = 1u;

    uint32_t SleepMsForElapsed(uint32_t elapsedMs) const {
        if (maxSleepMs <= initialSleepMs) {
            return initialSleepMs;
        }
        if (elapsedMs < 50u) {
            return initialSleepMs;
        }
        if (elapsedMs < 500u) {
            return std::min(maxSleepMs, std::max(initialSleepMs, 4u));
        }
        if (elapsedMs < 2000u) {
            return std::min(maxSleepMs, std::max(initialSleepMs, 8u));
        }
        return maxSleepMs;
    }
};

inline constexpr uint32_t kDawnWarmupQueueWaitTimeoutMs = 15000u;

// Select queue completion wait timeout & polling cadence.
// - Native hardware keeps the existing 5s timeout and 1ms sleep unchanged.
// - Emscripten hardware keeps 5s timeout but avoids tight emscripten_sleep(0)
//   starving the browser event loop / GPU IPC.
// - Software adapters (SwiftShader/llvmpipe) get an extended 30s timeout and
//   gentle sleep backoff so CPU-emulated compute dispatches do not falsely
//   time out or starve the Chromium GPU process watchdog.
inline DawnQueueWaitPolicy SelectDawnQueueWaitPolicy(bool isEmscripten, bool isSoftwareAdapter) {
    DawnQueueWaitPolicy policy{};
    if (!isEmscripten) {
        policy.timeoutMs = isSoftwareAdapter ? 30000u : 5000u;
        policy.initialSleepMs = 1u;
        policy.maxSleepMs = isSoftwareAdapter ? 4u : 1u;
        return policy;
    }
    if (isSoftwareAdapter) {
        policy.timeoutMs = 30000u;
        policy.initialSleepMs = 2u;
        policy.maxSleepMs = 16u;
        return policy;
    }
    policy.timeoutMs = 5000u;
    policy.initialSleepMs = 1u;
    policy.maxSleepMs = 4u;
    return policy;
}

// Cold-compile warmup submission policy: extends only warmup submissions to 15s
// while keeping steady-state frame budgets strictly at 5000ms via SelectDawnQueueWaitPolicy.
inline DawnQueueWaitPolicy SelectDawnWarmupQueueWaitPolicy(bool isEmscripten, bool isSoftwareAdapter) {
    DawnQueueWaitPolicy policy = SelectDawnQueueWaitPolicy(isEmscripten, isSoftwareAdapter);
    policy.timeoutMs = std::max(policy.timeoutMs, kDawnWarmupQueueWaitTimeoutMs);
    return policy;
}

} // namespace prism::graphics::rhi
