#pragma once
#include <cstdlib>
#include <cstring>

namespace primal::graphics::rhi {
// Exact opt-in for saved native candidate evidence only. No rendering writes.
inline bool ddgiNativeAuditEnabled() {
    static const bool enabled = [] {
        const char* dump = std::getenv("DDGI_DUMP");
        return dump && std::strcmp(dump, "2") == 0;
    }();
    return enabled;
}

inline const char* ddgiRecordedComputeAuditPrefix() {
    if (!ddgiNativeAuditEnabled()) return nullptr;
    const char* zero = std::getenv("DDGI_FIRST_ZERO_CROSS");
    const char* prefix = std::getenv("DDGI_FIRST_ZERO_CROSS_AUDIT_PREFIX");
    if (zero &&
        std::strcmp(zero, "1") == 0 && prefix && *prefix) return prefix;
    return std::getenv("DDGI_ANALYTIC_FIRST_RHO_PREFIX");
}
}
