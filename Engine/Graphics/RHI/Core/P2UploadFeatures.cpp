#include "P2UploadFeatures.h"

#include "Engine/Common/CoreLogStream.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace prism::graphics::rhi::p2_upload {
namespace {

bool EnvTruthy(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && std::strcmp(v, "0") != 0;
}

std::uint32_t EnvU32(const char* name, std::uint32_t fallback) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (!end || end == v || *end != '\0' || parsed == 0 || parsed > 10000ul) return fallback;
    return static_cast<std::uint32_t>(parsed);
}

// 0 = armed, 1 = a batch publish succeeded, -1 = failed or sync-only.
std::atomic<int> g_batchLatch{0};
// 0 = armed, 1 = a dynamic UBO bind succeeded, -1 = adopt failed.
std::atomic<int> g_uboLatch{0};

int BatchLatch() {
    return g_batchLatch.load(std::memory_order_acquire);
}

void SetBatchLatch(bool effective) {
    g_batchLatch.store(effective ? 1 : -1, std::memory_order_release);
}

int UboLatch() {
    return g_uboLatch.load(std::memory_order_acquire);
}

void SetUboLatch(bool effective) {
    g_uboLatch.store(effective ? 1 : -1, std::memory_order_release);
}

} // namespace

FeatureState QueryFeatures() {
    FeatureState state{};
    state.gRequested = EnvTruthy("PRIMAL_P2_GEOMETRY_BATCH");
    state.uRequested = EnvTruthy("PRIMAL_P2_DYNAMIC_UBO");
    state.denseStream = EnvTruthy("PRIMAL_P2_DENSE_STREAM");
    state.denseStreamInterval = EnvU32("PRIMAL_P2_DENSE_STREAM_INTERVAL", 45);
    const int latch = BatchLatch();
    const bool implemented = GeometryBatchUploadImplemented();
    if (!state.gRequested || !implemented || latch < 0) state.gEffective = false;
    else state.gEffective = true;
    const int uLatch = UboLatch();
    const bool uImplemented = DynamicUboImplemented();
    if (!state.uRequested || !uImplemented || uLatch < 0) state.uEffective = false;
    else state.uEffective = true;
    return state;
}

void NoteGeometryBatchEffective(bool effective) {
    SetBatchLatch(effective);
}

void NoteDynamicUboEffective(bool effective) {
    SetUboLatch(effective);
}

void LogFeatureState(const FeatureState& state) {
    PRIMAL_LOG_STREAM(Info, "RHI")
        << "[P2Upload] g_requested=" << int(state.gRequested)
        << " g_effective=" << int(state.gEffective)
        << " u_requested=" << int(state.uRequested)
        << " u_effective=" << int(state.uEffective)
        << " dense=" << int(state.denseStream)
        << " interval=" << state.denseStreamInterval
        << std::endl;
}

} // namespace prism::graphics::rhi::p2_upload
