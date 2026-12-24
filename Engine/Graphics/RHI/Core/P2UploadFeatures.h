#pragma once

#include <cstdint>

namespace prism::graphics::rhi::p2_upload {

// P2.0 feature switches. Requested via env. G and U each have an adopt latch:
// until the first note, effective follows the request when the implementation
// is linked. A later adopt failure clears effective. Independent rollback.
struct FeatureState {
    bool gRequested{};
    bool gEffective{};
    bool uRequested{};
    bool uEffective{};
    bool denseStream{};
    std::uint32_t denseStreamInterval{45};
};

FeatureState QueryFeatures();
// Logs one line: [P2Upload] g_requested=.. g_effective=.. u_requested=.. u_effective=.. dense=..
void LogFeatureState(const FeatureState& state);

// P2.2: the vertex batch publisher is linked into this binary.
bool GeometryBatchUploadImplemented();
// Latch the latest load outcome. Until the first note, QueryFeatures stays
// armed (g_effective follows g_requested when the publisher is linked).
// A later failure or sync-only fallback clears g_effective.
void NoteGeometryBatchEffective(bool effective);

// P2.3: dynamic UBO slice path is linked. Same latch as G.
bool DynamicUboImplemented();
void NoteDynamicUboEffective(bool effective);

} // namespace prism::graphics::rhi::p2_upload
