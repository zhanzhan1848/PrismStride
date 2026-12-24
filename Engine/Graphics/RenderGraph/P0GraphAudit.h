#pragma once
// Opt-in, one StandardRenderPipeline and one render thread per capture.
// This observer never adds graph edges, waits, barriers, resource creation or GPU work.
#include "RenderGraph.h"
#include <chrono>

namespace prism::graphics::p0rg {
using namespace rendergraph;
using namespace rhi;
using Clock = std::chrono::steady_clock;

struct Eviction { ResourceHandle handle; bool texture; };
struct Assignment { u32 id; bool reused; };
struct Binding {
    const char* stage;
    u32 pass, slot, binding;
    DescriptorSetHandle set;
    ResourceHandle texture;
    u32 gx{}, gy{};
    ResourceHandle source{handles::INVALID_RESOURCE}, normal{handles::INVALID_RESOURCE},
                   depth{handles::INVALID_RESOURCE}, globals{handles::INVALID_RESOURCE},
                   params{handles::INVALID_RESOURCE};
};
struct Record {
    const RenderGraph* graph{};
    const char *entry{}, *gate{"not_visited"};
    u64 sequence{}, frame{}, compileNs{}, encodeNs{};
    u32 slot{}, width{}, height{}, targetWidth{}, targetHeight{}, pass{};
    bool resized{}, enabled{};
    ResourceHandle filter{handles::INVALID_RESOURCE};
    u32 mapMask{}, directions{}, samples{}, kernel{};
    Clock::time_point encodeStart{};
    size_t captureBase{};
    utl::vector<Assignment> assignments;
    utl::vector<Binding> bindings;
    utl::vector<ResourceBarrier> ssaoBarriers;
    utl::vector<Eviction> evictions;
};

inline thread_local Record* active = nullptr;
inline Record* Match(const RenderGraph* graph) {
    return active && active->graph == graph ? active : nullptr;
}

struct Scope {
    bool owns{};
    Scope(const RenderGraph* graph, const char* entry, u64 frame, u32 slot,
          u32 width, u32 height, u32 targetWidth, u32 targetHeight, bool resized, bool enabled);
    ~Scope() { if (owns) active = nullptr; }
};
void Submitted(const RenderGraph* graph, u32 slot, SyncHandle fence, bool submitted);

struct CompileTimer {
    Record* record;
    Clock::time_point start;
    explicit CompileTimer(const RenderGraph* graph)
        : record(Match(graph)), start(record ? Clock::now() : Clock::time_point{}) {}
    ~CompileTimer() {
        if (record) record->compileNs =
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    }
};
inline void Gate(const RenderGraph* graph, bool initialized, bool added, ResourceHandle filter) {
    if (auto* r = Match(graph)) {
        r->filter = filter;
        r->gate = added ? "added" : !r->enabled ? "disabled" :
                  initialized ? "not_needed" : "not_initialized";
    }
}
} // namespace prism::graphics::p0rg
