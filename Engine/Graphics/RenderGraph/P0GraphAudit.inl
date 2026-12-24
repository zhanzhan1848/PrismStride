// Included only by RenderGraph.cpp. File I/O and backend queries occur after
// encode timing. Timings still include the small in-recording probes.
#include "P0GraphMemory.h"
#include <locale>

namespace prism::graphics::p0rg {
namespace {
struct Sink {
    std::ofstream file;
    Record record;
    u64 sequence{};
    const RenderGraph* pending{};
};
thread_local Sink* writer = nullptr;

void String(std::ostream& out, const std::string& value) {
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\';
        if (c < 32) {
            constexpr char hex[] = "0123456789abcdef";
            out << "\\u00" << hex[c >> 4] << hex[c & 15];
        } else out << static_cast<char>(c);
    }
    out << '"';
}

void Object(std::ostream& out, RHIDeviceBase& device, ResourceHandle handle, RGResourceType kind,
            const TextureDesc* texture = nullptr, const BufferDesc* buffer = nullptr) {
    const bool valid = handle != handles::INVALID_RESOURCE;
    rhicapture::TextureResolve found{};
    const bool image = valid && kind != RGResourceType::Buffer &&
        rhicapture::ResolveTexture(device, handle, found) && found.hasNativeImage;
    u64 bufferBytes{};
    // Unknown legacy imports can overlap across texture and buffer allocators.
    // In particular, a generational texture must never resolve as a low-32-bit buffer.
    const bool bytes = valid && kind != RGResourceType::Texture &&
        (kind == RGResourceType::Buffer || handle <= UINT32_MAX) &&
        device.GetBufferByteSize(handle, bufferBytes);
    if (kind == RGResourceType::Unknown && image != bytes)
        kind = image ? RGResourceType::Texture : RGResourceType::Buffer;
    out << ",\"handle\":" << handle << ",\"kind\":" << u32(kind)
        << ",\"resolved\":" << (kind == RGResourceType::Texture ? image :
                              kind == RGResourceType::Buffer && bytes);
    if (kind == RGResourceType::Texture) {
        const auto* d = image ? &found.desc : texture;
        if (d) {
            const u32 w = image ? found.width : d->size.x;
            const u32 h = image ? found.height : d->size.y;
            out << ",\"shape\":[" << w << ',' << h << ',' << std::max(1u, d->size.z)
                << ',' << d->mipLevels << ',' << d->arraySize << "],\"format\":" << u32(d->format)
                << ",\"pixel_bytes\":" << lumencompare::PixelBytes(d->format)
                << ",\"usage\":" << u32(d->usage) << ",\"texture_type\":" << u32(d->type)
                << ",\"memory_usage\":" << u32(d->memoryUsage);
            if (texture) out << ",\"declared_extent\":[" << texture->size.x << ',' << texture->size.y << ']';
        }
    } else if (kind == RGResourceType::Buffer) {
        if (bytes || buffer) out << ",\"buffer_bytes\":" << (bytes ? bufferBytes : buffer->size);
        if (buffer) out << ",\"bind_flags\":" << buffer->bindFlags
                        << ",\"buffer_type\":" << u32(buffer->type) << ",\"usage\":" << u32(buffer->usage)
                        << ",\"memory_usage\":" << u32(buffer->memoryUsage);
    }
    auto query = rhicapture::GraphMemorySlot(device.GetPlatform());
    rhicapture::GraphMemory m{};
    out << ",\"native\":";
    if (valid && query && kind != RGResourceType::Unknown &&
        query(device, handle, kind == RGResourceType::Texture, m)) {
        out << "{\"object\":";
        if (m.object) out << m.object;
        else out << "null";
        if (m.hasLayout) out << ",\"tracked_mip0_layout\":" << m.layout;
        if (m.block) {
            out << ",\"allocation\":" << m.allocation << ",\"block\":" << m.block << ",\"offset\":" << m.offset
                << ",\"bytes\":" << m.bytes << ",\"block_bytes\":" << m.blockBytes
                << ",\"memory_type\":" << m.memoryType << ",\"alignment\":";
            if (m.alignment) out << m.alignment;
            else out << "null";
            if (m.requirementsBytes) {
                out << ",\"requirements_bytes\":" << m.requirementsBytes
                    << ",\"memory_type_bits\":" << m.memoryTypeBits
                    << ",\"dedicated_required\":" << m.dedicatedRequired
                    << ",\"dedicated_preferred\":" << m.dedicatedPreferred
                    << ",\"dedicated_allocation\":" << m.dedicatedAllocation;
            }
        }
        out << '}';
    } else out << "null";
}

template<class Rows, class Fn>
void Array(std::ostream& out, const Rows& rows, Fn write) {
    out << '[';
    bool first = true;
    for (const auto& row : rows) {
        if (!first) out << ',';
        first = false;
        write(row);
    }
    out << ']';
}

template<class Pool>
void Publish(Record& r, RHIDeviceBase& device, const Pool& pool, u64 graphFrame) {
    const auto& passes = r.graph->GetPasses();
    auto ordinal = [&](const RenderGraphPass* pass) -> u32 {
        if (!pass) return 0;
        for (u32 i = 0; i < passes.size(); ++i) if (passes[i] == pass) return i + 1;
        return UINT32_MAX;
    };
    const auto& witness = device.FrameSlotCompletions();
    auto& out = writer->file;
    out << "{\"event\":\"graph\",\"schema\":1,\"seq\":" << r.sequence
        << ",\"entry\":\"" << r.entry << "\",\"frame\":" << r.frame << ",\"graph_frame\":" << graphFrame
        << ",\"platform\":" << u32(device.GetPlatform()) << ",\"slot\":" << r.slot
        << ",\"slot_serial\":" << witness.Serial(r.slot) << ",\"slot_published\":" << witness.CanReuse(r.slot, 0)
        << ",\"render\":[" << r.width << ',' << r.height << "],\"target\":[" << r.targetWidth << ',' << r.targetHeight
        << "],\"viewport_changed\":" << r.resized << ",\"enabled\":" << r.enabled
        << ",\"gate\":\"" << r.gate << "\",\"held_filter\":" << r.filter << ",\"map_mask\":" << r.mapMask
        << ",\"directions\":" << r.directions << ",\"samples\":" << r.samples << ",\"kernel\":" << r.kernel
        << ",\"compile_ns\":" << r.compileNs << ",\"encode_ns\":" << r.encodeNs
        << ",\"timestamps\":" << r.graph->AreTimestampsEnabled() << ",\"passes\":";
    auto access = [&](const RGPassResourceDef& edge) {
        out << '[' << edge.resource->GetHandle().index << ',' << u32(edge.state) << ']';
    };
    Array(out, passes, [&](const RenderGraphPass* pass) {
        out << "{\"name\":";
        String(out, pass->GetName());
        out << ",\"type\":" << u32(pass->GetType()) << ",\"read\":";
        Array(out, pass->GetInputs(), access);
        out << ",\"write\":";
        Array(out, pass->GetOutputs(), access);
        out << ",\"pre_barriers\":";
        Array(out, pass->GetBarriers(), [&](const ResourceBarrier& b) {
            out << '[' << b.resource << ',' << u32(b.beforeState) << ',' << u32(b.afterState) << ']';
        });
        out << '}';
    });
    out << ",\"resources\":";
    Array(out, r.graph->GetResources(), [&](const auto& res) {
        const auto* tex = dynamic_cast<const RenderGraphTexture*>(res.get());
        const auto* buf = dynamic_cast<const RenderGraphBuffer*>(res.get());
        out << "{\"id\":" << res->GetHandle().index << ",\"version\":" << res->GetHandle().version << ",\"name\":";
        String(out, res->GetName());
        out << ",\"flags\":" << u32(res->GetFlags()) << ",\"declared_type\":" << u32(res->GetType())
            << ",\"initial\":" << u32(res->GetInitialState()) << ",\"first\":" << ordinal(res->GetFirstPass())
            << ",\"last\":" << ordinal(res->GetLastPass());
        auto kind = res->GetType();
        if (kind == RGResourceType::Unknown && res->GetPhysicalHandle() != handles::INVALID_RESOURCE) {
            // A concrete image binding is better evidence than a numeric lookup
            // when buffer and texture handles share a slot on this backend.
            for (const auto& b : r.bindings)
                if (b.texture == res->GetPhysicalHandle() || b.normal == res->GetPhysicalHandle() ||
                    b.depth == res->GetPhysicalHandle() || b.source == res->GetPhysicalHandle()) {
                    kind = RGResourceType::Texture;
                    break;
                }
        }
        Object(out, device, res->GetPhysicalHandle(), kind,
               tex ? &tex->GetDesc() : nullptr, buf ? &buf->GetDesc() : nullptr);
        out << '}';
    });
    out << ",\"assignments\":";
    Array(out, r.assignments, [&](const Assignment& a) { out << '[' << a.id << ',' << a.reused << ']'; });
    out << ",\"evicted\":";
    Array(out, r.evictions, [&](const Eviction& e) {
        out << '[' << (e.texture ? u32(RGResourceType::Texture) : u32(RGResourceType::Buffer))
            << ',' << e.handle << ']';
    });
    out << ",\"pool\":";
    Array(out, pool, [&](const auto& p) {
        out << "{\"last_used\":" << p.lastUsedFrame;
        Object(out, device, p.handle, p.isTexture ? RGResourceType::Texture : RGResourceType::Buffer,
               p.isTexture ? &p.texDesc : nullptr, p.isTexture ? nullptr : &p.bufDesc);
        out << '}';
    });
    out << ",\"bindings\":";
    Array(out, r.bindings, [&](const Binding& b) {
        out << "{\"stage\":\"" << b.stage << "\",\"pass\":" << b.pass << ",\"slot\":" << b.slot
            << ",\"set\":" << b.set << ",\"binding\":" << b.binding << ",\"texture\":" << b.texture;
        if (b.gx || b.gy) out << ",\"groups\":[" << b.gx << ',' << b.gy << "],\"source\":" << b.source
                             << ",\"normal\":" << b.normal << ",\"depth\":" << b.depth
                             << ",\"globals\":" << b.globals << ",\"params\":" << b.params;
        out << '}';
    });
    out << ",\"ssao_barriers\":";
    Array(out, r.ssaoBarriers, [&](const ResourceBarrier& b) {
        out << '[' << b.resource << ',' << u32(b.beforeState) << ',' << u32(b.afterState) << ']';
    });
    out << ",\"capture_ordinal\":" << (lumencompare::enabled ? lumencompare::ordinal : 0)
        << ",\"copies\":[";
    for (size_t i = r.captureBase; i < lumencompare::items.size(); ++i) {
        const auto& item = lumencompare::items[i];
        if (i != r.captureBase) out << ',';
        out << "{\"pass\":";
        String(out, item.pass);
        out << ",\"name\":";
        String(out, item.name);
        out << ",\"status\":";
        String(out, item.status);
        out << ",\"id\":" << item.index << ",\"version\":" << item.version
            << ",\"source\":" << item.physical << ",\"bytes\":" << item.bytes
            << ",\"staging\":" << item.staging << ",\"staging_bytes\":" << item.stagingBytes << '}';
    }
    out << "]}\n" << std::flush;
    writer->pending = r.graph;
    if (!out) PRIMAL_LOG_STREAM(Error, "RG") << "[P0Graph] graph write failed";
}
} // namespace

Scope::Scope(const RenderGraph* graph, const char* entry, u64 frame, u32 slot,
             u32 width, u32 height, u32 targetWidth, u32 targetHeight, bool resized, bool enabled) {
    static const char* auditPath = []() -> const char* {
        const char* path = std::getenv("PRIMAL_P0_RG_TRACE");
        if (path && *path) return path;
        const char* p3 = std::getenv("PRIMAL_P3_RG_AUDIT");
        return p3 && std::strcmp(p3, "1") == 0 ? std::getenv("PRIMAL_P3_RG_TRACE") : nullptr;
    }();
    if (!auditPath || !*auditPath || !graph || active) return;
    static thread_local Sink sink;
    if (!writer) {
        writer = &sink;
        sink.file.imbue(std::locale::classic());
        sink.file.open(auditPath, std::ios::app);
        if (!sink.file) PRIMAL_LOG_STREAM(Error, "RG") << "[P0Graph] cannot open audit file";
    }
    if (!sink.file) return;
    auto& r = sink.record;
    r = Record{};
    r.graph = graph;
    r.entry = entry;
    r.sequence = ++sink.sequence;
    r.frame = frame;
    r.slot = slot;
    r.width = width;
    r.height = height;
    r.targetWidth = targetWidth;
    r.targetHeight = targetHeight;
    r.resized = resized;
    r.enabled = enabled;
    active = &r;
    owns = true;
}

void Submitted(const RenderGraph* graph, u32 slot, SyncHandle fence, bool submitted) {
    if (!writer || writer->pending != graph || !graph) return;
    writer->file << "{\"event\":\"submit\",\"seq\":" << writer->record.sequence << ",\"slot\":" << slot
                 << ",\"fence\":" << fence << ",\"submitted\":" << submitted << "}\n" << std::flush;
    writer->pending = nullptr;
    if (!writer->file) PRIMAL_LOG_STREAM(Error, "RG") << "[P0Graph] submission write failed";
}
} // namespace prism::graphics::p0rg
