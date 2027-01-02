#pragma once

#include "Engine/Graphics/RHI/Core/RHIMeshAsset.h"
#include "DagResidentLayout.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
#include <future>
#endif
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <vector>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#endif

namespace prism::graphics::nanite {

inline u64 DagClusterPayloadBytes(u32 vertex_count, u32 triangle_count) noexcept {
    const u64 tri_bytes = u64(triangle_count) * 3u;
    return u64(vertex_count) * sizeof(u32) + ((tri_bytes + 3u) & ~3ull);
}

struct DagPosition { float x, y, z; };
struct DagVertexElement {
    u32 colorTSign, normal, tangent, padding;
    math::v2 uv;
};
static_assert(sizeof(DagPosition) == 12 && sizeof(DagVertexElement) == 24);

// The source stores X in the low halfword. Vertex pulling expects X at
// the top. Both the 20-byte and SIMD-padded 24-byte formats end in UV.
inline void PackDagElement(DagVertexElement& result, const u8* src, u32 stride) {
    std::memcpy(&result, src, 12);
    result.normal = (result.normal >> 16) | (result.normal << 16);
    result.tangent = (result.tangent >> 16) | (result.tangent << 16);
    result.padding = 0;
    std::memcpy(&result.uv, src + stride - 8, 8);
}

inline DagVertexElement PackDagElement(const u8* src, u32 stride) {
    DagVertexElement result;
    PackDagElement(result, src, stride);
    return result;
}

// Darwin may cache large freed heap blocks for the lifetime of the
// process. A dense cut needs these arrays only until publication. Keep
// small updates on the heap and unmap large transient arrays on release.
template<class T>
struct DagStagingDelete {
    size_t mappedBytes{};
    void operator()(T* data) const noexcept {
#if defined(__APPLE__)
        if (mappedBytes) {
            ::munmap(data, mappedBytes);
            return;
        }
#endif
        delete[] data;
    }
};

template<class T> using DagStaging = std::unique_ptr<T[], DagStagingDelete<T>>;

template<class T>
DagStaging<T> AllocateDagStaging(size_t count) {
#if defined(__APPLE__)
    static_assert(std::is_trivially_destructible_v<T> && std::is_nothrow_default_constructible_v<T>);
    constexpr size_t minBytes = 128 * 1024;
    if (count <= SIZE_MAX / sizeof(T) && count * sizeof(T) >= minBytes) {
        const size_t bytes = count * sizeof(T);
        void* memory = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (memory != MAP_FAILED)
            return DagStaging<T>(::new (memory) T[count], DagStagingDelete<T>{bytes});
    }
#endif
    return DagStaging<T>(new T[count]);
}

// Exact-size storage for a file page or the combined upload. Index
// payloads are always overwritten in full. Triangle padding is zeroed
// for the final aligned storage word (and between compacted meshes).
struct DagIndexPayload {
    DagStaging<u32> indexStorage;
    DagStaging<u8> triangleStorage;
    std::span<u32> indices;
    std::span<u8> triangles;

    void Allocate(size_t vertexRefs, size_t triangleBytes) {
        // Group pages stay on the heap. Let large combined uploads
        // release their backing pages on publication or a dense retry.
        indexStorage = AllocateDagStaging<u32>(vertexRefs);
        triangleStorage = AllocateDagStaging<u8>(triangleBytes);
        // Anonymous mappings start zeroed. Heap allocations need explicit
        // padding initialization even after recycling an earlier cut.
        if (!triangleStorage.get_deleter().mappedBytes)
            std::fill_n(triangleStorage.get(), triangleBytes, u8{});
        indices = {indexStorage.get(), vertexRefs};
        triangles = {triangleStorage.get(), triangleBytes};
    }
};

// A generation owns all CPU upload sources together. The RHI thread publishes
// its handles and residency words only if every upload succeeds.
struct DagCompactCut : DagIndexPayload {
    std::vector<u32> resident;
    std::vector<rhi::RHIMeshlet> headers;
    // The upper bound counts duplicate references. Allocate without
    // touching unused pages. Dense uploads use a compact prefix. A patch
    // may read only its own initialized subrange of the staging spans.
    DagStaging<DagPosition> positionStorage;
    DagStaging<DagVertexElement> elementStorage;
    std::span<DagPosition> positions;
    std::span<DagVertexElement> elements;
    u64 generation{}, bytesRead{}, pageBytes{};
    u32 reads{}, evictions{}, failedGroup{UINT32_MAX};
    double readMs{}, buildMs{};
    bool valid{}, cancelled{}, repack{}, coldBatch{};
    u32 reusedMeshes{};
    // On a cold cut, including a delta to a different spare, the worker has
    // only immutable offsets. The render thread reads the static suffix
    // from the matching live bank immediately before uploading the new one.
    std::shared_ptr<const DagResidentLayout> donor;
    struct RetainedVertex { u32 destination, indexOffset; };
    std::vector<u8> copyMesh;
    DagStaging<RetainedVertex> retained;
    std::vector<std::span<RetainedVertex>> copies;

    // A dense bank with an immutable donor can gather directly into
    // its mapped destination. Staging offsets still name worker slices,
    // including gaps. Never upload a gap or the donor's animated prefix.
    bool gatherDense{};
    bool GatherDenseRows(void* dest, const void* staged, const void* previous,
                         size_t stride, size_t stagedCount, size_t destCount) const {
        if (!gatherDense || !layout || !donor || !dest || !staged || !previous ||
            copyMesh.size() != donor->meshes.size() || copyMesh.size() != layout->meshes.size())
            return false;
        size_t cursor = layout->pinned.vertex;
        for (const auto& patch : patches) {
            if (patch.mesh >= copyMesh.size()) return false;
            const auto& mesh = layout->meshes[patch.mesh];
            const auto& old = donor->meshes[patch.mesh];
            const bool copy = copyMesh[patch.mesh] != 0;
            const size_t src = copy ? old.offset.vertex : patch.staging.vertex;
            const size_t n = mesh.count.vertex;
            if (mesh.offset.vertex != cursor || cursor + n > destCount ||
                src + n > (copy ? donor->capacity.vertex : stagedCount) ||
                (copy && (src < donor->pinned.vertex || old.count.vertex != n))) return false;
            std::memcpy(static_cast<u8*>(dest) + cursor * stride,
                        static_cast<const u8*>(copy ? previous : staged) + src * stride, n * stride);
            cursor += n;
        }
        return cursor == destCount;
    }

    bool RestoreStaticRows(std::span<const u32> refs, std::span<const DagPosition> pos,
                           std::span<const DagVertexElement> attr) const;

    u64 vertexReadBytes{}, remapBytes{}, attributeScratchBytes{};
    double vertexReadMs{};
    std::shared_ptr<const DagResidentLayout> base;
    std::shared_ptr<DagResidentLayout> layout;
    std::vector<DagUploadPatch> patches;
    // Sorted half-open meshlet ranges in the target bank. Never diff
    // against the currently displayed bank: it can be several cuts newer.
    struct HeaderRange { size_t begin, end; };
    std::vector<HeaderRange> headerRanges;

    void AddHeaderRange(size_t begin, size_t end) {
        // Coalesce small gaps to avoid issuing an RHI call for every root.
        constexpr size_t gap = 512 / sizeof(rhi::RHIMeshlet);
        if (!headerRanges.empty() && begin <= headerRanges.back().end + gap)
            headerRanges.back().end = end;
        else headerRanges.push_back({begin, end});
    }
};

// A sequencer may announce the destination of a cut a few frames ahead.
// Keep rendering the published cut while the single worker prepares it.
// Never display the predicted view on cancellation, expiry or an unrelated cut.
struct DagViewHint {
    math::m4x4 target{};
    u32 remaining{};
    bool holding{};

    bool Select(const math::m4x4& current, bool& discontinuity) {
        const bool wasHolding = holding;
        holding = remaining && !discontinuity && std::memcmp(&current, &target, sizeof(current));
        if (holding) --remaining;
        else remaining = 0;
        discontinuity |= wasHolding || holding;
        return holding;
    }
};

// One worker per active scene at most. It alone mutates the page cache. A
// failed read or stale request cannot expose an incomplete cut to any view.
struct DagGeometryStream {
    utl::vector<rhi::RHIMeshlet> bindHeaders;
    using Clock = std::chrono::steady_clock;
    struct Page {
        std::shared_ptr<const rhi::DagPageSource> source;
        u32 local{}, firstVertex{}, firstTriangle{}, positionBase{};
        DagIndexPayload payload;
        u32 sourceIndex{UINT32_MAX};
        float pageCost{1.f}; // immutable after registration, independent of payload eviction
    };
    // The content registry owns immutable source bytes. A lease survives
    // scene unload and ID recycling until the last worker has joined.
    std::vector<std::shared_ptr<const rhi::RHIMeshAsset>> meshes;
    u64 leasedPositions{};
    std::vector<u32> localRemap;
    std::atomic<bool> cancel{false};
    u64 pendingGeneration{};
    bool discardPending{}, targetingBank{};
    // Remember one quiet view without retaining its resources. The layout
    // expires with the spare (including failed uploads and scene teardown).
    std::weak_ptr<const DagResidentLayout> settled;
    u64 lastPublication{UINT64_MAX};
    static constexpr u64 QuietFrames = 2 * rhi::MAX_FRAMES_IN_FLIGHT;
    u64 heldFrames{}, lastChange{}, lastSelection{}, firstDeferred{UINT64_MAX};
    bool turning{}, stopped{}, settledStop{};

    void ObservePublication(const std::shared_ptr<const DagResidentLayout>& previous) {
        if (previous && lastPublication != UINT64_MAX && requestedFrame > lastPublication) {
            // A slow pan may go several frames without crossing a group
            // boundary. Preserve a real stop until another stop replaces it.
            const auto age = requestedFrame - lastPublication;
            if (age >= QuietFrames && (stopped || !settledStop || settled.expired())) {
                settled = previous;
                settledStop = stopped;
            }
        }
        firstDeferred = UINT64_MAX;
        stopped = false;
        heldFrames = 0;
        lastPublication = requestedFrame;
    }

    void ObserveView(const math::m4x4& view, u64 frame, u64 generation, bool discontinuity) {
        if (requestedFrame != UINT64_MAX && frame == requestedFrame + 1 && !discontinuity &&
            !std::memcmp(&requestedView, &view, sizeof(view))) {
            if (++heldFrames >= QuietFrames) stopped = true;
        } else heldFrames = 0;
        requestedView = view;
        if (lastSelection != generation) {
            lastSelection = generation;
            lastChange = frame;
        }
    }

    // Avoid trading the sole writable working bank for a handful of
    // oscillating groups while crossing a visibility boundary. A stopped
    // view, a turn, a hint or a real cut always makes immediate progress.
    bool CoalesceSmallChange(u64 frame, const std::vector<u32>& bits, const utl::vector<u32>& active) {
        if (turning || heldFrames || hint.holding || frame == cutFrame ||
            frame < lastChange || frame - lastChange >= QuietFrames ||
            bits.size() != active.size()) return false;
        // At most ~0.2% of the hierarchy, capped at one small mesh batch.
        // Even continuously changing demand must make bounded progress.
        const size_t limit = std::min<size_t>(16, bits.size() / 512);
        size_t changes = 0;
        for (size_t i = 0; i < bits.size(); ++i)
            if (bits[i] != active[i] && ++changes > limit) return false;
        if (!changes) return false;
        if (firstDeferred == UINT64_MAX) firstDeferred = frame;
        return frame >= firstDeferred && frame - firstDeferred < 2 * QuietFrames;
    }

    // First-order change of the projected frustum edge under rotation.
    // Limit the shift to the existing guard so the trailing plane still
    // covers the current view. Translation is absent from the view axes.
    static f32 GuardShift(const math::m4x4& previous, const math::m4x4& current, u32 axis,
                          f32 projection, f32 forward, f32 guard, f32 centerOffset) {
        // Off-axis projections (including subpixel jitter) already spend
        // part of the symmetric margin. Never borrow that portion.
        const f32 available = std::max(0.f, guard - std::abs(centerOffset));
        f32 turn = 0.f;
        for (u32 i = 0; i < 3; ++i)
            turn += math::elem(current, i, 2) * math::elem(previous, i, axis);
        return std::clamp(forward * turn * (projection + 1.f / std::max(1e-4f, projection)), -available, available);
    }

    bool DeferMotion(u64 frame, bool blocked) const {
        // Keep one frame for preparation. The slot serial, never this
        // estimate, determines whether the upload is allowed.
        return turning && blocked && !hint.holding && frame != cutFrame &&
               lastPublication != UINT64_MAX && frame >= lastPublication &&
               frame - lastPublication < rhi::MAX_FRAMES_IN_FLIGHT - 1;
    }

    bool PreferSecond(const DagResidentLayout& first, const DagResidentLayout& second,
                      const std::vector<u32>& target, bool urgent) const {
        if (urgent && first.resident.size() == pages.size() && second.resident.size() == pages.size() &&
            target.size() == pages.size()) {
            const bool a = first.resident == target, b = second.resident == target;
            if (a != b) return b;
            // Any changed group invalidates the whole mesh's vertex remap.
            // Score bytes the two completed banks can keep, not group counts.
            u64 keptA = 0, keptB = 0;
            for (size_t i = 0; i < pages.size();) {
                const auto m = pages[i].sourceIndex;
                if (m >= first.meshes.size() || m >= second.meshes.size()) return false;
                bool sameA = true, sameB = true;
                do {
                    sameA &= first.resident[i] == target[i];
                    sameB &= second.resident[i] == target[i];
                    ++i;
                } while (i < pages.size() && pages[i].sourceIndex == m);
                if (sameA) keptA += first.meshes[m].count.Bytes();
                if (sameB) keptB += second.meshes[m].count.Bytes();
            }
            if (keptA != keptB) return keptB > keptA;
        }
        return settled.lock().get() == &first;
    }

    DagViewHint hint;
    // Only a discontinuity in an already running view may borrow time
    // before culling. Cancellation and the replacement job share one clock.
    u64 cutFrame{UINT64_MAX}, cutGeneration{};
    Clock::time_point cutDeadline{};
    u64 requestedFrame{UINT64_MAX};
    math::m4x4 requestedView{}, requestedProjection{};

    std::vector<Page> pages;
    std::vector<u32> owner;
    std::vector<u32> roots;
    std::vector<std::pair<u32, u32>> voxelRanges;
    utl::vector<u32> eagerIndices;
    utl::vector<u8> eagerTriangles;
    utl::vector<DagPosition> positions;
    utl::vector<DagVertexElement> elements;
    u64 retryAfter{};
    bool compactPositions{true};
    bool pinEagerVertices{};
    // Immutable sources of the pinned prefix in merged draw order. Keep
    // the same leases as the mesh registry, never read a deformed bank.
    struct PinnedVertices {
        std::vector<std::shared_ptr<const rhi::RHIMeshAsset>> sources;
        u32 count{};

        bool Add(const std::shared_ptr<const rhi::RHIMeshAsset>& src) {
            if (!src || src->position_buffer.size()%12) return false;
            const u64 n = src->position_buffer.size()/12;
            if (!n || n > UINT32_MAX-count ||
                (src->element_buffer.size()!=20*n && src->element_buffer.size()!=24*n)) return false;
            sources.push_back(src);
            count+=static_cast<u32>(n);
            return true;
        }
        void Write(void* target, bool attributes) const {
            auto* out = static_cast<u8*>(target);
            for (const auto& mesh : sources) {
                const auto bytes = mesh->position_buffer.size();
                if (!attributes) {
                    std::memcpy(out, mesh->position_buffer.data(), bytes);
                    out+=bytes;
                    continue;
                }
                const size_t n = bytes/12, stride = mesh->element_buffer.size()/n;
                for (size_t i=0;i<n;++i) {
                    const auto element = PackDagElement(mesh->element_buffer.data()+i*stride, u32(stride));
                    std::memcpy(out, &element, sizeof(element));
                    out+=sizeof(element);
                }
            }
        }

        // Deferred meshes precede the first eager conversion. On fallback
        // consume their leases once and keep their original vertex order.
        void Materialize(utl::vector<DagPosition>& positions, utl::vector<DagVertexElement>& elements) {
            if (!count) return;
            positions.resize(count);
            elements.resize(count);
            Write(positions.data(), false);
            Write(elements.data(), true);
            sources.clear();
            count = 0;
        }
    } pinnedVertices;
    std::vector<u32> remap;
    // The recording thread maps only a completed spare and keeps it
    // alive until get() or shutdown has joined the worker. The worker
    // sees a borrowed span and never calls into the RHI.
    std::shared_ptr<const u8> mappedTriangles;
    // Declared last so destruction joins work before releasing any inputs.
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    std::future<DagCompactCut> pending;
    using Advice = std::future<void>;
#else
    struct Advice {
        bool valid() const { return false; }
        void get() const {}
    };
#endif

    static double Ms(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    void MarkView(u64 frame, u64 generation, bool cameraCut) {
        if (cameraCut && requestedFrame != UINT64_MAX && !hint.holding) {
            cutFrame = frame;
            cutGeneration = generation;
            cutDeadline = Clock::now() + std::chrono::milliseconds(24);
        } else {
            cutFrame = UINT64_MAX;
        }
        requestedFrame = frame;
    }

    bool IsCut(u64 frame, u64 generation) const {
        return cutFrame != UINT64_MAX && frame == cutFrame && generation == cutGeneration;
    }

    // A complete first view already includes the root copies used by
    // voxelization. A failed detail read or upload must still try the roots.
    template<class Publish>
    bool PublishInitial(const utl::vector<rhi::RHIMeshlet>& meshlets, std::vector<u32> pinned,
                        u64 rootGeneration, std::vector<u32> selected, u64 generation, Publish publish,
                        bool rootsFirst = false) {
        if (!rootsFirst && generation != rootGeneration && selected.size() == pages.size()) {
            auto detail = Build(meshlets, std::move(selected), generation);
            if (detail.valid && publish(std::move(detail))) return true;
        }
        auto rootsOnly = Build(meshlets, std::move(pinned), rootGeneration);
        return rootsOnly.valid && publish(std::move(rootsOnly));
    }

    // Consume at most one discarded job and one replacement. Never wait on
    // GPU progress here. A timeout leaves the future and its file leases
    // intact for the normal, nonblocking publication path on later frames.
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    template<class Writable, class Queue>
    bool TakePrepared(u64 frame, u64 generation, DagCompactCut& result,
                      Writable writable, Queue queue) {
        if (hint.holding || !pending.valid()) return false;
        const bool urgent = IsCut(frame, generation);
        const auto ready = [&] {
            if (urgent) {
                // A coalesced timer can wake after the deadline, even with a
                // ready future. Bound each sleep and check the original clock
                // again before consuming a result or queuing a replacement.
                for (auto now = Clock::now(); now < cutDeadline; now = Clock::now()) {
                    const auto until = std::min(cutDeadline, now + std::chrono::microseconds(500));
                    if (pending.wait_until(until) == std::future_status::ready)
                        return Clock::now() <= cutDeadline;
                }
                return false;
            }
            return pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        };
        if (discardPending || (urgent && pendingGeneration != generation)) {
            if (!ready()) return false;
            pending.get();
            mappedTriangles.reset();
            discardPending = false;
            queue();
            if (!urgent || !pending.valid()) return false;
        }
        if (!writable() || !ready()) return false;
        result = pending.get();
        mappedTriangles.reset();
        if (result.cancelled || (urgent && result.generation != generation)) {
            queue();
            return false;
        }
        return true;
    }
#endif

    // The source file stores two SoA ranges. Read only the referenced
    // 256-vertex pages, merging consecutive pages to avoid per-vertex seeks.
    // Raw attribute storage is capped per lane, independent of the mesh size.
    struct AttributeScratch {
        static constexpr u32 width = 256;
        static constexpr u32 window = 32 * width;
        std::vector<u8> needed;
        DagStaging<u8> bytes;
        u32 allocated{};
        DagStaging<u32> mapping;
        std::vector<u32> previous;
        u32 mapCapacity{};
        u32 failedGroup{UINT32_MAX};
        u64 readBytes{};
        double readMs{}, groupMs{}, finishedMs{};
    };

    // Mixed animation cuts repeatedly need the same worker sizes.
    // Reuse heap blocks there. Static pans tend to rotate through
    // different large meshes, so retire their scratch at batch end.
    template<class T>
    DagStaging<T> AllocateScratch(size_t count) const {
        return pinEagerVertices ? DagStaging<T>(new T[count]) : AllocateDagStaging<T>(count);
    }

    // Both disk advice and reads visit exactly the same marked page runs.
    template<class Visit>
    bool VisitAttributePages(const AttributeScratch& scratch, u32 count, Visit visit) {
        const auto* needed = scratch.needed.data();
        const u32 n = static_cast<u32>(scratch.needed.size());
        for (u32 i = 0; i < n;) {
            if (!needed[i]) { ++i; continue; }
            const u32 begin = i * AttributeScratch::width;
            do { ++i; } while (i < n && needed[i]);
            const u32 length = (i == n ? count : i * AttributeScratch::width) - begin;
            if (cancel.load(std::memory_order_relaxed) || !visit(begin, length)) return false;
        }
        return true;
    }

    bool ReadAttributes(const rhi::RHIMeshAsset& mesh, AttributeScratch& scratch, u32 count,
                        u32 first, DagCompactCut& out) {
        const auto& file = mesh.vertex_pages;
        const u32 stride = file ? file->ElementStride() : static_cast<u32>(mesh.element_buffer.size() / count);
        if (stride != 20 && stride != 24) return false;
        if (!file && (mesh.position_buffer.size() != size_t(count) * 12 ||
                      mesh.element_buffer.size() != size_t(count) * stride)) return false;
        // The remap encodes first-encounter order. Scatter the source rows
        // through it so each block can be retired immediately, without a
        // second, inverse list of source IDs or a mesh-sized raw copy.
        const auto* mapping = scratch.mapping.get();
        auto* positionsOut = out.positionStorage.get() + first;
        auto* elementsOut = out.elementStorage.get() + first;
        const auto scatter = [&](u32 begin, u32 length, const u8* pos, const u8* elem) {
            for (u32 i = 0; i < length; ++i) {
                const u32 dest = mapping[begin + i];
                if (dest == UINT32_MAX) continue;
                std::memcpy(positionsOut + dest, pos + size_t(i) * sizeof(DagPosition), sizeof(DagPosition));
                PackDagElement(elementsOut[dest], elem + size_t(i) * stride, stride);
            }
        };
        return VisitAttributePages(scratch, count, [&](u32 begin, u32 length) {
            if (!file) {
                scatter(begin, length, mesh.position_buffer.data() + size_t(begin) * 12,
                        mesh.element_buffer.data() + size_t(begin) * stride);
                return true;
            }
            while (length) {
                if (cancel.load(std::memory_order_relaxed)) return false;
                const u32 n = std::min(length, AttributeScratch::window);
                if (n > scratch.allocated) {
                    // All previous rows were scattered into the staging spans.
                    scratch.bytes.reset();
                    scratch.allocated = std::min(count, AttributeScratch::window);
                    scratch.bytes = AllocateScratch<u8>(size_t(scratch.allocated) * 36);
                }
                u8* p = scratch.bytes.get();
                u8* e = p + size_t(n) * 12;
                const auto start = Clock::now();
                if (!file->ReadRange(begin, n, p, e)) return false;
                scratch.readMs += Ms(start);
                scratch.readBytes += u64(n) * (12 + stride);
                scatter(begin, n, p, e);
                begin += n;
                length -= n;
            }
            return true;
        });
    }

    // Keep scratch bounded to one mesh per lane. Only large macOS batches
    // use additional system workers. Normal camera updates stay serial.
#if defined(__APPLE__) && defined(__MACH__) && defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__)
    static constexpr u32 MaxLanes = 8;
#else
    static constexpr u32 MaxLanes = 4;
#endif

    static constexpr size_t ParallelBatchSize = 96;

    // A single generation may fan out large batches. Small view updates
    // stay on the original worker. Jobs never submit RHI commands and are
    // joined before publication, cancellation or release of the file lease.
    template<class Work>
    static void RunLanes(size_t workload, Work run, [[maybe_unused]] u32 limit) {
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
        if (workload >= ParallelBatchSize) {
#if defined(__APPLE__)
            // Reuse the system worker pool across the page and mesh phases.
            // The apply is synchronous, with one scratch slot per iteration.
            const u32 lanes = workload >= 256 ? std::min(MaxLanes, limit) : 4;
            dispatch_apply_f(lanes, DISPATCH_APPLY_AUTO, &run, [](void* ctx, size_t lane) {
                (*static_cast<decltype(run)*>(ctx))(static_cast<u32>(lane));
            });
#else
            std::array<std::future<void>, 3> helpers;
            for (u32 i = 0; i < helpers.size(); ++i)
                helpers[i] = std::async(std::launch::async | std::launch::deferred, run, i + 1);
            run(0);
            for (auto& helper : helpers) helper.get();
#endif
            return;
        }
#endif
        run(0);
    }

    template<class Work>
    static void RunBatch(size_t size, Work task, size_t workload = 0, u32 limit = 6) {
        if (std::max(size, workload) < ParallelBatchSize) {
            for (size_t i = 0; i < size; ++i) task(0, i);
            return;
        }
        std::atomic<size_t> cursor{};
        RunLanes(std::max(size, workload), [&](u32 lane) {
            for (;;) {
                const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                if (i >= size) break;
                task(lane, i);
            }
        }, limit);
    }

    struct GroupRun { u32 first, count; };
    using GroupRuns = std::vector<GroupRun>;

    bool ReadRun(GroupRun run) {
        if (cancel.load(std::memory_order_relaxed)) return false;
        auto* batch = pages.data() + run.first;
        if (run.count > 1) {
            DagIndexPayload* outputs[rhi::DagPageFile::MaxReadBlocks];
            for (u32 i = 0; i < run.count; ++i) outputs[i] = &batch[i].payload;
            if (batch->source->ReadAdjacent(batch->local, run.count, outputs)) return true;
        }
        // Recover every valid sibling after a short scatter read. The caller
        // reports the first failed group in request order after joining.
        bool valid = true;
        for (u32 i = 0; i < run.count; ++i) {
            if (cancel.load(std::memory_order_relaxed)) return false;
            auto& page = batch[i];
            if (!page.source->ReadGroup(page.local, page.payload)) valid = false;
        }
        return valid;
    }

    bool FinishGroups(DagCompactCut& out, const GroupRuns& misses) {
        if (cancel.load(std::memory_order_relaxed)) { out.cancelled = true; return false; }
        for (const auto run : misses) {
            for (u32 i = run.first; i < run.first + run.count; ++i) {
                const auto& page = pages[i];
                if (page.payload.indices.empty()) { out.failedGroup = i; return false; }
                ++out.reads;
                out.bytesRead += page.payload.indices.size() * sizeof(u32) + page.payload.triangles.size();
            }
        }
        out.pageBytes += out.bytesRead;
        return true;
    }

    void AdviseMisses(const GroupRuns& misses, u32 missing, bool refsOnly = false) {
        RunBatch(misses.size(), [&](u32, size_t j) {
            if (cancel.load(std::memory_order_relaxed)) return;
            const auto* source = pages[misses[j].first].source.get();
            if (j && pages[misses[j - 1].first].source.get() == source) return;
            source->AdviseGroups([&](auto emit) {
                for (size_t k = j; k < misses.size(); ++k) {
                    const auto& run = misses[k];
                    const auto& page = pages[run.first];
                    if (page.source.get() != source) break;
                    if (cancel.load(std::memory_order_relaxed) || !emit(page.local, run.count))
                        return false;
                }
                return true;
            }, refsOnly);
        }, missing);
    }

    bool ReadGroups(DagCompactCut& out, GroupRuns* deferred = nullptr,
                    Advice* advice = nullptr, bool denseCut = false, bool mappedRevisit = false) {
        const auto start = Clock::now();
        constexpr u32 cap = rhi::DagPageFile::MaxReadBlocks;
        GroupRuns misses;
        u32 missing = 0;
        for (u32 i = 0; i < pages.size(); ++i) {
            auto& page = pages[i];
            if (out.resident[i]) {
                if (!page.source) continue;
                if (!page.payload.indices.empty()) {
                    out.pageBytes += page.payload.indices.size() * sizeof(u32) + page.payload.triangles.size();
                    continue;
                }
                ++missing;
                // Never bridge a hit, an unrequested group or a mesh boundary.
                if (!misses.empty() && misses.back().count < cap &&
                    misses.back().first + misses.back().count == i && page.local &&
                    pages[i - 1].sourceIndex == page.sourceIndex && pages[i - 1].source == page.source &&
                    pages[i - 1].local == page.local - 1)
                    ++misses.back().count;
                else misses.push_back({i, 1});
            } else if (!page.payload.indices.empty()) {
                ++out.evictions;
                page.payload = {};
            }
        }
        // Only the current request's misses are eligible. Issue hints
        // before the blocking reads so cold runs can overlap each other.
        bool cold = false;
        if constexpr (rhi::DagPageFile::HasReadAdvice) {
            if (missing >= 96 && !cancel.load(std::memory_order_relaxed)) {
                const auto sample = [&](size_t i) {
                    const auto& page = pages[misses[i].first];
                    return page.source->IsGroupCold(page.local);
                };
                // Skip the additional attribute discovery pass on warm files.
                // A failed probe counts as warm and never affects correctness.
                const bool first = sample(0), middle = sample(misses.size() / 2);
                cold = first == middle ? first : sample(misses.size() - 1);
            }
        }
        out.coldBatch = cold;
        // A warm sample cannot rule out isolated disk misses elsewhere in
        // a large replacement. Let independent meshes start packing without
        // waiting for every missing group in the generation. Only cold
        // batches also need the separate attribute advice pass.
        const bool overlap = rhi::DagPageFile::HasReadAdvice && denseCut &&
                             out.evictions && missing >= 256;
        const bool refsOnly = mappedRevisit && cold;
        if (deferred && (cold || overlap)) {
            *deferred = std::move(misses);

            // File hints depend only on the immutable run list and its page
            // sources. Overlap submission with independent mesh layout work.
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
            if (advice) {
                *advice = std::async(std::launch::async | std::launch::deferred,
                    [this, deferred, missing, refsOnly] { AdviseMisses(*deferred, missing, refsOnly); });
            } else
#endif
                AdviseMisses(*deferred, missing, refsOnly);
        } else {
            if (cold) AdviseMisses(misses, missing);
            RunBatch(misses.size(), [&](u32, size_t j) {
                if (!cancel.load(std::memory_order_relaxed)) ReadRun(misses[j]);
            }, missing);
            if (!FinishGroups(out, misses)) return false;
        }
        out.readMs = Ms(start);
        return true;
    }

    bool RefillFromBank(DagCompactCut& out, const GroupRuns& misses,
                        const DagResidentLayout& bank, std::span<const u8> triangles) {
        if (bank.resident != out.resident || pages.size() != bank.resident.size() ||
            triangles.size() < bank.capacity.triangle) return false;
        // File order is also the compact order within each mesh. Include
        // cache hits in the prefix but read only missing index ranges.
        struct Slice { u32 first, length; };
        std::vector<Slice> slices(pages.size());
        std::vector<u32> used(bank.meshes.size());
        for (size_t i = 0; i < pages.size(); ++i) {
            if (!out.resident[i]) continue;
            const auto& p = pages[i];
            if (!p.source || p.sourceIndex >= used.size()) return false;
            const auto& region = bank.meshes[p.sourceIndex];
            const u32 bytes = p.source->PackedTriangleBytes(p.local);
            auto& cursor = used[p.sourceIndex];
            const u64 first = u64(region.offset.triangle) + cursor;
            if (!bytes || first + bytes > bank.capacity.triangle ||
                u64(cursor) + bytes > region.count.triangle) return false;
            slices[i] = {u32(first), bytes};
            cursor += bytes;
        }
        std::array<u64, MaxLanes> recovered{};
        RunBatch(misses.size(), [&](u32 lane, size_t j) {
            if (cancel.load(std::memory_order_relaxed)) return;
            const auto run = misses[j];
            auto& page = pages[run.first];
            DagIndexPayload* outputs[rhi::DagPageFile::MaxReadBlocks];
            u32 bytes = 0;
            for (u32 i = 0; i < run.count; ++i) {
                outputs[i] = &pages[run.first + i].payload;
                bytes += slices[run.first + i].length;
            }
            const auto* src = triangles.data() + slices[run.first].first;
            if (page.source->ReadAdjacent(page.local, run.count, outputs, src, bytes)) {
                for (u32 i = 0; i < run.count; ++i) recovered[lane] += outputs[i]->triangles.size();
            } else {
                // A short read or a failed validation must still get the
                // checked disk retry and per-group failure attribution.
                ReadRun(run);
            }
        }, misses.size(), MaxLanes);
        if (!FinishGroups(out, misses)) return false;
        // The CPU budget includes both arrays. Disk traffic counts only
        // bytes actually fetched, including full pages on retry.
        for (auto n : recovered) out.bytesRead -= n;
        return true;
    }

    struct MeshJob { size_t begin, end; u32 count; };

    bool PlanReuse(DagCompactCut& out, std::shared_ptr<const DagResidentLayout> active) const {
        if (!active || active->resident.size() != pages.size() || out.resident.size() != pages.size() ||
            active->meshes.size() != meshes.size()) return false;
        out.donor = std::move(active);
        out.copyMesh.assign(meshes.size(), 1);
        out.copies.resize(meshes.size());
        for (size_t i = 0; i < pages.size(); ++i) {
            if (pages[i].sourceIndex >= meshes.size()) return false;
            if (out.donor->resident[i] != out.resident[i]) out.copyMesh[pages[i].sourceIndex] = 0;
        }
        return true;
    }

    // The previous compact order need not match the new one. A retained
    // cluster still maps each original ID to the same corner in its old
    // index stream. Count removed clusters too when walking that stream.
    bool MarkRetained(const MeshJob& job, u32 mesh, const rhi::RHIMeshlet* source,
                      AttributeScratch& scratch, const DagCompactCut& out) const {
        scratch.previous.clear();
        if (!out.donor || out.copyMesh[mesh]) return true;
        scratch.previous.assign(job.count, UINT32_MAX);
        const auto& prev = out.donor->meshes[mesh];
        u64 offset = prev.offset.index;
        for (size_t i = job.begin; i < job.end; ++i) {
            const u32 g = owner[i];
            if (!out.donor->resident[g]) continue;
            const auto& h = source[i];
            if (offset + h.vertex_count > out.donor->capacity.index) return false;
            if (out.resident[g]) {
                const auto& page = pages[g];
                const u32 from = h.vertex_offset - page.firstVertex;
                if (u64(from) + h.vertex_count > page.payload.indices.size()) return false;
                for (u32 j = 0; j < h.vertex_count; ++j) {
                    const u32 id = page.payload.indices[from + j];
                    if (id >= job.count) return false;
                    scratch.previous[id] = u32(offset + j);
                }
            }
            offset += h.vertex_count;
        }
        return offset - prev.offset.index == prev.count.index;
    }

    // A mesh may contain both retained and new groups. Consult only active
    // clusters of changed meshes, after the group reads have been validated.
    void AdviseAttributes(const MeshJob& job, const DagUploadPatch& patch,
                          const rhi::RHIMeshlet* source, AttributeScratch& scratch, const DagCompactCut& out) {
        const auto& file = meshes[patch.mesh]->vertex_pages;
        if (!file || cancel.load(std::memory_order_relaxed)) return;
        if (out.donor && out.copyMesh[patch.mesh]) return;
        if (!MarkRetained(job, patch.mesh, source, scratch, out)) return;
        const u32* previous = scratch.previous.empty() ? nullptr : scratch.previous.data();
        scratch.needed.assign(1 + (job.count - 1) / AttributeScratch::width, 0);
        auto* needed = scratch.needed.data();
        const auto* groups = owner.data();
        const auto* pg = pages.data();
        const auto* headers = out.headers.data();
        for (size_t i = job.begin; i < job.end; ++i) {
            if (!(i & 255u) && cancel.load(std::memory_order_relaxed)) return;
            const auto n = headers[i].vertex_count;
            if (!n) continue;
            const auto& page = pg[groups[i]];
            const u32 start = source[i].vertex_offset - page.firstVertex;
            if (u64(start) + n > page.payload.indices.size()) return;
            const auto* refs = page.payload.indices.data() + start;
            for (u32 j = 0; j < n; ++j) {
                if (refs[j] >= job.count) return;
                if (!previous || previous[refs[j]] == UINT32_MAX)
                    needed[refs[j] / AttributeScratch::width] = 1;
            }
        }
        file->AdviseRanges([&](auto visit) {
            return VisitAttributePages(scratch, job.count, visit);
        });
    }

    bool PackMesh(const MeshJob& job, const DagUploadPatch& patch,
                  const rhi::RHIMeshlet* source, AttributeScratch& scratch, DagCompactCut& out,
                  bool rowsReady = false) {
        if (!MarkRetained(job, patch.mesh, source, scratch, out)) return false;
        const u32* previous = scratch.previous.empty() ? nullptr : scratch.previous.data();
        const u32 count = job.count;
        if (scratch.mapCapacity < count) {
            scratch.mapping.reset();
            scratch.mapping = AllocateScratch<u32>(count);
            scratch.mapCapacity = count;
        }
        u32* mapping = scratch.mapping.get();
        std::memset(mapping, 0xff, size_t(count) * sizeof(u32));
        const u32 n = 1 + (count - 1) / AttributeScratch::width;
        scratch.needed.resize(n);
        std::memset(scratch.needed.data(), 0, n);
        auto& r = out.layout->meshes[patch.mesh];
        auto rows = previous ? out.copies[patch.mesh] : std::span<DagCompactCut::RetainedVertex>{};
        size_t copied = 0;
        u8* needed = scratch.needed.data();
        u32 unique = 0;
        auto* indices = out.indices.data() + patch.staging.index;
        auto* triangles = out.triangles.data() + patch.staging.triangle;
        const auto* headers = out.headers.data();
        const auto* pg = pages.data();
        const auto* groups = owner.data();
        for (size_t i = job.begin; i < job.end; ++i) {
            if (!(i & 255u) && cancel.load(std::memory_order_relaxed)) return false;
            const auto& ml = headers[i];
            if (!ml.vertex_count) continue;
            const auto& page = pg[groups[i]];
            const u32 srcV = source[i].vertex_offset - page.firstVertex;
            const u32 srcT = source[i].triangle_offset - page.firstTriangle;
            const u32 bytes = 3u * ml.triangle_count;
            if (u64(srcV) + ml.vertex_count > page.payload.indices.size() ||
                u64(srcT) + bytes > page.payload.triangles.size()) return false;
            std::memcpy(triangles + ml.triangle_offset, page.payload.triangles.data() + srcT, bytes);
            const u32* v = page.payload.indices.data() + srcV;
            u32* dst = indices + ml.vertex_offset;
            for (u32 j = 0; j < ml.vertex_count; ++j) {
                const u32 id = v[j];
                if (id >= count) return false;
                if (mapping[id] == UINT32_MAX) {
                    mapping[id] = unique++;
                    if (previous && previous[id] != UINT32_MAX) {
                        if (copied == rows.size()) return false;
                        rows[copied++] = {mapping[id], previous[id]};
                    } else needed[id / AttributeScratch::width] = 1;
                }
                dst[j] = mapping[id];
            }
        }
        if (out.donor && out.copyMesh[patch.mesh]) {
            if (unique != out.donor->meshes[patch.mesh].count.vertex) return false;
        } else if (!rowsReady && !ReadAttributes(*meshes[patch.mesh], scratch, count, patch.staging.vertex, out))
            return false;
        if (previous) out.copies[patch.mesh] = rows.first(copied);
        r.count.vertex = unique;
        return true;
    }

    // Once placement is known, translate each patch's mesh-local indices
    // in place. Staging offsets may start at any u32, including a short tail.
    static void RebaseIndices(u32* dst, u32 count, u32 base) {
        if (!base) return;
        u32 i = 0;
#if defined(__clang__) && defined(__aarch64__) && defined(__ARM_NEON)
#if __has_attribute(ext_vector_type)
        constexpr u32 n = 32 / sizeof(u32);
        using Batch = u32 __attribute__((ext_vector_type(n)));
        for (; count - i >= n; i += n) {
            Batch values;
            std::memcpy(&values, dst + i, sizeof(values));
            values += base;
            std::memcpy(dst + i, &values, sizeof(values));
        }
#endif
#endif
        for (; i < count; ++i) dst[i] += base;
    }

    // Let large patches use a contiguous gap plus its small neighbours.
    // Only move whole meshes already available from the immutable donor.
    // Bound the extra vertex copies to 1/64 of this bank, regardless of
    // how many holes the previous layout has accumulated.
    static void WidenVertexGaps(const DagResidentLayout& base, const std::vector<u8>& copyMesh,
                                 std::vector<u8>& dirty, u64 requestedRefs) {
        // The unique vertex count is not known until after I/O. Use the
        // change in corner count as a growth estimate, and leave stable
        // layouts alone when it cannot justify the relocation allowance.
        constexpr u32 divisor = 64;
        if (requestedRefs <= u64(base.live.index) + base.live.index / divisor) return;
        const auto& ranges = base.meshes;
        std::vector<u32> kept;
        kept.reserve(ranges.size());
        for (u32 m = 0; m < ranges.size(); ++m)
            if (!dirty[m] && ranges[m].count.vertex) kept.push_back(m);
        std::sort(kept.begin(), kept.end(), [&](u32 a, u32 b) {
            return ranges[a].offset.vertex < ranges[b].offset.vertex;
        });
        const u32 capacity = base.capacity.vertex;
        u32 remaining = capacity / divisor;
        u32 cursor = 0;
        for (size_t i = 0; i <= kept.size() && remaining; ++i) {
            const u32 end = i == kept.size() ? capacity : ranges[kept[i]].offset.vertex;
            if (end > cursor && end - cursor > capacity / 128) {
                const auto extend = [&](u32 m) {
                    const u32 n = ranges[m].count.vertex;
                    if (!dirty[m] && copyMesh[m] && n <= remaining && n <= (end - cursor) / 8) {
                        dirty[m] = 1;
                        remaining -= n;
                    }
                };
                if (i) extend(kept[i-1]);
                if (i < kept.size()) extend(kept[i]);
            }
            if (i < kept.size()) cursor = end + ranges[kept[i]].count.vertex;
        }
    }

    // Each mesh owns an independent compact remap across all its active
    // groups. A group change invalidates that mesh, never unrelated meshes.
    // Only the CPU layout is needed here. Publication waits for GPU completion.
    bool BuildPaged(DagCompactCut& out, const utl::vector<rhi::RHIMeshlet>& meshlets,
                    const std::shared_ptr<const DagResidentLayout>& base, GroupRuns* deferred = nullptr,
                    Advice* advice = nullptr, std::span<const u8> ready = {}) {
        const auto start = Clock::now();
        double hintWaitMs = 0;
        auto& next = *out.layout;
        auto& prefix = next.pinned;
        if (pinEagerVertices) {
            if (positions.size() != elements.size() || positions.size() > UINT32_MAX ||
                eagerIndices.size() > UINT32_MAX || eagerTriangles.size() > UINT32_MAX ||
                eagerTriangles.size() % 4) return false;
            if (pinnedVertices.count && !positions.empty()) return false;
            prefix = {u32(eagerIndices.size()), u32(eagerTriangles.size()),
                      pinnedVertices.count ? pinnedVertices.count : u32(positions.size())};
            if (base && (prefix.index != base->pinned.index || prefix.triangle != base->pinned.triangle ||
                         prefix.vertex != base->pinned.vertex)) return false;
        }
        next.meshes.resize(meshes.size());
        next.resident = out.resident;
        std::vector<u8> dirty(meshes.size(), base ? 0 : 1);
        if (base) {
            if (base->resident.size() != pages.size() || base->meshes.size() != meshes.size()) return false;
            for (size_t i = 0; i < pages.size(); ++i)
                if (base->resident[i] != out.resident[i]) dirty[pages[i].sourceIndex] = 1;
        }
        out.headers.reserve(meshlets.size() + roots.size());
        out.headers.assign(meshlets.begin(), meshlets.end());
        auto* headers = out.headers.data();
        const auto* groups = owner.data();
        const auto* selected = out.resident.data();
        const auto* pg = pages.data();
        auto* ranges = next.meshes.data();
        const auto* changed = dirty.data();
        u64 nv = 0, nt = 0, stageV = 0, stageT = 0;
        for (size_t i = 0; i < owner.size(); ++i) {
            const u32 g = groups[i];
            if (g == UINT32_MAX && pinEagerVertices) {
                const auto& ml = headers[i];
                if (u64(ml.vertex_offset) + ml.vertex_count > prefix.index ||
                    u64(ml.triangle_offset) + 3ull * ml.triangle_count > prefix.triangle) return false;
                continue;
            }
            if (g >= pages.size()) return false;
            auto& ml = headers[i];
            if (!selected[g]) {
                ml.vertex_count = ml.triangle_count = ml.vertex_offset = ml.triangle_offset = 0;
                continue;
            }
            const u32 m = pg[g].sourceIndex;
            nv += ml.vertex_count;
            nt += 3u * ml.triangle_count;
            if (nv > UINT32_MAX || nt > UINT32_MAX - 3u) return false;
            auto& size = ranges[m].count;
            ml.vertex_offset = size.index;
            ml.triangle_offset = size.triangle;
            size.index += ml.vertex_count;
            size.triangle += 3u * ml.triangle_count;
        }
        if (!nv || !nt) return false;
        if (base && out.coldBatch && out.donor && !pinEagerVertices && !base->pinned.vertex)
            WidenVertexGaps(*base, out.copyMesh, dirty, nv);
        nt = 0;
        for (u32 m = 0; m < meshes.size(); ++m) {
            auto& r = ranges[m];
            r.count.triangle = (r.count.triangle + 3u) & ~3u;
            nt += r.count.triangle;
            if (nt > UINT32_MAX - 3u) return false;
            if (!changed[m]) {
                const auto& prev = base->meshes[m];
                if (prev.count.index != r.count.index || prev.count.triangle != r.count.triangle) return false;
                r = prev;
                ++out.reusedMeshes;
            } else {
                stageV += r.count.index;
                stageT += r.count.triangle;
            }
        }
        nv += prefix.index;
        nt += prefix.triangle;
        if (nv > UINT32_MAX || nt > UINT32_MAX - 3u) return false;
        next.live.vertex = prefix.vertex;
        next.live.index = static_cast<u32>(nv);
        next.live.triangle = static_cast<u32>(nt);
        if (base && (nv > base->capacity.index || nt > base->capacity.triangle)) {
            out.repack = true;
            return false;
        }
        // A late vertex placement failure must not fetch the same pages
        // twice. Give cold donor patches a stable slice in mesh order,
        // including virtual holes for clean meshes. A dense retry can then
        // fill just the missing slices in the original sparse mapping.
        if (!ready.empty() && (ready.size() != meshes.size() || !out.gatherDense ||
            !out.positionStorage || !out.elementStorage || base || !out.donor)) return false;
        const bool stable = (base && out.donor && !pinEagerVertices) || !ready.empty();
        const auto capacity = std::min<u64>(stable ? nv - prefix.index : stageV, leasedPositions);
        DagRegion staged{};
        std::vector<MeshJob> jobs;
        size_t begin = 0;
        for (u32 m = 0; m < meshes.size(); ++m) {
            if (cancel.load(std::memory_order_relaxed)) { out.cancelled = true; return false; }
            const auto& r = ranges[m];
            while (begin < owner.size() && groups[begin] == UINT32_MAX) ++begin;
            size_t end = begin;
            while (end < owner.size() && groups[end] != UINT32_MAX && pg[groups[end]].sourceIndex == m) ++end;
            if (begin == end) return false;
            // Include a mesh even when its last resident group disappeared:
            // its old draw counts must be cleared in this bank.
            if (base && changed[m]) out.AddHeaderRange(begin, end);
            if ((changed[m] || stable) && r.count.index) {
                const auto& mesh = *meshes[m];
                const u32 count = mesh.vertex_pages ? mesh.vertex_pages->VertexCount() :
                    static_cast<u32>(mesh.position_buffer.size() / sizeof(DagPosition));
                if (!count) return false;
                // Whole meshes come directly from the displayed bank on
                // a dense gather. Leave no holes between writable slices.
                const u32 bound = !stable && out.gatherDense && out.copyMesh[m] ? 0 : std::min(count, r.count.index);
                if (u64(staged.vertex) + bound > capacity) return false;
                if (changed[m]) {
                    jobs.push_back({begin, end, count});
                    out.patches.push_back({m, staged});
                    staged.index += r.count.index;
                    staged.triangle += r.count.triangle;
                }
                staged.vertex += bound;
            }
            begin = end;
        }
        while (begin < owner.size() && groups[begin] == UINT32_MAX) ++begin;
        if (begin != owner.size() || staged.index != stageV || staged.triangle != stageT) return false;
        // Index and triangle sizes are exact before reading any vertex
        // pages. If either stream is fragmented, retry densely while the
        // deferred group reads and their advice still belong to this cut.
        std::vector<u32> order;
        if (base) {
            next.capacity = base->capacity;
            order.reserve(out.patches.size());
            for (const auto& patch : out.patches) order.push_back(patch.mesh);
            if (!PlaceDagPatches(next, dirty, order, {&DagRegion::index, &DagRegion::triangle})) {
                out.repack = true;
                return false;
            }
        }
        out.Allocate(stageV, stageT);
        if (capacity && ready.empty()) {
            out.positionStorage = AllocateDagStaging<DagPosition>(capacity);
            out.elementStorage = AllocateDagStaging<DagVertexElement>(capacity);
        }
        auto* indices = out.indices.data();
        // A retained vertex must exist in the donor and have an incoming
        // reference. Allocate bounded slices before dispatch so the workers
        // need not repeatedly grow a separate vector on every mesh.
        if (out.donor) {
            const auto bound = [&](const DagUploadPatch& patch) -> size_t {
                const u32 m = patch.mesh;
                return out.copyMesh[m] ? 0 : std::min(out.donor->meshes[m].count.vertex,
                                                       next.meshes[m].count.index);
            };
            size_t count = 0;
            for (const auto& patch : out.patches) count += bound(patch);
            out.retained = AllocateDagStaging<DagCompactCut::RetainedVertex>(count);
            out.remapBytes += count * sizeof(DagCompactCut::RetainedVertex);
            auto* cursor = out.retained.get();
            for (const auto& patch : out.patches) {
                const auto n = bound(patch);
                out.copies[patch.mesh] = {cursor, n};
                cursor += n;
            }
        }
        // Release all worker allocations before dense compaction and placement.
        double groupMs = 0;
        {
            std::array<AttributeScratch, MaxLanes> workers{};
            const auto packStart = Clock::now();
            const auto pack = [&](u32 lane, size_t j) {
                auto& scratch = workers[lane];
                if (cancel.load(std::memory_order_relaxed) || scratch.failedGroup != UINT32_MAX) return;
                const bool cached = !ready.empty() && ready[out.patches[j].mesh];
                if (!PackMesh(jobs[j], out.patches[j], meshlets.data(), scratch, out, cached))
                    scratch.failedGroup = groups[jobs[j].begin];
                scratch.finishedMs = Ms(packStart);
            };
            if (deferred && !deferred->empty()) {
                // Merge the ordered mesh patches and group misses. A cache
                // miss may still need filling when its bank patch is reusable.
                struct Work { size_t first, end, patch; };
                std::vector<Work> work;
                size_t j = 0, run = 0;
                const auto* reads = deferred->data();
                for (u32 m = 0; m < meshes.size(); ++m) {
                    const size_t first = run;
                    while (run < deferred->size() && pg[reads[run].first].sourceIndex == m) ++run;
                    if (j < jobs.size() && out.patches[j].mesh == m) work.push_back({first, run, j++});
                    else if (run != first) work.push_back({first, run, SIZE_MAX});
                }
                if (j != jobs.size() || run != deferred->size()) return false;
                // Use the cached meshes to cover the latency of the group
                // hints. Keep the missing runs in their original file order.
                if (!out.coldBatch)
                    std::stable_partition(work.begin(), work.end(), [](const Work& w) { return w.first == w.end; });
                // Keep adjacent reads together. Put large remaps at the
                // front so the last few blocks can balance the lanes.
                struct Block { size_t first, end, weight; };
                std::vector<Block> blocks;
                // A cold block can stall its lane on both group and attribute
                // I/O. Hand off smaller batches so the last few lanes need
                // not drain a long run of misses while the others are idle.
                // A pinned prefix can require a full packed bank on the
                // first cut. Keep its longer sequential reads together.
                const bool smallBlocks = out.coldBatch && !pinEagerVertices;
                const size_t maxMeshes = smallBlocks ? 4 : 16;
                const size_t maxVertices = (smallBlocks ? 2 : 4) * AttributeScratch::window;
                size_t first = 0, weight = 0;
                for (size_t i = 0; i < work.size(); ++i) {
                    const size_t patch = work[i].patch;
                    if (patch != SIZE_MAX) weight += jobs[patch].count;
                    if (i + 1 == work.size() || i + 1 - first == maxMeshes || weight >= maxVertices) {
                        blocks.push_back({first, i + 1, weight});
                        first = i + 1;
                        weight = 0;
                    }
                }
                if (out.coldBatch && !jobs.empty())
                    std::sort(blocks.begin(), blocks.end(), [](const Block& a, const Block& b) {
                        return a.weight != b.weight ? a.weight > b.weight : a.first < b.first;
                    });
                // A delta only needs the file ranges of changed meshes.
                // Let each lane start as soon as its layout is available,
                // without waiting for hints for unrelated meshes.
                if (out.coldBatch && !base && advice && advice->valid()) {
                    // Attribute only the uncovered wait to I/O, so work
                    // done in parallel with the layout is never counted twice.
                    const auto wait = Clock::now();
                    advice->get();
                    hintWaitMs = Ms(wait);
                }
                const auto request = [&](u32 lane, const Block& block) {
                    auto& scratch = workers[lane];
                    for (size_t i = block.first; i < block.end; ++i) {
                        if (cancel.load(std::memory_order_relaxed)) return;
                        auto& w = work[i];
                        if (w.first != w.end) {
                            const auto t = Clock::now();
                            for (size_t k = w.first; k < w.end; ++k) {
                                if (!ReadRun(reads[k])) {
                                    if (cancel.load(std::memory_order_relaxed)) return;
                                    w.patch = SIZE_MAX;
                                }
                            }
                            scratch.groupMs += Ms(t);
                        }
                        if (out.coldBatch && w.patch != SIZE_MAX)
                            AdviseAttributes(jobs[w.patch], out.patches[w.patch], meshlets.data(), scratch, out);
                    }
                };
                // Give the OS one more block of lead time for attribute
                // reads. A lane retains just a block index, never a second
                // scratch buffer. Drain its tail before the worker returns.
                std::atomic<size_t> cursor{};
                // Scatter reads coalesce adjacent groups into one syscall,
                // but each group still needs validation and vertex remapping.
                // Size cold delta parallelism by actual groups, like advice.
                size_t workload = std::max(work.size(), deferred->size());
                if (smallBlocks && base) {
                    size_t missing = 0;
                    for (const auto& read : *deferred) missing += read.count;
                    workload = std::max(workload, missing);
                }
                RunLanes(workload, [&](u32 lane) {
                    const auto consume = [&](const Block& block) {
                        for (size_t i = block.first; i < block.end; ++i)
                            if (work[i].patch != SIZE_MAX) pack(lane, work[i].patch);
                    };
                    const Block* pendingBlock = nullptr;
                    while (!cancel.load(std::memory_order_relaxed)) {
                        const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                        if (i >= blocks.size()) break;
                        request(lane, blocks[i]);
                        if (pendingBlock) consume(*pendingBlock);
                        pendingBlock = blocks[i].weight ? &blocks[i] : nullptr;
                        workers[lane].finishedMs = Ms(packStart);
                    }
                    if (pendingBlock) consume(*pendingBlock);
                }, MaxLanes);
                // Delta and warm batches can have hints in flight. Join
                // before clearing their borrowed run list.
                if (advice && advice->valid()) advice->get();
                if (!FinishGroups(out, *deferred)) return false;
                deferred->clear();
            } else {
                if (out.coldBatch) RunBatch(jobs.size(), [&](u32 lane, size_t j) {
                    if (ready.empty() || !ready[out.patches[j].mesh])
                        AdviseAttributes(jobs[j], out.patches[j], meshlets.data(), workers[lane], out);
                });
                // Dense startup builds touch every mesh. Limit concurrent
                // remaps there, retaining wider batches for incremental cuts.
                RunBatch(jobs.size(), pack, 0, base ? 6 : 4);
            }
            if (cancel.load(std::memory_order_relaxed)) { out.cancelled = true; return false; }
            double last = 0;
            for (const auto& scratch : workers) {
                if (scratch.failedGroup != UINT32_MAX) { out.failedGroup = scratch.failedGroup; return false; }
                // Reads overlap across lanes. Charge only the last finisher's
                // read time to elapsed I/O, but count bytes across every lane.
                if (scratch.finishedMs > last) {
                    last = scratch.finishedMs;
                    out.vertexReadMs = scratch.readMs;
                    groupMs = scratch.groupMs;
                }
                out.vertexReadBytes += scratch.readBytes;
                out.remapBytes += (scratch.mapCapacity + scratch.previous.capacity()) * sizeof(u32);
                out.attributeScratchBytes += size_t(scratch.allocated) * 36;
            }
        }
        // Placement can trigger a second, dense attempt. Account for
        // completed reads even when the first layout does not fit.
        out.readMs += out.vertexReadMs + groupMs + hintWaitMs;
        for (const auto& mesh : next.meshes) {
            if (mesh.count.vertex > UINT32_MAX - next.live.vertex) return false;
            next.live.vertex += mesh.count.vertex;
        }
        // Range writes can use the workers' non-overlapping slices directly.
        // Only dense uploads need to close the gaps between slices.
        const u32 stagingBound = staged.vertex;
        staged.vertex = 0;
        for (auto& patch : out.patches) {
            auto& r = ranges[patch.mesh];
            const u32 from = patch.staging.vertex;
            if (base) {
                staged.vertex = from + r.count.vertex;
                continue;
            }
            if (!out.gatherDense && from != staged.vertex && !(out.donor && out.copyMesh[patch.mesh])) {
                std::memmove(out.positionStorage.get() + staged.vertex, out.positionStorage.get() + from,
                             size_t(r.count.vertex) * sizeof(DagPosition));
                std::memmove(out.elementStorage.get() + staged.vertex, out.elementStorage.get() + from,
                             size_t(r.count.vertex) * sizeof(DagVertexElement));
            }
            if (!out.gatherDense) patch.staging.vertex = staged.vertex;
            // Dense staging contains only the pageable suffix. Eager inputs
            // are already contiguous and upload directly from their owner.
            r.offset = {prefix.index + patch.staging.index, prefix.triangle + patch.staging.triangle,
                        prefix.vertex + staged.vertex};
            staged.vertex += r.count.vertex;
        }
        if (base) {
            if (!PlaceDagPatches(next, dirty, order, {&DagRegion::vertex})) {
                out.repack = true;
                return false;
            }
            out.base = base;
        } else {
            // Small growth reserve, measured separately from active bytes.
            // The fixed prefix is never patched. Mixed banks already carry
            // both copies of it, so bound speculative suffix space more tightly.
            const u32 divisor = pinEagerVertices ? 12u : 5u;
            const auto room = [divisor](u32 n) {
                return n + std::min((n / divisor) & ~3u, UINT32_MAX - n);
            };
            const auto reserve = [&](u32 live, u32 pinned) {
                return pinned + std::min(room(live - pinned), UINT32_MAX - pinned);
            };
            next.capacity = {reserve(next.live.index, prefix.index), reserve(next.live.triangle, prefix.triangle) & ~3u,
                             reserve(next.live.vertex, prefix.vertex)};
        }
        for (const auto& patch : out.patches) {
            const auto& range = ranges[patch.mesh];
            auto* dst = indices + patch.staging.index;
            RebaseIndices(dst, range.count.index, range.offset.vertex);
        }
        for (size_t i = 0; i < owner.size(); ++i) {
            auto& ml = headers[i];
            if (!ml.vertex_count || groups[i] == UINT32_MAX) continue;
            const auto& offset = ranges[pg[groups[i]].sourceIndex].offset;
            ml.vertex_offset += offset.index;
            ml.triangle_offset += offset.triangle;
        }
        for (u32 root : roots) {
            if (root >= meshlets.size() || groups[root] == UINT32_MAX || !headers[root].vertex_count) return false;
            if (base && changed[pg[groups[root]].sourceIndex])
                out.AddHeaderRange(out.headers.size(), out.headers.size() + 1);
            out.headers.push_back(headers[root]);
        }
        if (out.gatherDense) staged.vertex = stagingBound;
        out.positions = {out.positionStorage.get(), staged.vertex};
        out.elements = {out.elementStorage.get(), staged.vertex};
        out.buildMs += Ms(start) - out.vertexReadMs - groupMs - hintWaitMs;
        return true;
    }

    bool RetryDense(DagCompactCut& out, const utl::vector<rhi::RHIMeshlet>& meshlets,
                    const std::shared_ptr<const DagResidentLayout>& donor,
                    GroupRuns& deferred, Advice& advice) {
        // A fragmented or undersized spare is never partly published.
        // Storage exists only for a late failure, after all patch
        // workers joined. Retained rows are still resolved at publish.
        std::vector<u8> ready;
        if (!pinEagerVertices && out.donor && out.positionStorage && out.vertexReadBytes) {
            ready.resize(meshes.size());
            for (const auto& patch : out.patches) ready[patch.mesh] = 1;
        }
        const double vertexMs = out.vertexReadMs;
        out.layout = std::make_shared<DagResidentLayout>();
        out.headers.clear();
        out.patches.clear();
        out.headerRanges.clear();
        // Recompute references for all meshes using dense staging
        // offsets. The immutable donor and the resident mask have
        // not changed, so the whole-mesh decisions remain valid.
        out.retained.reset();
        for (auto& rows : out.copies) rows = {};
        if (!out.donor && donor && !PlanReuse(out, donor)) return false;
        out.gatherDense = bool(out.donor);
        static_cast<DagIndexPayload&>(out) = {};
        if (ready.empty()) {
            out.positionStorage.reset();
            out.elementStorage.reset();
        }
        out.vertexReadMs = 0;
        out.remapBytes = 0;
        out.attributeScratchBytes = 0;
        out.reusedMeshes = 0;
        const bool ok = BuildPaged(out, meshlets, {}, &deferred, &advice, ready);
        out.vertexReadMs += vertexMs;
        return ok;
    }

    DagCompactCut Build(const utl::vector<rhi::RHIMeshlet>& meshlets,
                        std::vector<u32> resident, u64 generation,
                        const std::shared_ptr<const DagResidentLayout>& base = {},
                        std::shared_ptr<const DagResidentLayout> donor = {},
                        bool allowStaticRevisit = false, std::span<const u8> bankTriangles = {}) {
        DagCompactCut out;
        out.generation = generation;
        if (resident.size() != pages.size() || owner.size() != meshlets.size()) return out;
        out.resident = std::move(resident);
        const auto readStart = Clock::now();
        GroupRuns deferred;
        // Declared after deferred so early exits also join before releasing
        // the borrowed list. A repack can reuse an outstanding hint batch.
        Advice advice;
        const bool paged = compactPositions && !meshes.empty() &&
            (pinEagerVertices || (eagerIndices.empty() && eagerTriangles.empty())) &&
            std::all_of(pages.begin(), pages.end(), [&](const Page& p) {
                return p.source && p.sourceIndex < meshes.size() && meshes[p.sourceIndex];
            });
        const bool exact = allowStaticRevisit && paged && base && !pinEagerVertices &&
            base->meshes.size() == meshes.size() && base->resident == out.resident;
        if (!ReadGroups(out, paged ? &deferred : nullptr, &advice, donor && !base,
                        exact && !bankTriangles.empty())) return out;
        if (pinnedVertices.count && !paged) return out;
        // An exact static revisit already has the correct meshlet headers,
        // root copies and packed offsets in this bank. Refill the CPU page
        // cache even on this path. Publication must still match the same
        // completed bank; animated prefixes require the normal header refresh.
        if (exact) {
            if (out.coldBatch && !bankTriangles.empty()) {
                if (!RefillFromBank(out, deferred, *base, bankTriangles)) return out;
                if (advice.valid()) advice.get();
            } else if (!deferred.empty()) {
                RunBatch(deferred.size(), [&](u32, size_t i) { ReadRun(deferred[i]); },
                         deferred.size(), MaxLanes);
                if (advice.valid()) advice.get();
                if (!FinishGroups(out, deferred)) return out;
            }
            if (cancel.load(std::memory_order_relaxed)) { out.cancelled = true; return out; }
            out.base = base;
            out.layout = std::make_shared<DagResidentLayout>(*base);
            out.reusedMeshes = static_cast<u32>(meshes.size());
            out.readMs = Ms(readStart);
            out.valid = true;
            return out;
        }
        // A spare may need a dense rebuild even when only a few groups
        // changed. Save the live static suffix on these warm rebuilds too.
        // Ordinary range uploads keep their inexpensive per-mesh path.
        if (paged && donor && (out.coldBatch || !base) && !PlanReuse(out, donor)) return out;
        if (paged) {
            out.layout = std::make_shared<DagResidentLayout>();
            out.gatherDense = out.donor && !base;
            out.valid = BuildPaged(out, meshlets, base, &deferred, &advice);
            if (out.repack) {
                out.valid = RetryDense(out, meshlets, donor, deferred, advice);
                out.buildMs = Ms(readStart) - out.readMs;
            }
            return out;
        }
        const auto start = Clock::now();
        out.headers.reserve(meshlets.size() + roots.size());
        out.headers.assign(meshlets.begin(), meshlets.end());
        u64 nv = 0, nt = 0;
        auto* headers = out.headers.data();
        const auto* groups = owner.data();
        const auto* selected = out.resident.data();
        for (size_t i = 0; i < owner.size(); ++i) {
            auto& ml = headers[i];
            if (groups[i] != UINT32_MAX && groups[i] >= pages.size()) return out;
            if (groups[i] != UINT32_MAX && !selected[groups[i]]) {
                ml.vertex_count = ml.triangle_count = 0;
                ml.vertex_offset = ml.triangle_offset = 0;
                continue;
            }
            nv += ml.vertex_count;
            nt += ml.triangle_count * 3u;
        }
        if (!nv || !nt || nv > UINT32_MAX || nt > UINT32_MAX - 3u) return out;
        out.Allocate(nv, (nt + 3u) & ~3ull);
        // GPU skinning writes a fixed span, even when unused bind vertices
        // are absent from the cut. Only disk geometry follows this prefix.
        const u64 pinned = pinEagerVertices && compactPositions ? positions.size() : 0;
        const auto capacity = std::min<u64>(nv + pinned, positions.size() + leasedPositions);
        if (capacity > UINT32_MAX || pinned > elements.size()) return out;
        if (compactPositions) {
            remap.assign(positions.size(), UINT32_MAX);
            out.positionStorage = AllocateDagStaging<DagPosition>(capacity);
            out.elementStorage = AllocateDagStaging<DagVertexElement>(capacity);
        }
        auto* indices = out.indices.data();
        auto* dstPositions = out.positionStorage.get();
        auto* dstElements = out.elementStorage.get();
        u32 dstV = 0, dstT = 0, unique = static_cast<u32>(pinned);
        if (pinned) {
            std::copy_n(positions.data(), pinned, dstPositions);
            std::copy_n(elements.data(), pinned, dstElements);
            for (u32 i = 0; i < unique; ++i) remap[i] = i;
        }
        u32 active = UINT32_MAX, count = 0, stride = 0;
        std::vector<u8> mixedPositions, mixedElements;
        const u8 *rawPositions = nullptr, *rawElements = nullptr;
        for (size_t i = 0; i < owner.size(); ++i) {
            auto& ml = headers[i];
            if (!(i & 255u) && cancel.load(std::memory_order_relaxed)) { out.cancelled = true; return out; }
            if (!ml.vertex_count) continue;
            const auto* page = groups[i] == UINT32_MAX ? nullptr : &pages[groups[i]];
            const bool disk = page && page->source;
            const auto* v = disk ? page->payload.indices.data() : eagerIndices.data();
            const auto* t = disk ? page->payload.triangles.data() : eagerTriangles.data();
            const u32 positionBase = disk ? page->positionBase : 0;
            const u32 srcV = ml.vertex_offset - (disk ? page->firstVertex : 0);
            const u32 srcT = ml.triangle_offset - (disk ? page->firstTriangle : 0);
            const u32 bytes = ml.triangle_count * 3u;
            if (u64(srcV) + ml.vertex_count > (disk ? page->payload.indices.size() : eagerIndices.size()) ||
                u64(srcT) + bytes > (disk ? page->payload.triangles.size() : eagerTriangles.size())) return out;
            ml.vertex_offset = dstV;
            ml.triangle_offset = dstT;
            std::memcpy(out.triangles.data() + dstT, t + srcT, bytes);
            dstT += bytes;
            // Meshlets are concatenated by geometry. Reuse a single local
            // remap across all pages of one geometry, even across LODs.
            const u32 source = page ? page->sourceIndex : UINT32_MAX;
            if (source != UINT32_MAX && source != active) {
                if (!compactPositions || source >= meshes.size() || !meshes[source] ||
                    (active != UINT32_MAX && source < active)) return out;
                active = source;
                const auto& mesh = *meshes[source];
                // A mixed legacy scene keeps its original compact ordering.
                // Only one source mesh needs temporary decoded attributes.
                if (mesh.vertex_pages) {
                    const auto t0 = Clock::now();
                    count = mesh.vertex_pages->VertexCount();
                    stride = mesh.vertex_pages->ElementStride();
                    mixedPositions.resize(size_t(count) * sizeof(DagPosition));
                    mixedElements.resize(size_t(count) * stride);
                    if (!mesh.vertex_pages->ReadRange(0, count, mixedPositions.data(), mixedElements.data())) return out;
                    rawPositions = mixedPositions.data();
                    rawElements = mixedElements.data();
                    out.vertexReadMs += Ms(t0);
                    out.vertexReadBytes += mixedPositions.size() + mixedElements.size();
                } else {
                    const size_t n = mesh.position_buffer.size() / sizeof(DagPosition);
                    if (!n || n > UINT32_MAX || mesh.position_buffer.size() != n * sizeof(DagPosition) ||
                        (mesh.element_buffer.size() != n * 20 && mesh.element_buffer.size() != n * 24)) return out;
                    count = static_cast<u32>(n);
                    stride = static_cast<u32>(mesh.element_buffer.size() / n);
                    rawPositions = mesh.position_buffer.data();
                    rawElements = mesh.element_buffer.data();
                }
                localRemap.assign(count, UINT32_MAX);
            }
            const bool leased = source != UINT32_MAX;
            const size_t limit = leased ? count : std::min(positions.size(), elements.size());
            auto* mapping = leased ? localRemap.data() : remap.data();
            for (u32 j = 0; j < ml.vertex_count; ++j) {
                const u64 index = u64(v[srcV + j]) + positionBase;
                if (index >= limit) return out;
                if (!compactPositions) {
                    indices[dstV++] = static_cast<u32>(index);
                    continue;
                }
                u32& target = mapping[index];
                if (target == UINT32_MAX) {
                    if (unique >= capacity) return out;
                    target = unique++;
                    if (leased) {
                        std::memcpy(dstPositions + target, rawPositions + index * sizeof(DagPosition), sizeof(DagPosition));
                        PackDagElement(dstElements[target], rawElements + index * stride, stride);
                    } else {
                        dstPositions[target] = positions[index];
                        dstElements[target] = elements[index];
                    }
                }
                indices[dstV++] = target;
            }
        }
        out.positions = {dstPositions, unique};
        out.elements = {dstElements, unique};
        // GlobalSDF iterates a flat range, unlike DAG traversal. Give it one
        // stable, complete covering cut independent of camera-driven eviction.
        for (u32 root : roots) {
            if (root >= meshlets.size() || !out.headers[root].vertex_count) return out;
            out.headers.push_back(out.headers[root]);
        }
        out.readMs += out.vertexReadMs;
        out.buildMs = Ms(start) - out.vertexReadMs;
        out.valid = true;
        return out;
    }
};

inline bool DagCompactCut::RestoreStaticRows(std::span<const u32> refs, std::span<const DagPosition> pos,
                                            std::span<const DagVertexElement> attr) const {
    if (!donor || !layout || copies.size() != donor->meshes.size() ||
        copyMesh.size() != copies.size() || layout->meshes.size() != copies.size() ||
        donor->pinned.vertex != layout->pinned.vertex ||
        donor->pinned.index != layout->pinned.index) return false;
    // Check all staging intervals before dispatch. Each task then owns
    // a disjoint output slice. Mapping and unmapping stay on the RHI thread.
    u64 end = 0;
    for (const auto& patch : patches) {
        const u32 m = patch.mesh;
        if (m >= copies.size()) return false;
        const auto& old = donor->meshes[m];
        const u32 first = patch.staging.vertex;
        const u32 count = layout->meshes[m].count.vertex;
        const u32 staged = gatherDense && copyMesh[m] ? 0 : count;
        if (u64(first) + staged > positions.size() || u64(first) + staged > elements.size()) return false;
        if (old.count.vertex && (old.offset.vertex < donor->pinned.vertex ||
            u64(old.offset.vertex) + old.count.vertex > std::min(pos.size(), attr.size()))) return false;
        if (first < end || (copyMesh[m] && count != old.count.vertex)) return false;
        end = u64(first) + staged;
    }
    const auto restore = [&](const DagUploadPatch& patch) {
        const u32 m = patch.mesh;
        const auto& old = donor->meshes[m];
        const u32 first = patch.staging.vertex;
        const u32 count = layout->meshes[m].count.vertex;
        if (copyMesh[m]) {
            if (gatherDense) return true;
            std::memcpy(positions.data() + first, pos.data() + old.offset.vertex, count * sizeof(DagPosition));
            std::memcpy(elements.data() + first, attr.data() + old.offset.vertex, count * sizeof(DagVertexElement));
            return true;
        }
        for (auto [dst, index] : copies[m]) {
            if (dst >= count || index < donor->pinned.index || index >= refs.size() ||
                index < old.offset.index || index - old.offset.index >= old.count.index) return false;
            const u32 v = refs[index];
            if (v < old.offset.vertex || v - old.offset.vertex >= old.count.vertex) return false;
            positions[first + dst] = pos[v];
            elements[first + dst] = attr[v];
        }
        return true;
    };
    std::atomic<bool> valid{true};
    DagGeometryStream::RunBatch(patches.size(), [&](u32, size_t i) {
        if (!restore(patches[i])) valid.store(false, std::memory_order_relaxed);
    }, 0, 4);
    return valid.load(std::memory_order_relaxed);
}
} // namespace prism::graphics::nanite
