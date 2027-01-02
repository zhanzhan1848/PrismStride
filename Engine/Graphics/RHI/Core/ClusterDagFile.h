#pragma once

#include "CommonHeaders.h"
#include <cstdio>
#include <limits>
#include <memory>
#if defined(_WIN32)
#include <mutex>
#else
#include <cerrno>
#include <sys/types.h>
#if defined(__APPLE__)
#include <sys/uio.h>
#include <sys/mman.h>
#include <fcntl.h>
#endif
#include <unistd.h>
#endif

namespace prism::graphics::rhi {

// One file per model, shared by its geometry pages. The same open handle is
// used for parsing and later reads, so a replacement by rename cannot mix two
// cooks. POSIX reads do not change the file cursor. On Windows serialize
// the seek/read pair across streaming workers and legacy asset consumers.
class DagPageFile {
    std::FILE* file_;
    u64 size_;
#if defined(_WIN32)
    mutable std::mutex mutex_;
#endif
public:
    DagPageFile(std::FILE* file, u64 size) : file_(file), size_(size) {}
    ~DagPageFile() { if (file_) std::fclose(file_); }
    DagPageFile(const DagPageFile&) = delete;
    DagPageFile& operator=(const DagPageFile&) = delete;

    // A run uses exact, independently evictable buffers. A short scatter
    // read is discarded and retried by the caller as individual groups.
#if defined(__APPLE__) && defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) && \
    __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 110000 && \
    ((!defined(_POSIX_C_SOURCE) && !defined(_XOPEN_SOURCE)) || defined(_DARWIN_C_SOURCE))
    static constexpr u32 MaxReadBlocks = 8;
    using ReadBlock = iovec;
    [[nodiscard]] bool ReadBlocks(u64 offset, const ReadBlock* blocks, u32 count) const {
        if (!file_ || !blocks || !count || count > MaxReadBlocks || offset > size_) return false;
        size_t bytes = 0;
        for (u32 i = 0; i < count; ++i) {
            const auto& b = blocks[i];
            if (!b.iov_base || !b.iov_len || b.iov_len > (std::numeric_limits<int>::max)() - bytes)
                return false;
            bytes += b.iov_len;
        }
        if (bytes > size_ - offset || offset + bytes - 1 > u64((std::numeric_limits<off_t>::max)()))
            return false;
        const int fd = ::fileno(file_);
        if (fd < 0) return false;
        ssize_t n;
        do {
            n = ::preadv(fd, blocks, static_cast<int>(count), static_cast<off_t>(offset));
        } while (n < 0 && errno == EINTR);
        return n == static_cast<ssize_t>(bytes);
    }
#else
    static constexpr u32 MaxReadBlocks = 1;
    struct ReadBlock { void* dst; size_t bytes; };
    [[nodiscard]] bool ReadBlocks(u64 offset, const ReadBlock* blocks, u32 count) const {
        return count == 1 && blocks && ReadAt(offset, blocks->dst, blocks->bytes);
    }
#endif

    // Give the OS a head start on two already requested array slices.
    // Advice is optional. A hint never replaces a checked read or fills a page.
#if defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) && defined(F_RDADVISE) && defined(MINCORE_INCORE)
    static constexpr bool HasReadAdvice = true;
    // The loader has already retired its mapping. Query one VM page
    // without touching it, and never retain an address across requests.
    [[nodiscard]] bool IsCold(u64 offset) const {
        if (!file_ || offset >= size_ || offset > u64((std::numeric_limits<off_t>::max)())) return false;
        const int fd = ::fileno(file_);
        const int page = ::getpagesize();
        if (fd < 0 || page <= 0) return false;
        const off_t base = static_cast<off_t>(offset - offset % u64(page));
        auto* view = static_cast<char*>(::mmap(nullptr, 1, PROT_READ, MAP_SHARED, fd, base));
        if (view == MAP_FAILED) return false;
        char state = 0;
        const int result = ::mincore(view, 1, &state);
        ::munmap(view, 1);
        return !result && !(state & MINCORE_INCORE);
    }

    static u64 AdvicePageBytes() { return static_cast<u64>(::getpagesize()); }

    void Advise(u64 offset, u64 bytes) const {
        if (!file_ || !bytes || offset > size_ || bytes > size_ - offset ||
            bytes > u64((std::numeric_limits<int>::max)()) ||
            offset + bytes - 1 > u64((std::numeric_limits<off_t>::max)())) return;
        const int fd = ::fileno(file_);
        if (fd < 0) return;
        radvisory range{static_cast<off_t>(offset), static_cast<int>(bytes)};
        (void)::fcntl(fd, F_RDADVISE, &range);
    }

#else
    static constexpr bool HasReadAdvice = false;
    [[nodiscard]] bool IsCold(u64) const { return false; }
    static u64 AdvicePageBytes() { return 0; }
    void Advise(u64, u64) const {}
#endif

    // Walk the two arrays in file order. Advice works on VM pages. Join
    // ranges only if every intervening VM page is already requested. The
    // checked reads below still consume their original exact byte ranges.
    template<class Visit, class Issue>
    static void VisitAdviceRanges(u64 pageBytes, Visit visit, Issue issue) {
        if (!pageBytes) return;
        u64 begin = 0, end = 0;
        for (u32 stream = 0; stream < 2; ++stream) {
            if (!visit(stream, [&](u64 start, u64 bytes) {
                if (!bytes || bytes > UINT64_MAX - start) return false;
                const u64 stop = start + bytes;
                if (end && (start < end || start / pageBytes > (end - 1) / pageBytes + 1 ||
                            stop - begin > u64((std::numeric_limits<int>::max)()))) {
                    issue(begin, end - begin);
                    end = 0;
                }
                if (!end) begin = start;
                end = stop;
                return true;
            })) return;
        }
        if (end) issue(begin, end - begin);
    }

    [[nodiscard]] u64 Size() const { return size_; }
    [[nodiscard]] bool ReadAt(u64 offset, void* dst, size_t bytes) const {
#if defined(_WIN32)
        using FileOffset = __int64;
#else
        using FileOffset = off_t;
#endif
        // Validate before narrowing the wire offset to the platform seek type.
        constexpr u64 maxOffset = static_cast<u64>((std::numeric_limits<FileOffset>::max)());
        if (!file_ || !dst || offset > maxOffset || offset > size_ ||
            bytes > size_ - offset || (bytes && bytes - 1 > maxOffset - offset)) return false;
#if defined(_WIN32)
        std::lock_guard lock(mutex_);
        if (_fseeki64(file_, static_cast<FileOffset>(offset), SEEK_SET) != 0) return false;
        return std::fread(dst, 1, bytes, file_) == bytes;
#else
        const int fd = ::fileno(file_);
        if (fd < 0) return false;
        auto* out = static_cast<u8*>(dst);
        while (bytes) {
            // Darwin limits each pread to INT_MAX bytes.
            constexpr size_t limit = (std::numeric_limits<int>::max)();
            const auto n = ::pread(fd, out, bytes < limit ? bytes : limit, static_cast<FileOffset>(offset));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            out += n;
            offset += n;
            bytes -= n;
        }
        return true;
#endif
    }
};

// The v1 mesh prefix stores positions and elements in independent contiguous
// arrays. Retain only validated offsets into the same cook as the group IDs.
// A worker can merge adjacent attribute pages into any bounded range.
class DagVertexPages {
    std::shared_ptr<const DagPageFile> file_;
    u64 positions_, elements_, indices_;
    u32 count_, stride_, indexCount_, indexStride_;

    DagVertexPages(const std::shared_ptr<const DagPageFile>& file, u64 positions, u64 elements,
                   u32 count, u32 stride, u64 indices, u32 indexCount, u32 indexStride)
        : file_(file), positions_(positions), elements_(elements), indices_(indices),
          count_(count), stride_(stride), indexCount_(indexCount), indexStride_(indexStride) {}

public:
    [[nodiscard]] static std::shared_ptr<const DagVertexPages> Create(
        const std::shared_ptr<const DagPageFile>& file, u64 positions, u64 elements, u32 count, u32 stride,
        u64 indices = 0, u32 indexCount = 0, u32 indexStride = 0) {
        if (!file || !count || (stride != 20 && stride != 24) ||
            positions > elements || elements > file->Size() || u64(count) * 12 > elements - positions ||
            u64(count) * stride > file->Size() - elements ||
            u64(count) * stride > (std::numeric_limits<size_t>::max)()) return {};
        // The optional legacy index stream is independent of the DAG's
        // cluster-local indices. Only CPU users of the original mesh read it.
        if (indexCount) {
            if ((indexStride != 2 && indexStride != 4) || indices < elements + u64(count) * stride ||
                indices > file->Size() || u64(indexCount) * indexStride > file->Size() - indices ||
                u64(indexCount) * indexStride > (std::numeric_limits<size_t>::max)()) return {};
        } else if (indices || indexStride) return {};
        return std::shared_ptr<const DagVertexPages>(new DagVertexPages(
            file, positions, elements, count, stride, indices, indexCount, indexStride));
    }

    [[nodiscard]] u32 VertexCount() const { return count_; }
    [[nodiscard]] u32 ElementStride() const { return stride_; }
    [[nodiscard]] u32 IndexCount() const { return indexCount_; }
    [[nodiscard]] u32 IndexStride() const { return indexStride_; }
    [[nodiscard]] bool ReadIndices(void* dst, size_t bytes) const {
        return indexCount_ && bytes == size_t(indexCount_) * indexStride_ &&
               file_->ReadAt(indices_, dst, bytes);
    }

    template<class Visit, class Issue>
    void VisitAdviceRanges(u64 pageBytes, Visit visit, Issue issue) const {
        DagPageFile::VisitAdviceRanges(pageBytes, [&](u32 stream, auto emit) {
            const u64 base = stream ? elements_ : positions_;
            const u64 stride = stream ? stride_ : 12;
            return visit([&](u32 first, u32 count) {
                if (!count || first >= count_ || count > count_ - first) return false;
                return emit(base + u64(first) * stride, u64(count) * stride);
            });
        }, issue);
    }

    template<class Visit>
    void AdviseRanges(Visit visit) const {
        VisitAdviceRanges(DagPageFile::AdvicePageBytes(), visit,
            [&](u64 begin, u64 length) { file_->Advise(begin, length); });
    }

    // The caller supplies scratch for count * 12 and count * ElementStride()
    // bytes. Discard both ranges on a short read, never publish half a page.
    [[nodiscard]] bool ReadRange(u32 first, u32 count, void* positions, void* elements) const {
        return positions && elements && count && first < count_ && count <= count_ - first &&
            file_->ReadAt(positions_ + u64(first) * 12, positions, size_t(count) * 12) &&
            file_->ReadAt(elements_ + u64(first) * stride_, elements, size_t(count) * stride_);
    }
};

} // namespace prism::graphics::rhi
