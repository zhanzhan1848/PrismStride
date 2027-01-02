#pragma once
#include "Graphics/RHI/Core/ClusterDagFile.h"
#include <cstdlib>
#include <cstring>
#include <string>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#elif defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace prism::content {
#if defined(__APPLE__) || defined(__linux__)
// Parser-only view of the same file used by the immutable page leases.
// No pointer into a completed mesh may escape the loader. A released prefix
// may immediately be reused by unrelated allocations, so only unmap the
// remaining suffix on destruction (including malformed-input exits).
struct ModelMapping {
    const int fd;
    const size_t size;
    const long pageSize = ::sysconf(_SC_PAGESIZE);
    void* data;
    size_t released{};

    ModelMapping(int descriptor, size_t bytes)
        : fd(descriptor), size(bytes), data(Map()) {}
    ModelMapping(const ModelMapping&) = delete;
    ModelMapping& operator=(const ModelMapping&) = delete;
    ~ModelMapping() { UnmapTail(); }

    void* Map() const { return ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0); }
    void UnmapTail() {
        if (data != MAP_FAILED && released < size)
            ::munmap(static_cast<u8*>(data) + released, size - released);
    }
    void Consume(size_t offset) {
        if (pageSize <= 0 || offset > size || offset < released + (4u << 20)) return;
        const size_t end = offset / pageSize * pageSize;
        if (::munmap(static_cast<u8*>(data) + released, end - released) == 0) released = end;
    }
    // A model that only resembled a pipeline file can still need a second
    // pass with the legacy parser. Never retry against unmapped addresses.
    bool Rewind() {
        if (!released) return true;
        void* replacement = Map();
        if (replacement == MAP_FAILED) return false;
        UnmapTail();
        data = replacement;
        released = 0;
        return true;
    }
};
#else
struct ModelMapping;
#endif

// The parse view is temporary. Only the independent file lease survives
// publication, so a path replacement cannot mix two generations of a mesh.
struct MappedMeshFile {
    std::shared_ptr<const graphics::rhi::DagPageFile> source;
    std::shared_ptr<ModelMapping> mapping;
    std::shared_ptr<const void> view;
    const void* data{};

    bool OpenForStreaming(const std::string& path) {
#if defined(_WIN32) || defined(__APPLE__) || defined(__linux__)
        const char* streaming = std::getenv("PRIMAL_DAG_STREAMING");
        if (!streaming || std::strcmp(streaming, "1") != 0) return false;
        // Map only while parsing metadata. Each page later reads the two
        // indexed ranges from this same open file, even after the view goes away.
        std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "rb"), std::fclose);
        if (!file) return false;
#if defined(_WIN32)
        if (_fseeki64(file.get(), 0, SEEK_END) != 0) return false;
        const auto length = _ftelli64(file.get());
#else
        if (::fseeko(file.get(), 0, SEEK_END) != 0) return false;
        const auto length = ::ftello(file.get());
#endif
        if (length <= 0 || u64(length) > UINT32_MAX) return false;
        const u32 size = static_cast<u32>(length);
#if defined(_WIN32)
        const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(file.get())));
        if (HANDLE map = CreateFileMappingW(handle, nullptr, PAGE_READONLY, 0, 0, nullptr)) {
            const void* data = MapViewOfFile(map, FILE_MAP_READ, 0, 0, size);
            CloseHandle(map);
            if (data) view.reset(data, [](const void* p) { UnmapViewOfFile(p); });
        }
        data = view.get();
#else
        mapping = std::make_shared<ModelMapping>(::fileno(file.get()), size);
        data = mapping->data == MAP_FAILED ? nullptr : mapping->data;
#endif
        if (!data) return false;
        source = std::make_shared<graphics::rhi::DagPageFile>(file.get(), size);
        file.release();
        return true;
#else
        (void)path;
        return false;
#endif
    }
};
} // namespace prism::content
