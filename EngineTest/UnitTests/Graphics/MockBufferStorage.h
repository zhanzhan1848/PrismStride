#pragma once

#include "Graphics/RHI/Core/RHITypes.h"
#include <cstring>
#include <unordered_map>
#include <vector>

namespace Engine::Test {

// Per-device CPU backing for RHI fixtures. Each buffer keeps its mapped
// address while the renderer creates additional buffers.
class MockBufferStorage {
    using Handle = prism::graphics::rhi::ResourceHandle;
public:
    Handle Create(u64 size) {
        const auto handle = next_++;
        buffers_[handle].resize(size);
        return handle;
    }

    void Destroy(Handle handle) { buffers_.erase(handle); }

    void* Map(Handle handle, u64 offset, u64 size) {
        const auto it = buffers_.find(handle);
        if (it == buffers_.end() || offset >= it->second.size() || size > it->second.size() - offset)
            return nullptr;
        return it->second.data() + offset;
    }

    bool Update(Handle handle, const void* data, u64 size, u64 offset) {
        auto* destination = Map(handle, offset, size);
        if (!destination || !data || !size) return false;
        std::memcpy(destination, data, size);
        return true;
    }

private:
    std::unordered_map<Handle, std::vector<u8>> buffers_;
    Handle next_ = 1001;
};

} // namespace Engine::Test
