#include "UiImageStore.h"

#include <algorithm>
#include <cstring>
#include <filesystem>

// STATIC：与 Engine 其它 TU 的 stb_image 实现隔离，避免 ODR。
#define STB_IMAGE_STATIC
#ifdef _WIN32
#define STBI_WINDOWS_UTF8
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace prism::ui
{
    namespace fs = std::filesystem;

    void UiImageStore::AddSearchRoot(const std::string& root)
    {
        if (root.empty()) return;
        std::error_code ec;
        const auto input = fs::u8path(root);
        const auto absolute = fs::absolute(input, ec);
        const auto encoded = (ec ? input : absolute).lexically_normal().u8string();
        const std::string s(reinterpret_cast<const char*>(encoded.data()), encoded.size());
        if (std::find(search_roots_.begin(), search_roots_.end(), s) == search_roots_.end())
            search_roots_.push_back(s);
    }

    void UiImageStore::ClearSearchRoots() { search_roots_.clear(); }

    void UiImageStore::Clear()
    {
        slots_.clear();
        key_to_slot_.clear();
    }

    int UiImageStore::FindOrAllocate(const std::string& key)
    {
        const auto it = key_to_slot_.find(key);
        if (it != key_to_slot_.end()) return it->second;
        const int slot = static_cast<int>(slots_.size());
        slots_.push_back(Slot{});
        slots_.back().key = key;
        key_to_slot_[key] = slot;
        return slot;
    }

    std::string UiImageStore::ResolvePath(const char* path) const
    {
        if (!path || !*path) return {};
        const auto in = fs::u8path(path);
        std::error_code ec;
        fs::path resolved;
        // Relative images use the working directory first, then the document's roots.
        if (fs::is_regular_file(in, ec))
            resolved = in;
        else if (!in.is_absolute())
        {
            for (const auto& root : search_roots_)
            {
                auto candidate = fs::u8path(root) / in;
                if (!fs::is_regular_file(candidate, ec)) continue;
                resolved = candidate;
                break;
            }
        }
        if (resolved.empty()) return {};
        const auto encoded = fs::absolute(resolved, ec).lexically_normal().u8string();
        return {reinterpret_cast<const char*>(encoded.data()), encoded.size()};
    }

    int UiImageStore::RegisterRgba(const char* key, int width, int height, const std::uint8_t* rgba)
    {
        if (!key || !*key || width <= 0 || height <= 0 || !rgba) return -1;
        const std::string cacheKey = std::string("mem:") + key;
        const auto existing = key_to_slot_.find(cacheKey);
        if (existing != key_to_slot_.end()) return existing->second;

        const int slot = FindOrAllocate(cacheKey);
        Slot& s = slots_[static_cast<std::size_t>(slot)];
        s.width = width;
        s.height = height;
        const std::size_t n = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u;
        s.rgba.assign(rgba, rgba + n);
        return slot;
    }

    int UiImageStore::LoadOrGet(const char* path)
    {
        const std::string resolved = ResolvePath(path);
        if (resolved.empty()) return -1;

        const auto existing = key_to_slot_.find(resolved);
        if (existing != key_to_slot_.end()) return existing->second;

        int w = 0, h = 0, comp = 0;
        stbi_uc* data = stbi_load(resolved.c_str(), &w, &h, &comp, 4);
        if (!data || w <= 0 || h <= 0)
        {
            if (data) stbi_image_free(data);
            return -1;
        }

        const int slot = FindOrAllocate(resolved);
        Slot& s = slots_[static_cast<std::size_t>(slot)];
        s.width = w;
        s.height = h;
        const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u;
        s.rgba.assign(data, data + n);
        stbi_image_free(data);
        return slot;
    }

    const std::uint8_t* UiImageStore::Pixels(int slot) const
    {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) return nullptr;
        const auto& s = slots_[static_cast<std::size_t>(slot)];
        return s.rgba.empty() ? nullptr : s.rgba.data();
    }

    int UiImageStore::Width(int slot) const
    {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) return 0;
        return slots_[static_cast<std::size_t>(slot)].width;
    }

    int UiImageStore::Height(int slot) const
    {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) return 0;
        return slots_[static_cast<std::size_t>(slot)].height;
    }
}
