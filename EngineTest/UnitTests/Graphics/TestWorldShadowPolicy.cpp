#include "Graphics/Scene/WorldLightBinding.h"

int main() {
    using namespace prism::graphics;
    using Mode = WorldShadowMode;
    using Platform = rhi::RHIPlatform;
    const auto select = [](const char* mode, const char* pages = nullptr, const char* vkPages = nullptr,
                           const char* audit = nullptr) {
        return SelectWorldShadowMode(Platform::Vulkan, mode, pages, vkPages, audit);
    };
    if (select(nullptr) != Mode::Map || select("1") != Mode::Map || select("0") != Mode::Exact) return 1;
    if (select(nullptr, "0") != Mode::Legacy || select(nullptr, nullptr, "6") != Mode::Legacy ||
        select(nullptr, nullptr, nullptr, "1") != Mode::Legacy) return 2;
    if (select("0", "6", "16", "1") != Mode::Exact || select("1", "0", "0", "1") != Mode::Map) return 3;
    for (auto api : {Platform::Metal, Platform::D3D12, Platform::Dawn, Platform::Unknown})
        for (const char* mode : {static_cast<const char*>(nullptr), "0", "1"})
            if (SelectWorldShadowMode(api, mode, "6", nullptr, nullptr) != Mode::Legacy) return 4;
    return 0;
}
