#pragma once

#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace prism::graphics::nanite {

struct PlacementSdfResolveResult {
    std::string resolved_path;
    const char* source = "none";
    bool found{};
    bool valid_header{};
    std::string diagnostic;
};

inline constexpr size_t PlacementSdfHeaderSize = 56;

inline bool ValidateSignedPlacementSdfHeader(const std::filesystem::path& path,
                                             std::string* reason = nullptr)
{
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        if (reason) *reason = "missing or inaccessible file";
        return false;
    }
    std::ifstream file(path, std::ios::binary);
    char header[PlacementSdfHeaderSize];
    if (!file.read(header, sizeof header) || std::string_view(header, 8) != "PGSDFC02") {
        if (reason) *reason = "invalid or truncated PGSDFC02 header";
        return false;
    }
    return true;
}

inline PlacementSdfResolveResult ResolvePlacementSdfCachePath(std::string_view explicit_override,
    std::string_view env_override, std::string_view scene_dir, std::string_view scene_name)
{
    namespace fs = std::filesystem;
    PlacementSdfResolveResult result;
    auto tryPath = [&](const fs::path& path, const char* source) {
        if (path.empty()) return false;
        std::string reason;
        if (!ValidateSignedPlacementSdfHeader(path, &reason)) {
            result.diagnostic += std::string(source) + ": " + reason + ". ";
            return false;
        }
        result.resolved_path = path.string();
        result.source = source;
        result.found = result.valid_header = true;
        return true;
    };
    if (tryPath(explicit_override, "explicit") || tryPath(env_override, "env")) return result;
    if (!scene_dir.empty()) {
        const fs::path dir(scene_dir);
        const auto named = std::string(scene_name) + "_global_sdf.v3.cache";
        const bool hasName = !scene_name.empty() && fs::path(named).filename() == named;
        if (hasName && tryPath(dir/named, "scene_named_sidecar")) return result;
        if (tryPath(dir/"global_sdf.v3.cache", "scene_generic_sidecar")) return result;
        if (hasName) tryPath(dir/".."/"assets"/named, "assets_sibling");
    }
    if (!result.found && result.diagnostic.empty()) result.diagnostic = "no scene context or override";
    return result;
}

} // namespace prism::graphics::nanite
