#pragma once

#include "Engine/Common/CoreLogStream.h"
#include "Graphics/Utils/ShaderRegistry.h"
#include <fstream>
#include <vector>

namespace prism::graphics::lumen {

// Vulkan and D3D12 use the same compute module names with .comp.spv and
// .comp.cso suffixes. Resolve once so a stale local file cannot mask a
// PRIMAL_SHADER_ROOT deployment when Player switches to its binary directory.
inline std::vector<u8> LoadLumenComputeBytecode(rhi::RHIPlatform platform, const char* name) {
    using utils::ShaderRegistry;
    const auto path = ShaderRegistry::ResolveShaderPath(
        ShaderRegistry::GetLumenShaderPath(platform, std::string(name) + ".comp"));
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamsize size = file.tellg();
    if (size > 0) {
        file.seekg(0);
        std::vector<u8> bytes(static_cast<size_t>(size));
        if (file.read(reinterpret_cast<char*>(bytes.data()), size)) return bytes;
    }
    PRIMAL_LOG_STREAM(Error, "Render") << "[Lumen] Failed to read compute shader " << path;
    return {};
}

} // namespace prism::graphics::lumen
