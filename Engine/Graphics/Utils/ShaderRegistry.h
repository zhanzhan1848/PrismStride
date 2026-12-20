#pragma once

#include <string>
#include "Graphics/RHI/Core/RHITypes.h"

namespace prism::graphics::utils {

// iOS（LiveScanRelighting，2026-11-27）：dev 绝对路径候选一律不试——真机缺
// 文件本会快速失败，但模拟器共享 Mac 文件系统，读 ~/Desktop（TCC 保护目录）
// 会令 open() **无限阻塞**等权限判定（症状：init 卡死、JobScheduler 空转
// 假象 900% CPU；sample 抓栈见 __open_nocancel）。已实测命中三处：
// GPUDrivenDrawPipeline/PassDebugView/LineBatch/ParticleFXLight。桌面不变。
// 随包部署的着色器走 ResolveShaderPath（相对路径），不经过此判定。
inline bool ShouldSkipCandidatePath(const std::string& path) {
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    return !path.empty() && path[0] == '/';
#else
    (void)path;
    return false;
#endif
}

class ShaderRegistry {
public:
    static std::string GetShaderBaseDir(rhi::RHIPlatform platform) {
        switch (platform) {
        case rhi::RHIPlatform::Metal:
            return "Engine/Graphics/Metal/shaders/";
        case rhi::RHIPlatform::Dawn:
            return "Engine/Graphics/Dawn/shaders/";
        case rhi::RHIPlatform::Vulkan:
            return "Engine/Graphics/Vulkan/shaders/";
        // D3D12: DXIL .cso mirrors the Vulkan shader tree's relative paths
        // (one precompiled HLSL entry per CSO).
        case rhi::RHIPlatform::D3D12:
            return "EngineTest/shaders/d3d12/";
        default:
            return "Engine/Graphics/Metal/shaders/";
        }
    }

    static std::string GetShaderPath(rhi::RHIPlatform platform, const std::string& shaderName) {
        return GetShaderBaseDir(platform) + shaderName + GetShaderExtension(platform);
    }

    static std::string GetShaderExtension(rhi::RHIPlatform platform) {
        switch (platform) {
        case rhi::RHIPlatform::Metal:
            return ".metal";
        case rhi::RHIPlatform::Dawn:
            return ".wgsl";
        case rhi::RHIPlatform::Vulkan:
            return ".spv";
        case rhi::RHIPlatform::D3D12:
            return ".cso";
        default:
            return ".metal";
        }
    }

    static std::string GetLumenShaderPath(rhi::RHIPlatform platform, const std::string& shaderName) {
        return GetShaderBaseDir(platform) + "Lumen/" + shaderName + GetShaderExtension(platform);
    }

    static std::string GetNaniteShaderPath(rhi::RHIPlatform platform, const std::string& shaderName) {
        return GetShaderBaseDir(platform) + "Nanite/" + shaderName + GetShaderExtension(platform);
    }

    // Resolve a repo-relative shader path (e.g. "Engine/Graphics/Metal/shaders/
    // BlurPass.metal") to an existing absolute/relative file path, independent
    // of the process CWD. Search order:
    //   1. $PRIMAL_SHADER_ROOT/<relPath>   (explicit deployment override)
    //   2. <relPath> as-is                 (CWD-relative, existing behavior)
    //   3. walk up from CWD                (launched from a build subdirectory)
    //   4. walk up from the executable dir (arbitrary CWD)
    // If nothing matches, relPath is returned unchanged so the caller's
    // "failed to open" error still names the expected location.
    static std::string ResolveShaderPath(const std::string& relPath);

    // Platform-aware variant (R13: D3D12 mirror centralization). Callers pass
    // the canonical Vulkan-tree relative path (e.g. "Engine/Graphics/Vulkan/
    // shaders/Lumen/TAA.comp.spv"). On D3D12 the path is first remapped to the
    // DXIL mirror layout (GIGatherModule ResolveVariantShaderPath precedent /
    // tvsrg MapShaderPathForD3D12):
    //   "Engine/Graphics/Vulkan/shaders/<rest>.spv"
    //     -> "EngineTest/shaders/d3d12/<rest>.cso"
    // (also accepts the legacy capital-S "Engine/Graphics/Vulkan/Shaders/"
    // prefix used by the PFX loaders), then resolved through the CWD-walk
    // above. Any other platform falls through to the single-arg resolution
    // with the path unchanged, so Vulkan/Metal behavior is identical to
    // calling ResolveShaderPath(relPath) directly.
    static std::string ResolveShaderPath(rhi::RHIPlatform platform,
                                         const std::string& relPath);
};

} // namespace prism::graphics::utils
