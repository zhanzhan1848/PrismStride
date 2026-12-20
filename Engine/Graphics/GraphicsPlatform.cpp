// Copyright (c) Contributors of Primal+
// Distributed under the MIT license. See the LICENSE file in the project root for more information.
#include "GraphicsPlatformInterface.h"
// Match the legacy source lists in Engine/CMakeLists.txt. The modern
// Windows backends and Linux Vulkan initialize through the RHI factory.
#if defined(_WIN32) && !(defined(ENABLE_D3D12) && ENABLE_D3D12) && !(defined(ENABLE_VULKAN) && ENABLE_VULKAN)
#define PRIMAL_LEGACY_D3D12_INTERFACE
#include "Direct3D12/D3D12Interface.h"
#endif
#if defined(PRIMAL_LEGACY_D3D12_INTERFACE) || (defined(__linux__) && !(defined(ENABLE_VULKAN) && ENABLE_VULKAN))
#define PRIMAL_LEGACY_VULKAN_INTERFACE
#include "Vulkan/VulkanInterface.h"
#endif
#if defined(__APPLE__)
#include "Metal/MetalInterface.h"
#endif

#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU
#include "Dawn/DawnInterface.h"
#endif

namespace prism::graphics {
#include "GraphicsPlatform.h"

bool
set_platform_interface(graphics_platform platform, platform_interface& pi)
{
    switch (platform)
    {
#if defined(PRIMAL_LEGACY_D3D12_INTERFACE)
    case graphics_platform::direct3d12:
        d3d12::get_platform_interface(pi);
        break;
#endif
#if defined(PRIMAL_LEGACY_VULKAN_INTERFACE)
    case graphics_platform::vulkan_1:
        vulkan::get_platform_interface(pi);
        break;
#endif
#if defined(__APPLE__)
    case graphics_platform::metal:
        metal::get_platform_interface(pi);
        break;
#endif
#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU
    case graphics_platform::dawn:
        dawn::get_platform_interface(pi);
        break;
#endif
    default:
        return false;
    }

    assert(pi.platform == platform);
    return true;
}
}
