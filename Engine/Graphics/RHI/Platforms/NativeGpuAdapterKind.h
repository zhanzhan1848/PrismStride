#pragma once

#include "../Core/RHIDevice.h"

#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_OSX || TARGET_OS_MACCATALYST
#include <sys/sysctl.h>
#endif
#endif

namespace prism::graphics::rhi {

// Metal (including MoltenVK and Dawn) can expose a GPU inside a macOS guest.
inline AdapterKind NativeGpuAdapterKind() {
#if defined(__APPLE__) && TARGET_OS_SIMULATOR
    return AdapterKind::Virtual;
#elif defined(__APPLE__) && (TARGET_OS_OSX || TARGET_OS_MACCATALYST)
    int guest = 0;
    size_t size = sizeof(guest);
    if (sysctlbyname("kern.hv_vmm_present", &guest, &size, nullptr, 0) != 0 || size != sizeof(guest))
        return AdapterKind::Unknown;
    return guest ? AdapterKind::Virtual : AdapterKind::Hardware;
#else
    return AdapterKind::Hardware;
#endif
}

} // namespace prism::graphics::rhi
