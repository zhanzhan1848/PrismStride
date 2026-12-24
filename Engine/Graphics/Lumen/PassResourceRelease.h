#pragma once

#include "Graphics/RHI/Core/RHIDevice.h"
#include <type_traits>

namespace prism::graphics::lumen {

// Release only handles created by this pass, after its final queue use. A
// descriptor binding is not ownership. Callers explicitly list their fields.
template<auto Destroy, auto Invalid, class T>
void ReleasePassHandle(rhi::RHIDeviceBase& device, T& value) {
    if constexpr (std::is_array_v<T>) {
        for (auto& element : value) ReleasePassHandle<Destroy, Invalid>(device, element);
    } else if (value != Invalid) {
        (device.*Destroy)(value);
        value = Invalid;
    }
}

template<auto Destroy, auto Invalid, class... Handles>
void ReleasePassHandles(rhi::RHIDeviceBase& device, Handles&... handles) {
    (ReleasePassHandle<Destroy, Invalid>(device, handles), ...);
}

} // namespace prism::graphics::lumen
