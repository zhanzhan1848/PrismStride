#include "ShimLibrary.h"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_OSX
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#endif
#endif

namespace prism::neural {

ShimLibrary::~ShimLibrary() { Close(); }

std::string ShimLibrary::Find() {
#if defined(__APPLE__) && TARGET_OS_OSX
    if (const char* overridePath = std::getenv("PRIMAL_NEURAL_MLX_LIB"); overridePath && *overridePath) {
        return overridePath;
    }
    for (const char* candidate : {"Tools/NeuralMLXShim/.build/release/libNeuralMLXShim.dylib",
                                  "libNeuralMLXShim.dylib"}) {
        std::string prefix;
        for (int parent = 1; parent <= 6; ++parent) {
            prefix += "../";
            std::error_code ec;
            if (std::filesystem::is_regular_file(prefix + candidate, ec)) return prefix + candidate;
        }
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
    }
#endif
    return {};
}

bool ShimLibrary::Open(const std::string& requested, std::string& error) {
    Close();
#if defined(__APPLE__) && TARGET_OS_OSX
    const auto path = requested.empty() ? Find() : requested;
    if (path.empty()) {
        error = "mlx shim dylib not found (build Tools/NeuralMLXShim: swift build -c release)";
        return false;
    }
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_) {
        const char* detail = dlerror();
        error = std::string("dlopen failed: ") + (detail ? detail : "unknown error") + " (" + path + ")";
        return false;
    }
    path_ = path;
    using Version = std::int32_t (*)();
    if (const auto getVersion = reinterpret_cast<Version>(Symbol("neural_mlx_api_version"))) {
        constexpr std::int32_t supported = 1;
        const auto found = getVersion();
        if (found != supported) {
            error = "shim api version mismatch: " + std::to_string(found);
            Close();
            return false;
        }
    }
    error.clear();
    return true;
#else
    (void)requested;
    error = "MLX shim is available on macOS only";
    return false;
#endif
}

void ShimLibrary::Close() {
#if defined(__APPLE__) && TARGET_OS_OSX
    if (handle_) dlclose(handle_);
#endif
    handle_ = nullptr;
    path_.clear();
}

void* ShimLibrary::Symbol(const char* name) const {
#if defined(__APPLE__) && TARGET_OS_OSX
    return handle_ ? dlsym(handle_, name) : nullptr;
#else
    (void)name;
    return nullptr;
#endif
}

} // namespace prism::neural
