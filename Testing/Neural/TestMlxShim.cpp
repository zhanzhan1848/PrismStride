#include "Graphics/Neural/NeuralFrameGenBackend.h"
#include "Graphics/Neural/NeuralMLXBackend.h"
#include "Graphics/Neural/NeuralNRBackend.h"

#include <array>
#include <iostream>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

using namespace prism::graphics::neural;

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    const std::string library = argv[1];
    std::string error;
    NeuralFrameGenBackend first;
#if defined(__APPLE__) && TARGET_OS_OSX
    if (argc == 3) {
        if (first.Initialize("public-fixture", library, &error) ||
            error.find("api version mismatch") == std::string::npos) {
            std::cerr << "Wrong-version shim was not rejected: " << error << '\n';
            return 1;
        }
        return 0;
    }
    if (first.Initialize("public-fixture", library + ".missing", &error) ||
        error.find("dlopen failed") == std::string::npos ||
        first.Initialize("missing-fixture", library, &error) ||
        error.find("fixture weights missing") == std::string::npos) {
        std::cerr << "Missing shim and missing weights must be reported: " << error << '\n';
        return 1;
    }
    NeuralFrameGenBackend second;
    if (!first.Initialize("public-fixture", library, &error) ||
        !second.Initialize("public-fixture", library, &error)) {
        std::cerr << "Public FG fixture did not initialize: " << error << '\n';
        return 1;
    }
    NeuralMLXBackend denoise;
    NeuralNRBackend nr;
    if (denoise.Initialize("public-fixture", library, &error) ||
        nr.Initialize("public-fixture", library, &error) || error.find("neural_nr_") == std::string::npos) {
        std::cerr << "A shim with FG only must reject NR and denoise: " << error << '\n';
        return 1;
    }
    first.Shutdown();
    first.Shutdown();
    const std::array<f32, 3> a{0, 0, 0}, b{1, 1, 1};
    std::array<f32, 3> output{};
    if (!second.Interpolate(a.data(), b.data(), 1, 1, 0.25f, output.data(), &error) ||
        output != std::array{0.25f, 0.25f, 0.25f} ||
        second.Interpolate(a.data(), b.data(), 1, 1, 2.f, output.data(), &error) ||
        error.find("phase outside range") == std::string::npos) {
        std::cerr << "Remaining FG session or runtime failure handling failed: " << error << '\n';
        return 1;
    }
    std::cout << "FG capability, session isolation, ABI and error handling verified\n";
#else
    NeuralMLXBackend denoise;
    NeuralNRBackend nr;
    if (first.Initialize("public-fixture", library, &error) || error.empty() ||
        denoise.Initialize("public-fixture", library, &error) || error.empty() ||
        nr.Initialize("public-fixture", library, &error) || error.empty()) {
        std::cerr << "Non-macOS shim paths must return unavailable with a reason\n";
        return 1;
    }
    std::cout << "All three shim-backed paths reported unavailable\n";
#endif
    return 0;
}
