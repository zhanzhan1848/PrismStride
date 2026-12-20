#include "Assets/RuntimePackage.h"
#include "Core/Sha256.h"

#include <fstream>
#include <iostream>
#include <iterator>

namespace fs = std::filesystem;
using namespace prism::neural;

namespace {

std::string HashText(std::string_view text) {
    return Sha256({reinterpret_cast<const u8*>(text.data()), text.size()});
}

bool Write(const fs::path& file, std::string_view bytes) {
    std::ofstream stream(file, std::ios::binary);
    return static_cast<bool>(stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size())));
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    if (HashText("abc") != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" ||
        HashText(std::string(64, 'a')) != "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb") {
        std::cerr << "SHA-256 vectors differ\n";
        return 1;
    }
    const fs::path bundle(argv[2]);
    fs::create_directories(bundle / "neural");
    std::ifstream source(fs::path(argv[1]), std::ios::binary);
    const std::string weights{std::istreambuf_iterator<char>(source), std::istreambuf_iterator<char>()};
    const std::string descriptor = "{\"test\":\"independent package fixture\"}";
    constexpr std::string_view indexName = "neural-model.index";
    const std::string index = "# primal-neural-model v1\nrequired\nproject-a sample 1\n" +
                              HashText(descriptor) + " " + HashText(weights) + "\n";
    if (weights.empty() || !Write(bundle / indexName, index) ||
        !Write(bundle / "neural/model.neural.json", descriptor) ||
        !Write(bundle / "neural/weights.pnn", weights)) return 2;
    std::shared_ptr<const DenseModel> loaded;
    const auto digest = HashText(index);
    const auto good = LoadRuntimeModel(bundle, indexName, digest, true, loaded);
    if (!good || loaded->identity().project != "project-a") {
        std::cerr << "Valid package failed: " << good.reason << '\n';
        return 1;
    }
    const auto old = loaded;
    if (LoadRuntimeModel(bundle, indexName, digest, false, loaded) ||
        LoadRuntimeModel(bundle, "missing.index", digest, true, loaded) ||
        LoadRuntimeModel(bundle, bundle / indexName, digest, true, loaded)) {
        std::cerr << "Invalid policy or package path was accepted\n";
        return 1;
    }
    if (!Write(bundle / "neural/weights.pnn", weights + "tamper") ||
        LoadRuntimeModel(bundle, indexName, digest, true, loaded) || loaded != old) {
        std::cerr << "Bad replacement did not preserve the prepared model\n";
        return 1;
    }
    std::cout << "Verified portable model, missing index, digest mismatch and previous version\n";
    return 0;
}
