#include "RuntimePackage.h"
#include "../Core/Sha256.h"

#include <fstream>
#include <sstream>

namespace prism::neural {
namespace {

namespace fs = std::filesystem;

bool ReadPackageFile(const fs::path& root, const fs::path& relative, std::size_t maxSize,
                     std::vector<u8>& bytes) {
    if (relative.empty() || relative.has_root_path()) return false;
    std::error_code error;
    const auto canonical = fs::canonical(root / relative, error);
    if (error) return false;
    const auto child = canonical.lexically_relative(root);
    if (child.empty() || *child.begin() == "..") return false;
    const auto size = fs::file_size(canonical, error);
    if (error || size == 0 || size > maxSize) return false;
    std::ifstream file(canonical, std::ios::binary);
    bytes.resize(static_cast<std::size_t>(size));
    return static_cast<bool>(file.read(reinterpret_cast<char*>(bytes.data()),
                                       static_cast<std::streamsize>(bytes.size())));
}

} // namespace

Status LoadRuntimeModel(const fs::path& packageDirectory, const fs::path& index,
                        std::string_view expectedDigest, bool required,
                        std::shared_ptr<const DenseModel>& model) {
    std::error_code error;
    const auto root = fs::canonical(packageDirectory.empty() ? fs::path(".") : packageDirectory, error);
    std::vector<u8> bytes;
    if (error || !ReadPackageFile(root, index, 4096, bytes) || Sha256(bytes) != expectedDigest) {
        return {Error::InvalidModel, "neural model index is missing, outside the bundle or corrupt"};
    }
    std::istringstream contents(std::string(bytes.begin(), bytes.end()));
    ModelRef ref;
    std::string header, policy, descriptorHash, payloadHash, extra;
    if (!std::getline(contents, header) || header != "# primal-neural-model v1" ||
        !(contents >> policy >> ref.project >> ref.asset >> ref.revision >> descriptorHash >> payloadHash) ||
        policy != (required ? "required" : "optional") || contents >> extra) {
        return {Error::InvalidModel, "invalid neural package index"};
    }
    const auto directory = index.parent_path() / "neural";
    if (!ReadPackageFile(root, directory / "model.neural.json", 64u << 10, bytes) ||
        Sha256(bytes) != descriptorHash) {
        return {Error::InvalidModel, "neural model descriptor failed digest validation"};
    }
    if (!ReadPackageFile(root, directory / "weights.pnn", 64u << 20, bytes) ||
        Sha256(bytes) != payloadHash) {
        return {Error::InvalidModel, "neural model weights failed digest validation"};
    }
    return DenseModel::Load(bytes, std::move(ref),
            {{"xy", "channel.xy.normalized.v1", 2}, {"uvp", "channel.velocity-pressure.normalized.v1", 3}},
            model);
}

} // namespace prism::neural
