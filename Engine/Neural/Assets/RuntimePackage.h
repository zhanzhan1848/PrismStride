#pragma once

#include "../Runtime/Session.h"

#include <filesystem>

namespace prism::neural {

// A scene supplies the relative path and digest of the model index. All
// additional files are confined to the index directory within the package.
Status LoadRuntimeModel(const std::filesystem::path& packageDirectory,
                        const std::filesystem::path& relativeIndex, std::string_view indexDigest,
                        bool required, std::shared_ptr<const DenseModel>& model);

} // namespace prism::neural
