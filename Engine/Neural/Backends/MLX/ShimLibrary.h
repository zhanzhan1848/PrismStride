#pragma once

#include <string>

namespace prism::neural {

class ShimLibrary final {
public:
    ShimLibrary() = default;
    ~ShimLibrary();
    ShimLibrary(const ShimLibrary&) = delete;
    ShimLibrary& operator=(const ShimLibrary&) = delete;

    static std::string Find();
    bool Open(const std::string& path, std::string& error);
    void Close();
    void* Symbol(const char* name) const;
    const std::string& Path() const { return path_; }

private:
    void* handle_ = nullptr;
    std::string path_;
};

} // namespace prism::neural
