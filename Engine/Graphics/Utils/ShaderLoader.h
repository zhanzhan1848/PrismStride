#pragma once

#include <string>
#include <fstream>
#include <sstream>
#include <vector>

namespace prism::graphics::utils {

class ShaderLoader {
public:
    static std::string LoadShaderSource(const std::string& path) {
        std::ifstream file(path);
        if (!file.is_open()) {
            return "";
        }
        std::stringstream buffer;
        buffer << file.rdbuf();
        return buffer.str();
    }
};

} // namespace prism::graphics::utils
