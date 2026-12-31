#pragma once
#include "CommonHeaders.h"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace prism::tools::static_dag {

inline void require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

struct Reader {
    std::vector<u8> data;
    size_t pos{};

    explicit Reader(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto n = file.tellg();
        require(n > 0 && n <= UINT32_MAX, "invalid input size");
        data.resize(size_t(n));
        file.seekg(0);
        require(bool(file.read(reinterpret_cast<char*>(data.data()), n)), "input read failed");
    }
    const u8* take(size_t count) {
        require(count <= data.size() - pos, "truncated mesh");
        const auto* bytes = data.data() + pos;
        pos += count;
        return bytes;
    }
    template<class T> static T read(const u8* bytes) {
        T value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    u32 word() { return read<u32>(take(4)); }
};

} // namespace prism::tools::static_dag
