#pragma once

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace prism::pfx::cache_file {

inline std::string utf8(const std::filesystem::path& path) {
    const auto encoded = path.u8string();
    return {reinterpret_cast<const char*>(encoded.data()), encoded.size()};
}

inline FILE* open(const char* path, bool write) {
#ifdef _WIN32
    return _wfopen(std::filesystem::u8path(path).c_str(), write ? L"wb" : L"rb");
#else
    return std::fopen(path, write ? "wb" : "rb");
#endif
}

inline std::string temporary_path(const char* path) {
    static std::atomic<unsigned long> sequence{};
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    return std::string(path) + ".tmp." + std::to_string(pid) + "." +
           std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
}

inline bool replace_file(const std::string& temporary, const char* destination) {
#ifdef _WIN32
    return MoveFileExW(std::filesystem::u8path(temporary).c_str(), std::filesystem::u8path(destination).c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(temporary.c_str(), destination) == 0;
#endif
}

inline void remove_incomplete(const std::string& temporary) {
    std::error_code error;
    std::filesystem::remove(std::filesystem::u8path(temporary), error);
}

}
