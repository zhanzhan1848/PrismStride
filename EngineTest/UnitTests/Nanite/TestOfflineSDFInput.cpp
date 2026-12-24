#include "Graphics/Nanite/OfflineSDFMerger.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

using primal::graphics::nanite::OfflineSDFMerger;
namespace fs = std::filesystem;

namespace {
struct PipelineModel {
    primal::utl::vector<u8> bytes;
    u64 group{}, name{}, positions{}, mshl{}, sdf{}, uv{}, cards{};

    template<class T>
    void put(T value) {
        const auto offset = bytes.size();
        bytes.resize(offset + sizeof(value));
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    }
    void zeros(u32 count) { bytes.resize(bytes.size() + count); }

    void appendGroup(u32 lod) {
        group = bytes.size();
        put(0u); put(1u); // empty group name, one mesh
        name = bytes.size();
        put(1u); put(u8('a'));
        put(lod); put(0u); put(0u); put(0x30u); // UVLM and CDB2
        put(3u); put(2u); put(3u); put(0.0f);
        positions = bytes.size();
        zeros(36);
        put(u16(0)); put(u16(1)); put(u16(2));
        mshl = bytes.size();
        put(0x4C48534Du);
        put(1u); zeros(60);
        put(3u); put(0u); put(1u); put(2u);
        put(3u); put(u8(0)); put(u8(1)); put(u8(2));
        sdf = bytes.size();
        put(0x20464453u);
        put(1u); put(1u); put(1u);
        zeros(12);
        put(1.f); put(1.f); put(1.f);
        put(1u); put(u16(32768));
        put(1u); put(u8(255));
        put(4u); zeros(8);
        uv = bytes.size();
        put(0x4D4C5655u); put(3u); zeros(24);
        cards = bytes.size();
        put(0x32424443u); put(2u); put(1u); zeros(32); put(1u); zeros(32);
    }
};
} // namespace

int main(int argc, char** argv) {
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto file = fs::temp_directory_path() / ("primal-sdf-input-" + std::to_string(id) + ".model");
    const auto path = file.string();
    PipelineModel model;
    model.put(0u); model.put(0u); model.put(2u); // empty scene name and material list
    model.appendGroup(0);
    model.appendGroup(1); // consume all its fields but only publish the first group
    OfflineSDFMerger merger;
    auto verify = [&](u64 length, bool valid) {
        std::ofstream stream(file, std::ios::binary | std::ios::trunc);
        stream.write(reinterpret_cast<const char*>(model.bytes.data()), static_cast<std::streamsize>(length));
        stream.close();
        if (!stream) return false;
        const u32 count = merger.LoadFromPipelineModel(path.c_str(), valid);
        if (count == (valid ? 1u : 0u) && merger.IsSignedEncoding() && merger.GetVoxelSize() > 0) return true;
        std::fprintf(stderr, "[OfflineSDFInput] Unexpected state after reading %llu bytes, count=%u\n",
                     static_cast<unsigned long long>(length), count);
        return false;
    };
    const auto length = model.bytes.size();
    bool ok = verify(length, true);
    for (u64 n : {model.group, model.group + 5, model.name + 4, model.positions - 1,
                  model.mshl - 1, model.mshl + 68, model.sdf + 24, model.sdf + 44,
                  model.uv - 1, model.cards - 1, length - 1}) {
        if (!verify(n, false)) ok = false;
    }
    for (u64 offset : {model.group, model.name, model.positions - 16, model.mshl,
                       model.mshl + 4, model.mshl + 68, model.mshl + 84, model.sdf,
                       model.sdf + 4, model.sdf + 40, model.sdf + 46, model.sdf + 51,
                       model.uv, model.uv + 4, model.cards + 4, model.cards + 8, model.cards + 44}) {
        u32 saved;
        std::memcpy(&saved, model.bytes.data() + offset, 4);
        std::memset(model.bytes.data() + offset, 0xff, 4);
        if (!verify(length, false)) {
            std::fprintf(stderr, "[OfflineSDFInput] Bad field at %llu\n", static_cast<unsigned long long>(offset));
            ok = false;
        }
        std::memcpy(model.bytes.data() + offset, &saved, 4);
    }
    ok = verify(length, true) && ok;
    std::error_code ec;
    fs::remove(file, ec);
    if (!ok || ec) return 1;
    if (argc == 2) {
        const fs::path assets(argv[1]);
        const auto plain = (assets / "Sponza.model").string();
        const auto baked = (assets / "Sponza_pipeline_signed_v5.model").string();
        if (!fs::is_regular_file(plain) || merger.LoadFromPipelineModel(plain.c_str()) != 0 ||
            merger.LoadFromPipelineModel(baked.c_str()) != 393) return 1;
        std::puts("[OfflineSDFInput] Sponza rejected plain model, loaded 393 signed v5 fields");
    }
    std::puts("[OfflineSDFInput] Valid, truncated, invalid and retry checks passed");
    return 0;
}