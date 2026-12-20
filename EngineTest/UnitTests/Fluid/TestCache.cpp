#ifdef NDEBUG
#undef NDEBUG
#endif

#include "Engine/ParticleFX/core/FieldSystem.h"
#include "Engine/ParticleFX/interop/GeometryCache.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>

namespace {

std::filesystem::path unique_directory() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() / ("primal-fluid-cache-" + std::to_string(stamp));
}

void write_bytes(const std::filesystem::path& path, const void* bytes, size_t size) {
    FILE* file = std::fopen(path.string().c_str(), "wb");
    assert(file);
    assert(std::fwrite(bytes, 1, size, file) == size);
    assert(std::fclose(file) == 0);
}

void test_pcache_contract(const std::filesystem::path& directory) {
    using prism::pfx::interop::geometry_cache;
    const auto path = directory / "timeline.pcache";
    const float frame3[] = { 1.f, 2.f, 3.f, 4.f, 5.f, 6.f };
    const float frame5[] = { 7.f, 8.f, 9.f, 10.f, 11.f, 12.f };
    geometry_cache source;
    assert(source.add_frame_at(3, frame3, 2) == 0);
    assert(source.add_frame_at(5, frame5, 2) == 1);
    std::string error;
    assert(source.save(path.string().c_str(), error));

    geometry_cache loaded;
    assert(loaded.load(path.string().c_str(), error));
    assert(loaded.frame_count() == 2 && loaded.point_count() == 2);
    uint32_t frame_id = 0;
    assert(loaded.frame_id_at(1, frame_id) && frame_id == 5);
    prism::math::v3 points[2]{};
    assert(loaded.sample_frame(5, points, 2, error));
    assert(points[0].x == 7.f && points[1].z == 12.f);
    assert(!loaded.sample_frame(4, points, 2, error));
    assert(error.find("missing") != std::string::npos);
    assert(loaded.sample(1.f, 24.f, false, points, 2) == 2);
    assert(points[0].x == 7.f);
    assert(source.add_frame_at(5, frame3, 2) == u32_invalid_id);

    const auto before_bad_load = points[0].x;
    const auto truncated = directory / "truncated.pcache";
    const char bytes[] = { 'P', 'C', 'H', '1', 1, 0, 0, 0 };
    write_bytes(truncated, bytes, sizeof(bytes));
    assert(!loaded.load(truncated.string().c_str(), error));
    assert(loaded.sample_frame(5, points, 2, error) && points[0].x == before_bad_load);

    const auto nonfinite = directory / "nonfinite.pcache";
    geometry_cache bad_writer;
    const float invalid[] = { std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f };
    assert(bad_writer.add_frame_at(0, invalid, 1) == u32_invalid_id);
}

void test_pgrid_contract(const std::filesystem::path& directory) {
    using prism::pfx::volume_grid;
    volume_grid field;
    assert(field.init_scalar(3, 3, 3, { -1.f, 2.f, 0.f }, 0.5f, 4.f));
    field.set_scalar(1, 1, 1, 9.f);
    const auto path = directory / "field.pgrid";
    std::string error;
    assert(field.write_pgrid(path.string().c_str(), error));

    volume_grid loaded;
    assert(loaded.init_scalar(2, 2, 2, { 0.f, 0.f, 0.f }, 1.f, 6.f));
    assert(loaded.read_pgrid(path.string().c_str(), error));
    assert(loaded.dim(0) == 3 && loaded.origin().x == -1.f && loaded.cell() == 0.5f);
    prism::math::v3 value{};
    assert(loaded.voxel(1, 1, 1, value) && value.x == 9.f && value.y == 0.f);
    assert(loaded.voxel(2, 2, 2, value));
    assert(!loaded.voxel(3, 0, 0, value));

    const auto invalid_kind = directory / "invalid-kind.pgrid";
    std::filesystem::copy_file(path, invalid_kind);
    FILE* file = std::fopen(invalid_kind.string().c_str(), "r+b");
    assert(file && std::fseek(file, 8, SEEK_SET) == 0);
    const uint32_t bad_kind = 17;
    assert(std::fwrite(&bad_kind, sizeof(bad_kind), 1, file) == 1);
    assert(std::fclose(file) == 0);
    assert(!loaded.read_pgrid(invalid_kind.string().c_str(), error));
    assert(loaded.dim(0) == 3 && loaded.origin().x == -1.f);

    assert(!loaded.init_scalar(0, 2, 2, {}, 1.f, 0.f));
    assert(loaded.dim(0) == 3);
}

} // namespace

int main() {
    const auto directory = unique_directory();
    assert(std::filesystem::create_directory(directory));
    test_pcache_contract(directory);
    test_pgrid_contract(directory);
    std::filesystem::remove_all(directory);
    return 0;
}
