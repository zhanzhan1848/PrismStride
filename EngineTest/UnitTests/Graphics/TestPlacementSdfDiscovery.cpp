#include "../TestFramework.h"
#include "Graphics/Nanite/PlacementSdfDiscovery.h"
#include <chrono>
#include <fstream>

namespace fs = std::filesystem;
using namespace prism::graphics::nanite;

namespace {
struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("placement-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~Fixture() { std::error_code ec; fs::remove_all(root, ec); }
};

Engine::Test::TestResult Discovery()
{
    Fixture fixture;
    auto scene = fixture.root / "scenes";
    auto assets = fixture.root / "assets";
    fs::create_directories(scene);
    fs::create_directories(assets);
    fs::path candidates[]{scene/"explicit", scene/"env", scene/"A_global_sdf.v3.cache",
                          scene/"global_sdf.v3.cache", assets/"A_global_sdf.v3.cache"};
    const char* sources[]{"explicit","env","scene_named_sidecar","scene_generic_sidecar","assets_sibling"};
    auto resolve = [&](const char* name) {
        return ResolvePlacementSdfCachePath(candidates[0].string(), candidates[1].string(), scene.string(), name);
    };
    auto missing = resolve("A");
    TEST_ASSERT(!missing.found && !missing.diagnostic.empty(), "Missing cache is nonfatal");
    TEST_ASSERT(!ResolvePlacementSdfCachePath("", "", "", "").found, "No implicit cwd discovery");
    for (const auto& path : candidates)
        std::ofstream(path, std::ios::binary) << "PGSDFC02" << std::string(48, 0);
    for (int i = 0; i < 5; ++i) {
        auto result = resolve("A");
        TEST_ASSERT(result.found && result.valid_header && result.source == std::string(sources[i]) &&
                    fs::equivalent(result.resolved_path, candidates[i]), "Respect discovery priority");
        if (i == 4) TEST_ASSERT(!resolve("B").found, "No stale hit on scene switch");
        std::ofstream(candidates[i], std::ios::binary) << "PGSDFC01" << std::string(48, 0);
    }
    for (const char* corrupt : {"PGSDFC02", "garbage"}) {
        std::ofstream(candidates[0], std::ios::binary) << corrupt;
        auto result = resolve("A");
        TEST_ASSERT(!result.found && !result.valid_header && !result.diagnostic.empty(), "Invalid cache rejected");
    }
    return Engine::Test::TestResult::Passed;
}
}

int main()
{
    Engine::Test::TestSuite suite("Placement SDF discovery");
    suite.AddTestCase({"Priority, invalid headers and scene isolation", Discovery});
    return suite.RunAllTests().failedTests ? 1 : 0;
}
