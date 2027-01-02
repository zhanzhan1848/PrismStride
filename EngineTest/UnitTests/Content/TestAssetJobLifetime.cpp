// The process-local job pool has to finish callbacks before content / RHI teardown.
// Exercise the actual loader with a missing file so that no GPU is required.
#include "Content/AsyncResourceLoader.h"
#include "Content/ContentToEngine.h"
#include <cstdlib>
#include "Common/CoreLogStream.h"
#include <atomic>
#include <thread>

using prism::content::AsyncResourceLoader;
using prism::jobsystem::JobSystem;

#define CHECK_LIFETIME(expr) do { if (!(expr)) { \
    PRIMAL_LOG_STREAM(Error, "Test") << "Asset lifetime check failed at " << __LINE__ << ": " #expr; \
    return 1; } } while (false)

int main()
{
    CHECK_LIFETIME(!JobSystem::IsRunning());
    AsyncResourceLoader::Shutdown();
    // Optional real cook, exercised with streaming both off and on. The
    // completion runs on the main thread after the loader releases its map.
    if (const char* model = std::getenv("PRIMAL_TEST_PAGED_MODEL")) {
        using namespace prism;
        CHECK_LIFETIME(AsyncResourceLoader::Initialize());
        id::id_type geometry = id::invalid_id;
        AsyncResourceLoader::Get()->LoadMeshAsync(model, [&](auto id) { geometry = id; });
        AsyncResourceLoader::Shutdown();
        CHECK_LIFETIME(id::is_valid(geometry));
        auto asset = content::acquire_rhi_mesh_asset(content::get_rhi_mesh_id(geometry));
        content::destroy_resource(geometry, content::asset_type::mesh);
        CHECK_LIFETIME(asset && asset->cluster_dag.HasDag());
        const auto* enabled = std::getenv("PRIMAL_DAG_STREAMING");
        const bool paged = enabled && std::string(enabled) == "1";
        CHECK_LIFETIME(bool(asset->vertex_pages) == paged && bool(asset->cluster_dag.page_source) == paged);
        auto copy = *asset;
        CHECK_LIFETIME(graphics::rhi::MaterializeVertexBuffers(copy));
        if (paged) {
            std::vector<u32> vertices;
            std::vector<u8> triangles;
            for (u32 g = 0; g < asset->cluster_dag.groups.size(); ++g)
                CHECK_LIFETIME(asset->cluster_dag.page_source->ReadGroup(g, vertices, triangles));
            CHECK_LIFETIME(graphics::rhi::ComputeGeometryDigest(copy) == asset->card_bake.geometry_digest);
        }
        content::shutdown();
    }
    for (int cycle = 0; cycle < 2; ++cycle) {
        CHECK_LIFETIME(AsyncResourceLoader::Initialize());
        CHECK_LIFETIME(AsyncResourceLoader::Initialize());
        CHECK_LIFETIME(JobSystem::IsRunning());
        const auto caller = std::this_thread::get_id();
        std::atomic<int> completed{};
        auto* loader = AsyncResourceLoader::Get();
        auto mesh = loader->LoadMeshAsync("", [&](auto id) {
            if (id == prism::id::invalid_id && std::this_thread::get_id() == caller &&
                AsyncResourceLoader::Get() == loader) ++completed;
            // Submitting a continuation while the callback mutex is held deadlocks.
            JobSystem::ScheduleOnMainThread([&] {
                ++completed;
                JobSystem::Schedule([&] {
                    JobSystem::ScheduleOnMainThread([&] {
                        if (std::this_thread::get_id() == caller) ++completed;
                    });
                });
            });
        });
        // Prove that the owner pumps a completion even if its worker is
        // waiting for it before retiring the job.
#ifndef __EMSCRIPTEN__
        auto waiting = JobSystem::Schedule([&] {
            JobSystem::ScheduleOnMainThread([&] {
                if (std::this_thread::get_id() == caller) ++completed;
            }).Wait();
        });
#endif
        AsyncResourceLoader::Shutdown();
#ifndef __EMSCRIPTEN__
        CHECK_LIFETIME(waiting.IsComplete() && completed == 4);
#else
        CHECK_LIFETIME(completed == 3);
#endif
        CHECK_LIFETIME(mesh.IsComplete());
        CHECK_LIFETIME(!AsyncResourceLoader::Get() && !JobSystem::IsRunning());
        AsyncResourceLoader::Shutdown();
    }

    // A borrowed pool remains usable. Unrelated queued main-thread work is its
    // owner's responsibility, and must not be run as part of loader shutdown.
    auto config = prism::jobsystem::JobSchedulerConfig::Default();
    config.core_thread_count = 2;
    CHECK_LIFETIME(JobSystem::Initialize(config) && AsyncResourceLoader::Initialize());
    bool borrowedCallback = false;
    JobSystem::ScheduleOnMainThread([&] { borrowedCallback = true; });
    // The loader must finish its own file IO before releasing the registry.
    // Main-thread callbacks belong to the borrowed host and remain queued.
    auto read = AsyncResourceLoader::Get()->LoadMeshAsync("", [&](auto) { borrowedCallback = true; });
    AsyncResourceLoader::Shutdown();
    CHECK_LIFETIME(read.IsComplete());
    CHECK_LIFETIME(!borrowedCallback && JobSystem::IsRunning() && JobSystem::GetWorkerCount() == 2);
    JobSystem::ProcessMainThreadJobs();
    CHECK_LIFETIME(borrowedCallback);
    std::atomic<bool> ran{};
    auto work = JobSystem::Schedule([&] { ran = true; });
    work.Wait();
    CHECK_LIFETIME(ran.load());
    JobSystem::Shutdown();

    // An owner cannot stop a replacement pool, even when the allocator reuses
    // the singleton's address.
    CHECK_LIFETIME(AsyncResourceLoader::Initialize());
    JobSystem::Shutdown();
    CHECK_LIFETIME(JobSystem::Initialize(config));
    AsyncResourceLoader::Shutdown();
    CHECK_LIFETIME(JobSystem::IsRunning());
    auto reentrant = JobSystem::ScheduleOnMainThread([] { JobSystem::Shutdown(); });
    JobSystem::ProcessMainThreadJobs();
    CHECK_LIFETIME(reentrant.IsComplete() && !JobSystem::IsRunning());
    return 0;
}
