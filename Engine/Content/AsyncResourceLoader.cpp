#include "AsyncResourceLoader.h"
#include "CookedMeshAdapter.h"
#include "Graphics/Scene/WorldSurfaceMaterial.h"
#include "Utilities/Hash.h"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include "ContentToEngine.h"
#include "../JobSystem/JobSystem.h"

// STB image implementation - must be defined in exactly one translation unit
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"  // third_party/stb submodule

#include "Utilities/IOStream.h"
#include <future>
#include <fstream>
#include <iostream>
#include <vector>
#include "Engine/Common/CoreLogStream.h"

namespace prism::content {

AsyncResourceLoader* AsyncResourceLoader::s_instance = nullptr;

AsyncResourceLoader::AsyncResourceLoader() = default;

AsyncResourceLoader::~AsyncResourceLoader() = default;

AsyncResourceLoader* AsyncResourceLoader::Get()
{
    return s_instance;
}

bool AsyncResourceLoader::Initialize()
{
    using jobsystem::JobSystem;
    if (s_instance && s_instance->_shutting_down) return false;
    const bool start = !JobSystem::IsRunning();
    if (start && !JobSystem::Initialize()) return false;
    if (!s_instance) s_instance = new AsyncResourceLoader();
    if (start) s_instance->_owned_job_generation = JobSystem::Generation();
    return true;
}

void AsyncResourceLoader::Shutdown()
{
    using jobsystem::JobSystem;
    if (!s_instance || s_instance->_shutting_down) return;
    s_instance->_shutting_down = true;

    // Borrowed pools outlive the loader. Never stop a replacement singleton
    // even if the allocator happened to reuse the same address.
    const auto owned = s_instance->_owned_job_generation;
    if (owned && owned == JobSystem::Generation())
    {
        JobSystem::Shutdown();
        const char* trace = std::getenv("PRIMAL_P1_PLAYER");
        if (trace && std::strcmp(trace, "1") == 0 && !JobSystem::IsRunning())
            PRIMAL_LOG_STREAM(Info, "Player") << "[P1PlayerExit] completed=asset_workers" << std::endl;
    }
    else
    {
        // The host owns the main queue. Only wait for our resource writers,
        // before content::shutdown tears down their destinations.
        while (!s_instance->_in_flight.empty())
        {
            s_instance->_in_flight.front().Wait();
            s_instance->_in_flight.pop();
        }
    }
    delete s_instance;
    s_instance = nullptr;
}

jobsystem::JobHandle AsyncResourceLoader::Track(jobsystem::JobHandle handle)
{
    if (_owned_job_generation != jobsystem::JobSystem::Generation() && !handle.IsComplete())
    {
        std::lock_guard<std::mutex> lock(_upload_mutex);
        while (!_in_flight.empty() && _in_flight.front().IsComplete())
            _in_flight.pop();
        _in_flight.push(handle);
    }
    return handle;
}

utl::vector<TextureLoadResult> AsyncResourceLoader::LoadTexturesParallel(
    const utl::vector<std::string>& paths,
    TextureProgressCallback progress_callback)
{
    utl::vector<TextureLoadResult> results(paths.size());
    std::atomic<u32> completed_count{ 0 };
    
    if (!jobsystem::JobSystem::IsRunning())
    {
        for (size_t i = 0; i < paths.size(); ++i)
        {
            results[i].path = paths[i];
            results[i].success = false;
            results[i].error_message = "Job system not initialized";
        }
        return results;
    }
    
    auto handle = jobsystem::JobSystem::ParallelFor(static_cast<u32>(paths.size()),
        [&](u32 index)
        {
            const std::string& path = paths[index];
            TextureLoadResult& result = results[index];
            result.path = path;
            
            int width, height, channels;
            u8* pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
            
            if (!pixels)
            {
                result.success = false;
                result.error_message = "Failed to load texture file";
            }
            else
            {
                result.width = static_cast<u32>(width);
                result.height = static_cast<u32>(height);
                
                u32 row_pitch = static_cast<u32>(width) * 4;
                u32 slice_pitch = static_cast<u32>(height) * row_pitch;
                
                // Create proper texture blob format expected by create_resource
                // Format: width, height, array_size, flags, mip_levels, format, row_pitch, slice_pitch, pixel_data
                size_t blob_size = (6 * sizeof(u32)) + (2 * sizeof(u32) + slice_pitch);
                utl::vector<u8> blob(blob_size);
                utl::blob_stream_writer writer(blob.data(), blob.size());
                
                writer.write(static_cast<u32>(width));
                writer.write(static_cast<u32>(height));
                writer.write(1u);   // array_size
                writer.write(0u);   // flags
                writer.write(1u);   // mip_levels
                writer.write(29u);  // format = RGBA8_sRGB (29 = sRGB, 28 = UNorm)
                writer.write(row_pitch);
                writer.write(slice_pitch);
                writer.write(pixels, slice_pitch);
                
                stbi_image_free(pixels);
                
                (void)channels; // Suppress unused variable warning
                asset_type::type type = asset_type::texture;
                result.handle = create_resource(blob.data(), type);
                result.success = result.handle != id::invalid_id;
                
                if (!result.success)
                {
                    result.error_message = "Failed to create GPU resource";
                    printf("[AsyncResourceLoader] Failed for: %s\n", path.c_str());
                }
            }
            
            u32 completed = ++completed_count;
            if (progress_callback)
            {
                progress_callback(completed, static_cast<u32>(paths.size()), path);
            }
        });
    
    handle.Wait();
    
    return results;
}

jobsystem::JobHandle AsyncResourceLoader::LoadTexturesAsync(
    const utl::vector<std::string>& paths,
    TextureCompleteCallback complete_callback,
    TextureProgressCallback progress_callback)
{
    if (!jobsystem::JobSystem::IsRunning())
    {
        if (complete_callback)
        {
            utl::vector<TextureLoadResult> empty_results;
            complete_callback(empty_results);
        }
        return jobsystem::JobHandle();
    }
    
    auto results = std::make_shared<utl::vector<TextureLoadResult>>(paths.size());
    auto completed_count = std::make_shared<std::atomic<u32>>(0);
    auto total_count = static_cast<u32>(paths.size());
    auto paths_ptr = std::make_shared<utl::vector<std::string>>();
    for (const auto& p : paths) { paths_ptr->push_back(p); }
    
    printf("[AsyncResourceLoader] LoadTexturesAsync: %zu paths, results vector size: %zu\n", 
           paths.size(), results->size());
    
    // Use ParallelFor with lambda that schedules callback when last job completes
    // This avoids deadlock from waiting in a worker thread
    auto handle = jobsystem::JobSystem::ParallelFor(static_cast<u32>(paths.size()),
        [results, completed_count, total_count, paths_ptr, progress_callback, complete_callback](u32 index)
        {
            printf("[AsyncResourceLoader] Job %u started\n", index);
            const std::string& path = (*paths_ptr)[index];
            TextureLoadResult& result = (*results)[index];
            result.path = path;
            
            int width, height, channels;
            u8* pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
            
            if (!pixels)
            {
                result.success = false;
                result.error_message = "Failed to load texture file";
                printf("[AsyncResourceLoader] Job %u FAILED to load: %s\n", index, path.c_str());
            }
            else
            {
                result.width = static_cast<u32>(width);
                result.height = static_cast<u32>(height);
                
                u32 row_pitch = static_cast<u32>(width) * 4;
                u32 slice_pitch = static_cast<u32>(height) * row_pitch;
                
                // Create proper texture blob format expected by create_resource
                size_t blob_size = (6 * sizeof(u32)) + (2 * sizeof(u32) + slice_pitch);
                utl::vector<u8> blob(blob_size);
                utl::blob_stream_writer writer(blob.data(), blob.size());
                
                writer.write(static_cast<u32>(width));
                writer.write(static_cast<u32>(height));
                writer.write(1u);   // array_size
                writer.write(0u);   // flags
                writer.write(1u);   // mip_levels
                writer.write(29u);  // format = RGBA8_sRGB (29 = sRGB, 28 = UNorm)
                writer.write(row_pitch);
                writer.write(slice_pitch);
                writer.write(pixels, slice_pitch);
                
                stbi_image_free(pixels);
                
                (void)channels; // Suppress unused variable warning
                asset_type::type type = asset_type::texture;
                result.handle = create_resource(blob.data(), type);
                result.success = result.handle != id::invalid_id;
                
                if (!result.success)
                {
                    result.error_message = "Failed to create GPU resource";
                }
                printf("[AsyncResourceLoader] Job %u completed: %s (%ux%u) success=%d\n", 
                       index, path.c_str(), width, height, result.success);
            }
            
            // Increment completed count and check if we're the last one
            u32 completed = ++(*completed_count);
            
            // Call progress callback
            if (progress_callback)
            {
                progress_callback(completed, total_count, path);
            }
            
            // If this is the last job, schedule the completion callback on main thread
            // This avoids deadlock - no worker thread blocks waiting for other workers
            if (completed == total_count && complete_callback)
            {
                printf("[AsyncResourceLoader] All jobs done! results size: %zu\n", results->size());
                jobsystem::JobSystem::ScheduleOnMainThread([results, complete_callback]()
                {
                    printf("[AsyncResourceLoader] MainThread callback: results size: %zu\n", results->size());
                    complete_callback(*results);
                });
            }
        });
    
    return Track(handle);
}

static bool decode_model_surface(const std::string& modelPath,
                                 const std::vector<CookedSurfaceEntry>& entries,
                                 WorldSurfaceTable& materials)
{
    // The editor's cooked mirror retains the source folder below platform/configuration.
    // Direct project runs can resolve original image URIs until a portable export relocates them.
    const auto directory = std::filesystem::path(modelPath).parent_path();
    std::filesystem::path sourceDirectory;
    for (auto folder = directory; !folder.empty() && folder != folder.root_path(); folder = folder.parent_path()) {
        if (folder.filename() != "Cooked" || folder.parent_path().filename() != ".Primal") continue;
        auto relative = directory.lexically_relative(folder);
        auto it = relative.begin();
        if (it == relative.end() || ++it == relative.end()) break;
        sourceDirectory = folder.parent_path().parent_path();
        for (++it; it != relative.end(); ++it) sourceDirectory /= *it;
        break;
    }
    auto readImage = [&](const std::string& name, graphics::WorldSurfaceImage& image) {
        if (name.empty()) return true;
        auto candidate = directory / std::filesystem::u8path(name);
        std::error_code ec;
        if (!sourceDirectory.empty() && !std::filesystem::is_regular_file(candidate,ec))
            candidate = sourceDirectory / std::filesystem::u8path(name);
        const auto file = candidate.string();
        int w{}, h{}, channels{};
        if (!stbi_info(file.c_str(), &w, &h, &channels) || w <= 0 || h <= 0 ||
            uint64_t(w)*h > (128u << 20)/4) return false;
        auto* pixels = stbi_load(file.c_str(), &w, &h, &channels, 4);
        if (!pixels) return false;
        image.Set(pixels, u32(w), u32(h));
        stbi_image_free(pixels);
        return true;
    };
    materials.slots.resize(entries.size());
    for (u32 i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        u32 hash{};
        utl::MurmurHash3_x86_32(entry.name.data(), int(entry.name.size()), 123, &hash);
        const auto [it, unique] = materials.names.try_emplace(hash,
            MeshSurfaceBinding{i, static_cast<u32>(entries.size()), {}});
        // A duplicate name has no unique texture slot. Legacy SMAT still
        // resolves the sole non-default record, as it did before slot binding.
        if (!unique) {
            it->second.slot = u32_invalid_id;
            it->second.slotCount = 0;
        }
        if (entry.surface.IsDefault()) continue;
        if (it->second.surface) {
            PRIMAL_LOG_STREAM(Error,"Asset") << "Ambiguous cooked material key for " << entry.name;
            return false;
        }
        auto material = std::make_shared<graphics::WorldSurfaceMaterial>();
        material->values = entry.surface;
        if (!readImage(entry.surface.emission_texture, material->emission) ||
            (entry.surface.masked && !readImage(entry.albedo_path, material->opacity))) {
            PRIMAL_LOG_STREAM(Error,"Asset") << "Required surface image missing for " << entry.name;
            return false;
        }
        it->second.surface = materials.slots[i] = std::move(material);
    }
    return true;
}

jobsystem::JobHandle AsyncResourceLoader::LoadMeshAsync(
    const std::string& path,
    MeshCompleteCallback complete_callback)
{
    if (!jobsystem::JobSystem::IsRunning())
    {
        if (complete_callback)
        {
            complete_callback(id::invalid_id);
        }
        return jobsystem::JobHandle();
    }
    
    auto handle = jobsystem::JobSystem::Schedule([path, complete_callback]()
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open())
        {
            if (complete_callback)
            {
                jobsystem::JobSystem::ScheduleOnMainThread([complete_callback]()
                {
                    complete_callback(id::invalid_id);
                });
            }
            return;
        }
        
        std::streamsize size = file.tellg();
        file.seekg(0, std::ios::beg);
        
        utl::vector<u8> buffer(size);
        if (!file.read(reinterpret_cast<char*>(buffer.data()), size))
        {
            if (complete_callback)
            {
                jobsystem::JobSystem::ScheduleOnMainThread([complete_callback]()
                {
                    complete_callback(id::invalid_id);
                });
            }
            return;
        }
        
        std::vector<u8> geometry_blob;
        std::string parse_error;
        id::id_type mesh_id = id::invalid_id;
        std::vector<CookedSurfaceEntry> surfaces;
        u32 singleKey{};
        if (normalize_cooked_mesh_scene(buffer.data(), buffer.size(), geometry_blob, &parse_error, &surfaces, &singleKey))
        {
            WorldSurfaceTable materials;
            if (decode_model_surface(path, surfaces, materials)) {
                // A split primitive uses local slot zero. Preserve its original
                // key in the mesh and use the existing key-to-slot lookup.
                if (singleKey != UINT32_MAX) {
                    materials.slots.resize(1);
                    if (singleKey) materials.names.emplace(singleKey, MeshSurfaceBinding{0, 1, {}});
                }
                mesh_id = create_resource(geometry_blob.data(), asset_type::mesh);
                if (mesh_id != id::invalid_id && !materials.slots.empty()) attach_mesh_surfaces(mesh_id, materials);
            }
        }
        else
        {
            PRIMAL_LOG_STREAM(Error, "Asset") << "[AsyncResourceLoader] Invalid cooked mesh '" << path
                      << "': " << parse_error << std::endl;
        }
        
        if (complete_callback)
        {
            jobsystem::JobSystem::ScheduleOnMainThread([complete_callback, mesh_id]()
            {
                complete_callback(mesh_id);
            });
        }
    });
    if (handle.HasFailed()) return {};
    return Track(handle);
}

void AsyncResourceLoader::ProcessPendingUploads()
{
}

u32 AsyncResourceLoader::GetPendingUploadCount() const
{
    return _pending_upload_count.load();
}

} // namespace prism::content
