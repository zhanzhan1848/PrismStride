#include "Engine/Common/CoreLogStream.h"
// Stubs + side-table implementations for content APIs excluded from the
// Emscripten build (ContentToEngine.cpp uses a fake_pointer encoding that
// assumes sizeof(uintptr_t) > sizeof(id::id_type), which fails on wasm32).
#ifdef __EMSCRIPTEN__

#include "Engine/Common/CommonHeaders.h"
#include "Engine/Content/ContentToEngine.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Graphics/RHI/Core/RHIMeshAsset.h"
#include "Engine/Graphics/RHI/Core/RHIGpuMesh.h"
#include "Engine/Graphics/RHI/Core/RHISystem.h"
#include "Engine/Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#include "Engine/Graphics/Nanite/NaniteResourceManager.h"
#include "Engine/Utilities/IOStream.h"
#include "Engine/Graphics/Utilities/GeometryFirstHit.h"

#include <unordered_map>
#include <memory>
#include <mutex>

namespace prism::content {
namespace {

// Side-tables replacing ContentToEngine.cpp's free_list + pointer-tagging
// scheme. Plain maps keyed by the id register_mesh_asset hands out.
std::mutex& asset_mutex() {
    static std::mutex m;
    return m;
}
struct MeshEntry {
    std::shared_ptr<const graphics::rhi::RHIMeshAsset> asset;
    MeshSurfaceBinding binding;
    std::shared_ptr<const graphics::ray_geometry::MeshBLAS> blas;
};
std::unordered_map<id::id_type, MeshEntry>& asset_table() {
    static std::unordered_map<id::id_type, MeshEntry> t;
    return t;
}
// Nanite borrows mesh pointers. Switching the active registration must
// keep the other live registrations' wrappers and their addresses stable.
using MeshBucket = std::unordered_map<id::id_type, std::unique_ptr<graphics::rhi::RHIGpuMesh>>;
std::unordered_map<u32, MeshBucket>& gpu_mesh_table() {
    static std::unordered_map<u32, MeshBucket> t;
    return t;
}
// Call with asset_mutex held. RHIGpuMesh::Destroy drops CPU metadata without
// calling the retired device. Avoid a registry scan on single-device hits.
void prune_retired_meshes(u32 active) {
    auto& buckets = gpu_mesh_table();
    if (buckets.size() == 1 && buckets.begin()->first == active) return;
    std::erase_if(buckets, [](const auto& bucket) {
        return !graphics::rhi::g_deviceManager.GetDevice(bucket.first);
    });
}
id::id_type next_mesh_id{1};

// Texture side-table: id::id_type -> RHI texture handle. Mirrors the mesh
// pattern. Without this, create_resource / get_rhi_texture_handle are no-ops
// and every material falls back to white_texture_.
struct CachedTexture {
    u32 registration{};
    std::weak_ptr<const graphics::rhi::DawnDevice::WasmLifetime> lifetime;
    graphics::rhi::ResourceHandle handle{graphics::rhi::handles::INVALID_RESOURCE};
    u32 flags{};

    graphics::rhi::DawnDevice* owner() const {
        const auto live = lifetime.lock();
        if (!live || !live->device) return nullptr;
        // A registered texture dies with its exact registration. An explicit
        // unregistered owner is identified solely by its initialization.
        if (registration && graphics::rhi::g_deviceManager.GetDevice(registration) != live->device)
            return nullptr;
        return live->device;
    }
};
std::unordered_map<id::id_type, CachedTexture>& texture_table() {
    static std::unordered_map<id::id_type, CachedTexture> t;
    return t;
}
id::id_type next_texture_id{0x80000001};

} // anonymous namespace

id::id_type register_mesh_asset(graphics::rhi::RHIMeshAsset& asset) {
    std::lock_guard<std::mutex> lock(asset_mutex());
    id::id_type id = next_mesh_id++;
    asset.triangle_blas.reset(); // Geometry may have changed since the copy.
    asset_table().emplace(id, MeshEntry{std::make_shared<const graphics::rhi::RHIMeshAsset>(std::move(asset)), {}, {}});
    return id;
}

void foreach_gpu_mesh(GpuMeshCallback callback) {
    if (!callback) return;
    std::lock_guard<std::mutex> lock(asset_mutex());
    const auto& devices = graphics::rhi::g_deviceManager;
    const u32 owner = devices.GetRegistrationId(devices.GetActiveDevice());
    prune_retired_meshes(owner);
    const auto bucket = gpu_mesh_table().find(owner);
    if (bucket == gpu_mesh_table().end()) return;
    for (auto& [id, mesh] : bucket->second) callback(id, mesh.get());
}

id::id_type create_mapped_mesh_resource(const MappedMeshFile&,
        std::vector<CookedSurfaceEntry>&, std::string&, u32*) { return id::invalid_id; }

std::shared_ptr<const graphics::rhi::RHIMeshAsset> acquire_rhi_mesh_asset(id::id_type id) {
    std::lock_guard<std::mutex> lock(asset_mutex());
    auto it = asset_table().find(id);
    return it == asset_table().end() ? nullptr : it->second.asset;
}

bool get_rhi_mesh_asset(id::id_type id, graphics::rhi::RHIMeshAsset& out) {
    std::shared_ptr<const graphics::rhi::RHIMeshAsset> owner;
    std::shared_ptr<const graphics::ray_geometry::MeshBLAS> blas;
    {
        std::lock_guard<std::mutex> lock(asset_mutex());
        auto it = asset_table().find(id);
        if (it == asset_table().end()) return false;
        owner = it->second.asset;
        blas = it->second.blas;
    }
    out = *owner;
    out.triangle_blas = std::move(blas);
    return true;
}

graphics::rhi::RHIGpuMesh* get_rhi_gpu_mesh(id::id_type id) {
    const auto& devices = graphics::rhi::g_deviceManager;
    auto* device = devices.GetActiveDevice();
    const u32 owner = devices.GetRegistrationId(device);
    {
        std::lock_guard<std::mutex> lock(asset_mutex());
        prune_retired_meshes(owner);
        if (!owner) return nullptr;
        const auto bucket = gpu_mesh_table().find(owner);
        if (bucket != gpu_mesh_table().end()) {
            const auto it = bucket->second.find(id);
            if (it != bucket->second.end()) return it->second.get();
        }
    }
    const auto asset = acquire_rhi_mesh_asset(id);
    if (!asset) return nullptr;
    auto mesh = std::make_unique<graphics::rhi::RHIGpuMesh>();
    if (!mesh->Initialize(*device, *asset)) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(asset_mutex());
    if (devices.GetDevice(owner) != device) return nullptr;
    return gpu_mesh_table()[owner].try_emplace(id, std::move(mesh)).first->second.get();
}

graphics::rhi::ResourceHandle get_rhi_texture_handle(id::id_type id) {
    std::lock_guard<std::mutex> lock(asset_mutex());
    auto it = texture_table().find(id);
    if (it == texture_table().end() || !it->second.owner())
        return graphics::rhi::handles::INVALID_RESOURCE;
    return it->second.handle;
}

std::shared_ptr<const graphics::WorldSurfaceMaterial> get_texture_cutout(id::id_type) {
    return {};
}

u32 get_texture_flags(id::id_type id) {
    std::lock_guard<std::mutex> lock(asset_mutex());
    auto it = texture_table().find(id);
    return (it != texture_table().end() && it->second.owner()) ? it->second.flags : 0u;
}

// The metal ContentToEngine encodes RHI id into a fake pointer; on WASM the side-table
// scheme uses the same id for both layers, so get_rhi_mesh_id is the identity function.
id::id_type get_rhi_mesh_id(id::id_type geometry_id) {
    return geometry_id;
}

std::vector<id::id_type> get_base_mesh_parts(id::id_type id) {
    // Browser loaders register each decoded primitive with its own content ID.
    std::lock_guard lock(asset_mutex());
    if (!asset_table().contains(id)) return {};
    return {id};
}

std::vector<MeshLevel> get_mesh_levels(id::id_type id) {
    auto parts = get_base_mesh_parts(id);
    if (parts.empty()) return {};
    return {{0.f, std::move(parts)}};
}

void attach_mesh_surfaces(id::id_type id, const WorldSurfaceTable& materials) {
    std::lock_guard lock(asset_mutex());
    const auto mesh = asset_table().find(id);
    if (mesh == asset_table().end()) return;
    const auto key = mesh->second.asset->material_idx;
    mesh->second.binding = materials.Resolve(key, key >= materials.slots.size());
}

MeshSurfaceBinding get_mesh_surface_binding(id::id_type id) {
    std::lock_guard lock(asset_mutex());
    const auto mesh = asset_table().find(id);
    return mesh == asset_table().end() ? MeshSurfaceBinding{} : mesh->second.binding;
}

std::shared_ptr<const graphics::WorldSurfaceMaterial> get_mesh_surface(id::id_type id) {
    return get_mesh_surface_binding(id).surface;
}

void preload_rhi_mesh_blas(const std::vector<id::id_type>&) {}

// The browser owns the decoded mesh in this table. Build the same BLAS
// as native once per mesh, without a disk cache in MEMFS.
std::shared_ptr<const graphics::ray_geometry::MeshBLAS> get_rhi_mesh_blas(id::id_type id, bool) {
    std::lock_guard lock(asset_mutex());
    auto it = asset_table().find(id);
    if (it == asset_table().end()) return {};
    auto& entry = it->second;
    if (!entry.blas)
        entry.blas = graphics::ray_geometry::BuildMeshBLAS(*entry.asset);
    return entry.blas;
}

bool get_rhi_mesh_card_bake(id::id_type id, graphics::rhi::RHICardBakeData& out) {
    std::lock_guard lock(asset_mutex());
    auto it = asset_table().find(id);
    out = it == asset_table().end() ? graphics::rhi::RHICardBakeData{} : it->second.asset->card_bake;
    return !out.cards.empty();
}

bool has_rhi_mesh_card_bake(id::id_type id) {
    std::lock_guard lock(asset_mutex());
    auto it = asset_table().find(id);
    return it != asset_table().end() && !it->second.asset->card_bake.cards.empty();
}

// 签名必须与 ContentToEngine.h 的声明逐参一致（第 4 参 preferred_device 带默认
// 值，但定义少参即成另一个重载——链接期 undefined symbol 的真凶，R40 修正）。
id::id_type create_resource(const void* data, asset_type::type type, GraphicsAPI api,
                            graphics::rhi::RHIDeviceBase* preferred_device) {
    if (!data) return id::invalid_id;
    if (type != asset_type::texture) return id::invalid_id;

    auto* device = preferred_device ? preferred_device : graphics::rhi::g_deviceManager.GetActiveDevice();
    if (!device || !device->IsValid() || device->GetPlatform() != graphics::rhi::RHIPlatform::Dawn) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[StubsEmscripten] create_resource: no valid Dawn device" << std::endl;
        return id::invalid_id;
    }
    const u32 owner = graphics::rhi::g_deviceManager.GetRegistrationId(device);

    // Mirror ContentToEngine.cpp Dawn branch (880-948).
    utl::blob_stream_reader blob((const u8*)data);
    const u32 width{ blob.read<u32>() };
    const u32 height{ blob.read<u32>() };
    const u32 array_size{ blob.read<u32>() };
    [[maybe_unused]] const u32 flags{ blob.read<u32>() };
    const u32 mip_levels{ blob.read<u32>() };
    const u32 format_u32{ blob.read<u32>() };

    graphics::rhi::TextureDesc desc{};
    desc.size = { width, height, 1 };
    desc.arraySize = array_size;
    desc.mipLevels = mip_levels;
    desc.type = (array_size > 1) ? graphics::rhi::TextureType::Texture2DArray
                                 : graphics::rhi::TextureType::Texture2D;

    if (format_u32 == 28) desc.format = graphics::rhi::DataFormat::RGBA8_UNorm;
    else if (format_u32 == 29) desc.format = graphics::rhi::DataFormat::RGBA8_sRGB;
    else if (format_u32 == 71) desc.format = graphics::rhi::DataFormat::BC1_UNorm;
    else if (format_u32 == 72) desc.format = graphics::rhi::DataFormat::BC1_sRGB;
    else if (format_u32 == 98) desc.format = graphics::rhi::DataFormat::BC7_UNorm;
    else if (format_u32 == 99) desc.format = graphics::rhi::DataFormat::BC7_sRGB;
    else desc.format = graphics::rhi::DataFormat::RGBA8_UNorm;

    desc.usage = graphics::rhi::TextureUsage::ShaderResource
               | graphics::rhi::TextureUsage::CopyDest
               | graphics::rhi::TextureUsage::CopySource;

    auto handle = device->CreateTexture(desc);
    if (handle == graphics::rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[StubsEmscripten] CreateTexture failed w=" << width << " h=" << height
                  << " fmt=" << format_u32 << std::endl;
        return id::invalid_id;
    }

    auto* dawnDevice = static_cast<graphics::rhi::DawnDevice*>(device);
    for (u32 i{0}; i < array_size; ++i) {
        for (u32 j{0}; j < mip_levels; ++j) {
            const u32 row_pitch{ blob.read<u32>() };
            const u32 slice_pitch{ blob.read<u32>() };
            u32 mipWidth = std::max(1u, width >> j);
            u32 mipHeight = std::max(1u, height >> j);
            dawnDevice->UpdateTextureData(handle, blob.position(),
                0, 0, i, mipWidth, mipHeight, 1, row_pitch, j);
            blob.skip(slice_pitch);
        }
    }

    id::id_type new_id;
    {
        std::lock_guard<std::mutex> lock(asset_mutex());
        new_id = next_texture_id++;
        texture_table().emplace(new_id, CachedTexture{owner, dawnDevice->GetWasmLifetime(), handle, flags});
    }
    return new_id;
}

// R40：MaterialDataBuilder（Nanite 材质纹理路径）与 SceneDataAdapter 的清理路径
// 都会走到 destroy_resource；WASM 侧同样用 side-table 反查后经设备释放纹理。
void destroy_resource(id::id_type id, asset_type::type type, GraphicsAPI api) {
    if (!id::is_valid(id)) return;
    if (type == asset_type::texture) {
        CachedTexture texture;
        {
            std::lock_guard<std::mutex> lock(asset_mutex());
            auto it = texture_table().find(id);
            if (it == texture_table().end()) return;
            texture = it->second;
            texture_table().erase(it);
        }
        if (texture.handle != graphics::rhi::handles::INVALID_RESOURCE) {
            if (auto* device = texture.owner())
                device->DestroyTexture(texture.handle);
        }
    }
    // mesh 类资源由 asset_table/gpu_mesh_table 承载（register_mesh_asset 路径），
    // 其释放走各自的 release/registry 接口；此处与原生 ContentToEngine.cpp 一致地
    // 只处理 texture 类型，其余类型静默忽略。
}

void shutdown() {
    // Process-lifetime CPU assets may still be borrowed by live devices.
    std::lock_guard<std::mutex> lock(asset_mutex());
    prune_retired_meshes(0);
}

} // namespace prism::content

// NaniteResourceManager is now compiled for WASM (CMakeLists filter removed);
// AddGeometryRef / ReleaseGeometryRef / GetOrCreateResource have real impls.

#endif // __EMSCRIPTEN__
