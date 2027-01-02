#pragma once
#include <vector>
#include <memory>
#include "CommonHeaders.h"
#include <unordered_map>
namespace prism::graphics { struct WorldSurfaceMaterial; }
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"

namespace prism::graphics::rhi {
    class RHIGpuMesh;
    class RHIDeviceBase;
}

namespace prism::content
{
    struct CookedSurfaceEntry;
    struct MappedMeshFile;
    id::id_type create_mapped_mesh_resource(const MappedMeshFile& file,
        std::vector<CookedSurfaceEntry>& surfaces, std::string& error, u32* singleKey = nullptr);

	struct asset_type
	{
		enum type : u32
		{
			unkonwn = 0,
			animation,
			audio,
			material,
			mesh,
			skeleton,
			texture,

			count
		};
	};

	struct texture_flags
	{
		enum flags : u32
		{
			is_hdr = 0x01,
			has_alpha = 0x02,
			is_premultiplied_alpha = 0x04,
			is_imported_as_normal_map = 0x08,
			is_cube_map = 0x10,
			is_volume_map = 0x20,
			is_srgb = 0x40,
			// Opaque base color. Alpha stores 1 - emission strength / 3.
			inverse_emission_mask = 0x80,
			alpha_clip = 0x100, // Base-color alpha below 0.5 cuts out the surface.
		};
	};

	typedef struct compiled_shader
	{
		static constexpr u32 hash_length{ 16 };
		constexpr u64 byte_code_size() const { return _byte_code_size; }
		constexpr const u8 *const hash() const { return &_hash[0]; }
		constexpr const u8 *const byte_code() const { return &_byte_code; }
		constexpr const u64 buffer_size() const { return sizeof(_byte_code_size) + hash_length + _byte_code_size; }
		constexpr static u64 buffer_size(u64 size) { return sizeof(_byte_code_size) + hash_length + size; }
	private:
		u64								_byte_code_size;
		u8								_hash[hash_length];
		u8								_byte_code;
	} const *compiled_shader_ptr;

	struct lod_offset
	{
		u16 offset;
		u16 count;
	};

    enum class GraphicsAPI : u32
    {
        Legacy = 0,
        RHI = 1
    };

    // --- Unified resource import: one call per resource ---
[[nodiscard]] id::id_type create_resource(const void *const data, asset_type::type type,
                                          GraphicsAPI api = GraphicsAPI::RHI,
                                          graphics::rhi::RHIDeviceBase* preferred_device = nullptr);

    // character-animation S1：带显式尺寸的导入（skeleton/animation blob 自身不
    // 携带总长，需要调用方给 extent；其余类型忽略 size 并转发无尺寸版本）。
[[nodiscard]] id::id_type create_resource(const void *const data, u64 size, asset_type::type type,
                                          GraphicsAPI api = GraphicsAPI::RHI,
                                          graphics::rhi::RHIDeviceBase* preferred_device = nullptr);
    void destroy_resource(id::id_type id, asset_type::type type, GraphicsAPI api = GraphicsAPI::RHI);
    // The caller has detached the mesh from the scene and confirmed device idle.
    void destroy_mesh_after_idle(id::id_type id, graphics::rhi::RHIDeviceBase& owner);

    // 释放 register_mesh_asset 返回的裸 rhi_mesh_assets id(destroy_resource
    // 走 geometry_hierarchies 包装 id 的解码路径,不能用于裸 id)
    void release_mesh_asset(id::id_type rhi_mesh_id);
    void shutdown();

    // RHI Forwarding Helpers
    u32 get_texture_flags(id::id_type texture_id);
    std::shared_ptr<const graphics::WorldSurfaceMaterial> get_texture_cutout(id::id_type texture_id);
    graphics::rhi::ResourceHandle get_rhi_texture_handle(id::id_type id);
    // Parallel cache hits only. Missing BLASes stay on the lazy build path.
    void preload_rhi_mesh_blas(const std::vector<id::id_type>& meshes);
    std::shared_ptr<const graphics::ray_geometry::MeshBLAS> get_rhi_mesh_blas(id::id_type id, bool renderSah = false);
    // Keeps the immutable CPU data alive independently of the registry slot.
    std::shared_ptr<const graphics::rhi::RHIMeshAsset> acquire_rhi_mesh_asset(id::id_type id);
    bool get_rhi_mesh_asset(id::id_type id, graphics::rhi::RHIMeshAsset& asset);
    // T4.2：只拷贝 id 对应资产的 card bake（无数据返回 false）。供运行时
    // 卡片注册按实例调用——避免整资产拷贝，也避免 get_rhi_gpu_mesh 的按需建 GPU mesh。
    bool get_rhi_mesh_card_bake(id::id_type id, graphics::rhi::RHICardBakeData& out);
    // [Phase 2 content-ready 门禁]：零拷贝存在性检查（门禁每帧按实例轮询）。
    bool has_rhi_mesh_card_bake(id::id_type id);
    graphics::rhi::RHIGpuMesh* get_rhi_gpu_mesh(id::id_type id);

    // Register a pre-built RHIMeshAsset (from custom binary parsing or procedural generation).
    // Returns geometry_hierarchies ID — same ID space as create_resource(mesh).
    id::id_type register_mesh_asset(graphics::rhi::RHIMeshAsset& asset);

    // Extract the internal rhi_mesh_assets ID from a geometry_hierarchies ID
    id::id_type get_rhi_mesh_id(id::id_type geometry_id);
    // All parts of a level switch together. The source owns every returned handle.
    struct MeshLevel {
        f32 distance;
        std::vector<id::id_type> parts;
    };
    std::vector<MeshLevel> get_mesh_levels(id::id_type geometry_id);
    std::vector<id::id_type> get_base_mesh_parts(id::id_type geometry_id);
    struct MeshSurfaceBinding {
        u32 slot{u32_invalid_id};
        u32 slotCount{};
        std::shared_ptr<const graphics::WorldSurfaceMaterial> surface;
        bool hasTangentFrame{};
    };
    // FBX addresses the header directly. OBJ/glTF use a name hash, with
    // zero reserved for a primitive without a material.
    struct WorldSurfaceTable {
        std::vector<std::shared_ptr<const graphics::WorldSurfaceMaterial>> slots;
        std::unordered_map<u32, MeshSurfaceBinding> names;
        MeshSurfaceBinding Resolve(u32 key, bool named) const {
            const auto count = static_cast<u32>(slots.size());
            if (named ? key == 0 : key == u32_invalid_id) return {u32_invalid_id, count, {}};
            if (named) {
                const auto i = names.find(key);
                return i == names.end() ? MeshSurfaceBinding{} : i->second;
            }
            if (key >= count) return {};
            return {key, count, slots[key]};
        }
    };
    void attach_mesh_surfaces(id::id_type geometry_id, const WorldSurfaceTable& materials);
    MeshSurfaceBinding get_mesh_surface_binding(id::id_type geometry_id);
    std::shared_ptr<const graphics::WorldSurfaceMaterial> get_mesh_surface(id::id_type geometry_id);

    // Insert a pre-encoded fake_pointer (single_mesh_marker | submesh_view_id
    // in the high bits) into geometry_hierarchies and return the new
    // geometry_content_id. Bridges RHI-registered meshes into the legacy
    // add_render_item path.
    id::id_type add_legacy_geometry_hierarchy(uint8_t* fake_pointer);

    using GpuMeshCallback = std::function<void(id::id_type, graphics::rhi::RHIGpuMesh*)>;
    void foreach_gpu_mesh(GpuMeshCallback callback);

	id::id_type add_shader_group(const u8* const* shaders, u32 num_shaders, const u32 *const keys);
	void remove_shader_group(id::id_type id);
	compiled_shader_ptr get_shader(id::id_type id, u32 shader_key);
#if defined(__APPLE__)
	void add_shader_function_name(id::id_type shader_group_id, const char* name);
	const char* get_shader_function_name(id::id_type shader_group_id);
	void remove_shader_function_name(id::id_type shader_group_id);
#endif

	void get_submesh_gpu_ids(id::id_type geometry_content_id, u32 id_count, id::id_type *const gpu_ids);
	void get_lod_offsets(const id::id_type *const geometry_ids, const f32 *const thresholds, u32 id_count, utl::vector<lod_offset>& offsets);
}
