#include "CookedMeshAdapter.h"
#include "MappedMeshFile.h"
#include "ContentToEngine.h"
#include "../Animation/AnimationRuntime.h"
#include "Graphics/Renderer.h"
#include "Graphics/Scene/WorldSurfaceMaterial.h"
#include "Utilities/IOStream.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <future>
#include <unordered_set>
#include <iostream>

// RHI Headers
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include "Graphics/Utilities/GeometryFirstHit.h"
#include "Graphics/Utilities/GeometryBVHStore.h"
#include "Graphics/Utilities/ExperimentalSAHMesh.h"
#include "Graphics/RHI/Core/RHIGpuMesh.h"
#include "Engine/Common/CoreLogStream.h"
#ifdef __APPLE__
#if defined(__APPLE__)
#include "Graphics/RHI/Platforms/Metal/MetalDevice.h"
#include "Graphics/Utilities/CommandGpuTiming.h"
#include "Graphics/RHI/Platforms/Metal/MetalTexture.h"
#endif
#endif
#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU
#include "Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#endif
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#endif

#include <zlib.h>

// Metal Headers for parsing and upload
#ifdef __APPLE__
#include <Metal/Metal.hpp>
#endif

namespace prism::graphics::rhi {
    extern RHIDeviceManager g_deviceManager;
}

namespace prism::content
{
	namespace
	{
		class geometry_hierarchy_stream
		{
		public:
			DISABLE_COPY_AND_MOVE(geometry_hierarchy_stream);
			explicit geometry_hierarchy_stream(u8 *const buffer, u32 lods = u32_invalid_id)
			{
				assert(buffer && lods);
				if (lods != u32_invalid_id)
				{
					*((u32*)buffer) = lods;
				}
				_lod_count = *((u32*)buffer);
				_thresholds = (f32*)(&buffer[sizeof(u32)]);
				_lod_offsets = (lod_offset*)(&_thresholds[_lod_count]);
				_gpu_ids = (id::id_type*)(&_lod_offsets[_lod_count]);
			}

			void gpu_ids(u32 lod, id::id_type*& ids, u32& id_count)
			{
				assert(lod < _lod_count);
				ids = &_gpu_ids[_lod_offsets[lod].offset];
				id_count = _lod_offsets[lod].count;
			}

			u32 lod_from_threshold(f32 threshold)
			{
				assert(threshold >= 0);
				if (_lod_count == 1) return 0;
				for (u32 i{ _lod_count - 1 }; i >= 0; --i)
				{
					if (_thresholds[i] <= threshold) return i;
				}
				return 0;
			}

			[[nodiscard]] constexpr u32 lod_count() const { return _lod_count; }
			[[nodiscard]] constexpr f32* thresholds() const { return _thresholds; }
			[[nodiscard]] constexpr lod_offset* lod_offsets() const { return _lod_offsets; }
			[[nodiscard]] constexpr id::id_type* gpu_ids() const { return _gpu_ids; }

		private:
			f32*										_thresholds;
			lod_offset*									_lod_offsets;
			id::id_type*								_gpu_ids;
			u32											_lod_count;
		};

		// NOTE: This is needed to maintain compatibility with STL vector
		struct noexcept_map
		{
			std::unordered_map<u32, std::unique_ptr<u8[]>>				map;
			noexcept_map() = default;
			noexcept_map(const noexcept_map&) = default;
			noexcept_map(noexcept_map&&) noexcept = default;
			noexcept_map& operator=(const noexcept_map&) = default;
			noexcept_map& operator=(noexcept_map&&) noexcept = default;
		};

		// This constant indicates that an element in geometry_hierarchy is not a pointer bu a gpu_id
		constexpr uintptr_t								single_mesh_marker{ (uintptr_t)0x01 };
		utl::free_list<u8*>								geometry_hierarchies;
		std::mutex										geometry_mutex;

		utl::free_list<noexcept_map>					shader_groups;
		utl::free_list<std::unique_ptr<u8[]>>			shaders;
		std::mutex										shader_mutex;
#if defined(__APPLE__)
		std::unordered_map<id::id_type, std::string>	shader_function_name;
#endif

		// RHI Texture Map
        std::mutex& rhi_texture_mutex() {
            static std::mutex m;
            return m;
        }

        struct rhi_texture_resource {
            graphics::rhi::ResourceHandle handle{graphics::rhi::handles::INVALID_RESOURCE};
            graphics::rhi::RHIDeviceBase* device{nullptr};
            u32 flags{};
            std::shared_ptr<const graphics::WorldSurfaceMaterial> cutout;
        };

        // TEXR and editor uploads share this header after decompression. Retain
        // mip zero only for explicitly clipped, tightly packed 2D RGBA8 images.
        std::shared_ptr<const graphics::WorldSurfaceMaterial> texture_cutout(const u8* raw)
        {
            if (!graphics::WorldTextureMasksEnabled()) return {};
            u32 header[6];
            std::memcpy(header, raw, sizeof(header));
            const auto [width, height, layers, flags, levels, format] = header;
            if (!(flags & texture_flags::alpha_clip) || (flags & texture_flags::inverse_emission_mask) ||
                layers != 1 || !levels || (format != 28 && format != 29 && format != 70)) return {};
            u32 pitch[2];
            std::memcpy(pitch, raw + sizeof(header), sizeof(pitch));
            if (u64(width) * 4 != pitch[0] || u64(pitch[0]) * height != pitch[1]) return {};
            auto material = std::make_shared<graphics::WorldSurfaceMaterial>();
            material->opacity.Set(raw + sizeof(header) + sizeof(pitch), width, height);
            if (material->opacity.rgba.empty()) return {};
            material->values.masked = true;
            return material;
        }

        std::unordered_map<id::id_type, rhi_texture_resource>& rhi_texture_map() {
            static std::unordered_map<id::id_type, rhi_texture_resource> m;
            return m;
        }

        std::atomic<u32>                                rhi_texture_id_counter{ 0x80000000 };

		// RHI Mesh Assets
		struct MeshEntry {
            std::shared_ptr<const graphics::rhi::RHIMeshAsset> asset;
            std::shared_ptr<const graphics::ray_geometry::MeshBLAS> blas;
            std::shared_ptr<const graphics::ray_geometry::MeshBLAS> render_blas{};
        };
        utl::free_list<MeshEntry> rhi_mesh_assets;

        // Called with rhi_mesh_mutex held. Removed entries are destroyed by
        // free_list::remove; its non-destructing vector preserves tombstones
        // when it grows.
        id::id_type add_mesh_asset(graphics::rhi::RHIMeshAsset&& asset) {
            auto blas = std::move(asset.triangle_blas);
            auto owner = std::make_shared<const graphics::rhi::RHIMeshAsset>(std::move(asset));
            return rhi_mesh_assets.add(MeshEntry{std::move(owner), std::move(blas)});
        }
		std::mutex                                      rhi_mesh_mutex;
        // Protected by geometry_mutex. Secondary views borrow the parent RHI assets.
        std::unordered_map<id::id_type, std::vector<MeshLevel>> mesh_part_views;
        std::unordered_map<id::id_type,MeshSurfaceBinding> mesh_surfaces;

        // RHI GPU Meshes (created on demand)
        std::unordered_map<id::id_type, std::unique_ptr<graphics::rhi::RHIGpuMesh>> rhi_gpu_meshes;
        std::mutex                                      rhi_gpu_mesh_mutex;

		// Wire layout of ContentTools' mesh::meshlet (ContentTools/Geometry.h) as
		// written by pack_mesh_data and SceneBlobWriter::Serialize. RHIMeshlet
		// carries a trailing padding field (64 bytes total, GPU alignment), so
		// meshlets must be converted field-wise — never memcpy'd between the two.
		struct meshlet_wire
		{
			u32										vertex_offset;
			u32										triangle_offset;
			u32										vertex_count;
			u32										triangle_count;
			f32										cone_apex[3];
			f32										cone_axis[3];
			f32										cone_cutoff;
			f32										center[3];
			f32										radius;
		};
		static_assert(sizeof(meshlet_wire) == 60, "must match ContentTools mesh::meshlet");

		// A9 Lightmap UV sidecar: mirrors ContentTools Geometry.h
		// elements_type::lightmap_uv_flag and the "UVLM" trailing section
		// (u32 magic | u32 uv_count | uv_count * f32 u,v). Presence is
		// flagged in the mesh header, so parsing is deterministic — old
		// blobs (flag clear) end at the SDF section and never reach here.
		constexpr u32 lightmap_uv_flag{ 0x10 };
		constexpr u32 lightmap_uv_magic{ 0x4D4C5655 };  // "UVLM"

		// T4.2 offline card bake: mirrors elements_type::card_bake_flag and
		// the trailing card-bake section. v1 layout: "CDBK" magic | u32
		// card_count | cards | u32 surfel_count | surfels. v2 (2026-09-19
		// SC 卡片 Lumen 对齐): "CDB2" magic | u32 version | 同 v1 其余字段。
		// 双 magic 都收，旧 blob 视作 v1。
		constexpr u32 card_bake_flag{ 0x20 };
		constexpr u32 card_bake_magic_v1{ 0x4B424443 };  // "CDBK"
		constexpr u32 card_bake_magic_v2{ 0x32424443 };  // "CDB2"

		// T4.3 per-mesh SDF signed encoding: metadata flag only — when set,
		// the SDF data array decodes as (unorm*2*max_dim - max_dim).
		constexpr u32 sdf_signed_flag{ 0x40 };

		// Offline ClusterGroup DAG + 4-way BVH trailing section ("CDAG" v1):
		//   u32 magic 0x47414443 | u32 version | u32 section_byte_size | payload
		// Runtime skips cleanly until GPU DAG traversal is wired (Phase 2).
		constexpr u32 cluster_dag_flag{ graphics::rhi::kClusterDagFlag };

		void skip_cluster_dag_section(utl::blob_stream_reader& blob)
		{
			blob.skip(2 * sizeof(u32));
			const u32 section_byte_size{ blob.read<u32>() };
			blob.skip(section_byte_size);
		}

		void skip_lightmap_uv_section(utl::blob_stream_reader& blob)
		{
			const u32 magic{ blob.read<u32>() };
			assert(magic == lightmap_uv_magic);
			const u32 uv_count{ blob.read<u32>() };
			blob.skip((size_t)uv_count * sizeof(f32) * 2);
		}

		void skip_card_bake_section(utl::blob_stream_reader& blob)
		{
			const u32 magic{ blob.read<u32>() };
			assert(magic == card_bake_magic_v1 || magic == card_bake_magic_v2);
			if (magic == card_bake_magic_v2) blob.skip(sizeof(u32));  // version
			const u32 card_count{ blob.read<u32>() };
			blob.skip((size_t)card_count * sizeof(graphics::rhi::RHICardBakeCard));
			const u32 surfel_count{ blob.read<u32>() };
			blob.skip((size_t)surfel_count * sizeof(graphics::rhi::RHICardBakeSurfel));
		}

		void skip_mesh_in_blob(utl::blob_stream_reader& blob)
		{
			// Name
			const u32 name_len{ blob.read<u32>() };
			blob.skip(name_len);

			// Read headers to calculate skip sizes
			blob.skip(sizeof(u32)); // lod_id
			blob.skip(sizeof(u32)); // material_idx
			const u32 elem_size{ blob.read<u32>() };
			const u32 elem_type{ blob.read<u32>() };
			const u32 num_vertices{ blob.read<u32>() };
			const u32 index_size{ blob.read<u32>() };
			const u32 num_indices{ blob.read<u32>() };
			blob.skip(sizeof(f32)); // threshold

			// Buffers
			blob.skip(12 * num_vertices); // position buffer
			blob.skip(elem_size * num_vertices); // element buffer
			blob.skip(index_size * num_indices); // index buffer

			// Meshlets
			const u32 magic_mshl{ blob.read<u32>() };
			assert(magic_mshl == 0x4C48534D); // "MSHL"
			const u32 meshlet_count{ blob.read<u32>() };
			blob.skip(meshlet_count * sizeof(meshlet_wire));
			const u32 meshlet_vert_count{ blob.read<u32>() };
			blob.skip(meshlet_vert_count * sizeof(u32));
			const u32 meshlet_tri_count{ blob.read<u32>() };
			blob.skip(meshlet_tri_count * sizeof(u8));

			// SDF
			constexpr u32 sdf_magic{ 0x20464453 };
			// Keep the cursor advance outside assert: DebugEditor/ReleaseEditor
			// define NDEBUG, so an assert expression must never perform parsing.
			// Losing this four-byte read misaligns every following count and makes
			// multi-submesh assets crash while sizing the second mesh.
			const u32 magic_sdf{ blob.read<u32>() };
			assert(magic_sdf == sdf_magic);
			(void)magic_sdf;
			blob.skip(sizeof(u32) * 3); // Res
			blob.skip(sizeof(f32) * 6); // Bounds
			const u32 sdf_data_size{ blob.read<u32>() };
			blob.skip(sdf_data_size * sizeof(u16));
			
			const u32 voxel_size{ blob.read<u32>() };
			blob.skip(voxel_size * sizeof(u8));
			
			const u32 vector_field_size{ blob.read<u32>() };
			blob.skip(vector_field_size * sizeof(u16));

			// A9: lightmap UV sidecar, only when flagged in the header.
			if (elem_type & lightmap_uv_flag)
			{
				skip_lightmap_uv_section(blob);
			}

			// T4.2: card bake section, only when flagged in the header.
			if (elem_type & card_bake_flag)
			{
				skip_card_bake_section(blob);
			}

			// Offline ClusterGroup DAG + 4-way BVH section, only when flagged.
			if (elem_type & cluster_dag_flag)
			{
				skip_cluster_dag_section(blob);
			}
		}

		void parse_mesh_to_asset(utl::blob_stream_reader& blob, graphics::rhi::RHIMeshAsset& asset,
                                 const std::shared_ptr<const graphics::rhi::DagPageFile>& file = {})
		{
			// Name (skip for now, RHIMeshAsset doesn't store name? Or maybe it should?)
			// RHIMeshAsset doesn't have name field in my definition.
			const u32 name_len{ blob.read<u32>() };
			blob.skip(name_len);

			asset.lod_id = blob.read<u32>();
			asset.material_idx = blob.read<u32>();
			const u32 elem_size{ blob.read<u32>() };
			const u32 raw_elem_type{ blob.read<u32>() };
			// A9: strip the lightmap sidecar flag — the in-memory asset
			// keeps the canonical elements_type. T4.2: card_bake_flag (0x20)
			// stripped the same way; the "CDBK" section is read below.
			// T4.3: sdf_signed_flag (0x40) recorded into the SDF data.
			asset.SetCookedElementsType(raw_elem_type);
			const bool has_lightmap_uvs{ (raw_elem_type & lightmap_uv_flag) != 0 };
			const bool has_card_bake{ (raw_elem_type & card_bake_flag) != 0 };
			const bool has_cluster_dag{ (raw_elem_type & cluster_dag_flag) != 0 };
			asset.sdf.signed_encoding = (raw_elem_type & sdf_signed_flag) ? u8(1) : u8(0);
			asset.num_vertices = blob.read<u32>();
			asset.index_size = blob.read<u32>();
			asset.num_indices = blob.read<u32>();
			asset.lod_threshold = blob.read<f32>();

			// Defer the copy decision until the trailing CDAG has been validated.
			const auto* positions = blob.position();
			const size_t positionBytes = size_t(12) * asset.num_vertices;
			blob.skip(positionBytes);
			const auto* elements = blob.position();
			const size_t elementBytes = size_t(elem_size) * asset.num_vertices;
			blob.skip(elementBytes);
			const auto* indices = blob.position();
			const size_t indexBytes = size_t(asset.index_size) * asset.num_indices;
			blob.skip(indexBytes);

			// Meshlets
			const u32 magic_mshl{ blob.read<u32>() };
			assert(magic_mshl == 0x4C48534D); // "MSHL"
			const u32 meshlet_count{ blob.read<u32>() };
			
#ifdef _DEBUG
			if (meshlet_count > 0) {
				// Verify consistency: index count should be multiple of 3
				// Note: We don't have the exact index count per meshlet here easily without iterating, 
				// but we can check the total triangle count from the next field if we read it.
				// Let's peek ahead or verify after reading.
			}
#endif

			asset.meshlets.resize(meshlet_count);
			// 注意：此处必须是单层循环 + 一次整体 skip。合并拼接曾把 skip 嵌进
			// 外层循环（总位移 meshlet_count² × 60 字节），光标冲出 blob 后
			// 读到垃圾尺寸触发 SIGBUS——真实资产 meshlet_count>0 必现，
			// 合成单测（count=0）无法暴露。
			const meshlet_wire* const wire{ (const meshlet_wire*)blob.position() };
			for (u32 i{ 0 }; i < meshlet_count; ++i)
			{
				graphics::rhi::RHIMeshlet& ml{ asset.meshlets[i] };
				ml.vertex_offset = wire[i].vertex_offset;
				ml.triangle_offset = wire[i].triangle_offset;
				ml.vertex_count = wire[i].vertex_count;
				ml.triangle_count = wire[i].triangle_count;
				memcpy(ml.cone_apex, wire[i].cone_apex, sizeof(f32) * 3);
				memcpy(ml.cone_axis, wire[i].cone_axis, sizeof(f32) * 3);
				ml.cone_cutoff = wire[i].cone_cutoff;
				memcpy(ml.center, wire[i].center, sizeof(f32) * 3);
				ml.radius = wire[i].radius;
				ml.padding = 0;
			}
			blob.skip(meshlet_count * sizeof(meshlet_wire));

			const u32 meshlet_vert_count{ blob.read<u32>() };
			asset.meshlet_vertices.resize(meshlet_vert_count);
			if (meshlet_vert_count > 0)
			{
				memcpy(asset.meshlet_vertices.data(), blob.position(), meshlet_vert_count * sizeof(u32));
				blob.skip(meshlet_vert_count * sizeof(u32));
			}

			const u32 meshlet_tri_count{ blob.read<u32>() };
			asset.meshlet_triangles.resize(meshlet_tri_count);
			if (meshlet_tri_count > 0)
			{
				memcpy(asset.meshlet_triangles.data(), blob.position(), meshlet_tri_count * sizeof(u8));
				blob.skip(meshlet_tri_count * sizeof(u8));
			}

			// meshoptimizer may align the final triangle byte range to four
			// bytes. The per-meshlet triangle_count fields, not divisibility of
			// the aggregate byte array, are the validity authority.

			// SDF
			const u32 magic_sdf{ blob.read<u32>() };
			assert(magic_sdf == 0x20464453); // "SDF "
			memcpy(asset.sdf.resolution, blob.position(), sizeof(u32) * 3);
			blob.skip(sizeof(u32) * 3);
			memcpy(asset.sdf.bounds_min, blob.position(), sizeof(f32) * 3);
			blob.skip(sizeof(f32) * 3);
			memcpy(asset.sdf.bounds_max, blob.position(), sizeof(f32) * 3);
			blob.skip(sizeof(f32) * 3);

			const u32 sdf_data_size{ blob.read<u32>() };
#ifdef _DEBUG
            // Validate SDF Size
            u32 expected_size = asset.sdf.resolution[0] * asset.sdf.resolution[1] * asset.sdf.resolution[2];
            // sdf_data_size is number of u16 elements
            if (sdf_data_size > 0) {
                assert(sdf_data_size == expected_size && "SDF data size mismatch");
            }
#endif
			asset.sdf.data.resize(sdf_data_size);
			if (sdf_data_size > 0)
			{
				memcpy(asset.sdf.data.data(), blob.position(), sdf_data_size * sizeof(u16));
				blob.skip(sdf_data_size * sizeof(u16));
			}

			const u32 voxel_size{ blob.read<u32>() };
#ifdef _DEBUG
            // Validate Voxel Size
            if (voxel_size > 0) {
                assert(voxel_size == expected_size && "Voxel data size mismatch");
            }
#endif
			asset.sdf.voxels.resize(voxel_size);
			if (voxel_size > 0)
			{
				memcpy(asset.sdf.voxels.data(), blob.position(), voxel_size * sizeof(u8));
				blob.skip(voxel_size * sizeof(u8));
			}

			const u32 vector_field_size{ blob.read<u32>() };
#ifdef _DEBUG
            // Validate Vector Field Size
            if (vector_field_size > 0) {
                // Vector field is 4 * u16 per voxel? 
                // ContentTools wrote: sizeof(u16) * m.sdf.vector_field.size()
                // And vector_field in RHIMeshAsset is vector<u16>.
                // So size should be resolution.x * y * z * 4
                assert(vector_field_size == expected_size * 4 && "Vector field size mismatch");
            }
#endif
			asset.sdf.vector_field.resize(vector_field_size);
			if (vector_field_size > 0)
			{
				memcpy(asset.sdf.vector_field.data(), blob.position(), vector_field_size * sizeof(u16));
				blob.skip(vector_field_size * sizeof(u16));
			}

			// A9: Lightmap UV sidecar section — read into the asset's
			// sidecar buffer (f32 u,v pairs; no GPU consumer yet).
			if (has_lightmap_uvs)
			{
				const u32 magic{ blob.read<u32>() };
				assert(magic == lightmap_uv_magic);
				const u32 uv_count{ blob.read<u32>() };
				asset.lightmap_uv_buffer.resize((size_t)uv_count * sizeof(f32) * 2);
				if (!asset.lightmap_uv_buffer.empty())
				{
					memcpy(asset.lightmap_uv_buffer.data(), blob.position(), asset.lightmap_uv_buffer.size());
					blob.skip(asset.lightmap_uv_buffer.size());
				}
			}

			// T4.2: card bake section — cards + surfels straight into the
			// asset (32 B wire records, memcpy is layout-stable via
			// static_assert on both sides). v2 ("CDB2") prepends a version
			// u32; legacy "CDBK" sections have no version field.
			if (has_card_bake)
			{
				const u32 magic{ blob.read<u32>() };
				assert(magic == card_bake_magic_v1 || magic == card_bake_magic_v2);
				if (magic == card_bake_magic_v2) blob.skip(sizeof(u32));  // version
				const u32 card_count{ blob.read<u32>() };
				asset.card_bake.cards.resize(card_count);
				if (card_count > 0)
				{
					memcpy(asset.card_bake.cards.data(), blob.position(),
					       (size_t)card_count * sizeof(graphics::rhi::RHICardBakeCard));
					blob.skip((size_t)card_count * sizeof(graphics::rhi::RHICardBakeCard));
				}
				const u32 surfel_count{ blob.read<u32>() };
				asset.card_bake.surfels.resize(surfel_count);
				if (surfel_count > 0)
				{
					memcpy(asset.card_bake.surfels.data(), blob.position(),
					       (size_t)surfel_count * sizeof(graphics::rhi::RHICardBakeSurfel));
					blob.skip((size_t)surfel_count * sizeof(graphics::rhi::RHICardBakeSurfel));
				}


			}

			if (has_cluster_dag)
			{
				const u8* cursor = blob.position();
				skip_cluster_dag_section(blob);
				if (!graphics::rhi::ParseClusterDagSection(cursor, blob.position(), &asset.cluster_dag,
					file, cursor - blob.buffer_start(), asset.num_vertices)) {
					asset.cluster_dag = {};
					PRIMAL_LOG_STREAM(Warn, "Content") << "Invalid CDAG, using meshlets";
				}
			}
			graphics::rhi::SetGeometrySource(asset, file, blob.buffer_start(), positions, positionBytes,
				elements, elementBytes, elem_size, indices, indexBytes);
			if (has_card_bake) graphics::rhi::ComputeCardBakeDigests(asset);
		}

		// NOTE: Expects the same data as create_geometry_resource()
		u32 get_geometry_hierarchy_buffer_size(const void *const data)
		{
			assert(data);
			utl::blob_stream_reader blob{ (const u8*)data };
			const u32 lod_count{ blob.read<u32>() };
			assert(lod_count);
			// add size or lod_count, thresholds and lod offsets to the size of hierarchy.
			u32 size{ static_cast<u32>(sizeof(u32) + (sizeof(f32) + sizeof(lod_offset)) * lod_count) };

			for (u32 lod_idx{ 0 }; lod_idx < lod_count; ++lod_idx)
			{
				// skip threshold
				blob.skip(sizeof(f32));
				// add size of gpu_ids (sizeof(id::id_type) * submesh_count))
				const u32 id_count{ blob.read<u32>() };
				size += sizeof(id::id_type) * id_count;
				// skip submesh data and go to the next LOD
				blob.skip(sizeof(u32)); // skip size_of_submeshes

				for (u32 i{ 0 }; i < id_count; ++i)
				{
					skip_mesh_in_blob(blob);
				}
			}

			return size;
		}

		// Creates a hierarchy stream for a geometry that has multiple LODs and/or multiple submeshes.
		// NOTE: Expects the same data as create_geometry_resource()
		id::id_type create_mesh_hierarchy(const void *const data)
		{
			assert(data);
			// std::cout << "create_mesh_hierarchy called." << std::endl;
			const u32 size{ get_geometry_hierarchy_buffer_size(data) };
			u8 *const hierarchy_buffer{ (u8 *const)malloc(size) };

			utl::blob_stream_reader blob{ (const u8*)data };
			const u32 lod_count{ blob.read<u32>() };
			assert(lod_count);
			geometry_hierarchy_stream stream{ hierarchy_buffer, lod_count };
			u32 submesh_index{ 0 };
			id::id_type *const gpu_ids{ stream.gpu_ids() };

			for (u32 lod_idx{ 0 }; lod_idx < lod_count; ++lod_idx)
			{
				stream.thresholds()[lod_idx] = blob.read<f32>();
				const u32 id_count{ blob.read<u32>() };
				assert(id_count < (1 << 16));
				stream.lod_offsets()[lod_idx] = { (u16)submesh_index, (u16)id_count };
				blob.skip(sizeof(u32)); // skip over size_of_submeshes
				for (u32 id_idx{ 0 }; id_idx < id_count; ++id_idx)
				{
					const u8* at{ blob.position() };
					// std::cout << "create_mesh_hierarchy: calling graphics::add_submesh for LOD " << lod_idx << ", id " << id_idx << std::endl;
					gpu_ids[submesh_index++] = graphics::add_submesh(at);
					skip_mesh_in_blob(blob);
					assert(submesh_index < (1 << 16));
				}
			}

			assert([&]() 
			{
				f32 previous_threshold{ stream.thresholds()[0] };
				for (u32 i{ 1 }; i < lod_count; ++i)
				{
					if (stream.thresholds()[i] <= previous_threshold) return false;
					previous_threshold = stream.thresholds()[i];
				}
				return true;
			}());

			static_assert(alignof(void*) > 2, "We need the least significant bit for the single mesh marker.");
			std::lock_guard lock{ geometry_mutex };
			return geometry_hierarchies.add(hierarchy_buffer);
		}

		// Create a single submesh gpu_id
		// NOTE: Expects the same data as create_geometry_resource()
		id::id_type create_single_submesh(const void *const data)
		{
			assert(data);
			// std::cout << "create_single_submesh called." << std::endl;
			utl::blob_stream_reader blob{ (const u8*)data };
			// skip lod_count, lod_threshold, submesh_count and size_of_submeshes
			blob.skip(sizeof(u32) + sizeof(f32) + sizeof(u32) + sizeof(u32));
			const u8* at{ blob.position() };
			// std::cout << "create_single_submesh: calling graphics::add_submesh..." << std::endl;
			const id::id_type gpu_id{ graphics::add_submesh(at) };
			// std::cout << "create_single_submesh: graphics::add_submesh returned " << gpu_id << std::endl;

			// create a fake pointer and put it in the geometry hierarchies
			static_assert(sizeof(uintptr_t) > sizeof(id::id_type));
			constexpr u8 shift_bits{ (sizeof(uintptr_t) - sizeof(id::id_type)) << 3 };
			u8 *const fake_pointer{ (u8 *const)((((uintptr_t)gpu_id) << shift_bits) | single_mesh_marker) };
			std::lock_guard lock{ geometry_mutex };
			return geometry_hierarchies.add(fake_pointer);
		}

        id::id_type register_single_mesh(graphics::rhi::RHIMeshAsset&& asset)
        {
            id::id_type rhi_id;
            {
                std::lock_guard lock{ rhi_mesh_mutex };
                rhi_id = add_mesh_asset(std::move(asset));
            }

			// create a fake pointer and put it in the geometry hierarchies
			static_assert(sizeof(uintptr_t) > sizeof(id::id_type));
			constexpr u8 shift_bits{ (sizeof(uintptr_t) - sizeof(id::id_type)) << 3 };
			u8 *const fake_pointer{ (u8 *const)((((uintptr_t)rhi_id) << shift_bits) | single_mesh_marker) };
			std::lock_guard geometry_lock{ geometry_mutex };
			return geometry_hierarchies.add(fake_pointer);
		}

		id::id_type create_rhi_single_submesh(const void *const data)
		{
			assert(data);
			utl::blob_stream_reader blob{ (const u8*)data };
			// skip lod_count, lod_threshold, submesh_count and size_of_submeshes
			blob.skip(sizeof(u32) + sizeof(f32) + sizeof(u32) + sizeof(u32));

			graphics::rhi::RHIMeshAsset asset;
			parse_mesh_to_asset(blob, asset);

            return register_single_mesh(std::move(asset));
        }

		id::id_type create_rhi_mesh_hierarchy(const void *const data)
		{
			assert(data);
			const u32 size{ get_geometry_hierarchy_buffer_size(data) };
			u8 *const hierarchy_buffer{ (u8 *const)malloc(size) };

			utl::blob_stream_reader blob{ (const u8*)data };
			const u32 lod_count{ blob.read<u32>() };
			assert(lod_count);
			geometry_hierarchy_stream stream{ hierarchy_buffer, lod_count };
			u32 submesh_index{ 0 };
			id::id_type *const rhi_ids{ stream.gpu_ids() }; // Reuse gpu_ids pointer for rhi_ids

			for (u32 lod_idx{ 0 }; lod_idx < lod_count; ++lod_idx)
			{
				stream.thresholds()[lod_idx] = blob.read<f32>();
				const u32 id_count{ blob.read<u32>() };
				assert(id_count < (1 << 16));
				stream.lod_offsets()[lod_idx] = { (u16)submesh_index, (u16)id_count };
				blob.skip(sizeof(u32)); // skip over size_of_submeshes
				for (u32 id_idx{ 0 }; id_idx < id_count; ++id_idx)
				{
					graphics::rhi::RHIMeshAsset asset;
					parse_mesh_to_asset(blob, asset);
					
					std::lock_guard lock{ rhi_mesh_mutex };
					rhi_ids[submesh_index++] = add_mesh_asset(std::move(asset));
					
					assert(submesh_index < (1 << 16));
				}
			}

			// Validate thresholds (same as legacy)
			assert([&]() 
			{
				f32 previous_threshold{ stream.thresholds()[0] };
				for (u32 i{ 1 }; i < lod_count; ++i)
				{
					if (stream.thresholds()[i] <= previous_threshold) return false;
					previous_threshold = stream.thresholds()[i];
				}
				return true;
			}());

			static_assert(alignof(void*) > 2, "We need the least significant bit for the single mesh marker.");
			std::lock_guard lock{ geometry_mutex };
			return geometry_hierarchies.add(hierarchy_buffer);
		}

		// Determine if this geometry has a single lod with a single submesh.
		// NOTE: Expects the same data as create_geometry_resource()
		bool is_single_mesh(const void *const data)
		{
			assert(data);
			utl::blob_stream_reader blob{ (const u8*)data };
			const u32 lod_count{ blob.read<u32>() };
			assert(lod_count);
			if (lod_count > 1) return false;

			// skip over threshold
			blob.skip(sizeof(f32));
			const u32 submesh_count{ blob.read<u32>() };
			assert(submesh_count);
			return submesh_count == 1;
		}

		// 原 #if _WIN32 / #elif __APPLE__ 双分支实现完全相同但漏了 Linux，
		// 导致 gcc/clang 报 undeclared identifier——合并为无条件版本
		id::id_type gpu_id_from_fake_pointer(u8 *const pointer)
		{
			assert((uintptr_t)pointer & single_mesh_marker);
			static_assert(sizeof(uintptr_t) > sizeof(id::id_type));
			constexpr u8 shift_bits{ (sizeof(uintptr_t) - sizeof(id::id_type)) << 3 };
			return (((uintptr_t)pointer) >> shift_bits) & (uintptr_t)id::invalid_id;
		}

		// NOTE: Expects 'data' to contain:
		// struct
		// {
		//		u32 lod_count,
		//		struct
		//		{
		//			f32 lod_threshold,
		//			u32 submesh_count,
		//			u32	size_of_submeshes,
		//			struct
		//			{
		//				u32 element_size, u32 vertex_count,
		//				u32 index_count, u32 elements_type, u32 primitive_topology
		//				u8 positions[sizeof(f32) * 3 * vertex_count], // sizeof(positions) must be a multiple of 16 bytes. Pad if needed.
		//				u8 elements[sizeof(element_size) * vertex_count], // sizeof(elements) must be a multiple of 16 bytes. Pad if needed.
		//				u8 indices[index_size * index_count],
		//			} submeshes[index_size * index_count]
		//		} mesh_lods[mod_count]
		//	} geometry;
		//
		// Output format
		// 
		// If geometry has more than one LOD oir submesh
		// struct
		// {
		//		u32 lod_count,
		//		f32 thresholds[lod_count]
		//		struct
		//		{
		//			u16 offset,
		//			u16 count
		//		} lod_offsets[lod_count],
		//		id::id_type gpu_ids[total_number_of_submeshes]
		//	} geometry_hierarchy
		// 
		// If geometry has a single LOD and submesh
		// 
		// (gpu_id << 32) | 0x01
		//

		[[nodiscard]] id::id_type create_geometry_resource(const void *const data)
		{
			assert(data);
			// std::cout << "create_geometry_resource: Checking is_single_mesh..." << std::endl;
			bool single = is_single_mesh(data);
			// std::cout << "create_geometry_resource: is_single_mesh = " << single << std::endl;
			return single ? create_single_submesh(data) : create_mesh_hierarchy(data);
		}

		[[nodiscard]] id::id_type create_rhi_geometry_resource(const void* const data)
		{
			return is_single_mesh(data) ? create_rhi_single_submesh(data) : create_rhi_mesh_hierarchy(data);
		}

		void destory_geometry_resource(id::id_type id)
		{
			std::lock_guard lock{ geometry_mutex };
			u8 *const pointer{ geometry_hierarchies[id] };

			if ((uintptr_t)pointer & single_mesh_marker)
			{
				graphics::remove_submesh(gpu_id_from_fake_pointer(pointer));
			}
			else
			{
				geometry_hierarchy_stream stream{ pointer };
				const u32 lod_count{ stream.lod_count() };
				u32 id_index{ 0 };
				for (u32 lod{ 0 }; lod < lod_count; ++lod)
				{
					for (u32 i{ 0 }; i < stream.lod_offsets()[lod].count; ++i)
					{
						graphics::remove_submesh(stream.gpu_ids()[id_index++]);
					}
				}
				free(pointer);
			}


			geometry_hierarchies.remove(id);
		}

		void destroy_rhi_geometry_resource(id::id_type id, graphics::rhi::RHIDeviceBase* idle_owner = nullptr)
		{
			std::lock_guard lock{ geometry_mutex };
			// Editor teardown may converge here after an entity/resource was
			// already unregistered. Never index an empty or freed free-list slot.
			if (!geometry_hierarchies.is_valid(id)) return;
            if (const auto parts = mesh_part_views.find(id); parts != mesh_part_views.end()) {
                for (const auto& level : parts->second)
                    for (auto view : level.parts)
                        if (view != id) geometry_hierarchies.remove(view);
                mesh_part_views.erase(parts);
            }
			u8* const pointer{ geometry_hierarchies[id] };
            const auto release_part = [idle_owner](id::id_type rhi_id) {
                {
                    std::lock_guard rhi_lock{rhi_mesh_mutex};
                    mesh_surfaces.erase(rhi_id);
                    rhi_mesh_assets.remove(rhi_id);
                }
                std::lock_guard gpu_lock{rhi_gpu_mesh_mutex};
                const auto it = rhi_gpu_meshes.find(rhi_id);
                if (it == rhi_gpu_meshes.end()) return;
                if (idle_owner) it->second->ReleaseAfterIdle(*idle_owner);
                rhi_gpu_meshes.erase(it);
            };
            if ((uintptr_t)pointer & single_mesh_marker)
            {
                static_assert(sizeof(uintptr_t) > sizeof(id::id_type));
                constexpr u8 shift_bits{ (sizeof(uintptr_t) - sizeof(id::id_type)) << 3 };
                release_part(static_cast<id::id_type>((uintptr_t)pointer >> shift_bits));
            }
            else
            {
                geometry_hierarchy_stream stream{pointer};
                u32 id_index = 0;
                for (u32 lod = 0; lod < stream.lod_count(); ++lod)
                    for (u32 i = 0; i < stream.lod_offsets()[lod].count; ++i)
                        release_part(stream.gpu_ids()[id_index++]);
                free(pointer);
            }
			geometry_hierarchies.remove(id);
		}

		// NOTE: expects data to contain
		// struct{
		//	material_type::type type;
		//	u32					texture_count;
		//  id::id_type			shader_ids[shader_type::count];
		//  id::id_type*		texture_ids;
		//	} material_init_info;
		[[nodiscard]] id::id_type create_material_resource(const void *const data)
		{
			assert(data);
			return graphics::add_material(*(const graphics::material_init_info *const)data);
		}

		void destory_material_resource(id::id_type id)
		{
			graphics::remove_material(id);
		}

		// NOTE: expects data to contain
		// struct {
		//         u32 width, height, array_size(or depth), flags, mip_levels, format,
		//         struct{
		//             u32 row_pitch, slice_pitch,
		//             u8 image[mip_level][slice_pitch * mip_per_depth],
		//         } images[]
		// } texture
		[[nodiscard]] id::id_type create_texture_resource(
			const void *const data, graphics::rhi::RHIDeviceBase* preferred_device)
		{
			assert(data);

			// Detect TEXR format (import_texture.py) and convert to raw format
			const u8* raw_ptr = static_cast<const u8*>(data);
			utl::vector<u8> converted_buffer;

			if (raw_ptr[0] == 'T' && raw_ptr[1] == 'E' && raw_ptr[2] == 'X' && raw_ptr[3] == 'R') {
				utl::blob_stream_reader hdr(raw_ptr);
				hdr.skip(4);
				hdr.skip(4);
				u32 srcLen = hdr.read<u32>(); hdr.skip(srcLen);
				hdr.skip(4);
				hdr.skip(4);
				hdr.skip(4);
				hdr.skip(4);
				hdr.skip(4);
				hdr.skip(4);
				hdr.skip(4);

				u32 tex_width = hdr.read<u32>();
				u32 tex_height = hdr.read<u32>();
				u32 tex_array = hdr.read<u32>();
				u32 tex_flags = hdr.read<u32>();
				u32 tex_mips = hdr.read<u32>();
				u32 tex_format = hdr.read<u32>();

				u32 compLen = hdr.read<u32>();
				const u8* compData = hdr.position();

				// Calculate expected decompressed size from texture dimensions
				uLongf decSize = 0;
				for (u32 j = 0; j < tex_mips; ++j) {
					u32 mw = std::max(1u, tex_width >> j);
					u32 mh = std::max(1u, tex_height >> j);
					decSize += 16 + (mw * mh * 4);
				}
				decSize *= tex_array;
				decSize = std::max<uLongf>(decSize, static_cast<uLongf>(compLen) * 4u + 1024u);

				utl::vector<u8> decBuf(decSize);
				int zret = uncompress(decBuf.data(), &decSize, compData, compLen);
				while (zret == Z_BUF_ERROR && decSize <= (256u << 20)) {
					decSize *= 4u;
					decBuf.resize(decSize);
					zret = uncompress(decBuf.data(), &decSize, compData, compLen);
				}
				if (zret != Z_OK) {
					PRIMAL_LOG_STREAM(Error, "Asset") << "TEXR: zlib decompress failed (" << zret
					          << ") compLen=" << compLen << " decSize=" << decSize << std::endl;
					return id::invalid_id;
				}
				decBuf.resize(decSize);

				utl::blob_stream_reader slices(decBuf.data());
				u32 rawSize = 6 * 4;
				for (u32 i = 0; i < tex_array; ++i) {
					for (u32 j = 0; j < tex_mips; ++j) {
						slices.skip(8);
						u32 rp = slices.read<u32>();
						u32 sp = slices.read<u32>();
						rawSize += 4 + 4 + sp;
						slices.skip(sp);
					}
				}

				converted_buffer.resize(rawSize);
				u8* dst = converted_buffer.data();
				memcpy(dst, &tex_width, 4); dst += 4;
				memcpy(dst, &tex_height, 4); dst += 4;
				memcpy(dst, &tex_array, 4); dst += 4;
				memcpy(dst, &tex_flags, 4); dst += 4;
				memcpy(dst, &tex_mips, 4); dst += 4;
				memcpy(dst, &tex_format, 4); dst += 4;

				utl::blob_stream_reader slices2(decBuf.data());
				for (u32 i = 0; i < tex_array; ++i) {
					for (u32 j = 0; j < tex_mips; ++j) {
						slices2.skip(8);
						u32 rp = slices2.read<u32>();
						u32 sp = slices2.read<u32>();
						const u8* px = slices2.position();
						memcpy(dst, &rp, 4); dst += 4;
						memcpy(dst, &sp, 4); dst += 4;
						memcpy(dst, px, sp); dst += sp;
						slices2.skip(sp);
					}
				}
				raw_ptr = converted_buffer.data();
			}

			// Try RHI first
			if (preferred_device || graphics::rhi::g_deviceManager.GetDeviceCount() > 0) {
				auto cutout = texture_cutout(raw_ptr);
				auto* device = preferred_device
					? preferred_device
					: graphics::rhi::g_deviceManager.GetActiveDevice();
				if (device && device->GetDesc().platform == graphics::rhi::RHIPlatform::Metal) {
#ifdef __APPLE__
					utl::blob_stream_reader blob(raw_ptr);					const u32 width{ blob.read<u32>() };
					const u32 height{ blob.read<u32>() };
					const u32 array_size{ blob.read<u32>() };
					const u32 flags{ blob.read<u32>() };
					const u32 mip_levels{ blob.read<u32>() };
					const u32 format_u32{ blob.read<u32>() };

					graphics::rhi::TextureDesc desc{};
					desc.size = { width, height, 1 }; // Assuming 2D
					desc.arraySize = array_size;
					desc.mipLevels = mip_levels;
					desc.type = (array_size > 1) ? graphics::rhi::TextureType::Texture2DArray : graphics::rhi::TextureType::Texture2D;
					// Map format from DXGI (TextureImporter) to RHI DataFormat
			// DXGI_FORMAT_R8G8B8A8_UNORM = 28
			// DXGI_FORMAT_R8G8B8A8_UNORM_SRGB = 29
			// DXGI_FORMAT_BC1_UNORM = 71
			// DXGI_FORMAT_BC1_UNORM_SRGB = 72
			// DXGI_FORMAT_BC7_UNORM = 98
			// DXGI_FORMAT_BC7_UNORM_SRGB = 99
			if (format_u32 == 28) desc.format = graphics::rhi::DataFormat::RGBA8_UNorm;
			else if (format_u32 == 29) desc.format = graphics::rhi::DataFormat::RGBA8_sRGB;
			else if (format_u32 == 71) desc.format = graphics::rhi::DataFormat::BC1_UNorm;
			else if (format_u32 == 72) desc.format = graphics::rhi::DataFormat::BC1_sRGB;
			else if (format_u32 == 98) desc.format = graphics::rhi::DataFormat::BC7_UNorm;
			else if (format_u32 == 99) desc.format = graphics::rhi::DataFormat::BC7_sRGB;
			else if (format_u32 == 186) desc.format = graphics::rhi::DataFormat::ASTC_4x4_sRGB;
			else if (format_u32 == 190) desc.format = graphics::rhi::DataFormat::ASTC_6x6_sRGB;
			else if (format_u32 == 194) desc.format = graphics::rhi::DataFormat::ASTC_8x8_sRGB;
			else if (format_u32 == 204) desc.format = graphics::rhi::DataFormat::ASTC_4x4_UNorm;
			else if (format_u32 == 208) desc.format = graphics::rhi::DataFormat::ASTC_6x6_UNorm;
			else if (format_u32 == 212) desc.format = graphics::rhi::DataFormat::ASTC_8x8_UNorm;
			else desc.format = graphics::rhi::DataFormat::RGBA8_UNorm; // Fallback
					
					desc.usage = graphics::rhi::TextureUsage::ShaderResource | graphics::rhi::TextureUsage::CopyDest | graphics::rhi::TextureUsage::CopySource;

					auto handle = device->CreateTexture(desc);
					if (handle == graphics::rhi::handles::INVALID_RESOURCE) {
                        PRIMAL_LOG_STREAM(Error, "Asset") << "Failed to create RHI texture." << std::endl;
						return id::invalid_id;
					}

					auto* metalDevice = static_cast<graphics::rhi::MetalDevice*>(device);
					auto* texture = metalDevice->GetTexture(handle);
					if (texture) {
						auto* mtlTexture = texture->GetNativeTexture();
                        if (!mtlTexture) {
                            PRIMAL_LOG_STREAM(Error, "Asset") << "Failed to get native Metal texture." << std::endl;
                        } else {
                            // std::cout << "Got native Metal texture: " << mtlTexture << std::endl;
                        }
						
						for (u32 i{ 0 }; i < array_size; ++i)
						{
							for (u32 j{ 0 }; j < mip_levels; ++j)
							{
								const u32 row_pitch{ blob.read<u32>() };
								const u32 slice_pitch{ blob.read<u32>() };
								
								// Check bounds
								u32 mipWidth = std::max(1u, width >> j);
								u32 mipHeight = std::max(1u, height >> j);

                                // std::cout << "Writing Mip " << j << " Slice " << i << " Size " << mipWidth << "x" << mipHeight << " Pitch " << row_pitch << " SlicePitch " << slice_pitch << std::endl;

                                if (mtlTexture) {
                                     NS::UInteger bytesPerImage = (array_size > 1) ? slice_pitch : 0;
                                     
                                     MTL::StorageMode mode = mtlTexture->storageMode();

                                     if (mode == MTL::StorageModePrivate) {
                                          // std::cout << "Texture is Private. Using Staging Buffer." << std::endl;
                                          // For Private textures, we must use a Staging Buffer and BlitEncoder
                                          auto* device = metalDevice->GetNativeDevice();
                                          if (!device) PRIMAL_LOG_STREAM(Error, "Asset") << "Native Device is NULL!" << std::endl;
                                          
                                          MTL::Buffer* stagingBuffer = device->newBuffer(slice_pitch, MTL::ResourceStorageModeShared);
                                          if (stagingBuffer) {
                                              // std::cout << "Staging Buffer Created: " << stagingBuffer << std::endl;
                                              // std::cout << "Copying to staging buffer..." << std::endl;
                                              memcpy(stagingBuffer->contents(), blob.position(), slice_pitch);
                                              
                                              auto* queue = metalDevice->GetTransferQueue();
                                              if (!queue) PRIMAL_LOG_STREAM(Error, "Asset") << "Transfer Queue is NULL!" << std::endl;
                                              
                                              auto* cmdBuffer = queue->commandBuffer();
                                              if (!cmdBuffer) PRIMAL_LOG_STREAM(Error, "Asset") << "Command Buffer creation failed!" << std::endl;
                                              
                                              auto* blitEncoder = cmdBuffer->blitCommandEncoder();
                                              if (!blitEncoder) PRIMAL_LOG_STREAM(Error, "Asset") << "Blit Encoder creation failed!" << std::endl;
                                              
                                              // std::cout << "Encoding Blit..." << std::endl;
                                              blitEncoder->copyFromBuffer(
                                                  stagingBuffer,
                                                  0,
                                                  row_pitch,
                                                  bytesPerImage,
                                                  MTL::Size::Make(mipWidth, mipHeight, 1),
                                                  mtlTexture,
                                                  i, // slice
                                                  j, // level,
                                                  MTL::Origin::Make(0, 0, 0)
                                              );
                                              
                                              blitEncoder->endEncoding();
                                              graphics::CommandGpuTiming::NextMetalTicket();
                                              cmdBuffer->commit();
                                              // std::cout << "Waiting for completion..." << std::endl;
                                              cmdBuffer->waitUntilCompleted();
                                              // std::cout << "Upload Completed." << std::endl;
                                              
                                              stagingBuffer->release();
                                          } else {
                                              PRIMAL_LOG_STREAM(Error, "Asset") << "Failed to create staging buffer for texture upload." << std::endl;
                                          }
                                      } else {
                                         // For Managed/Shared textures, we can use replaceRegion
    								     mtlTexture->replaceRegion(MTL::Region(0, 0, 0, mipWidth, mipHeight, 1), j, i, blob.position(), row_pitch, bytesPerImage);
                                     }
                                }
								
								blob.skip(slice_pitch);
							}
						}
					}
					
					id::id_type new_id = rhi_texture_id_counter++;
                    {
                        std::lock_guard lock(rhi_texture_mutex());
                        rhi_texture_map()[new_id] = {handle, device, flags, std::move(cutout)};
                    }
                    return new_id;
#endif
				}
				else if (device && device->GetDesc().platform == graphics::rhi::RHIPlatform::Dawn) {
#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU
					utl::blob_stream_reader blob((const u8*)data);
					const u32 width{ blob.read<u32>() };
					const u32 height{ blob.read<u32>() };
					const u32 array_size{ blob.read<u32>() };
					[[maybe_unused]] const u32 flags{ blob.read<u32>() };
					const u32 mip_levels{ blob.read<u32>() };
					const u32 format_u32{ blob.read<u32>() };

					PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/Dawn] create_texture_resource w=" << width << " h=" << height
					          << " arr=" << array_size << " mips=" << mip_levels
					          << " fmt_u32=" << format_u32 << std::endl;

					graphics::rhi::TextureDesc desc{};
					desc.size = { width, height, 1 };
					desc.arraySize = array_size;
					desc.mipLevels = mip_levels;
					desc.type = (array_size > 1) ? graphics::rhi::TextureType::Texture2DArray : graphics::rhi::TextureType::Texture2D;

					if (format_u32 == 28) desc.format = graphics::rhi::DataFormat::RGBA8_UNorm;
					else if (format_u32 == 29) desc.format = graphics::rhi::DataFormat::RGBA8_sRGB;
					else if (format_u32 == 71) desc.format = graphics::rhi::DataFormat::BC1_UNorm;
					else if (format_u32 == 72) desc.format = graphics::rhi::DataFormat::BC1_sRGB;
					else if (format_u32 == 98) desc.format = graphics::rhi::DataFormat::BC7_UNorm;
					else if (format_u32 == 99) desc.format = graphics::rhi::DataFormat::BC7_sRGB;
					else desc.format = graphics::rhi::DataFormat::RGBA8_UNorm;

					desc.usage = graphics::rhi::TextureUsage::ShaderResource | graphics::rhi::TextureUsage::CopyDest | graphics::rhi::TextureUsage::CopySource;

					PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/Dawn] Calling CreateTexture..." << std::endl;
					auto handle = device->CreateTexture(desc);
					PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/Dawn] CreateTexture result: " << handle << std::endl;
					if (handle == graphics::rhi::handles::INVALID_RESOURCE) {
						PRIMAL_LOG_STREAM(Error, "Asset") << "[ContentToEngine] Failed to create Dawn texture." << std::endl;
						return id::invalid_id;
					}

					auto* dawnDevice = static_cast<graphics::rhi::DawnDevice*>(device);

					for (u32 i{ 0 }; i < array_size; ++i) {
						for (u32 j{ 0 }; j < mip_levels; ++j) {
							const u32 row_pitch{ blob.read<u32>() };
							const u32 slice_pitch{ blob.read<u32>() };
							u32 mipWidth = std::max(1u, width >> j);
							u32 mipHeight = std::max(1u, height >> j);

							PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/Dawn] UpdateTextureData mip=" << j << " slice=" << i
							          << " " << mipWidth << "x" << mipHeight
							          << " row_pitch=" << row_pitch << std::endl;
							dawnDevice->UpdateTextureData(handle, blob.position(),
								0, 0, i, mipWidth, mipHeight, 1, row_pitch, j);
							PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/Dawn] UpdateTextureData done" << std::endl;

							blob.skip(slice_pitch);
						}
					}

					id::id_type new_id = rhi_texture_id_counter++;
					{
						std::lock_guard lock(rhi_texture_mutex());
						rhi_texture_map()[new_id] = {handle, device, flags, {}};
					}
					PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/Dawn] create_texture_resource done id=" << new_id << std::endl;
					return new_id;
#else
					return id::invalid_id;
#endif
				}
				else if (device && device->GetDesc().platform == graphics::rhi::RHIPlatform::Vulkan) {
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
					// T4.6.5 part 27: real pixel upload via staging buffer +
					// CopyBufferToTexture (mirrors Metal/Dawn pattern through
					// the RHI abstraction). Same blob format as Metal/Dawn:
					// header (width,height,array_size,flags,mip_levels,format)
					// then per (slice, mip): row_pitch(u32) + slice_pitch(u32) + pixels.
					utl::blob_stream_reader blob(raw_ptr);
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
					desc.type = (array_size > 1) ? graphics::rhi::TextureType::Texture2DArray : graphics::rhi::TextureType::Texture2D;

					if (format_u32 == 28) desc.format = graphics::rhi::DataFormat::RGBA8_UNorm;
					else if (format_u32 == 29) desc.format = graphics::rhi::DataFormat::RGBA8_sRGB;
					else if (format_u32 == 71) desc.format = graphics::rhi::DataFormat::BC1_UNorm;
					else if (format_u32 == 72) desc.format = graphics::rhi::DataFormat::BC1_sRGB;
					else if (format_u32 == 98) desc.format = graphics::rhi::DataFormat::BC7_UNorm;
					else if (format_u32 == 99) desc.format = graphics::rhi::DataFormat::BC7_sRGB;
					else desc.format = graphics::rhi::DataFormat::RGBA8_UNorm;

					desc.usage = graphics::rhi::TextureUsage::ShaderResource | graphics::rhi::TextureUsage::CopyDest | graphics::rhi::TextureUsage::CopySource;

					auto handle = device->CreateTexture(desc);
					if (handle == graphics::rhi::handles::INVALID_RESOURCE) {
						PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/Vulkan] Failed to create texture." << std::endl;
						return id::invalid_id;
					}

					// Walk blob once: capture per-region metadata + accumulate pixel
					// bytes into a contiguous CPU buffer. Each region is one
					// (slice, mip) layer.
					struct RegionInfo {
						u32 slice;
						u32 mip;
						u64 bufferOffset;
					};
					std::vector<RegionInfo> regions;
					std::vector<u8> pixels;
					regions.reserve((size_t)array_size * mip_levels);
					for (u32 i = 0; i < array_size; ++i) {
						for (u32 j = 0; j < mip_levels; ++j) {
							const u32 row_pitch = blob.read<u32>();
							const u32 slice_pitch = blob.read<u32>();
							RegionInfo r;
							r.slice = i;
							r.mip = j;
							r.bufferOffset = pixels.size();
							regions.push_back(r);
							const u8* p = blob.position();
							pixels.insert(pixels.end(), p, p + slice_pitch);
							blob.skip(slice_pitch);
							(void)row_pitch;  // tightly packed in staging; Vulkan computes from imageExtent
						}
					}

					// Single staging buffer + per-region CopyBufferToTexture via
					// one cmd buffer submit. Pattern from TestVulkanStandardPipelineSmoke.cpp
					// CreateTextureFromData helper.
					bool uploaded = false;
					if (!pixels.empty()) {
						using namespace graphics::rhi;
						BufferDesc sdesc{};
						sdesc.size = pixels.size();
						sdesc.type = BufferType::Raw;
						sdesc.memoryUsage = GPUMemoryUsage::Dynamic;
						sdesc.name = "CTE_TexStaging";
						ResourceHandle staging = device->CreateBuffer(sdesc);
						if (staging == handles::INVALID_RESOURCE) {
							PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/Vulkan] Failed to create staging buffer" << std::endl;
						} else if (!device->UpdateBufferData(staging, pixels.data(), pixels.size(), 0)) {
							PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/Vulkan] UpdateBufferData failed for texture staging" << std::endl;
							device->DestroyBuffer(staging);
						} else {
							CommandBufferHandle cmd = device->CreateCommandBuffer(CommandQueueType::Graphics);
							if (cmd != handles::INVALID_COMMAND_BUFFER) {
								auto* vk = static_cast<VulkanDevice*>(device);
								VulkanCommandBuffer* vcmd = vk->GetCommandBuffer(cmd);
								if (vcmd && vcmd->Reset() && vcmd->Begin()) {
									std::vector<BufferTextureCopyRegion> copyRegions;
									copyRegions.reserve(regions.size());
									for (const auto& r : regions) {
										u32 mipW = std::max(1u, width >> r.mip);
										u32 mipH = std::max(1u, height >> r.mip);
										BufferTextureCopyRegion cr{};
										cr.bufferOffset = r.bufferOffset;
										cr.bufferRowLength = 0;  // tightly packed
										cr.bufferImageHeight = 0;
										cr.imageSubresource = { r.mip, r.slice, 1 };
										cr.imageOffset = { 0, 0, 0 };
										cr.imageExtent = { mipW, mipH, 1 };
										copyRegions.push_back(cr);
									}
									vcmd->CopyBufferToTexture(staging, handle, copyRegions.data(),
									                          (u32)copyRegions.size());
									ResourceBarrier sampled{};
									sampled.resource = handle;
									sampled.beforeState = ResourceState::CopyDest;
									sampled.afterState = ResourceState::ShaderResource;
									sampled.subresource = RHI_ALL_SUBRESOURCES;
									vcmd->InsertBarrier(&sampled, 1);
									uploaded = vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion();
								}
								device->DestroyCommandBuffer(cmd);
							}
							device->DestroyBuffer(staging);
						}
					}

					if (!uploaded) {
                        device->DestroyTexture(handle);
                        return id::invalid_id;
                    }
                    id::id_type new_id = rhi_texture_id_counter++;
					{
						std::lock_guard lock(rhi_texture_mutex());
						rhi_texture_map()[new_id] = {handle, device, flags, std::move(cutout)};
					}
					return new_id;
#else
					return id::invalid_id;
#endif
				}
				else if (device && device->GetDesc().platform == graphics::rhi::RHIPlatform::D3D12) {
#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
					utl::blob_stream_reader blob(raw_ptr);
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
					desc.type = (array_size > 1) ? graphics::rhi::TextureType::Texture2DArray : graphics::rhi::TextureType::Texture2D;

					if (format_u32 == 28) desc.format = graphics::rhi::DataFormat::RGBA8_UNorm;
					else if (format_u32 == 29) desc.format = graphics::rhi::DataFormat::RGBA8_sRGB;
					else if (format_u32 == 71) desc.format = graphics::rhi::DataFormat::BC1_UNorm;
					else if (format_u32 == 72) desc.format = graphics::rhi::DataFormat::BC1_sRGB;
					else if (format_u32 == 98) desc.format = graphics::rhi::DataFormat::BC7_UNorm;
					else if (format_u32 == 99) desc.format = graphics::rhi::DataFormat::BC7_sRGB;
					else desc.format = graphics::rhi::DataFormat::RGBA8_UNorm;

					desc.usage = graphics::rhi::TextureUsage::ShaderResource | graphics::rhi::TextureUsage::CopyDest | graphics::rhi::TextureUsage::CopySource;

					auto handle = device->CreateTexture(desc);
					if (handle == graphics::rhi::handles::INVALID_RESOURCE) {
						PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/D3D12] Failed to create texture." << std::endl;
						return id::invalid_id;
					}

					const bool isCompressed = (desc.format == graphics::rhi::DataFormat::BC1_UNorm ||
					                           desc.format == graphics::rhi::DataFormat::BC1_sRGB ||
					                           desc.format == graphics::rhi::DataFormat::BC7_UNorm ||
					                           desc.format == graphics::rhi::DataFormat::BC7_sRGB);
					bool uploaded = true;
					if (!isCompressed) {
						std::vector<u8> compact;
						for (u32 i = 0; i < array_size && uploaded; ++i) {
							for (u32 j = 0; j < mip_levels && uploaded; ++j) {
								const u32 row_pitch = blob.read<u32>();
								const u32 slice_pitch = blob.read<u32>();
								const u8* p = blob.position();
								const u32 mipW = std::max(1u, width >> j);
								const u32 mipH = std::max(1u, height >> j);
								const u32 tightRow = mipW * 4u;
								const u64 tightSize = u64(tightRow) * mipH;
								const u8* srcPtr = p;
								if (row_pitch != tightRow || slice_pitch != tightSize) {
									compact.resize(tightSize);
									for (u32 y = 0; y < mipH; ++y) {
										const u32 copyBytes = std::min(row_pitch, tightRow);
										std::memcpy(compact.data() + u64(y) * tightRow,
										            p + u64(y) * row_pitch, copyBytes);
									}
									srcPtr = compact.data();
								}
								graphics::rhi::TextureRegionUpdate region{};
								region.mipLevel = j;
								region.baseArrayLayer = i;
								region.width = mipW;
								region.height = mipH;
								region.depth = 1;
								uploaded = device->UpdateTextureRegion(handle, srcPtr, tightSize, region);
								blob.skip(slice_pitch);
							}
						}
					} else {
						uploaded = false;
						PRIMAL_LOG_STREAM(Error, "Asset") << "[CTE/D3D12] Compressed cooked texture format "
						                                  << format_u32 << " not supported in UpdateTextureRegion." << std::endl;
					}

					if (!uploaded) {
						device->DestroyTexture(handle);
						return id::invalid_id;
					}
					id::id_type new_id = rhi_texture_id_counter++;
					{
						std::lock_guard lock(rhi_texture_mutex());
						rhi_texture_map()[new_id] = {handle, device, flags, std::move(cutout)};
					}
					return new_id;
#else
					return id::invalid_id;
#endif
				}
			}


			// TEXR containers are expanded into converted_buffer above. The legacy
			// Metal path must consume that raw texture blob as well; passing the
			// original TEXR header made MetalContent interpret "TEXR" as width and
			// the following fields as mip metadata, tripping its max-mip assertion.
			return graphics::add_texture(raw_ptr);
		}

		void destory_texture_resource(id::id_type id)
		{
			graphics::rhi::ResourceHandle rhi_handle = graphics::rhi::handles::INVALID_RESOURCE;
			graphics::rhi::RHIDeviceBase* owner_device = nullptr;
			{
				std::lock_guard lock(rhi_texture_mutex());
				auto& map = rhi_texture_map();
				auto it = map.find(id);
				if (it != map.end()) {
					rhi_handle = it->second.handle;
					owner_device = it->second.device;
					map.erase(it);
				}
			}
			if (rhi_handle != graphics::rhi::handles::INVALID_RESOURCE && owner_device) {
				owner_device->DestroyTexture(rhi_handle);
				return;
			}
			graphics::remove_texture(id);
		}

	} // anonymous namespace

    id::id_type create_mapped_mesh_resource(const MappedMeshFile& file,
        std::vector<CookedSurfaceEntry>& surfaces, std::string& error, u32* singleKey)
    {
        CookedMeshLayout levels;
        if (!file.source || !file.data ||
            !index_cooked_mesh_scene(file.data, file.source->Size(), levels, &error, &surfaces, singleKey))
            return id::invalid_id;

        auto parse = [&](size_t offset) {
            utl::blob_stream_reader blob{static_cast<const u8*>(file.data)};
            blob.skip(offset);
            graphics::rhi::RHIMeshAsset asset;
            parse_mesh_to_asset(blob, asset, file.source);
            return asset;
        };
        if (levels.size() == 1 && levels[0].offsets.size() == 1)
            return register_single_mesh(parse(levels[0].offsets[0]));

        // The indexer bounds total submeshes to fit the u16 hierarchy.
        size_t total = 0;
        for (const auto& level : levels) total += level.offsets.size();
        const size_t bytes = sizeof(u32) + levels.size() * (sizeof(f32) + sizeof(lod_offset))
                           + total * sizeof(id::id_type);
        auto* buffer = static_cast<u8*>(std::malloc(bytes));
        if (!buffer) return id::invalid_id;
        geometry_hierarchy_stream stream{buffer, static_cast<u32>(levels.size())};
        u32 index = 0;
        for (u32 lod = 0; lod < levels.size(); ++lod) {
            const auto& level = levels[lod];
            stream.thresholds()[lod] = level.threshold;
            stream.lod_offsets()[lod] = {u16(index), u16(level.offsets.size())};
            for (size_t offset : level.offsets) {
                auto asset = parse(offset);
                std::lock_guard lock{rhi_mesh_mutex};
                stream.gpu_ids()[index++] = add_mesh_asset(std::move(asset));
            }
        }
        std::lock_guard lock{geometry_mutex};
        return geometry_hierarchies.add(buffer);
    }


	id::id_type create_resource(const void * const data, asset_type::type type, GraphicsAPI api,
		graphics::rhi::RHIDeviceBase* preferred_device)
	{
		assert(data);
		id::id_type id{ id::invalid_id };

		switch (type)
		{
		case asset_type::animation:			// 骨骼/动画 blob 需显式 extent → 走 (data,size) 重载
		case asset_type::skeleton:
			std::cerr << "ContentToEngine: skeleton/animation resources require the sized create_resource overload\n";
			assert(false);
			break;
		case asset_type::audio:																			break;
		case asset_type::material:			id = create_material_resource(data);						break;
		case asset_type::mesh:
			if (api == GraphicsAPI::Legacy)
				id = create_geometry_resource(data);
			else
				id = create_rhi_geometry_resource(data);
			break;
		case asset_type::texture:			id = create_texture_resource(data, preferred_device);				break;
		case asset_type::unkonwn:																		break;
		case asset_type::count:																			break;
		}

		assert(id::is_valid(id));

		return id;
	}

	id::id_type create_resource(const void * const data, u64 size, asset_type::type type, GraphicsAPI api,
		graphics::rhi::RHIDeviceBase* preferred_device)
	{
		if (type == asset_type::skeleton || type == asset_type::animation)
		{
			// character-animation S1：骨架/动画容器（blob 需要显式 extent）。
			animation::parse_error error{};
			id::id_type id{ id::invalid_id };
			if (type == asset_type::skeleton)
			{
				id = animation::register_skeleton_resource(data, size, error);
			}
			else
			{
				id = animation::register_clip_resource(data, size, nullptr, error);
			}
			if (!id::is_valid(id))
			{
				std::cerr << "ContentToEngine: skeleton/animation resource rejected (code "
						  << error.code << " — " << error.message << ")\n";
			}
			return id;
		}
		return create_resource(data, type, api, preferred_device);
	}

    std::shared_ptr<const graphics::WorldSurfaceMaterial> get_texture_cutout(id::id_type texture_id)
    {
        std::lock_guard lock(rhi_texture_mutex());
        const auto& map = rhi_texture_map();
        const auto it = map.find(texture_id);
        return it != map.end() ? it->second.cutout : nullptr;
    }

    u32 get_texture_flags(id::id_type texture_id)
    {
        std::lock_guard lock(rhi_texture_mutex());
        const auto& map = rhi_texture_map();
        const auto it = map.find(texture_id);
        return it != map.end() ? it->second.flags : 0u;
    }

    graphics::rhi::ResourceHandle get_rhi_texture_handle(id::id_type id)
    {
        std::lock_guard lock(rhi_texture_mutex());
        auto& map = rhi_texture_map();
        auto it = map.find(id);
        if (it != map.end()) {
            return it->second.handle;
        }
        return graphics::rhi::handles::INVALID_RESOURCE;
    }

    void preload_rhi_mesh_blas(const std::vector<id::id_type>& meshes)
    {
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
        if (meshes.size() < 4) return;
        struct Request {
            id::id_type id;
            std::shared_ptr<const graphics::rhi::RHIMeshAsset> asset;
        };
        std::vector<Request> requests;
        {
            std::lock_guard lock{rhi_mesh_mutex};
            std::unordered_set<id::id_type> seen;
            for (const auto id : meshes) {
                if (!rhi_mesh_assets.is_valid(id)) continue;
                const auto& entry = rhi_mesh_assets[id];
                if (!entry.blas && seen.insert(id).second)
                    requests.push_back({id, entry.asset});
            }
        }
        if (requests.size() < 4) return;
        const auto dir = graphics::ray_geometry::GeometryCacheDirectory();
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) return;

        // Pin immutable inputs, never registry slots. Only cache reads run
        // concurrently so misses cannot multiply builder scratch or race saves.
        std::atomic<size_t> next{};
        auto load = [&] {
            for (;;) {
                const auto i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= requests.size()) return;
                const auto& [id, asset] = requests[i];
                const auto digest = graphics::rhi::ComputeGeometryDigest(*asset);
                auto mesh = graphics::ray_geometry::LoadCachedMeshBLAS(dir, digest);
                if (!mesh) continue;
                std::lock_guard lock{rhi_mesh_mutex};
                if (!rhi_mesh_assets.is_valid(id)) continue;
                auto& entry = rhi_mesh_assets[id];
                if (entry.asset == asset && !entry.blas) entry.blas = std::move(mesh);
            }
        };
        std::future<void> helpers[3];
        for (auto& worker : helpers)
            worker = std::async(std::launch::async | std::launch::deferred, load);
        load();
        for (auto& worker : helpers) worker.get();
#else
        (void)meshes;
#endif
    }

    std::shared_ptr<const graphics::ray_geometry::MeshBLAS> get_rhi_mesh_blas(id::id_type id, bool renderSah)
    {
        if (renderSah) {
            // Cooking, collision and the disk cache use the original primitive
            // order. Only reuse a render layout for that exact live mesh.
            auto bind = get_rhi_mesh_blas(id);
            if (!bind) return {};
            std::unique_lock lock{rhi_mesh_mutex};
            if (!rhi_mesh_assets.is_valid(id) || rhi_mesh_assets[id].blas != bind) return {};
            if (auto ready = rhi_mesh_assets[id].render_blas) return ready;
            lock.unlock();
            auto packed = graphics::ray_geometry::BuildExperimentalSAHMesh(*bind);
            lock.lock();
            if (!rhi_mesh_assets.is_valid(id) || rhi_mesh_assets[id].blas != bind) return {};
            auto& published = rhi_mesh_assets[id].render_blas;
            if (!published) published = packed ? std::move(packed) : std::move(bind);
            return published;
        }
        std::unique_lock lock{rhi_mesh_mutex};
        if (!rhi_mesh_assets.is_valid(id)) return {};
        if (auto ready = rhi_mesh_assets[id].blas) return ready;

        // Hold the immutable asset, not its free-list slot, across file I/O and construction.
        const auto owner = rhi_mesh_assets[id].asset;
        lock.unlock();
        bool persisted = false;
        auto blas = graphics::ray_geometry::LoadOrBuildMeshBLAS(*owner,
            graphics::ray_geometry::GeometryCacheDirectory(), nullptr, &persisted);
        if (blas && !persisted)
            PRIMAL_LOG_STREAM(Warn,"Render") << "[SC_BVH_CACHE] unable to persist mesh digest=" << blas->geometry_digest;

        lock.lock();
        if (!rhi_mesh_assets.is_valid(id) || rhi_mesh_assets[id].asset != owner) return {};
        auto& published = rhi_mesh_assets[id].blas;
        if (!published) published = std::move(blas);
        return published;
    }

    std::shared_ptr<const graphics::rhi::RHIMeshAsset> acquire_rhi_mesh_asset(id::id_type id)
    {
        std::lock_guard lock{rhi_mesh_mutex};
        return rhi_mesh_assets.is_valid(id) ? rhi_mesh_assets[id].asset : nullptr;
    }

    bool get_rhi_mesh_asset(id::id_type id, graphics::rhi::RHIMeshAsset& asset)
    {
        std::shared_ptr<const graphics::rhi::RHIMeshAsset> owner;
        std::shared_ptr<const graphics::ray_geometry::MeshBLAS> blas;
        {
            std::lock_guard lock{rhi_mesh_mutex};
            if (!rhi_mesh_assets.is_valid(id)) return false;
            owner = rhi_mesh_assets[id].asset;
            blas = rhi_mesh_assets[id].blas;
        }
        asset = *owner;
        asset.triangle_blas = std::move(blas);
        return graphics::rhi::MaterializeVertexBuffers(asset);
    }

	bool get_rhi_mesh_card_bake(id::id_type id, graphics::rhi::RHICardBakeData& out)
	{
		std::lock_guard lock{ rhi_mesh_mutex };
		// T4.2：只拷贝 card bake（几 KB）而非整个 RHIMeshAsset（含
		// position/SDF 大缓冲）——供 StandardRenderPipeline 的卡片注册
		// 循环按实例调用，避免整资产拷贝与按需建 GPU mesh 的代价。
		out.cards.clear();
		out.surfels.clear();
		if (!rhi_mesh_assets.is_valid(id)) return false;
		const graphics::rhi::RHICardBakeData& bake{ rhi_mesh_assets[id].asset->card_bake };
		out.cards = bake.cards;
		out.surfels = bake.surfels;
		// [SC per-mesh 计划 P0/P2] 双摘要随拷贝输出——注册循环用它向
		// SurfaceStaticPages 键控静态页。
		out.geometry_digest = bake.geometry_digest;
		out.layout_digest = bake.layout_digest;
		return !out.cards.empty();
	}

	bool has_rhi_mesh_card_bake(id::id_type id)
	{
		std::lock_guard lock{ rhi_mesh_mutex };
		if (!rhi_mesh_assets.is_valid(id)) return false;
		return !rhi_mesh_assets[id].asset->card_bake.cards.empty();
	}

    graphics::rhi::RHIGpuMesh* get_rhi_gpu_mesh(id::id_type id)
    {
        std::unique_lock lock{ rhi_gpu_mesh_mutex };
        auto it = rhi_gpu_meshes.find(id);
        if (it != rhi_gpu_meshes.end())
        {
            return it->second.get();
        }

        // Create new
        if (graphics::rhi::g_deviceManager.GetDeviceCount() == 0) return nullptr;
        
        // Get Asset
        const auto assetOwner = acquire_rhi_mesh_asset(id);
        if (!assetOwner) {
            // [PassDebugView 排查] 一次性打印（编辑器导入 mesh 的 gpu_mesh=null 断点定位）。
            static bool s_assetMissLogged = false;
            if (!s_assetMissLogged) {
                s_assetMissLogged = true;
                PRIMAL_LOG_STREAM(Error, "Content")
                    << "[GpuMeshDiag] get_rhi_mesh_asset(" << id << ") failed — mesh not in rhi_mesh_assets" << std::endl;
            }
            return nullptr;
        }
        const auto& asset = *assetOwner;

        auto* device = graphics::rhi::g_deviceManager.GetActiveDevice();
        if (!device) return nullptr;

        auto mesh = std::make_unique<graphics::rhi::RHIGpuMesh>();
        if (!mesh->Initialize(*device, asset)) {
            // This mesh was never published, so scene teardown cannot find
            // its earlier uploads. Do not hold the cache lock while waiting.
            lock.unlock();
            if (device->WaitIdleConfirmed()) mesh->ReleaseAfterIdle(*device);
            // [PassDebugView 排查] Initialize 失败点（SDF 上传/缓冲上传等）。
            static bool s_initFailLogged = false;
            if (!s_initFailLogged) {
                s_initFailLogged = true;
                PRIMAL_LOG_STREAM(Error, "Content")
                    << "[GpuMeshDiag] RHIGpuMesh::Initialize failed for rhi_mesh_id=" << id
                    << " (meshlets=" << asset.meshlets.size()
                    << " positions=" << asset.position_buffer.size() / 12
                    << " sdf_voxels=" << asset.sdf.voxels.size() << ")" << std::endl;
            }
            return nullptr;
        }
        
        auto* result = mesh.get();
        rhi_gpu_meshes[id] = std::move(mesh);
        
        return result;
    }

    void release_mesh_asset(id::id_type rhi_mesh_id) {
        std::lock_guard rhi_lock{ rhi_mesh_mutex };
        mesh_surfaces.erase(rhi_mesh_id);
        rhi_mesh_assets.remove(rhi_mesh_id);
    }

    id::id_type register_mesh_asset(graphics::rhi::RHIMeshAsset& asset)
    {
        asset.triangle_blas.reset(); // raw geometry may have changed in a copied asset
        id::id_type rhi_id;
        {
            std::lock_guard lock{ rhi_mesh_mutex };
            rhi_id = add_mesh_asset(std::move(asset));
        }

        // Create geometry_hierarchies entry (single_mesh_marker encoding) so the
        // returned ID is compatible with create_resource() and all downstream consumers.
        static_assert(sizeof(uintptr_t) > sizeof(id::id_type));
        constexpr u8 shift_bits{ (sizeof(uintptr_t) - sizeof(id::id_type)) << 3 };
        u8* const fake_pointer{ (u8*)((((uintptr_t)rhi_id) << shift_bits) | single_mesh_marker) };
        std::lock_guard geometry_lock{ geometry_mutex };
        return geometry_hierarchies.add(fake_pointer);
    }

    static id::id_type first_rhi_mesh_locked(id::id_type geometry_id)
    {
        // 同 get_rhi_mesh_asset：未注册的 geometry_id 必须安全返回 invalid_id，
        // 不能直接 operator[]（Debug 断言 / Release 越界读）。
        if (!geometry_hierarchies.is_valid(geometry_id)) return id::invalid_id;
        u8* const pointer{ geometry_hierarchies[geometry_id] };
        if ((uintptr_t)pointer & single_mesh_marker)
        {
            constexpr u8 shift_bits{ (sizeof(uintptr_t) - sizeof(id::id_type)) << 3 };
            return (id::id_type)((uintptr_t)pointer >> shift_bits);
        }
        else
        {
            // Multi-submesh hierarchy: return first submesh's rhi_id
            geometry_hierarchy_stream stream{ pointer };
            return stream.gpu_ids()[0];
        }
    }

    id::id_type get_rhi_mesh_id(id::id_type geometry_id)
    {
        std::lock_guard lock{geometry_mutex};
        return first_rhi_mesh_locked(geometry_id);
    }

    std::vector<MeshLevel> get_mesh_levels(id::id_type geometry)
    {
        std::scoped_lock lock{geometry_mutex, rhi_mesh_mutex};
        if (!geometry_hierarchies.is_valid(geometry)) return {};
        auto* ptr = geometry_hierarchies[geometry];
        if (reinterpret_cast<uintptr_t>(ptr) & single_mesh_marker) return {{0.f, {geometry}}};
        if (auto entry = mesh_part_views.find(geometry); entry != mesh_part_views.end()) return entry->second;

        geometry_hierarchy_stream stream{ptr};
        // Validate before publishing any borrowed views. Legacy single-group
        // blobs can contain alternate detail meshes mixed in with the base.
        u32 finest = u32_invalid_id;
        auto detail = [](id::id_type mesh) {
            const auto lod = rhi_mesh_assets[mesh].asset->lod_id;
            return lod == u32_invalid_id ? 0u : lod;
        };
        for (u32 level = 0; level < stream.lod_count(); ++level) {
            id::id_type* meshes{};
            u32 count{};
            stream.gpu_ids(level, meshes, count);
            if (!count) return {};
            for (u32 i = 0; i < count; ++i) {
                if (!rhi_mesh_assets.is_valid(meshes[i])) return {};
                if (!level) finest = std::min(finest, detail(meshes[i]));
            }
        }
        auto& levels = mesh_part_views[geometry];
        constexpr auto shift = (sizeof(uintptr_t) - sizeof(id::id_type)) * 8;
        for (u32 level = 0; level < stream.lod_count(); ++level) {
            id::id_type* meshes{};
            u32 count{};
            stream.gpu_ids(level, meshes, count);
            auto& parts = levels.emplace_back(MeshLevel{stream.thresholds()[level], {}}).parts;
            for (u32 i = 0; i < count; ++i) {
                if (stream.lod_count() == 1 && detail(meshes[i]) != finest) continue;
                const auto marker = (uintptr_t(meshes[i]) << shift) | single_mesh_marker;
                parts.push_back(!level && !i ? geometry : geometry_hierarchies.add(reinterpret_cast<u8*>(marker)));
            }
        }
        return levels;
    }

    std::vector<id::id_type> get_base_mesh_parts(id::id_type geometry)
    {
        auto levels = get_mesh_levels(geometry);
        if (levels.empty()) return {};
        return std::move(levels.front().parts);
    }

    void attach_mesh_surfaces(id::id_type geometry, const WorldSurfaceTable& materials)
    {
        std::scoped_lock lock{geometry_mutex, rhi_mesh_mutex};
        if (!geometry_hierarchies.is_valid(geometry)) return;
        std::vector<id::id_type> parts;
        auto* pointer = geometry_hierarchies[geometry];
        if (reinterpret_cast<uintptr_t>(pointer) & single_mesh_marker) {
            constexpr auto shift = (sizeof(uintptr_t) - sizeof(id::id_type)) * 8;
            parts.push_back(static_cast<id::id_type>(reinterpret_cast<uintptr_t>(pointer) >> shift));
        } else {
            geometry_hierarchy_stream hierarchy{pointer};
            for (u32 lod = 0; lod < hierarchy.lod_count(); ++lod) {
                id::id_type* meshes{};
                u32 count{};
                hierarchy.gpu_ids(lod, meshes, count);
                parts.insert(parts.end(), meshes, meshes + count);
            }
        }
        // Determine the convention once per model, so an unassigned primitive
        // in a hashed model cannot accidentally inherit indexed slot zero.
        const bool named = std::any_of(parts.begin(), parts.end(), [&](id::id_type mesh) {
            const auto key = rhi_mesh_assets[mesh].asset->material_idx;
            return key >= materials.slots.size() && materials.names.contains(key);
        });
        for (const auto mesh : parts)
            mesh_surfaces[mesh] = materials.Resolve(rhi_mesh_assets[mesh].asset->material_idx, named);
    }

    MeshSurfaceBinding get_mesh_surface_binding(id::id_type geometry)
    {
        std::scoped_lock lock{geometry_mutex, rhi_mesh_mutex};
        const auto mesh = first_rhi_mesh_locked(geometry);
        const auto i = mesh_surfaces.find(mesh);
        auto binding = i != mesh_surfaces.end() ? i->second : MeshSurfaceBinding{};
        // Normalized geometry can declare the basis without a material table.
        if (rhi_mesh_assets.is_valid(mesh)) binding.hasTangentFrame = rhi_mesh_assets[mesh].asset->has_tangent_frame;
        return binding;
    }

    std::shared_ptr<const graphics::WorldSurfaceMaterial> get_mesh_surface(id::id_type geometry)
    {
        return get_mesh_surface_binding(geometry).surface;
    }

    void foreach_gpu_mesh(GpuMeshCallback callback)
    {
        std::lock_guard lock{ rhi_gpu_mesh_mutex };
        for (const auto& pair : rhi_gpu_meshes) {
            if (pair.second) {
                callback(pair.first, pair.second.get());
            }
        }
    }

    void destroy_mesh_after_idle(id::id_type id, graphics::rhi::RHIDeviceBase& owner)
    {
        destroy_rhi_geometry_resource(id, &owner);
    }

	void destroy_resource(id::id_type id, asset_type::type type, GraphicsAPI api)
	{
		assert(id::is_valid(id));
		switch (type)
		{
		case asset_type::animation:			animation::destroy_clip_resource(id);						break;
		case asset_type::audio:																			break;
		case asset_type::material:			destory_material_resource(id);								break;
		case asset_type::mesh:
			if (api == GraphicsAPI::Legacy)
				destory_geometry_resource(id);
			else
				destroy_rhi_geometry_resource(id);
			break;
		case asset_type::skeleton:			animation::destroy_skeleton_resource(id);					break;
		case asset_type::texture:			destory_texture_resource(id);								break;
		default:
			assert(false);
			break;
		}
	}

    void shutdown()
    {
        // Clear GPU Meshes first as they depend on Device
        // IMPORTANT: Let unique_ptr handle cleanup automatically to avoid double-free
        // The RHIGpuMesh destructor is safe and will not crash if device is invalid
        {
            std::lock_guard lock{ rhi_gpu_mesh_mutex };
            rhi_gpu_meshes.clear();
        }
        
        // Clear Textures
        {
            std::lock_guard lock(rhi_texture_mutex());
            rhi_texture_map().clear();
        }

        // Clear Content Resources
        {
            std::lock_guard lock{ rhi_mesh_mutex };
            for (u32 i = 0; i < rhi_mesh_assets.capacity(); ++i)
                if (rhi_mesh_assets.is_valid(i)) rhi_mesh_assets.remove(i);
            rhi_mesh_assets.clear();
            mesh_surfaces.clear();
        }
        
        {
            std::lock_guard lock{ geometry_mutex };
            // Note: This leaks memory if geometry_hierarchies contained pointers to malloc'd memory
            // But since we are shutting down, it's acceptable to bypass the free_list assertion
            mesh_part_views.clear();
            geometry_hierarchies.clear();
        }

        {
            std::lock_guard lock{ shader_mutex };
            shader_groups.clear();
            shaders.clear();
#if defined(__APPLE__)
            shader_function_name.clear();
#endif
        }
    }

	// NOTE: expect shaders to be an array of pointers to compiled_shaders
	// NOTE: the editor is responsible for making sure that there are no duplicate shaders. If there are, we'll happily add them!
	id::id_type add_shader_group(const u8* const* shaders, u32 num_shaders, const u32* const keys)
	{
		assert(shaders && num_shaders && keys);
		noexcept_map group;
		for (u32 i{ 0 }; i < num_shaders; ++i)
		{
			assert(shaders[i]);
			const compiled_shader_ptr shader_ptr{ (const compiled_shader_ptr)shaders[i] };
			const u64 size{ compiled_shader::buffer_size(shader_ptr->byte_code_size()) };
			std::unique_ptr<u8[]> shader{ std::make_unique<u8[]>(size) };
			memcpy(shader.get(), shaders[i], size);
			group.map[keys[i]] = std::move(shader);
		}
		std::lock_guard lock{ shader_mutex };
		return shader_groups.add(std::move(group));
	}

	void remove_shader_group(id::id_type id)
	{
		std::lock_guard lock{ shader_mutex };
		assert(id::is_valid(id));

		shader_groups[id].map.clear();
		shader_groups.remove(id);
	}

	compiled_shader_ptr get_shader(id::id_type id, u32 shader_key)
	{
		std::lock_guard lock{ shader_mutex };
		assert(id::is_valid(id));

		for (const auto& [key, value] : shader_groups[id].map)
		{
			if (key == shader_key)
			{
				return (const compiled_shader_ptr)value.get();
			}
		}
	}

	id::id_type add_shader(const u8 * data)
	{
		const compiled_shader_ptr shader_ptr{ (const compiled_shader_ptr)data };
		const u64 size{ sizeof(u64) + compiled_shader::hash_length + shader_ptr->byte_code_size() };
		std::unique_ptr<u8[]> shader{ std::make_unique<u8[]>(size) };
		memcpy(shader.get(), data, size);
		std::lock_guard lock{ shader_mutex };
		return shaders.add(std::move(shader));
	}

	void remove_shader(id::id_type id)
	{
		std::lock_guard lock{ shader_mutex };
		assert(id::is_valid(id));
		shaders.remove(id);
	}

	compiled_shader_ptr get_shader(id::id_type id)
	{
		std::lock_guard lock{ shader_mutex };
		assert(id::is_valid(id));
		return (const compiled_shader_ptr)(shaders[id].get());
	}

#if defined(__APPLE__)
	void add_shader_function_name(id::id_type shader_group_id, const char* name)
	{
		std::lock_guard lock{ shader_mutex };
		assert(id::is_valid(shader_group_id));
		shader_function_name[shader_group_id] = std::string{ name };
	}

	const char* get_shader_function_name(id::id_type shader_group_id)
	{
		std::lock_guard lock{ shader_mutex };
		assert(id::is_valid(shader_group_id));
		return shader_function_name[shader_group_id].c_str();
	}

	void remove_shader_function_name(id::id_type shader_group_id)
	{
		std::lock_guard lock{ shader_mutex };
		assert(id::is_valid(shader_group_id));
		shader_function_name[shader_group_id].clear();
	}
#endif

	void get_submesh_gpu_ids(id::id_type geometry_content_id, u32 id_count, id::id_type * const gpu_ids)
	{
		std::lock_guard lock{ geometry_mutex };
		u8 *const pointer{ geometry_hierarchies[geometry_content_id] };
		if ((uintptr_t)pointer & single_mesh_marker)
		{
			// assert(id_count == 1);
			*gpu_ids = gpu_id_from_fake_pointer(pointer);
		}
		else
		{
			geometry_hierarchy_stream stream{ pointer };
			assert([&]() {
			const u32 lod_count{ stream.lod_count() };
			const lod_offset lod_offset{ stream.lod_offsets()[lod_count - 1] };
			const u32 gpu_id_count{ (u32)lod_offset.offset + (u32)lod_offset.count };
			printf("lod_count: %u, offset: %u, count: %u, calculated gpu_id_count: %u, expected id_count: %u\n", 
				lod_count, lod_offset.offset, lod_offset.count, gpu_id_count, id_count);
			return gpu_id_count == id_count;
			}());

			memcpy(gpu_ids, stream.gpu_ids(), sizeof(id::id_type) * id_count);
		}
	}

	void get_lod_offsets(const id::id_type * const geometry_ids, const f32 * const thresholds, u32 id_count, utl::vector<lod_offset>& offsets)
	{
		assert(geometry_ids && thresholds && id_count);
		assert(offsets.empty());

		std::lock_guard lock{ geometry_mutex };

		for (u32 i{ 0 }; i < id_count; ++i)
		{
			u8 *const pointer{ geometry_hierarchies[geometry_ids[i]] };
			if ((uintptr_t)pointer & single_mesh_marker)
			{
				assert(id_count == 1);
				offsets.emplace_back(lod_offset{ 0, 1 });
			}
			else
			{
				geometry_hierarchy_stream stream{ pointer };
				const u32 lod{ stream.lod_from_threshold(thresholds[i]) };
				offsets.emplace_back(stream.lod_offsets()[lod]);
			}
		}
	}

	// Insert a pre-encoded fake_pointer (single_mesh_marker | submesh_view_id
	// in the high bits) into geometry_hierarchies and return the new
	// geometry_content_id. Used by the editor's RegisterProceduralMeshSubmesh
	// C ABI to bridge RHI-registered meshes into the legacy add_render_item
	// path, which looks up submesh GPU ids by dereferencing
	// geometry_hierarchies[geometry_content_id].
	id::id_type add_legacy_geometry_hierarchy(uint8_t* fake_pointer)
	{
		std::lock_guard lock{ geometry_mutex };
		return geometry_hierarchies.add(fake_pointer);
	}

}
