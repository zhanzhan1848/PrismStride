#pragma once
#include "../Engine/Content/ModelSurfaceMaterial.h"

#include "ToolsCommon.h"
#include "common/CardBake.h"  // mesh::card_bake（T4.2 离线卡片烘焙）

namespace prism::tools {

	struct vertex
	{
		math::v4								tangent{};
		math::v4								joint_weights{};
		math::u32v4								joint_indices{ u32_invalid_id, u32_invalid_id, u32_invalid_id, u32_invalid_id };
		math::v3								position{};
		math::v3								normal{};
		math::v2								uv{};
		u8										red{}, green{}, blue{};
		u8										pad;
	};

	namespace elements
	{
		struct elements_type
		{
			enum type : u32
			{
				position_only					= 0x00,
				static_normal					= 0x01,
				static_normal_texture			= 0x03,
				static_color					= 0x04,
				skeletal						= 0x08,
				skeletal_color					= skeletal | static_color,
				skeletal_normal					= skeletal | static_normal,
				skeletal_normal_color			= skeletal_normal | static_color,
				skeletal_normal_texture			= skeletal | static_normal_texture,
				skeletal_normal_texture_color	= skeletal_normal_texture | static_color,

				// A9 Lightmap UV sidecar: blob-format flag only. When set, a
				// trailing section follows the SDF section of that mesh:
				//   u32 magic 0x4D4C5655 ("UVLM") | u32 uv_count | uv_count * (f32 u, v)
				// with uv_count == num_vertices (full coverage). The in-memory
				// elements_type stays canonical — readers mask this bit off
				// after consuming the section. Old blobs (bit clear) parse
				// byte-identically; meshes without lightmap UVs never set it.
				lightmap_uv_flag				= 0x10,

				// T4.2 offline card bake: blob-format flag only. When set, a
				// trailing section follows the (optional) UVLM section of that
				// mesh:
				//   u32 magic 0x4B424443 ("CDBK")
				// | u32 card_count | card_count * card_bake::card   (32 B each)
				// | u32 surfel_count | surfel_count * card_bake::surfel (32 B each)
				// Readers mask the bit off after consuming; old blobs (bit
				// clear) parse byte-identically. Meshes without bake data
				// never set it.
				card_bake_flag					= 0x20,

				// T4.3 per-mesh SDF signed encoding: metadata flag only (no
				// extra section). When set, that mesh's SDF "data" array is a
				// SIGNED distance packed as pack_float<16>(dist + max_dim,
				// 0, 2*max_dim) (fast winding number inside test); clear =
				// legacy unsigned dist = u16/65535 * max_dim. Readers mask the
				// bit off and record it next to the parsed sdf_data. Old
				// blobs (bit clear) decode unchanged.
				sdf_signed_flag					= 0x40,

				// Metadata only. Packed signs use bit 0 for handedness,
				// bit 1 for normal Z and bit 2 for tangent Z.
				tangent_frame_flag				= 0x80,
				cluster_dag_flag = 0x100u,
			};
		};

		struct static_color
		{
			u8									color[3];
			u8									pad;
		};

		struct static_normal
		{
			u8									color[3];
			u8									t_sign;  // bit 0: tangent handedness (<0), bit 1: normal.z > 0, bit 2: tangent.z > 0.
			u16									normal[2];
		};

		struct static_normal_texture
		{
			u8									color[3];
			u8									t_sign;  // bit 0: tangent handedness (<0), bit 1: normal.z > 0, bit 2: tangent.z > 0.
			u16									normal[2];
			u16									tangent[2];
			math::v2							uv;
		};

		struct skeletal
		{
			u8									joint_weithts[3]; // normailzed joint weights for up to 4 joints
			u8									pad;
			u16									joint_indices[4];
		};
		
		struct skeletal_color
		{
			u8									joint_weithts[3]; // normailzed joint weights for up to 4 joints
			u8									pad;
			u16									joint_indices[4];
			u8									color[3];
			u8									pad2;
		};

		struct skeletal_normal
		{
			u8									joint_weithts[3]; // normailzed joint weights for up to 4 joints
			u8									t_sign;  // bit 0: tangent handedness (<0), bit 1: normal.z > 0, bit 2: tangent.z > 0.
			u16									joint_indices[4];
			u16									normal[2];
		};

		struct skeletal_normal_color
		{
			u8									joint_weithts[3]; // normailzed joint weights for up to 4 joints
			u8									t_sign;  // bit 0: tangent handedness (<0), bit 1: normal.z > 0, bit 2: tangent.z > 0.
			u16									joint_indices[4];
			u16									normal[2];
			u8									color[3];
			u8									pad;
		};

		struct skeletal_normal_texture
		{
			u8									joint_weithts[3]; // normailzed joint weights for up to 4 joints
			u8									t_sign;  // bit 0: tangent handedness (<0), bit 1: normal.z > 0, bit 2: tangent.z > 0.
			u16									joint_indices[4];
			u16									normal[2];
			u16									tangent[2];
			math::v2							uv;
		};

		struct skeletal_normal_texture_color
		{
			u8									joint_weithts[3]; // normailzed joint weights for up to 4 joints
			u8									t_sign;  // bit 0: tangent handedness (<0), bit 1: normal.z > 0, bit 2: tangent.z > 0.
			u16									joint_indices[4];
			u16									normal[2];
			u16									tangent[2];
			math::v2							uv;
			u8									color[3];
			u8									pad;
		};

	} // namespace elements

	struct mesh
	{
		// Initial data
		utl::vector<math::v3>					positions;
		// character-animation S1 (2026-12-07): per-position skin influence
		// tables, parallel to `positions`. Populated ONLY by skeletal imports
		// (GltfSkeletal / FbxSkeletal); empty for static imports so every
		// existing path stays byte-identical. Carried through vertex
		// construction & welding (weights belong to a position and welding
		// only merges index slots of the same position), remapped by
		// split_meshes_by_material, copied by LOD chains, and read back from
		// m.vertices after process_scene to emit the PRIMALSKEL1 skin table
		// at full f32 precision (the legacy 3×u8 elements::skeletal weights
		// are NOT used for skinning).
		utl::vector<math::v4>					skin_weights;	// normalized, 4 influences (0 = unused)
		utl::vector<math::u32v4>				skin_joints;	// joint indices (u32_invalid_id = unused)
		utl::vector<math::v3>					normals;
		utl::vector<math::v4>					tangents;
		// Importer certifies one tangent per raw index slot.
		bool tangents_corner_trusted{ false };
		utl::vector<math::v3>					colors;
		utl::vector<utl::vector<math::v2>>		uv_sets;
		utl::vector<u32>						material_indices;
		utl::vector<u32>						material_used;

		u32										material_idx{ u32_invalid_id };
		utl::vector<u32>						raw_indices;

		// Meshlet data
		struct meshlet
		{
			u32 vertex_offset;
			u32 triangle_offset;
			u32 vertex_count;
			u32 triangle_count;
			
			f32 cone_apex[3];
			f32 cone_axis[3];
			f32 cone_cutoff;
			f32 center[3];
			f32 radius;
		};

		utl::vector<meshlet>					meshlets;
		utl::vector<u32>						meshlet_vertices;
		utl::vector<u8>							meshlet_triangles;

		// SDF data
		struct sdf_data
		{
			u32 resolution[3];
			f32 bounds_min[3];
			f32 bounds_max[3];
			utl::vector<u16> data; // half-float distance
			utl::vector<u8> voxels; // 8-bit occupancy/density
			utl::vector<u16> vector_field; // 4x half-float vector to nearest surface (RGBA)

			// T4.3: 1 = data is a SIGNED distance packed as
			// pack_float<16>(dist + max_dim, 0, 2*max_dim); 0 = legacy
			// unsigned dist = u16/65535 * max_dim. Persisted via the
			// elements_type sdf_signed_flag (0x40) bit; generate_sdf sets it.
			u8 signed_encoding{ 0 };
		};
		sdf_data								sdf;

		// T4.2 offline card bake (surface cache cards + surfels, mesh local
		// space). Serialized as the trailing "CDBK" section; empty for meshes
		// without bake data (runtime falls back to AABB-derived cards).
		card_bake::data							card_bake;

		// Intermediate data
		utl::vector<vertex>						vertices;
		utl::vector<u32>						indices;

		// Output data
		std::string								name;
		elements::elements_type::type			elements_type;
		utl::vector<u8>							position_buffer;
		utl::vector<u8>							element_buffer;

		f32										lod_threshold{ -1.f };
		u32										lod_id{ u32_invalid_id };
	};

	struct lod_group
	{
		std::string								name;
		utl::vector<mesh>						meshes;
	};

	struct material
	{
		std::string								name;
		std::string								diffuse_texture;
		std::string								normal_texture;
		content::ModelSurfaceMaterial surface;
	};

	struct ImportedScene;
	struct scene
	{
		std::string								name;
		utl::vector<lod_group>					lod_groups;
		utl::vector<material>					materials;
		ImportedScene*                          authored{};
	};

	struct geometry_import_settings
	{
		f32										smoothing_angle;
		u8										calculate_normals;
		u8										calculate_tangents;
		u8										reverse_handedness;
		u8										import_embedded_textures;
		u8										import_animations;
		u8										coalesce_meshes;
	};

	struct  scene_data
	{
		u8*										buffer;
		u32										buffer_size;
		geometry_import_settings				settings;
	};

	void process_scene(scene& scene, const geometry_import_settings& settings, progression *const progression);
	void pack_data(const scene& scene, scene_data& data);
	bool coalesce_meshes(const lod_group& lod, mesh& combined_mesh, progression *const progression);

	// Lightweight per-mesh metadata used by the editor's Content Browser to
	// display model -> submesh hierarchy. Populated by extract_submesh_metadata
	// from a cooked .mesh binary without re-importing the source asset.
	struct submesh_meta
	{
		std::string					name;
		u32							lod_id{ u32_invalid_id };
		u32							lod_index{ u32_invalid_id };
		u32							mesh_index{ u32_invalid_id };
		u32							material_idx{ u32_invalid_id };
		u32							num_vertices{ 0 };
		u32							num_indices{ 0 };
	};

	// Material record as stored in the cooked buffer's material header
	// (3-field format written by pipeline/SceneBlobWriter.cpp::SerializeScene).
	// Texture fields are references as recorded at import time, e.g. bare
	// filenames or source-relative paths.
	struct material_meta
	{
		std::string					name;
		std::string					diffuse_texture;
		std::string					normal_texture;
		content::ModelSurfaceMaterial surface;
	};

	// Walks a cooked scene_data buffer and returns one submesh_meta per mesh,
	// ordered by (lod_index, mesh_index). Returns false if the buffer is malformed.
	// Used by ContentTools.cpp to write .model.json sidecars.
	// When out_materials is non-null it also receives the material records
	// (name + texture references as stored in the binary header).
	bool extract_submesh_metadata(const u8* buffer, u32 buffer_size, utl::vector<submesh_meta>& out,
		utl::vector<material_meta>* out_materials = nullptr);
}
