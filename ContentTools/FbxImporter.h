#pragma once

#include "ToolsCommon.h"
#if !defined(ENABLE_FBX_SDK) || ENABLE_FBX_SDK
#include <fbxsdk.h>
#endif
#include <cstring>
#include <filesystem>
#include <unordered_map>

namespace prism::tools
{
	struct scene_data;
	struct scene;
	struct mesh;
	struct geeometry_import_settings;

#if !defined(ENABLE_FBX_SDK) || ENABLE_FBX_SDK
	class fbx_context
	{
	public:
		// character-animation S1: tag for the adopt path below — constructs an
		// EMPTY context (no FbxManager, no file load); call
		// adopt_converted_scene before get_scene. SDK objects stay owned by
		// the caller.
		struct adopt_scene_tag {};

		fbx_context(const char* file, scene* scene, scene_data* data, progression *const progression,
			bool import_skin = false)
			: _scene{ scene }, _scene_data{ data }, _progression{ progression }, _import_skin{ import_skin }
		{
			assert(file && _scene && _scene_data && _progression);
			if (initialize_fbx())
			{
				load_fbx_file(file);
				assert(is_valid());
			}
		}

		~fbx_context()
		{
			// character-animation S1: an adopted (externally owned & already
			// axis-converted) scene is destroyed by its owner, not here.
			if (_owns_sdk_objects)
			{
				if (_fbx_scene) _fbx_scene->Destroy();
				if (_fbx_manager) _fbx_manager->Destroy();
			}
			// [R12/Windows] 原实现在此 ZeroMemory/memset 整个对象：非平凡成员
			// _material_map（std::unordered_map）的内部指针被一并清零，函数体
			// 结束后成员自动析构在已清零的 map 上运行——MSVC 下 0xC0000005
			// （Windows 端 cook-mesh 必崩），libc++ 的零化 map 析构恰好 no-op
			// 故 macOS 未暴露；双平台共有的 UB。整体清零改为仅逐个 POD 成员
			// 置零（保持擦除指针的防御意图），_material_map 交由自然析构清理，
			// 绝不 memset 非平凡类型所在的整个对象。
			_fbx_scene = nullptr;
			_fbx_manager = nullptr;
			_scene = nullptr;
			_scene_data = nullptr;
			_progression = nullptr;
			_scene_scale = 0.f;
		}

		// Adopt path (see adopt_scene_tag): no file load, no SDK ownership.
		fbx_context(adopt_scene_tag, scene* scene, scene_data* data, progression *const progression,
			bool import_skin = false)
			: _scene{ scene }, _scene_data{ data }, _progression{ progression },
			_import_skin{ import_skin }, _owns_sdk_objects{ false }
		{
			assert(_scene && _scene_data && _progression);
		}

		// character-animation S1: the skeletal path loads + axis-converts the
		// scene itself (FbxAxisSystem::MayaYUp) and hands it over so mesh and
		// skeleton extraction share one converted scene. Ownership stays with
		// the caller; the destructor skips SDK teardown.
		bool adopt_converted_scene(FbxManager* manager, FbxScene* scene, f32 scale)
		{
			if (!manager || !scene) return false;
			_fbx_manager = manager;
			_fbx_scene = scene;
			_scene_scale = scale;
			_owns_sdk_objects = false;
			return is_valid();
		}

		void get_scene(FbxNode* root = nullptr);

		constexpr bool is_valid() const { return _fbx_manager && _fbx_scene; }
		constexpr f32 scene_scale() const { return _scene_scale; }
		constexpr bool import_skin() const { return _import_skin; }
		// character-animation S1: structured skeletal_error_code from the skin
		// read path when a skinned mesh failed validation; 0 otherwise.
		constexpr u32 skin_error_code() const { return _skin_error; }
		constexpr progression* get_progression() const { return _progression; }

	private:

		bool initialize_fbx();
		void load_fbx_file(const char* file);
		void get_meshes(FbxNode* node, utl::vector<mesh>& meshes, u32 lod_id, f32 lod_threshold, int parent = -1);
		void get_mesh(FbxNodeAttribute* attribute, utl::vector<mesh>& meshes, u32 lod_id, f32 lod_threshold, int index);
		void get_lod_group(FbxNodeAttribute* attribute, int parent);
		bool get_mesh_data(FbxMesh* fbx_mesh, mesh& m);
		// character-animation S1: extract the FbxSkin deformer of a skinned
		// mesh into the per-control-point tables of the mesh IR (top-4
		// influences, normalized; NaN/negative/all-zero weights rejected).
		bool extract_skin(FbxMesh* fbx_mesh, mesh& m);
		void process_materials();

		scene*							_scene{ nullptr };
		scene_data*						_scene_data{ nullptr };
		FbxManager*						_fbx_manager{ nullptr };
		FbxScene*						_fbx_scene{ nullptr };
		progression*					_progression{ nullptr };
		f32								_scene_scale{ 1.0f };
		bool							_import_skin{ false };
		u32								_skin_error{ 0 };
		bool							_owns_sdk_objects{ true };
		std::unordered_map<FbxSurfaceMaterial*, u32> _material_map;
		std::filesystem::path _source_directory;
	};
#endif // !defined(ENABLE_FBX_SDK) || ENABLE_FBX_SDK

    // character-animation S1 ABI entry (FbxSkeletal.cpp): same contract as
    // ImportGltfSkeletal — mesh blob + PRIMALSKEL1 + PRIMALANIMS1 with
    // structured errors; loads + MayaYUp-converts the scene internally.
    struct skeletal_import_result;
    EDITOR_INTERFACE void ImportFbxSkeletal(const char* file, skeletal_import_result* out,
        progression::progress_callback callback);
}
