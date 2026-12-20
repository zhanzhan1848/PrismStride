#pragma once

#include "ToolsCommon.h"

#include <memory>

namespace prism::tools
{
    struct scene;
    struct scene_data;
    // NOTE: progression lives in the GLOBAL namespace (ToolsCommon.h), which
    // this header already includes — do not forward-declare it here or the
    // incomplete local declaration shadows the complete global class.

    // glTF 2.0 importer (.gltf JSON / .glb container). Handles the
    // generative-model output subset: meshes (triangles), PBR materials
    // (baseColor/normal textures), node transforms, embedded images
    // (bufferView or data URI — extracted to disk so the C# texture cook
    // can resolve them). Skins/animations/sparse accessors/extensions are
    // rejected with a clear error rather than silently mis-imported.
    //
    // Behavioral twin of ObjImporter: builds the same `scene` IR (one mesh
    // per primitive + OBJ-style recursive meshopt LOD groups), then the
    // shared process_scene/pack_data path serializes it.
    class gltf_context
    {
    public:
        // import_skin (character-animation S1): read JOINTS_0/WEIGHTS_0 into
        // the per-position skin tables instead of rejecting skinned files.
        // Static callers keep the 4-argument form with byte-identical behavior.
        gltf_context(const char* file, scene* scene, scene_data* data, progression* const progression,
            bool import_skin = false);
        ~gltf_context();

        void get_scene();

        constexpr f32 scene_scale() const { return _scene_scale; }
        constexpr bool import_skin() const { return _import_skin; }
        // character-animation S1: structured error code from the skin read
        // path (a skeletal_error_code value) when mesh building failed on
        // skinned data; 0 when the failure is unrelated to skinning. Valid
        // after get_scene() while the context is alive.
        u32 skin_error_code() const;
        constexpr progression* get_progression() const { return _progression; }

    private:
        struct impl;
        std::unique_ptr<impl> _impl;

        scene* _scene{ nullptr };
        scene_data* _scene_data{ nullptr };
        progression* _progression{ nullptr };
        f32 _scene_scale{ 1.0f };
        bool _import_skin{ false };
    };

    // ABI entry: parse a glTF 2.0 file into the canonical scene_data layout
    // (same contract as ImportFbx / ImportObjAPI).
    EDITOR_INTERFACE void ImportGltfAPI(const char* file, scene_data* data, progression::progress_callback callback);

    // character-animation S1 ABI entry (GltfSkeletal.cpp): skeletal import —
    // mesh blob (scene_data layout) + PRIMALSKEL1 skeleton + PRIMALANIMS1
    // animations, per the frozen contract in Docs/reports/production/
    // character-animation/S1/scope-and-contracts.md. Structured errors via
    // skeletal_import_result::error; buffers follow the scene_data allocator
    // discipline.
    struct skeletal_import_result;
    EDITOR_INTERFACE void ImportGltfSkeletal(const char* file, skeletal_import_result* out,
        progression::progress_callback callback);
}
