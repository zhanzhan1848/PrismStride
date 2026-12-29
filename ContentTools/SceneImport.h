#pragma once

#include "Geometry.h"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace prism::tools {

// Per-cook metadata captured before mesh coalescing, LOD and material splitting.
// Neither the C ABI scene_data nor the packed geometry header carries this data.
struct ImportedScene {
    using Matrix = std::array<float, 16>; // column-major, translations in metres
    using Color = std::array<float, 3>;
    struct Part {
        u32 firstTriangle, triangleCount;
        int slot;
    };
    struct Node {
        std::string name;
        int parent{-1};
        Matrix local{}, world{};
        bool fixture{};
        std::vector<Part> parts;
        void addPart(int slot, u32 triangles);
    };
    struct Texture {
        std::string role, uri, channels;
        u32 uv{};
        bool embedded{};
        std::string uvSet;
    };
    struct Material {
        std::string normalConvention{"OpenGL"};
        Color baseColor{1, 1, 1};
        std::vector<Texture> textures;
    };
    struct Light {
        int node;
        std::string type, unit;
        Color color{1, 1, 1};
        float intensity{1}, range{}, innerCone{}, outerCone{};
        // FBX lights use local -Y, glTF punctual lights use local -Z.
        int forwardAxis{2};
    };

    explicit ImportedScene(const char* output);
    std::filesystem::path extracted;
    std::string format;
    float metersPerUnit{1};
    Color ambient{};
    std::vector<Node> nodes;
    std::vector<Material> materials;
    std::vector<Light> lights;

    std::string json(const char* source, const utl::vector<material_meta>& cooked) const;
};

void import_fbx_scene(const char*, scene_data*, progression::progress_callback, ImportedScene*);
void import_gltf_scene(const char*, scene_data*, progression::progress_callback, ImportedScene*);
std::string quote_json(const std::string& text);

} // namespace prism::tools
