// This test invokes the adapter inside assertions, including in Release.
#undef NDEBUG
#include "Engine/Content/CookedMeshAdapter.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace
{
    template<typename T>
    void write(std::vector<std::uint8_t>& blob, const T& value)
    {
        const auto offset = blob.size();
        blob.resize(offset + sizeof(T));
        std::memcpy(blob.data() + offset, &value, sizeof(T));
    }

    void write_string(std::vector<std::uint8_t>& blob, const char* value)
    {
        const auto size = static_cast<std::uint32_t>(std::strlen(value));
        write(blob, size);
        blob.insert(blob.end(), value, value + size);
    }

    void write_mesh(std::vector<std::uint8_t>& blob, std::uint32_t lod_id, float threshold,
                    std::uint32_t material = 0)
    {
        write_string(blob, "triangle");
        write(blob, lod_id);
        write(blob, material);
        write(blob, std::uint32_t{ 0 }); // element size
        write(blob, std::uint32_t{ 0 }); // element type
        write(blob, std::uint32_t{ 3 }); // vertices
        write(blob, std::uint32_t{ 2 }); // index size
        write(blob, std::uint32_t{ 3 }); // indices
        write(blob, threshold);
        blob.resize(blob.size() + 36, 0); // positions
        blob.resize(blob.size() + 6, 0);  // indices
        write(blob, std::uint32_t{ 0x4C48534D });
        write(blob, std::uint32_t{ 0 }); // meshlets
        write(blob, std::uint32_t{ 0 }); // meshlet vertices
        write(blob, std::uint32_t{ 0 }); // meshlet triangles
        write(blob, std::uint32_t{ 0x20464453 });
        blob.resize(blob.size() + 12 + 24, 0); // SDF resolution + bounds
        write(blob, std::uint32_t{ 0 });
        write(blob, std::uint32_t{ 0 });
        write(blob, std::uint32_t{ 0 });
    }

    // A9 variant: element type carries the lightmap UV sidecar flag (0x10)
    // and a trailing "UVLM" section with full-coverage UVs (3 vertices).
    void write_mesh_with_lightmap_uvs(std::vector<std::uint8_t>& blob,
                                      std::uint32_t lod_id, float threshold)
    {
        write_string(blob, "triangle_lm");
        write(blob, lod_id);
        write(blob, std::uint32_t{ 0 }); // material
        write(blob, std::uint32_t{ 20 }); // element size
        write(blob, std::uint32_t{ 0x13 }); // element type (static_normal_texture | lightmap_uv_flag)
        write(blob, std::uint32_t{ 3 }); // vertices
        write(blob, std::uint32_t{ 2 }); // index size
        write(blob, std::uint32_t{ 3 }); // indices
        write(blob, threshold);
        blob.resize(blob.size() + 36, 0); // positions
        blob.resize(blob.size() + 20 * 3, 0); // element buffer
        blob.resize(blob.size() + 6, 0);  // indices
        write(blob, std::uint32_t{ 0x4C48534D });
        write(blob, std::uint32_t{ 0 }); // meshlets
        write(blob, std::uint32_t{ 0 }); // meshlet vertices
        write(blob, std::uint32_t{ 0 }); // meshlet triangles
        write(blob, std::uint32_t{ 0x20464453 });
        blob.resize(blob.size() + 12 + 24, 0); // SDF resolution + bounds
        write(blob, std::uint32_t{ 0 });
        write(blob, std::uint32_t{ 0 });
        write(blob, std::uint32_t{ 0 });
        // Lightmap UV sidecar ("UVLM"), full coverage: uv_count == vertices.
        write(blob, std::uint32_t{ 0x4D4C5655 });
        write(blob, std::uint32_t{ 3 });
        for (std::uint32_t i = 0; i < 3; ++i)
        {
            write(blob, 0.25f * static_cast<float>(i));
            write(blob, 0.5f);
        }
    }

    std::vector<std::uint8_t> make_scene()
    {
        std::vector<std::uint8_t> blob;
        write_string(blob, ""); // Empty scene name reproduced the editor crash.
        write(blob, std::uint32_t{ 0 }); // materials
        write(blob, std::uint32_t{ 1 }); // source LOD groups
        write_string(blob, "");
        write(blob, std::uint32_t{ 1 });
        write_mesh(blob, 0, 0.0f);
        return blob;
    }

    // A9: scene whose single mesh carries the lightmap UV sidecar.
    std::vector<std::uint8_t> make_scene_with_lightmap_uvs()
    {
        std::vector<std::uint8_t> blob;
        write_string(blob, "");
        write(blob, std::uint32_t{ 0 }); // materials
        write(blob, std::uint32_t{ 1 }); // source LOD groups
        write_string(blob, "");
        write(blob, std::uint32_t{ 1 });
        write_mesh_with_lightmap_uvs(blob, 0, 0.0f);
        return blob;
    }

    std::uint32_t read_u32(const std::vector<std::uint8_t>& blob, std::size_t offset)
    {
        std::uint32_t value{};
        std::memcpy(&value, blob.data() + offset, sizeof(value));
        return value;
    }

    bool contains_uvlm_magic(const std::vector<std::uint8_t>& blob)
    {
        const std::uint8_t magic[] = { 0x55, 0x56, 0x4C, 0x4D }; // "UVLM"
        for (std::size_t i = 0; i + sizeof(magic) <= blob.size(); ++i)
        {
            if (std::memcmp(blob.data() + i, magic, sizeof(magic)) == 0) return true;
        }
        return false;
    }
}

int main(int argc, char** argv)
{
    auto scene = make_scene();
    std::vector<std::uint8_t> geometry;
    std::string error;

    assert(prism::content::normalize_cooked_mesh_scene(
        scene.data(), scene.size(), geometry, &error));
    assert(error.empty());
    assert(read_u32(geometry, 0) == 1);  // normalized lod_count
    assert(read_u32(geometry, 8) == 1);  // submesh_count
    assert(!prism::content::normalize_cooked_mesh_scene(
        scene.data(), scene.size() - 1, geometry, &error));
    assert(geometry.empty());

    // Two model groups contain independent primitives. Both base meshes must
    // survive together; the second LOD from either group belongs in level one.
    {
        std::vector<std::uint8_t> model;
        write_string(model, "fixture");
        write(model, std::uint32_t{0});
        write(model, std::uint32_t{2});
        for (auto base : {UINT32_MAX, 0u}) {
            write_string(model, "group");
            write(model, std::uint32_t{2});
            write_mesh(model, base, 0.5f);
            write_mesh(model, 1, 20.0f);
        }
        std::vector<std::uint8_t> normalized;
        assert(prism::content::normalize_cooked_mesh_scene(model.data(), model.size(), normalized));
        assert(read_u32(normalized, 0) == 2 && read_u32(normalized, 8) == 2);
        const auto second = 16 + read_u32(normalized, 12);
        assert(read_u32(normalized, second + 4) == 2);
        std::vector<std::uint8_t> legacy;
        assert(prism::content::normalize_cooked_mesh_scene(normalized.data(), normalized.size(), legacy));
        assert(legacy == normalized);
    }

    // A legacy model without SMAT still supplies material slots. Keys in
    // primitive bodies remain verbatim, independent of header order.
    {
        std::vector<std::uint8_t> model;
        write_string(model, "legacy");
        write(model, std::uint32_t{2});
        for (auto name : {"left", "right"}) {
            write_string(model, name);
            write_string(model, "base.png");
            write_string(model, "");
        }
        write(model, std::uint32_t{1});
        write_string(model, "group");
        write(model, std::uint32_t{2});
        const auto bodies = model.size();
        write_mesh(model, 0, 0.f, 1);
        write_mesh(model, 0, 0.f, 0);
        std::vector<prism::content::CookedSurfaceEntry> slots;
        std::vector<std::uint8_t> normalized, legacy;
        assert(prism::content::normalize_cooked_mesh_scene(model.data(), model.size(), normalized, &error, &slots));
        assert(slots.size() == 2 && slots[0].name == "left" && slots[1].name == "right");
        assert(slots[0].surface.IsDefault() && slots[1].surface.IsDefault());
        assert(normalized.size() == 16 + model.size() - bodies);
        assert(std::memcmp(normalized.data() + 16, model.data() + bodies, model.size() - bodies) == 0);
        std::uint32_t key{};
        assert(prism::content::normalize_cooked_mesh_scene(normalized.data(), normalized.size(), legacy, &error, &slots, &key));
        assert(slots.empty() && normalized == legacy && key == UINT32_MAX);

        // Encode the historical records independently of the current writer.
        // The second slot gains an ORM reference in v2, never a new mesh body.
        const auto prefix = model.size();
        for (std::uint32_t version : {1u, 2u}) {
            model.resize(prefix);
            write(model, version);
            write(model, 2u);
            for (bool lit : {false, true}) {
                for (float value : {lit ? 1.f : 0.f, 0.f, 0.f, lit ? 8.f : 1.f, 1.f, .5f})
                    write(model, value);
                write(model, lit ? 3u : 0u);
                write_string(model, lit ? "glow.png" : "");
                if (version == 2) write_string(model, lit ? "orm.png" : "");
            }
            write(model, 0x54414d53u); // SMAT
            write(model, static_cast<std::uint32_t>(model.size() + 4 - prefix));
            assert(prism::content::normalize_cooked_mesh_scene(model.data(), model.size(), normalized, &error, &slots));
            assert(normalized == legacy && slots.size() == 2 && slots[0].surface.IsDefault());
            const auto& glow = slots[1].surface;
            assert(glow.masked && glow.two_sided && glow.emission[0] == 1.f && glow.strength == 8.f);
            assert(glow.emission_texture == "glow.png" && glow.orm_texture == (version == 2 ? "orm.png" : ""));
        }

        assert(!prism::content::normalize_cooked_mesh_scene(model.data(), model.size() - 1, normalized, &error, &slots));
        assert(normalized.empty() && slots.empty());
        const std::uint32_t unknown = 99;
        std::memcpy(model.data() + prefix, &unknown, sizeof(unknown));
        assert(!prism::content::normalize_cooked_mesh_scene(model.data(), model.size(), normalized, &error, &slots));
        assert(normalized.empty() && slots.empty());
    }

    // A split Play primitive retains its original material index in the body.
    {
        std::vector<std::uint8_t> body, group, output;
        write_mesh(body, 0, -1.f, 12);
        write(group, 1u);
        write(group, -1.f);
        write(group, 1u);
        write(group, static_cast<std::uint32_t>(body.size()));
        group.insert(group.end(), body.begin(), body.end());
        std::uint32_t key{};
        assert(prism::content::normalize_cooked_mesh_scene(group.data(), group.size(), output, &error, nullptr, &key));
        assert(key == 12 && output == group);
    }

    // A9: lightmap UV sidecar — accepted, and the section survives
    // normalization verbatim (bodies are copied byte-for-byte).
    {
        error.clear();  // `error` still holds the message from the
                        // intentional truncated-blob failure above.
        auto lm_scene = make_scene_with_lightmap_uvs();
        std::vector<std::uint8_t> lm_geometry;
        assert(prism::content::normalize_cooked_mesh_scene(
            lm_scene.data(), lm_scene.size(), lm_geometry, &error));
        assert(error.empty());
        assert(!lm_geometry.empty());
        assert(contains_uvlm_magic(lm_geometry));

        // Sanity: the unflagged scene never contains the magic.
        assert(!contains_uvlm_magic(geometry));
    }

    if (argc == 2)
    {
        std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
        assert(file);
        const auto size = file.tellg();
        assert(size > 0);
        file.seekg(0, std::ios::beg);
        std::vector<std::uint8_t> real_blob(static_cast<std::size_t>(size));
        assert(file.read(reinterpret_cast<char*>(real_blob.data()), size));
        if (!prism::content::normalize_cooked_mesh_scene(
            real_blob.data(), real_blob.size(), geometry, &error))
        {
            std::cerr << "Real cooked mesh rejected: " << error << '\n';
            return 2;
        }
        assert(!geometry.empty());
    }

    std::cout << "CookedMeshAdapter tests passed\n";
    return 0;
}
