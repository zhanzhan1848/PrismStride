#include "CookedMeshAdapter.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>

namespace prism::content
{
    namespace
    {
        constexpr std::uint32_t meshlet_magic = 0x4C48534D; // "MSHL"
        constexpr std::uint32_t sdf_magic = 0x20464453;     // "SDF "
        // A9 Lightmap UV sidecar ("UVLM"), flagged by bit 0x10 in the mesh
        // header's elements_type (ContentTools Geometry.h
        // elements_type::lightmap_uv_flag).
        constexpr std::uint32_t lightmap_uv_flag = 0x10;
        constexpr std::uint32_t lightmap_uv_magic = 0x4D4C5655; // "UVLM"
        // T4.2 offline card bake ("CDBK"), flagged by bit 0x20.
        constexpr std::uint32_t card_bake_flag = 0x20;
        constexpr std::uint32_t card_bake_magic = 0x4B424443;      // "CDBK" (v1)
        constexpr std::uint32_t card_bake_magic_v2 = 0x32424443;   // "CDB2" (pipeline SceneBlobWriter)
        constexpr std::size_t card_bake_card_size = 32;
        constexpr std::size_t card_bake_surfel_size = 32;
        constexpr std::size_t serialized_meshlet_size = 60;
        constexpr std::uint32_t max_collection_count = 1u << 20;

        struct cursor
        {
            const std::uint8_t* data;
            std::size_t size;
            std::size_t offset{ 0 };

            bool read_u32(std::uint32_t& value)
            {
                if (size - offset < sizeof(value)) return false;
                std::memcpy(&value, data + offset, sizeof(value));
                offset += sizeof(value);
                return true;
            }

            bool read_f32(float& value)
            {
                if (size - offset < sizeof(value)) return false;
                std::memcpy(&value, data + offset, sizeof(value));
                offset += sizeof(value);
                return true;
            }

            bool skip(std::size_t bytes)
            {
                if (bytes > size - offset) return false;
                offset += bytes;
                return true;
            }

            bool read_string(std::string& value)
            {
                std::uint32_t n{};
                if (!read_u32(n) || n > size - offset) return false;
                value.assign(reinterpret_cast<const char*>(data + offset), n);
                return skip(n);
            }

            bool skip_string()
            {
                std::uint32_t length{};
                return read_u32(length) && skip(length);
            }

            // 读取 count 字节并推进游标（载荷拷贝用；越界返回 nullptr）
            const std::uint8_t* read_bytes(std::size_t count)
            {
                if (count > size - offset) return nullptr;
                const std::uint8_t* at = data + offset;
                offset += count;
                return at;
            }
        };

        struct mesh_record
        {
            std::size_t begin;
            std::size_t end;
            std::uint32_t lod_id;
            std::uint32_t material_index;
            float threshold;
        };

        bool finish_scene(cursor& input, std::size_t count, std::vector<ModelSurfaceMaterial>& records)
        {
            if (input.offset == input.size) return true;
            const auto remaining = input.size - input.offset;
            if (!ReadModelSurfaceTrailer(input.data + input.offset, remaining, count, records) ||
                records.empty()) return false;
            uint32_t trailerSize{};
            std::memcpy(&trailerSize, input.data + input.size - 4, 4);
            return trailerSize == remaining;
        }

        bool checked_size(std::uint32_t count, std::size_t stride, std::size_t& result)
        {
            if (stride != 0 && count > std::numeric_limits<std::size_t>::max() / stride)
                return false;
            result = static_cast<std::size_t>(count) * stride;
            return true;
        }

        bool skip_counted_bytes(cursor& input, std::size_t stride)
        {
            std::uint32_t count{};
            std::size_t bytes{};
            return input.read_u32(count) &&
                count <= max_collection_count * 64u &&
                checked_size(count, stride, bytes) &&
                input.skip(bytes);
        }

        bool read_mesh(cursor& input, mesh_record& record)
        {
            record.begin = input.offset;
            if (!input.skip_string()) return false;

            std::uint32_t element_size{};
            std::uint32_t element_type{};
            std::uint32_t vertex_count{};
            std::uint32_t index_size{};
            std::uint32_t index_count{};
            if (!input.read_u32(record.lod_id) ||
                !input.read_u32(record.material_index) ||
                !input.read_u32(element_size) ||
                !input.read_u32(element_type) ||
                !input.read_u32(vertex_count) ||
                !input.read_u32(index_size) ||
                !input.read_u32(index_count) ||
                !input.read_f32(record.threshold))
                return false;

            // element_type: low 4 bits are the canonical format; bit 0x10
            // flags the A9 lightmap UV sidecar section and is consumed below.
            if (element_size > 256 || vertex_count == 0 || vertex_count > 10000000 ||
                (index_size != 2 && index_size != 4) ||
                index_count == 0 || index_count > 30000000 ||
                !std::isfinite(record.threshold))
                return false;

            std::size_t position_bytes{};
            std::size_t element_bytes{};
            std::size_t index_bytes{};
            if (!checked_size(vertex_count, 12, position_bytes) ||
                !checked_size(vertex_count, element_size, element_bytes) ||
                !checked_size(index_count, index_size, index_bytes) ||
                !input.skip(position_bytes) ||
                !input.skip(element_bytes) ||
                !input.skip(index_bytes))
                return false;

            std::uint32_t magic{};
            std::uint32_t meshlet_count{};
            std::size_t meshlet_bytes{};
            if (!input.read_u32(magic) || magic != meshlet_magic ||
                !input.read_u32(meshlet_count) || meshlet_count > max_collection_count ||
                !checked_size(meshlet_count, serialized_meshlet_size, meshlet_bytes) ||
                !input.skip(meshlet_bytes) ||
                !skip_counted_bytes(input, sizeof(std::uint32_t)) ||
                !skip_counted_bytes(input, sizeof(std::uint8_t)))
                return false;

            if (!input.read_u32(magic) || magic != sdf_magic ||
                !input.skip(sizeof(std::uint32_t) * 3 + sizeof(float) * 6) ||
                !skip_counted_bytes(input, sizeof(std::uint16_t)) ||
                !skip_counted_bytes(input, sizeof(std::uint8_t)) ||
                !skip_counted_bytes(input, sizeof(std::uint16_t)))
                return false;

            // A9: lightmap UV sidecar, only when flagged in the header.
            // Full-coverage invariant: uv_count == vertex_count.
            if (element_type & lightmap_uv_flag)
            {
                std::uint32_t uv_magic{};
                std::uint32_t uv_count{};
                if (!input.read_u32(uv_magic) || uv_magic != lightmap_uv_magic ||
                    !input.read_u32(uv_count) || uv_count != vertex_count ||
                    !input.skip(static_cast<std::size_t>(uv_count) * 2 * sizeof(float)))
                    return false;
            }

            // T4.2: card bake section, only when flagged in the header.
            // Two writer generations exist in the wild: the legacy
            // CookMesh path emits "CDBK" (v1, no version field), the
            // pipeline SceneBlobWriter emits "CDB2" (v2, version u32 after
            // the magic, then the same card/surfel counted arrays). Accept
            // both — 2026-11-28 iOS LiveScanRelighting M2: fresh GLB imports
            // hit the v2 writer and failed "invalid packed mesh body".
            if (element_type & card_bake_flag)
            {
                std::uint32_t cb_magic{};
                std::uint32_t card_count{};
                std::uint32_t surfel_count{};
                if (!input.read_u32(cb_magic) ||
                    (cb_magic != card_bake_magic && cb_magic != card_bake_magic_v2))
                    return false;
                if (cb_magic == card_bake_magic_v2)
                {
                    std::uint32_t version{};
                    if (!input.read_u32(version) || version == 0)
                        return false;
                }
                if (!input.read_u32(card_count) || card_count > 4096 ||
                    !input.skip(static_cast<std::size_t>(card_count) * card_bake_card_size) ||
                    !input.read_u32(surfel_count) || surfel_count > (1u << 20) ||
                    !input.skip(static_cast<std::size_t>(surfel_count) * card_bake_surfel_size))
                    return false;
            }

            // Preserve the bounded envelope even for an unknown version or bad
            // magic. The engine can then discard the optional data independently.
            constexpr std::uint32_t cluster_dag_flag = 0x100u;
            if (element_type & cluster_dag_flag) {
                std::uint32_t bytes{};
                if (!input.skip(8) || !input.read_u32(bytes) || !input.skip(bytes)) return false;
            }
            record.end = input.offset;
            return true;
        }

        bool validate_normalized_geometry(const std::uint8_t* data, std::size_t size,
                                          std::uint32_t* single_material_key, CookedMeshLayout* layout)
        {
            cursor input{ data, size };
            std::uint32_t lod_count{};
            if (!input.read_u32(lod_count) || lod_count == 0 || lod_count >= (1u << 16))
                return false;

            std::size_t total = 0;
            float previous_threshold{};
            bool have_previous_threshold = false;
            for (std::uint32_t lod = 0; lod < lod_count; ++lod)
            {
                float threshold{};
                std::uint32_t mesh_count{};
                std::uint32_t declared_body_size{};
                if (!input.read_f32(threshold) || !std::isfinite(threshold) ||
                    !input.read_u32(mesh_count) || mesh_count == 0 ||
                    mesh_count > max_collection_count ||
                    !input.read_u32(declared_body_size))
                    return false;
                if (have_previous_threshold && threshold <= previous_threshold) return false;
                previous_threshold = threshold;
                have_previous_threshold = true;

                if (layout) {
                    if ((total += mesh_count) >= (1u << 16)) return false;
                    layout->push_back({threshold, {}});
                }
                const auto bodies_begin = input.offset;
                for (std::uint32_t mesh = 0; mesh < mesh_count; ++mesh)
                {
                    mesh_record record{};
                    if (!read_mesh(input, record)) return false;
                    if (layout) layout->back().offsets.push_back(record.begin);
                    if (single_material_key && lod_count == 1 && mesh_count == 1 && threshold == -1.f &&
                        record.lod_id == 0 && declared_body_size == size - bodies_begin && input.offset == size)
                        *single_material_key = record.material_index;
                }
                const auto actual_body_size = input.offset - bodies_begin;
                // Older cookers wrote zero here; newer cookers write the
                // exact byte count. Accept both, reject conflicting values.
                if (declared_body_size != 0 && declared_body_size != actual_body_size)
                    return false;
            }
            return input.offset == input.size;
        }

        template<typename T>
        void append_value(std::vector<std::uint8_t>& output, const T& value)
        {
            const auto begin = output.size();
            output.resize(begin + sizeof(T));
            std::memcpy(output.data() + begin, &value, sizeof(T));
        }

        void append_bytes(
            std::vector<std::uint8_t>& output,
            const std::uint8_t* data,
            std::size_t size)
        {
            const auto begin = output.size();
            output.resize(begin + size);
            std::memcpy(output.data() + begin, data, size);
        }

        void set_error(std::string* error, const char* message)
        {
            if (error) *error = message;
        }
    }

    static bool parse_cooked_mesh_scene(
        const void* data,
        std::size_t size,
        std::vector<std::uint8_t>& geometry_blob,
        std::string* error, std::vector<CookedSurfaceEntry>* surfaces, std::uint32_t* single_material_key, CookedMeshLayout* layout)
    {
        geometry_blob.clear();
        if (surfaces) surfaces->clear();
        if (single_material_key) *single_material_key = UINT32_MAX;
        if (!data || size < sizeof(std::uint32_t) * 3)
        {
            set_error(error, "cooked mesh is empty or truncated");
            return false;
        }

        const auto* bytes = static_cast<const std::uint8_t*>(data);
        if (validate_normalized_geometry(bytes, size, single_material_key, layout))
        {
            if (!layout) geometry_blob.assign(bytes, bytes + size);
            return true;
        }

        if (layout) layout->clear();
        cursor input{ bytes, size };
        if (!input.skip_string())
        {
            set_error(error, "invalid scene name");
            return false;
        }

        std::uint32_t material_count{};
        if (!input.read_u32(material_count) || material_count > max_collection_count)
        {
            set_error(error, "invalid material count");
            return false;
        }
        std::vector<CookedSurfaceEntry> entries(surfaces ? material_count : 0);
        for (std::uint32_t i = 0; i < material_count; ++i)
        {
            bool named = surfaces ? input.read_string(entries[i].name) && input.read_string(entries[i].albedo_path)
                                  : input.skip_string() && input.skip_string();
            if (!named || !input.skip_string())
            {
                set_error(error, "invalid material table");
                return false;
            }
        }

        std::uint32_t source_lod_group_count{};
        if (!input.read_u32(source_lod_group_count) ||
            source_lod_group_count == 0 || source_lod_group_count > max_collection_count)
        {
            set_error(error, "invalid LOD group count");
            return false;
        }

        std::map<std::uint32_t, std::vector<mesh_record>> levels;
        std::size_t total_meshes = 0;
        for (std::uint32_t lod = 0; lod < source_lod_group_count; ++lod)
        {
            std::uint32_t mesh_count{};
            if (!input.skip_string() || !input.read_u32(mesh_count) ||
                mesh_count == 0 || mesh_count > max_collection_count)
            {
                set_error(error, "invalid mesh group");
                return false;
            }
            for (std::uint32_t mesh = 0; mesh < mesh_count; ++mesh)
            {
                mesh_record record{};
                if (!read_mesh(input, record))
                {
                    set_error(error, "invalid packed mesh body");
                    return false;
                }
                // A cooked model group contains submeshes from multiple levels.
                // The unnumbered base level and explicit level zero are equivalent.
                const auto level = record.lod_id == UINT32_MAX ? 0u : record.lod_id;
                if (++total_meshes >= (1u << 16)) {
                    set_error(error, "too many normalized submeshes");
                    return false;
                }
                levels[level].push_back(record);
            }
        }

        std::vector<ModelSurfaceMaterial> surfaceData;
        if (levels.empty() || !finish_scene(input, material_count, surfaceData)) {
            set_error(error, levels.empty() ? "scene contains no meshes" : "unexpected trailing scene data");
            return false;
        }
        float previous_threshold{};
        bool have_previous_threshold = false;
        if (!layout) append_value(geometry_blob, static_cast<std::uint32_t>(levels.size()));
        for (const auto& [level, meshes] : levels) {
            const float threshold = meshes.front().threshold;
            if (have_previous_threshold && threshold <= previous_threshold) {
                set_error(error, "LOD thresholds are not strictly increasing");
                geometry_blob.clear();
                return false;
            }
            previous_threshold = threshold;
            have_previous_threshold = true;
            std::size_t bodies_size = 0;
            for (const auto& mesh : meshes) bodies_size += mesh.end - mesh.begin;
            if (bodies_size > std::numeric_limits<std::uint32_t>::max()) {
                set_error(error, "normalized mesh group is too large");
                geometry_blob.clear();
                return false;
            }
            if (layout) {
                layout->push_back({threshold, {}});
                for (const auto& mesh : meshes) layout->back().offsets.push_back(mesh.begin);
                continue;
            }
            append_value(geometry_blob, threshold);
            append_value(geometry_blob, static_cast<std::uint32_t>(meshes.size()));
            append_value(geometry_blob, static_cast<std::uint32_t>(bodies_size));
            for (const auto& mesh : meshes)
                append_bytes(geometry_blob, input.data + mesh.begin, mesh.end - mesh.begin);
        }
        if (surfaces) {
            for (std::size_t i = 0; i < surfaceData.size(); ++i)
                entries[i].surface = std::move(surfaceData[i]);
            *surfaces = std::move(entries);
        }
        return true;
    }

    bool normalize_cooked_mesh_scene(const void* data, std::size_t size, std::vector<std::uint8_t>& blob,
                                     std::string* error, std::vector<CookedSurfaceEntry>* surfaces, std::uint32_t* single_material_key)
    {
        return parse_cooked_mesh_scene(data, size, blob, error, surfaces, single_material_key, nullptr);
    }

    bool index_cooked_mesh_scene(const void* data, std::size_t size, CookedMeshLayout& layout,
                                 std::string* error, std::vector<CookedSurfaceEntry>* surfaces, std::uint32_t* single_material_key)
    {
        layout.clear();
        std::vector<std::uint8_t> unused;
        if (parse_cooked_mesh_scene(data, size, unused, error, surfaces, single_material_key, &layout)) return true;
        layout.clear();
        return false;
    }

    // 3d-printing S1 资产桥接（2026-10-15）：cooked 容器 → 三角形汤。
    // 容器游走与 normalize 同源（scene 名/材质表/LOD 组），逐 mesh 在头解析后
    // 拷贝 positions（f32×3）并把 indices（u16/u32）升为 u32（累计顶点基址
    // 偏移）；meshlet/SDF/lightmap 尾段按 read_mesh 相同序列跳过。
    bool extract_cooked_mesh_triangles(
        const void* data,
        std::size_t size,
        std::vector<float>& positions_out,
        std::vector<std::uint32_t>& indices_out,
        std::string* error)
    {
        positions_out.clear();
        indices_out.clear();
        if (!data || size < sizeof(std::uint32_t) * 3)
        {
            set_error(error, "cooked mesh is empty or truncated");
            return false;
        }
        cursor input{ static_cast<const std::uint8_t*>(data), size };
        if (!input.skip_string())
        {
            set_error(error, "invalid scene name");
            return false;
        }
        std::uint32_t material_count{};
        if (!input.read_u32(material_count) || material_count > max_collection_count)
        {
            set_error(error, "invalid material count");
            return false;
        }
        for (std::uint32_t i = 0; i < material_count; ++i)
        {
            if (!input.skip_string() || !input.skip_string() || !input.skip_string())
            {
                set_error(error, "invalid material table");
                return false;
            }
        }
        std::uint32_t lod_group_count{};
        if (!input.read_u32(lod_group_count) ||
            lod_group_count == 0 || lod_group_count > max_collection_count)
        {
            set_error(error, "invalid LOD group count");
            return false;
        }

        std::uint32_t vertex_base = 0;
        for (std::uint32_t lod = 0; lod < lod_group_count; ++lod)
        {
            std::uint32_t mesh_count{};
            if (!input.skip_string() || !input.read_u32(mesh_count) ||
                mesh_count == 0 || mesh_count > max_collection_count)
            {
                set_error(error, "invalid mesh group");
                return false;
            }
            for (std::uint32_t mesh = 0; mesh < mesh_count; ++mesh)
            {
                if (!input.skip_string())
                {
                    set_error(error, "invalid packed mesh body");
                    return false;
                }
                std::uint32_t lod_id{}, material_index{}, element_size{}, element_type{};
                std::uint32_t vertex_count{}, index_size{}, index_count{};
                float threshold{};
                if (!input.read_u32(lod_id) || !input.read_u32(material_index) ||
                    !input.read_u32(element_size) || !input.read_u32(element_type) ||
                    !input.read_u32(vertex_count) || !input.read_u32(index_size) ||
                    !input.read_u32(index_count) || !input.read_f32(threshold))
                {
                    set_error(error, "invalid packed mesh body");
                    return false;
                }
                (void)lod_id; (void)material_index; (void)threshold;
                if (element_size > 256 || vertex_count == 0 || vertex_count > 10000000 ||
                    (index_size != 2 && index_size != 4) ||
                    index_count == 0 || index_count > 30000000)
                {
                    set_error(error, "invalid packed mesh body");
                    return false;
                }

                const auto* positions = reinterpret_cast<const float*>(
                    input.read_bytes(static_cast<std::size_t>(vertex_count) * 12));
                if (!positions ||
                    !input.skip(static_cast<std::size_t>(vertex_count) * element_size))
                {
                    set_error(error, "invalid packed mesh body");
                    return false;
                }
                positions_out.insert(
                    positions_out.end(), positions, positions + vertex_count * 3);

                const auto* index_bytes = input.read_bytes(
                    static_cast<std::size_t>(index_count) * index_size);
                if (!index_bytes)
                {
                    set_error(error, "invalid packed mesh body");
                    return false;
                }
                for (std::uint32_t i = 0; i < index_count; ++i)
                {
                    const std::uint32_t index = index_size == 2
                        ? reinterpret_cast<const std::uint16_t*>(index_bytes)[i]
                        : reinterpret_cast<const std::uint32_t*>(index_bytes)[i];
                    indices_out.push_back(index + vertex_base);
                }
                vertex_base += vertex_count;

                std::uint32_t magic{}, meshlet_count{};
                std::size_t meshlet_bytes{};
                if (!input.read_u32(magic) || magic != meshlet_magic ||
                    !input.read_u32(meshlet_count) || meshlet_count > max_collection_count ||
                    !checked_size(meshlet_count, serialized_meshlet_size, meshlet_bytes) ||
                    !input.skip(meshlet_bytes) ||
                    !skip_counted_bytes(input, sizeof(std::uint32_t)) ||
                    !skip_counted_bytes(input, sizeof(std::uint8_t)))
                {
                    set_error(error, "invalid packed mesh body");
                    return false;
                }
                if (!input.read_u32(magic) || magic != sdf_magic ||
                    !input.skip(sizeof(std::uint32_t) * 3 + sizeof(float) * 6) ||
                    !skip_counted_bytes(input, sizeof(std::uint16_t)) ||
                    !skip_counted_bytes(input, sizeof(std::uint8_t)) ||
                    !skip_counted_bytes(input, sizeof(std::uint16_t)))
                {
                    set_error(error, "invalid packed mesh body");
                    return false;
                }
                if (element_type & 0x10)
                {
                    if (!skip_counted_bytes(input, 8))
                    {
                        set_error(error, "invalid lightmap uv sidecar");
                        return false;
                    }
                }
                if (element_type & 0x100u) {
                    std::uint32_t bytes{};
                    if (!input.skip(8) || !input.read_u32(bytes) || !input.skip(bytes)) return false;
                }
            }
        }
        if (positions_out.empty() || indices_out.empty())
        {
            set_error(error, "scene contains no meshes");
            return false;
        }
        std::vector<ModelSurfaceMaterial> ignored;
        if (!finish_scene(input, material_count, ignored))
        {
            set_error(error, "unexpected trailing scene data");
            return false;
        }
        return true;
    }
}
