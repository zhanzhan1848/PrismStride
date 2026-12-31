#pragma once

#include "../RHI/Core/RHIMeshAsset.h"
#include <vector>
#include <filesystem>

namespace prism::graphics::nanite {

// PDG1 uses the offline ClusterDag wire records. Each file is scoped to one
// immutable single-material asset. It never replaces the primary mesh.
struct StaticDagFile {
    struct Child {
        float lod_center[3], lod_radius;
        float box_center[3], max_parent_lod_error;
        float box_extent[3];
        u32 child_ref;
    };
    struct Node { Child children[4]; };
    struct Group {
        float lod_center[3], lod_radius, simplified_error;
        u32 depth, first_cluster, cluster_count;
    };
    struct Cluster {
        u32 vertex_offset, triangle_offset, vertex_count, triangle_count;
        // material_slot is the original local MSHL anchor for each ordered
        // leaf, or UINT32_MAX for parents. Material comes from the owner.
        u32 group_id, refined_group_id, material_slot, flags;
        float bounds_center[3], bounds_radius;
        float cone_apex[3], cone_cutoff, cone_axis[3];
        u32 page_hint;
    };
    static_assert(sizeof(Child) == 48 && sizeof(Node) == 192);
    static_assert(sizeof(Group) == 32 && sizeof(Cluster) == 80);

    std::vector<Node> nodes;
    std::vector<Group> groups;
    std::vector<Cluster> clusters;
    std::vector<u32> vertices;
    std::vector<u8> triangles;

    // Keep the validated payload location, not an open file per scene asset.
    std::filesystem::path payload;
    std::streamoff payloadOffset{};

    // Failure clears all tables. No partial hierarchy is published.
    bool Load(const char* directory, const rhi::RHIMeshAsset& mesh, bool locatePayload = false);
};

} // namespace prism::graphics::nanite
