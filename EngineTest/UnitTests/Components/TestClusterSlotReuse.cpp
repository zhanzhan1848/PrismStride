// Repeated mesh revisions cross both the original 1024-slot cache and the
// entity free-list delay before IDs acquire a non-zero generation.
#include "Components/Cluster.h"
#include "Components/Entity.h"
#include <cstdio>
#include <vector>

int main() {
    using namespace prism;
    std::vector<cluster::component> retired;
    cluster::init_info info{};
    info.geometry_content_id = 17;
    const auto count = id::min_deleted_elements + 32;
    for (u32 i = 0; i < count; ++i) {
        auto entity = game_entity::create();
        retired.push_back(cluster::create(info, entity));
    }
    for (auto c : retired) {
        if (!cluster::get(c) || cluster::get(c)->id != c) return 1;
        cluster::remove(c);
        game_entity::remove(game_entity::entity_id{c});
    }
    auto entity = game_entity::create();
    auto current = cluster::create(info, entity);
    auto stale = retired.at(id::index(current));
    if (current == stale || cluster::get(stale)) return 2;
    cluster::remove(stale);
    if (!cluster::get(current) || cluster::get(current)->geometry_content_id != info.geometry_content_id)
        return 3;
    cluster::remove(current);
    game_entity::remove(entity.get_id());
    std::puts("Cluster cache growth and generation reuse passed");
    return 0;
}
