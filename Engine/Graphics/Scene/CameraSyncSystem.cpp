// === Phase 3: ECS Camera → RenderView 同步层 ===
// 把 entity 上挂的 Camera 组件每帧同步到 RenderView 的 view/projection 矩阵，
// 让 StandardRenderPipeline 能拿到 ECS 驱动的相机数据。
//
// 设计选择（与 LightSyncSystem 一致）：
//   - 独立同步系统，不在 component::create 里调 graphics::create_camera。
//   - Camera 组件的 view()/projection() 目前返回 identity（stub）；本系统从原始参数
//     (fov/aspect/near/far/projection_type) + Transform world matrix 现场构造矩阵。
//   - "Main camera" = 第一个 alive 的 Camera entity（按 entity_index 升序）。
//     如果场景里没有 Camera entity，本函数 no-op，RenderView 保留上游矩阵。

#include "CameraSyncSystem.h"
#include "../RenderView.h"
#include "Components/Entity.h"
#include "Components/Transform.h"
#include "Components/Camera.h"
#include "Components/ComponentTraits.h"
#include "EngineAPI/GameEntity.h"
#include "EngineAPI/CameraComponent.h"
#include "Graphics/RHI/Core/RHIMath.h"

namespace prism::graphics::scene_sync {

id::id_type SyncCamerasFromECS(RenderView& view, id::id_type preferred_entity_id) {
    const u64 count = game_entity::entity_count();
    const component_mask camera_mask = bit_mask(component_bit::Camera);

    auto apply_camera = [&](game_entity::entity_id eid) -> bool {
        if (!game_entity::is_alive(eid)) return false;
        if ((game_entity::get_component_mask(eid) & camera_mask) == 0) return false;

        prism::camera::component cc{
            prism::camera::camera_component_id{ static_cast<id::id_type>(eid) }
        };
        if (!cc.is_valid()) return false;

        math::m4x4 world, inv_world_unused;
        transform::get_transform_matrices(eid, world, inv_world_unused);
        const math::m4x4 view_matrix = rhi::math::Inverse(world);

        math::m4x4 proj_matrix;
        if (cc.projection_type() == graphics::camera::perspective) {
            proj_matrix = rhi::math::MatrixPerspective(cc.field_of_view(),
                                                       cc.aspect_ratio(),
                                                       cc.near_z(),
                                                       cc.far_z());
        } else {
            proj_matrix = math::createOrthographicLH(cc.view_width(),
                                                      cc.view_height(),
                                                      cc.near_z(),
                                                      cc.far_z());
        }
        view.SetViewMatrix(view_matrix);
        view.SetProjectionMatrix(proj_matrix);
        return true;
    };

    if (id::is_valid(preferred_entity_id) &&
        apply_camera(game_entity::entity_id{preferred_entity_id})) {
        return preferred_entity_id;
    }

    // Fall back to the first live camera in entity index order.
    for (u64 i = 0; i < count; ++i) {
        const auto eid = game_entity::entity_id_from_index(static_cast<u32>(i));
        if (apply_camera(eid)) return static_cast<id::id_type>(eid);
    }
    return id::invalid_id;
}

} // namespace prism::graphics::scene_sync
