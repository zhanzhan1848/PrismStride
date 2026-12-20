#pragma once

#include "Components/ComponentsCommon.h"

namespace prism::animation_player {

DEFINE_TYPED_ID(animation_player_component_id);

class component final
{
public:
    constexpr explicit component(animation_player_component_id id) : _id{ id } {}
    constexpr component() : _id{ id::invalid_id } {}
    [[nodiscard]] constexpr animation_player_component_id get_id() const { return _id; }
    [[nodiscard]] constexpr bool is_valid() const { return id::is_valid(_id); }

    bool set_state(f32 time, f32 speed, u32 playing, u32 loop);
    bool read_state(f32* out_time, f32* out_speed, u32* out_playing, u32* out_loop) const;
    bool set_references(u64 skeleton_id, u64 clip_id, u32 clip_index);
    bool read_references(u64* out_skeleton_id, u64* out_clip_id, u32* out_clip_index) const;

    // 蒙皮矩阵缓存（joints*16 列主序；tick/evaluate 后有效）。
    u32 cached_matrices(const f32** out_matrices) const;

    // ---- IK 叠算（S2-T2.1）----
    bool set_rig_profile(u64 rig_id);
    bool set_ik_target(u32 chain_index, const f32 target[3], const f32 pole[3],
        f32 weight, u32 active);
    u32 ik_target_count() const;
    u32 evaluate_with_ik(f32 time);

private:
    animation_player_component_id _id;
};

} // namespace prism::animation_player
