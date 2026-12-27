#pragma once
#include "ComponentsCommon.h"

namespace prism::transform {

	struct init_info
	{
		f32 position[3]{};
		f32 rotation[4]{};
		f32 scale[3]{1.f, 1.f, 1.f};
	};

	struct component_flags
	{
		enum flags : u32
		{
			rotation = 0x01,
			orientation = 0x02,
			position = 0x04,
			scale = 0x08,

			all = rotation | orientation | position | scale
		};
	};

	struct component_cache
	{
		math::v4			rotation;
		math::v3			orientation;
		math::v3			position;
		math::v3			scale;
		transform_id		id;
		u32					flags;
	};

	component create(init_info info, game_entity::entity entity);
	void remove(component c);
	void get_transform_matrices(const game_entity::entity_id id, math::m4x4& world, math::m4x4& inverse_world);
	void get_updated_components_flags(const game_entity::entity_id *const ids, u32 count, u8 *const flags);
	bool set_parent(game_entity::entity_id child, game_entity::entity_id parent, bool keep_world);
	// Optional notification during the existing parent-first invalidation walk.
	// Receives a live slot index. The observer must not mutate the hierarchy.
	using pose_observer = void (*)(u32 index);
	void update_local(const component_cache& cache, pose_observer on_changed = nullptr);
	bool read_local_trs(component c, math::v3& position, math::v4& rotation, math::v3& scale);
	bool participates_in_hierarchy(component c);
	u32 hierarchy_depth(component c);
	void update(const component_cache *const cache, u32 count);
	void set_position(component c, const math::v3& position);
	void set_orientation(component c, const math::v3& orientation);
}
