#include "AnimationPlayer.h"
#include "Entity.h"
#include "../Animation/AnimationRuntime.h"
#include "../Animation/RigProfile.h"
#include "../Animation/IK.h"
#include "Transform.h"

#include <cmath>
#include <mutex>
#include <unordered_map>

namespace prism::animation_player
{
	namespace
	{
		struct state
		{
			u64		skeleton_id{ 0 };
			u64		clip_id{ 0 };
			u32		clip_index{ 0 };
			f32		speed{ 1.f };
			f32		time{ 0.f };
			u32		playing{ 1 };
			u32		loop{ 1 };
			std::vector<f32> matrices;		// 最近一次求值（joints*16 列主序）
			u32		joint_count{ 0 };
			// 刚体层级写回（S2-T2.1）：关节序 → 绑定实体 id
			std::vector<std::pair<u32, u64>> joint_entities;
			// IK 叠算（S2-T2.1）：RigProfile 资源 + 链目标
			u64		rig_id{ 0 };
			struct ik_goal
			{
				u32		chain_index{ 0 };
				f32		target[3]{};
				f32		pole[3]{ 0.f, 1.f, 0.f };
				f32		weight{ 1.f };
				u32		active{ 1 };
			};
			std::vector<ik_goal>	ik_goals;
			// Sequence 姿态直通（S2-T2.2b）：每关节一槽；mode=0 保持 bind，
			// 1=只覆盖旋转（平移保持 bind），2=旋转+平移。rot 存欧拉度。
			std::vector<f32>	seq_rot;	// joints*3（欧拉度）
			std::vector<f32>	seq_trans;	// joints*3（米）
			std::vector<u8>		seq_mask;	// joints（0=bind 1=rot 2=rot+trans）
			// 最近一次求值（S2-T2.3 Snap/Bake/视口告警的引擎事实源）
			std::vector<f32>	last_locals;	// joints*10（局部姿态）
			std::vector<std::pair<u32, animation::ik_state>> last_ik_states;	// 链→状态
			// 整数步事件时钟（S3-B4.6 / A03）
			u64					step_index{ 0 };
			std::vector<animation::anim_event> events;
			std::vector<animation::anim_event> last_triggered_events;
		};

		std::mutex& state_mutex()
		{
			static std::mutex m;
			return m;
		}

		// entity index → 组件状态（与 Collider 的平行数组不同：动画组件数量少，
		// 用 entity_id → state 的 map 更简单，且支持 remove 后重建）
		std::unordered_map<u64, state>& states()
		{
			static std::unordered_map<u64, state> map;
			return map;
		}

		state* find(u64 entity_id)
		{
			auto it{ states().find(entity_id) };
			return it != states().end() ? &it->second : nullptr;
		}

		// 关节全局 → 绑定实体局部 TRS 写回（evaluate_and_writeback 与
		// evaluate_sequence_pose 共用；S2-T2.2b 从前者提取）。实体缺 Transform
		// 组件位时跳过（transform 数组按实体索引存放，缺失时下标会越界）。
		u32 writeback_joint_globals(state& s, u32 joint_count, const f32* globals)
		{
			u32 written{ 0 };
			for (const auto& kv : s.joint_entities)
			{
				const u32 j{ kv.first };
				if (j >= joint_count) continue;
				if (!game_entity::has_component_bit(game_entity::entity_id{ (id::id_type)kv.second },
					(u8)component_bit::Transform)) continue;
				// 关节全局 → 实体世界 TRS（实体的 InheritParentTransform 链已与
				// 骨架父链同构——机械臂模板的装配约定）
				f32 const* g{ &globals[(size_t)j * 16] };
				transform::component tc{ transform::transform_id{ (id::id_type)kv.second } };
				if (!tc.is_valid()) continue;
				// 世界 TRS 分解（列主序）：平移 [12..14]，旋转由矩阵提取，缩放取列长
				math::v3 position{ g[12], g[13], g[14] };
				const f32 sx{ std::sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]) };
				const f32 sy{ std::sqrt(g[4]*g[4] + g[5]*g[5] + g[6]*g[6]) };
				const f32 sz{ std::sqrt(g[8]*g[8] + g[9]*g[9] + g[10]*g[10]) };
				// 归一化旋转列（假设无非均匀剪切的骨架约定；保留缩放）
				f32 r00{ g[0]/sx }, r10{ g[1]/sx }, r20{ g[2]/sx };
				f32 r01{ g[4]/sy }, r11{ g[5]/sy }, r21{ g[6]/sy };
				f32 r02{ g[8]/sz }, r12{ g[9]/sz }, r22{ g[10]/sz };
				const f32 trace{ r00 + r11 + r22 };
				f32 q[4];
				if (trace > 0.f)
				{
					const f32 rr{ std::sqrt(trace + 1.f) * 2.f };
					q[0] = (r21 - r12) / rr; q[1] = (r02 - r20) / rr;
					q[2] = (r10 - r01) / rr; q[3] = 0.25f * rr;
				}
				else if (r00 > r11 && r00 > r22)
				{
					const f32 rr{ std::sqrt(1.f + r00 - r11 - r22) * 2.f };
					q[0] = 0.25f * rr; q[1] = (r01 + r10) / rr;
					q[2] = (r02 + r20) / rr; q[3] = (r21 - r12) / rr;
				}
				else if (r11 > r22)
				{
					const f32 rr{ std::sqrt(1.f + r11 - r00 - r22) * 2.f };
					q[0] = (r01 + r10) / rr; q[1] = 0.25f * rr;
					q[2] = (r12 + r21) / rr; q[3] = (r02 - r20) / rr;
				}
				else
				{
					const f32 rr{ std::sqrt(1.f + r22 - r00 - r11) * 2.f };
					q[0] = (r02 + r20) / rr; q[1] = (r12 + r21) / rr;
					q[2] = 0.25f * rr; q[3] = (r10 - r01) / rr;
				}
				const f32 qlen{ std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]) };
				if (qlen > 1e-12f) { q[0]/=qlen; q[1]/=qlen; q[2]/=qlen; q[3]/=qlen; }

				transform::component_cache cache{};
				cache.id = tc.get_id();
				cache.position = position;
				cache.rotation = math::v4{ q[0], q[1], q[2], q[3] };
				cache.scale = math::v3{ sx, sy, sz };
				cache.flags = transform::component_flags::position
					| transform::component_flags::rotation
					| transform::component_flags::scale;
				transform::update_local(cache);
				++written;
			}
			return written;
		}
	} // anonymous namespace

	component create(init_info info, game_entity::entity entity)
	{
		assert(entity.is_valid());
		const u64 key{ static_cast<u64>(static_cast<id::id_type>(entity.get_id())) };
		{
			const std::lock_guard lock{ state_mutex() };
			state s{};
			s.skeleton_id = info.skeleton_id;
			s.clip_id = info.clip_id;
			s.clip_index = info.clip_index;
			s.speed = info.speed;
			s.time = info.time;
			s.playing = info.playing;
			s.loop = info.loop;
			states()[key] = std::move(s);
		}
		return component{ animation_player_component_id{ entity.get_id() } };
	}

	void remove(component c)
	{
		assert(c.is_valid());
		const std::lock_guard lock{ state_mutex() };
		states().erase(static_cast<u64>(static_cast<id::id_type>(c.get_id())));
	}

	bool any()
	{
		const std::lock_guard lock{ state_mutex() };
		return !states().empty();
	}

	bool exists(game_entity::entity_id id)
	{
		const std::lock_guard lock{ state_mutex() };
		return find(static_cast<u64>(static_cast<id::id_type>(id))) != nullptr;
	}

	bool set_state(component c, f32 time, f32 speed, u32 playing, u32 loop)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return false;
		s->time = time;
		s->speed = speed;
		s->playing = playing;
		s->loop = loop;
		return true;
	}

	bool read_state(component c, f32* out_time, f32* out_speed, u32* out_playing, u32* out_loop)
	{
		const std::lock_guard lock{ state_mutex() };
		const state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return false;
		if (out_time) *out_time = s->time;
		if (out_speed) *out_speed = s->speed;
		if (out_playing) *out_playing = s->playing;
		if (out_loop) *out_loop = s->loop;
		return true;
	}

	bool set_references(component c, u64 skeleton_id, u64 clip_id, u32 clip_index)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return false;
		s->skeleton_id = skeleton_id;
		s->clip_id = clip_id;
		s->clip_index = clip_index;
		return true;
	}

	bool read_references(component c, u64* out_skeleton_id, u64* out_clip_id, u32* out_clip_index)
	{
		const std::lock_guard lock{ state_mutex() };
		const state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return false;
		if (out_skeleton_id) *out_skeleton_id = s->skeleton_id;
		if (out_clip_id) *out_clip_id = s->clip_id;
		if (out_clip_index) *out_clip_index = s->clip_index;
		return true;
	}

	u32 evaluate(component c, f32 time, f32* out_matrices, u32 capacity_f32)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s || !out_matrices) return 0;

		const animation::skeleton_data* skeleton{ animation::get_skeleton((id::id_type)s->skeleton_id) };
		const animation::clip_data* clip{ animation::get_clip((id::id_type)s->clip_id, s->clip_index) };
		if (!skeleton || !clip) return 0;

		const u32 joint_count{ (u32)skeleton->joints.size() };
		if (capacity_f32 < joint_count * 16) return 0;

		f32 phase{ time };
		if (s->loop) phase = wrap_time(*clip, phase);

		evaluate_skinning_matrices(*skeleton, *clip, phase, out_matrices);
		s->matrices.assign(out_matrices, out_matrices + (size_t)joint_count * 16);
		s->joint_count = joint_count;
		return joint_count;
	}

	bool bind_joint_entity(component c, u32 joint_index, u64 entity_id)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return false;
		for (auto& kv : s->joint_entities)
		{
			if (kv.first == joint_index) { kv.second = entity_id; return true; }
		}
		s->joint_entities.emplace_back(joint_index, entity_id);
		return true;
	}

	u32 joint_entity_count(component c)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		return s ? (u32)s->joint_entities.size() : 0;
	}

	u32 evaluate_and_writeback(component c, f32 time)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return 0;

		const animation::skeleton_data* skeleton{ animation::get_skeleton((id::id_type)s->skeleton_id) };
		const animation::clip_data* clip{ animation::get_clip((id::id_type)s->clip_id, s->clip_index) };
		if (!skeleton || !clip) return 0;

		const u32 joint_count{ (u32)skeleton->joints.size() };
		if (s->matrices.size() < (size_t)joint_count * 16) s->matrices.resize((size_t)joint_count * 16);

		f32 phase{ s->loop ? wrap_time(*clip, time) : time };
		animation::evaluate_skinning_matrices(*skeleton, *clip, phase, s->matrices.data());
		s->joint_count = joint_count;

		// 关节局部 TRS 提取：全局 = 父全局 · 局部（列主序），父全局可逆时
		// 局部 = 父全局⁻¹ · 关节全局。Transform::update_local 写入实体局部。
		std::vector<f32> globals((size_t)joint_count * 16);
		animation::evaluate_joint_globals(*skeleton, *clip, phase, globals.data());

		return writeback_joint_globals(*s, joint_count, globals.data());
	}

	bool set_rig_profile(component c, u64 rig_id)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return false;
		s->rig_id = rig_id;
		return true;
	}

	u32 resolve_joint_index(component c, const char* name)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s || !name) return animation::invalid_joint;
		const animation::skeleton_data* skeleton{ animation::get_skeleton((id::id_type)s->skeleton_id) };
		if (!skeleton) return animation::invalid_joint;
		// 语义别名优先（契约：别名是 Sequence/LLM 的唯一引用通道）
		if (s->rig_id)
		{
			const animation::rig_profile* rig{ animation::get_rig_profile((id::id_type)s->rig_id) };
			if (rig)
			{
				for (const auto& [alias, idx] : rig->semantic_joints)
					if (alias == name) return idx;
			}
		}
		// 未挂 rig / 别名未命中：骨架骨名精确匹配（未配 RigProfile 的实体
		// 只能用原始骨名的 FK 轨道——契约 §4）
		return animation::find_joint_by_name(*skeleton, name);
	}

	u32 resolve_chain_index(component c, const char* name)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s || !name || !s->rig_id) return animation::invalid_joint;
		const animation::rig_profile* rig{ animation::get_rig_profile((id::id_type)s->rig_id) };
		if (!rig) return animation::invalid_joint;
		for (u32 i{ 0 }; i < rig->ik_chains.size(); ++i)
		{
			if (strcmp(rig->ik_chains[i].name, name) == 0) return i;
		}
		return animation::invalid_joint;
	}

	// 最近一次求值的 IK 链状态（S2-T2.3 视口告警/Snap 的事实源）。
	// 返回 (u32)ik_state；链未求解/无组件返回 invalid_joint。
	u32 last_ik_state(component c, u32 chain_index)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return animation::invalid_joint;
		for (const auto& [ci, st] : s->last_ik_states)
			if (ci == chain_index) return static_cast<u32>(st);
		return animation::invalid_joint;
	}

	// 最近一次求值的关节局部姿态（欧拉度 + 米）。Snap/Bake 把求解结果
	// 回写 F-Curve 键的引擎事实源。
	bool last_joint_local_pose(component c, u32 joint_index,
		f32* out_euler_deg, f32* out_translation)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return false;
		const size_t joint_count{ s->last_locals.size() / 10 };
		if (joint_index >= joint_count) return false;
		animation::quat_to_euler_deg(&s->last_locals[(size_t)joint_index * 10 + 3], out_euler_deg);
		for (u32 k{ 0 }; k < 3; ++k)
			out_translation[k] = s->last_locals[(size_t)joint_index * 10 + k];
		return true;
	}

	bool set_ik_target(component c, u32 chain_index, const f32 target[3],
		const f32 pole[3], f32 weight, u32 active)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return false;
		for (auto& g : s->ik_goals)
		{
			if (g.chain_index == chain_index)
			{
				memcpy(g.target, target, sizeof(f32) * 3);
				memcpy(g.pole, pole, sizeof(f32) * 3);
				g.weight = weight;
				g.active = active;
				return true;
			}
		}
		state::ik_goal g{};
		g.chain_index = chain_index;
		memcpy(g.target, target, sizeof(f32) * 3);
		memcpy(g.pole, pole, sizeof(f32) * 3);
		g.weight = weight;
		g.active = active;
		s->ik_goals.emplace_back(g);
		return true;
	}

	u32 ik_target_count(component c)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		return s ? (u32)s->ik_goals.size() : 0;
	}

	u32 evaluate_with_ik(component c, f32 time)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return 0;

		const animation::skeleton_data* skeleton{ animation::get_skeleton((id::id_type)s->skeleton_id) };
		const animation::clip_data* clip{ animation::get_clip((id::id_type)s->clip_id, s->clip_index) };
		const animation::rig_profile* rig{ s->rig_id ? animation::get_rig_profile((id::id_type)s->rig_id) : nullptr };
		if (!skeleton || !clip || !rig) return 0;

		const u32 joint_count{ (u32)skeleton->joints.size() };
		if (s->matrices.size() < (size_t)joint_count * 16) s->matrices.resize((size_t)joint_count * 16);
		std::vector<f32> locals((size_t)joint_count * 10);

		f32 phase{ s->loop ? animation::wrap_time(*clip, time) : time };
		animation::evaluate_fk_locals(*skeleton, *clip, phase, locals.data());

		s->last_ik_states.clear();
		for (const auto& goal : s->ik_goals)
		{
			if (!goal.active || goal.weight <= 0.f) continue;
			if (goal.chain_index >= rig->ik_chains.size()) continue;
			animation::ik_chain chain{};
			if (!animation::build_chain(*rig, goal.chain_index, chain)) continue;
			animation::ik_solve_input in{};
			in.skeleton = skeleton;
			in.locals = locals.data();
			in.chain = &chain;
			memcpy(in.target, goal.target, sizeof(in.target));
			memcpy(in.pole, goal.pole, sizeof(in.pole));
			in.weight = goal.weight;
			animation::ik_state st{ animation::ik_state::reached };
			switch (chain.solver)
			{
			case 0: st = animation::solve_two_bone_ik(in); break;
			case 1: st = animation::solve_fabrik_ik(in); break;
			case 2: st = animation::solve_ccd_ik(in); break;
			}
			s->last_ik_states.emplace_back(goal.chain_index, st);
		}

		animation::compute_skinning_from_locals(*skeleton, locals.data(), s->matrices.data());
		s->joint_count = joint_count;
		s->last_locals = locals;
		return joint_count;
	}

	// ---- Sequence 姿态直通（S2-T2.2b）--------------------------------

	bool set_sequence_joint_pose(component c, u32 joint_index,
		const f32 rotation_euler_deg[3], const f32 translation[3],
		u32 update_translation)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return false;
		const animation::skeleton_data* skeleton{ animation::get_skeleton((id::id_type)s->skeleton_id) };
		if (!skeleton) return false;
		const u32 joint_count{ (u32)skeleton->joints.size() };
		if (joint_index >= joint_count) return false;
		if (s->seq_rot.size() < (size_t)joint_count * 3)
		{
			s->seq_rot.assign((size_t)joint_count * 3, 0.f);
			s->seq_trans.assign((size_t)joint_count * 3, 0.f);
			s->seq_mask.assign(joint_count, 0);
		}
		for (u32 k{ 0 }; k < 3; ++k)
		{
			s->seq_rot[(size_t)joint_index * 3 + k] = rotation_euler_deg[k];
			s->seq_trans[(size_t)joint_index * 3 + k] = translation[k];
		}
		s->seq_mask[joint_index] = update_translation ? 2 : 1;
		return true;
	}

	void clear_sequence_poses(component c)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return;
		s->seq_rot.clear();
		s->seq_trans.clear();
		s->seq_mask.clear();
	}

	u32 sequence_pose_count(component c)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return 0;
		u32 count{ 0 };
		for (u8 m : s->seq_mask) count += m ? 1u : 0u;
		return count;
	}

	u32 evaluate_sequence_pose(component c, u32 writeback)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s) return 0;

		const animation::skeleton_data* skeleton{ animation::get_skeleton((id::id_type)s->skeleton_id) };
		if (!skeleton) return 0;
		const u32 joint_count{ (u32)skeleton->joints.size() };
		if (s->matrices.size() < (size_t)joint_count * 16) s->matrices.resize((size_t)joint_count * 16);
		std::vector<f32> locals((size_t)joint_count * 10);

		// 默认 = bind 姿态（未覆盖关节保持骨架绑定 TRS）
		for (u32 j{ 0 }; j < joint_count; ++j)
		{
			const auto& joint{ skeleton->joints[j] };
			for (u32 k{ 0 }; k < 3; ++k) locals[j * 10 + k] = joint.bind_translation[k];
			for (u32 k{ 0 }; k < 4; ++k) locals[j * 10 + 3 + k] = joint.bind_rotation[k];
			locals[j * 10 + 7] = locals[j * 10 + 8] = locals[j * 10 + 9] = 1.f;
		}
		// pose 槽覆盖（mode：1=只旋转——平移保持 bind；2=旋转+平移）
		for (u32 j{ 0 }; j < joint_count && j < s->seq_mask.size(); ++j)
		{
			const u8 mode{ s->seq_mask[j] };
			if (!mode) continue;
			animation::quat_from_euler_deg(&s->seq_rot[(size_t)j * 3], &locals[j * 10 + 3]);
			if (mode >= 2)
				for (u32 k{ 0 }; k < 3; ++k) locals[j * 10 + k] = s->seq_trans[(size_t)j * 3 + k];
		}

		// IK 叠算（需 RigProfile；语义同 evaluate_with_ik）
		const animation::rig_profile* rig{ s->rig_id ? animation::get_rig_profile((id::id_type)s->rig_id) : nullptr };
		if (rig)
		{
			s->last_ik_states.clear();
			for (const auto& goal : s->ik_goals)
			{
				if (!goal.active || goal.weight <= 0.f) continue;
				if (goal.chain_index >= rig->ik_chains.size()) continue;
				animation::ik_chain chain{};
				if (!animation::build_chain(*rig, goal.chain_index, chain)) continue;
				animation::ik_solve_input in{};
				in.skeleton = skeleton;
				in.locals = locals.data();
				in.chain = &chain;
				memcpy(in.target, goal.target, sizeof(in.target));
				memcpy(in.pole, goal.pole, sizeof(in.pole));
				in.weight = goal.weight;
				animation::ik_state st{ animation::ik_state::reached };
				switch (chain.solver)
				{
				case 0: st = animation::solve_two_bone_ik(in); break;
				case 1: st = animation::solve_fabrik_ik(in); break;
				case 2: st = animation::solve_ccd_ik(in); break;
				}
				s->last_ik_states.emplace_back(goal.chain_index, st);
			}
		}

		animation::compute_skinning_from_locals(*skeleton, locals.data(), s->matrices.data());
		s->joint_count = joint_count;
		s->last_locals = locals;

		if (!writeback) return joint_count;
		std::vector<f32> globals((size_t)joint_count * 16);
		animation::compute_globals_from_locals(*skeleton, locals.data(), globals.data());
		return writeback_joint_globals(*s, joint_count, globals.data());
	}

	u32 tick(f32 step_seconds)
	{
		const std::lock_guard lock{ state_mutex() };
		u32 active{ 0 };
		for (auto& kv : states())
		{
			state& s{ kv.second };
			s.last_triggered_events.clear();
			if (s.playing)
			{
				const f32 prev_time{ s.time };
				s.time += step_seconds * s.speed;
				++s.step_index;
				if (!s.events.empty())
				{
					const animation::clip_data* clip{ animation::get_clip((id::id_type)s.clip_id, s.clip_index) };
					if (clip && clip->duration > 0.f)
					{
						const f32 prev_phase{ s.loop ? animation::wrap_time(*clip, prev_time) : prev_time };
						const f32 curr_phase{ s.loop ? animation::wrap_time(*clip, s.time) : s.time };
						std::vector<u32> hit_indices;
						animation::collect_triggered_events(s.events, prev_phase, curr_phase,
							clip->duration, s.loop != 0, hit_indices);
						for (u32 idx : hit_indices)
						{
							if (idx < s.events.size()) s.last_triggered_events.push_back(s.events[idx]);
						}
					}
				}
				++active;
			}
		}
		return active;
	}

	u32 evaluate_all_writebacks()
	{
		const std::lock_guard lock{ state_mutex() };
		u32 written{ 0 };
		for (auto& kv : states())
		{
			state& s{ kv.second };
			if (s.joint_entities.empty()) continue;
			const animation::skeleton_data* skeleton{ animation::get_skeleton((id::id_type)s.skeleton_id) };
			const animation::clip_data* clip{ animation::get_clip((id::id_type)s.clip_id, s.clip_index) };
			if (!skeleton || !clip) continue;
			const u32 joint_count{ (u32)skeleton->joints.size() };
			if (s.matrices.size() < (size_t)joint_count * 16) s.matrices.resize((size_t)joint_count * 16);
			std::vector<f32> locals((size_t)joint_count * 10);
			std::vector<f32> globals((size_t)joint_count * 16);
			f32 phase{ s.loop ? wrap_time(*clip, s.time) : s.time };
			animation::evaluate_fk_locals(*skeleton, *clip, phase, locals.data());
			animation::compute_globals_from_locals(*skeleton, locals.data(), globals.data());
			for (const auto& je : s.joint_entities)
			{
				if (je.first >= joint_count) continue;
				const f32* g{ &globals[(size_t)je.first * 16] };
				transform::component tc{ transform::transform_id{ (id::id_type)je.second } };
				if (!tc.is_valid()) continue;
				const f32 sx{ std::sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]) };
				const f32 sy{ std::sqrt(g[4]*g[4] + g[5]*g[5] + g[6]*g[6]) };
				const f32 sz{ std::sqrt(g[8]*g[8] + g[9]*g[9] + g[10]*g[10]) };
				if (sx < 1e-12f || sy < 1e-12f || sz < 1e-12f) continue;
				f32 r00{ g[0]/sx }, r10{ g[1]/sx }, r20{ g[2]/sx };
				f32 r01{ g[4]/sy }, r11{ g[5]/sy }, r21{ g[6]/sy };
				f32 r02{ g[8]/sz }, r12{ g[9]/sz }, r22{ g[10]/sz };
				const f32 trace{ r00 + r11 + r22 };
				f32 q[4];
				if (trace > 0.f)
				{
					const f32 rr{ std::sqrt(trace + 1.f) * 2.f };
					q[0] = (r21 - r12) / rr; q[1] = (r02 - r20) / rr;
					q[2] = (r10 - r01) / rr; q[3] = 0.25f * rr;
				}
				else if (r00 > r11 && r00 > r22)
				{
					const f32 rr{ std::sqrt(1.f + r00 - r11 - r22) * 2.f };
					q[0] = 0.25f * rr; q[1] = (r01 + r10) / rr;
					q[2] = (r02 + r20) / rr; q[3] = (r21 - r12) / rr;
				}
				else if (r11 > r22)
				{
					const f32 rr{ std::sqrt(1.f + r11 - r00 - r22) * 2.f };
					q[0] = (r01 + r10) / rr; q[1] = 0.25f * rr;
					q[2] = (r12 + r21) / rr; q[3] = (r02 - r20) / rr;
				}
				else
				{
					const f32 rr{ std::sqrt(1.f + r22 - r00 - r11) * 2.f };
					q[0] = (r02 + r20) / rr; q[1] = (r12 + r21) / rr;
					q[2] = 0.25f * rr; q[3] = (r10 - r01) / rr;
				}
				const f32 qlen{ std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]) };
				if (qlen > 1e-12f) { q[0]/=qlen; q[1]/=qlen; q[2]/=qlen; q[3]/=qlen; }
				transform::component_cache cache{};
				cache.id = transform::transform_id{ (id::id_type)je.second };
				cache.position = math::v3{ g[12], g[13], g[14] };
				cache.rotation = math::v4{ q[0], q[1], q[2], q[3] };
				cache.scale = math::v3{ sx, sy, sz };
				cache.flags = transform::component_flags::position
					| transform::component_flags::rotation
					| transform::component_flags::scale;
				transform::update_local(cache);
				++written;
			}
		}
		return written;
	}

	u32 cached_matrices(component c, const f32** out_matrices)
	{
		const std::lock_guard lock{ state_mutex() };
		const state* s{ find(static_cast<u64>(static_cast<id::id_type>(c.get_id()))) };
		if (!s || !out_matrices) return 0;
		*out_matrices = s->matrices.data();
		return (u32)s->matrices.size();
	}
} // namespace prism::animation_player

// EngineAPI component 类的方法实现（委托到 namespace 自由函数）
namespace prism::animation_player
{
	bool component::set_state(f32 time, f32 speed, u32 playing, u32 loop)
	{
		return prism::animation_player::set_state(*this, time, speed, playing, loop);
	}

	bool component::read_state(f32* out_time, f32* out_speed, u32* out_playing, u32* out_loop) const
	{
		// const 语义：read 走同一路径（状态锁内只读）
		return prism::animation_player::read_state(const_cast<component&>(*this), out_time, out_speed, out_playing, out_loop);
	}

	bool component::set_references(u64 skeleton_id, u64 clip_id, u32 clip_index)
	{
		return prism::animation_player::set_references(*this, skeleton_id, clip_id, clip_index);
	}

	bool component::read_references(u64* out_skeleton_id, u64* out_clip_id, u32* out_clip_index) const
	{
		return prism::animation_player::read_references(const_cast<component&>(*this), out_skeleton_id, out_clip_id, out_clip_index);
	}

	u32 component::cached_matrices(const f32** out_matrices) const
	{
		return prism::animation_player::cached_matrices(const_cast<component&>(*this), out_matrices);
	}

	bool component::set_rig_profile(u64 rig_id)
	{
		return prism::animation_player::set_rig_profile(*this, rig_id);
	}

	bool component::set_ik_target(u32 chain_index, const f32 target[3], const f32 pole[3],
		f32 weight, u32 active)
	{
		return prism::animation_player::set_ik_target(*this, chain_index, target, pole, weight, active);
	}

	u32 component::ik_target_count() const
	{
		return prism::animation_player::ik_target_count(const_cast<component&>(*this));
	}

	u32 component::evaluate_with_ik(f32 time)
	{
		return prism::animation_player::evaluate_with_ik(*this, time);
	}

	bool set_events(component c, const animation::anim_event* events, u32 count)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(c.get_id()) };
		if (!s) return false;
		s->events.clear();
		s->last_triggered_events.clear();
		if (events && count > 0)
		{
			s->events.assign(events, events + count);
		}
		return true;
	}

	u32 read_triggered_events(component c, animation::anim_event* out_events, u32 capacity)
	{
		const std::lock_guard lock{ state_mutex() };
		const state* s{ find(c.get_id()) };
		if (!s) return 0;
		const u32 total{ static_cast<u32>(s->last_triggered_events.size()) };
		if (out_events && capacity > 0)
		{
			const u32 n{ total < capacity ? total : capacity };
			for (u32 i = 0; i < n; ++i) out_events[i] = s->last_triggered_events[i];
		}
		return total;
	}

	u64 step_index(component c)
	{
		const std::lock_guard lock{ state_mutex() };
		const state* s{ find(c.get_id()) };
		return s ? s->step_index : 0;
	}

	bool capture_snapshot(u64 entity_id, player_snapshot& out)
	{
		const std::lock_guard lock{ state_mutex() };
		const state* s{ find(entity_id) };
		if (!s) return false;
		out = player_snapshot{};
		out.clip_index = s->clip_index;
		out.speed = s->speed;
		out.time = s->time;
		out.playing = s->playing;
		out.loop = s->loop;
		out.step_index = s->step_index;
		out.ik_goals.reserve(s->ik_goals.size());
		for (const auto& g : s->ik_goals)
		{
			ik_goal_snapshot gs{};
			gs.chain_index = g.chain_index;
			for (int k = 0; k < 3; ++k) { gs.target[k] = g.target[k]; gs.pole[k] = g.pole[k]; }
			gs.weight = g.weight;
			gs.active = g.active;
			out.ik_goals.push_back(gs);
		}
		return true;
	}

	bool restore_snapshot(u64 entity_id, const player_snapshot& in)
	{
		const std::lock_guard lock{ state_mutex() };
		state* s{ find(entity_id) };
		if (!s) return false;
		s->clip_index = in.clip_index;
		s->speed = in.speed;
		s->time = in.time;
		s->playing = in.playing;
		s->loop = in.loop;
		s->step_index = in.step_index;
		s->last_triggered_events.clear();
		s->ik_goals.clear();
		s->ik_goals.reserve(in.ik_goals.size());
		for (const auto& gs : in.ik_goals)
		{
			state::ik_goal g{};
			g.chain_index = gs.chain_index;
			for (int k = 0; k < 3; ++k) { g.target[k] = gs.target[k]; g.pole[k] = gs.pole[k]; }
			g.weight = gs.weight;
			g.active = gs.active;
			s->ik_goals.push_back(g);
		}
		return true;
	}
} // namespace prism::animation_player
