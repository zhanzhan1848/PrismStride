#pragma once

#include "ComponentsCommon.h"
#include "../EngineAPI/AnimationPlayerComponent.h"
#include "../Animation/AnimLayer.h"
#include <vector>

// character-animation S1：实体动画播放组件（骨架 + clip 引用与播放状态）。
// 求值共用 Engine/Animation 的确定性 FK（编辑器预览 / Player / --headless 同一
// 代码路径）；tick 由宿主固定逻辑步驱动（RuntimeClock::StepSeconds）。
//
// skeleton_id / clip_id 为 content 资源 id（asset_type::skeleton / animation，
// 经 EngineDLL AnimationAPI 或 create_resource 创建）。clip_index 指向动画
// 容器内的第 N 个 clip。

namespace prism::animation_player
{
	struct init_info
	{
		u64						skeleton_id{ 0 };
		u64						clip_id{ 0 };
		u32						clip_index{ 0 };
		f32						speed{ 1.f };
		f32						time{ 0.f };
		u32						playing{ 1 };
		u32						loop{ 1 };
	};

	// 组件生命周期（与 Collider/RigidBody 同款：entity-index 平行数组）。
	component create(init_info info, game_entity::entity entity);
	void remove(component c);
	bool exists(game_entity::entity_id id);
	bool any();

	// 状态读写（EngineDLL AnimationAPI 的落点）。
	bool set_state(component c, f32 time, f32 speed, u32 playing, u32 loop);
	bool read_state(component c, f32* out_time, f32* out_speed, u32* out_playing, u32* out_loop);
	bool set_references(component c, u64 skeleton_id, u64 clip_id, u32 clip_index);
	bool read_references(component c, u64* out_skeleton_id, u64* out_clip_id, u32* out_clip_index);

	// 求值：把实体当前相位的蒙皮矩阵写入 out（joint_count*16 列主序）。
	// 返回 joint_count（实体无组件/资源缺失返回 0）。time 由调用方给（tick 后
	// 的相位）——保持求值纯函数化，跨帧率可复现。
	u32 evaluate(component c, f32 time, f32* out_matrices, u32 capacity_f32);

	// 所有活动播放器推进一个逻辑步（time += step*speed；循环相位在求值端 wrap）。
	// 返回活动组件数。宿主（Player PipelineTick / 编辑器预览）每步调用一次。
	u32 tick(f32 step_seconds);

	// ---- 刚体层级写回（S2-T2.1；机械臂模板：每关节一个实体，父子链）----
	// 绑定关节 → 实体（entity_id 为 game_entity id）。写回 = 把求值后的关节
	// 局部 TRS（父空间）经 Transform::update_local 写入绑定实体的局部变换
	// （InheritParentTransform 世界累乘沿用引擎既有路径；物理 step 之前）。
	bool bind_joint_entity(component c, u32 joint_index, u64 entity_id);
	u32 joint_entity_count(component c);

	// 求值并把关节局部 TRS 写回绑定的实体 Transform（有绑定的关节才写）。
	// time 为调用方给的相位；返回写回的关节数。
	u32 evaluate_and_writeback(component c, f32 time);

	// ---- IK 叠算（S2-T2.1）----
	// 挂 RigProfile（.prig.json 资源 id，RigProfile 解析注册）。
	bool set_rig_profile(component c, u64 rig_id);
	// 设置链的 IK 目标（世界系）+ 极向量 + 权重；active=0 时该链回 FK。
	bool set_ik_target(component c, u32 chain_index, const f32 target[3],
		const f32 pole[3], f32 weight, u32 active);
	u32 ik_target_count(component c);

	// ---- 名字解析（S2-T2.2 Sequence 轨道引用通道；未命中返回 invalid_joint）----
	// 关节名：RigProfile 语义别名优先（挂了 rig 时），回退骨架骨名精确匹配。
	u32 resolve_joint_index(component c, const char* name);
	// IK 链名 → RigProfile ikChains 序（未挂 rig / 未命中 → invalid_joint）。
	u32 resolve_chain_index(component c, const char* name);

	// ---- 最近一次求值（S2-T2.3 Snap/Bake/视口告警的引擎事实源）----
	// IK 链状态（(u32)ik_state：0=reached 1=clamped 2=unreachable 3=invalid）。
	// 链未求解/无组件返回 invalid_joint。
	u32 last_ik_state(component c, u32 chain_index);
	// 关节局部姿态（欧拉度 + 米；来自最近一次 evaluate 的 locals 缓存）。
	bool last_joint_local_pose(component c, u32 joint_index,
		f32* out_euler_deg, f32* out_translation);

	// 求值（FK → IK 叠算）并把蒙皮矩阵缓存；返回 joint_count。
	u32 evaluate_with_ik(component c, f32 time);

	// ---- Sequence 姿态直通（S2-T2.2b；编辑器 Sequence FK/IK 轨的应用端）----
	// 直写单关节局部姿态（绕过 clip 采样；每关节一槽，未覆盖关节保持 bind）。
	// rotation_euler_deg 为度（引擎欧拉契约，内部经 quat_from_euler_deg）。
	// update_translation=0 时该槽只覆盖旋转（平移保持 bind——FK 轨道键的
	// 常见形态，避免旋转键把骨长清零）；=1 时同时覆盖平移。重复设置即覆盖。
	bool set_sequence_joint_pose(component c, u32 joint_index,
		const f32 rotation_euler_deg[3], const f32 translation[3],
		u32 update_translation);
	void clear_sequence_poses(component c);
	u32 sequence_pose_count(component c);
	// 求值：pose 槽 → locals（未覆盖=bind）→ IK 叠算（需 RigProfile，语义同
	// evaluate_with_ik）→ 蒙皮矩阵缓存；writeback=1 时按 evaluate_and_writeback
	// 同款把关节全局写回绑定实体。返回 joint_count（无组件/无骨架返回 0）。
	// 无 time 参数——Sequence 是关键帧直通，相位由编辑器逐帧下发。
	u32 evaluate_sequence_pose(component c, u32 writeback);

	// 全局：所有有刚体绑定的播放器做求值+写回（PipelineTick 每步一次）。
	u32 evaluate_all_writebacks();

	// 蒙皮矩阵缓存（最近一次 tick/evaluate 的结果；GPU Compute Skinning 上传源）。
	// 返回矩阵 f32 数量（joints*16），无组件返回 0。
	u32 cached_matrices(component c, const f32** out_matrices);

	// ---- 整数步事件时钟与 WorldSession 状态快照（S3-B4.6 / A03）----
	struct ik_goal_snapshot
	{
		u32 chain_index{ 0 };
		f32 target[3]{};
		f32 pole[3]{ 0.f, 1.f, 0.f };
		f32 weight{ 1.f };
		u32 active{ 1 };
	};

	struct player_snapshot
	{
		u32 clip_index{ 0 };
		f32 speed{ 1.f };
		f32 time{ 0.f };
		u32 playing{ 1 };
		u32 loop{ 1 };
		u64 step_index{ 0 };
		std::vector<ik_goal_snapshot> ik_goals;
	};

	bool set_events(component c, const animation::anim_event* events, u32 count);
	u32 read_triggered_events(component c, animation::anim_event* out_events, u32 capacity);
	u64 step_index(component c);

	bool capture_snapshot(u64 entity_id, player_snapshot& out);
	bool restore_snapshot(u64 entity_id, const player_snapshot& in);
} // namespace prism::animation_player
