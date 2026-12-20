#pragma once

#include "CommonHeaders.h"
#include "AnimationRuntime.h"

#include <vector>

// character-animation S2（2026-12-07）：确定性 IK 求解器。
// 契约：Docs/reports/production/character-animation/S2/scope-and-contracts.md
//
// 求解器作用于 FK 采样后的局部姿态缓冲（每关节 T3 R4 S3 = locals[j*10..]，
// 与 AnimationRuntime::evaluate_skinning_matrices 的内部布局一致），写回同一
// 缓冲；骨架 bind 数据只读。全部实现为纯函数：同输入逐位可复现，固定逻辑步
// 跨帧率一致。不可达 → 伸展到极限 + unreachable 状态；奇异 → 极向量正交化
// 回退；绝不产生 NaN（A02）。

namespace prism::animation
{
	constexpr u32 ik_max_iterations{ 16 };
	constexpr f32 ik_position_tolerance{ 1e-4f };	// 米
	constexpr f32 ik_ccd_max_step_rad{ 0.35f };	// CCD 单关节单步角阻尼

	struct ik_limit
	{
		enum type : u32 { none = 0, hinge1dof = 1 };
		u32		kind{ none };
		f32		axis[3]{ 0.f, 0.f, 1.f };	// 关节局部系单位向量
		f32		min_deg{ -180.f };
		f32		max_deg{ 180.f };
	};

	struct ik_chain
	{
		std::vector<u32>	joints;		// 骨架关节序，根 → 末端；twoBone 须恰 3（root/mid/tip）
		std::vector<ik_limit>	limits;	// joints.size()-1 项；空 = 不限
		u32					solver{ 0 };	// 0=twoBone 1=fabrik 2=ccd
	};

	enum class ik_state : u32 { reached = 0, clamped = 1, unreachable = 2, invalid = 3 };

	struct ik_solve_input
	{
		const skeleton_data*	skeleton{ nullptr };
		f32*					locals{ nullptr };	// n*10，FK 采样入 / IK 写回出
		const ik_chain*			chain{ nullptr };
		f32						target[3]{};
		f32						pole[3]{ 0.f, 1.f, 0.f };
		f32						weight{ 1.f };		// [0,1]，0 = 回 FK；所有求解器统一：满权重求解后对链上关节 T/S 线性、R slerp 与 FK 混合
	};

	bool validate_chain(const skeleton_data& skeleton, const ik_chain& chain);

	// 求解前先由调用方填 locals；求解器内部重算全局姿态做几何，然后只把
	// 受影响关节的局部旋转（及 FABRIK 的平移）写回 locals。
	// TwoBoneIK：链 = {root, mid, tip}（两段骨）。解析解（余弦定理）定 mid 的
	// 可达位置（pole 选支），增量四元数写回 root/mid 的全局旋转（bind 轴向无关）。
	ik_state solve_two_bone_ik(const ik_solve_input& in);
	ik_state solve_ccd_ik(const ik_solve_input& in);
	ik_state solve_fabrik_ik(const ik_solve_input& in);
	// 单关节对准：aim_axis（局部系）转向 target 方向；up_hint 消除绕轴自由度。
	ik_state solve_look_at(const ik_solve_input& in);	// chain.joints[0] 为目标关节

	// hinge1dof：把局部旋转约束到绕 axis 的标量角 ∈ [min,max]（度）。
	void clamp_local_rotation_hinge(const ik_limit& limit, f32 q[4]);

	// hinge1dof 的当前角（度，归一到 (-180,180]）：与 clamp_local_rotation_hinge 同一 swing-twist 分解。
	// 供运动学自检（AnimKinematics）读取限位违例量；非 hinge 限位返回 0。
	f32 hinge_angle_deg(const ik_limit& limit, const f32 q[4]);
}
