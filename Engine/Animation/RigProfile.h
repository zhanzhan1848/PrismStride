#pragma once

#include "CommonHeaders.h"
#include "AnimationRuntime.h"
#include "IK.h"

#include <string>
#include <vector>

// character-animation S2：RigProfile（.prig.json，schema v1）引擎侧解析。
// 契约：Docs/reports/production/character-animation/S2/scope-and-contracts.md §1。
//
// 语义别名是 LLM/Sequence 引用通道；解析用 pfx::json（object 插入序枚举 API：
// object_size/key_at/value_at）。未知 limit 类型 / 关节数 ≠3 的 twoBone →
// 结构化拒绝。关节序解析需要骨架实例（骨名→序匹配），接口以骨架入参完成。

namespace prism::animation
{
	struct rig_ik_chain
	{
		char					name[64]{};
		std::vector<u32>		joints;			// 骨架关节序（骨名解析后）
		u32						effector{ invalid_joint };
		u32						solver{ 0 };	// 0=twoBone 1=fabrik 2=ccd
		std::vector<ik_limit>	limits;			// joints.size()-1 项
	};

	struct rig_look_at
	{
		char			name[64]{};
		u32				joint{ invalid_joint };
		f32				aim_axis[3]{ 1.f, 0.f, 0.f };
		f32				up_axis[3]{ 0.f, 1.f, 0.f };
	};

	struct rig_profile
	{
		char			skeleton_path[256]{};
		std::vector<std::pair<std::string, u32>>	semantic_joints;	// 别名 → 关节序
		std::vector<rig_ik_chain>	ik_chains;
		std::vector<rig_look_at>	look_ats;
	};

	struct rig_parse_error
	{
		u32		code{ 0 };	// 0=ok
		char	message[256]{};
	};

	constexpr u32 rig_error_ok{ 0 };
	constexpr u32 rig_error_parse{ 1 };
	constexpr u32 rig_error_schema{ 2 };
	constexpr u32 rig_error_joint_unknown{ 3 };
	constexpr u32 rig_error_chain_invalid{ 4 };
	constexpr u32 rig_error_limit_unknown{ 5 };

	// 解析 .prig.json（json_text/size），骨架提供骨名→关节序映射。
	// 失败：error.code != 0 且 out 保持原值。
	bool parse_rig_profile(const char* json_text, u64 size, const skeleton_data& skeleton,
		rig_profile& out, rig_parse_error& error);

	// 骨名 → 关节序（精确匹配）；未命中返回 invalid_joint。
	// 公开给 AnimationPlayer 的关节名解析回退路径（Sequence FK 轨）。
	u32 find_joint_by_name(const skeleton_data& skeleton, const char* name);

	// profile 第 chain_index 条链 → 求解器输入链（索引校验过）。
	bool build_chain(const rig_profile& profile, u32 chain_index, ik_chain& out);

	// ---- RigProfile 资源注册（id 从 1 起；0=失败。线程安全同 AnimationRuntime registry）----
	[[nodiscard]] id::id_type register_rig_profile_resource(const char* json_text, u64 size,
		const skeleton_data& skeleton, rig_parse_error& error);
	void destroy_rig_profile_resource(id::id_type id);
	const rig_profile* get_rig_profile(id::id_type id);
} // namespace prism::animation
