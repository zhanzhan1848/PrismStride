#pragma once

#include "CommonHeaders.h"
#include "AnimGltf.h"
#include "AnimationRuntime.h"
#include "RigProfile.h"

#include <string>
#include <vector>

// character-animation S4-B4.3：烘焙姿态的运动学自检（A02）。
// 输入 = 烘焙结果（逐帧 locals，与导出的 glTF 同源）+ 骨架 + 可选 RigProfile（限位）。
// 纯函数、确定性；不改变烘焙结果。阈值为预设值，调用方可整体覆盖，并随报告回显。
// 检测项：
//   * 穿地：关节世界 y < ground_y（每帧每关节）。
//   * 限位超限：RigProfile ikChains 中 hinge1dof 限位的当前角越出 [min,max] ± tolerance（每帧）。
//   * 抽搐：相邻帧局部旋转角速度 > max_angular_speed（每帧每关节，首帧不判）。
// 说明：限位只针对 RigProfile 显式声明的 hinge 限位；未提供 rig 时 limit_checked=false。

namespace prism::animation
{
	struct kinematic_thresholds
	{
		f32 ground_y{ -0.005f };				// 世界 y 低于此值 = 穿地（米）
		f32 limit_tolerance_deg{ 0.01f };		// 限位容差（度）；0.01° ≈ 1.7e-4 rad
		f32 max_angular_speed_deg_s{ 720.f };	// 相邻帧局部旋转角速度上限（度/秒）；抽搐判据
	};

	enum class kinematic_kind : u32 { ground_penetration = 0, joint_limit = 1, angular_speed = 2 };

	struct kinematic_violation
	{
		kinematic_kind	kind{ kinematic_kind::ground_penetration };
		u32				frame{ 0 };
		u32				joint{ 0 };
		f32				time{ 0.f };		// 秒（baked.times[frame]）
		f32				value{ 0.f };		// 实测：y（米）/ 角（度）/ 角速（度每秒）
		f32				limit{ 0.f };		// 被越过的阈值（同单位）
	};

	struct kinematic_report
	{
		bool	limit_checked{ false };
		u32		frame_count{ 0 };
		u32		ground_count{ 0 };
		u32		limit_count{ 0 };
		u32		speed_count{ 0 };
		std::vector<kinematic_violation> violations;	// 全部违例（JSON 输出由调用方截断）

		u32 total() const { return ground_count + limit_count + speed_count; }
	};

	// 返回 false = 输入不一致（骨架与烘焙关节数/帧数不匹配）；out 置为空报告。
	bool validate_baked_kinematics(const skeleton_data& skeleton, const baked_clip& baked,
		const rig_profile* rig, const kinematic_thresholds& thresholds, kinematic_report& out);

	// 报告 JSON（字段契约：ok / error / frameCount / thresholds / limitChecked / counts / violations）。
	// max_listed 限制 violations 数组长度（counts 始终为全量）；violationsTruncated 指示是否截断。
	std::string kinematic_report_to_json(const skeleton_data& skeleton, const kinematic_thresholds& thresholds,
		const kinematic_report& report, const gltf_error& error, bool valid, u32 max_listed);
}
