#pragma once

#include "CommonHeaders.h"
#include "AnimationAssets.h"
#include "AnimLayer.h"
#include "RigProfile.h"

#include <string>
#include <utility>
#include <vector>

// character-animation S3-T3.3：烘焙导出标准 glTF 2.0 + 重导入对账（跨平台纯函数，
// 不依赖 ContentTools，Darwin/Linux/Windows 单测同构）。
//
//   Base clip FK ─▶ .panim.json 分层（同一时间轴）─▶ 逐帧 locals（烘焙，FK 优先）
//     ─▶ glTF 2.0 单文件（data URI 缓冲；节点=骨架关节；skin=IBM；逐帧 LINEAR TRS）
//     ─▶ 重导入：按节点名匹配关节 → 合成 clip → 与烘焙帧对账（姿态误差 ≤ tolerance）
//
// 边界（显式声明，不静默）：
//   * 不写网格蒙皮顶点（网格由 DCC / cooked mesh 承担，skin 仅携带关节与 IBM）。
//   * IK 在烘焙时求解并写入逐帧 locals（需 RigProfile）；文件不保留 IK 元数据，重导入不再求解。
//   * 失配（缺失节点 / 多余节点 / 图层遮罩关节缺失）→ 结构化修复表；图层保持原样，不清零。

namespace prism::animation
{
	constexpr u32 gltf_ok{ 0 };
	constexpr u32 gltf_err_input{ 1 };			// 参数非法（fps / 索引越界 / 非有限值 / 帧数超限）
	constexpr u32 gltf_err_parse{ 2 };			// JSON 或 glTF 结构无法解析
	constexpr u32 gltf_err_unsupported{ 3 };	// 外部缓冲 / 非 float 分量 / CUBICSPLINE 等
	constexpr u32 gltf_err_accessor{ 4 };		// accessor / bufferView 越界或计数不一致
	constexpr u32 gltf_err_io{ 5 };				// 文件读写失败（由 ABI 层填写）
	constexpr u32 gltf_err_ik_unsolved{ 6 };	// IK 目标在臂长内且全权重，但末端未到达（求解未收敛，不静默烘焙）

	struct gltf_error
	{
		u32		code{ gltf_ok };
		char	message[256]{};
	};

	// 烘焙结果：逐帧 locals（T3 R4 S3 per joint，与 evaluate_fk_locals 同布局）。
	struct baked_clip
	{
		std::string				name;
		f32						fps{ 30.f };
		f32						duration{ 0.f };
		u32						joint_count{ 0 };
		std::vector<f32>		times;			// frame_count；严格递增，末帧 == duration
		std::vector<f32>		locals;			// frame_count * joint_count * 10
		std::vector<anim_event>	events;
		u32						ik_clamped_frames{ 0 };	// IK 目标超出臂长（伸直到极限，设计行为）的帧数

		u32 frame_count() const { return static_cast<u32>(times.size()); }
	};

	// 基础 clip 按帧 FK 采样（layers.crossfade 启用时为 base↔to 常量 alpha 混合）
	// → 按 layers 顺序做 Override/Additive/IK 分层 → 烘焙。
	// layers 可为 nullptr（纯 base clip）。fps ∈ (0, 240]。
	// rig 仅在存在 kind=ik 层时必需（按 layer.chain 名解析求解链）；否则可为 nullptr。
	bool bake_layered_clip(const skeleton_data& skeleton, const std::vector<clip_data>& clips,
		u32 base_clip_index, const anim_layer_doc* layers, const rig_profile* rig, f32 fps,
		baked_clip& out, gltf_error& error);

	// 写出 glTF 2.0 JSON（单文件；缓冲为 base64 data URI）。
	bool write_baked_gltf(const skeleton_data& skeleton, const baked_clip& baked,
		std::string& out_json, gltf_error& error);

	// 重导入结果：按骨架关节序映射的 clip（仅命中关节有轨道）+ 失配清单。
	struct gltf_import
	{
		clip_data					clip{};
		std::vector<std::string>	node_names;			// glTF 命名节点（去重，文件序）
		std::vector<std::string>	extra_nodes;		// 节点名不在骨架中
		std::vector<std::string>	missing_joints;		// 骨架关节在 glTF 中无同名节点
		std::vector<anim_event>		events;				// animation.extras.primalEvents
		u32							skipped_channels{ 0 };	// 非 T/R/S 通道（如 weights）
	};

	// 解析 glTF 2.0 动画（首个 animation；仅 data URI 缓冲；仅 float 分量；
	// step/linear 插值；CUBICSPLINE 返回 unsupported）。
	// joint_renames 可选：骨架关节名 → glTF 节点名。同名节点优先；仅当骨骼没有同名节点时，
	// 才由映射找到节点（映射目标节点存在时才生效）。
	bool import_baked_gltf(const char* json_text, u64 size, const skeleton_data& skeleton,
		gltf_import& out, gltf_error& error,
		const std::vector<std::pair<std::string, std::string>>* joint_renames = nullptr);

	struct gltf_check_report
	{
		bool						ok{ false };
		bool						compared{ false };		// 是否与烘焙帧逐帧对账
		f32							max_error{ 0.f };		// 平移(m)/缩放/四元数(sign-insensitive) 最大分量差
		f32							tolerance{ 1e-4f };
		u32							frame_count{ 0 };
		u32							event_count{ 0 };
		u32							skipped_channels{ 0 };
		u32							ik_clamped_frames{ 0 };	// 烘焙时 IK 超臂长帧数（信息性，不影响 ok）
		u32							node_count{ 0 };
		std::vector<std::string>	missing_joints;
		std::vector<std::string>	extra_nodes;
		std::vector<std::string>	layer_repairs;			// 图层遮罩关节在重导入文件中缺失（保留图层，需人工映射）
		gltf_error					error{};
	};

	// 重导入对账：解析 → 失配清单 → 图层修复表 →（可选）与烘焙帧逐帧比对。
	// ok = 解析成功 ∧ 无缺失关节 ∧ 无图层修复项 ∧ (未对账 ∨ max_error ≤ tolerance)。
	// 失败时 report.error 填写结构化错误，返回 false。
	bool check_gltf_roundtrip(const skeleton_data& skeleton, const char* json_text, u64 size,
		const anim_layer_doc* layers, const baked_clip* baked, gltf_check_report& report);

	// 报告 → JSON（CLI 与 ABI 共用的稳定输出格式；字段名为公开契约）。
	std::string gltf_check_report_to_json(const gltf_check_report& report);
} // namespace prism::animation
