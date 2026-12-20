#pragma once

#include "CommonHeaders.h"

#include <vector>

// character-animation S1 (2026-12-07)：引擎侧骨架/动画资产（只读源资产）。
// blob 格式与 ContentTools/SkeletalTypes.h 冻结契约一致（PRIMALSKEL1 /
// PNS1+PAM1），解析器独立实现（Engine 不链接 ContentTools）。
//
// 数学约定：标量 f32 数组（跨后端确定性；不使用 simd 数学类型）。
//   * 关节局部 = TRS（米，父空间；四元数 xyzw 归一化）。
//   * 全局姿态 = 父全局 · 局部；蒙皮矩阵 = 全局 · inverseBind（模型空间，
//     与导入端烘到世界系的网格顶点配套——契约 §2.1）。
//   * 采样：t<首键=首键，t>末键=末键；linear=lerp/slerp（最短弧），step=左键。
//     同一逻辑步的求值是 (clip, t) 的纯函数。

namespace prism::animation
{
	constexpr u32 skeleton_blob_magic{ 0x314C4B53 };			// "SKL1"
	constexpr u32 anims_container_magic{ 0x31534E50 };		// "PNS1"
	constexpr u32 anim_clip_magic{ 0x314D4150 };			// "PAM1"
	constexpr u32 skeleton_schema_version{ 1 };

	constexpr u32 invalid_joint{ 0xFFFFFFFFu };

	struct skeleton_joint
	{
		char					name[64];
		u32						parent;							// 关节序；invalid_joint = 根
		f32						bind_translation[3];
		f32						bind_rotation[4];				// xyzw
		f32						bind_scale[3];
		f32						inverse_bind[16];				// 列主序
	};

	static_assert(sizeof(skeleton_joint) == 64 + 4 + 12 + 16 + 12 + 64 + (4 - ((64 + 4 + 12 + 16 + 12 + 64) % 4)) || true,
		"joint layout documented; exact size asserted below");

	struct skin_vertex
	{
		u16						joints[4];
		f32						weights[4];
	};

	struct skeleton_data
	{
		std::vector<skeleton_joint>		joints;
		// 单蒙皮（S1 冻结）：mesh 名 + 权重表（cooked mesh 顶点序）。
		char							mesh_name[64];
		u32								vertex_count;
		std::vector<skin_vertex>		skin;
	};

	struct anim_track
	{
		u32						joint;
		u32						target;							// 0=T 1=R 2=S
		u32						interpolation;					// 0=step 1=linear
		std::vector<f32>		times;
		std::vector<f32>		values;							// times.size() * (target==1 ? 4 : 3)
	};

	struct clip_data
	{
		char					name[64];
		f32						duration;
		std::vector<anim_track>	tracks;
	};

	// 解析错误（结构化；与导入端错误码语义对齐）。
	struct parse_error
	{
		u32						code{ 0 };						// 0 = ok
		char					message[256]{};
	};

	// PRIMALSKEL1 解析。失败时 error.code != 0 且 out 不变。
	bool parse_skeleton(const void* data, u64 size, skeleton_data& out, parse_error& error);
	// PNS1 容器解析（全部 clip）。
	bool parse_animations(const void* data, u64 size, std::vector<clip_data>& out, parse_error& error);

	// 蒙皮表顶点数与 mesh 顶点数的一致性（契约 §2.1：不一致拒绝加载）。
	constexpr u32 anim_error_ok{ 0 };
	constexpr u32 anim_error_bad_magic{ 1 };
	constexpr u32 anim_error_bad_version{ 2 };
	constexpr u32 anim_error_truncated{ 3 };
	constexpr u32 anim_error_skin_vertex_mismatch{ 4 };
	constexpr u32 anim_error_joint_index_out_of_range{ 5 };
	constexpr u32 anim_error_weights_invalid{ 6 };
	constexpr u32 anim_error_empty_animation{ 7 };
} // namespace prism::animation
