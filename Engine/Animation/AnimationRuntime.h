#pragma once

#include "CommonHeaders.h"
#include "AnimationAssets.h"

#include <vector>
#include <memory>

// character-animation S1 运行时：确定性 FK 求值 + CPU 蒙皮参考 + 资源注册表。
//
//   Clip FK采样 ─▶ 分层混合（S3） ─▶ IK叠算（S2） ─▶ 限位钳制（S2） ─▶ FinalJointMatrices
// S1 落地首尾两端：采样 → 蒙皮矩阵；同一 C++ 求解器供编辑器预览、Player 与
// --headless 共用（规划 §架构）。
//
// 输出矩阵为 f32[16] 列主序（跨后端可移植；EngineDLL/GPU 共享同一布局）。

namespace prism::animation
{
	// 每关节蒙皮矩阵 = 全局 · inverseBind（模型空间），f32[16] 列主序。
	// time 为已换算的相位（秒，不自动循环；见 wrap_time）。
	// 求值顺序：拓扑序（父先于子，注册时计算 eval_order），同一输入逐位可复现。
	void evaluate_skinning_matrices(const skeleton_data& skeleton, const clip_data& clip,
		f32 time, f32* out_matrices /*joints*16*/);

	// 循环相位换算：t<0 → 0；t>duration → fmod（duration<=0 时恒 0）。
	f32 wrap_time(const clip_data& clip, f32 time);

	// 关节【全局】矩阵导出（列主序 f32[16]*joints；不含 inverseBind——刚体
	// 层级写回直接用世界 TRS，与蒙皮路径区分）。同一纯函数契约。
	void evaluate_joint_globals(const skeleton_data& skeleton, const clip_data& clip,
		f32 time, f32* out_globals /*joints*16*/);

	// ---- IK 叠算两段式（S2 契约 §2 求解顺序：FK 采样 → IK 叠算 → 输出）----
	// ①FK 采样：局部 TRS 写出 out_locals（n*10，IK 求解器的入参格式）
	void evaluate_fk_locals(const skeleton_data& skeleton, const clip_data& clip,
		f32 time, f32* out_locals);
	// ②局部 → 蒙皮矩阵（IK 求解器改写 locals 后调用）
	void compute_skinning_from_locals(const skeleton_data& skeleton,
		const f32* locals, f32* out_skinning /*joints*16*/);
	// 局部 TRS → 关节全局（写回路径用；out_globals n*16 列主序）
	void compute_globals_from_locals(const skeleton_data& skeleton,
		const f32* locals, f32* out_globals);

	// 欧拉角（度，XYZ 序，外旋）→ 四元数（x,y,z,w）。Sequence FK 轨（编辑器
	// 欧拉契约）与引擎局部四元数之间的单一转换事实源——IK 内部与调用方共用。
	void quat_from_euler_deg(const f32 euler_deg[3], f32 out_xyzw[4]);
	// 四元数 → 欧拉角（度；quat_from_euler_deg 的逆，EntityAPI quat_to_euler
	// 同式提取）。Snap/Bake 把求解后的局部姿态回写 F-Curve 键用。
	void quat_to_euler_deg(const f32 xyzw[4], f32 out_euler_deg[3]);


	// CPU 蒙皮参考（与 Compute Skinning 逐字节对账的基准实现）。
	//   positions: vertex_count*3 f32；skin: 顶点序蒙皮表；
	//   matrices: joint_count*16 列主序蒙皮矩阵；
	//   out_positions: vertex_count*3；out_normals 非空时同时变换法线（mat3 + 归一化）。
	void skin_vertices_cpu(const skeleton_data& skeleton, const skin_vertex* skin,
		const f32* positions, u32 vertex_count, const f32* matrices,
		f32* out_positions, f32* out_normals);

	// --- 资源注册表（ContentToEngine asset_type::skeleton / animation 的后端）---
	// id 从 1 开始；0 = 无效。线程安全（全局锁；S1 编辑器/Player 单线程使用）。
	class PoseDigestTable;
	[[nodiscard]] id::id_type register_skeleton_resource(const void* data, u64 size, parse_error& error,
		const char* sourcePath = nullptr);
	std::shared_ptr<const PoseDigestTable> get_pose_digests(id::id_type id);
	// 动画容器注册：一个 id 持有全部 clip；out_clip_count 可空。
	[[nodiscard]] id::id_type register_clip_resource(const void* data, u64 size,
		u32* out_clip_count, parse_error& error);
	void destroy_skeleton_resource(id::id_type id);
	void destroy_clip_resource(id::id_type id);
	const skeleton_data* get_skeleton(id::id_type id);
	const clip_data* get_clip(id::id_type id, u32 clip_index);
	u32 clip_count(id::id_type id);

	// 蒙皮顶点数 ↔ mesh 顶点数的一致性校验（契约 §2.1；编辑器/Player 加载时调用）。
	bool skin_matches_mesh(const skeleton_data& skeleton, u32 mesh_vertex_count);
} // namespace prism::animation
