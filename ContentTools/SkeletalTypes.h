#pragma once

#include "ToolsCommon.h"
#include "Geometry.h"

#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace prism::tools
{
	// ---------------------------------------------------------------------------
	// character-animation S1 (2026-12-07)：双格式（glTF 2.0 / FBX）角色导入共享
	// 中间表示与序列化契约。格式冻结记录：
	//   Docs/reports/production/character-animation/S1/scope-and-contracts.md
	//
	// 关键决策：
	//   * 蒙皮权重不进 mesh blob（legacy elements::skeletal 的 3×u8 权重不满足
	//     ≤1e-5 m 精度门禁），改为独立 PRIMALSKEL1 sidecar 按 cooked 顶点序存
	//     f32 权重。mesh blob 本身零格式变化，所有既有消费者不受影响。
	//   * 权重在管线中的对齐：导入器把权重挂进 mesh IR 的 per-position 表
	//     （mesh.skin_weights / mesh.skin_joints，与 positions 平行），顶点构建
	//     /焊接/拆分/LOD 复制时随 position 传递，cook 后从 m.vertices 读回。
	// ---------------------------------------------------------------------------

	// 列主序 4x4（glTF 约定；FBX 侧转换后同构）。
	struct skl_mat4
	{
		f32 m[16];

		static constexpr skl_mat4 identity()
		{
			skl_mat4 r{};
			r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.f;
			return r;
		}
	};

	struct import_joint
	{
		std::string				name;
		u32						parent{ u32_invalid_id };		// 关节序；u32_invalid_id = 根
		math::v3				bind_translation{};				// 米，父空间
		math::v4				bind_rotation{ 0.f, 0.f, 0.f, 1.f };	// xyzw，归一化
		math::v3				bind_scale{ 1.f, 1.f, 1.f };
		skl_mat4				inverse_bind{ skl_mat4::identity() };	// 骨架根空间
	};

	struct import_skin_vertex
	{
		u16						joints[4]{};					// 骨架关节序
		f32						weights[4]{};					// 归一化
	};

	// 一张蒙皮：权重表按 cooked mesh blob 最终顶点序（§2.1 对齐契约）。
	struct import_skin
	{
		std::string				mesh_name;						// 精确匹配 .mesh 子网格名（lod 0）
		u32						vertex_count{ 0 };
		utl::vector<import_skin_vertex>	vertices;
	};

	constexpr u32 anim_target_translation{ 0 };
	constexpr u32 anim_target_rotation{ 1 };
	constexpr u32 anim_target_scale{ 2 };
	constexpr u32 anim_interp_step{ 0 };
	constexpr u32 anim_interp_linear{ 1 };
	constexpr u32 anim_track_components(u32 target)
	{
		return target == anim_target_rotation ? 4u : 3u;
	}

	struct import_anim_track
	{
		u32						joint{ u32_invalid_id };		// 骨架关节序
		u32						target{ anim_target_translation };
		u32						interpolation{ anim_interp_linear };
		utl::vector<f32>		times;							// 严格升序
		utl::vector<f32>		values;							// times.size() * components
	};

	struct import_animation
	{
		std::string				name;
		f32						duration{ 0.f };				// 秒
		utl::vector<import_anim_track>	tracks;
	};

	struct import_skeleton
	{
		utl::vector<import_joint>		joints;
		utl::vector<import_skin>		skins;
		utl::vector<import_animation>	animations;
	};

	// 结构化错误码（§5 冻结表；只增不改）。
	struct skeletal_error_code
	{
		enum type : u32
		{
			ok = 0,
			gltf_parse = 1,
			fbx_load = 2,
			unsupported_extension = 3,
			no_skeleton = 4,
			joint_index_out_of_range = 5,
			weights_invalid = 6,
			empty_animation = 7,
			inverse_bind_invalid = 8,
			coalesce_skinned = 9,
			skin_vertex_mismatch = 10,
			mesh_name_collision = 11,
			accessor_invalid = 12,
			unsupported_feature = 13,
		};
	};

	struct skeletal_import_error
	{
		u32						code{ 0 };
		char					location[256]{};
		char					message[256]{};
	};

	// POD 导入结果（EngineDLL/C# 镜像时按 static_assert(sizeof) 锁尺寸）。
	// 布局：3 指针 @0/8/16 → 4×u32 @24/28/32/36 → error @40（尾部对齐）。
	// buffer 由导入器按 scene_data 同款分配器分配（clang=malloc / MSVC=CoTaskMemAlloc），
	// 调用方 free()。任何失败：全部 buffer 为 null + error.code != 0。
	struct skeletal_import_result
	{
		u8*						mesh_blob{ nullptr };
		u8*						skeleton_blob{ nullptr };
		u8*						animations_blob{ nullptr };
		u32						mesh_blob_size{ 0 };
		u32						skeleton_blob_size{ 0 };
		u32						animations_blob_size{ 0 };
		u32						animation_count{ 0 };
		skeletal_import_error	error{};
	};

	static_assert(sizeof(skeletal_import_error) == 4 + 256 + 256, "skeletal_import_error POD 镜像尺寸锁定");
	// POD 镜像锁定（EngineDLL/C# 复刻时逐字段对照）：3 指针 @0/8/16，
	// 4×u32 @24/28/32/36，error @40；总尺寸含尾部对齐填充（LP64 = 560）。
	static_assert(offsetof(skeletal_import_result, animations_blob) == 16, "镜像偏移锁定");
	static_assert(offsetof(skeletal_import_result, animation_count) == 36, "镜像偏移锁定");
	static_assert(offsetof(skeletal_import_result, error) == 40, "镜像偏移锁定");
	static_assert(sizeof(skeletal_import_result) ==
		((40 + sizeof(skeletal_import_error) + sizeof(u8*) - 1) & ~(sizeof(u8*) - 1)),
		"skeletal_import_result POD 镜像尺寸锁定");

	// ---------------------------------------------------------------------------
	// 数学辅助（两格式共享；无异常、确定性）
	// ---------------------------------------------------------------------------
	namespace skeletal_math
	{
		constexpr f32 pi{ 3.14159265358979323846f };

		// 引擎数学类型在 Apple 是 simd 向量（成员取址 &v.x 非法）；跨后端的
		// 分量读写统一走这些内联辅助。
		inline math::v4 make_v4(const f32 c[4]) { return math::v4{ c[0], c[1], c[2], c[3] }; }
		inline math::u32v4 make_u32v4(const u32 c[4]) { return math::u32v4{ c[0], c[1], c[2], c[3] }; }
		inline f32 weight_at(const math::v4& w, u32 c)
		{
			switch (c) { case 0: return w.x; case 1: return w.y; case 2: return w.z; default: return w.w; }
		}
		inline u32 joint_at(const math::u32v4& j, u32 c)
		{
			switch (c) { case 0: return j.x; case 1: return j.y; case 2: return j.z; default: return j.w; }
		}

		skl_mat4 mul(const skl_mat4& a, const skl_mat4& b);			// a * b（先 b 后 a）
		bool invert(const skl_mat4& in, skl_mat4& out);				// 通用 4x4 逆；退化返回 false
		skl_mat4 from_trs(const math::v3& t, const math::v4& q, const math::v3& s);
		void to_trs(const skl_mat4& m, math::v3& t, math::v4& q, math::v3& s);	// TRS 分解（均匀性由调用方保证）
		math::v4 quat_from_euler_xyz_degrees(const math::v3& euler_deg);
		math::v4 quat_normalize(const math::v4& q);
		skl_mat4 quat_to_mat4(const math::v4& q);
	}

	// ---------------------------------------------------------------------------
	// 序列化（blob 写出；小端直接按内存布局写，与 scene_data/pack_data 纪律一致）
	// ---------------------------------------------------------------------------
	bool write_skeleton_blob(const import_skeleton& skeleton, utl::vector<u8>& out);
	bool write_animations_blob(const utl::vector<import_animation>& animations, utl::vector<u8>& out);

	// 结果缓冲区分配（scene_data 同款分配器纪律）；size==0 返回 null。
	u8* skeletal_alloc(u64 size);
	void skeletal_import_result_clear(skeletal_import_result& result);	// 释放并清零
	void skeletal_import_result_set_error(skeletal_import_result& result,
		u32 code, const char* location, const char* message);			// 释放产物并写错误
}
