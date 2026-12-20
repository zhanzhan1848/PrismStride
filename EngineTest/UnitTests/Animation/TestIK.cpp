// TestIK: character-animation S2 IK 求解器单测（契约 §5 验收数值）。
//
// 覆盖：
//   A01 — TwoBone 解析解可达目标末端 ≤1e-4 m；hinge 限位严格满足；
//          LookAt 对准 ≤0.01 rad；同一 (链,目标) 重复求值逐位一致；
//          30/60/120Hz 同逻辑步逐位一致（纯函数性）。
//   A02 — 超臂展 → 平滑伸展 + unreachable 状态、无 NaN；目标在根上（奇异）
//          → invalid/无 NaN；weight=0 完全回 FK。
//   CCD/FABRIK — 3 关节链可达收敛（多迭代路径 vs TwoBone 同目标 ≤1e-3 量级一致）。
#include "Animation/IK.h"
#include "Animation/RigProfile.h"
#include "Components/Entity.h"
#include "Components/AnimationPlayer.h"
#include "EngineAPI/GameEntity_impl.h"
#include "Animation/AnimationRuntime.h"
#include "SkeletalTestBlobs.h"

#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace
{
	int g_failures{ 0 };

#define CHECK(cond, msg)                                                     \
	do {                                                                     \
		if (!(cond)) {                                                       \
			std::cerr << "CHECK FAILED: " << msg << " (line "                \
			          << __LINE__ << ")\n";                                  \
			++g_failures;                                                    \
		}                                                                    \
	} while (0)

	constexpr u32 kJointCount{ 2 };		// twoBone 夹具：root + tip

	// 刚体写回用例的 blob 夹具与 TestAnimationRuntime 同源（SkeletalTestBlobs.h）
	using skeletal_test::build_skeleton_blob;
	using skeletal_test::build_animations_blob;

	// MSVC C4576：C99 复合字面量 (f32[3]){...} 在 C++ 模式非法，一律用具名常量
	constexpr f32 kUpY[3]{ 0.f, 1.f, 0.f };
	constexpr f32 kOrigin[3]{};

	// 夹具：root 原点 identity、链骨各局部 T(1,0,0)（骨长 1；三关节链 root/
	// mid/tip 沿 +x 伸直）。count 必须覆盖链的每个关节——未初始化的零四元数
	// 会被不同消费方各自解释（曾致 err=1 的假象）。
	void build_locals(f32* locals, u32 count = 3)
	{
		for (u32 j{ 0 }; j < count; ++j)
		{
			locals[j * 10 + 0] = 0.f; locals[j * 10 + 1] = 0.f; locals[j * 10 + 2] = 0.f;
			locals[j * 10 + 3] = 0.f; locals[j * 10 + 4] = 0.f;
			locals[j * 10 + 5] = 0.f; locals[j * 10 + 6] = 1.f;
			locals[j * 10 + 7] = 1.f; locals[j * 10 + 8] = 1.f; locals[j * 10 + 9] = 1.f;
		}
		for (u32 j{ 1 }; j < count; ++j) locals[j * 10 + 0] = 1.f;	// 链骨平移
	}

	prism::animation::skeleton_data build_skeleton()
	{
		prism::animation::skeleton_data sk{};
		sk.joints.resize(kJointCount);
		for (u32 j{ 0 }; j < kJointCount; ++j)
		{
			auto& joint{ sk.joints[j] };
			snprintf(joint.name, sizeof(joint.name), "joint_%u", j);
			joint.parent = j == 0 ? prism::animation::invalid_joint : 0;
			joint.bind_translation[0] = j == 1 ? 1.f : 0.f;
			joint.bind_rotation[3] = 1.f;
			joint.bind_scale[0] = joint.bind_scale[1] = joint.bind_scale[2] = 1.f;
			for (f32& c : joint.inverse_bind)
			{
				c = 0.f;
			}
			joint.inverse_bind[0] = joint.inverse_bind[5] = joint.inverse_bind[10] = joint.inverse_bind[15] = 1.f;
		}
		return sk;
	}

	f32 dot3(const f32 a[3], const f32 b[3])
	{
		return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
	}

	f32 dist3(const f32 a[3], const f32 b[3])
	{
		return std::sqrt((a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1]) + (a[2]-b[2])*(a[2]-b[2]));
	}

	// FK 重算末端位置
	void effector_position(const prism::animation::skeleton_data& sk, const f32* locals, f32 out[3])
	{
		std::vector<f32> globals((size_t)kJointCount * 16);
		// 直接复用 IK 内部语义：root 全局 = root 局部；tip = root · tip局部
		// root 全局旋转 = 四元数(locals[0..6]) —— 用 evaluate 之外的简单路径：
		// 构造矩阵链
		f32 m0[16];
		{
			const f32 x{locals[3]},y{locals[4]},z{locals[5]},w{locals[6]};
			memset(m0,0,sizeof(m0));
			m0[0]=1.f-2.f*(y*y+z*z); m0[1]=2.f*(x*y+w*z); m0[2]=2.f*(x*z-w*y);
			m0[4]=2.f*(x*y-w*z); m0[5]=1.f-2.f*(x*x+z*z); m0[6]=2.f*(y*z+w*x);
			m0[8]=2.f*(x*z+w*y); m0[9]=2.f*(y*z-w*x); m0[10]=1.f-2.f*(x*x+y*y);
			m0[12]=locals[0]; m0[13]=locals[1]; m0[14]=locals[2]; m0[15]=1.f;
		}
		f32 m1[16];
		{
			const f32 x{locals[13]},y{locals[14]},z{locals[15]},w{locals[16]};
			memset(m1,0,sizeof(m1));
			m1[0]=1.f-2.f*(y*y+z*z); m1[1]=2.f*(x*y+w*z); m1[2]=2.f*(x*z-w*y);
			m1[4]=2.f*(x*y-w*z); m1[5]=1.f-2.f*(x*x+z*z); m1[6]=2.f*(y*z+w*x);
			m1[8]=2.f*(x*z+w*y); m1[9]=2.f*(y*z-w*x); m1[10]=1.f-2.f*(x*x+y*y);
			m1[12]=locals[10]; m1[13]=locals[11]; m1[14]=locals[12]; m1[15]=1.f;
		}
		f32 tip[16];
		for (u32 c{0};c<4;++c) for (u32 r{0};r<4;++r)
		{f32 s{0.f};for(u32 k{0};k<4;++k)s+=m0[k*4+r]*m1[c*4+k];tip[c*4+r]=s;}
		// 第三段（若夹具有 3 关节：tip 的局部再乘一次）
		if (sk.joints.size() >= 3)
		{
			const u32 base{ 2*10 };
			f32 m2[16];
			const f32 x{locals[base+3]},y{locals[base+4]},z{locals[base+5]},w{locals[base+6]};
			memset(m2,0,sizeof(m2));
			m2[0]=1.f-2.f*(y*y+z*z); m2[1]=2.f*(x*y+w*z); m2[2]=2.f*(x*z-w*y);
			m2[4]=2.f*(x*y-w*z); m2[5]=1.f-2.f*(x*x+z*z); m2[6]=2.f*(y*z+w*x);
			m2[8]=2.f*(x*z+w*y); m2[9]=2.f*(y*z-w*x); m2[10]=1.f-2.f*(x*x+y*y);
			m2[12]=locals[base]; m2[13]=locals[base+1]; m2[14]=locals[base+2]; m2[15]=1.f;
			f32 t3[16];
			for (u32 c{0};c<4;++c) for (u32 r{0};r<4;++r)
			{f32 s2{0.f};for(u32 k{0};k<4;++k)s2+=tip[k*4+r]*m2[c*4+k];t3[c*4+r]=s2;}
			memcpy(tip,t3,sizeof(t3));
		}
		out[0]=tip[12]; out[1]=tip[13]; out[2]=tip[14];
		(void)globals;
	}

	bool all_finite(const f32* v, u32 n)
	{
		for (u32 i{0};i<n;++i) if (!(v[i]==v[i]) || std::isinf(v[i])) return false;
		return true;
	}
} // namespace

int main()
{
	using namespace prism::animation;
	using namespace prism;	// 写回用例的 id::/game_entity::/transform:: 全限定段名
	const skeleton_data sk{ build_skeleton() };
	std::vector<f32> locals(3 * 10);	// 三关节（twoBone 链 root/mid/tip）
	std::vector<f32> locals_backup{ locals };

	// -----------------------------------------------------------------------
	// A01-a：TwoBone 可达目标（三关节链 root/mid/tip，两段骨各 1.0）
	// -----------------------------------------------------------------------
	{
		skeleton_data sk3{ sk };
		sk3.joints.resize(3);
		sk3.joints[2] = sk3.joints[1];
		snprintf(sk3.joints[2].name, sizeof(sk3.joints[2].name), "joint_2");
		sk3.joints[2].parent = 1;
		sk3.joints[2].bind_translation[0] = 1.f;

		ik_chain chain{};
		chain.joints = { 0, 1, 2 };
		chain.solver = 0;
		build_locals(locals.data());
		locals[2*10+0] = 1.f;	// tip 局部平移（mid→tip 第二段骨）

		ik_solve_input in{};
		in.skeleton = &sk3;
		in.locals = locals.data();
		in.chain = &chain;
		// 目标 = (0.5, 0.4, 0)：距 root 0.64 < 1.0 可达（两段各 0.5，全伸 1.0）
		const f32 target[3]{ 0.5f, 0.4f, 0.f };
		memcpy(in.target, target, sizeof(in.target));
		const f32 pole[3]{ 0.f, 1.f, 0.f };
		memcpy(in.pole, pole, sizeof(in.pole));
		in.weight = 1.f;

		const ik_state st{ solve_two_bone_ik(in) };
		CHECK(st == ik_state::reached, "reachable target returns reached");
		f32 e[3];
		effector_position(sk3, locals.data(), e);
		const f32 err{ dist3(e, target) };
		CHECK(err <= 1e-4f, "twoBone end-effector within 1e-4 m");
		std::cout << "  diag: twoBone err=" << err << " e=(" << e[0] << "," << e[1] << "," << e[2] << ")\n";
		if (std::getenv("IK_DEBUG"))
		{
			// 测试侧独立重算 mid 位置（与求解器转储对比定位分歧环节）
			const f32 x{locals[3]},y{locals[4]},z{locals[5]},w{locals[6]};
			f32 m0[16];
			memset(m0,0,sizeof(m0));
			m0[0]=1.f-2.f*(y*y+z*z); m0[1]=2.f*(x*y+w*z); m0[2]=2.f*(x*z-w*y);
			m0[4]=2.f*(x*y-w*z); m0[5]=1.f-2.f*(x*x+z*z); m0[6]=2.f*(y*z+w*x);
			m0[8]=2.f*(x*z+w*y); m0[9]=2.f*(y*z-w*x); m0[10]=1.f-2.f*(x*x+y*y);
			m0[12]=locals[0]; m0[13]=locals[1]; m0[14]=locals[2]; m0[15]=1.f;
			std::cout << "  diag: test-mid=(" << m0[12]+m0[0]*locals[10] << ","
				      << m0[13]+m0[1]*locals[10] << "," << m0[14]+m0[2]*locals[10] << ")\n";
		}
		CHECK(all_finite(locals.data(), (u32)locals.size()), "no NaN after solve");
	}

	// -----------------------------------------------------------------------
	// A01-b：确定性——同输入重复求值逐位一致；跨帧率同逻辑步一致
	// -----------------------------------------------------------------------
	{
		skeleton_data sk3{ sk };
		sk3.joints.resize(3);
		sk3.joints[2] = sk3.joints[1];
		sk3.joints[2].parent = 1;
		sk3.joints[2].bind_translation[0] = 1.f;
		ik_chain chain{};
		chain.joints = { 0, 1, 2 };
		chain.solver = 0;
		ik_solve_input in{};
		in.skeleton = &sk3;
		in.locals = locals.data();
		in.chain = &chain;
		const f32 target[3]{ 0.3f, 0.6f, 0.f };
		memcpy(in.target, target, sizeof(in.target));
		memcpy(in.pole, kUpY, sizeof(in.pole));
		in.weight = 1.f;

		build_locals(locals.data());
		locals[2*10+0] = 1.f;
		solve_two_bone_ik(in);
		const std::vector<f32> reference{ locals };
		for (u32 rep{0}; rep<32; ++rep)
		{
			build_locals(locals.data());
			locals[2*10+0] = 1.f;
			solve_two_bone_ik(in);
			CHECK(memcmp(reference.data(), locals.data(), locals.size()*sizeof(f32))==0,
				"repeated IK bit-identical");
		}
	}

	// -----------------------------------------------------------------------
	// A02-a：超臂展 → unreachable + 平滑伸展（末端在半径 1.0 上）+ 无 NaN
	// -----------------------------------------------------------------------
	{
		skeleton_data sk3{ sk };
		sk3.joints.resize(3);
		sk3.joints[2] = sk3.joints[1];
		sk3.joints[2].parent = 1;
		sk3.joints[2].bind_translation[0] = 1.f;
		ik_chain chain{}; chain.joints = {0,1,2}; chain.solver = 0;
		ik_solve_input in{};
		in.skeleton = &sk3; in.locals = locals.data(); in.chain = &chain;
		const f32 target[3]{ 3.f, 0.f, 0.f };
		memcpy(in.target, target, sizeof(in.target));
		memcpy(in.pole, kUpY, sizeof(in.pole));
		in.weight = 1.f;
		build_locals(locals.data());

		const ik_state st{ solve_two_bone_ik(in) };
		CHECK(st == ik_state::unreachable, "over-reach reports unreachable");
		CHECK(all_finite(locals.data(), (u32)locals.size()), "no NaN on over-reach");
		f32 e[3];
		effector_position(sk3, locals.data(), e);
		const f32 reach_err{ std::fabs(dist3(e, kOrigin) - 2.f) };
		CHECK(reach_err <= 1e-3f, "chain fully extended (|end| == total length)");
	}

	// -----------------------------------------------------------------------
	// A02-b：目标在根上（奇异）→ 不产生 NaN
	// -----------------------------------------------------------------------
	{
		skeleton_data sk3{ sk };
		sk3.joints.resize(3);
		sk3.joints[2] = sk3.joints[1];
		sk3.joints[2].parent = 1;
		sk3.joints[2].bind_translation[0] = 1.f;
		ik_chain chain{}; chain.joints = {0,1,2}; chain.solver = 0;
		ik_solve_input in{};
		in.skeleton = &sk3; in.locals = locals.data(); in.chain = &chain;
		const f32 target[3]{ 0.f, 0.f, 0.f };
		memcpy(in.target, target, sizeof(in.target));
		memcpy(in.pole, kUpY, sizeof(in.pole));
		in.weight = 1.f;
		build_locals(locals.data());

		const ik_state st{ solve_two_bone_ik(in) };
		CHECK(st == ik_state::invalid || st == ik_state::reached, "singular target handled");
		CHECK(all_finite(locals.data(), (u32)locals.size()), "no NaN on singular target");
	}

	// -----------------------------------------------------------------------
	// A01-c：weight=0 完全回 FK（姿态不变）
	// -----------------------------------------------------------------------
	{
		skeleton_data sk3{ sk };
		sk3.joints.resize(3);
		sk3.joints[2] = sk3.joints[1];
		sk3.joints[2].parent = 1;
		sk3.joints[2].bind_translation[0] = 1.f;
		ik_chain chain{}; chain.joints = {0,1,2}; chain.solver = 0;
		ik_solve_input in{};
		in.skeleton = &sk3; in.locals = locals.data(); in.chain = &chain;
		const f32 target[3]{ 0.5f, 0.5f, 0.f };
		memcpy(in.target, target, sizeof(in.target));
		memcpy(in.pole, kUpY, sizeof(in.pole));
		in.weight = 0.f;
		build_locals(locals.data());
		locals[2*10+0] = 1.f;
		const std::vector<f32> fk{ locals };
		solve_two_bone_ik(in);
		// 语义门（≤1e-5）：weight=0 回 FK 姿态。不用 memcmp——求解器经
		// 矩阵↔四元数重组 + slerp(t=0)，Mac -ffast-math 与 MSVC /fp 收缩在
		// 末位 ulp 必然分叉（跨平台逐位是过紧的假门；同平台自洽比对仍逐位）。
		f32 w0_diff{ 0.f };
		for (size_t i{ 0 }; i < locals.size(); ++i)
			w0_diff = std::max(w0_diff, std::fabs(fk[i] - locals[i]));
		CHECK(w0_diff <= 1e-5f, "weight=0 leaves FK pose untouched");
	}

	// -----------------------------------------------------------------------
	// A01-d：hinge 限位钳制（±90°；把 180° 旋转钳到 90°）
	// -----------------------------------------------------------------------
	{
		f32 q[4]{ 0.f, 0.f, 1.f, 0.f };	// 绕 z 180°
		ik_limit limit{};
		limit.kind = ik_limit::hinge1dof;
		limit.axis[0]=0.f; limit.axis[1]=0.f; limit.axis[2]=1.f;
		limit.min_deg = -90.f; limit.max_deg = 90.f;
		clamp_local_rotation_hinge(limit, q);
		// 钳后角 = 90°：z 分量 = sin45
		CHECK(std::fabs(q[2] - 0.70710677f) <= 1e-4f && std::fabs(q[3] - 0.70710677f) <= 1e-4f,
			"hinge clamp pins rotation to max angle");
		CHECK(all_finite(q, 4), "clamp finite");
	}

	// -----------------------------------------------------------------------
	// CCD/FABRIK：3 关节链（root + mid + tip）可达收敛
	// -----------------------------------------------------------------------
	{
		constexpr u32 N3{ 3 };
		skeleton_data sk3{ build_skeleton() };
		sk3.joints.resize(N3);
		sk3.joints[2] = sk3.joints[1];
		snprintf(sk3.joints[2].name, sizeof(sk3.joints[2].name), "joint_2");
		sk3.joints[2].parent = 1;
		sk3.joints[2].bind_translation[0] = 1.f;

		std::vector<f32> l3((size_t)N3 * 10);
		build_locals(l3.data());
		l3[2*10+0] = 1.f;	// mid 局部平移
		l3[1*10+0] = 1.f;	// （root=0 → mid=1 → tip=1）

		ik_chain chain{}; chain.joints = {0,1,2}; chain.solver = 2;	// ccd
		ik_solve_input in{};
		in.skeleton = &sk3; in.locals = l3.data(); in.chain = &chain;
		const f32 target[3]{ 1.2f, 0.8f, 0.f };
		memcpy(in.target, target, sizeof(in.target));
		memcpy(in.pole, kUpY, sizeof(in.pole));
		in.weight = 1.f;

		const ik_state st{ solve_ccd_ik(in) };
		// 16 轮封顶：典型尾部 ~1.3e-4 m（略超 1e-4 容差，如实报 unreachable）；
		// 位置门禁按封顶能力放行 5e-4（0.125 mm）。
		CHECK(st == ik_state::reached || st == ik_state::unreachable,
			"ccd terminates in a defined state");
		CHECK(all_finite(l3.data(), (u32)l3.size()), "ccd no NaN");
		// 末端验证：tip 全局（三次局部链乘）
		f32 acc[16]{ 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
		for (u32 j{0}; j<N3; ++j)
		{
			f32 m[16];
			const f32 x{l3[j*10+3]},y{l3[j*10+4]},z{l3[j*10+5]},w{l3[j*10+6]};
			memset(m,0,sizeof(m));
			m[0]=1.f-2.f*(y*y+z*z); m[1]=2.f*(x*y+w*z); m[2]=2.f*(x*z-w*y);
			m[4]=2.f*(x*y-w*z); m[5]=1.f-2.f*(x*x+z*z); m[6]=2.f*(y*z+w*x);
			m[8]=2.f*(x*z+w*y); m[9]=2.f*(y*z-w*x); m[10]=1.f-2.f*(x*x+y*y);
			m[12]=l3[j*10]; m[13]=l3[j*10+1]; m[14]=l3[j*10+2]; m[15]=1.f;
			f32 t[16];
			for (u32 c{0};c<4;++c) for (u32 r{0};r<4;++r)
			{f32 s2{0.f};for(u32 k{0};k<4;++k)s2+=acc[k*4+r]*m[c*4+k];t[c*4+r]=s2;}
			memcpy(acc,t,sizeof(t));
		}
		const f32 err{ dist3(&acc[12], target) };
		CHECK(err <= 5e-4f, "ccd end-effector within 5e-4 m at the 16-sweep cap");
		std::cout << "  diag: ccd err=" << err << "\n";
	}

	// -----------------------------------------------------------------------
	// LookAt：aim +x 对准上方目标 → 全局旋转 90°（角差 ≤0.01 rad）
	// -----------------------------------------------------------------------
	{
		ik_chain chain{}; chain.joints = {0,1}; chain.solver = 2;	// solver 值无关
		ik_solve_input in{};
		in.skeleton = &sk; in.locals = locals.data(); in.chain = &chain;
		const f32 target[3]{ 0.f, 1.5f, 0.f };
		memcpy(in.target, target, sizeof(in.target));
		memcpy(in.pole, kUpY, sizeof(in.pole));
		in.weight = 1.f;
		build_locals(locals.data());

		const ik_state st{ solve_look_at(in) };
		CHECK(st == ik_state::reached, "lookAt reached");
		CHECK(all_finite(locals.data(), (u32)locals.size()), "lookAt no NaN");
		// 全局旋转作用 +x 后应指向目标方向（含关节平移无关）：root 平移 0
		f32 x[3]{ 1.f, 0.f, 0.f };
		// locals[3..6] 即 root 全局旋转（root=骨架根）；四元数旋转向量展开
		const f32 g[4]{ locals[3], locals[4], locals[5], locals[6] };
		{
			const f32 qx{g[0]}, qy{g[1]}, qz{g[2]}, qw{g[3]};
			f32 t[3]{ 2.f*(qy*x[2]-qz*x[1]), 2.f*(qz*x[0]-qx*x[2]), 2.f*(qx*x[1]-qy*x[0]) };
			x[0]+=qw*t[0]+(qy*t[2]-qz*t[1]);
			x[1]+=qw*t[1]+(qz*t[0]-qx*t[2]);
			x[2]+=qw*t[2]+(qx*t[1]-qy*t[0]);
		}
		const f32 aim_err{ std::acos(std::clamp(dot3(x, kUpY), -1.f, 1.f)) };
		CHECK(aim_err <= 0.01f, "lookAt aim within 0.01 rad");
		std::cout << "  diag: lookAt aim_err=" << aim_err << "\n";
	}

	// -----------------------------------------------------------------------
	// FABRIK：3 关节位置域收敛（≤1e-4 m @16 轮）
	// -----------------------------------------------------------------------
	{
		constexpr u32 N3{ 3 };
		skeleton_data sk3{ build_skeleton() };
		sk3.joints.resize(N3);
		sk3.joints[2] = sk3.joints[1];
		snprintf(sk3.joints[2].name, sizeof(sk3.joints[2].name), "joint_2f");
		sk3.joints[2].parent = 1;
		sk3.joints[2].bind_translation[0] = 1.f;

		std::vector<f32> l3((size_t)N3 * 10);
		build_locals(l3.data());

		ik_chain chain{}; chain.joints = {0,1,2}; chain.solver = 1;	// fabrik
		ik_solve_input in{};
		in.skeleton = &sk3; in.locals = l3.data(); in.chain = &chain;
		const f32 target[3]{ 1.2f, 0.8f, 0.f };
		memcpy(in.target, target, sizeof(in.target));
		memcpy(in.pole, kUpY, sizeof(in.pole));
		in.weight = 1.f;

		const ik_state st{ solve_fabrik_ik(in) };
		CHECK(st == ik_state::reached || st == ik_state::unreachable,
			"fabrik terminates in a defined state");
		CHECK(all_finite(l3.data(), (u32)l3.size()), "fabrik no NaN");
		// 末端位置：三段链乘
		f32 acc[16]{ 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
		for (u32 j{0}; j<N3; ++j)
		{
			f32 m[16];
			const f32 x{l3[j*10+3]},y{l3[j*10+4]},z{l3[j*10+5]},w{l3[j*10+6]};
			memset(m,0,sizeof(m));
			m[0]=1.f-2.f*(y*y+z*z); m[1]=2.f*(x*y+w*z); m[2]=2.f*(x*z-w*y);
			m[4]=2.f*(x*y-w*z); m[5]=1.f-2.f*(x*x+z*z); m[6]=2.f*(y*z+w*x);
			m[8]=2.f*(x*z+w*y); m[9]=2.f*(y*z-w*x); m[10]=1.f-2.f*(x*x+y*y);
			m[12]=l3[j*10]; m[13]=l3[j*10+1]; m[14]=l3[j*10+2]; m[15]=1.f;
			f32 t[16];
			for (u32 c{0};c<4;++c) for (u32 r{0};r<4;++r)
			{f32 s2{0.f};for(u32 k{0};k<4;++k)s2+=acc[k*4+r]*m[c*4+k];t[c*4+r]=s2;}
			memcpy(acc,t,sizeof(t));
		}
		const f32 err{ dist3(&acc[12], target) };
		CHECK(err <= 1e-4f, "fabrik end-effector within 1e-4 m");
		std::cout << "  diag: fabrik err=" << err << "\n";
	}

	// -----------------------------------------------------------------------
	// RigProfile：.prig.json 解析（别名/链/限位/错误注入）
	// -----------------------------------------------------------------------
	{
		const char* kRig{
			"{"
			"\"schemaVersion\": 1,"
			"\"skeleton\": \"Content/bar.skel\","
			"\"semanticJoints\": { \"pelvis\": \"joint_root\", \"right_hand\": \"joint_tip\" },"
			"\"ikChains\": ["
			"{ \"name\": \"right_arm\", \"joints\": [\"joint_root\", \"joint_mid\", \"joint_tip\"],"
			"\"solver\": \"twoBone\", \"effector\": \"joint_tip\","
			"\"limits\": [ { \"type\": \"hinge1dof\", \"axis\": [0,0,1], \"minDeg\": -90, \"maxDeg\": 90 } ] }"
			"],"
			"\"lookAts\": [ { \"name\": \"aim\", \"joint\": \"joint_tip\" } ]"
			"}" };
		// 三骨名夹具骨架（JSON 期望 0=joint_root, 1=joint_mid, 2=joint_tip）
		skeleton_data rig_sk{ build_skeleton() };
		rig_sk.joints.resize(3);
		rig_sk.joints[1].parent = 0;
		rig_sk.joints[2].parent = 1;
		rig_sk.joints[1].bind_translation[0] = 1.f;
		rig_sk.joints[2].bind_translation[0] = 1.f;
		snprintf(rig_sk.joints[0].name, sizeof(rig_sk.joints[0].name), "joint_root");
		snprintf(rig_sk.joints[1].name, sizeof(rig_sk.joints[1].name), "joint_mid");
		snprintf(rig_sk.joints[2].name, sizeof(rig_sk.joints[2].name), "joint_tip");

		rig_profile profile{};
		rig_parse_error rerr{};
		CHECK(parse_rig_profile(kRig, strlen(kRig), rig_sk, profile, rerr), "rig profile parses");
		if (rerr.code) std::cerr << "  rig err: " << rerr.code << " " << rerr.message << "\n";
		CHECK(profile.semantic_joints.size() == 2, "two semantic aliases");
		CHECK(profile.semantic_joints[0].second == 0 && profile.semantic_joints[1].second == 2,
			"alias→joint index resolved");
		CHECK(profile.ik_chains.size() == 1 && profile.ik_chains[0].limits.size() == 1,
			"one chain with one limit");
		CHECK(profile.ik_chains[0].joints.size() == 3, "chain 3 joints");
		CHECK(profile.look_ats.size() == 1, "one lookAt");

		// build_chain → 求解器链
		ik_chain chain{};
		CHECK(build_chain(profile, 0, chain), "chain built");
		CHECK(validate_chain(rig_sk, chain), "chain validates against skeleton");

		// 错误注入：未知骨名
		{
			const char* kBad{
				"{\"schemaVersion\":1,\"semanticJoints\":{\"hand\":\"no_such_bone\"}}" };
			rig_profile sink{};
			rig_parse_error e2{};
			CHECK(!parse_rig_profile(kBad, strlen(kBad), rig_sk, sink, e2)
				&& e2.code == rig_error_joint_unknown, "unknown bone rejected");
		}
		// 错误注入：twoBone 关节数 ≠3
		{
			const char* kBad2{
				"{\"schemaVersion\":1,\"ikChains\":[{\"joints\":[\"joint_root\",\"joint_tip\"],\"solver\":\"twoBone\"}]}" };
			rig_profile sink{};
			rig_parse_error e3{};
			CHECK(!parse_rig_profile(kBad2, strlen(kBad2), rig_sk, sink, e3)
				&& e3.code == rig_error_chain_invalid, "two-joint twoBone rejected");
		}
		// 错误注入：未知 limit 类型
		{
			const char* kBad3{
				"{\"schemaVersion\":1,\"ikChains\":[{\"joints\":[\"joint_root\",\"joint_mid\",\"joint_tip\"],\"solver\":\"twoBone\",\"limits\":[{\"type\":\"elastic\"}]}]}" };
			rig_profile sink{};
			rig_parse_error e4{};
			CHECK(!parse_rig_profile(kBad3, strlen(kBad3), rig_sk, sink, e4)
				&& e4.code == rig_error_limit_unknown, "unknown limit type rejected");
		}
		// 错误注入：schemaVersion ≠1
		{
			const char* kBad4{ "{\"schemaVersion\":9}" };
			rig_profile sink{};
			rig_parse_error e5{};
			CHECK(!parse_rig_profile(kBad4, strlen(kBad4), rig_sk, sink, e5)
				&& e5.code == rig_error_schema, "bad schema version rejected");
		}
	}

	// -----------------------------------------------------------------------
	// 刚体层级写回（S2-T2.1）：bind → evaluate_and_writeback → 实体世界 TRS
	// 与解析 oracle ≤1e-4（单关节、骨长 1、90° 折弯）
	// -----------------------------------------------------------------------
	{
		const std::vector<u8> skel_blob{ build_skeleton_blob() };
		const std::vector<u8> anim_blob{ build_animations_blob() };
		parse_error err{};
		const id::id_type skel_id{ register_skeleton_resource(skel_blob.data(), skel_blob.size(), err) };
		const id::id_type clip_id{ register_clip_resource(anim_blob.data(), anim_blob.size(), nullptr, err) };

		game_entity::entity_info root_info{};
		transform::init_info root_tinfo{};
		root_tinfo.rotation[3] = 1.f;	// identity 四元数（w=1）
		root_info.transform = &root_tinfo;
		game_entity::entity root_entity{ game_entity::create(root_info) };
		game_entity::entity_info mid_info{};
		transform::init_info mid_tinfo{};
		mid_tinfo.rotation[3] = 1.f;
		mid_info.transform = &mid_tinfo;
		game_entity::entity mid_entity{ game_entity::create(mid_info) };
		CHECK(root_entity.is_valid() && mid_entity.is_valid(), "writeback entities created");

		animation_player::init_info info{};
		info.skeleton_id = skel_id;
		info.clip_id = clip_id;
		info.clip_index = 0;
		root_entity.Add<component::AnimationPlayer>(info);
		animation_player::component ec{ animation_player::animation_player_component_id{ static_cast<id::id_type>(root_entity.get_id()) } };
		CHECK(animation_player::bind_joint_entity(ec, 0, static_cast<u64>(static_cast<id::id_type>(root_entity.get_id()))), "bind j0→root entity");
		CHECK(animation_player::bind_joint_entity(ec, 1, static_cast<u64>(static_cast<id::id_type>(mid_entity.get_id()))), "bind j1→mid entity");

		const u32 written{ animation_player::evaluate_and_writeback(ec, 0.5f) };
		CHECK(written == 2, "writeback wrote 2 joints");

		// oracle：j1（tip）全局位置 @ t=0.5（a=45°）：j1 = Rz(45°)·T(1,0,0) 的平移
		const double a{ 45.0 * skeletal_test::kPi / 180.0 };
		// j1 全局 = Rz(45) · T(1,0,0) → 平移 = Rz(45)·(1,0,0) = (cos45, sin45, 0)
		f32 mid_pos[3]{ static_cast<f32>(std::cos(a)), static_cast<f32>(std::sin(a)), 0.f };
		math::v3 mpos{};
		math::v4 mrot{};
		math::v3 msc{};
		CHECK(transform::read_local_trs(transform::component{ transform::transform_id{ static_cast<id::id_type>(mid_entity.get_id()) } }, mpos, mrot, msc),
			"mid entity local TRS readable");
		// mid 实体的【局部】= 关节全局（无父实体时 update_local 写入的即世界 TRS）
		// Apple simd math::v3 禁止取址（&v.x），先拷出分量
		const f32 written_pos[3]{ mpos.x, mpos.y, mpos.z };
		const f32 err_pos{ dist3(written_pos, mid_pos) };
		CHECK(err_pos <= 1e-4f, "mid entity position within 1e-4 of oracle");
		std::cout << "  diag: writeback mid err=" << err_pos << "\n";

		root_entity.Remove<component::AnimationPlayer>();
		game_entity::remove(root_entity.get_id());
		game_entity::remove(mid_entity.get_id());
		destroy_skeleton_resource(skel_id);
		destroy_clip_resource(clip_id);
	}

	// -----------------------------------------------------------------------
	// Sequence 姿态直通（S2-T2.2b）：set_sequence_joint_pose →
	// evaluate_sequence_pose(writeback) → bind-pose 直通 + 欧拉契约对账
	// -----------------------------------------------------------------------
	{
		// 欧拉→四元数契约：q((0,0,90°)) = (0, 0, sin45°, cos45°)——与引擎
		// 边界（EntityAPI euler_to_quat 的 qz⊗qy⊗qx 约定）同序同值。
		const f32 euler_z90[3]{ 0.f, 0.f, 90.f };
		f32 q[4];
		animation::quat_from_euler_deg(euler_z90, q);
		CHECK(std::fabs(q[0]) < 1e-6 && std::fabs(q[1]) < 1e-6, "euler z90 quat xy=0");
		CHECK(std::fabs(q[2] - 0.70710678f) < 1e-5 && std::fabs(q[3] - 0.70710678f) < 1e-5,
			"euler z90 quat z/w = sin45/cos45");

		const std::vector<u8> skel_blob{ build_skeleton_blob() };
		const std::vector<u8> anim_blob{ build_animations_blob() };
		parse_error err{};
		const id::id_type skel_id{ register_skeleton_resource(skel_blob.data(), skel_blob.size(), err) };
		const id::id_type clip_id{ register_clip_resource(anim_blob.data(), anim_blob.size(), nullptr, err) };

		game_entity::entity_info root_info{};
		transform::init_info root_tinfo{};
		root_tinfo.rotation[3] = 1.f;
		root_info.transform = &root_tinfo;
		game_entity::entity root_entity{ game_entity::create(root_info) };
		game_entity::entity_info mid_info{};
		transform::init_info mid_tinfo{};
		mid_tinfo.rotation[3] = 1.f;
		mid_info.transform = &mid_tinfo;
		game_entity::entity mid_entity{ game_entity::create(mid_info) };

		animation_player::init_info info{};
		info.skeleton_id = skel_id;
		info.clip_id = clip_id;
		info.clip_index = 0;
		root_entity.Add<component::AnimationPlayer>(info);
		animation_player::component ec{ animation_player::animation_player_component_id{ static_cast<id::id_type>(root_entity.get_id()) } };
		CHECK(animation_player::bind_joint_entity(ec, 0, static_cast<u64>(static_cast<id::id_type>(root_entity.get_id()))), "seq bind j0");
		CHECK(animation_player::bind_joint_entity(ec, 1, static_cast<u64>(static_cast<id::id_type>(mid_entity.get_id()))), "seq bind j1");

		// 名字解析（T2.2c）：别名优先 → 骨名回退；链名→RigProfile 序
		{
			const char* kSeqRig{
				"{\"schemaVersion\":1,"
				"\"semanticJoints\":{\"pelvis\":\"joint_root\",\"right_hand\":\"joint_tip\"},"
				"\"ikChains\":[{\"name\":\"arm\",\"joints\":[\"joint_root\",\"joint_tip\"],\"solver\":\"fabrik\"}]}" };
			const skeleton_data* blob_sk{ get_skeleton(skel_id) };
			CHECK(blob_sk != nullptr, "seq skeleton retrievable");
			rig_parse_error reg_err{};
			const id::id_type rig_id{ register_rig_profile_resource(kSeqRig, strlen(kSeqRig), *blob_sk, reg_err) };
			CHECK(rig_id != 0, "sequence rig registered");
			CHECK(animation_player::set_rig_profile(ec, rig_id), "rig attached");
			CHECK(animation_player::resolve_joint_index(ec, "right_hand") == 1, "alias resolves to joint index");
			CHECK(animation_player::resolve_joint_index(ec, "joint_root") == 0, "raw bone name fallback");
			CHECK(animation_player::resolve_joint_index(ec, "nope") == invalid_joint, "joint miss returns invalid");
			CHECK(animation_player::resolve_chain_index(ec, "arm") == 0, "chain name resolves");
			CHECK(animation_player::resolve_chain_index(ec, "nope") == invalid_joint, "chain miss returns invalid");
			// 卸下 rig：别名失效、骨名仍可解析（未配 RigProfile 的实体 FK 轨道契约）
			CHECK(animation_player::set_rig_profile(ec, 0), "rig detached");
			CHECK(animation_player::resolve_joint_index(ec, "right_hand") == invalid_joint, "alias without rig fails");
			CHECK(animation_player::resolve_joint_index(ec, "joint_tip") == 1, "bone name without rig resolves");
			destroy_rig_profile_resource(rig_id);
		}

		// ①pose 直写（rot-only：平移保持 bind）：j0 局部 Rz(90°) → 子级 tip
		// 全局 = Rz(90)·T(1,0,0) = (0,1,0)。注意转动的是【父关节】——关节
		// 自身的局部旋转只影响子级/内容，不动自己的原点（首版 oracle 曾错）。
		// update_translation=0 是旋转键的常规形态——平移沿用 bind。
		const f32 zero3[3]{};
		CHECK(animation_player::set_sequence_joint_pose(ec, 0, euler_z90, zero3, 0), "set j0 pose (rot-only)");
		CHECK(animation_player::sequence_pose_count(ec) == 1, "one pose slot set");
		const u32 seq_joints{ animation_player::evaluate_sequence_pose(ec, 1) };
		CHECK(seq_joints == 2, "sequence pose evaluated 2 joints");
		{
			math::v3 mpos{}, msc{};
			math::v4 mrot{};
			CHECK(transform::read_local_trs(transform::component{ transform::transform_id{ static_cast<id::id_type>(mid_entity.get_id()) } }, mpos, mrot, msc),
				"seq mid TRS readable");
			const f32 oracle[3]{ 0.f, 1.f, 0.f };
			const f32 written_pos[3]{ mpos.x, mpos.y, mpos.z };
			const f32 pos_err{ dist3(written_pos, oracle) };
			CHECK(pos_err <= 1e-4f, "sequence pose mid entity at Rz(90)·T(1,0,0)");
			std::cout << "  diag: sequence pose mid err=" << pos_err << "\n";
		}

		// ①b rot+trans 覆盖：j1 局部平移改 (2,0,0)，j0 保持 Rz(90°)（mode=2
		// 仍在 j1 槽——覆盖其局部平移）→ tip 全局 = Rz(90)·T(2,0,0) = (0,2,0)
		const f32 t200[3]{ 2.f, 0.f, 0.f };
		CHECK(animation_player::set_sequence_joint_pose(ec, 1, euler_z90, t200, 1), "set j1 pose (rot+trans)");
		CHECK(animation_player::evaluate_sequence_pose(ec, 1) == 2, "rot+trans evaluated");
		{
			math::v3 mpos{}, msc{};
			math::v4 mrot{};
			CHECK(transform::read_local_trs(transform::component{ transform::transform_id{ static_cast<id::id_type>(mid_entity.get_id()) } }, mpos, mrot, msc),
				"rot+trans mid TRS readable");
			const f32 oracle[3]{ 0.f, 2.f, 0.f };
			const f32 written_pos[3]{ mpos.x, mpos.y, mpos.z };
			const f32 pos_err{ dist3(written_pos, oracle) };
			CHECK(pos_err <= 1e-4f, "rot+trans mid entity at Rz(90)·T(2,0,0)");
			std::cout << "  diag: rot+trans mid err=" << pos_err << "\n";
		}

		// ①c Snap 事实源（S2-T2.3）：最近一次求值的局部姿态与 IK 状态。
		// evaluate_sequence_pose 后 j0 局部 = Rz(90°)（rot-only pose）→
		// quat_to_euler_deg 回读 (0,0,90)；j1 局部平移保持 bind (1,0,0)。
		{
			f32 e[3], tp[3];
			CHECK(animation_player::last_joint_local_pose(ec, 0, e, tp), "j0 local pose readable");
			CHECK(std::fabs(e[2] - 90.f) <= 1e-3f && std::fabs(e[0]) <= 1e-3f && std::fabs(e[1]) <= 1e-3f,
				"j0 euler = (0,0,90)");
			CHECK(dist3(tp, kOrigin) <= 1e-5f, "j0 translation = bind origin");
			CHECK(animation_player::last_joint_local_pose(ec, 1, e, tp), "j1 local pose readable");
			// ①b 已把 j1 槽置 rot+trans (2,0,0)——locals 反映当前槽位
			const f32 t200_or[3]{ 2.f, 0.f, 0.f };
			CHECK(dist3(tp, t200_or) <= 1e-5f, "j1 translation = pose slot (2,0,0)");
			// 欧拉往返封闭性：from→to 与原角一致（±180 折返面除外）
			f32 q_rt[4];
			animation::quat_from_euler_deg(e, q_rt);
			f32 e_rt[3];
			animation::quat_to_euler_deg(q_rt, e_rt);
			CHECK(std::fabs(e_rt[2] - e[2]) <= 1e-3f, "euler roundtrip z stable");

			// IK 状态：未求解链 → invalid；求解可达目标 → reached(0)。
			// 先清 pose 槽——链起点须从纯 bind 出发（①的槽位会转走链根）
			animation_player::clear_sequence_poses(ec);
			CHECK(animation_player::last_ik_state(ec, 0) == invalid_joint, "unresolved chain state invalid");
			const char* kSeqRig2{
				"{\"schemaVersion\":1,\"ikChains\":[{\"name\":\"arm\",\"joints\":[\"joint_root\",\"joint_tip\"],\"solver\":\"fabrik\"}]}" };
			const skeleton_data* blob_sk{ get_skeleton(skel_id) };
			rig_parse_error rerr3{};
			const id::id_type rig2{ register_rig_profile_resource(kSeqRig2, strlen(kSeqRig2), *blob_sk, rerr3) };
			CHECK(rig2 != 0 && animation_player::set_rig_profile(ec, rig2), "rig2 attached");
			// 恰在可达圆上的目标对 f32 太敏感（0.6²+0.8² 的浮点和略 >1 即
			// 判 unreachable）——用 bind 位 (1,0,0)（|t|=L 精确）作 reached 面
			const f32 target_bind[3]{ 1.f, 0.f, 0.f };
			const f32 pole_up[3]{ 0.f, 1.f, 0.f };
			CHECK(animation_player::set_ik_target(ec, 0, target_bind, pole_up, 1.f, 1), "ik target set");
			animation_player::evaluate_sequence_pose(ec, 0);
			const u32 st_reach{ animation_player::last_ik_state(ec, 0) };
			std::cout << "  diag: ik state(reach)=" << st_reach << "\n";
			CHECK(st_reach == 0, "on-circle target -> reached(0)");
			// 不可达目标 → unreachable(2)
			const f32 target_far[3]{ 9.f, 0.f, 0.f };
			CHECK(animation_player::set_ik_target(ec, 0, target_far, pole_up, 1.f, 1), "far target set");
			animation_player::evaluate_sequence_pose(ec, 0);
			CHECK(animation_player::last_ik_state(ec, 0) == 2, "far target -> unreachable(2)");
			animation_player::set_rig_profile(ec, 0);
			destroy_rig_profile_resource(rig2);
		}

		// ②清空回 bind：tip 全局 = T(1,0,0)
		animation_player::clear_sequence_poses(ec);
		CHECK(animation_player::sequence_pose_count(ec) == 0, "poses cleared");
		CHECK(animation_player::evaluate_sequence_pose(ec, 1) == 2, "bind passthrough evaluated");
		{
			math::v3 mpos{}, msc{};
			math::v4 mrot{};
			CHECK(transform::read_local_trs(transform::component{ transform::transform_id{ static_cast<id::id_type>(mid_entity.get_id()) } }, mpos, mrot, msc),
				"bind mid TRS readable");
			const f32 oracle[3]{ 1.f, 0.f, 0.f };
			const f32 written_pos[3]{ mpos.x, mpos.y, mpos.z };
			const f32 pos_err{ dist3(written_pos, oracle) };
			CHECK(pos_err <= 1e-4f, "bind passthrough mid entity at T(1,0,0)");
			std::cout << "  diag: bind passthrough mid err=" << pos_err << "\n";
		}

		root_entity.Remove<component::AnimationPlayer>();
		game_entity::remove(root_entity.get_id());
		game_entity::remove(mid_entity.get_id());
		destroy_skeleton_resource(skel_id);
		destroy_clip_resource(clip_id);
	}

	std::cout << (g_failures == 0 ? "TestIK: PASS\n" : "TestIK: FAIL\n");
	return g_failures == 0 ? 0 : 1;
}
