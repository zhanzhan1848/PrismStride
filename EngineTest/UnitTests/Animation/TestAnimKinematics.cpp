// character-animation S4-B4.3：烘焙姿态运动学自检（穿地 / 限位超限 / 抽搐），跨平台 Headless 单测。
//   A02：注入穿地/超限/抽搐动作，必须 100% 检出，并给出违例帧号与关节。
#include "Animation/AnimKinematics.h"
#include "Animation/IK.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace
{
	int g_failures = 0;

#define CHECK(cond, msg)                                                     \
	do {                                                                     \
		if (!(cond)) {                                                       \
			std::cerr << "CHECK FAILED: " << msg << " (line " << __LINE__    \
			          << ")\n";                                              \
			++g_failures;                                                    \
		}                                                                    \
	} while (0)

	using namespace prism::animation;

	// 三关节臂：shoulder(root, y=0) ─ elbow(bind ty=1) ─ hand(bind ty=1)
	skeleton_data MakeArmSkeleton()
	{
		skeleton_data sk{};
		sk.joints.resize(3);
		auto init_joint = [](skeleton_joint& j, const char* name, u32 parent, float ty) {
			std::memset(&j, 0, sizeof(j));
			std::strncpy(j.name, name, sizeof(j.name) - 1);
			j.parent = parent;
			j.bind_translation[1] = ty;
			j.bind_rotation[3] = 1.f;
			j.bind_scale[0] = j.bind_scale[1] = j.bind_scale[2] = 1.f;
			j.inverse_bind[0] = j.inverse_bind[5] = j.inverse_bind[10] = j.inverse_bind[15] = 1.f;
		};
		init_joint(sk.joints[0], "shoulder", invalid_joint, 0.f);
		init_joint(sk.joints[1], "elbow", 0u, 1.f);
		init_joint(sk.joints[2], "hand", 1u, 1.f);
		return sk;
	}

	// 绕 Z 轴 angle_deg 的四元数（x,y,z,w）
	void QuatZ(float angle_deg, float out[4])
	{
		const float r{ angle_deg * 3.14159265358979323846f / 360.f };
		out[0] = 0.f; out[1] = 0.f; out[2] = std::sin(r); out[3] = std::cos(r);
	}

	// 旋转轨：times/angles_deg 一一对应，线性插值
	anim_track MakeRotTrack(u32 joint, const std::vector<float>& times, const std::vector<float>& angles_deg)
	{
		anim_track t{};
		t.joint = joint;
		t.target = 1;		// 旋转
		t.interpolation = 1;	// 线性
		t.times = times;
		for (float a : angles_deg)
		{
			float q[4];
			QuatZ(a, q);
			t.values.insert(t.values.end(), q, q + 4);
		}
		return t;
	}

	clip_data MakeClip(const char* name, float duration, std::vector<anim_track> tracks)
	{
		clip_data c{};
		std::strncpy(c.name, name, sizeof(c.name) - 1);
		c.duration = duration;
		c.tracks = std::move(tracks);
		return c;
	}

	// elbow 限位 [-30, 30]（绕 Z），hand 无限位
	rig_profile MakeElbowLimitRig()
	{
		rig_profile rig{};
		rig_ik_chain chain{};
		std::strncpy(chain.name, "arm", sizeof(chain.name) - 1);
		chain.joints = { 0u, 1u, 2u };
		chain.solver = 0u;
		ik_limit lim{};
		lim.kind = ik_limit::hinge1dof;
		lim.axis[0] = 0.f; lim.axis[1] = 0.f; lim.axis[2] = 1.f;
		lim.min_deg = -30.f;
		lim.max_deg = 30.f;
		chain.limits = { lim, ik_limit{} };
		rig.ik_chains.push_back(chain);
		return rig;
	}

	// 烘焙（无分层）；失败返回 false
	bool Bake(const skeleton_data& sk, const clip_data& clip, float fps, baked_clip& out)
	{
		std::vector<clip_data> clips{ clip };
		gltf_error err{};
		return bake_layered_clip(sk, clips, 0, nullptr, nullptr, fps, out, err) && err.code == gltf_ok;
	}

	kinematic_thresholds Defaults()
	{
		return kinematic_thresholds{};	// -0.005 m / 0.01 deg / 720 deg/s
	}

	u32 CountJoint(const kinematic_report& rep, kinematic_kind kind, u32 joint)
	{
		u32 n{ 0 };
		for (const auto& v : rep.violations)
			if (v.kind == kind && v.joint == joint) ++n;
		return n;
	}

	bool AllJointsIn(const kinematic_report& rep, kinematic_kind kind, const std::vector<u32>& allowed)
	{
		for (const auto& v : rep.violations)
		{
			if (v.kind != kind) continue;
			if (std::find(allowed.begin(), allowed.end(), v.joint) == allowed.end()) return false;
		}
		return true;
	}
}

int main()
{
	const skeleton_data sk{ MakeArmSkeleton() };

	// ---- A) 干净姿态：零违例；无 rig 时限位跳过 ----
	{
		baked_clip b{};
		CHECK(Bake(sk, MakeClip("rest", 1.f, {}), 10.f, b), "A rest bake ok");
		kinematic_report rep{};
		CHECK(validate_baked_kinematics(sk, b, nullptr, Defaults(), rep), "A validate ok");
		CHECK(rep.total() == 0u, "A rest pose has no violations");
		CHECK(!rep.limit_checked, "A no rig → limit check skipped");
		CHECK(rep.frame_count == b.frame_count(), "A frame count echoed");

		const rig_profile rig{ MakeElbowLimitRig() };
		kinematic_report rep2{};
		CHECK(validate_baked_kinematics(sk, b, &rig, Defaults(), rep2) && rep2.limit_checked && rep2.total() == 0u,
			"A rest pose with rig: limit checked, zero violations");
	}

	// ---- B) 穿地：shoulder 绕 Z 旋转 120° → elbow/hand 进入 y<0；shoulder(y=0) 不判 ----
	{
		baked_clip b{};
		CHECK(Bake(sk, MakeClip("below", 1.f, { MakeRotTrack(0, { 0.f, 1.f }, { 120.f, 120.f }) }), 10.f, b),
			"B below-ground bake ok");
		kinematic_report rep{};
		CHECK(validate_baked_kinematics(sk, b, nullptr, Defaults(), rep), "B validate ok");
		CHECK(rep.ground_count == 2u * b.frame_count(), "B elbow+hand penetrate every frame (100% detection)");
		CHECK(AllJointsIn(rep, kinematic_kind::ground_penetration, { 1u, 2u }), "B only elbow/hand flagged");
		CHECK(CountJoint(rep, kinematic_kind::ground_penetration, 0u) == 0u, "B shoulder at y=0 not flagged");
		bool value_below{ true };
		for (const auto& v : rep.violations) if (!(v.value < -0.005f)) value_below = false;
		CHECK(value_below, "B reported value is below ground_y");

		// 阈值覆盖：ground_y = -2 → 不再穿地
		kinematic_thresholds loose{};
		loose.ground_y = -2.f;
		kinematic_report rep2{};
		CHECK(validate_baked_kinematics(sk, b, nullptr, loose, rep2) && rep2.ground_count == 0u,
			"B threshold override ground_y=-2 clears violations");
	}

	// ---- C) 限位：elbow 恒 60°，限位 [-30,30] → 每帧超限；20° 不超；容差边界 ----
	{
		const rig_profile rig{ MakeElbowLimitRig() };
		baked_clip b60{};
		CHECK(Bake(sk, MakeClip("bend60", 1.f, { MakeRotTrack(1, { 0.f, 1.f }, { 60.f, 60.f }) }), 10.f, b60),
			"C bend60 bake ok");
		kinematic_report rep{};
		CHECK(validate_baked_kinematics(sk, b60, &rig, Defaults(), rep), "C validate ok");
		CHECK(rep.limit_count == b60.frame_count(), "C elbow 60° over limit every frame");
		CHECK(AllJointsIn(rep, kinematic_kind::joint_limit, { 1u }), "C only elbow flagged for limit");
		bool near_60{ true };
		bool bound_30{ true };
		for (const auto& v : rep.violations)
		{
			if (v.kind != kinematic_kind::joint_limit) continue;
			if (std::fabs(v.value - 60.f) > 1e-2f) near_60 = false;
			if (std::fabs(v.limit - 30.f) > 1e-6f) bound_30 = false;
		}
		CHECK(near_60, "C measured angle ≈ 60°");
		CHECK(bound_30, "C violated bound reported as 30°");
		CHECK(rep.ground_count == 0u && rep.speed_count == 0u, "C no ground/speed noise from pure bend");

		baked_clip b20{};
		CHECK(Bake(sk, MakeClip("bend20", 1.f, { MakeRotTrack(1, { 0.f, 1.f }, { 20.f, 20.f }) }), 10.f, b20),
			"C bend20 bake ok");
		kinematic_report rep20{};
		CHECK(validate_baked_kinematics(sk, b20, &rig, Defaults(), rep20) && rep20.limit_count == 0u,
			"C elbow 20° within limit → zero limit violations");

		// 容差：30.2° 相对 30° 超 0.2°；默认容差 0.01° 应判违例，放宽到 0.5° 应放行
		baked_clip b302{};
		CHECK(Bake(sk, MakeClip("bend302", 1.f, { MakeRotTrack(1, { 0.f, 1.f }, { 30.2f, 30.2f }) }), 10.f, b302),
			"C bend30.2 bake ok");
		kinematic_report strict{};
		validate_baked_kinematics(sk, b302, &rig, Defaults(), strict);
		CHECK(strict.limit_count == b302.frame_count(), "C 30.2° violates default tolerance 0.01°");
		kinematic_thresholds relaxed{};
		relaxed.limit_tolerance_deg = 0.5f;
		kinematic_report lax{};
		validate_baked_kinematics(sk, b302, &rig, relaxed, lax);
		CHECK(lax.limit_count == 0u, "C tolerance override 0.5° accepts 30.2°");
	}

	// ---- D) 角速度：快速 90°/0.1s 超 720°/s；慢速 90°/1s 不超；阈值覆盖 ----
	{
		baked_clip fast{};
		CHECK(Bake(sk, MakeClip("snap", 0.1f, { MakeRotTrack(1, { 0.f, 0.1f }, { 0.f, 90.f }) }), 60.f, fast),
			"D fast bake ok");
		kinematic_report rf{};
		validate_baked_kinematics(sk, fast, nullptr, Defaults(), rf);
		CHECK(rf.speed_count > 0u, "D 90° in 0.1s flagged (> 720°/s)");
		CHECK(AllJointsIn(rf, kinematic_kind::angular_speed, { 1u }), "D only the snapping elbow flagged");

		baked_clip slow{};
		CHECK(Bake(sk, MakeClip("slow", 1.f, { MakeRotTrack(1, { 0.f, 1.f }, { 0.f, 90.f }) }), 60.f, slow),
			"D slow bake ok");
		kinematic_report rs{};
		validate_baked_kinematics(sk, slow, nullptr, Defaults(), rs);
		CHECK(rs.speed_count == 0u, "D 90° in 1s (90°/s) not flagged");

		kinematic_thresholds tight{};
		tight.max_angular_speed_deg_s = 80.f;
		kinematic_report rt{};
		validate_baked_kinematics(sk, slow, nullptr, tight, rt);
		CHECK(rt.speed_count > 0u, "D threshold override 80°/s flags 90°/s motion");
	}

	// ---- E) 抽搐（A02）：fps 10，elbow 每 0.1s 在 0°/90° 间跳变 → 每个相邻帧对都判违例 ----
	{
		std::vector<float> times;
		std::vector<float> angles;
		for (u32 k{ 0 }; k <= 10; ++k)
		{
			times.push_back(static_cast<float>(k) / 10.f);
			angles.push_back((k % 2u) ? 90.f : 0.f);
		}
		baked_clip jit{};
		CHECK(Bake(sk, MakeClip("jitter", 1.f, { MakeRotTrack(1, times, angles) }), 10.f, jit), "E jitter bake ok");
		kinematic_report rep{};
		validate_baked_kinematics(sk, jit, nullptr, Defaults(), rep);
		CHECK(rep.speed_count == 10u, "E every frame-to-frame jump detected (10 of 10)");
		CHECK(AllJointsIn(rep, kinematic_kind::angular_speed, { 1u }), "E jitter attributed to elbow");
		bool frames_ok{ true };
		for (const auto& v : rep.violations)
		{
			if (v.kind != kinematic_kind::angular_speed) continue;
			if (v.frame == 0u || v.value < 720.f) frames_ok = false;
			if (std::fabs(v.time - jit.times[v.frame]) > 1e-6f) frames_ok = false;
		}
		CHECK(frames_ok, "E violations carry frame index >=1, time and speed above limit");
	}

	// ---- F) 输入不一致：烘焙关节数与骨架不符 → validate 返回 false ----
	{
		baked_clip b{};
		CHECK(Bake(sk, MakeClip("rest", 1.f, {}), 10.f, b), "F bake ok");
		b.joint_count = 2u;
		kinematic_report rep{};
		CHECK(!validate_baked_kinematics(sk, b, nullptr, Defaults(), rep), "F joint-count mismatch rejected");
	}

	// ---- G) JSON：ok/计数/关节名；截断标记 ----
	{
		baked_clip jit{};
		std::vector<float> times;
		std::vector<float> angles;
		for (u32 k{ 0 }; k <= 10; ++k)
		{
			times.push_back(static_cast<float>(k) / 10.f);
			angles.push_back((k % 2u) ? 90.f : 0.f);
		}
		CHECK(Bake(sk, MakeClip("jitter", 1.f, { MakeRotTrack(1, times, angles) }), 10.f, jit), "G bake ok");
		kinematic_report rep{};
		validate_baked_kinematics(sk, jit, nullptr, Defaults(), rep);
		gltf_error ok_err{};
		const std::string json{ kinematic_report_to_json(sk, Defaults(), rep, ok_err, true, 256u) };
		CHECK(json.find("\"ok\":false") != std::string::npos, "G json ok=false when violations");
		CHECK(json.find("\"angularSpeed\":10") != std::string::npos, "G json counts angularSpeed=10");
		CHECK(json.find("\"jointName\":\"elbow\"") != std::string::npos, "G json names the joint");
		CHECK(json.find("\"violationsTruncated\":false") != std::string::npos, "G json not truncated at 256");

		const std::string cut{ kinematic_report_to_json(sk, Defaults(), rep, ok_err, true, 3u) };
		CHECK(cut.find("\"violationsTruncated\":true") != std::string::npos, "G json truncation flagged");
		size_t listed{ 0 };
		for (size_t p{ cut.find("\"kind\":") }; p != std::string::npos; p = cut.find("\"kind\":", p + 1)) ++listed;
		CHECK(listed == 3u, "G json lists exactly max_listed violations");
		CHECK(cut.find("\"angularSpeed\":10") != std::string::npos, "G counts stay full when truncated");

		kinematic_report clean{};
		baked_clip rest{};
		CHECK(Bake(sk, MakeClip("rest", 1.f, {}), 10.f, rest), "G rest bake ok");
		validate_baked_kinematics(sk, rest, nullptr, Defaults(), clean);
		const std::string cj{ kinematic_report_to_json(sk, Defaults(), clean, ok_err, true, 256u) };
		CHECK(cj.find("\"ok\":true") != std::string::npos, "G json ok=true on clean pose");
	}

	if (g_failures)
	{
		std::cerr << g_failures << " failure(s)\n";
		return 1;
	}
	std::cout << "TestAnimKinematics: OK\n";
	return 0;
}
