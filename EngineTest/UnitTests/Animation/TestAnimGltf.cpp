// character-animation S3-T3.3：烘焙导出标准 glTF 2.0 + 重导入对账（跨平台 Headless 单测）。
//   A01：导出 → 重导入 姿态误差 ≤ 1e-4
//   A02：重导入改名节点 → 结构化失配/图层修复表，图层不被清零
#include "Animation/AnimGltf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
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

	bool Near(float a, float b, float eps = 1e-4f)
	{
		return std::fabs(a - b) <= eps;
	}

	// pelvis(root) ─ upper_arm(bind ty=1)
	prism::animation::skeleton_data MakeSkeleton()
	{
		using namespace prism::animation;
		skeleton_data sk{};
		sk.joints.resize(2);
		auto init_joint = [](skeleton_joint& j, const char* name, u32 parent, float ty) {
			std::memset(&j, 0, sizeof(j));
			std::strncpy(j.name, name, sizeof(j.name) - 1);
			j.parent = parent;
			j.bind_translation[1] = ty;
			j.bind_rotation[3] = 1.f;
			j.bind_scale[0] = j.bind_scale[1] = j.bind_scale[2] = 1.f;
			j.inverse_bind[0] = j.inverse_bind[5] = j.inverse_bind[10] = j.inverse_bind[15] = 1.f;
		};
		init_joint(sk.joints[0], "pelvis", invalid_joint, 0.f);
		init_joint(sk.joints[1], "upper_arm", 0u, 1.f);
		return sk;
	}

	// 基础 clip：pelvis 平移 0→1、缩放 1→2；upper_arm 绕 Z 旋转 90°（线性键）。
	prism::animation::clip_data MakeBaseClip(float duration)
	{
		using namespace prism::animation;
		clip_data c{};
		std::strncpy(c.name, "base", sizeof(c.name) - 1);
		c.duration = duration;

		anim_track pt{};
		pt.joint = 0; pt.target = 0; pt.interpolation = 1;
		pt.times = { 0.f, duration };
		pt.values = { 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
		c.tracks.push_back(pt);

		anim_track ps{};
		ps.joint = 0; ps.target = 2; ps.interpolation = 1;
		ps.times = { 0.f, duration };
		ps.values = { 1.f, 1.f, 1.f, 2.f, 2.f, 2.f };
		c.tracks.push_back(ps);

		const float h = 0.70710678f;
		anim_track ur{};
		ur.joint = 1; ur.target = 1; ur.interpolation = 1;
		ur.times = { 0.f, duration };
		ur.values = { 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, h, h };
		c.tracks.push_back(ur);
		return c;
	}

	// 叠加 clip：upper_arm 平移固定到 (2,0,0)（Override 目标）。
	prism::animation::clip_data MakeArmTranslateClip(float x, float y, float z)
	{
		using namespace prism::animation;
		clip_data c{};
		std::strncpy(c.name, "layer", sizeof(c.name) - 1);
		c.duration = 1.f;
		anim_track t{};
		t.joint = 1; t.target = 0; t.interpolation = 1;
		t.times = { 0.f, 1.f };
		t.values = { x, y, z, x, y, z };
		c.tracks.push_back(t);
		return c;
	}

	// 仅含一个 pelvis 平移轨（常量 x）的 clip：用作 crossfade 目标。
	prism::animation::clip_data MakeConstPelvisClip(float x)
	{
		using namespace prism::animation;
		clip_data c{};
		std::strncpy(c.name, "to", sizeof(c.name) - 1);
		c.duration = 1.f;
		anim_track t{};
		t.joint = 0; t.target = 0; t.interpolation = 1;
		t.times = { 0.f, 1.f };
		t.values = { x, 0.f, 0.f, x, 0.f, 0.f };
		c.tracks.push_back(t);
		return c;
	}

	// 无轨道 clip：姿态 = bind（IK 测试的基底）。
	prism::animation::clip_data MakeRestClip(float duration)
	{
		using namespace prism::animation;
		clip_data c{};
		std::strncpy(c.name, "rest", sizeof(c.name) - 1);
		c.duration = duration;
		return c;
	}

	// 三关节臂：shoulder(root) ─ elbow(bind ty=1) ─ hand(bind ty=1)；bind 末端 (0,2,0)。
	prism::animation::skeleton_data MakeArmSkeleton()
	{
		using namespace prism::animation;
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

	// RigProfile：单条 IK 链 {0,1,2}（twoBone=0 / fabrik=1 / ccd=2）。
	prism::animation::rig_profile MakeArmRig(const char* chain_name, u32 solver)
	{
		using namespace prism::animation;
		rig_profile rig{};
		rig_ik_chain c{};
		std::strncpy(c.name, chain_name, sizeof(c.name) - 1);
		c.joints = { 0u, 1u, 2u };
		c.effector = 2u;
		c.solver = solver;
		rig.ik_chains.push_back(c);
		return rig;
	}

	struct IkKeyDef { float time, x, y, z, weight; };

	prism::animation::anim_layer_entry MakeIkLayer(const char* name, const char* chain, const std::vector<IkKeyDef>& keys)
	{
		using namespace prism::animation;
		anim_layer_entry e{};
		e.kind = anim_layer_kind::ik;
		std::strncpy(e.name, name, sizeof(e.name) - 1);
		std::strncpy(e.chain, chain, sizeof(e.chain) - 1);
		e.weight = 1.f;
		for (const IkKeyDef& k : keys)
		{
			anim_ik_key key{};
			key.time = k.time;
			key.target[0] = k.x;
			key.target[1] = k.y;
			key.target[2] = k.z;
			key.weight = k.weight;
			e.ik_keys.push_back(key);
		}
		return e;
	}

	std::string ReplaceAll(std::string s, const std::string& from, const std::string& to)
	{
		size_t pos = 0;
		while ((pos = s.find(from, pos)) != std::string::npos)
		{
			s.replace(pos, from.size(), to);
			pos += to.size();
		}
		return s;
	}

	bool Contains(const std::vector<std::string>& v, const std::string& s)
	{
		for (const auto& x : v) if (x == s) return true;
		return false;
	}

	// 烘焙 + 写出（辅助）；失败时直接 CHECK 报错并返回 false。
	bool BakeAndWrite(const prism::animation::skeleton_data& sk, const std::vector<prism::animation::clip_data>& clips,
		u32 base_index, const prism::animation::anim_layer_doc* layers, float fps,
		prism::animation::baked_clip& baked, std::string& json)
	{
		using namespace prism::animation;
		gltf_error err{};
		CHECK(bake_layered_clip(sk, clips, base_index, layers, nullptr, fps, baked, err), "bake ok");
		if (err.code != gltf_ok) std::cerr << "  bake error: " << err.message << "\n";
		gltf_error werr{};
		CHECK(write_baked_gltf(sk, baked, json, werr), "write glTF ok");
		if (werr.code != gltf_ok) std::cerr << "  write error: " << werr.message << "\n";
		return err.code == gltf_ok && werr.code == gltf_ok;
	}
}

int main()
{
	using namespace prism::animation;

	// ---- A01：往返（导出 → 重导入）姿态误差 ≤ 1e-4 ----
	{
		const skeleton_data sk = MakeSkeleton();
		const std::vector<clip_data> clips{ MakeBaseClip(1.f) };
		baked_clip baked{};
		std::string json;
		if (BakeAndWrite(sk, clips, 0, nullptr, 10.f, baked, json))
		{
			CHECK(baked.frame_count() == 11u, "1s @10fps → 11 frames");
			CHECK(json.find("\"version\":\"2.0\"") != std::string::npos, "glTF asset version 2.0");
			CHECK(json.find("data:application/octet-stream;base64,") != std::string::npos, "embedded data URI buffer");
			CHECK(json.find("\"skins\"") != std::string::npos && json.find("\"inverseBindMatrices\"") != std::string::npos, "skin + IBM emitted");

			gltf_check_report rep{};
			CHECK(check_gltf_roundtrip(sk, json.data(), json.size(), nullptr, &baked, rep), "round-trip check runs");
			CHECK(rep.error.code == gltf_ok, "round-trip no error");
			CHECK(rep.compared, "round-trip compared against baked frames");
			CHECK(rep.max_error <= 1e-4f, "A01 pose error <= 1e-4");
			CHECK(rep.ok, "round-trip ok");
			CHECK(rep.missing_joints.empty() && rep.extra_nodes.empty(), "no missing/extra nodes on clean export");
			CHECK(rep.node_count == 2u && rep.frame_count == 11u, "node/frame counts");
			const std::string rep_json = gltf_check_report_to_json(rep);
			CHECK(rep_json.find("\"ok\":true") != std::string::npos, "report json ok=true");
		}
	}

	// ---- 非整秒时长：末帧钉在 duration，时间严格递增 ----
	{
		const skeleton_data sk = MakeSkeleton();
		const std::vector<clip_data> clips{ MakeBaseClip(1.25f) };
		baked_clip baked{};
		std::string json;
		if (BakeAndWrite(sk, clips, 0, nullptr, 10.f, baked, json))
		{
			CHECK(baked.frame_count() == 14u, "1.25s @10fps → 13 grid frames + duration frame");
			CHECK(Near(baked.times.back(), 1.25f, 1e-6f), "last frame pinned to duration");
			bool strict = true;
			for (size_t i = 1; i < baked.times.size(); ++i) strict = strict && (baked.times[i] > baked.times[i - 1]);
			CHECK(strict, "frame times strictly increasing");
			gltf_check_report rep{};
			CHECK(check_gltf_roundtrip(sk, json.data(), json.size(), nullptr, &baked, rep) && rep.ok, "non-integer duration round-trip ok");
		}
	}

	// ---- 分层烘焙：Override + 骨骼遮罩（mask=0 的 pelvis 保持 base，upper_arm 按 w*mask 混合）----
	{
		const skeleton_data sk = MakeSkeleton();
		std::vector<clip_data> clips{ MakeBaseClip(1.f), MakeArmTranslateClip(2.f, 0.f, 0.f) };
		anim_layer_doc layers{};
		anim_layer_entry e{};
		std::strncpy(e.name, "arm_override", sizeof(e.name) - 1);
		e.clip_index = 1;
		e.mode = anim_layer_mode::override_mode;
		e.weight = 0.5f;
		e.joint_mask = { 0.f, 1.f };
		layers.layers.push_back(e);

		baked_clip baked{};
		gltf_error err{};
		CHECK(bake_layered_clip(sk, clips, 0, &layers, nullptr, 10.f, baked, err), "layered bake ok");
		CHECK(baked.locals.size() == baked.frame_count() * 2u * 10u, "layered bake locals sized frames*joints*10");
		if (baked.locals.size() >= 20u)
		{
			// frame 0：upper_arm T = lerp((0,1,0), (2,0,0), 0.5) = (1, 0.5, 0)
			const float* arm = &baked.locals[1 * 10];
			CHECK(Near(arm[0], 1.f) && Near(arm[1], 0.5f) && Near(arm[2], 0.f), "override blends upper_arm translation by weight");
			// pelvis mask=0 → base（t=0 时 T=0，S=1）
			const float* pelvis = &baked.locals[0];
			CHECK(Near(pelvis[0], 0.f) && Near(pelvis[7], 1.f), "masked-out joint keeps base pose");
		}
		CHECK(layers.layers.size() == 1u, "bake does not mutate layer doc");
	}

	// ---- 事件随烘焙导出，重导入可读回 ----
	{
		const skeleton_data sk = MakeSkeleton();
		std::vector<clip_data> clips{ MakeBaseClip(1.f) };
		anim_layer_doc layers{};
		anim_event ev{};
		ev.time = 0.5f;
		std::strncpy(ev.name, "hand_apex", sizeof(ev.name) - 1);
		layers.events.push_back(ev);

		baked_clip baked{};
		std::string json;
		if (BakeAndWrite(sk, clips, 0, &layers, 10.f, baked, json))
		{
			gltf_check_report rep{};
			CHECK(check_gltf_roundtrip(sk, json.data(), json.size(), &layers, &baked, rep) && rep.ok, "event round-trip ok");
			CHECK(rep.event_count == 1u, "event count preserved");
			gltf_import imp{};
			gltf_error err{};
			CHECK(import_baked_gltf(json.data(), json.size(), sk, imp, err) && imp.events.size() == 1u, "import reads events");
			CHECK(imp.events.size() == 1u && std::strcmp(imp.events[0].name, "hand_apex") == 0 && Near(imp.events[0].time, 0.5f), "event name/time");
		}
	}

	// ---- A02：重导入改名节点 → 失配清单 + 图层修复表；图层不被清零 ----
	{
		const skeleton_data sk = MakeSkeleton();
		std::vector<clip_data> clips{ MakeBaseClip(1.f), MakeArmTranslateClip(2.f, 0.f, 0.f) };
		anim_layer_doc layers{};
		anim_layer_entry e{};
		std::strncpy(e.name, "arm_override", sizeof(e.name) - 1);
		e.clip_index = 1;
		e.weight = 1.f;
		e.joint_mask = { 0.f, 1.f };
		layers.layers.push_back(e);

		baked_clip baked{};
		std::string json;
		if (BakeAndWrite(sk, clips, 0, &layers, 10.f, baked, json))
		{
			const std::string renamed = ReplaceAll(json, "\"upper_arm\"", "\"upper_arm_renamed\"");
			CHECK(renamed != json, "rename applied to exported glTF");

			gltf_check_report rep{};
			const bool parsed = check_gltf_roundtrip(sk, renamed.data(), renamed.size(), &layers, &baked, rep);
			CHECK(parsed, "renamed glTF still parses (structure ok)");
			CHECK(!rep.ok, "A02 renamed node is not silently accepted");
			CHECK(Contains(rep.missing_joints, "upper_arm"), "missing joint reported");
			CHECK(Contains(rep.extra_nodes, "upper_arm_renamed"), "extra node reported");
			CHECK(!rep.layer_repairs.empty(), "layer repair table non-empty");
			bool mentions_layer = false;
			for (const auto& r : rep.layer_repairs) mentions_layer = mentions_layer || (r.find("arm_override") != std::string::npos);
			CHECK(mentions_layer, "repair entry names the affected layer");
			CHECK(rep.max_error > rep.tolerance, "pose mismatch surfaces as error, not silent");
			// 图层本体保持不变（不清零、不删除遮罩）
			CHECK(layers.layers.size() == 1u && layers.layers[0].joint_mask.size() == 2u && layers.layers[0].joint_mask[1] == 1.f,
				"layer doc preserved after failed reimport");
		}
	}

	// ---- S4-B4.4：改名映射（jointRenames）→ 失配消解、图层保留、姿态恢复 ----
	{
		const skeleton_data sk = MakeSkeleton();
		std::vector<clip_data> clips{ MakeBaseClip(1.f), MakeArmTranslateClip(2.f, 0.f, 0.f) };
		anim_layer_doc layers{};
		anim_layer_entry e{};
		std::strncpy(e.name, "arm_override", sizeof(e.name) - 1);
		e.clip_index = 1;
		e.weight = 1.f;
		e.joint_mask = { 0.f, 1.f };
		layers.layers.push_back(e);

		baked_clip baked{};
		std::string json;
		if (BakeAndWrite(sk, clips, 0, &layers, 10.f, baked, json))
		{
			const std::string renamed = ReplaceAll(json, "\"upper_arm\"", "\"upper_arm_renamed\"");
			CHECK(renamed != json, "B4.4 rename applied to exported glTF");

			// (a) 无映射：对照组，失配仍在
			gltf_check_report rep_none{};
			CHECK(check_gltf_roundtrip(sk, renamed.data(), renamed.size(), &layers, &baked, rep_none), "B4.4 control parses");
			CHECK(!rep_none.ok && Contains(rep_none.missing_joints, "upper_arm"), "B4.4 control: unmapped rename stays missing");

			// (b) 映射：失配消解、图层保留、姿态恢复
			layers.joint_renames.emplace_back("upper_arm", "upper_arm_renamed");
			gltf_check_report rep{};
			CHECK(check_gltf_roundtrip(sk, renamed.data(), renamed.size(), &layers, &baked, rep), "B4.4 mapped glTF parses");
			CHECK(rep.missing_joints.empty(), "B4.4 mapping resolves missing joint");
			CHECK(rep.extra_nodes.empty(), "B4.4 mapped node is not reported as extra");
			CHECK(rep.layer_repairs.empty(), "B4.4 layer repair table cleared");
			CHECK(rep.compared && rep.max_error <= 1e-4f, "B4.4 pose recovered through mapping (<= 1e-4)");
			CHECK(rep.ok, "B4.4 reimport ok after mapping");
			CHECK(layers.layers.size() == 1u && std::string(layers.layers[0].name) == "arm_override"
				&& layers.layers[0].joint_mask.size() == 2u && layers.layers[0].joint_mask[1] == 1.f,
				"B4.4 layer retained (mask still keyed by skeleton name)");

			// (c) 映射目标节点不存在：映射不生效，修复表保留
			anim_layer_doc ghost = layers;
			ghost.joint_renames = { { "upper_arm", "no_such_node" } };
			gltf_check_report rep_ghost{};
			CHECK(check_gltf_roundtrip(sk, renamed.data(), renamed.size(), &ghost, &baked, rep_ghost) && !rep_ghost.ok,
				"B4.4 mapping to an absent node does not pass");
			CHECK(Contains(rep_ghost.missing_joints, "upper_arm") && !rep_ghost.layer_repairs.empty(),
				"B4.4 absent target keeps missing joint and repair table");

			// (d) 守卫：骨骼自身已有同名节点（pelvis）时，别名不得把另一节点映射过来
			anim_layer_doc guard = layers;
			guard.joint_renames = { { "pelvis", "upper_arm_renamed" } };
			gltf_check_report rep_guard{};
			CHECK(check_gltf_roundtrip(sk, renamed.data(), renamed.size(), &guard, &baked, rep_guard), "B4.4 guard parses");
			CHECK(Contains(rep_guard.extra_nodes, "upper_arm_renamed"),
				"B4.4 alias to a joint that already has its own node is ignored (node stays extra)");
			CHECK(Contains(rep_guard.missing_joints, "upper_arm"), "B4.4 misdirected alias does not resolve upper_arm");
		}
	}

	// B4.1：IK 求解器直接回归（回归点：中间插值目标 TwoBone 曾静默错误；权重语义统一）
	{
		const skeleton_data sk{ MakeArmSkeleton() };
		auto make_bind_locals = [&sk]() {
			std::vector<f32> l(3u * 10u, 0.f);
			for (u32 j{ 0 }; j < 3; ++j)
			{
				const auto& jt{ sk.joints[j] };
				std::memcpy(&l[j * 10], jt.bind_translation, sizeof(jt.bind_translation));
				std::memcpy(&l[j * 10 + 3], jt.bind_rotation, sizeof(jt.bind_rotation));
				std::memcpy(&l[j * 10 + 7], jt.bind_scale, sizeof(jt.bind_scale));
			}
			return l;
		};
		auto solve_with = [&sk](u32 solver, std::vector<f32>& l, const float target[3], float weight) {
			ik_chain chain{};
			chain.joints = { 0u, 1u, 2u };
			chain.solver = solver;
			ik_solve_input in{};
			in.skeleton = &sk;
			in.locals = l.data();
			in.chain = &chain;
			in.target[0] = target[0]; in.target[1] = target[1]; in.target[2] = target[2];
			in.pole[0] = 0.f; in.pole[1] = 1.f; in.pole[2] = 0.f;
			in.weight = weight;
			return solver == 0u ? solve_two_bone_ik(in) : (solver == 1u ? solve_fabrik_ik(in) : solve_ccd_ik(in));
		};
		const char* solver_names[]{ "twoBone", "fabrik" };

		// (a) 沿 (1,1,0)→(0,1.5,0) 的 11 个插值目标：全部须 reached 且末端 ≤ 1e-4
		for (u32 solver{ 0 }; solver < 2; ++solver)
		{
			for (int s{ 0 }; s <= 10; ++s)
			{
				const float a{ s / 10.f };
				const float t[3]{ 1.f + (0.f - 1.f) * a, 1.f + (1.5f - 1.f) * a, 0.f };
				std::vector<f32> l{ make_bind_locals() };
				const ik_state st{ solve_with(solver, l, t, 1.f) };
				std::vector<f32> g(3u * 16u, 0.f);
				compute_globals_from_locals(sk, l.data(), g.data());
				const float ex{ g[2 * 16 + 12] - t[0] }, ey{ g[2 * 16 + 13] - t[1] }, ez{ g[2 * 16 + 14] - t[2] };
				const float err{ std::sqrt(ex * ex + ey * ey + ez * ez) };
				CHECK(st == ik_state::reached && err <= 1e-4f,
					std::string("B4.1 sweep reaches interpolated target: ") + solver_names[solver] +
					" a=" + std::to_string(a) + " err=" + std::to_string(err));
			}
		}

		// (b) 权重语义（三种求解器一致）：w=0 逐位回 FK；w=0.5 的关节 T 为 FK 与满权重的线性中点
		const float target[3]{ 0.5f, 1.25f, 0.f };
		for (u32 solver{ 0 }; solver < 3; ++solver)
		{
			const char* name{ solver == 0u ? "twoBone" : (solver == 1u ? "fabrik" : "ccd") };
			const std::vector<f32> fk{ make_bind_locals() };
			std::vector<f32> zero{ make_bind_locals() };
			std::vector<f32> half{ make_bind_locals() };
			std::vector<f32> full{ make_bind_locals() };
			solve_with(solver, zero, target, 0.f);
			solve_with(solver, half, target, 0.5f);
			solve_with(solver, full, target, 1.f);

			bool zero_is_fk{ true };
			for (size_t k{ 0 }; k < fk.size(); ++k)
				if (std::fabs(zero[k] - fk[k]) > 1e-6f) zero_is_fk = false;
			CHECK(zero_is_fk, std::string("B4.1 weight 0 returns FK: ") + name);

			bool half_is_midpoint{ true };
			for (u32 j{ 0 }; j < 3; ++j)
				for (u32 k{ 0 }; k < 3; ++k)
					if (std::fabs(half[j * 10 + k] - 0.5f * (fk[j * 10 + k] + full[j * 10 + k])) > 1e-5f)
						half_is_midpoint = false;
			CHECK(half_is_midpoint, std::string("B4.1 weight 0.5 translation is FK/IK midpoint: ") + name);
		}
	}

	// ---- B4.1：真实 .prig.json 解析 → IK 烘焙（非手工构造 rig；覆盖 twoBone 与 fabrik 分派）----
	{
		const skeleton_data sk = MakeArmSkeleton();
		const std::vector<clip_data> clips{ MakeRestClip(1.f) };
		const char* rig_json_fmt = R"JSON({ "schemaVersion": 1, "skeletonPath": "", "semanticJoints": { "hand": "hand" },
			"ikChains": [ { "name": "arm_r", "joints": ["shoulder", "elbow", "hand"], "solver": "%s" } ], "lookAts": [] })JSON";
		// 目标 A：一般位置；目标 B：与直臂（bind 姿态）共线——FABRIK 退化破对称回归（原先停在直臂不动）。
		const float targets[][3]{ { 1.f, 1.f, 0.f }, { 0.f, 1.5f, 0.f } };
		for (const char* solver : { "twoBone", "fabrik" })
		{
			for (const auto& t : targets)
			{
				char rig_json[512]{};
				std::snprintf(rig_json, sizeof(rig_json), rig_json_fmt, solver);
				rig_profile rig{};
				rig_parse_error rerr{};
				CHECK(parse_rig_profile(rig_json, std::strlen(rig_json), sk, rig, rerr) && rerr.code == rig_error_ok,
					"B4.1 rig json parses");
				if (rerr.code != rig_error_ok) continue;

				anim_layer_doc layers{};
				layers.layers.push_back(MakeIkLayer("hand_ik", "arm_r", { { 0.f, t[0], t[1], t[2], 1.f } }));
				baked_clip baked{};
				gltf_error err{};
				const std::string tag{ std::string(solver) + " target(" + std::to_string(t[0]) + "," +
					std::to_string(t[1]) + "," + std::to_string(t[2]) + ")" };
				CHECK(bake_layered_clip(sk, clips, 0, &layers, &rig, 10.f, baked, err) && err.code == gltf_ok,
					"B4.1 IK bake from parsed rig ok: " + tag);
				if (err.code != gltf_ok) continue;

				std::vector<float> globals(3u * 16u, 0.f);
				compute_globals_from_locals(sk, &baked.locals[0], globals.data());
				const float ex = globals[2 * 16 + 12] - t[0], ey = globals[2 * 16 + 13] - t[1], ez = globals[2 * 16 + 14] - t[2];
				const float dist = std::sqrt(ex * ex + ey * ey + ez * ez);
				CHECK(dist <= 1e-4f, "B4.1 parsed-rig tip reaches target: " + tag);
				CHECK(baked.ik_clamped_frames == 0u, "B4.1 in-reach target not counted as clamped: " + tag);
			}
		}

		// 超出臂长（臂长 2）：伸直到极限，合法；每帧计数，不报错。
		{
			char rig_json[512]{};
			std::snprintf(rig_json, sizeof(rig_json), rig_json_fmt, "twoBone");
			rig_profile rig{};
			rig_parse_error rerr{};
			CHECK(parse_rig_profile(rig_json, std::strlen(rig_json), sk, rig, rerr), "B4.1 rig parses (beyond reach)");
			anim_layer_doc layers{};
			layers.layers.push_back(MakeIkLayer("hand_ik", "arm_r", { { 0.f, 3.f, 0.f, 0.f, 1.f } }));
			baked_clip baked{};
			gltf_error err{};
			CHECK(bake_layered_clip(sk, clips, 0, &layers, &rig, 10.f, baked, err) && err.code == gltf_ok,
				"B4.1 beyond-reach target bakes (stretch to limit)");
			CHECK(baked.ik_clamped_frames == baked.frame_count(), "B4.1 beyond-reach frames counted as clamped");
		}
	}

	// ---- 错误路径：结构化错误码 ----
	{
		const skeleton_data sk = MakeSkeleton();
		gltf_import imp{};
		gltf_error err{};

		CHECK(!import_baked_gltf("{", 1, sk, imp, err) && err.code == gltf_err_parse, "invalid JSON → parse");

		const char* external = R"JSON({"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":"model.bin"}]})JSON";
		CHECK(!import_baked_gltf(external, std::strlen(external), sk, imp, err) && err.code == gltf_err_unsupported,
			"external .bin buffer → unsupported");

		const char* bad_version = R"JSON({"asset":{"version":"1.0"}})JSON";
		CHECK(!import_baked_gltf(bad_version, std::strlen(bad_version), sk, imp, err) && err.code == gltf_err_unsupported,
			"glTF 1.0 → unsupported");

		std::vector<clip_data> clips{ MakeBaseClip(1.f) };
		baked_clip baked{};
		std::string json;
		if (BakeAndWrite(sk, clips, 0, nullptr, 10.f, baked, json))
		{
			const std::string cubic = ReplaceAll(json, "\"LINEAR\"", "\"CUBICSPLINE\"");
			CHECK(!import_baked_gltf(cubic.data(), cubic.size(), sk, imp, err) && err.code == gltf_err_unsupported,
				"CUBICSPLINE → unsupported");
		}

		baked_clip b2{};
		gltf_error berr{};
		CHECK(!bake_layered_clip(sk, clips, 0, nullptr, nullptr, 0.f, b2, berr) && berr.code == gltf_err_input, "fps=0 → input error");
		CHECK(!bake_layered_clip(sk, clips, 0, nullptr, nullptr, 300.f, b2, berr) && berr.code == gltf_err_input, "fps>240 → input error");
		CHECK(!bake_layered_clip(sk, clips, 5, nullptr, nullptr, 10.f, b2, berr) && berr.code == gltf_err_input, "bad base clip index → input error");
	}

	// ---- B4.1：crossfade 基底（alpha 常量，base@t ↔ to@(to_time+t)）----
	{
		const skeleton_data sk = MakeSkeleton();
		std::vector<clip_data> clips{ MakeBaseClip(1.f), MakeConstPelvisClip(2.f) };
		anim_layer_doc layers{};
		layers.crossfade.enabled = true;
		layers.crossfade.to_clip_index = 1;
		layers.crossfade.to_time = 0.f;
		layers.crossfade.alpha = 0.5f;

		baked_clip baked{};
		std::string json;
		if (BakeAndWrite(sk, clips, 0, &layers, 10.f, baked, json))
		{
			// base pelvis x(0)=0，to pelvis x=2 → 50% 混合 = 1.0
			CHECK(Near(baked.locals[0], 1.f), "B4.1 crossfade 50% pelvis x = 1.0 at t=0");
			gltf_check_report rep{};
			CHECK(check_gltf_roundtrip(sk, json.data(), json.size(), &layers, &baked, rep) && rep.ok, "crossfade bake round-trip ok");
		}

		layers.crossfade.alpha = 1.f;
		baked_clip full{};
		gltf_error ferr{};
		CHECK(bake_layered_clip(sk, clips, 0, &layers, nullptr, 10.f, full, ferr) && Near(full.locals[0], 2.f),
			"B4.1 crossfade alpha=1 → to clip pose");

		layers.crossfade.alpha = 0.f;
		baked_clip zero{};
		gltf_error zerr{};
		CHECK(bake_layered_clip(sk, clips, 0, &layers, nullptr, 10.f, zero, zerr) && Near(zero.locals[0], 0.f),
			"B4.1 crossfade alpha=0 → base clip pose");

		layers.crossfade.to_clip_index = 9;
		baked_clip bad{};
		gltf_error berr{};
		CHECK(!bake_layered_clip(sk, clips, 0, &layers, nullptr, 10.f, bad, berr) && berr.code == gltf_err_input,
			"B4.1 crossfade bad target clip → input error");
	}

	// ---- B4.2：Crossfade 50% 混合对账 + 事件精确步一次（A01）----
	{
		const skeleton_data sk{ MakeArmSkeleton() };
		// elbow 绕 Z 的单轴旋转轨（线性键）。同轴 slerp 的中点 = 角度平均，可由参考独立构造。
		auto make_elbow_clip = [](const char* name, float duration, float a0, float a1) {
			clip_data c{};
			std::strncpy(c.name, name, sizeof(c.name) - 1);
			c.duration = duration;
			anim_track t{};
			t.joint = 1; t.target = 1; t.interpolation = 1;
			t.times = { 0.f, duration };
			t.values = { 0.f, 0.f, std::sin(a0 * 0.5f), std::cos(a0 * 0.5f),
				         0.f, 0.f, std::sin(a1 * 0.5f), std::cos(a1 * 0.5f) };
			c.tracks.push_back(t);
			return c;
		};
		// base 角 θb(t)=0.2+0.4t（t∈[0,1]）；to 角 θo(s)=-0.6+0.2s（s∈[0,2]，覆盖 to_time+t 不越界）
		std::vector<clip_data> clips{ make_elbow_clip("base", 1.f, 0.2f, 0.6f), make_elbow_clip("to", 2.f, -0.6f, -0.2f) };
		const float to_time{ 0.25f };
		const float alpha{ 0.5f };

		anim_layer_doc layers{};
		layers.crossfade.enabled = true;
		layers.crossfade.to_clip_index = 1;
		layers.crossfade.to_time = to_time;
		layers.crossfade.alpha = alpha;

		// (a) 50% 混合 vs 独立参考（参考 = 手工角度 0.5·(θb(t)+θo(to_time+t)) 的 FK，不走 blend 路径）
		baked_clip baked{};
		gltf_error err{};
		CHECK(bake_layered_clip(sk, clips, 0, &layers, nullptr, 10.f, baked, err) && err.code == gltf_ok,
			"B4.2 crossfade 50% bake ok");
		if (err.code == gltf_ok)
		{
			float worst{ 0.f };
			for (u32 f{ 0 }; f < baked.frame_count(); ++f)
			{
				const float t{ baked.times[f] };
				const float theta_base{ 0.2f + 0.4f * t };
				const float theta_to{ -0.6f + 0.2f * (to_time + t) };
				const float theta_ref{ (1.f - alpha) * theta_base + alpha * theta_to };

				std::vector<f32> ref(3u * 10u, 0.f);
				for (u32 j{ 0 }; j < 3; ++j)
				{
					const auto& jt{ sk.joints[j] };
					std::memcpy(&ref[j * 10], jt.bind_translation, sizeof(jt.bind_translation));
					std::memcpy(&ref[j * 10 + 3], jt.bind_rotation, sizeof(jt.bind_rotation));
					std::memcpy(&ref[j * 10 + 7], jt.bind_scale, sizeof(jt.bind_scale));
				}
				ref[1 * 10 + 5] = std::sin(theta_ref * 0.5f);
				ref[1 * 10 + 6] = std::cos(theta_ref * 0.5f);

				std::vector<f32> gb(3u * 16u, 0.f), gr(3u * 16u, 0.f);
				compute_globals_from_locals(sk, &baked.locals[f * 3u * 10u], gb.data());
				compute_globals_from_locals(sk, ref.data(), gr.data());
				for (u32 j{ 1 }; j < 3; ++j)	// elbow 与 hand 的世界位置
				{
					const float dx{ gb[j * 16 + 12] - gr[j * 16 + 12] };
					const float dy{ gb[j * 16 + 13] - gr[j * 16 + 13] };
					const float dz{ gb[j * 16 + 14] - gr[j * 16 + 14] };
					worst = std::max(worst, std::sqrt(dx * dx + dy * dy + dz * dz));
				}
			}
			CHECK(worst <= 1e-4f, "B4.2 crossfade 50% pose matches reference <= 1e-4 m (max=" + std::to_string(worst) + ")");
		}

		// (b) 事件：烘焙保持事件时间逐位不变；以固定逻辑步 [k/hz,(k+1)/hz) 驱动，
		//     每个事件在每个周期的 floor(t·hz) 步恰好触发一次（不漏、不重复）。
		layers.events.clear();
		// 事件远离步边界（对 30/60/120Hz 均距边界 ≥0.1 步）：根工程为 -ffast-math / /fp:fast，
		// 步时间 k/hz 可能被编译器改写为 k·(1/hz)，恰在边界上的事件会因舍入落到前一步，
		// 属于编译器相关行为而非求值错误。t=0 是唯一边界点，0 在任何算术下精确。
		const float event_times[4]{ 0.f, 0.27f, 0.52f, 0.77f };
		const char* event_names[4]{ "start", "foot_l", "hand_apex", "foot_r" };
		for (u32 i{ 0 }; i < 4; ++i)
		{
			anim_event ev{};
			ev.time = event_times[i];
			std::strncpy(ev.name, event_names[i], sizeof(ev.name) - 1);
			layers.events.push_back(ev);
		}
		for (const u32 hz : { 30u, 60u, 120u })
		{
			baked_clip eb{};
			gltf_error ee{};
			CHECK(bake_layered_clip(sk, clips, 0, &layers, nullptr, static_cast<f32>(hz), eb, ee) && ee.code == gltf_ok,
				"B4.2 event bake ok @" + std::to_string(hz));
			if (ee.code != gltf_ok) continue;
			bool times_kept{ eb.events.size() == 4u };
			for (u32 i{ 0 }; times_kept && i < 4u; ++i)
				times_kept = eb.events[i].time == event_times[i] && std::strcmp(eb.events[i].name, event_names[i]) == 0;
			CHECK(times_kept, "B4.2 baked events keep exact time/name @" + std::to_string(hz));

			std::vector<std::vector<u32>> steps_by_event(4);
			std::vector<u32> hits;
			for (u32 k{ 0 }; k < 2u * hz; ++k)	// 两个周期（duration=1）：验证回绕不重复、不漏
			{
				const f32 prev{ static_cast<f32>(k % hz) / static_cast<f32>(hz) };
				const f32 curr{ static_cast<f32>((k + 1) % hz) / static_cast<f32>(hz) };
				collect_triggered_events(eb.events, prev, curr, 1.f, true, hits);
				for (const u32 idx : hits) steps_by_event[idx].push_back(k);
			}
			for (u32 i{ 0 }; i < 4u; ++i)
			{
				const u32 base_step{ static_cast<u32>(std::floor(event_times[i] * static_cast<float>(hz))) };
				const std::vector<u32> expected{ base_step, hz + base_step };
				CHECK(steps_by_event[i] == expected,
					std::string("B4.2 event fires exactly once per cycle at exact step: ") + event_names[i] + " @" + std::to_string(hz));
			}
		}
	}

	// ---- B4.1：IK 层烘焙（TwoBone：末端到达目标 ≤ 1e-4；确定性；round-trip 可对账）----
	{
		const skeleton_data sk = MakeArmSkeleton();
		const std::vector<clip_data> clips{ MakeRestClip(1.f) };
		const rig_profile rig = MakeArmRig("arm", 0);

		anim_layer_doc layers{};
		layers.layers.push_back(MakeIkLayer("hand_ik", "arm", { { 0.f, 1.f, 1.f, 0.f, 1.f }, { 1.f, 0.f, 1.5f, 0.f, 1.f } }));

		baked_clip baked{};
		gltf_error err{};
		CHECK(bake_layered_clip(sk, clips, 0, &layers, &rig, 10.f, baked, err), "B4.1 IK bake ok");
		if (err.code == gltf_ok && baked.frame_count() >= 2u)
		{
			const u32 F = baked.frame_count();
			for (u32 f : { 0u, F - 1u })
			{
				// 目标在关键帧上（时间钳制）：f=0 → (1,1,0)，末帧 → (0,1.5,0)
				const float tgt[3]{ f == 0u ? 1.f : 0.f, f == 0u ? 1.f : 1.5f, 0.f };
				std::vector<float> globals(3u * 16u, 0.f);
				compute_globals_from_locals(sk, &baked.locals[static_cast<size_t>(f) * 3u * 10u], globals.data());
				const float tip[3]{ globals[2 * 16 + 12], globals[2 * 16 + 13], globals[2 * 16 + 14] };
				CHECK(Near(tip[0], tgt[0]) && Near(tip[1], tgt[1]) && Near(tip[2], tgt[2]),
					"B4.1 TwoBone tip reaches target within 1e-4");
			}
		}

		// 确定性：同输入两次烘焙逐位一致
		baked_clip again{};
		gltf_error aerr{};
		CHECK(bake_layered_clip(sk, clips, 0, &layers, &rig, 10.f, again, aerr) && again.locals == baked.locals,
			"B4.1 IK bake deterministic (bitwise)");

		// round-trip：IK 结果写入 glTF 的逐帧 TRS，重导入对账 ≤ 1e-4
		std::string json;
		gltf_error werr{};
		CHECK(write_baked_gltf(sk, baked, json, werr), "B4.1 IK glTF written");
		gltf_check_report rep{};
		CHECK(check_gltf_roundtrip(sk, json.data(), json.size(), &layers, &baked, rep) && rep.ok && rep.max_error <= 1e-4f,
			"B4.1 IK-baked round-trip ok");

		// weight=0 → 与 FK 一致（末端保持 bind 位置 (0,2,0)）
		anim_layer_doc off{};
		off.layers.push_back(MakeIkLayer("hand_ik", "arm", { { 0.f, 1.f, 1.f, 0.f, 0.f } }));
		baked_clip fk{};
		gltf_error ferr{};
		CHECK(bake_layered_clip(sk, clips, 0, &off, &rig, 10.f, fk, ferr), "B4.1 IK weight=0 bake ok");
		if (ferr.code == gltf_ok)
		{
			std::vector<float> globals(3u * 16u, 0.f);
			compute_globals_from_locals(sk, &fk.locals[0], globals.data());
			CHECK(Near(globals[2 * 16 + 12], 0.f) && Near(globals[2 * 16 + 13], 2.f) && Near(globals[2 * 16 + 14], 0.f),
				"B4.1 IK weight=0 keeps FK tip at bind position");
		}

		// 错误路径：ik 层无 rig / 链名不存在 / 链非法
		baked_clip eb{};
		gltf_error ee{};
		CHECK(!bake_layered_clip(sk, clips, 0, &layers, nullptr, 10.f, eb, ee) && ee.code == gltf_err_input,
			"B4.1 ik layer without rig → input error");
		anim_layer_doc missing{};
		missing.layers.push_back(MakeIkLayer("hand_ik", "no_such_chain", { { 0.f, 1.f, 1.f, 0.f, 1.f } }));
		CHECK(!bake_layered_clip(sk, clips, 0, &missing, &rig, 10.f, eb, ee) && ee.code == gltf_err_input,
			"B4.1 unknown chain name → input error");
		rig_profile bad_rig = MakeArmRig("arm", 0);
		bad_rig.ik_chains[0].joints = { 0u, 1u };	// twoBone 须 3 关节
		CHECK(!bake_layered_clip(sk, clips, 0, &layers, &bad_rig, 10.f, eb, ee) && ee.code == gltf_err_input,
			"B4.1 invalid chain for skeleton → input error");
	}

	if (g_failures)
	{
		std::cerr << g_failures << " failure(s)\n";
		return 1;
	}
	std::cout << "TestAnimGltf: OK\n";
	return 0;
}
