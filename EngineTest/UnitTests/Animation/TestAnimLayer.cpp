// character-animation S3-T3.1：.panim.json 分层、Override/Additive + 骨骼遮罩、
// Crossfade 混合与确定性动画事件触发（跨平台 Headless 单测）。
#include "Animation/AnimLayer.h"

#include <cmath>
#include <cstring>
#include <iostream>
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

	prism::animation::skeleton_data MakeTwoJointSkeleton()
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

	prism::animation::clip_data MakeTranslationClip(const char* name, float pelvis_x, float arm_x)
	{
		using namespace prism::animation;
		clip_data c{};
		std::strncpy(c.name, name, sizeof(c.name) - 1);
		c.duration = 1.f;

		anim_track t0{};
		t0.joint = 0; t0.target = 0; t0.interpolation = 1;
		t0.times = { 0.f, 1.f };
		t0.values = { pelvis_x, 0.f, 0.f, pelvis_x, 0.f, 0.f };
		c.tracks.push_back(t0);

		anim_track t1{};
		t1.joint = 1; t1.target = 0; t1.interpolation = 1;
		t1.times = { 0.f, 1.f };
		t1.values = { arm_x, 1.f, 0.f, arm_x, 1.f, 0.f };
		c.tracks.push_back(t1);
		return c;
	}
}

int main()
{
	using namespace prism::animation;

	const skeleton_data sk = MakeTwoJointSkeleton();
	const clip_data clip_a = MakeTranslationClip("walk", 0.f, 0.f);
	const clip_data clip_b = MakeTranslationClip("wave", 2.f, 4.f);

	// ---- 1) Override 50% 混合 + 骨骼遮罩（仅 upper_arm 生效，pelvis 保持 Base）----
	{
		std::vector<f32> base_l(20), layer_l(20), out_l(20);
		evaluate_fk_locals(sk, clip_a, 0.5f, base_l.data());
		evaluate_fk_locals(sk, clip_b, 0.5f, layer_l.data());

		const f32 mask[2]{ 0.f, 1.f };
		blend_locals_override(sk, base_l.data(), layer_l.data(), 0.5f, mask, out_l.data());

		CHECK(Near(out_l[0], 0.f), "masked pelvis stays at base 0.0");
		CHECK(Near(out_l[10], 2.f), "upper_arm blends 50% to 2.0");
	}

	// ---- 2) Additive 叠加（相对 bind pose）----
	{
		std::vector<f32> base_l(20), layer_l(20), out_l(20);
		evaluate_fk_locals(sk, clip_b, 0.5f, base_l.data()); // pelvis=2, arm=4
		evaluate_fk_locals(sk, clip_b, 0.5f, layer_l.data()); // delta from bind(0)=+2/+4
		blend_locals_additive(sk, base_l.data(), nullptr, layer_l.data(), 0.5f, nullptr, out_l.data());
		CHECK(Near(out_l[0], 3.f), "additive pelvis = 2 + 2*0.5 = 3");
		CHECK(Near(out_l[10], 6.f), "additive arm = 4 + 4*0.5 = 6");
	}

	// ---- 3) Crossfade 端点与中点 ----
	{
		std::vector<f32> out_l(20);
		evaluate_crossfade_locals(sk, clip_a, 0.2f, clip_b, 0.2f, 0.f, out_l.data());
		CHECK(Near(out_l[0], 0.f) && Near(out_l[10], 0.f), "crossfade alpha=0");

		evaluate_crossfade_locals(sk, clip_a, 0.2f, clip_b, 0.2f, 0.5f, out_l.data());
		CHECK(Near(out_l[0], 1.f) && Near(out_l[10], 2.f), "crossfade alpha=0.5");

		evaluate_crossfade_locals(sk, clip_a, 0.2f, clip_b, 0.2f, 1.f, out_l.data());
		CHECK(Near(out_l[0], 2.f) && Near(out_l[10], 4.f), "crossfade alpha=1");
	}

	// ---- 4) 确定性事件收集（单步触发一次 + 循环回绕）----
	{
		std::vector<anim_event> evs(2);
		evs[0].time = 0.25f; std::strncpy(evs[0].name, "foot_l", sizeof(evs[0].name) - 1);
		evs[1].time = 0.95f; std::strncpy(evs[1].name, "foot_r", sizeof(evs[1].name) - 1);

		std::vector<u32> hits;
		collect_triggered_events(evs, 0.20f, 0.30f, 1.f, true, hits);
		CHECK(hits.size() == 1u && hits[0] == 0u, "hit foot_l once");

		collect_triggered_events(evs, 0.30f, 0.40f, 1.f, true, hits);
		CHECK(hits.empty(), "no duplicate hit");

		// 循环回绕：0.90 -> 0.10（经过 0.95）
		collect_triggered_events(evs, 0.90f, 0.10f, 1.f, true, hits);
		CHECK(hits.size() == 1u && hits[0] == 1u, "loop wrap hits foot_r");
	}

	// ---- 5) .panim.json 解析与坏输入拒绝 ----
	{
		const char* good = R"JSON({
			"schemaVersion": 1,
			"baseClipIndex": 0,
			"layers": [
				{ "name": "wave_upper", "clipIndex": 1, "mode": "override", "weight": 0.75, "mask": ["upper_arm"] }
			],
			"events": [
				{ "time": 0.5, "name": "hand_apex" }
			]
		})JSON";
		anim_layer_doc doc{};
		anim_layer_parse_error err{};
		CHECK(parse_anim_layer_doc(good, std::strlen(good), sk, doc, err), "parse valid panim");
		CHECK(doc.layers.size() == 1u && doc.layers[0].joint_mask.size() == 2u, "parsed layer + mask");
		CHECK(Near(doc.layers[0].joint_mask[0], 0.f) && Near(doc.layers[0].joint_mask[1], 1.f), "mask weights");
		CHECK(doc.events.size() == 1u && std::strcmp(doc.events[0].name, "hand_apex") == 0, "parsed event");

		const char* bad_joint = R"JSON({"schemaVersion":1,"layers":[{"name":"x","mask":["no_such_bone"]}]})JSON";
		anim_layer_doc doc2{};
		CHECK(!parse_anim_layer_doc(bad_joint, std::strlen(bad_joint), sk, doc2, err)
			&& err.code == panim_error_joint_unknown, "reject unknown mask joint");

		const char* bad_mode = R"JSON({"schemaVersion":1,"layers":[{"name":"x","mode":"multiply"}]})JSON";
		CHECK(!parse_anim_layer_doc(bad_mode, std::strlen(bad_mode), sk, doc2, err)
			&& err.code == panim_error_mode_unknown, "reject unknown mode");
	}

	// ---- 6) schemaVersion=2：IK 层 + 顶层 crossfade（S4-B4.1）与版本纪律 ----
	{
		const char* v2 = R"JSON({
			"schemaVersion": 2,
			"baseClipIndex": 0,
			"crossfade": { "to": 1, "toTime": 0.25, "alpha": 0.5 },
			"layers": [
				{ "name": "hand_ik", "kind": "ik", "chain": "arm", "weight": 0.8, "space": "root",
				  "pole": [0, 0, 1],
				  "target": [ { "time": 0, "x": 1, "y": 1, "z": 0 },
				              { "time": 1, "x": 0.5, "y": 1.2, "z": 0, "weight": 0.5 } ] }
			]
		})JSON";
		anim_layer_doc doc{};
		anim_layer_parse_error err{};
		CHECK(parse_anim_layer_doc(v2, std::strlen(v2), sk, doc, err), "parse valid v2 panim");
		CHECK(doc.schema_version == 2u, "schema_version 2 preserved");
		CHECK(doc.crossfade.enabled && doc.crossfade.to_clip_index == 1u, "crossfade target parsed");
		CHECK(Near(doc.crossfade.to_time, 0.25f) && Near(doc.crossfade.alpha, 0.5f), "crossfade toTime/alpha parsed");
		CHECK(doc.layers.size() == 1u && doc.layers[0].kind == anim_layer_kind::ik, "ik layer kind parsed");
		CHECK(std::strcmp(doc.layers[0].chain, "arm") == 0 && Near(doc.layers[0].weight, 0.8f), "ik chain + weight parsed");
		CHECK(Near(doc.layers[0].pole[2], 1.f), "pole parsed");
		CHECK(doc.layers[0].ik_keys.size() == 2u && Near(doc.layers[0].ik_keys[1].weight, 0.5f), "ik keys parsed");
		CHECK(doc.layers[0].joint_mask.empty(), "ik layer carries no mask");

		auto expect_err = [&](const char* json, u32 code, const char* msg) {
			anim_layer_doc d{};
			anim_layer_parse_error e{};
			const bool ok = parse_anim_layer_doc(json, std::strlen(json), sk, d, e);
			CHECK(!ok && e.code == code, msg);
		};
		// v1 文档不得携带 v2 字段（版本纪律：不静默忽略）
		expect_err(R"JSON({"schemaVersion":1,"layers":[{"name":"x","kind":"ik","chain":"arm","target":[{"time":0,"x":0,"y":0,"z":0}]}]})JSON",
			panim_error_schema, "v1 rejects kind");
		expect_err(R"JSON({"schemaVersion":1,"crossfade":{"to":0,"alpha":0.5}})JSON",
			panim_error_schema, "v1 rejects crossfade");
		expect_err(R"JSON({"schemaVersion":3})JSON", panim_error_schema, "unknown schemaVersion rejected");
		expect_err(R"JSON({"schemaVersion":2,"layers":[{"name":"x","kind":"spline"}]})JSON",
			panim_error_kind_unknown, "unknown kind rejected");
		expect_err(R"JSON({"schemaVersion":2,"layers":[{"name":"x","kind":"fk","chain":"arm"}]})JSON",
			panim_error_schema, "fk layer rejects ik-only fields");
		expect_err(R"JSON({"schemaVersion":2,"layers":[{"name":"x","kind":"ik","target":[{"time":0,"x":0,"y":0,"z":0}]}]})JSON",
			panim_error_ik_invalid, "ik layer requires chain");
		expect_err(R"JSON({"schemaVersion":2,"layers":[{"name":"x","kind":"ik","chain":"arm","space":"world","target":[{"time":0,"x":0,"y":0,"z":0}]}]})JSON",
			panim_error_space_unsupported, "space=world rejected by offline bake");
		expect_err(R"JSON({"schemaVersion":2,"layers":[{"name":"x","kind":"ik","chain":"arm","mask":["upper_arm"],"target":[{"time":0,"x":0,"y":0,"z":0}]}]})JSON",
			panim_error_ik_invalid, "ik layer rejects mask");
		expect_err(R"JSON({"schemaVersion":2,"layers":[{"name":"x","kind":"ik","chain":"arm","target":[{"time":1,"x":0,"y":0,"z":0},{"time":1,"x":1,"y":0,"z":0}]}]})JSON",
			panim_error_ik_invalid, "ik target times must be strictly increasing");
		expect_err(R"JSON({"schemaVersion":2,"layers":[{"name":"x","kind":"ik","chain":"arm","target":[]}]})JSON",
			panim_error_ik_invalid, "ik layer requires target keys");
		expect_err(R"JSON({"schemaVersion":2,"crossfade":{"to":1,"alpha":1.5}})JSON",
			panim_error_schema, "crossfade alpha out of [0,1] rejected");
	}

	// S4-B4.4：jointRenames（骨架关节 → glTF 节点名）解析与校验
	{
		auto expect_rename_err = [&](const char* json, u32 code, const char* msg) {
			anim_layer_doc d{};
			anim_layer_parse_error e{};
			const bool ok = parse_anim_layer_doc(json, std::strlen(json), sk, d, e);
			CHECK(!ok && e.code == code, msg);
		};
		const char* renames_ok = R"JSON({"schemaVersion":1,"layers":[],"jointRenames":{"upper_arm":"UpperArm_R"}})JSON";
		anim_layer_doc doc{};
		anim_layer_parse_error err{};
		CHECK(parse_anim_layer_doc(renames_ok, std::strlen(renames_ok), sk, doc, err) && err.code == panim_error_ok,
			"parse jointRenames (v1)");
		CHECK(doc.joint_renames.size() == 1u && doc.joint_renames[0].first == "upper_arm"
			&& doc.joint_renames[0].second == "UpperArm_R", "jointRenames content kept");
		const char* renames_v2 = R"JSON({"schemaVersion":2,"layers":[],"jointRenames":{"upper_arm":"UpperArm_R"}})JSON";
		anim_layer_doc doc_v2{};
		CHECK(parse_anim_layer_doc(renames_v2, std::strlen(renames_v2), sk, doc_v2, err) && doc_v2.joint_renames.size() == 1u,
			"parse jointRenames (v2)");
		expect_rename_err(R"JSON({"schemaVersion":1,"jointRenames":{"no_such_bone":"X"}})JSON", panim_error_joint_unknown,
			"reject jointRenames key outside skeleton");
		expect_rename_err(R"JSON({"schemaVersion":1,"jointRenames":{"upper_arm":""}})JSON", panim_error_schema,
			"reject empty glTF node name");
		expect_rename_err(R"JSON({"schemaVersion":1,"jointRenames":{"upper_arm":7}})JSON", panim_error_schema,
			"reject non-string glTF node name");
		expect_rename_err(R"JSON({"schemaVersion":1,"jointRenames":{"upper_arm":"pelvis"}})JSON", panim_error_schema,
			"reject node name that is itself a skeleton joint (ambiguous)");
		expect_rename_err(R"JSON({"schemaVersion":1,"jointRenames":{"upper_arm":"Dup","pelvis":"Dup"}})JSON", panim_error_schema,
			"reject two joints mapped to one node");
		expect_rename_err(R"JSON({"schemaVersion":1,"jointRenames":["upper_arm"]})JSON", panim_error_schema,
			"reject non-object jointRenames");
	}

	if (g_failures)
	{
		std::cerr << g_failures << " failure(s)\n";
		return 1;
	}
	std::cout << "TestAnimLayer: OK\n";
	return 0;
}
