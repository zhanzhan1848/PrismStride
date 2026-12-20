// character-animation S3-B4.6（A03）：Player 多场景存档续跑 100 步逐位一致 + 整数步事件时钟。
//   1. 场景 A（2 关节骨架 + clip + 3 个远离步边界的事件 + RigProfile + IK 目标）连续跑 100 步 → 记录第 41..100 步参考轨迹
//   2. 多场景切换：场景 A 跑 40 步 → capture_snapshot → 销毁场景 A → 创建场景 B 跑 20 步并 capture_snapshot →
//      销毁场景 B → 重建场景 A（新实体 id）→ restore_snapshot → 续跑 60 步（第 41..100 步）
//   3. 断言：第 41..100 步每一步 time、IK 蒙皮矩阵（memcmp == 0）、触发事件序列与对照组逐位一致。
#include "Animation/AnimationRuntime.h"
#include "Animation/AnimLayer.h"
#include "Animation/RigProfile.h"
#include "Components/AnimationPlayer.h"
#include "Components/Entity.h"
#include "Components/Transform.h"

#include <cmath>
#include <cstdint>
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

	void wr_u32(std::vector<u8>& out, u32 v)
	{
		for (int i = 0; i < 4; ++i) out.push_back(static_cast<u8>((v >> (8 * i)) & 0xffu));
	}
	void wr_f32(std::vector<u8>& out, f32 f)
	{
		u32 v{};
		std::memcpy(&v, &f, 4);
		wr_u32(out, v);
	}

	// 构造 2 关节骨架 PRIMALSKEL1：pelvis(0) -> tip(1, bind ty=1.0)
	std::vector<u8> MakeSkeletonBlob()
	{
		using namespace prism;
		std::vector<u8> out;
		wr_u32(out, 0x314C4B53u); // SKL1
		wr_u32(out, 1u);          // version
		wr_u32(out, 2u);          // joint_count
		const char names[] = "pelvis\0tip\0\0"; // 12 bytes (4-aligned)
		wr_u32(out, 12u);
		out.insert(out.end(), names, names + 12);

		auto emit_joint = [&](u32 name_off, u32 parent, f32 ty) {
			wr_u32(out, name_off);
			wr_u32(out, parent);
			wr_f32(out, 0.f); wr_f32(out, ty); wr_f32(out, 0.f);         // T
			wr_f32(out, 0.f); wr_f32(out, 0.f); wr_f32(out, 0.f); wr_f32(out, 1.f); // R
			wr_f32(out, 1.f); wr_f32(out, 1.f); wr_f32(out, 1.f);        // S
			// IBM = identity
			for (int c = 0; c < 4; ++c)
				for (int r = 0; r < 4; ++r)
					wr_f32(out, c == r ? 1.f : 0.f);
		};
		emit_joint(0u, 0xffffffffu, 0.f);
		emit_joint(7u, 0u, 1.f);
		return out;
	}

	// 构造 1 clip 容器（anims_container_magic + offset table + anim_clip_magic）：duration = 1.0s
	std::vector<u8> MakeAnimsBlob()
	{
		using namespace prism;
		using namespace prism::animation;
		std::vector<u8> out;
		wr_u32(out, anims_container_magic);
		wr_u32(out, skeleton_schema_version);
		wr_u32(out, 1u);   // clip_count
		wr_u32(out, 16u);  // clip 0 offset = 16

		// clip 0
		wr_u32(out, anim_clip_magic);
		wr_u32(out, skeleton_schema_version);
		wr_u32(out, 4u);   // name_size = "walk"
		const char cname[] = "walk";
		out.insert(out.end(), cname, cname + 4);
		wr_f32(out, 1.0f); // duration
		wr_u32(out, 2u);   // track_count

		// track 0: joint 0, target 0 (T), interp 1 (LINEAR), key_count 2
		wr_u32(out, 0u); wr_u32(out, 0u); wr_u32(out, 1u); wr_u32(out, 2u);
		wr_f32(out, 0.f); wr_f32(out, 1.f);
		wr_f32(out, 0.f); wr_f32(out, 0.f); wr_f32(out, 0.f);
		wr_f32(out, 1.f); wr_f32(out, 0.f); wr_f32(out, 0.f);

		// track 1: joint 1, target 1 (R), interp 1 (LINEAR), key_count 2
		const f32 h = 0.70710678f;
		wr_u32(out, 1u); wr_u32(out, 1u); wr_u32(out, 1u); wr_u32(out, 2u);
		wr_f32(out, 0.f); wr_f32(out, 1.f);
		wr_f32(out, 0.f); wr_f32(out, 0.f); wr_f32(out, 0.f); wr_f32(out, 1.f);
		wr_f32(out, 0.f); wr_f32(out, 0.f); wr_f32(out, h);   wr_f32(out, h);
		return out;
	}

	struct StepRecord
	{
		f32 time{ 0.f };
		u64 step_index{ 0 };
		std::vector<f32> matrices;
		std::vector<std::string> events;
	};

	prism::game_entity::entity CreateAnimEntity(u64 skel_id, u64 clip_id, u64 rig_id)
	{
		using namespace prism;
		transform::init_info ti{};
		game_entity::entity_info ei{};
		ei.transform = &ti;
		auto ent = game_entity::create(ei);
		animation_player::init_info ai{};
		ai.skeleton_id = skel_id;
		ai.clip_id = clip_id;
		ai.clip_index = 0;
		ai.speed = 1.f;
		ai.time = 0.f;
		ai.playing = 1;
		ai.loop = 1;
		auto comp = animation_player::create(ai, ent);
		animation_player::set_rig_profile(comp, rig_id);
		const f32 target[3]{ 0.6f, 0.8f, 0.f };
		const f32 pole[3]{ 0.f, 0.f, 1.f };
		animation_player::set_ik_target(comp, 0u, target, pole, 0.75f, 1u);

		// 3 个远离 60Hz 步边界的事件（0.1583, 0.5083, 0.8417）
		animation::anim_event evs[3]{};
		evs[0].time = 0.1583f; std::strncpy(evs[0].name, "foot_l", sizeof(evs[0].name) - 1);
		evs[1].time = 0.5083f; std::strncpy(evs[1].name, "apex",   sizeof(evs[1].name) - 1);
		evs[2].time = 0.8417f; std::strncpy(evs[2].name, "foot_r", sizeof(evs[2].name) - 1);
		animation_player::set_events(comp, evs, 3u);
		return ent;
	}

	StepRecord StepAndSample(prism::game_entity::entity ent, f32 dt)
	{
		using namespace prism;
		animation_player::tick(dt);
		animation_player::component c{ animation_player::animation_player_component_id{ ent.get_id() } };
		StepRecord rec{};
		f32 speed = 0.f; u32 playing = 0, loop = 0;
		animation_player::read_state(c, &rec.time, &speed, &playing, &loop);
		rec.step_index = animation_player::step_index(c);
		animation_player::evaluate_with_ik(c, rec.time);
		const f32* mats = nullptr;
		const u32 count = animation_player::cached_matrices(c, &mats);
		if (mats && count > 0) rec.matrices.assign(mats, mats + count);

		animation::anim_event ev_buf[8]{};
		const u32 ev_n = animation_player::read_triggered_events(c, ev_buf, 8u);
		for (u32 i = 0; i < ev_n && i < 8u; ++i) rec.events.emplace_back(ev_buf[i].name);
		return rec;
	}
}

int main()
{
	using namespace prism;
	constexpr f32 dt = 1.f / 60.f;
	constexpr int kSplitStep = 40;
	constexpr int kTotalSteps = 100;

	const auto skel_blob = MakeSkeletonBlob();
	const auto anim_blob = MakeAnimsBlob();
	animation::parse_error perr{};
	const id::id_type skel_id = animation::register_skeleton_resource(skel_blob.data(), skel_blob.size(), perr);
	u32 clip_count = 0;
	const id::id_type clip_id = animation::register_clip_resource(anim_blob.data(), anim_blob.size(), &clip_count, perr);
	CHECK(id::is_valid(skel_id), "register_skeleton_resource");
	CHECK(id::is_valid(clip_id) && clip_count == 1, "register_clip_resource");

	const char* rig_json = R"({
		"schemaVersion": 1,
		"skeleton": "test.skel",
		"semanticJoints": { "root": "pelvis", "tip": "tip" },
		"ikChains": [
			{ "name": "arm", "joints": ["pelvis", "tip"], "solver": "fabrik", "limits": [] }
		]
	})";
	const auto* sk = animation::get_skeleton(skel_id);
	CHECK(sk != nullptr, "get_skeleton");
	animation::rig_parse_error rerr{};
	const id::id_type rig_id = animation::register_rig_profile_resource(rig_json, std::strlen(rig_json), *sk, rerr);
	CHECK(id::is_valid(rig_id), "register_rig_profile_resource");

	// 1. 对照组：场景 A 连续跑 100 步
	std::vector<StepRecord> reference;
	reference.reserve(kTotalSteps);
	{
		auto entA = CreateAnimEntity(skel_id, clip_id, rig_id);
		for (int s = 0; s < kTotalSteps; ++s) reference.push_back(StepAndSample(entA, dt));
		animation_player::remove(animation_player::component{ animation_player::animation_player_component_id{ entA.get_id() } });
		game_entity::remove(entA.get_id());
	}

	// 验证对照组至少触发了预期的事件（100 步 @ 60Hz ≈ 1.667s：foot_l×2, apex×2, foot_r×1 → 共 5 次）
	int ref_events = 0;
	for (const auto& r : reference) ref_events += static_cast<int>(r.events.size());
	CHECK(ref_events == 5, "reference 100 steps triggers 5 events across wrap");

	// 2. 实验组：场景 A 跑 40 步 → 存档 → 切场景 B 跑 20 步并存档 → 切回场景 A 读档续跑 60 步
	animation_player::player_snapshot saveA{};
	{
		auto entA = CreateAnimEntity(skel_id, clip_id, rig_id);
		for (int s = 0; s < kSplitStep; ++s) (void)StepAndSample(entA, dt);
		CHECK(animation_player::capture_snapshot(entA.get_id(), saveA), "capture_snapshot scene A");
		CHECK(saveA.step_index == static_cast<u64>(kSplitStep), "saveA step_index == 40");
		animation_player::remove(animation_player::component{ animation_player::animation_player_component_id{ entA.get_id() } });
		game_entity::remove(entA.get_id());
	}

	// 场景 B（模拟多场景切换，分配新实体并推进 20 步）
	animation_player::player_snapshot saveB{};
	{
		auto entB = CreateAnimEntity(skel_id, clip_id, rig_id);
		for (int s = 0; s < 20; ++s) (void)StepAndSample(entB, dt);
		CHECK(animation_player::capture_snapshot(entB.get_id(), saveB), "capture_snapshot scene B");
		CHECK(saveB.step_index == 20u, "saveB step_index == 20");
		animation_player::remove(animation_player::component{ animation_player::animation_player_component_id{ entB.get_id() } });
		game_entity::remove(entB.get_id());
	}

	// 重建场景 A 并读档续跑 60 步
	std::vector<StepRecord> resumed;
	resumed.reserve(kTotalSteps - kSplitStep);
	{
		// 先占一个哑实体，确保重建的场景 A 拿到不同的 entity_id
		transform::init_info dummy_ti{};
		game_entity::entity_info dummy_ei{};
		dummy_ei.transform = &dummy_ti;
		auto dummy = game_entity::create(dummy_ei);

		auto entA2 = CreateAnimEntity(skel_id, clip_id, rig_id);
		CHECK(animation_player::restore_snapshot(entA2.get_id(), saveA), "restore_snapshot scene A");
		for (int s = kSplitStep; s < kTotalSteps; ++s) resumed.push_back(StepAndSample(entA2, dt));

		animation_player::remove(animation_player::component{ animation_player::animation_player_component_id{ entA2.get_id() } });
		game_entity::remove(entA2.get_id());
		game_entity::remove(dummy.get_id());
	}

	// 3. 逐位一致断言（第 41..100 步）
	CHECK(resumed.size() == static_cast<size_t>(kTotalSteps - kSplitStep), "resumed step count");
	for (int i = 0; i < kTotalSteps - kSplitStep; ++i)
	{
		const auto& ref = reference[kSplitStep + i];
		const auto& res = resumed[i];
		CHECK(std::memcmp(&ref.time, &res.time, sizeof(f32)) == 0, "time bit-identical");
		CHECK(ref.step_index == res.step_index, "step_index identical");
		CHECK(ref.matrices.size() == res.matrices.size() && !ref.matrices.empty(), "matrices size");
		if (ref.matrices.size() == res.matrices.size() && !ref.matrices.empty())
		{
			CHECK(std::memcmp(ref.matrices.data(), res.matrices.data(), ref.matrices.size() * sizeof(f32)) == 0,
				"skinning matrices bit-identical");
		}
		CHECK(ref.events == res.events, "triggered events identical");
	}

	animation::destroy_rig_profile_resource(rig_id);
	animation::destroy_clip_resource(clip_id);
	animation::destroy_skeleton_resource(skel_id);

	if (g_failures == 0)
	{
		std::cout << "UnitTestAnimWorldResume: ALL PASSED (100 steps bit-identical across multi-scene save/resume)\n";
		return 0;
	}
	std::cerr << "UnitTestAnimWorldResume: " << g_failures << " failure(s)\n";
	return 1;
}
