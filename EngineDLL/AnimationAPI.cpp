#include "AnimationAPI.h"

#include "CommonHeaders.h"
#include "Content/ContentToEngine.h"
#include "Animation/AnimGltf.h"
#include "Animation/AnimKinematics.h"
#include "Animation/AnimLayer.h"
#include "Animation/AnimationRuntime.h"
#include "Animation/RigProfile.h"
#include "EngineAPI/GameEntity.h"
#include "EngineAPI/GameEntity_impl.h"
#include "Components/AnimationPlayer.h"
#include "Graphics/RenderMesh.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace
{
	bool read_file_bytes(const char* path, std::vector<u8>& out)
	{
		std::ifstream f{ path, std::ios::binary };
		if (!f.is_open()) return false;
		f.seekg(0, std::ios::end);
		const std::streamoff size{ f.tellg() };
		if (size <= 0) return false;
		f.seekg(0, std::ios::beg);
		out.resize((size_t)size);
		f.read(reinterpret_cast<char*>(out.data()), size);
		return (size_t)f.gcount() == (size_t)size;
	}

	// ---- S3-T3.3 报告辅助（C++ 链接，置于 extern "C" 之外）----
	// 报告 JSON 写入调用方缓冲（截断安全；总以 NUL 结尾）。
	void write_report_json(const std::string& json, char* out, std::uint32_t capacity)
	{
		if (!out || capacity == 0) return;
		const std::size_t n = std::min<std::size_t>(json.size(), capacity - 1u);
		std::memcpy(out, json.data(), n);
		out[n] = '\0';
	}

	std::uint32_t finish_report(prism::animation::gltf_check_report& report, bool ok,
		char* report_json, std::uint32_t report_capacity)
	{
		// AND：对账阶段已写入的 ok（缺失节点 / 图层修复 / 误差）不得被调用方覆盖。
		report.ok = report.ok && ok && report.error.code == prism::animation::gltf_ok;
		write_report_json(prism::animation::gltf_check_report_to_json(report), report_json, report_capacity);
		return report.ok ? 1u : 0u;
	}

	void set_report_error(prism::animation::gltf_check_report& report, std::uint32_t code, const char* msg)
	{
		report.error.code = code;
		std::strncpy(report.error.message, msg ? msg : "", sizeof(report.error.message) - 1);
		report.error.message[sizeof(report.error.message) - 1] = '\0';
	}
	// ---- S4-B4.3 共享加载 + 烘焙（导出与运动学自检共用，避免两份加载路径分叉）----
	struct bake_bundle
	{
		prism::animation::skeleton_data sk{};
		prism::animation::anim_layer_doc layers{};
		prism::animation::rig_profile rig{};
		prism::animation::baked_clip baked{};
		bool has_layers{ false };
		bool has_rig{ false };
	};

	void set_gltf_error(prism::animation::gltf_error& err, std::uint32_t code, const char* msg)
	{
		err.code = code;
		std::strncpy(err.message, msg ? msg : "", sizeof(err.message) - 1);
		err.message[sizeof(err.message) - 1] = '\0';
	}

	// 读取骨架 / 动画 / 可选分层 / 可选 rig 并烘焙。失败时 err 写入错误码与消息。
	bool load_and_bake(const char* skeleton_path, const char* anims_path, std::uint32_t clip_index,
		const char* layers_path, const char* rig_path, float fps, bake_bundle& b,
		prism::animation::gltf_error& err)
	{
		using namespace prism::animation;
		std::vector<u8> skel_bytes;
		if (!read_file_bytes(skeleton_path, skel_bytes))
		{
			set_gltf_error(err, gltf_err_io, "cannot read skeleton file");
			return false;
		}
		parse_error perr{};
		if (!parse_skeleton(skel_bytes.data(), skel_bytes.size(), b.sk, perr))
		{
			set_gltf_error(err, gltf_err_parse, perr.message);
			return false;
		}

		std::vector<u8> anim_bytes;
		if (!read_file_bytes(anims_path, anim_bytes))
		{
			set_gltf_error(err, gltf_err_io, "cannot read animation file");
			return false;
		}
		std::vector<clip_data> clips;
		if (!parse_animations(anim_bytes.data(), anim_bytes.size(), clips, perr))
		{
			set_gltf_error(err, gltf_err_parse, perr.message);
			return false;
		}

		b.has_layers = layers_path && layers_path[0] != '\0';
		if (b.has_layers)
		{
			std::vector<u8> layer_bytes;
			if (!read_file_bytes(layers_path, layer_bytes))
			{
				set_gltf_error(err, gltf_err_io, "cannot read layers file");
				return false;
			}
			anim_layer_parse_error lerr{};
			if (!parse_anim_layer_doc(reinterpret_cast<const char*>(layer_bytes.data()), layer_bytes.size(), b.sk, b.layers, lerr))
			{
				set_gltf_error(err, gltf_err_parse, lerr.message);
				return false;
			}
		}

		b.has_rig = rig_path && rig_path[0] != '\0';
		if (b.has_rig)
		{
			std::vector<u8> rig_bytes;
			if (!read_file_bytes(rig_path, rig_bytes))
			{
				set_gltf_error(err, gltf_err_io, "cannot read rig profile file");
				return false;
			}
			rig_parse_error rerr{};
			if (!parse_rig_profile(reinterpret_cast<const char*>(rig_bytes.data()), rig_bytes.size(), b.sk, b.rig, rerr))
			{
				set_gltf_error(err, gltf_err_parse, rerr.message);
				return false;
			}
		}

		return bake_layered_clip(b.sk, clips, clip_index, b.has_layers ? &b.layers : nullptr,
			b.has_rig ? &b.rig : nullptr, fps, b.baked, err);
	}
} // anonymous namespace

extern "C" {

EDITOR_INTERFACE std::uint64_t CreateSkeletonResourceFromFile(const char* path)
{
	if (!path) return 0;
	std::vector<u8> bytes;
	if (!read_file_bytes(path, bytes))
	{
		std::cerr << "AnimationAPI: cannot read skeleton file '" << path << "'\n";
		return 0;
	}
	prism::animation::parse_error error{};
	const prism::id::id_type id{ prism::animation::register_skeleton_resource(bytes.data(), bytes.size(), error, path) };
	if (!prism::id::is_valid(id))
	{
		std::cerr << "AnimationAPI: skeleton rejected (code " << error.code
				  << " — " << error.message << ")\n";
		return 0;
	}
	return (std::uint64_t)id;
}

EDITOR_INTERFACE std::uint64_t CreateAnimationResourceFromFile(const char* path, std::uint32_t* out_clip_count)
{
	if (!path) return 0;
	std::vector<u8> bytes;
	if (!read_file_bytes(path, bytes))
	{
		std::cerr << "AnimationAPI: cannot read animations file '" << path << "'\n";
		return 0;
	}
	prism::animation::parse_error error{};
	u32 count{ 0 };
	const prism::id::id_type id{ prism::animation::register_clip_resource(bytes.data(), bytes.size(), &count, error) };
	if (!prism::id::is_valid(id))
	{
		std::cerr << "AnimationAPI: animations rejected (code " << error.code
				  << " — " << error.message << ")\n";
		return 0;
	}
	if (out_clip_count) *out_clip_count = count;
	return (std::uint64_t)id;
}

EDITOR_INTERFACE void DestroyAnimationResource(std::uint64_t id, std::uint32_t is_skeleton)
{
	if (is_skeleton)
	{
		prism::animation::destroy_skeleton_resource((prism::id::id_type)id);
	}
	else
	{
		prism::animation::destroy_clip_resource((prism::id::id_type)id);
	}
}

EDITOR_INTERFACE std::uint32_t GetSkeletonJointCount(std::uint64_t skeleton_id)
{
	const prism::animation::skeleton_data* skeleton{ prism::animation::get_skeleton((prism::id::id_type)skeleton_id) };
	return skeleton ? (std::uint32_t)skeleton->joints.size() : 0;
}

EDITOR_INTERFACE std::uint32_t GetSkeletonSkinVertexCount(std::uint64_t skeleton_id)
{
	const prism::animation::skeleton_data* skeleton{ prism::animation::get_skeleton((prism::id::id_type)skeleton_id) };
	return skeleton ? skeleton->vertex_count : 0;
}

EDITOR_INTERFACE std::uint32_t SkinMatchesMesh(std::uint64_t skeleton_id, std::uint32_t mesh_vertex_count)
{
	const prism::animation::skeleton_data* skeleton{ prism::animation::get_skeleton((prism::id::id_type)skeleton_id) };
	return (skeleton && prism::animation::skin_matches_mesh(*skeleton, mesh_vertex_count)) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t GetSkeletonJointName(std::uint64_t skeleton_id, std::uint32_t joint_index,
	char* dst, std::uint32_t capacity)
{
	const prism::animation::skeleton_data* skeleton{ prism::animation::get_skeleton((prism::id::id_type)skeleton_id) };
	if (!skeleton || joint_index >= skeleton->joints.size() || !dst || capacity == 0) return 0;
	const char* name{ skeleton->joints[joint_index].name };
	std::uint32_t len{ 0 };
	while (name[len] != '\0' && len < capacity - 1) ++len;
	memcpy(dst, name, len);
	dst[len] = '\0';
	return len;
}

EDITOR_INTERFACE std::uint32_t EvaluateAnimation(std::uint64_t skeleton_id, std::uint64_t clip_id,
	std::uint32_t clip_index, float time, float* out_matrices, std::uint32_t capacity_f32)
{
	const prism::animation::skeleton_data* skeleton{ prism::animation::get_skeleton((prism::id::id_type)skeleton_id) };
	const prism::animation::clip_data* clip{ prism::animation::get_clip((prism::id::id_type)clip_id, clip_index) };
	if (!skeleton || !clip || !out_matrices) return 0;
	const std::uint32_t joint_count{ (std::uint32_t)skeleton->joints.size() };
	if (capacity_f32 < joint_count * 16) return 0;
	prism::animation::evaluate_skinning_matrices(*skeleton, *clip, time, out_matrices);
	return joint_count;
}

EDITOR_INTERFACE std::uint32_t AddEntityAnimationPlayer(std::uint64_t entity_id,
	std::uint64_t skeleton_id, std::uint64_t clip_id, std::uint32_t clip_index,
	float speed, float start_time, std::uint32_t playing, std::uint32_t loop)
{
	prism::game_entity::entity entity{ prism::game_entity::entity_id{(prism::id::id_type)entity_id} };
	if (!entity.is_valid()) return 0;

	prism::animation_player::init_info info{};
	info.skeleton_id = skeleton_id;
	info.clip_id = clip_id;
	info.clip_index = clip_index;
	info.speed = speed;
	info.time = start_time;
	info.playing = playing;
	info.loop = loop;

	if (prism::animation_player::exists(prism::game_entity::entity_id{(prism::id::id_type)entity_id}))
	{
		// 幂等重建：先移除旧状态再挂（与 Serializer 的"组件唯一"语义一致）
		prism::animation_player::remove(prism::animation_player::component{
			prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} });
	}
	entity.Add<prism::component::AnimationPlayer>(info);
	return prism::animation_player::exists(prism::game_entity::entity_id{(prism::id::id_type)entity_id}) ? 1u : 0u;
}

EDITOR_INTERFACE void RemoveEntityAnimationPlayer(std::uint64_t entity_id)
{
	prism::game_entity::entity entity{ prism::game_entity::entity_id{(prism::id::id_type)entity_id} };
	if (!entity.is_valid()) return;
	entity.Remove<prism::component::AnimationPlayer>();
}

EDITOR_INTERFACE std::uint32_t HasEntityAnimationPlayer(std::uint64_t entity_id)
{
	return prism::animation_player::exists(prism::game_entity::entity_id{(prism::id::id_type)entity_id}) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t SetEntityAnimationState(std::uint64_t entity_id,
	float time, float speed, std::uint32_t playing, std::uint32_t loop)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return c.set_state(time, speed, playing, loop) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t SetEntityAnimationClip(std::uint64_t entity_id,
	std::uint32_t clip_index, std::uint32_t loop)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	std::uint64_t skeleton{}, clips{};
	if (!c.read_references(&skeleton, &clips, nullptr) ||
	    !prism::animation::get_clip(static_cast<prism::id::id_type>(clips), clip_index)) return 0;
	return c.set_references(skeleton, clips, clip_index) && c.set_state(0.f, 1.f, 1, loop);
}

EDITOR_INTERFACE std::uint32_t GetEntityAnimationState(std::uint64_t entity_id,
	float* out_time, float* out_speed, std::uint32_t* out_playing, std::uint32_t* out_loop)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return c.read_state(out_time, out_speed, out_playing, out_loop) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t AnimationTick(float step_seconds)
{
	return prism::animation_player::tick(step_seconds);
}

EDITOR_INTERFACE std::uint32_t EvaluateEntityAnimation(std::uint64_t entity_id,
	float time, float* out_matrices, std::uint32_t capacity_f32)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::evaluate(c, time, out_matrices, capacity_f32);
}

EDITOR_INTERFACE std::uint32_t GetEntityAnimationCachedMatrices(std::uint64_t entity_id,
	const float** out_matrices)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return c.cached_matrices(out_matrices);
}

// ---- S2：刚体写回 + IK 叠算 + Sequence 姿态直通 ------------------------

EDITOR_INTERFACE std::uint32_t BindEntityJointEntity(std::uint64_t entity_id,
	std::uint32_t joint_index, std::uint64_t bound_entity_id)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::bind_joint_entity(c, joint_index, bound_entity_id) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t SetEntityRigProfile(std::uint64_t entity_id, std::uint64_t rig_id)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::set_rig_profile(c, rig_id) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t SetEntityIkTarget(std::uint64_t entity_id,
	std::uint32_t chain_index, const float target[3], const float pole[3],
	float weight, std::uint32_t active)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::set_ik_target(c, chain_index, target, pole, weight, active) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t EntityEvaluateAndWriteback(std::uint64_t entity_id, float time)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::evaluate_and_writeback(c, time);
}

EDITOR_INTERFACE std::uint32_t SetEntitySequenceJointPose(std::uint64_t entity_id,
	std::uint32_t joint_index, const float rotation_euler_deg[3],
	const float translation[3], std::uint32_t update_translation)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::set_sequence_joint_pose(c, joint_index,
		rotation_euler_deg, translation, update_translation) ? 1u : 0u;
}

EDITOR_INTERFACE void ClearEntitySequencePoses(std::uint64_t entity_id)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	prism::animation_player::clear_sequence_poses(c);
}

EDITOR_INTERFACE std::uint32_t EntityEvaluateSequencePose(std::uint64_t entity_id,
	std::uint32_t writeback)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::evaluate_sequence_pose(c, writeback);
}

EDITOR_INTERFACE std::uint32_t GetEntityJointIndex(std::uint64_t entity_id, const char* name)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::resolve_joint_index(c, name);
}

EDITOR_INTERFACE std::uint32_t GetEntityRigChainIndex(std::uint64_t entity_id, const char* name)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::resolve_chain_index(c, name);
}

EDITOR_INTERFACE std::uint64_t CreateRigProfileFromFile(const char* path,
	std::uint64_t skeleton_id){
	if (!path) return 0;
	FILE* f{ std::fopen(path, "rb") };
	if (!f)
	{
		std::fprintf(stderr, "[animation] rig profile open failed: %s\n", path);
		return 0;
	}
	std::fseek(f, 0, SEEK_END);
	const long size{ std::ftell(f) };
	std::fseek(f, 0, SEEK_SET);
	std::string text(static_cast<size_t>(size), '\0');
	const size_t read{ std::fread(text.data(), 1, text.size(), f) };
	std::fclose(f);
	if (read == 0)
	{
		std::fprintf(stderr, "[animation] rig profile empty: %s\n", path);
		return 0;
	}
	const prism::animation::skeleton_data* skeleton{ prism::animation::get_skeleton((prism::id::id_type)skeleton_id) };
	if (!skeleton)
	{
		std::fprintf(stderr, "[animation] rig profile skeleton missing (id=%llu)\n",
			(unsigned long long)skeleton_id);
		return 0;
	}
	prism::animation::rig_parse_error err{};
	const prism::id::id_type id{ prism::animation::register_rig_profile_resource(
		text.data(), (u64)read, *skeleton, err) };
	if (id == 0 || err.code != 0)
		std::fprintf(stderr, "[animation] rig profile parse failed: %s (code %u %s)\n",
			path, err.code, err.message);
	return id;
}

EDITOR_INTERFACE std::uint32_t GetEntityLastIkState(std::uint64_t entity_id,
	std::uint32_t chain_index)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::last_ik_state(c, chain_index);
}

EDITOR_INTERFACE std::uint32_t GetEntityJointLocalPose(std::uint64_t entity_id,
	std::uint32_t joint_index, float* out_euler_deg, float* out_translation)
{
	prism::animation_player::component c{ prism::animation_player::animation_player_component_id{(prism::id::id_type)entity_id} };
	return prism::animation_player::last_joint_local_pose(c, joint_index,
		out_euler_deg, out_translation) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t EvaluateAnimationCrossfade(std::uint64_t skeleton_id,
	std::uint64_t from_clip_id, std::uint32_t from_clip_index, float from_time,
	std::uint64_t to_clip_id, std::uint32_t to_clip_index, float to_time,
	float alpha, float* out_matrices, std::uint32_t capacity_f32)
{
	if (!out_matrices) return 0;
	const auto* skeleton = prism::animation::get_skeleton((prism::id::id_type)skeleton_id);
	const auto* from_clip = prism::animation::get_clip((prism::id::id_type)from_clip_id, from_clip_index);
	const auto* to_clip = prism::animation::get_clip((prism::id::id_type)to_clip_id, to_clip_index);
	if (!skeleton || !from_clip || !to_clip) return 0;
	const std::uint32_t joints = (std::uint32_t)skeleton->joints.size();
	if (joints == 0 || capacity_f32 < joints * 16u) return 0;
	std::vector<float> locals(joints * 10u);
	prism::animation::evaluate_crossfade_locals(*skeleton, *from_clip, from_time,
		*to_clip, to_time, alpha, locals.data());
	prism::animation::compute_skinning_from_locals(*skeleton, locals.data(), out_matrices);
	return joints;
}

// 烘焙导出 v2（S4-B4.1）：base clip（clip_index）+ 可选 .panim.json 分层（含 schemaVersion=2 的 IK 层 / crossfade）
// + 可选 .prig.json（rig_path，IK 层必需）→ 逐帧烘焙 → glTF 2.0。
// 先在内存中重导入对账（A01），通过才落盘；失败不产生半成品文件。
// 返回 1 = 导出成功且自检通过；report_json 总是写入结构化报告。
EDITOR_INTERFACE std::uint32_t AnimExportBakedGltfEx(const char* skeleton_path, const char* anims_path,
	std::uint32_t clip_index, const char* layers_path, const char* rig_path, float fps, const char* out_gltf_path,
	char* report_json, std::uint32_t report_capacity)
{
	using namespace prism::animation;
	gltf_check_report report{};
	if (!skeleton_path || !anims_path || !out_gltf_path)
	{
		set_report_error(report, gltf_err_input, "skeleton, anims and output paths are required");
		return finish_report(report, false, report_json, report_capacity);
	}

	bake_bundle b{};
	gltf_error err{};
	if (!load_and_bake(skeleton_path, anims_path, clip_index, layers_path, rig_path, fps, b, err))
	{
		report.error = err;
		return finish_report(report, false, report_json, report_capacity);
	}
	const anim_layer_doc* layers_ptr = b.has_layers ? &b.layers : nullptr;
	std::string json;
	if (!write_baked_gltf(b.sk, b.baked, json, err))
	{
		report.error = err;
		return finish_report(report, false, report_json, report_capacity);
	}
	const bool roundtrip_ok{ check_gltf_roundtrip(b.sk, json.data(), json.size(), layers_ptr, &b.baked, report) };
	report.ik_clamped_frames = b.baked.ik_clamped_frames;
	if (!roundtrip_ok)
	{
		return finish_report(report, false, report_json, report_capacity);
	}
	if (!report.ok)
	{
		return finish_report(report, false, report_json, report_capacity);
	}

	std::ofstream out{ out_gltf_path, std::ios::binary | std::ios::trunc };
	if (!out.is_open())
	{
		set_report_error(report, gltf_err_io, "cannot open output file for writing");
		return finish_report(report, false, report_json, report_capacity);
	}
	out.write(json.data(), static_cast<std::streamsize>(json.size()));
	if (!out)
	{
		set_report_error(report, gltf_err_io, "failed to write output file");
		return finish_report(report, false, report_json, report_capacity);
	}
	return finish_report(report, true, report_json, report_capacity);
}

// v1 导出（ABI 只增不改）：等价于 rig_path = nullptr 的 AnimExportBakedGltfEx。
EDITOR_INTERFACE std::uint32_t AnimExportBakedGltf(const char* skeleton_path, const char* anims_path,
	std::uint32_t clip_index, const char* layers_path, float fps, const char* out_gltf_path,
	char* report_json, std::uint32_t report_capacity)
{
	return AnimExportBakedGltfEx(skeleton_path, anims_path, clip_index, layers_path, nullptr, fps,
		out_gltf_path, report_json, report_capacity);
}

// 重导入对账（只读）：解析外部/编辑后的 glTF，输出失配清单与图层修复表（A02）。
// 返回 1 = 无缺失节点、无图层修复项且结构可解析；report_json 总是写入。
// 运动学自检（S4-B4.3，A02）：对与 AnimExportBakedGltfEx 相同的输入烘焙后，检测穿地 / 限位超限 / 抽搐。
// 阈值为显式参数（ABI 只增不改）；预设值由调用方（CLI）提供：groundY=-0.005，limitToleranceDeg=0.01，
// maxAngularSpeedDegPerSec=720。返回 1 = 输入有效且无违例；0 = 有违例或输入错误。report_json 总是写入。
EDITOR_INTERFACE std::uint32_t AnimValidateBakedKinematics(const char* skeleton_path, const char* anims_path,
	std::uint32_t clip_index, const char* layers_path, const char* rig_path, float fps,
	float ground_y, float limit_tolerance_deg, float max_angular_speed_deg_s,
	char* report_json, std::uint32_t report_capacity)
{
	using namespace prism::animation;
	kinematic_thresholds th{};
	th.ground_y = ground_y;
	th.limit_tolerance_deg = limit_tolerance_deg;
	th.max_angular_speed_deg_s = max_angular_speed_deg_s;
	bake_bundle b{};
	kinematic_report rep{};
	gltf_error err{};
	auto finish = [&](bool valid) -> std::uint32_t {
		write_report_json(kinematic_report_to_json(b.sk, th, rep, err, valid, 256u), report_json, report_capacity);
		return (valid && err.code == gltf_ok && rep.total() == 0u) ? 1u : 0u;
	};
	if (!skeleton_path || !anims_path)
	{
		set_gltf_error(err, gltf_err_input, "skeleton and anims paths are required");
		return finish(false);
	}
	if (!std::isfinite(ground_y) || !std::isfinite(limit_tolerance_deg) || limit_tolerance_deg < 0.f
		|| !std::isfinite(max_angular_speed_deg_s) || !(max_angular_speed_deg_s > 0.f))
	{
		set_gltf_error(err, gltf_err_input, "invalid thresholds: groundY finite, limitToleranceDeg >= 0, maxAngularSpeedDegPerSec > 0");
		return finish(false);
	}
	if (!load_and_bake(skeleton_path, anims_path, clip_index, layers_path, rig_path, fps, b, err))
		return finish(false);
	if (!validate_baked_kinematics(b.sk, b.baked, b.has_rig ? &b.rig : nullptr, th, rep))
	{
		set_gltf_error(err, gltf_err_input, "skeleton and baked clip joint count mismatch");
		return finish(false);
	}
	return finish(true);
}

EDITOR_INTERFACE std::uint32_t AnimReimportCheck(const char* skeleton_path, const char* layers_path,
	const char* gltf_path, char* report_json, std::uint32_t report_capacity)
{
	using namespace prism::animation;
	gltf_check_report report{};
	if (!skeleton_path || !gltf_path)
	{
		set_report_error(report, gltf_err_input, "skeleton and glTF paths are required");
		return finish_report(report, false, report_json, report_capacity);
	}

	std::vector<u8> skel_bytes;
	if (!read_file_bytes(skeleton_path, skel_bytes))
	{
		set_report_error(report, gltf_err_io, "cannot read skeleton file");
		return finish_report(report, false, report_json, report_capacity);
	}
	skeleton_data sk{};
	parse_error perr{};
	if (!parse_skeleton(skel_bytes.data(), skel_bytes.size(), sk, perr))
	{
		set_report_error(report, gltf_err_parse, perr.message);
		return finish_report(report, false, report_json, report_capacity);
	}

	const bool has_layers = layers_path && layers_path[0] != '\0';
	anim_layer_doc layers{};
	if (has_layers)
	{
		std::vector<u8> layer_bytes;
		if (!read_file_bytes(layers_path, layer_bytes))
		{
			set_report_error(report, gltf_err_io, "cannot read layers file");
			return finish_report(report, false, report_json, report_capacity);
		}
		anim_layer_parse_error lerr{};
		if (!parse_anim_layer_doc(reinterpret_cast<const char*>(layer_bytes.data()), layer_bytes.size(), sk, layers, lerr))
		{
			set_report_error(report, gltf_err_parse, lerr.message);
			return finish_report(report, false, report_json, report_capacity);
		}
	}

	std::vector<u8> gltf_bytes;
	if (!read_file_bytes(gltf_path, gltf_bytes))
	{
		set_report_error(report, gltf_err_io, "cannot read glTF file");
		return finish_report(report, false, report_json, report_capacity);
	}
	const bool parsed = check_gltf_roundtrip(sk, reinterpret_cast<const char*>(gltf_bytes.data()), gltf_bytes.size(),
		has_layers ? &layers : nullptr, nullptr, report);
	return finish_report(report, parsed, report_json, report_capacity);
}

EDITOR_INTERFACE std::uint32_t SetEntityAnimationEvents(std::uint64_t entity_id,
	const float* times, const char* const* names, std::uint32_t count)
{
	using namespace prism;
	animation_player::component c{ animation_player::animation_player_component_id{ static_cast<id::id_type>(entity_id) } };
	std::vector<animation::anim_event> evs;
	evs.reserve(count);
	for (std::uint32_t i = 0; i < count; ++i)
	{
		animation::anim_event e{};
		e.time = times ? times[i] : 0.f;
		if (names && names[i])
		{
			std::strncpy(e.name, names[i], sizeof(e.name) - 1);
			e.name[sizeof(e.name) - 1] = '\0';
		}
		evs.push_back(e);
	}
	return animation_player::set_events(c, evs.empty() ? nullptr : evs.data(), static_cast<u32>(evs.size())) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t ReadEntityAnimationTriggeredEvents(std::uint64_t entity_id,
	float* out_times, std::uint32_t max_events, char* out_names_buf, std::uint32_t names_buf_cap)
{
	using namespace prism;
	animation_player::component c{ animation_player::animation_player_component_id{ static_cast<id::id_type>(entity_id) } };
	std::vector<animation::anim_event> evs(max_events > 0 ? max_events : 16);
	const u32 total = animation_player::read_triggered_events(c, evs.data(), static_cast<u32>(evs.size()));
	const u32 n = total < max_events ? total : max_events;
	if (out_times)
	{
		for (u32 i = 0; i < n; ++i) out_times[i] = evs[i].time;
	}
	if (out_names_buf && names_buf_cap > 0)
	{
		std::string joined;
		for (u32 i = 0; i < total && i < evs.size(); ++i)
		{
			if (i > 0) joined.push_back('\n');
			joined += evs[i].name;
		}
		const size_t copy_len = joined.size() < static_cast<size_t>(names_buf_cap - 1)
			? joined.size() : static_cast<size_t>(names_buf_cap - 1);
		if (copy_len > 0) std::memcpy(out_names_buf, joined.data(), copy_len);
		out_names_buf[copy_len] = '\0';
	}
	return total;
}

EDITOR_INTERFACE std::uint32_t SetRenderMeshAnimationSource(std::uint64_t mesh_entity, std::uint64_t source_entity)
{
	using namespace prism;
	auto* mesh = graphics::RenderMesh::GetByEntityId(static_cast<id::id_type>(mesh_entity));
	if (!mesh) return 0;
	mesh->SetAnimationSource(static_cast<id::id_type>(source_entity));
	return 1;
}

} // extern "C"
