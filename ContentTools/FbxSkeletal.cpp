// FbxSkeletal: character-animation S1 FBX skeletal import.
//
// Same four-artifact contract as GltfSkeletal (see that file's header and
// Docs/reports/production/character-animation/S1/scope-and-contracts.md).
//
// FBX specifics (frozen):
//   * The scene is loaded here, force-converted to FbxAxisSystem::MayaYUp
//     (right-handed, +Y up; meters via FbxSystemUnit factor) and adopted by
//     fbx_context so mesh and skeleton extraction share one converted scene.
//     The static ImportFbx path is untouched (no axis conversion).
//   * Skeleton joints = nodes with an FbxSkeleton attribute, depth-first.
//   * Joint identity inside a mesh's weight table = FbxSkin cluster index
//     (skin-local, mirroring glTF's JOINTS_0 semantics); remapped to
//     skeleton order here.
//   * Inverse bind matrices = inverse of the joint's post-conversion global
//     transform at time 0 (cluster-stored TransformLinkMatrix values predate
//     ConvertScene and may be stale; live evaluation stays consistent with
//     the baked (world-space) mesh positions — skinning math needs
//     inv(worldBind) exactly).
//   * Rotation order other than eEulerXYZ is rejected (unsupported_feature);
//     euler keys are converted via FbxAMatrix::SetR so the math matches the
//     SDK's authored semantics.
//   * Per-channel translation/rotation/scale curves are fused on the union
//     of native key times; non-linear (cubic) segments are flattened to
//     linear with a report note (contract §1 limitation, same as glTF
//     CUBICSPLINE). Constant-everywhere channels become STEP tracks.

#include "FbxImporter.h"
#include "SkeletalTypes.h"
#include "Geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace prism::tools
{
	namespace
	{
		std::mutex& fbx_skeletal_mutex()
		{
			static std::mutex m;
			return m;
		}

		skl_mat4 to_skl(const FbxAMatrix& f)
		{
			// FbxAMatrix follows the ROW-vector convention (translation lives in
			// the 4th ROW: Get(3,0..2)). The engine's skl_mat4 is column-major
			// with COLUMN vectors (translation at m[12..14]); transposing the
			// numeric layout converts between the two conventions.
			skl_mat4 r{};
			for (u32 row{ 0 }; row < 4; ++row)
			{
				for (u32 col{ 0 }; col < 4; ++col)
				{
					r.m[row * 4 + col] = (f32)f.Get((int)row, (int)col);
				}
			}
			return r;
		}

		math::v4 quat_from_euler_deg(const FbxVector4& euler)
		{
			// eEulerXYZ 语义经 SDK 矩阵（与 authored 动画一致），再转四元数。
			FbxAMatrix rot{};
			rot.SetR(euler);
			math::v3 t{}, s{};
			math::v4 q{};
			skeletal_math::to_trs(to_skl(rot), t, q, s);
			return q;
		}

		// 深度优先收集骨架关节（FbxSkeleton attribute）。
		void collect_joints(FbxNode* node, utl::vector<FbxNode*>& out,
			std::unordered_map<FbxNode*, u32>& index_of, u32 depth)
		{
			if (!node || depth > 64) return;
			for (s32 ai{ 0 }; ai < node->GetNodeAttributeCount(); ++ai)
			{
				FbxNodeAttribute* attribute{ node->GetNodeAttributeByIndex(ai) };
				if (attribute && attribute->GetAttributeType() == FbxNodeAttribute::eSkeleton)
				{
					if (index_of.find(node) == index_of.end())
					{
						index_of.emplace(node, (u32)out.size());
						out.emplace_back(node);
					}
					break;
				}
			}
			const s32 child_count{ node->GetChildCount() };
			for (s32 ci{ 0 }; ci < child_count; ++ci)
			{
				collect_joints(node->GetChild(ci), out, index_of, depth + 1);
			}
		}

		FbxSkin* find_first_skin(FbxMesh* fbx_mesh)
		{
			if (!fbx_mesh) return nullptr;
			const s32 deformer_count{ fbx_mesh->GetDeformerCount() };
			for (s32 di{ 0 }; di < deformer_count; ++di)
			{
				FbxDeformer* deformer{ fbx_mesh->GetDeformer(di) };
				if (deformer && deformer->GetDeformerType() == FbxDeformer::eSkin)
				{
					return (FbxSkin*)deformer;
				}
			}
			return nullptr;
		}

		// 一个通道曲线的键时间集合（秒）。
		void collect_curve_times(FbxAnimCurve* curve, std::vector<double>& times)
		{
			if (!curve) return;
			const int key_count{ curve->KeyGetCount() };
			for (int k{ 0 }; k < key_count; ++k)
			{
				times.emplace_back(curve->KeyGetTime(k).GetSecondDouble());
			}
		}

		// 通道在指定时间的值（SDK Evaluate 覆盖 cubic/linear 语义）。
		double evaluate_channel(FbxAnimCurve* curve, double time_seconds)
		{
			if (!curve) return 0.0;
			FbxTime t{};
			t.SetSecondDouble(time_seconds);
			return curve->Evaluate(t);
		}

		bool any_cubic_key(FbxAnimCurve* curve)
		{
			if (!curve) return false;
			const int key_count{ curve->KeyGetCount() };
			for (int k{ 0 }; k < key_count; ++k)
			{
				if (curve->KeyGetInterpolation(k) != FbxAnimCurveDef::eInterpolationLinear &&
					curve->KeyGetInterpolation(k) != FbxAnimCurveDef::eInterpolationConstant)
				{
					return true;
				}
			}
			return false;
		}

		bool all_constant_keys(FbxAnimCurve* curve)
		{
			if (!curve) return false;
			const int key_count{ curve->KeyGetCount() };
			if (key_count == 0) return false;
			for (int k{ 0 }; k < key_count; ++k)
			{
				if (curve->KeyGetInterpolation(k) != FbxAnimCurveDef::eInterpolationConstant)
				{
					return false;
				}
			}
			return true;
		}

		// 一条融合轨道：三条通道（X/Y/Z 或欧拉）在键时间并集上采样。
		bool build_fused_track(FbxNode* node, u32 joint_index, u32 target,
			FbxAnimCurve* cx, FbxAnimCurve* cy, FbxAnimCurve* cz, f32 scene_scale,
			import_anim_track& out_track, bool& saw_cubic)
		{
			std::vector<double> times;
			collect_curve_times(cx, times);
			collect_curve_times(cy, times);
			collect_curve_times(cz, times);
			if (times.empty()) return false;
			std::sort(times.begin(), times.end());
			times.erase(std::unique(times.begin(), times.end(),
				[](double a, double b) { return std::fabs(a - b) < 1e-9; }), times.end());

			saw_cubic = saw_cubic || any_cubic_key(cx) || any_cubic_key(cy) || any_cubic_key(cz);
			const bool step_track{ all_constant_keys(cx) && all_constant_keys(cy) && all_constant_keys(cz) };

			out_track.joint = joint_index;
			out_track.target = target;
			out_track.interpolation = step_track ? anim_interp_step : anim_interp_linear;

			for (double t : times)
			{
				out_track.times.emplace_back((f32)t);
				if (target == anim_target_rotation)
				{
					FbxVector4 euler{ evaluate_channel(cx, t), evaluate_channel(cy, t), evaluate_channel(cz, t) };
					const math::v4 q{ quat_from_euler_deg(euler) };
					out_track.values.emplace_back(q.x);
					out_track.values.emplace_back(q.y);
					out_track.values.emplace_back(q.z);
					out_track.values.emplace_back(q.w);
				}
				else
				{
					for (FbxAnimCurve* curve : { cx, cy, cz })
					{
						double v{ evaluate_channel(curve, t) };
						if (target == anim_target_translation) v *= (double)scene_scale;	// 米
						out_track.values.emplace_back((f32)v);
					}
				}
			}
			return true;
		}
	} // anonymous namespace

	EDITOR_INTERFACE void ImportFbxSkeletal(const char* file, skeletal_import_result* out,
		progression::progress_callback callback)
	{
		assert(file && out);
		*out = skeletal_import_result{};

		const std::lock_guard lock{ fbx_skeletal_mutex() };	// FBX SDK 单线程纪律（同 FbxImporter）

		// ---------------------------------------------------------------------------
		// 1) 加载场景并强制 MayaYUp 轴系（骨骼路径专属；静态路径不变）
		// ---------------------------------------------------------------------------
		FbxManager* manager{ nullptr };
		FbxScene* fbx_scene{ nullptr };
		f32 scene_scale{ 1.f };
		{
			manager = FbxManager::Create();
			if (!manager)
			{
				skeletal_import_result_set_error(*out, skeletal_error_code::fbx_load, file, "FbxManager::Create failed");
				return;
			}
			FbxIOSettings* ios{ FbxIOSettings::Create(manager, IOSROOT) };
			manager->SetIOSettings(ios);
			fbx_scene = FbxScene::Create(manager, "Skeletal Import");
			FbxImporter* importer{ FbxImporter::Create(manager, "Importer") };
			if (!fbx_scene ||
				!(importer && importer->Initialize(file, -1, manager->GetIOSettings()) && importer->Import(fbx_scene)))
			{
				skeletal_import_result_set_error(*out, skeletal_error_code::fbx_load, file,
					"FBX file open/import failed (see log)");
				if (fbx_scene) fbx_scene->Destroy();
				manager->Destroy();
				return;
			}
			importer->Destroy();

			scene_scale = (f32)fbx_scene->GetGlobalSettings().GetSystemUnit().GetConversionFactorTo(FbxSystemUnit::m);
			const FbxAxisSystem axis{ fbx_scene->GetGlobalSettings().GetAxisSystem() };
			if (axis != FbxAxisSystem::MayaYUp)
			{
				FbxAxisSystem::MayaYUp.ConvertScene(fbx_scene);
			}
		}

		// 统一错误出口（持有 SDK 对象）
		auto fail = [&](u32 code, const char* location, const char* message)
		{
			skeletal_import_result_set_error(*out, code, location, message);
			fbx_scene->Destroy();
			manager->Destroy();
		};

		// ---------------------------------------------------------------------------
		// 2) 网格部分：fbx_context 接管已转换场景（import_skin=true），静态管线 cook
		// ---------------------------------------------------------------------------
		scene scene{};
		scene_data data{};
		data.settings = geometry_import_settings{
			178.f,	// smoothing_angle（CookMesh 短形默认）
			1, 1,	// calculate_normals / calculate_tangents
			0,		// reverse_handedness
			0,		// import_embedded_textures
			1,		// import_animations
			0		// coalesce_meshes（蒙皮互斥，契约 §2.1）
		};
		progression progression{ callback };
		u32 mesh_skin_error{ 0 };
		{
			fbx_context ctx{ fbx_context::adopt_scene_tag{}, &scene, &data, &progression, true };
			if (!ctx.adopt_converted_scene(manager, fbx_scene, scene_scale))
			{
				fail(skeletal_error_code::fbx_load, file, "scene adoption failed");
				return;
			}
			ctx.get_scene();
			mesh_skin_error = ctx.skin_error_code();	// 蒙皮数据校验失败的结构化码
		}
		if (scene.lod_groups.empty())
		{
			fail(mesh_skin_error ? mesh_skin_error : skeletal_error_code::no_skeleton, file,
				mesh_skin_error ? "skinned mesh data rejected (see log)"
					: "no skinned mesh imported from the file (see log)");
			return;
		}
		process_scene(scene, data.settings, &progression);
		pack_data(scene, data);
		if (!data.buffer || data.buffer_size == 0)
		{
			fail(skeletal_error_code::unsupported_feature, file, "mesh cook produced an empty blob");
			return;
		}

		// ---------------------------------------------------------------------------
		// 3) 骨架：深度优先收集 FbxSkeleton 节点
		// ---------------------------------------------------------------------------
		FbxNode* root{ fbx_scene->GetRootNode() };
		utl::vector<FbxNode*> joint_nodes;
		std::unordered_map<FbxNode*, u32> joint_index_of;
		collect_joints(root, joint_nodes, joint_index_of, 0);
		if (joint_nodes.empty())
		{
			fail(skeletal_error_code::no_skeleton, file, "file contains no FbxSkeleton nodes");
			return;
		}

		import_skeleton skeleton;
		skeleton.joints.reserve(joint_nodes.size());
		for (FbxNode* node : joint_nodes)
		{
			import_joint joint{};
			joint.name = node->GetName();
			if (joint.name.empty()) joint.name = "joint_" + std::to_string(skeleton.joints.size());

			FbxNode* parent{ node->GetParent() };
			auto parent_it{ parent ? joint_index_of.find(parent) : joint_index_of.end() };
			joint.parent = (parent_it != joint_index_of.end()) ? parent_it->second : u32_invalid_id;

			joint.bind_translation = math::v3{
				(f32)(node->LclTranslation.Get()[0] * (double)scene_scale),
				(f32)(node->LclTranslation.Get()[1] * (double)scene_scale),
				(f32)(node->LclTranslation.Get()[2] * (double)scene_scale) };
			if (node->RotationOrder.Get() != FbxEuler::eEulerXYZ)
			{
				char loc[256];
				std::snprintf(loc, sizeof(loc), "joint '%s'", joint.name.c_str());
				fail(skeletal_error_code::unsupported_feature, loc, "non-XYZ rotation order (frozen rejection)");
				return;
			}
			joint.bind_rotation = quat_from_euler_deg(node->LclRotation.Get());
			joint.bind_scale = math::v3{
				(f32)node->LclScaling.Get()[0], (f32)node->LclScaling.Get()[1], (f32)node->LclScaling.Get()[2] };

			// IBM = inv(转换后全局 bind 变换)。网格顶点已被烘到世界系
			// （get_mesh_data EvaluateGlobalTransform），蒙皮数学需要 inv(worldBind)。
			const FbxAMatrix global_bind{ node->EvaluateGlobalTransform(FbxTime{}) };
			skl_mat4 bind{ to_skl(global_bind) };
			skl_mat4 inv{};
			if (!skeletal_math::invert(bind, inv))
			{
				char loc[256];
				std::snprintf(loc, sizeof(loc), "joint '%s'", joint.name.c_str());
				fail(skeletal_error_code::inverse_bind_invalid, loc, "bind global transform is singular");
				return;
			}
			joint.inverse_bind = inv;
			skeleton.joints.emplace_back(std::move(joint));
		}

		// ---------------------------------------------------------------------------
		// 4) mesh↔skin 关联 + cluster→骨架关节映射 + 权重表读回
		// ---------------------------------------------------------------------------
		std::unordered_map<std::string, u32> mesh_name_to_skin;	// mesh 名 → skin 序
		std::vector<std::vector<u32>> cluster_to_joint;			// 每 skin：cluster 序 → 骨架关节序
		bool walk_aborted{ false };

		std::function<void(FbxNode*, u32)> walk_meshes = [&](FbxNode* node, u32 depth)
		{
			if (!node || depth > 64 || walk_aborted) return;
			for (s32 ai{ 0 }; ai < node->GetNodeAttributeCount() && !walk_aborted; ++ai)
			{
				FbxNodeAttribute* attribute{ node->GetNodeAttributeByIndex(ai) };
				if (!attribute || attribute->GetAttributeType() != FbxNodeAttribute::eMesh) continue;
				FbxMesh* fbx_mesh{ (FbxMesh*)attribute };
				FbxSkin* skin{ find_first_skin(fbx_mesh) };
				if (!skin) continue;

				std::string mesh_name{ node->GetName()[0] != '\0' ? node->GetName() : fbx_mesh->GetName() };
				auto it{ mesh_name_to_skin.find(mesh_name) };
				if (it != mesh_name_to_skin.end())
				{
					char loc[256];
					std::snprintf(loc, sizeof(loc), "mesh '%s'", mesh_name.c_str());
					fail(skeletal_error_code::mesh_name_collision, loc,
						"multiple skinned meshes share a name");
					walk_aborted = true;
					return;
				}
				const u32 skin_idx{ (u32)cluster_to_joint.size() };
				mesh_name_to_skin.emplace(mesh_name, skin_idx);

				std::vector<u32>& map{ cluster_to_joint.emplace_back() };
				const s32 cluster_count{ skin->GetClusterCount() };
				map.resize((u32)cluster_count, u32_invalid_id);
				for (s32 ci{ 0 }; ci < cluster_count; ++ci)
				{
					FbxCluster* cluster{ skin->GetCluster(ci) };
					FbxNode* link{ cluster ? cluster->GetLink() : nullptr };
					auto joint_it{ link ? joint_index_of.find(link) : joint_index_of.end() };
					if (joint_it == joint_index_of.end())
					{
						char loc[256];
						std::snprintf(loc, sizeof(loc), "mesh '%s' cluster %d", mesh_name.c_str(), ci);
						fail(skeletal_error_code::joint_index_out_of_range, loc,
							"cluster links a node that is not a skeleton joint");
						walk_aborted = true;
						return;
					}
					map[ci] = joint_it->second;
				}
			}
			const s32 child_count{ node->GetChildCount() };
			for (s32 ci{ 0 }; ci < child_count && !walk_aborted; ++ci)
			{
				walk_meshes(node->GetChild(ci), depth + 1);
			}
		};
		walk_meshes(root, 0);
		if (walk_aborted) return;
		if (cluster_to_joint.empty())
		{
			fail(skeletal_error_code::no_skeleton, file, "no FbxSkin deformer found on any mesh");
			return;
		}

		skeleton.skins.resize(cluster_to_joint.size());
		for (auto& kv : mesh_name_to_skin)
		{
			skeleton.skins[kv.second].mesh_name = kv.first;
		}

		for (auto& lod : scene.lod_groups)
		{
			for (mesh& m : lod.meshes)
			{
				if (m.lod_id != 0) continue;
				auto skin_it{ mesh_name_to_skin.find(m.name) };
				if (skin_it == mesh_name_to_skin.end()) continue;
				const u32 skin_idx{ skin_it->second };
				import_skin& skin{ skeleton.skins[skin_idx] };

				if (skin.vertex_count != 0)
				{
					char loc[256];
					std::snprintf(loc, sizeof(loc), "mesh '%s'", m.name.c_str());
					fail(skeletal_error_code::mesh_name_collision, loc,
						"duplicate base-lod mesh name for a skinned mesh");
					return;
				}

				const std::vector<u32>& joint_map{ cluster_to_joint[skin_idx] };
				skin.vertices.resize(m.vertices.size());
				skin.vertex_count = (u32)m.vertices.size();
				for (u32 vi{ 0 }; vi < m.vertices.size(); ++vi)
				{
					const vertex& v{ m.vertices[vi] };
					import_skin_vertex sv{};
					f32 sum{ 0.f };
					for (u32 c{ 0 }; c < 4; ++c)
					{
						const u32 cluster_idx{ skeletal_math::joint_at(v.joint_indices, c) };
						const f32 w{ skeletal_math::weight_at(v.joint_weights, c) };
						if (cluster_idx != u32_invalid_id)
						{
							if (cluster_idx >= joint_map.size() || joint_map[cluster_idx] == u32_invalid_id)
							{
								char loc[256];
								std::snprintf(loc, sizeof(loc), "mesh '%s' vertex %u", m.name.c_str(), vi);
								fail(skeletal_error_code::joint_index_out_of_range, loc,
									"skinned vertex references a cluster without a joint");
								return;
							}
							sv.joints[c] = (u16)joint_map[cluster_idx];
							sv.weights[c] = w;
							sum += w;
						}
					}
					if (!std::isfinite(sum) || sum <= 1e-8f)
					{
						char loc[256];
						std::snprintf(loc, sizeof(loc), "mesh '%s' vertex %u", m.name.c_str(), vi);
						fail(skeletal_error_code::weights_invalid, loc,
							"cooked vertex has invalid skin weights");
						return;
					}
					skin.vertices[vi] = sv;
				}
			}
		}
		for (u32 si{ 0 }; si < skeleton.skins.size(); ++si)
		{
			if (skeleton.skins[si].mesh_name.empty() || skeleton.skins[si].vertex_count == 0)
			{
				char loc[256];
				std::snprintf(loc, sizeof(loc), "skin %u", si);
				fail(skeletal_error_code::no_skeleton, loc,
					"skin is not referenced by any cooked mesh (no weights emitted)");
				return;
			}
		}

		// ---------------------------------------------------------------------------
		// 5) 动画：每个 FbxAnimStack = 一个 clip；关节节点 × T/R/S 通道
		// ---------------------------------------------------------------------------
		const int stack_count{ fbx_scene->GetSrcObjectCount<FbxAnimStack>() };
		for (int si{ 0 }; si < stack_count; ++si)
		{
			FbxAnimStack* stack{ fbx_scene->GetSrcObject<FbxAnimStack>(si) };
			if (!stack) continue;
			fbx_scene->SetCurrentAnimationStack(stack);
			FbxAnimLayer* layer{ stack->GetMember<FbxAnimLayer>(0) };
			if (!layer) continue;

			import_animation clip{};
			clip.name = stack->GetName()[0] != '\0' ? stack->GetName() : ("clip_" + std::to_string(si));
			bool saw_cubic{ false };

			for (FbxNode* node : joint_nodes)
			{
				const u32 joint_idx{ joint_index_of[node] };
				struct channel_set
				{
					const char* name;
					u32 target;
					FbxPropertyT<FbxDouble3>* property;
				};
				FbxPropertyT<FbxDouble3>* properties[3]{
					&node->LclTranslation, &node->LclRotation, &node->LclScaling };
				const u32 targets[3]{ anim_target_translation, anim_target_rotation, anim_target_scale };

				for (u32 pi{ 0 }; pi < 3; ++pi)
				{
					FbxAnimCurveNode* curve_node{ properties[pi]->GetCurveNode(layer) };
					if (!curve_node) continue;

					FbxAnimCurve* channels[3]{};
					u32 channel_count{ 0 };
					for (unsigned c{ 0 }; c < 3 && c < (unsigned)curve_node->GetChannelsCount(); ++c)
					{
						channels[c] = curve_node->GetCurve(c);
						if (channels[c]) ++channel_count;
					}
					if (channel_count == 0) continue;

					import_anim_track track{};
					if (!build_fused_track(node, joint_idx, targets[pi],
						channels[0], channels[1], channels[2], scene_scale, track, saw_cubic))
					{
						continue;
					}
					clip.duration = clip.duration > track.times.back() ? clip.duration : track.times.back();
					clip.tracks.emplace_back(std::move(track));
				}
			}

			if (clip.tracks.empty())
			{
				char loc[256];
				std::snprintf(loc, sizeof(loc), "animation stack %d ('%s')", si, clip.name.c_str());
				fail(skeletal_error_code::empty_animation, loc, "animation stack carries no joint curves");
				return;
			}
			if (saw_cubic)
			{
				std::cerr << "FbxSkeletal: clip '" << clip.name
						  << "' has cubic-interpolated keys flattened to linear (S1 冻结降级)\n";
			}
			skeleton.animations.emplace_back(std::move(clip));
		}

		// ---------------------------------------------------------------------------
		// 6) 序列化产物
		// ---------------------------------------------------------------------------
		utl::vector<u8> skeleton_blob;
		utl::vector<u8> animations_blob;
		write_skeleton_blob(skeleton, skeleton_blob);
		write_animations_blob(skeleton.animations, animations_blob);

		out->mesh_blob = data.buffer;			// 所有权移交 result（分配器同源）
		out->mesh_blob_size = data.buffer_size;
		data.buffer = nullptr;					// 防 fail 路径双重释放
		out->animation_count = (u32)skeleton.animations.size();
		if (skeleton_blob.size())
		{
			out->skeleton_blob = skeletal_alloc(skeleton_blob.size());
			if (out->skeleton_blob)
			{
				std::memcpy(out->skeleton_blob, skeleton_blob.data(), skeleton_blob.size());
				out->skeleton_blob_size = (u32)skeleton_blob.size();
			}
		}
		if (animations_blob.size())
		{
			out->animations_blob = skeletal_alloc(animations_blob.size());
			if (out->animations_blob)
			{
				std::memcpy(out->animations_blob, animations_blob.data(), animations_blob.size());
				out->animations_blob_size = (u32)animations_blob.size();
			}
		}
		fbx_scene->Destroy();
		manager->Destroy();
	}
} // prism::tools
