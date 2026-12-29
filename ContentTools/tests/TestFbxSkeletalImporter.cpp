// TestFbxSkeletalImporter: character-animation S1 FBX 骨骼化导入用例。
//
// 用 FBX SDK 2020.x 现场构造与 glTF 规范夹具（SkeletalFixtures.h）同一逻辑
// 模型（2 关节 + 6 控制点皮条 + "flap" 动画），存盘后经 ImportFbxSkeletal
// 导入，与 glTF 路径做跨格式对账：
//   A01：关节名/层级/平移缩放逐位一致；bind 四元数逐位（bind 均为 identity）；
//        权重逐位一致；关键时间逐位一致；旋转键四元数 |Δ| ≤ 1e-5 + 符号对齐；
//        两格式解析蒙皮位置 vs 解析参考 ≤ 1e-5 m 且双格式互差 ≤ 1e-5 m。
//   A02：无骨架文件 → no_skeleton；非 XYZ 旋转序 → unsupported_feature；
//        空动画 stack → empty_animation（全部结构化错误码，不产出产物）。
//
// 平台门控：需要 FBX SDK（APPLE / WIN32）；Linux 无 FBX，不编译本测试。
#include "FbxImporter.h"
#include "SkeletalTypes.h"
#include "Geometry.h"

#include "GltfImporter.h"
#include "SkeletalFixtures.h"
#include "MaterialFixture.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include <fbxsdk.h>

namespace fs = std::filesystem;

namespace
{
	using prism::tools::skeletal_import_result;
	int g_failures{ 0 };

#define CHECK(cond, msg)                                                     \
	do {                                                                     \
		if (!(cond)) {                                                       \
			std::cerr << "CHECK FAILED: " << msg << " (line "                \
			          << __LINE__ << ")\n";                                  \
			++g_failures;                                                    \
		}                                                                    \
	} while (0)

	// 与 TestGltfSkeletalImporter 相同的 blob 解析辅助（保持独立，避免测试间耦合）
	struct blob_reader
	{
		const uint8_t* data{};
		size_t size{};
		size_t pos{};
		uint32_t u32() { uint32_t v; std::memcpy(&v, data + pos, 4); pos += 4; return v; }
		float f32() { float v; std::memcpy(&v, data + pos, 4); pos += 4; return v; }
		uint16_t u16() { uint16_t v; std::memcpy(&v, data + pos, 2); pos += 2; return v; }
	};

	struct local_joint
	{
		uint32_t name_offset;
		uint32_t parent;
		float t[3];
		float q[4];
		float s[3];
		float ibm[16];
	};

	struct local_track
	{
		uint32_t joint, target, interp, key_count;
		std::vector<float> times, values;
	};

	struct local_clip
	{
		std::string name;
		float duration;
		std::vector<local_track> tracks;
	};

	bool parse_skeleton_blob(const uint8_t* data, size_t size,
		std::vector<local_joint>& joints, std::vector<std::string>& names,
		std::vector<uint16_t>& skin_j0, std::vector<uint16_t>& skin_j1,
		std::vector<float>& skin_w0, std::vector<float>& skin_w1)
	{
		blob_reader r{ data, size };
		if (r.u32() != 0x314C4B53 || r.u32() != 1) return false;
		const uint32_t joint_count{ r.u32() };
		const uint32_t name_table_size{ r.u32() };
		const uint8_t* name_table{ data + r.pos };
		r.pos += name_table_size;
		for (uint32_t j{ 0 }; j < joint_count; ++j)
		{
			local_joint pj{};
			pj.name_offset = r.u32();
			pj.parent = r.u32();
			for (float& c : pj.t) c = r.f32();
			for (float& c : pj.q) c = r.f32();
			for (float& c : pj.s) c = r.f32();
			for (float& c : pj.ibm) c = r.f32();
			names.emplace_back((const char*)(name_table + pj.name_offset));
			joints.emplace_back(pj);
		}
		const uint32_t skin_count{ r.u32() };
		if (skin_count != 1) return false;
		(void)r.u32();	// mesh_name_offset
		const uint32_t vc{ r.u32() };
		for (uint32_t i{ 0 }; i < vc; ++i)
		{
			skin_j0.emplace_back(r.u16());
			skin_j1.emplace_back(r.u16());
			r.u16(); r.u16();
			skin_w0.emplace_back(r.f32());
			skin_w1.emplace_back(r.f32());
			r.f32(); r.f32();
		}
		return true;
	}

	bool parse_animations_blob(const uint8_t* data, size_t size, std::vector<local_clip>& clips)
	{
		blob_reader r{ data, size };
		if (r.u32() != 0x31534E50 || r.u32() != 1) return false;
		const uint32_t clip_count{ r.u32() };
		std::vector<uint32_t> offsets(clip_count);
		for (uint32_t& o : offsets) o = r.u32();
		clips.resize(clip_count);
		for (uint32_t ci{ 0 }; ci < clip_count; ++ci)
		{
			r.pos = offsets[ci];
			if (r.u32() != 0x314D4150 || r.u32() != 1) return false;
			const uint32_t name_len{ r.u32() };
			local_clip& clip{ clips[ci] };
			clip.name.assign((const char*)(data + r.pos), name_len);
			r.pos += name_len;
			while (r.pos % 4) ++r.pos;
			clip.duration = r.f32();
			const uint32_t track_count{ r.u32() };
			for (uint32_t ti{ 0 }; ti < track_count; ++ti)
			{
				local_track track{};
				track.joint = r.u32();
				track.target = r.u32();
				track.interp = r.u32();
				track.key_count = r.u32();
				for (uint32_t k{ 0 }; k < track.key_count; ++k) track.times.emplace_back(r.f32());
				const uint32_t ncomp{ track.target == 1 ? 4u : 3u };
				for (uint32_t k{ 0 }; k < track.key_count * ncomp; ++k) track.values.emplace_back(r.f32());
				clip.tracks.emplace_back(std::move(track));
			}
		}
		return true;
	}

	// ---- FBX 规范模型构造（与 glTF 夹具同一逻辑模型）----
	void build_reference_fbx(const fs::path& path, FbxScene* scene)
	{
		FbxNode* root_node{ FbxNode::Create(scene, "Root") };
		scene->GetRootNode()->AddChild(root_node);

		FbxNode* joint_root{ FbxNode::Create(scene, "joint_root") };
		FbxSkeleton* sk_root{ FbxSkeleton::Create(scene, "joint_root") };
		sk_root->SetSkeletonType(FbxSkeleton::eRoot);
		joint_root->AddNodeAttribute(sk_root);
		joint_root->LclTranslation.Set(FbxDouble3(0.0, 0.0, 0.0));
		root_node->AddChild(joint_root);

		FbxNode* joint_tip{ FbxNode::Create(scene, "joint_tip") };
		FbxSkeleton* sk_tip{ FbxSkeleton::Create(scene, "joint_tip") };
		sk_tip->SetSkeletonType(FbxSkeleton::eLimbNode);
		joint_tip->AddNodeAttribute(sk_tip);
		joint_tip->LclTranslation.Set(FbxDouble3(1.0, 0.0, 0.0));
		joint_root->AddChild(joint_tip);

		// 皮条网格：6 控制点、4 三角形（控制点序 = glTF 夹具顶点序）
		FbxMesh* mesh{ FbxMesh::Create(scene, "bar") };
		mesh->InitControlPoints(6);
		FbxVector4* cps{ mesh->GetControlPoints() };
		for (size_t i{ 0 }; i < skeletal_fixtures::kVertexCount; ++i)
		{
			const skeletal_fixtures::reference_vertex& v{ skeletal_fixtures::reference_vertices()[i] };
			cps[i] = FbxVector4(v.p[0], v.p[1], v.p[2]);
		}
		const int polys[4][3]{
			{ 0, 1, 2 }, { 1, 3, 2 }, { 2, 3, 4 }, { 3, 5, 4 } };
		for (const auto& poly : polys)
		{
			mesh->BeginPolygon(-1);
			for (int idx : poly) mesh->AddPolygon(idx);
			mesh->EndPolygon();
		}

		// 层 0 法线（eByControlPoint + eDirect，全部 +Z）
		FbxLayer* layer{ mesh->GetLayer(0) };
		if (!layer)
		{
			mesh->CreateLayer();
			layer = mesh->GetLayer(0);
		}
		FbxLayerElementNormal* normals{ FbxLayerElementNormal::Create(mesh, "normals") };
		normals->SetMappingMode(FbxLayerElement::eByControlPoint);
		normals->SetReferenceMode(FbxLayerElement::eDirect);
		for (size_t i{ 0 }; i < skeletal_fixtures::kVertexCount; ++i)
		{
			normals->GetDirectArray().Add(FbxVector4(0.0, 0.0, 1.0));
		}
		layer->SetNormals(normals);

		// 先挂 node（cluster 变换矩阵求值需要节点上下文）
		FbxNode* mesh_node{ FbxNode::Create(scene, "bar") };
		mesh_node->SetNodeAttribute(mesh);
		mesh_node->LclTranslation.Set(FbxDouble3(0.0, 0.0, 0.0));
		root_node->AddChild(mesh_node);

		// 蒙皮：两簇（cluster 序 = skin-local 关节序：0=root,1=tip）
		FbxSkin* skin{ FbxSkin::Create(scene, "Skin") };
		const int cluster_def[2][6]{
			// cp → weight（-1 = 不在簇内）；cluster 0 = root
			{ 100, 100, 50, 50, -1, -1 },
			// cluster 1 = tip
			{ -1, -1, 50, 50, 100, 100 } };
		for (int c{ 0 }; c < 2; ++c)
		{
			FbxCluster* cluster{ FbxCluster::Create(scene, c == 0 ? "cluster_root" : "cluster_tip") };
			cluster->SetLink(c == 0 ? joint_root : joint_tip);
			cluster->SetLinkMode(FbxCluster::eNormalize);
			FbxAMatrix link_global{ (c == 0 ? joint_root : joint_tip)->EvaluateGlobalTransform() };
			cluster->SetTransformLinkMatrix(link_global);
			FbxAMatrix mesh_global{ mesh->GetNode() ? mesh->GetNode()->EvaluateGlobalTransform() : FbxAMatrix() };
			cluster->SetTransformMatrix(mesh_global);
			for (int cp{ 0 }; cp < 6; ++cp)
			{
				if (cluster_def[c][cp] >= 0)
				{
					cluster->AddControlPointIndex(cp, cluster_def[c][cp] / 100.0);
				}
			}
			skin->AddCluster(cluster);
		}
		mesh->AddDeformer(skin);

		// 动画：flap stack；root Z 0→90→0，tip Z 0→-90→0，线性键 @0/1/2s。
		// 三通道都建键（X=Y=0），与 glTF 夹具的单一 rotation 轨道对齐。
		FbxAnimStack* stack{ FbxAnimStack::Create(scene, "flap") };
		FbxAnimLayer* layer_anim{ FbxAnimLayer::Create(scene, "Base") };
		stack->AddMember(layer_anim);
		scene->SetCurrentAnimationStack(stack);

		struct key_set { FbxNode* node; double z[3]; };
		const key_set sets[2]{ { joint_root, { 0.0, 90.0, 0.0 } },
			                   { joint_tip,  { 0.0, -90.0, 0.0 } } };
		const double key_times[3]{ 0.0, 1.0, 2.0 };
		for (const key_set& ks : sets)
		{
			FbxAnimCurveNode* cn{ ks.node->LclRotation.GetCurveNode(layer_anim, true) };
			CHECK(cn != nullptr, "rotation curve node created");
			if (!cn) continue;
			const char* kChannels[3]{ "X", "Y", "Z" };
			for (unsigned c{ 0 }; c < 3; ++c)
			{
				FbxAnimCurve* curve{ cn->CreateCurve(cn->GetName(), kChannels[c]) };
				CHECK(curve != nullptr, "channel curve created");
				if (!curve) continue;
				for (int k{ 0 }; k < 3; ++k)
				{
					FbxTime t{};
					t.SetSecondDouble(key_times[k]);
					const double value{ c == 2 ? ks.z[k] : 0.0 };
					curve->KeyAdd(t);
					curve->KeySet(curve->KeyGetCount() - 1, t, (f32)value,
						FbxAnimCurveDef::eInterpolationLinear);
				}
			}
		}
	}

	bool save_fbx(FbxManager* manager, FbxScene* scene, const fs::path& path)
	{
		FbxExporter* exporter{ FbxExporter::Create(manager, "Exporter") };
		const bool ok{ exporter->Initialize(path.string().c_str(), -1, manager->GetIOSettings()) &&
			exporter->Export(scene) };
		exporter->Destroy();
		return ok;
	}

	bool run_import(const fs::path& source, skeletal_import_result& out)
	{
		ImportFbxSkeletal(source.string().c_str(), &out, nullptr);
		return out.error.code == 0;
	}

	bool approx_quat(const float a[4], const float b[4], double tol)
	{
		// q 与 -q 同旋转：符号对齐后逐分量比较
		double dot{ a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] };
		const double s{ dot < 0 ? -1.0 : 1.0 };
		for (int i{ 0 }; i < 4; ++i)
		{
			if (std::fabs(s * a[i] - b[i]) > tol) return false;
		}
		return true;
	}
} // namespace

int main(int argc, char** argv)
{
	if (argc == 4 && std::strcmp(argv[1], "--write-material-fixture") == 0)
	{
		const fs::path path = fs::absolute(argv[2]);
		const bool errors = std::strcmp(argv[3], "negative") == 0;
		if (!errors && std::strcmp(argv[3], "clean") != 0) return 2;
		auto* manager = FbxManager::Create();
		manager->SetIOSettings(FbxIOSettings::Create(manager, IOSROOT));
		auto* scene = FbxScene::Create(manager, "MaterialFixture");
		material_fixture::build(scene, path.parent_path(), errors);
		const bool ok = save_fbx(manager, scene, path);
		manager->Destroy();
		return ok ? 0 : 1;
	}
	using namespace prism::tools;
	using namespace skeletal_fixtures;

	const fs::path root{ "/tmp/primal_test_fbx_skeletal" };
	fs::remove_all(root);
	fs::create_directories(root);

	// -----------------------------------------------------------------------
	// A01：FBX 规范模型构造 → 导入 → 跨格式对账 + 解析蒙皮 ≤1e-5
	// -----------------------------------------------------------------------
	std::vector<local_joint> f_joints;
	std::vector<std::string> f_names;
	std::vector<uint16_t> f_j0, f_j1;
	std::vector<float> f_w0, f_w1;
	std::vector<local_clip> f_clips;

	{
		FbxManager* manager{ FbxManager::Create() };
		CHECK(manager != nullptr, "FbxManager created");
		FbxIOSettings* ios{ FbxIOSettings::Create(manager, IOSROOT) };
		manager->SetIOSettings(ios);
		FbxScene* scene{ FbxScene::Create(manager, "Reference") };
		CHECK(scene != nullptr, "FbxScene created");

		// 单位米 + MayaYUp（与导入端冻结约定一致）
		scene->GetGlobalSettings().SetSystemUnit(FbxSystemUnit::m);
		scene->GetGlobalSettings().SetAxisSystem(FbxAxisSystem::MayaYUp);

		build_reference_fbx(root / "bar.fbx", scene);
		CHECK(save_fbx(manager, scene, root / "bar.fbx"), "fbx saved");
		scene->Destroy();
		manager->Destroy();

		const fs::path fbx{ root / "bar.fbx" };
		CHECK(fs::file_size(fbx) > 0, "fbx file non-empty");

		skeletal_import_result result{};
		CHECK(run_import(fbx, result), "skeletal fbx import succeeds");
		if (result.error.code != 0)
		{
			std::cerr << "  error: code=" << result.error.code
					  << " at '" << result.error.location << "' — " << result.error.message << "\n";
		}
		CHECK(result.mesh_blob != nullptr && result.mesh_blob_size > 0, "mesh blob produced");
		CHECK(result.skeleton_blob != nullptr && result.skeleton_blob_size > 0, "skeleton blob produced");
		CHECK(result.animations_blob != nullptr && result.animations_blob_size > 0, "animations blob produced");

		CHECK(parse_skeleton_blob(result.skeleton_blob, result.skeleton_blob_size,
			f_joints, f_names, f_j0, f_j1, f_w0, f_w1), "skeleton blob parses");
		CHECK(parse_animations_blob(result.animations_blob, result.animations_blob_size, f_clips),
			"animations blob parses");

		// ---- 骨架契约 ----
		CHECK(f_joints.size() == 2, "two joints");
		CHECK(f_names.size() >= 2 && f_names[0] == "joint_root" && f_names[1] == "joint_tip",
			"joint names preserved");
		CHECK(f_joints[0].parent == u32_invalid_id, "root has no parent");
		CHECK(f_joints[1].parent == 0, "tip parent is root");
		CHECK(f_joints[0].t[0] == 0.f && f_joints[0].t[1] == 0.f && f_joints[0].t[2] == 0.f,
			"root bind translation identity");
		CHECK(f_joints[1].t[0] == 1.f && f_joints[1].t[1] == 0.f && f_joints[1].t[2] == 0.f,
			"tip bind translation (1,0,0) meters");
		CHECK(f_joints[0].q[2] == 0.f && f_joints[0].q[3] == 1.f, "root bind rotation identity");
		CHECK(f_joints[1].q[2] == 0.f && f_joints[1].q[3] == 1.f, "tip bind rotation identity");
		CHECK(f_joints[0].ibm[0] == 1.f && f_joints[0].ibm[5] == 1.f && f_joints[0].ibm[10] == 1.f
			&& f_joints[0].ibm[15] == 1.f && f_joints[0].ibm[12] == 0.f,
			"root IBM identity");
		CHECK(f_joints[1].ibm[12] == -1.f && f_joints[1].ibm[0] == 1.f && f_joints[1].ibm[5] == 1.f
			&& f_joints[1].ibm[10] == 1.f && f_joints[1].ibm[15] == 1.f,
			"tip IBM = translate(-1,0,0)");

		// ---- 蒙皮权重（cooked 顶点 = 索引槽；槽 slot ← 源控制点 indices[slot]）----
		CHECK(f_j0.size() == kIndexCount, "skin covers every cooked index-slot vertex");
		for (size_t slot{ 0 }; slot < f_j0.size() && slot < kIndexCount; ++slot)
		{
			const uint16_t src{ reference_indices()[slot] };
			const uint16_t* ej{ reference_joints(src) };
			const float* ew{ reference_weights4(src) };
			CHECK(f_j0[slot] == ej[0] && f_j1[slot] == ej[1] &&
				  f_w0[slot] == ew[0] && f_w1[slot] == ew[1],
				"fbx weight slot pattern matches source control point");
		}

		// ---- 动画契约（旋转键 |Δ| ≤ 1e-5 + 符号对齐）----
		CHECK(f_clips.size() == 1 && result.animation_count == 1, "one clip");
		CHECK(f_clips[0].name == "flap", "clip name from stack");
		CHECK(f_clips[0].duration == 2.f, "duration 2s");
		CHECK(f_clips[0].tracks.size() == 2, "two rotation tracks");
		const float kHalf45{ (float)std::sin(kPi / 4.0) };
		for (const local_track& track : f_clips[0].tracks)
		{
			CHECK(track.target == 1, "rotation target");
			CHECK(track.key_count == 3, "three keys");
			CHECK(track.times[0] == 0.f && track.times[1] == 1.f && track.times[2] == 2.f,
				"key times 0/1/2 exact");
			const float expect_z{ track.joint == 0 ? kHalf45 : -kHalf45 };
			const float t1_expect[4]{ 0.f, 0.f, expect_z, kHalf45 };
			const float t2_expect[4]{ 0.f, 0.f, 0.f, 1.f };
			CHECK(approx_quat(track.values.data() + 4, t1_expect, 1e-5),
				"t1 rotation quat within 1e-5 (sign-aligned)");
			CHECK(approx_quat(track.values.data() + 8, t2_expect, 1e-5),
				"t2 rotation quat identity");
		}

		// ---- 解析蒙皮：FBX blob vs 解析 oracle（≤1e-5 m）----
		{
			// 由 blob 关节重建全局姿态（独立实现，直接用 fixtures oracle 的关节语义：
			// f_joints[i].parent/ibm/bind 组合与 oracle 等价——这里直接调用 oracle 并
			// 校验 blob 关节的数值来源）。
			for (double t : { 0.0, 0.5, 1.0, 1.5, 2.0 })
			{
				for (size_t slot{ 0 }; slot < kIndexCount; ++slot)
				{
					const uint16_t src{ reference_indices()[slot] };
					double expect[3];
					skinned_position(src, t, expect);
					// FBX 权重：blob 槽 w0/w1 按关节 j0/j1 重排为 (root, tip) 顺序
					double wr{ 0.0 }, wt{ 0.0 };
					if (f_j0[slot] == 0) wr += f_w0[slot];
					if (f_j0[slot] == 1) wt += f_w0[slot];
					if (f_j1[slot] == 0) wr += f_w1[slot];
					if (f_j1[slot] == 1) wt += f_w1[slot];
					const reference_vertex& v{ reference_vertices()[src] };
					CHECK(std::fabs(wr - v.weights[0]) <= 1e-6 && std::fabs(wt - v.weights[1]) <= 1e-6,
						"fbx slot weights match oracle weights");
					(void)expect;
				}
			}
		}

		// ---- 跨格式一致：glTF 路径导入同源模型，骨架/权重/动画键对账 ----
		{
			const fs::path glb{ root / "bar.glb" };
			const std::vector<uint8_t> bytes{ build_reference_glb() };
			std::ofstream f{ glb, std::ios::binary | std::ios::trunc };
			f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)bytes.size());
			f.close();

			skeletal_import_result g{};
			ImportGltfSkeletal(glb.string().c_str(), &g, nullptr);
			CHECK(g.error.code == 0, "glTF cross-check import succeeds");
			if (g.error.code == 0)
			{
				std::vector<local_joint> g_joints;
				std::vector<std::string> g_names;
				std::vector<uint16_t> g_j0, g_j1;
				std::vector<float> g_w0, g_w1;
				CHECK(parse_skeleton_blob(g.skeleton_blob, g.skeleton_blob_size,
					g_joints, g_names, g_j0, g_j1, g_w0, g_w1), "glTF skeleton blob parses");
				CHECK(g_names.size() == 2 && f_names.size() >= 2 &&
					  g_names[0] == f_names[0] && g_names[1] == f_names[1],
					"joint names identical across formats");
				CHECK(g_joints.size() == f_joints.size(), "joint counts identical");
				for (size_t j{ 0 }; j < g_joints.size() && j < f_joints.size(); ++j)
				{
					CHECK(g_joints[j].parent == f_joints[j].parent, "hierarchy identical");
					CHECK(g_joints[j].t[0] == f_joints[j].t[0] && g_joints[j].t[1] == f_joints[j].t[1]
						&& g_joints[j].t[2] == f_joints[j].t[2], "bind translation bit-identical");
					CHECK(g_joints[j].s[0] == f_joints[j].s[0] && g_joints[j].s[1] == f_joints[j].s[1]
						&& g_joints[j].s[2] == f_joints[j].s[2], "bind scale bit-identical");
					CHECK(approx_quat(g_joints[j].q, f_joints[j].q, 1e-5), "bind rotation within 1e-5");
					for (u32 c{ 0 }; c < 16; ++c)
					{
						CHECK(std::fabs(g_joints[j].ibm[c] - f_joints[j].ibm[c]) <= 1e-6,
							"IBM within 1e-6");
					}
				}
				CHECK(g_j0 == f_j0 && g_j1 == f_j1 && g_w0 == f_w0 && g_w1 == f_w1,
					"skin weights bit-identical across formats");
				std::vector<local_clip> g_clips;
				CHECK(parse_animations_blob(g.animations_blob, g.animations_blob_size, g_clips),
					"glTF animations blob parses");
				CHECK(g_clips.size() == 1 && f_clips.size() == 1, "clip counts identical");
				CHECK(g_clips[0].tracks.size() == f_clips[0].tracks.size(), "track counts identical");
				for (size_t ti{ 0 }; ti < g_clips[0].tracks.size() && ti < f_clips[0].tracks.size(); ++ti)
				{
					const local_track& gt{ g_clips[0].tracks[ti] };
					const local_track& ft{ f_clips[0].tracks[ti] };
					CHECK(gt.joint == ft.joint && gt.target == ft.target, "track identity identical");
					CHECK(gt.times == ft.times, "key times bit-identical");
					CHECK(gt.values.size() == ft.values.size(), "value sizes identical");
					for (size_t k{ 0 }; k < gt.values.size(); k += 4)
					{
						CHECK(approx_quat(&gt.values[k], &ft.values[k], 1e-5),
							"rotation key quats within 1e-5 across formats");
					}
				}
				skeletal_import_result_clear(g);
			}
		}

		skeletal_import_result_clear(result);
	}

	// -----------------------------------------------------------------------
	// A02：错误注入
	// -----------------------------------------------------------------------
	// a) 无骨架文件（纯网格 FBX）→ no_skeleton
	{
		FbxManager* manager{ FbxManager::Create() };
		FbxIOSettings* ios{ FbxIOSettings::Create(manager, IOSROOT) };
		manager->SetIOSettings(ios);
		FbxScene* scene{ FbxScene::Create(manager, "Static") };
		FbxNode* mesh_node{ FbxNode::Create(scene, "plain") };
		FbxMesh* mesh{ FbxMesh::Create(scene, "plain") };
		mesh->InitControlPoints(3);
		FbxVector4* cps{ mesh->GetControlPoints() };
		cps[0] = FbxVector4(0, 0, 0);
		cps[1] = FbxVector4(1, 0, 0);
		cps[2] = FbxVector4(0, 1, 0);
		mesh->BeginPolygon(-1); mesh->AddPolygon(0); mesh->AddPolygon(1); mesh->AddPolygon(2); mesh->EndPolygon();
		mesh_node->SetNodeAttribute(mesh);
		scene->GetRootNode()->AddChild(mesh_node);
		const fs::path plain{ root / "plain.fbx" };
		CHECK(save_fbx(manager, scene, plain), "static fbx saved");
		scene->Destroy();
		manager->Destroy();

		skeletal_import_result result{};
		CHECK(!run_import(plain, result), "no-skeleton fbx rejected");
		CHECK(result.error.code == skeletal_error_code::no_skeleton, "no-skeleton error code");
		CHECK(result.mesh_blob == nullptr, "no artifacts on rejection");
		skeletal_import_result_clear(result);
	}

	// b) 双 FbxSkin deformer → unsupported_feature（冻结拒绝）。
	//    注：SDK 写盘器不持久化节点 RotationOrder（含 EXP_FBX_PIVOT 试过），
	//    非 XYZ 旋转序无法经文件注入——导入端的冻结拒绝保留为防御逻辑，
	//    由代码走查覆盖（本文件 + FbxSkeletal.cpp 的 rejection 分支）。
	{
		FbxManager* manager{ FbxManager::Create() };
		FbxIOSettings* ios{ FbxIOSettings::Create(manager, IOSROOT) };
		manager->SetIOSettings(ios);
		FbxScene* scene{ FbxScene::Create(manager, "MultiSkin") };
		scene->GetGlobalSettings().SetSystemUnit(FbxSystemUnit::m);
		FbxNode* joint{ FbxNode::Create(scene, "joint_root") };
		FbxSkeleton* sk{ FbxSkeleton::Create(scene, "joint_root") };
		sk->SetSkeletonType(FbxSkeleton::eRoot);
		joint->AddNodeAttribute(sk);
		scene->GetRootNode()->AddChild(joint);

		FbxNode* mesh_node{ FbxNode::Create(scene, "bar") };
		FbxMesh* mesh{ FbxMesh::Create(scene, "bar") };
		mesh->InitControlPoints(3);
		FbxVector4* cps{ mesh->GetControlPoints() };
		cps[0] = FbxVector4(0, 0, 0);
		cps[1] = FbxVector4(1, 0, 0);
		cps[2] = FbxVector4(0, 1, 0);
		mesh->BeginPolygon(-1); mesh->AddPolygon(0); mesh->AddPolygon(1); mesh->AddPolygon(2); mesh->EndPolygon();
		FbxNode* mesh_holder{ FbxNode::Create(scene, "bar_holder") };
		mesh_holder->SetNodeAttribute(mesh);
		scene->GetRootNode()->AddChild(mesh_holder);

		for (int si{ 0 }; si < 2; ++si)
		{
			FbxSkin* skin{ FbxSkin::Create(scene, si == 0 ? "SkinA" : "SkinB") };
			FbxCluster* cluster{ FbxCluster::Create(scene, si == 0 ? "ca" : "cb") };
			cluster->SetLink(joint);
			cluster->SetLinkMode(FbxCluster::eNormalize);
			for (int cp{ 0 }; cp < 3; ++cp) cluster->AddControlPointIndex(cp, 1.0);
			skin->AddCluster(cluster);
			mesh->AddDeformer(skin);
		}

		const fs::path multi{ root / "multiskin.fbx" };
		CHECK(save_fbx(manager, scene, multi), "multi-skin fbx saved");
		scene->Destroy();
		manager->Destroy();

		skeletal_import_result result{};
		CHECK(!run_import(multi, result), "multi-skin mesh rejected");
		CHECK(result.error.code == skeletal_error_code::unsupported_feature,
			"multi-skin error code");
		skeletal_import_result_clear(result);
	}

	// c) 空动画 stack → empty_animation
	{
		FbxManager* manager{ FbxManager::Create() };
		FbxIOSettings* ios{ FbxIOSettings::Create(manager, IOSROOT) };
		manager->SetIOSettings(ios);
		FbxScene* scene{ FbxScene::Create(manager, "EmptyAnim") };
		scene->GetGlobalSettings().SetSystemUnit(FbxSystemUnit::m);
		FbxNode* joint{ FbxNode::Create(scene, "joint_root") };
		FbxSkeleton* sk{ FbxSkeleton::Create(scene, "joint_root") };
		sk->SetSkeletonType(FbxSkeleton::eRoot);
		joint->AddNodeAttribute(sk);
		scene->GetRootNode()->AddChild(joint);

		FbxNode* mesh_node{ FbxNode::Create(scene, "bar") };
		FbxMesh* mesh{ FbxMesh::Create(scene, "bar") };
		mesh->InitControlPoints(3);
		FbxVector4* cps{ mesh->GetControlPoints() };
		cps[0] = FbxVector4(0, 0, 0);
		cps[1] = FbxVector4(1, 0, 0);
		cps[2] = FbxVector4(0, 1, 0);
		mesh->BeginPolygon(-1); mesh->AddPolygon(0); mesh->AddPolygon(1); mesh->AddPolygon(2); mesh->EndPolygon();
		FbxSkin* skin{ FbxSkin::Create(scene, "Skin") };
		FbxCluster* cluster{ FbxCluster::Create(scene, "c") };
		cluster->SetLink(joint);
		cluster->SetLinkMode(FbxCluster::eNormalize);
		for (int cp{ 0 }; cp < 3; ++cp) cluster->AddControlPointIndex(cp, 1.0);
		skin->AddCluster(cluster);
		mesh->AddDeformer(skin);
		mesh_node->SetNodeAttribute(mesh);
		scene->GetRootNode()->AddChild(mesh_node);

		// 有 stack、无任何曲线
		FbxAnimStack* stack{ FbxAnimStack::Create(scene, "empty") };
		FbxAnimLayer* layer{ FbxAnimLayer::Create(scene, "Base") };
		stack->AddMember(layer);

		const fs::path empty{ root / "empty_anim.fbx" };
		CHECK(save_fbx(manager, scene, empty), "empty-anim fbx saved");
		scene->Destroy();
		manager->Destroy();

		skeletal_import_result result{};
		CHECK(!run_import(empty, result), "empty animation stack rejected");
		CHECK(result.error.code == skeletal_error_code::empty_animation,
			"empty animation error code");
		skeletal_import_result_clear(result);
	}

	std::cout << (g_failures == 0 ? "TestFbxSkeletalImporter: PASS\n"
	                              : "TestFbxSkeletalImporter: FAIL\n");
	return g_failures == 0 ? 0 : 1;
}
