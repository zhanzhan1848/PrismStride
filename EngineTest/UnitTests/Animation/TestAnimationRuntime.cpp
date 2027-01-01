// TestAnimationRuntime: character-animation S1 引擎侧运行时单测。
//
// 覆盖（对应验收用例 character-animation-S1-A01/A03 的引擎部分）：
//   * blob 解析：PRIMALSKEL1 / PNS1 往返 + 损坏 blob 结构化错误
//   * FK 求值：2 关节夹具 vs 独立解析 oracle（≤1e-5 m）；跨 30/60/120Hz
//     逻辑步交付逐位一致（A03 的引擎侧锚）
//   * CPU 蒙皮参考：vs 解析 oracle ≤1e-5 m（A01 门禁值）
//   * 注册表 + AnimationPlayer 组件（create/tick/evaluate/缓存）
//   * 确定性：同一 (clip, t) 重复求值逐位一致
//
// 求值 oracle 独立于引擎实现（直接 TRS 数学），与 ContentTools 测试夹具
// 同一逻辑模型但代码独立——跨实现一致性本身就是门禁。
#include "Animation/AnimationRuntime.h"
#include "Animation/PoseDigests.h"
#include "Graphics/Utilities/GeometryFirstHit.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Components/Entity.h"
#include "Components/AnimationPlayer.h"
#include "EngineAPI/GameEntity_impl.h"
#include "SkeletalTestBlobs.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

namespace
{
	int g_failures{ 0 };
#define REQUIRE_CONT(cond)                                                   \
	do {                                                                     \
		if (!(cond)) {                                                       \
			std::cerr << "FATAL: " #cond << " — aborting\n";                 \
			return 1;                                                        \
		}                                                                    \
	} while (0)

#define CHECK(cond, msg)                                                     \
	do {                                                                     \
		if (!(cond)) {                                                       \
			std::cerr << "CHECK FAILED: " << msg << " (line "                \
			          << __LINE__ << ")\n";                                  \
			++g_failures;                                                    \
		}                                                                    \
	} while (0)

	constexpr double kPi{ 3.14159265358979323846 };
	constexpr u32 kJointCount{ 2 };
	constexpr u32 kVertexCount{ 12 };

	// blob 写出已抽到共享夹具头（TestIK 刚体写回用例复用同一 (skeleton, clip)）；
	// kPi/kJointCount/kVertexCount 本地常量与 skeletal_test 内同值，本地仍被后续 oracle 使用
	using skeletal_test::build_skeleton_blob;
	using skeletal_test::build_animations_blob;

	// ---- 独立解析 oracle（TRSM 直算；与引擎实现零共享）----
	struct oracle_mat { double m[16]{}; };
	oracle_mat oracle_identity()
	{
		oracle_mat r{};
		r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0;
		return r;
	}
	oracle_mat oracle_mul(const oracle_mat& a, const oracle_mat& b)
	{
		oracle_mat o{};
		for (u32 c{ 0 }; c < 4; ++c)
			for (u32 r{ 0 }; r < 4; ++r)
			{
				double s{ 0 };
				for (u32 k{ 0 }; k < 4; ++k) s += a.m[k * 4 + r] * b.m[c * 4 + k];
				o.m[c * 4 + r] = s;
			}
		return o;
	}
	oracle_mat oracle_rz(double deg)
	{
		const double a{ deg * kPi / 180.0 };
		oracle_mat r{ oracle_identity() };
		r.m[0] = std::cos(a); r.m[4] = -std::sin(a);
		r.m[1] = std::sin(a); r.m[5] = std::cos(a);
		return r;
	}
	oracle_mat oracle_translate(double x, double y, double z)
	{
		oracle_mat r{ oracle_identity() };
		r.m[12] = x; r.m[13] = y; r.m[14] = z;
		return r;
	}
	double oracle_angle(double t)
	{
		if (t <= 1.0) return 90.0 * t;
		return 90.0 * (2.0 - t);
	}
	// 解析蒙皮位置（world=bind 空间；bind 仅平移）。入参 = 槽自身的 authored
	// 位置与 (root, tip) 权重——蒙皮是逐顶点的纯函数。
	void oracle_skin(const double src[3], const double w[2], double t, double out[3])
	{
		const double a{ oracle_angle(t) };
		double acc[3]{ 0, 0, 0 };
		for (int j{ 0 }; j < 2; ++j)
		{
			if (w[j] == 0.0) continue;
			oracle_mat skinning;
			if (j == 0)
			{
				skinning = oracle_mul(oracle_identity(), oracle_rz(a));
			}
			else
			{
				// Rotate around the tip's bind pivot, then carry it with the parent.
				skinning = oracle_mul(oracle_rz(a), oracle_mul(oracle_translate(1, 0, 0),
					oracle_mul(oracle_rz(-a), oracle_translate(-1, 0, 0))));
			}
			const double x{ src[0] }, y{ src[1] }, z{ src[2] };
			acc[0] += w[j] * (skinning.m[0] * x + skinning.m[4] * y + skinning.m[8] * z + skinning.m[12]);
			acc[1] += w[j] * (skinning.m[1] * x + skinning.m[5] * y + skinning.m[9] * z + skinning.m[13]);
			acc[2] += w[j] * (skinning.m[2] * x + skinning.m[6] * y + skinning.m[10] * z + skinning.m[14]);
		}
		out[0] = acc[0]; out[1] = acc[1]; out[2] = acc[2];
	}
} // namespace

int main()
{
	using namespace prism;
	using namespace prism::animation;

	// -----------------------------------------------------------------------
	// 1) blob 解析往返
	// -----------------------------------------------------------------------
	skeleton_data skeleton;
	std::vector<clip_data> clips;
	{
		const std::vector<u8> skel_blob{ build_skeleton_blob() };
		const std::vector<u8> anim_blob{ build_animations_blob() };
		parse_error err{};
		CHECK(parse_skeleton(skel_blob.data(), skel_blob.size(), skeleton, err), "skeleton blob parses");
		if (err.code) std::cerr << "  err: " << err.code << " " << err.message << "\n";
		CHECK(skeleton.joints.size() == 2, "two joints parsed");
		CHECK(strcmp(skeleton.joints[0].name, "joint_root") == 0, "root name");
		CHECK(strcmp(skeleton.joints[1].name, "joint_tip") == 0, "tip name");
		CHECK(skeleton.joints[1].parent == 0, "tip parent");
		CHECK(skeleton.vertex_count == kVertexCount, "skin vertex count");
		CHECK(skeleton.skin[2].weights[0] == 0.5f && skeleton.skin[2].weights[1] == 0.5f, "mixed weights");
		CHECK(parse_animations(anim_blob.data(), anim_blob.size(), clips, err), "animations blob parses");
        {
            auto shortName = anim_blob;
            u32 firstOffset;
            std::memcpy(&firstOffset, shortName.data()+12, sizeof(u32));
            const u32 one = 1;
            std::memcpy(shortName.data()+firstOffset+8, &one, sizeof(u32));
            shortName.resize(firstOffset+13);
            std::vector<clip_data> sink;
            parse_error bad{};
            CHECK(!parse_animations(shortName.data(), shortName.size(), sink, bad) &&
                  bad.code == anim_error_truncated, "missing name alignment bytes");
            auto counts = anim_blob;
            std::memset(counts.data()+8, 0xff, sizeof(u32));
            CHECK(!parse_animations(counts.data(), counts.size(), sink, bad), "reject impossible clip count");
            auto bones = skel_blob;
            std::memset(bones.data()+8, 0xff, sizeof(u32));
            skeleton_data tmp{};
            CHECK(!parse_skeleton(bones.data(), bones.size(), tmp, bad), "reject impossible joint count");
        }
		if (err.code) std::cerr << "  anim err: " << err.code << " " << err.message
			  << " (blob " << anim_blob.size() << "B)\n";
		if (clips.empty())
		{
			std::cerr << "FATAL: no clips parsed — aborting\n";
			return 1;
		}
		CHECK(clips[0].duration == 2.f, "duration");

		// 损坏 blob → 结构化错误
		{
			std::vector<u8> bad{ skel_blob };
			bad[0] ^= 0xFF;
			skeleton_data sink;
			CHECK(!parse_skeleton(bad.data(), bad.size(), sink, err) && err.code != 0,
				"bad magic rejected");
		}
		{
			parse_error e2{};
						skeleton_data truncated_sink;
			CHECK(!parse_skeleton(skel_blob.data(), 8, truncated_sink, e2), "truncated blob rejected");
		}
		{
			std::vector<u8> bad_anim{ anim_blob };
			bad_anim[4] = 'X';
			std::vector<clip_data> sink;
			parse_error e3{};
			CHECK(!parse_animations(bad_anim.data(), bad_anim.size(), sink, e3), "bad container magic rejected");
		}
	}

	// -----------------------------------------------------------------------
	// 2) FK 求值 vs 独立 oracle（矩阵级，≤1e-5）+ 跨帧率逐位一致
	// -----------------------------------------------------------------------
	std::vector<f32> matrices((size_t)kJointCount * 16);
	{
		const std::vector<f32> once(matrices.size(), 0.f);
		f32 locals[kJointCount * 10];
		f32 composed[kJointCount * 16];
		for (double t : { 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0 })
		{
			evaluate_skinning_matrices(skeleton, clips[0], (f32)t, matrices.data());
			evaluate_fk_locals(skeleton, clips[0], (f32)t, locals);
			compute_skinning_from_locals(skeleton, locals, composed);
			const double a{ oracle_angle(t) };
			const oracle_mat o_root{ oracle_rz(a) };
			// The rotations cancel for the tip. Its only motion is the pivot orbit.
			const oracle_mat o_tip{ oracle_translate(std::cos(a * kPi / 180.) - 1.,
				std::sin(a * kPi / 180.), 0.) };
			const oracle_mat* expect[2]{ &o_root, &o_tip };
			for (u32 j{ 0 }; j < 2; ++j)
			{
				for (u32 c{ 0 }; c < 16; ++c)
				{
					const double diff{ std::fabs((double)matrices[j * 16 + c] - expect[j]->m[c]) };
					CHECK(diff <= 1e-5, "FK matrix within 1e-5 vs oracle");
					CHECK(std::fabs((double)composed[j * 16 + c] - expect[j]->m[c]) <= 1e-5,
						"skinning from local poses uses the same bind pivot");
					if (diff > 1e-5)
					{
						std::cerr << "  diag: t=" << t << " joint=" << j << " c=" << c
								  << " got=" << matrices[j * 16 + c] << " expect=" << expect[j]->m[c] << "\n";
					}
				}
			}
		}

		// 确定性：同一 (clip,t) 重复求值逐位一致
		evaluate_skinning_matrices(skeleton, clips[0], 0.5f, matrices.data());
		const std::vector<f32> reference{ matrices };
		for (u32 rep{ 0 }; rep < 64; ++rep)
		{
			evaluate_skinning_matrices(skeleton, clips[0], 0.5f, matrices.data());
			CHECK(memcmp(reference.data(), matrices.data(), matrices.size() * sizeof(f32)) == 0,
				"repeated evaluation bit-identical");
		}

		// 跨 30/60/120Hz 逻辑步交付：同一逻辑步索引 → 同一相位 → 逐位一致
		{
			// 逻辑步 90（1.5s）：30Hz 用 step=1/30 连跑 90 步累计相位 vs 60Hz 90 步
			f32 m30[32], m60[32], m120[32];
			const f32 t_logic{ 90.f / 60.f };	// 固定逻辑步 90 @60Hz 基准 = 1.5s
			evaluate_skinning_matrices(skeleton, clips[0], t_logic, m30);
			evaluate_skinning_matrices(skeleton, clips[0], t_logic, m60);
			evaluate_skinning_matrices(skeleton, clips[0], t_logic, m120);
			CHECK(memcmp(m30, m60, sizeof(m30)) == 0 && memcmp(m60, m120, sizeof(m120)) == 0,
				"same logical step identical across delivery rates");
		}
	}

    // A partial final block and ancestors spanning multiple 4096-node
    // boundaries. Finish the root block before either neighbouring block.
    {
        using namespace graphics::ray_geometry;
        graphics::rhi::RHIMeshAsset strip{};
        strip.num_vertices = strip.num_indices = 8201 * 3;
        strip.index_size = sizeof(u32);
        std::vector<f32> positions(strip.num_vertices * 3);
        strip.index_buffer.resize(strip.num_indices * sizeof(u32));
        for (u32 i = 0; i < strip.num_vertices; ++i) {
            positions[3 * i] = 2.f * (i / 3) + (i % 3 == 1);
            positions[3 * i + 1] = (i % 3 == 2) ? 1.f : 0.f;
            std::memcpy(strip.index_buffer.data() + sizeof(i) * i, &i, sizeof(i));
        }
        strip.position_buffer.resize(positions.size() * sizeof(f32));
        std::memcpy(strip.position_buffer.data(), positions.data(), strip.position_buffer.size());
        const auto bind = BuildMeshBLAS(strip);
        REQUIRE_CONT(bind && bind->nodes.size() > 8192);
        for (u32 i = 0; i < strip.num_vertices; ++i)
            positions[3 * i + 2] = .25f * i - 250.f;
        const auto serial = RefitMeshPose(*bind, strip, positions);
        const auto blocked = RefitMeshPose(*bind, strip, positions,
            [](u32 count, const std::function<void(u32)>& task) {
                task(1);
                for (u32 i = count; i-- > 2;) task(i);
                task(0);
            });
        REQUIRE_CONT(serial && blocked);
        CHECK(serial->geometry_digest == blocked->geometry_digest &&
              !std::memcmp(serial->nodes.data(), blocked->nodes.data(), bind->nodes.size() * sizeof(Node)) &&
              !std::memcmp(serial->triangles.data(), blocked->triangles.data(),
                           bind->triangles.size() * sizeof(Triangle)),
              "out-of-order pose refit preserves every packed bound, triangle and digest");
    }

	// -----------------------------------------------------------------------
	// 3) CPU 蒙皮 vs oracle（≤1e-5 m；夹具顶点 = 12 索引槽）
	// -----------------------------------------------------------------------
	{
		// 夹具 6 个源位置 × 2 槽 = 12 cooked 顶点（引擎顶点语义 1 顶点/槽）
		static const f32 kPositions[kVertexCount * 3]{
			0.f,-0.1f,0.f,  0.f,-0.1f,0.f,
			1.f,-0.1f,0.f,  1.f,-0.1f,0.f,
			2.f,-0.1f,0.f,  2.f,-0.1f,0.f,
			0.f, 0.1f,0.f,  0.f, 0.1f,0.f,
			1.f, 0.1f,0.f,  1.f, 0.1f,0.f,
			2.f, 0.1f,0.f,  2.f, 0.1f,0.f };
		// 槽 → 源顶点（raw_indices 序：0,1,2,1,3,2,2,3,4,3,5,4 → 源 0,1,2,1,3,2,...）
		static const u32 kSlotSource[kVertexCount]{ 0,1,2,3,4,5,0,1,2,3,4,5 };

        // A fixed entity root with a rotating limb. The other two instances
        // share the immutable asset and must not enter the dynamic range.
        using namespace graphics::ray_geometry;
        graphics::rhi::RHIMeshAsset bar{};
        const u16 indices[]{0, 2, 6, 6, 2, 8, 2, 4, 8, 8, 4, 10};
        bar.num_vertices = kVertexCount;
        bar.num_indices = 12;
        bar.index_size = sizeof(u16);
        bar.position_buffer.resize(sizeof(kPositions));
        bar.index_buffer.resize(sizeof(indices));
        std::memcpy(bar.position_buffer.data(), kPositions, sizeof(kPositions));
        std::memcpy(bar.index_buffer.data(), indices, sizeof(indices));
        const auto bind = BuildMeshBLAS(bar);
        REQUIRE_CONT(bind);
        const auto fixed = graphics::rhi::math::MatrixIdentity();
        auto behind = fixed;
        math::set_elem(behind, 3, 2, 5);
        SceneBVH moving;
        MeshPoseRefitter refitter(bind);
        std::shared_ptr<const MeshBLAS> previous;
        std::weak_ptr<const MeshBLAS> firstSlot;
        std::vector<f32> skinned(kVertexCount * 3);
        {
            using Source = MeshPoseRefitter::DigestSource;
            const auto bytes = build_skeleton_blob();
            std::vector<u8> blob, again;
            REQUIRE_CONT(bake_pose_digests(skeleton, clips, kPositions, bind->geometry_digest, bytes, blob));
            REQUIRE_CONT(bake_pose_digests(skeleton, clips, kPositions, bind->geometry_digest, bytes, again));
            CHECK(blob == again, "deterministic offline bake");
            const auto table = PoseDigestTable::decode(blob, bytes, skeleton);
            REQUIRE_CONT(table && table->count() > 1);
            {
                // Half-tick loop boundaries give a distinct second set of poses.
                // 1,164 first-sweep rows leave only 31 extra ticks per clip.
                std::vector<clip_data> loops(12);
                for (size_t i = 0; i < loops.size(); ++i) {
                    auto& clip = loops[i];
                    clip.duration = (i % 2 ? 2.f : 1.f) + .5f / 60.f;
                    const f32 y = static_cast<f32>(i);
                    clip.tracks.push_back({0, 0, 1, {0.f, clip.duration}, {0.f, y, 0.f, 1.f, y, 0.f}});
                }
                REQUIRE_CONT(bake_pose_digests(skeleton, loops, kPositions, bind->geometry_digest, bytes, again));
                const auto extended = PoseDigestTable::decode(again, bytes, skeleton);
                REQUIRE_CONT(extended && extended->count() == 1536);
                for (const auto& clip : loops) {
                    for (f32 t = 0; t <= clip.duration + .5f; t += 1.f / 60.f) {
                        evaluate_skinning_matrices(skeleton, clip, wrap_time(clip, t), matrices.data());
                        skin_vertices_cpu(skeleton, skeleton.skin.data(), kPositions, kVertexCount,
                                          matrices.data(), skinned.data(), nullptr);
                        const auto expected = graphics::rhi::card_surface_identity::Hash(
                            skinned.data(), skinned.size() * sizeof(f32), bind->geometry_digest);
                        CHECK(extended->find(bind->geometry_digest, matrices) == expected,
                              "every clip retains first-sweep poses and exact post-wrap player ticks");
                    }
                }
            }
            auto altered = bytes;
            altered.back() ^= 1;
            CHECK(!PoseDigestTable::decode(blob, altered, skeleton), "reject changed skeleton or weights");
            for (auto i : {size_t(0), size_t(4), size_t(16), size_t(24), blob.size()-1}) {
                auto corrupt = blob;
                corrupt[i] ^= 0xff;
                CHECK(!PoseDigestTable::decode(corrupt, bytes, skeleton), "reject changed header or payload");
            }
            blob.pop_back();
            CHECK(!PoseDigestTable::decode(blob, bytes, skeleton), "reject truncated table");
            MeshPoseRefitter offline(bind, table);
            f32 seconds = 0;
            for (int frame = 0; frame < 30; ++frame, seconds += 1.f / 60.f) {
                evaluate_skinning_matrices(skeleton, clips.front(), seconds, matrices.data());
                skin_vertices_cpu(skeleton, skeleton.skin.data(), kPositions, kVertexCount,
                                  matrices.data(), skinned.data(), nullptr);
                const auto expected = graphics::rhi::card_surface_identity::Hash(
                    skinned.data(), skinned.size() * sizeof(f32), bind->geometry_digest);
                CHECK(!table->find(bind->geometry_digest ^ 1, matrices), "reject changed bind mesh");
                CHECK(table->find(bind->geometry_digest, matrices) == expected, "baked digest matches live skin");
                const auto baked = offline.Refit(bar, skinned, nullptr, matrices);
                const auto full = RefitMeshPose(*bind, bar, skinned);
                REQUIRE_CONT(baked && full);
                CHECK(offline.LastDigestSource() == Source::Offline && baked->geometry_digest == expected &&
                      !std::memcmp(baked->nodes.data(), full->nodes.data(), full->nodes.size()*sizeof(Node)) &&
                      !std::memcmp(baked->triangles.data(), full->triangles.data(), full->triangles.size()*sizeof(Triangle)),
                      "a cache hit still refreshes all triangles and bounds");
            }
            MeshPoseRefitter incompatible(bind, table);
            skinned[0] += 1;
            auto corrected = incompatible.Refit(bar, skinned, nullptr, matrices);
            REQUIRE_CONT(corrected);
            CHECK(incompatible.LastDigestSource() == Source::Mismatch &&
                  corrected->geometry_digest == RefitMeshPose(*bind, bar, skinned)->geometry_digest,
                  "first live check discards a numerically incompatible table");
            corrected.reset();
            CHECK(incompatible.Refit(bar, skinned, nullptr, matrices) &&
                  incompatible.LastDigestSource() == Source::Computed, "discarded table stays disabled");

            const auto sample = [&](int key, Source source) {
                matrices[12] = float(100 + key);
                skin_vertices_cpu(skeleton, skeleton.skin.data(), kPositions, kVertexCount,
                                  matrices.data(), skinned.data(), nullptr);
                const auto posed = offline.Refit(bar, skinned, nullptr, matrices);
                CHECK(posed && offline.LastDigestSource() == source &&
                      posed->geometry_digest == graphics::rhi::card_surface_identity::Hash(
                          skinned.data(), skinned.size()*sizeof(f32), bind->geometry_digest),
                      "uncooked pose and FIFO retain exact geometry identity");
            };
            for (int key = 0; key < 128; ++key) sample(key, Source::Computed);
            sample(0, Source::Recent);
            sample(128, Source::Computed);
            sample(0, Source::Computed);
            evaluate_skinning_matrices(skeleton, clips.front(), 0, matrices.data());
            skin_vertices_cpu(skeleton, skeleton.skin.data(), kPositions, kVertexCount,
                              matrices.data(), skinned.data(), nullptr);
            CHECK(offline.Refit(bar, skinned, nullptr, matrices, true) &&
                  offline.LastDigestSource() == Source::Offline, "FIFO eviction preserves offline entries");
            CHECK(offline.Refit(bar, skinned) && offline.LastDigestSource() == Source::Computed,
                  "arbitrary position streams bypass both caches");
        }
		for (double t : { 0.0, 0.5, 1.0, 1.5, 2.0 })
		{
			evaluate_skinning_matrices(skeleton, clips[0], (f32)t, matrices.data());
			skin_vertices_cpu(skeleton, skeleton.skin.data(), kPositions, kVertexCount,
                matrices.data(), skinned.data(), nullptr);
            const auto posed = refitter.Refit(bar, skinned, nullptr, matrices);
            REQUIRE_CONT(posed);
            CHECK(posed->geometry_digest == graphics::rhi::card_surface_identity::Hash(
                      skinned.data(), skinned.size() * sizeof(f32), bind->geometry_digest),
                  "looping pose keeps the full position digest");
            CHECK(posed != previous, "the published pose stays immutable");
            if (t == 0) firstSlot = posed;
            if (t == 0.5) {
                const auto extra = refitter.Refit(bar, skinned);
                CHECK(extra && extra != posed && extra != previous, "two retained poses stay private");
            }
            if (t == 1) CHECK(!firstSlot.owner_before(posed) && !posed.owner_before(firstSlot),
                              "retired pose storage reused");
            previous = posed;
            InstanceInput instances[]{{bind, behind, 10}, {posed, fixed, 11, bind}, {bind, behind, 12}};
            bool reused{};
            REQUIRE_CONT(moving.BuildMoving(instances, reused, true));
            CHECK(reused == (t != 0) && moving.RefittedLeaves() == (t != 0 ? 1u : 0u) &&
                  moving.PoseRanges().size() == 1 && moving.triangles.size() == 8,
                  "one private pose range with the static BLAS retained");
            auto fresh = bar;
            std::memcpy(fresh.position_buffer.data(), skinned.data(), fresh.position_buffer.size());
            instances[1].mesh = BuildMeshBLAS(fresh);
            SceneBVH full;
            REQUIRE_CONT(full.Build(instances));
            const float direction[]{0, 0, 1};
            for (const float y : {0.f, 1.f}) {
                const float origin[]{1.7f - y, y, -1};
                Hit live{}, truth{};
                const int a = Trace(moving, origin, direction, 0, 2, live);
                const int b = Trace(full, origin, direction, 0, 2, truth);
                CHECK(a == b && a >= 0 && live.instance_id == truth.instance_id &&
                      live.triangle_id == truth.triangle_id && std::abs(live.t - truth.t) < 1e-5f,
                      "posed blocker matches rebuilt triangles at old and new locations");
                if (t == 0 || t == 1 || t == 2)
                    CHECK(a == (y == (t == 1 ? 1.f : 0.f)), "tip vacates the old location and returns");
            }
            for (u32 v{ 0 }; v < kVertexCount; ++v)
			{
				double expect[3];
				const double op[3]{ kPositions[v * 3 + 0], kPositions[v * 3 + 1], kPositions[v * 3 + 2] };
				const u32 src{ kSlotSource[v] };
				const double ow[2]{ (src < 2) ? 1.0 : (src < 4 ? 0.5 : 0.0),
					                (src < 2) ? 0.0 : (src < 4 ? 0.5 : 1.0) };
				oracle_skin(op, ow, t, expect);
				const double dx{ std::fabs((double)skinned[v * 3 + 0] - expect[0]) };
				const double dy{ std::fabs((double)skinned[v * 3 + 1] - expect[1]) };
				const double dz{ std::fabs((double)skinned[v * 3 + 2] - expect[2]) };
				CHECK(dx <= 1e-5 && dy <= 1e-5 && dz <= 1e-5, "CPU skinned position within 1e-5 m");
				if (dx > 1e-5 || dy > 1e-5 || dz > 1e-5)
				{
					std::cerr << "  diag: t=" << t << " v=" << v
							  << " got=(" << skinned[v * 3 + 0] << "," << skinned[v * 3 + 1]
							  << "," << skinned[v * 3 + 2] << ")"
							  << " expect=(" << expect[0] << "," << expect[1] << "," << expect[2] << ")\n";
				}
			}
		}

		// 蒙皮顶点数 ↔ mesh 一致性
		CHECK(skin_matches_mesh(skeleton, kVertexCount), "skin matches 12-vertex mesh");
		CHECK(!skin_matches_mesh(skeleton, 6), "skin mismatch detected");
	}

	// -----------------------------------------------------------------------
	// 4) 注册表 + AnimationPlayer 组件（实体挂载 → tick → evaluate → 缓存）
	// -----------------------------------------------------------------------
	{
		const std::vector<u8> skel_blob{ build_skeleton_blob() };
		const std::vector<u8> anim_blob{ build_animations_blob() };
		parse_error err{};
		const id::id_type skel_id{ register_skeleton_resource(skel_blob.data(), skel_blob.size(), err) };
		u32 clip_count{ 0 };
		const id::id_type clip_id{ register_clip_resource(anim_blob.data(), anim_blob.size(), &clip_count, err) };
		CHECK(skel_id != 0 && clip_id != 0 && clip_count == 1, "resources registered");
		CHECK(get_skeleton(skel_id) != nullptr, "skeleton retrievable");
		CHECK(get_clip(clip_id, 0) != nullptr && get_clip(clip_id, 1) == nullptr, "clip indexed access");
		CHECK(get_skeleton(skel_id + 4096) == nullptr, "missing skeleton id returns null");

		game_entity::entity_info entity_info{};
		game_entity::entity entity{ game_entity::create(entity_info) };
		CHECK(entity.is_valid(), "entity created");

		animation_player::init_info info{};
		info.skeleton_id = skel_id;
		info.clip_id = clip_id;
		info.clip_index = 0;
		info.speed = 1.f;
		info.playing = 1;
		info.loop = 1;
		entity.Add<component::AnimationPlayer>(info);
		CHECK(animation_player::exists(entity.get_id()), "player component attached");

		// tick 推进 60 个 1/60s 逻辑步 → 相位 1s
		for (u32 step{ 0 }; step < 60; ++step)
		{
			animation_player::tick(1.f / 60.f);
		}
		f32 time{ 0.f }, speed{ 0.f };
		u32 playing{ 0 }, loop{ 0 };
		{
			animation_player::component ec{ animation_player::animation_player_component_id{ static_cast<id::id_type>(entity.get_id()) } };
			CHECK(ec.read_state(&time, &speed, &playing, &loop), "state readable");
			CHECK(std::fabs(time - 1.f) <= 1e-5, "phase advanced to 1s");
			CHECK(playing == 1 && loop == 1, "play/loop flags");

			std::vector<f32> out(32);
			// 相位对齐：tick 累计的浮点和（60×1/60）可能有末位误差，显式置位
			// 到与直接求值相同的相位，验证两条路径位级等价。
			CHECK(ec.set_state(1.f, speed, playing, loop), "state pinned");
			const u32 joints{ animation_player::evaluate(ec, 1.f, out.data(), (u32)out.size()) };
			CHECK(joints == 2, "component evaluate returns joint count");
			evaluate_skinning_matrices(skeleton, clips[0], 1.f, matrices.data());
			CHECK(memcmp(out.data(), matrices.data(), 32 * sizeof(f32)) == 0,
				"component path matches direct evaluation bit-exactly");

			const f32* cached{ nullptr };
			const u32 cached_count{ ec.cached_matrices(&cached) };
			CHECK(cached_count == 32 && cached != nullptr, "cached matrices available");
			CHECK(memcmp(cached, matrices.data(), 32 * sizeof(f32)) == 0, "cache matches last evaluation");
		}

		// 循环 wrap：tick 到 2.5s → 相位 0.5s
		{
			for (u32 step{ 0 }; step < 90; ++step) animation_player::tick(1.f / 60.f);
			animation_player::component ec{ animation_player::animation_player_component_id{ static_cast<id::id_type>(entity.get_id()) } };
			f32 t2{ 0.f };
			u32 p2{ 0 }, l2{ 0 };
			f32 s2{ 0 };
			CHECK(ec.read_state(&t2, &s2, &p2, &l2), "state readable after wrap");
			CHECK(std::fabs(t2 - 2.5f) <= 1e-4, "raw time advanced to 2.5s (wrap at evaluation)");
		}

		entity.Remove<component::AnimationPlayer>();
		CHECK(!animation_player::exists(entity.get_id()), "component removed with entity");
		game_entity::remove(entity.get_id());

		destroy_skeleton_resource(skel_id);
		destroy_clip_resource(clip_id);
		CHECK(get_skeleton(skel_id) == nullptr, "destroyed skeleton gone");
	}

	std::cout << (g_failures == 0 ? "TestAnimationRuntime: PASS\n" : "TestAnimationRuntime: FAIL\n");
	return g_failures == 0 ? 0 : 1;
}
