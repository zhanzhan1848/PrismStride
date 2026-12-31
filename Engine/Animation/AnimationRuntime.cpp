#include "AnimationRuntime.h"
#include "PoseDigests.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace prism::animation
{
	namespace
	{
		// ---- 标量 4x4（列主序；与 GPU/DLL 布局一致）----
		void mat_identity(f32* m)
		{
			memset(m, 0, sizeof(f32) * 16);
			m[0] = m[5] = m[10] = m[15] = 1.f;
		}

		void mat_mul(const f32* a, const f32* b, f32* out)	// out = a * b
		{
			f32 t[16];
			for (u32 col{ 0 }; col < 4; ++col)
			{
				for (u32 row{ 0 }; row < 4; ++row)
				{
					f32 sum{ 0.f };
					for (u32 k{ 0 }; k < 4; ++k)
					{
						sum += a[k * 4 + row] * b[col * 4 + k];
					}
					t[col * 4 + row] = sum;
				}
			}
			memcpy(out, t, sizeof(t));
		}

		void mat_from_trs(const f32 t[3], const f32 q[4], const f32 s[3], f32* m)
		{
			const f32 x{ q[0] }, y{ q[1] }, z{ q[2] }, w{ q[3] };
			memset(m, 0, sizeof(f32) * 16);
			m[0] = (1.f - 2.f * (y * y + z * z)) * s[0];
			m[1] = (2.f * (x * y + w * z)) * s[0];
			m[2] = (2.f * (x * z - w * y)) * s[0];
			m[4] = (2.f * (x * y - w * z)) * s[1];
			m[5] = (1.f - 2.f * (x * x + z * z)) * s[1];
			m[6] = (2.f * (y * z + w * x)) * s[1];
			m[8] = (2.f * (x * z + w * y)) * s[2];
			m[9] = (2.f * (y * z - w * x)) * s[2];
			m[10] = (1.f - 2.f * (x * x + y * y)) * s[2];
			m[12] = t[0];
			m[13] = t[1];
			m[14] = t[2];
			m[15] = 1.f;
		}

		// 最短弧 slerp（dot<0 取反一支；接近平行走 nlerp）——与测试 oracle 独立实现。
		void quat_slerp(const f32 a[4], const f32 b[4], f32 t, f32* out)
		{
			f32 bx{ b[0] }, by{ b[1] }, bz{ b[2] }, bw{ b[3] };
			f32 dot{ a[0] * bx + a[1] * by + a[2] * bz + a[3] * bw };
			if (dot < 0.f)
			{
				bx = -bx; by = -by; bz = -bz; bw = -bw;
				dot = -dot;
			}
			f32 s0, s1;
			if (dot > 0.9995f)
			{
				s0 = 1.f - t;
				s1 = t;
			}
			else
			{
				const f32 theta{ std::acos(std::min(dot, 1.f)) };
				const f32 inv_sin{ 1.f / std::sin(theta) };
				s0 = std::sin((1.f - t) * theta) * inv_sin;
				s1 = std::sin(t * theta) * inv_sin;
			}
			out[0] = a[0] * s0 + bx * s1;
			out[1] = a[1] * s0 + by * s1;
			out[2] = a[2] * s0 + bz * s1;
			out[3] = a[3] * s0 + bw * s1;
		}

		void lerp3(const f32 a[3], const f32 b[3], f32 t, f32* out)
		{
			for (u32 c{ 0 }; c < 3; ++c) out[c] = a[c] + (b[c] - a[c]) * t;
		}

		void slerp4(const f32 a[4], const f32 b[4], f32 t, f32* out)
		{
			quat_slerp(a, b, t, out);
		}

		// 轨道采样（契约语义：夹键 + step/linear）。找不到覆盖该 joint+target 的轨道
		// 时保持 bind 值（调用方先灌 bind）。
		void sample_track(const anim_track& track, f32 time, f32* out /*3 or 4*/)
		{
			const u32 ncomp{ track.target == 1 ? 4u : 3u };
			const u32 key_count{ (u32)track.times.size() };
			if (key_count == 0) return;
			if (time <= track.times.front())
			{
				memcpy(out, &track.values[0], sizeof(f32) * ncomp);
				return;
			}
			if (time >= track.times.back())
			{
				memcpy(out, &track.values[(key_count - 1) * ncomp], sizeof(f32) * ncomp);
				return;
			}
			// 线性扫描定位段（键数小；确定性优先）
			u32 k{ 1 };
			while (k < key_count && track.times[k] < time) ++k;
			const u32 k0{ k - 1 };
			const f32 t0{ track.times[k0] };
			const f32 t1{ track.times[k] };
			if (track.interpolation == 0 || t1 <= t0)	// step 或退化键
			{
				memcpy(out, &track.values[k0 * ncomp], sizeof(f32) * ncomp);
				return;
			}
			const f32 alpha{ (time - t0) / (t1 - t0) };
			if (ncomp == 4)
			{
				slerp4(&track.values[k0 * 4], &track.values[k * 4], alpha, out);
			}
			else
			{
				lerp3(&track.values[k0 * 3], &track.values[k * 3], alpha, out);
			}
		}

		// 拓扑序（父先于子）；环链（depth 超限）不发射，保持 bind。
		std::vector<u32> eval_order_of(const skeleton_data& skeleton)
		{
			const u32 count{ (u32)skeleton.joints.size() };
			std::vector<u32> order;
			order.reserve(count);
			std::vector<bool> emitted(count, false);
			u32 chain[256];
			for (u32 i{ 0 }; i < count; ++i)
			{
				u32 chain_len{ 0 };
				u32 walk{ i };
				while (!emitted[walk] && chain_len < 256)
				{
					chain[chain_len++] = walk;
					if (skeleton.joints[walk].parent == invalid_joint) break;
					const u32 parent{ skeleton.joints[walk].parent };
					if (emitted[parent]) break;
					walk = parent;
				}
				// 从链末端（根方向）往回发射；链满 256 = 环，整链跳过
				if (chain_len < 256)
				{
					for (u32 x{ chain_len }; x-- > 0;)
					{
						if (!emitted[chain[x]])
						{
							emitted[chain[x]] = true;
							order.emplace_back(chain[x]);
						}
					}
				}
			}
			return order;
		}

		// ---- 注册表 ----
		struct skeleton_entry
		{
			std::unique_ptr<skeleton_data> data;
			std::shared_ptr<const PoseDigestTable> digests;
			std::vector<u32> eval_order;
		};
		struct clip_entry
		{
			std::vector<clip_data> clips;
		};

		std::mutex& registry_mutex()
		{
			static std::mutex m;
			return m;
		}

		std::unordered_map<id::id_type, skeleton_entry>& skeletons()
		{
			static std::unordered_map<id::id_type, skeleton_entry> map;
			return map;
		}

		std::unordered_map<id::id_type, clip_entry>& clips()
		{
			static std::unordered_map<id::id_type, clip_entry> map;
			return map;
		}

		id::id_type next_id()
		{
			static id::id_type counter{ 0 };
			return ++counter;
		}
	} // anonymous namespace

	// ---------------------------------------------------------------------------
	// 资源注册表（ContentToEngine asset_type::skeleton / animation 的后端）
	// ---------------------------------------------------------------------------
	id::id_type register_skeleton_resource(const void* data, u64 size, parse_error& error, const char* sourcePath)
	{
		auto entry{ std::make_unique<skeleton_data>() };
		if (!parse_skeleton(data, size, *entry, error))
		{
			return 0;
		}
		skeleton_entry se{};
		if (sourcePath)
			se.digests = PoseDigestTable::load(sourcePath, {static_cast<const u8*>(data), size_t(size)}, *entry);
		se.data = std::move(entry);
		const std::lock_guard lock{ registry_mutex() };
		const id::id_type id{ next_id() };
		skeletons()[id] = std::move(se);
		return id;
	}

	id::id_type register_clip_resource(const void* data, u64 size, u32* out_clip_count, parse_error& error)
	{
		std::vector<clip_data> parsed;
		if (!parse_animations(data, size, parsed, error))
		{
			return 0;
		}
		const std::lock_guard lock{ registry_mutex() };
		const id::id_type id{ next_id() };
		clip_entry ce{};
		ce.clips = std::move(parsed);
		const u32 count{ (u32)ce.clips.size() };
		clips()[id] = std::move(ce);
		if (out_clip_count) *out_clip_count = count;
		return id;
	}

	void destroy_skeleton_resource(id::id_type id)
	{
		const std::lock_guard lock{ registry_mutex() };
		skeletons().erase(id);
	}

	void destroy_clip_resource(id::id_type id)
	{
		const std::lock_guard lock{ registry_mutex() };
		clips().erase(id);
	}

	std::shared_ptr<const PoseDigestTable> get_pose_digests(id::id_type id)
	{
		const std::lock_guard lock{ registry_mutex() };
		const auto it = skeletons().find(id);
		return it != skeletons().end() ? it->second.digests : nullptr;
	}

	const skeleton_data* get_skeleton(id::id_type id)
	{
		const std::lock_guard lock{ registry_mutex() };
		auto it{ skeletons().find(id) };
		return it != skeletons().end() ? it->second.data.get() : nullptr;
	}

	const clip_data* get_clip(id::id_type id, u32 clip_index)
	{
		const std::lock_guard lock{ registry_mutex() };
		auto it{ clips().find(id) };
		if (it == clips().end() || clip_index >= it->second.clips.size()) return nullptr;
		return &it->second.clips[clip_index];
	}

	u32 clip_count(id::id_type id)
	{
		const std::lock_guard lock{ registry_mutex() };
		auto it{ clips().find(id) };
		return it != clips().end() ? (u32)it->second.clips.size() : 0;
	}

	bool skin_matches_mesh(const skeleton_data& skeleton, u32 mesh_vertex_count)
	{
		return skeleton.vertex_count == mesh_vertex_count;
	}

	// 共享内核：FK 采样 → 局部 TRS → 全局（列主序）。globals 允许为 null
	//（只要蒙皮矩阵）；out_globals（关节全局）同样可选。
	void evaluate_pose_internal(const skeleton_data& skeleton, const clip_data& clip,
		f32 time, f32* out_globals, f32* out_skinning)
	{
		const u32 count{ (u32)skeleton.joints.size() };
		if (count == 0) return;

		// 局部 TRS：先灌 bind，再叠加有轨道的通道
		static thread_local std::vector<f32> locals;	// count*10（T3 R4 S3）
		locals.resize((size_t)count * 10);
		for (u32 j{ 0 }; j < count; ++j)
		{
			const skeleton_joint& joint{ skeleton.joints[j] };
			memcpy(&locals[j * 10 + 0], joint.bind_translation, sizeof(f32) * 3);
			memcpy(&locals[j * 10 + 3], joint.bind_rotation, sizeof(f32) * 4);
			memcpy(&locals[j * 10 + 7], joint.bind_scale, sizeof(f32) * 3);
		}
		for (const anim_track& track : clip.tracks)
		{
			if (track.joint >= count) continue;	// 解析端已拒绝越界；防御 S2 之前的旧资产
			f32* dst{ &locals[(size_t)track.joint * 10 + (track.target == 0 ? 0 : track.target == 1 ? 3 : 7)] };
			sample_track(track, time, dst);
		}

		// 全局姿态（列主序）：globals[j] = globals[parent] · local
		static thread_local std::vector<f32> globals;
		globals.resize((size_t)count * 16);
		std::vector<u32> order{ eval_order_of(skeleton) };
		f32 local[16];
		for (u32 j : order)
		{
			const f32* t{ &locals[(size_t)j * 10 + 0] };
			const f32* q{ &locals[(size_t)j * 10 + 3] };
			const f32* s{ &locals[(size_t)j * 10 + 7] };
			mat_from_trs(t, q, s, local);
			const skeleton_joint& joint{ skeleton.joints[j] };
			if (joint.parent != invalid_joint)
			{
				mat_mul(&globals[(size_t)joint.parent * 16], local, &globals[(size_t)j * 16]);
			}
			else
			{
				memcpy(&globals[(size_t)j * 16], local, sizeof(local));
			}
		}

		if (out_globals)
		{
			memcpy(out_globals, globals.data(), sizeof(f32) * (size_t)count * 16);
		}
		if (out_skinning)
		{
			// 先用 inverse bind 进入关节绑定空间，再施加当前全局姿态。
			for (u32 j{ 0 }; j < count; ++j)
			{
				mat_mul(&globals[(size_t)j * 16], skeleton.joints[j].inverse_bind,
					&out_skinning[(size_t)j * 16]);
			}
		}
	}

	void compute_globals_from_locals_impl(const skeleton_data& skeleton,
		const f32* locals, f32* globals)
	{
		const u32 count{ (u32)skeleton.joints.size() };
		for (u32 j{ 0 }; j < count; ++j) globals[j * 16 + 15] = 0.f;
		bool more{ true };
		while (more)
		{
			more = false;
			for (u32 j{ 0 }; j < count; ++j)
			{
				if (globals[j * 16 + 15] != 0.f) continue;
				const skeleton_joint& joint{ skeleton.joints[j] };
				const bool parent_ready{ joint.parent == invalid_joint || globals[joint.parent * 16 + 15] != 0.f };
				if (!parent_ready) { more = true; continue; }
				f32 m[16];
				mat_from_trs(&locals[j * 10], &locals[j * 10 + 3], &locals[j * 10 + 7], m);
				if (joint.parent != invalid_joint)
					mat_mul(&globals[joint.parent * 16], m, &globals[j * 16]);
				else
					memcpy(&globals[j * 16], m, sizeof(m));
				globals[j * 16 + 15] = 1.f;
			}
		}
	}


	void evaluate_skinning_matrices(const skeleton_data& skeleton, const clip_data& clip,
		f32 time, f32* out_matrices)
	{
		if (skeleton.joints.empty()) return;
		evaluate_pose_internal(skeleton, clip, time, nullptr, out_matrices);
	}

	void evaluate_joint_globals(const skeleton_data& skeleton, const clip_data& clip,
		f32 time, f32* out_globals)
	{
		if (skeleton.joints.empty() || !out_globals) return;
		evaluate_pose_internal(skeleton, clip, time, out_globals, nullptr);
	}

	void evaluate_fk_locals(const skeleton_data& skeleton, const clip_data& clip,
		f32 time, f32* out_locals)
	{
		if (skeleton.joints.empty() || !out_locals) return;
		const u32 count{ (u32)skeleton.joints.size() };
		// 局部 TRS：bind 灌底 + 轨道采样（与 evaluate_pose_internal 相同逻辑）
		for (u32 j{ 0 }; j < count; ++j)
		{
			const skeleton_joint& joint{ skeleton.joints[j] };
			memcpy(&out_locals[j * 10 + 0], joint.bind_translation, sizeof(f32) * 3);
			memcpy(&out_locals[j * 10 + 3], joint.bind_rotation, sizeof(f32) * 4);
			memcpy(&out_locals[j * 10 + 7], joint.bind_scale, sizeof(f32) * 3);
		}
		for (const anim_track& track : clip.tracks)
		{
			if (track.joint >= count) continue;
			f32* dst{ &out_locals[(size_t)track.joint * 10 + (track.target == 0 ? 0 : track.target == 1 ? 3 : 7)] };
			sample_track(track, time, dst);
		}
	}

	void compute_skinning_from_locals(const skeleton_data& skeleton,
		const f32* locals, f32* out_skinning)
	{
		const u32 count{ (u32)skeleton.joints.size() };
		if (count == 0 || !out_skinning) return;
		std::vector<f32> globals((size_t)count * 16);
		compute_globals_from_locals_impl(skeleton, locals, globals.data());
		for (u32 j{ 0 }; j < count; ++j)
		{
			mat_mul(&globals[(size_t)j * 16], skeleton.joints[j].inverse_bind,
				&out_skinning[(size_t)j * 16]);
		}
	}

	void compute_globals_from_locals(const skeleton_data& skeleton,
		const f32* locals, f32* out_globals)
	{
		const u32 count{ (u32)skeleton.joints.size() };
		if (count == 0 || !out_globals) return;
		compute_globals_from_locals_impl(skeleton, locals, out_globals);
	}

	void quat_from_euler_deg(const f32 euler_deg[3], f32 out_xyzw[4])
	{
		// 引擎欧拉契约（同 EngineDLL/EntityAPI.cpp euler_to_quat：XM
		// RollPitchYaw / clang 分支 qz⊗qy⊗qx）：q = qz(z) ⊗ qy(y) ⊗ qx(x)，
		// 度→弧度在函数内换算。Sequence FK 轨（编辑器欧拉）与引擎局部四元数
		// 之间的单一转换事实源——新调用方一律走这里，勿再各写一份。
		constexpr f32 kDeg2Rad{ 3.14159265358979323846f / 180.f };
		const f32 ex{ euler_deg[0] * kDeg2Rad * 0.5f };
		const f32 ey{ euler_deg[1] * kDeg2Rad * 0.5f };
		const f32 ez{ euler_deg[2] * kDeg2Rad * 0.5f };
		const f32 cx{ std::cos(ex) }, sx{ std::sin(ex) };
		const f32 cy{ std::cos(ey) }, sy{ std::sin(ey) };
		const f32 cz{ std::cos(ez) }, sz{ std::sin(ez) };
		out_xyzw[0] = cz*cy*sx - sz*sy*cx;
		out_xyzw[1] = cz*sy*cx + sz*cy*sx;
		out_xyzw[2] = sz*cy*cx - cz*sy*sx;
		out_xyzw[3] = cz*cy*cx + sz*sy*sx;
	}

	void quat_to_euler_deg(const f32 xyzw[4], f32 out_euler_deg[3])
	{
		// roll-pitch-yaw 提取（同 EntityAPI quat_to_euler；弧度→度）
		constexpr f32 kRad2Deg{ 180.f / 3.14159265358979323846f };
		const f32 x{ xyzw[0] }, y{ xyzw[1] }, z{ xyzw[2] }, w{ xyzw[3] };
		const f32 sinr_cosp{ 2.f * (w * x + y * z) };
		const f32 cosr_cosp{ 1.f - 2.f * (x * x + y * y) };
		out_euler_deg[0] = std::atan2(sinr_cosp, cosr_cosp) * kRad2Deg;
		f32 sinp{ 2.f * (w * y - z * x) };
		sinp = (std::max)(-1.f, (std::min)(1.f, sinp));
		out_euler_deg[1] = std::asin(sinp) * kRad2Deg;
		const f32 siny_cosp{ 2.f * (w * z + x * y) };
		const f32 cosy_cosp{ 1.f - 2.f * (y * y + z * z) };
		out_euler_deg[2] = std::atan2(siny_cosp, cosy_cosp) * kRad2Deg;
	}

	f32 wrap_time(const clip_data& clip, f32 time)
	{
		if (time < 0.f || clip.duration <= 0.f) return 0.f;
		if (time < clip.duration) return time;
		const f32 wrapped{ std::fmod(time, clip.duration) };
		return wrapped;
	}

	void skin_vertices_cpu(const skeleton_data& skeleton, const skin_vertex* skin,
		const f32* positions, u32 vertex_count, const f32* matrices,
		f32* out_positions, f32* out_normals)
	{
		const u32 joint_count{ (u32)skeleton.joints.size() };
		for (u32 v{ 0 }; v < vertex_count; ++v)
		{
			const skin_vertex& sv{ skin[v] };
			const f32* p{ &positions[(size_t)v * 3] };
			const f32 x{ p[0] }, y{ p[1] }, z{ p[2] };
			f32 acc[3]{ 0.f, 0.f, 0.f };
			for (u32 c{ 0 }; c < 4; ++c)
			{
				const f32 w{ sv.weights[c] };
				if (w <= 0.f) continue;
				const u16 j{ sv.joints[c] };
				if (j >= joint_count) continue;
				const f32* m{ &matrices[(size_t)j * 16] };
				acc[0] += w * (m[0] * x + m[4] * y + m[8] * z + m[12]);
				acc[1] += w * (m[1] * x + m[5] * y + m[9] * z + m[13]);
				acc[2] += w * (m[2] * x + m[6] * y + m[10] * z + m[14]);
			}
			out_positions[(size_t)v * 3 + 0] = acc[0];
			out_positions[(size_t)v * 3 + 1] = acc[1];
			out_positions[(size_t)v * 3 + 2] = acc[2];

			if (out_normals)
			{
				// 法线：逐权重取蒙皮矩阵的 3x3（蒙皮含缩放时按权重混合各关节的
				// 旋转+均匀缩放），混合后归一化——与 GPU 端 Skinning shader 一致。
				f32 acc_n[3]{ 0.f, 0.f, 0.f };
				const f32* n_in{ out_normals };	// 就地变换：out_normals 先当输入
				const f32 nx{ n_in[(size_t)v * 3 + 0] };
				const f32 ny{ n_in[(size_t)v * 3 + 1] };
				const f32 nz{ n_in[(size_t)v * 3 + 2] };
				for (u32 c{ 0 }; c < 4; ++c)
				{
					const f32 w{ sv.weights[c] };
					if (w <= 0.f) continue;
					const u16 j{ sv.joints[c] };
					if (j >= joint_count) continue;
					const f32* m{ &matrices[(size_t)j * 16] };
					acc_n[0] += w * (m[0] * nx + m[4] * ny + m[8] * nz);
					acc_n[1] += w * (m[1] * nx + m[5] * ny + m[9] * nz);
					acc_n[2] += w * (m[2] * nx + m[6] * ny + m[10] * nz);
				}
				const f32 len{ std::sqrt(acc_n[0] * acc_n[0] + acc_n[1] * acc_n[1] + acc_n[2] * acc_n[2]) };
				if (len > 1e-12f)
				{
					const f32 inv{ 1.f / len };
					acc_n[0] *= inv;
					acc_n[1] *= inv;
					acc_n[2] *= inv;
				}
				out_normals[(size_t)v * 3 + 0] = acc_n[0];
				out_normals[(size_t)v * 3 + 1] = acc_n[1];
				out_normals[(size_t)v * 3 + 2] = acc_n[2];
			}
		}
	}
} // namespace prism::animation
