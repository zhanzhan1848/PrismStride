#include "AnimGltf.h"
#include "AnimationRuntime.h"

#ifndef DISABLE_PARTICLE_FX
#include "../ParticleFX/core/PfxJson.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace prism::animation
{
	namespace
	{
		constexpr u32 kStride{ 10 };				// T3 R4 S3
		constexpr size_t kMaxFrames{ size_t{ 1 } << 20 };
		constexpr char kB64Alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

		// ---- 错误与格式化 ----
		bool fail(gltf_error& e, u32 code, const char* msg)
		{
			e.code = code;
			std::strncpy(e.message, msg ? msg : "", sizeof(e.message) - 1);
			e.message[sizeof(e.message) - 1] = '\0';
			return false;
		}

		std::string fmt_num(double v)
		{
			char buf[40];
			std::snprintf(buf, sizeof(buf), "%.9g", v);
			return buf;
		}

		std::string fmt_uint(u64 v)
		{
			char buf[24];
			std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
			return buf;
		}

		std::string json_escape(const std::string& s)
		{
			std::string out;
			out.reserve(s.size() + 2);
			for (const char c : s)
			{
				switch (c)
				{
				case '"':  out += "\\\""; break;
				case '\\': out += "\\\\"; break;
				case '\n': out += "\\n"; break;
				case '\r': out += "\\r"; break;
				case '\t': out += "\\t"; break;
				default:
					if (static_cast<unsigned char>(c) < 0x20)
					{
						char buf[8];
						std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
						out += buf;
					}
					else
					{
						out += c;
					}
				}
			}
			return out;
		}

		std::string join(const std::vector<std::string>& items)
		{
			std::string out;
			for (size_t i = 0; i < items.size(); ++i)
			{
				if (i) out += ",";
				out += items[i];
			}
			return out;
		}

		std::string fixed_str(const char* s, size_t cap)
		{
			size_t n{ 0 };
			while (n < cap && s[n] != '\0') ++n;
			return std::string(s, n);
		}

		u32 find_joint(const skeleton_data& sk, const std::string& name)
		{
			for (u32 j = 0; j < static_cast<u32>(sk.joints.size()); ++j)
			{
				if (fixed_str(sk.joints[j].name, sizeof(sk.joints[j].name)) == name) return j;
			}
			return invalid_joint;
		}

		using joint_renames_t = std::vector<std::pair<std::string, std::string>>;

		bool has_node(const std::vector<std::string>& node_names, const std::string& name)
		{
			return std::find(node_names.begin(), node_names.end(), name) != node_names.end();
		}

		// 节点名 → 关节序：同名优先；否则经改名映射反查。骨骼自身已有同名节点时映射不生效（节点视为多余）。
		u32 resolve_node_joint(const skeleton_data& sk, const std::string& node,
			const std::vector<std::string>& node_names, const joint_renames_t* renames)
		{
			const u32 direct{ find_joint(sk, node) };
			if (direct != invalid_joint || !renames) return direct;
			for (const auto& [joint_name, node_name] : *renames)
			{
				if (node_name != node) continue;
				if (has_node(node_names, joint_name)) return invalid_joint;
				return find_joint(sk, joint_name);
			}
			return invalid_joint;
		}

		// 骨骼是否在重导入节点中出现：同名，或映射节点存在。
		bool joint_has_node(const std::string& joint_name, const std::vector<std::string>& node_names,
			const joint_renames_t* renames)
		{
			if (has_node(node_names, joint_name)) return true;
			if (!renames) return false;
			for (const auto& [jn, nn] : *renames)
			{
				if (jn == joint_name && has_node(node_names, nn)) return true;
			}
			return false;
		}

		// ---- 小端 f32 与 base64（不依赖主机字节序）----
		void append_f32_le(std::vector<u8>& out, f32 v)
		{
			u32 bits{ 0 };
			std::memcpy(&bits, &v, sizeof(bits));
			out.push_back(static_cast<u8>(bits & 0xFF));
			out.push_back(static_cast<u8>((bits >> 8) & 0xFF));
			out.push_back(static_cast<u8>((bits >> 16) & 0xFF));
			out.push_back(static_cast<u8>((bits >> 24) & 0xFF));
		}

		f32 read_f32_le(const u8* p)
		{
			const u32 bits{ static_cast<u32>(p[0]) | (static_cast<u32>(p[1]) << 8) |
				(static_cast<u32>(p[2]) << 16) | (static_cast<u32>(p[3]) << 24) };
			f32 v{ 0.f };
			std::memcpy(&v, &bits, sizeof(v));
			return v;
		}

		std::vector<u8> pack_f32(const f32* p, size_t n)
		{
			std::vector<u8> out;
			out.reserve(n * 4);
			for (size_t i = 0; i < n; ++i) append_f32_le(out, p[i]);
			return out;
		}

		std::string base64_encode(const std::vector<u8>& in)
		{
			std::string out;
			out.reserve(((in.size() + 2) / 3) * 4);
			size_t i{ 0 };
			for (; i + 3 <= in.size(); i += 3)
			{
				const u32 v{ (static_cast<u32>(in[i]) << 16) | (static_cast<u32>(in[i + 1]) << 8) | in[i + 2] };
				out += kB64Alphabet[(v >> 18) & 63];
				out += kB64Alphabet[(v >> 12) & 63];
				out += kB64Alphabet[(v >> 6) & 63];
				out += kB64Alphabet[v & 63];
			}
			const size_t rem{ in.size() - i };
			if (rem == 1)
			{
				const u32 v{ static_cast<u32>(in[i]) << 16 };
				out += kB64Alphabet[(v >> 18) & 63];
				out += kB64Alphabet[(v >> 12) & 63];
				out += "==";
			}
			else if (rem == 2)
			{
				const u32 v{ (static_cast<u32>(in[i]) << 16) | (static_cast<u32>(in[i + 1]) << 8) };
				out += kB64Alphabet[(v >> 18) & 63];
				out += kB64Alphabet[(v >> 12) & 63];
				out += kB64Alphabet[(v >> 6) & 63];
				out += '=';
			}
			return out;
		}

		int b64_value(char c)
		{
			if (c >= 'A' && c <= 'Z') return c - 'A';
			if (c >= 'a' && c <= 'z') return c - 'a' + 26;
			if (c >= '0' && c <= '9') return c - '0' + 52;
			if (c == '+') return 62;
			if (c == '/') return 63;
			return -1;
		}

		bool base64_decode(const char* s, size_t n, std::vector<u8>& out)
		{
			if (n % 4 != 0) return false;
			out.clear();
			out.reserve((n / 4) * 3);
			for (size_t i = 0; i < n; i += 4)
			{
				const bool last{ i + 4 == n };
				int v[4]{};
				int pad{ 0 };
				for (int k = 0; k < 4; ++k)
				{
					const char c{ s[i + k] };
					if (c == '=')
					{
						if (!last || k < 2) return false;
						v[k] = 0;
						++pad;
					}
					else
					{
						v[k] = b64_value(c);
						if (v[k] < 0) return false;
					}
				}
				if (pad == 1 && s[i + 3] != '=') return false;
				if (pad == 2 && (s[i + 2] != '=' || s[i + 3] != '=')) return false;
				const u32 w{ (static_cast<u32>(v[0]) << 18) | (static_cast<u32>(v[1]) << 12) |
					(static_cast<u32>(v[2]) << 6) | static_cast<u32>(v[3]) };
				out.push_back(static_cast<u8>((w >> 16) & 0xFF));
				if (pad < 2) out.push_back(static_cast<u8>((w >> 8) & 0xFF));
				if (pad < 1) out.push_back(static_cast<u8>(w & 0xFF));
			}
			return true;
		}

		// 仅接受 "data:...;base64,<payload>"（外部 .bin 不在本契约内）。
		bool decode_data_uri(const std::string& uri, std::vector<u8>& out)
		{
			if (uri.rfind("data:", 0) != 0) return false;
			const size_t marker{ uri.find(";base64,") };
			if (marker == std::string::npos) return false;
			const size_t payload{ marker + 8 };
			return base64_decode(uri.data() + payload, uri.size() - payload, out);
		}

		// 四元数姿态误差：按点积符号对齐（q 与 -q 同一旋转）。
		f32 quat_error(const f32* a, const f32* b)
		{
			f32 dot{ 0.f };
			for (u32 c = 0; c < 4; ++c) dot += a[c] * b[c];
			const f32 s{ dot < 0.f ? -1.f : 1.f };
			f32 err{ 0.f };
			for (u32 c = 0; c < 4; ++c) err = std::max(err, std::fabs(a[c] - s * b[c]));
			return err;
		}

		// 单关节 locals（T3 R4 S3）误差。
		f32 joint_pose_error(const f32* a, const f32* b)
		{
			f32 err{ 0.f };
			for (u32 c = 0; c < 3; ++c) err = std::max(err, std::fabs(a[c] - b[c]));
			err = std::max(err, quat_error(a + 3, b + 3));
			for (u32 c = 0; c < 3; ++c) err = std::max(err, std::fabs(a[7 + c] - b[7 + c]));
			return err;
		}
	} // namespace

	namespace
	{
		f32 clamp01(f32 v)
		{
			return v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
		}

		// IK 目标关键帧采样（线性插值，首末帧钳制；关键帧时间严格递增由解析保证）。
		void sample_ik_target(const anim_layer_entry& layer, f32 t, f32 out_target[3], f32& out_weight)
		{
			const std::vector<anim_ik_key>& keys{ layer.ik_keys };
			if (t <= keys.front().time)
			{
				std::memcpy(out_target, keys.front().target, 3u * sizeof(f32));
				out_weight = keys.front().weight;
				return;
			}
			if (t >= keys.back().time)
			{
				std::memcpy(out_target, keys.back().target, 3u * sizeof(f32));
				out_weight = keys.back().weight;
				return;
			}
			const auto hi{ std::upper_bound(keys.begin(), keys.end(), t,
				[](f32 v, const anim_ik_key& k) { return v < k.time; }) };
			const anim_ik_key& b{ *hi };
			const anim_ik_key& a{ *(hi - 1) };
			const f32 s{ (t - a.time) / (b.time - a.time) };
			for (u32 c = 0; c < 3; ++c) out_target[c] = a.target[c] + (b.target[c] - a.target[c]) * s;
			out_weight = a.weight + (b.weight - a.weight) * s;
		}

		ik_state run_ik_solver(const ik_solve_input& in, u32 solver)
		{
			switch (solver)
			{
			case 1:  return solve_fabrik_ik(in);
			case 2:  return solve_ccd_ik(in);
			default: return solve_two_bone_ik(in);
			}
		}

		enum class ik_pose_check : u32 { in_reach_solved = 0, beyond_reach = 1, in_reach_unsolved = 2 };

		// IK 位姿自检（仅全权重调用）：目标超出链臂长 → 伸直到极限（合法，计数）；
		// 目标在臂长内 → 末端必须到达（容差 = 10 × ik_position_tolerance），否则为未收敛，拒绝静默烘焙。
		ik_pose_check check_ik_pose(const skeleton_data& sk, const ik_chain& chain, const f32* locals,
			const f32* target, std::vector<f32>& globals)
		{
			compute_globals_from_locals(sk, locals, globals.data());
			auto joint_pos = [&globals](u32 j, f32* p) {
				p[0] = globals[j * 16 + 12]; p[1] = globals[j * 16 + 13]; p[2] = globals[j * 16 + 14];
			};
			f32 reach{ 0.f };
			for (size_t k = 0; k + 1 < chain.joints.size(); ++k)
			{
				f32 a[3], b[3], d[3];
				joint_pos(chain.joints[k], a);
				joint_pos(chain.joints[k + 1], b);
				for (u32 c = 0; c < 3; ++c) d[c] = b[c] - a[c];
				reach += std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
			}
			f32 root[3], tip[3];
			joint_pos(chain.joints.front(), root);
			joint_pos(chain.joints.back(), tip);
			f32 rt[3], et[3];
			for (u32 c = 0; c < 3; ++c)
			{
				rt[c] = target[c] - root[c];
				et[c] = target[c] - tip[c];
			}
			const f32 root_to_target{ std::sqrt(rt[0] * rt[0] + rt[1] * rt[1] + rt[2] * rt[2]) };
			if (root_to_target > reach) return ik_pose_check::beyond_reach;
			const f32 tip_err{ std::sqrt(et[0] * et[0] + et[1] * et[1] + et[2] * et[2]) };
			return tip_err <= ik_position_tolerance * 10.f ? ik_pose_check::in_reach_solved : ik_pose_check::in_reach_unsolved;
		}

		// 按 layer.chain 名在 rig 中查找 ikChains 序号；未命中返回 invalid_joint（复用“无效索引”语义）。
		u32 find_rig_chain(const rig_profile& rig, const char* name)
		{
			for (u32 i = 0; i < static_cast<u32>(rig.ik_chains.size()); ++i)
			{
				if (std::strncmp(rig.ik_chains[i].name, name, sizeof(rig.ik_chains[i].name)) == 0) return i;
			}
			return invalid_joint;
		}
	} // namespace

	// ---------------------------------------------------------------------
	// 烘焙
	// ---------------------------------------------------------------------
	bool bake_layered_clip(const skeleton_data& skeleton, const std::vector<clip_data>& clips,
		u32 base_clip_index, const anim_layer_doc* layers, const rig_profile* rig, f32 fps,
		baked_clip& out, gltf_error& error)
	{
		out = baked_clip{};
		if (skeleton.joints.empty()) return fail(error, gltf_err_input, "skeleton has no joints");
		if (!std::isfinite(fps) || !(fps > 0.f) || fps > 240.f) return fail(error, gltf_err_input, "fps must be in (0, 240]");
		if (base_clip_index >= clips.size()) return fail(error, gltf_err_input, "base clip index out of range");

		const size_t J{ skeleton.joints.size() };
		std::vector<ik_chain> ik_chains;	// 与 layers->layers 同序；仅 kind=ik 有效
		if (layers)
		{
			if (layers->crossfade.enabled && layers->crossfade.to_clip_index >= clips.size())
			{
				return fail(error, gltf_err_input, "crossfade target clip index out of range");
			}
			ik_chains.resize(layers->layers.size());
			for (size_t li = 0; li < layers->layers.size(); ++li)
			{
				const anim_layer_entry& layer{ layers->layers[li] };
				if (layer.kind == anim_layer_kind::ik)
				{
					if (!rig) return fail(error, gltf_err_input, "ik layer requires a RigProfile");
					if (layer.ik_keys.empty()) return fail(error, gltf_err_input, "ik layer has no target keys");
					const u32 ci{ find_rig_chain(*rig, layer.chain) };
					if (ci == invalid_joint) return fail(error, gltf_err_input, "ik chain not found in RigProfile");
					if (!build_chain(*rig, ci, ik_chains[li]) || !validate_chain(skeleton, ik_chains[li]))
					{
						return fail(error, gltf_err_input, "ik chain invalid for skeleton");
					}
					continue;
				}
				if (layer.clip_index >= clips.size()) return fail(error, gltf_err_input, "layer clip index out of range");
				if (!layer.joint_mask.empty() && layer.joint_mask.size() != J) return fail(error, gltf_err_input, "layer joint mask size does not match skeleton");
			}
		}

		const clip_data& base{ clips[base_clip_index] };
		const f32 duration{ std::isfinite(base.duration) && base.duration > 0.f ? base.duration : 0.f };

		// 帧时间：i/fps 逐帧；末帧钉在 duration（非整数倍时补一帧，保证键严格递增）。
		const double whole_d{ std::floor(static_cast<double>(duration) * fps + 1e-4) };
		if (whole_d + 2.0 > static_cast<double>(kMaxFrames)) return fail(error, gltf_err_input, "too many frames (duration * fps exceeds limit)");
		const size_t whole{ static_cast<size_t>(whole_d) };
		std::vector<f32> times;
		times.reserve(whole + 2);
		for (size_t i = 0; i <= whole; ++i)
		{
			times.push_back(std::min(duration, static_cast<f32>(static_cast<double>(i) / fps)));
		}
		if (duration - times.back() > 1e-5f) times.push_back(duration);

		const size_t stride{ J * kStride };
		std::vector<f32> locals(times.size() * stride, 0.f);
		std::vector<f32> layer_buf(stride, 0.f);
		std::vector<f32> ik_globals(J * 16, 0.f);
		const anim_crossfade* xf{ (layers && layers->crossfade.enabled) ? &layers->crossfade : nullptr };
		for (size_t f = 0; f < times.size(); ++f)
		{
			f32* cur{ &locals[f * stride] };
			// 基底：crossfade 启用时为 base@t 与 to@(to_time+t) 的常量 alpha 混合，否则为 base FK。
			if (xf)
			{
				evaluate_crossfade_locals(skeleton, base, times[f], clips[xf->to_clip_index], xf->to_time + times[f], xf->alpha, cur);
			}
			else
			{
				evaluate_fk_locals(skeleton, base, times[f], cur);
			}
			if (!layers) continue;
			for (size_t li = 0; li < layers->layers.size(); ++li)
			{
				const anim_layer_entry& layer{ layers->layers[li] };
				if (layer.kind == anim_layer_kind::ik)
				{
					// IK 层：目标按时间采样，权重 = 层权重 × 关键帧权重；求解器内部按 weight 与当前姿态混合。
					f32 target[3]{};
					f32 key_weight{ 1.f };
					sample_ik_target(layer, times[f], target, key_weight);
					const f32 w{ clamp01(layer.weight * clamp01(key_weight)) };
					if (w <= 0.f) continue;
					ik_solve_input in{};
					in.skeleton = &skeleton;
					in.locals = cur;
					in.chain = &ik_chains[li];
					std::memcpy(in.target, target, 3u * sizeof(f32));
					std::memcpy(in.pole, layer.pole, 3u * sizeof(f32));
					in.weight = w;
					const ik_state st{ run_ik_solver(in, ik_chains[li].solver) };
					if (st == ik_state::invalid) return fail(error, gltf_err_input, "ik solve invalid (degenerate chain or target)");
					// 自检仅在全权重下有意义：部分权重按设计与 FK 混合，末端不必到达目标。
					if (w >= 1.f)
					{
						switch (check_ik_pose(skeleton, ik_chains[li], cur, target, ik_globals))
						{
						case ik_pose_check::beyond_reach:
							++out.ik_clamped_frames;
							break;
						case ik_pose_check::in_reach_unsolved:
							return fail(error, gltf_err_ik_unsolved, "ik target within reach but not reached (solver did not converge)");
						default:
							break;
						}
					}
					continue;
				}
				evaluate_fk_locals(skeleton, clips[layer.clip_index], times[f], layer_buf.data());
				const f32* mask{ layer.joint_mask.empty() ? nullptr : layer.joint_mask.data() };
				if (layer.mode == anim_layer_mode::additive_mode)
				{
					blend_locals_additive(skeleton, cur, nullptr, layer_buf.data(), layer.weight, mask, cur);
				}
				else
				{
					blend_locals_override(skeleton, cur, layer_buf.data(), layer.weight, mask, cur);
				}
			}
		}
		for (const f32 v : locals)
		{
			if (!std::isfinite(v)) return fail(error, gltf_err_input, "non-finite pose sample during bake");
		}

		out.name = fixed_str(base.name, sizeof(base.name));
		out.fps = fps;
		out.duration = duration;
		out.joint_count = static_cast<u32>(J);
		out.times = std::move(times);
		out.locals = std::move(locals);
		if (layers) out.events = layers->events;
		return true;
	}

	// ---------------------------------------------------------------------
	// glTF 写出
	// ---------------------------------------------------------------------
	bool write_baked_gltf(const skeleton_data& sk, const baked_clip& baked, std::string& out_json, gltf_error& error)
	{
		out_json.clear();
		const size_t J{ sk.joints.size() };
		const size_t F{ baked.times.size() };
		if (J == 0 || F == 0) return fail(error, gltf_err_input, "empty skeleton or baked clip");
		if (baked.joint_count != J || baked.locals.size() != F * J * kStride)
		{
			return fail(error, gltf_err_input, "baked clip does not match skeleton");
		}

		std::vector<u8> buf;
		std::vector<std::string> views;
		std::vector<std::string> accessors;

		auto add_view = [&buf, &views](const std::vector<u8>& bytes) -> size_t {
			while (buf.size() % 4 != 0) buf.push_back(0);
			const size_t off{ buf.size() };
			buf.insert(buf.end(), bytes.begin(), bytes.end());
			views.push_back("{\"buffer\":0,\"byteOffset\":" + fmt_uint(off) + ",\"byteLength\":" + fmt_uint(bytes.size()) + "}");
			return views.size() - 1;
		};
		auto add_accessor = [&accessors](size_t view, size_t count, const char* type, const std::string& extra) -> size_t {
			accessors.push_back("{\"bufferView\":" + fmt_uint(view) + ",\"componentType\":5126,\"count\":" + fmt_uint(count) +
				",\"type\":\"" + type + "\"" + extra + "}");
			return accessors.size() - 1;
		};

		// 共享时间轴（输入 accessor，必须带 min/max）
		const size_t time_acc{ add_accessor(add_view(pack_f32(baked.times.data(), F)), F, "SCALAR",
			",\"min\":[" + fmt_num(baked.times.front()) + "],\"max\":[" + fmt_num(baked.times.back()) + "]") };

		// 逆绑定矩阵（列主序，与引擎 inverse_bind 同布局）
		std::vector<f32> ibm(J * 16, 0.f);
		for (size_t j = 0; j < J; ++j) std::memcpy(&ibm[j * 16], sk.joints[j].inverse_bind, sizeof(f32) * 16);
		const size_t ibm_acc{ add_accessor(add_view(pack_f32(ibm.data(), ibm.size())), J, "MAT4", "") };

		// 逐关节逐帧 TRS 输出 accessor
		struct channel_ref { size_t node; const char* path; size_t out_acc; };
		std::vector<channel_ref> channels;
		channels.reserve(J * 3);
		for (size_t j = 0; j < J; ++j)
		{
			std::vector<f32> t(F * 3), r(F * 4), s(F * 3);
			for (size_t f = 0; f < F; ++f)
			{
				const f32* src{ &baked.locals[(f * J + j) * kStride] };
				std::memcpy(&t[f * 3], src + 0, sizeof(f32) * 3);
				std::memcpy(&r[f * 4], src + 3, sizeof(f32) * 4);
				std::memcpy(&s[f * 3], src + 7, sizeof(f32) * 3);
			}
			channels.push_back({ j, "translation", add_accessor(add_view(pack_f32(t.data(), t.size())), F, "VEC3", "") });
			channels.push_back({ j, "rotation", add_accessor(add_view(pack_f32(r.data(), r.size())), F, "VEC4", "") });
			channels.push_back({ j, "scale", add_accessor(add_view(pack_f32(s.data(), s.size())), F, "VEC3", "") });
		}

		// 节点：骨架关节（bind pose 为静止姿态）
		std::vector<std::vector<size_t>> children(J);
		std::vector<size_t> roots;
		for (size_t j = 0; j < J; ++j)
		{
			const u32 p{ sk.joints[j].parent };
			if (p < J) children[p].push_back(j);
			else roots.push_back(j);
		}
		std::vector<std::string> nodes;
		nodes.reserve(J);
		for (size_t j = 0; j < J; ++j)
		{
			const skeleton_joint& sj{ sk.joints[j] };
			std::string node{ "{\"name\":\"" + json_escape(fixed_str(sj.name, sizeof(sj.name))) + "\"" };
			node += ",\"translation\":[" + fmt_num(sj.bind_translation[0]) + "," + fmt_num(sj.bind_translation[1]) + "," + fmt_num(sj.bind_translation[2]) + "]";
			node += ",\"rotation\":[" + fmt_num(sj.bind_rotation[0]) + "," + fmt_num(sj.bind_rotation[1]) + "," + fmt_num(sj.bind_rotation[2]) + "," + fmt_num(sj.bind_rotation[3]) + "]";
			node += ",\"scale\":[" + fmt_num(sj.bind_scale[0]) + "," + fmt_num(sj.bind_scale[1]) + "," + fmt_num(sj.bind_scale[2]) + "]";
			if (!children[j].empty())
			{
				std::vector<std::string> ch;
				for (const size_t c : children[j]) ch.push_back(fmt_uint(c));
				node += ",\"children\":[" + join(ch) + "]";
			}
			node += "}";
			nodes.push_back(std::move(node));
		}

		std::vector<std::string> joint_indices;
		joint_indices.reserve(J);
		for (size_t j = 0; j < J; ++j) joint_indices.push_back(fmt_uint(j));
		std::vector<std::string> root_indices;
		for (const size_t r : roots) root_indices.push_back(fmt_uint(r));
		const std::string skin{ "{\"name\":\"primal_skeleton\",\"joints\":[" + join(joint_indices) +
			"],\"inverseBindMatrices\":" + fmt_uint(ibm_acc) + "}" };

		// 动画：逐通道 LINEAR（已逐帧烘焙，线性插值即精确还原）
		std::vector<std::string> samplers;
		std::vector<std::string> channel_json;
		samplers.reserve(channels.size());
		channel_json.reserve(channels.size());
		for (size_t c = 0; c < channels.size(); ++c)
		{
			samplers.push_back("{\"input\":" + fmt_uint(time_acc) + ",\"output\":" + fmt_uint(channels[c].out_acc) + ",\"interpolation\":\"LINEAR\"}");
			channel_json.push_back("{\"sampler\":" + fmt_uint(c) + ",\"target\":{\"node\":" + fmt_uint(channels[c].node) +
				",\"path\":\"" + channels[c].path + "\"}}");
		}
		std::vector<std::string> event_json;
		event_json.reserve(baked.events.size());
		for (const anim_event& ev : baked.events)
		{
			event_json.push_back("{\"time\":" + fmt_num(ev.time) + ",\"name\":\"" + json_escape(fixed_str(ev.name, sizeof(ev.name))) + "\"}");
		}
		const std::string clip_name{ baked.name.empty() ? std::string("clip") : baked.name };
		const std::string animation{ "{\"name\":\"" + json_escape(clip_name) + "\",\"samplers\":[" + join(samplers) +
			"],\"channels\":[" + join(channel_json) + "],\"extras\":{\"primalFps\":" + fmt_num(baked.fps) +
			",\"primalDuration\":" + fmt_num(baked.duration) + ",\"primalEvents\":[" + join(event_json) + "]}}" };

		std::vector<std::string> view_json{ views };
		std::vector<std::string> accessor_json{ accessors };

		out_json = "{\"asset\":{\"version\":\"2.0\",\"generator\":\"PrismStride character-animation S3-T3.3\"}";
		out_json += ",\"scene\":0,\"scenes\":[{\"nodes\":[" + join(root_indices) + "]}]";
		out_json += ",\"nodes\":[" + join(nodes) + "]";
		out_json += ",\"skins\":[" + skin + "]";
		out_json += ",\"animations\":[" + animation + "]";
		out_json += ",\"accessors\":[" + join(accessor_json) + "]";
		out_json += ",\"bufferViews\":[" + join(view_json) + "]";
		out_json += ",\"buffers\":[{\"byteLength\":" + fmt_uint(buf.size()) + ",\"uri\":\"data:application/octet-stream;base64," +
			base64_encode(buf) + "\"}]}";
		return true;
	}

	// ---------------------------------------------------------------------
	// glTF 解析（重导入）
	// ---------------------------------------------------------------------
	bool import_baked_gltf(const char* json_text, u64 size, const skeleton_data& sk, gltf_import& out, gltf_error& error,
		const std::vector<std::pair<std::string, std::string>>* joint_renames)
	{
		out = gltf_import{};
#ifdef DISABLE_PARTICLE_FX
		(void)json_text;
		(void)size;
		(void)sk;
		return fail(error, gltf_err_unsupported, "json parser unavailable (DISABLE_PARTICLE_FX)");
#else
		if (!json_text || size == 0) return fail(error, gltf_err_parse, "empty glTF");
		const auto parsed = pfx::json::parse(json_text, static_cast<size_t>(size));
		if (!parsed.ok || !parsed.root || !parsed.root->is_object()) return fail(error, gltf_err_parse, "glTF is not a valid JSON object");
		const pfx::json::value& root{ *parsed.root };

		const auto* asset{ root.find("asset") };
		if (!asset || !asset->is_object()) return fail(error, gltf_err_parse, "glTF asset block missing");
		if (const auto* ver = asset->find("version"); ver && ver->is_string() && ver->as_string() != "2.0")
		{
			return fail(error, gltf_err_unsupported, "glTF version must be 2.0");
		}

		// 索引读取（缺省返回 false；负数/小数视为非法）。
		auto read_index = [](const pfx::json::value* v, size_t& out_idx) -> bool {
			if (!v || !v->is_number()) return false;
			const double d{ v->as_number() };
			if (!(d >= 0.0) || d != std::floor(d) || d > 4294967295.0) return false;
			out_idx = static_cast<size_t>(d);
			return true;
		};

		// 1. buffers（仅 data URI）
		std::vector<std::vector<u8>> buffers;
		if (const auto* bufs = root.find("buffers"); bufs)
		{
			if (!bufs->is_array()) return fail(error, gltf_err_parse, "buffers must be an array");
			for (size_t i = 0; i < bufs->array_size(); ++i)
			{
				const auto* b{ bufs->array_at(i) };
				if (!b || !b->is_object()) return fail(error, gltf_err_parse, "buffer entry must be an object");
				const auto* uri{ b->find("uri") };
				if (!uri || !uri->is_string()) return fail(error, gltf_err_unsupported, "buffer without data URI (external .bin is not supported)");
				std::vector<u8> bytes;
				if (!decode_data_uri(uri->as_string(), bytes)) return fail(error, gltf_err_unsupported, "buffer URI must be a base64 data URI");
				buffers.push_back(std::move(bytes));
			}
		}

		// 2. bufferViews
		struct view_info { size_t buffer{ 0 }; size_t offset{ 0 }; size_t length{ 0 }; size_t stride{ 0 }; };
		std::vector<view_info> views;
		if (const auto* vs = root.find("bufferViews"); vs)
		{
			if (!vs->is_array()) return fail(error, gltf_err_parse, "bufferViews must be an array");
			for (size_t i = 0; i < vs->array_size(); ++i)
			{
				const auto* v{ vs->array_at(i) };
				if (!v || !v->is_object()) return fail(error, gltf_err_parse, "bufferView entry must be an object");
				view_info vi{};
				if (!read_index(v->find("buffer"), vi.buffer) || vi.buffer >= buffers.size()) return fail(error, gltf_err_accessor, "bufferView references unknown buffer");
				if (const auto* bo = v->find("byteOffset"); bo && !read_index(bo, vi.offset)) return fail(error, gltf_err_accessor, "bufferView byteOffset invalid");
				if (!read_index(v->find("byteLength"), vi.length)) return fail(error, gltf_err_accessor, "bufferView byteLength invalid");
				if (const auto* bs = v->find("byteStride"); bs && !read_index(bs, vi.stride)) return fail(error, gltf_err_accessor, "bufferView byteStride invalid");
				if (vi.offset + vi.length > buffers[vi.buffer].size()) return fail(error, gltf_err_accessor, "bufferView exceeds buffer size");
				views.push_back(vi);
			}
		}

		// 3. accessors（仅 float）
		struct accessor_info { const u8* data{ nullptr }; size_t count{ 0 }; size_t comps{ 0 }; };
		std::vector<accessor_info> accessors;
		if (const auto* as = root.find("accessors"); as)
		{
			if (!as->is_array()) return fail(error, gltf_err_parse, "accessors must be an array");
			for (size_t i = 0; i < as->array_size(); ++i)
			{
				const auto* a{ as->array_at(i) };
				if (!a || !a->is_object()) return fail(error, gltf_err_parse, "accessor entry must be an object");
				size_t vi{ 0 };
				if (!read_index(a->find("bufferView"), vi) || vi >= views.size()) return fail(error, gltf_err_accessor, "accessor references unknown bufferView");
				size_t ctype{ 0 };
				if (!read_index(a->find("componentType"), ctype) || ctype != 5126) return fail(error, gltf_err_unsupported, "only float (5126) accessors are supported");
				if (const auto* nz = a->find("normalized"); nz && nz->is_bool() && nz->as_bool()) return fail(error, gltf_err_unsupported, "normalized accessors are not supported");
				size_t count{ 0 };
				if (!read_index(a->find("count"), count) || count == 0) return fail(error, gltf_err_accessor, "accessor count invalid");
				const auto* type{ a->find("type") };
				if (!type || !type->is_string()) return fail(error, gltf_err_parse, "accessor type missing");
				const std::string& ty{ type->as_string() };
				size_t comps{ 0 };
				if (ty == "SCALAR") comps = 1;
				else if (ty == "VEC3") comps = 3;
				else if (ty == "VEC4") comps = 4;
				else if (ty == "MAT4") comps = 16;
				else return fail(error, gltf_err_unsupported, "accessor type not supported (SCALAR/VEC3/VEC4/MAT4 only)");
				size_t acc_off{ 0 };
				if (const auto* bo = a->find("byteOffset"); bo && !read_index(bo, acc_off)) return fail(error, gltf_err_accessor, "accessor byteOffset invalid");
				const view_info& view{ views[vi] };
				if (view.stride != 0 && view.stride != comps * 4) return fail(error, gltf_err_unsupported, "interleaved bufferView is not supported");
				const size_t need{ count * comps * 4 };
				if (acc_off + need > view.length) return fail(error, gltf_err_accessor, "accessor exceeds bufferView");
				accessor_info ai{};
				ai.data = buffers[view.buffer].data() + view.offset + acc_off;
				ai.count = count;
				ai.comps = comps;
				accessors.push_back(ai);
			}
		}

		auto read_floats = [&accessors](size_t idx, size_t expect_comps, std::vector<f32>& dst) -> bool {
			if (idx >= accessors.size()) return false;
			const accessor_info& a{ accessors[idx] };
			if (a.comps != expect_comps) return false;
			dst.resize(a.count * a.comps);
			for (size_t k = 0; k < dst.size(); ++k) dst[k] = read_f32_le(a.data + k * 4);
			return true;
		};

		// 4. nodes（原始名，含未命名节点占位）
		std::vector<std::string> raw_names;
		if (const auto* ns = root.find("nodes"); ns)
		{
			if (!ns->is_array()) return fail(error, gltf_err_parse, "nodes must be an array");
			for (size_t i = 0; i < ns->array_size(); ++i)
			{
				const auto* n{ ns->array_at(i) };
				if (!n || !n->is_object()) return fail(error, gltf_err_parse, "node entry must be an object");
				std::string name;
				if (const auto* nm = n->find("name"); nm && nm->is_string()) name = nm->as_string();
				raw_names.push_back(name);
			}
		}
		for (const std::string& name : raw_names)
		{
			if (name.empty()) continue;
			if (std::find(out.node_names.begin(), out.node_names.end(), name) == out.node_names.end()) out.node_names.push_back(name);
		}
		for (const std::string& name : out.node_names)
		{
			if (resolve_node_joint(sk, name, out.node_names, joint_renames) == invalid_joint) out.extra_nodes.push_back(name);
		}
		for (const skeleton_joint& j : sk.joints)
		{
			const std::string jn{ fixed_str(j.name, sizeof(j.name)) };
			if (!joint_has_node(jn, out.node_names, joint_renames)) out.missing_joints.push_back(jn);
		}

		// 5. 首个 animation → clip（按骨架关节序映射）
		const pfx::json::value* anim{ nullptr };
		if (const auto* anims = root.find("animations"); anims)
		{
			if (!anims->is_array()) return fail(error, gltf_err_parse, "animations must be an array");
			if (anims->array_size() > 0)
			{
				anim = anims->array_at(0);
				if (!anim || !anim->is_object()) return fail(error, gltf_err_parse, "animation entry must be an object");
			}
		}

		std::string clip_name{ "imported" };
		if (anim)
		{
			if (const auto* nm = anim->find("name"); nm && nm->is_string()) clip_name = nm->as_string();
			std::strncpy(out.clip.name, clip_name.c_str(), sizeof(out.clip.name) - 1);

			struct sampler_info { size_t input{ 0 }; size_t output{ 0 }; u32 interpolation{ 1 }; };
			std::vector<sampler_info> samplers;
			if (const auto* ss = anim->find("samplers"); ss)
			{
				if (!ss->is_array()) return fail(error, gltf_err_parse, "samplers must be an array");
				for (size_t i = 0; i < ss->array_size(); ++i)
				{
					const auto* s{ ss->array_at(i) };
					if (!s || !s->is_object()) return fail(error, gltf_err_parse, "sampler entry must be an object");
					sampler_info si{};
					if (!read_index(s->find("input"), si.input) || !read_index(s->find("output"), si.output)) return fail(error, gltf_err_parse, "sampler input/output missing");
					if (const auto* ip = s->find("interpolation"); ip && ip->is_string())
					{
						const std::string& mode{ ip->as_string() };
						if (mode == "LINEAR") si.interpolation = 1;
						else if (mode == "STEP") si.interpolation = 0;
						else return fail(error, gltf_err_unsupported, "only LINEAR/STEP interpolation is supported (CUBICSPLINE is not)");
					}
					samplers.push_back(si);
				}
			}

			if (const auto* chs = anim->find("channels"); chs)
			{
				if (!chs->is_array()) return fail(error, gltf_err_parse, "channels must be an array");
				for (size_t i = 0; i < chs->array_size(); ++i)
				{
					const auto* ch{ chs->array_at(i) };
					if (!ch || !ch->is_object()) return fail(error, gltf_err_parse, "channel entry must be an object");
					size_t sampler_idx{ 0 };
					if (!read_index(ch->find("sampler"), sampler_idx) || sampler_idx >= samplers.size()) return fail(error, gltf_err_parse, "channel references unknown sampler");
					const auto* target{ ch->find("target") };
					if (!target || !target->is_object()) return fail(error, gltf_err_parse, "channel target missing");
					size_t node_idx{ 0 };
					if (!read_index(target->find("node"), node_idx) || node_idx >= raw_names.size()) return fail(error, gltf_err_parse, "channel targets unknown node");
					const auto* path{ target->find("path") };
					if (!path || !path->is_string()) return fail(error, gltf_err_parse, "channel path missing");

					u32 target_kind{ 0 };
					size_t expect_comps{ 3 };
					const std::string& p{ path->as_string() };
					if (p == "translation") { target_kind = 0; expect_comps = 3; }
					else if (p == "rotation") { target_kind = 1; expect_comps = 4; }
					else if (p == "scale") { target_kind = 2; expect_comps = 3; }
					else { ++out.skipped_channels; continue; }

					const u32 joint{ resolve_node_joint(sk, raw_names[node_idx], out.node_names, joint_renames) };
					if (joint == invalid_joint) continue;	// 多余节点：已在 extra_nodes 报告

					const sampler_info& si{ samplers[sampler_idx] };
					std::vector<f32> times;
					std::vector<f32> values;
					if (!read_floats(si.input, 1, times) || times.empty()) return fail(error, gltf_err_accessor, "channel input accessor must be a non-empty float SCALAR");
					if (!read_floats(si.output, expect_comps, values) || values.size() != times.size() * expect_comps)
					{
						return fail(error, gltf_err_accessor, "channel output accessor does not match its input count or type");
					}
					for (size_t k = 1; k < times.size(); ++k)
					{
						if (!(times[k] > times[k - 1])) return fail(error, gltf_err_parse, "keyframe times must be strictly increasing");
					}
					for (const anim_track& existing : out.clip.tracks)
					{
						if (existing.joint == joint && existing.target == target_kind)
						{
							return fail(error, gltf_err_parse, "duplicate channel for the same joint and path");
						}
					}

					anim_track track{};
					track.joint = joint;
					track.target = target_kind;
					track.interpolation = si.interpolation;
					track.times = std::move(times);
					track.values = std::move(values);
					out.clip.duration = std::max(out.clip.duration, track.times.back());
					out.clip.tracks.push_back(std::move(track));
				}
			}

			if (const auto* extras = anim->find("extras"); extras && extras->is_object())
			{
				if (const auto* evs = extras->find("primalEvents"); evs && evs->is_array())
				{
					for (size_t i = 0; i < evs->array_size(); ++i)
					{
						const auto* ev{ evs->array_at(i) };
						if (!ev || !ev->is_object()) continue;
						anim_event e{};
						if (const auto* tm = ev->find("time"); tm && tm->is_number()) e.time = static_cast<f32>(tm->as_number());
						if (const auto* nm = ev->find("name"); nm && nm->is_string())
						{
							std::strncpy(e.name, nm->as_string().c_str(), sizeof(e.name) - 1);
						}
						out.events.push_back(e);
					}
				}
			}
		}
		else
		{
			std::strncpy(out.clip.name, clip_name.c_str(), sizeof(out.clip.name) - 1);
		}
		return true;
#endif
	}

	// ---------------------------------------------------------------------
	// 重导入对账
	// ---------------------------------------------------------------------
	bool check_gltf_roundtrip(const skeleton_data& sk, const char* json_text, u64 size,
		const anim_layer_doc* layers, const baked_clip* baked, gltf_check_report& report)
	{
		const f32 tolerance{ report.tolerance };
		report = gltf_check_report{};
		report.tolerance = tolerance;

		const joint_renames_t* renames{ layers ? &layers->joint_renames : nullptr };
		gltf_import imp;
		if (!import_baked_gltf(json_text, size, sk, imp, report.error, renames))
		{
			report.ok = false;
			return false;
		}
		report.missing_joints = imp.missing_joints;
		report.extra_nodes = imp.extra_nodes;
		report.skipped_channels = imp.skipped_channels;
		report.event_count = static_cast<u32>(imp.events.size());
		report.node_count = static_cast<u32>(imp.node_names.size());

		// 图层修复表：遮罩关节在重导入文件中缺失 → 保留图层，列出需人工映射项（不静默清零）。
		if (layers)
		{
			for (const anim_layer_entry& layer : layers->layers)
			{
				if (layer.joint_mask.empty()) continue;
				for (size_t j = 0; j < sk.joints.size() && j < layer.joint_mask.size(); ++j)
				{
					if (layer.joint_mask[j] <= 0.f) continue;
					const std::string jn{ fixed_str(sk.joints[j].name, sizeof(sk.joints[j].name)) };
					if (!joint_has_node(jn, imp.node_names, renames))
					{
						report.layer_repairs.push_back("layer '" + fixed_str(layer.name, sizeof(layer.name)) + "' 的遮罩关节 '" +
							jn + "' 在重导入文件中不存在（图层保留，需人工映射）");
					}
				}
			}
		}

		if (baked)
		{
			const size_t J{ sk.joints.size() };
			const size_t F{ baked->times.size() };
			if (baked->joint_count != J || baked->locals.size() != F * J * kStride)
			{
				return fail(report.error, gltf_err_input, "baked clip does not match skeleton");
			}
			report.compared = true;
			report.frame_count = static_cast<u32>(F);
			std::vector<f32> cur(J * kStride, 0.f);
			f32 max_err{ 0.f };
			for (size_t f = 0; f < F; ++f)
			{
				evaluate_fk_locals(sk, imp.clip, baked->times[f], cur.data());
				for (size_t j = 0; j < J; ++j)
				{
					max_err = std::max(max_err, joint_pose_error(&cur[j * kStride], &baked->locals[(f * J + j) * kStride]));
				}
			}
			report.max_error = max_err;
		}

		report.ok = report.missing_joints.empty() && report.layer_repairs.empty() &&
			(!report.compared || report.max_error <= report.tolerance);
		return true;
	}

	std::string gltf_check_report_to_json(const gltf_check_report& r)
	{
		auto str_array = [](const std::vector<std::string>& items) {
			std::vector<std::string> quoted;
			quoted.reserve(items.size());
			for (const std::string& s : items) quoted.push_back("\"" + json_escape(s) + "\"");
			return "[" + join(quoted) + "]";
		};
		std::string s = "{";
		s += std::string("\"ok\":") + (r.ok ? "true" : "false");
		s += ",\"code\":" + fmt_uint(r.error.code);
		s += ",\"message\":\"" + json_escape(std::string(r.error.message)) + "\"";
		s += std::string(",\"compared\":") + (r.compared ? "true" : "false");
		s += ",\"maxError\":" + fmt_num(r.max_error);
		s += ",\"tolerance\":" + fmt_num(r.tolerance);
		s += ",\"frameCount\":" + fmt_uint(r.frame_count);
		s += ",\"nodeCount\":" + fmt_uint(r.node_count);
		s += ",\"eventCount\":" + fmt_uint(r.event_count);
		s += ",\"skippedChannels\":" + fmt_uint(r.skipped_channels);
		s += ",\"ikClampedFrames\":" + fmt_uint(r.ik_clamped_frames);
		s += ",\"missingJoints\":" + str_array(r.missing_joints);
		s += ",\"extraNodes\":" + str_array(r.extra_nodes);
		s += ",\"layerRepairs\":" + str_array(r.layer_repairs);
		s += "}";
		return s;
	}
} // namespace prism::animation
