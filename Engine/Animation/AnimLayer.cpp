#include "AnimLayer.h"

#ifndef DISABLE_PARTICLE_FX
#include "../ParticleFX/core/PfxJson.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>

namespace prism::animation
{
	namespace
	{
		void set_err(anim_layer_parse_error& e, u32 code, const char* msg)
		{
			e.code = code;
			if (msg)
			{
				std::strncpy(e.message, msg, sizeof(e.message) - 1);
				e.message[sizeof(e.message) - 1] = '\0';
			}
			else
			{
				e.message[0] = '\0';
			}
		}

		f32 clamp01(f32 v)
		{
			return v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
		}

		void quat_normalize(f32 q[4])
		{
			const f32 len2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
			if (len2 > 1e-12f)
			{
				const f32 inv = 1.f / std::sqrt(len2);
				q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
			}
			else
			{
				q[0] = 0.f; q[1] = 0.f; q[2] = 0.f; q[3] = 1.f;
			}
		}

		void quat_mul(const f32 a[4], const f32 b[4], f32 out[4])
		{
			const f32 x = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
			const f32 y = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
			const f32 z = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
			const f32 w = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
			out[0] = x; out[1] = y; out[2] = z; out[3] = w;
		}

		void quat_conjugate(const f32 q[4], f32 out[4])
		{
			out[0] = -q[0]; out[1] = -q[1]; out[2] = -q[2]; out[3] = q[3];
		}

		void quat_slerp(const f32 a[4], const f32 b_in[4], f32 t, f32 out[4])
		{
			f32 b[4]{ b_in[0], b_in[1], b_in[2], b_in[3] };
			f32 dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
			if (dot < 0.f)
			{
				dot = -dot;
				b[0] = -b[0]; b[1] = -b[1]; b[2] = -b[2]; b[3] = -b[3];
			}
			if (dot > 0.9995f)
			{
				out[0] = a[0] + (b[0] - a[0]) * t;
				out[1] = a[1] + (b[1] - a[1]) * t;
				out[2] = a[2] + (b[2] - a[2]) * t;
				out[3] = a[3] + (b[3] - a[3]) * t;
				quat_normalize(out);
				return;
			}
			const f32 clamped = dot > 1.f ? 1.f : dot;
			const f32 theta0 = std::acos(clamped);
			const f32 sin_t0 = std::sin(theta0);
			const f32 s0 = std::sin((1.f - t) * theta0) / sin_t0;
			const f32 s1 = std::sin(t * theta0) / sin_t0;
			out[0] = a[0] * s0 + b[0] * s1;
			out[1] = a[1] * s0 + b[1] * s1;
			out[2] = a[2] * s0 + b[2] * s1;
			out[3] = a[3] * s0 + b[3] * s1;
			quat_normalize(out);
		}

		u32 find_joint_by_name(const skeleton_data& skeleton, const std::string& name)
		{
			for (u32 i = 0; i < static_cast<u32>(skeleton.joints.size()); ++i)
			{
				if (name == skeleton.joints[i].name)
					return i;
			}
			return invalid_joint;
		}
#ifndef DISABLE_PARTICLE_FX
		// schemaVersion=2 的 ik 层：chain / space / pole / target 关键帧。
		// ik 层仅支持 override；作用域由 chain 决定，故不接受 mask。
		bool parse_ik_layer_fields(const pfx::json::value& lv, anim_layer_entry& entry,
			anim_layer_parse_error& error)
		{
			if (const auto* md = lv.find("mode"); md)
			{
				if (!md->is_string())
				{
					set_err(error, panim_error_schema, "mode must be a string");
					return false;
				}
				if (md->as_string() != "override")
				{
					set_err(error, panim_error_ik_invalid, "ik layer supports only mode=override");
					return false;
				}
			}
			if (const auto* mask = lv.find("mask"); mask)
			{
				if (!mask->is_array())
				{
					set_err(error, panim_error_schema, "layer mask must be an array of joint names");
					return false;
				}
				if (mask->array_size() > 0)
				{
					set_err(error, panim_error_ik_invalid, "mask does not apply to ik layers (scope is the chain)");
					return false;
				}
			}
			if (const auto* wt = lv.find("weight"); wt && wt->is_number())
			{
				entry.weight = clamp01(static_cast<f32>(wt->as_number()));
			}

			const auto* ch = lv.find("chain");
			if (!ch || !ch->is_string() || ch->as_string().empty() || ch->as_string().size() > 63)
			{
				set_err(error, panim_error_ik_invalid, "ik layer requires chain (RigProfile ikChains name, 1..63 chars)");
				return false;
			}
			std::strncpy(entry.chain, ch->as_string().c_str(), sizeof(entry.chain) - 1);
			entry.chain[sizeof(entry.chain) - 1] = '\0';

			if (const auto* sp = lv.find("space"); sp)
			{
				if (!sp->is_string())
				{
					set_err(error, panim_error_schema, "space must be a string");
					return false;
				}
				if (sp->as_string() != "root")
				{
					set_err(error, panim_error_space_unsupported, "offline bake supports space=root only");
					return false;
				}
			}

			if (const auto* pl = lv.find("pole"); pl)
			{
				if (!pl->is_array() || pl->array_size() != 3)
				{
					set_err(error, panim_error_schema, "pole must be [x, y, z]");
					return false;
				}
				for (std::size_t c = 0; c < 3; ++c)
				{
					const auto* pv = pl->array_at(c);
					if (!pv || !pv->is_number() || !std::isfinite(pv->as_number()))
					{
						set_err(error, panim_error_schema, "pole components must be finite numbers");
						return false;
					}
					entry.pole[c] = static_cast<f32>(pv->as_number());
				}
			}

			const auto* tg = lv.find("target");
			if (!tg || !tg->is_array() || tg->array_size() == 0)
			{
				set_err(error, panim_error_ik_invalid, "ik layer requires a non-empty target key array");
				return false;
			}
			entry.ik_keys.clear();
			for (std::size_t i = 0; i < tg->array_size(); ++i)
			{
				const auto* kv = tg->array_at(i);
				if (!kv || !kv->is_object())
				{
					set_err(error, panim_error_schema, "target key must be an object {time,x,y,z,weight?}");
					return false;
				}
				anim_ik_key key{};
				const auto* tm = kv->find("time");
				if (!tm || !tm->is_number() || !std::isfinite(tm->as_number()) || tm->as_number() < 0.0)
				{
					set_err(error, panim_error_ik_invalid, "target key time must be a finite number >= 0");
					return false;
				}
				key.time = static_cast<f32>(tm->as_number());
				const char* axes[3]{ "x", "y", "z" };
				for (std::size_t c = 0; c < 3; ++c)
				{
					const auto* av = kv->find(axes[c]);
					if (!av || !av->is_number() || !std::isfinite(av->as_number()))
					{
						set_err(error, panim_error_ik_invalid, "target key x/y/z must be finite numbers");
						return false;
					}
					key.target[c] = static_cast<f32>(av->as_number());
				}
				key.weight = 1.f;
				if (const auto* wv = kv->find("weight"); wv)
				{
					if (!wv->is_number() || !std::isfinite(wv->as_number()) || wv->as_number() < 0.0 || wv->as_number() > 1.0)
					{
						set_err(error, panim_error_ik_invalid, "target key weight must be in [0, 1]");
						return false;
					}
					key.weight = static_cast<f32>(wv->as_number());
				}
				if (!entry.ik_keys.empty() && !(key.time > entry.ik_keys.back().time))
				{
					set_err(error, panim_error_ik_invalid, "target key times must be strictly increasing");
					return false;
				}
				entry.ik_keys.push_back(key);
			}
			return true;
		}
#endif
	} // namespace

	bool parse_anim_layer_doc(const char* json_text, u64 size,
		const skeleton_data& skeleton, anim_layer_doc& out,
		anim_layer_parse_error& error)
	{
		set_err(error, panim_error_ok, nullptr);
		if (!json_text || size == 0)
		{
			set_err(error, panim_error_parse, "empty panim json");
			return false;
		}

#ifdef DISABLE_PARTICLE_FX
		(void)skeleton;
		(void)out;
		set_err(error, panim_error_parse, "json parser unavailable (DISABLE_PARTICLE_FX)");
		return false;
#else
		const auto parsed = pfx::json::parse(json_text, static_cast<size_t>(size));
		if (!parsed.ok || !parsed.root || !parsed.root->is_object())
		{
			set_err(error, panim_error_parse, parsed.error.empty() ? "invalid panim json" : parsed.error.c_str());
			return false;
		}
		const pfx::json::value& root = *parsed.root;

		const auto* sv = root.find("schemaVersion");
		const u32 version{ (sv && sv->is_number()) ? static_cast<u32>(sv->as_number()) : 0u };
		if (version != 1u && version != 2u)
		{
			set_err(error, panim_error_schema, "unsupported or missing schemaVersion (expected 1 or 2)");
			return false;
		}
		const bool v2{ version == 2u };

		anim_layer_doc doc{};
		doc.schema_version = version;

		if (const auto* bc = root.find("baseClipIndex"); bc && bc->is_number())
		{
			const double v = bc->as_number();
			doc.base_clip_index = v >= 0.0 ? static_cast<u32>(v) : 0u;
		}

		if (const auto* cf = root.find("crossfade"); cf)
		{
			if (!v2)
			{
				set_err(error, panim_error_schema, "crossfade requires schemaVersion 2");
				return false;
			}
			if (!cf->is_object())
			{
				set_err(error, panim_error_schema, "crossfade must be an object");
				return false;
			}
			anim_crossfade xf{};
			xf.enabled = true;
			const auto* to = cf->find("to");
			const auto* tt = cf->find("toTime");
			const auto* al = cf->find("alpha");
			if (!to || !to->is_number() || to->as_number() < 0.0)
			{
				set_err(error, panim_error_schema, "crossfade.to must be a clip index >= 0");
				return false;
			}
			xf.to_clip_index = static_cast<u32>(to->as_number());
			if (tt)
			{
				if (!tt->is_number() || !std::isfinite(tt->as_number()) || tt->as_number() < 0.0)
				{
					set_err(error, panim_error_schema, "crossfade.toTime must be a finite number >= 0");
					return false;
				}
				xf.to_time = static_cast<f32>(tt->as_number());
			}
			if (!al || !al->is_number() || !std::isfinite(al->as_number()) || al->as_number() < 0.0 || al->as_number() > 1.0)
			{
				set_err(error, panim_error_schema, "crossfade.alpha must be in [0, 1]");
				return false;
			}
			xf.alpha = static_cast<f32>(al->as_number());
			doc.crossfade = xf;
		}

		if (const auto* layers = root.find("layers"); layers)
		{
			if (!layers->is_array())
			{
				set_err(error, panim_error_schema, "layers must be an array");
				return false;
			}
			const std::size_t n = layers->array_size();
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto* lv = layers->array_at(i);
				if (!lv || !lv->is_object())
				{
					set_err(error, panim_error_schema, "layer entry must be an object");
					return false;
				}
				anim_layer_entry entry{};
				if (const auto* nm = lv->find("name"); nm && nm->is_string())
				{
					std::strncpy(entry.name, nm->as_string().c_str(), sizeof(entry.name) - 1);
					entry.name[sizeof(entry.name) - 1] = '\0';
				}
				// ---- kind（schemaVersion=2）：fk 默认；ik 为 IK 目标层 ----
				if (const auto* kd = lv->find("kind"); kd)
				{
					if (!kd->is_string())
					{
						set_err(error, panim_error_schema, "kind must be a string (fk|ik)");
						return false;
					}
					const std::string& ks = kd->as_string();
					if (ks == "ik") entry.kind = anim_layer_kind::ik;
					else if (ks == "fk") entry.kind = anim_layer_kind::fk;
					else
					{
						set_err(error, panim_error_kind_unknown, "unknown layer kind (expected fk|ik)");
						return false;
					}
					if (!v2)
					{
						set_err(error, panim_error_schema, "kind requires schemaVersion 2");
						return false;
					}
				}
				if (entry.kind == anim_layer_kind::ik)
				{
					if (!parse_ik_layer_fields(*lv, entry, error)) return false;
					doc.layers.push_back(std::move(entry));
					continue;
				}
				if (lv->find("chain") || lv->find("target") || lv->find("pole") || lv->find("space"))
				{
					set_err(error, panim_error_schema, "chain/target/pole/space apply only to kind=ik (schemaVersion 2)");
					return false;
				}
				if (const auto* ci = lv->find("clipIndex"); ci && ci->is_number())
				{
					const double v = ci->as_number();
					entry.clip_index = v >= 0.0 ? static_cast<u32>(v) : 0u;
				}
				if (const auto* wt = lv->find("weight"); wt && wt->is_number())
				{
					entry.weight = clamp01(static_cast<f32>(wt->as_number()));
				}
				if (const auto* md = lv->find("mode"); md && md->is_string())
				{
					const std::string& ms = md->as_string();
					if (ms == "override")
						entry.mode = anim_layer_mode::override_mode;
					else if (ms == "additive")
						entry.mode = anim_layer_mode::additive_mode;
					else
					{
						set_err(error, panim_error_mode_unknown, "unknown layer mode (expected override|additive)");
						return false;
					}
				}
				if (const auto* mask = lv->find("mask"); mask)
				{
					if (!mask->is_array())
					{
						set_err(error, panim_error_schema, "layer mask must be an array of joint names");
						return false;
					}
					if (mask->array_size() > 0)
					{
						entry.joint_mask.assign(skeleton.joints.size(), 0.f);
						for (std::size_t m = 0; m < mask->array_size(); ++m)
						{
							const auto* jv = mask->array_at(m);
							if (!jv || !jv->is_string())
							{
								set_err(error, panim_error_schema, "mask entry must be a joint name string");
								return false;
							}
							const u32 ji = find_joint_by_name(skeleton, jv->as_string());
							if (ji == invalid_joint)
							{
								set_err(error, panim_error_joint_unknown, "mask references unknown joint");
								return false;
							}
							entry.joint_mask[ji] = 1.f;
						}
					}
				}
				doc.layers.push_back(std::move(entry));
			}
		}

		if (const auto* evs = root.find("events"); evs)
		{
			if (!evs->is_array())
			{
				set_err(error, panim_error_schema, "events must be an array");
				return false;
			}
			for (std::size_t i = 0; i < evs->array_size(); ++i)
			{
				const auto* ev = evs->array_at(i);
				if (!ev || !ev->is_object())
				{
					set_err(error, panim_error_schema, "event entry must be an object");
					return false;
				}
				anim_event e{};
				if (const auto* tm = ev->find("time"); tm && tm->is_number())
					e.time = static_cast<f32>(tm->as_number());
				if (const auto* nm = ev->find("name"); nm && nm->is_string())
				{
					std::strncpy(e.name, nm->as_string().c_str(), sizeof(e.name) - 1);
					e.name[sizeof(e.name) - 1] = '\0';
				}
				doc.events.push_back(e);
			}
		}

		// ---- jointRenames（可选）：骨架关节名 → glTF 节点名（重导入匹配用）----
		if (const auto* rn = root.find("jointRenames"); rn)
		{
			if (!rn->is_object())
			{
				set_err(error, panim_error_schema, "jointRenames must be an object (skeleton joint -> glTF node name)");
				return false;
			}
			const std::size_t count = rn->object_size();
			for (std::size_t i = 0; i < count; ++i)
			{
				const std::string& joint = rn->key_at(i);
				const auto* nv = rn->value_at(i);
				if (find_joint_by_name(skeleton, joint) == invalid_joint)
				{
					set_err(error, panim_error_joint_unknown, "jointRenames key references unknown skeleton joint");
					return false;
				}
				if (!nv || !nv->is_string() || nv->as_string().empty())
				{
					set_err(error, panim_error_schema, "jointRenames value must be a non-empty glTF node name string");
					return false;
				}
				const std::string& node = nv->as_string();
				if (find_joint_by_name(skeleton, node) != invalid_joint)
				{
					set_err(error, panim_error_schema, "jointRenames value must not name a skeleton joint (ambiguous)");
					return false;
				}
				for (const auto& existing : doc.joint_renames)
				{
					if (existing.second == node)
					{
						set_err(error, panim_error_schema, "jointRenames maps two joints to the same glTF node");
						return false;
					}
				}
				doc.joint_renames.emplace_back(joint, node);
			}
		}

		out = std::move(doc);
		return true;
#endif
	}

	void blend_locals_override(const skeleton_data& skeleton,
		const f32* base_locals, const f32* layer_locals,
		f32 weight, const f32* mask, f32* out_locals)
	{
		if (!base_locals || !layer_locals || !out_locals) return;
		const u32 n = static_cast<u32>(skeleton.joints.size());
		const f32 base_w = clamp01(weight);
		for (u32 j = 0; j < n; ++j)
		{
			const f32 w = clamp01(base_w * (mask ? mask[j] : 1.f));
			const f32* b = base_locals + j * 10u;
			const f32* l = layer_locals + j * 10u;
			f32* o = out_locals + j * 10u;
			if (w <= 0.f)
			{
				if (o != b) std::memcpy(o, b, 10u * sizeof(f32));
				continue;
			}
			if (w >= 1.f)
			{
				if (o != l) std::memcpy(o, l, 10u * sizeof(f32));
				continue;
			}
			for (u32 k = 0; k < 3; ++k) o[k] = b[k] + (l[k] - b[k]) * w;
			f32 qr[4];
			quat_slerp(b + 3, l + 3, w, qr);
			std::memcpy(o + 3, qr, 4u * sizeof(f32));
			for (u32 k = 0; k < 3; ++k) o[7 + k] = b[7 + k] + (l[7 + k] - b[7 + k]) * w;
		}
	}

	void blend_locals_additive(const skeleton_data& skeleton,
		const f32* base_locals, const f32* ref_locals, const f32* layer_locals,
		f32 weight, const f32* mask, f32* out_locals)
	{
		if (!base_locals || !layer_locals || !out_locals) return;
		const u32 n = static_cast<u32>(skeleton.joints.size());
		const f32 base_w = clamp01(weight);
		const f32 identity_q[4]{ 0.f, 0.f, 0.f, 1.f };

		for (u32 j = 0; j < n; ++j)
		{
			const f32 w = clamp01(base_w * (mask ? mask[j] : 1.f));
			const f32* b = base_locals + j * 10u;
			const f32* l = layer_locals + j * 10u;
			f32* o = out_locals + j * 10u;
			if (w <= 0.f)
			{
				if (o != b) std::memcpy(o, b, 10u * sizeof(f32));
				continue;
			}

			f32 ref_t[3]{ skeleton.joints[j].bind_translation[0], skeleton.joints[j].bind_translation[1], skeleton.joints[j].bind_translation[2] };
			f32 ref_r[4]{ skeleton.joints[j].bind_rotation[0], skeleton.joints[j].bind_rotation[1], skeleton.joints[j].bind_rotation[2], skeleton.joints[j].bind_rotation[3] };
			f32 ref_s[3]{ skeleton.joints[j].bind_scale[0], skeleton.joints[j].bind_scale[1], skeleton.joints[j].bind_scale[2] };
			if (ref_locals)
			{
				const f32* r = ref_locals + j * 10u;
				std::memcpy(ref_t, r, 3u * sizeof(f32));
				std::memcpy(ref_r, r + 3, 4u * sizeof(f32));
				std::memcpy(ref_s, r + 7, 3u * sizeof(f32));
			}

			for (u32 k = 0; k < 3; ++k)
				o[k] = b[k] + (l[k] - ref_t[k]) * w;

			f32 inv_ref[4], delta_r[4], scaled_delta[4], final_r[4];
			quat_conjugate(ref_r, inv_ref);
			quat_mul(inv_ref, l + 3, delta_r);
			quat_normalize(delta_r);
			quat_slerp(identity_q, delta_r, w, scaled_delta);
			quat_mul(b + 3, scaled_delta, final_r);
			quat_normalize(final_r);
			std::memcpy(o + 3, final_r, 4u * sizeof(f32));

			for (u32 k = 0; k < 3; ++k)
			{
				const f32 ratio = (std::fabs(ref_s[k]) > 1e-6f) ? (l[7 + k] / ref_s[k]) : 1.f;
				o[7 + k] = b[7 + k] * (1.f + (ratio - 1.f) * w);
			}
		}
	}

	void evaluate_crossfade_locals(const skeleton_data& skeleton,
		const clip_data& from_clip, f32 from_time,
		const clip_data& to_clip, f32 to_time,
		f32 alpha, f32* out_locals)
	{
		if (!out_locals || skeleton.joints.empty()) return;
		const std::size_t n = skeleton.joints.size() * 10u;
		std::vector<f32> a(n), b(n);
		evaluate_fk_locals(skeleton, from_clip, from_time, a.data());
		evaluate_fk_locals(skeleton, to_clip, to_time, b.data());
		blend_locals_override(skeleton, a.data(), b.data(), alpha, nullptr, out_locals);
	}

	void collect_triggered_events(const std::vector<anim_event>& events,
		f32 prev_time, f32 curr_time, f32 duration, bool loop,
		std::vector<u32>& out_indices)
	{
		out_indices.clear();
		if (events.empty()) return;
		for (u32 i = 0; i < static_cast<u32>(events.size()); ++i)
		{
			const f32 t = events[i].time;
			bool hit = false;
			if (!loop || curr_time >= prev_time)
			{
				hit = (t >= prev_time && t < curr_time);
			}
			else if (duration > 0.f)
			{
				// 循环回绕：[prev_time, duration) ∪ [0, curr_time)
				hit = (t >= prev_time && t < duration) || (t >= 0.f && t < curr_time);
			}
			if (hit) out_indices.push_back(i);
		}
	}
} // namespace prism::animation
