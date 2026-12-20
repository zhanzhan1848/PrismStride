#include "RigProfile.h"

// JSON 解析依赖 ParticleFX 的 pfx::json；WASM 构建（DISABLE_PARTICLE_FX=1）
// 下该头整体清空——RigProfile 在该配置降级为结构化拒绝（契约语义不变）。
#ifndef DISABLE_PARTICLE_FX
#include "../ParticleFX/core/PfxJson.h"
#endif

#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace prism::animation
{
	namespace
	{
		void set_err(rig_parse_error& e, u32 code, const char* msg)
		{
			e.code = code;
			if (msg)
			{
				strncpy(e.message, msg, sizeof(e.message) - 1);
				e.message[sizeof(e.message) - 1] = '\0';
			}
		}

#ifndef DISABLE_PARTICLE_FX
		constexpr u32 kMaxJoints{ 65535 };

		void norm3(f32 v[3])
		{
			const f32 len{ std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]) };
			if (len < 1e-8f) { v[0]=0.f; v[1]=1.f; v[2]=0.f; return; }
			v[0]/=len; v[1]/=len; v[2]/=len;
		}

		bool read_vec3(const pfx::json::value& v, f32 out[3])
		{
			if (!v.is_array() || v.array_size() != 3) return false;
			for (u32 c{ 0 }; c < 3; ++c)
			{
				const pfx::json::value* e{ v.array_at(c) };
				if (!e || !e->is_number()) return false;
				out[c] = e->as_f32();
			}
			return true;
		}

		bool read_limit(const pfx::json::value& v, ik_limit& out, rig_parse_error& error)
		{
			const pfx::json::value* type{ v.find("type") };
			if (!type || !type->is_string())
			{
				set_err(error, rig_error_limit_unknown, "limit missing type");
				return false;
			}
			const std::string& t{ type->as_string() };
			if (t == "none") { out.kind = ik_limit::none; return true; }
			if (t != "hinge1dof")
			{
				set_err(error, rig_error_limit_unknown, "unknown limit type (frozen: none|hinge1dof)");
				return false;
			}
			out.kind = ik_limit::hinge1dof;
			if (const pfx::json::value* axis{ v.find("axis") })
			{
				if (!read_vec3(*axis, out.axis))
				{
					set_err(error, rig_error_limit_unknown, "hinge axis invalid");
					return false;
				}
				norm3(out.axis);
			}
			if (const pfx::json::value* mn{ v.find("minDeg") }; mn && mn->is_number()) out.min_deg = mn->as_f32();
			if (const pfx::json::value* mx{ v.find("maxDeg") }; mx && mx->is_number()) out.max_deg = mx->as_f32();
			return true;
		}

		void copy_name(char* dst, size_t capacity, const std::string& src)
		{
			const u64 len{ src.size() < capacity - 1 ? src.size() : capacity - 1 };
			memcpy(dst, src.c_str(), len);
			dst[len] = '\0';
		}
#endif // DISABLE_PARTICLE_FX
	} // anonymous namespace

	// 骨名 → 关节序（精确匹配）；未命中返回 invalid_joint。
	// 公开给 AnimationPlayer 的关节名解析回退路径（Sequence FK 轨）。
	u32 find_joint_by_name(const skeleton_data& skeleton, const char* name)
	{
		for (u32 j{ 0 }; j < skeleton.joints.size(); ++j)
		{
			if (strcmp(skeleton.joints[j].name, name) == 0) return j;
		}
		return invalid_joint;
	}

	bool parse_rig_profile(const char* json_text, u64 size, const skeleton_data& skeleton,
		rig_profile& out, rig_parse_error& error)
	{
		if (!json_text || size == 0)
		{
			set_err(error, rig_error_parse, "empty rig profile");
			return false;
		}
#ifndef DISABLE_PARTICLE_FX
		const pfx::json::parse_result parsed{ pfx::json::parse(json_text, (size_t)size) };
		if (!parsed.ok || !parsed.root)
		{
			set_err(error, rig_error_parse, "JSON parse failed");
			return false;
		}
		const pfx::json::value& root{ *parsed.root };

		if (const pfx::json::value* ver{ root.find("schemaVersion") };
			!ver || !ver->is_number() || ver->as_u32() != 1)
		{
			set_err(error, rig_error_schema, "schemaVersion must be 1");
			return false;
		}

		rig_profile profile{};
		if (const pfx::json::value* skel{ root.find("skeleton") }; skel && skel->is_string())
		{
			copy_name(profile.skeleton_path, sizeof(profile.skeleton_path), skel->as_string());
		}

		// ---- semanticJoints：对象形式 { "别名": "骨名", ... } ----
		if (const pfx::json::value* sj{ root.find("semanticJoints") };
			sj && sj->is_object())
		{
			const size_t count{ sj->object_size() };
			for (size_t i{ 0 }; i < count; ++i)
			{
				const std::string& alias{ sj->key_at(i) };
				const pfx::json::value* jv{ sj->value_at(i) };
				if (!jv || !jv->is_string())
				{
					set_err(error, rig_error_joint_unknown, "semantic joint value must be a bone name string");
					return false;
				}
				const u32 idx{ find_joint_by_name(skeleton, jv->as_string().c_str()) };
				if (idx == invalid_joint)
				{
					set_err(error, rig_error_joint_unknown, "semantic joint references unknown bone name");
					return false;
				}
				profile.semantic_joints.emplace_back(alias, idx);
			}
		}

		// ---- ikChains ----
		if (const pfx::json::value* chains{ root.find("ikChains") };
			chains && chains->is_array())
		{
			for (size_t i{ 0 }; i < chains->array_size(); ++i)
			{
				const pfx::json::value* c{ chains->array_at(i) };
				if (!c || !c->is_object()) continue;

				rig_ik_chain chain{};
				if (const pfx::json::value* name{ c->find("name") }; name && name->is_string())
				{
					copy_name(chain.name, sizeof(chain.name), name->as_string());
				}
				if (const pfx::json::value* solver{ c->find("solver") }; solver && solver->is_string())
				{
					const std::string& s{ solver->as_string() };
					if (s == "twoBone") chain.solver = 0;
					else if (s == "fabrik") chain.solver = 1;
					else if (s == "ccd") chain.solver = 2;
					else
					{
						set_err(error, rig_error_chain_invalid, "unknown solver (frozen: twoBone|fabrik|ccd)");
						return false;
					}
				}

				if (const pfx::json::value* joints{ c->find("joints") };
					joints && joints->is_array())
				{
					for (size_t k{ 0 }; k < joints->array_size(); ++k)
					{
						const pfx::json::value* jv{ joints->array_at(k) };
						if (!jv || !jv->is_string())
						{
							set_err(error, rig_error_chain_invalid, "chain joints must be bone name strings");
							return false;
						}
						const u32 idx{ find_joint_by_name(skeleton, jv->as_string().c_str()) };
						if (idx == invalid_joint)
						{
							set_err(error, rig_error_joint_unknown, "chain references unknown bone name");
							return false;
						}
						chain.joints.emplace_back(idx);
					}
				}
				if (chain.joints.size() < 2 || chain.joints.size() > kMaxJoints)
				{
					set_err(error, rig_error_chain_invalid, "chain needs >= 2 joints");
					return false;
				}
				if (chain.solver == 0 && chain.joints.size() != 3)
				{
					set_err(error, rig_error_chain_invalid, "twoBone chains require exactly 3 joints (root/mid/tip)");
					return false;
				}
				if (const pfx::json::value* eff{ c->find("effector") }; eff && eff->is_string())
				{
					chain.effector = find_joint_by_name(skeleton, eff->as_string().c_str());
					if (chain.effector == invalid_joint)
					{
						set_err(error, rig_error_joint_unknown, "effector references unknown bone name");
						return false;
					}
				}
				else
				{
					chain.effector = chain.joints.back();
				}
				if (const pfx::json::value* limits{ c->find("limits") };
					limits && limits->is_array())
				{
					if (limits->array_size() > chain.joints.size() - 1)
					{
						set_err(error, rig_error_chain_invalid, "limits exceed chain joints");
						return false;
					}
					for (size_t k{ 0 }; k < limits->array_size(); ++k)
					{
						ik_limit limit{};
						if (!read_limit(*limits->array_at(k), limit, error)) return false;
						chain.limits.emplace_back(limit);
					}
				}
				profile.ik_chains.emplace_back(std::move(chain));
			}
		}

		// ---- lookAts ----
		if (const pfx::json::value* looks{ root.find("lookAts") };
			looks && looks->is_array())
		{
			for (size_t i{ 0 }; i < looks->array_size(); ++i)
			{
				const pfx::json::value* l{ looks->array_at(i) };
				if (!l || !l->is_object()) continue;
				rig_look_at look{};
				if (const pfx::json::value* name{ l->find("name") }; name && name->is_string())
				{
					copy_name(look.name, sizeof(look.name), name->as_string());
				}
				if (const pfx::json::value* joint{ l->find("joint") }; joint && joint->is_string())
				{
					look.joint = find_joint_by_name(skeleton, joint->as_string().c_str());
					if (look.joint == invalid_joint)
					{
						set_err(error, rig_error_joint_unknown, "lookAt references unknown bone name");
						return false;
					}
				}
				else
				{
					set_err(error, rig_error_chain_invalid, "lookAt missing joint");
					return false;
				}
				if (const pfx::json::value* aim{ l->find("aimAxis") }; aim && read_vec3(*aim, look.aim_axis)) {}
				if (const pfx::json::value* up{ l->find("upAxis") }; up && read_vec3(*up, look.up_axis)) {}
				profile.look_ats.emplace_back(look);
			}
		}

		out = std::move(profile);
		error = rig_parse_error{};
		return true;
#else
		(void)skeleton;
		(void)out;
		set_err(error, rig_error_parse, "rig JSON support unavailable (DISABLE_PARTICLE_FX)");
		return false;
#endif // DISABLE_PARTICLE_FX
	}

	bool build_chain(const rig_profile& profile, u32 chain_index, ik_chain& out)
	{
		if (chain_index >= profile.ik_chains.size()) return false;
		const rig_ik_chain& src{ profile.ik_chains[chain_index] };
		out = ik_chain{};
		out.joints = src.joints;
		out.limits = src.limits;
		out.solver = src.solver;
		return true;
	}

	// ---- 资源注册（互斥同 AnimationRuntime registry；独立 map）----
	namespace
	{
		std::mutex& rig_mutex()
		{
			static std::mutex m;
			return m;
		}
		std::unordered_map<id::id_type, std::unique_ptr<rig_profile>>& rigs()
		{
			static std::unordered_map<id::id_type, std::unique_ptr<rig_profile>> map;
			return map;
		}
		id::id_type rig_next_id()
		{
			static id::id_type counter{ 1000000 };	// 与 AnimationRuntime id 空间错开
			return ++counter;
		}
	} // anonymous namespace

	id::id_type register_rig_profile_resource(const char* json_text, u64 size,
		const skeleton_data& skeleton, rig_parse_error& error)
	{
		if (!json_text || size == 0)
		{
			set_err(error, rig_error_parse, "empty rig profile");
			return 0;
		}
		auto entry{ std::make_unique<rig_profile>() };
		if (!parse_rig_profile(json_text, size, skeleton, *entry, error))
		{
			return 0;
		}
		const std::lock_guard lock{ rig_mutex() };
		const id::id_type id{ rig_next_id() };
		rigs()[id] = std::move(entry);
		return id;
	}

	void destroy_rig_profile_resource(id::id_type id)
	{
		const std::lock_guard lock{ rig_mutex() };
		rigs().erase(id);
	}

	const rig_profile* get_rig_profile(id::id_type id)
	{
		const std::lock_guard lock{ rig_mutex() };
		auto it{ rigs().find(id) };
		return it != rigs().end() ? it->second.get() : nullptr;
	}
} // namespace prism::animation
