#include "AnimKinematics.h"

#include "IK.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace prism::animation
{
	namespace
	{
		constexpr f32 kRadToDeg{ 180.f / 3.14159265358979323846f };

		std::string fmt_num(double v)
		{
			if (!std::isfinite(v)) return "null";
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
					else out += c;
				}
			}
			return out;
		}

		const char* kind_name(kinematic_kind kind)
		{
			switch (kind)
			{
			case kinematic_kind::ground_penetration: return "groundPenetration";
			case kinematic_kind::joint_limit:        return "jointLimit";
			case kinematic_kind::angular_speed:      return "angularSpeed";
			}
			return "unknown";
		}

		// 两单位四元数（x,y,z,w）之间的最短旋转角（度）。
		f32 quat_angle_deg(const f32* a, const f32* b)
		{
			f32 dot{ a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3] };
			dot = std::min(1.f, std::fabs(dot));
			return 2.f * std::acos(dot) * kRadToDeg;
		}
	}

	bool validate_baked_kinematics(const skeleton_data& skeleton, const baked_clip& baked,
		const rig_profile* rig, const kinematic_thresholds& thresholds, kinematic_report& out)
	{
		out = kinematic_report{};
		const u32 joint_count{ static_cast<u32>(skeleton.joints.size()) };
		const u32 frames{ baked.frame_count() };
		if (joint_count == 0 || baked.joint_count != joint_count
			|| baked.locals.size() != static_cast<size_t>(frames) * joint_count * 10u)
			return false;

		out.frame_count = frames;
		out.limit_checked = rig != nullptr;
		const size_t frame_stride{ static_cast<size_t>(joint_count) * 10u };

		// 1) 穿地：每帧世界全局位置的 y 分量
		std::vector<f32> globals(static_cast<size_t>(joint_count) * 16u);
		for (u32 f{ 0 }; f < frames; ++f)
		{
			compute_globals_from_locals(skeleton, &baked.locals[f * frame_stride], globals.data());
			for (u32 j{ 0 }; j < joint_count; ++j)
			{
				const f32 y{ globals[j * 16 + 13] };
				if (y < thresholds.ground_y)
				{
					kinematic_violation v{};
					v.kind = kinematic_kind::ground_penetration;
					v.frame = f;
					v.joint = j;
					v.time = baked.times[f];
					v.value = y;
					v.limit = thresholds.ground_y;
					out.violations.push_back(v);
					++out.ground_count;
				}
			}
		}

		// 2) 限位：RigProfile 中 hinge1dof 限位（chain.limits[i] 作用于 chain.joints[i+1]）
		if (rig)
		{
			for (const rig_ik_chain& chain : rig->ik_chains)
			{
				for (u32 i{ 0 }; i < chain.limits.size() && i + 1 < chain.joints.size(); ++i)
				{
					const ik_limit& limit{ chain.limits[i] };
					const u32 j{ chain.joints[i + 1] };
					if (limit.kind != ik_limit::hinge1dof || j >= joint_count) continue;
					for (u32 f{ 0 }; f < frames; ++f)
					{
						const f32* q{ &baked.locals[f * frame_stride + j * 10u + 3u] };
						const f32 angle{ hinge_angle_deg(limit, q) };
						const f32 tol{ thresholds.limit_tolerance_deg };
						f32 bound{ 0.f };
						bool violated{ false };
						if (angle < limit.min_deg - tol) { bound = limit.min_deg; violated = true; }
						else if (angle > limit.max_deg + tol) { bound = limit.max_deg; violated = true; }
						if (!violated) continue;
						kinematic_violation v{};
						v.kind = kinematic_kind::joint_limit;
						v.frame = f;
						v.joint = j;
						v.time = baked.times[f];
						v.value = angle;
						v.limit = bound;
						out.violations.push_back(v);
						++out.limit_count;
					}
				}
			}
		}

		// 3) 抽搐：相邻帧局部旋转角速度（首帧无前驱，不判）
		for (u32 j{ 0 }; j < joint_count; ++j)
		{
			for (u32 f{ 1 }; f < frames; ++f)
			{
				const f32 dt{ baked.times[f] - baked.times[f - 1] };
				if (!(dt > 0.f)) continue;
				const f32* q0{ &baked.locals[(f - 1) * frame_stride + j * 10u + 3u] };
				const f32* q1{ &baked.locals[f * frame_stride + j * 10u + 3u] };
				const f32 speed{ quat_angle_deg(q0, q1) / dt };
				if (speed > thresholds.max_angular_speed_deg_s)
				{
					kinematic_violation v{};
					v.kind = kinematic_kind::angular_speed;
					v.frame = f;
					v.joint = j;
					v.time = baked.times[f];
					v.value = speed;
					v.limit = thresholds.max_angular_speed_deg_s;
					out.violations.push_back(v);
					++out.speed_count;
				}
			}
		}
		return true;
	}

	std::string kinematic_report_to_json(const skeleton_data& skeleton, const kinematic_thresholds& thresholds,
		const kinematic_report& report, const gltf_error& error, bool valid, u32 max_listed)
	{
		const bool ok{ valid && error.code == gltf_ok && report.total() == 0u };
		const bool truncated{ report.violations.size() > max_listed };
		std::string s;
		s.reserve(256 + std::min<size_t>(report.violations.size(), max_listed) * 160);
		s += "{\"ok\":";
		s += ok ? "true" : "false";
		s += ",\"error\":{\"code\":" + fmt_uint(error.code) + ",\"message\":\"" + json_escape(error.message) + "\"}";
		s += ",\"frameCount\":" + fmt_uint(report.frame_count);
		s += ",\"thresholds\":{\"groundY\":" + fmt_num(thresholds.ground_y)
			+ ",\"limitToleranceDeg\":" + fmt_num(thresholds.limit_tolerance_deg)
			+ ",\"maxAngularSpeedDegPerSec\":" + fmt_num(thresholds.max_angular_speed_deg_s) + "}";
		s += ",\"limitChecked\":";
		s += report.limit_checked ? "true" : "false";
		s += ",\"counts\":{\"groundPenetration\":" + fmt_uint(report.ground_count)
			+ ",\"jointLimit\":" + fmt_uint(report.limit_count)
			+ ",\"angularSpeed\":" + fmt_uint(report.speed_count)
			+ ",\"total\":" + fmt_uint(report.total()) + "}";
		s += ",\"violationsTruncated\":";
		s += truncated ? "true" : "false";
		s += ",\"violations\":[";
		const size_t n{ std::min<size_t>(report.violations.size(), max_listed) };
		for (size_t i{ 0 }; i < n; ++i)
		{
			const kinematic_violation& v{ report.violations[i] };
			std::string joint_name;
			if (v.joint < skeleton.joints.size())
			{
				const char* nm{ skeleton.joints[v.joint].name };
				size_t len{ 0 };
				while (len < sizeof(skeleton.joints[v.joint].name) && nm[len] != '\0') ++len;
				joint_name.assign(nm, len);
			}
			if (i) s += ',';
			s += "{\"kind\":\"";
			s += kind_name(v.kind);
			s += "\",\"frame\":" + fmt_uint(v.frame);
			s += ",\"time\":" + fmt_num(v.time);
			s += ",\"joint\":" + fmt_uint(v.joint);
			s += ",\"jointName\":\"" + json_escape(joint_name) + "\"";
			s += ",\"value\":" + fmt_num(v.value);
			s += ",\"limit\":" + fmt_num(v.limit) + "}";
		}
		s += "]}";
		return s;
	}
}
