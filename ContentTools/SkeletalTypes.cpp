#include "SkeletalTypes.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

#if defined(_MSC_VER)
#include <objbase.h>
#endif

namespace prism::tools
{
	namespace skeletal_math
	{
		skl_mat4 mul(const skl_mat4& a, const skl_mat4& b)
		{
			// 列主序：out[col*4+row] = Σ a[k*4+row] * b[col*4+k]
			skl_mat4 out{};
			for (u32 col{ 0 }; col < 4; ++col)
			{
				for (u32 row{ 0 }; row < 4; ++row)
				{
					f32 sum{ 0.f };
					for (u32 k{ 0 }; k < 4; ++k)
					{
						sum += a.m[k * 4 + row] * b.m[col * 4 + k];
					}
					out.m[col * 4 + row] = sum;
				}
			}
			return out;
		}

		bool invert(const skl_mat4& in, skl_mat4& out)
		{
			// 标准 4x4 余因子逆（列主序：m[col*4+row]）。
			const f32 a00{ in.m[0] }, a01{ in.m[4] }, a02{ in.m[8] },  a03{ in.m[12] };
			const f32 a10{ in.m[1] }, a11{ in.m[5] }, a12{ in.m[9] },  a13{ in.m[13] };
			const f32 a20{ in.m[2] }, a21{ in.m[6] }, a22{ in.m[10] }, a23{ in.m[14] };
			const f32 a30{ in.m[3] }, a31{ in.m[7] }, a32{ in.m[11] }, a33{ in.m[15] };

			const f32 b00{ a00 * a11 - a01 * a10 };
			const f32 b01{ a00 * a12 - a02 * a10 };
			const f32 b02{ a00 * a13 - a03 * a10 };
			const f32 b03{ a01 * a12 - a02 * a11 };
			const f32 b04{ a01 * a13 - a03 * a11 };
			const f32 b05{ a02 * a13 - a03 * a12 };
			const f32 b06{ a20 * a31 - a21 * a30 };
			const f32 b07{ a20 * a32 - a22 * a30 };
			const f32 b08{ a20 * a33 - a23 * a30 };
			const f32 b09{ a21 * a32 - a22 * a31 };
			const f32 b10{ a21 * a33 - a23 * a31 };
			const f32 b11{ a22 * a33 - a23 * a32 };

			const f32 det{ b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06 };
			if (std::fabs(det) < 1e-20f) return false;
			const f32 inv{ 1.f / det };

			out.m[0]  = (a11 * b11 - a12 * b10 + a13 * b09) * inv;
			out.m[4]  = (a02 * b10 - a01 * b11 - a03 * b09) * inv;
			out.m[8]  = (a31 * b05 - a32 * b04 + a33 * b03) * inv;
			out.m[12] = (a22 * b04 - a21 * b05 - a23 * b03) * inv;
			out.m[1]  = (a12 * b08 - a10 * b11 - a13 * b07) * inv;
			out.m[5]  = (a00 * b11 - a02 * b08 + a03 * b07) * inv;
			out.m[9]  = (a32 * b02 - a30 * b05 - a33 * b01) * inv;
			out.m[13] = (a20 * b05 - a22 * b02 + a23 * b01) * inv;
			out.m[2]  = (a10 * b10 - a11 * b08 + a13 * b06) * inv;
			out.m[6]  = (a01 * b08 - a00 * b10 - a03 * b06) * inv;
			out.m[10] = (a30 * b04 - a31 * b02 + a33 * b00) * inv;
			out.m[14] = (a21 * b02 - a20 * b04 - a23 * b00) * inv;
			out.m[3]  = (a11 * b07 - a10 * b09 - a12 * b06) * inv;
			out.m[7]  = (a00 * b09 - a01 * b07 + a02 * b06) * inv;
			out.m[11] = (a31 * b01 - a30 * b03 - a32 * b00) * inv;
			out.m[15] = (a20 * b03 - a21 * b01 + a22 * b00) * inv;
			return true;
		}

		math::v4 quat_normalize(const math::v4& q)
		{
			const f32 len{ std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) };
			if (len < 1e-12f) return math::v4{ 0.f, 0.f, 0.f, 1.f };
			const f32 inv{ 1.f / len };
			return math::v4{ q.x * inv, q.y * inv, q.z * inv, q.w * inv };
		}

		skl_mat4 quat_to_mat4(const math::v4& q)
		{
			// 单位四元数 → 旋转矩阵（列主序）。
			const f32 x{ q.x }, y{ q.y }, z{ q.z }, w{ q.w };
			skl_mat4 r{ skl_mat4::identity() };
			r.m[0] = 1.f - 2.f * (y * y + z * z);
			r.m[1] = 2.f * (x * y + w * z);
			r.m[2] = 2.f * (x * z - w * y);
			r.m[4] = 2.f * (x * y - w * z);
			r.m[5] = 1.f - 2.f * (x * x + z * z);
			r.m[6] = 2.f * (y * z + w * x);
			r.m[8] = 2.f * (x * z + w * y);
			r.m[9] = 2.f * (y * z - w * x);
			r.m[10] = 1.f - 2.f * (x * x + y * y);
			return r;
		}

		math::v4 quat_from_euler_xyz_degrees(const math::v3& euler_deg)
		{
			// 冻结约定：R = Rx·Ry·Rz（列向量，Rz 先作用）。与 FBX 的合成顺序
			// 无关——FBX 路径用 FbxAMatrix::SetR 转换后经 to_trs 取四元数，
			// 本函数只服务测试与引擎侧参考实现。
			const f32 rx{ euler_deg.x * pi / 180.f };
			const f32 ry{ euler_deg.y * pi / 180.f };
			const f32 rz{ euler_deg.z * pi / 180.f };

			const f32 cx{ std::cos(rx * 0.5f) }, sx{ std::sin(rx * 0.5f) };
			const f32 cy{ std::cos(ry * 0.5f) }, sy{ std::sin(ry * 0.5f) };
			const f32 cz{ std::cos(rz * 0.5f) }, sz{ std::sin(rz * 0.5f) };

			// q = qx * qy * qz（半角四元数乘法，逐步展开）
			math::v4 q{
				sx * cy * cz + cx * sy * sz,
				cx * sy * cz - sx * cy * sz,
				cx * cy * sz + sx * sy * cz,
				cx * cy * cz - sx * sy * sz
			};
			return quat_normalize(q);
		}

		skl_mat4 from_trs(const math::v3& t, const math::v4& q, const math::v3& s)
		{
			skl_mat4 r{ quat_to_mat4(q) };
			// 旋转列乘 scale
			r.m[0] *= s.x; r.m[1] *= s.x; r.m[2] *= s.x;
			r.m[4] *= s.y; r.m[5] *= s.y; r.m[6] *= s.y;
			r.m[8] *= s.z; r.m[9] *= s.z; r.m[10] *= s.z;
			r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z;
			return r;
		}

		void to_trs(const skl_mat4& m, math::v3& t, math::v4& q, math::v3& s)
		{
			t = math::v3{ m.m[12], m.m[13], m.m[14] };
			const f32 sx{ std::sqrt(m.m[0] * m.m[0] + m.m[1] * m.m[1] + m.m[2] * m.m[2]) };
			const f32 sy{ std::sqrt(m.m[4] * m.m[4] + m.m[5] * m.m[5] + m.m[6] * m.m[6]) };
			const f32 sz{ std::sqrt(m.m[8] * m.m[8] + m.m[9] * m.m[9] + m.m[10] * m.m[10]) };
			s = math::v3{ sx, sy, sz };

			if (sx < 1e-12f || sy < 1e-12f || sz < 1e-12f)
			{
				q = math::v4{ 0.f, 0.f, 0.f, 1.f };
				return;
			}
			// 归一化旋转列后转四元数（Shepperd 法，数值稳定分支）
			const f32 m00{ m.m[0] / sx }, m10{ m.m[1] / sx }, m20{ m.m[2] / sx };
			const f32 m01{ m.m[4] / sy }, m11{ m.m[5] / sy }, m21{ m.m[6] / sy };
			const f32 m02{ m.m[8] / sz }, m12{ m.m[9] / sz }, m22{ m.m[10] / sz };

			const f32 trace{ m00 + m11 + m22 };
			if (trace > 0.f)
			{
				const f32 r{ std::sqrt(trace + 1.f) * 2.f };
				q = math::v4{ (m21 - m12) / r, (m02 - m20) / r, (m10 - m01) / r, 0.25f * r };
			}
			else if (m00 > m11 && m00 > m22)
			{
				const f32 r{ std::sqrt(1.f + m00 - m11 - m22) * 2.f };
				q = math::v4{ 0.25f * r, (m01 + m10) / r, (m02 + m20) / r, (m21 - m12) / r };
			}
			else if (m11 > m22)
			{
				const f32 r{ std::sqrt(1.f + m11 - m00 - m22) * 2.f };
				q = math::v4{ (m01 + m10) / r, 0.25f * r, (m12 + m21) / r, (m02 - m20) / r };
			}
			else
			{
				const f32 r{ std::sqrt(1.f + m22 - m00 - m11) * 2.f };
				q = math::v4{ (m02 + m20) / r, (m12 + m21) / r, 0.25f * r, (m10 - m01) / r };
			}
			q = quat_normalize(q);
		}
	} // namespace skeletal_math

	namespace
	{
		constexpr u32 skeleton_magic{ 0x314C4B53 };			// "SKL1" LE
		constexpr u32 anims_container_magic{ 0x31534E50 };	// "PNS1" LE
		constexpr u32 anim_clip_magic{ 0x314D4150 };		// "PAM1" LE

		void write_u32(utl::vector<u8>& out, u32 v)
		{
			const u8 b[4]{ (u8)(v & 0xFF), (u8)((v >> 8) & 0xFF), (u8)((v >> 16) & 0xFF), (u8)((v >> 24) & 0xFF) };
			out.insert(out.end(), b, b + 4);
		}

		void write_f32(utl::vector<u8>& out, f32 v)
		{
			u32 bits{ 0 };
			static_assert(sizeof(bits) == sizeof(v), "f32 bit punning");
			std::memcpy(&bits, &v, 4);
			write_u32(out, bits);
		}

		void write_u16(utl::vector<u8>& out, u16 v)
		{
			const u8 b[2]{ (u8)(v & 0xFF), (u8)((v >> 8) & 0xFF) };
			out.insert(out.end(), b, b + 2);
		}

		void write_bytes(utl::vector<u8>& out, const void* data, u64 size)
		{
			const u8* p{ (const u8*)data };
			out.insert(out.end(), p, p + size);
		}

		// 名字表：顺序追加，重名共享 entry；finish 时 4 字节对齐。
		struct name_table_builder
		{
			std::vector<std::string>	names;
			std::vector<u32>			offsets;
			std::vector<u8>				bytes;

			u32 add(const std::string& name)
			{
				for (u32 i{ 0 }; i < names.size(); ++i)
				{
					if (names[i] == name) return offsets[i];
				}
				const u32 offset{ (u32)bytes.size() };
				bytes.insert(bytes.end(), name.begin(), name.end());
				bytes.emplace_back(0);	// NUL 终止（读端按 C 字符串取）
				names.emplace_back(name);
				offsets.emplace_back(offset);
				return offset;
			}

			u32 offset_of(const std::string& name) const
			{
				for (u32 i{ 0 }; i < names.size(); ++i)
				{
					if (names[i] == name) return offsets[i];
				}
				return u32_invalid_id;
			}
		};
	} // anonymous namespace

	bool write_skeleton_blob(const import_skeleton& skeleton, utl::vector<u8>& out)
	{
		out.clear();

		// 1) 先建名字表（offset 在写关节/蒙皮记录前必须确定）
		name_table_builder names{};
		for (const import_joint& joint : skeleton.joints)
		{
			names.add(joint.name);
		}
		for (const import_skin& skin : skeleton.skins)
		{
			names.add(skin.mesh_name);
		}

		// 2) 头部：magic | version | joint_count | name_table_size
		write_u32(out, skeleton_magic);
		write_u32(out, 1);	// schema_version
		write_u32(out, (u32)skeleton.joints.size());
		while (names.bytes.size() % 4) names.bytes.emplace_back(0);
		write_u32(out, (u32)names.bytes.size());

		// 3) name table
		write_bytes(out, names.bytes.data(), names.bytes.size());

		// 4) 关节记录
		for (const import_joint& joint : skeleton.joints)
		{
			write_u32(out, names.offset_of(joint.name));
			write_u32(out, joint.parent);
			write_f32(out, joint.bind_translation.x);
			write_f32(out, joint.bind_translation.y);
			write_f32(out, joint.bind_translation.z);
			write_f32(out, joint.bind_rotation.x);
			write_f32(out, joint.bind_rotation.y);
			write_f32(out, joint.bind_rotation.z);
			write_f32(out, joint.bind_rotation.w);
			write_f32(out, joint.bind_scale.x);
			write_f32(out, joint.bind_scale.y);
			write_f32(out, joint.bind_scale.z);
			for (u32 c{ 0 }; c < 16; ++c) write_f32(out, joint.inverse_bind.m[c]);
		}

		// 5) skins
		write_u32(out, (u32)skeleton.skins.size());
		for (const import_skin& skin : skeleton.skins)
		{
			write_u32(out, names.offset_of(skin.mesh_name));
			write_u32(out, skin.vertex_count);
			for (const import_skin_vertex& v : skin.vertices)
			{
				for (u32 c{ 0 }; c < 4; ++c) write_u16(out, v.joints[c]);
				write_f32(out, v.weights[0]);
				write_f32(out, v.weights[1]);
				write_f32(out, v.weights[2]);
				write_f32(out, v.weights[3]);
			}
		}

		return true;
	}

	bool write_animations_blob(const utl::vector<import_animation>& animations, utl::vector<u8>& out)
	{
		out.clear();
		write_u32(out, anims_container_magic);
		write_u32(out, 1);	// schema_version
		write_u32(out, (u32)animations.size());
		const u64 offsets_pos{ out.size() };
		for (u32 i{ 0 }; i < animations.size(); ++i) write_u32(out, 0);	// clip offsets 占位

		for (u32 i{ 0 }; i < animations.size(); ++i)
		{
			const import_animation& clip{ animations[i] };
			const u32 clip_offset{ (u32)out.size() };	// 容器头 12B + 偏移表已 4 对齐
			u32 stored{ clip_offset };
			u8* slot{ out.data() + offsets_pos + sizeof(u32) * i };
			std::memcpy(slot, &stored, 4);

			write_u32(out, anim_clip_magic);
			write_u32(out, 1);	// schema_version
			write_u32(out, (u32)clip.name.size());
			write_bytes(out, clip.name.data(), clip.name.size());
			while (out.size() % 4) out.emplace_back(0);
			write_f32(out, clip.duration);
			write_u32(out, (u32)clip.tracks.size());
			for (const import_anim_track& track : clip.tracks)
			{
				write_u32(out, track.joint);
				write_u32(out, track.target);
				write_u32(out, track.interpolation);
				write_u32(out, (u32)track.times.size());
				for (f32 t : track.times) write_f32(out, t);
				for (f32 v : track.values) write_f32(out, v);
			}
		}
		return true;
	}

	u8* skeletal_alloc(u64 size)
	{
		if (size == 0) return nullptr;
#if defined(_MSC_VER)
		return (u8*)CoTaskMemAlloc(size);
#else
		return (u8*)std::malloc(size);
#endif
	}

	void skeletal_import_result_clear(skeletal_import_result& result)
	{
#if defined(_MSC_VER)
		if (result.mesh_blob) CoTaskMemFree(result.mesh_blob);
		if (result.skeleton_blob) CoTaskMemFree(result.skeleton_blob);
		if (result.animations_blob) CoTaskMemFree(result.animations_blob);
#else
		std::free(result.mesh_blob);
		std::free(result.skeleton_blob);
		std::free(result.animations_blob);
#endif
		result = skeletal_import_result{};
	}

	void skeletal_import_result_set_error(skeletal_import_result& result, u32 code,
		const char* location, const char* message)
	{
		skeletal_import_result_clear(result);
		result.error.code = code;
		if (location)
		{
			std::strncpy(result.error.location, location, sizeof(result.error.location) - 1);
			result.error.location[sizeof(result.error.location) - 1] = '\0';
		}
		if (message)
		{
			std::strncpy(result.error.message, message, sizeof(result.error.message) - 1);
			result.error.message[sizeof(result.error.message) - 1] = '\0';
		}
		std::cerr << "SkeletalImporter: error " << code << " at '" << result.error.location
				  << "' — " << result.error.message << "\n";
	}
} // prism::tools
