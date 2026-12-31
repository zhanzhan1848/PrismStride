#include "AnimationAssets.h"

#include <cstdio>
#include <cstring>

namespace prism::animation
{
	namespace
	{
		struct reader
		{
			const u8* data;
			u64 size;
			u64 pos{ 0 };
			bool ok{ true };

			bool fits(u32 count, u32 stride) const
			{
				return ok && pos <= size && count <= (size - pos) / stride;
			}

			u32 read_u32()
			{
				if (pos + 4 > size) { ok = false; return 0; }
				u32 v;
				memcpy(&v, data + pos, 4);
				pos += 4;
				return v;
			}
			f32 read_f32()
			{
				if (pos + 4 > size) { ok = false; return 0.f; }
				f32 v;
				memcpy(&v, data + pos, 4);
				pos += 4;
				return v;
			}
			u16 read_u16()
			{
				if (pos + 2 > size) { ok = false; return 0; }
				u16 v;
				memcpy(&v, data + pos, 2);
				pos += 2;
				return v;
			}
			void skip(u64 bytes)
			{
				if (pos + bytes > size) { ok = false; pos = size; return; }
				pos += bytes;
			}
			void copy_name(char* dst, u64 capacity, u32 offset, u32 table_size, const u8* table)
			{
				if (offset >= table_size || !table)
				{
					dst[0] = '\0';
					return;
				}
				const u64 remaining{ table_size - offset };
				u64 len{ 0 };
				while (len < remaining && table[offset + len] != 0) ++len;
				const u64 clipped{ len < capacity - 1 ? len : capacity - 1 };
				memcpy(dst, table + offset, clipped);
				dst[clipped] = '\0';
			}
		};

		void set_error(parse_error& error, u32 code, const char* message)
		{
			error.code = code;
			if (message)
			{
				strncpy(error.message, message, sizeof(error.message) - 1);
				error.message[sizeof(error.message) - 1] = '\0';
			}
		}
	} // anonymous namespace

	bool parse_skeleton(const void* data, u64 size, skeleton_data& out, parse_error& error)
	{
		if (!data || size < 16)
		{
			set_error(error, anim_error_truncated, "skeleton blob too small");
			return false;
		}
		reader r{ (const u8*)data, size };
		if (r.read_u32() != skeleton_blob_magic)
		{
			set_error(error, anim_error_bad_magic, "skeleton blob magic mismatch");
			return false;
		}
		if (r.read_u32() != skeleton_schema_version)
		{
			set_error(error, anim_error_bad_version, "skeleton schema version unsupported");
			return false;
		}
		const u32 joint_count{ r.read_u32() };
		const u32 name_table_size{ r.read_u32() };
		const u8* name_table{ r.data + r.pos };
		r.skip(name_table_size);
		if (!r.ok) { set_error(error, anim_error_truncated, "name table out of bounds"); return false; }

		skeleton_data result{};
		if (!r.fits(joint_count, 2 * sizeof(u32) + 26 * sizeof(f32)))
		{
			set_error(error, anim_error_truncated, "joint records truncated");
			return false;
		}
		result.joints.resize(joint_count);
		for (u32 j{ 0 }; j < joint_count; ++j)
		{
			skeleton_joint& joint{ result.joints[j] };
			const u32 name_offset{ r.read_u32() };
			joint.parent = r.read_u32();
			for (u32 c{ 0 }; c < 3; ++c) joint.bind_translation[c] = r.read_f32();
			for (u32 c{ 0 }; c < 4; ++c) joint.bind_rotation[c] = r.read_f32();
			for (u32 c{ 0 }; c < 3; ++c) joint.bind_scale[c] = r.read_f32();
			for (u32 c{ 0 }; c < 16; ++c) joint.inverse_bind[c] = r.read_f32();
			r.copy_name(joint.name, sizeof(joint.name), name_offset, name_table_size, name_table);
			// 父索引合法性（无环由求值端深度上限兜底；这里做直接校验）
			if (joint.parent != invalid_joint && joint.parent >= joint_count)
			{
				set_error(error, anim_error_joint_index_out_of_range, "joint parent out of range");
				return false;
			}
		}
		if (!r.ok) { set_error(error, anim_error_truncated, "joint records truncated"); return false; }

		const u32 skin_count{ r.read_u32() };
		if (skin_count > 1)
		{
			set_error(error, anim_error_bad_version, "multi-skin skeletons unsupported in S1");
			return false;
		}
		if (skin_count == 1)
		{
			const u32 mesh_name_offset{ r.read_u32() };
			result.vertex_count = r.read_u32();
			if (!r.fits(result.vertex_count, 4 * (sizeof(u16) + sizeof(f32))))
			{
				set_error(error, anim_error_truncated, "skin records truncated");
				return false;
			}
			result.skin.resize(result.vertex_count);
			for (u32 v{ 0 }; v < result.vertex_count; ++v)
			{
				skin_vertex& sv{ result.skin[v] };
				for (u32 c{ 0 }; c < 4; ++c) sv.joints[c] = r.read_u16();
				for (u32 c{ 0 }; c < 4; ++c) sv.weights[c] = r.read_f32();
			}
			if (!r.ok) { set_error(error, anim_error_truncated, "skin table truncated"); return false; }
			r.copy_name(result.mesh_name, sizeof(result.mesh_name), mesh_name_offset, name_table_size, name_table);

			// 权重合法性抽查：每顶点权重和 > 0 且有限（契约 §1）
			for (u32 v{ 0 }; v < result.vertex_count; ++v)
			{
				f32 sum{ 0.f };
				for (u32 c{ 0 }; c < 4; ++c)
				{
					const f32 w{ result.skin[v].weights[c] };
					if (!(w >= 0.f) || w != w) // NaN / 负
					{
						set_error(error, anim_error_weights_invalid, "skin weight NaN or negative");
						return false;
					}
					sum += w;
				}
				if (sum <= 1e-8f)
				{
					set_error(error, anim_error_weights_invalid, "skin vertex has all-zero weights");
					return false;
				}
				for (u32 c{ 0 }; c < 4; ++c)
				{
					if (result.skin[v].joints[c] >= joint_count && result.skin[v].weights[c] > 0.f)
					{
						set_error(error, anim_error_joint_index_out_of_range, "skin joint index out of range");
						return false;
					}
				}
			}
		}

		out = std::move(result);
		error = parse_error{};
		return true;
	}

	bool parse_animations(const void* data, u64 size, std::vector<clip_data>& out, parse_error& error)
	{
		if (!data || size < 12)
		{
			set_error(error, anim_error_truncated, "animations blob too small");
			return false;
		}
		reader r{ (const u8*)data, size };
		if (r.read_u32() != anims_container_magic)
		{
			set_error(error, anim_error_bad_magic, "animations container magic mismatch");
			return false;
		}
		if (r.read_u32() != skeleton_schema_version)
		{
			set_error(error, anim_error_bad_version, "animations schema version unsupported");
			return false;
		}
		const u32 clip_count{ r.read_u32() };
		if (!r.fits(clip_count, sizeof(u32)))
		{
			set_error(error, anim_error_truncated, "clip offset records truncated");
			return false;
		}
		std::vector<u32> offsets(clip_count);
		for (u32& o : offsets) o = r.read_u32();
		if (!r.ok) { set_error(error, anim_error_truncated, "clip offset table truncated"); return false; }

		std::vector<clip_data> clips(clip_count);
		for (u32 ci{ 0 }; ci < clip_count; ++ci)
		{
			r.pos = offsets[ci];
			if (r.read_u32() != anim_clip_magic || r.read_u32() != skeleton_schema_version)
			{
				set_error(error, anim_error_bad_magic, "clip magic/version mismatch");
				return false;
			}
			clip_data& clip{ clips[ci] };
			const u32 name_size{ r.read_u32() };
			{
				const u64 clipped{ name_size < sizeof(clip.name) - 1 ? name_size : sizeof(clip.name) - 1 };
				if (r.pos + name_size > r.size) { set_error(error, anim_error_truncated, "clip name out of bounds"); return false; }
				memcpy(clip.name, r.data + r.pos, clipped);
				clip.name[clipped] = '\0';
				r.pos += name_size;	// 名字原始字节数推进，随后对齐
			}
			r.skip((4 - r.pos % 4) % 4);
			if (!r.ok) { set_error(error, anim_error_truncated, "clip name alignment truncated"); return false; }
			clip.duration = r.read_f32();
			const u32 track_count{ r.read_u32() };
			if (!r.fits(track_count, 4 * sizeof(u32)))
			{
				set_error(error, anim_error_truncated, "track records truncated");
				return false;
			}
			clip.tracks.resize(track_count);
			for (u32 ti{ 0 }; ti < track_count; ++ti)
			{
				anim_track& track{ clip.tracks[ti] };
				track.joint = r.read_u32();
				track.target = r.read_u32();
				track.interpolation = r.read_u32();
				const u32 key_count{ r.read_u32() };
				const u32 ncomp{ track.target == 1 ? 4u : 3u };
				if (track.target > 2 || track.interpolation > 1)
				{
					set_error(error, anim_error_bad_version, "track target/interpolation out of range");
					return false;
				}
				if (!r.fits(key_count, (1 + ncomp) * sizeof(f32)))
				{
					set_error(error, anim_error_truncated, "key records truncated");
					return false;
				}
				track.times.resize(key_count);
				for (u32 k{ 0 }; k < key_count; ++k) track.times[k] = r.read_f32();
				track.values.resize((u64)key_count * ncomp);
				for (u32 k{ 0 }; k < key_count * ncomp; ++k) track.values[k] = r.read_f32();
				if (!r.ok)
				{
					char msg[256];
					snprintf(msg, sizeof(msg), "track data truncated (track %u pos %llu size %llu keys %u ncomp %u)",
						ti, (unsigned long long)r.pos, (unsigned long long)r.size, key_count, ncomp);
					set_error(error, anim_error_truncated, msg);
					return false;
				}
			}
			if (clip.tracks.empty())
			{
				set_error(error, anim_error_empty_animation, "clip has no tracks");
				return false;
			}
		}

		out = std::move(clips);
		error = parse_error{};
		return true;
	}
} // namespace prism::animation
