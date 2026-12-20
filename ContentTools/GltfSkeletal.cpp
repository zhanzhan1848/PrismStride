// GltfSkeletal: character-animation S1 glTF 2.0/GLB skeletal import.
//
// Produces the frozen four-artifact contract
// (Docs/reports/production/character-animation/S1/scope-and-contracts.md):
//   * <stem>.mesh   — the existing scene_data blob (built through the shared
//                     gltf_context path with import_skin=true so the
//                     per-position weight tables populate),
//   * skeleton blob — PRIMALSKEL1 (joints + per-cooked-vertex f32 weights),
//   * animations    — PRIMALANS1 container (clip tracks, step/linear only).
//
// Error contract: every failure fills skeletal_import_result::error with a
// frozen code + object location and leaves all buffers null. Nothing is
// silently imported as static geometry.
//
// This TU is self-contained (own JSON/GLB/accessor readers over pfx::json),
// mirroring the repo idiom of per-importer isolation.

#include "GltfImporter.h"
#include "SkeletalTypes.h"
#include "Geometry.h"
#include "../Engine/ParticleFX/core/PfxJson.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace prism::tools
{
	using namespace skeletal_math;
	namespace
	{
		constexpr u32 GLB_MAGIC{ 0x46546C67 };
		constexpr u32 CHUNK_TYPE_JSON{ 0x4E4F534A };
		constexpr u32 CHUNK_TYPE_BIN{ 0x004E4942 };

		bool read_file_bytes(const std::string& path, std::vector<u8>& out)
		{
			std::ifstream f{ path, std::ios::binary };
			if (!f.is_open()) return false;
			f.seekg(0, std::ios::end);
			const std::streamoff size{ f.tellg() };
			if (size <= 0) return false;
			f.seekg(0, std::ios::beg);
			out.resize((size_t)size);
			f.read(reinterpret_cast<char*>(out.data()), size);
			return (size_t)f.gcount() == (size_t)size;
		}

		u32 component_size(u32 component_type)
		{
			switch (component_type)
			{
			case 5120: return 1;  // BYTE
			case 5121: return 1;  // UNSIGNED_BYTE
			case 5122: return 2;  // SHORT
			case 5123: return 2;  // UNSIGNED_SHORT
			case 5125: return 4;  // UNSIGNED_INT
			case 5126: return 4;  // FLOAT
			default:   return 0;
			}
		}

		u32 components_per_element(const char* type)
		{
			if (!std::strcmp(type, "SCALAR")) return 1;
			if (!std::strcmp(type, "VEC2"))   return 2;
			if (!std::strcmp(type, "VEC3"))   return 3;
			if (!std::strcmp(type, "VEC4"))   return 4;
			if (!std::strcmp(type, "MAT4"))   return 16;
			return 0;
		}

		struct accessor_reader
		{
			const u8* base{ nullptr };
			size_t count{ 0 };
			u32 stride{ 0 };
			u32 ncomp{ 0 };
			u32 ctype{ 0 };
			bool normalized{ false };
			constexpr bool valid() const { return base != nullptr && ncomp > 0; }
		};

		f32 accessor_comp(const accessor_reader& a, size_t elem, u32 c)
		{
			const u32 csize{ component_size(a.ctype) };
			const u8* p{ a.base + elem * a.stride + c * csize };
			switch (a.ctype)
			{
			case 5126: { f32 v; std::memcpy(&v, p, 4); return v; }
			case 5125: { u32 v; std::memcpy(&v, p, 4); return (f32)v; }
			case 5123: { u16 v; std::memcpy(&v, p, 2); return a.normalized ? (f32)v / 65535.f : (f32)v; }
			case 5121: { u8 v{ *p }; return a.normalized ? (f32)v / 255.f : (f32)v; }
			default: return 0.f;
			}
		}

		u32 accessor_comp_u32(const accessor_reader& a, size_t elem, u32 c)
		{
			return (u32)accessor_comp(a, elem, c);
		}

		// Self-contained glTF JSON/GLB access layer for the skeletal parse.
		struct skeletal_parse
		{
			pfx::json::parse_result json;
			std::vector<u8> file_bytes;
			std::vector<u8> bin_chunk;
			std::vector<std::vector<u8>> buffers;
			std::vector<bool> buffer_resolved;
			std::string source_dir;

			const pfx::json::value* obj_at(const pfx::json::value& v, const char* key) const
			{
				return v.is_object() ? v.find(key) : nullptr;
			}
			u32 get_u32(const pfx::json::value& v, const char* key, u32 def) const
			{
				const pfx::json::value* f{ obj_at(v, key) };
				return (f && f->is_number()) ? f->as_u32() : def;
			}
			const pfx::json::value* array_elem(const pfx::json::value& v, const char* key, u32 idx) const
			{
				const pfx::json::value* arr{ obj_at(v, key) };
				if (!arr || !arr->is_array()) return nullptr;
				return arr->array_at(idx);
			}
			const pfx::json::value* array_member(const pfx::json::value& v, const char* key) const
			{
				const pfx::json::value* arr{ obj_at(v, key) };
				return (arr && arr->is_array()) ? arr : nullptr;
			}
			u32 array_count(const pfx::json::value& v, const char* key) const
			{
				const pfx::json::value* arr{ obj_at(v, key) };
				return (arr && arr->is_array()) ? (u32)arr->array_size() : 0;
			}
			std::string get_string(const pfx::json::value& v, const char* key) const
			{
				const pfx::json::value* f{ obj_at(v, key) };
				return (f && f->is_string()) ? f->as_string() : std::string{};
			}

			bool base64_decode(const std::string& in, std::vector<u8>& out)
			{
				auto value_of = [](char c) -> s32
				{
					if (c >= 'A' && c <= 'Z') return c - 'A';
					if (c >= 'a' && c <= 'z') return c - 'a' + 26;
					if (c >= '0' && c <= '9') return c - '0' + 52;
					if (c == '+') return 62;
					if (c == '/') return 63;
					return -1;
				};
				out.clear();
				u32 acc{ 0 };
				u32 bits{ 0 };
				for (char c : in)
				{
					if (c == '=' || c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
					const s32 v{ value_of(c) };
					if (v < 0) return false;
					acc = (acc << 6) | (u32)v;
					bits += 6;
					if (bits >= 8)
					{
						bits -= 8;
						out.emplace_back((u8)((acc >> bits) & 0xFF));
					}
				}
				return true;
			}

			bool load(const char* file, u32& out_error)
			{
				const std::string source_path{ file };
				const size_t slash{ source_path.find_last_of("/\\") };
				if (slash != std::string::npos) source_dir = source_path.substr(0, slash + 1);

				if (!read_file_bytes(source_path, file_bytes))
				{
					out_error = skeletal_error_code::gltf_parse;
					return false;
				}

				const size_t ext_dot{ source_path.find_last_of('.') };
				const std::string ext{ ext_dot == std::string::npos
					? std::string{} : source_path.substr(ext_dot + 1) };
				const bool is_glb{ ext == "glb" || ext == "GLB" };

				const char* json_text{ nullptr };
				size_t json_size{ 0 };

				if (is_glb)
				{
					if (file_bytes.size() < 20) { out_error = skeletal_error_code::gltf_parse; return false; }
					u32 magic{ 0 }, version{ 0 }, total{ 0 };
					std::memcpy(&magic, file_bytes.data(), 4);
					std::memcpy(&version, file_bytes.data() + 4, 4);
					std::memcpy(&total, file_bytes.data() + 8, 4);
					if (magic != GLB_MAGIC || version != 2) { out_error = skeletal_error_code::gltf_parse; return false; }

					size_t pos{ 12 };
					while (pos + 8 <= file_bytes.size() && pos + 8 <= total)
					{
						u32 len{ 0 }, type{ 0 };
						std::memcpy(&len, file_bytes.data() + pos, 4);
						std::memcpy(&type, file_bytes.data() + pos + 4, 4);
						pos += 8;
						if (pos + len > file_bytes.size()) break;
						if (type == CHUNK_TYPE_JSON && !json_text)
						{
							json_text = reinterpret_cast<const char*>(file_bytes.data() + pos);
							json_size = len;
						}
						else if (type == CHUNK_TYPE_BIN && bin_chunk.empty())
						{
							bin_chunk.assign(file_bytes.begin() + pos, file_bytes.begin() + pos + len);
						}
						pos = (pos + len + 3) & ~size_t(3);
					}
					if (!json_text) { out_error = skeletal_error_code::gltf_parse; return false; }
				}
				else
				{
					json_text = reinterpret_cast<const char*>(file_bytes.data());
					json_size = file_bytes.size();
				}

				json = pfx::json::parse(json_text, json_size);
				if (!json.ok || !json.root)
				{
					out_error = skeletal_error_code::gltf_parse;
					return false;
				}
				if (array_count(*json.root, "extensionsRequired") > 0)
				{
					out_error = skeletal_error_code::unsupported_extension;
					return false;
				}
				buffers.resize(array_count(*json.root, "buffers"));
				buffer_resolved.assign(buffers.size(), false);
				return true;
			}

			bool resolve_buffer(u32 index)
			{
				if (index >= buffers.size()) return false;
				if (buffer_resolved[index]) return true;
				const pfx::json::value* buf{ array_elem(*json.root, "buffers", index) };
				if (!buf) return false;
				const pfx::json::value* uri{ obj_at(*buf, "uri") };
				if (!uri || !uri->is_string())
				{
					if (index == 0 && !bin_chunk.empty())
					{
						buffers[index] = bin_chunk;
						buffer_resolved[index] = true;
						return true;
					}
					return false;
				}
				const std::string& u{ uri->as_string() };
				if (u.compare(0, 5, "data:") == 0)
				{
					const size_t comma{ u.find(',') };
					if (comma == std::string::npos) return false;
					std::vector<u8> decoded;
					if (!base64_decode(u.substr(comma + 1), decoded)) return false;
					buffers[index] = std::move(decoded);
					buffer_resolved[index] = true;
					return true;
				}
				std::string path{ source_dir };
				path.append(u);
				if (!read_file_bytes(path, buffers[index])) return false;
				buffer_resolved[index] = true;
				return true;
			}

			bool build_accessor(u32 index, u32 expect_ncomp, bool allow_normalized, accessor_reader& out)
			{
				const pfx::json::value* acc{ array_elem(*json.root, "accessors", index) };
				if (!acc) return false;
				if (obj_at(*acc, "sparse")) return false;

				const u32 view_index{ get_u32(*acc, "bufferView", u32_invalid_id) };
				if (view_index == u32_invalid_id) return false;
				const pfx::json::value* view{ array_elem(*json.root, "bufferViews", view_index) };
				if (!view) return false;
				const u32 buf_index{ get_u32(*view, "buffer", u32_invalid_id) };
				if (buf_index == u32_invalid_id || !resolve_buffer(buf_index)) return false;

				const u32 ctype{ get_u32(*acc, "componentType", 0) };
				const pfx::json::value* type{ obj_at(*acc, "type") };
				const u32 ncomp{ type && type->is_string() ? components_per_element(type->as_string().c_str()) : 0 };
				const u32 csize{ component_size(ctype) };
				if (!csize || !ncomp) return false;
				if (expect_ncomp && ncomp != expect_ncomp) return false;
				const bool normalized{ get_u32(*acc, "normalized", 0) != 0 };
				if (normalized && !allow_normalized) return false;

				const u64 acc_offset{ get_u32(*acc, "byteOffset", 0) };
				const u64 view_offset{ get_u32(*view, "byteOffset", 0) };
				const u64 elem_size{ (u64)ncomp * csize };
				u64 stride{ elem_size };
				if (ncomp > 1)
				{
					const u64 view_stride{ get_u32(*view, "byteStride", 0) };
					if (view_stride)
					{
						if (view_stride < elem_size) return false;
						stride = view_stride;
					}
				}
				const u64 count{ get_u32(*acc, "count", 0) };
				if (count == 0) return false;
				const std::vector<u8>& payload{ buffers[buf_index] };
				const u64 start{ view_offset + acc_offset };
				const u64 needed{ start + (count - 1) * stride + elem_size };
				if (needed > payload.size()) return false;

				out.base = payload.data() + start;
				out.count = (size_t)count;
				out.stride = (u32)stride;
				out.ncomp = ncomp;
				out.ctype = ctype;
				out.normalized = normalized;
				return true;
			}

			// Node TRS（matrix 形式分解；缺省 = identity）。
			void node_trs(const pfx::json::value& node, math::v3& t, math::v4& q, math::v3& s) const
			{
				t = math::v3{ 0.f, 0.f, 0.f };
				q = math::v4{ 0.f, 0.f, 0.f, 1.f };
				s = math::v3{ 1.f, 1.f, 1.f };

				if (const pfx::json::value* mat{ obj_at(node, "matrix") };
					mat && mat->is_array() && mat->array_size() == 16)
				{
					skl_mat4 m{};
					for (u32 i{ 0 }; i < 16; ++i)
					{
						const pfx::json::value* e{ mat->array_at(i) };
						m.m[i] = (e && e->is_number()) ? e->as_f32() : 0.f;
					}
					skeletal_math::to_trs(m, t, q, s);
					return;
				}
				if (const pfx::json::value* sv{ array_member(node, "scale") };
					sv && sv->is_array() && sv->array_size() == 3)
				{
					f32 sc[3]{ 1.f, 1.f, 1.f };
					for (u32 c{ 0 }; c < 3; ++c)
					{
						const pfx::json::value* e{ sv->array_at(c) };
						sc[c] = (e && e->is_number()) ? e->as_f32() : 1.f;
					}
					s = math::v3{ sc[0], sc[1], sc[2] };
				}
				if (const pfx::json::value* qv{ array_member(node, "rotation") };
					qv && qv->is_array() && qv->array_size() == 4)
				{
					f32 qc[4]{};
					for (u32 c{ 0 }; c < 4; ++c)
					{
						const pfx::json::value* e{ qv->array_at(c) };
						qc[c] = (e && e->is_number()) ? e->as_f32() : 0.f;
					}
					q = skeletal_math::quat_normalize(skeletal_math::make_v4(qc));
				}
				if (const pfx::json::value* tv{ array_member(node, "translation") };
					tv && tv->is_array() && tv->array_size() == 3)
				{
					f32 tc[3]{};
					for (u32 c{ 0 }; c < 3; ++c)
					{
						const pfx::json::value* e{ tv->array_at(c) };
						tc[c] = (e && e->is_number()) ? e->as_f32() : 0.f;
					}
					t = math::v3{ tc[0], tc[1], tc[2] };
				}
			}

			// 节点父表（无环与越界在调用方处理）。
			void build_parent_map(std::vector<s32>& parent_of_node) const
			{
				const u32 node_count{ array_count(*json.root, "nodes") };
				parent_of_node.assign(node_count, -1);
				for (u32 i{ 0 }; i < node_count; ++i)
				{
					const pfx::json::value* node{ array_elem(*json.root, "nodes", i) };
					if (!node) continue;
					const u32 child_count{ array_count(*node, "children") };
					for (u32 c{ 0 }; c < child_count; ++c)
					{
						const pfx::json::value* child{ array_elem(*node, "children", c) };
						if (child && child->is_number() && child->as_u32() < node_count)
						{
							parent_of_node[child->as_u32()] = (s32)i;
						}
					}
				}
			}
		};

		// 单关节轨道转储辅助：读取 sampler 并转成 import_anim_track。
		bool read_track(skeletal_parse& p, const pfx::json::value& animation, u32 sampler_idx,
			u32 joint_index, u32 target,
			import_anim_track& out_track, u32& out_error, char* out_location, size_t location_size)
		{
			const pfx::json::value* sampler{ p.array_elem(animation, "samplers", sampler_idx) };
			if (!sampler)
			{
				out_error = skeletal_error_code::accessor_invalid;
				std::snprintf(out_location, location_size, "animation sampler %u (joint '%s')", sampler_idx, "?");
				return false;
			}
			const u32 input_acc{ p.get_u32(*sampler, "input", u32_invalid_id) };
			const u32 output_acc{ p.get_u32(*sampler, "output", u32_invalid_id) };
			const std::string interp_str{ p.get_string(*sampler, "interpolation") };

			accessor_reader times_a, values_a;
			if (input_acc == u32_invalid_id || !p.build_accessor(input_acc, 1, false, times_a))
			{
				out_error = skeletal_error_code::accessor_invalid;
				std::snprintf(out_location, location_size, "animation sampler %u input", sampler_idx);
				return false;
			}
			// CUBICSPLINE 输出按每键三段（in-tangent/value/out-tangent）存放；
			// S1 冻结：取每键第 2 段作线性关键帧，报告中说明降级。
			const bool cubic{ interp_str == "CUBICSPLINE" };
			const u32 ncomp{ anim_track_components(target) };
			if (output_acc == u32_invalid_id || !p.build_accessor(output_acc, cubic ? ncomp : ncomp, true, values_a))
			{
				out_error = skeletal_error_code::accessor_invalid;
				std::snprintf(out_location, location_size, "animation sampler %u output", sampler_idx);
				return false;
			}
			const size_t key_count{ times_a.count };
			if (cubic)
			{
				if (values_a.count < key_count * 3)
				{
					out_error = skeletal_error_code::accessor_invalid;
					std::snprintf(out_location, location_size, "animation sampler %u output (cubic)", sampler_idx);
					return false;
				}
			}
			else if (values_a.count != key_count)
			{
				out_error = skeletal_error_code::accessor_invalid;
				std::snprintf(out_location, location_size, "animation sampler %u output count", sampler_idx);
				return false;
			}
			if (key_count == 0)
			{
				out_error = skeletal_error_code::empty_animation;
				std::snprintf(out_location, location_size, "animation sampler %u", sampler_idx);
				return false;
			}

			out_track.joint = joint_index;
			out_track.target = target;
			if (interp_str == "STEP")
			{
				out_track.interpolation = anim_interp_step;
			}
			else if (cubic)
			{
				// 冻结降级（契约 §1）：CUBICSPLINE → 相邻关键帧线性。
				out_track.interpolation = anim_interp_linear;
				std::cerr << "GltfSkeletal: CUBICSPLINE sampler " << sampler_idx
						  << " flattened to linear between key values (S1 冻结降级)\n";
			}
			else
			{
				out_track.interpolation = anim_interp_linear;
			}

			const u64 value_stride{ cubic ? 3u : 1u };
			for (size_t k{ 0 }; k < key_count; ++k)
			{
				f32 t{ accessor_comp(times_a, k, 0) };
				if (!std::isfinite(t))
				{
					out_error = skeletal_error_code::accessor_invalid;
					std::snprintf(out_location, location_size, "animation sampler %u time[%zu]", sampler_idx, k);
					return false;
				}
				out_track.times.emplace_back(t);
				const size_t vk{ k * value_stride };
				for (u32 c{ 0 }; c < ncomp; ++c)
				{
					out_track.values.emplace_back(accessor_comp(values_a, vk, c));
				}
			}
			// 严格升序约束（glTF 不保证单调；非单调键做稳定排序去重）
			for (size_t k{ 1 }; k < out_track.times.size(); ++k)
			{
				if (out_track.times[k] < out_track.times[k - 1])
				{
					// 简单插入排序（键数通常很小，确定性优先）
					for (size_t i{ k }; i > 0 && out_track.times[i] < out_track.times[i - 1]; --i)
					{
						std::swap(out_track.times[i], out_track.times[i - 1]);
						for (u32 c{ 0 }; c < ncomp; ++c)
						{
							std::swap(out_track.values[i * ncomp + c], out_track.values[(i - 1) * ncomp + c]);
						}
					}
				}
			}
			return true;
		}
	} // anonymous namespace

	EDITOR_INTERFACE void ImportGltfSkeletal(const char* file, skeletal_import_result* out,
		progression::progress_callback callback)
	{
		assert(file && out);
		*out = skeletal_import_result{};

		// ---------------------------------------------------------------------------
		// 1) 自持解析（结构错误在此拦截，给出结构化错误码）
		// ---------------------------------------------------------------------------
		skeletal_parse p;
		u32 parse_error{ 0 };
		if (!p.load(file, parse_error))
		{
			skeletal_import_result_set_error(*out, parse_error, file,
				parse_error == skeletal_error_code::unsupported_extension
					? "unsupported required extension (see log)"
					: "glTF JSON/GLB parse failed (see log)");
			return;
		}

		// ---------------------------------------------------------------------------
		// 2) 骨架关节集合：skin[0].joints 定义骨架顺序；后续 skin 的节点并集追加
		// ---------------------------------------------------------------------------
		const u32 skin_total{ p.array_count(*p.json.root, "skins") };
		if (skin_total == 0)
		{
			skeletal_import_result_set_error(*out, skeletal_error_code::no_skeleton, file,
				"file contains no skins — use the static import path instead");
			return;
		}

		const u32 node_count{ p.array_count(*p.json.root, "nodes") };
		std::vector<s32> parent_of_node;
		p.build_parent_map(parent_of_node);

		// node index → skeleton joint index
		std::unordered_map<u32, u32> node_to_joint;
		import_skeleton skeleton;

		// 先收集所有 skin 的 joints（顺序：skin0 优先，后续 skin 追加新节点）
		std::vector<std::vector<u32>> skin_joint_nodes(skin_total);
		for (u32 si{ 0 }; si < skin_total; ++si)
		{
			const pfx::json::value* skin{ p.array_elem(*p.json.root, "skins", si) };
			if (!skin)
			{
				skeletal_import_result_set_error(*out, skeletal_error_code::accessor_invalid, file, "skin out of range");
				return;
			}
			const u32 joint_count{ p.array_count(*skin, "joints") };
			if (joint_count == 0)
			{
				skeletal_import_result_set_error(*out, skeletal_error_code::no_skeleton, file,
					"skin has an empty joints list");
				return;
			}
			skin_joint_nodes[si].reserve(joint_count);
			for (u32 j{ 0 }; j < joint_count; ++j)
			{
				const pfx::json::value* jv{ p.array_elem(*skin, "joints", j) };
				if (!jv || !jv->is_number())
				{
					skeletal_import_result_set_error(*out, skeletal_error_code::accessor_invalid, file, "skin joint entry");
					return;
				}
				skin_joint_nodes[si].emplace_back(jv->as_u32());
			}
		}

		// 骨架构建 + 每个 skin 的 local→skeleton 映射
		std::vector<std::vector<u32>> skin_joint_map(skin_total);	// skin 局部关节序 → 骨架关节序
		{
			std::vector<u32> pending_parent_nodes;
			const auto add_joint = [&](u32 node_idx)
			{
				const auto& node{ *p.array_elem(*p.json.root, "nodes", node_idx) };
				import_joint joint{};
				joint.name = p.get_string(node, "name");
				if (joint.name.empty()) joint.name = "joint_" + std::to_string(node_idx);
				p.node_trs(node, joint.bind_translation, joint.bind_rotation, joint.bind_scale);
				const u32 index{ (u32)skeleton.joints.size() };
				node_to_joint.emplace(node_idx, index);
				skeleton.joints.emplace_back(std::move(joint));
				pending_parent_nodes.emplace_back(node_idx);
				return index;
			};
			for (u32 si{ 0 }; si < skin_total; ++si)
			{
				skin_joint_map[si].reserve(skin_joint_nodes[si].size());
				for (u32 node_idx : skin_joint_nodes[si])
				{
					if (node_idx >= node_count)
					{
						char loc[256];
						std::snprintf(loc, sizeof(loc), "skin %u joint node %u", si, node_idx);
						skeletal_import_result_set_error(*out, skeletal_error_code::joint_index_out_of_range, loc,
							"joint node index out of range");
						return;
					}
					auto it{ node_to_joint.find(node_idx) };
					const u32 joint_idx{ it == node_to_joint.end() ? add_joint(node_idx) : it->second };
					skin_joint_map[si].emplace_back(joint_idx);
				}
			}

			// Append unweighted ancestors after the skin joints, keeping all weight
			// indices stable. These nodes participate in FK and can have animation.
			for (u32 joint_idx{ 0 }; joint_idx < pending_parent_nodes.size(); ++joint_idx)
			{
				const s32 parent_node{ parent_of_node[pending_parent_nodes[joint_idx]] };
				if (parent_node < 0) continue;
				const auto it{ node_to_joint.find((u32)parent_node) };
				const u32 parent_joint{ it == node_to_joint.end() ? add_joint((u32)parent_node) : it->second };
				skeleton.joints[joint_idx].parent = parent_joint;
			}
			// 环检测（A02 边界：非法循环父链）
			for (u32 j{ 0 }; j < skeleton.joints.size(); ++j)
			{
				u32 hop{ skeleton.joints[j].parent };
				u32 depth{ 0 };
				while (hop != u32_invalid_id && depth <= skeleton.joints.size())
				{
					hop = skeleton.joints[hop].parent;
					++depth;
				}
				if (depth > skeleton.joints.size())
				{
					char loc[256];
					std::snprintf(loc, sizeof(loc), "joint '%s'", skeleton.joints[j].name.c_str());
					skeletal_import_result_set_error(*out, skeletal_error_code::joint_index_out_of_range, loc,
						"cyclic parent chain in skeleton");
					return;
				}
			}
		}

		// ---------------------------------------------------------------------------
		// 3) inverseBindMatrices（必需，契约 §1）
		// ---------------------------------------------------------------------------
		{
			const pfx::json::value* skin0{ p.array_elem(*p.json.root, "skins", 0) };
			const u32 ibm_acc{ p.get_u32(*skin0, "inverseBindMatrices", u32_invalid_id) };
			if (ibm_acc == u32_invalid_id)
			{
				skeletal_import_result_set_error(*out, skeletal_error_code::inverse_bind_invalid, file,
					"skin[0].inverseBindMatrices missing");
				return;
			}
			accessor_reader ibm_a;
		if (!p.build_accessor(ibm_acc, 16, false, ibm_a) || ibm_a.count < skin_joint_nodes[0].size())
			{
				skeletal_import_result_set_error(*out, skeletal_error_code::inverse_bind_invalid, file,
					"inverseBindMatrices accessor invalid or short");
				return;
			}
			// glTF 的 joints[] 顺序对应 IBM 行序；按骨架关节序回填（单 skin 恒等）
			std::vector<skl_mat4> ibm_skin_order(skin_joint_nodes[0].size());
			for (u32 j{ 0 }; j < ibm_skin_order.size(); ++j)
			{
				for (u32 c{ 0 }; c < 16; ++c)
				{
					ibm_skin_order[j].m[c] = accessor_comp(ibm_a, j, c);
				}
			}
			for (u32 j{ 0 }; j < skin_joint_nodes[0].size(); ++j)
			{
				const u32 skeleton_joint{ skin_joint_map[0][j] };
				skeleton.joints[skeleton_joint].inverse_bind = ibm_skin_order[j];
				skl_mat4 inv_check{};
				if (!skeletal_math::invert(ibm_skin_order[j], inv_check))
				{
					char loc[256];
					std::snprintf(loc, sizeof(loc), "joint '%s'", skeleton.joints[skeleton_joint].name.c_str());
					skeletal_import_result_set_error(*out, skeletal_error_code::inverse_bind_invalid, loc,
						"inverse bind matrix is singular");
					return;
				}
			}
			// 后续 skin 的 IBM 亦按各自 joints 序回填（S1 常见单 skin；多 skin 时
			// 各自必须自带 inverseBindMatrices，否则 inverse_bind_invalid）
			for (u32 si{ 1 }; si < skin_total; ++si)
			{
				const pfx::json::value* skin{ p.array_elem(*p.json.root, "skins", si) };
				const u32 acc{ p.get_u32(*skin, "inverseBindMatrices", u32_invalid_id) };
				if (acc == u32_invalid_id)
				{
					char loc[256];
					std::snprintf(loc, sizeof(loc), "skin %u", si);
					skeletal_import_result_set_error(*out, skeletal_error_code::inverse_bind_invalid, loc,
						"inverseBindMatrices missing");
					return;
				}
				accessor_reader a;
				if (!p.build_accessor(acc, 16, false, a) || a.count < skin_joint_nodes[si].size())
				{
					char loc[256];
					std::snprintf(loc, sizeof(loc), "skin %u", si);
					skeletal_import_result_set_error(*out, skeletal_error_code::inverse_bind_invalid, loc,
						"inverseBindMatrices accessor invalid or short");
					return;
				}
				for (u32 j{ 0 }; j < skin_joint_nodes[si].size(); ++j)
				{
					skl_mat4 m{};
					for (u32 c{ 0 }; c < 16; ++c) m.m[c] = accessor_comp(a, j, c);
					skl_mat4 inv_check{};
					if (!skeletal_math::invert(m, inv_check))
					{
						char loc[256];
						std::snprintf(loc, sizeof(loc), "skin %u joint %u", si, j);
						skeletal_import_result_set_error(*out, skeletal_error_code::inverse_bind_invalid, loc,
							"inverse bind matrix is singular");
						return;
					}
					skeleton.joints[skin_joint_map[si][j]].inverse_bind = m;
				}
			}
		}

		// ---------------------------------------------------------------------------
		// 4) 动画：channels 只收关节节点轨道；其他节点轨道跳过并记录
		// ---------------------------------------------------------------------------
		const u32 animation_total{ p.array_count(*p.json.root, "animations") };
		for (u32 ai{ 0 }; ai < animation_total; ++ai)
		{
			const pfx::json::value* anim{ p.array_elem(*p.json.root, "animations", ai) };
			if (!anim) continue;
			import_animation clip{};
			clip.name = p.get_string(*anim, "name");
			if (clip.name.empty()) clip.name = "clip_" + std::to_string(ai);

			const u32 channel_count{ p.array_count(*anim, "channels") };
			if (channel_count == 0)
			{
				char loc[256];
				std::snprintf(loc, sizeof(loc), "animation %u ('%s')", ai, clip.name.c_str());
				skeletal_import_result_set_error(*out, skeletal_error_code::empty_animation, loc,
					"animation has no channels");
				return;
			}
			f32 duration{ 0.f };
			for (u32 ci{ 0 }; ci < channel_count; ++ci)
			{
				const pfx::json::value* channel{ p.array_elem(*anim, "channels", ci) };
				if (!channel) continue;
				const pfx::json::value* target{ p.obj_at(*channel, "target") };
				if (!target) continue;
				const u32 node_idx{ p.get_u32(*target, "node", u32_invalid_id) };
				auto node_it{ node_to_joint.find(node_idx) };
				if (node_it == node_to_joint.end())
				{
					std::cerr << "GltfSkeletal: animation '" << clip.name << "' channel " << ci
							  << " targets a non-joint node — skipped\n";
					continue;
				}
				const pfx::json::value* path{ p.obj_at(*target, "path") };
				if (!path || !path->is_string()) continue;
				const std::string path_str{ path->as_string() };
				u32 target_id{ u32_invalid_id };
				if (path_str == "translation") target_id = anim_target_translation;
				else if (path_str == "rotation") target_id = anim_target_rotation;
				else if (path_str == "scale") target_id = anim_target_scale;
				else
				{
					std::cerr << "GltfSkeletal: animation '" << clip.name << "' channel " << ci
							  << " path '" << path_str << "' unsupported — skipped\n";
					continue;
				}
				const u32 sampler_idx{ p.get_u32(*channel, "sampler", u32_invalid_id) };
				import_anim_track track{};
				char loc[256];
				if (!read_track(p, *anim, sampler_idx, node_it->second, target_id, track,
					out->error.code, loc, sizeof(loc)))
				{
					skeletal_import_result_set_error(*out, out->error.code ? out->error.code
						: skeletal_error_code::accessor_invalid, loc, "animation track invalid (see log)");
					return;
				}
				duration = duration > track.times.back() ? duration : track.times.back();
				clip.tracks.emplace_back(std::move(track));
			}
			if (clip.tracks.empty())
			{
				char loc[256];
				std::snprintf(loc, sizeof(loc), "animation %u ('%s')", ai, clip.name.c_str());
				skeletal_import_result_set_error(*out, skeletal_error_code::empty_animation, loc,
					"animation has no joint channels");
				return;
			}
			clip.duration = duration;
			skeleton.animations.emplace_back(std::move(clip));
		}

		// ---------------------------------------------------------------------------
		// 5) 网格部分：复用 gltf_context（import_skin=true 填权重表），静态管线 cook
		// ---------------------------------------------------------------------------
		scene scene{};
		scene_data data{};
		data.settings = geometry_import_settings{
			178.f,	// smoothing_angle（CookMesh 短形默认）
			1, 1,	// calculate_normals / calculate_tangents
			0,		// reverse_handedness
			0,		// import_embedded_textures
			1,		// import_animations（语义旗标：本次导入带动画）
			0		// coalesce_meshes（蒙皮互斥，契约 §2.1）
		};
		progression progression{ callback };
		u32 mesh_skin_error{ 0 };
		{
			gltf_context ctx{ file, &scene, &data, &progression, true };
			ctx.get_scene();
			mesh_skin_error = ctx.skin_error_code();	// 蒙皮数据校验失败的结构化码
		}
		if (scene.lod_groups.empty())
		{
			skeletal_import_result_set_error(*out,
				mesh_skin_error ? mesh_skin_error : skeletal_error_code::no_skeleton,
				file,
				mesh_skin_error ? "skinned mesh data rejected (see log)"
					: "no skinned mesh imported from the file (see log)");
			return;
		}

		process_scene(scene, data.settings, &progression);
		pack_data(scene, data);
		if (!data.buffer || data.buffer_size == 0)
		{
			skeletal_import_result_set_error(*out, skeletal_error_code::unsupported_feature, file,
				"mesh cook produced an empty blob");
			return;
		}

		// ---------------------------------------------------------------------------
		// 6) skin 权重表：从 cooked mesh 顶点（f32 原精度）读回，重映射到骨架关节序
		// ---------------------------------------------------------------------------
		// node(mesh,skin) 关联：收集引用了 skin 的 glTF mesh 名
		std::unordered_map<std::string, u32> mesh_name_to_skin;
		for (u32 ni{ 0 }; ni < node_count; ++ni)
		{
			const pfx::json::value* node{ p.array_elem(*p.json.root, "nodes", ni) };
			if (!node) continue;
			const u32 skin_idx{ p.get_u32(*node, "skin", u32_invalid_id) };
			if (skin_idx == u32_invalid_id || skin_idx >= skin_total) continue;
			const u32 mesh_idx{ p.get_u32(*node, "mesh", u32_invalid_id) };
			const pfx::json::value* gm{ mesh_idx != u32_invalid_id
				? p.array_elem(*p.json.root, "meshes", mesh_idx) : nullptr };
			std::string mesh_name{ gm ? p.get_string(*gm, "name") : std::string{} };
			if (mesh_name.empty()) mesh_name = "mesh_" + std::to_string(ni);
			auto it{ mesh_name_to_skin.find(mesh_name) };
			if (it != mesh_name_to_skin.end() && it->second != skin_idx)
			{
				char loc[256];
				std::snprintf(loc, sizeof(loc), "mesh '%s'", mesh_name.c_str());
				skeletal_import_result_set_error(*out, skeletal_error_code::mesh_name_collision, loc,
					"mesh name is referenced by nodes with different skins");
				return;
			}
			mesh_name_to_skin.emplace(mesh_name, skin_idx);
		}

		skeleton.skins.resize(skin_total);
		for (auto& kv : mesh_name_to_skin)
		{
			skeleton.skins[kv.second].mesh_name = kv.first;
		}

		for (auto& lod : scene.lod_groups)
		{
			for (mesh& m : lod.meshes)
			{
				if (m.lod_id != 0) continue;	// 契约：权重只挂在 lod 0 基础网格
				auto skin_it{ mesh_name_to_skin.find(m.name) };
				if (skin_it == mesh_name_to_skin.end()) continue;
				const u32 skin_idx{ skin_it->second };
				import_skin& skin{ skeleton.skins[skin_idx] };

				if (!skin.mesh_name.empty() && skin.vertex_count != 0)
				{
					// 同名双 mesh（不同 lod 已跳过；同 lod 重名）
					char loc[256];
					std::snprintf(loc, sizeof(loc), "mesh '%s'", m.name.c_str());
					skeletal_import_result_set_error(*out, skeletal_error_code::mesh_name_collision, loc,
						"duplicate base-lod mesh name for a skinned mesh");
					return;
				}
				skin.mesh_name = m.name;

				const std::vector<u32>& joint_map{ skin_joint_map[skin_idx] };
				skin.vertices.resize(m.vertices.size());
				skin.vertex_count = (u32)m.vertices.size();
				for (u32 vi{ 0 }; vi < m.vertices.size(); ++vi)
				{
					const vertex& v{ m.vertices[vi] };
					import_skin_vertex sv{};
					f32 sum{ 0.f };
					for (u32 c{ 0 }; c < 4; ++c)
					{
						const u32 local_joint{ skeletal_math::joint_at(v.joint_indices, c) };
						const f32 w{ skeletal_math::weight_at(v.joint_weights, c) };
						if (local_joint != u32_invalid_id && local_joint != 0xFFFFFFFFu)
						{
							if (local_joint >= joint_map.size())
							{
								char loc[256];
								std::snprintf(loc, sizeof(loc), "mesh '%s' vertex %u", m.name.c_str(), vi);
								skeletal_import_result_set_error(*out,
									skeletal_error_code::joint_index_out_of_range, loc,
									"skinned vertex references a joint outside the skin");
								return;
							}
							sv.joints[c] = (u16)joint_map[local_joint];
							sv.weights[c] = w;
							sum += w;
						}
					}
					if (!std::isfinite(sum) || sum <= 1e-8f)
					{
						char loc[256];
						std::snprintf(loc, sizeof(loc), "mesh '%s' vertex %u", m.name.c_str(), vi);
						skeletal_import_result_set_error(*out, skeletal_error_code::weights_invalid, loc,
							"cooked vertex has invalid skin weights");
						return;
					}
					skin.vertices[vi] = sv;
				}
			}
		}
		for (u32 si{ 0 }; si < skin_total; ++si)
		{
			if (skeleton.skins[si].mesh_name.empty())
			{
				char loc[256];
				std::snprintf(loc, sizeof(loc), "skin %u", si);
				skeletal_import_result_set_error(*out, skeletal_error_code::no_skeleton, loc,
					"skin is not referenced by any mesh node (no weights emitted)");
				return;
			}
		}

		// ---------------------------------------------------------------------------
		// 7) 序列化产物
		// ---------------------------------------------------------------------------
		utl::vector<u8> skeleton_blob;
		utl::vector<u8> animations_blob;
		write_skeleton_blob(skeleton, skeleton_blob);
		write_animations_blob(skeleton.animations, animations_blob);

		out->mesh_blob = data.buffer;			// 所有权移交 result（分配器同源）
		out->mesh_blob_size = data.buffer_size;
		data.buffer = nullptr;					// 防止 result error 路径双重释放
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
	}
} // prism::tools
