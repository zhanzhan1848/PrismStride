#include "Transform.h"
#include "Entity.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

namespace prism::transform {

	namespace {

		utl::vector<math::m4x4>		to_world;
		utl::vector<math::m4x4>		inv_world;
		utl::vector<math::v4>		rotations;
		utl::vector<math::v3>		positions;
		utl::vector<math::v3>		orientations;
		utl::vector<math::v3>		scales;
		utl::vector<u8>				has_transform;
		utl::vector<u8>				changes_from_previous_frame;
		u8							read_write_flag;

		// Edges exist only for explicitly parent-relative transforms. Entity indices
		// are removed from both maps before their ECS slot can be reused.
		std::unordered_map<u32, u32> parents;
		std::unordered_map<u32, std::vector<u32>> children;
		struct affine_basis { math::m4x4 matrix, inverse; };
		// Keeping world space on reparent may require shear. Retain the exact
		// local basis until an explicit rotation or scale edit replaces it.
		std::unordered_map<u32, affine_basis> retained_basis;

		math::m4x4 multiply(const math::m4x4& a, const math::m4x4& b)
		{
			math::m4x4 result{};
			for (u32 c = 0; c < 4; ++c) for (u32 r = 0; r < 4; ++r) {
				f32 sum{};
				for (u32 k = 0; k < 4; ++k) sum += math::elem(a,k,r) * math::elem(b,c,k);
				math::set_elem(result,c,r,sum);
			}
			return result;
		}

		math::m4x4 linear_part(math::m4x4 m) {
			math::set_column(m, 3, math::v4{0,0,0,1});
			return m;
		}
		math::v4 quat_product(math::v4 a, math::v4 b) {
			return math::v4{a.w*b.x+a.x*b.w+a.y*b.z-a.z*b.y, a.w*b.y-a.x*b.z+a.y*b.w+a.z*b.x,
			                a.w*b.z+a.x*b.y-a.y*b.x+a.z*b.w, a.w*b.w-a.x*b.x-a.y*b.y-a.z*b.z};
		}
		math::v4 conjugate(math::v4 q) { return math::v4{-q.x,-q.y,-q.z,q.w}; }
		math::v3 rotated(math::v4 q, math::v3 v) {
			return math::xyz(quat_product(quat_product(q,math::make_v4(v,0)),conjugate(q)));
		}
		bool invertible(u32 index) {
			const auto& p = to_world[index];
			auto a = math::column(p,0), b = math::column(p,1), c = math::column(p,2);
			const auto det = a.x*(b.y*c.z-b.z*c.y)-b.x*(a.y*c.z-a.z*c.y)+c.x*(a.y*b.z-a.z*b.y);
			return std::isfinite(det) && std::abs(det) > 1e-12f;
		}
		math::v4 world_rotation(u32 i) {
			auto q = rotations[i];
			for (auto it = parents.find(i); it != parents.end(); it = parents.find(it->second))
				q = quat_product(rotations[it->second], q);
			return q;
		}
		math::v3 relative_position(u32 parent, math::v3 world) {
			const auto t = math::column(to_world[parent],3);
			math::v3 out{};
			for (u32 r=0; r<3; ++r)
				math::set_component(out,r,math::elem(inv_world[parent],0,r)*(world.x-t.x)
					+math::elem(inv_world[parent],1,r)*(world.y-t.y)+math::elem(inv_world[parent],2,r)*(world.z-t.z));
			return out;
		}
		void begin_transform_writes()
		{
			if (read_write_flag) {
				memset(changes_from_previous_frame.data(), 0, changes_from_previous_frame.size());
				read_write_flag = 0;
			}
		}

		void invalidate_children(u32 index, pose_observer on_changed = nullptr)
		{
			auto first = children.find(index);
			if (first == children.end()) return;
			std::vector<u32> pending(first->second);
			while (!pending.empty()) {
				const auto child = pending.back();
				pending.pop_back();
				has_transform[child] = 0;
				changes_from_previous_frame[child] |= component_flags::all;
				if (on_changed) on_changed(child);
				auto next = children.find(child);
				if (next != children.end()) pending.insert(pending.end(),next->second.begin(),next->second.end());
			}
		}

		void build_world_matrix(id::id_type index)
		{
			assert(rotations.size() >= index);
			assert(positions.size() >= index);
			assert(scales.size() >= index);
#if defined(PRIMAL_MATH_BACKEND_SIMD)
			using namespace simd;
			// 构建四元数 (w, x, y, z)
			simd::quatf r = simd_quaternion(rotations[index].x, rotations[index].y, rotations[index].z, rotations[index].w);
			math::v3 t = positions[index];
			math::v3 s = scales[index];

			// 从四元数创建旋转矩阵
			simd::float3x3 rotation_matrix = simd_matrix3x3(r);

			// 应用缩放
			simd::float3x3 scale_matrix = simd_matrix(
				simd_make_float3(s.x, 0.0f, 0.0f),
				simd_make_float3(0.0f, s.y, 0.0f),
				simd_make_float3(0.0f, 0.0f, s.z)
			);

			simd::float3x3 rs_matrix = simd_mul(rotation_matrix, scale_matrix);

			// 构建4x4变换矩阵
			simd::float4x4 world = simd_matrix(
				simd_make_float4(rs_matrix.columns[0].x, rs_matrix.columns[0].y, rs_matrix.columns[0].z, 0.0f),
				simd_make_float4(rs_matrix.columns[1].x, rs_matrix.columns[1].y, rs_matrix.columns[1].z, 0.0f),
				simd_make_float4(rs_matrix.columns[2].x, rs_matrix.columns[2].y, rs_matrix.columns[2].z, 0.0f),
				simd_make_float4(t.x, t.y, t.z, 1.0f)
			);

			to_world[index] = world;

			// 计算逆矩阵
			simd::float4x4 world_for_inverse = world;
			world_for_inverse.columns[3] = simd_make_float4(0.0f, 0.0f, 0.0f, 1.0f);
			simd::float4x4 inverse_world = simd_inverse(world_for_inverse);
			inv_world[index] = inverse_world;
#elif defined(PRIMAL_MATH_BACKEND_DIRECTXMATH)
			// DirectXMath：XMMatrixAffineTransformation(S, 原点=0, Q, T) 在行向量
			// 约定下构建 T*R*S，其行 i == 引擎列 i，与 simd/可移植分支的
			// world.columns[i] = R_col_i * s_i 逐元素一致（四元数 (x,y,z,w) 同约定）。
			// 逆矩阵与 simd 分支同语义：清零平移（DXM 底行 = 引擎列 3）后对线性
			// 部分 R*S 求逆。注意可移植分支的逆矩阵含 -(R^T·t)/s 平移项，与本
			// 分支不同——这是既有分支间分歧（simd 与本分支一致）。
			// NOTE: (F. Luna) Intro to DirectX 12, section 8.2.2
			{
				using namespace DirectX;
				XMVECTOR r{ XMLoadFloat4(&rotations[index]) };
				XMVECTOR t{ XMLoadFloat3(&positions[index]) };
				XMVECTOR s{ XMLoadFloat3(&scales[index]) };

				XMMATRIX world{ XMMatrixAffineTransformation(s, XMQuaternionIdentity(), r, t) };
				XMStoreFloat4x4(&to_world[index], world);

				world.r[3] = XMVectorSet(0.f, 0.f, 0.f, 1.f);
				XMVECTOR det;
				XMMATRIX inverse_world{ XMMatrixInverse(&det, world) };
				XMStoreFloat4x4(&inv_world[index], inverse_world);
			}
#else
			// Portable fallback — also used by Emscripten/WASM (neither _WIN32
			// nor __APPLE__ matches). Builds world = T*R*S and computes the
			// affine inverse analytically as S^-1 * R^T * T^-1. Without this
			// branch the function body is empty on WASM — UB for a non-void
			// function, manifests as `unreachable` trap at runtime.
			{
				const math::v4 q = rotations[index];
				const math::v3 t = positions[index];
				const math::v3 s = scales[index];

				// Quaternion-to-rotation (column-major). Standard formula
				// for unit quaternion (x,y,z,w):
				//   R_col0 = (1-2(y²+z²),  2(xy+wz),    2(xz-wy))
				//   R_col1 = (2(xy-wz),    1-2(x²+z²),  2(yz+wx))
				//   R_col2 = (2(xz+wy),    2(yz-wx),    1-2(x²+y²))
				f32 xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
				f32 xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
				f32 wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;

				f32 r0x = 1.0f - 2.0f * (yy + zz);
				f32 r0y = 2.0f * (xy + wz);
				f32 r0z = 2.0f * (xz - wy);
				f32 r1x = 2.0f * (xy - wz);
				f32 r1y = 1.0f - 2.0f * (xx + zz);
				f32 r1z = 2.0f * (yz + wx);
				f32 r2x = 2.0f * (xz + wy);
				f32 r2y = 2.0f * (yz - wx);
				f32 r2z = 1.0f - 2.0f * (xx + yy);

				// World = T * R * S — scale each rotation column.
				math::m4x4 world;
				world.columns[0] = math::v4{ r0x * s.x, r0y * s.x, r0z * s.x, 0.0f };
				world.columns[1] = math::v4{ r1x * s.y, r1y * s.y, r1z * s.y, 0.0f };
				world.columns[2] = math::v4{ r2x * s.z, r2y * s.z, r2z * s.z, 0.0f };
				world.columns[3] = math::v4{ t.x, t.y, t.z, 1.0f };
				to_world[index] = world;

				// Inverse = S^-1 * R^T * T^-1.
				// S^-1*R^T rows: R_col_i / s_i. Translation: -(R_col_i · t) / s_i.
				f32 isx = (s.x != 0.0f) ? 1.0f / s.x : 0.0f;
				f32 isy = (s.y != 0.0f) ? 1.0f / s.y : 0.0f;
				f32 isz = (s.z != 0.0f) ? 1.0f / s.z : 0.0f;
				f32 inv_tx = -(r0x * t.x + r0y * t.y + r0z * t.z) * isx;
				f32 inv_ty = -(r1x * t.x + r1y * t.y + r1z * t.z) * isy;
				f32 inv_tz = -(r2x * t.x + r2y * t.y + r2z * t.z) * isz;

				math::m4x4 inverse_world;
				inverse_world.columns[0] = math::v4{ r0x * isx, r1x * isy, r2x * isz, 0.0f };
				inverse_world.columns[1] = math::v4{ r0y * isx, r1y * isy, r2y * isz, 0.0f };
				inverse_world.columns[2] = math::v4{ r0z * isx, r1z * isy, r2z * isz, 0.0f };
				inverse_world.columns[3] = math::v4{ inv_tx, inv_ty, inv_tz, 1.0f };
				inv_world[index] = inverse_world;
			}
#endif

			if (auto keep = retained_basis.find(index); keep != retained_basis.end()) {
				to_world[index] = keep->second.matrix;
				math::set_column(to_world[index],3,math::make_v4(positions[index],1));
				inv_world[index] = keep->second.inverse;
			}
			if (auto edge = parents.find(index); edge != parents.end()) {
				const auto parent = edge->second;
				to_world[index] = multiply(to_world[parent], to_world[index]);
				inv_world[index] = multiply(linear_part(inv_world[index]),linear_part(inv_world[parent]));
			}
#if !defined(PRIMAL_MATH_BACKEND_SIMD) && !defined(PRIMAL_MATH_BACKEND_DIRECTXMATH)
			// Portable callers receive the full affine inverse, including translation.
			if (parents.count(index) || retained_basis.count(index)) {
				const auto t = math::column(to_world[index],3);
				for (u32 r=0; r<3; ++r) {
					const auto& inverse = inv_world[index];
					math::set_elem(inv_world[index],3,r,-math::elem(inverse,0,r)*t.x
						-math::elem(inverse,1,r)*t.y-math::elem(inverse,2,r)*t.z);
				}
			}
#endif
			has_transform[index] = 1;
		}

		void calculate_transform_matrices(u32 index)
		{
			auto edge = parents.find(index);
			if (edge == parents.end() || has_transform[edge->second]) {
				build_world_matrix(index);
				return;
			}
			std::vector<u32> pending{index};
			while (edge != parents.end() && !has_transform[edge->second]) {
				pending.push_back(edge->second);
				edge = parents.find(edge->second);
			}
			for (auto it=pending.rbegin(); it!=pending.rend(); ++it) build_world_matrix(*it);
		}

		math::v3 calculate_orientation(math::v4 rotations)
		{
#if defined(PRIMAL_MATH_BACKEND_SIMD)
			using namespace simd;
			// 构建四元数 (w, x, y, z)
			simd::quatf r = simd_quaternion(rotations.x, rotations.y, rotations.z, rotations.w);
			// 前向向量
			simd::float3 front = simd_make_float3(0.0f, 0.0f, 1.0f);
			// 使用四元数旋转向量
			simd::float3 rotated_front = simd_act(r, front);
			// 转换为math::v3类型
			math::v3 orientation = simd_make_float3(rotated_front.x, rotated_front.y, rotated_front.z);
			return orientation;
#elif defined(PRIMAL_MATH_BACKEND_DIRECTXMATH)
			// XMVector3Rotate 为标准四元数旋转 v + 2w(q×v) + 2(q×(q×v))，
			// 与可移植分支公式一致；front=(0,0,1) 的 w 分量被忽略。
			{
				using namespace DirectX;
				XMVECTOR rotation_quat{ XMLoadFloat4(&rotations) };
				XMVECTOR front{ XMVectorSet(0.f, 0.f, 1.f, 0.f) };
				math::v3 orientation;
				XMStoreFloat3(&orientation, XMVector3Rotate(front, rotation_quat));
				return orientation;
			}
#else
			// Portable fallback — also used by Emscripten/WASM build. Rotating
			// front=(0,0,1) by quaternion (x,y,z,w). Without this branch the
			// function body is empty on WASM — UB for non-void, traps as
			// `unreachable` at runtime.
			// Formula: v' = v + 2*w*cross(q.xyz, v) + 2*cross(q.xyz, cross(q.xyz, v))
			// cross(q.xyz, (0,0,1)) = (q.y, -q.x, 0); second cross simplifies:
			// cross(q.xyz, (q.y, -q.x, 0)) = (-q.x*q.z, -q.y*q.z, q.x² + q.y²)
			f32 qx = rotations.x, qy = rotations.y, qz = rotations.z, qw = rotations.w;
			f32 cx = qy;
			f32 cy = -qx;
			f32 cz = 0.0f;
			f32 tx = qy * cz - qz * cy;  // = qz*qx
			f32 ty = qz * cx - qx * cz;  // = qz*qy
			f32 tz = qx * cy - qy * cx;  // = -(qx² + qy²)
			return math::v3{
				2.0f * qw * cx + 2.0f * tx,
				2.0f * qw * cy + 2.0f * ty,
				1.0f + 2.0f * qw * cz + 2.0f * tz
			};
#endif
		}

		void set_rotation(transform_id id, const math::v4& rotation_quaternion)
		{
			const u32 index{ id::index(id) };
			rotations[index] = rotation_quaternion;
			orientations[index] = calculate_orientation(rotation_quaternion);
			has_transform[index] = 0;
			changes_from_previous_frame[index] |= component_flags::rotation;
		}

		void set_orientation(transform_id id, const math::v3&)
		{

		}

		void set_position(transform_id id, const math::v3& position)
		{
			const u32 index{ id::index(id) };
			positions[index] = position;
			has_transform[index] = 0;
			changes_from_previous_frame[index] |= component_flags::position;
		}

		void set_scale(transform_id id, const math::v3& scale)
		{
			const u32 index{ id::index(id) };
			scales[index] = scale;
			has_transform[index] = 0;
			changes_from_previous_frame[index] |= component_flags::scale;
		}

	} // anonymous namespace


	component create(init_info info, game_entity::entity entity)
	{
		assert(entity.is_valid());
		const id::id_type entity_index{ id::index(entity.get_id()) };

		if (positions.size() > entity_index)
		{
			math::v4 rotation{ info.rotation[0], info.rotation[1], info.rotation[2], info.rotation[3] };
			rotations[entity_index] = rotation;
			orientations[entity_index] = calculate_orientation(rotation);
			positions[entity_index] = math::v3{ info.position[0], info.position[1], info.position[2] };
			scales[entity_index] = math::v3{ info.scale[0], info.scale[1], info.scale[2] };
			has_transform[entity_index] = 0;
			changes_from_previous_frame[entity_index] = (u8)component_flags::all;
		}
		else
		{
			// Handle gap: recycled entity IDs may have index > positions.size()
			while (positions.size() < entity_index)
			{
				positions.emplace_back(math::v3{0,0,0});
				orientations.emplace_back(calculate_orientation(math::v4{0,0,0,1}));
				rotations.emplace_back(math::v4{0,0,0,1});
				scales.emplace_back(math::v3{1,1,1});
				has_transform.emplace_back((u8)0);
				to_world.emplace_back();
				inv_world.emplace_back();
				changes_from_previous_frame.emplace_back((u8)0);
			}
			positions.emplace_back(math::v3{ info.position[0], info.position[1], info.position[2] });
			orientations.emplace_back(calculate_orientation(math::v4{ info.rotation[0], info.rotation[1], info.rotation[2], info.rotation[3] }));
			rotations.emplace_back(math::v4{ info.rotation[0], info.rotation[1], info.rotation[2], info.rotation[3] });
			scales.emplace_back(math::v3{ info.scale[0], info.scale[1], info.scale[2] });
			has_transform.emplace_back((u8)0);
			to_world.emplace_back();
			inv_world.emplace_back();
			changes_from_previous_frame.emplace_back((u8)component_flags::all);
		}

		// NOTE: each entity has a transform component. Therefore, id's for transform components
		//		 are exactly the same as entity ids.
		return component{ transform_id{ entity.get_id() } };
	}

	bool participates_in_hierarchy(component c)
	{
		const auto i = id::index(c.get_id());
		return parents.count(i) || children.count(i);
	}
	u32 hierarchy_depth(component c)
	{
		u32 n = 0;
		for (auto it = parents.find(id::index(c.get_id())); it != parents.end(); it = parents.find(it->second)) ++n;
		return n;
	}

	bool set_parent(game_entity::entity_id child_id, game_entity::entity_id parent_id, bool keep_world)
	{
		auto exists = [](game_entity::entity_id id) {
			return game_entity::entity_exists(id) && (game_entity::get_component_mask(id) &
				bit_mask(component_bit::Transform));
		};
		if (!exists(child_id) || (id::is_valid(parent_id) && !exists(parent_id))) return false;
		const u32 child = id::index(child_id);
		const u32 parent = id::is_valid(parent_id) ? id::index(parent_id) : id::invalid_id;
		auto old = parents.find(child);
		if ((old == parents.end() ? id::invalid_id : old->second) == parent) return true;
		for (u32 i=parent; i!=id::invalid_id; ) {
			if (i == child) return false;
			auto next = parents.find(i);
			i = next == parents.end() ? id::invalid_id : next->second;
		}
		if (keep_world) {
			if (!has_transform[child]) calculate_transform_matrices(child);
			auto local = linear_part(to_world[child]);
			auto inverse = linear_part(inv_world[child]);
			auto pos = math::xyz(math::column(to_world[child],3));
			auto q = world_rotation(child);
			if (parent != id::invalid_id) {
				if (!has_transform[parent]) calculate_transform_matrices(parent);
				const auto& p = to_world[parent];
				if (!invertible(parent)) return false;
				pos = relative_position(parent,pos);
				q = quat_product(conjugate(world_rotation(parent)),q);
				local = multiply(linear_part(inv_world[parent]),local);
				inverse = multiply(inverse,linear_part(p));
			}
			retained_basis[child] = {local,inverse};
			positions[child] = pos;
			rotations[child] = q;
			orientations[child] = calculate_orientation(q);
			for (u32 axis=0; axis<3; ++axis) {
				const auto v = math::column(local,axis);
				math::set_component(scales[child],axis,std::sqrt(v.x*v.x+v.y*v.y+v.z*v.z));
			}
		}
		begin_transform_writes();
		if (old != parents.end()) {
			auto it = children.find(old->second);
			auto& siblings = it->second;
			siblings.erase(std::remove(siblings.begin(),siblings.end(),child),siblings.end());
			if (siblings.empty()) children.erase(it);
			parents.erase(old);
		}
		if (parent != id::invalid_id) {
			parents.emplace(child,parent);
			children[parent].push_back(child);
		}
		has_transform[child] = 0;
		changes_from_previous_frame[child] = component_flags::all;
		invalidate_children(child);
		return true;
	}

	void remove(component c)
	{
		const u32 index = id::index(c.get_id());
		if (auto it = children.find(index); it != children.end()) {
			const auto descendants = it->second;
			for (const auto child : descendants)
				set_parent(game_entity::entity_id_from_index(child),game_entity::entity_id{id::invalid_id},true);
		}
		set_parent(game_entity::entity_id{c.get_id()},game_entity::entity_id{id::invalid_id},false);
		retained_basis.erase(index);
	}

	void get_transform_matrices(const game_entity::entity_id id, math::m4x4& world, math::m4x4& inverse_world)
	{
		assert(game_entity::entity{ id }.is_valid());

		const id::id_type entity_index{ id::index(id) };
		if (!has_transform[entity_index])
		{
			calculate_transform_matrices(entity_index);
		}

		world = to_world[entity_index];
		inverse_world = inv_world[entity_index];
	}

	void get_updated_components_flags(const game_entity::entity_id *const ids, u32 count, u8 *const flags)
	{
		assert(ids && count && flags);
		read_write_flag = 1;

		for (u32 i{ 0 }; i < count; ++i)
		{
			assert(game_entity::entity{ ids[i] }.is_valid());
			flags[i] = changes_from_previous_frame[id::index(ids[i])];
			// T4.1: consume-on-read — prevent every-frame GI invalidation loop
			changes_from_previous_frame[id::index(ids[i])] = 0;
		}
	}

	void update_local(const component_cache& c, pose_observer on_changed)
	{
		begin_transform_writes();
		const auto i = id::index(c.id);
		if (c.flags & (component_flags::rotation|component_flags::scale)) retained_basis.erase(i);
		if (c.flags & component_flags::rotation) set_rotation(c.id,c.rotation);
		if (c.flags & component_flags::orientation) set_orientation(c.id,c.orientation);
		if (c.flags & component_flags::position) set_position(c.id,c.position);
		if (c.flags & component_flags::scale) set_scale(c.id,c.scale);
		if (on_changed) on_changed(i);
		invalidate_children(i, on_changed);
	}

	void update(const component_cache *const cache, u32 count)
	{
		assert(cache && count);

		for (u32 i{ 0 }; i < count; ++i)
		{
			auto c = cache[i];
			const u32 index = id::index(c.id);
			if (auto edge = parents.find(index); edge != parents.end()) {
				const auto parent = edge->second;
				if (!has_transform[parent]) calculate_transform_matrices(parent);
				if (!invertible(parent)) continue;
				if (c.flags & component_flags::position) c.position = relative_position(parent,c.position);
				if (c.flags & component_flags::rotation)
					c.rotation = quat_product(conjugate(world_rotation(parent)),c.rotation);
				if (c.flags & component_flags::scale) {
					const auto q = (c.flags & component_flags::rotation) ? c.rotation : rotations[index];
					for (u32 axis=0; axis<3; ++axis) {
						math::v3 unit{};
						math::set_component(unit,axis,1.f);
						const auto local_axis = rotated(q,unit);
						f32 length2 = 0;
						for (u32 r=0; r<3; ++r) {
							f32 value = 0;
							for (u32 k=0; k<3; ++k)
								value += math::elem(to_world[parent],k,r)*math::component(local_axis,k);
							length2 += value*value;
						}
						math::set_component(c.scale,axis,math::component(c.scale,axis)/std::sqrt(length2));
					}
				}
			}
			update_local(c);
		}
	}

	bool read_local_trs(component c, math::v3& position, math::v4& rotation, math::v3& scale)
	{
		const auto i = id::index(c.get_id());
		if (i >= positions.size() || retained_basis.count(i)) return false;
		position = positions[i];
		rotation = rotations[i];
		scale = scales[i];
		return true;
	}

	math::v4 component::rotation() const
	{
		assert(is_valid());
		return world_rotation(id::index(_id));
	}

	math::v3 component::orientation() const
	{
		assert(is_valid());
		const auto i = id::index(_id);
		auto edge = parents.find(i);
		return edge != parents.end() ? rotated(world_rotation(edge->second),orientations[i]) : orientations[i];
	}

	math::v3 component::position() const
	{
		assert(is_valid());
		const auto i = id::index(_id);
		if (!parents.count(i)) return positions[i];
		if (!has_transform[i]) calculate_transform_matrices(i);
		return math::xyz(math::column(to_world[i],3));
	}

	math::v3 component::scale() const
	{
		assert(is_valid());
		const auto i = id::index(_id);
		if (!parents.count(i)) return scales[i];
		if (!has_transform[i]) calculate_transform_matrices(i);
		math::v3 result{};
		for (u32 axis=0; axis<3; ++axis) {
			const auto v = math::column(to_world[i],axis);
			math::set_component(result,axis,std::sqrt(v.x*v.x+v.y*v.y+v.z*v.z));
		}
		return result;
	}

	void set_position(component c, const math::v3& position)
	{
		assert(c.is_valid());
		const auto i = id::index(c.get_id());
		auto local = position;
		if (auto edge = parents.find(i); edge != parents.end()) {
			if (!has_transform[edge->second]) calculate_transform_matrices(edge->second);
			if (!invertible(edge->second)) return;
			local = relative_position(edge->second, position);
		}
		set_position(c.get_id(),local);
		invalidate_children(i);
	}

	void set_orientation(component c, const math::v3& orientation)
	{
		assert(c.is_valid());
		const u32 index{ id::index(c.get_id()) };
		auto edge = parents.find(index);
		orientations[index] = edge == parents.end() ? orientation : rotated(conjugate(world_rotation(edge->second)),orientation);
		has_transform[index] = 0;
		changes_from_previous_frame[index] |= component_flags::orientation;
	}
}
