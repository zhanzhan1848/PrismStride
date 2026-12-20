#include "IK.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace prism::animation
{
	namespace
	{
		constexpr f32 kEps{ 1e-8f };

		// ---- 向量 ----
		f32 dot3(const f32 a[3], const f32 b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
		void sub3(const f32 a[3], const f32 b[3], f32* o) { o[0]=a[0]-b[0]; o[1]=a[1]-b[1]; o[2]=a[2]-b[2]; }
		f32 len3(const f32 a[3]) { return std::sqrt(dot3(a, a)); }
		void norm3(f32 v[3])
		{
			const f32 l{ len3(v) };
			if (l < kEps) { v[0]=0.f; v[1]=1.f; v[2]=0.f; return; }
			v[0]/=l; v[1]/=l; v[2]/=l;
		}
		void cross3(const f32 a[3], const f32 b[3], f32* o)
		{
			o[0]=a[1]*b[2]-a[2]*b[1]; o[1]=a[2]*b[0]-a[0]*b[2]; o[2]=a[0]*b[1]-a[1]*b[0];
		}

		// ---- 四元数（xyzw）----
		void q_normalize(f32 q[4])
		{
			const f32 l{ std::sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]) };
			if (l < kEps) { q[0]=q[1]=q[2]=0.f; q[3]=1.f; return; }
			q[0]/=l; q[1]/=l; q[2]/=l; q[3]/=l;
		}
		void q_mul(const f32 a[4], const f32 b[4], f32* o)	// o = a*b
		{
			const f32 ax{a[0]},ay{a[1]},az{a[2]},aw{a[3]}, bx{b[0]},by{b[1]},bz{b[2]},bw{b[3]};
			o[0]=aw*bx+ax*bw+ay*bz-az*by;
			o[1]=aw*by-ax*bz+ay*bw+az*bx;
			o[2]=aw*bz+ax*by-ay*bx+az*bw;
			o[3]=aw*bw-ax*bx-ay*by-az*bz;
			q_normalize(o);
		}
		void q_slerp(const f32 a[4], const f32 b[4], f32 t, f32* o)
		{
			f32 bx{b[0]},by{b[1]},bz{b[2]},bw{b[3]};
			f32 d{a[0]*bx+a[1]*by+a[2]*bz+a[3]*bw};
			if (d<0.f){bx=-bx;by=-by;bz=-bz;bw=-bw;d=-d;}
			f32 s0,s1;
			if (d>0.9995f){s0=1.f-t;s1=t;}
			else{const f32 th{std::acos(std::min(d,1.f))};const f32 inv{1.f/std::sin(th)};
				s0=std::sin((1.f-t)*th)*inv;s1=std::sin(t*th)*inv;}
			o[0]=a[0]*s0+bx*s1;o[1]=a[1]*s0+by*s1;o[2]=a[2]*s0+bz*s1;o[3]=a[3]*s0+bw*s1;
			q_normalize(o);
		}
		// 单位向量 from→to 的最短弧；反向共线取与 from 最不正交的轴。
		void q_between(const f32 from[3], const f32 to[3], f32 q[4])
		{
			f32 c[3]; cross3(from,to,c);
			const f32 cross_len{ len3(c) };
			// 奇异短路只认叉积长度（dot 阈值会吞 CCD 收尾的微旋转：1e-4 m
			// @1.4 m ≈ 0.004°，dot≈0.99999976 高过任何宽松阈值）。
			if (cross_len < kEps)
			{
				if (dot3(from, to) > 0.f){q[0]=q[1]=q[2]=0.f;q[3]=1.f;return;}
				// 反向共线：取与 from 最不正交的轴构造 180°
				f32 axis[3]{0.f,1.f,0.f};
				if (std::fabs(from[1]) > 0.9f){axis[0]=1.f;axis[1]=0.f;axis[2]=0.f;}
				f32 p[3]; cross3(from,axis,p); norm3(p);
				q[0]=p[0];q[1]=p[1];q[2]=p[2];q[3]=0.f;return;
			}
			q[0]=c[0];q[1]=c[1];q[2]=c[2];q[3]=1.f+dot3(from,to);q_normalize(q);
		}
		// 四元数旋转单位向量 v
		void q_rotate(const f32 q[4], f32 v[3])
		{
			// t = 2 q_v × v ; v' = v + w t + q_v × t
			const f32 qx{q[0]},qy{q[1]},qz{q[2]},qw{q[3]};
			f32 t[3]{ 2.f*(qy*v[2]-qz*v[1]), 2.f*(qz*v[0]-qx*v[2]), 2.f*(qx*v[1]-qy*v[0]) };
			v[0]+=qw*t[0]+(qy*t[2]-qz*t[1]);
			v[1]+=qw*t[1]+(qz*t[0]-qx*t[2]);
			v[2]+=qw*t[2]+(qx*t[1]-qy*t[0]);
		}
		// 旋转矩阵（列主序，正交）→ 四元数
		void mat3_to_quat(const f32 m[16], f32 q[4])
		{
			const f32 tr{ m[0]+m[5]+m[10] };
			if (tr>0.f){const f32 r{std::sqrt(tr+1.f)*2.f};
				q[0]=(m[6]-m[9])/r;q[1]=(m[8]-m[2])/r;q[2]=(m[1]-m[4])/r;q[3]=0.25f*r;}
			else if (m[0]>m[5]&&m[0]>m[10]){const f32 r{std::sqrt(1.f+m[0]-m[5]-m[10])*2.f};
				q[0]=0.25f*r;q[1]=(m[1]+m[4])/r;q[2]=(m[2]+m[8])/r;q[3]=(m[6]-m[9])/r;}
			else if (m[5]>m[10]){const f32 r{std::sqrt(1.f+m[5]-m[0]-m[10])*2.f};
				q[0]=(m[1]+m[4])/r;q[1]=0.25f*r;q[2]=(m[6]+m[9])/r;q[3]=(m[2]-m[8])/r;}
			else{const f32 r{std::sqrt(1.f+m[10]-m[0]-m[5])*2.f};
				q[0]=(m[2]+m[8])/r;q[1]=(m[6]+m[9])/r;q[2]=0.25f*r;q[3]=(m[1]-m[4])/r;}
			q_normalize(q);
		}
		// 全局变换矩阵（列主序）→ 全局四元数（仅旋转部分）
		void global_to_quat(const f32* m, f32 q[4]) { mat3_to_quat(m, q); }
		// 四元数 → 旋转矩阵（列主序）
		void quat_to_mat(const f32 q[4], f32 m[16])
		{
			const f32 x{q[0]},y{q[1]},z{q[2]},w{q[3]};
			memset(m,0,sizeof(f32)*16);
			m[0]=1.f-2.f*(y*y+z*z); m[1]=2.f*(x*y+w*z); m[2]=2.f*(x*z-w*y);
			m[4]=2.f*(x*y-w*z); m[5]=1.f-2.f*(x*x+z*z); m[6]=2.f*(y*z+w*x);
			m[8]=2.f*(x*z+w*y); m[9]=2.f*(y*z-w*x); m[10]=1.f-2.f*(x*x+y*y);
			m[15]=1.f;
		}

		// ---- 姿态视图：locals (n*10) ⇄ 全局 (n*16) ----
		void locals_to_trs(const f32* locals, u32 j, f32 m[16])
		{
			const f32 x{locals[j*10+3]},y{locals[j*10+4]},z{locals[j*10+5]},w{locals[j*10+6]};
			memset(m,0,sizeof(f32)*16);
			m[0]=(1.f-2.f*(y*y+z*z))*locals[j*10+7];
			m[1]=(2.f*(x*y+w*z))*locals[j*10+7];
			m[2]=(2.f*(x*z-w*y))*locals[j*10+7];
			m[4]=(2.f*(x*y-w*z))*locals[j*10+8];
			m[5]=(1.f-2.f*(x*x+z*z))*locals[j*10+8];
			m[6]=(2.f*(y*z+w*x))*locals[j*10+8];
			m[8]=(2.f*(x*z+w*y))*locals[j*10+9];
			m[9]=(2.f*(y*z-w*x))*locals[j*10+9];
			m[10]=(1.f-2.f*(x*x+y*y))*locals[j*10+9];
			m[12]=locals[j*10];m[13]=locals[j*10+1];m[14]=locals[j*10+2];m[15]=1.f;
		}
		void mat_mul(const f32* a, const f32* b, f32* o)
		{
			f32 t[16];
			for (u32 c{0};c<4;++c) for (u32 r{0};r<4;++r)
			{f32 s{0.f};for(u32 k{0};k<4;++k)s+=a[k*4+r]*b[c*4+k];t[c*4+r]=s;}
			memcpy(o,t,sizeof(t));
		}

		// 全量重算全局（父先于子多轮；环链关节标记为单位阵——IK 输入契约由
		// validate/RigProfile 保证无环）
		void compute_globals(const skeleton_data& sk, const f32* locals, f32* globals)
		{
			const u32 n{ (u32)sk.joints.size() };
			for (u32 j{0};j<n;++j) globals[j*16+15]=0.f;
			bool more{true};
			while (more)
			{
				more=false;
				for (u32 j{0};j<n;++j)
				{
					if (globals[j*16+15]!=0.f) continue;
					const skeleton_joint& joint{ sk.joints[j] };
					const bool parent_ready{ joint.parent==invalid_joint || globals[joint.parent*16+15]!=0.f };
					if (!parent_ready){more=true;continue;}
					f32 m[16]; locals_to_trs(locals,j,m);
					if (joint.parent!=invalid_joint) mat_mul(&globals[joint.parent*16],m,&globals[j*16]);
					else memcpy(&globals[j*16],m,sizeof(m));
					globals[j*16+15]=1.f;
				}
			}
		}

		// 把关节 j 的全局旋转设为 q_new（带 weight 与原全局混合），写回 locals[j] 的
		// 四元数段并级联重算全局（从 j 起的子树——直接全量重算，关节量级小）。
		void set_global_rotation(const skeleton_data& sk, f32* locals, f32* globals,
			u32 j, const f32 q_new_global[4], f32 weight)
		{
			f32 q_old[4]; global_to_quat(&globals[j*16], q_old);
			f32 q_mix[4]; q_slerp(q_old, q_new_global, weight, q_mix);
			// 局部 = parent_global⁻¹ · q_mix
			const skeleton_joint& joint{ sk.joints[j] };
			f32 pinv[16];
			if (joint.parent!=invalid_joint)
			{
				// 旋转部分逆转置即可（正交）：R⁻¹ = Rᵀ
				const f32* g{ &globals[joint.parent*16] };
				pinv[0]=g[0];pinv[1]=g[4];pinv[2]=g[8];
				pinv[4]=g[1];pinv[5]=g[5];pinv[6]=g[9];
				pinv[8]=g[2];pinv[9]=g[6];pinv[10]=g[10];
				pinv[15]=1.f; pinv[3]=pinv[7]=pinv[11]=pinv[12]=pinv[13]=pinv[14]=0.f;
			}
			else
			{
				memset(pinv,0,sizeof(pinv)); pinv[0]=pinv[5]=pinv[10]=pinv[15]=1.f;
			}
			f32 rot[16]; quat_to_mat(q_mix, rot);
			f32 local[16]; mat_mul(pinv, rot, local);
			mat3_to_quat(local, q_mix);
			locals[j*10+3]=q_mix[0]; locals[j*10+4]=q_mix[1]; locals[j*10+5]=q_mix[2]; locals[j*10+6]=q_mix[3];
			compute_globals(sk, locals, globals);
		}

		// 极向量正交化（世界系）：pole 投影到垂直于 dir 的平面；退化回退与 dir
		// 最不正交的坐标轴（确定性闩锁）。
		void pole_direction(const f32 pole[3], const f32 dir[3], f32* out)
		{
			f32 p[3]{ pole[0],pole[1],pole[2] };
			const f32 proj{ dot3(p,dir) };
			p[0]-=dir[0]*proj; p[1]-=dir[1]*proj; p[2]-=dir[2]*proj;
			if (len3(p) < kEps)
			{
				if (std::fabs(dir[0]) < 0.9f){p[0]=1.f;p[1]=0.f;p[2]=0.f;}
				else{p[0]=0.f;p[1]=0.f;p[2]=1.f;}
				const f32 pr2{ dot3(p,dir) };
				p[0]-=dir[0]*pr2;p[1]-=dir[1]*pr2;p[2]-=dir[2]*pr2;
			}
			norm3(p);
			out[0]=p[0];out[1]=p[1];out[2]=p[2];
		}
	} // anonymous namespace

	namespace
	{
		// 统一的 IK 权重语义（所有求解器共用）：先在暂存缓冲上以满权重求解，再对链上
		// 每个关节的 T/S 线性、R 球面插值，与 FK 采样混合。w=0 逐位回 FK，w=1 等价于
		// 满权重求解。求解失败（invalid）时不写回，保持 FK。
		// 原因：各求解器此前对权重的处理不一致（FABRIK 只混根关节、CCD 完全忽略权重），
		// 导致中间权重下的姿态既不是 FK 也不是 IK 的混合。
		ik_state solve_weighted(const ik_solve_input& in, ik_state (*solve_full)(const ik_solve_input&))
		{
			if (!in.skeleton || !in.chain || !in.locals) return ik_state::invalid;
			f32 w{ in.weight };
			if (!(w >= 0.f)) w = 0.f;
			if (w > 1.f) w = 1.f;

			const size_t n{ in.skeleton->joints.size() };
			std::vector<f32> solved(in.locals, in.locals + n * 10);
			ik_solve_input full{ in };
			full.locals = solved.data();
			full.weight = 1.f;	// 递归守卫：求解器入口只在 weight<1 时分流
			const ik_state st{ solve_full(full) };
			if (st == ik_state::invalid) return st;

			for (const u32 j : in.chain->joints)
			{
				f32* fk{ &in.locals[j * 10] };
				const f32* ik{ &solved[j * 10] };
				for (u32 k{ 0 }; k < 3; ++k) fk[k] += (ik[k] - fk[k]) * w;			// T
				f32 q[4];
				q_slerp(fk + 3, ik + 3, w, q);										// R
				for (u32 k{ 0 }; k < 4; ++k) fk[3 + k] = q[k];
				for (u32 k{ 7 }; k < 10; ++k) fk[k] += (ik[k] - fk[k]) * w;		// S
			}
			return st;
		}
	}

	f32 hinge_angle_deg(const ik_limit& limit, const f32 q[4])
	{
		if (limit.kind != ik_limit::hinge1dof) return 0.f;
		f32 axis[3]{ limit.axis[0], limit.axis[1], limit.axis[2] };
		norm3(axis);
		const f32 d{ axis[0]*q[0] + axis[1]*q[1] + axis[2]*q[2] };
		f32 angle{ 2.f * std::atan2(d, q[3]) * 180.f / 3.14159265358979323846f };
		while (angle > 180.f) angle -= 360.f;
		while (angle <= -180.f) angle += 360.f;
		return angle;
	}

	void clamp_local_rotation_hinge(const ik_limit& limit, f32 q[4])
	{
		if (limit.kind != ik_limit::hinge1dof) return;
		// 把四元数分解为绕 limit.axis（局部系）的标量角：swing-twist 分解取 twist 分量
		// twist = q 的 (axis·q_v, axis·q_w) 投影，归一后角 = 2 atan2(axis·q_v, axis·q_w)
		f32 axis[3]{ limit.axis[0],limit.axis[1],limit.axis[2] };
		norm3(axis);
		const f32 vx{q[0]},vy{q[1]},vz{q[2]};
		const f32 d{ axis[0]*vx + axis[1]*vy + axis[2]*vz };
		// swing-twist 分解：twist 分量的向量部 = axis·q_v，标量部 = q_w；
		// 角（弧度）= 2 atan2(axis·q_v, q_w)；限位为【度】，先换算再钳。
		f32 angle_rad{ 2.f * std::atan2(d, q[3]) };
		f32 angle{ angle_rad * 180.f / 3.14159265358979323846f };
		// 归一到 (-180,180]
		while (angle > 180.f) angle -= 360.f;
		while (angle <= -180.f) angle += 360.f;
		const f32 clamped{ std::clamp(angle, limit.min_deg, limit.max_deg) };
		if (std::fabs(clamped - angle) < 1e-6f) return;	// 未越界原样
		// swing = q * twist(angle)⁻¹（相对【未钳制】twist 的分解）；重建 q = swing * twist(clamped)
		const f32 rad_a{ angle_rad * 0.5f };
		f32 twist_full[4]{ axis[0]*std::sin(rad_a), axis[1]*std::sin(rad_a),
			               axis[2]*std::sin(rad_a), std::cos(rad_a) };
		f32 inv_full[4]{ -twist_full[0], -twist_full[1], -twist_full[2], twist_full[3] };
		f32 swing[4]; q_mul(q, inv_full, swing);
		const f32 rad_c{ clamped * 3.14159265358979323846f / 360.f };
		f32 twist_clamped[4]{ axis[0]*std::sin(rad_c), axis[1]*std::sin(rad_c),
			                  axis[2]*std::sin(rad_c), std::cos(rad_c) };
		q_mul(swing, twist_clamped, q);
		q_normalize(q);
	}

	bool validate_chain(const skeleton_data& skeleton, const ik_chain& chain)
	{
		const u32 n{ (u32)skeleton.joints.size() };
		if (chain.joints.size() < 2) return false;
		for (u32 j : chain.joints)
			if (j >= n) return false;
		if (chain.solver == 0 && chain.joints.size() != 3) return false;
		return true;
	}

	ik_state solve_two_bone_ik(const ik_solve_input& in)
	{
		if (!(in.weight >= 1.f)) return solve_weighted(in, &solve_two_bone_ik);
		const skeleton_data& sk{ *in.skeleton };
		if (!validate_chain(sk, *in.chain) || in.chain->joints.size() != 3) return ik_state::invalid;
		const u32 n{ (u32)sk.joints.size() };
		std::vector<f32> globals((size_t)n * 16);
		f32* locals{ in.locals };
		compute_globals(sk, locals, globals.data());

		const u32 root{ in.chain->joints[0] };
		const u32 mid{ in.chain->joints[1] };
		const u32 tip{ in.chain->joints[2] };

		// 当前几何
		f32 r[3]{ globals[root*16+12], globals[root*16+13], globals[root*16+14] };
		f32 m[3]{ globals[mid*16+12], globals[mid*16+13], globals[mid*16+14] };
		f32 t[3]{ globals[tip*16+12], globals[tip*16+13], globals[tip*16+14] };
		f32 b1[3]; sub3(m, r, b1);
		f32 b2[3]; sub3(t, m, b2);
		const f32 L1{ len3(b1) };
		const f32 L2{ len3(b2) };
		if (L1 < kEps || L2 < kEps) return ik_state::invalid;
		norm3(b1); norm3(b2);

		f32 d[3]; sub3(in.target, r, d);
		f32 dist{ len3(d) };
		if (dist < kEps) return ik_state::invalid;	// 目标在根上：奇异（契约：不翻转，报 invalid）

		const f32 reach{ L1 + L2 };
		const f32 min_reach{ std::fabs(L1 - L2) };
		ik_state state{ ik_state::reached };
		// 目标钳到可达环带
		f32 dir[3]{ d[0]/dist, d[1]/dist, d[2]/dist };
		f32 eff_dist{ dist };
		if (dist > reach - 1e-5f) { eff_dist = reach - 1e-5f; state = ik_state::unreachable; }
		else if (dist < min_reach + 1e-5f) { eff_dist = min_reach + 1e-5f; state = ik_state::unreachable; }

		// 余弦定理：mid 到 r→target 连线的垂距
		const f32 x{ (L1*L1 - L2*L2 + eff_dist*eff_dist) / (2.f*eff_dist) };	// r 沿 dir 到垂足
		const f32 h2{ L1*L1 - x*x };
		const f32 h{ std::sqrt(std::max(h2, 0.f)) };
		if (h2 < 0.f) return ik_state::unreachable;

		f32 pole[3]; pole_direction(in.pole, dir, pole);
		// 期望 mid 位置（世界）
		f32 mid_new[3]{
			r[0] + dir[0]*x + pole[0]*h,
			r[1] + dir[1]*x + pole[1]*h,
			r[2] + dir[2]*x + pole[2]*h };

		// 增量旋转逐关节写回（bind 轴向无关）：
		//   root：骨 1 方向 b1 → normalize(mid_new - r)
		f32 b1_new[3]; sub3(mid_new, r, b1_new); norm3(b1_new);
		{
			f32 dq[4]; q_between(b1, b1_new, dq);
			f32 g[4]; global_to_quat(&globals[root*16], g);
			f32 g_new[4]; q_mul(dq, g, g_new);
			set_global_rotation(sk, locals, globals.data(), root, g_new, 1.f);
		}
		//   mid：重算全局后，骨 2 方向 (t-m) → (target - m_new)。注意 t 必须取
		//   重算后的全局（root 旋转后 tip 已随动，用陈旧 t 会引入错位）。
		compute_globals(sk, locals, globals.data());
		f32 m2[3]{ globals[mid*16+12], globals[mid*16+13], globals[mid*16+14] };
		f32 t_fresh[3]{ globals[tip*16+12], globals[tip*16+13], globals[tip*16+14] };
		{
			f32 b2_cur[3]; sub3(t_fresh, m2, b2_cur);
			const f32 l2c{ len3(b2_cur) };
			if (l2c < kEps) return ik_state::invalid;
			norm3(b2_cur);
			// 只需方向：拉伸/钳制不影响 mid→tip 的朝向（tip 长度恒为 L2），故无需长度钳。
			// 目标与 mid 重合时方向无定义，按契约报 invalid（与 root 处的奇异分支一致）。
			f32 b2_new[3]{ in.target[0]-m2[0], in.target[1]-m2[1], in.target[2]-m2[2] };
			if (len3(b2_new) < kEps) return ik_state::invalid;
			norm3(b2_new);
			f32 dq[4]; q_between(b2_cur, b2_new, dq);
			f32 g[4]; global_to_quat(&globals[mid*16], g);
			f32 g_new[4]; q_mul(dq, g, g_new);
			set_global_rotation(sk, locals, globals.data(), mid, g_new, 1.f);
		}

		// 限位钳制：limits[i] ↔ joints[i+1]（mid、tip）
		for (u32 i{ 0 }; i + 1 < in.chain->joints.size(); ++i)
		{
			if (i >= in.chain->limits.size()) break;
			const u32 j{ in.chain->joints[i + 1] };
			if (in.chain->limits[i].kind == ik_limit::hinge1dof)
				clamp_local_rotation_hinge(in.chain->limits[i], &locals[j*10+3]);
		}
		return state;	// 钳带外（拉伸/塌缩）= unreachable；带内 = reached
	}

	ik_state solve_ccd_ik(const ik_solve_input& in)
	{
		if (!(in.weight >= 1.f)) return solve_weighted(in, &solve_ccd_ik);
		const skeleton_data& sk{ *in.skeleton };
		if (!validate_chain(sk, *in.chain)) return ik_state::invalid;
		const u32 n{ (u32)sk.joints.size() };
		std::vector<f32> globals((size_t)n * 16);

		const u32 count{ (u32)in.chain->joints.size() };
		const u32 tip{ in.chain->joints[count - 1] };
		ik_state state{ ik_state::invalid };

		for (u32 iter{ 0 }; iter < ik_max_iterations; ++iter)
		{
			compute_globals(sk, in.locals, globals.data());
			f32 e[3]{ globals[tip*16+12], globals[tip*16+13], globals[tip*16+14] };
			f32 dv[3]; sub3(in.target, e, dv);
			const f32 err{ len3(dv) };
			if (iter == 0) state = ik_state::reached;
			if (err <= ik_position_tolerance) return ik_state::reached;

			// 从末端前一关节往根逐级旋转
			for (u32 ci{ count - 1 }; ci-- > 0;)
			{
				const u32 j{ in.chain->joints[ci] };
				f32 jp[3]{ globals[j*16+12], globals[j*16+13], globals[j*16+14] };
				f32 je[3]; sub3(e, jp, je); norm3(je);
				f32 jt[3]; sub3(in.target, jp, jt); norm3(jt);
				if (len3(jt) < kEps) continue;
				// 当前骨向：关节全局旋转作用于其子骨方向（用 j→e 近似）
				(void)je;
				f32 jd[3]{ je[0], je[1], je[2] };
				f32 dq[4]; q_between(jd, jt, dq);
				// 阻尼：单关节单步角上限——无阻尼 CCD 在平面对称链上会两侧过冲
				// 振荡；限步后收敛单调。小残差（<10×容差）时解除限步，否则收尾
				// 渐近太慢、16 轮封顶内到不了 1e-4。
				{
					const f32 half_cos{ std::min(std::fabs(dq[3]), 1.f) };
					const f32 half_ang{ std::acos(half_cos) };
					if (half_ang > ik_ccd_max_step_rad * 0.5f && len3(dv) > ik_position_tolerance * 10.f)
					{
						const f32 s{ std::sin(ik_ccd_max_step_rad * 0.5f) / std::sin(half_ang) };
						dq[0]*=s; dq[1]*=s; dq[2]*=s; dq[3]=half_cos;
						q_normalize(dq);
					}
				}
				f32 g[4]; global_to_quat(&globals[j*16], g);
				f32 g_new[4]; q_mul(dq, g, g_new);
				set_global_rotation(sk, in.locals, globals.data(), j, g_new, 1.f);
				// 限位钳制（limits[ci] 作用在链内第 ci 个关节（非根即第 ci+1 关节？——
				// 契约：limits 对齐 joints[1..]）
				const u32 li{ ci };	// joints[ci] 是链内第 ci 个关节；其限位索引 = ci（含根时）
				if (ci >= 1 && li - 1 < in.chain->limits.size()
					&& in.chain->limits[li-1].kind == ik_limit::hinge1dof)
					clamp_local_rotation_hinge(in.chain->limits[li-1], &in.locals[j*10+3]);
				compute_globals(sk, in.locals, globals.data());
				e[0]=globals[tip*16+12]; e[1]=globals[tip*16+13]; e[2]=globals[tip*16+14];
				f32 dv2[3]; sub3(in.target, e, dv2);
				if (len3(dv2) <= ik_position_tolerance) return ik_state::reached;
			}
			state = ik_state::unreachable;	// 迭代封顶仍未达 = 视作不可达（伸直到极限）
		}
		return state;
	}

	ik_state solve_fabrik_ik(const ik_solve_input& in)
	{
		if (!(in.weight >= 1.f)) return solve_weighted(in, &solve_fabrik_ik);
		const skeleton_data& sk{ *in.skeleton };
		if (!validate_chain(sk, *in.chain)) return ik_state::invalid;
		const u32 count{ (u32)in.chain->joints.size() };
		const u32 n{ (u32)sk.joints.size() };
		std::vector<f32> globals((size_t)n * 16);
		compute_globals(sk, in.locals, globals.data());

		// 位置域迭代
		std::vector<f32> pts(count * 3);
		for (u32 i{ 0 }; i < count; ++i)
		{
			const u32 j{ in.chain->joints[i] };
			pts[i*3]=globals[j*16+12]; pts[i*3+1]=globals[j*16+13]; pts[i*3+2]=globals[j*16+14];
		}
		f32 lens[15]{};
		for (u32 i{ 0 }; i + 1 < count; ++i)
		{
			f32 d[3]; sub3(&pts[(i+1)*3], &pts[i*3], d);
			lens[i] = len3(d);
		}
		const u32 root{ in.chain->joints[0] };
		f32 root_pos[3]{ globals[root*16+12], globals[root*16+13], globals[root*16+14] };

		// 退化破对称：中间关节与 root→target 共线时，FABRIK 的前后向迭代落在不动点上，
		// 永远不会弯折（直臂沿轴指向目标即是此情形）。此时以极向量在轴的正交面上的方向
		// 为弯曲侧，对共线中间关节做一次确定性偏移（与 twoBone 的 pole 选支语义一致）。
		// 非共线时不干预，保持既有收敛路径。
		{
			f32 axis[3]; sub3(in.target, root_pos, axis);
			if (len3(axis) > kEps)
			{
				norm3(axis);
				f32 side[3]{ in.pole[0], in.pole[1], in.pole[2] };
				const f32 pd{ dot3(side, axis) };
				for (u32 k{ 0 }; k < 3; ++k) side[k] -= axis[k] * pd;
				if (len3(side) < kEps)
				{
					// pole 缺失或与轴平行：取与轴不平行的确定性基向量
					const bool x_parallel{ std::fabs(axis[0]) > 0.9f };
					const f32 alt[3]{ x_parallel ? 0.f : 1.f, 0.f, x_parallel ? 1.f : 0.f };
					const f32 ad{ dot3(alt, axis) };
					for (u32 k{ 0 }; k < 3; ++k) side[k] = alt[k] - axis[k] * ad;
				}
				if (len3(side) >= kEps)
				{
					norm3(side);
					for (u32 i{ 1 }; i + 1 < count; ++i)
					{
						f32 rel[3]; sub3(&pts[i*3], root_pos, rel);
						const f32 along{ dot3(rel, axis) };
						f32 perp[3]{ rel[0] - axis[0]*along, rel[1] - axis[1]*along, rel[2] - axis[2]*along };
						if (len3(perp) > kEps * 10.f) continue;	// 已非共线
						const f32 bend{ 0.5f * std::min(lens[i - 1], lens[i]) };
						for (u32 k{ 0 }; k < 3; ++k) pts[i*3 + k] = root_pos[k] + axis[k] * along + side[k] * bend;
					}
				}
			}
		}

		ik_state state{ ik_state::reached };
		for (u32 iter{ 0 }; iter < ik_max_iterations; ++iter)
		{
			// backward
			memcpy(&pts[(count-1)*3], in.target, sizeof(f32)*3);
			for (u32 i{ count - 1 }; i-- > 0;)
			{
				f32 d[3]; sub3(&pts[i*3], &pts[(i+1)*3], d);
				const f32 l{ len3(d) };
				if (l < kEps) continue;
				const f32 s{ lens[i] / l };
				pts[i*3]  = pts[(i+1)*3]   + d[0]*s;
				pts[i*3+1]= pts[(i+1)*3+1] + d[1]*s;
				pts[i*3+2]= pts[(i+1)*3+2] + d[2]*s;
			}
			// forward（根钉住）
			memcpy(&pts[0], root_pos, sizeof(f32)*3);
			for (u32 i{ 0 }; i + 1 < count; ++i)
			{
				f32 d[3]; sub3(&pts[(i+1)*3], &pts[i*3], d);
				const f32 l{ len3(d) };
				if (l < kEps) continue;
				const f32 s{ lens[i] / l };
				pts[(i+1)*3]  = pts[i*3]   + d[0]*s;
				pts[(i+1)*3+1]= pts[i*3+1] + d[1]*s;
				pts[(i+1)*3+2]= pts[i*3+2] + d[2]*s;
			}
			f32 dv[3]; sub3(&pts[(count-1)*3], in.target, dv);
			if (len3(dv) <= ik_position_tolerance) { state = ik_state::reached; break; }
			state = ik_state::unreachable;
		}

		// 回写：每段方向 → 全局旋转增量（同 twoBone 的 per-joint 方案）
		for (u32 i{ 0 }; i + 1 < count; ++i)
		{
			const u32 j{ in.chain->joints[i] };
			const u32 c{ in.chain->joints[i + 1] };
			compute_globals(sk, in.locals, globals.data());
			f32 g[4]; global_to_quat(&globals[j*16], g);
			// 当前段方向 = 链内子关节与本关节的实际全局位置差。与骨骼 bind 轴向无关；
			// 早先用 g·(1,0,0) 近似，仅对沿 X 轴的骨骼正确，Y/Z 向骨骼会整体偏转。
			f32 cur[3]; sub3(&globals[c*16+12], &globals[j*16+12], cur);
			if (len3(cur) < kEps) continue;
			norm3(cur);
			f32 seg[3]; sub3(&pts[(i+1)*3], &pts[i*3], seg);
			if (len3(seg) < kEps) continue;
			norm3(seg);
			f32 dq[4]; q_between(cur, seg, dq);
			f32 g_new[4]; q_mul(dq, g, g_new);
			set_global_rotation(sk, in.locals, globals.data(), j, g_new, 1.f);	// 满权重；混合由 solve_weighted 负责
		}
		return state;
	}

	ik_state solve_look_at(const ik_solve_input& in)
	{
		const skeleton_data& sk{ *in.skeleton };
		if (in.chain->joints.empty() || !validate_chain(sk, *in.chain)) return ik_state::invalid;
		const u32 j{ in.chain->joints[0] };
		const u32 n{ (u32)sk.joints.size() };
		std::vector<f32> globals((size_t)n * 16);
		compute_globals(sk, in.locals, globals.data());

		f32 jp[3]{ globals[j*16+12], globals[j*16+13], globals[j*16+14] };
		f32 want[3]; sub3(in.target, jp, want);
		const f32 dist{ len3(want) };
		if (dist < kEps) return ik_state::invalid;
		norm3(want);

		// 局部 aim_axis → 全局
		f32 aim[3]{ in.target[0], in.target[1], in.target[2] };
		(void)aim;
		// 契约缺省 aim=+x；如需自定义轴经 RigProfile lookAts（S2 后续接线），此处
		// 先固定 +x（与求解器测试夹具一致）。
		f32 cur[3]{ 1.f, 0.f, 0.f };
		f32 g[4]; global_to_quat(&globals[j*16], g);
		q_rotate(g, cur); norm3(cur);
		f32 dq[4]; q_between(cur, want, dq);
		f32 g_new[4]; q_mul(dq, g, g_new);
		if (in.weight < 1.f) q_slerp(g, g_new, in.weight, g_new);
		set_global_rotation(sk, in.locals, globals.data(), j, g_new, 1.f);
		return ik_state::reached;
	}
} // namespace prism::animation
