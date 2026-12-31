// Compute Skinning Pass GPU/CPU parity on the backend selected by CTest.
//
//   * CPU 参考 = Engine/Animation/AnimationRuntime.cpp::skin_vertices_cpu
//     （直接调用；骨架 2 关节 root identity / tip T(1,0,0)）。
//   * GPU 路径 = prism::graphics::animation::dispatch_skinning（统一 RHI
//     compute pass；MSL kernel 数学与 CPU 逐项一致）。
//   * 夹具：12 顶点 × 2 关节，蒙皮矩阵手写 f32[32]（Rz 37°/Ry -24° 旋转 +
//     平移，列主序；不跑 FK）。权重覆盖 root-only / 0.5+0.5 混合 / tip-only /
//     越界关节防御跳过 / 零法线退化分支。
//   * 门禁：位置 36 分量 + 法线 36 分量逐项 ≤1e-6（相对/绝对混合容差），
//     打印最大误差。
//
// 结构与 EngineTest/UnitTests/RHI/Core/TestMetalAnalyticLightVisibility.cpp
// 同款（MetalGPU 守卫 + TestSuite/TestCase + check 抛异常）。
#include "../TestFramework.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIResource.h"
#include "Graphics/Animation/SkinningPass.h"
#include "Animation/AnimationAssets.h"
#include "Animation/AnimationRuntime.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

using namespace prism;
using namespace prism::graphics::rhi;
using namespace Engine::Test;

// 注意：prism::animation（CPU 运行时）与 prism::graphics::animation（GPU
// pass）同名——本文件不引 using namespace prism::graphics，CPU 侧统一用
// `animation::`（经 prism 解析），GPU pass 侧全限定，避免二义性。

namespace
{

	inline void check(bool ok, const char* msg)
	{
		if (!ok) throw std::runtime_error(msg);
	}

	constexpr f32 kPi{ 3.14159265358979323846f };
	constexpr u32 kVertexCount{ 12 };
	constexpr u32 kJointCount{ 2 };
	RHIPlatform test_platform{ RHIPlatform::Metal };

	// ---- 夹具（权重模式同 TestAnimationRuntime：src=v%6 行两遍）----
	// 源 0-1 → root:1；2-3 → root:0.5/tip:0.5；4-5 → tip:1。
	// with_guard 时 v10 例外：root:0.25 + 越界关节 3:0.75（防御跳过对账；
	// 该顶点权重和 <1，identity 锚点用 with_guard=false 的纯夹具）。
	std::vector<animation::skin_vertex> build_skin(bool with_guard = true)
	{
		std::vector<animation::skin_vertex> skin(kVertexCount);
		for (u32 v{ 0 }; v < kVertexCount; ++v)
		{
			const u32 src{ v % 6 };
			const f32 wr{ (src < 2) ? 1.f : (src < 4 ? 0.5f : 0.f) };
			const f32 wt{ (src >= 4) ? 1.f : (src >= 2 ? 0.5f : 0.f) };
			animation::skin_vertex sv{};
			sv.joints[0] = 0; sv.joints[1] = 1; sv.joints[2] = 0; sv.joints[3] = 0;
			sv.weights[0] = wr; sv.weights[1] = wt; sv.weights[2] = 0.f; sv.weights[3] = 0.f;
			skin[v] = sv;
		}
		if (with_guard)
		{
			animation::skin_vertex& guard{ skin[10] };
			guard.joints[0] = 0; guard.joints[1] = 3; guard.joints[2] = 0; guard.joints[3] = 0;
			guard.weights[0] = 0.25f; guard.weights[1] = 0.75f; guard.weights[2] = 0.f; guard.weights[3] = 0.f;
		}
		return skin;
	}

	std::vector<f32> build_positions()
	{
		std::vector<f32> p(kVertexCount * 3);
		for (u32 v{ 0 }; v < kVertexCount; ++v)
		{
			p[v * 3 + 0] = -0.5f + 0.2f * (f32)v;
			p[v * 3 + 1] = ((f32)(v % 3) - 1.f) * 0.375f;
			p[v * 3 + 2] = (v % 2) ? 0.125f : -0.625f;
		}
		return p;
	}

	// 源法线（蒙皮 kernel 就地变换的输入）；v11 = 零法线（退化分支对账）。
	std::vector<f32> build_normals()
	{
		std::vector<f32> n(kVertexCount * 3);
		for (u32 v{ 0 }; v < kVertexCount; ++v)
		{
			f32 x{ (f32)(v % 4) - 1.5f }, y{ (f32)((v + 1) % 3) - 1.f }, z{ (v % 2) ? 0.5f : -1.f };
			const f32 len{ std::sqrt(x * x + y * y + z * z) };
			if (len > 1e-12f) { x /= len; y /= len; z /= len; }
			n[v * 3 + 0] = x; n[v * 3 + 1] = y; n[v * 3 + 2] = z;
		}
		n[11 * 3 + 0] = 0.f; n[11 * 3 + 1] = 0.f; n[11 * 3 + 2] = 0.f;
		return n;
	}

	// ---- 手写蒙皮矩阵（列主序；旋转 + 平移，不跑 FK）----
	void mat_rz(f32 deg, f32 tx, f32 ty, f32 tz, f32 out[16])
	{
		const f32 r{ deg * kPi / 180.f };
		const f32 c{ std::cos(r) }, s{ std::sin(r) };
		std::memset(out, 0, sizeof(f32) * 16);
		out[0] = c;		out[1] = s;		out[2] = 0.f;	// col0
		out[4] = -s;	out[5] = c;		out[6] = 0.f;	// col1
		out[8] = 0.f;	out[9] = 0.f;	out[10] = 1.f;	// col2
		out[12] = tx;	out[13] = ty;	out[14] = tz; out[15] = 1.f;
	}

	void mat_ry(f32 deg, f32 tx, f32 ty, f32 tz, f32 out[16])
	{
		const f32 r{ deg * kPi / 180.f };
		const f32 c{ std::cos(r) }, s{ std::sin(r) };
		std::memset(out, 0, sizeof(f32) * 16);
		out[0] = c;		out[1] = 0.f;	out[2] = -s;	// col0
		out[4] = 0.f;	out[5] = 1.f;	out[6] = 0.f;	// col1
		out[8] = s;		out[9] = 0.f;	out[10] = c;	// col2
		out[12] = tx;	out[13] = ty;	out[14] = tz; out[15] = 1.f;
	}

	// 骨架（skin_vertices_cpu 只消费 joints.size()/skin 表；bind 字段填
	// identity 仅作语义完整）。
	animation::skeleton_data build_skeleton(const std::vector<animation::skin_vertex>& skin)
	{
		animation::skeleton_data skel{};
		skel.joints.resize(kJointCount);
		std::memset(&skel.joints[0], 0, sizeof(animation::skeleton_joint) * kJointCount);
		skel.joints[0].parent = animation::invalid_joint;
		skel.joints[1].parent = 0;
		skel.joints[0].inverse_bind[0] = skel.joints[0].inverse_bind[5] =
			skel.joints[0].inverse_bind[10] = skel.joints[0].inverse_bind[15] = 1.f;
		skel.joints[1].inverse_bind[0] = skel.joints[1].inverse_bind[5] =
			skel.joints[1].inverse_bind[10] = skel.joints[1].inverse_bind[15] = 1.f;
		std::strncpy(skel.joints[0].name, "joint_root", sizeof(skel.joints[0].name) - 1);
		std::strncpy(skel.joints[1].name, "joint_tip", sizeof(skel.joints[1].name) - 1);
		skel.vertex_count = kVertexCount;
		skel.skin = skin;
		return skel;
	}

	// ---- Metal GPU 守卫（同 TestMetalAnalyticLightVisibility 模式）----
	struct SkinningGPU
	{
		SkinningGPU(const SkinningGPU&) = delete;
		SkinningGPU& operator=(const SkinningGPU&) = delete;
		RHIDeviceBase* base = nullptr;
		std::vector<ResourceHandle> buffers;

		SkinningGPU()
		{
			DeviceDesc d{};
			d.platform = test_platform;
			d.enableValidation = true;
			d.enableDebug = true;
			base = CreateRHIDevice(d);
			check(base != nullptr, "skinning test device init");
		}
		~SkinningGPU()
		{
			if (!base) return;
			prism::graphics::animation::shutdown_skinning_pass(base);
			for (auto b : buffers) base->DestroyBuffer(b);
			DestroyRHIDevice(base);
		}

		ResourceHandle buffer(size_t bytes, GPUMemoryUsage usage, const void* data = nullptr, bool writable = false)
		{
			BufferDesc b{};
			b.size = std::max<size_t>(bytes, 16u);
			b.type = usage == GPUMemoryUsage::Readback ? BufferType::Unknown : BufferType::Raw;
			b.memoryUsage = usage;
			b.usage = usage;
			if (usage != GPUMemoryUsage::Readback) b.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
			if (writable) b.bindFlags |= static_cast<u32>(ResourceUsage::UnorderedAccess);
			b.name = "AnimationSkinningTest";
			auto h = base->CreateBuffer(b);
			check(h != handles::INVALID_RESOURCE, "CreateBuffer");
			buffers.push_back(h);
			if (data && bytes > 0) check(base->UpdateBufferData(h, data, bytes, 0), "Upload test buffer");
			return h;
		}

		std::vector<f32> readback(ResourceHandle src, size_t floatCount)
		{
			const size_t bytes{ floatCount * sizeof(f32) };
			auto rb = buffer(bytes, GPUMemoryUsage::Readback);
			auto cmd = base->CreateCommandBuffer(CommandQueueType::Graphics);
			auto* c = GetCommandBuffer(cmd);
			check(c != nullptr, "Get command buffer");
			check(c->Reset() && c->Begin(), "Begin readback command buffer");
			c->CopyBuffer(src, rb, 0, 0, bytes);
			check(c->End() && c->Submit(0) && c->WaitForCompletion(), "Complete readback copy");
			base->DestroyCommandBuffer(cmd);
			auto* data = static_cast<const f32*>(base->MapBuffer(rb, 0, bytes));
			check(data != nullptr, "Map readback");
			std::vector<f32> result(data, data + floatCount);
			base->UnmapBuffer(rb);
			return result;
		}
	};

	// ---- CPU 参考（直接调用引擎实现；out_normals 就地语义：先灌源法线）----
	void run_cpu(const animation::skeleton_data& skel, const std::vector<f32>& matrices,
	             const std::vector<f32>& positions, const std::vector<f32>& srcNormals,
	             std::vector<f32>& outPositions, std::vector<f32>& outNormals)
	{
		outPositions.assign(kVertexCount * 3, 0.f);
		outNormals = srcNormals;
		animation::skin_vertices_cpu(skel, skel.skin.data(), positions.data(), kVertexCount,
			matrices.data(), outPositions.data(), outNormals.data());
	}

	// 逐分量对账：|gpu-cpu| <= 1e-6 * max(1, |cpu|)；返回最大绝对/相对误差。
	void verify_parity(const std::vector<f32>& cpu, const std::vector<f32>& gpu,
	                   const char* label, f32& maxAbs, f32& maxRel)
	{
		check(cpu.size() == gpu.size(), "parity size mismatch");
		for (size_t i{ 0 }; i < cpu.size(); ++i)
		{
			const f32 diff{ std::fabs(gpu[i] - cpu[i]) };
			const f32 denom{ std::max(1.f, std::fabs(cpu[i])) };
			const f32 rel{ diff / denom };
			if (diff > maxAbs) maxAbs = diff;
			if (rel > maxRel) maxRel = rel;
			if (!(diff <= 1e-6f * denom))
			{
				throw std::runtime_error(std::string(label) + " component " + std::to_string(i) +
					": cpu=" + std::to_string(cpu[i]) + " gpu=" + std::to_string(gpu[i]) +
					" abs_err=" + std::to_string(diff));
			}
		}
	}

	// 基线锚：identity 矩阵下 CPU 参考应原样返回位置与（已归一化的）法线。
	TestResult runIdentityAnchor()
	{
		const auto skin{ build_skin(/*with_guard=*/false) };
		const auto skel{ build_skeleton(skin) };
		const auto positions{ build_positions() };
		const auto normals{ build_normals() };
		std::vector<f32> identity(kJointCount * 16);
		for (u32 j{ 0 }; j < kJointCount; ++j)
		{
			identity[j * 16 + 0] = identity[j * 16 + 5] = identity[j * 16 + 10] = identity[j * 16 + 15] = 1.f;
		}
		std::vector<f32> cpuPos, cpuNor;
		run_cpu(skel, identity, positions, normals, cpuPos, cpuNor);
		for (u32 i{ 0 }; i < kVertexCount * 3; ++i)
		{
			check(std::fabs(cpuPos[i] - positions[i]) <= 1e-6f, "identity position anchor");
			check(std::fabs(cpuNor[i] - normals[i]) <= 1e-6f, "identity normal anchor");
		}
		std::cout << "[SKINNING_ANCHOR] identity CPU reference returned input unchanged ("
			<< kVertexCount << " verts)\n";
		return TestResult::Passed;
	}

	// 主对账：CPU skin_vertices_cpu vs GPU dispatch_skinning（两次 dispatch
	// 覆盖管线缓存复用路径）。
	TestResult runGpuCpuParity()
	{
		const auto skin{ build_skin() };
		const auto skel{ build_skeleton(skin) };
		const auto positions{ build_positions() };
		const auto normals{ build_normals() };

		// 手写蒙皮矩阵 f32[32]：root=Rz(37°)+T(0.25,-0.5,0.75)；
		// tip=Ry(-24°)+T(1.1,0.3,-0.4)（列主序）
		std::vector<f32> matrices(kJointCount * 16);
		mat_rz(37.f, 0.25f, -0.5f, 0.75f, &matrices[0]);
		mat_ry(-24.f, 1.1f, 0.3f, -0.4f, &matrices[16]);

		std::vector<f32> cpuPos, cpuNor;
		run_cpu(skel, matrices, positions, normals, cpuPos, cpuNor);

		SkinningGPU gpu;
		const auto posBuf = gpu.buffer(positions.size() * sizeof(f32), GPUMemoryUsage::Static, positions.data());
		const auto skinBuf = gpu.buffer(skin.size() * sizeof(animation::skin_vertex), GPUMemoryUsage::Static, skin.data());
		const auto matBuf = gpu.buffer(matrices.size() * sizeof(f32), GPUMemoryUsage::Static, matrices.data());
		// 输出缓冲灌毒值：未写入的槽位会在对账中显式爆掉
		const std::vector<f32> poison(kVertexCount * 3, 1e30f);
		const auto outPos = gpu.buffer(poison.size() * sizeof(f32), GPUMemoryUsage::Dynamic, poison.data(), true);
		const auto outNor = gpu.buffer(normals.size() * sizeof(f32), GPUMemoryUsage::Dynamic, normals.data(), true);

		prism::graphics::animation::SkinningDispatchInputs inputs{};
		inputs.positions = posBuf;
		inputs.skin = skinBuf;
		inputs.matrices = matBuf;
		inputs.out_positions = outPos;
		inputs.out_normals = outNor;
		inputs.vertex_count = kVertexCount;
		inputs.joint_count = kJointCount;

		check(prism::graphics::animation::dispatch_skinning(gpu.base, inputs), "dispatch_skinning #1");
		auto gpuPos = gpu.readback(outPos, kVertexCount * 3);
		auto gpuNor = gpu.readback(outNor, kVertexCount * 3);

		// 第二次 dispatch（管线缓存复用）+ 毒值重灌验证全量覆写。
		// out_normals 是就地输入：重灌源法线（否则二次变换已变换的法线）。
		check(gpu.base->UpdateBufferData(outPos, poison.data(), poison.size() * sizeof(f32), 0), "re-poison out_positions");
		check(gpu.base->UpdateBufferData(outNor, normals.data(), normals.size() * sizeof(f32), 0), "re-upload source normals");
		check(prism::graphics::animation::dispatch_skinning(gpu.base, inputs), "dispatch_skinning #2 (cached pipeline)");
		gpuPos = gpu.readback(outPos, kVertexCount * 3);
		gpuNor = gpu.readback(outNor, kVertexCount * 3);

		f32 maxAbsPos{ 0.f }, maxRelPos{ 0.f }, maxAbsNor{ 0.f }, maxRelNor{ 0.f };
		verify_parity(cpuPos, gpuPos, "positions", maxAbsPos, maxRelPos);
		verify_parity(cpuNor, gpuNor, "normals", maxAbsNor, maxRelNor);

		std::cout << "[SKINNING_PARITY] verts=" << kVertexCount << " joints=" << kJointCount
			<< " max_abs_err pos=" << maxAbsPos << " nor=" << maxAbsNor
			<< " max_rel_err pos=" << maxRelPos << " nor=" << maxRelNor
			<< " (gate 1e-6)\n";
		return TestResult::Passed;
	}

	TestResult runPackedVertexParity()
	{
		struct Vertex {
			f32 position[3];
			u32 signs, normal, tangent;
			f32 uv[2];
		};
		static_assert(sizeof(Vertex) == 32);
		const auto skel = build_skeleton(build_skin(false));
		const auto positions = build_positions();
		std::vector<Vertex> vertices(kVertexCount);
		std::vector<f32> normals(kVertexCount * 3);
		const f32 xy{ 32768.f / 32767.5f - 1.f };
		for (u32 i = 0; i < kVertexCount; ++i) {
			const auto* p = positions.data() + i * 3;
			vertices[i] = {{p[0], p[1], p[2]}, 0x03112233u, 0x80008000u, 0x8000FFFFu, {0.125f, 0.75f}};
			normals[3 * i] = normals[3 * i + 1] = xy;
			normals[3 * i + 2] = std::sqrt(1.f - 2.f * xy * xy);
		}
		std::vector<f32> matrices(kJointCount * 16);
		mat_ry(112.f, .25f, -.5f, .75f, matrices.data());
		mat_ry(-24.f, 1.1f, .3f, -.4f, matrices.data() + 16);
		std::vector<f32> cpuPositions, cpuNormals;
		run_cpu(skel, matrices, positions, normals, cpuPositions, cpuNormals);

		SkinningGPU gpu;
		const auto input = gpu.buffer(vertices.size() * sizeof(Vertex), GPUMemoryUsage::Static, vertices.data());
		const auto weights = gpu.buffer(skel.skin.size() * sizeof(animation::skin_vertex), GPUMemoryUsage::Static, skel.skin.data());
		const auto pose = gpu.buffer(matrices.size() * sizeof(f32), GPUMemoryUsage::Static, matrices.data());
		const auto output = gpu.buffer(vertices.size() * sizeof(Vertex), GPUMemoryUsage::Dynamic, nullptr, true);
		const auto scratch = gpu.buffer(16, GPUMemoryUsage::Dynamic, nullptr, true);
		check(prism::graphics::animation::dispatch_skinning(gpu.base,
			{input, weights, pose, output, scratch, kVertexCount, kJointCount, true}), "dispatch packed vertices");
		const auto packed = gpu.readback(output, kVertexCount * 8);
		for (u32 i = 0; i < kVertexCount; ++i) {
			Vertex deformed{};
			std::memcpy(&deformed, packed.data() + i * 8, sizeof(Vertex));
			for (u32 axis = 0; axis < 3; ++axis)
				check(std::fabs(deformed.position[axis] - cpuPositions[i * 3 + axis]) <= 1e-6f, "packed position");
			const f32 nx = f32(deformed.normal & 0xFFFFu) / 32767.5f - 1.f;
			const f32 ny = f32(deformed.normal >> 16) / 32767.5f - 1.f;
			check(std::fabs(nx - cpuNormals[i * 3]) < 4e-5f && std::fabs(ny - cpuNormals[i * 3 + 1]) < 4e-5f,
				"packed normal direction");
			check(((deformed.signs & (2u << 24)) != 0) == (cpuNormals[i * 3 + 2] > 0), "packed normal sign");
			check((deformed.signs & ~(6u << 24)) == (vertices[i].signs & ~(6u << 24)), "color and handedness preserved");
			check(deformed.uv[0] == vertices[i].uv[0] && deformed.uv[1] == vertices[i].uv[1], "UV preserved");
		}

		constexpr u32 first = 3, total = kVertexCount + first + 2;
		const std::vector<f32> staticPositions(total * 3, 11.0f);
		const std::vector<f32> staticElements(total * 6, 12.0f);
		const auto positionsOut = gpu.buffer(total * 12, GPUMemoryUsage::Dynamic, staticPositions.data(), true);
		const auto elementsOut = gpu.buffer(total * 24, GPUMemoryUsage::Dynamic, staticElements.data(), true);
		check(prism::graphics::animation::dispatch_skinning(gpu.base,
			{input, weights, pose, positionsOut, elementsOut, kVertexCount, kJointCount, true, first}),
			"dispatch into merged draw buffers");
		const auto mergedPositions = gpu.readback(positionsOut, total * 3);
		const auto mergedElements = gpu.readback(elementsOut, total * 6);
		for (u32 i = 0; i < total; ++i) {
			const auto* p = mergedPositions.data() + i * 3;
			const auto* e = mergedElements.data() + i * 6;
			if (i < first || i >= first + kVertexCount) {
				check(std::equal(p, p + 3, staticPositions.data() + i * 3), "other instance positions unchanged");
				check(std::equal(e, e + 6, staticElements.data() + i * 6), "other instance elements unchanged");
				continue;
			}
			Vertex deformed{};
			std::memcpy(&deformed, packed.data() + (i - first) * 8, sizeof(Vertex));
			check(std::equal(p, p + 3, deformed.position), "merged position matches packed output");
			check(std::bit_cast<u32>(e[0]) == deformed.signs, "merged color and signs match packed output");
			check(std::bit_cast<u32>(e[1]) == ((deformed.normal << 16) | (deformed.normal >> 16)), "merged normal order");
			check(std::bit_cast<u32>(e[2]) == ((deformed.tangent << 16) | (deformed.tangent >> 16)), "merged tangent order");
			check(std::equal(e + 3, e + 6, staticElements.data() + i * 6 + 3), "merged UV and padding unchanged");
		}
		// Two draws in one submission must retain different destination offsets.
		// Rebind both descriptors after the fence to simulate a bank rotation.
		if (test_platform == RHIPlatform::Metal || test_platform == RHIPlatform::Vulkan) {
			namespace skin = prism::graphics::animation;
			skin::SkinningBindings bindings[2]{};
			constexpr u32 size = total + kVertexCount;
			const std::vector<f32> pos(size * 3, 11.0f), elem(size * 6, 12.0f);
			for (u32 bank = 0; bank < 2; ++bank) {
				const auto dst = gpu.buffer(size * 12, GPUMemoryUsage::Dynamic, pos.data(), true);
				const auto attr = gpu.buffer(size * 24, GPUMemoryUsage::Dynamic, elem.data(), true);
				const auto cmd = gpu.base->CreateCommandBuffer(CommandQueueType::Graphics);
				auto* c = GetCommandBuffer(cmd);
				check(c && c->Reset() && c->Begin(), "begin shared skinning command");
				for (u32 j = 0; j < 2; ++j) {
					check(skin::record_skinning(gpu.base, *c,
						{input, weights, pose, dst, attr, kVertexCount, kJointCount, true, first + j * kVertexCount},
						bindings[j ^ bank]), "record independent skinning range");
				}
				check(c->End() && c->Submit(0) && c->WaitForCompletion(), "submit shared skinning command");
				gpu.base->DestroyCommandBuffer(cmd);
				const auto p = gpu.readback(dst, size * 3);
				const auto e = gpu.readback(attr, size * 6);
				for (u32 i = 0; i < size; ++i) {
					const u32 src = i < first + kVertexCount ? i : i - kVertexCount;
					check(!std::memcmp(&p[i * 3], &mergedPositions[src * 3], 12), "recorded position matches sync");
					check(!std::memcmp(&e[i * 6], &mergedElements[src * 6], 24), "recorded attributes match sync");
				}
			}
			for (auto& binding : bindings) skin::release_skinning_bindings(*gpu.base, binding);
		}
		return TestResult::Passed;
	}

} // namespace

int main(int argc, char** argv)
{
	const std::string backend = argc == 2 ? argv[1] : "metal";
	if (backend == "metal") test_platform = RHIPlatform::Metal;
	else if (backend == "vulkan") test_platform = RHIPlatform::Vulkan;
	else if (backend == "d3d12") test_platform = RHIPlatform::D3D12;
	else if (backend == "dawn") test_platform = RHIPlatform::Dawn;
	else return 2;
	auto suite = std::make_shared<TestSuite>(backend + " animation skinning");
	suite->AddTestCase(TestCase("cpu_identity_anchor", runIdentityAnchor));
	suite->AddTestCase(TestCase("gpu_cpu_skinning_parity", runGpuCpuParity));
	suite->AddTestCase(TestCase("packed_vertex_skinning_parity", runPackedVertexParity));
	TestRunner::RegisterTestSuite(suite);
	const auto results = TestRunner::RunAllSuites();
	return results.totalTests > 0 && results.passedTests == results.totalTests ? 0 : 1;
}
