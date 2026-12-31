#include "Graphics/Animation/SkinningPass.h"

#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/Utilities/CommandGpuTiming.h"
#include "Graphics/Utilities/CPUStallAudit.h"
#include "Graphics/Utils/ShaderRegistry.h"
#include "Animation/AnimationAssets.h"
#include "Engine/Common/CoreLogStream.h"

#include <cstring>
#include <fstream>
#include <mutex>
#include <unordered_map>

namespace prism::graphics::animation
{
	using namespace rhi;

	namespace
	{
		// GPU/CPU ABI 对账锚：MSL SkinVertex 与 AnimationAssets.h skin_vertex
		// 必须同布局（u16 joints[4] + f32 weights[4] = 24 B，对齐 4）。
		static_assert(sizeof(prism::animation::skin_vertex) == 24,
			"skin_vertex layout must match the MSL SkinVertex ABI (24 bytes)");

		// ---- Skinning kernel（MSL 文本；Metal 后端 CreateShader 从源编译，
		// fast-math 固定关闭——见 MetalShader.cpp 的 CompileOptions 设置）----
		// 数学与 skin_vertices_cpu 逐项一致：每权重分别 4x4/3x3 变换后累加，
		// 权重 f32 全精度；矩阵列主序 m[col*4+row]；法线混合后 normalize，
		// len<=1e-12 时保持原值（退化法线不发散）。----
		constexpr const char* kSkinningMSL = R"METAL(
#include <metal_stdlib>
using namespace metal;

// ABI == prism::animation::skin_vertex（u16 joints[4] + f32 weights[4]）
struct SkinVertex {
    ushort joints[4];
    float  weights[4];
};

struct SkinningCounts {
    uint vertexCount;
    uint jointCount;
    uint packedVertices;
    uint firstMergedVertex;
};

float3 unpackDirection(uint xy, bool zPositive) {
    const float2 f = float2(xy & 0xFFFF, xy >> 16) / 32767.5f - 1.0f;
    return float3(f, (zPositive ? 1.0f : -1.0f) * sqrt(max(0.0f, 1.0f - dot(f, f))));
}

uint packDirection(float3 v) {
    const uint2 xy = uint2(clamp(v.xy * 0.5f + 0.5f, 0.0f, 1.0f) * 65535.0f + 0.5f);
    return xy.x | (xy.y << 16);
}

kernel void skinVerticesKernel(
    uint                     gid           [[thread_position_in_grid]],
    device const uint*       positions     [[buffer(0)]],
    device const SkinVertex* skin          [[buffer(1)]],
    device const float*      matrices      [[buffer(2)]],
    device uint*             outPositions  [[buffer(3)]],
    device uint*             outNormals    [[buffer(4)]],
    constant SkinningCounts& counts        [[buffer(5)]])
{
    if (gid >= counts.vertexCount) return;

    const device SkinVertex& sv = skin[gid];
    const bool packed = counts.packedVertices != 0;
    const uint offset = gid * (packed ? 8 : 3);
    const float3 p = float3(as_type<float>(positions[offset]), as_type<float>(positions[offset + 1]),
                            as_type<float>(positions[offset + 2]));
    uint sign = 0;
    float3 n, t = float3(0.0f);
    if (packed) {
        sign = positions[offset + 3];
        n = unpackDirection(positions[offset + 4], (sign & (2u << 24)) != 0);
        t = unpackDirection(positions[offset + 5], (sign & (4u << 24)) != 0);
    } else {
        n = as_type<float3>(uint3(outNormals[offset], outNormals[offset + 1], outNormals[offset + 2]));
    }

    float3 deformedPosition = float3(0.0f);
    float3 deformedNormal = float3(0.0f);
    float3 deformedTangent = float3(0.0f);
    for (uint c = 0; c < 4; ++c)
    {
        const float w = sv.weights[c];
        if (w <= 0.0f) continue;
        const ushort j = sv.joints[c];
        if (j >= counts.jointCount) continue;
        device const float* m = matrices + (size_t)j * 16;
        const float3x3 linear(float3(m[0], m[1], m[2]),
                               float3(m[4], m[5], m[6]),
                               float3(m[8], m[9], m[10]));
        deformedPosition += w * (linear * p + float3(m[12], m[13], m[14]));
        deformedNormal += w * (linear * n);
        if (packed) deformedTangent += w * (linear * t);
    }

    const float normalLength = length(deformedNormal);
    if (normalLength > 1e-12f) deformedNormal /= normalLength;
    const bool merged = counts.firstMergedVertex != 0xFFFFFFFFu;
    const uint mergedVertex = counts.firstMergedVertex + gid;
    const uint positionOffset = merged ? mergedVertex * 3 : offset;
    for (uint i = 0; i < 3; ++i) outPositions[positionOffset + i] = as_type<uint>(deformedPosition[i]);
    if (packed) {
        const float tangentLength = length(deformedTangent);
        if (tangentLength > 1e-12f) deformedTangent /= tangentLength;
        sign = (sign & ~(6u << 24)) |
            ((deformedNormal.z > 0 ? 2u : 0u) << 24) |
            ((deformedTangent.z > 0 ? 4u : 0u) << 24);
        uint normal = packDirection(deformedNormal);
        uint tangent = packDirection(deformedTangent);
        if (merged) {
            const uint elements = mergedVertex * 6;
            outNormals[elements] = sign;
            outNormals[elements + 1] = (normal << 16) | (normal >> 16);
            outNormals[elements + 2] = (tangent << 16) | (tangent >> 16);
        } else {
            outPositions[offset + 3] = sign;
            outPositions[offset + 4] = normal;
            outPositions[offset + 5] = tangent;
            outPositions[offset + 6] = positions[offset + 6];
            outPositions[offset + 7] = positions[offset + 7];
        }
    } else {
        for (uint i = 0; i < 3; ++i) outNormals[offset + i] = as_type<uint>(deformedNormal[i]);
    }
}
)METAL";

		constexpr const char* kSkinningEntry = "skinVerticesKernel";

		// ---- 每设备管线缓存（shader/layout/pipeline + 计数 UBO）----
		struct SkinPipelineCache
		{
			CommandGpuTiming timing;
			ShaderHandle					shader{ handles::INVALID_SHADER };
			DescriptorSetLayoutHandle		setLayout{ handles::INVALID_DESCRIPTOR_SET_LAYOUT };
			PipelineLayoutHandle			pipelineLayout{ handles::INVALID_PIPELINE_LAYOUT };
			PipelineHandle					pipeline{ handles::INVALID_PIPELINE };
			ResourceHandle					countsCB{ handles::INVALID_RESOURCE };
			bool							valid{ false };
		};

		std::mutex& cache_mutex()
		{
			static std::mutex m;
			return m;
		}

		std::unordered_map<RHIDeviceBase*, SkinPipelineCache>& device_caches()
		{
			static std::unordered_map<RHIDeviceBase*, SkinPipelineCache> map;
			return map;
		}

		constexpr u64 min_buffer_range(u64 bytes)
		{
			return bytes < 16 ? 16 : bytes;	// 与 Metal 测试模板的 CreateBuffer 下限一致
		}

		ResourceHandle create_counts(RHIDeviceBase& device)
		{
			BufferDesc countsDesc{};
			countsDesc.size = 16;
			countsDesc.type = BufferType::Constant;
			countsDesc.usage = GPUMemoryUsage::Dynamic;
			countsDesc.memoryUsage = GPUMemoryUsage::Dynamic;
			countsDesc.bindFlags = static_cast<u32>(BufferUsageFlags::Uniform);
			countsDesc.name = "SkinningCountsCB";
			return device.CreateBuffer(countsDesc);
		}

		void destroy_cache(RHIDeviceBase* device, SkinPipelineCache& cache)
		{
			cache.timing.Shutdown(*device);
			if (cache.pipeline != handles::INVALID_PIPELINE) device->DestroyPipeline(cache.pipeline);
			if (cache.pipelineLayout != handles::INVALID_PIPELINE_LAYOUT) device->DestroyPipelineLayout(cache.pipelineLayout);
			if (cache.setLayout != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device->DestroyDescriptorSetLayout(cache.setLayout);
			if (cache.countsCB != handles::INVALID_RESOURCE) device->DestroyBuffer(cache.countsCB);
			if (cache.shader != handles::INVALID_SHADER) device->DestroyShader(cache.shader);
			cache = SkinPipelineCache{};
		}

		// 取（或建）设备缓存。失败时清理半建状态并返回 nullptr。
		SkinPipelineCache* get_or_create_cache(RHIDeviceBase* device)
		{
			const std::lock_guard lock{ cache_mutex() };
			auto& caches{ device_caches() };
			auto it{ caches.find(device) };
			if (it != caches.end())
			{
				return it->second.valid ? &it->second : nullptr;
			}

			SkinPipelineCache cache;

			if (device->GetPlatform() == RHIPlatform::Metal) {
				cache.shader = device->CreateShader(kSkinningMSL, std::strlen(kSkinningMSL),
					ShaderStage::Compute, kSkinningEntry);
			} else {
				using utils::ShaderRegistry;
				const auto path = ShaderRegistry::ResolveShaderPath(
					ShaderRegistry::GetShaderPath(device->GetPlatform(), "Animation/Skinning.comp"));
				std::ifstream input{ path, std::ios::binary };
				const std::string bytes{ std::istreambuf_iterator<char>{input}, {} };
				if (!bytes.empty())
					cache.shader = device->CreateShader(bytes.data(), bytes.size(), ShaderStage::Compute, kSkinningEntry);
			}
			if (cache.shader == handles::INVALID_SHADER)
			{
				PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] CreateShader(skinVerticesKernel) failed" << std::endl;
				destroy_cache(device, cache);
				caches[device] = cache;		// 标记 invalid，避免每帧重试刷日志
				return nullptr;
			}

			// 布局：0-2 SSRV（positions/skin/matrices）、3-4 UAV（输出）、5 计数 UBO
			DescriptorSetLayoutBinding bindings[6] = {
				{ 0, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr },
				{ 1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr },
				{ 2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr },
				{ 3, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr },
				{ 4, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr },
				{ 5, DescriptorType::UniformBuffer,  1, ShaderStage::Compute, nullptr },
			};
			for (u32 i = 0; i < 3; ++i) bindings[i].readonly = true;
			const DescriptorSetLayoutDesc layoutDesc{ 6, bindings };
			cache.setLayout = device->CreateDescriptorSetLayout(layoutDesc);
			if (cache.setLayout == handles::INVALID_DESCRIPTOR_SET_LAYOUT)
			{
				PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] CreateDescriptorSetLayout failed" << std::endl;
				destroy_cache(device, cache);
				caches[device] = cache;
				return nullptr;
			}

			const PipelineLayoutDesc pipelineLayoutDesc{ 1, &cache.setLayout };
			cache.pipelineLayout = device->CreatePipelineLayout(pipelineLayoutDesc);
			if (cache.pipelineLayout == handles::INVALID_PIPELINE_LAYOUT)
			{
				PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] CreatePipelineLayout failed" << std::endl;
				destroy_cache(device, cache);
				caches[device] = cache;
				return nullptr;
			}

			ComputePipelineDesc computeDesc{};
			computeDesc.computeShader = cache.shader;
			computeDesc.layout = cache.pipelineLayout;
			computeDesc.threadGroupSize = { skinning_thread_group_size, 1, 1 };
			cache.pipeline = device->CreateComputePipeline(computeDesc);
			if (cache.pipeline == handles::INVALID_PIPELINE)
			{
				PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] CreateComputePipeline failed" << std::endl;
				destroy_cache(device, cache);
				caches[device] = cache;
				return nullptr;
			}

			// 计数 UBO（vertex/joint count；每 dispatch 前 UpdateBufferData 重传）
			cache.countsCB = create_counts(*device);
			if (cache.countsCB == handles::INVALID_RESOURCE)
			{
				PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] CreateBuffer(SkinningCountsCB) failed" << std::endl;
				destroy_cache(device, cache);
				caches[device] = cache;
				return nullptr;
			}

			cache.valid = true;
			caches[device] = cache;
			return &caches[device];
		}

	} // anonymous namespace

	void release_skinning_bindings(RHIDeviceBase& device, SkinningBindings& bindings)
	{
		if (bindings.set != handles::INVALID_DESCRIPTOR_SET) device.DestroyDescriptorSet(bindings.set);
		if (bindings.counts != handles::INVALID_RESOURCE) device.DestroyBuffer(bindings.counts);
		if (bindings.pose != handles::INVALID_RESOURCE) device.DestroyBuffer(bindings.pose);
		bindings = {};
	}

	static bool dispatch_skinning_impl(RHIDeviceBase* device, const SkinningDispatchInputs& inputs,
		RHICommandBuffer* frame, SkinningBindings* bindings)
	{
		if (!device || !device->IsValid())
		{
			PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] dispatch on invalid device" << std::endl;
			return false;
		}
		if (inputs.vertex_count == 0 || inputs.joint_count == 0)
		{
			PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] invalid counts (vertices="
				<< inputs.vertex_count << " joints=" << inputs.joint_count << ")" << std::endl;
			return false;
		}
		if (inputs.positions == handles::INVALID_RESOURCE || inputs.skin == handles::INVALID_RESOURCE ||
			inputs.matrices == handles::INVALID_RESOURCE || inputs.out_positions == handles::INVALID_RESOURCE ||
			inputs.out_normals == handles::INVALID_RESOURCE)
		{
			PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] invalid buffer handle in SkinningDispatchInputs" << std::endl;
			return false;
		}

		SkinPipelineCache* cache{ get_or_create_cache(device) };
		if (!cache) return false;

		// 计数重传（同一缓存跨不同 mesh 复用）
		struct CountsGPU
		{
			u32 vertexCount;
			u32 jointCount;
			u32 packedVertices;
			u32 firstMergedVertex;
		};
		static_assert(sizeof(CountsGPU) == 16);
		const CountsGPU counts{ inputs.vertex_count, inputs.joint_count, inputs.packed_vertices ? 1u : 0u,
			inputs.first_merged_vertex };
		if (bindings && bindings->counts == handles::INVALID_RESOURCE)
			bindings->counts = create_counts(*device);
		const auto countsBuffer = bindings ? bindings->counts : cache->countsCB;
		if (countsBuffer == handles::INVALID_RESOURCE ||
			!device->UpdateBufferData(countsBuffer, &counts, sizeof(counts), 0))
		{
			PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] UpdateBufferData(counts) failed" << std::endl;
			return false;
		}

		// Rebind the current bank only after the owner has proven slot completion.
		DescriptorSetHandle set = bindings ? bindings->set : handles::INVALID_DESCRIPTOR_SET;
		if (set == handles::INVALID_DESCRIPTOR_SET) {
			set = device->CreateDescriptorSet(DescriptorSetDesc{cache->setLayout});
			if (bindings) bindings->set = set;
		}
		if (set == handles::INVALID_DESCRIPTOR_SET)
		{
			PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] CreateDescriptorSet failed" << std::endl;
			return false;
		}

		const auto vertexBytes = min_buffer_range((u64)inputs.vertex_count * (inputs.packed_vertices ? 32 : 12));
		const bool merged = inputs.first_merged_vertex != u32_invalid_id;
		const auto mergedEnd = u64(inputs.first_merged_vertex) + inputs.vertex_count;
		const DescriptorBufferInfo bufferInfos[6] = {
			{ inputs.positions,     0, vertexBytes },
			{ inputs.skin,          0, min_buffer_range((u64)inputs.vertex_count * sizeof(prism::animation::skin_vertex)) },
			{ inputs.matrices,      0, min_buffer_range((u64)inputs.joint_count * 16 * sizeof(f32)) },
			{ inputs.out_positions, 0, merged ? min_buffer_range(mergedEnd * 12) : vertexBytes },
			{ inputs.out_normals,   0, merged ? min_buffer_range(mergedEnd * 24) : (inputs.packed_vertices ? 16 : vertexBytes) },
			{ countsBuffer,         0, 16 },
		};
		WriteDescriptorSet writes[6];
		for (u32 i{ 0 }; i < 6; ++i)
		{
			writes[i] = { set, i, 0, 1,
				i == 5 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer,
				nullptr, &bufferInfos[i] };
		}
		device->UpdateDescriptorSets(6, writes);

		const auto record = [&](RHICommandBuffer* c) {
			ResourceBarrier outputs[2]{};
			outputs[0].resource = inputs.out_positions;
			outputs[1].resource = inputs.out_normals;
			for (auto& output : outputs) {
				output.resourceType = ResourceType::Buffer;
				output.afterState = ResourceState::UnorderedAccess;
			}
			if (!frame) c->InsertBarrier(outputs, 2);
			c->MemoryBarrier(PipelineStage::VertexShader | PipelineStage::FragmentShader |
				PipelineStage::ComputeShader | PipelineStage::Transfer | PipelineStage::Host,
				PipelineStage::ComputeShader, AccessFlag::ShaderRead | AccessFlag::ShaderWrite |
				AccessFlag::TransferRead | AccessFlag::TransferWrite | AccessFlag::HostWrite,
				AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
			c->BindComputePipeline(cache->pipeline);
			c->BindDescriptorSets(PipelineBindPoint::Compute, cache->pipelineLayout, 0, 1, &set, 0, nullptr);
			const u32 groupsX{ (inputs.vertex_count + skinning_thread_group_size - 1) / skinning_thread_group_size };
			c->Dispatch(groupsX, 1, 1);
			c->MemoryBarrier(PipelineStage::ComputeShader,
				PipelineStage::VertexInput | PipelineStage::VertexShader | PipelineStage::FragmentShader | PipelineStage::ComputeShader | PipelineStage::Transfer,
				AccessFlag::ShaderWrite, AccessFlag::VertexAttributeRead | AccessFlag::ShaderRead | AccessFlag::TransferRead);
			for (auto& output : outputs) {
				output.beforeState = ResourceState::UnorderedAccess;
				output.afterState = ResourceState::General;
			}
			if (!frame) c->InsertBarrier(outputs, 2);
		};
		if (frame) {
			record(frame);
			return true;
		}

		// 同步提交（S1 语义；命令缓冲获取方式同 Metal compute 测试模板）
		const CommandBufferHandle cmd{ device->CreateCommandBuffer(CommandQueueType::Graphics) };
		if (cmd == handles::INVALID_COMMAND_BUFFER)
		{
			PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] CreateCommandBuffer failed" << std::endl;
			device->DestroyDescriptorSet(set);
			return false;
		}

		RHICommandBuffer* c{ GetCommandBuffer(cmd) };
		bool ok{ c != nullptr };
		const bool timed = CommandGpuTiming::WholeFrameRequested() && device->GetPlatform() == RHIPlatform::Vulkan;
		if (ok) ok = c->Reset() && (timed ? cache->timing.BeginCommand(*device, *c) : c->Begin());
		if (ok)
		{
			record(c);
			ok = c->End() && c->Submit(0);
			if (ok) {
				cpu_stall_audit::Scope wait("skin.wait_completion");
				ok = c->WaitForCompletion();
			}
			// The per-device query pair is reusable after this existing synchronous wait.
			if (ok) cache->timing.AfterWait(*device, *c, cmd, "skin");
		}

		device->DestroyCommandBuffer(cmd);
		device->DestroyDescriptorSet(set);
		if (!ok)
		{
			PRIMAL_LOG_STREAM(Error, "Engine") << "[SkinningPass] compute dispatch failed" << std::endl;
		}
		return ok;
	}

	bool record_skinning(RHIDeviceBase* device, RHICommandBuffer& cmd,
		const SkinningDispatchInputs& inputs, SkinningBindings& bindings)
	{
		return dispatch_skinning_impl(device, inputs, &cmd, &bindings);
	}

	bool dispatch_skinning(RHIDeviceBase* device, const SkinningDispatchInputs& inputs)
	{
		return dispatch_skinning_impl(device, inputs, nullptr, nullptr);
	}

	void shutdown_skinning_pass(RHIDeviceBase* device)
	{
		if (!device) return;
		const std::lock_guard lock{ cache_mutex() };
		auto& caches{ device_caches() };
		const auto it{ caches.find(device) };
		if (it == caches.end()) return;
		destroy_cache(device, it->second);
		caches.erase(it);
	}
} // namespace prism::graphics::animation
