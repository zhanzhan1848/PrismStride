#pragma once

#include "CommonHeaders.h"
#include "Graphics/RHI/Core/RHITypes.h"

// character-animation S1：统一 RHI Compute Skinning Pass（Metal 优先）。
//
// 与 CPU 参考实现 Engine/Animation/AnimationRuntime.cpp 的 skin_vertices_cpu
// 逐项对账（每权重分别变换后累加，f32 全精度；矩阵列主序 m[col*4+row]）：
//   p' = Σ w_k * (M_j[k] * p)          位置：逐权重 4x4 变换后加权累加
//   n' = normalize(Σ w_k * (mat3(M_j[k]) * n))   法线：3x3 + 归一化
// kernel 数学与 CPU 端表达式逐字符一致，保证 ≤1e-6 相对/绝对可对账
// （Metal 后端 CreateShader 固定 setFastMathEnabled(false)，无 fast-math 漂移）。
//
// 数据布局（与 AnimationAssets.h / AnimationRuntime 契约一致）：
//   positions     : vertex_count * 3 f32（源位置，只读）
//   skin          : skin_vertex[vertex_count]（u16 joints[4] + f32 weights[4]，
//                   24 B/顶点，只读）
//   matrices      : joint_count * 16 f32 列主序蒙皮矩阵（只读）
//   out_positions : vertex_count * 3 f32（UAV 输出）
//   out_normals   : vertex_count * 3 f32（UAV，就地变换——调用方先上传源法线，
//                   kernel 读自身槽位再写回，与 skin_vertices_cpu 的就地语义
//                   一致；每线程只触碰自己的顶点，无跨线程竞争）
//
// S1 语义：dispatch_skinning 是同步 dispatch——自建命令缓冲、录制、提交并
// WaitForCompletion 后返回（离线/编辑器预览/单测路径）。帧内路径使用 record_skinning。

namespace prism::graphics::rhi
{
	class RHIDeviceBase;
	class RHICommandBuffer;
}

namespace prism::graphics::animation
{
	// 蒙皮 dispatch 输入（全部缓冲由调用方创建/持有；本 pass 只创建/缓存
	// 管线与计数控件，见 shutdown_skinning_pass）。
	struct SkinningDispatchInputs
	{
		rhi::ResourceHandle positions{ rhi::handles::INVALID_RESOURCE };		// in: vertex_count*3 f32
		rhi::ResourceHandle skin{ rhi::handles::INVALID_RESOURCE };			// in: skin_vertex[vertex_count]
		rhi::ResourceHandle matrices{ rhi::handles::INVALID_RESOURCE };		// in: joint_count*16 f32（列主序）
		rhi::ResourceHandle out_positions{ rhi::handles::INVALID_RESOURCE };	// UAV: vertex_count*3 f32
		rhi::ResourceHandle out_normals{ rhi::handles::INVALID_RESOURCE };	// UAV(就地): vertex_count*3 f32
		u32					 vertex_count{ 0 };
		u32					 joint_count{ 0 };
		// In packed mode positions and out_positions use the renderer's 32-byte
		// vertex layout. out_normals is bound but unused.
		bool packed_vertices{ false };
		// Write the packed input into the GPU-driven renderer's split geometry
		// buffers. The offset is measured in vertices, including static geometry.
		u32 first_merged_vertex{ u32_invalid_id };
	};

	// 线程组大小（X 维）。Dispatch 组数 = ceil(vertex_count / 此值)。
	constexpr u32 skinning_thread_group_size{ 64 };

	// One instance per character and completed frame slot. The caller owns
	// the descriptor and counts until the enclosing submission has retired.
	struct SkinningBindings {
		rhi::DescriptorSetHandle set{ rhi::handles::INVALID_DESCRIPTOR_SET };
		rhi::ResourceHandle counts{ rhi::handles::INVALID_RESOURCE };
		rhi::ResourceHandle pose{ rhi::handles::INVALID_RESOURCE };
		u64 poseBytes{};
	};
	[[nodiscard]] bool record_skinning(rhi::RHIDeviceBase* device, rhi::RHICommandBuffer& cmd,
		const SkinningDispatchInputs& inputs, SkinningBindings& bindings);
	void release_skinning_bindings(rhi::RHIDeviceBase& device, SkinningBindings& bindings);

	// 同步蒙皮 dispatch：创建/缓存 compute pipeline → 绑定 3 个 SSRV +
	// 计数 UBO + 2 个 UAV → Dispatch(ceil(vertex_count/64),1,1) →
	// MemoryBarrier(ComputeShader→ComputeShader, ShaderWrite→ShaderRead) →
	// 提交并等待完成。失败（参数无效/资源创建失败/提交失败）记 stderr 日志
	// 并返回 false。
	[[nodiscard]] bool dispatch_skinning(rhi::RHIDeviceBase* device, const SkinningDispatchInputs& inputs);

	// 释放该设备缓存的 skinning 管线/布局/计数缓冲。device Shutdown 前调用；
	// 同一设备随后再 dispatch_skinning 会自动重建缓存。
	void shutdown_skinning_pass(rhi::RHIDeviceBase* device);
} // namespace prism::graphics::animation
