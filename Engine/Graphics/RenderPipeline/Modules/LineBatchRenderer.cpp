#include "LineBatchRenderer.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "CommonHeaders.h"
#include "Graphics/Utils/ShaderRegistry.h"
#include <fstream>
#include <iostream>
#include <vector>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics {

using namespace rhi;

// T4.6.5 part 16.4: local descriptor-write helper. Mirrors the pattern in
// ForwardSceneRenderer.cpp:83-118 — kept local to avoid expanding the RHI
// surface for one tiny debug-visualization pass.
namespace {
struct DescData {
    u32 binding;
    DescriptorType type;
    ResourceHandle resource;
    u32 count = 1;
};

void UpdateDesc(RHIDeviceBase* device, DescriptorSetHandle set,
                const DescData* params, u32 count) {
    std::vector<WriteDescriptorSet> writes(count);
    std::vector<DescriptorBufferInfo> bufferInfos(count);

    for (u32 i = 0; i < count; ++i) {
        writes[i].dstSet = set;
        writes[i].dstBinding = params[i].binding;
        writes[i].descriptorCount = params[i].count;
        writes[i].descriptorType = params[i].type;
        if (params[i].type == DescriptorType::UniformBuffer ||
            params[i].type == DescriptorType::StorageBuffer) {
            bufferInfos[i].buffer = params[i].resource;
            bufferInfos[i].offset = 0;
            bufferInfos[i].range = ~0ull;
            writes[i].bufferInfo = &bufferInfos[i];
        }
    }
    device->UpdateDescriptorSets(count, writes.data());
}
} // anonymous namespace

LineBatchRenderer::~LineBatchRenderer() {
    Shutdown();
}

bool LineBatchRenderer::Initialize(RHIDeviceBase* device) {
    if (initialized_) return true;
    if (!device) return false;

    device_ = device;
    const bool isVulkan = (device->GetPlatform() == RHIPlatform::Vulkan);
    const bool usesVertexStorage = isVulkan || device->GetPlatform() == RHIPlatform::D3D12;

#ifdef __EMSCRIPTEN__
    // LineBatchRenderer is a debug overlay and is not yet ported to WGSL.
    // Mark initialized so the renderer doesn't keep retrying; draw calls
    // become no-ops. ForwardSceneRenderer::Initialize ignores our return
    // value anyway, but we keep the contract honest.
    initialized_ = true;
    return true;
#else
    // T4.6.5 part 16.4: Load SPIR-V (Vulkan) or .metal (Metal) shaders.
    // R13: D3D12 与 Vulkan 同走预编译分支——经 ShaderRegistry 平台感知解析换
    // DXIL 镜像（EngineTest/shaders/d3d12/Forward/Line.vert|frag.cso）；此前
    // D3D12 落到 Metal 文本分支（CI 上干净失败，模块惰性）。
    vertex_shader_ = handles::INVALID_SHADER;
    pixel_shader_ = handles::INVALID_SHADER;
    if (usesVertexStorage) {
        // SPIR-V / DXIL path: try relative, then dev-machine fallback (Vulkan).
        // D3D12: relPath 先经 ShaderRegistry 平台感知解析换镜像 .cso。
        RHIDeviceBase* deviceForLoader = device;
        auto loadSpv = [deviceForLoader](const char* relPath) -> std::vector<u8> {
            if (deviceForLoader->GetPlatform() == RHIPlatform::D3D12) {
                const std::string resolved = utils::ShaderRegistry::ResolveShaderPath(
                    deviceForLoader->GetPlatform(), relPath);
                std::ifstream fd(resolved, std::ios::binary | std::ios::ate);
                if (fd.is_open()) {
                    const size_t sz = static_cast<size_t>(fd.tellg());
                    std::vector<u8> buf(sz);
                    fd.seekg(0);
                    fd.read(reinterpret_cast<char*>(buf.data()), sz);
                    return buf;
                }
                return {};
            }
            {
                std::ifstream f(relPath, std::ios::binary | std::ios::ate);
                if (f.is_open()) {
                    const size_t sz = static_cast<size_t>(f.tellg());
                    std::vector<u8> buf(sz);
                    f.seekg(0);
                    f.read(reinterpret_cast<char*>(buf.data()), sz);
                    return buf;
                }
            }
            const char* FALLBACK_ROOT = "/Users/zhanyuanwei/Desktop/GameEngine_VulkanCPP/";
            std::string fb = std::string(FALLBACK_ROOT) + relPath;
            std::ifstream f(fb, std::ios::binary | std::ios::ate);
            if (f.is_open()) {
                const size_t sz = static_cast<size_t>(f.tellg());
                std::vector<u8> buf(sz);
                f.seekg(0);
                f.read(reinterpret_cast<char*>(buf.data()), sz);
                return buf;
            }
            return {};
        };
        auto vertBytes = loadSpv("Engine/Graphics/Vulkan/shaders/Forward/Line.vert.spv");
        auto fragBytes = loadSpv("Engine/Graphics/Vulkan/shaders/Forward/Line.frag.spv");
        if (vertBytes.empty() || fragBytes.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[LineBatchRenderer] Failed to load Vulkan Line SPIR-V." << std::endl;
            return false;
        }
        vertex_shader_ = device_->CreateShader(vertBytes.data(), vertBytes.size(),
                                    ShaderStage::Vertex, "main");
        pixel_shader_ = device_->CreateShader(fragBytes.data(), fragBytes.size(),
                                    ShaderStage::Pixel, "main");
    } else {
        // Metal path — read .metal text, use named entry points.
        // iOS：绝对 dev 路径不可用——真机缺文件，模拟器更会读 Mac Desktop
        // 触发 TCC 阻塞（open() 无限挂起，2026-11-27 实测）。LiveScanRelighting
        // 宿主把 Engine/Graphics/Metal/shaders 树随包部署（ResolveShaderPath
        // 按 exe 目录命中），先试包内相对路径；桌面原路径不变（ResolveShaderPath
        // 经 cwd 祖先同样命中仓库文件，行为等价）。
        std::string shader_path = utils::ShaderRegistry::ResolveShaderPath(
            std::string("Engine/Graphics/Metal/shaders/Forward/Line.metal"));
        std::ifstream file(shader_path, std::ios::ate | std::ios::binary);
        if (!file.is_open()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[LineBatchRenderer] Failed to open shader: " << shader_path << std::endl;
            return false;
        }
        const size_t file_size = static_cast<size_t>(file.tellg());
        std::vector<char> shader_data(file_size);
        file.seekg(0);
        file.read(shader_data.data(), file_size);
        file.close();
        vertex_shader_ = device_->CreateShader(shader_data.data(), shader_data.size(),
                                    ShaderStage::Vertex, "line_vs");
        pixel_shader_ = device_->CreateShader(shader_data.data(), shader_data.size(),
                                    ShaderStage::Pixel, "line_fs");
    }

    if (vertex_shader_ == handles::INVALID_SHADER || pixel_shader_ == handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[LineBatchRenderer] Failed to create shaders." << std::endl;
        return false;
    }

    // Line.vert fetches vertices at binding 1 in SPIR-V and t1 in DXIL.
    DescriptorSetLayoutHandle set_layout = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    if (usesVertexStorage) {
        DescriptorSetLayoutBinding ssbo_binding{};
        ssbo_binding.binding = 1;
        ssbo_binding.descriptorType = DescriptorType::StorageBuffer;
        ssbo_binding.descriptorCount = 1;
        ssbo_binding.stageFlags = ShaderStage::Vertex;

        DescriptorSetLayoutDesc ds_desc{};
        ds_desc.bindingCount = 1;
        ds_desc.bindings = &ssbo_binding;
        set_layout = device_->CreateDescriptorSetLayout(ds_desc);
        if (set_layout == handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[LineBatchRenderer] Failed to create descriptor set layout." << std::endl;
            return false;
        }
        set_layout_ = set_layout;

        // Allocate persistent descriptor set; the SSBO is rebound per-frame.
        DescriptorSetHandle ds = device_->CreateDescriptorSet({set_layout});
        if (ds == handles::INVALID_DESCRIPTOR_SET) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[LineBatchRenderer] Failed to allocate descriptor set." << std::endl;
            return false;
        }
        descriptor_set_ = ds;
    }

    PipelineLayoutDesc pl_desc{};
    pl_desc.pushConstantRangeCount = 1;
    PushConstantRange pc_range;
    pc_range.stageFlags = ShaderStage::Vertex;
    pc_range.offset     = 0;
    pc_range.size       = 64; // sizeof(float4x4)
    pl_desc.pushConstantRanges = &pc_range;

    if (usesVertexStorage) {
        pl_desc.setLayoutCount = 1;
        pl_desc.setLayouts = &set_layout;
    } else {
        pl_desc.setLayoutCount = 0;
        pl_desc.setLayouts = nullptr;
    }

    layout_ = device_->CreatePipelineLayout(pl_desc);
    if (layout_ == handles::INVALID_PIPELINE_LAYOUT) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[LineBatchRenderer] Failed to create pipeline layout." << std::endl;
        return false;
    }

    GraphicsPipelineDesc p_desc;
    p_desc.vertexShader   = vertex_shader_;
    p_desc.pixelShader    = pixel_shader_;
    p_desc.layout         = layout_;
    p_desc.topology       = PrimitiveTopology::LineList;

    p_desc.renderTargetCount     = 1;
    p_desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
    p_desc.depthStencilFormat    = DataFormat::D32_Float;

    p_desc.enableDepthTest  = true;
    p_desc.enableDepthWrite = false;
    p_desc.depthFunc        = ComparisonFunc::Less;

    p_desc.cullMode  = CullMode::None;
    p_desc.fillMode  = FillMode::Solid;
    p_desc.enableBlend = false;

    pipeline_ = device_->CreateGraphicsPipeline(p_desc);
    if (pipeline_ == handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[LineBatchRenderer] Failed to create pipeline." << std::endl;
        return false;
    }

    PRIMAL_LOG_STREAM(Info, "Render") << "[LineBatchRenderer] Initialized successfully."
              << (isVulkan ? " (Vulkan)" : "") << std::endl;
    initialized_ = true;
    return true;
#endif
}

// Lazy (re)creation for render targets whose format differs from the
// initialization-time drawable: the editor renders into RGBA16F and later
// blits into a BGRA8 view, so Draw() rebuilds the PSO on format change.
bool LineBatchRenderer::create_pipeline(DataFormat target_format) {
    if (target_format == DataFormat::Unknown) return false;
    if (pipeline_ != handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(pipeline_);
        pipeline_ = handles::INVALID_PIPELINE;
    }

    GraphicsPipelineDesc p_desc;
    p_desc.vertexShader   = vertex_shader_;
    p_desc.pixelShader    = pixel_shader_;
    p_desc.layout         = layout_;
    p_desc.topology       = PrimitiveTopology::LineList;

    p_desc.renderTargetCount     = 1;
    p_desc.renderTargetFormats[0] = target_format;
    p_desc.depthStencilFormat    = DataFormat::D32_Float;

    p_desc.enableDepthTest  = true;
    p_desc.enableDepthWrite = false;
    p_desc.depthFunc        = ComparisonFunc::Less;

    p_desc.cullMode  = CullMode::None;
    p_desc.fillMode  = FillMode::Solid;
    p_desc.enableBlend = false;

    pipeline_ = device_->CreateGraphicsPipeline(p_desc);
    if (pipeline_ == handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[LineBatchRenderer] Failed to create pipeline." << std::endl;
        return false;
    }

    pipeline_target_format_ = target_format;
    return true;
}

void LineBatchRenderer::Shutdown() {
    if (!initialized_) return;

    if (vertex_buffer_ != handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(vertex_buffer_);
        vertex_buffer_ = handles::INVALID_RESOURCE;
    }
    if (descriptor_set_ != handles::INVALID_DESCRIPTOR_SET) {
        device_->DestroyDescriptorSet(descriptor_set_);
        descriptor_set_ = handles::INVALID_DESCRIPTOR_SET;
    }
    if (set_layout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        device_->DestroyDescriptorSetLayout(set_layout_);
        set_layout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    if (pipeline_ != handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(pipeline_);
        pipeline_ = handles::INVALID_PIPELINE;
    }
    pipeline_target_format_ = DataFormat::Unknown;
    if (layout_ != handles::INVALID_PIPELINE_LAYOUT) {
        device_->DestroyPipelineLayout(layout_);
        layout_ = handles::INVALID_PIPELINE_LAYOUT;
    }

    initialized_ = false;
}

void LineBatchRenderer::BeginFrame() {
    line_vertices_.clear();
}

void LineBatchRenderer::AddLines(const math::v3* vertices, u32 vertex_count, u32 rgb) {
    if (!vertices || vertex_count == 0) return;
    line_vertices_.reserve(line_vertices_.size() + vertex_count);
    for (u32 i = 0; i < vertex_count; ++i) {
        line_vertices_.push_back({vertices[i].x, vertices[i].y, vertices[i].z, rgb});
    }
}

void LineBatchRenderer::AddLine(const math::v3& a, const math::v3& b, u32 rgb) {
    line_vertices_.push_back({a.x, a.y, a.z, rgb});
    line_vertices_.push_back({b.x, b.y, b.z, rgb});
}

void LineBatchRenderer::Render(RHICommandBuffer* cmd, const math::m4x4& view_proj,
                               DataFormat target_format) {
    if (!initialized_ || line_vertices_.empty()) return;
#ifdef __EMSCRIPTEN__
    // WASM build skips pipeline creation — nothing to draw.
    return;
#else
    if ((pipeline_ == handles::INVALID_PIPELINE || pipeline_target_format_ != target_format) &&
        !create_pipeline(target_format)) return;
#endif

    const u32 vertex_count = static_cast<u32>(line_vertices_.size());

    // Ensure GPU buffer is large enough
    ensure_buffer(vertex_count);

    // Upload vertex data
    if (vertex_buffer_ != handles::INVALID_RESOURCE) {
        void* mapped = device_->MapBuffer(vertex_buffer_);
        if (mapped) {
            memcpy(mapped, line_vertices_.data(), vertex_count * sizeof(LineVertex));
            device_->UnmapBuffer(vertex_buffer_);
        }
    }

    // Bind pipeline and push view_proj
    cmd->BindGraphicsPipeline(pipeline_);
    cmd->PushConstants(layout_, ShaderStage::Vertex, 0, sizeof(math::m4x4), &view_proj);

    if (descriptor_set_ != handles::INVALID_DESCRIPTOR_SET) {
        // Write the SSBO to descriptor set binding 1, then bind the set.
        DescData params[] = {
            {1, DescriptorType::StorageBuffer, vertex_buffer_},
        };
        UpdateDesc(device_, descriptor_set_, params, 1);
        const DescriptorSetHandle sets[] = {descriptor_set_};
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout_, 0, 1, sets, 0, nullptr);
    } else {
        // Metal path: bind vertex buffer at slot 1 (matches shader [[buffer(1)]]).
        const u64 offset = 0;
        cmd->BindVertexBuffers(1, 1, &vertex_buffer_, &offset);
    }

    // Draw
    cmd->Draw(vertex_count, 0, 1, 0);
}

void LineBatchRenderer::ensure_buffer(u32 required_vertices) {
    const u64 required_bytes = static_cast<u64>(required_vertices) * sizeof(LineVertex);

    if (buffer_capacity_ >= required_vertices && vertex_buffer_ != handles::INVALID_RESOURCE) return;

    // Create new buffer
    if (vertex_buffer_ != handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(vertex_buffer_);
    }

    BufferDesc desc{};
    desc.size          = required_bytes;
    desc.type          = descriptor_set_ != handles::INVALID_DESCRIPTOR_SET
                             ? BufferType::Structured : BufferType::Vertex;
    desc.usage         = GPUMemoryUsage::Dynamic;
    desc.memoryUsage   = GPUMemoryUsage::Dynamic;
    desc.vertex.vertexCount  = required_vertices;
    desc.vertex.vertexStride = sizeof(LineVertex);

    vertex_buffer_  = device_->CreateBuffer(desc);
    buffer_capacity_ = required_vertices;
}

} // namespace prism::graphics
