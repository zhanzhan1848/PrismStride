/**
 * @file NeuralFrameGenModule.cpp
 * @brief R2.1 神经帧生成实现（延迟回读 + shim 插值 + 上传；范本 NeuralDenoiseModule）
 */
#include "NeuralFrameGenModule.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "Engine/Common/CoreLogStream.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include "Graphics/RenderGraph/RenderGraphResource.h"

namespace prism::graphics {

using namespace rhi;
using namespace rendergraph;

namespace {

void InsertStateBarrier(RHICommandBuffer* cmd, ResourceHandle res,
                        ResourceState before, ResourceState after) {
    ResourceBarrier b{};
    b.resource = res;
    b.beforeState = before;
    b.afterState = after;
    b.subresource = 0xFFFFFFFF;
    b.queueFamily = 0xFFFFFFFF;
    cmd->InsertBarrier(&b, 1);
}

// IEEE-754 binary16 编解码（与 NeuralDenoiseModule 同实现；就近偶数舍入）。
u16 F32ToF16(f32 v) {
    u32 x;
    std::memcpy(&x, &v, 4);
    const u32 sign = (x >> 16) & 0x8000u;
    u32 exp = (x >> 23) & 0xFFu;
    u32 man = x & 0x7FFFFFu;
    if (exp == 0xFF) {
        const u16 nan = man ? 0x7E00u : 0x7C00u;
        return static_cast<u16>(sign | nan);
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 0x1F) return static_cast<u16>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<u16>(sign);
        man = (man | 0x800000u) >> (1 - e);
        return static_cast<u16>(sign + ((man + 0x1000) >> 13));
    }
    u32 h = sign | (static_cast<u32>(e) << 10) + ((man + 0x1000) >> 13);
    return static_cast<u16>(h);
}

f32 F16ToF32(u16 h) {
    const u32 sign = (h & 0x8000u) << 16;
    const u32 exp = (h >> 10) & 0x1Fu;
    const u32 man = h & 0x3FFu;
    u32 out;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else {
            int e = -1;
            u32 m = man;
            do { ++e; m <<= 1; } while ((m & 0x400u) == 0);
            m &= 0x3FFu;
            out = sign | (static_cast<u32>(127 - 15 + e) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    f32 v;
    std::memcpy(&v, &out, 4);
    return v;
}

}  // namespace

// ---------------------------------------------------------------------------
// Initialize
// ---------------------------------------------------------------------------
bool NeuralFrameGenModule::Initialize(RHIDeviceBase* device, u32 render_width, u32 render_height) {
    Shutdown();
    device_ = device;
    render_width_ = render_width;
    render_height_ = render_height;
    if (!device) return false;

    if (const char* e = std::getenv("PRIMAL_FRAMEGEN_PHASE")) {
        const f32 v = static_cast<f32>(std::atof(e));
        if (v > 0.0f && v < 1.0f) phase_ = v;
    }
    if (const char* e = std::getenv("PRIMAL_FRAMEGEN_DUMP")) {
        if (*e) dump_path_ = e;
    }
    dump_frame_ = 300;
    if (const char* e = std::getenv("PRIMAL_FRAMEGEN_DUMP_FRAME")) {
        const int v = std::atoi(e);
        if (v > 0) dump_frame_ = static_cast<u32>(v);
    }

    std::string err;
    if (!backend_.Initialize({}, {}, &err)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[NeuralFrameGen] backend init failed ("
                  << err << ")——模块停用" << std::endl;
        return false;
    }

    // 资源（输出纹理/回读环/上传环/staging）延迟到首次 AddPass 按"实际帧
    // 分辨率"创建——Initialize 拿到的是管线初始化分辨率（=窗口尺寸，
    // HiDPI 下 2560×1440），而逐帧 blit 输入是渲染目标分辨率（1280×720）。
    // 若按初始化分辨率建纹理，内容只占左上角四分之一（FinalBlit 按整纹理
    // 归一化 UV 采样，2026-09-23 截图实证）。


    initialized_ = true;
    PRIMAL_LOG_STREAM(Info, "Render") << "[NeuralFrameGen] initialized (resources lazy) phase=" << phase_
              << " weights=" << backend_.LoadedWeightsPath() << std::endl;
    return true;
}

void NeuralFrameGenModule::ReleaseResources() {
    if (fg_result_ != handles::INVALID_RESOURCE) device_->DestroyTexture(fg_result_);
    if (staging_ != handles::INVALID_RESOURCE) device_->DestroyBuffer(staging_);
    fg_result_ = handles::INVALID_RESOURCE;
    staging_ = handles::INVALID_RESOURCE;
    for (auto& slot : slots_) {
        if (slot.readback != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.readback);
        if (slot.upload != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.upload);
        slot = {};
    }
    resources_ready_ = false;
    previous_frame_ = 0;
    frames_uploaded_ = 0;
    dump_copied_ = false;
}

void NeuralFrameGenModule::Shutdown() {
    if (!device_) return;
    ReleaseResources();
    backend_.Shutdown();
    initialized_ = false;
    tick_ = 0;
    history_start_ = 1;
    dump_done_ = false;
    device_ = nullptr;
}

bool NeuralFrameGenModule::EnsureResources(u32 w, u32 h) {
    if (resources_ready_ && frame_w_ == w && frame_h_ == h) return true;
    if (resources_ready_) {
        device_->WaitForSubmittedWork();
        ReleaseResources();
        history_start_ = tick_;
    }

    frame_w_ = w;
    frame_h_ = h;

    TextureDesc td{};
    td.size = {w, h, 1};
    td.type = TextureType::Texture2D;
    td.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest |
               TextureUsage::CopySource;
    td.format = DataFormat::RGBA16_Float;
    td.name = "NeuralFG_Result";
    fg_result_ = device_->CreateTexture(td);
    if (fg_result_ == handles::INVALID_RESOURCE) return false;
    output_desc_ = td;

    const u64 plane_bytes = static_cast<u64>(w) * h * 8ull;
    for (auto& slot : slots_) {
        BufferDesc rb{};
        rb.size = plane_bytes;
        rb.usage = GPUMemoryUsage::Readback;
        rb.memoryUsage = GPUMemoryUsage::Readback;
        rb.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
        rb.name = "NeuralFG_Readback";
        slot.readback = device_->CreateBuffer(rb);
        BufferDesc up{};
        up.size = plane_bytes;
        up.usage = GPUMemoryUsage::Dynamic;
        up.memoryUsage = GPUMemoryUsage::Dynamic;
        up.bindFlags = static_cast<u32>(BufferUsageFlags::TransferSrc);
        up.name = "NeuralFG_Upload";
        slot.upload = device_->CreateBuffer(up);
        if (slot.readback == handles::INVALID_RESOURCE || slot.upload == handles::INVALID_RESOURCE) {
            ReleaseResources();
            return false;
        }
    }
    if (!dump_path_.empty()) {
        staging_size_ = plane_bytes;
        BufferDesc d{};
        d.size = staging_size_;
        d.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
        d.usage = GPUMemoryUsage::Readback;
        d.memoryUsage = GPUMemoryUsage::Readback;
        d.name = "NeuralFG_Staging";
        staging_ = device_->CreateBuffer(d);
    }
    frame_a_.resize(static_cast<size_t>(w) * h * 3ull);
    frame_b_.resize(frame_a_.size());
    frame_out_.resize(frame_a_.size());
    resources_ready_ = true;
    PRIMAL_LOG_STREAM(Info, "Render") << "[NeuralFrameGen] resources ready: "
              << w << "x" << h << std::endl;
    return true;
}

RGResourceHandle NeuralFrameGenModule::AddPass(RenderGraph& graph, const NeuralFrameGenInputs& inputs) {
    if (!initialized_) return {};
    ++tick_;
    if (inputs.camera_cut) {
        history_start_ = tick_;
        previous_frame_ = 0;
    }

    const auto* resource = graph.GetResource(inputs.blit_input);
    if (!resource || resource->GetType() != RGResourceType::Texture) return {};
    const auto& source = static_cast<const RenderGraphTexture*>(resource)->GetDesc();
    if (source.format != DataFormat::RGBA8_UNorm && source.format != DataFormat::BGRA8_UNorm &&
        source.format != DataFormat::RGBA16_Float) {
        return {};
    }
    const u32 w = source.size.x;
    const u32 h = source.size.y;
    if (!w || !h || !EnsureResources(w, h)) return {};

    const u32 slotIndex = inputs.current_buffer_index % kSlots;
    const auto& completion = device_->FrameSlotCompletions();
    if (dump_copied_ && !dump_done_ && completion.CanReuse(dump_slot_, dump_completion_)) {
        if (const auto* data = static_cast<const u16*>(device_->MapBuffer(staging_))) {
            std::ofstream out(dump_path_, std::ios::binary);
            out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(staging_size_));
            device_->UnmapBuffer(staging_);
            if (out) {
                PRIMAL_LOG_STREAM(Info, "Render") << "[NeuralFrameGen] dump written: " << dump_path_
                             << " (" << staging_size_ << " B RGBA16F)" << std::endl;
            }
        }
        dump_done_ = true;
    }

    auto& slot = slots_[slotIndex];
    if (!completion.CanReuse(slotIndex, slot.completion)) return {};
    const u64 readySerial = completion.Serial(slotIndex);
    bool publish = false;
    if (slot.sourceFrame >= history_start_) {
        const auto decodeStart = std::chrono::steady_clock::now();
        if (DecodeFrame(slotIndex, slot.format, frame_b_)) {
            const auto decoded = std::chrono::steady_clock::now();
            decode_ms_ = std::chrono::duration<f32, std::milli>(decoded - decodeStart).count();
            if (previous_frame_ != 0 && previous_frame_ + 1 == slot.sourceFrame) {
                publish = ProcessPair(slotIndex, w, h);
            }
            previous_frame_ = slot.sourceFrame;
            frame_a_.swap(frame_b_);
            last_cpu_ms_ = std::chrono::duration<f32, std::milli>(
                std::chrono::steady_clock::now() - decodeStart).count();
            cpu_ms_peak_ = std::max(cpu_ms_peak_, last_cpu_ms_);
            if (tick_ % 120 == 0) {
                PRIMAL_LOG_STREAM(Info, "Render") << "[NeuralFrameGen] cpu=" << last_cpu_ms_
                    << "ms decode=" << decode_ms_ << " infer=" << infer_ms_ << " encode=" << encode_ms_
                    << " peak=" << cpu_ms_peak_ << " uploaded=" << frames_uploaded_ << std::endl;
            }
        } else {
            previous_frame_ = 0;
        }
    }
    const auto output = publish ? graph.ImportTexture(
        "NeuralFrameGen_Output", fg_result_, output_desc_,
        frames_uploaded_ ? ResourceState::ShaderResource : ResourceState::Unknown) : RGResourceHandle{};
    const auto& pass = graph.AddPass<RGResourceHandle>(
        "NeuralFrameGen", RGPassType::Compute, RGPassCategory::PostProcess,
        [input = inputs.blit_input, output](RGResourceHandle& write, RenderGraphBuilder& builder) {
            builder.SideEffect();
            builder.Read(input, ResourceState::CopySource);
            if (output.IsValid()) write = builder.Write(output, ResourceState::CopyDest);
        },
        [this, publish, slotIndex, readySerial, sourceFrame = tick_, w, h, format = source.format,
         input = inputs.blit_input](const RGResourceHandle&, RenderGraphContext& ctx) {
            auto cmd = ctx.cmdBuffer;
            auto& active = slots_[slotIndex];
            BufferTextureCopyRegion region{};
            region.imageSubresource = TextureSubresourceLayers{0, 0, 1};
            region.imageExtent = Extent3D{w, h, 1};
            if (publish) {
                cmd->CopyBufferToTexture(active.upload, fg_result_, &region, 1);
                ++frames_uploaded_;
                if (staging_ != handles::INVALID_RESOURCE && sourceFrame >= dump_frame_ &&
                    !dump_copied_ && !dump_done_) {
                    InsertStateBarrier(cmd, fg_result_, ResourceState::CopyDest, ResourceState::CopySource);
                    cmd->CopyTextureToBuffer(fg_result_, staging_, &region, 1);
                    InsertStateBarrier(cmd, fg_result_, ResourceState::CopySource, ResourceState::CopyDest);
                    dump_copied_ = true;
                    dump_slot_ = slotIndex;
                    dump_completion_ = readySerial;
                }
                InsertStateBarrier(cmd, fg_result_, ResourceState::CopyDest, ResourceState::ShaderResource);
            }
            const auto* current = ctx.graph->GetResource(input);
            if (current && current->GetPhysicalHandle() != handles::INVALID_RESOURCE) {
                cmd->CopyTextureToBuffer(current->GetPhysicalHandle(), active.readback, &region, 1);
                active.sourceFrame = sourceFrame;
                active.format = format;
            } else {
                active.sourceFrame = 0;
            }
            active.completion = readySerial;
        });
    return inputs.present_interpolated ? pass : RGResourceHandle{};
}

bool NeuralFrameGenModule::DecodeFrame(u32 slot, DataFormat format, std::vector<f32>& frame) {
    const auto* pixels = static_cast<const u16*>(device_->MapBuffer(slots_[slot].readback));
    if (!pixels) return false;
    const std::size_t count = frame.size() / 3;
    if (format == DataFormat::RGBA16_Float) {
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t c = 0; c < 3; ++c) {
                frame[3 * i + c] = std::clamp(F16ToF32(pixels[4 * i + c]), 0.f, 1.f);
            }
        }
    } else {
        const auto* bytes = reinterpret_cast<const u8*>(pixels);
        const bool bgra = format == DataFormat::BGRA8_UNorm;
        const std::size_t red = bgra ? 2 : 0;
        const std::size_t blue = bgra ? 0 : 2;
        for (std::size_t i = 0; i < count; ++i) {
            frame[3 * i] = bytes[4 * i + red] / 255.f;
            frame[3 * i + 1] = bytes[4 * i + 1] / 255.f;
            frame[3 * i + 2] = bytes[4 * i + blue] / 255.f;
        }
    }
    device_->UnmapBuffer(slots_[slot].readback);
    return true;
}

bool NeuralFrameGenModule::ProcessPair(u32 slot, u32 w, u32 h) {
    const std::size_t plane = static_cast<std::size_t>(w) * h;
    const auto t1 = std::chrono::steady_clock::now();
    std::string err;
    if (!backend_.Interpolate(frame_a_.data(), frame_b_.data(), w, h, phase_,
                              frame_out_.data(), &err)) {
        if (infer_err_.empty()) {
            infer_err_ = err;
            PRIMAL_LOG_STREAM(Error, "Render") << "[NeuralFrameGen] interpolate failed: "
                      << err << std::endl;
        }
        return false;
    }
    const auto t2 = std::chrono::steady_clock::now();

    if (!std::all_of(frame_out_.begin(), frame_out_.end(), [](f32 x) {
        return (std::bit_cast<u32>(x) & 0x7f800000u) != 0x7f800000u;
    })) return false;
    auto* up = static_cast<u16*>(device_->MapBuffer(slots_[slot].upload));
    if (!up) return false;
    for (size_t i = 0; i < plane; ++i) {
        up[i * 4 + 0] = F32ToF16(std::min(std::max(frame_out_[i * 3 + 0], 0.0f), 1.0f));
        up[i * 4 + 1] = F32ToF16(std::min(std::max(frame_out_[i * 3 + 1], 0.0f), 1.0f));
        up[i * 4 + 2] = F32ToF16(std::min(std::max(frame_out_[i * 3 + 2], 0.0f), 1.0f));
        up[i * 4 + 3] = F32ToF16(1.0f);
    }
    device_->UnmapBuffer(slots_[slot].upload);
    const auto t3 = std::chrono::steady_clock::now();

    infer_ms_ = std::chrono::duration<f32, std::milli>(t2 - t1).count();
    encode_ms_ = std::chrono::duration<f32, std::milli>(t3 - t2).count();
    return true;
}

}  // namespace prism::graphics
