// Headless macOS integration test. Use the repository root as the working directory.
// Exit 0 = full coverage, 2 = completed bake with pixel errors, 1 = test infrastructure failure.
#if defined(__APPLE__)
#include "Engine/Common/CommonHeaders.h"
#include "Engine/Common/CoreDiag.h"
#include "Engine/Common/CoreLogStream.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Platforms/Metal/MetalDevice.h"
#include "Graphics/RHI/Utils/IBLPrecomputer.h"
#include "Graphics/PCG/PCGSDFReadbackManager.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {
using namespace prism::graphics::rhi;
constexpr u32 kFaces = 6, kEnv = 128, kMips = 8, kIrr = 32;
using Pixel = std::array<u16, 4>;
static_assert(sizeof(Pixel) == 8);
enum class Pass { Upload, Source, Irradiance, Prefilter };
constexpr const char* Name(Pass p) {
    switch (p) {
        case Pass::Upload: return "upload";
        case Pass::Source: return "source";
        case Pass::Irradiance: return "irradiance";
        case Pass::Prefilter: return "prefilter";
    }
    return "invalid";
}

// Forward production submits unchanged. Observe the actual native status at destruction,
// before an extra wait or readback could conceal an incomplete asynchronous bake.
class ObservedMetal final : public MetalDevice {
public:
    using MetalDevice::MetalDevice;
    using MetalDevice::GetDeviceInfo;
    using MetalDevice::WaitIdleConfirmed;
    bool Submit(const QueueSubmitInfo& info) override {
        const bool ok = MetalDevice::Submit(info);
        if (pending_ != handles::INVALID_COMMAND_BUFFER || !ok) failed_ = true;
        if (ok) { pending_ = info.cmdBuffer; ++submitted_; }
        return ok;
    }
    void DestroyCommandBuffer(CommandBufferHandle handle) override {
        if (handle != handles::INVALID_COMMAND_BUFFER && handle == pending_) {
            auto* cmd = GetCommandBuffer(handle);
            auto* native = cmd ? cmd->GetNative() : nullptr;
            if (native && native->status() == MTL::CommandBufferStatusCompleted && !native->error()) ++completed_;
            else failed_ = true;
            pending_ = handles::INVALID_COMMAND_BUFFER;
        }
        MetalDevice::DestroyCommandBuffer(handle);
    }
    bool Confirm(const char* step) {
        const bool ok = !failed_ && submitted_ == 1 && completed_ == 1 &&
                        pending_ == handles::INVALID_COMMAND_BUFFER && !IsDeviceRemoved();
        std::printf("receipt,%s,%u,%u,%u\n", step, submitted_, completed_, unsigned(ok));
        submitted_ = completed_ = 0;
        if (!ok && (!WaitIdleConfirmed() || IsDeviceRemoved()))
            primal::diag::FatalPipelineExit("[MetalIBL] Unconfirmed GPU completion");
        return ok;
    }
private:
    CommandBufferHandle pending_ = handles::INVALID_COMMAND_BUFFER;
    u32 submitted_ = 0, completed_ = 0;
    bool failed_ = false;
};

struct Layout {
    std::array<BufferTextureCopyRegion, kMips> regions{};
    u32 levels;
    u64 bytes = 0;
    explicit Layout(Pass p) : levels(p == Pass::Irradiance ? 1u : kMips) {
        for (u32 m = 0; m < levels; ++m) {
            const u32 n = (p == Pass::Irradiance ? kIrr : kEnv) >> m;
            auto& r = regions[m];
            r.bufferOffset = bytes;
            r.bufferRowLength = (n + 31u) / 32u * 32u; // 256-byte row pitch
            r.bufferImageHeight = n;
            r.imageSubresource.mipLevel = m;
            r.imageSubresource.baseArrayLayer = 0;
            r.imageSubresource.layerCount = kFaces;
            r.imageExtent = {n, n, 1};
            bytes += u64(kFaces) * n * r.bufferRowLength * sizeof(Pixel);
        }
    }
    u8* Row(void* base, u32 m, u32 f, u32 y) const {
        const auto& r = regions[m];
        return static_cast<u8*>(base) + r.bufferOffset +
               (f * r.bufferImageHeight + y) * r.bufferRowLength * sizeof(Pixel);
    }
};

Pixel Input(u32 m, u32 f) {
    // Constant linear RGB (1/4, 1/2, 3/4). A different, exactly representable
    // non-unit alpha on every input slice catches aliased or omitted transfers.
    return {0x3400, 0x3800, 0x3a00, static_cast<u16>(0x3000 + m * kFaces + f)};
}

double IrradianceGain() {
    // The integrand for a constant environment is independent of phi.
    constexpr double pi = 3.14159265358979323846;
    double sum = 0;
    u32 count = 0;
    for (double theta = 0; theta < pi * 0.5; theta += 0.025) {
        sum += std::sin(theta) * std::cos(theta);
        ++count;
    }
    return pi * sum / count;
}

bool Inspect(Pass p, const Layout& layout, void* data, u32& errors) {
    const bool source = p == Pass::Source;
    const double gain = p == Pass::Irradiance ? IrradianceGain() : 1.0;
    const auto half = primal::graphics::pcg::PCGSDFReadbackManager::HalfToFloat;
    bool intact = true;
    for (u32 m = 0; m < layout.levels; ++m) {
        const auto& r = layout.regions[m];
        const u32 n = r.bufferImageHeight;
        for (u32 f = 0; f < kFaces; ++f) {
            const Pixel input = Input(m, f);
            u32 bad = 0, edges = 0, edgeBad = 0, alphaBad = 0, nonfinite = 0;
            for (u32 y = 0; y < n; ++y) {
                const auto* row = layout.Row(data, m, f, y);
                for (u32 x = 0; x < n; ++x) {
                    Pixel px{};
                    std::memcpy(px.data(), row + x * sizeof(Pixel), sizeof(Pixel));
                    // Fast-math can assume a finite float. Check raw binary16 exponents.
                    bool finite = true;
                    for (u16 h : px) finite &= (h & 0x7c00u) != 0x7c00u;
                    nonfinite += !finite;
                    const bool alpha = px[3] == (source ? input[3] : 0x3c00u);
                    alphaBad += !alpha;
                    bool ok = finite && alpha;
                    for (u32 c = 0; c < 3 && ok; ++c) {
                        ok = source ? px[c] == input[c] :
                             std::abs(half(px[c]) - 0.25 * (c + 1) * gain) <= 0.005;
                    }
                    const bool edge = !x || !y || x + 1 == n || y + 1 == n;
                    edges += edge;
                    edgeBad += edge && !ok;
                    bad += !ok;
                }
                for (u32 i = n * sizeof(Pixel); i < r.bufferRowLength * sizeof(Pixel); ++i)
                    intact &= row[i] == 0xcd;
            }
            errors += bad;
            if (bad) {
                PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalIBL] " << Name(p) << " mip=" << m
                    << " face=" << f << " bad=" << bad << "/" << n*n << " edge=" << edgeBad << "/" << edges
                    << " alpha=" << alphaBad << " nonfinite=" << nonfinite;
            }
        }
    }
    return intact;
}

bool Transfer(ObservedMetal& d, ResourceHandle tex, Pass p, u32& errors) {
    const Layout layout(p);
    const bool upload = p == Pass::Upload;
    const u32 size = layout.regions[0].bufferImageHeight;
    auto* texture = tex == handles::INVALID_RESOURCE ? nullptr : d.GetTexture(tex);
    auto* t = texture ? texture->GetNativeTexture() : nullptr;
    if (!t || t->width() != size || t->height() != size || t->depth() != 1 ||
        t->textureType() != MTL::TextureTypeCube || t->arrayLength() != 1 ||
        t->pixelFormat() != MTL::PixelFormatRGBA16Float || t->mipmapLevelCount() != layout.levels)
        return false;

    BufferDesc desc{};
    desc.type = BufferType::Raw;
    desc.size = layout.bytes;
    desc.usage = desc.memoryUsage = upload ? GPUMemoryUsage::Staging : GPUMemoryUsage::Readback;
    desc.name = upload ? "IBL test upload" : "IBL test readback";
    const auto buffer = d.CreateBuffer(desc);
    if (buffer == handles::INVALID_RESOURCE) return false;
    const auto run = [&]() {
        u64 capacity = 0;
        if (!d.GetBufferByteSize(buffer, capacity) || capacity < layout.bytes) return false;
        void* ptr = d.MapBuffer(buffer, 0, layout.bytes);
        if (!ptr) return false;
        std::memset(ptr, 0xcd, layout.bytes);
        if (upload) {
            for (u32 m = 0; m < layout.levels; ++m) {
                const auto n = layout.regions[m].bufferImageHeight;
                for (u32 f = 0; f < kFaces; ++f) {
                    const auto px = Input(m, f);
                    for (u32 y = 0; y < n; ++y) {
                        auto* row = layout.Row(ptr, m, f, y);
                        for (u32 x = 0; x < n; ++x)
                            std::memcpy(row + x * sizeof(Pixel), px.data(), sizeof(Pixel));
                    }
                }
            }
        }
        d.UnmapBuffer(buffer);

        const auto handle = d.CreateCommandBuffer(CommandQueueType::Graphics);
        if (handle == handles::INVALID_COMMAND_BUFFER) return false;
        auto* cmd = d.GetCommandBuffer(handle);
        bool ok = cmd && cmd->Begin();
        if (ok) {
            ResourceBarrier b{};
            b.resource = tex;
            b.beforeState = upload ? ResourceState::Unknown : ResourceState::ShaderResource;
            b.afterState = upload ? ResourceState::CopyDest : ResourceState::CopySource;
            cmd->InsertBarrier(&b, 1);
            if (upload) cmd->CopyBufferToTexture(buffer, tex, layout.regions.data(), layout.levels);
            else cmd->CopyTextureToBuffer(tex, buffer, layout.regions.data(), layout.levels);
            b.beforeState = b.afterState;
            b.afterState = ResourceState::ShaderResource;
            cmd->InsertBarrier(&b, 1);
            QueueSubmitInfo submit{};
            submit.cmdBuffer = handle;
            ok = cmd->End() && d.Submit(submit) && cmd->WaitForCompletion();
            if (!ok && (!d.WaitIdleConfirmed() || d.IsDeviceRemoved()))
                primal::diag::FatalPipelineExit("[MetalIBL] Transfer status unknown");
        }
        d.DestroyCommandBuffer(handle);
        if (!d.Confirm(Name(p)) || !ok) return false;
        if (upload) return true;
        ptr = d.MapBuffer(buffer, 0, layout.bytes);
        if (!ptr) return false;
        const bool intact = Inspect(p, layout, ptr, errors);
        d.UnmapBuffer(buffer);
        return intact;
    };
    const bool ok = run();
    d.DestroyBuffer(buffer);
    return ok;
}

int Test(ObservedMetal& d) {
    IBLPrecomputer ibl(&d);
    if (!ibl.Initialize()) return 1;
    TextureDesc desc{};
    desc.type = TextureType::TextureCube;
    desc.format = DataFormat::RGBA16_Float;
    desc.size = {kEnv, kEnv, 1};
    desc.arraySize = 1;
    desc.mipLevels = kMips;
    desc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest | TextureUsage::CopySource;
    desc.memoryUsage = GPUMemoryUsage::Static;
    desc.name = "IBL test constant environment";
    const auto env = d.CreateTexture(desc);
    if (env == handles::INVALID_RESOURCE) return 1;
    u32 errors = 0;
    bool ok = Transfer(d, env, Pass::Upload, errors) && Transfer(d, env, Pass::Source, errors) && !errors;
    // Keep both outputs alive until both readbacks have completed to prevent cross-bake reuse.
    auto irr = handles::INVALID_RESOURCE, spec = handles::INVALID_RESOURCE;
    if (ok) {
        irr = ibl.ComputeIrradianceMap(env, kIrr);
        ok = d.Confirm("bake_irradiance") && irr != handles::INVALID_RESOURCE && irr != env;
    }
    if (ok) {
        spec = ibl.ComputePrefilteredEnvironmentMap(env, kEnv);
        ok = d.Confirm("bake_prefilter") && spec != handles::INVALID_RESOURCE && spec != env && spec != irr;
    }
    if (ok) ok = Transfer(d, irr, Pass::Irradiance, errors) && Transfer(d, spec, Pass::Prefilter, errors);
    if (!d.WaitIdleConfirmed() || d.IsDeviceRemoved())
        primal::diag::FatalPipelineExit("[MetalIBL] Final queue completion unconfirmed");
    if (spec != handles::INVALID_RESOURCE && spec != env && spec != irr) d.DestroyTexture(spec);
    if (irr != handles::INVALID_RESOURCE && irr != env) d.DestroyTexture(irr);
    d.DestroyTexture(env);
    if (!ok) return 1;
    std::printf("summary,%u,%u\n", kFaces * (kIrr*kIrr + (4*kEnv*kEnv - 1)/3), errors);
    return errors ? 2 : 0;
}

int Run() {
    DeviceDesc desc{};
    desc.platform = RHIPlatform::Metal;
    desc.enableDebug = desc.enableValidation = true;
    std::unique_ptr<ObservedMetal, decltype(&DestroyRHIDevice)> d(new ObservedMetal(desc), &DestroyRHIDevice);
    if (!d->Initialize() || d->GetPlatform() != RHIPlatform::Metal) return 1;
    g_deviceManager.RegisterDevice(d.get());
    PRIMAL_LOG_STREAM(Info, "RHI") << "[MetalIBL] device=" << d->GetDeviceInfo().deviceName;
    return Test(*d);
}
} // namespace

int main() {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    const int result = Run();
    if (result == 1) PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalIBL] Infrastructure or input verification failed";
    pool->release();
    return result;
}
#endif // __APPLE__
