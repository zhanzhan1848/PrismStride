#ifdef NDEBUG
#undef NDEBUG
#endif
#include "EngineTest/Utils/SponzaTextureUpload.h"
#include <cassert>
#include <string>
#include <string_view>

using namespace primal::graphics::rhi;

namespace {
struct Audit {
    u32 textureCalls{}, errors{};
    bool textureDestination{}, textureStaging{};
    int texture{}, *command{};
};

struct Fixture {
    Audit audit{};
    std::string_view failure;
    bool idle{true}, removed{};
    std::string calls;
    unsigned char pixels[32]{};
    void Record(const char* event) {
        if (!calls.empty()) calls += ' ';
        calls += event;
    }
    // Zero is a valid RHI handle and must also be destroyed on failure.
    ResourceHandle CreateTexture(const TextureDesc& d) {
        assert(audit.textureDestination && d.mipLevels == (d.size.x == 1 ? 1 : 3));
        Record("texture");
        return failure == "CreateTexture" ? handles::INVALID_RESOURCE : 0;
    }
    ResourceHandle CreateBuffer(const BufferDesc& d) {
        assert(audit.textureStaging && (d.size == sizeof(pixels) || d.size == 4));
        Record("buffer");
        return failure == "CreateBuffer" ? handles::INVALID_RESOURCE : 1;
    }
    bool UpdateBufferData(ResourceHandle h, const unsigned char* p, u64 bytes, u64 offset) {
        assert(audit.textureStaging && h == 1 && p == pixels && (bytes == 32 || bytes == 4) && !offset);
        Record("write");
        return failure != "UpdateBufferData";
    }
    CommandBufferHandle CreateCommandBuffer(CommandQueueType type) {
        assert(type == CommandQueueType::Graphics);
        Record("command");
        return failure == "CreateCommandBuffer" ? handles::INVALID_COMMAND_BUFFER : 0;
    }
    bool Reset() { Record("reset"); return failure != "Reset"; }
    bool Begin() { Record("begin"); return failure != "Begin"; }
    void CopyBufferToTexture(ResourceHandle src, ResourceHandle dst, const BufferTextureCopyRegion* region, u32 count) {
        assert(src == 1 && dst == 0 && count == 1 && region->imageExtent.depth == 1);
        Record("copy");
    }
    void GenerateMipmaps(ResourceHandle h) { assert(!h); Record("mips"); }
    bool End() { Record("end"); return failure != "End"; }
    bool Submit(u32 flags) {
        assert(flags == 0 && audit.command == &audit.texture);
        Record("submit");
        return failure != "Submit";
    }
    bool WaitForCompletion() {
        assert(audit.command == &audit.texture);
        Record("wait");
        return failure != "WaitForCompletion";
    }
    bool WaitIdleConfirmed() { assert(!audit.command); Record("idle"); return idle; }
    bool IsDeviceRemoved() const { return removed; }
    void DestroyCommandBuffer(CommandBufferHandle h) { assert(h == 0); Record("free-cmd"); }
    void DestroyBuffer(ResourceHandle h) { assert(h == 1); Record("free-buf"); }
    void DestroyTexture(ResourceHandle h) { assert(h == 0); Record("free-tex"); }

    void Check(const char* stage, const char* expected, int width = 4) {
        failure = stage;
        const auto result = primal::test::sponza::UploadRgba8(*this, [this](CommandBufferHandle handle) {
            assert(handle == 0);
            Record("lookup");
            return failure == "GetCommandBuffer" ? nullptr : this;
        }, &audit, width, width == 4 ? 2 : 1, pixels, DataFormat::RGBA8_sRGB);
        assert(calls == expected);
        assert(!audit.command && !audit.textureDestination && !audit.textureStaging);
        assert(audit.textureCalls == (width > 0 ? 1u : 0u));
        assert(audit.errors == (*stage ? 1u : 0u));
        assert(result.texture == (*stage ? handles::INVALID_RESOURCE : 0));
        assert(*stage ? (result.failure && failure == result.failure) : !result.failure);
        assert(result.unconfirmed == (!idle || removed));
    }
};
} // namespace

int main() {
    Fixture{}.Check("input", "", 0);
    Fixture{}.Check("CreateTexture", "texture");
    Fixture{}.Check("CreateBuffer", "texture buffer free-tex");
    Fixture{}.Check("UpdateBufferData", "texture buffer write free-buf free-tex");
    Fixture{}.Check("CreateCommandBuffer", "texture buffer write command free-buf free-tex");
    Fixture{}.Check("GetCommandBuffer", "texture buffer write command lookup free-cmd free-buf free-tex");
    Fixture{}.Check("Reset", "texture buffer write command lookup reset free-cmd free-buf free-tex");
    Fixture{}.Check("Begin", "texture buffer write command lookup reset begin free-cmd free-buf free-tex");
    Fixture{}.Check("End", "texture buffer write command lookup reset begin copy mips end free-cmd free-buf free-tex");
    Fixture{}.Check("Submit", "texture buffer write command lookup reset begin copy mips end submit idle free-cmd free-buf free-tex");
    Fixture{}.Check("WaitForCompletion", "texture buffer write command lookup reset begin copy mips end submit wait idle free-cmd free-buf free-tex");
    Fixture lost;
    lost.removed = true;
    lost.Check("DeviceRemoved", "texture buffer write command lookup reset begin copy mips end submit wait");
    // No cleanup when completion cannot be proven, even on device removal.
    for (const auto removed : {false, true}) {
        Fixture submit, wait;
        submit.idle = wait.idle = removed;
        submit.removed = wait.removed = removed;
        submit.Check("Submit", "texture buffer write command lookup reset begin copy mips end submit idle");
        wait.Check("WaitForCompletion", "texture buffer write command lookup reset begin copy mips end submit wait idle");
    }
    Fixture{}.Check("", "texture buffer write command lookup reset begin copy mips end submit wait free-cmd free-buf");
    Fixture{}.Check("", "texture buffer write command lookup reset begin copy end submit wait free-cmd free-buf", 1);
}
