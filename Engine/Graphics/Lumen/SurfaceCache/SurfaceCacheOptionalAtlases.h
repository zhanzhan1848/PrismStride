#pragma once

#include "Graphics/RHI/Core/P1OnDemandLifecycle.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include <array>
#include <cstring>
#include <cstdlib>

namespace prism::graphics::lumen {

// Both current LightEval variants bind the indirect input and the no-direct
// output. Publish them as one generation, even when just one is requested.
// Only the graphics queue uses these textures. A ticket is assigned by the
// host after a successful submit, never from a render frame or a slot index.
class SurfaceCacheOptionalAtlases {
    static constexpr auto invalid = rhi::handles::INVALID_RESOURCE;
    struct Generation {
        std::array<rhi::ResourceHandle, 6> textures{invalid, invalid, invalid, invalid, invalid, invalid};
        std::array<u64, 6> ids{};
        u64 lastUse{};
        u32 slot{};
        rhi::ResourceHandle clearRects{invalid};
        rhi::ResourceHandle retiredValidity{invalid};
        rhi::DescriptorSetHandle clearSet{rhi::handles::INVALID_DESCRIPTOR_SET};
        bool clearPending{};
        bool clearRecorded{};
        enum class Proof : u8 { Tracked, Unknown, DeviceIdle };
        Proof proof = Proof::Tracked;
    };

public:
    SurfaceCacheOptionalAtlases() = default;
    DISABLE_COPY_AND_MOVE(SurfaceCacheOptionalAtlases)

    void SetLedger(rhi::RHIResourceLedger* ledger) {
        if (Drained()) ledger_ = ledger;
    }
    bool Present() const { return active_.textures[0] != invalid; }
    bool Drained() const { return !Present() && retiring_.empty(); }
    rhi::ResourceHandle NoDirect(u32 slot) const { return active_.textures[slot]; }
    rhi::ResourceHandle Indirect(u32 slot) const { return active_.textures[3 + slot]; }
    u32 LiveCount() const { return ledger_ && Present() ? 6u : 0u; }
    bool NeedsClear() const { return active_.clearPending; }
    bool HasRecordedClear() const { return active_.clearRecorded; }
    void ClearRecorded() { active_.clearRecorded = true; }
    void CancelRecording() { active_.clearRecorded = false; }
    void OnRecordingSubmitted() {
        if (active_.clearRecorded) active_.clearPending = false;
        active_.clearRecorded = false;
    }
    rhi::DescriptorSetHandle ClearSet() const { return active_.clearSet; }
    rhi::ResourceHandle ClearRects() const { return active_.clearRects; }

    // A leading empty rectangle is a backwards-compatible main-only marker.
    // Old shaders skip the empty rect, then write the same zero twice to each
    // main texel. No invocation reads past the uploaded rectangle count.
    static constexpr std::array<u32, 9> FullClearRects(u32 size, bool mainOnly) {
        if (mainOnly) return {2, 0, 0, 0, 0, 0, 0, size, size};
        return {1, 0, 0, size, size};
    }

    template<class Device>
    static rhi::ResourceHandle CreateFullClearRects(Device& device, u32 size, bool mainOnly,
                                                     u32 slot = 3) {
        auto words = FullClearRects(size, mainOnly);
        // Old kernels see the same full rectangle. Only the single-slot
        // Vulkan variant uses the otherwise unused tail of its descriptor.
        if (!mainOnly && slot < 3) words[5] = 0x53434330u + slot;
        rhi::BufferDesc desc{};
        desc.size = sizeof(words);
        desc.type = rhi::BufferType::Structured;
        desc.memoryUsage = desc.usage = rhi::GPUMemoryUsage::Dynamic;
        desc.structured.elementCount = u32(words.size());
        desc.structured.elementStride = sizeof(u32);
        const auto buffer = device.CreateBuffer(desc);
        if (buffer == invalid) return invalid;
        auto* mapped = device.MapBuffer(buffer);
        if (!mapped) {
            device.DestroyBuffer(buffer);
            return invalid;
        }
        std::memcpy(mapped, words.data(), sizeof(words));
        device.UnmapBuffer(buffer);
        return buffer;
    }

    // The same code runs against a real RHIDeviceBase and a fault-injecting
    // texture allocator in the CPU regression. No synthetic allocation IDs.
    template<class Device>
    bool Sync(Device& device, u32 size, bool needed, u64 frame,
              rhi::DescriptorSetLayoutHandle clearLayout = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT,
              rhi::ResourceHandle* tileValidity = nullptr) {
        CancelRecording();
        if (needed == Present()) return true;
        if (!needed) {
            // The validity bits describe this generation's tile history. Do
            // not reset an in-flight buffer in place or carry it into a retry.
            if (tileValidity) {
                active_.retiredValidity = *tileValidity;
                *tileValidity = invalid;
            }
            Retire(frame);
            Collect(device, completed_, frame);
            return true;
        }
        if (!size || size > UINT32_MAX / size) return false;

        static constexpr const char* names[] = {
            "SurfaceCache_Lighting_NoDirect_0", "SurfaceCache_Lighting_NoDirect_1",
            "SurfaceCache_Lighting_NoDirect_2", "SurfaceCache_IndirectOut_0",
            "SurfaceCache_IndirectOut_1", "SurfaceCache_IndirectOut_2"};
        static constexpr u64 keys[] = {
            rhi::kP1LogicalKeySCNoDirect0, rhi::kP1LogicalKeySCNoDirect1, rhi::kP1LogicalKeySCNoDirect2,
            rhi::kP1LogicalKeySCIndirect0, rhi::kP1LogicalKeySCIndirect1, rhi::kP1LogicalKeySCIndirect2};
        const u64 bytes = u64(size) * size * 8u;
        rhi::TextureDesc desc{};
        desc.size = {size, size, 1};
        desc.format = rhi::DataFormat::RGBA16_Float;
        desc.type = rhi::TextureType::Texture2D;
        const auto baseUsage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::UnorderedAccess;
        Generation next{};
        for (u32 i = 0; i < next.textures.size(); ++i) {
            desc.name = names[i];
            desc.usage = i < 3 ? baseUsage | rhi::TextureUsage::CopySource : baseUsage;
            const auto texture = device.CreateTexture(desc);
            if (texture == invalid) {
                if (ledger_) ledger_->OnCreateFailed(rhi::ResourceOwner::SurfaceCache, bytes, frame);
                // Unpublished textures have never been referenced by a command.
                Release(next, frame);
                Destroy(device, next, 0, frame, false);
                return false;
            }
            next.textures[i] = texture;
            if (ledger_) {
                // Device texture and buffer slot numbers live in different
                // namespaces. This is object identity, not allocator telemetry.
                const u64 backing = texture ^ (u64{1} << 63);
                next.ids[i] = ledger_->OnCreateSucceeded(rhi::ResourceOwner::SurfaceCache,
                    backing, bytes, 0, rhi::ResourceBindingKind::Primary, frame, 0, keys[i]);
            }
        }
        // An activation can occur after the normal page-clear epoch. Its
        // descriptor and read-only rectangle buffer are generation-local so
        // neither is overwritten while an earlier submission is in flight.
        if (clearLayout != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            next.clearRects = CreateFullClearRects(device, size, false);
            if (next.clearRects != invalid)
                next.clearSet = device.CreateDescriptorSet({clearLayout});
            if (next.clearSet == rhi::handles::INVALID_DESCRIPTOR_SET) {
                if (ledger_) ledger_->OnCreateFailed(rhi::ResourceOwner::SurfaceCache, 0, frame);
                Release(next, frame);
                Destroy(device, next, 0, frame, false);
                return false;
            }
            next.clearPending = true;
        }
        active_ = next;
        return true;
    }

    void BindNoDirect(u32 slot, u64 frame) { Bind(slot, frame); }
    void BindIndirect(u32 slot, u64 frame) { Bind(3 + slot, frame); }

    bool Submitted(u64 frame, u32 slot, u64 ticket) {
        if (!ticket || ticket <= lastSubmitted_) return false;
        lastSubmitted_ = ticket;
        if (!Present()) return true; // main-only page clear still needs the acknowledgement
        active_.lastUse = ticket;
        active_.slot = slot;
        OnRecordingSubmitted();
        // The whole generation is retained together. History may be read from
        // either of the two previous slots by resolve and the debug passes.
        if (ledger_) for (u64 id : active_.ids)
            ledger_->OnLastUseSubmit(id, frame, slot, ticket);
        return true;
    }

    void InvalidateCompletionProof() {
        if (Present()) active_.proof = Generation::Proof::Unknown;
    }

    // A verified idle permits safe teardown after an untracked submission,
    // but never retroactively supplies a missing ticket for fast release.
    void OnConfirmedDeviceIdle() {
        const auto recover = [](Generation& g) {
            if (g.proof == Generation::Proof::Unknown) g.proof = Generation::Proof::DeviceIdle;
        };
        recover(active_);
        for (auto& old : retiring_) recover(old);
    }

    void Retire(u64 frame) {
        if (!Present()) return;
        Release(active_, frame);
        retiring_.push_back(active_);
        active_ = {};
    }

    // A failed host wait must leave the currently published generation intact.
    template<class Device>
    bool Shutdown(Device& device, u64 frame) {
        if ((Present() && (active_.proof == Generation::Proof::Unknown || active_.lastUse > completed_)) || !retiring_.empty()) return false;
        Retire(frame);
        Collect(device, completed_, frame);
        lastSubmitted_ = completed_ = 0;
        return true;
    }

    template<class Device>
    void Collect(Device& device, u64 completed, u64 frame) {
        if (completed > completed_) completed_ = completed;
        if (retiring_.empty()) return;
        const bool completedRelease = CompletedReleaseEnabled(device);
        for (u64 i = retiring_.size(); i > 0; --i) {
            const auto& old = retiring_[i - 1];
            if (old.proof == Generation::Proof::Unknown || (old.lastUse && old.lastUse > completed_)) continue;
            Destroy(device, old, completed_, frame, completedRelease);
            retiring_.erase_unordered(i - 1);
        }
    }

private:
    template<class Device>
    static bool CompletedReleaseEnabled(const Device& device) {
        const char* value = std::getenv("PRIMAL_P1_VULKAN_COMPLETED_SC_RELEASE");
        return value && std::strcmp(value, "1") == 0 &&
               device.GetPlatform() == rhi::RHIPlatform::Vulkan;
    }

    void Bind(u32 index, u64 frame) {
        if (ledger_ && active_.ids[index]) ledger_->OnBind(active_.ids[index], frame);
    }

    void Release(const Generation& generation, u64 frame) {
        if (ledger_) for (u64 id : generation.ids)
            if (id) ledger_->OnLogicalRelease(id, frame, generation.slot, generation.lastUse);
    }

    template<class Device>
    void Destroy(Device& device, const Generation& generation, u64 completed, u64 frame,
                 bool completedRelease) {
        if (generation.clearSet != rhi::handles::INVALID_DESCRIPTOR_SET)
            device.DestroyDescriptorSet(generation.clearSet);
        if (generation.clearRects != invalid) device.DestroyBuffer(generation.clearRects);
        if (generation.retiredValidity != invalid) device.DestroyBuffer(generation.retiredValidity);
        for (u32 i = 0; i < generation.textures.size(); ++i) {
            if (generation.textures[i] == invalid) continue;
            bool destroyedAfterCompletion = false;
            if (completedRelease && generation.lastUse && generation.proof == Generation::Proof::Tracked) {
                if constexpr (requires { device.DestroyTextureAfterCompletion(
                                  generation.textures[i], generation.lastUse, completed); }) {
                    destroyedAfterCompletion = device.DestroyTextureAfterCompletion(
                        generation.textures[i], generation.lastUse, completed);
                }
            }
            if (!destroyedAfterCompletion) device.DestroyTexture(generation.textures[i]);
            if (ledger_) ledger_->OnHandleRetireCompleted(generation.ids[i], completed, frame);
        }
    }

    rhi::RHIResourceLedger* ledger_{};
    Generation active_{};
    utl::vector<Generation> retiring_;
    u64 completed_{};
    u64 lastSubmitted_{};
};

// The three lighting images outlive optional atlas generations. A full-page
// clear uses immutable payloads, including one per possible Vulkan write
// slot. Never edit one while an earlier submission can still reference it.
class SurfaceCachePageClear {
public:
    SurfaceCachePageClear() = default;
    DISABLE_COPY_AND_MOVE(SurfaceCachePageClear)

    template<class Device>
    rhi::ResourceHandle Prepare(Device& device, u32 size, bool mainOnly, u32 slot = 3) {
        auto& rects = rects_[mainOnly ? 4 : slot];
        if (rects == rhi::handles::INVALID_RESOURCE)
            rects = SurfaceCacheOptionalAtlases::CreateFullClearRects(device, size, mainOnly, slot);
        return rects;
    }

    // Near-field DDGI may still sample the main atlas after LightEval
    // stops. Clear the ring once on that edge, including same-epoch exits.
    bool NeedsClear(u32 epoch, bool neutral = false) const {
        return !submitted_ || submittedEpoch_ != epoch || (neutral && hasLighting_);
    }
    bool HasRecordedClear() const { return recorded_; }
    // After a submitted clear followed by LightEval, only its write slot
    // can contain lighting. CardFill writes the same slot before LightEval.
    u32 ClearSlot(u32 epoch, u32 frame) const {
        return submitted_ && epoch == submittedEpoch_ + 1u && frame == submittedFrame_ + 1u
            ? submittedSlot_ : 3u;
    }
    void Recorded(u32 epoch, u32 frame = 0, u32 slot = 3) {
        recordedEpoch_ = epoch;
        recordedFrame_ = frame;
        recordedSlot_ = slot;
        recorded_ = true;
    }
    void RecordLighting() { recordedLighting_ = true; }
    void OnRecordingSubmitted() {
        // No clear, a skipped producer or an incomplete recording must
        // never let an earlier slot prove the other two are still zero.
        submittedSlot_ = recorded_ && recordedLighting_ ? recordedSlot_ : 3u;
        submittedFrame_ = recordedFrame_;
        if (recorded_) {
            submittedEpoch_ = recordedEpoch_;
            submitted_ = true;
            hasLighting_ = false;
        }
        if (recordedLighting_) hasLighting_ = true;
        recorded_ = recordedLighting_ = false;
    }
    void CancelRecording() {
        if (recorded_ || recordedLighting_) submittedSlot_ = 3;
        recorded_ = recordedLighting_ = false;
    }
    void Invalidate() {
        CancelRecording();
        submitted_ = hasLighting_ = false;
    }

    template<class Device>
    void Shutdown(Device& device) {
        for (auto& rects : rects_) {
            if (rects != rhi::handles::INVALID_RESOURCE) device.DestroyBuffer(rects);
            rects = rhi::handles::INVALID_RESOURCE;
        }
        Invalidate();
    }

private:
    static constexpr auto invalid = rhi::handles::INVALID_RESOURCE;
    rhi::ResourceHandle rects_[5]{invalid, invalid, invalid, invalid, invalid};
    u32 recordedFrame_{}, submittedFrame_{};
    u32 recordedSlot_{3}, submittedSlot_{3};
    u32 recordedEpoch_{}, submittedEpoch_{};
    bool recorded_{}, submitted_{}, recordedLighting_{}, hasLighting_{};
};

} // namespace prism::graphics::lumen
