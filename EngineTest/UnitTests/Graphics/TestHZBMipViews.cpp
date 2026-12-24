#include "Graphics/Nanite/HZBMipViews.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

using primal::graphics::nanite::HZBMipViews;
using namespace primal::graphics::rhi;

namespace {
#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "HZB view check failed at %d: %s\n", __LINE__, #expr); \
    std::abort(); } } while (false)

static_assert(!std::is_copy_constructible_v<HZBMipViews> && !std::is_copy_assignable_v<HZBMipViews>);
static_assert(!std::is_move_constructible_v<HZBMipViews> && !std::is_move_assignable_v<HZBMipViews>);
static_assert(HZBMipViews::kCapacity == 17);

constexpr u32 levels = HZBMipViews::kCapacity;
constexpr ResourceHandle invalid = handles::INVALID_RESOURCE;
constexpr ResourceHandle firstParent = 1ull << 32;

// Keep distinct generations. A retired view must never reappear on retry.
struct Device {
    ResourceHandle parent{firstParent};
    u32 attempts{}, created{}, destroyed{}, failAt{};
    std::array<bool, 2 * levels> alive{};

    ResourceHandle CreateTextureView(const TextureViewDesc& desc) {
        CHECK(parent != invalid && desc.texture == parent);
        CHECK(desc.viewType == TextureType::Texture2D && desc.format == DataFormat::R32_Float);
        CHECK(desc.firstArraySlice == 0 && desc.arraySize == 1);
        CHECK(desc.mostDetailedMip == created - destroyed && desc.mipCount == 1);
        if (++attempts == failAt) return invalid;
        CHECK(created < alive.size());
        alive[created] = true;
        return created++; // zero is a valid view
    }

    void DestroyTexture(ResourceHandle view) {
        CHECK(parent != invalid && view != parent);
        CHECK(view < created && alive[view]);
        alive[view] = false;
        ++destroyed;
    }

    void RetireParent() {
        CHECK(created == destroyed);
        parent = invalid;
    }
};

void CheckEmpty(const HZBMipViews& views) {
    CHECK(views.Count() == 0);
    for (u32 mip = 0; mip <= levels; ++mip) CHECK(views[mip] == invalid);
}

void CheckLimitsAndParentLifetime() {
    Device device;
    HZBMipViews views;
    CheckEmpty(views);
    CHECK(!views.Ensure(device, invalid, 1));
    CHECK(!views.Ensure(device, device.parent, 0));
    CHECK(!views.Ensure(device, device.parent, levels + 1));
    CHECK(device.attempts == 0);
    CHECK(views.Ensure(device, device.parent, 1));
    CHECK(views.Count() == 1 && views[0] == 0 && views[1] == invalid);
    // Same slot, different generation. Neither a resize nor a parent change
    // may replace a view still held by a recorded descriptor.
    CHECK(!views.Ensure(device, 2ull << 32, 1));
    CHECK(!views.Ensure(device, device.parent, 2));
    CHECK(!views.Ensure(device, invalid, 1));
    CHECK(views.Count() == 1 && views[0] == 0 && device.alive[0]);
    CHECK(device.attempts == 1 && device.destroyed == 0);
    views.Reset(device);
    CheckEmpty(views);
    device.RetireParent();
    views.Reset(device);
    device.parent = 0; // zero is also a valid parent
    CHECK(views.Ensure(device, device.parent, 1));
    CHECK(views[0] == 1);
    views.Reset(device);
    device.RetireParent();
}

void CheckSlotReuse() {
    Device device;
    HZBMipViews views;
    std::array<std::array<ResourceHandle, levels>, 3> slots{};
    for (u32 frame = 0; frame < 4; ++frame) {
        CHECK(views.Ensure(device, device.parent, levels));
        CHECK(views.Count() == levels && views[levels] == invalid);
        auto& slot = slots[frame % slots.size()];
        for (u32 mip = 0; mip < levels; ++mip) {
            CHECK(views[mip] == mip);
            if (frame > 0) CHECK(views[mip] == slots[0][mip]);
            slot[mip] = views[mip];
        }
        CHECK(device.attempts == levels && device.destroyed == 0);
    }
    for (const auto& slot : slots)
        for (auto view : slot) CHECK(device.alive[view]);
    views.Reset(device);
    device.RetireParent();
}

void CheckFailureAndRetry() {
    for (u32 failure = 1; failure <= levels; ++failure) {
        Device device;
        device.failAt = failure;
        HZBMipViews views;
        CHECK(!views.Ensure(device, device.parent, levels));
        CheckEmpty(views);
        CHECK(device.attempts == failure && device.created == failure - 1);
        CHECK(device.destroyed == device.created);
        CHECK(views.Ensure(device, device.parent, levels));
        CHECK(views.Count() == levels && device.attempts == failure + levels);
        for (u32 mip = 0; mip < levels; ++mip) {
            CHECK(views[mip] == failure - 1 + mip && device.alive[views[mip]]);
        }
        views.Reset(device);
        CheckEmpty(views);
        device.RetireParent();
    }
}
} // namespace

int main() {
    CheckLimitsAndParentLifetime();
    CheckSlotReuse();
    CheckFailureAndRetry();
    return 0;
}
