/**
 * @file TestVulkanIBLPrecomputer.cpp
 * @brief Phase 4b Tier 4.0 — production IBLPrecomputer path on Vulkan.
 * @details Validates the end-to-end production code path:
 *
 *            IBLPrecomputer::Initialize()  → loads .spv shaders via
 *              CreateComputeShader platform branch (T4.0.4)
 *            IBLPrecomputer::ComputeBRDFIntegrationMap(64)
 *              → dispatches IBL_BRDFIntegration.spv, returns ResourceHandle
 *
 *          Check the low-roughness rows of both the 64 and 512 maps
 *          against a double-precision integration. The separate 64²
 *          TestVulkanIBL_BRDFLUT still checks every pixel.
 *
 * Acceptance:
 *   - Initialize() returns true
 *   - ComputeBRDFIntegrationMap returns non-INVALID handle
 *   - Readback has non-zero bytes (BRDF LUT is well-known non-trivial)
 *   - Zero validation errors
 */

#include "../../TestFramework.h"
#include "Engine/Common/CoreLogStream.h"
#include <algorithm>
#include "Utils/ImageCompare.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RHI/Utils/IBLPrecomputer.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#endif

#include <cmath>
#include <numbers>
#include <cstdint>
#include <cstring>
#include <iostream>

using namespace prism::graphics::rhi;
using namespace prism::math;
using namespace Engine::Test;
namespace et = EngineTest;

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

namespace {

struct DeviceFixture {
    RHIDeviceBase* base{nullptr};
    VulkanDevice* vk{nullptr};
    DeviceDesc desc{};
    bool Init() {
        desc.platform = RHIPlatform::Vulkan;
        desc.enableValidation = true;
        desc.enableDebug = true;
        base = CreateRHIDevice(desc);
        if (!base) return false;
        vk = static_cast<VulkanDevice*>(base);
        return true;
    }
    ~DeviceFixture() { DestroyRHIDevice(base); }
};

// Independent double reference for the two edge texels. Evaluate the
// original GGX quotient in double, without the GPU's split factorization.
// Build radical-inverse coordinates from the bits, one at a time.
double ReferenceEdge(u32 side, u32 row, bool grazing) {
    const double nz = (grazing ? 0.5 : side - 0.5) / side;
    const double vx = std::sqrt(1.0 - nz * nz);
    const double roughness = (row + 0.5) / side;
    const double alpha = roughness * roughness;
    const double k = alpha * 0.5;
    const auto smith = [k](double d) { return d / (d * (1.0 - k) + k); };
    constexpr u32 samples = 1024;
    double sum = 0.0;
    for (u32 i = 0; i < samples; ++i) {
        double y = 0.0, weight = 0.5;
        for (u32 bits = i; bits; bits >>= 1, weight *= 0.5)
            y += (bits & 1u) * weight;
        const double phi = 2.0 * std::numbers::pi * i / samples;
        const double hz = std::sqrt((1.0 - y) / (1.0 + (alpha * alpha - 1.0) * y));
        const double hx = std::cos(phi) * std::sqrt((std::max)(0.0, 1.0 - hz * hz));
        const double vh = vx * hx + nz * hz;
        const double nl = 2.0 * vh * hz - nz;
        if (nl <= 0.0) continue;
        const double visibility = smith(nz) * smith(nl) * vh / (hz * nz + 0.0001);
        const double fresnel = std::pow(1.0 - vh, 5.0);
        sum += (grazing ? fresnel : 1.0 - fresnel) * visibility;
    }
    return sum / samples;
}

} // anonymous namespace

TestResult TestIBLPrecomputer_BRDFLUT_Path(u32 side) {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device init");

    // 1. Instantiate + Initialize the production IBLPrecomputer.
    //    This loads IBL_BRDFIntegration.spv via ShaderRegistry path
    //    (Engine/Graphics/Vulkan/shaders/).
    IBLPrecomputer precomputer(fx.base);
    bool ok = precomputer.Initialize();
    TEST_ASSERT(ok, "IBLPrecomputer::Initialize on Vulkan");

    // 2. Check the smoke size and the actual desktop production size.
    ResourceHandle lut = precomputer.ComputeBRDFIntegrationMap(side);
    TEST_ASSERT(lut != handles::INVALID_RESOURCE, "ComputeBRDFIntegrationMap");

    // 3. Read back the LUT to verify non-zero output. BRDF LUT is RGBA16F,
    //    well-known non-trivial data (A from ~0 to ~1, B from 0 to ~0.5).
    BufferDesc readbackDesc{};
    readbackDesc.size = u64(side) * side * 8;  // RGBA16F = 8 bytes/px
    readbackDesc.type = BufferType::Raw;
    readbackDesc.memoryUsage = GPUMemoryUsage::Readback;
    readbackDesc.name = "IBLPrecomputer_LUT_Readback";
    ResourceHandle readback = fx.base->CreateBuffer(readbackDesc);
    TEST_ASSERT(readback != handles::INVALID_RESOURCE, "CreateBuffer readback");

    CommandBufferHandle cmd = fx.base->CreateCommandBuffer(CommandQueueType::Graphics);
    VulkanCommandBuffer* vcmd = fx.vk->GetCommandBuffer(cmd);
    TEST_ASSERT(vcmd->Reset() && vcmd->Begin(), "Begin");

    // LUT is written by compute (StorageImage) — transition to CopySource.
    ResourceBarrier toCopy{};
    toCopy.resource = lut;
    toCopy.beforeState = ResourceState::UnorderedAccess;
    toCopy.afterState = ResourceState::CopySource;
    toCopy.subresource = 0xFFFFFFFF;
    toCopy.queueFamily = 0xFFFFFFFF;
    vcmd->InsertBarrier(&toCopy, 1);

    BufferTextureCopyRegion region{};
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {side, side, 1};
    vcmd->CopyTextureToBuffer(lut, readback, &region, 1);

    TEST_ASSERT(vcmd->End() && vcmd->Submit(0) && vcmd->WaitForCompletion(), "Submit");
    fx.base->DestroyCommandBuffer(cmd);

    // 4. Inspect readback: count non-zero texels, sample well-known anchors.
    void* mapped = fx.base->MapBuffer(readback, 0, readbackDesc.size);
    TEST_ASSERT(mapped != nullptr, "MapBuffer readback");

    u32 nonZero = 0;
    bool finite = true;
    for (u32 i = 0; i < side * side; ++i) {
        u8* p = static_cast<u8*>(mapped) + i * 8;
        u16 hr, hg, hb, ha;
        std::memcpy(&hr, p + 0, 2);
        std::memcpy(&hg, p + 2, 2);
        std::memcpy(&hb, p + 4, 2);
        std::memcpy(&ha, p + 6, 2);
        if (hr || hg || hb || ha) ++nonZero;
        finite &= (hr & 0x7c00u) != 0x7c00u && (hg & 0x7c00u) != 0x7c00u;
    }

    // Sample (NdotV~1, roughness~1) corner — expected A near 0.31 and B near zero.
    auto half_to_float = [](u16 h) -> float {
        u32 sign = (h >> 15) & 0x1;
        u32 exp = (h >> 10) & 0x1F;
        u32 mant = h & 0x3FF;
        if (exp == 0) return 0.0f;
        u32 bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    // At 512², roughness^4 - 1 rounds to -1 for rows 0..6. Check all
    // those rows plus the transition, not only the opposite corner.
    double edgeError = 0.0;
    for (u32 row = 0; row < (side == 512 ? 9u : 1u); ++row) {
        const auto* start = static_cast<const u8*>(mapped) + row * side * 8;
        u16 mirror{}, grazing{};
        std::memcpy(&mirror, start + (side - 1) * 8, 2);
        std::memcpy(&grazing, start + 2, 2);
        edgeError = (std::max)(edgeError, std::abs(half_to_float(mirror) - ReferenceEdge(side, row, false)));
        edgeError = (std::max)(edgeError, std::abs(half_to_float(grazing) - ReferenceEdge(side, row, true)));
    }
    u8* corner = static_cast<u8*>(mapped) + (side * side - 1) * 8;
    u16 cR, cG;
    std::memcpy(&cR, corner + 0, 2);
    std::memcpy(&cG, corner + 2, 2);
    float cornerA = half_to_float(cR);
    float cornerB = half_to_float(cG);

    fx.base->UnmapBuffer(readback);

    std::cout << "[TestVulkanIBLPrecomputer] nonZero texels: " << nonZero << "/" << (side * side)
              << "  corner(NdotV~1,rough~1) A=" << cornerA << " B=" << cornerB
              << " (expected A≈0.31 B≈0)" << std::endl;

    PRIMAL_LOG_STREAM(Info, "Render") << "[BRDFLUT] side=" << side << " max edge error=" << edgeError;
    TEST_ASSERT(finite && edgeError < 0.001, "Low-roughness GGX edges vs double reference");
    // Smoke bar: most texels should be non-zero (LUT is non-trivial).
    TEST_ASSERT(nonZero > (side * side * 8 / 10), "BRDF LUT has >80% non-zero texels");
    // Anchor sanity: roughness=1 + NdotV=1 should give A in [0.3, 0.6].
    TEST_ASSERT(cornerA > 0.3f && cornerA < 0.6f, "corner A in expected range");

    // Cleanup.
    fx.base->DestroyBuffer(readback);
    fx.base->DestroyTexture(lut);
    return TestResult::Passed;
}

void RegisterVulkanIBLPrecomputer_Tests() {
    auto suite = std::make_shared<TestSuite>("VulkanIBLPrecomputer_Tests");
    suite->AddTestCase(TestCase("BRDFLUT_Path", [] { return TestIBLPrecomputer_BRDFLUT_Path(64); }));
    suite->AddTestCase(TestCase("BRDFLUT_Desktop", [] { return TestIBLPrecomputer_BRDFLUT_Path(512); }));
    TestRunner::RegisterTestSuite(suite);
}

int main() {
    RegisterVulkanIBLPrecomputer_Tests();
    const auto runStats = TestRunner::RunAllSuites();
    return runStats.failedTests == 0 ? 0 : 1;
}

#else

int main() {
    std::cout << "Vulkan backend disabled; TestVulkanIBLPrecomputer is a no-op." << std::endl;
    return 0;
}

#endif
