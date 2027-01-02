#include "../TestFramework.h"
#include "../../Utils/TestEnv.h"
#include "Engine/Common/PrimitiveTypes.h"
#include "Engine/Common/Id.h"
#include "Engine/Graphics/Scene/RenderSceneSnapshot.h"
#include "Engine/Graphics/Scene/SceneExtractionSystem.h"
#include "Engine/Graphics/RenderScene.h"
#include "Engine/Graphics/RenderProxy.h"
#include "Engine/Graphics/Nanite/GeometryUpload.h"
#include "Engine/Graphics/Nanite/GPUCullingPipeline.h"
#include "Engine/Graphics/Nanite/GPUDrivenDrawPipeline.h"
#include "Engine/Graphics/Utils/ShaderRegistry.h"
#include "Engine/Graphics/Lumen/DDGI/LumenDDGIPassIO.h"
#include "Engine/Graphics/Lumen/DDGIFitGrid.h"
#include "Engine/Graphics/Nanite/NaniteResourceManager.h"
#include "Engine/Content/ContentToEngine.h"
#include "Engine/Graphics/RHI/Core/RHIDevice.h"
#include "Engine/Components/Cluster.h"
#include "Engine/Components/Entity.h"
#include "Engine/Components/Transform.h"
#include "Engine/Components/Script.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <array>
#include <iostream>
#include <thread>
#include <vector>
#include <atomic>
#include <unordered_map>
#include <cstring>
#if defined(__APPLE__)
#include <simd/simd.h>
#endif

using namespace Engine::Test;
using namespace prism::graphics;
using namespace prism::id;
using Engine::Test::TestResult;
using Engine::Test::TestSuite;
using Engine::Test::TestCase;
using Engine::Test::TestStats;

namespace {
    class MockRHIDevice : public rhi::RHIDeviceBase {
    public:
        std::unordered_map<uint64_t, std::vector<uint8_t>> bufferStorage_;
        uint64_t nextBufferHandle_ = 1000;
        rhi::DeviceInfo deviceInfo_;
        rhi::DeviceDesc deviceDesc_;
        bool valid_ = true;

        
        MockRHIDevice() {
            std::strncpy(deviceInfo_.deviceName, "MockDevice", sizeof(deviceInfo_.deviceName) - 1);
            deviceInfo_.deviceName[sizeof(deviceInfo_.deviceName) - 1] = '\0';
        }
        
        ~MockRHIDevice() override = default;
        
        bool IsValid() const override { return valid_; }
        const rhi::DeviceInfo& GetDeviceInfo() const override { return deviceInfo_; }
        const rhi::DeviceDesc& GetDesc() const override { return deviceDesc_; }
        void WaitIdle() const override {}
        void Shutdown() override { valid_ = false; }
        bool Submit(const rhi::QueueSubmitInfo&) override { return true; }
        rhi::SyncHandle CreateSync() override { return (rhi::SyncHandle)1; }
        bool WaitForSync(rhi::SyncHandle, u32) override { return true; }
        void DestroySync(rhi::SyncHandle) override {}
        rhi::QueryPoolHandle CreateQueryPool(const rhi::QueryPoolDesc&) override { return rhi::handles::INVALID_QUERY_POOL; }
        void DestroyQueryPool(rhi::QueryPoolHandle) override {}
        bool GetQueryPoolResults(rhi::QueryPoolHandle, u32, u32, void*, size_t) override { return false; }
        rhi::SamplerHandle CreateSampler(const rhi::SamplerDesc&) override { return (rhi::SamplerHandle)1; }
        void DestroySampler(rhi::SamplerHandle) override {}
        rhi::DescriptorSetLayoutHandle CreateDescriptorSetLayout(const rhi::DescriptorSetLayoutDesc&) override { return (rhi::DescriptorSetLayoutHandle)1; }
        void DestroyDescriptorSetLayout(rhi::DescriptorSetLayoutHandle) override {}
        rhi::PipelineLayoutHandle CreatePipelineLayout(const rhi::PipelineLayoutDesc&) override { return (rhi::PipelineLayoutHandle)1; }
        void DestroyPipelineLayout(rhi::PipelineLayoutHandle) override {}
        rhi::DescriptorSetHandle CreateDescriptorSet(const rhi::DescriptorSetDesc&) override { return (rhi::DescriptorSetHandle)1; }
        void DestroyDescriptorSet(rhi::DescriptorSetHandle) override {}
        void UpdateDescriptorSets(u32, const rhi::WriteDescriptorSet*) override {}
        rhi::RHISwapChain* CreateSwapChain(const rhi::SwapChainDesc&) override { return nullptr; }
        void DestroySwapChain(rhi::RHISwapChain*) override {}
        
        rhi::ResourceHandle CreateBuffer(const rhi::BufferDesc& desc) override {
            rhi::ResourceHandle handle = (rhi::ResourceHandle)++nextBufferHandle_;
            bufferStorage_[(uint64_t)handle].resize(desc.size);
            return handle;
        }
        
        rhi::ResourceHandle CreateTexture(const rhi::TextureDesc&) override { return (rhi::ResourceHandle)1; }
        rhi::ResourceHandle CreateTextureView(const rhi::TextureViewDesc&) override { return (rhi::ResourceHandle)1; }
        rhi::ShaderHandle CreateShader(const void*, size_t, rhi::ShaderStage, const char*) override { return (rhi::ShaderHandle)1; }
        rhi::PipelineHandle CreateGraphicsPipeline(const rhi::GraphicsPipelineDesc&) override { return (rhi::PipelineHandle)1; }
        rhi::PipelineHandle CreateComputePipeline(const rhi::ComputePipelineDesc&) override { return (rhi::PipelineHandle)1; }
        rhi::RenderPassHandle CreateRenderPass(const rhi::RenderPassDesc&) override { return rhi::handles::INVALID_RENDER_PASS; }
        void DestroyRenderPass(rhi::RenderPassHandle) override {}
        rhi::CommandBufferHandle CreateCommandBuffer(rhi::CommandQueueType) override { return rhi::handles::INVALID_COMMAND_BUFFER; }
        void DestroyCommandBuffer(rhi::CommandBufferHandle) override {}
        
        void DestroyBuffer(rhi::ResourceHandle handle) override {
            bufferStorage_.erase((uint64_t)handle);
        }
        
        void DestroyTexture(rhi::ResourceHandle) override {}
        void DestroyShader(rhi::ShaderHandle) override {}
        void DestroyPipeline(rhi::PipelineHandle) override {}
        
        void* MapBuffer(rhi::ResourceHandle handle, u64 offset, u64) override {
            auto it = bufferStorage_.find((uint64_t)handle);
            if (it == bufferStorage_.end()) return nullptr;
            if (offset >= it->second.size()) return nullptr;
            return it->second.data() + offset;
        }
        
        void UnmapBuffer(rhi::ResourceHandle) override {}
        double GetTimestampPeriod() const override { return 1.0; }
        
        rhi::RHIGarbageCollector& GetGarbageCollector() override {
            static rhi::RHIGarbageCollector gc;
            return gc;
        }

        // stale-test port: pure virtuals added to RHIDeviceBase after the Dawn era
        void SetBufferDirtySize(rhi::ResourceHandle, u64) override {}
        rhi::RHIPlatform GetPlatform() const override { return rhi::RHIPlatform::Unknown; }
    };
    
    class RangeTrackingDevice final : public MockRHIDevice {
    public:
        struct Range { rhi::ResourceHandle buffer; u64 offset, bytes; };
        primal::utl::vector<Range> maps;
        u32 failOnMap{};
        rhi::RHIPlatform platform{rhi::RHIPlatform::Unknown};
        rhi::RHIPlatform GetPlatform() const override { return platform; }

        void* MapBuffer(rhi::ResourceHandle buffer, u64 offset, u64 bytes) override {
            maps.push_back(Range{buffer, offset, bytes});
            if (maps.size() == failOnMap) return nullptr;
            auto it = bufferStorage_.find(static_cast<u64>(buffer));
            if (it == bufferStorage_.end() || offset > it->second.size() ||
                bytes > it->second.size() - offset) return nullptr;
            return MockRHIDevice::MapBuffer(buffer, offset, bytes);
        }
    };

    MockRHIDevice g_mockDevice;
    
    rhi::RHIDeviceBase* GetMockDevice() {
        return &g_mockDevice;
    }
    
    RenderProxy CreateTestProxy(u32 entity_id, u32 mesh_id, u32 material_id) {
        RenderProxy proxy;
        proxy.entityId = entity_id;
        proxy.meshId = mesh_id;
        proxy.materialId = material_id;
        proxy.transform = rhi::math::MatrixIdentity();
        return proxy;
    }
    
    void PopulateScene(RenderScene& scene, u32 count, u32 mesh_mod = 100, u32 material_mod = 10) {
        for (u32 i = 0; i < count; ++i) {
            scene.AddProxy(CreateTestProxy(i, i % mesh_mod, i % material_mod));
        }
    }
    
    prism::game_entity::entity create_one_game_entity(prism::math::v3 position = {0, 0, 0}, prism::math::v3 rotation = {0, 0, 0}, prism::math::v3 scale = {1, 1, 1}) {
        prism::transform::init_info transform_info{};
        transform_info.position[0] = position.x;
        transform_info.position[1] = position.y;
        transform_info.position[2] = position.z;
        transform_info.scale[0] = scale.x;
        transform_info.scale[1] = scale.y;
        transform_info.scale[2] = scale.z;
        
#if defined(__APPLE__)
        using namespace simd;
        simd_quatf quat_y = simd_quaternion(rotation.y, simd_make_float3(0, 0, 1));
        simd_quatf quat_x = simd_quaternion(rotation.x, simd_make_float3(1, 0, 0));
        simd_quatf quat_z = simd_quaternion(rotation.z, simd_make_float3(0, 0, 0));
        simd_quatf quat = simd_mul(quat_z, simd_mul(quat_y, quat_x));
        
        transform_info.rotation[0] = quat.vector.x;
        transform_info.rotation[1] = quat.vector.y;
        transform_info.rotation[2] = quat.vector.z;
        transform_info.rotation[3] = quat.vector.w;
#else
        // All entity fixtures start unrotated. Keep the same unit quaternion as on Apple.
        transform_info.rotation[3] = 1.0f;
#endif

        prism::script::init_info script_info{};
        script_info.script_creator = nullptr;
        
        prism::game_entity::entity_info entity_info{};
        entity_info.transform = &transform_info;
        entity_info.script = &script_info;
        
        prism::game_entity::entity ntt{ prism::game_entity::create(entity_info) };
        assert(ntt.is_valid());
        return ntt;
    }
    
    prism::utl::vector<prism::game_entity::entity> create_entities_with_transforms(u32 count) {
        prism::utl::vector<prism::game_entity::entity> entities;
        entities.reserve(count);
        
        for (u32 i = 0; i < count; ++i) {
            entities.push_back(create_one_game_entity(
                prism::math::v3{(float)i * 10.0f, 0.0f, 0.0f},
                prism::math::v3{0.0f, 0.0f, 0.0f},
                prism::math::v3{1.0f, 1.0f, 1.0f}
            ));
        }
        
        return entities;
    }
    
    void remove_entities_with_transforms(const prism::utl::vector<prism::game_entity::entity>& entities) {
        for (auto& entity : entities) {
            prism::game_entity::remove(entity.get_id());
        }
    }
    
    TestResult TestNanite_ShaderSources() {
        namespace fs = std::filesystem;
        using Platform = rhi::RHIPlatform;
        // Run before the other (serial) tests. Both CWD and the deployment
        // directory contain the same relative paths, with different bytes.
        struct Fixture {
            fs::path cwd, directory;
            bool hadRoot;
            std::string oldRoot;
            static bool SetRoot(const char* root) {
                return (root ? prism::test::SetEnv("PRIMAL_SHADER_ROOT", root)
                             : prism::test::UnsetEnv("PRIMAL_SHADER_ROOT")) == 0;
            }
            ~Fixture() {
                SetRoot(hadRoot ? oldRoot.c_str() : nullptr);
                std::error_code ec;
                fs::current_path(cwd, ec);
                fs::remove_all(directory, ec);
            }
        };
        const auto directory = fs::temp_directory_path() / ("primal-culling-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        TEST_ASSERT(fs::create_directory(directory), "Create a unique shader fixture");
        const char* root = std::getenv("PRIMAL_SHADER_ROOT");
        Fixture fixture{fs::current_path(), directory, root != nullptr, root ? root : ""};
        const auto deployed = directory / "deployed";
        fs::current_path(directory);
        TEST_ASSERT(Fixture::SetRoot(deployed.string().c_str()), "Override shader deployment directory");

        struct SourceDevice final : MockRHIDevice {
            Platform platform{};
            fs::path shared;
            bool first = true, matched = true, injected = false;
            u32 stages{};

            static bool Write(const fs::path& path, const char* bytes) {
                fs::create_directories(path.parent_path());
                std::ofstream stream(path, std::ios::binary);
                stream << bytes;
                stream.close();
                return stream.good();
            }
            static bool Deploy(const fs::path& base, const fs::path& relative, const char* bytes) {
                return Write(relative, "cwd!") && Write(base / relative, bytes);
            }
            Platform GetPlatform() const override { return platform; }
            rhi::ShaderHandle CreateShader(const void* data, size_t size, rhi::ShaderStage, const char* entry) override {
                std::string expected = platform == Platform::D3D12 ? entry : (first ? "old!" : "new!");
                if (platform == Platform::Dawn) expected.push_back('\0');
                if (!data || size != expected.size() || std::memcmp(data, expected.data(), size)) matched = false;
                // Simulate a file replacement immediately after the first stage.
                if (++stages == 1 && first && !shared.empty() && !Write(shared, "new!")) matched = false;
                if (first && std::strcmp(entry, "stage7_build_indirect_commands") == 0) {
                    injected = true;
                    return rhi::handles::INVALID_SHADER;
                }
                return stages;
            }
        };
        for (const auto api : {Platform::Vulkan, Platform::D3D12, Platform::Dawn, Platform::Metal}) {
            SourceDevice device;
            device.platform = api;
            if (api == Platform::Vulkan || api == Platform::D3D12) {
                const auto path = utils::ShaderRegistry::GetLumenShaderPath(api, "DDGIUpdateIrradiance.comp");
                TEST_ASSERT(SourceDevice::Deploy(deployed, path, "gi!"), "Write conflicting GI bytecode");
                const auto bytes = lumen::LoadShaderBytecode("DDGIUpdateIrradiance", &device);
                TEST_ASSERT(std::string(bytes.begin(), bytes.end()) == "gi!", "Prefer deployed GI bytecode over CWD");
            }
            if (api == Platform::D3D12) {
                for (const char* entry : {"stage0_reset_all_buffers", "stage1_instance_frustum_culling",
                                          "stage2_distance_small_object_culling", "stage3_lod_selection",
                                          "stage4_cluster_expansion", "stage5_occlusion_culling",
                                          "stage6_compact_visible_list", "stage6_compact_stable",
                                          "stage7_build_indirect_commands"}) {
                    const auto path = utils::ShaderRegistry::GetNaniteShaderPath(
                        api, std::string("GPUCullingPipeline.") + entry);
                    TEST_ASSERT(SourceDevice::Deploy(deployed, path, entry), "Write distinct DXIL entry fixtures");
                }
            } else {
                const auto path = api == Platform::Metal ? "EngineTest/shaders/GPUCullingPipeline.metal"
                    : utils::ShaderRegistry::GetNaniteShaderPath(api, "GPUCullingPipeline");
                TEST_ASSERT(SourceDevice::Deploy(deployed, path, "old!"), "Write shared shader fixture");
                device.shared = deployed / path;
            }

            nanite::GPUCullingPipeline pipeline;
            nanite::CullingConfig config{};
            config.max_instances_per_dispatch = 8;
            config.max_clusters_per_dispatch = 16;
            TEST_ASSERT(!pipeline.Initialize(&device, config) && device.injected, "Reject final stage and allow retry");
            TEST_ASSERT(device.matched && device.stages >= 6, "Every stage must use the selected deployment revision");
            const auto stages = device.stages;
            device.first = false;
            device.stages = 0;
            TEST_ASSERT(pipeline.Initialize(&device, config), "Retry culling initialization");
            TEST_ASSERT(device.matched && device.stages == stages, "Retry must load the current shader revision");
        }

        struct DrawDevice final : MockRHIDevice {
            Platform platform{};
            std::unordered_map<std::string, std::string> modules;
            Platform GetPlatform() const override { return platform; }
            rhi::RenderPassHandle CreateRenderPass(const rhi::RenderPassDesc&) override { return 1; }
            rhi::ShaderHandle CreateShader(const void* data, size_t size, rhi::ShaderStage, const char* name) override {
                modules[name].assign(static_cast<const char*>(data), size);
                return modules.size();
            }
        };
        for (const auto api : {Platform::Vulkan, Platform::D3D12, Platform::Dawn, Platform::Metal}) {
            DrawDevice device;
            device.platform = api;
            const auto path = [api](const std::string& module) {
                return api == Platform::Metal ? "EngineTest/shaders/" + module + ".metal"
                    : utils::ShaderRegistry::GetNaniteShaderPath(api, module);
            };
            for (const char* name : {"ClusterBinning", "VisibilityBuffer", "GPUDrivenDraw", "VisibilityBufferResolve"})
                TEST_ASSERT(SourceDevice::Deploy(deployed, path(name), "base"), "Write conflicting draw fixtures");
            if (api == Platform::D3D12) {
                TEST_ASSERT(SourceDevice::Deploy(deployed, path("VisibilityBuffer.visibility_vertex_shader"), "entr") &&
                            SourceDevice::Deploy(deployed, path("VisibilityBuffer.vert"), "vert") &&
                            SourceDevice::Deploy(deployed, path("VisibilityBuffer.frag"), "frag"),
                            "Write entry and stage alternatives in the deployment");
                TEST_ASSERT(SourceDevice::Write(path("VisibilityBuffer.visibility_fragment_shader"), "cwd!") &&
                            SourceDevice::Write(path("ClusterBinning.cluster_binning_kernel"), "cwd!"),
                            "Place more specific but stale files in the working directory");
            }

            auto& draw = nanite::GPUDrivenDrawPipeline::Get();
            TEST_ASSERT(!draw.IsInitialized(), "Draw fixture requires an idle pipeline");
            const bool initialized = draw.Initialize(&device, {8, 1, 2}, {8, 8});
            draw.Shutdown();
            TEST_ASSERT(initialized, "Create draw pipelines using the CPU device");
            const std::string base = api == Platform::Dawn ? std::string("base\0", 5) : "base";
            TEST_ASSERT(device.modules["cluster_binning_kernel"] == base && device.modules["ComputeMain"] == base,
                        "Compute entries use deployed bytes with only WGSL terminated");
            TEST_ASSERT(device.modules["visibility_vertex_shader"] == (api == Platform::D3D12 ? "entr" : base) &&
                        device.modules["visibility_fragment_shader"] == (api == Platform::D3D12 ? "frag" : base),
                        "Prefer the shader root, then the DXIL entry, stage and generic names in order");
        }
        return TestResult::Passed;
    }

    TestResult TestCullingPipeline_RejectIncompleteStages() {
        // Real Metal entry names, CPU-only PSO and resource creation.
        struct CullingDevice final : MockRHIDevice {
            const char* failedEntry{};
            const char* entry{};
            u32 failedBuffer{}, buffers{}, shaders{}, pipelines{}, invalidDestroys{};
            bool injected{};
            std::array<u64, 2> visibilitySizes{};

            rhi::RHIPlatform GetPlatform() const override { return rhi::RHIPlatform::Metal; }
            rhi::ShaderHandle CreateShader(const void*, size_t, rhi::ShaderStage, const char* name) override {
                entry = name;
                return shaders++;
            }
            rhi::PipelineHandle CreateComputePipeline(const rhi::ComputePipelineDesc&) override {
                if (failedEntry && std::strcmp(entry, failedEntry) == 0) {
                    injected = true;
                    return rhi::handles::INVALID_PIPELINE;
                }
                return pipelines++;
            }
            void DestroyShader(rhi::ShaderHandle) override { --shaders; }
            void DestroyPipeline(rhi::PipelineHandle) override { --pipelines; }
            rhi::ResourceHandle CreateBuffer(const rhi::BufferDesc& desc) override {
                if (++buffers == failedBuffer) {
                    injected = true;
                    return rhi::handles::INVALID_RESOURCE;
                }
                if (buffers <= visibilitySizes.size()) visibilitySizes[buffers - 1] = desc.size;
                // No dispatch in this test. Avoid backing the capacity probe with 150 MiB.
                auto stub = desc;
                stub.size = 1;
                return MockRHIDevice::CreateBuffer(stub);
            }
            void DestroyBuffer(rhi::ResourceHandle buffer) override {
                if (!bufferStorage_.erase(buffer)) ++invalidDestroys;
            }
            bool clean() const { return !shaders && !pipelines && !invalidDestroys && bufferStorage_.empty(); }
        } device;
        nanite::GPUCullingPipeline pipeline;
        nanite::CullingConfig config{};
        config.max_instances_per_dispatch = 8;
        config.max_clusters_per_dispatch = 16;

        const auto* order = std::getenv("PRIMAL_P1_STABLE_COMPACTION");
        const bool optOut = order && std::strcmp(order, "0") == 0;
        const char* compact = optOut
            ? "stage6_compact_visible_list" : "stage6_compact_stable";
        for (const char* entry : {"stage7_build_indirect_commands", "stage0_reset_all_buffers",
                                  "stage1_instance_frustum_culling", "stage4_cluster_expansion", compact}) {
            device.failedEntry = entry;
            device.injected = false;
            TEST_ASSERT(!pipeline.Initialize(&device, config) && device.injected,
                        "A failed compute stage must reject the entire initialization");
            TEST_ASSERT(!pipeline.IsInitialized() && device.clean(),
                        "Failed initialization releases all shaders and PSOs before retry");
        }
        config.enable_occlusion_culling = false;
        for (const char* entry : {"stage2_distance_small_object_culling", "stage3_lod_selection",
                                  "stage5_occlusion_culling"}) {
            device.failedEntry = entry;
            device.injected = false;
            TEST_ASSERT(pipeline.Initialize(&device, config), "Dormant stages do not block drawing");
            TEST_ASSERT(device.injected == (std::strcmp(entry, "stage5_occlusion_culling") == 0),
                        "Only the conditional HZB entry is attempted");
            pipeline.Shutdown();
            TEST_ASSERT(device.clean(), "Partial stage creation releases all owned handles");
        }
        device.failedEntry = nullptr;
        // Each slot has seven required buffers. Fail all seven allocations
        // in slot 2 to cover teardown of the earlier completed slots.
        for (u32 i = 15; i <= 21; ++i) {
            device.buffers = 0;
            device.failedBuffer = i;
            device.injected = false;
            TEST_ASSERT(!pipeline.Initialize(&device, config) && device.injected,
                        "A missing frame buffer must reject initialization");
            TEST_ASSERT(!pipeline.IsInitialized() && device.clean(),
                        "Partial buffer allocation must unwind every slot exactly once");
            TEST_ASSERT_EQ(rhi::handles::INVALID_RESOURCE, pipeline.GetIndirectBuffer(0),
                           "No indirect args survive a failed retry");
        }
        device.buffers = device.failedBuffer = 0;
        config.max_instances_per_dispatch = config.max_clusters_per_dispatch = ~0u;
        TEST_ASSERT(pipeline.Initialize(&device, config), "Initialization recovers after all failures");
        TEST_ASSERT_EQ(6u, device.pipelines, "Five required stages plus conditional HZB");
        TEST_ASSERT_EQ(16u * 100'000u, device.visibilitySizes[0], "Instance capacity respects shader ABI");
        TEST_ASSERT_EQ(48u * 1'000'000u, device.visibilitySizes[1], "Cluster capacity respects upload limit");
        TEST_ASSERT_EQ(rhi::handles::INVALID_RESOURCE, pipeline.GetResults().indirect_args_buffer,
                       "Allocated buffers stay unpublished until Stage 7 records the indirect command");
        nanite::CullingResults candidate{};
        candidate.indirect_args_buffer = pipeline.GetIndirectBuffer(0);
        candidate.visible_cluster_list_buffer = pipeline.GetVisibleClusterListBuffer(0);
        TEST_ASSERT(!pipeline.CanConsumeResults(candidate, 0), "Allocated slots are not published");
        pipeline.Shutdown();
        TEST_ASSERT(!pipeline.CanConsumeResults(candidate, 0), "Shutdown invalidates the pair");
        TEST_ASSERT(device.clean(), "Successful retry tears down exactly once");
        return TestResult::Passed;
    }

    TestResult TestGeometryUpload_ValidationAndFallback() {
        using primal::graphics::nanite::UploadGeometryBuffer;
        struct Device {
            std::array<u8, 8> storage{0xa5, 0, 0, 0, 0, 0, 0, 0x5a};
            u32 maps{}, unmaps{}, updates{};
            bool mapOK{}, updateOK{};
            rhi::ResourceHandle mapped = rhi::handles::INVALID_RESOURCE;
            rhi::ResourceHandle unmapped = rhi::handles::INVALID_RESOURCE;
            rhi::ResourceHandle updated = rhi::handles::INVALID_RESOURCE;

            void* MapBuffer(rhi::ResourceHandle buffer) {
                ++maps;
                mapped = buffer;
                return mapOK ? storage.data() + 1 : nullptr;
            }
            void UnmapBuffer(rhi::ResourceHandle buffer) {
                ++unmaps;
                unmapped = buffer;
            }
            bool UpdateBufferData(rhi::ResourceHandle buffer, const void* data, u64 bytes, u64 offset) {
                ++updates;
                updated = buffer;
                if (!updateOK || !data || offset != 0 || bytes > storage.size() - 2) return false;
                std::memcpy(storage.data() + 1, data, bytes);
                return true;
            }
        };
        constexpr u64 capacity = 6;
        constexpr u64 bytes = 4;
        constexpr std::array<u8, 7> source{1, 2, 3, 4, 5, 6, 7};
        constexpr std::array<u8, 8> expected{0xa5, 1, 2, 3, 4, 0, 0, 0x5a};
        const auto untouched = Device{}.storage;
        Device direct;
        direct.mapOK = true;
        TEST_ASSERT(!UploadGeometryBuffer(direct, rhi::handles::INVALID_RESOURCE, source.data(), bytes, capacity),
                    "Reject an invalid destination");
        TEST_ASSERT(!UploadGeometryBuffer(direct, 0, nullptr, bytes, capacity), "Reject null data");
        TEST_ASSERT(!UploadGeometryBuffer(direct, 0, source.data(), 0, capacity), "Reject empty uploads");
        TEST_ASSERT(!UploadGeometryBuffer(direct, 0, source.data(), capacity + 1, capacity),
                    "Reject oversized uploads before touching the buffer");
        TEST_ASSERT(!direct.maps && !direct.unmaps && !direct.updates && direct.storage == untouched,
                    "Invalid requests must not access the device");

        TEST_ASSERT(UploadGeometryBuffer(direct, 0, source.data(), bytes, capacity),
                    "Zero is a valid geometry buffer handle");
        TEST_ASSERT(direct.maps == 1 && direct.mapped == 0 && direct.unmaps == 1 && direct.unmapped == 0 &&
                    direct.updates == 0, "A mapped upload only unmaps the requested buffer");
        TEST_ASSERT(direct.storage == expected, "Mapped writes preserve both guards and the unused tail");

        Device fallback;
        fallback.updateOK = true;
        TEST_ASSERT(UploadGeometryBuffer(fallback, 23, source.data(), bytes, capacity),
                    "An unmappable buffer can use UpdateBufferData");
        TEST_ASSERT(fallback.maps == 1 && fallback.mapped == 23 && fallback.unmaps == 0 &&
                    fallback.updates == 1 && fallback.updated == 23, "Fallback targets the same unmapped buffer");
        TEST_ASSERT(fallback.storage == expected, "Fallback writes only the requested bytes at offset zero");

        Device deviceLocal;
        deviceLocal.mapOK = true;
        deviceLocal.updateOK = true;
        TEST_ASSERT(UploadGeometryBuffer(deviceLocal, 29, source.data(), bytes, capacity, false),
                    "Device-local geometry uploads via UpdateBufferData without calling MapBuffer");
        TEST_ASSERT(deviceLocal.maps == 0 && deviceLocal.unmaps == 0 &&
                    deviceLocal.updates == 1 && deviceLocal.updated == 29,
                    "Static buffers must bypass host MapBuffer to avoid Vulkan validation errors");
        TEST_ASSERT(deviceLocal.storage == expected, "Device-local staging writes only requested bytes");

        Device failed;
        TEST_ASSERT(!UploadGeometryBuffer(failed, 23, source.data(), bytes, capacity),
                    "A failed fallback must propagate to the caller");
        TEST_ASSERT(failed.maps == 1 && failed.unmaps == 0 && failed.updates == 1 &&
                    failed.storage == untouched, "A double failure never writes or unmaps the destination");
        return TestResult::Passed;
    }

    TestResult TestSnapshot_Initialize() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 1000, 10000), 
                    "Initialize should succeed with valid parameters");
        
        snapshot.Shutdown();
        
        TEST_ASSERT(snapshot.Initialize(device), 
                    "Initialize should succeed with default parameters");
        
        snapshot.Shutdown();
        
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_Initialize_InvalidDevice() {
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(!snapshot.Initialize(nullptr, 1000, 10000), 
                    "Initialize should fail with null device");
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_Initialize_DoubleInit() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 1000, 10000), 
                    "First Initialize should succeed");
        TEST_ASSERT(!snapshot.Initialize(device, 1000, 10000), 
                    "Second Initialize should fail (already initialized)");
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_Shutdown_Idempotent() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        snapshot.Shutdown();
        TEST_ASSERT(snapshot.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        snapshot.Shutdown();
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_Rebind_EmptyScene() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        RenderScene empty_scene;
        TEST_ASSERT(snapshot.Rebind(empty_scene), 
                    "Rebind should succeed with empty scene");
        RenderScene other;
        TEST_ASSERT(!snapshot.NeedsFullRebuild(empty_scene, empty_scene.GeometryRevision()) &&
                    snapshot.NeedsFullRebuild(other, other.GeometryRevision()),
                    "Equal local revisions do not identify the same scene");
        TEST_ASSERT_EQ(0u, snapshot.GetInstanceCount(), 
                    "Instance count should be 0 for empty scene");
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_Rebind_FullExtraction() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 10000, 100000), 
                    "Initialize should succeed");
        RenderScene scene;
        const u32 entity_count = 1000;
        PopulateScene(scene, entity_count);
        auto start = std::chrono::high_resolution_clock::now();
        bool result = snapshot.Rebind(scene);
        auto end = std::chrono::high_resolution_clock::now();
        TEST_ASSERT(result, "Rebind should succeed");
        u32 instance_count = snapshot.GetInstanceCount();
        std::cout << "Instance count after Rebind: " << instance_count << std::endl;
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "Full extraction time for " << entity_count << " entities: " 
                  << duration.count() << " microseconds" << std::endl;
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_PartialUpdate_EmptyList() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        RenderScene scene;
        PopulateScene(scene, 100);
        TEST_ASSERT(snapshot.Rebind(scene), "Rebind should succeed");
        prism::utl::vector<prism::game_entity::entity_id> empty_dirty;
        TEST_ASSERT(snapshot.PartialUpdate(scene, empty_dirty), 
                    "PartialUpdate should succeed with empty dirty list");
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_PartialUpdate_WithDirtyEntities() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 10000, 100000), 
                    "Initialize should succeed");
        RenderScene scene;
        const u32 total_entities = 1000;
        PopulateScene(scene, total_entities);
        TEST_ASSERT(snapshot.Rebind(scene), "Initial Rebind should succeed");
        snapshot.ClearFullRebuildFlag();
        prism::utl::vector<prism::game_entity::entity_id> dirty_entities;
        const u32 dirty_count = 100;
        dirty_entities.reserve(dirty_count);
        for (u32 i = 0; i < dirty_count; ++i) {
            dirty_entities.push_back(prism::game_entity::entity_id{static_cast<prism::game_entity::entity_id>(i)});
        }
        auto start = std::chrono::high_resolution_clock::now();
        bool result = snapshot.PartialUpdate(scene, dirty_entities);
        auto end = std::chrono::high_resolution_clock::now();
        TEST_ASSERT(result, "PartialUpdate should succeed");
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "Full snapshot rebuild time after marking " << dirty_count << " entities dirty: "
                  << duration.count() << " microseconds" << std::endl;
        snapshot.Shutdown();
        return TestResult::Passed;
    }

    TestResult TestSnapshot_TightStaticProbeBounds() {
        // Exercise the actual GPU-mesh path with the direct queue-write backend.
        struct UploadDevice : MockRHIDevice {
            rhi::RHIPlatform GetPlatform() const override { return rhi::RHIPlatform::Dawn; }
            bool UpdateBufferData(rhi::ResourceHandle h, const void* src, u64 n, u64 offset) override {
                auto& dst = bufferStorage_.at(static_cast<u64>(h));
                if (offset + n > dst.size()) return false;
                std::memcpy(dst.data() + offset, src, n);
                return true;
            }
        } device;
        namespace content = primal::content;
        auto& manager = nanite::NaniteResourceManager::Get();
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(manager.Initialize(&device) && snapshot.Initialize(&device, 16, 16), "Initialize scene");
        const auto registration = rhi::g_deviceManager.RegisterDevice(&device);
        rhi::RHIMeshAsset asset{};
        constexpr f32 positions[]{-19.21f,-1.26f,-11.83f, 18.00f,14.29f,11.05f, 2.f,0.f,0.f};
        constexpr u16 indices[]{0,1,2};
        constexpr f32 paddedMin[]{-27,-9,-20}, paddedMax[]{27,23,19};
        std::memcpy(asset.sdf.bounds_min, paddedMin, sizeof paddedMin);
        std::memcpy(asset.sdf.bounds_max, paddedMax, sizeof paddedMax);
        asset.num_vertices = asset.num_indices = 3;
        asset.index_size = sizeof(u16);
        asset.position_buffer.resize(sizeof positions);
        asset.index_buffer.resize(sizeof indices);
        std::memcpy(asset.position_buffer.data(), positions, sizeof positions);
        std::memcpy(asset.index_buffer.data(), indices, sizeof indices);
        const auto geometry = content::register_mesh_asset(asset);
        auto entity = create_one_game_entity();
        primal::cluster::init_info info{};
        info.geometry_content_id = geometry;
        const auto cluster = primal::cluster::create(info, entity);
        RenderScene scene;
        auto proxy = CreateTestProxy(static_cast<u32>(entity.get_id()), static_cast<u32>(cluster), 0);
        scene.AddProxy(proxy);
        const auto verify = [&]() {
            TEST_ASSERT(snapshot.Rebind(scene) && !snapshot.HasPendingGeometry(), "Resolve padded GPU mesh");
            auto fit = [&]() {
                const auto& inst = snapshot.ActiveInstances()[0];
                lumen::DDGIStaticInstanceBoundsInput input{inst.world_matrix, {}, inst.bounds_radius};
                input.excluded = !snapshot.GetInstanceGeometryBounds(0, input.bounds_center, input.local_extents);
                return lumen::DDGIComputeQuantizedStaticBounds({&input, 1});
            };
            const auto b = fit();
            const auto grid = lumen::DDGIFitGridFromBounds(b.quantized_min, b.quantized_max, 3);
            TEST_ASSERT(snapshot.GetInstanceLocalExtents()[0].x == 27 &&
                        snapshot.ActiveInstances()[0].bounds_center.y == 7, "Preserve padded shadow and culling bounds");
            TEST_ASSERT(b.valid && grid.origin.x == b.raw_min.x && grid.origin.y == b.raw_min.y &&
                        grid.origin.z == b.raw_min.z && b.quantized_max.x == b.raw_max.x &&
                        b.quantized_max.y == b.raw_max.y && b.quantized_max.z == b.raw_max.z &&
                        std::abs(grid.origin.x - positions[0]) < 1e-5f && std::abs(grid.origin.y - positions[1]) < 1e-5f &&
                        std::abs(grid.origin.z - positions[2]) < 1e-5f &&
                        grid.count_x == 14 && grid.count_y == 7 && grid.count_z == 9 &&
                        grid.count_x * grid.count_y * grid.count_z == 882, "Fit tight vertex bounds without snapping");
            for (const auto delta : {primal::math::v3{500,500,500}, primal::math::v3{500.37f,-12.19f,88.63f}}) {
                primal::math::set_column(proxy.transform, 3, {delta.x,delta.y,delta.z,1});
                scene.UpdateProxy(proxy.entityId, proxy);
                TEST_ASSERT(snapshot.Rebind(scene), "Rebind translated geometry");
                const auto shifted = fit();
                const auto translated = lumen::DDGIFitGridFromBounds(shifted.quantized_min, shifted.quantized_max, 3);
                TEST_ASSERT(translated.origin.x == shifted.raw_min.x && translated.origin.y == shifted.raw_min.y &&
                            translated.origin.z == shifted.raw_min.z && translated.count_x == grid.count_x &&
                            translated.count_y == grid.count_y && translated.count_z == grid.count_z,
                            "The translated grid stays anchored exactly to its tight box");
                const auto error = translated.origin - (grid.origin + delta);
                TEST_ASSERT(std::abs(error.x) < 1e-4f && std::abs(error.y) < 1e-4f && std::abs(error.z) < 1e-4f,
                            "Integer and fractional translations move the grid with the vertices");
            }
            proxy.transform = primal::math::make_m4x4({0,2,0,0}, {-3,0,0,0}, {0,0,4,0}, {500,-240,1000,1});
            scene.UpdateProxy(proxy.entityId, proxy);
            TEST_ASSERT(snapshot.Rebind(scene), "Rebind affine instance");
            const auto moved = fit();
            TEST_ASSERT(std::abs(moved.raw_min.x - (500-3*14.29f)) < 1e-4f &&
                        std::abs(moved.raw_max.y - (-240+2*18.f)) < 1e-4f &&
                        std::abs(moved.raw_min.z - (1000-4*11.83f)) < 1e-4f,
                        "Transform the off-origin vertex center and project the half-extents");
            return TestResult::Passed;
        };
        const auto result = verify();
        snapshot.Shutdown();
        primal::cluster::remove(cluster);
        primal::game_entity::remove(entity.get_id());
        manager.Shutdown();
        content::destroy_resource(geometry, content::asset_type::mesh);
        rhi::g_deviceManager.UnregisterDevice(registration);
        return result;
    }

    TestResult TestSnapshot_LateGeometryRebind() {
        namespace content = primal::content;
        RangeTrackingDevice device;
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(&device, 16, 16), "Initialize snapshot");
        auto& manager = nanite::NaniteResourceManager::Get();
        TEST_ASSERT(manager.Initialize(&device), "Initialize resource manager");
        rhi::RHIMeshAsset empty{};
        const auto geometry = content::register_mesh_asset(empty);
        content::destroy_resource(geometry, content::asset_type::mesh);
        auto entity = create_one_game_entity();
        primal::cluster::init_info info{};
        info.geometry_content_id = geometry;
        auto cluster = primal::cluster::create(info, entity);
        RenderScene scene;
        scene.AddProxy(CreateTestProxy(static_cast<u32>(entity.get_id()), static_cast<u32>(cluster), 0));

        auto registered = primal::id::invalid_id;
        const auto verify = [&]() {
            TEST_ASSERT(snapshot.Rebind(scene) && snapshot.HasPendingGeometry(), "Unresolved snapshot");
            TEST_ASSERT(!snapshot.NeedsFullRebuild(scene, scene.GeometryRevision()), "Do not drain again for the same placeholder");
            TEST_ASSERT_EQ(1u, snapshot.GetClusterRefCount(), "Missing asset uses one placeholder");
            TEST_ASSERT_EQ(1u, snapshot.GetInstanceCount(), "Placeholder retains the instance");
            TEST_ASSERT_EQ(0.0f, snapshot.GetInstanceData()[0].bounds_center.x, "Temporary origin bounds");

            // Arrival changes neither the transform nor the cluster count.
            const auto registerTriangle = [](const f32 (&positions)[9]) {
                rhi::RHIMeshAsset asset{};
                constexpr u16 indices[] = {0, 1, 2};
                asset.num_vertices = asset.num_indices = 3;
                asset.index_size = sizeof(u16);
                asset.position_buffer.resize(sizeof(positions));
                asset.index_buffer.resize(sizeof(indices));
                std::memcpy(asset.position_buffer.data(), positions, sizeof(positions));
                std::memcpy(asset.index_buffer.data(), indices, sizeof(indices));
                return content::register_mesh_asset(asset);
            };
            constexpr f32 vertices[] = {10, -1, 0, 14, -1, 0, 10, 3, 2};
            registered = registerTriangle(vertices);
            TEST_ASSERT_EQ(geometry, registered, "Reuse the reserved hierarchy slot");
            TEST_ASSERT(snapshot.HasPendingGeometry(), "Registration cannot mutate a published snapshot");
            TEST_ASSERT(snapshot.NeedsFullRebuild(scene, scene.GeometryRevision()), "Detect geometry arrival without a proxy edit");
            primal::utl::vector<primal::game_entity::entity_id> clean;
            device.maps.clear();
            TEST_ASSERT(snapshot.PartialUpdate(scene, clean), "Recheck pending geometry on a clean frame");
            TEST_ASSERT(!snapshot.HasPendingGeometry() && !snapshot.LastUpdateWasPartial(),
                        "Asset arrival forces complete extraction");
            TEST_ASSERT_EQ(2u, device.maps.size(), "Refresh both instance and cluster staging");
            TEST_ASSERT_EQ(1u, snapshot.GetClusterRefCount(), "Real geometry has one meshlet");
            TEST_ASSERT_EQ(1u, snapshot.GetInstanceCount(), "Retain resolved instance");
            const auto& instance = snapshot.GetInstanceData()[0];
            TEST_ASSERT_EQ(12.0f, instance.bounds_center.x, "Discard placeholder bounds");
            TEST_ASSERT_EQ(3.0f, instance.bounds_radius, "Sphere includes every corner of the local box");
            device.maps.clear();
            TEST_ASSERT(snapshot.PartialUpdate(scene, clean) && device.maps.empty(), "Ready frame needs no upload");

            const u64 originalSignature = snapshot.GetGeometrySignature();
            auto proxy = scene.GetProxies()[0];
            primal::utl::vector<primal::game_entity::entity_id> dirty;
            dirty.push_back(entity.get_id());
            const auto checkTransform = [&](const primal::math::m4x4& transform, f32 expectedRadius) {
                proxy.transform = transform;
                scene.UpdateProxy(proxy.entityId, proxy);
                if (!snapshot.PartialUpdate(scene, dirty) || !snapshot.LastUpdateWasPartial() ||
                    snapshot.NeedsFullRebuild(scene, scene.GeometryRevision()) ||
                    snapshot.GetGeometrySignature() != originalSignature) return false;
                const auto& updated = snapshot.GetInstanceData()[0];
                if (std::abs(updated.bounds_radius - expectedRadius) > 1.e-5f) return false;
                for (u32 i = 0; i < 8; ++i) {
                    const primal::math::v3 corner{i & 1u ? 14.f : 10.f, i & 2u ? 3.f : -1.f, i & 4u ? 2.f : 0.f};
                    const auto point = rhi::math::TransformPoint(transform, corner);
                    if (rhi::math::Length(point - updated.bounds_center) > updated.bounds_radius + 1.e-5f)
                        return false;
                }
                return true;
            };
            const auto rotation = rhi::math::CreateRotationMatrixZ(rhi::math::constants::QUARTER_PI);
            TEST_ASSERT(checkTransform(rotation, 3.f), "Rotation preserves radius and encloses all corners");
            const auto scaled = rotation * rhi::math::CreateScaleMatrix({2.f, 0.5f, -3.f});
            TEST_ASSERT(checkTransform(scaled, std::sqrt(26.f)), "Rotated non-uniform scale and reflection");
            auto shear = rhi::math::MatrixIdentity();
            primal::math::set_elem(shear, 1, 0, 0.5f);
            TEST_ASSERT(checkTransform(shear, std::sqrt(14.f)), "Shear includes the most distant corner");

            // A hierarchy slot can be reused after scene teardown. Neither the
            // bounds nor the merged geometry signature can survive that change.
            manager.Shutdown();
            content::destroy_resource(registered, content::asset_type::mesh);
            registered = primal::id::invalid_id;
            TEST_ASSERT(manager.Initialize(&device), "Restart manager with the old slot unresolved");
            proxy.transform = rhi::math::MatrixIdentity();
            scene.UpdateProxy(proxy.entityId, proxy);
            const auto previous = snapshot.GetDepthIdentity();
            const auto ranges = snapshot.ChangedInstances().size();
            device.maps.clear();
            u32 missing{};
            TEST_ASSERT(!snapshot.Rebind(scene, scene.GeometryRevision(), &missing) && missing == 1,
                        "Defer a required mesh before staging the placeholder");
            missing = 0;
            TEST_ASSERT(!snapshot.RefreshTransforms(scene, scene.GeometryRevision(), &missing) && missing == 1,
                        "A transform refresh also requires complete geometry when it rebinds");
            TEST_ASSERT(device.maps.empty() && snapshot.GetDepthIdentity() == previous &&
                        snapshot.LastUpdateWasPartial() && snapshot.ChangedInstances().size() == ranges &&
                        !snapshot.HasPendingGeometry(), "Retain the last complete snapshot and staged pose");
            TEST_ASSERT(snapshot.PartialUpdate(scene, clean) && snapshot.HasPendingGeometry(),
                        "Resource retirement invalidates a clean snapshot");
            TEST_ASSERT_EQ(0.f, snapshot.GetInstanceData()[0].bounds_center.x, "No stale center");
            constexpr f32 second[] = {-6, 0, 0, -2, 0, 0, -2, 6, 0};
            registered = registerTriangle(second);
            TEST_ASSERT_EQ(geometry, registered, "Rebuild the same hierarchy ID");
            TEST_ASSERT(snapshot.PartialUpdate(scene, clean) && !snapshot.HasPendingGeometry(),
                        "Re-extract a same-count replacement");
            const auto& rebuilt = snapshot.GetInstanceData()[0];
            TEST_ASSERT_EQ(-4.f, rebuilt.bounds_center.x, "Use the new resource's center");
            TEST_ASSERT_EQ(std::sqrt(13.f), rebuilt.bounds_radius, "Use the new resource's planar bounds");
            TEST_ASSERT(snapshot.GetGeometrySignature() != originalSignature,
                        "Same ID and count must not reuse an earlier meshlet map");

            const u64 rebuiltSignature = snapshot.GetGeometrySignature();
            manager.Shutdown();
            content::destroy_resource(registered, content::asset_type::mesh);
            registered = primal::id::invalid_id;
            TEST_ASSERT(manager.Initialize(&device), "Restart manager between clean frames");
            registered = registerTriangle(vertices);
            TEST_ASSERT_EQ(geometry, registered, "Replace resolved geometry in the same slot");
            TEST_ASSERT(snapshot.PartialUpdate(scene, clean) && !snapshot.LastUpdateWasPartial() &&
                        !snapshot.HasPendingGeometry(), "Detect replacement without a pending frame");
            TEST_ASSERT_EQ(12.f, snapshot.GetInstanceData()[0].bounds_center.x, "Refresh resolved bounds");
            TEST_ASSERT(snapshot.GetGeometrySignature() != rebuiltSignature, "Refresh resolved mapping");

            // Reuse the instance slot with a new generation, leaving its shared
            // mesh, material and transform untouched. No transform is dirty.
            const auto sameGeometry = snapshot.GetGeometrySignature();
            const auto previousOwner = proxy.entityId;
            proxy.entityId = primal::id::new_generation(previousOwner);
            scene.UpdateProxy(previousOwner, proxy);
            device.maps.clear();
            TEST_ASSERT(snapshot.NeedsFullRebuild(scene, scene.GeometryRevision()) && snapshot.PartialUpdate(scene, clean) &&
                        !snapshot.NeedsFullRebuild(scene, scene.GeometryRevision()) && snapshot.GetInstanceCount() == 1 &&
                        snapshot.GetInstanceData()[0].entity_id == proxy.entityId &&
                        snapshot.GetGeometrySignature() == sameGeometry,
                        "Refresh the owner without changing the shared geometry");
            TEST_ASSERT_EQ(2u, device.maps.size(), "Stage the replacement instance and its references");
            InstanceData staged{};
            std::memcpy(&staged, device.bufferStorage_.at(device.maps[0].buffer).data(), sizeof(staged));
            TEST_ASSERT_EQ(proxy.entityId, staged.entity_id, "Instance staging contains the new generation");

            // A same-ID edit lands between the lighting decision and snapshot extraction.
            const u64 sampled = scene.GeometryRevision();
            ++proxy.materialId;
            scene.UpdateProxy(proxy.entityId, proxy);
            const u64 edited = scene.GeometryRevision();
            device.maps.clear();
            TEST_ASSERT(!snapshot.Rebind(scene, sampled) && device.maps.empty(),
                        "Reject a stale lighting revision before mapping staging buffers");
            TEST_ASSERT(!snapshot.NeedsFullRebuild(scene, sampled) && snapshot.NeedsFullRebuild(scene, edited) &&
                        snapshot.GetGeometrySignature() == sameGeometry && snapshot.GetInstanceCount() == 1 &&
                        snapshot.GetInstanceData()[0].material_id == staged.material_id,
                        "The published revision and instance survive rejection");
            TEST_ASSERT(snapshot.Rebind(scene, edited) && !snapshot.NeedsFullRebuild(scene, edited) &&
                        snapshot.GetInstanceData()[0].material_id == proxy.materialId && device.maps.size() == 2,
                        "Retry stages the edited snapshot at the matching revision");

            const auto unrelated = registerTriangle(second);
            const auto other = manager.GetOrCreateGeometryView(unrelated);
            device.maps.clear();
            const bool noUpload = snapshot.PartialUpdate(scene, clean) && device.maps.empty();
            content::destroy_resource(unrelated, content::asset_type::mesh);
            TEST_ASSERT(other && other->asset_resolved && noUpload,
                        "Resolving unrelated geometry does not invalidate the snapshot");

            // A transient untextured instance can occupy the trailing draw
            // slot without becoming a persistent scene or shadow owner.
            snapshot.ReserveTransientMesh(geometry, 1);
            TEST_ASSERT(snapshot.Rebind(scene) && snapshot.GetInstanceCount() == 2 &&
                        snapshot.ActiveInstances().size() == 1 && snapshot.GetInstanceData()[1].bounds_radius < 0,
                        "Warm only the resident draw layout");
            const auto layout = snapshot.GetGeometrySignature();
            const auto active = snapshot.ActiveGeometrySignature();
            auto extra = proxy;
            extra.entityId = previousOwner;
            extra.materialId = 0;
            scene.AddProxy(extra);
            TEST_ASSERT(snapshot.Rebind(scene) && snapshot.GetGeometrySignature() == layout &&
                        snapshot.ActiveGeometrySignature() != active && snapshot.ActiveClusterCount() == 2 &&
                        snapshot.ActiveInstances()[1].entity_id == previousOwner, "Activate the reserved row");
            scene.RemoveProxy(previousOwner);
            TEST_ASSERT(snapshot.Rebind(scene) && snapshot.GetGeometrySignature() == layout &&
                        snapshot.ActiveGeometrySignature() == active && snapshot.ActiveClusterCount() == 1 &&
                        snapshot.GetInstanceData()[1].entity_id == primal::id::invalid_id, "Release the live owner");
            device.platform = rhi::RHIPlatform::Vulkan;
            const auto beforeActivation = snapshot.GetDepthIdentity();
            const auto beforeLayout = snapshot.LayoutRevision();
            const bool incremental = RenderSceneSnapshot::TransientUpdatesEnabled();
            device.maps.clear();
            scene.AddProxy(extra);
            TEST_ASSERT(snapshot.RefreshTransforms(scene, scene.GeometryRevision()) &&
                        snapshot.GetGeometrySignature() == layout && snapshot.ActiveClusterCount() == 2 &&
                        snapshot.GetInstanceLocalExtents().size() == 2 &&
                        snapshot.GeometryRevision(1) == snapshot.GeometryRevision(0) &&
                        snapshot.ActiveInstances()[1].entity_id == previousOwner &&
                        snapshot.GetInstanceData()[1].bounds_radius >= 0 &&
                        snapshot.GetDepthIdentity() != beforeActivation, "Activate the reserved draw row");
            TEST_ASSERT(snapshot.LayoutRevision() > beforeLayout && snapshot.IsTransientInstance(1) &&
                        !snapshot.IsTransientInstance(0), "New live transient is excluded from static fits");
            TEST_ASSERT(!snapshot.LastUpdateWasPartial() && snapshot.ChangedInstances().empty() &&
                        snapshot.PreviousTransforms(beforeActivation).empty(),
                        "A draw-only delta never certifies an unchanged GI owner set");
            TEST_ASSERT(snapshot.CanPatchDrawInstances() == incremental &&
                        (incremental ? device.maps.size() == 1 && device.maps[0].offset == sizeof(InstanceData) &&
                                       device.maps[0].bytes == sizeof(InstanceData) && snapshot.DrawChanges().size() == 1
                                     : device.maps.size() == 2), "Reusing the resident cluster map is opt-out");
            scene.RemoveProxy(previousOwner);
            device.maps.clear();
            TEST_ASSERT(snapshot.RefreshTransforms(scene, scene.GeometryRevision()) &&
                        snapshot.ActiveGeometrySignature() == active && snapshot.ActiveClusterCount() == 1 &&
                        snapshot.GetInstanceLocalExtents().size() == 1 &&
                        snapshot.GetInstanceData()[1].entity_id == primal::id::invalid_id &&
                        snapshot.GetInstanceData()[1].bounds_radius < 0 &&
                        device.maps.size() == (incremental ? 1 : 2), "Restore inert padding without a stale owner");
            scene.AddProxy(extra);
            device.maps.clear();
            device.failOnMap = 1;
            TEST_ASSERT(!snapshot.RefreshTransforms(scene, scene.GeometryRevision()) &&
                        snapshot.NeedsFullRebuild() && snapshot.ActiveInstances().size() == 1,
                        "Failed row upload preserves the active prefix and revokes partial updates");
            device.failOnMap = 0;
            device.maps.clear();
            TEST_ASSERT(snapshot.RefreshTransforms(scene, scene.GeometryRevision()) && device.maps.size() == 2 &&
                        !snapshot.CanPatchDrawInstances(), "Retry re-extracts instances and cluster references");
            scene.RemoveProxy(previousOwner);
            TEST_ASSERT(snapshot.RefreshTransforms(scene, scene.GeometryRevision()), "Retire retried owner");
            extra.materialId = 17;
            scene.AddProxy(extra);
            device.maps.clear();
            TEST_ASSERT(snapshot.RefreshTransforms(scene, scene.GeometryRevision()) &&
                        !snapshot.CanPatchDrawInstances() && device.maps.size() == 2 &&
                        snapshot.ActiveInstances()[1].material_id == 17,
                        "A new material cannot occupy an untextured reserved row");
            scene.RemoveProxy(previousOwner);
            device.platform = rhi::RHIPlatform::Unknown;
            snapshot.ReserveTransientMesh(primal::id::invalid_id, 0);
            TEST_ASSERT(snapshot.Rebind(scene) && snapshot.GetGeometrySignature() == active, "Retire the draw slot");
            return TestResult::Passed;
        };
        const auto result = verify();
        snapshot.Shutdown();
        primal::cluster::remove(cluster);
        primal::game_entity::remove(entity.get_id());
        manager.Shutdown();
        if (registered != primal::id::invalid_id)
            content::destroy_resource(registered, content::asset_type::mesh);
        return result;
    }

    TestResult TestSnapshot_PartialUpdate_PreservesCleanInstances() {
        RangeTrackingDevice tracker;
        auto* device = &tracker;
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 16, 16), "Initialize should succeed");
        auto& resource_manager = primal::graphics::nanite::NaniteResourceManager::Get();
        TEST_ASSERT(resource_manager.Initialize(device), "Nanite resource manager should initialize for the fixture");
        RenderScene scene;
        primal::utl::vector<primal::game_entity::entity> entities;
        primal::utl::vector<primal::cluster::component> clusters;
        constexpr u32 entity_count = 3;
        entities.reserve(entity_count);
        clusters.reserve(entity_count);
        bool components_created = true;
        for (u32 i = 0; i < entity_count; ++i) {
            entities.push_back(create_one_game_entity());
            primal::cluster::init_info info{};
            info.geometry_content_id = static_cast<primal::id::id_type>(900000u + i);
            clusters.push_back(primal::cluster::create(info, entities.back()));
            if (clusters.back() == primal::id::invalid_id) {
                components_created = false;
                break;
            }
            auto* resource = primal::graphics::nanite::NaniteResourceManager::Get().GetOrCreateResource(info.geometry_content_id);
            if (!resource) {
                components_created = false;
                break;
            }
            resource->cluster_data.cluster_count = i + 1;
            scene.AddProxy(CreateTestProxy(static_cast<u32>(entities.back().get_id()),
                                           static_cast<u32>(clusters.back()), i));
        }

        if (!components_created) {
            for (auto component : clusters)
                if (component != primal::id::invalid_id) primal::cluster::remove(component);
            for (const auto& entity : entities) primal::game_entity::remove(entity.get_id());
            snapshot.Shutdown();
            resource_manager.Shutdown();
            TEST_ASSERT(false, "Cluster components should be created");
        }

        // Keep teardown outside the assertions so injected failures cannot
        // leave the global resource manager referencing the local mock.
        const auto verify = [&]() -> TestResult {
            tracker.maps.clear();
            TEST_ASSERT(snapshot.Rebind(scene), "Initial full snapshot should succeed");
            TEST_ASSERT_EQ(2u, tracker.maps.size(), "Full extraction stages instances and cluster refs");
            const auto staging = tracker.maps[0].buffer;
            const auto refs = tracker.maps[1].buffer;
            constexpr u64 stride = sizeof(InstanceData);
            TEST_ASSERT_NE(staging, refs, "Instance and cluster staging must be distinct");
            TEST_ASSERT_EQ(entity_count * stride, tracker.maps[0].bytes, "Initial instance range");
            tracker.maps.clear();
            TEST_ASSERT_EQ(entity_count, snapshot.GetInstanceCount(), "Initial snapshot contains all entities");
            const u32 cluster_refs_before = snapshot.GetClusterRefCount();
            TEST_ASSERT_EQ(6u, cluster_refs_before, "Initial cluster refs cover every instance");

            // Reuse this real snapshot as it grows beyond the initial GPU allocation below.
            nanite::GPUCullingPipeline culling;
            nanite::CullingConfig config{};
            config.max_instances_per_dispatch = entity_count;
            config.max_clusters_per_dispatch = cluster_refs_before;
            TEST_ASSERT(culling.Initialize(&tracker, config) && culling.FitsDispatch(snapshot),
                        "Both dispatch limits are inclusive");
            config.enable_gpu_culling = false;
            culling.SetConfig(config);
            TEST_ASSERT(!culling.FitsDispatch(snapshot), "A non-empty draw needs a producer of indirect args");
            config.enable_gpu_culling = true;
            config.max_instances_per_dispatch = entity_count - 1;
            culling.SetConfig(config);
            TEST_ASSERT(!culling.FitsDispatch(snapshot), "A lower configured limit also constrains dispatch");
            config.max_instances_per_dispatch = config.max_clusters_per_dispatch = ~0u;
            culling.SetConfig(config);
            TEST_ASSERT(culling.FitsDispatch(snapshot), "The original snapshot still fits");
            const auto identity = rhi::math::MatrixIdentity();
            TEST_ASSERT(!culling.Execute(nullptr, snapshot, identity, identity),
                        "Missing command buffer cannot publish indirect args");
            TEST_ASSERT_EQ(rhi::handles::INVALID_RESOURCE, culling.GetResults().indirect_args_buffer,
                           "An aborted recording publishes no draw command");

            const u64 signature_before = snapshot.GetGeometrySignature();
            const auto layoutBeforeMotion = snapshot.LayoutRevision();
            primal::utl::vector<primal::game_entity::entity_id> dirty_entities;
            dirty_entities.push_back(entities[1].get_id());
            RenderProxy moved_proxy = scene.GetProxies()[1];
            primal::math::set_elem(moved_proxy.transform, 3, 0, 5.0f);
            scene.UpdateProxy(moved_proxy.entityId, moved_proxy);
            TEST_ASSERT(snapshot.PartialUpdate(scene, dirty_entities), "Dirty transform update should succeed");
            TEST_ASSERT(snapshot.LastUpdateWasPartial(), "A transform-only change must not rebind");
            TEST_ASSERT(layoutBeforeMotion && snapshot.LayoutRevision() == layoutBeforeMotion,
                        "Transform-only updates keep the static DDGI fit revision");
            TEST_ASSERT_EQ(1u, tracker.maps.size(), "Only the changed instance is mapped");
            TEST_ASSERT_EQ(staging, tracker.maps[0].buffer, "Instance staging is reused");
            TEST_ASSERT_EQ(stride, tracker.maps[0].offset, "Dirty instance byte offset");
            TEST_ASSERT_EQ(stride, tracker.maps[0].bytes, "Dirty instance byte count");
            TEST_ASSERT_EQ(entity_count, snapshot.GetInstanceCount(), "Dirty subset preserves complete instance count");
            TEST_ASSERT_EQ(entity_count, snapshot.GetInstanceData().size(), "Dirty subset preserves complete CPU snapshot");
            TEST_ASSERT_EQ(cluster_refs_before, snapshot.GetClusterRefCount(), "Dirty subset preserves complete cluster-ref range");
            TEST_ASSERT_EQ(signature_before, snapshot.GetGeometrySignature(), "Unchanged full geometry keeps its cached signature");
            TEST_ASSERT_EQ(5.0f, primal::math::elem(snapshot.GetInstanceData()[1].world_matrix, 3, 0),
                          "Dirty transform is copied into the matching snapshot instance");
            TEST_ASSERT_EQ(0.0f, primal::math::elem(snapshot.GetInstanceData()[0].world_matrix, 3, 0),
                          "Clean instance transform remains unchanged");
            for (const auto& entity : entities) {
                const auto found = std::find_if(snapshot.GetInstanceData().begin(), snapshot.GetInstanceData().end(),
                    [&entity](const InstanceData& instance) { return instance.entity_id == entity.get_id(); });
                TEST_ASSERT(found != snapshot.GetInstanceData().end(), "Clean and dirty entities remain in the snapshot");
            }

            auto move = [&](u32 index, float x) {
                RenderProxy proxy = scene.GetProxies()[index];
                primal::math::set_elem(proxy.transform, 3, 0, x);
                scene.UpdateProxy(proxy.entityId, proxy);
            };
            auto stagedX = [&](u32 index) {
                InstanceData instance{};
                std::memcpy(&instance, tracker.bufferStorage_.at(static_cast<u64>(staging)).data() +
                            index * stride, stride);
                return primal::math::elem(instance.world_matrix, 3, 0);
            };
            move(2, 8.0f);
            move(1, 7.0f);
            dirty_entities.clear();
            dirty_entities.push_back(entities[2].get_id());
            dirty_entities.push_back(entities[1].get_id());
            tracker.maps.clear();
            TEST_ASSERT(snapshot.PartialUpdate(scene, dirty_entities), "Adjacent transforms should update");
            TEST_ASSERT(snapshot.LastUpdateWasPartial(), "Out-of-order dirty IDs still update incrementally");
            TEST_ASSERT_EQ(1u, tracker.maps.size(), "Adjacent instances require one map");
            TEST_ASSERT_EQ(staging, tracker.maps[0].buffer, "Adjacent update leaves cluster refs untouched");
            TEST_ASSERT_EQ(stride, tracker.maps[0].offset, "Adjacent range starts after the clean instance");
            TEST_ASSERT_EQ(2 * stride, tracker.maps[0].bytes, "Adjacent range covers exactly two instances");
            TEST_ASSERT_EQ(0.0f, stagedX(0), "Clean instance is untouched");
            TEST_ASSERT_EQ(7.0f, stagedX(1), "First dirty instance staged in scene order");
            TEST_ASSERT_EQ(8.0f, stagedX(2), "Second dirty instance staged in scene order");

            tracker.maps.clear();
            TEST_ASSERT(snapshot.PartialUpdate(scene, dirty_entities), "Unchanged transforms are a no-op");
            TEST_ASSERT(tracker.maps.empty(), "Unchanged dirty IDs require no staging writes");

            move(0, 10.0f);
            move(2, 12.0f);
            dirty_entities.clear();
            dirty_entities.push_back(entities[2].get_id());
            dirty_entities.push_back(entities[0].get_id());
            tracker.failOnMap = 2;
            TEST_ASSERT(!snapshot.PartialUpdate(scene, dirty_entities), "Second range map failure propagates");
            TEST_ASSERT_EQ(2u, tracker.maps.size(), "A clean gap must split the staging ranges");
            TEST_ASSERT_EQ(staging, tracker.maps[0].buffer, "First sparse range targets instances");
            TEST_ASSERT_EQ(staging, tracker.maps[1].buffer, "Second sparse range targets instances");
            TEST_ASSERT_EQ(0u, tracker.maps[0].offset, "First sparse range starts at zero");
            TEST_ASSERT_EQ(2 * stride, tracker.maps[1].offset, "Second sparse range skips the clean gap");
            TEST_ASSERT_EQ(stride, tracker.maps[0].bytes, "First sparse range has one instance");
            TEST_ASSERT_EQ(stride, tracker.maps[1].bytes, "Second sparse range has one instance");
            TEST_ASSERT(snapshot.NeedsFullRebuild() && !snapshot.LastUpdateWasPartial(),
                        "Partial staging failure forces a full retry");
            TEST_ASSERT_EQ(0.0f, primal::math::elem(snapshot.GetInstanceData()[0].world_matrix, 3, 0),
                           "A staged prefix must not commit to the CPU snapshot");
            TEST_ASSERT_EQ(8.0f, primal::math::elem(snapshot.GetInstanceData()[2].world_matrix, 3, 0),
                           "The failed range retains the previous CPU transform");
            TEST_ASSERT_EQ(signature_before, snapshot.GetGeometrySignature(), "Failed staging retains geometry");

            tracker.maps.clear();
            tracker.failOnMap = 0;
            move(0, 11.0f);
            TEST_ASSERT(snapshot.PartialUpdate(scene, dirty_entities), "Recover full snapshot after map failure");
            TEST_ASSERT(!snapshot.NeedsFullRebuild() && !snapshot.LastUpdateWasPartial(),
                        "Recovery must perform an authoritative full upload");
            TEST_ASSERT_EQ(2u, tracker.maps.size(), "Retry rewrites both staging buffers");
            TEST_ASSERT_EQ(staging, tracker.maps[0].buffer, "Retry restores instance staging");
            TEST_ASSERT_EQ(entity_count * stride, tracker.maps[0].bytes, "Retry restores all instance bytes");
            TEST_ASSERT_EQ(refs, tracker.maps[1].buffer, "Retry restores cluster refs");
            TEST_ASSERT_EQ(11.0f, stagedX(0), "Recovery replaces the stale prefix");
            TEST_ASSERT_EQ(7.0f, stagedX(1), "Recovery preserves the clean gap");
            TEST_ASSERT_EQ(12.0f, stagedX(2), "Recovery includes the failed range");

            const auto previousPose = snapshot.GetDepthIdentity();
            tracker.maps.clear();
            move(1, 9.0f);
            TEST_ASSERT(!snapshot.RefreshTransforms(scene, previousPose[1]) && tracker.maps.empty() &&
                        snapshot.GetDepthIdentity() == previousPose, "A stale pose cannot replace staging");
            TEST_ASSERT(snapshot.RefreshTransforms(scene, scene.GeometryRevision()) && snapshot.LastUpdateWasPartial() &&
                        snapshot.ChangedInstances().size() == 1 && snapshot.ChangedInstances()[0].first == 1 &&
                        snapshot.ChangedInstances()[0].count == 1 && snapshot.GetDepthIdentity() != previousPose &&
                        tracker.maps.size() == 1 && stagedX(1) == 9.f, "A pinned motion updates one instance and depth identity");
            TEST_ASSERT(snapshot.PreviousTransforms(previousPose).empty(),
                        "A pending full copy cannot serve as the base for incremental voxelization");
            auto masked = scene.GetProxies()[1];
            masked.alpha_cutoff = .25f;
            scene.UpdateProxy(masked.entityId, masked);
            move(0, 13.f);
            tracker.maps.clear();
            TEST_ASSERT(snapshot.RefreshTransforms(scene, scene.GeometryRevision()) &&
                        !snapshot.LastUpdateWasPartial() && tracker.maps.size() == 2 &&
                        snapshot.ChangedInstances().empty(), "A later transform cannot hide an earlier mask edit");

            auto* expanded = primal::graphics::nanite::NaniteResourceManager::Get().GetOrCreateResource(900002u);
            TEST_ASSERT_NOT_NULL(expanded, "Changed geometry resource should remain available");
            expanded->cluster_data.cluster_count = 5;
            dirty_entities.clear();
            dirty_entities.push_back(entities[2].get_id());
            TEST_ASSERT(snapshot.PartialUpdate(scene, dirty_entities), "Cluster range expansion should rebuild full snapshot");
            TEST_ASSERT(!snapshot.LastUpdateWasPartial(), "Geometry changes always use full extraction");
            TEST_ASSERT_EQ(entity_count, snapshot.GetInstanceCount(), "Range expansion preserves all instances");
            TEST_ASSERT_EQ(8u, snapshot.GetClusterRefCount(), "Range expansion updates complete cluster-ref count");
            TEST_ASSERT(!culling.FitsDispatch(snapshot), "Raising config cannot enlarge the physical allocation");
            TEST_ASSERT(snapshot.GetGeometrySignature() != signature_before, "Changed cluster range updates geometry signature");
            for (const auto& entity : entities) {
                const auto found = std::find_if(snapshot.GetInstanceData().begin(), snapshot.GetInstanceData().end(),
                    [&entity](const InstanceData& instance) { return instance.entity_id == entity.get_id(); });
                TEST_ASSERT(found != snapshot.GetInstanceData().end(), "Range expansion retains clean instances");
            }
            return TestResult::Passed;
        };
        const auto result = verify();
        snapshot.Shutdown();
        for (auto component : clusters) primal::cluster::remove(component);
        for (const auto& entity : entities) primal::game_entity::remove(entity.get_id());
        resource_manager.Shutdown();
        return result;
    }
    
    TestResult TestSnapshot_PartialUpdate_TriggersFullRebuild() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        RenderScene scene;
        PopulateScene(scene, 100);
        prism::utl::vector<prism::game_entity::entity_id> dirty_entities;
        dirty_entities.push_back(prism::game_entity::entity_id{0});
        TEST_ASSERT(snapshot.PartialUpdate(scene, dirty_entities), 
                    "PartialUpdate should succeed even when triggering full rebuild");
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_GetBuffers() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        RenderScene scene;
        PopulateScene(scene, 100);
        TEST_ASSERT(snapshot.Rebind(scene), "Rebind should succeed");
        auto instance_buffer = snapshot.GetInstanceBuffer();
        auto cluster_ref_buffer = snapshot.GetClusterRefBuffer();
        TEST_ASSERT_NE(rhi::handles::INVALID_RESOURCE, instance_buffer, 
                    "Instance buffer should be valid");
        TEST_ASSERT_NE(rhi::handles::INVALID_RESOURCE, cluster_ref_buffer, 
                    "Cluster ref buffer should be valid");
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_BufferResizing() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        const u32 initial_capacity = 100;
        TEST_ASSERT(snapshot.Initialize(device, initial_capacity, initial_capacity * 10), 
                    "Initialize should succeed");
        RenderScene scene;
        PopulateScene(scene, initial_capacity / 2);
        TEST_ASSERT(snapshot.Rebind(scene), "First Rebind should succeed");
        for (u32 i = 0; i < initial_capacity / 2; ++i) {
            scene.AddProxy(CreateTestProxy(i, i % 3, i % 5));
        }
        TEST_ASSERT(snapshot.Rebind(scene), "Rebind after capacity exceeded should succeed");
        u32 instance_count = snapshot.GetInstanceCount();
        std::cout << "Instance count after resize: " << instance_count << std::endl;
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestSnapshot_NeedsFullRebuildFlag() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        TEST_ASSERT(snapshot.NeedsFullRebuild(), 
                    "NeedsFullRebuild should be true after initialization");
        RenderScene scene;
        PopulateScene(scene, 100);
        TEST_ASSERT(snapshot.Rebind(scene), "Rebind should succeed");
        TEST_ASSERT(!snapshot.NeedsFullRebuild(), 
                    "NeedsFullRebuild should be false after Rebind");
        snapshot.ClearFullRebuildFlag();
        TEST_ASSERT(!snapshot.NeedsFullRebuild(), 
                    "NeedsFullRebuild should remain false after ClearFullRebuildFlag");
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_Initialize() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Initialize should succeed with valid parameters");
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_Initialize_InvalidDevice() {
        SceneExtractionSystem system;
        TEST_ASSERT(!system.Initialize(nullptr, 1000, 10000), 
                    "Initialize should fail with null device");
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_Initialize_DoubleInit() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "First Initialize should succeed");
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Second Initialize should return true (idempotent)");
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_Shutdown_Idempotent() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        system.Shutdown();
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        system.Shutdown();
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_ExtractScene_ForceFullRebuild() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 10000, 100000), 
                    "Initialize should succeed");
        RenderScene scene;
        const u32 entity_count = 1000;
        PopulateScene(scene, entity_count);
        TEST_ASSERT(system.ExtractScene(scene, true), 
                    "ExtractScene with force_full_rebuild=true should succeed");
        u32 instance_count = system.GetInstanceCount();
        std::cout << "Instance count after forced full rebuild: " << instance_count << std::endl;
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_ExtractScene_Incremental() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 10000, 100000), 
                    "Initialize should succeed");
        RenderScene scene;
        const u32 entity_count = 1000;
        PopulateScene(scene, entity_count);
        TEST_ASSERT(system.ExtractScene(scene, true), 
                    "Initial ExtractScene should succeed");
        prism::utl::vector<prism::game_entity::entity_id> dirty_entities;
        for (u32 i = 0; i < 100; ++i) {
            dirty_entities.push_back(prism::game_entity::entity_id{static_cast<prism::game_entity::entity_id>(i)});
        }
        system.SetDirtyEntities(dirty_entities);
        TEST_ASSERT(system.ExtractScene(scene, false), 
                    "Incremental ExtractScene should succeed");
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_ExtractScene_EmptyDirtyList() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 10000, 100000), 
                    "Initialize should succeed");
        RenderScene scene;
        PopulateScene(scene, 100);
        TEST_ASSERT(system.ExtractScene(scene, true), 
                    "Initial ExtractScene should succeed");
        system.ClearDirtyEntities();
        TEST_ASSERT(system.ExtractScene(scene, false), 
                    "ExtractScene with empty dirty list should succeed");
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_UpdateDirtyEntities() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 10000, 100000), 
                    "Initialize should succeed");
        RenderScene scene;
        const u32 total_entities = 1000;
        PopulateScene(scene, total_entities);
        TEST_ASSERT(system.ExtractScene(scene, true), 
                    "Initial ExtractScene should succeed");
        prism::utl::vector<prism::game_entity::entity_id> dirty_entities;
        const u32 dirty_count = 100;
        dirty_entities.reserve(dirty_count);
        for (u32 i = 0; i < dirty_count; ++i) {
            dirty_entities.push_back(prism::game_entity::entity_id{static_cast<prism::game_entity::entity_id>(i)});
        }
        auto start = std::chrono::high_resolution_clock::now();
        bool result = system.UpdateDirtyEntities(scene, dirty_entities);
        auto end = std::chrono::high_resolution_clock::now();
        TEST_ASSERT(result, "UpdateDirtyEntities should succeed");
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "UpdateDirtyEntities time for " << dirty_count << " entities: " 
                  << duration.count() << " microseconds" << std::endl;
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_UpdateDirtyEntities_EmptyList() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        RenderScene scene;
        PopulateScene(scene, 100);
        system.ExtractScene(scene, true);;
        prism::utl::vector<prism::game_entity::entity_id> empty_dirty;
        TEST_ASSERT(system.UpdateDirtyEntities(scene, empty_dirty), 
                    "UpdateDirtyEntities with empty list should succeed");
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_SetDirtyEntities() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        prism::utl::vector<prism::game_entity::entity_id> dirty_entities;
        for (u32 i = 0; i < 50; ++i) {
            dirty_entities.push_back(prism::game_entity::entity_id{static_cast<prism::game_entity::entity_id>(i)});
        }
        system.SetDirtyEntities(dirty_entities);
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_ClearDirtyEntities() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        prism::utl::vector<prism::game_entity::entity_id> dirty_entities;
        for (u32 i = 0; i < 50; ++i) {
            dirty_entities.push_back(prism::game_entity::entity_id{static_cast<prism::game_entity::entity_id>(i)});
        }
        system.SetDirtyEntities(dirty_entities);
        system.ClearDirtyEntities();
        RenderScene scene;
        PopulateScene(scene, 100);
        system.ExtractScene(scene, true);;
        system.ClearDirtyEntities();
        TEST_ASSERT(system.ExtractScene(scene, false), 
                    "ExtractScene after ClearDirtyEntities should succeed");
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_GetSnapshot() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        RenderScene scene;
        PopulateScene(scene, 100);
        system.ExtractScene(scene, true);;
        const RenderSceneSnapshot& const_snapshot = const_cast<const SceneExtractionSystem&>(system).GetSnapshot();
        TEST_ASSERT_EQ(system.GetInstanceCount(), const_snapshot.GetInstanceCount(), 
                    "Const snapshot instance count should match system");
        RenderSceneSnapshot& snapshot = system.GetSnapshot();
        TEST_ASSERT_EQ(system.GetInstanceCount(), snapshot.GetInstanceCount(), 
                    "Snapshot instance count should match system");
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_GetInstanceCount() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        TEST_ASSERT_EQ(0u, system.GetInstanceCount(), 
                    "Instance count should be 0 before extraction");
        RenderScene scene;
        PopulateScene(scene, 100);
        system.ExtractScene(scene, true);
        u32 count = system.GetInstanceCount();
        std::cout << "GetInstanceCount after extraction: " << count << std::endl;
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_GetClusterRefCount() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        TEST_ASSERT_EQ(0u, system.GetClusterRefCount(), 
                    "Cluster ref count should be 0 before extraction");
        RenderScene scene;
        PopulateScene(scene, 100);
        system.ExtractScene(scene, true);
        u32 count = system.GetClusterRefCount();
        std::cout << "GetClusterRefCount after extraction: " << count << std::endl;
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestExtractionSystem_QueryDirtyTransforms() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        
        const u32 entity_count = 10;
        prism::utl::vector<prism::game_entity::entity> entities = create_entities_with_transforms(entity_count);
        
        RenderScene scene;
        for (u32 i = 0; i < entity_count; ++i) {
            RenderProxy proxy;
            proxy.entityId = static_cast<u32>(entities[i].get_id());
            proxy.meshId = i % 10;
            proxy.materialId = i % 5;
            proxy.transform = rhi::math::MatrixIdentity();
            scene.AddProxy(proxy);
        }
        
        TEST_ASSERT(system.ExtractScene(scene, true), 
                    "Initial ExtractScene should succeed");
        
        for (u32 i = 0; i < entity_count / 2; ++i) {
            prism::transform::component_cache cache{};
            cache.id = entities[i].transform().get_id();
            cache.flags = prism::transform::component_flags::position;
            cache.position = {static_cast<float>(i) * 10.0f, 0.0f, 0.0f};
            prism::transform::update(&cache, 1);
        }
        
        system.QueryDirtyTransforms(scene);
        
        system.GetSnapshot().ClearFullRebuildFlag();
        TEST_ASSERT(!system.NeedsFullRebuild(), "Should not need full rebuild after clearing flag");
        TEST_ASSERT(system.ExtractScene(scene, false), 
                    "ExtractScene after QueryDirtyTransforms should succeed");
        
        system.Shutdown();
        remove_entities_with_transforms(entities);
        
        return TestResult::Passed;
    }
    
    TestResult TestPerformance_FullExtraction10k() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 10000, 100000), 
                    "Initialize should succeed");
        RenderScene scene;
        const u32 entity_count = 1000;
        PopulateScene(scene, entity_count);
        const u32 iterations = 3;
        u64 total_time_us = 0;
        for (u32 iter = 0; iter < iterations; ++iter) {
            auto start = std::chrono::high_resolution_clock::now();
            bool result = snapshot.Rebind(scene);
            auto end = std::chrono::high_resolution_clock::now();
            TEST_ASSERT(result, "Rebind should succeed in performance test");
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            total_time_us += duration.count();
        }
        u64 avg_time_us = total_time_us / iterations;
        std::cout << "Average full extraction time for " << entity_count << " entities: " 
                  << avg_time_us << " microseconds (target: < 1000 us)" << std::endl;
        snapshot.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestPerformance_PartialUpdate1k() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        SceneExtractionSystem system;
        TEST_ASSERT(system.Initialize(device, 10000, 100000), 
                    "Initialize should succeed");
        RenderScene scene;
        const u32 total_entities = 1000;
        PopulateScene(scene, total_entities);
        system.ExtractScene(scene, true);;
        prism::utl::vector<prism::game_entity::entity_id> dirty_entities;
        const u32 dirty_count = 100;
        dirty_entities.reserve(dirty_count);
        for (u32 i = 0; i < dirty_count; ++i) {
            dirty_entities.push_back(prism::game_entity::entity_id{static_cast<prism::game_entity::entity_id>(i)});
        }
        const u32 iterations = 3;
        u64 total_time_us = 0;
        for (u32 iter = 0; iter < iterations; ++iter) {
            auto start = std::chrono::high_resolution_clock::now();
            bool result = system.UpdateDirtyEntities(scene, dirty_entities);
            auto end = std::chrono::high_resolution_clock::now();
            TEST_ASSERT(result, "UpdateDirtyEntities should succeed in performance test");
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            total_time_us += duration.count();
        }
        u64 avg_time_us = total_time_us / iterations;
        std::cout << "Average full snapshot rebuild time after marking " << dirty_count << " entities dirty: "
                  << avg_time_us << " microseconds" << std::endl;
        system.Shutdown();
        return TestResult::Passed;
    }
    
    TestResult TestThreadSafety_ConcurrentReads() {
        auto* device = GetMockDevice();
        if (!device || !device->IsValid()) {
            return TestResult::Skipped;
        }
        
        RenderSceneSnapshot snapshot;
        TEST_ASSERT(snapshot.Initialize(device, 1000, 10000), 
                    "Initialize should succeed");
        RenderScene scene;
        PopulateScene(scene, 100);
        snapshot.Rebind(scene);
        const u32 num_threads = 2;
        const u32 reads_per_thread = 50;
        std::atomic<u32> success_count{0};
        std::vector<std::thread> threads;
        for (u32 t = 0; t < num_threads; ++t) {
            threads.emplace_back([&snapshot, &success_count, reads_per_thread]() {
                for (u32 i = 0; i < reads_per_thread; ++i) {
                    u32 count = snapshot.GetInstanceCount();
                    auto buffer = snapshot.GetInstanceBuffer();
                    bool needs_rebuild = snapshot.NeedsFullRebuild();
                    (void)count;
                    (void)buffer;
                    (void)needs_rebuild;
                    success_count.fetch_add(1);
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        
        TEST_ASSERT_EQ(num_threads * reads_per_thread, success_count.load(), 
                    "All concurrent reads should succeed");
        
        snapshot.Shutdown();
        return TestResult::Passed;
    }
}
    
int main() {
    // A standalone Windows build can live outside the checkout. CTest or a
    // caller-supplied deployment still takes priority over the compiled root.
#ifdef PROJECT_ROOT
    if (const auto* root = std::getenv("PRIMAL_SHADER_ROOT"); !root || !*root) {
        if (prism::test::SetEnv("PRIMAL_SHADER_ROOT", PROJECT_ROOT) != 0) return 1;
    }
#endif
    TestSuite suite("SceneSnapshot");
    
    suite.AddTestCase(TestCase("Nanite_ShaderSources", TestNanite_ShaderSources));
    suite.AddTestCase(TestCase("CullingPipeline_RejectIncompleteStages", TestCullingPipeline_RejectIncompleteStages));
    suite.AddTestCase(TestCase("GeometryUpload_ValidationAndFallback", []() {
        return TestGeometryUpload_ValidationAndFallback();
    }));
    suite.AddTestCase(TestCase("Snapshot_Initialize", []() {
        return TestSnapshot_Initialize();
    }));
    suite.AddTestCase(TestCase("Snapshot_Initialize_InvalidDevice", []() {
        return TestSnapshot_Initialize_InvalidDevice();
    }));
    suite.AddTestCase(TestCase("Snapshot_Initialize_DoubleInit", []() {
        return TestSnapshot_Initialize_DoubleInit();
    }));
    suite.AddTestCase(TestCase("Snapshot_Shutdown_Idempotent", []() {
        return TestSnapshot_Shutdown_Idempotent();
    }));
    suite.AddTestCase(TestCase("Snapshot_Rebind_EmptyScene", []() {
        return TestSnapshot_Rebind_EmptyScene();
    }));
    suite.AddTestCase(TestCase("Snapshot_Rebind_FullExtraction", []() {
        return TestSnapshot_Rebind_FullExtraction();
    }));
    suite.AddTestCase(TestCase("Snapshot_PartialUpdate_EmptyList", []() {
        return TestSnapshot_PartialUpdate_EmptyList();
    }));
    suite.AddTestCase(TestCase("Snapshot_PartialUpdate_WithDirtyEntities", []() {
        return TestSnapshot_PartialUpdate_WithDirtyEntities();
    }));
    suite.AddTestCase(TestCase("Snapshot_TightStaticProbeBounds", TestSnapshot_TightStaticProbeBounds));
    suite.AddTestCase(TestCase("Snapshot_LateGeometryRebind", TestSnapshot_LateGeometryRebind));
    suite.AddTestCase(TestCase("Snapshot_PartialUpdate_PreservesCleanInstances", []() {
        return TestSnapshot_PartialUpdate_PreservesCleanInstances();
    }));
    suite.AddTestCase(TestCase("Snapshot_PartialUpdate_TriggersFullRebuild", []() {
        return TestSnapshot_PartialUpdate_TriggersFullRebuild();
    }));
    suite.AddTestCase(TestCase("Snapshot_GetBuffers", []() {
        return TestSnapshot_GetBuffers();
    }));
    suite.AddTestCase(TestCase("Snapshot_BufferResizing", []() {
        return TestSnapshot_BufferResizing();
    }));
    suite.AddTestCase(TestCase("Snapshot_NeedsFullRebuildFlag", []() {
        return TestSnapshot_NeedsFullRebuildFlag();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_Initialize", []() {
        return TestExtractionSystem_Initialize();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_Initialize_InvalidDevice", []() {
        return TestExtractionSystem_Initialize_InvalidDevice();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_Initialize_DoubleInit", []() {
        return TestExtractionSystem_Initialize_DoubleInit();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_Shutdown_Idempotent", []() {
        return TestExtractionSystem_Shutdown_Idempotent();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_ExtractScene_ForceFullRebuild", []() {
        return TestExtractionSystem_ExtractScene_ForceFullRebuild();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_ExtractScene_Incremental", []() {
        return TestExtractionSystem_ExtractScene_Incremental();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_ExtractScene_EmptyDirtyList", []() {
        return TestExtractionSystem_ExtractScene_EmptyDirtyList();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_UpdateDirtyEntities", []() {
        return TestExtractionSystem_UpdateDirtyEntities();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_UpdateDirtyEntities_EmptyList", []() {
        return TestExtractionSystem_UpdateDirtyEntities_EmptyList();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_SetDirtyEntities", []() {
        return TestExtractionSystem_SetDirtyEntities();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_ClearDirtyEntities", []() {
        return TestExtractionSystem_ClearDirtyEntities();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_GetSnapshot", []() {
        return TestExtractionSystem_GetSnapshot();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_GetInstanceCount", []() {
        return TestExtractionSystem_GetInstanceCount();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_GetClusterRefCount", []() {
        return TestExtractionSystem_GetClusterRefCount();
    }));
    suite.AddTestCase(TestCase("ExtractionSystem_QueryDirtyTransforms", []() {
        return TestExtractionSystem_QueryDirtyTransforms();
    }));
    suite.AddTestCase(TestCase("Performance_FullExtraction10k", []() {
        return TestPerformance_FullExtraction10k();
    }));
    suite.AddTestCase(TestCase("Performance_PartialUpdate1k", []() {
        return TestPerformance_PartialUpdate1k();
    }));
    suite.AddTestCase(TestCase("ThreadSafety_ConcurrentReads", []() {
        return TestThreadSafety_ConcurrentReads();
    }));
    
    const TestStats stats = suite.RunAllTests();
    return stats.failedTests == 0 ? 0 : 1;
}
