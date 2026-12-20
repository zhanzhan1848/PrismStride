#pragma once

#include "DawnPlayCloth.h"
#include "DawnDeformedGeometry.h"
#include "DawnPlayRobot.h"
#include "DawnPlayWorld.h"
#include "Engine/Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#include "Engine/Graphics/RHI/Platforms/Dawn/DawnCommandBuffer.h"
#include "Engine/Graphics/RenderScene.h"

namespace primal::tests::dawn_sponza {
using namespace graphics::rhi;

// Per-page state. Static geometry is borrowed from the Sponza renderer and
// both animated meshes and sim particles use its world coordinates (metres).
class DawnPlayScene {
public:
    DawnPlayScene() = default;
    DawnPlayScene(const DawnPlayScene&) = delete;
    DawnPlayScene& operator=(const DawnPlayScene&) = delete;
    ~DawnPlayScene();

    void AddSolid(std::shared_ptr<const graphics::ray_geometry::MeshBLAS> mesh, std::string_view diffusePath) {
        world_.AddMesh(std::move(mesh), diffusePath);
    }
    bool AddCloth(const RHIMeshAsset& asset, ResourceHandle vertices, u32 owner, u32 albedo);
    bool Initialize(DawnDevice& device, u32 width, u32 height, const ResourceHandle (&views)[3]);
    bool AppendGeometry(std::vector<graphics::ray_geometry::InstanceInput>& instances);
    std::span<const DeformedMesh> DynamicMeshes() const { return dynamic_; }
    bool Update(std::vector<graphics::RenderLight>& lights);
    const DawnPlayWorld::State& State() const { return world_.GetState(); }
    void Draw(DawnCommandBuffer& cmd) const;
    void Record(DawnCommandBuffer& cmd, const RenderPassDesc& prepass, u32 frame);
    bool WasReset() const { return reset_; }
    bool SunChanged() const { return sunChanged_; }
    float SunYaw() const { return sunYaw_; }
    float SunElevation() const { return sunElevation_; }
    ResourceHandle LocalDirect() const { return localDirect_; }
    struct Lighting {
        ResourceHandle orm, albedo, sunlight, localBounce;
    };
    ResourceHandle CombineLighting(DawnCommandBuffer& cmd, u32 frame, const Lighting& lighting);
    ResourceHandle Bloom() const { return bloom_; }
    void Present() const;

private:
    using Vertex = DawnPlayRobot::Vertex;
    struct Drape {
        ResourceHandle buffer;
        u32 owner, albedo;
        std::vector<u32> indices;
        DawnPlayCloth simulation;
    };
    void BuildOrbs(std::vector<u32>& indices);
    bool InitBloom();
    bool InitComposite();
    bool ResetScene();
    ShaderHandle Shader(const char* file, ShaderStage stage, const char* entry);
    DawnPlayWorld world_;
    DawnPlayRobot robot_;
    std::vector<Drape> drapes_;
    std::vector<DeformedMesh> dynamic_;
    std::vector<u32> sphereIndices_;
    std::vector<Vertex> sphere_, balls_;
    u32 orbIndices_ = 0, indexCount_ = 0;
    double lastTime_ = 0;
    bool reset_ = false, sunChanged_ = false;
    float sunYaw_ = 0, sunElevation_ = 0;
    ResourceHandle localDirect_ = handles::INVALID_RESOURCE, combined_ = handles::INVALID_RESOURCE;
    DawnDevice* device_ = nullptr;
    u32 width_ = 0, height_ = 0;
    ResourceHandle vertices_ = handles::INVALID_RESOURCE, indices_ = handles::INVALID_RESOURCE;
    ResourceHandle emission_ = handles::INVALID_RESOURCE, horizontal_ = handles::INVALID_RESOURCE, bloom_ = handles::INVALID_RESOURCE;
    SamplerHandle sampler_ = handles::INVALID_SAMPLER;
    DescriptorSetLayoutHandle cameraLayout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT, bloomLayout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    PipelineLayoutHandle drawLayout_ = handles::INVALID_PIPELINE_LAYOUT, blurLayout_ = handles::INVALID_PIPELINE_LAYOUT;
    PipelineHandle draw_ = handles::INVALID_PIPELINE;
    PipelineHandle blur_[2]{handles::INVALID_PIPELINE, handles::INVALID_PIPELINE};
    std::vector<DescriptorSetHandle> cameraSets_, blurSets_;
    DescriptorSetLayoutHandle compositeLayout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    PipelineLayoutHandle compositePipelineLayout_ = handles::INVALID_PIPELINE_LAYOUT;
    PipelineHandle composite_ = handles::INVALID_PIPELINE;
    std::vector<DescriptorSetHandle> compositeSets_;
    std::vector<ShaderHandle> shaders_;
};
} // namespace primal::tests::dawn_sponza
