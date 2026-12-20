#include "DawnPlayScene.h"
#include "Engine/Common/CoreLogStream.h"
#include "Engine/Graphics/RHI/Core/RHIMath.h"
#include <emscripten.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numbers>

namespace primal::tests::dawn_sponza {
using namespace graphics::rhi::handles;

bool DawnPlayScene::AddCloth(const RHIMeshAsset& asset, ResourceHandle vertices, u32 owner, u32 albedo) {
    if (vertices == INVALID_RESOURCE) return false;
    auto& cloth = drapes_.emplace_back(Drape{vertices, owner, albedo, {}, {}});
    if (!cloth.simulation.Initialize(asset)) return false;
    cloth.indices.resize(asset.num_indices);
    for (u32 i = 0; i < asset.num_indices; ++i)
        std::memcpy(&cloth.indices[i], asset.index_buffer.data() + i * asset.index_size, asset.index_size);
    return true;
}

void DawnPlayScene::BuildOrbs(std::vector<u32>& indices) {
    constexpr u32 rows = 12, cols = 24;
    for (u32 row = 0; row <= rows; ++row) {
        const float polar = std::numbers::pi_v<float> * row / rows;
        for (u32 col = 0; col < cols; ++col) {
            const float angle = 2 * std::numbers::pi_v<float> * col / cols;
            Vertex v{};
            v.normal[0] = std::sin(polar) * std::cos(angle);
            v.normal[1] = std::cos(polar);
            v.normal[2] = std::sin(polar) * std::sin(angle);
            sphere_.push_back(v);
        }
    }
    balls_.reserve(sphere_.size() * DawnPlayWorld::kMaxOrbs);
    for (u32 row = 0; row < rows; ++row) for (u32 col = 0; col < cols; ++col) {
        const u32 a = row * cols + col, b = row * cols + (col + 1) % cols;
        sphereIndices_.insert(sphereIndices_.end(), {a, b, a + cols, b, b + cols, a + cols});
    }
    orbIndices_ = u32(sphereIndices_.size());
    for (u32 i = 0; i < DawnPlayWorld::kMaxOrbs; ++i) {
        const u32 base = u32(robot_.Vertices().size() + i * sphere_.size());
        for (auto index : sphereIndices_) indices.push_back(base + index);
    }
}

bool DawnPlayScene::AppendGeometry(std::vector<graphics::ray_geometry::InstanceInput>& instances) {
    if (!device_ || !dynamic_.empty()) return false;
    // The simulation and skinning update these arrays in place. Keep the
    // drapes' original material IDs and append the robot and five orb slots.
    for (const auto& cloth : drapes_)
        dynamic_.push_back({cloth.owner, cloth.indices, std::as_bytes(cloth.simulation.Vertices()),
                            sizeof(DawnPlayCloth::Vertex), cloth.albedo});
    const u32 robotOwner = u32(instances.size() + drapes_.size());
    u64 sum[3]{};
    for (const auto& v : robot_.Vertices())
        for (u32 k = 0; k < 3; ++k) sum[k] += (v.color >> (8 * k)) & 255u;
    u32 albedo = 0;
    for (u32 k = 0; k < 3; ++k) albedo |= u32(sum[k] / robot_.Vertices().size()) << (8 * k);
    dynamic_.push_back({robotOwner, robot_.Indices(), std::as_bytes(std::span(robot_.Vertices())), sizeof(Vertex), albedo});
    for (auto& v : sphere_) for (int k = 0; k < 3; ++k) v.position[k] = v.normal[k] * DawnPlayWorld::kOrbRadius;
    for (u32 i = 0; i < DawnPlayWorld::kMaxOrbs; ++i)
        dynamic_.push_back({robotOwner + 1 + i, sphereIndices_, std::as_bytes(std::span(sphere_)), sizeof(Vertex), 0});

    // Build each topology only once. Even the identical sphere slots need
    // distinct BLAS roots because their world-space positions diverge.
    for (auto& m : dynamic_) {
        RHIMeshAsset asset{};
        asset.num_vertices = u32(m.vertices.size() / m.stride);
        asset.num_indices = u32(m.indices.size());
        asset.index_size = sizeof(u32);
        asset.position_buffer.resize(asset.num_vertices * 12);
        asset.index_buffer.resize(m.indices.size_bytes());
        for (u32 i = 0; i < asset.num_vertices; ++i)
            std::memcpy(asset.position_buffer.data() + i * 12, m.vertices.data() + i * m.stride, 12);
        std::memcpy(asset.index_buffer.data(), m.indices.data(), m.indices.size_bytes());
        auto blas = graphics::ray_geometry::BuildMeshBLAS(asset);
        if (!blas) return false;
        instances.push_back({std::move(blas), graphics::rhi::math::MatrixIdentity(), m.owner});
        if (m.owner > robotOwner) m.vertices = {};
    }
    return true;
}

ShaderHandle DawnPlayScene::Shader(const char* file, ShaderStage stage, const char* entry) {
    std::ifstream input(std::string("EngineTest/shaders/DawnWGSL/") + file);
    const std::string code{std::istreambuf_iterator<char>(input), {}};
    if (code.empty()) return INVALID_SHADER;
    auto shader = device_->CreateShader(code.data(), code.size(), stage, entry);
    if (shader != INVALID_SHADER) shaders_.push_back(shader);
    return shader;
}

bool DawnPlayScene::ResetScene() {
    for (auto& cloth : drapes_) cloth.simulation.Stop();
    if (!world_.Start(u32(emscripten_random() * 4294967295.0))) return false;
    for (auto& cloth : drapes_) if (!cloth.simulation.Start()) return false;
    robot_.ResetPose();
    // The same incoming direction as the reference Sponza sun.
    sunYaw_ = std::atan2(.5f, .3f);
    sunElevation_ = std::atan2(.7f, std::hypot(.5f, .3f));
    return true;
}

bool DawnPlayScene::Initialize(DawnDevice& device, u32 width, u32 height, const ResourceHandle (&views)[3]) {
    if (device_ || drapes_.empty() || !robot_.Load() || !ResetScene())
        return false;
    device_ = &device;
    width_ = width;
    height_ = height;
    auto indices = robot_.Indices();
    BuildOrbs(indices);
    BufferDesc bd{};
    bd.memoryUsage = GPUMemoryUsage::Static;
    bd.type = BufferType::Index;
    bd.size = indices.size() * sizeof(u32);
    indices_ = device.CreateBuffer(bd);
    if (indices_ == INVALID_RESOURCE || !device.UpdateBufferData(indices_, indices.data(), bd.size)) return false;
    bd.type = BufferType::Vertex;
    bd.size = (robot_.Vertices().size() + sphere_.size() * DawnPlayWorld::kMaxOrbs) * sizeof(Vertex);
    vertices_ = device.CreateBuffer(bd);
    if (vertices_ == INVALID_RESOURCE) return false;

    DescriptorSetLayoutBinding camera{0, DescriptorType::UniformBuffer, 1, ShaderStage::Vertex, nullptr};
    cameraLayout_ = device.CreateDescriptorSetLayout({1, &camera});
    if (cameraLayout_ == INVALID_DESCRIPTOR_SET_LAYOUT) return false;
    drawLayout_ = device.CreatePipelineLayout({1, &cameraLayout_});
    if (drawLayout_ == INVALID_PIPELINE_LAYOUT) return false;
    for (auto view : views) {
        const auto set = device.CreateDescriptorSet({cameraLayout_});
        if (set == INVALID_DESCRIPTOR_SET) return false;
        cameraSets_.push_back(set);
        DescriptorBufferInfo info{view, 0, 224};
        WriteDescriptorSet write{set, 0, 0, 1, DescriptorType::UniformBuffer, nullptr, &info};
        device.UpdateDescriptorSets(1, &write);
    }
    GraphicsPipelineDesc p{};
    p.vertexShader = Shader("SponzaPlay.wgsl", ShaderStage::Vertex, "play_vs");
    p.pixelShader = Shader("SponzaPlay.wgsl", ShaderStage::Pixel, "play_fs");
    if (p.vertexShader == INVALID_SHADER || p.pixelShader == INVALID_SHADER) return false;
    p.layout = drawLayout_;
    p.topology = PrimitiveTopology::TriangleList;
    p.cullMode = CullMode::None;
    p.renderTargetCount = 4;
    p.renderTargetFormats[0] = p.renderTargetFormats[1] = DataFormat::BGRA8_UNorm;
    p.renderTargetFormats[2] = DataFormat::RGBA8_UNorm;
    p.renderTargetFormats[3] = DataFormat::RGBA16_Float;
    p.depthStencilFormat = DataFormat::D32_Float;
    p.enableDepthTest = p.enableDepthWrite = true;
    p.vertexAttributes.push_back({0, 0, DataFormat::RGB32_Float, 0});
    p.vertexAttributes.push_back({1, 0, DataFormat::RGB32_Float, 12});
    p.vertexAttributes.push_back({2, 0, DataFormat::R32_UInt, 24});
    p.vertexAttributes.push_back({3, 0, DataFormat::R32_UInt, 28});
    p.vertexBindings.push_back({0, sizeof(Vertex), true});
    draw_ = device.CreateGraphicsPipeline(p);
    if (draw_ == INVALID_PIPELINE || !InitBloom() || !InitComposite()) return false;
    PRIMAL_LOG_STREAM(Info, "DawnPlay") << "Sponza Play initialized, cloth meshes=" << drapes_.size()
        << ", robot triangles=" << robot_.Indices().size() / 3;
    return true;
}

bool DawnPlayScene::InitBloom() {
    TextureDesc td{};
    td.type = TextureType::Texture2D;
    td.format = DataFormat::RGBA16_Float;
    td.size = {width_, height_, 1};
    td.usage = TextureUsage::ShaderResource | TextureUsage::RenderTarget;
    emission_ = device_->CreateTexture(td);
    td.usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess;
    bloom_ = device_->CreateTexture(td);
    td.size = {width_ / 2, height_ / 2, 1};
    horizontal_ = device_->CreateTexture(td);
    if (emission_ == INVALID_RESOURCE || bloom_ == INVALID_RESOURCE || horizontal_ == INVALID_RESOURCE) return false;
    SamplerDesc sd{};
    sd.comparisonFunc = ComparisonFunc::Never;
    sd.minFilter = sd.magFilter = FilterMode::Linear;
    sd.addressU = sd.addressV = sd.addressW = TextureAddressMode::Clamp;
    sampler_ = device_->CreateSampler(sd);
    if (sampler_ == INVALID_SAMPLER) return false;
    DescriptorSetLayoutBinding bindings[]{
        {0, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
        {1, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
        {2, DescriptorType::Sampler, 1, ShaderStage::Compute, nullptr},
        {3, DescriptorType::StorageImage, 1, ShaderStage::Compute, nullptr}
    };
    bindings[3].format = td.format;
    bloomLayout_ = device_->CreateDescriptorSetLayout({4, bindings});
    if (bloomLayout_ == INVALID_DESCRIPTOR_SET_LAYOUT) return false;
    blurLayout_ = device_->CreatePipelineLayout({1, &bloomLayout_});
    if (blurLayout_ == INVALID_PIPELINE_LAYOUT) return false;
    for (u32 i = 0; i < 2; ++i) {
        ComputePipelineDesc cp{};
        cp.layout = blurLayout_;
        cp.computeShader = Shader("SponzaPlayBloom.wgsl", ShaderStage::Compute, i ? "vertical" : "horizontal");
        if (cp.computeShader == INVALID_SHADER) return false;
        blur_[i] = device_->CreateComputePipeline(cp);
        if (blur_[i] == INVALID_PIPELINE) return false;
        const auto set = device_->CreateDescriptorSet({bloomLayout_});
        if (set == INVALID_DESCRIPTOR_SET) return false;
        blurSets_.push_back(set);
        DescriptorImageInfo images[]{
            {INVALID_SAMPLER, emission_, ResourceState::ShaderResource},
            {INVALID_SAMPLER, i ? horizontal_ : emission_, ResourceState::ShaderResource},
            {sampler_, INVALID_RESOURCE, ResourceState::ShaderResource},
            {INVALID_SAMPLER, i ? bloom_ : horizontal_, ResourceState::UnorderedAccess}
        };
        WriteDescriptorSet writes[4]{};
        for (u32 j = 0; j < 4; ++j) writes[j] = {set, j, 0, 1, bindings[j].descriptorType, &images[j], nullptr};
        device_->UpdateDescriptorSets(4, writes);
    }
    return true;
}

bool DawnPlayScene::Update(std::vector<graphics::RenderLight>& lights) {
    const double now = emscripten_get_now();
    float input[10]{};
    EM_ASM({ HEAPF32.set(window.primalPlay.takeInput(), $0 >> 2); }, input);
    reset_ = input[9] != 0;
    if (reset_ && !ResetScene()) return false;
    const float dt = !reset_ && lastTime_ ? std::clamp(float((now - lastTime_) * .001), 0.f, .1f) : 1.f / 60;
    lastTime_ = now;
    sunChanged_ = reset_ || input[7] != 0 || input[8] != 0;
    if (!reset_ && sunChanged_) {
        sunYaw_ = std::remainder(sunYaw_ + input[7], 2.f * primal::math::pi);
        sunElevation_ = std::clamp(sunElevation_ + input[8], .05f, primal::math::half_pi - .05f);
    }
    const auto previous = State().orbCount;
    const DawnPlayWorld::Input controls{
        input[0], input[1], input[2], input[3], input[4] != 0, input[5] != 0, input[6] != 0};
    if (!world_.Update(dt, controls)) return false;
    const auto& p = State();
    robot_.Update(dt, p.feet.x, p.feet.y, p.feet.z, p.facing, p.speed, p.grounded, previous != p.orbCount, p.lamp);
    for (auto& cloth : drapes_) {
        if (!cloth.simulation.Update()) return false;
        const auto data = cloth.simulation.Vertices();
        if (!device_->UpdateBufferData(cloth.buffer, data.data(), data.size_bytes())) return false;
    }
    const auto& robot = robot_.Vertices();
    const auto bytes = robot.size() * sizeof(Vertex);
    if (!device_->UpdateBufferData(vertices_, robot.data(), bytes)) return false;

    // Sunlight is handled by the standard DDGI/SPGI path. Trace only the
    // moving emitters here so their direct and bounced light enter Fusion once.
    lights.clear();
    auto emitter = [&](u32 id, primal::math::v3 pos, primal::math::v3 rgb, float lumens, float range, bool lamp) {
        graphics::RenderLight l{};
        l.entityId = id;
        l.type = lamp ? graphics::LightType::Spot : graphics::LightType::Point;
        l.useEntityMeshAsEmitter = !lamp;
        if (lamp) {
            // The recessed emitters illuminate the forward hemisphere. A point
            // source a few cm from the face would light the housing from inside.
            l.direction = {std::sin(p.facing), -.22f, std::cos(p.facing)};
            l.innerCone = .57f;
            l.outerCone = .12f;
        }
        l.position = pos;
        l.color = rgb;
        l.intensity = lumens;
        l.range = range;
        l.photometric = l.castShadow = true;
        l.shadowBias = .002f;
        lights.push_back(l);
    };
    if (p.lamp) {
        const bool high = p.lamp == 2;
        const auto& eyes = robot_.Eyes();
        const auto& chest = robot_.Chest();
        emitter(2001, {eyes[0], eyes[1], eyes[2]}, {.15f, .78f, 1}, high ? 185 : 48, high ? 5 : 2.6f, true);
        emitter(2002, {chest[0], chest[1], chest[2]}, {.09f, .67f, 1}, high ? 310 : 85, high ? 6 : 3, true);
    }
    balls_.clear();
    for (int i = 0; i < DawnPlayWorld::kMaxOrbs; ++i) {
        auto& mesh = dynamic_[drapes_.size() + 1 + i];
        if (i >= p.orbCount) {
            mesh.vertices = {};
            continue;
        }
        const auto& ball = p.orbs[i];
        emitter(mesh.owner, ball.position, ball.color, 620, 1.2f, false);
        const auto channel = [](float c) { return u32(std::clamp(c, 0.f, 1.f) * 255.f + .5f); };
        const auto rgb = channel(ball.color.x) | (channel(ball.color.y) << 8) | (channel(ball.color.z) << 16);
        for (auto v : sphere_) {
            for (int k = 0; k < 3; ++k) v.position[k] = ball.position[k] + v.normal[k] * DawnPlayWorld::kOrbRadius;
            v.color = rgb | 0xff000000u;
            v.emission = rgb | (18u << 24);
            balls_.push_back(v);
        }
        mesh.vertices = std::as_bytes(std::span(balls_).last(sphere_.size()));
        mesh.albedo = rgb & 0xffffffu;
    }
    indexCount_ = u32(robot_.Indices().size()) + p.orbCount * orbIndices_;
    return balls_.empty() || device_->UpdateBufferData(vertices_, balls_.data(), balls_.size() * sizeof(Vertex), bytes);
}

void DawnPlayScene::Draw(DawnCommandBuffer& cmd) const {
    const u64 offset = 0;
    cmd.BindVertexBuffers(0, 1, &vertices_, &offset);
    cmd.BindIndexBuffer(indices_, DataFormat::R32_UInt, 0);
    cmd.DrawIndexed(indexCount_, 0, 0, 1, 0);
}

void DawnPlayScene::Record(DawnCommandBuffer& cmd, const RenderPassDesc& prepass, u32 frame) {
    auto pass = prepass;
    pass.depthAttachment.loadOp = LoadAction::Load;
    for (auto& attachment : pass.colorAttachments) attachment.loadOp = LoadAction::Load;
    auto emission = pass.colorAttachments[0];
    emission.texture = emission_;
    emission.format = DataFormat::RGBA16_Float;
    emission.loadOp = LoadAction::Clear;
    emission.clearValue.color = {0,0,0,0};
    pass.colorAttachments.push_back(emission);
    cmd.BeginRenderPass(pass);
    cmd.BindGraphicsPipeline(draw_);
    cmd.BindDescriptorSets(PipelineBindPoint::Graphics, drawLayout_, 0, 1, &cameraSets_[frame % 3], 0, nullptr);
    Draw(cmd);
    cmd.EndRenderPass();
    for (u32 i = 0; i < 2; ++i) {
        cmd.MemoryBarrier(PipelineStage::AllCommands, PipelineStage::ComputeShader, AccessFlag::MemoryWrite, AccessFlag::ShaderRead);
        cmd.BindComputePipeline(blur_[i]);
        cmd.BindDescriptorSets(PipelineBindPoint::Compute, blurLayout_, 0, 1, &blurSets_[i], 0, nullptr);
        const u32 scale = i ? 1 : 2;
        cmd.Dispatch((width_ / scale + 7) / 8, (height_ / scale + 7) / 8, 1);
    }
}

bool DawnPlayScene::InitComposite() {
    TextureDesc td{};
    td.type = TextureType::Texture2D;
    td.format = DataFormat::RGBA16_Float;
    td.size = {width_, height_, 1};
    td.usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess;
    localDirect_ = device_->CreateTexture(td);
    combined_ = device_->CreateTexture(td);
    if (localDirect_ == INVALID_RESOURCE || combined_ == INVALID_RESOURCE) return false;
    DescriptorSetLayoutBinding bindings[7]{};
    for (u32 i = 0; i < 7; ++i) {
        const auto type = i == 5 ? DescriptorType::Sampler : i == 6 ? DescriptorType::StorageImage : DescriptorType::SampledImage;
        bindings[i] = {i, type, 1, ShaderStage::Compute, nullptr};
    }
    bindings[6].format = DataFormat::RGBA16_Float;
    compositeLayout_ = device_->CreateDescriptorSetLayout({7, bindings});
    if (compositeLayout_ == INVALID_DESCRIPTOR_SET_LAYOUT) return false;
    compositePipelineLayout_ = device_->CreatePipelineLayout({1, &compositeLayout_});
    if (compositePipelineLayout_ == INVALID_PIPELINE_LAYOUT) return false;
    ComputePipelineDesc cp{};
    cp.layout = compositePipelineLayout_;
    cp.computeShader = Shader("SponzaPlayComposite.wgsl", ShaderStage::Compute, "play_composite");
    if (cp.computeShader == INVALID_SHADER) return false;
    composite_ = device_->CreateComputePipeline(cp);
    if (composite_ == INVALID_PIPELINE) return false;
    for (u32 i = 0; i < 3; ++i) {
        auto set = device_->CreateDescriptorSet({compositeLayout_});
        if (set == INVALID_DESCRIPTOR_SET) return false;
        compositeSets_.push_back(set);
    }
    return true;
}

ResourceHandle DawnPlayScene::CombineLighting(DawnCommandBuffer& cmd, u32 frame, const Lighting& l) {
    const auto set = compositeSets_[frame % 3];
    const ResourceHandle textures[]{l.orm, l.albedo, l.sunlight, localDirect_, l.localBounce, INVALID_RESOURCE, combined_};
    DescriptorImageInfo images[7]{};
    WriteDescriptorSet writes[7]{};
    for (u32 i = 0; i < 7; ++i) {
        const auto type = i == 5 ? DescriptorType::Sampler : i == 6 ? DescriptorType::StorageImage : DescriptorType::SampledImage;
        images[i] = {i == 5 ? sampler_ : INVALID_SAMPLER, textures[i],
                     i == 6 ? ResourceState::UnorderedAccess : ResourceState::ShaderResource};
        writes[i] = {set, i, 0, 1, type, &images[i], nullptr};
    }
    device_->UpdateDescriptorSets(7, writes);
    cmd.MemoryBarrier(PipelineStage::AllCommands, PipelineStage::ComputeShader, AccessFlag::MemoryWrite, AccessFlag::ShaderRead);
    cmd.BindComputePipeline(composite_);
    cmd.BindDescriptorSets(PipelineBindPoint::Compute, compositePipelineLayout_, 0, 1, &set, 0, nullptr);
    cmd.Dispatch((width_ + 7) / 8, (height_ + 7) / 8, 1);
    return combined_;
}

void DawnPlayScene::Present() const {
    const auto& p = State();
    EM_ASM({ window.primalPlay.frame($0, $1, $2, $3, $4, $5, $6, !!$7, $8, $9); },
           p.health, p.mana, p.lamp, p.orbCount, p.feet.x, p.feet.y, p.feet.z, int(p.grounded), sunYaw_, sunElevation_);
}

DawnPlayScene::~DawnPlayScene() {
    if (!device_) return;
    for (auto set : cameraSets_) device_->DestroyDescriptorSet(set);
    for (auto set : blurSets_) device_->DestroyDescriptorSet(set);
    for (auto set : compositeSets_) device_->DestroyDescriptorSet(set);
    for (auto h : {draw_, blur_[0], blur_[1], composite_}) if (h != INVALID_PIPELINE) device_->DestroyPipeline(h);
    for (auto h : {drawLayout_, blurLayout_, compositePipelineLayout_}) if (h != INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(h);
    for (auto h : {cameraLayout_, bloomLayout_, compositeLayout_}) if (h != INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(h);
    for (auto shader : shaders_) device_->DestroyShader(shader);
    for (auto h : {vertices_, indices_}) if (h != INVALID_RESOURCE) device_->DestroyBuffer(h);
    for (auto h : {emission_, horizontal_, bloom_, localDirect_, combined_}) if (h != INVALID_RESOURCE) device_->DestroyTexture(h);
    if (sampler_ != INVALID_SAMPLER) device_->DestroySampler(sampler_);
}

} // namespace primal::tests::dawn_sponza
