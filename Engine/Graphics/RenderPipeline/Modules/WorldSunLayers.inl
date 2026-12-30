// Included inside prism::graphics by ShadowMapModule.cpp.

void ShadowMapModule::ResolveRecording(u32 slot, bool submitted) {
    if (slot >= sun_slots_.size() || !device_) return;
    for (auto& cascade : sun_slots_[slot].cascades)
        cascade.receipt.Resolve(submitted, device_->FrameSlotCompletions().Serial(slot));
}

void ShadowMapModule::CompleteAfterWait(u32 slot, bool success) {
    if (slot >= sun_slots_.size()) return;
    for (auto& cascade : sun_slots_[slot].cascades) cascade.receipt.Complete(success);
}

bool ShadowMapModule::InitializeMerge() {
    if (merge_tried_) return merge_pipeline_ != handles::INVALID_PIPELINE;
    merge_tried_ = true;
    const auto path = utils::ShaderRegistry::ResolveShaderPath("Engine/Graphics/Vulkan/shaders/ShadowMerge.spv");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0) return false;
    std::vector<u8> bytes(static_cast<size_t>(file.tellg()));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) return false;
    merge_shader_ = device_->CreateShader(bytes.data(), bytes.size(), ShaderStage::Compute, "main");
    if (merge_shader_ == handles::INVALID_SHADER) return false;
    DescriptorSetLayoutBinding bindings[]{
        {0, DescriptorType::SampledDepthImage, 1, ShaderStage::Compute, nullptr},
        {1, DescriptorType::SampledDepthImage, 1, ShaderStage::Compute, nullptr},
        {2, DescriptorType::StorageImage, 1, ShaderStage::Compute, nullptr}};
    merge_set_ = device_->CreateDescriptorSetLayout({3, bindings});
    if (merge_set_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;
    merge_layout_ = device_->CreatePipelineLayout({1, &merge_set_});
    if (merge_layout_ == handles::INVALID_PIPELINE_LAYOUT) return false;
    ComputePipelineDesc pd{};
    pd.layout = merge_layout_;
    pd.computeShader = merge_shader_;
    pd.threadGroupSize = {8,8,1};
    merge_pipeline_ = device_->CreateComputePipeline(pd);
    return merge_pipeline_ != handles::INVALID_PIPELINE;
}

void ShadowMapModule::ReleaseMerge() {
    if (!device_) return;
    for (auto& s : sun_slots_) {
        for (auto& c : s.cascades) {
            if (c.draw != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(c.draw);
            if (c.merge != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(c.merge);
            if (c.uniform != handles::INVALID_RESOURCE) device_->DestroyBuffer(c.uniform);
        }
        if (s.scratch != handles::INVALID_RESOURCE) device_->DestroyTexture(s.scratch);
        if (s.casters != handles::INVALID_RESOURCE) device_->DestroyBuffer(s.casters);
        s = {};
    }
    if (merge_pipeline_ != handles::INVALID_PIPELINE) device_->DestroyPipeline(merge_pipeline_);
    if (merge_layout_ != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(merge_layout_);
    if (merge_set_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(merge_set_);
    if (merge_shader_ != handles::INVALID_SHADER) device_->DestroyShader(merge_shader_);
    merge_pipeline_ = handles::INVALID_PIPELINE;
    merge_layout_ = handles::INVALID_PIPELINE_LAYOUT;
    merge_set_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    merge_shader_ = handles::INVALID_SHADER;
    merge_tried_ = false;
    sun_layout_ = {};
}

namespace {
struct SunDepthUniform {
    math::m4x4 vp;
    u32 count, surfaceWords, pad[2];
};
static_assert(sizeof(SunDepthUniform) == 80);
}

bool ShadowMapModule::PrepareSun(const RenderSceneSnapshot& snapshot, u32 slot) {
    const auto instances = snapshot.ActiveInstances();
    std::vector<SunCaster> rows(instances.size());
    std::vector<u8> animated(instances.size());
    for (u32 i = 0; i < instances.size(); ++i) {
        const auto& inst = instances[i];
        rows[i] = {snapshot.GeometryRevision(i), inst.entity_id, inst.geometry_id, inst.material_id,
                   inst.cluster_start, inst.cluster_count, inst.cluster_map_base};
        static_assert(sizeof(rows[i].transform) == sizeof(inst.world_matrix));
        std::memcpy(rows[i].transform.data(), &inst.world_matrix, sizeof(inst.world_matrix));
        animated[i] = snapshot.GetSkinPose(inst.entity_id) != nullptr;
    }
    sun_layout_.Update(snapshot.GetDepthIdentity()[0], rows, animated);
    auto& s = sun_slots_[slot];
    auto& draw = *gpu_draw_pipeline_;
    s.ordered = draw.SupportsShadowOrdered63();
    s.count = s.clusters = 0;
    if (ForceWorldShadowRedraw() || !sun_layout_.scene || sun_layout_.fixed.empty() ||
        snapshot.HasPendingGeometry() || !draw.IsBatchingEnabled() || !draw.GetShadowBatchCapacity() ||
        !InitializeMerge()) return false;

    std::vector<u32> stream;
    for (u32 i = 0; i < instances.size(); ++i) {
        if (!sun_layout_.moving[i]) continue;
        const auto& inst = instances[i];
        if (inst.cluster_start > snapshot.ActiveClusterCount() ||
            inst.cluster_count > snapshot.ActiveClusterCount() - inst.cluster_start) return false;
        s.clusters += inst.cluster_count;
        for (u32 j = 0; j < inst.cluster_count; ++j) {
            const u32 id = inst.cluster_start + j;
            if (!s.ordered) stream.push_back(id);
            else if (!draw.AppendShadowSegments(id, stream)) return false;
        }
    }
    // This slot's dynamic D32 is scratch. Each cascade is merged into its
    // own R32 before the next raster clears it. Other slots never alias it.
    if (s.scratch == handles::INVALID_RESOURCE) {
        TextureDesc desc{};
        desc.name = "SunDynamicDepth";
        desc.size = {2048,2048,1};
        desc.format = DataFormat::D32_Float;
        desc.usage = TextureUsage::DepthStencil | TextureUsage::ShaderResource;
        s.scratch = device_->CreateTexture(desc);
        if (s.scratch == handles::INVALID_RESOURCE) return false;
    }
    auto uploadBuffer = [&](u64 bytes, BufferType type, const char* name) {
        BufferDesc b{};
        b.name = name;
        b.size = bytes;
        b.type = type;
        b.bindFlags = u32(type == BufferType::Constant ? BufferUsageFlags::Uniform : BufferUsageFlags::Storage);
        b.usage = b.memoryUsage = GPUMemoryUsage::Dynamic;
        return device_->CreateBuffer(b);
    };
    if (stream.size() > (128u << 20) / sizeof(u32)) return false;
    s.count = static_cast<u32>(stream.size());
    if (s.count > s.capacity) {
        const auto handle = uploadBuffer(s.count * sizeof(u32), BufferType::Structured, "SunMovingCasters");
        if (handle == handles::INVALID_RESOURCE) return false;
        if (s.casters != handles::INVALID_RESOURCE) device_->DestroyBuffer(s.casters);
        s.casters = handle;
        s.capacity = s.count;
    }
    if (s.count) {
        void* data = device_->MapBuffer(s.casters);
        if (!data) return false;
        std::memcpy(data, stream.data(), stream.size() * sizeof(u32));
        device_->UnmapBuffer(s.casters);
    }
    for (auto& c : s.cascades) {
        if (c.merge == handles::INVALID_DESCRIPTOR_SET)
            c.merge = device_->CreateDescriptorSet({merge_set_});
        if (c.draw == handles::INVALID_DESCRIPTOR_SET)
            c.draw = device_->CreateDescriptorSet({draw.GetShadowDepthSetLayout()});
        if (c.uniform == handles::INVALID_RESOURCE)
            c.uniform = uploadBuffer(sizeof(SunDepthUniform), BufferType::Constant, "SunMovingVP");
        if (c.draw == handles::INVALID_DESCRIPTOR_SET || c.merge == handles::INVALID_DESCRIPTOR_SET ||
            c.uniform == handles::INVALID_RESOURCE) return false;
    }
    return true;
}

bool ShadowMapModule::DrawMoving(RHICommandBuffer& cmd, u32 slot, u32 cascade, const math::m4x4& vp) {
    auto& draw = *gpu_draw_pipeline_;
    const auto& s = sun_slots_[slot];
    const auto& c = s.cascades[cascade];
    const auto pipeline = draw.GetShadowDepthPipeline(s.ordered);
    if (pipeline == handles::INVALID_PIPELINE) return false;
    if (s.count) {
        const u32 words = draw.HasWorldSurfaceMaterials() ? u32(draw.GetWorldSurfaceBytes() / sizeof(u32)) : 0;
        const SunDepthUniform u{vp, s.count, words, {}};
        auto* data = device_->MapBuffer(c.uniform);
        if (!data) return false;
        std::memcpy(data, &u, sizeof(u));
        device_->UnmapBuffer(c.uniform);
        DescriptorBufferInfo info[] = {
            {c.uniform, 0, sizeof(u)}, {s.casters, 0, ~0ull},
            {draw.GetClusterMapBuffer(), 0, ~0ull}, {draw.GetGlobalInstanceDataBuffer(), 0, ~0ull},
            {draw.GetGlobalMeshletBuffer(), 0, ~0ull}, {draw.GetGlobalMeshletVerticesBuffer(), 0, ~0ull},
            {draw.GetGlobalMeshletTrianglesBuffer(), 0, ~0ull}, {draw.GetGlobalVertexBuffer(), 0, ~0ull},
            {draw.GetGlobalElementBuffer(), 0, ~0ull}, {draw.GetMaterialDataBuffer(), 0, ~0ull}};
        const u32 count = draw.HasWorldMaskedMaterials() ? 10u : 8u;
        WriteDescriptorSet writes[10]{};
        for (u32 k = 0; k < count; ++k) {
            if (info[k].buffer == handles::INVALID_RESOURCE) return false;
            writes[k] = {c.draw, k, 0, 1, k ? DescriptorType::StorageBuffer : DescriptorType::UniformBuffer,
                         nullptr, &info[k]};
        }
        device_->UpdateDescriptorSets(count, writes);
    }
    RenderPassDesc pass{};
    pass.depthAttachment.texture = s.scratch;
    pass.depthAttachment.format = DataFormat::D32_Float;
    pass.depthAttachment.loadOp = LoadAction::Clear;
    pass.depthAttachment.storeOp = StoreAction::Store;
    pass.depthAttachment.clearValue.depth = 1.f;
    cmd.BeginRenderPass(pass);
    if (s.count) {
        cmd.SetViewport({{0,0}, {2048.f,2048.f}, 0.f,1.f});
        cmd.SetScissor({{0,0}, {2048,2048}});
        cmd.BindGraphicsPipeline(pipeline);
        cmd.BindDescriptorSets(PipelineBindPoint::Graphics, draw.GetShadowDepthLayout(), 0, 1, &c.draw, 0, nullptr);
        for (u32 first = 0; first < s.count;) {
            const u32 n = std::min(s.count - first, draw.GetShadowBatchCapacity());
            cmd.Draw(s.ordered ? nanite::shadow_segments::kVertices : nanite::kMeshletMaxTriangles * 3, 0, n, first);
            first += n;
        }
    }
    cmd.EndRenderPass();
    return true;
}

void ShadowMapModule::MergeDepth(RHICommandBuffer& cmd, u32 slot, u32 cascade, bool refreshed) {
    const auto& s = sun_slots_[slot];
    const auto set = s.cascades[cascade].merge;
    const auto base = gpu_draw_pipeline_->GetShadowDepthRenderTarget(cascade, slot);
    const auto out = gpu_draw_pipeline_->GetShadowMap(cascade, slot);
    ResourceBarrier barriers[3]{};
    barriers[0].resource = s.scratch;
    barriers[0].beforeState = ResourceState::DepthStencil;
    barriers[0].afterState = ResourceState::ShaderResource;
    barriers[1].resource = out;
    barriers[1].beforeState = ResourceState::Unknown;
    barriers[1].afterState = ResourceState::UnorderedAccess;
    barriers[2] = barriers[0];
    barriers[2].resource = base;
    cmd.InsertBarrier(barriers, refreshed ? 3 : 2);
    DescriptorImageInfo images[] = {{handles::INVALID_SAMPLER, base, ResourceState::ShaderResource},
                                    {handles::INVALID_SAMPLER, s.scratch, ResourceState::ShaderResource},
                                    {handles::INVALID_SAMPLER, out, ResourceState::UnorderedAccess}};
    WriteDescriptorSet writes[] = {{set, 0, 0, 1, DescriptorType::SampledDepthImage, &images[0], nullptr},
                                   {set, 1, 0, 1, DescriptorType::SampledDepthImage, &images[1], nullptr},
                                   {set, 2, 0, 1, DescriptorType::StorageImage, &images[2], nullptr}};
    device_->UpdateDescriptorSets(3, writes);
    cmd.BindComputePipeline(merge_pipeline_);
    cmd.BindDescriptorSets(PipelineBindPoint::Compute, merge_layout_, 0, 1, &set, 0, nullptr);
    cmd.Dispatch(2048 / 8, 2048 / 8, 1);
}
