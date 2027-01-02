/**
 * @file RenderMesh.cpp
 * @brief 渲染网格实现
 * @author GameEngine VulkanCPP Team
 * @date 2026-01-08
 * @version 0.1.0
 */

#include "RenderMesh.h"
#include "Scene/RenderSceneSnapshot.h"
#include "RHI/Core/RHIResource.h"
#include "RHI/Core/RHICommand.h"
#include "RHI/Core/RHIMeshAsset.h"
#include "Content/ContentToEngine.h"
#include "Animation/AnimationRuntime.h"
#include "Components/AnimationPlayer.h"
#include "Graphics/Animation/SkinningPass.h"

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif
#include <iostream>
#include <cstring>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics {

// 静态成员定义
std::unordered_map<prism::id::id_type, RenderMesh*> RenderMesh::registry_;
std::mutex RenderMesh::registry_mutex_;

RenderMesh* RenderMesh::GetByEntityId(prism::id::id_type entityId) {
    if (entityId == prism::id::invalid_id) return nullptr;
    std::lock_guard<std::mutex> lock(registry_mutex_);
    auto it = registry_.find(entityId);
    if (it != registry_.end()) {
        return it->second;
    }
    return nullptr;
}

RenderMesh* RenderMesh::CreateFromAsset(rhi::RHIDeviceBase* device,
                                        prism::id::id_type geometry_content_id,
                                        prism::id::id_type entity_id) {
    if (!device || geometry_content_id == prism::id::invalid_id) return nullptr;

    // Entity registrations own their draw mesh. A content ID can have the same
    // numeric value as an unrelated ECS entity in the shared registry.
    if (entity_id == prism::id::invalid_id) {
        if (auto* existing = GetByEntityId(geometry_content_id)) return existing;
    }

    // geometry_content_id is a geometry_hierarchies ID (from create_resource).
    // Extract the internal rhi_mesh_assets ID to fetch the actual asset data.
    const prism::id::id_type rhi_id = content::get_rhi_mesh_id(geometry_content_id);

    // Fetch RHIMeshAsset from content system
    const auto assetOwner = content::acquire_rhi_mesh_asset(rhi_id);
    if (!assetOwner) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "RenderMesh::CreateFromAsset: Failed to get RHIMeshAsset for geometry_id "
                  << geometry_content_id << " (rhi_id=" << rhi_id << ")" << std::endl;
        return nullptr;
    }

    return FromMeshAsset(device, *assetOwner, entity_id == id::invalid_id ? geometry_content_id : entity_id);
}

RenderMesh* RenderMesh::FromMeshAsset(rhi::RHIDeviceBase* device, const rhi::RHIMeshAsset& asset,
                                      id::id_type entity) {
    if (asset.vertex_pages) {
        auto copy = asset;
        if (!rhi::MaterializeVertexBuffers(copy)) return nullptr;
        return FromMeshAsset(device, copy, entity);
    }
    if (asset.num_vertices == 0 || asset.position_buffer.empty()) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "RenderMesh::CreateFromAsset: Empty asset for entity "
                  << entity << std::endl;
        return nullptr;
    }

    // Interleave position (12B) + element (20B) → 32B stride
    constexpr u32 TARGET_ELEMENT_SIZE = 20;
    constexpr u32 TARGET_VERTEX_STRIDE = 12 + TARGET_ELEMENT_SIZE;
    const u32 vertexCount = asset.num_vertices;

    const u8* posPtr = asset.position_buffer.data();
    const u32 srcPosStride = 12; // RHIMeshAsset stores packed float3

    const u8* elemPtr = asset.element_buffer.empty() ? nullptr : asset.element_buffer.data();
    const u32 srcElemStride = elemPtr ? (u32)(asset.element_buffer.size() / vertexCount) : 0;

    utl::vector<u8> interleaved(vertexCount * TARGET_VERTEX_STRIDE);
    memset(interleaved.data(), 0, interleaved.size());

    for (u32 v = 0; v < vertexCount; ++v) {
        u8* dst = interleaved.data() + v * TARGET_VERTEX_STRIDE;

        // Position: always 12 bytes
        memcpy(dst, posPtr + v * srcPosStride, 12);

        // Elements
        if (elemPtr && srcElemStride > 0) {
            u8* dstElem = dst + 12;
            const u8* srcElem = elemPtr + v * srcElemStride;

            if (srcElemStride >= 24) {
                // Padded format: [Normal+Tangent 12B] [Pad 4B] [UV 8B]
                memcpy(dstElem, srcElem, 12);
                memcpy(dstElem + 12, srcElem + 16, 8);
            } else {
                u32 copySize = std::min(srcElemStride, TARGET_ELEMENT_SIZE);
                memcpy(dstElem, srcElem, copySize);
            }
        }
    }

    // Index data
    const void* idxPtr = asset.index_buffer.empty() ? nullptr : asset.index_buffer.data();
    const u32 indexCount = asset.num_indices;
    rhi::DataIndexType idxType = (asset.index_size == 2)
        ? rhi::DataIndexType::UInt16
        : rhi::DataIndexType::UInt32;

    RenderMesh* mesh = new RenderMesh();
    if (!mesh->CreateInternal(device, entity, interleaved.data(), vertexCount, TARGET_VERTEX_STRIDE,
                              idxPtr, indexCount, idxType, true, entity != id::invalid_id)) {
        delete mesh;
        return nullptr;
    }

    return mesh;
}

// 注册当前 Mesh 到全局表，以便通过 EntityID 查找
void RenderMesh::Register() {
    if (entityId_ != prism::id::invalid_id) {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        registry_[entityId_] = this;
    }
}

// 从全局表中移除当前 Mesh
void RenderMesh::Unregister() {
    if (entityId_ != prism::id::invalid_id) {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        auto it = registry_.find(entityId_);
        if (it != registry_.end() && it->second == this) {
            registry_.erase(it);
        }
    }
}

RenderMesh::RenderMesh() 
    : vertexBuffer_(rhi::handles::INVALID_RESOURCE)
    , indexBuffer_(rhi::handles::INVALID_RESOURCE)
    , entityId_(prism::id::invalid_id)
    , vertexCount_(0)
    , indexCount_(0)
    , vertexStride_(0)
    , indexType_(rhi::DataIndexType::Unknown)
{}

RenderMesh::~RenderMesh() {
    Unregister();
    // 析构函数不自动销毁资源，因为需要device指针
    // 用户必须显式调用Destroy
}

bool RenderMesh::Create(rhi::RHIDeviceBase* device,
            prism::id::id_type entityId,
            const void* vertices, u32 vertexCount, u32 vertexStride,
            const void* indices, u32 indexCount,
            rhi::DataIndexType indexType) {
    return CreateInternal(device, entityId, vertices, vertexCount, vertexStride,
                          indices, indexCount, indexType, true, true);
}

bool RenderMesh::CreateMapped(rhi::RHIDeviceBase* device, prism::id::id_type entityId,
                              const u8* positions, const u8* elements, u32 elementStride,
                              u32 vertexCount, const void* indices, u32 indexCount, rhi::DataIndexType indexType) {
    if (!device || !elements || (elementStride != 20 && elementStride != 24) ||
        (device->GetPlatform() != rhi::RHIPlatform::Metal && device->GetPlatform() != rhi::RHIPlatform::Vulkan))
        return false;
    return CreateInternal(device, entityId, positions, vertexCount, 32, indices, indexCount,
                          indexType, true, true, elements, elementStride);
}

bool RenderMesh::CreateUnpublished(rhi::RHIDeviceBase* device,
                                   prism::id::id_type entityId,
                                   const void* vertices, u32 vertexCount, u32 vertexStride,
                                   const void* indices, u32 indexCount,
                                   rhi::DataIndexType indexType, bool stageIndices) {
    return CreateInternal(device, entityId, vertices, vertexCount, vertexStride,
                          indices, indexCount, indexType, false, false, nullptr, 0, stageIndices);
}

void RenderMesh::Publish() {
    Register();
}

bool RenderMesh::CreateInternal(rhi::RHIDeviceBase* device,
                                prism::id::id_type entityId,
                                const void* vertices, u32 vertexCount, u32 vertexStride,
                                const void* indices, u32 indexCount,
                                rhi::DataIndexType indexType,
                                bool uploadVertices, bool publish, const u8* elements, u32 elementStride, bool stageIndices) {
    if (!device || !vertices || vertexCount == 0 || vertexStride == 0) {
        return false;
    }

    if (IsValid()) {
        Destroy(device);
    }

    entityId_ = entityId;
    vertexCount_ = vertexCount;
    vertexStride_ = vertexStride;
    indexCount_ = indexCount;
    indexType_ = indexType;

    // 计算AABB
    localAABB_ = rhi::AABB(); // 重置为无效
    const u8* vertexData = static_cast<const u8*>(vertices);
    const bool mapped = elements != nullptr;
    const size_t sourceStride = mapped ? 12 : vertexStride;
    for (u32 i = 0; i < vertexCount; ++i) {
        // Model strings and packed streams need not end on float boundaries.
        float pos[3];
        std::memcpy(pos, vertexData + i * sourceStride, sizeof(pos));
        localAABB_.Expand(rhi::math::v3{pos[0], pos[1], pos[2]});
    }

    // 创建顶点缓冲区
    // Metal要求缓冲区大小必须是256字节对齐，否则可能会导致访问越界或性能问题
    u64 vertexBufferSize = static_cast<u64>(vertexCount) * vertexStride;
    u64 alignedVertexSize = (vertexBufferSize + 255) & ~255;
    vertexBuffer_ = CreateBuffer(device, stageIndices, alignedVertexSize, rhi::BufferType::Vertex);

    if (vertexBuffer_ == rhi::handles::INVALID_RESOURCE) return false;

    // 创建索引缓冲区（可选）
    if (indices && indexCount > 0) {
        u64 indexStride = (indexType == rhi::DataIndexType::UInt32) ? 4 : 2;
        u64 indexBufferSize = static_cast<u64>(indexCount) * indexStride;

        // 对齐缓冲区大小到256字节，符合Metal最佳实践并避免越界警告
        u64 alignedSize = (indexBufferSize + 255) & ~255;

        const auto memory = stageIndices ? rhi::GPUMemoryUsage::Static : rhi::GPUMemoryUsage::Dynamic;
        rhi::BufferDesc desc{
            .size = alignedSize,
            .type = rhi::BufferType::Index,
            .usage = memory,
            .memoryUsage = memory,
            .bindFlags = static_cast<u32>(rhi::ResourceUsage::IndexBuffer) | static_cast<u32>(rhi::ResourceUsage::CopyDest),
        };

        indexBuffer_ = device->CreateBuffer(desc);

        if (indexBuffer_ == rhi::handles::INVALID_RESOURCE ||
            (!stageIndices && !device->UpdateBufferData(indexBuffer_, indices, indexBufferSize))) {
            Destroy(device);
            return false;
        }
    }

    if (mapped) {
        // Only a newly allocated, unpublished buffer may be written here.
        // Dynamic memory is shared on Metal and flushed on Vulkan unmap.
        auto* dst = static_cast<u8*>(device->MapBuffer(vertexBuffer_, 0, vertexBufferSize));
        if (!dst) {
            Destroy(device);
            return false;
        }
        for (u32 i = 0; i < vertexCount; ++i) {
            const auto* src = elements + size_t(i) * elementStride;
            std::memcpy(dst, vertexData + size_t(i) * 12, 12);
            std::memcpy(dst + 12, src, 12);
            std::memcpy(dst + 24, src + elementStride - 8, 8);
            dst += vertexStride;
        }
        device->UnmapBuffer(vertexBuffer_);
    } else if (uploadVertices && !device->UpdateBufferData(vertexBuffer_, vertices, vertexBufferSize)) {
        Destroy(device);
        return false;
    }
    if (publish) Register();

    return true;
}

void RenderMesh::Destroy(rhi::RHIDeviceBase* device) {
    if (device) {
        for (auto* slot : {&skinWeights_, &skinMatrices_, &skinScratch_,
                           &skinnedVertices_[0], &skinnedVertices_[1], &skinnedVertices_[2]}) {
            if (*slot != rhi::handles::INVALID_RESOURCE) device->DestroyBuffer(*slot);
            *slot = rhi::handles::INVALID_RESOURCE;
        }
        skinSkeleton_ = id::invalid_id;
        for (auto& ready : skinnedReady_) ready = false;
        if (vertexBuffer_ != rhi::handles::INVALID_RESOURCE) {
            device->DestroyBuffer(vertexBuffer_);
            vertexBuffer_ = rhi::handles::INVALID_RESOURCE;
        }
        if (indexBuffer_ != rhi::handles::INVALID_RESOURCE) {
            device->DestroyBuffer(indexBuffer_);
            indexBuffer_ = rhi::handles::INVALID_RESOURCE;
        }
    }
    Unregister();
    animationSource_ = id::invalid_id;
}

void RenderMesh::SetEntityId(prism::id::id_type id) {
    if (entityId_ == id) return;
    Unregister();
    entityId_ = id;
    Register();
}

bool RenderMesh::HasSkinning() const {
    const auto source = animationSource_ == id::invalid_id ? entityId_ : animationSource_;
    if (vertexStride_ != 32 || !animation_player::exists(game_entity::entity_id{source})) return false;
    animation_player::component player{animation_player::animation_player_component_id{source}};
    u64 skeletonId{};
    player.read_references(&skeletonId, nullptr, nullptr);
    const auto* skeleton = prism::animation::get_skeleton(static_cast<id::id_type>(skeletonId));
    return skeleton && prism::animation::skin_matches_mesh(*skeleton, vertexCount_);
}

std::span<const f32> RenderMesh::EvaluateSkinning(id::id_type& skeletonIdOut) {
    if (!HasSkinning()) return {};
    const auto source = animationSource_ == id::invalid_id ? entityId_ : animationSource_;
    animation_player::component player{ animation_player::animation_player_component_id{ source } };
    u64 skeletonId{};
    player.read_references(&skeletonId, nullptr, nullptr);
    const auto* skeleton = prism::animation::get_skeleton(static_cast<id::id_type>(skeletonId));

    skeletonIdOut = static_cast<id::id_type>(skeletonId);
    f32 time{};
    player.read_state(&time, nullptr, nullptr, nullptr);
    auto jointCount = animation_player::sequence_pose_count(player)
        ? animation_player::evaluate_sequence_pose(player, 0)
        : animation_player::evaluate_with_ik(player, time);
    const f32* matrices{};
    if (jointCount) {
        animation_player::cached_matrices(player, &matrices);
    } else {
        skinPose_.resize(skeleton->joints.size() * 16);
        jointCount = animation_player::evaluate(player, time, skinPose_.data(), static_cast<u32>(skinPose_.size()));
        if (!jointCount) return {};
        matrices = skinPose_.data();
    }
    return {matrices, size_t(jointCount) * 16};
}

bool RenderMesh::UpdateSkinning(rhi::RHIDeviceBase* device, u32 frameSlot, u32 firstMergedVertex,
                               rhi::ResourceHandle mergedPositions, rhi::ResourceHandle mergedElements,
                               const SkinPose* sampledPose, rhi::RHICommandBuffer* cmd,
                               animation::SkinningBindings* bindings) {
    const bool merged = firstMergedVertex != u32_invalid_id;
    if (!merged) skinnedReady_[frameSlot] = false;
    using namespace rhi;
    id::id_type skeletonId = sampledPose ? sampledPose->skeleton : id::invalid_id;
    const auto pose = sampledPose ? std::span<const f32>(sampledPose->matrices) : EvaluateSkinning(skeletonId);
    if (pose.empty()) return false;
    const auto* skeleton = prism::animation::get_skeleton(skeletonId);
    if (!skeleton) return false;
    const u32 jointCount = static_cast<u32>(pose.size() / 16);
    const auto* matrices = pose.data();
    const auto matrixBytes = u64(jointCount) * 16 * sizeof(f32);

    const auto makeBuffer = [&](u64 bytes, u32 extraFlags, const char* name) {
        BufferDesc desc{};
        desc.size = bytes;
        desc.type = BufferType::Raw;
        desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
        desc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage) | extraFlags;
        desc.name = name;
        return device->CreateBuffer(desc);
    };
    if (skinSkeleton_ != skeletonId) {
        skinSkeleton_ = id::invalid_id;
        for (auto* slot : {&skinWeights_, &skinMatrices_}) {
            if (*slot != handles::INVALID_RESOURCE) device->DestroyBuffer(*slot);
            *slot = handles::INVALID_RESOURCE;
        }
        const auto bytes = u64(skeleton->skin.size()) * sizeof(prism::animation::skin_vertex);
        skinWeights_ = makeBuffer(bytes, 0, "SkinningWeights");
        if (skinWeights_ == handles::INVALID_RESOURCE ||
            !device->UpdateBufferData(skinWeights_, skeleton->skin.data(), bytes)) return false;
        skinSkeleton_ = static_cast<id::id_type>(skeletonId);
    }
    if (cmd && (!bindings || !merged)) return false;
    auto& matrixBuffer = cmd ? bindings->pose : skinMatrices_;
    if (cmd && bindings->poseBytes != matrixBytes) {
        if (matrixBuffer != handles::INVALID_RESOURCE) device->DestroyBuffer(matrixBuffer);
        matrixBuffer = handles::INVALID_RESOURCE;
        bindings->poseBytes = matrixBytes;
    }
    if (matrixBuffer == handles::INVALID_RESOURCE)
        matrixBuffer = makeBuffer(matrixBytes, 0, "SkinningMatrices");
    if (matrixBuffer == handles::INVALID_RESOURCE || !device->UpdateBufferData(matrixBuffer, matrices, matrixBytes))
        return false;

    if (merged) {
        const animation::SkinningDispatchInputs inputs{vertexBuffer_, skinWeights_, matrixBuffer,
            mergedPositions, mergedElements, vertexCount_, jointCount, true, firstMergedVertex};
        if (cmd) return bindings && animation::record_skinning(device, *cmd, inputs, *bindings);
        return animation::dispatch_skinning(device, inputs);
    }

    const u32 uav = static_cast<u32>(ResourceUsage::UnorderedAccess);
    auto& output = skinnedVertices_[frameSlot];
    if (output == handles::INVALID_RESOURCE) {
        const auto bytes = u64(vertexCount_) * vertexStride_;
        output = makeBuffer(bytes, uav | static_cast<u32>(ResourceUsage::VertexBuffer), "SkinnedVertices");
    }
    if (skinScratch_ == handles::INVALID_RESOURCE) skinScratch_ = makeBuffer(16, uav, "SkinningScratch");
    skinnedReady_[frameSlot] = animation::dispatch_skinning(device,
        {vertexBuffer_, skinWeights_, skinMatrices_, output, skinScratch_, vertexCount_, jointCount, true});
    return skinnedReady_[frameSlot];
}

void RenderMesh::Draw(rhi::RHICommandBuffer* cmdBuffer, u32 instanceCount, u32 startInstance, u32 bindingSlot,
                      u32 skinningSlot) {
    if (!cmdBuffer || !IsValid()) {
        if (!IsValid()) {
            PRIMAL_LOG_STREAM(Error, "Engine") << "RenderMesh::Draw Error: Mesh is invalid! VBuffer: " << vertexBuffer_ << ", Count: " << vertexCount_ << std::endl;
        }
        return;
    }

    // 绑定顶点缓冲区
    rhi::ResourceHandle buffers[] = {
        skinningSlot != u32_invalid_id && skinnedReady_[skinningSlot] ? skinnedVertices_[skinningSlot] : vertexBuffer_
    };
    u64 offsets[] = { 0 };
    cmdBuffer->BindVertexBuffers(bindingSlot, 1, buffers, offsets);

    if (indexBuffer_ != rhi::handles::INVALID_RESOURCE && indexCount_ > 0) {
        // 绑定索引缓冲区
        rhi::DataFormat indexFormat = (indexType_ == rhi::DataIndexType::UInt32)
            ? rhi::DataFormat::R32_UInt
            : rhi::DataFormat::R16_UInt;

        cmdBuffer->BindIndexBuffer(indexBuffer_, indexFormat, 0);

        // 索引绘制
        cmdBuffer->DrawIndexed(indexCount_, 0, 0, instanceCount, startInstance);
    } else {
        // 顶点绘制
        cmdBuffer->Draw(vertexCount_, 0, instanceCount, startInstance);
    }
}

rhi::ResourceHandle RenderMesh::CreateBuffer(rhi::RHIDeviceBase* device, bool stage, u64 size, rhi::BufferType type) {
    // Fresh mesh vertices can be initialized between frames, before the
    // per-frame staging ring exists. On Apple silicon the Vulkan static
    // upload would submit and drain the graphics queue for each new mesh.
    bool mapped = device->GetPlatform() == rhi::RHIPlatform::Metal;
#if defined(__APPLE__) && defined(__aarch64__)
    mapped = mapped || device->GetPlatform() == rhi::RHIPlatform::Vulkan;
#endif
    const auto memory = mapped && !stage
        ? rhi::GPUMemoryUsage::Dynamic : rhi::GPUMemoryUsage::Static;
    rhi::BufferDesc desc{
        .size = size,
        .type = type,
        .usage = memory,
        .memoryUsage = memory,
    };

    // 设置绑定标志
    desc.bindFlags = (type == rhi::BufferType::Vertex)
        ? static_cast<u32>(rhi::ResourceUsage::VertexBuffer) | static_cast<u32>(rhi::BufferUsageFlags::Storage)
        : static_cast<u32>(rhi::ResourceUsage::IndexBuffer);

    // 添加复制目标标志，以便上传数据
    desc.bindFlags |= static_cast<u32>(rhi::ResourceUsage::CopyDest);

    return device->CreateBuffer(desc);
}

} // namespace prism::graphics
