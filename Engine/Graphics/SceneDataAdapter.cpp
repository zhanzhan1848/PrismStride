// 文件说明: 实现 SceneDataAdapter 类，用于加载场景数据和网格数据。
// 关键点: 解析 ContentToEngine 生成的二进制格式，包括 LOD、Submesh、Material 等信息。
// 注意: 二进制格式必须与 MeshCPU.cpp 中的写入格式严格一致（特别是 16 字节对齐）。

#include "SceneDataAdapter.h"
#include <cassert>
#include <cstring>
#include <type_traits>
#include <iostream>
#include "Material.h"
#include "MaterialInstance.h"
#include "Content/ContentToEngine.h"
#include "Utilities/Hash.h"
#include <unordered_map>
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include "Graphics/RHI/Core/P2GeometryLoadBatch.h"
#include "Graphics/RHI/Core/P2UploadFeatures.h"
#include "Engine/Common/CoreLogStream.h"
#include <vector>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <atomic>
#endif
#include <cstdlib>
#include <fstream>
#include "Content/MappedMeshFile.h"

namespace prism::graphics {

namespace {

// Serialized fields may start at any byte offset after variable-length strings.
template<typename T>
T ReadPackedValue(const void* source) {
    static_assert(std::is_trivially_copyable_v<T>);
    T value;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

class BlobReader {
public:
    BlobReader(const u8* buffer, size_t size) : buffer_(buffer), size_(size), offset_(0) {}

    template<typename T>
    T Read() {
        assert(offset_ + sizeof(T) <= size_);
        T value = ReadPackedValue<T>(buffer_ + offset_);
        offset_ += sizeof(T);
        return value;
    }

    void Read(void* dest, size_t size) {
        assert(offset_ + size <= size_);
        memcpy(dest, buffer_ + offset_, size);
        offset_ += size;
    }
    
    const void* Skip(size_t size) {
         assert(offset_ + size <= size_);
         const void* ptr = buffer_ + offset_;
         offset_ += size;
         return ptr;
    }

    std::string ReadString(u32 length) {
        if (length == 0) return "";
        assert(offset_ + length <= size_);
        std::string s(reinterpret_cast<const char*>(buffer_ + offset_), length);
        offset_ += length;
        return s;
    }
    
    const void* GetCurrentPtr() const {
        return buffer_ + offset_;
    }

    size_t Remaining() const {
        return size_ > offset_ ? size_ - offset_ : 0;
    }

    size_t GetOffset() const {
        return offset_;
    }

private:
    const u8* buffer_;
    size_t size_;
    size_t offset_;
};

// Consume a length-delimited optional section even if its contents are invalid,
// so the next mesh starts at the same offset as in the hierarchy pre-scan.
bool ReadClusterDag(BlobReader& reader, rhi::RHIClusterDagData& dag, u32 vertices,
                    const std::shared_ptr<const rhi::DagPageFile>& file = {}) {
    const auto offset = reader.GetOffset();
    const auto* cursor = static_cast<const u8*>(reader.GetCurrentPtr());
    if (reader.Remaining() >= 12) {
        const auto bytes = ReadPackedValue<u32>(cursor + 8);
        if (bytes <= reader.Remaining() - 12) {
            reader.Skip(12 + static_cast<size_t>(bytes));
            if (rhi::ParseClusterDagSection(cursor, static_cast<const u8*>(reader.GetCurrentPtr()),
                                            &dag, file, offset, vertices) && dag.HasDag()) return true;
        }
    }
    dag = {};
    PRIMAL_LOG_STREAM(Warn, "Scene") << "Invalid CDAG, using meshlets";
    return reader.GetOffset() != offset;
}

// Helper for alignment
// inline u32 align_up(u32 s, u32 a) { return (s + a - 1) & ~(a - 1); }

struct PipelinePendingMesh {
    SceneDataMeshInfo info;
    std::vector<u8> vertices;
    u64 payload = 0;
    u64 capacity = 0;
};

void DestroyUnpublishedMesh(rhi::RHIDeviceBase* device, SceneDataMeshInfo& entry) {
    if (entry.mesh) {
        entry.mesh->Destroy(device);
        delete entry.mesh;
        entry.mesh = nullptr;
    }
    if (entry.ownsMeshContentResource && entry.meshEntityId != id::invalid_id) {
        content::destroy_resource(entry.meshEntityId, content::asset_type::mesh, content::GraphicsAPI::RHI);
        entry.ownsMeshContentResource = false;
        entry.meshEntityId = id::invalid_id;
    }
}

// Use the same static heap for both streams. Keeping a separate pool of
// dynamic indices can make even the last small mesh allocate another block.
// Source pointers are borrowed only until the synchronous flush. The parser
// releases the consumed mapping prefix after all readers have joined.
class PagedGeometryBatch {
    struct Pending {
        SceneDataMeshInfo info;
        rhi::RHIMeshAsset asset;
        const u8 *positions, *elements, *indices;
        u8* output;
        size_t vertexBytes, indexBytes;
        u32 stride;

        void Pack() {
            const size_t count = asset.num_vertices;
            asset.card_bake.geometry_digest = rhi::ComputeGeometryDigest(
                asset, positions, count * 12, elements, count * stride, indices, indexBytes);
            rhi::ComputeCardBakeDigests(asset);
            // The file lease guarantees a 20- or 24-byte element stride.
            auto* dst = output;
            for (size_t i = 0; i < count; ++i, dst += 32) {
                const u8* src = elements + i * stride;
                std::memcpy(dst, positions + i * 12, 12);
                std::memcpy(dst + 12, src, 12);
                std::memcpy(dst + 24, src + stride - 8, 8);
            }
            std::memcpy(dst, indices, indexBytes);
            std::memset(dst + indexBytes, 0, IndexTransferSize(indexBytes) - indexBytes);
        }
    };

public:
    explicit PagedGeometryBatch(rhi::RHIDeviceBase* device) : device_(device) {}
    ~PagedGeometryBatch() {
        for (auto& job : pending_) DestroyUnpublishedMesh(device_, job.info);
    }

    static constexpr size_t Window = 4u << 20;
    static size_t IndexTransferSize(size_t bytes) { return (bytes + 3) & ~size_t(3); }
    bool Empty() const { return pending_.empty(); }
    bool Fits(size_t bytes) const { return bytes <= Window - used_ && pending_.size() < 256; }
    void ReleaseWindow() { assert(Empty()); packed_.reset(); }

    void Add(SceneDataMeshInfo info, rhi::RHIMeshAsset&& asset, const u8* positions,
             const u8* elements, const u8* indices, u32 stride) {
        const size_t vb = size_t(asset.num_vertices) * 32;
        const size_t ib = size_t(asset.num_indices) * asset.index_size;
        assert(Fits(vb + IndexTransferSize(ib)));
        if (!packed_) packed_.reset(new u8[Window]);
        pending_.push_back({std::move(info), std::move(asset), positions, elements, indices,
                            packed_.get() + used_, vb, ib, stride});
        used_ += vb + IndexTransferSize(ib);
    }

    bool Flush(utl::vector<SceneDataMeshInfo>& result) {
        if (Empty()) return true;
#if defined(__APPLE__)
        // Only independent per-mesh CPU work runs on helpers. Resource IDs,
        // buffer creation and publication follow the original model order.
        std::atomic<size_t> cursor{};
        auto pack = [&] {
            for (;;) {
                const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                if (i >= pending_.size()) break;
                pending_[i].Pack();
            }
        };
        dispatch_apply_f(std::min<size_t>(pending_.size(), 4), DISPATCH_APPLY_AUTO, &pack,
                         [](void* ctx, size_t) { (*static_cast<decltype(pack)*>(ctx))(); });
#else
        for (auto& job : pending_) job.Pack();
#endif
        for (auto& job : pending_) {
            auto& info = job.info;
            const auto type = job.asset.index_size == 2 ? rhi::DataIndexType::UInt16 : rhi::DataIndexType::UInt32;
            const u32 nv = job.asset.num_vertices, ni = job.asset.num_indices;
            info.meshEntityId = content::register_mesh_asset(job.asset);
            info.ownsMeshContentResource = true;
            info.mesh = new RenderMesh();
            auto* indices = job.output + job.vertexBytes;
            if (!info.mesh->CreateUnpublished(device_, info.meshEntityId, job.output, nv, 32,
                                               indices, ni, type, true)) return false;
            copies_.push_back({info.mesh->GetVertexBuffer(), 0, job.vertexBytes, job.output});
            copies_.push_back({info.mesh->GetIndexBuffer(), 0, IndexTransferSize(job.indexBytes), indices});
        }
        u64 ticket = 0;
        if (!rhi::p2_geometry::SubmitDeviceGeometryCopies(device_, copies_.data(),
                                                          static_cast<u32>(copies_.size()), ticket) || !ticket) {
            PRIMAL_LOG_STREAM(Error, "Scene") << "[Pipeline] paged geometry transfer failed" << std::endl;
            return false;
        }
        for (auto& job : pending_) {
            job.info.mesh->Publish();
            result.push_back(std::move(job.info));
        }
        ++batches;
        meshes += static_cast<u32>(pending_.size());
        pending_.clear();
        copies_.clear();
        used_ = 0;
        return true;
    }

    u32 batches = 0;
    u32 meshes = 0;
private:
    rhi::RHIDeviceBase* device_;
    std::unique_ptr<u8[]> packed_;
    size_t used_ = 0;
    std::vector<Pending> pending_;
    std::vector<rhi::p2_geometry::GeometryGpuCopy> copies_;
};

class PipelineBatchSession {
public:
    PipelineBatchSession(rhi::RHIDeviceBase* device, bool enabled, bool& hardFail)
        : device_(device), enabled_(enabled), hardFail_(&hardFail) {}

    ~PipelineBatchSession() {
        if (!enabled_ || committed_) return;
        if (!logged_ && !pending_.empty()) {
            rhi::p2_geometry::GeometryBatchReport report{};
            rhi::p2_geometry::LogGeometryBatchStatus("rolled_back", "abort", report,
                                                    static_cast<u32>(pending_.size()));
            rhi::p2_upload::NoteGeometryBatchEffective(false);
            rhi::p2_upload::LogFeatureState(rhi::p2_upload::QueryFeatures());
            if (hardFail_) *hardFail_ = true;
            logged_ = true;
        }
        Rollback();
    }

    void Add(SceneDataMeshInfo info, const u8* bytes, u64 payload, u64 capacity) {
        PipelinePendingMesh pending{};
        pending.info = std::move(info);
        pending.payload = payload;
        pending.capacity = capacity;
        if (bytes && payload) {
            pending.vertices.resize(static_cast<size_t>(payload));
            std::memcpy(pending.vertices.data(), bytes, static_cast<size_t>(payload));
        }
        pending_.push_back(std::move(pending));
    }

    bool Commit(utl::vector<SceneDataMeshInfo>& out) {
        if (!enabled_) {
            committed_ = true;
            return true;
        }
        if (pending_.empty()) {
            committed_ = true;
            return true;
        }
        std::vector<rhi::p2_geometry::GeometryBatchItem> items;
        items.reserve(pending_.size());
        for (const auto& pending : pending_) {
            rhi::p2_geometry::GeometryBatchItem item{};
            item.resourceId = pending.info.meshEntityId;
            item.buffer = pending.info.mesh ? pending.info.mesh->GetVertexBuffer()
                                            : rhi::handles::INVALID_RESOURCE;
            item.generation = static_cast<u32>(item.buffer >> 32);
            item.dstOffset = 0;
            item.dstCapacity = pending.capacity;
            item.src = pending.vertices.data();
            item.srcBytes = pending.payload;
            item.payloadBytes = pending.payload;
            if (!pending.info.mesh || item.generation == 0 ||
                item.buffer == rhi::handles::INVALID_RESOURCE) {
                rhi::p2_geometry::GeometryBatchReport empty{};
                rhi::p2_geometry::LogGeometryBatchStatus("rolled_back", "generation", empty,
                                                        static_cast<u32>(pending_.size()));
                Fail("generation");
                return false;
            }
            items.push_back(item);
        }
        const u64 vram = device_->GetDeviceInfo().dedicatedVideoMemory;
        constexpr u64 kDiscrete6GiBThreshold = 6656ULL * 1024ULL * 1024ULL;
        const auto poolCfg = (vram > 0 && vram <= kDiscrete6GiBThreshold)
            ? rhi::p2_geometry::P2GeometryPagePool::ConfigDiscrete6GiB()
            : rhi::p2_geometry::P2GeometryPagePool::ConfigDesktop();
        const auto report = rhi::p2_geometry::RunGeometryLoadBatch(
            device_, items.data(), static_cast<u32>(items.size()), poolCfg);
        if (!report.ok) {
            rhi::p2_geometry::LogGeometryBatchStatus("rolled_back", "submit", report,
                                                    static_cast<u32>(pending_.size()));
            Fail("submit");
            return false;
        }
        for (u32 index : report.fallbackIndices) {
            if (index >= pending_.size()) {
                Fail("fallback");
                return false;
            }
            auto& pending = pending_[index];
            if (!device_->UpdateBufferData(pending.info.mesh->GetVertexBuffer(),
                                           pending.vertices.data(), pending.payload, 0)) {
                rhi::p2_geometry::LogGeometryBatchStatus("rolled_back", "sync", report,
                                                        static_cast<u32>(pending_.size()));
                Fail("sync");
                return false;
            }
        }
        for (auto& pending : pending_) {
            pending.info.mesh->Publish();
            out.push_back(pending.info);
            pending.info.mesh = nullptr;
            pending.info.ownsMeshContentResource = false;
        }
        const u32 meshCount = static_cast<u32>(pending_.size());
        pending_.clear();
        committed_ = true;
        if (report.batched > 0 && report.submitCount > 0) {
            rhi::p2_geometry::LogGeometryBatchStatus("published", "batch", report, meshCount);
            rhi::p2_upload::NoteGeometryBatchEffective(true);
        } else {
            rhi::p2_geometry::LogGeometryBatchStatus("fallback_sync", "budget", report, meshCount);
            rhi::p2_upload::NoteGeometryBatchEffective(false);
        }
        rhi::p2_upload::LogFeatureState(rhi::p2_upload::QueryFeatures());
        return true;
    }

private:
    void Fail(const char*) {
        if (hardFail_) *hardFail_ = true;
        logged_ = true;
        rhi::p2_upload::NoteGeometryBatchEffective(false);
        rhi::p2_upload::LogFeatureState(rhi::p2_upload::QueryFeatures());
    }

    void Rollback() {
        for (auto& pending : pending_) DestroyUnpublishedMesh(device_, pending.info);
        pending_.clear();
    }

    rhi::RHIDeviceBase* device_ = nullptr;
    bool enabled_ = false;
    bool committed_ = false;
    bool logged_ = false;
    bool* hardFail_ = nullptr;
    std::vector<PipelinePendingMesh> pending_;
};

} // namespace

utl::vector<SceneDataMeshInfo> SceneDataAdapter::LoadRenderItemFile(
    rhi::RHIDeviceBase* device, const std::string& path, bool pipelineBaseLodOnly) {
    if (!device) return {};
    content::MappedMeshFile file;
    if (device->GetPlatform() != rhi::RHIPlatform::Dawn && file.OpenForStreaming(path))
        return LoadRenderItemDataImpl(device, file.data, u32(file.source->Size()), pipelineBaseLodOnly,
                                      file.source, file.mapping.get());
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = stream.tellg();
    if (size <= 0 || u64(size) > UINT32_MAX || !stream.seekg(0)) return {};
    std::vector<char> data(static_cast<size_t>(size));
    if (!stream.read(data.data(), size)) return {};
    return LoadRenderItemData(device, data.data(), static_cast<u32>(size), pipelineBaseLodOnly);
}

// 函数说明: 从二进制数据中加载渲染项数据（网格）。
// 参数:
//   device: RHI 设备指针
//   data: 二进制数据指针
//   size: 数据大小
// 返回: 加载的网格信息列表
utl::vector<SceneDataMeshInfo> SceneDataAdapter::LoadRenderItemData(rhi::RHIDeviceBase* device, const void* data, u32 size,
                                                                  bool pipelineBaseLodOnly) {
    return LoadRenderItemDataImpl(device, data, size, pipelineBaseLodOnly, {});
}

utl::vector<SceneDataMeshInfo> SceneDataAdapter::LoadRenderItemDataImpl(
    rhi::RHIDeviceBase* device, const void* data, u32 size, bool pipelineBaseLodOnly,
    const std::shared_ptr<const rhi::DagPageFile>& file, ModelMapping* mapping) {
    utl::vector<SceneDataMeshInfo> result;
    if (!data || !device) return result;

    // ========================================================================
    // Pipeline model format (asset-pipeline-phase1):
    //   [u32 scene_name_len][scene_name]
    //   [u32 num_materials] × ([u32 name_len][name][u32 diff_len][diffuse][u32 norm_len][normal])
    //   [u32 num_lods] × ([u32 lod_name_len][lod_name][u32 mesh_count] × pack_mesh_data)
    //
    // Detect: pipeline-generated Sponza assets currently use an empty scene
    // name, so a leading zero is a valid scene_name_len rather than padding.
    // Non-empty scene names are accepted when all bytes are printable ASCII.
    // ========================================================================
    const u8* parseData = static_cast<const u8*>(data);
    u32 parseSize = size;
    if (size >= 8) {
        u32 firstU32 = ReadPackedValue<u32>(parseData);
        bool isPipelineFormat = firstU32 == 0;
        if (!isPipelineFormat && firstU32 <= 200 && size >= 4 + firstU32 + 4) {
            isPipelineFormat = true;
            for (u32 i = 0; i < firstU32; ++i) {
                const u8 ch = parseData[4 + i];
                if (ch < 32 || ch > 126) {
                    isPipelineFormat = false;
                    break;
                }
            }
        }

        if (isPipelineFormat) {
            bool cardBakeError = false;
            auto pipelineResult = LoadPipelineFormat(device, data, size, cardBakeError, pipelineBaseLodOnly, file, mapping);
            if (!pipelineResult.empty()) {
                return pipelineResult;
            }
            if (cardBakeError) return {};
#if defined(__APPLE__) || defined(__linux__)
            if (mapping) {
                if (!mapping->Rewind()) return {};
                parseData = static_cast<const u8*>(mapping->data);
            }
#endif
            PRIMAL_LOG_STREAM(Error, "Scene") << "[SceneData] Pipeline-format parse failed; trying legacy parser" << std::endl;
        }
    }

    // --- Old format parser below ---
    bool legacyBatchHardFail = false;
    const bool legacyBatchOn = device && device->GetPlatform() == rhi::RHIPlatform::Vulkan &&
                               rhi::p2_upload::QueryFeatures().gRequested;
    PipelineBatchSession legacyBatchSession(device, legacyBatchOn, legacyBatchHardFail);

    BlobReader reader(parseData, parseSize);
    // Use parseData for all raw pointer access in the old parser.
    data = parseData;
    size = parseSize;

    // DEBUG: Dump first 16 integers
    const u32* debugPtr = reinterpret_cast<const u32*>(reader.GetCurrentPtr());
    /*
    std::cout << "File Header Dump (First 16 u32, size=" << size << "):" << std::endl;
    const u8* u8Data = static_cast<const u8*>(data);
    for (int i = 0; i < 16; ++i) {
        if (u8Data + (i + 1) * sizeof(u32) > u8Data + size) break;
        std::cout << "[" << i << "]: " << debugPtr[i] << " (0x" << std::hex << debugPtr[i] << std::dec << ")" << std::endl;
    }
    */

    // 1. Materials Header (Added by pack_geometry.py)
    // We try to detect if this is the new format with materials header or old format
    // New format: [NumMaterials] [Mat0_NameLen] [Mat0_Name] ... [LODCount]
    // Old format: [LODCount] ...
    // Since we rebuilt the model, we assume New Format. 
    // But to be safe, we can check if the first uint32 is reasonably small and followed by string length?
    // Actually, let's just implement the New Format reading as we control the pipeline.
    
    u32 numMaterials = reader.Read<u32>();
    // std::cout << "SceneDataAdapter: Header NumMaterials=" << numMaterials << std::endl;
    
    struct TempMaterialData {
        std::string name;
        std::string diffuse;
        std::string normal;
        std::string roughness;
        std::string metallic;
    };
    utl::vector<TempMaterialData> tempMaterials;

    utl::vector<std::shared_ptr<MaterialInstance>> materialInstances;
    utl::vector<std::shared_ptr<Material>> materials;
    
    // Basic sanity check: if numMaterials is huge (e.g. > 10000), it might be lodCount from old format (which is usually small, e.g. 1-5).
    // Wait, lodCount is usually small. numMaterials is e.g. 25.
    // If we read lodCount (e.g. 1) as numMaterials, we try to read 1 material.
    // Material reading involves reading string length.
    // If it was lodCount, next is thresholds (floats).
    // Float as u32 (length) might be huge.
    
    if (numMaterials < 10000) {
        materialInstances.reserve(numMaterials);
        materials.reserve(numMaterials);
        tempMaterials.reserve(numMaterials);
        
        // Detect fields-per-material by reading EXACTLY numMaterials*N strings
        // (N=5 then N=3) and validating that the next u32 is a plausible lod_count.
        // The previous "count consecutive strings" heuristic would over-count when
        // the lod_count itself looked like a string length (e.g. Sponza_process_rebuild
        // has 5-field materials ending at u32=381 lod_count, which the old probe
        // miscounted as a 126th string and fell back to 3-field — corrupting all
        // subsequent offsets).
        int fieldsPerMaterial = 3; // default: older format
        auto tryFieldCount = [&](int fieldsCount) -> bool {
            size_t probe = reader.GetOffset();
            for (int s = 0; s < (int)numMaterials * fieldsCount; ++s) {
                if (probe + 4 > size) return false;
                u32 sLen = ReadPackedValue<u32>(static_cast<const u8*>(data) + probe);
                if (sLen > 500) return false; // implausible string length
                probe += 4 + sLen;
                if (probe > size) return false;
            }
            if (probe + 4 > size) return false;
            u32 maybeLodCount = ReadPackedValue<u32>(static_cast<const u8*>(data) + probe);
            return maybeLodCount > 0 && maybeLodCount < 100000;
        };
        if (tryFieldCount(5)) {
            fieldsPerMaterial = 5;
        } else if (tryFieldCount(3)) {
            fieldsPerMaterial = 3;
        }

        for (u32 i = 0; i < numMaterials; ++i) {
             if (reader.Remaining() < 4) break;
             u32 nameLen = reader.Read<u32>();
             if (nameLen > 1000) {
                 PRIMAL_LOG_STREAM(Error, "Scene") << "SceneDataAdapter: Material Name too long (" << nameLen << "), possible format mismatch." << std::endl;
                 break;
             }
             std::string name = reader.ReadString(nameLen);

             u32 diffLen = reader.Read<u32>();
             std::string diffuse = reader.ReadString(diffLen);

             u32 normLen = reader.Read<u32>();
             std::string normal = reader.ReadString(normLen);

             std::string roughness;
             std::string metallic;
             if (fieldsPerMaterial >= 5) {
                 u32 roughLen = reader.Read<u32>();
                 roughness = reader.ReadString(roughLen);

                 u32 metalLen = reader.Read<u32>();
                 metallic = reader.ReadString(metalLen);
             }

             tempMaterials.push_back({name, diffuse, normal, roughness, metallic});

             // Create Dummy Material & Instance
             auto mat = std::make_shared<Material>();
             // We can store the name/paths in the material for debug/loading later if Material class supports it
             // For now, just create the instance
             materials.push_back(mat);
             auto inst = std::make_shared<MaterialInstance>(mat.get());
             materialInstances.push_back(inst);
             
             // std::cout << "  Mat " << i << ": " << name << " (Diff: " << diffuse << ")" << std::endl;
        }
    } else {
         PRIMAL_LOG_STREAM(Error, "Scene") << "SceneDataAdapter: numMaterials suspiciously large, assuming Old Format or Error." << std::endl;
         // Rewind? We can't rewind BlobReader easily without creating new one or hacking offset.
         // But we made BlobReader private.
         // Let's just hope we are using the new format.
    }

    // 2. lod_count
    if (reader.Remaining() < 4) return result;
    u32 lodCount = reader.Read<u32>();

    // Both old and pipeline formats have thresholds.
    utl::vector<float> thresholds(lodCount);
    if (reader.Remaining() < sizeof(float) * lodCount) return result;
    reader.Read(thresholds.data(), sizeof(float) * lodCount);

    // Pipeline format detection: after thresholds, old format has lod_offsets
    // array (N u32s). Pipeline format goes directly to mesh_count (large).
    // Only pipeline models have lodCount==1; old Sponza has lodCount==381+.
    bool isPipelineFormat = false;
    if (lodCount == 1 && reader.Remaining() >= 4) {
        u32 peekVal = ReadPackedValue<u32>(
            static_cast<const u8*>(data) + reader.GetOffset());
        if (peekVal > 50 && peekVal < 500000) {
            isPipelineFormat = true;
        }
    }

    if (!isPipelineFormat) {
        // Old format: skip lod_offsets array.
        if (reader.Remaining() < sizeof(u32) * lodCount) return result;
        reader.Skip(sizeof(u32) * lodCount);
    }

    for (u32 lod = 0; lod < lodCount; ++lod) {
        u32 submeshCount;
        if (isPipelineFormat) {
            // Pipeline: mesh_count directly (no lod_offsets, no sizeOfSubmeshes).
            submeshCount = reader.Read<u32>();
        } else {
            if (reader.Remaining() < 8) break;
            submeshCount = reader.Read<u32>();
            [[maybe_unused]] u32 sizeOfSubmeshes = reader.Read<u32>();
        }
        
        // std::cout << "LOD " << lod << ": SubmeshCount=" << submeshCount << ", SizeOfSubmeshes=" << sizeOfSubmeshes << std::endl;

        // Track submesh loading for diagnostics
        int loadedCount = 0;
        int failedCount = 0;

        for (u32 i = 0; i < submeshCount; ++i) {
             if (reader.Remaining() < 4) {
                 PRIMAL_LOG_STREAM(Error, "Scene") << "[SceneData] Stopping at mesh " << i << "/" << submeshCount
                           << " — insufficient remaining data (" << reader.Remaining() << ")" << std::endl;
                 break;
             }
             // Progress log for large meshes
             if (submeshCount > 100 && (i % 200 == 0)) {
                 PRIMAL_LOG_STREAM(Error, "Scene") << "[SceneData] Processing mesh " << i << "/" << submeshCount
                           << " remaining=" << reader.Remaining() << std::endl;
             }
             
             // =====================================================================
             // COMPACT FORMAT DETECTION (Geometry.cpp output format)
             // Compact format header: [NameLen] [Name] [LodId] [MatIdx] [ElemSize] [ElemType] [VertCount] [IdxSize] [IdxCount] [LodThreshold]
             // =====================================================================
             
             s32 materialIndex = -1;
             u32 elementSize = 0;
             u32 vertexCount = 0;
             u32 indexCount = 0;
             u32 indexSize = 2;  // Default
             u32 elementsType = 0;
             u32 primitiveTopology = 4; // TriangleList
             std::string meshName;
             bool isCompactFormat = false;
             u32 meshLodId = 0xFFFFFFFF; // default = LOD 0
             
             // Read first value and try to detect format
             u32 firstVal = reader.Read<u32>();

             // Debug: log first mesh header for pipeline format diagnosis.
             if (lod == 0 && i == 0) {
                 PRIMAL_LOG_STREAM(Error, "Scene") << "[SceneData] First mesh: firstVal=" << firstVal
                           << " remaining=" << reader.Remaining() << std::endl;
             }
             // Debug: peek at first 3 mesh headers WITHOUT advancing reader.
             if (lod == 0 && i < 3 && firstVal > 0 && firstVal < 200) {
                 const u8* peek = static_cast<const u8*>(reader.GetCurrentPtr());
                 size_t rem = reader.Remaining();
                 if (rem >= firstVal + 36) {
                     std::string dbgName(reinterpret_cast<const char*>(peek), firstVal);
                     u32 u32p[7];
                     std::memcpy(u32p, peek + firstVal, sizeof(u32p));
                     PRIMAL_LOG_STREAM(Error, "Scene") << "[SceneData] mesh " << i << ": name=\"" << dbgName
                               << "\" lodId=" << u32p[0] << " matIdx=" << (s32)u32p[1]
                               << " elemSize=" << u32p[2] << " elemType=" << u32p[3]
                               << " verts=" << u32p[4] << " idxSize=" << u32p[5]
                               << " idxCount=" << u32p[6] << std::endl;
                 }
             }
             
             // Check if firstVal could be a name length (Compact format)
             // Name length should be reasonable (0-200 chars)
             if (firstVal > 0 && firstVal < 200 && reader.Remaining() >= firstVal + 32) {
                 // Peek at the potential name
                 const char* namePtr = static_cast<const char*>(reader.GetCurrentPtr());
                 bool looksLikeString = true;
                 for (u32 c = 0; c < firstVal && c < 50; ++c) {
                     char ch = namePtr[c];
                     if (ch != 0 && (ch < 32 || ch > 126)) {
                         looksLikeString = false;
                         break;
                     }
                 }
                 
                 if (looksLikeString) {
                     // Try to read as Compact format
                     meshName = std::string(namePtr, firstVal);
                     reader.Skip(firstVal);
                     
                     u32 lodId = reader.Read<u32>();
                     meshLodId = lodId;
                     materialIndex = (s32)reader.Read<u32>();
                     elementSize = reader.Read<u32>();
                     elementsType = reader.Read<u32>();
                     vertexCount = reader.Read<u32>();
                     indexSize = reader.Read<u32>();
                     indexCount = reader.Read<u32>();
                     float lodThreshold;
                     reader.Read(&lodThreshold, sizeof(float));
                     
                     // Validate Compact format signatures
                     if ((indexSize == 2 || indexSize == 4) &&
                         vertexCount > 0 && vertexCount < 10000000 &&
                         indexCount > 0 && indexCount < 30000000) {
                         isCompactFormat = true;
                     }
                 }
             }
             
             if (!isCompactFormat) {
                 // Fallback: Use original format detection
                 // firstVal was either materialIndex or elementSize (old format)
                 elementSize = reader.Read<u32>();
                 u32 vertexCount_tmp, indexCount_tmp, elementsType_tmp, primitiveTopology_tmp;
                 
                 // Heuristic to detect Old Format
                 if (elementSize > 200) {
                     // Old Format: [ElementSize] [VertexCount] [IndexCount] [ElementType] [PrimitiveTopology]
                     u32 realElementSize = firstVal;
                     u32 realVertexCount = elementSize;
                     
                     vertexCount = realVertexCount;
                     elementSize = realElementSize;
                     materialIndex = -1;
                     
                     indexCount_tmp = reader.Read<u32>();
                     elementsType_tmp = reader.Read<u32>();
                     primitiveTopology_tmp = reader.Read<u32>();
                     
                     indexCount = indexCount_tmp;
                     elementsType = elementsType_tmp;
                     primitiveTopology = primitiveTopology_tmp;
                     indexSize = (vertexCount < (1 << 16)) ? 2 : 4;
                     
                     // std::cout << "DEBUG: Detected Old Format. MatIdx=" << materialIndex 
                     //           << ", ElemSize=" << elementSize << ", Verts=" << vertexCount << std::endl;
                 } else {
                     // Engine Format (pack_geometry): [MatIdx i32] [ElemSize u32] [VertCount u32] [IdxCount u32] [ElemType u32] [PrimTopo u32]
                     // NOTE: elementSize was already read at line 264
                     materialIndex = (s32)firstVal;
                     
                     if (reader.Remaining() < 16) {  // 4 remaining fields * 4 bytes (ElemSize already read)
                         PRIMAL_LOG_STREAM(Error, "Scene") << "ERROR: Incomplete submesh header at LOD " << lod << ", submesh " << i << std::endl;
                         failedCount++;
                         continue;
                     }
                     
                     // elementSize already set above at line 264
                     vertexCount = reader.Read<u32>();
                     indexCount = reader.Read<u32>();
                     elementsType = reader.Read<u32>();
                     primitiveTopology = reader.Read<u32>();
                     indexSize = (vertexCount < (1 << 16)) ? 2 : 4;
                     
                     // std::cout << "DEBUG: Detected Engine Format (pack_geometry). MatIdx=" << materialIndex
                     //           << ", ElemSize=" << elementSize << ", Verts=" << vertexCount
                     //           << ", IdxCount=" << indexCount << std::endl;
                 }
             }
             
             // A9: bit 0x10 in elements_type flags the lightmap UV sidecar
             // section; strip it so downstream type handling sees the
             // canonical format (mirrors ContentTools lightmap_uv_flag).
             const bool hasLightmapUV = (elementsType & 0x10) != 0;
             // T4.2: bit 0x20 flags the card bake ("CDBK") section.
             const bool hasCardBake = (elementsType & 0x20) != 0;
             // T4.3: bit 0x40 = SDF data is signed-distance packed.
             const bool hasSdfSigned = (elementsType & 0x40) != 0;
             // Offline ClusterGroup DAG + 4-way BVH ("CDAG" v1) section.
             const bool hasClusterDag = (elementsType & rhi::kClusterDagFlag) != 0;
             (void)primitiveTopology;

             
             // std::cout << "Submesh " << i << " (LOD " << lod << "): MatIdx=" << materialIndex << ", Verts=" << vertexCount
             //           << ", Indices=" << indexCount << ", ElementSize=" << elementSize << std::endl;

             // Data sizes
             u32 positionSize = 12 * vertexCount;
             u32 elementBufferSize = elementSize * vertexCount;
             // indexSize already defined above (line 199)
             u32 indexBufferSize = indexSize * indexCount;
             
             // Alignment: old format (MeshCPU.cpp) uses 16-byte alignment for
             // position and element buffers. Pipeline format (pack_mesh_data)
             // writes buffers tightly packed with NO padding.
             size_t currentOffset = reader.GetOffset();

             u32 posPadding = 0;
             u32 elemPadding = 0;
             if (!isPipelineFormat && vertexCount > 0) {
                 size_t endPos = currentOffset + positionSize;
                 size_t alignedEndPos = (endPos + 15) & ~15;
                 posPadding = (u32)(alignedEndPos - endPos);
             }
             
             // elemPadding already initialized to 0 above.
             if (!isPipelineFormat && elementBufferSize > 0) {
                 size_t currentElemOffset = currentOffset + positionSize + posPadding;
                 size_t endElem = currentElemOffset + elementBufferSize;
                 size_t alignedEndElem = (endElem + 15) & ~15;
                 elemPadding = (u32)(alignedEndElem - endElem);
             }
             
             // Pointers
             const u8* posPtr = static_cast<const u8*>(reader.GetCurrentPtr());
             const u8* elemPtr = posPtr + positionSize + posPadding;
             const u8* idxPtr = elemPtr + elementBufferSize + elemPadding;
             
             // Skip data in reader
            u32 totalSize = positionSize + posPadding + elementBufferSize + elemPadding + indexBufferSize;
            if (reader.Remaining() < totalSize) {
                PRIMAL_LOG_STREAM(Error, "Scene") << "Incomplete submesh data at LOD " << lod << " mesh " << i
                          << ": need " << totalSize << " (pos=" << positionSize
                          << "+pad=" << posPadding << "+elem=" << elementBufferSize
                          << "+epad=" << elemPadding << "+idx=" << indexBufferSize
                          << ") but only " << reader.Remaining() << " remaining" << std::endl;
                 // Skip whatever remains in this LOD to avoid corrupting reader position
                 if (reader.Remaining() > 0) {
                     reader.Skip(reader.Remaining());
                 }
                 break;
             }
             
             // =================================================================
             // Create RHIMeshAsset for meshlet/SDF debug support
             // =================================================================
             rhi::RHIMeshAsset meshAsset;
             meshAsset.lod_id = lod;
             meshAsset.material_idx = (materialIndex >= 0) ? materialIndex : 0;
             meshAsset.lod_threshold = thresholds[lod];
             meshAsset.index_size = indexSize;
             meshAsset.num_vertices = vertexCount;
             meshAsset.num_indices = indexCount;
             meshAsset.SetCookedElementsType(elementsType);
             
             reader.Skip(totalSize);
             
             // Parse MSHL (Meshlets) section
             // NOTE: We need to peek at the magic without advancing if it doesn't match
             if (reader.Remaining() >= 8) {
                 const u8* peekPtr = static_cast<const u8*>(reader.GetCurrentPtr());
                 u32 meshletMagic = ReadPackedValue<u32>(peekPtr);
                 
                 if (meshletMagic == 0x4C48534D) { // 'MSHL'
                     reader.Skip(4); // Consume the magic
                     u32 meshletCount = reader.Read<u32>();
                     
                     if (meshletCount > 0 && meshletCount < 100000) {
                         meshAsset.meshlets.resize(meshletCount);
                         
                         // Read meshlet data (60 bytes each)
                         for (u32 m = 0; m < meshletCount; ++m) {
                             rhi::RHIMeshlet& ml = meshAsset.meshlets[m];
                             ml.vertex_offset = reader.Read<u32>();
                             ml.triangle_offset = reader.Read<u32>();
                             ml.vertex_count = reader.Read<u32>();
                             ml.triangle_count = reader.Read<u32>();
                             
                             // cone_apex[3]
                             reader.Read(&ml.cone_apex[0], sizeof(float) * 3);
                             // cone_axis[3]
                             reader.Read(&ml.cone_axis[0], sizeof(float) * 3);
                             // cone_cutoff
                             reader.Read(&ml.cone_cutoff, sizeof(float));
                             // center[3]
                             reader.Read(&ml.center[0], sizeof(float) * 3);
                             // radius
                             reader.Read(&ml.radius, sizeof(float));
                         }
                         
                         // Read meshlet vertices
                         if (reader.Remaining() >= 4) {
                             u32 meshletVertCount = reader.Read<u32>();
                             if (meshletVertCount > 0 && meshletVertCount < 10000000) {
                                 meshAsset.meshlet_vertices.resize(meshletVertCount);
                                 reader.Read(meshAsset.meshlet_vertices.data(), meshletVertCount * 4);
                             }
                         }
                         
                         // Read meshlet triangles
                         if (reader.Remaining() >= 4) {
                             u32 meshletTriCount = reader.Read<u32>();
                             if (meshletTriCount > 0 && meshletTriCount < 10000000) {
                                 meshAsset.meshlet_triangles.resize(meshletTriCount);
                                 reader.Read(meshAsset.meshlet_triangles.data(), meshletTriCount);
                             }
                         }
                         
                         // std::cout << "DEBUG: Loaded " << meshletCount << " meshlets for mesh LOD " << lod << std::endl;
						 if (meshletCount > 0) {
							 const auto& firstMl = meshAsset.meshlets[0];
							 // std::cout << "  First meshlet: center=(" << firstMl.center[0] << "," << firstMl.center[1] << "," << firstMl.center[2] << ") radius=" << firstMl.radius << std::endl;
						 }
                     }
                 }
                 // If not MSHL, don't consume - it might be next submesh data
             }
             
             // Parse SDF section
             if (reader.Remaining() >= 8) {
                 const u8* peekPtr = static_cast<const u8*>(reader.GetCurrentPtr());
                 u32 sdfMagic = ReadPackedValue<u32>(peekPtr);
                 
                 if (sdfMagic == 0x20464453) { // 'SDF '
                     reader.Skip(4); // Consume the magic
                     
                     // Read SDF header
                     reader.Read(&meshAsset.sdf.resolution[0], sizeof(u32) * 3);
                     reader.Read(&meshAsset.sdf.bounds_min[0], sizeof(float) * 3);
                     reader.Read(&meshAsset.sdf.bounds_max[0], sizeof(float) * 3);
                     
                     // Read SDF data
                     if (reader.Remaining() >= 4) {
                         u32 sdfSize = reader.Read<u32>();
                         if (sdfSize > 0 && sdfSize < 100000000) {
                             meshAsset.sdf.data.resize(sdfSize);
                             reader.Read(meshAsset.sdf.data.data(), sdfSize * 2);
                         }
                     }
                     
                     // Read voxels
                     if (reader.Remaining() >= 4) {
                         u32 voxelsSize = reader.Read<u32>();
                         if (voxelsSize > 0 && voxelsSize < 100000000) {
                             meshAsset.sdf.voxels.resize(voxelsSize);
                             reader.Read(meshAsset.sdf.voxels.data(), voxelsSize);
                         }
                     }
                     
                     // Read vector field
                     if (reader.Remaining() >= 4) {
                         u32 vecFieldSize = reader.Read<u32>();
                         if (vecFieldSize > 0 && vecFieldSize < 100000000) {
                             meshAsset.sdf.vector_field.resize(vecFieldSize);
                             reader.Read(meshAsset.sdf.vector_field.data(), vecFieldSize * 2);
                         }
                     }
                     // T4.3: signed-distance encoding (sdf_signed_flag 0x40).
                     meshAsset.sdf.signed_encoding = hasSdfSigned ? u8(1) : u8(0);

                     // std::cout << "DEBUG: Loaded SDF data, resolution: "
                     //           << meshAsset.sdf.resolution[0] << "x"
                     //           << meshAsset.sdf.resolution[1] << "x"
                     //           << meshAsset.sdf.resolution[2] << std::endl;
                 }
                 // If not SDF, don't consume - it might be next submesh data
             }

             // A9: lightmap UV sidecar section. Flagged in the header; the
             // pipeline writer always emits MSHL+SDF before it. Full-coverage
             // invariant: uv_count == vertexCount.
             if (hasLightmapUV) {
                 bool sidecarConsumed = false;
                 if (reader.Remaining() >= 8) {
                     const u8* uvlmPeek = static_cast<const u8*>(reader.GetCurrentPtr());
                     u32 uvlmMagic = ReadPackedValue<u32>(uvlmPeek);
                     if (uvlmMagic == 0x4D4C5655) { // "UVLM"
                         reader.Skip(4);
                         u32 uvlmCount = reader.Read<u32>();
                         if (uvlmCount == vertexCount && reader.Remaining() >= uvlmCount * 8) {
                             meshAsset.lightmap_uv_buffer.resize((size_t)uvlmCount * 8);
                             reader.Read(meshAsset.lightmap_uv_buffer.data(), uvlmCount * 8);
                             sidecarConsumed = true;
                         }
                     }
                 }
                 if (!sidecarConsumed) {
                     PRIMAL_LOG_STREAM(Warn, "Scene") << "A9: flagged lightmap UV section missing/invalid for submesh '"
                               << meshName << "'; continuing without sidecar" << std::endl;
                 }
             }

             // T4.2: card bake section. Peek-gated on the magic like
             // the UVLM block above; cards/surfels go straight into the asset
             // (32 B wire records). v2 ("CDB2") prepends a version u32;
             // legacy "CDBK" sections have no version field.
             bool cardBakeConsumed = false;
             if (hasCardBake) {
                 if (reader.Remaining() >= 8) {
                     const u8* cdbkPeek = static_cast<const u8*>(reader.GetCurrentPtr());
                     u32 cdbkMagic = ReadPackedValue<u32>(cdbkPeek);
                     if (cdbkMagic == 0x4B424443 || // "CDBK"
                         cdbkMagic == 0x32424443) { // "CDB2"
                         reader.Skip(4);
                         if (cdbkMagic == 0x32424443) reader.Skip(4);  // version
                         u32 cardCount = reader.Read<u32>();
                         const u32 cardBytes = cardCount * 32; // sizeof(RHICardBakeCard)
                         if (cardCount <= 4096 && reader.Remaining() >= cardBytes + 4) {
                             meshAsset.card_bake.cards.resize(cardCount);
                             reader.Read(meshAsset.card_bake.cards.data(),
                                         cardCount * sizeof(rhi::RHICardBakeCard));
                             u32 surfelCount = reader.Read<u32>();
                             const u32 surfelBytes = surfelCount * 32; // sizeof(RHICardBakeSurfel)
                             if (surfelCount <= (1u << 20) && reader.Remaining() >= surfelBytes) {
                                 meshAsset.card_bake.surfels.resize(surfelCount);
                                 reader.Read(meshAsset.card_bake.surfels.data(),
                                             surfelCount * sizeof(rhi::RHICardBakeSurfel));
                                 cardBakeConsumed = true;
                             }
                         }
                     }
                 }
                 if (!cardBakeConsumed) {
                     PRIMAL_LOG_STREAM(Warn, "Scene") << "T4.2: flagged card bake section missing/invalid for submesh '"
                               << meshName << "'; continuing without card bake" << std::endl;
                     meshAsset.card_bake.cards.clear();
                     meshAsset.card_bake.surfels.clear();
                 }
             }

             if (hasClusterDag) ReadClusterDag(reader, meshAsset.cluster_dag, vertexCount, file);

             // Pipeline format LOD filtering: the pipeline model contains
             // multiple LODs per mesh (lodId 0xFFFFFFFF=LOD0, 1=LOD1, etc).
             // Only create RenderMesh for LOD 0 to avoid memory exhaustion
             // from 1519 meshes (393 base × ~4 LODs).
             bool skipThisMesh = isPipelineFormat &&
                 (meshLodId != 0xFFFFFFFF && meshLodId != 0);

             if (skipThisMesh) {
                 continue;
             }

             SetGeometrySource(meshAsset, file, data, posPtr, positionSize, elemPtr, elementBufferSize,
                               elementSize, idxPtr, indexBufferSize);
             if (cardBakeConsumed) rhi::ComputeCardBakeDigests(meshAsset);
             // Register mesh asset to content system
             id::id_type meshEntityId = content::register_mesh_asset(meshAsset);
             
             // Don't create GPU mesh here - let it be created lazily when needed by GeometryDebugPass
             // This avoids potential resource conflicts during scene loading
             
             // Create Interleaved Data
        // Force standard stride (32 bytes) to match Metal shader (12 Pos + 20 Element)
        constexpr u32 TARGET_ELEMENT_SIZE = 20;
        constexpr u32 TARGET_VERTEX_STRIDE = 12 + TARGET_ELEMENT_SIZE;
        
        // Determine source strides
        // WARNING: The binary file format for Positions MUST be 12 bytes (packed float3).
        // MeshCPU.cpp on Mac might write 16 bytes (sizeof(simd::float3)), but pack_geometry.py (Python) writes 12 bytes.
        // We assume 12 bytes to be safe and platform-independent for the file format.
        const u32 srcPosStride = 12; 
        const u32 srcElemStride = elementSize;


        utl::vector<u8> interleavedVertices(vertexCount * TARGET_VERTEX_STRIDE);
        // Zero initialize to handle padding/missing elements safely
        memset(interleavedVertices.data(), 0, interleavedVertices.size());
        
        for (u32 v = 0; v < vertexCount; ++v) {
            u8* dstVertex = interleavedVertices.data() + v * TARGET_VERTEX_STRIDE;
            
            // 1. Copy Position (Always 12 bytes: x, y, z)
            // Skip padding if srcPosStride > 12 (though we force 12 now)
            memcpy(dstVertex, posPtr + v * srcPosStride, 12);
            
            // 2. Copy Elements
            if (srcElemStride > 0) {
                u8* dstElem = dstVertex + 12;
                const u8* srcElem = elemPtr + v * srcElemStride;
                
                if (srcElemStride >= 24) {
                    // Special handling for static_normal_texture on platforms with padding (e.g. Mac C++ writer)
                    // Layout: [Color+Sign+Normal+Tangent (12 bytes)] [Padding (4 bytes)] [UV (8 bytes)] ...
                    // Target: [Color+Sign+Normal+Tangent (12 bytes)] [UV (8 bytes)]
                    memcpy(dstElem, srcElem, 12);      // Copy Color, Normal, Tangent
                    // Check if we have enough space for UV
                    // UV starts at offset 16 in source
                    memcpy(dstElem + 12, srcElem + 16, 8); // Copy UV
                } else {
                    // Standard copy (clamp to target size)
                    // e.g. 20 bytes -> 20 bytes
                    u32 copySize = std::min(srcElemStride, TARGET_ELEMENT_SIZE);
                    memcpy(dstElem, srcElem, copySize);
                }
            }
        }

             // Diagnostic: print UV range for cloth meshes (matIdx 14-19) and a reference mesh
             if (vertexCount > 0 && srcElemStride >= 20 && materialIndex >= 0) {
                 static int clothDiagCount = 0;
                 static bool printedRef = false;
                 bool isCloth = (materialIndex >= 14 && materialIndex <= 19);
                 bool isCurtain = (materialIndex >= 17 && materialIndex <= 19);
                 bool printThis = false;
                 if (isCloth && clothDiagCount < 6) { printThis = true; clothDiagCount++; }
                 else if (!printedRef && materialIndex == 0) { printThis = true; printedRef = true; }
                 if (printThis) {
                     float minU = 1e30f, maxU = -1e30f, minV = 1e30f, maxV = -1e30f;
                     float minY = 1e30f, maxY = -1e30f;
                     for (u32 v = 0; v < vertexCount && v < 10000; ++v) {
                         const u8* dst = interleavedVertices.data() + v * TARGET_VERTEX_STRIDE;
                         float u, vv;
                         memcpy(&u, dst + 12 + 12, 4);
                         memcpy(&vv, dst + 12 + 12 + 4, 4);
                         if (u < minU) minU = u; if (u > maxU) maxU = u;
                         if (vv < minV) minV = vv; if (vv > maxV) maxV = vv;
                         float py;
                         memcpy(&py, dst + 4, 4);
                         if (py < minY) minY = py; if (py > maxY) maxY = py;
                     }
                 }
             }
             
             RenderMesh* mesh = new RenderMesh();
             rhi::DataIndexType idxType = (indexSize == 2) ? rhi::DataIndexType::UInt16 : rhi::DataIndexType::UInt32;
             
             const bool created = legacyBatchOn
                 ? mesh->CreateUnpublished(device, meshEntityId,
                                           interleavedVertices.data(), vertexCount, TARGET_VERTEX_STRIDE,
                                           idxPtr, indexCount, idxType)
                 : mesh->Create(device, meshEntityId,
                                interleavedVertices.data(), vertexCount, TARGET_VERTEX_STRIDE,
                                idxPtr, indexCount, idxType);
             if (created) {
                 SceneDataMeshInfo info;
                 info.mesh = mesh;
                 info.meshEntityId = meshEntityId;
                 info.ownsMeshContentResource = true;
                 info.lodId = lod;
                 info.lodThreshold = thresholds[lod];
                 info.materialIndex = materialIndex;
                if (materialIndex >= 0 && (size_t)materialIndex < materialInstances.size()) {
                    info.materialInstance = materialInstances[materialIndex];
                }
                if (materialIndex >= 0 && (size_t)materialIndex < materials.size()) {
                    info.material = materials[materialIndex];
                }
                if (materialIndex >= 0 && (size_t)materialIndex < tempMaterials.size()) {
                    info.diffuseTexturePath = tempMaterials[materialIndex].diffuse;
                    info.normalTexturePath = tempMaterials[materialIndex].normal;
                    info.roughnessTexturePath = tempMaterials[materialIndex].roughness;
                    info.metallicTexturePath = tempMaterials[materialIndex].metallic;
                }
                info.name = "Mesh_" + std::to_string(lod) + "_" + std::to_string(i);
                if (legacyBatchOn) {
                    const u64 payload = static_cast<u64>(vertexCount) * TARGET_VERTEX_STRIDE;
                    u64 capacity = 0;
                    if (!device->GetBufferByteSize(mesh->GetVertexBuffer(), capacity) || capacity < payload) {
                        capacity = (payload + 255ull) & ~255ull;
                    }
                    legacyBatchSession.Add(std::move(info), interleavedVertices.data(), payload, capacity);
                } else {
                    result.push_back(info);
                }
             } else {
                 delete mesh;
                 if (legacyBatchOn) {
                     content::destroy_resource(meshEntityId, content::asset_type::mesh, content::GraphicsAPI::RHI);
                     return {};
                 }
             }
        }
    }
    
    if (legacyBatchOn && !legacyBatchSession.Commit(result)) return {};
    return result;
}

// 函数说明: 加载完整的场景数据，包括材质、LOD 组、网格等。
// 参数:
//   device: RHI 设备指针
//   data: 二进制数据指针
//   size: 数据大小
// 返回: 加载的网格信息列表
utl::vector<SceneDataMeshInfo> SceneDataAdapter::Load(rhi::RHIDeviceBase* device, const void* data, u32 size) {
    utl::vector<SceneDataMeshInfo> result;
    if (!data || size == 0 || !device) return result;

    BlobReader reader(static_cast<const u8*>(data), size);

    // 1. Scene Name
    if (reader.Remaining() < sizeof(u32)) return result;
    u32 sceneNameSize = reader.Read<u32>();
    if (reader.Remaining() < sceneNameSize) return result;
    std::string sceneName = reader.ReadString(sceneNameSize);
    // std::cout << "Scene Name: " << sceneName << std::endl;

    // 2. Num Materials
    if (reader.Remaining() < sizeof(u32)) return result;
    u32 numMaterials = reader.Read<u32>();
    if (numMaterials > 100000) { // Sanity check
        PRIMAL_LOG_STREAM(Error, "Scene") << "Invalid NumMaterials: " << numMaterials << std::endl;
        return result;
    }
    // std::cout << "Num Materials: " << numMaterials << std::endl;
    utl::vector<std::shared_ptr<MaterialInstance>> materialInstances;
    utl::vector<std::shared_ptr<Material>> materials;
    materialInstances.reserve(numMaterials);
    materials.reserve(numMaterials);

    for (u32 i = 0; i < numMaterials; ++i) {
        if (reader.Remaining() < sizeof(u32)) return result;
        u32 matSize = reader.Read<u32>();
        // std::cout << "Material " << i << " Size: " << matSize << std::endl;
        if (reader.Remaining() < matSize) return result;
        const void* matData = reader.GetCurrentPtr();
        reader.Skip(matSize);
        
        std::shared_ptr<Material> mat = LoadMaterial(device, matData, matSize);
        if (mat) {
             materials.push_back(mat);
             auto matInst = std::make_shared<MaterialInstance>(mat.get());
             if (matInst->Initialize(device)) {
                 materialInstances.push_back(matInst);
             } else {
                 materialInstances.push_back(nullptr);
                 // Log warning
             }
        } else {
             materials.push_back(nullptr);
             materialInstances.push_back(nullptr);
             // Log warning
        }
    }

    // 3. Num LOD Groups
    if (reader.Remaining() < sizeof(u32)) return result;
    u32 numLodGroups = reader.Read<u32>();
    if (numLodGroups > 1000) { // Sanity check
        PRIMAL_LOG_STREAM(Error, "Scene") << "Invalid NumLodGroups: " << numLodGroups << std::endl;
        return result;
    }
    // std::cout << "Num LOD Groups: " << numLodGroups << std::endl;

    for (u32 i = 0; i < numLodGroups; ++i) {
        // LOD Name
        if (reader.Remaining() < sizeof(u32)) return result;
        u32 lodNameSize = reader.Read<u32>();
        if (reader.Remaining() < lodNameSize) return result;
        std::string lodName = reader.ReadString(lodNameSize);
        // std::cout << "LOD Group: " << lodName << std::endl;

        // Num Meshes
        if (reader.Remaining() < sizeof(u32)) return result;
        u32 numMeshes = reader.Read<u32>();
        if (numMeshes > 100000) return result; // Sanity check
        // std::cout << "Num Meshes: " << numMeshes << std::endl;

        for (u32 j = 0; j < numMeshes; ++j) {
            // Mesh Name
            if (reader.Remaining() < sizeof(u32)) return result;
            u32 meshNameSize = reader.Read<u32>();
            if (reader.Remaining() < meshNameSize) return result;
            std::string meshName = reader.ReadString(meshNameSize);
            // std::cout << "Mesh: " << meshName << std::endl;

            // LOD ID
            if (reader.Remaining() < sizeof(u32) * 8) return result; // Basic check for next few fields
            u32 lodId = reader.Read<u32>();

            // Vertex Size (Position + Elements)
            u32 vertexSize = reader.Read<u32>();

            // Num Vertices
            u32 numVertices = reader.Read<u32>();

            // Index Size
            u32 indexSize = reader.Read<u32>();

            // Num Indices
            u32 numIndices = reader.Read<u32>();

            // std::cout << "  VertexSize: " << vertexSize << ", NumVertices: " << numVertices 
            //           << ", IndexSize: " << indexSize << ", NumIndices: " << numIndices << std::endl;

            // LOD Threshold
            float lodThreshold = reader.Read<float>();

            // Position Buffer Data Ptr
            size_t posSize = numVertices * sizeof(float) * 3;
            if (reader.Remaining() < posSize) return result;
            const u8* posData = static_cast<const u8*>(reader.Skip(posSize));

            // Element Buffer Data Ptr
            u32 elementSize = vertexSize - sizeof(float) * 3;
            size_t elemBufSize = numVertices * elementSize;
            if (reader.Remaining() < elemBufSize) return result;
            const u8* elementData = static_cast<const u8*>(reader.Skip(elemBufSize));

            // Index Buffer Data Ptr
            size_t idxBufSize = numIndices * indexSize;
            if (reader.Remaining() < idxBufSize) return result;
            const void* indexData = reader.Skip(idxBufSize);

            // Material Index
            if (reader.Remaining() < sizeof(s32)) return result;
            s32 materialIndex = reader.Read<s32>();
            std::shared_ptr<MaterialInstance> assignedMatInst = nullptr;
            std::shared_ptr<Material> assignedMaterial = nullptr;
            
            // std::cout << "Mesh: " << meshName << ", MaterialIndex: " << materialIndex << ", TotalMaterials: " << materials.size() << std::endl;

            if (materialIndex >= 0 && (size_t)materialIndex < materialInstances.size()) {
                assignedMatInst = materialInstances[materialIndex];
                assignedMaterial = materials[materialIndex];
                /*
                if (assignedMaterial) {
                    std::cout << "  Assigned Material: " << materialIndex << std::endl;
                } else {
                     std::cout << "  Assigned Material is NULL at index " << materialIndex << std::endl;
                }
                */
            } else {
                // std::cout << "  Invalid Material Index or Out of Bounds!" << std::endl;
            }
            
            // Create RenderMesh
            // 由于 RenderMesh 需要 Interleaved 数据，我们需要在这里重组数据
            // 这是一个临时方案，直到 RenderMesh 支持 Bindless/Planar 布局
            utl::vector<u8> interleavedData(numVertices * vertexSize);
            u8* destPtr = interleavedData.data();
            const u8* currPos = posData;
            const u8* currElem = elementData;

            for (u32 v = 0; v < numVertices; ++v) {
                // Debug: Print first vertex of each mesh
                /*
                if (v == 0) {
                     const float* p = reinterpret_cast<const float*>(currPos);
                     std::cout << "Mesh: " << meshName << " Vertex 0 Position: " << p[0] << ", " << p[1] << ", " << p[2] << std::endl;
                }
                */

                // Copy Position
                memcpy(destPtr, currPos, sizeof(float) * 3);
                destPtr += sizeof(float) * 3;
                currPos += sizeof(float) * 3;

                // Copy Elements
                if (elementSize > 0) {
                    memcpy(destPtr, currElem, elementSize);
                    destPtr += elementSize;
                    currElem += elementSize;
                }
            }

            RenderMesh* mesh = new RenderMesh();

            rhi::DataIndexType indexType = (indexSize == 2) ? rhi::DataIndexType::UInt16 : rhi::DataIndexType::UInt32;

            // Generate a unique ID for mesh registry lookup
            static prism::id::id_type fallback_mesh_id = 0x80000000;
            prism::id::id_type meshId = fallback_mesh_id++;

            if (mesh->Create(device, meshId, 
                             interleavedData.data(), numVertices, vertexSize,
                             indexData, numIndices, indexType)) {
                
                std::string diffusePath;
                std::string normalPath;
                /*
                if (materialIndex >= 0 && (size_t)materialIndex < tempMaterials.size()) {
                    diffusePath = tempMaterials[materialIndex].diffuse;
                    normalPath = tempMaterials[materialIndex].normal;
                }
                */
                
                SceneDataMeshInfo info;
                info.name = meshName;
                info.lodId = lodId;
                info.lodThreshold = lodThreshold;
                info.mesh = mesh;
                info.materialIndex = materialIndex;
                info.diffuseTexturePath = diffusePath;
                info.normalTexturePath = normalPath;
                info.material = assignedMaterial;
                info.materialInstance = assignedMatInst;
                info.meshEntityId = meshId;
                info.ownsMeshContentResource = false;
                result.push_back(info);
            } else {
                delete mesh;
                // Log error?
            }
        }
    }

    return result;
}

std::shared_ptr<Material> SceneDataAdapter::LoadMaterial(rhi::RHIDeviceBase* device, const void* data, u32 size) {
    if (!data || size == 0 || !device) return nullptr;

    BlobReader reader(static_cast<const u8*>(data), size);

    // Read Header
    u32 magic = reader.Read<u32>();
    if (magic != 0x4C54414D) return nullptr; // 'MATL'
    u32 version = reader.Read<u32>();
    if (version != 1) return nullptr;

    u32 shaderCount = reader.Read<u32>();

    auto material = std::make_shared<Material>();

    for(u32 i=0; i<shaderCount; ++i) {
        rhi::ShaderStage stage = (rhi::ShaderStage)reader.Read<u32>();
        u32 bytecodeSize = reader.Read<u32>();
        u32 entryPointSize = reader.Read<u32>();
        
        std::string entryPoint = reader.ReadString(entryPointSize);
        
        // Read bytecode
        // Material::SetShader copies the data, so we can just pass the pointer
        const void* bytecodePtr = reader.GetCurrentPtr();
        reader.Skip(bytecodeSize);

        material->SetShader(stage, bytecodePtr, bytecodeSize, entryPoint.c_str());
    }

    // Pipeline States
    rhi::BlendState blendState = reader.Read<rhi::BlendState>();
    material->SetBlendState(blendState);

    rhi::DepthStencilState depthStencilState = reader.Read<rhi::DepthStencilState>();
    material->SetDepthStencilState(depthStencilState);

    rhi::RasterizerState rasterizerState = reader.Read<rhi::RasterizerState>();
    material->SetRasterizerState(rasterizerState);

    // Topology is part of RasterizerState in struct, but Material has separate setter
    // We assume the data format includes it explicitly or we take it from RasterizerState
    // For now let's assume it's explicitly written after RasterizerState to be robust
    rhi::PrimitiveTopology topology = (rhi::PrimitiveTopology)reader.Read<u32>();
    material->SetTopology(topology);

    // Vertex Input Attributes
    u32 numVertexAttributes = reader.Read<u32>();
    if (numVertexAttributes > 0) {
        utl::vector<rhi::VertexInputAttribute> attributes(numVertexAttributes);
        for (u32 i = 0; i < numVertexAttributes; ++i) {
            attributes[i] = reader.Read<rhi::VertexInputAttribute>();
        }
        material->SetVertexAttributes(attributes);
    }

    // Vertex Input Bindings
    u32 numVertexBindings = reader.Read<u32>();
    if (numVertexBindings > 0) {
        utl::vector<rhi::VertexInputBinding> bindings(numVertexBindings);
        for (u32 i = 0; i < numVertexBindings; ++i) {
            bindings[i] = reader.Read<rhi::VertexInputBinding>();
        }
        material->SetVertexBindings(bindings);
    }

    // Descriptor Binding Count
    u32 numDescriptorBindings = reader.Read<u32>();
    if (numDescriptorBindings > 0) {
        utl::vector<rhi::DescriptorSetLayoutBinding> bindings(numDescriptorBindings);
        for (u32 i = 0; i < numDescriptorBindings; ++i) {
            bindings[i].binding = reader.Read<u32>();
            bindings[i].descriptorType = reader.Read<rhi::DescriptorType>();
            bindings[i].descriptorCount = reader.Read<u32>();
            bindings[i].stageFlags = reader.Read<rhi::ShaderStage>();
            bindings[i].flags = reader.Read<rhi::DescriptorBindingFlags>();
            bindings[i].immutableSamplers = nullptr;
        }

        rhi::DescriptorSetLayoutDesc layoutDesc;
        layoutDesc.bindingCount = numDescriptorBindings;
        layoutDesc.bindings = bindings.data();

        rhi::DescriptorSetLayoutHandle layout = device->CreateDescriptorSetLayout(layoutDesc);
        if (layout != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            material->SetDescriptorSetLayout(layout);
        }
    }

    return material;
}

// Phase 4: Parse binary scene data → register RHIMeshAssets → return content IDs
ImportedResources SceneDataAdapter::ImportResources(const void* data, u32 size) {
    ImportedResources result;
    if (!data) return result;

    BlobReader reader(static_cast<const u8*>(data), size);

    // 1. Materials header
    u32 numMaterials = reader.Read<u32>();
    struct TempMat { std::string diffuse, normal, orm; };
    utl::vector<TempMat> tempMaterials;

    if (numMaterials < 10000) {
        tempMaterials.reserve(numMaterials);
        for (u32 i = 0; i < numMaterials; ++i) {
            if (reader.Remaining() < 4) break;
            u32 nameLen = reader.Read<u32>();
            if (nameLen > 1000) break;
            reader.Skip(nameLen);

            u32 diffLen = reader.Read<u32>();
            std::string diffuse = reader.ReadString(diffLen);

            u32 normLen = reader.Read<u32>();
            std::string normal = reader.ReadString(normLen);

            u32 roughLen = reader.Read<u32>();
            std::string roughness = reader.ReadString(roughLen);

            u32 metalLen = reader.Read<u32>();
            reader.Skip(metalLen);

            tempMaterials.push_back({diffuse, normal, roughness});
        }
    }

    // 2. LODs
    if (reader.Remaining() < 4) return result;
    u32 lodCount = reader.Read<u32>();
    utl::vector<float> thresholds(lodCount);
    if (reader.Remaining() < sizeof(float) * lodCount) return result;
    reader.Read(thresholds.data(), sizeof(float) * lodCount);
    if (reader.Remaining() < sizeof(u32) * lodCount) return result;
    reader.Skip(sizeof(u32) * lodCount);

    for (u32 lod = 0; lod < lodCount; ++lod) {
        if (reader.Remaining() < 8) break;
        u32 submeshCount = reader.Read<u32>();
        reader.Skip(4); // sizeOfSubmeshes

        for (u32 i = 0; i < submeshCount; ++i) {
            if (reader.Remaining() < 4) break;

            s32 materialIndex = -1;
            u32 elementSize = 0, vertexCount = 0, indexCount = 0, indexSize = 2;
            u32 elementsType = 0;
            std::string meshName;
            bool isCompactFormat = false;

            u32 firstVal = reader.Read<u32>();
            if (firstVal > 0 && firstVal < 200 && reader.Remaining() >= firstVal + 32) {
                const char* namePtr = static_cast<const char*>(reader.GetCurrentPtr());
                bool looksLikeString = true;
                for (u32 c = 0; c < firstVal && c < 50; ++c) {
                    char ch = namePtr[c];
                    if (ch != 0 && (ch < 32 || ch > 126)) { looksLikeString = false; break; }
                }
                if (looksLikeString) {
                    meshName = std::string(namePtr, firstVal);
                    reader.Skip(firstVal);
                    u32 lodId = reader.Read<u32>();
                    materialIndex = (s32)reader.Read<u32>();
                    elementSize = reader.Read<u32>();
                    elementsType = reader.Read<u32>();
                    vertexCount = reader.Read<u32>();
                    indexSize = reader.Read<u32>();
                    indexCount = reader.Read<u32>();
                    float lodThreshold;
                    reader.Read(&lodThreshold, sizeof(float));
                    if (elementSize == 20 && (indexSize == 2 || indexSize == 4) &&
                        vertexCount > 0 && vertexCount < 10000000 && indexCount > 0 && indexCount < 30000000) {
                        isCompactFormat = true;
                    }
                }
            }

            if (!isCompactFormat) {
                elementSize = reader.Read<u32>();
                if (elementSize > 200) {
                    vertexCount = elementSize;
                    elementSize = firstVal;
                    materialIndex = -1;
                    indexCount = reader.Read<u32>();
                    elementsType = reader.Read<u32>();
                    reader.Skip(4); // primitiveTopology
                    indexSize = (vertexCount < (1 << 16)) ? 2 : 4;
                } else {
                    materialIndex = (s32)firstVal;
                    if (reader.Remaining() < 16) break;
                    vertexCount = reader.Read<u32>();
                    indexCount = reader.Read<u32>();
                    elementsType = reader.Read<u32>();
                    reader.Skip(4); // primitiveTopology
                    indexSize = (vertexCount < (1 << 16)) ? 2 : 4;
                }
            }

            // A9: bit 0x10 in elements_type flags the lightmap UV sidecar
            // section; strip it so downstream type handling sees the
            // canonical format (mirrors ContentTools lightmap_uv_flag).
            const bool hasLightmapUV = (elementsType & 0x10) != 0;
            // T4.2: bit 0x20 flags the card bake ("CDBK") section.
            const bool hasCardBake = (elementsType & 0x20) != 0;
            // T4.3: bit 0x40 = SDF data signed-distance encoding.
            const bool hasClusterDag = (elementsType & rhi::kClusterDagFlag) != 0;

            u32 positionSize = 12 * vertexCount;
            u32 elementBufferSize = elementSize * vertexCount;
            u32 indexBufferSize = indexSize * indexCount;

            size_t currentOffset = reader.GetOffset();
            u32 posPadding = 0;
            if (vertexCount > 0) {
                size_t endPos = currentOffset + positionSize;
                posPadding = (u32)(((endPos + 15) & ~15) - endPos);
            }
            u32 elemPadding = 0;
            if (elementBufferSize > 0) {
                size_t elemOff = currentOffset + positionSize + posPadding;
                elemPadding = (u32)(((elemOff + elementBufferSize + 15) & ~15) - (elemOff + elementBufferSize));
            }

            const u8* posPtr = static_cast<const u8*>(reader.GetCurrentPtr());
            const u8* elemPtr = posPtr + positionSize + posPadding;
            const u8* idxPtr = elemPtr + elementBufferSize + elemPadding;

            u32 totalSize = positionSize + posPadding + elementBufferSize + elemPadding + indexBufferSize;
            if (reader.Remaining() < totalSize) break;

            // Create and register RHIMeshAsset
            rhi::RHIMeshAsset meshAsset;
            meshAsset.lod_id = lod;
            meshAsset.material_idx = (materialIndex >= 0) ? materialIndex : 0;
            meshAsset.lod_threshold = thresholds[lod];
            meshAsset.index_size = indexSize;
            meshAsset.num_vertices = vertexCount;
            meshAsset.num_indices = indexCount;
            meshAsset.SetCookedElementsType(elementsType);
            meshAsset.position_buffer.resize(positionSize);
            memcpy(meshAsset.position_buffer.data(), posPtr, positionSize);
            meshAsset.element_buffer.resize(elementBufferSize);
            memcpy(meshAsset.element_buffer.data(), elemPtr, elementBufferSize);
            meshAsset.index_buffer.resize(indexBufferSize);
            memcpy(meshAsset.index_buffer.data(), idxPtr, indexBufferSize);

            reader.Skip(totalSize);

            // Skip meshlets + SDF (same as LoadRenderItemData)
            if (reader.Remaining() >= 8) {
                const u8* peekPtr = static_cast<const u8*>(reader.GetCurrentPtr());
                u32 meshletMagic = ReadPackedValue<u32>(peekPtr);
                if (meshletMagic == 0x4C48534D) {
                    reader.Skip(4);
                    u32 meshletCount = reader.Read<u32>();
                    if (meshletCount < 100000) {
                        meshAsset.meshlets.resize(meshletCount);
                        // Wire entries are 60 bytes (ContentTools mesh::meshlet);
                        // RHIMeshlet pads to 64 for GPU alignment — read field-wise.
                        for (u32 m = 0; m < meshletCount; ++m) {
                            rhi::RHIMeshlet& ml = meshAsset.meshlets[m];
                            ml.vertex_offset = reader.Read<u32>();
                            ml.triangle_offset = reader.Read<u32>();
                            ml.vertex_count = reader.Read<u32>();
                            ml.triangle_count = reader.Read<u32>();
                            reader.Read(&ml.cone_apex[0], sizeof(float) * 3);
                            reader.Read(&ml.cone_axis[0], sizeof(float) * 3);
                            reader.Read(&ml.cone_cutoff, sizeof(float));
                            reader.Read(&ml.center[0], sizeof(float) * 3);
                            reader.Read(&ml.radius, sizeof(float));
                            ml.padding = 0;
                        }
                        u32 mvCount = reader.Read<u32>();
                        if (mvCount > 0) { meshAsset.meshlet_vertices.resize(mvCount); reader.Read(meshAsset.meshlet_vertices.data(), mvCount * 4); }
                        u32 mtCount = reader.Read<u32>();
                        if (mtCount > 0) { meshAsset.meshlet_triangles.resize(mtCount); reader.Read(meshAsset.meshlet_triangles.data(), mtCount); }
                    }
                }
            }
            if (reader.Remaining() >= 8) {
                const u8* peekPtr = static_cast<const u8*>(reader.GetCurrentPtr());
                u32 sdfMagic = ReadPackedValue<u32>(peekPtr);
                if (sdfMagic == 0x20464453) {
                    reader.Skip(4);
                    reader.Read(meshAsset.sdf.resolution, 12);
                    reader.Read(meshAsset.sdf.bounds_min, 12);
                    reader.Read(meshAsset.sdf.bounds_max, 12);
                    u32 sdfSize = reader.Read<u32>();
                    if (sdfSize > 0 && sdfSize < 100000000) {
                        meshAsset.sdf.data.resize(sdfSize);
                        reader.Read(meshAsset.sdf.data.data(), sdfSize * 2);
                    }
                    if (reader.Remaining() >= 4) {
                        u32 voxSize = reader.Read<u32>();
                        if (voxSize > 0 && voxSize < 100000000) {
                            meshAsset.sdf.voxels.resize(voxSize);
                            reader.Read(meshAsset.sdf.voxels.data(), voxSize);
                        }
                    }
                    if (reader.Remaining() >= 4) {
                        u32 vfSize = reader.Read<u32>();
                        if (vfSize > 0 && vfSize < 100000000) {
                            meshAsset.sdf.vector_field.resize(vfSize);
                            reader.Read(meshAsset.sdf.vector_field.data(), vfSize * 2);
                        }
                    }
                }
            }

            // A9: lightmap UV sidecar section (flagged in the header; the
            // pipeline writer always emits MSHL+SDF before it). Full-coverage
            // invariant: uv_count == vertexCount.
            if (hasLightmapUV) {
                bool sidecarConsumed = false;
                if (reader.Remaining() >= 8) {
                    const u8* uvlmPeek = static_cast<const u8*>(reader.GetCurrentPtr());
                    u32 uvlmMagic = ReadPackedValue<u32>(uvlmPeek);
                    if (uvlmMagic == 0x4D4C5655) { // "UVLM"
                        reader.Skip(4);
                        u32 uvlmCount = reader.Read<u32>();
                        if (uvlmCount == vertexCount && reader.Remaining() >= uvlmCount * 8) {
                            meshAsset.lightmap_uv_buffer.resize((size_t)uvlmCount * 8);
                            reader.Read(meshAsset.lightmap_uv_buffer.data(), uvlmCount * 8);
                            sidecarConsumed = true;
                        }
                    }
                }
                if (!sidecarConsumed) {
                    PRIMAL_LOG_STREAM(Warn, "Scene") << "A9: flagged lightmap UV section missing/invalid for submesh '"
                              << meshName << "'; continuing without sidecar" << std::endl;
                }
            }

            // T4.2: card bake section — same peek-gate pattern as
            // the UVLM block above. v2 ("CDB2") prepends a version u32;
            // legacy "CDBK" sections have no version field.
            if (hasCardBake) {
                bool cardBakeConsumed = false;
                if (reader.Remaining() >= 8) {
                    const u8* cdbkPeek = static_cast<const u8*>(reader.GetCurrentPtr());
                    u32 cdbkMagic = ReadPackedValue<u32>(cdbkPeek);
                    if (cdbkMagic == 0x4B424443 || // "CDBK"
                        cdbkMagic == 0x32424443) { // "CDB2"
                        reader.Skip(4);
                        if (cdbkMagic == 0x32424443) reader.Skip(4);  // version
                        u32 cardCount = reader.Read<u32>();
                        const u32 cardBytes = cardCount * 32; // sizeof(RHICardBakeCard)
                        if (cardCount <= 4096 && reader.Remaining() >= cardBytes + 4) {
                            meshAsset.card_bake.cards.resize(cardCount);
                            reader.Read(meshAsset.card_bake.cards.data(),
                                        cardCount * sizeof(rhi::RHICardBakeCard));
                            u32 surfelCount = reader.Read<u32>();
                            const u32 surfelBytes = surfelCount * 32; // sizeof(RHICardBakeSurfel)
                            if (surfelCount <= (1u << 20) && reader.Remaining() >= surfelBytes) {
                                meshAsset.card_bake.surfels.resize(surfelCount);
                                reader.Read(meshAsset.card_bake.surfels.data(),
                                            surfelCount * sizeof(rhi::RHICardBakeSurfel));
                                             // [SC per-mesh 计划 P0 身份契约] 双摘要随解析固定。
                                            rhi::ComputeCardBakeDigests(meshAsset);
                                cardBakeConsumed = true;
                            }
                        }
                    }
                }
                if (!cardBakeConsumed) {
                    PRIMAL_LOG_STREAM(Warn, "Scene") << "T4.2: flagged card bake section missing/invalid for submesh '"
                              << meshName << "'; continuing without card bake" << std::endl;
                    meshAsset.card_bake.cards.clear();
                    meshAsset.card_bake.surfels.clear();
                }
            }

            if (hasClusterDag) ReadClusterDag(reader, meshAsset.cluster_dag, vertexCount);

            id::id_type meshId = content::register_mesh_asset(meshAsset);

            ImportedResources::MeshEntry entry;
            entry.mesh_content_id = meshId;
            entry.material_index = materialIndex;
            if (materialIndex >= 0 && (size_t)materialIndex < tempMaterials.size()) {
                entry.diffuse_path = tempMaterials[materialIndex].diffuse;
                entry.normal_path = tempMaterials[materialIndex].normal;
                entry.orm_path = tempMaterials[materialIndex].orm;
            }
            result.meshes.push_back(entry);
        }
    }

    PRIMAL_LOG_STREAM(Info, "Scene") << "[SceneDataAdapter::ImportResources] Imported " << result.meshes.size()
              << " mesh resources" << std::endl;
    return result;
}

// ============================================================================
// Pipeline format parser (asset-pipeline-phase1).
// Format:
//   [u32 scene_name_len][scene_name]
//   [u32 num_materials] × ([u32 nlen][name][u32 dlen][diffuse][u32 nlen][normal])
//   [u32 num_lods] × ([u32 lnen][lod_name][u32 mesh_count] × pack_mesh_data)
//
// pack_mesh_data format (same as Compact Format in old parser):
//   [u32 name_len][name][u32 lod_id][u32 mat_idx][u32 elem_size][u32 elem_type]
//   [u32 vert_count][u32 idx_size][u32 idx_count][f32 lod_threshold]
//   [pos_buffer][elem_buffer][idx_buffer]
//   [u32 magic_mshl][meshlets...]
//   [u32 magic_sdf][sdf data...]
// ============================================================================

utl::vector<SceneDataMeshInfo> SceneDataAdapter::LoadPipelineFormat(
    rhi::RHIDeviceBase* device, const void* data, u32 size, bool& cardBakeError, bool baseLodOnly,
    const std::shared_ptr<const rhi::DagPageFile>& file, ModelMapping* mapping) {

    utl::vector<SceneDataMeshInfo> result;
    cardBakeError = false;
    const bool batchOn = device && device->GetPlatform() == rhi::RHIPlatform::Vulkan &&
                         rhi::p2_upload::QueryFeatures().gRequested;
    PipelineBatchSession batchSession(device, batchOn, cardBakeError);
    PagedGeometryBatch geometry(device);
    bool staticPaged = false;
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN && defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    staticPaged = file && !batchOn && rhi::p2_geometry::CanStagePagedGeometry(device);
#endif
    auto rejectPipeline = [&]() {
        cardBakeError = true;
        for (auto& entry : result) DestroyUnpublishedMesh(device, entry);
        result.clear();
    };
    BlobReader reader(static_cast<const u8*>(data), size);

    // Helper lambdas for safe reading.
    auto readU32 = [&]() -> u32 {
        if (reader.Remaining() < 4) return 0xFFFFFFFF;
        return reader.Read<u32>();
    };
    auto readF32 = [&]() -> float {
        if (reader.Remaining() < 4) return 0.f;
        float v; reader.Read(&v, 4); return v;
    };
    auto readString = [&]() -> std::string {
        u32 len = readU32();
        if (len > 10000 || reader.Remaining() < len) return {};
        std::string s(reinterpret_cast<const char*>(reader.GetCurrentPtr()), len);
        reader.Skip(len);
        return s;
    };
    auto skipBytes = [&](u32 n) -> bool {
        if (reader.Remaining() < n) return false;
        reader.Skip(n);
        return true;
    };

    // 1. Scene name (an empty name is valid and is emitted by the rebuild tool).
    u32 sceneNameLen = readU32();
    if (sceneNameLen > 10000 || reader.Remaining() < sceneNameLen) return {};
    std::string sceneName(
        reinterpret_cast<const char*>(reader.GetCurrentPtr()), sceneNameLen);
    reader.Skip(sceneNameLen);

    // 2. Materials (3 fields each: name, diffuse, normal)
    u32 numMaterials = readU32();
    if (numMaterials > 10000) {
        PRIMAL_LOG_STREAM(Error, "Scene") << "[Pipeline] Invalid material count: " << numMaterials << std::endl;
        return {};
    }

    std::vector<content::ModelSurfaceMaterial> surfaces;
    if (!content::ReadModelSurfaceTrailer(data, size, numMaterials, surfaces)) {
        PRIMAL_LOG_STREAM(Error, "Scene") << "Invalid cooked surface material trailer";
        cardBakeError = true;
        return {};
    }
    struct MatInfo { std::string name, diffuse, normal; };
    utl::vector<MatInfo> materials(numMaterials);
    std::unordered_map<u32, s32> materialByNameHash;
    for (u32 i = 0; i < numMaterials; ++i) {
        materials[i].name = readString();
        materials[i].diffuse = readString();
        materials[i].normal = readString();
        u32 hash{};
        utl::MurmurHash3_x86_32(materials[i].name.data(), static_cast<int>(materials[i].name.size()), 123, &hash);
        if (!materialByNameHash.emplace(hash, static_cast<s32>(i)).second) materialByNameHash[hash] = -1;
    }

    // Create Material + MaterialInstance objects (mirrors old parser).
    utl::vector<std::shared_ptr<Material>> matObjs(numMaterials);
    utl::vector<std::shared_ptr<MaterialInstance>> matInsts(numMaterials);
    for (u32 i = 0; i < numMaterials; ++i) {
        auto mat = std::make_shared<Material>();
        auto matInst = std::make_shared<MaterialInstance>(mat.get());
        if (matInst->Initialize(device)) {
            matObjs[i] = mat;
            matInsts[i] = matInst;
        }
    }

    auto setMaterial = [&](SceneDataMeshInfo& info, s32 index) {
        if (index < 0 || size_t(index) >= materials.size()) return;
        info.materialIndex = index;
        info.materialInstance = matInsts[index];
        info.material = matObjs[index];
        if (!surfaces.empty()) info.surface = surfaces[index];
        info.diffuseTexturePath = materials[index].diffuse;
        info.normalTexturePath = materials[index].normal;

    };

    // 3. LOD groups
    u32 numLods = readU32();
    if (numLods > 100000 || numLods == 0) {
        PRIMAL_LOG_STREAM(Error, "Scene") << "[Pipeline] Invalid LOD group count: " << numLods
                  << " after " << numMaterials << " materials" << std::endl;
        return {};
    }

    constexpr u32 TARGET_VERTEX_STRIDE = 32;
    constexpr u32 TARGET_ELEMENT_SIZE = 20;
    u64 mappedBytes = 0, fileIndexBytes = 0, peakInterleaved = 0;
    u32 mappedMeshes = 0, pagedMeshes = 0;

    for (u32 lod = 0; lod < numLods; ++lod) {
        std::string lodName = readString();
        u32 meshCount = readU32();
        if (meshCount > 100000) {
            PRIMAL_LOG_STREAM(Error, "Scene") << "[Pipeline] Invalid mesh count: " << meshCount
                      << " at LOD group " << lod << std::endl;
            if (!result.empty() || pagedMeshes) rejectPipeline();
            return {};
        }

        for (u32 m = 0; m < meshCount; ++m) {
            if (reader.Remaining() < 4) {
                if (staticPaged && pagedMeshes) { rejectPipeline(); return {}; }
                break;
            }

            // --- pack_mesh_data (Compact Format) ---
            std::string meshName = readString();
            u32 lodId = readU32();
            const u32 materialKey = readU32();
            s32 matIdx = materialKey < numMaterials ? static_cast<s32>(materialKey) : -1;
            // OBJ and glTF importers may store the material-name hash in this field.
            if (matIdx < 0 && materialKey != u32_invalid_id) {
                if (auto it = materialByNameHash.find(materialKey); it != materialByNameHash.end())
                    matIdx = it->second;
            }
            u32 elemSize = readU32();
            u32 elemType = readU32();
            // A9: bit 0x10 flags the lightmap UV sidecar section; strip it so
            // canonical type handling is unaffected (ContentTools flag).
            const bool hasLightmapUV = (elemType & 0x10) != 0;
            // T4.2: bit 0x20 flags the card bake ("CDBK") section.
            const bool hasCardBake = (elemType & 0x20) != 0;
            // T4.3: bit 0x40 = SDF data signed-distance encoding. This loader
            // does not parse SDF sections — masked off for canonical type only.
            const bool hasSdfSigned = (elemType & 0x40) != 0;
            (void)hasSdfSigned;
            const bool hasClusterDag = (elemType & rhi::kClusterDagFlag) != 0;
            u32 vertCount = readU32();
            u32 idxSize = readU32();
            u32 idxCount = readU32();
            float lodThreshold = readF32();

            if (lod == 0 && m == 0) {
                PRIMAL_LOG_STREAM(Error, "Scene") << "[Pipeline] LOD " << lod << ": meshes=" << meshCount
                          << ", first=\"" << meshName << "\", verts=" << vertCount
                          << ", indices=" << idxCount << ", elemSize=" << elemSize
                          << std::endl;
            }

            // Validate
            if (vertCount == 0 || vertCount > 10000000 ||
                idxCount == 0 || idxCount > 30000000 ||
                (idxSize != 2 && idxSize != 4)) {
                PRIMAL_LOG_STREAM(Error, "Scene") << "[Pipeline] Bad mesh header at LOD " << lod
                          << " mesh " << m << std::endl;
                if (staticPaged && pagedMeshes) rejectPipeline();
                return result;
            }

            // Buffers
            const u32 posSize = 12 * vertCount;
            const u64 elemBufSize = u64(elemSize) * vertCount;
            const u32 idxBufSize = idxSize * idxCount;

            // SceneBlobWriter serializes all three buffers tightly packed.
            if (reader.Remaining() < posSize + elemBufSize + idxBufSize) {
                PRIMAL_LOG_STREAM(Error, "Scene") << "[Pipeline] Insufficient data for mesh buffers at LOD "
                          << lod << " mesh " << m << std::endl;
                if (staticPaged && pagedMeshes) rejectPipeline();
                return result;
            }

            const u8* posPtr = static_cast<const u8*>(reader.GetCurrentPtr());
            reader.Skip(posSize);
            const u8* elemPtr = static_cast<const u8*>(reader.GetCurrentPtr());
            reader.Skip(elemBufSize);
            const u8* idxPtr = static_cast<const u8*>(reader.GetCurrentPtr());
            reader.Skip(idxBufSize);

            // Skip meshlet data (MSHL magic + counts + data).
            u32 magicMshl = readU32();
            if (magicMshl == 0x4C48534D) { // "MSHL"
                u32 meshletCount = readU32();
                if (meshletCount > 0) skipBytes(meshletCount * 60); // ContentTools mesh::meshlet wire size
                u32 mvCount = readU32();
                if (mvCount > 0) skipBytes(mvCount * 4);
                u32 mtCount = readU32();
                if (mtCount > 0) skipBytes(mtCount); // u8 per triangle index
            }

            // SDF section. T4.3 资产激活：解析进 asset（此前只 skip——
            // pipeline 格式场景的 mesh 因此从不带 per-mesh SDF 纹理，
            // DDGI detail-SDF 槽位无米下锅）。有符号编码由 header 的
            // sdf_signed_flag (0x40) 驱动（hasSdfSigned）。
            u32 sdfRes[3] = {0, 0, 0};
            f32 sdfBoundsMin[3] = {0.f, 0.f, 0.f};
            f32 sdfBoundsMax[3] = {0.f, 0.f, 0.f};
            utl::vector<u16> sdfData;
            utl::vector<u8> sdfVoxels;
            utl::vector<u16> sdfVectorField;
            u32 magicSdf = readU32();
            if (magicSdf == 0x20464453) { // "SDF "
                reader.Read(sdfRes, sizeof(u32) * 3);
                reader.Read(sdfBoundsMin, sizeof(f32) * 3);
                reader.Read(sdfBoundsMax, sizeof(f32) * 3);
                u32 sdfSize = readU32();
                if (sdfSize > 0 && sdfSize < 100000000) {
                    sdfData.resize(sdfSize);
                    reader.Read(sdfData.data(), (size_t)sdfSize * 2);
                }
                u32 voxSize = readU32();
                if (voxSize > 0 && voxSize < 100000000) {
                    sdfVoxels.resize(voxSize);
                    reader.Read(sdfVoxels.data(), voxSize);
                }
                u32 vfSize = readU32();
                if (vfSize > 0 && vfSize < 100000000) {
                    sdfVectorField.resize(vfSize);
                    reader.Read(sdfVectorField.data(), (size_t)vfSize * 2);
                }
            }

            // A9: lightmap UV sidecar (flagged in the header; the pipeline
            // writer always emits MSHL+SDF before it). Full-coverage
            // invariant: uv_count == vertCount.
            utl::vector<u8> lightmapUVs;
            if (hasLightmapUV) {
                u32 magicUvlm = readU32();
                if (magicUvlm == 0x4D4C5655) { // "UVLM"
                    u32 uvlmCount = readU32();
                    if (uvlmCount == vertCount && reader.Remaining() >= uvlmCount * 8) {
                        lightmapUVs.resize((size_t)uvlmCount * 8);
                        reader.Read(lightmapUVs.data(), uvlmCount * 8);
                    }
                }
                if (lightmapUVs.empty()) {
                    PRIMAL_LOG_STREAM(Warn, "Scene") << "[Pipeline] flagged lightmap UV section missing/invalid for \""
                              << meshName << "\"; continuing without sidecar" << std::endl;
                }
            }

            // CDBK is legacy v1. CDB2 has an explicit supported version 2.
            // A flagged malformed section invalidates the whole pipeline load:
            // continuing would interpret its payload as the following mesh.
            utl::vector<rhi::RHICardBakeCard> bakedCards;
            utl::vector<rhi::RHICardBakeSurfel> bakedSurfels;
            if (hasCardBake) {
                bool cardBakeConsumed = false;
                if (reader.Remaining() >= sizeof(u32)) {
                    const u32 magic=reader.Read<u32>();
                    bool versionOK=magic==0x4B424443u; // CDBK
                    if (magic==0x32424443u && reader.Remaining()>=sizeof(u32))
                        versionOK=reader.Read<u32>()==2u; // CDB2 v2 only
                    if (versionOK && reader.Remaining()>=sizeof(u32)) {
                        const u32 count=reader.Read<u32>();
                        const size_t bytes=count<=4096 ? size_t(count)*sizeof(rhi::RHICardBakeCard) : 0;
                        if (count<=4096 && reader.Remaining()>=bytes && reader.Remaining()-bytes>=sizeof(u32)) {
                            bakedCards.resize(count);
                            if(bytes)reader.Read(bakedCards.data(),bytes);
                            const u32 surfelCount=reader.Read<u32>();
                            const size_t surfelBytes=surfelCount<=(1u<<20) ? size_t(surfelCount)*sizeof(rhi::RHICardBakeSurfel) : 0;
                            if(surfelCount<=(1u<<20) && reader.Remaining()>=surfelBytes) {
                                bakedSurfels.resize(surfelCount);
                                if(surfelBytes)reader.Read(bakedSurfels.data(),surfelBytes);
                                cardBakeConsumed=true;
                            }
                        }
                    }
                }
                if (!cardBakeConsumed) {
                    PRIMAL_LOG_STREAM(Error, "Scene") << "[Pipeline] flagged card bake section missing/invalid for \""
                              << meshName << "\"; rejecting entire pipeline load" << std::endl;
                    rejectPipeline();
                    return {};
                }
            }

            rhi::RHIClusterDagData parsedClusterDag;
            if (hasClusterDag && !ReadClusterDag(reader, parsedClusterDag, vertCount, file) && file) {
                rejectPipeline();
                return {};
            }

            if (baseLodOnly && lodId != 0 && lodId != u32_invalid_id) continue;
            // Register mesh asset (for SDF/meshlet debug support).
            // RHIGpuMesh also reads resolution and bounds for meshes without
            // an SDF. Keep the empty-field sentinel identical on both paths.
            rhi::RHIMeshAsset meshAsset{};
            meshAsset.lod_id = lodId;
            meshAsset.material_idx = (matIdx >= 0) ? matIdx : 0;
            meshAsset.lod_threshold = lodThreshold;
            meshAsset.index_size = idxSize;
            meshAsset.num_vertices = vertCount;
            meshAsset.num_indices = idxCount;
            meshAsset.SetCookedElementsType(elemType);
            meshAsset.card_bake.cards = std::move(bakedCards);
            meshAsset.card_bake.surfels = std::move(bakedSurfels);
            meshAsset.cluster_dag = std::move(parsedClusterDag);
            meshAsset.lightmap_uv_buffer = std::move(lightmapUVs);
            // T4.3: activate per-mesh SDF (upload happens in RHIGpuMesh).
            if (!sdfData.empty()) {
                memcpy(meshAsset.sdf.resolution, sdfRes, sizeof(sdfRes));
                memcpy(meshAsset.sdf.bounds_min, sdfBoundsMin, sizeof(sdfBoundsMin));
                memcpy(meshAsset.sdf.bounds_max, sdfBoundsMax, sizeof(sdfBoundsMax));
                meshAsset.sdf.data = std::move(sdfData);
                meshAsset.sdf.voxels = std::move(sdfVoxels);
                meshAsset.sdf.vector_field = std::move(sdfVectorField);
                meshAsset.sdf.signed_encoding = hasSdfSigned ? u8(1) : u8(0);
            }

            const size_t vertexBytes = size_t(vertCount) * TARGET_VERTEX_STRIDE;
            const size_t transferBytes = vertexBytes + PagedGeometryBatch::IndexTransferSize(idxBufSize);
            const bool candidate = staticPaged && transferBytes <= PagedGeometryBatch::Window;
            SetGeometrySource(meshAsset, file, data, posPtr, posSize, elemPtr, static_cast<std::size_t>(elemBufSize), elemSize,
                              idxPtr, idxBufSize, candidate);
            const bool paged = bool(meshAsset.vertex_pages);
            const bool stage = candidate && paged;
            if (!geometry.Empty() && (!stage || !geometry.Fits(transferBytes))) {
                if (!geometry.Flush(result)) { rejectPipeline(); return {}; }
#if defined(__APPLE__) || defined(__linux__)
                if (mapping) mapping->Consume(size_t(posPtr - static_cast<const u8*>(data)));
#endif
            }
            if (paged) {
                fileIndexBytes += idxBufSize;
                ++pagedMeshes;
            }
            SceneDataMeshInfo info{};
            info.lodId = lodId;
            info.lodThreshold = lodThreshold;
            info.hasTangentFrame = meshAsset.has_tangent_frame;
            info.name = meshName;
            setMaterial(info, matIdx);
            if (stage) {
                peakInterleaved = std::max(peakInterleaved, u64(PagedGeometryBatch::Window));
                geometry.Add(std::move(info), std::move(meshAsset), posPtr, elemPtr, idxPtr, elemSize);
                continue;
            }
            geometry.ReleaseWindow();
            // [SC per-mesh 计划 P0 身份契约] 全部缓冲就绪后固定双摘要。
            rhi::ComputeCardBakeDigests(meshAsset);
            id::id_type meshEntityId = content::register_mesh_asset(meshAsset);

            RenderMesh* mesh = new RenderMesh();
            rhi::DataIndexType idxType = (idxSize == 2)
                ? rhi::DataIndexType::UInt16 : rhi::DataIndexType::UInt32;

            // Keep direct writes for Metal and when the staging ring is
            // unavailable. Oversized staged meshes use the regular static path.
            bool created = false;
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
            if (paged && !batchOn && !staticPaged) {
                created = mesh->CreateMapped(device, meshEntityId, posPtr, elemPtr, elemSize,
                                             vertCount, idxPtr, idxCount, idxType);
                if (created) {
                    mappedBytes += u64(vertCount) * TARGET_VERTEX_STRIDE;
                    ++mappedMeshes;
                }
            }
#endif
            utl::vector<u8> interleaved;
            if (!created) {
                interleaved.resize(vertexBytes, 0);
                u8* packed = interleaved.data();
                peakInterleaved = std::max(peakInterleaved, u64(vertexBytes));
                for (u32 v = 0; v < vertCount; ++v) {
                    u8* dst = packed + v * TARGET_VERTEX_STRIDE;
                    memcpy(dst, posPtr + v * 12, 12);
                    if (elemSize > 0) {
                        const u8* srcElem = elemPtr + v * elemSize;
                        if (elemSize >= 24) {
                            // macOS C++ layout: packed normal/tangent bytes (12),
                            // 4 bytes of alignment padding, then float2 UV (8).
                            memcpy(dst + 12, srcElem, 12);
                            memcpy(dst + 24, srcElem + 16, 8);
                        } else {
                            u32 copySize = std::min(elemSize, TARGET_ELEMENT_SIZE);
                            memcpy(dst + 12, srcElem, copySize);
                        }
                    }
                }
                created = batchOn
                    ? mesh->CreateUnpublished(device, meshEntityId, packed, vertCount,
                                              TARGET_VERTEX_STRIDE, idxPtr, idxCount, idxType)
                    : mesh->Create(device, meshEntityId, packed, vertCount,
                                   TARGET_VERTEX_STRIDE, idxPtr, idxCount, idxType);
            }
            if (created) {
                info.mesh = mesh;
                info.meshEntityId = meshEntityId;
                info.ownsMeshContentResource = true;
                if (batchOn) {
                    const u64 payload = static_cast<u64>(vertCount) * TARGET_VERTEX_STRIDE;
                    u64 capacity = 0;
                    if (!device->GetBufferByteSize(mesh->GetVertexBuffer(), capacity) || capacity < payload) {
                        capacity = (payload + 255ull) & ~255ull;
                    }
                    batchSession.Add(std::move(info), interleaved.data(), payload, capacity);
                } else {
                    result.push_back(info);
                }
            } else {
                PRIMAL_LOG_STREAM(Error, "Scene") << "[Pipeline] Failed to create RenderMesh for \""
                          << meshName << "\"" << std::endl;
                delete mesh;
                content::destroy_resource(meshEntityId, content::asset_type::mesh, content::GraphicsAPI::RHI);
                if (batchOn || (staticPaged && pagedMeshes)) {
                    rejectPipeline();
                    return {};
                }
            }
#if defined(__APPLE__) || defined(__linux__)
            if (paged && mapping) mapping->Consume(reader.GetOffset());
#endif
        }
    }

    if (!geometry.Flush(result)) { rejectPipeline(); return {}; }
#if defined(__APPLE__) || defined(__linux__)
    if (geometry.meshes && mapping) mapping->Consume(reader.GetOffset());
#endif
    if (batchOn && !batchSession.Commit(result)) return {};
    if (pagedMeshes && std::getenv("PRIMAL_DAG_STREAM_STATS"))
        PRIMAL_LOG_STREAM(Info, "Scene") << "[DagMeshLoad] paged=" << pagedMeshes << " mapped=" << mappedMeshes
            << " mapped_vertex_bytes=" << mappedBytes << " file_index_bytes=" << fileIndexBytes
            << " static_meshes=" << geometry.meshes << " batches=" << geometry.batches
            << " peak_interleaved_bytes=" << peakInterleaved
#if defined(__APPLE__) || defined(__linux__)
            << " unmapped_bytes=" << (mapping ? mapping->released : 0)
#endif
            << std::endl;
    return result;
}

} // namespace prism::graphics
