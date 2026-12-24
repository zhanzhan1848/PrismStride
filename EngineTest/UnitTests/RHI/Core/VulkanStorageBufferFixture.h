#pragma once
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include <fstream>
#include <stdexcept>
#include <vector>
namespace prism::graphics::rhi::test_storage {
inline void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
struct GPU {
    GPU(const GPU&) = delete;
    GPU& operator=(const GPU&) = delete;
    RHIDeviceBase* base=nullptr;
    std::vector<ResourceHandle> buffers;
    ShaderHandle shader=handles::INVALID_SHADER;
    DescriptorSetLayoutHandle layout=handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    PipelineLayoutHandle pl=handles::INVALID_PIPELINE_LAYOUT;
    DescriptorSetHandle ds=handles::INVALID_DESCRIPTOR_SET;
    PipelineHandle pipe=handles::INVALID_PIPELINE;
    GPU() {
        DeviceDesc d{}; d.platform=RHIPlatform::Vulkan; d.enableValidation=true; d.enableDebug=true;
        base=CreateRHIDevice(d); check(base!=nullptr,"Vulkan device init");
    }
    ~GPU() {
        if(!base) return;
        if(ds!=handles::INVALID_DESCRIPTOR_SET) base->DestroyDescriptorSet(ds);
        if(pipe!=handles::INVALID_PIPELINE) base->DestroyPipeline(pipe);
        if(pl!=handles::INVALID_PIPELINE_LAYOUT) base->DestroyPipelineLayout(pl);
        if(layout!=handles::INVALID_DESCRIPTOR_SET_LAYOUT) base->DestroyDescriptorSetLayout(layout);
        if(shader!=handles::INVALID_SHADER) base->DestroyShader(shader);
        for(auto b:buffers) base->DestroyBuffer(b);
        DestroyRHIDevice(base);
    }
    ResourceHandle buffer(size_t bytes,BufferType type,GPUMemoryUsage usage,const void* data=nullptr) {
        BufferDesc b{}; b.size=bytes;b.type=type;b.memoryUsage=usage;b.name="VulkanStorageBufferTest";
        auto h=base->CreateBuffer(b);check(h!=handles::INVALID_RESOURCE,"CreateBuffer");buffers.push_back(h);
        if(data) check(base->UpdateBufferData(h,data,bytes,0),"Upload test buffer");
        return h;
    }
    void pipeline(const char* path,const char* entry,const std::vector<DescriptorType>& types,
                  const std::vector<DescriptorBufferInfo>& infos) {
        std::ifstream f(path,std::ios::binary|std::ios::ate);check(bool(f),"Open private test SPV");
        const auto size=f.tellg();check(size>0,"Nonempty SPV");std::vector<u8> bytes(static_cast<size_t>(size));
        f.seekg(0);f.read(reinterpret_cast<char*>(bytes.data()),size);check(bool(f),"Read complete SPV");
        shader=base->CreateShader(bytes.data(),bytes.size(),ShaderStage::Compute,entry);
        check(shader!=handles::INVALID_SHADER,"CreateShader");
        std::vector<DescriptorSetLayoutBinding> bindings(types.size());
        for(u32 i=0;i<types.size();++i) bindings[i]={i,types[i],1,ShaderStage::Compute,nullptr};
        DescriptorSetLayoutDesc ld{};ld.bindingCount=bindings.size();ld.bindings=bindings.data();
        layout=base->CreateDescriptorSetLayout(ld);check(layout!=handles::INVALID_DESCRIPTOR_SET_LAYOUT,"Create layout");
        PipelineLayoutDesc pd{};pd.setLayoutCount=1;pd.setLayouts=&layout;
        pl=base->CreatePipelineLayout(pd);check(pl!=handles::INVALID_PIPELINE_LAYOUT,"Create pipeline layout");
        DescriptorSetDesc sd{};sd.layout=layout;ds=base->CreateDescriptorSet(sd);
        check(ds!=handles::INVALID_DESCRIPTOR_SET,"Create descriptor set");
        std::vector<WriteDescriptorSet> writes(types.size());
        for(u32 i=0;i<types.size();++i) writes[i]={ds,i,0,1,types[i],nullptr,&infos[i]};
        base->UpdateDescriptorSets(writes.size(),writes.data());
        ComputePipelineDesc cd{};cd.computeShader=shader;cd.layout=pl;
        pipe=base->CreateComputePipeline(cd);check(pipe!=handles::INVALID_PIPELINE,"Create compute pipeline");
    }
    std::vector<u8> run(ResourceHandle output,size_t bytes,u32 groupsX,u32 groupsY=1) {
        auto rb=buffer(bytes,BufferType::Raw,GPUMemoryUsage::Readback);
        auto cmd=base->CreateCommandBuffer(CommandQueueType::Compute);
        auto* c=GetCommandBuffer(cmd);check(c!=nullptr,"Get command buffer");
        check(c->Reset()&&c->Begin(),"Begin command buffer");
        c->MemoryBarrier(PipelineStage::Host,PipelineStage::ComputeShader,AccessFlag::HostWrite,
                         AccessFlag::ShaderRead|AccessFlag::UniformRead);
        c->BindComputePipeline(pipe);c->BindDescriptorSets(PipelineBindPoint::Compute,pl,0,1,&ds,0,nullptr);
        c->Dispatch(groupsX,groupsY,1);
        c->MemoryBarrier(PipelineStage::ComputeShader,PipelineStage::Transfer,AccessFlag::ShaderWrite,AccessFlag::TransferRead);
        c->CopyBuffer(output,rb,0,0,bytes);
        c->MemoryBarrier(PipelineStage::Transfer,PipelineStage::Host,AccessFlag::TransferWrite,AccessFlag::HostRead);
        check(c->End()&&c->Submit(0)&&c->WaitForCompletion(),"Complete GPU dispatch");base->DestroyCommandBuffer(cmd);
        auto* data=static_cast<const u8*>(base->MapBuffer(rb,0,bytes));check(data!=nullptr,"Map readback");
        std::vector<u8> result(data,data+bytes);base->UnmapBuffer(rb);return result;
    }
};
}
