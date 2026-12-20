#include "VulkanContent.h"
#include "VulkanHelpers.h"
#include "VulkanResources.h"
#include "VulkanCore.h"
#include "VulkanTexture.h"
#include "Components/Transform.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"  // third_party/stb submodule
#include "Utilities/FreeList.h"
#include <iostream>
#include <unordered_map>
#include <array>

#include "VulkanData.h"
#include "VulkanLight.h"
#include "Shaders/ShaderTypes.h"
#include "Utilities/IOStream.h"
#include "VulkanCompute.h"
#include "Shaders/ShaderTypes.h"
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::vulkan
{
	namespace
	{
		std::string GetFileExt(std::string &strFile, int isLower = 0)
		{
			std::string::size_type pos = strFile.rfind('.');
			std::string strExt = strFile.substr(pos == std::string::npos ? strFile.length() : pos + 1);
			return strExt;
		}
	} // anonymous namespace

	namespace textures
	{
		namespace
		{
			// ����freelist�洢������ͼƬ��ԭʼID
			utl::free_list<textures::vulkan_texture_2d>			textures;

			std::mutex											texture_mutex;
		} // anonymous namespace

		vulkan_texture_2d::vulkan_texture_2d(std::string path)
		{
			loadTexture(path);
		}

		vulkan_texture_2d::vulkan_texture_2d(vulkan_texture tex)
		{
			_texture = tex;
		}

		vulkan_texture_2d::vulkan_texture_2d(VkImageCreateInfo img_info, VkImageViewCreateInfo view_info)
		{
			VkResult result{ VK_SUCCESS };
			VkCall(result = vkCreateImage(core::logical_device(), &img_info, nullptr, &_texture.image), "Failed to create image...");

			view_info.image = _texture.image;
			VkCall(result = vkCreateImageView(core::logical_device(), &view_info, nullptr, &_texture.view), "Failed to create image view...");
		}

		vulkan_texture_2d::vulkan_texture_2d(VkImageCreateInfo img_info, VkImageViewCreateInfo view_info, VkSamplerCreateInfo sampler_info)
		{
			VkResult result{ VK_SUCCESS };
			VkCall(result = vkCreateImage(core::logical_device(), &img_info, nullptr, &_texture.image), "Failed to create image...");

			view_info.image = _texture.image;
			VkCall(result = vkCreateImageView(core::logical_device(), &view_info, nullptr, &_texture.view), "Failed to create image view...");

			VkCall(result = vkCreateSampler(core::logical_device(), &sampler_info, nullptr, &_texture.sampler), "Failed to create sampler...");
		}

		vulkan_texture_2d::~vulkan_texture_2d()
		{
			vkDestroySampler(core::logical_device(), _texture.sampler, nullptr);
			destroy_image(core::logical_device(), &_texture);
		}

		void vulkan_texture_2d::loadTexture(std::string path)
		{
			int texWidth, texHeight, texChannels;
			void* pixels;

			if (GetFileExt(path) == "jpg" || GetFileExt(path) == "png")
			{
				pixels = stbi_load(path.c_str(), &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);
			}
			else if (GetFileExt(path) == "tga")
			{
				FILE *f = stbi__fopen(path.c_str(), "rb");
				if (!f) return;
				stbi__context context;
				stbi__start_file(&context, f);
				stbi__result_info result;
				pixels = stbi__tga_load(&context, &texWidth, &texHeight, &texChannels, 4, &result);
				fclose(f);
			}
			else
			{
				return;
			}
			
			VkDeviceSize imageSize = 0;
			VkFormat imageFormat = VK_FORMAT_UNDEFINED;

			switch (texChannels)
			{
			case 1:
			{
				imageSize = texWidth * texHeight;
				imageFormat = VK_FORMAT_R8_SRGB;
			}	break;
			case 2:
			{
				imageSize = texWidth * texHeight * 2;
				imageFormat = VK_FORMAT_R8G8_SRGB;
			}	break;
			case 3:
			{
				imageSize = texWidth * texHeight * 4;
				imageFormat = VK_FORMAT_R8G8B8A8_SRGB;
			}	break;
			case 4:
			{
				imageSize = texWidth * texHeight * 4;
				imageFormat = VK_FORMAT_R8G8B8A8_SRGB;
			}	break;
			default:
				throw std::runtime_error("The texture do not support...");
				break;
			}

			if (!pixels) throw std::runtime_error("Failed to load texture data...");

			_texture.format = imageFormat;

			VkBuffer stagingBuffer;
			VkDeviceMemory stagingMemory;
			createBuffer(core::logical_device(), imageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, stagingBuffer, stagingMemory);
			//vkBindBufferMemory(core::logical_device(), staging.buffer, staging.memory, 0);

			void* data;
			vkMapMemory(core::logical_device(), stagingMemory, 0, imageSize, 0, &data);
			memcpy(data, pixels, static_cast<size_t>(imageSize));
			vkUnmapMemory(core::logical_device(), stagingMemory);

			stbi_image_free(pixels);

			image_init_info image_info{};
			image_info.image_type = VK_IMAGE_TYPE_2D;
			image_info.width = texWidth;
			image_info.height = texHeight;
			image_info.format = imageFormat;
			image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
			image_info.usage_flags = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
			image_info.memory_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
			image_info.create_view = true;
			image_info.view_aspect_flags = VK_IMAGE_ASPECT_COLOR_BIT;

			create_image(core::logical_device(), &image_info, _texture);
			transitionImageLayout(core::logical_device(), core::graphics_family_queue_index(), core::get_current_command_pool(), _texture.image, imageFormat, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
			copyBufferToImage(core::logical_device(), core::graphics_family_queue_index(), core::get_current_command_pool(), stagingBuffer, _texture.image, static_cast<u32>(texWidth), static_cast<u32>(texHeight));
			transitionImageLayout(core::logical_device(), core::graphics_family_queue_index(), core::get_current_command_pool(), _texture.image, imageFormat, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

			vkDestroyBuffer(core::logical_device(), stagingBuffer, nullptr);
			vkFreeMemory(core::logical_device(), stagingMemory, nullptr);

			VkSamplerCreateInfo samplerInfo;
			samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
			samplerInfo.pNext = nullptr;
			samplerInfo.flags = /*VK_SAMPLER_CREATE_SUBSAMPLED_BIT_EXT | */VK_SAMPLER_CREATE_SUBSAMPLED_COARSE_RECONSTRUCTION_BIT_EXT;
			samplerInfo.magFilter = VK_FILTER_LINEAR;
			samplerInfo.minFilter = VK_FILTER_LINEAR;
			samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
			samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
			samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
			samplerInfo.mipLodBias = 0.0f;
			samplerInfo.minLod = 0.0f;
			samplerInfo.maxLod = 0.0f;
			samplerInfo.anisotropyEnable = VK_TRUE;
			samplerInfo.maxAnisotropy = core::get_physical_properties().limits.maxSamplerAnisotropy;
			samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
			samplerInfo.unnormalizedCoordinates = VK_FALSE;
			samplerInfo.compareEnable = VK_FALSE;
			samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
			samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;

			VkResult result{ VK_SUCCESS };
			VkCall(result = vkCreateSampler(core::logical_device(), &samplerInfo, nullptr, &_texture.sampler), "Failed to create texture sampler...");
		}

		void vulkan_texture_2d::create_sampler(VkSamplerCreateInfo info)
		{
			VkResult result{ VK_SUCCESS };
			VkCall(result = vkCreateSampler(core::logical_device(), &info, nullptr, &_texture.sampler), "Failed to create sampler ....");
		}

		/// <summary>
		// ! ����ͼƬԭʼID
		/// </summary>
		/// <param name="path"></param>
		/// <returns></returns>
		id::id_type add(std::string path)
		{
			return textures.add(path);
		}

		id::id_type add(vulkan_texture tex)
		{
			return textures.add(tex);
		}

		id::id_type add(VkImageCreateInfo img_info, VkImageViewCreateInfo view_info)
		{
			return textures.add(img_info, view_info);
		}

		id::id_type add(VkImageCreateInfo img_info, VkImageViewCreateInfo view_info, VkSamplerCreateInfo sampler_info)
		{
			return textures.add(img_info, view_info, sampler_info);
		}

		/// <summary>
		// �� ɾ��ͼƬԭʼID
		///	1�� ִ�й���������material���remove_texture ����
		///   2�� ִ��ɾ��ͼƬԭʼID�Ĳ���
		/// </summary>
		/// <param name="id"></param>
		void remove(id::id_type id)
		{
			std::lock_guard lock{ texture_mutex };
			assert(id::is_valid(id));
			textures.remove(id);
		}

		vulkan_texture_2d& get_texture(id::id_type id)
		{
			std::lock_guard lock{ texture_mutex };
			assert(id::is_valid(id));
			return textures[id];
		}
	} // primai::graphics::vulkan::texture

	namespace materials
	{
		namespace
		{
			utl::free_list<vulkan_material>		materials;
			std::mutex							material_mutex;

			utl::free_list<textures::vulkan_texture_2d>			material_textures;
			utl::free_list<shaders::vulkan_shader>				material_shaders;
		} // anonymous namespace

		vulkan_material::~vulkan_material()
		{
			this->_texture_count = 0;
			/*free(this->_texture_ids);
			this->_texture_ids = nullptr;*/
			this->_texture_ids.clear();
			this->_shader_ids.clear();
		}

		/// <summary>
		///  ��һ��material�ڵ�ͼƬ��ID��2������ɣ���һ������ͼƬ��ԭʼID���ڶ���������material�ڵ�copy_id
		///   material�ڵ�ID��ԭʼID��Ϊͷ16λ��copy_id��Ϊ��16λ
		/// </summary>
		/// <param name="path"></param>
		void vulkan_material::add_texture(std::string path)
		{
			auto texture_id = textures::add(path);
			auto texture = textures::get_texture(texture_id);
			auto copy_id = material_textures.add(texture);
			_texture_ids.emplace_back(copy_id); // (texture_id << 16) | 
			_texture_count++;
		}

		void vulkan_material::add_texture(id::id_type texture_id)
		{
			//auto copy_id = material_textures.add(textures::get_texture(texture_id));
			_texture_ids.emplace_back(texture_id); // (texture_id << 16) |
			_texture_count++;
		}

		/// <summary>
		/// 
		/// </summary>
		/// <param name="id">��IDӦΪmaterial�ڵ���Ϻ��ID</param>
		void vulkan_material::remove_texture(id::id_type id)
		{
			if (_texture_ids.size() < 2) _texture_ids.clear();
			else _texture_ids.erase(id);
			material_textures.remove((id));
			_texture_count--;
		}

		void vulkan_material::add_shader(std::string path, shader_type::type type)
		{
			assert(type < shader_type::count);
			if (type > shader_type::count)
			{
				PRIMAL_LOG_STREAM(Error, "RHI") << "Type is error" << std::endl;
				return;
			}

			auto shader_id = shaders::add(path, type);
			auto shader = shaders::get_shader(shader_id);
			auto copy_id = material_shaders.add(shader);
			_shader_ids.at(type) = (shader_id << 16) | copy_id;
		}

		void vulkan_material::remove_shader(id::id_type id, shader_type::type type)
		{
			if (id != _shader_ids.at(type)) PRIMAL_LOG_STREAM(Error, "RHI") << "Shader id  error!" << std::endl;
			material_shaders.remove(id & 0xFFFF);
			_shader_ids.at(type) = id::invalid_id;
		}

		id::id_type add(material_init_info info)
		{
			vulkan_material m(info);
			std::lock_guard lock{ material_mutex };
			return materials.add(std::move(m));
		}

		void remove(id::id_type id)
		{
			std::lock_guard lock{ material_mutex };
			assert(id::is_valid(id));
			materials.remove(id);
		}

		vulkan_material& get_material(id::id_type id)
		{
			return materials[id];
		}
	} // primai::graphics::vulkan::material

	namespace submesh
	{
		namespace 
		{
			struct vulkan_submesh_buffer
			{
				id::id_type					positions_buffer;
				id::id_type					elements_buffer;
				id::id_type					indices_buffer;
			};

			utl::free_list<vulkan_submesh_buffer>					_submeshes;

			utl::free_list<vulkan_model>							_models;
		} // anonymous namespace

		vulkan_model::vulkan_model(const void* const data)
		{
			utl::vector<geometry_config>* geos{ (utl::vector<geometry_config>*)data };

			for (u32 i{ 0 }; i < geos->size(); ++i)
			{
				for (u32 j{ 0 }; j < (*geos)[i].vertex_count; ++j)
				{
					_vertices.emplace_back((*geos)[i].vertices[j]);
				}
				for (u32 k{ 0 }; k < (*geos)[i].index_count; ++k)
				{
					_indices.emplace_back((*geos)[i].indices[k]);
				}
			}

			create_vertex_buffer();
			create_index_buffer();
		}

		vulkan_model::~vulkan_model()
		{
			if (_vertices.data() == nullptr && _indices.data() == nullptr) return;
			data::remove_data(data::engine_vulkan_data::vulkan_buffer, _vertexBuffer_id);
			data::remove_data(data::engine_vulkan_data::vulkan_buffer, _indexBuffer_id);

			_vertices.clear();
			_indices.clear();
		}

		void vulkan_model::create_model_buffer()
		{
			create_vertex_buffer();
			create_index_buffer();
		}

		void vulkan_model::create_vertex_buffer()
		{
			VkDeviceSize bufferSize = sizeof(Vertex) * _vertices.size();

			auto flags = data::vulkan_buffer::static_vertex_buffer;

			_vertexBuffer_id = data::create_data(data::engine_vulkan_data::vulkan_buffer, (void*)(&flags), bufferSize);

			data::get_data<data::vulkan_buffer>(_vertexBuffer_id).update((void*)(_vertices.data()), bufferSize);

			data::get_data<data::vulkan_buffer>(_vertexBuffer_id).convert_to_local_device_buffer();
		}

		void vulkan_model::create_index_buffer() {
			VkDeviceSize bufferSize = sizeof(u32) * _indices.size();

			auto flags = data::vulkan_buffer::static_index_buffer;

			_indexBuffer_id = data::create_data(data::engine_vulkan_data::vulkan_buffer, (void*)(&flags), bufferSize);

			data::get_data<data::vulkan_buffer>(_indexBuffer_id).update((void*)(_indices.data()), bufferSize);

			data::get_data<data::vulkan_buffer>(_indexBuffer_id).convert_to_local_device_buffer();
		}

		void vulkan_instance_model::create_instance_buffer()
		{
			auto flags = data::vulkan_buffer::static_uniform_buffer;
			_modelMatrx_id = data::create_data(data::engine_vulkan_data::vulkan_buffer, (void*)(&flags), sizeof(model_data));
		}

		void vulkan_instance_model::update_model_data(bool isReflect)
		{
			_modelData.is_reflect = isReflect;
			data::get_data<data::vulkan_buffer>(_modelMatrx_id).update((void*)(&_modelData), sizeof(model_data));

			data::get_data<data::vulkan_buffer>(_modelMatrx_id).convert_to_local_device_buffer();
		}

		vulkan_instance_model::vulkan_instance_model(id::id_type model_id) : _model{ get_model(model_id)}
		{
			_model.create_model_buffer();
			create_instance_buffer();
		}

		vulkan_instance_model::vulkan_instance_model(game_entity::entity entity, id::id_type model_id) : _model{ get_model(model_id) }, _id{ entity.get_id() }
		{
			_model.create_model_buffer();
			math::v3 scale = entity.scale();
			math::v4 rotation = entity.rotation();
			math::v3 transform = entity.position();
			DirectX::XMMATRIX modelMatrix = DirectX::XMMatrixAffineTransformation(
				DirectX::XMLoadFloat3(&scale),
				{ 0.f, 0.f, 0.f, 1.f },
				DirectX::XMLoadFloat4(&rotation),
				DirectX::XMLoadFloat3(&transform));
			DirectX::XMStoreFloat4x4(&_modelData.model_matrix, modelMatrix);
			_modelData.is_reflect = 0;
			create_instance_buffer();
		}

		vulkan_instance_model::~vulkan_instance_model()
		{
			vkDeviceWaitIdle(core::logical_device());

			data::remove_data(data::engine_vulkan_data::vulkan_pipeline, _pipeline_id);
			data::remove_data(data::engine_vulkan_data::vulkan_descriptor_sets, _descriptorSet_id);

			for (auto texture_id : materials::get_material(_material_id).getTextureIDS())
			{
				//textures::get_texture(texture_id).~vulkan_texture_2d();
				textures::remove(texture_id);
				//materials::get_material(_material_id).remove_texture(texture_id);
			}

			data::remove_data(data::engine_vulkan_data::vulkan_buffer, _modelMatrx_id);

			game_entity::remove(_id);
			_model.~vulkan_model();
		}

		void vulkan_instance_model::createDescriptorSet(VkDescriptorPool pool, VkDescriptorSetLayout layout)
		{
			VkDescriptorSetAllocateInfo allocInfo;

			allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
			allocInfo.pNext = VK_NULL_HANDLE;
			allocInfo.descriptorPool = pool;
			allocInfo.descriptorSetCount = 1;
			allocInfo.pSetLayouts = &layout;

			_descriptorSet_id = data::create_data(data::engine_vulkan_data::vulkan_descriptor_sets, static_cast<void*>(&allocInfo), 0);
		}

		void vulkan_instance_model::flushBuffer(vulkan_cmd_buffer cmd_buffer)
		{
			VkDeviceSize offset[] = { 0 };
			auto vertexBuffer = data::get_data<data::vulkan_buffer>(_model.getVertexBuffer());
			auto indexBuffer = data::get_data<data::vulkan_buffer>(_model.getIndexBuffer());
			vkCmdBindVertexBuffers(cmd_buffer.cmd_buffer, 0, 1, &vertexBuffer.cpu_address, offset);
			vkCmdBindIndexBuffer(cmd_buffer.cmd_buffer, indexBuffer.cpu_address, 0, VK_INDEX_TYPE_UINT32);	// !!!! NOTE: If indices is sizeof(u16), use VK_INDEX_TYPE_UINT16 !!!
																											// !!!! NOTE: If indices is sizeof(u32), use VK_INDEX_TYPE_UINT32 !!!
		}

		void vulkan_instance_model::draw(vulkan_cmd_buffer cmd_buffer)
		{
			vkCmdDrawIndexed(cmd_buffer.cmd_buffer, (u32)_model.getIndicesCount(), 1, 0, 0, 0);
		}

		void vulkan_instance_model::createPipeline(VkPipelineLayout pipelineLayou, VkRenderPass render_pass)
		{
			VkPipelineInputAssemblyStateCreateInfo inputAssemblyState = descriptor::pipelineInputAssemblyStateCreate(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 0, VK_FALSE);
			VkPipelineViewportStateCreateInfo viewportState = descriptor::pipelineViewportStateCreate(1, 1);
			VkPipelineRasterizationStateCreateInfo rasterizationState = descriptor::pipelineRasterizationStateCreate(VK_POLYGON_MODE_FILL, VK_CULL_MODE_BACK_BIT, VK_FRONT_FACE_COUNTER_CLOCKWISE);
			VkPipelineMultisampleStateCreateInfo multisampleState = descriptor::pipelineMultisampleStateCreate(VK_SAMPLE_COUNT_1_BIT);
			// �� two for forward render(single color attachment)
			// VkPipelineColorBlendAttachmentState blendAttachmentState = descriptor::pipelineColorBlendAttachmentState(VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT, VK_FALSE);
			// VkPipelineColorBlendStateCreateInfo colorBlendState = descriptor::pipelineColorBlendStateCreate(1, blendAttachmentState);
			std::vector<VkPipelineColorBlendAttachmentState> blendAttachmentState = { descriptor::pipelineColorBlendAttachmentState(VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT, VK_FALSE),
																					descriptor::pipelineColorBlendAttachmentState(VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT, VK_FALSE),
																					descriptor::pipelineColorBlendAttachmentState(VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT, VK_FALSE),
																					descriptor::pipelineColorBlendAttachmentState(VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT, VK_FALSE), };
			VkPipelineColorBlendStateCreateInfo colorBlendState = descriptor::pipelineColorBlendStateCreate(static_cast<u32>(blendAttachmentState.size()), *blendAttachmentState.data());


			std::vector<VkDynamicState> dynamicStateEnables{ VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
			VkPipelineDynamicStateCreateInfo dynamicState = descriptor::pipelineDynamicStateCreate(dynamicStateEnables);
			VkPipelineDepthStencilStateCreateInfo depthStencilState = descriptor::pipelineDepthStencilStateCreateInfo(VK_TRUE, VK_TRUE, VK_FALSE, VK_FALSE, VK_COMPARE_OP_LESS_OR_EQUAL);


			auto bind = getVertexInputBindDescriptor();
			auto attr = getVertexInputAttributeDescriptor();

			VkPipelineVertexInputStateCreateInfo vertexInputInfo;
			vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			vertexInputInfo.pNext = nullptr;
			vertexInputInfo.flags = 0;
			vertexInputInfo.vertexBindingDescriptionCount = static_cast<u32>(bind.size());
			vertexInputInfo.pVertexBindingDescriptions = bind.data();
			vertexInputInfo.vertexAttributeDescriptionCount = static_cast<u32>(attr.size());
			vertexInputInfo.pVertexAttributeDescriptions = attr.data();

			getShaderStage();

			VkGraphicsPipelineCreateInfo pipelineCI;
			pipelineCI.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			pipelineCI.pNext = nullptr;
			pipelineCI.flags = 0;
			pipelineCI.stageCount = static_cast<u32>(_shaderStages.size());
			pipelineCI.pStages = _shaderStages.data();
			pipelineCI.pVertexInputState = &vertexInputInfo;
			pipelineCI.pInputAssemblyState = &inputAssemblyState;
			pipelineCI.pTessellationState = VK_NULL_HANDLE;
			pipelineCI.pViewportState = &viewportState;
			pipelineCI.pRasterizationState = &rasterizationState;
			pipelineCI.pMultisampleState = &multisampleState;
			pipelineCI.pDepthStencilState = &depthStencilState;
			pipelineCI.pColorBlendState = &colorBlendState;
			pipelineCI.pDynamicState = &dynamicState;
			pipelineCI.layout = pipelineLayou;
			pipelineCI.renderPass = render_pass;
			pipelineCI.subpass = 0;
			pipelineCI.basePipelineHandle = VK_NULL_HANDLE;
			pipelineCI.basePipelineIndex = -1;

			_pipeline_id = data::create_data(data::engine_vulkan_data::vulkan_pipeline, static_cast<void*>(&pipelineCI), 0);

		}

		id::id_type add(const void* const data)
		{
			return _models.add(data);
		}

		id::id_type add(const u8*& data)
		{
			utl::blob_stream_reader blob{ (const u8*)data };

			const u32 element_size{ blob.read<u32>() };
			const u32 vertex_count{ blob.read<u32>() };
			const u32 index_count{ blob.read<u32>() };
			const u32 elements_type{ blob.read<u32>() };
			const u32 primitive_topology{ blob.read<u32>() };
			const u32 index_size{ (vertex_count < (1 << 16)) ? sizeof(u16) : sizeof(u32) };

			// NOTE: element size may be 0, for position-only vertex formats.
			const u32 position_buffer_size{ sizeof(math::v3) * vertex_count };
			const u32 element_buffer_size{ element_size * vertex_count };
			const u32 index_buffer_size{ index_size * index_count };

			const u64 alignment{ core::get_physical_properties().limits.minMemoryMapAlignment };
			const u32 aligned_position_buffer_size{ (u32)math::align_size_up(position_buffer_size, alignment) };
			const u32 aligned_element_buffer_size{ (u32)math::align_size_up(element_buffer_size, alignment) };
			const u32 total_buffer_size{ aligned_position_buffer_size + aligned_element_buffer_size + index_buffer_size };

			vulkan_submesh_buffer buffer{};
			auto flags = data::vulkan_buffer::static_vertex_buffer;
			buffer.positions_buffer = data::create_data(data::engine_vulkan_data::vulkan_buffer, (void*)(&flags), position_buffer_size);
			data::get_data<data::vulkan_buffer>(buffer.positions_buffer).update(blob.position(), position_buffer_size);
			data::get_data<data::vulkan_buffer>(buffer.positions_buffer).convert_to_local_device_buffer();
			blob.skip(position_buffer_size);

			buffer.elements_buffer = data::create_data(data::engine_vulkan_data::vulkan_buffer, (void*)(&flags), element_buffer_size);
			data::get_data<data::vulkan_buffer>(buffer.elements_buffer).update(blob.position(), element_buffer_size);
			data::get_data<data::vulkan_buffer>(buffer.elements_buffer).convert_to_local_device_buffer();
			blob.skip(element_buffer_size);

			auto flags2 = data::vulkan_buffer::static_index_buffer;
			buffer.indices_buffer = data::create_data(data::engine_vulkan_data::vulkan_buffer, (void*)(&flags2), index_buffer_size);
			data::get_data<data::vulkan_buffer>(buffer.indices_buffer).update(blob.position(), index_buffer_size);
			data::get_data<data::vulkan_buffer>(buffer.indices_buffer).convert_to_local_device_buffer();
			blob.skip(index_buffer_size);
			data = blob.position();

			return _submeshes.add(buffer);
		}

		void remove(id::id_type id)
		{
			_models.remove(id);
		}

		vulkan_model get_model(id::id_type id)
		{
			return _models[id];
		}
	} // primai::graphics::vulkan::submesh

	namespace scene
	{
		namespace
		{
			utl::free_list<submesh::vulkan_instance_model>		instance_models;
		}

		vulkan_scene::~vulkan_scene()
		{
			for (auto instance : _instance_ids)
			{
				remove_model_instance(instance);
			}
		}

		id::id_type vulkan_scene::add_model_instance(game_entity::entity entity, id::id_type model_id)
		{
			auto instance_id = instance_models.add(entity, model_id);
			_instance_ids.emplace_back(instance_id);
			return instance_id;
		}

		void vulkan_scene::remove_model_instance(id::id_type id)
		{
			//_instance_models.erase(id);
			//_instance_ids.erase(id);
			instance_models[id].~vulkan_instance_model();
		}

		void vulkan_scene::add_camera(camera_init_info info)
		{
			_camera_ids.emplace_back(graphics::create_camera(info).get_id());
			graphics::vulkan::camera::get(_camera_ids.back()).update();
		}

		void vulkan_scene::remove_camera(id::id_type id)
		{
			_camera_ids.erase(id);
			graphics::vulkan::camera::remove((camera_id)id);
		}

		void vulkan_scene::add_material(id::id_type model_id, id::id_type material_id, bool isReflect)
		{
			instance_models[model_id].add_material(material_id);

			instance_models[model_id].update_model_data(isReflect);
		}

		void vulkan_scene::remove_material(id::id_type model_id)
		{
			instance_models[model_id].remove_material();
		}

		void vulkan_scene::createUniformBuffer() {
			auto flags = data::vulkan_buffer::per_frame_update_uniform_buffer;
			_ubo_id = data::create_data(data::engine_vulkan_data::vulkan_buffer, (void*)(&flags), sizeof(glsl::GlobalShaderData));
		}

		void vulkan_scene::createDescriptorSets(VkDescriptorPool pool, VkDescriptorSetLayout layout)
		{
			for (auto& instance : _instance_ids)
			{
				instance_models[instance].createDescriptorSet(pool, layout);

				auto descriptorSet = data::get_data<VkDescriptorSet>(instance_models[instance].getDescriptorSet());
				std::vector<VkWriteDescriptorSet> descriptorWrites;

				VkDescriptorBufferInfo bufferInfo;
				bufferInfo.buffer = data::get_data<data::vulkan_buffer>(_ubo_id).cpu_address;
				bufferInfo.offset = 0;
				bufferInfo.range = data::get_data<data::vulkan_buffer>(_ubo_id).size;
				descriptorWrites.emplace_back(descriptor::setWriteDescriptorSet(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, descriptorSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bufferInfo));

				VkDescriptorBufferInfo modelBufferInfo;
				modelBufferInfo.buffer = data::get_data<data::vulkan_buffer>(instance_models[instance].getModelMatrixID()).cpu_address;
				modelBufferInfo.offset = 0;
				modelBufferInfo.range = data::get_data<data::vulkan_buffer>(instance_models[instance].getModelMatrixID()).size;
				descriptorWrites.emplace_back(descriptor::setWriteDescriptorSet(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, descriptorSet, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &modelBufferInfo));

				u32 count{ 2 };
				utl::vector<VkDescriptorImageInfo> imageInfos;
				if (!materials::get_material(instance_models[instance].getMaterialID()).getTextureIDS().empty())
				{
					for (u32 i{ 0 }; i < materials::get_material(instance_models[instance].getMaterialID()).getTextureIDS().size(); ++i)
					{
						VkDescriptorImageInfo imageInfo;
						imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
						auto texture_id = materials::get_material(instance_models[instance].getMaterialID()).getTextureIDS()[i];
						imageInfo.imageView = textures::get_texture(texture_id).getTexture().view;
						imageInfo.sampler = textures::get_texture(texture_id).getTexture().sampler;
						imageInfos.emplace_back(imageInfo);
						//descriptorWrites.push_back(descriptor::setWriteDescriptorSet(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, descriptorSet, count, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imageInfo));
						//count++;
					}
					descriptorWrites.push_back(descriptor::setWriteDescriptorSet(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, descriptorSet, count, materials::get_material(instance_models[instance].getMaterialID()).getTextureIDS().size(), VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, imageInfos.data()));
				}

				vkUpdateDescriptorSets(core::logical_device(), static_cast<u32>(descriptorWrites.size()), descriptorWrites.data(), 0, nullptr);
			}
		}

		void vulkan_scene::createPipeline(VkRenderPass render_pass, VkPipelineLayout layout)
		{
			for (auto& instance : _instance_ids)
			{
				instance_models[instance].createPipeline(layout, render_pass);
			}
		}

		void vulkan_scene::updateView(frame_info info)
		{
			glsl::GlobalShaderData data;
			graphics::vulkan::camera::get(info.camera).update();

			DirectX::XMStoreFloat4x4(&data.View, graphics::vulkan::camera::get(info.camera).view());
			DirectX::XMStoreFloat4x4(&data.Projection, graphics::vulkan::camera::get(info.camera).projection());
			DirectX::XMStoreFloat4x4(&data.InvProjection, graphics::vulkan::camera::get(info.camera).inverse_projection());
			DirectX::XMStoreFloat4x4(&data.ViewProjection, graphics::vulkan::camera::get(info.camera).view_projection());
			DirectX::XMStoreFloat4x4(&data.InvViewProjection, graphics::vulkan::camera::get(info.camera).inverse_view_projection());
			DirectX::XMStoreFloat3(&data.CameraPositon, graphics::vulkan::camera::get(info.camera).position());
			DirectX::XMStoreFloat3(&data.CameraDirection, graphics::vulkan::camera::get(info.camera).direction());
			data.NearPlane = graphics::vulkan::camera::get(info.camera).near_z();
			data.FarPlane = graphics::vulkan::camera::get(info.camera).far_z();
			data.ViewHeight = 900;
			data.ViewWidth = 1600;
			data.DeltaTime = info.average_frame_time;
			data._pading = 0.0;
			data::get_data<data::vulkan_buffer>(_ubo_id).update((void*)(&data), sizeof(data));
			// compute::run(static_cast<void*>(&data), sizeof(data));
			data::get_data<data::vulkan_buffer>(compute::get_input_buffer_id()).update((void*)(&data), sizeof(data));
			u32 light_count{ light::cullable_light_count(info.light_set_key) };
			data::get_data<data::vulkan_buffer>(compute::culling_in_light_count_id()).update((void*)(&light_count), sizeof(u32));
		}

		void vulkan_scene::flushBuffer(vulkan_cmd_buffer cmd_buffer, VkPipelineLayout layout)
		{
			
			for (auto& instance : _instance_ids)
			{
				auto descriptorSet = data::get_data<VkDescriptorSet>(instance_models[instance].getDescriptorSet());
				auto pipeline = data::get_data<VkPipeline>(instance_models[instance].getPipelineID());

				vkCmdBindDescriptorSets(cmd_buffer.cmd_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &descriptorSet, 0, nullptr);

				vkCmdBindPipeline(cmd_buffer.cmd_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
				instance_models[instance].flushBuffer(cmd_buffer);
				instance_models[instance].draw(cmd_buffer);
			}
		}
		
		submesh::vulkan_instance_model& get_instance(id::id_type id)
		{
			return instance_models[id];
		}
	} // primai::graphics::vulkan::scene
}