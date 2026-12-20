#pragma once

#include "CommonHeaders.h"
#include "Platform/Window.h"
#include "EngineAPI/Camera.h"
#include "EngineAPI/Light.h"


// Forward declarations for RHI path (sub-step 1.2.1+)
namespace prism::graphics::rhi {
    struct DeviceDesc;
    class RHIDeviceBase;
    using ResourceHandle = u64;  // mirror of rhi::ResourceHandle for fwd-decl convenience
}

namespace prism::graphics
{
    namespace lighting { class LightProbeManager; }

	struct frame_info
	{
		id::id_type*						render_item_ids{ nullptr };
		f32*								thresholds{ nullptr };
		u64									light_set_key{ 0 };
        lighting::LightProbeManager*        light_probe_manager{ nullptr };
		f32									last_frame_time{ 16.7f };
		f32									average_frame_time{ 16.7f };
		u32									render_item_count{ 0 };
		// 成员不可与类型同名：gcc14 的 -Wchanges-meaning 视为错误
		camera_id							camera{ id::invalid_id };
	};

	DEFINE_TYPED_ID(surface_id);

	class surface
	{
	public:
		constexpr explicit surface(surface_id id) : _id{ id } {}
		constexpr surface() = default;
		constexpr surface_id get_id() const { return _id; }
		constexpr bool is_valid() const { return id::is_valid(_id); }

		void resize(u32 width, u32 height) const;
		u32 width() const;
		u32 height() const;
		void render(frame_info info) const;

		// Blit a source RHI texture (offscreen render target) into the surface's
		// current drawable and present. Used by Path B (PipelineRenderFrame +
		// BlitRenderTargetToSurface). `src` must be a valid ResourceHandle with
		// ShaderResource usage. Returns 1 on success, 0 on failure.
		u32 blit_and_present(rhi::ResourceHandle src) const;
	private:
		surface_id _id{ id::invalid_id };
	};

	struct render_surface
	{
		platform::window window{};
		prism::graphics::surface surface{};
	};

	struct directional_light_params{};

	struct point_light_params
	{
		math::v3				attenuation;
		f32						range;
	};

	struct spot_light_params
	{
		math::v3				attenuation;
		f32						range;
		// Umbra angle in radians [0, pi)
		f32						umbra;
		// Penumbra angle in radians [umbra, pi)
		f32						penumbra;
	};

	struct light_init_info
	{
		u64									light_set_key{ 0 };
		id::id_type							entity_id{ id::invalid_id };
		light::type							type{};
		f32									intensity{ 1.0f };
		math::v3							color{ 1.0f, 1.0f, 1.0f };
		union
		{
			directional_light_params		directional_param;
			point_light_params				point_param;
			spot_light_params				spot_param;
		};
		bool								is_enabled{ true };
	};

	struct light_parameter
	{
		enum parameter : u32
		{
			is_enabled,
			intensity,
			color,
			attenuation,
			range,
			umbra,
			penumbra,
			type,
			entity_id,

			count
		};
	};

	struct camera_parameter
	{
		enum parameter : u32
		{
			up_vector,
			field_of_view,
			aspect_ratio,
			view_width,
			view_height,
			near_z,
			far_z,
			view,
			projection,
			inverse_projection,
			view_projection,
			inverse_view_projection,
			type,
			entity_id,

			count
		};
	};

	struct camera_init_info
	{
		id::id_type					entity_id{ id::invalid_id };
		camera::type				type{};
		math::v3					up;
		union 
		{
			f32						field_of_view;
			f32						view_width;
		};

		union 
		{
			f32						aspect_ratio;
			f32						view_height;
		};
		f32							near_z;
		f32							far_z;
	};

	struct perspective_camera_init_info : public camera_init_info
	{
		explicit perspective_camera_init_info(id::id_type id)
		{
			assert(id::is_valid(id));
			entity_id = id;
			type = camera::perspective;
			up = { 0.f, 1.f, 0.f };
			field_of_view = 0.25f;
			aspect_ratio = 16.f / 9.f; // 10.f
			near_z = 0.1f;
			far_z = 64.f;
		}
	};

	struct orthographic_camera_init_info : public camera_init_info
	{
		explicit orthographic_camera_init_info(id::id_type id)
		{
			assert(id::is_valid(id));
			entity_id = id;
			type = camera::orthographic;
			up = { 0.f, 1.f, 0.f };
			view_width = 1920;
			view_height = 1080;
			near_z = 0.1f;
			far_z = 64.f;
		}
	};

	struct light_camera_init_info : public camera_init_info
	{
		explicit light_camera_init_info(id::id_type id)
		{
			assert(id::is_valid(id));
			entity_id = id;
			type = camera::orthographic;
			up = { 0.f, 1.f, 0.f };
			view_width = view_height = 5000;
			near_z = 0.01f;
			far_z = 128.0f;
		}
	};

	struct shader_flags
	{
		enum flags : u32
		{
			none = 0x0,
			vertex = 0x01,
			hull = 0x02,
			domain = 0x04,
			geometry = 0x08,
			pixel = 0x10,
			compute = 0x20,
			amplification = 0x40,
			mesh = 0x80
		};
	};

	struct shader_type
	{
		enum type : u32
		{
			vertex = 0,
			hull,
			domain,
			geometry,
			pixel,
			compute,
			amplification,
			mesh,

			count
		};
	};

	struct material_type
	{
		enum type : u32 
		{
			opauqe,
			// transparent, unlit, clear_coat, cloth, skin, foliage, hair, etc

			count
		};
	};

	struct material_init_info
	{
		material_type::type			type;
		u32							texture_count; // NOTE: textures are optional, so , texture count may be 0 and textures_ids may be nullptr
		id::id_type					shader_ids[shader_type::count]{ id::invalid_id, id::invalid_id, id::invalid_id, id::invalid_id, id::invalid_id, id::invalid_id, id::invalid_id, id::invalid_id };
		id::id_type*				texture_ids;
	};

	struct primitive_topology
	{
		enum type : u32
		{
			point_list = 1,
			line_list,
			line_strip,
			triangle_list,
			triangle_strip,
			count
		};
	};

#ifndef PRIMAL_PLUS
	enum class graphics_platform : u32
	{
		direct3d12 = 0,
		vulkan_1,
		metal,
		//open_gl = 3,
	};
#else
#include "Graphics/GraphicsPlatform.h"
#endif // !PRIMAL_PLUS

	// === Legacy 平台初始化（Phase 1 Sub-step 1.2.6' 标记 deprecated）===
	// 这两个函数自身在新流程里仍被使用（作为三步序列的第三步），但**不应被新代码直接调用**。
	// 新代码请走：
	//   - Editor (C#) 走 EngineDLL::InitializeEngine / ShutdownEngine
	//   - 引擎内部测试走 graphics::initialize_with_device + bind_rhi_device_to_legacy + initialize(graphics_platform::metal)
	// 合法 suppress 点：EngineDLL/EngineAPI.cpp 和已迁移的测试（TestRendererMac.cpp）。
	[[deprecated("Use EngineDLL::InitializeEngine, or initialize_with_device + bind_rhi_device_to_legacy + initialize(metal)")]]
	bool initialize(graphics_platform platform);
	[[deprecated("Use EngineDLL::ShutdownEngine, or graphics::shutdown() paired with shutdown_rhi() after explicit three-step init")]]
	void shutdown();

	// Get the location of compiled engine shaders relative to the executable's path.
	// The part is for the grphics API that's currently in use.
	const char* get_engine_shaders_path();

	// Get the location of compiled engine shaders, for the specified platform, relative to the executable's path.
	// The part is for the grphics API that's currently in use.
	const char* get_engine_shaders_path(graphics_platform platform);

	surface create_surface(platform::window window);
	surface create_external_surface(platform::window window);
	void* get_surface_native_view(surface_id id);
	void remove_surface(surface_id id);

	void create_light_set(u64 light_set_key);
	void remove_light_set(u64 light_set_key);

#if defined(_MSC_VER)
	light create_light(light_init_info info);
#elif defined(__clang__)
	light create_light(light_init_info& info);
#endif
	void remove_light(light_id id, u64 light_set_key);

	camera create_camera(camera_init_info info);
	void remove_camera(camera_id id);

	id::id_type add_submesh(const u8*& data);
	void remove_submesh(id::id_type id);

	id::id_type add_texture(const u8 *const data);
	void remove_texture(id::id_type id);

	id::id_type add_material(material_init_info info);
	void remove_material(id::id_type id);

	id::id_type add_render_item(id::id_type entity_id, id::id_type geometry_content_id,
		u32 material_count, const id::id_type *const material_ids);
	void remove_render_item(id::id_type id);

    // === RHI 路径入口（新）===
    // 与上面的 platform_interface 路径并存。UI 层通过 DeviceDesc.platform 显式决策，
    // 引擎通过 RHIDeviceFactory 被动映射。详见 RHIDeviceFactory.h。
    bool initialize_with_device(const rhi::DeviceDesc& desc);
    void shutdown_rhi();
    bool is_rhi_initialized();
    rhi::RHIDeviceBase* get_rhi_device();

    // === RHI → 旧 Metal 后端桥接（Phase 1 Sub-step 1.2.3'）===
    // 把 g_rhiDevice 持有的 MTL::Device 注入到 metal::core，让旧路径的所有
    // submesh/light/camera/render_item 创建都使用同一个 device。
    // 调用时机：initialize_with_device() 之后、graphics::initialize() 之前。
    // 必须在 g_rhiDevice 非空时调用，返回 false 表示 RHI 未初始化或当前平台无 Metal。
    bool bind_rhi_device_to_legacy();
}