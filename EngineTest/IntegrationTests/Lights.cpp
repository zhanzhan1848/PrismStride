#include "EngineAPI/GameEntity.h"
#include "EngineAPI/Light.h"
#include "EngineAPI/TransformComponent.h"
#include "Graphics/Renderer.h"

#define CULLABLE_LIGHTS 0
#define RANDOM_LIGHTS 1

using namespace prism;

game_entity::entity create_one_game_entity(math::v3 position, math::v3 rotation, const char* name);
void remove_game_entity(game_entity::entity_id id);

namespace
{
	const u64 left_set{ 0 };
	const u64 right_set{ 1 };
	constexpr f32 inv_rand_max{ 1.f / RAND_MAX };

	utl::vector<graphics::light>	lights;
	utl::vector<graphics::light>	disabled_lights;

#if defined(_MSC_VER)
	constexpr math::v3 rgb_to_color(u8 r, u8 g, u8 b) { return { r / 255.f, g / 255.f, b / 255.f }; }
#elif defined(__clang__)
	math::v3 rgb_to_color(u8 r, u8 g, u8 b) { return { r / 255.f, g / 255.f, b / 255.f }; }
#endif
	f32 random(f32 min = 0.f) { return std::max(min, rand() * inv_rand_max); }

	[[maybe_unused]] void create_light(math::v3 position, math::v3 rotation, graphics::light::type type, u64 light_set_key)
	{
		const char* scripy_name{ nullptr }; // { type == graphics::light::spot ? "rotate_script" : nullptr };
		game_entity::entity_id entity_id{ create_one_game_entity(position, rotation, scripy_name).get_id() };

		graphics::light_init_info info{};
		info.entity_id = entity_id;
		info.type = type;
		info.light_set_key = light_set_key;
		info.intensity = 1.f;
		info.color = { random(0.2f), random(0.2f), random(0.2f) };

#if RANDOM_LIGHTS
		if (type == graphics::light::point)
		{
			//info.point_param.range = random(0.5f) * 0.2f;
			info.point_param.range = random(0.5f) * 2.0f;
			info.point_param.attenuation = { 1, 1, 1 };
		}
		else if (type == graphics::light::spot)
		{
			//info.spot_param.range = random(0.5f) * 0.2f;
			info.spot_param.range = random(0.5f) * 2.0f;
			info.spot_param.umbra = (random(0.5f) - 0.4f) * math::pi;
			info.spot_param.penumbra = info.spot_param.umbra + (0.1f * math::pi);
			info.spot_param.attenuation = { 1, 1, 1 };
		}
#else
		if (type == graphics::light::point)
		{
			info.point_param.range = 1.f;
			info.point_param.attenuation = { 1, 1, 1 };
		}
		else if (type == graphics::light::spot)
		{
			info.spot_param.range = 2.f;
			info.spot_param.umbra = 0.7f * math::pi;
			info.spot_param.penumbra = info.spot_param.umbra + (0.1f * math::pi);
			info.spot_param.attenuation = { 1, 1, 1 };
		}
#endif // RANDOM_LIGHTS
		graphics::light light{ graphics::create_light(info) };
		assert(light.is_valid());
		lights.push_back(light);
	}
} // anonymous namespace

void generate_lights()
{
	graphics::create_light_set(left_set);
	graphics::create_light_set(right_set);
	// LEFT_SET
	graphics::light_init_info info{};
	info.entity_id = create_one_game_entity({}, math::v3{ 0, 0, math::pi * 0.5f }, nullptr).get_id();
	info.type = graphics::light::directional;
	info.light_set_key = left_set;
	info.intensity = 10.f;
	info.color = rgb_to_color(174, 174, 174);

	lights.emplace_back(graphics::create_light(info));

	// y轴正方向
	info.entity_id = create_one_game_entity({}, math::v3{ math::pi * 0.5f, 0, 0 }, nullptr).get_id();
	info.color = rgb_to_color(85, 135, 240); // 增强蓝色环境光
	lights.emplace_back(graphics::create_light(info));

	// y轴负方向
	info.entity_id = create_one_game_entity({}, math::v3{ -math::pi * 0.5f, 0, 0 }, nullptr).get_id();
	info.color = rgb_to_color(126, 94, 60); // 增强暖色环境光
	lights.emplace_back(graphics::create_light(info));

	// RIGHT_SET
	info.entity_id = create_one_game_entity({}, math::v3{ 0, 0, 0 }, nullptr).get_id();
	info.color = rgb_to_color(150, 100, 200);
	info.light_set_key = right_set;
	lights.emplace_back(graphics::create_light(info));

	info.entity_id = create_one_game_entity({}, math::v3{ math::pi * 0.5f, 0, 0 }, nullptr).get_id();
	info.color = rgb_to_color(85, 135, 240); // 增强蓝色环境光
	lights.emplace_back(graphics::create_light(info));

	info.entity_id = create_one_game_entity({}, math::v3{ -math::pi * 0.5f, 0, 0 }, nullptr).get_id();
	info.color = rgb_to_color(255, 94, 60); // 增强暖色环境光
	lights.emplace_back(graphics::create_light(info));

#if CULLABLE_LIGHTS
#if !RANDOM_LIGHTS
	create_light(math::v3{ 0, -3, 0 }, {}, graphics::light::point, left_set);
	create_light(math::v3{ 0, 0.2f, 1.f }, {}, graphics::light::point, left_set);
	create_light(math::v3{ 0, 1.2f, 2.f }, {}, graphics::light::point, left_set);
	create_light(math::v3{ 0, 3, 2.5f }, {}, graphics::light::point, left_set);
	create_light(math::v3{ 0, 5, 5.f }, {}, graphics::light::point, left_set);
	create_light(math::v3{ 0, 0.1f, 7 }, math::v3{ 0, 3.14f, 0}, graphics::light::spot, left_set);
#else
	srand(37);

	constexpr f32 scale1{ 2.f };
#if defined(_MSC_VER)
	constexpr math::v3 scale{ 1.f * scale1, 0.5f * scale1, 1.f * scale1 };
#elif defined(__clang__)
	math::v3 scale{ 1.f * scale1, 0.5f * scale1, 1.f * scale1 };
#endif
	constexpr s32 dim{ 13 };
	for(s32 x{-dim}; x < dim; ++x)
		for(s32 y{0}; y < 2 * dim; ++y)
			for (s32 z{ -dim }; z < dim; ++z)
			{
#if defined(_MSC_VER)
				create_light({ (f32)(x * scale.x), (f32)(y * scale.y), (f32)(z * scale.z) },
					{ random() * 3.14f, random() * 3.14f, random() * 3.14f },
					random() > 0.5 ? graphics::light::spot : graphics::light::point, left_set);
				create_light({ (f32)(x * scale.x), (f32)(y * scale.y), (f32)(z * scale.z) },
					{ random() * 3.14f, random() * 3.14f, random() * 3.14f },
					random() > 0.5 ? graphics::light::spot : graphics::light::point, right_set);
#elif defined(__clang__)
				create_light(math::v3{ (f32)(x * scale.x()), (f32)(y * scale.y()), (f32)(z * scale.z()) },
					math::v3{ ::random() * 3.14f, ::random() * 3.14f, ::random() * 3.14f },
					::random() > 0.5 ? graphics::light::spot : graphics::light::point, left_set);
				create_light(math::v3{ (f32)(x * scale.x()), (f32)(y * scale.y()), (f32)(z * scale.z()) },
					math::v3{ ::random() * 3.14f, ::random() * 3.14f, ::random() * 3.14f },
					::random() > 0.5 ? graphics::light::spot : graphics::light::point, right_set);
#endif
			}
#endif // RANDOM_LIGHTS
#endif // CULLABLE_LIGHTS
}

void remove_lights()
{
	for (auto& light : lights)
	{
		const game_entity::entity_id id{ light.entity_id() };
		graphics::remove_light(light.get_id(), light.light_set_key());
		remove_game_entity(id);
	}
	lights.clear();

	for (auto& light : disabled_lights)
	{
		const game_entity::entity_id id{ light.entity_id() };
		graphics::remove_light(light.get_id(), light.light_set_key());
		remove_game_entity(id);
	}
	disabled_lights.clear();
	

	graphics::remove_light_set(left_set);
	graphics::remove_light_set(right_set);
}

void test_lights([[maybe_unused]] f32 dt)
{
#if 1
	static f32 t{ 0 };
	t += 0.05f;
	for (u32 i{ 0 }; i < (u32)lights.size(); ++i)
	{
#if defined(_MSC_VER)
		f32 sine{ DirectX::XMScalarSin(t + lights[i].get_id()) };
#elif defined(__clang__)
		f32 sine{ std::sin(t + lights[i].get_id()) };
#endif
		sine *= sine;
		lights[i].intensity(2.f * sine);
	}
#else
	u32 count{ (u32)(random(0.1f) * 100) };
	for (u32 i{ 0 }; i < count; ++i)
	{
		if (!lights.size()) break;
		const u32 index{ (u32)(random() * (lights.size() - 1)) };
		graphics::light light{ lights[index] };
		light.is_enabled(false);
		utl::erase_unordered(lights, index);
		disabled_lights.emplace_back(light);
	}

	count = (u32)(random(0.1f) * 50);
	for (u32 i{ 0 }; i < count; ++i)
	{
		if (!lights.size()) break;
		const u32 index{ (u32)(random() * (lights.size() - 1)) };
		graphics::light light{ lights[index] };
		const game_entity::entity_id id{ light.entity_id() };
		graphics::remove_light(light.get_id(), light.light_set_key());
		remove_game_entity(id);
		utl::erase_unordered(lights, index);
	}

	count = (u32)(random(0.1f) * 50);
	for (u32 i{ 0 }; i < count; ++i)
	{
		if (!disabled_lights.size()) break;
		const u32 index{ (u32)(random() * (disabled_lights.size() - 1)) };
		graphics::light light{ disabled_lights[index] };
		const game_entity::entity_id id{ light.entity_id() };
		graphics::remove_light(light.get_id(), light.light_set_key());
		remove_game_entity(id);
		utl::erase_unordered(disabled_lights, index);
	}

	count = (u32)(random(0.1f) * 100);
	for (u32 i{ 0 }; i < count; ++i)
	{
		if (!disabled_lights.size()) break;
		const u32 index{ (u32)(random() * (disabled_lights.size() - 1)) };
		graphics::light light{ disabled_lights[index] };
		light.is_enabled(true);
		utl::erase_unordered(disabled_lights, index);
		lights.emplace_back(light);
	}

	constexpr f32 scale1{ 2.f };
	constexpr math::v3 scale{ 1.f * scale1, 0.5f * scale1, 1.f * scale1 };
	count = (u32)(random(0.1f) * 50);
	for (u32 i{ 0 }; i < count; ++i)
	{
		math::v3 p1{ (random() * 2 - 1.f) * 13.f * scale.x, random() * 2 * 13.f * scale.y, (random() * 2 - 1.f) * 13.f * scale.z };
		math::v3 p2{ (random() * 2 - 1.f) * 13.f * scale.x, random() * 2 * 13.f * scale.y, (random() * 2 - 1.f) * 13.f * scale.z };
		create_light(p1,
			{ random() * 3.14f, random() * 3.14f, random() * 3.14f },
			random() > 0.5 ? graphics::light::spot : graphics::light::point, left_set);
		create_light(p2,
			{ random() * 3.14f, random() * 3.14f, random() * 3.14f },
			random() > 0.5 ? graphics::light::spot : graphics::light::point, right_set);
	}
#endif
}