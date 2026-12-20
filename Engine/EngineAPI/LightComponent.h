#pragma once

#include "Components/ComponentsCommon.h"
#include "EngineAPI/Light.h"

namespace prism::light {

DEFINE_TYPED_ID(light_component_id);

struct rectangle_shape
{
    f32 width_m{1.f};
    f32 height_m{1.f};
    bool two_sided{};
    bool luminance_nits{};  // Otherwise total emitted lumens across active faces.
    bool use_entity_mesh{};
};

class component final
{
public:
    constexpr explicit component(light_component_id id) : _id{ id } {}
    constexpr component() : _id{ id::invalid_id } {}
    [[nodiscard]] constexpr light_component_id get_id() const { return _id; }
    [[nodiscard]] constexpr bool is_valid() const { return id::is_valid(_id); }

    // Getters
    bool is_enabled() const;
    bool casts_shadow() const;
    bool is_photometric() const;
    rectangle_shape rectangle() const;
    void set_rectangle(rectangle_shape value);
    f32 intensity() const;
    math::v3 color() const;
    math::v3 attenuation() const;
    f32 range() const;
    f32 umbra() const;
    f32 penumbra() const;
    graphics::light::type light_type() const;

    // Setters
    void set_enabled(bool value);
    void set_lighting_options(bool cast_shadow, bool photometric);
    void set_intensity(f32 value);
    void set_color(math::v3 value);
    void set_attenuation(math::v3 value);
    void set_range(f32 value);
    void set_cone_angles(f32 umbra, f32 penumbra);
    void set_light_type(graphics::light::type type);

private:
    light_component_id _id;
};

} // namespace prism::light
