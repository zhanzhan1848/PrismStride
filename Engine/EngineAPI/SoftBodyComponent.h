#pragma once

#include "Components/ComponentsCommon.h"

namespace prism::softbody {

DEFINE_TYPED_ID(softbody_component_id);

class component final
{
public:
    constexpr explicit component(softbody_component_id id) : _id{ id } {}
    constexpr component() : _id{ id::invalid_id } {}
    [[nodiscard]] constexpr softbody_component_id get_id() const { return _id; }
    [[nodiscard]] constexpr bool is_valid() const { return id::is_valid(_id); }

    u64 soft_id() const;
    u64 asset_id() const;
    u32 mode() const;

    void set_soft_id(u64 id);
    void set_asset_id(u64 id);
    void set_mode(u32 mode);

private:
    softbody_component_id _id;
};

} // namespace prism::softbody
