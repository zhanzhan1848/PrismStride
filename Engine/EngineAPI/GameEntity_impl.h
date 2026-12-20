#pragma once
// Template implementations for entity::Add<T> and entity::Remove<T>.
// Include this header in .cpp files that need to dynamically add/remove components.

#include "GameEntity.h"
#include "Components/Transform.h"
#include "Components/Script.h"
#include "Components/Mesh.h"
#include "Components/Particle.h"
#include "Components/Cluster.h"
#include "Components/Geometry.h"
#include "Components/Material.h"
#include "Components/Light.h"
#include "Components/Camera.h"
#include "Components/Collider.h"
#include "Components/RigidBody.h"
#include "Components/AnimationPlayer.h"
#include "Components/SoftBody.h"

namespace prism {

// component_init_info<T> specializations: map tag types to init_info types
template<> struct component_init_info<component::Transform>     { using type = transform::init_info; };
template<> struct component_init_info<component::Script>        { using type = script::init_info; };
template<> struct component_init_info<component::Mesh>          { using type = mesh::init_info; };
template<> struct component_init_info<component::Particle>      { using type = particle::init_info; };
template<> struct component_init_info<component::Cluster>       { using type = cluster::init_info; };
template<> struct component_init_info<component::Geometry>      { using type = geometry::component::init_info; };
template<> struct component_init_info<component::Material>      { using type = material::init_info; };
template<> struct component_init_info<component::Light>         { using type = light::init_info; };
template<> struct component_init_info<component::Camera>        { using type = camera::init_info; };
template<> struct component_init_info<component::Collider>      { using type = collider::init_info; };
template<> struct component_init_info<component::RigidBody>     { using type = rigidbody::init_info; };
template<> struct component_init_info<component::AnimationPlayer> { using type = animation_player::init_info; };
template<> struct component_init_info<component::SoftBody>     { using type = softbody::init_info; };

namespace game_entity {

template<typename T>
[[nodiscard]] auto entity::Get() const {
    if constexpr (std::is_same_v<T, component::Transform>) {
        return prism::transform::component{ prism::transform::transform_id{_id} };
    } else if constexpr (std::is_same_v<T, component::Script>) {
        return prism::script::get_component_for_entity(_id);
    } else if constexpr (std::is_same_v<T, component::Mesh>) {
        return prism::mesh::component{ prism::mesh::mesh_id{_id} };
    } else if constexpr (std::is_same_v<T, component::Particle>) {
        return prism::particle::get_component_for_entity(_id);
    } else if constexpr (std::is_same_v<T, component::Geometry>) {
        return prism::geometry::component::get(_id);
    } else if constexpr (std::is_same_v<T, component::Material>) {
        return prism::material::component{ prism::material::material_component_id{_id} };
    } else if constexpr (std::is_same_v<T, component::Light>) {
        return prism::light::component{ prism::light::light_component_id{_id} };
    } else if constexpr (std::is_same_v<T, component::Camera>) {
        return prism::camera::component{ prism::camera::camera_component_id{_id} };
    } else if constexpr (std::is_same_v<T, component::Collider>) {
        return prism::collider::component{ prism::collider::collider_component_id{_id} };
    } else if constexpr (std::is_same_v<T, component::RigidBody>) {
        return prism::rigidbody::component{ prism::rigidbody::rigidbody_component_id{_id} };
    } else if constexpr (std::is_same_v<T, component::AnimationPlayer>) {
        return prism::animation_player::component{ prism::animation_player::animation_player_component_id{_id} };
    } else if constexpr (std::is_same_v<T, component::SoftBody>) {
        return prism::softbody::component{ prism::softbody::softbody_component_id{_id} };
    }
}

template<typename T>
void entity::Add(const typename component_init_info<T>::type& info) {
    if constexpr (std::is_same_v<T, component::Transform>) {
        auto c = transform::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::Transform));
    } else if constexpr (std::is_same_v<T, component::Script>) {
        auto c = script::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::Script));
    } else if constexpr (std::is_same_v<T, component::Mesh>) {
        auto c = mesh::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::Mesh));
    } else if constexpr (std::is_same_v<T, component::Particle>) {
        auto c = particle::create(info, *this);
        set_component_bit(_id, static_cast<u8>(component_bit::Particle));
    } else if constexpr (std::is_same_v<T, component::Cluster>) {
        auto c = cluster::create(info, *this);
        assert(c != id::invalid_id);
        set_component_bit(_id, static_cast<u8>(component_bit::Cluster));
    } else if constexpr (std::is_same_v<T, component::Geometry>) {
        auto c = geometry::component::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::Geometry));
    } else if constexpr (std::is_same_v<T, component::Material>) {
        auto c = material::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::Material));
    } else if constexpr (std::is_same_v<T, component::Light>) {
        auto c = light::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::Light));
    } else if constexpr (std::is_same_v<T, component::Camera>) {
        auto c = camera::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::Camera));
    } else if constexpr (std::is_same_v<T, component::Collider>) {
        auto c = collider::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::Collider));
    } else if constexpr (std::is_same_v<T, component::RigidBody>) {
        auto c = rigidbody::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::RigidBody));
    } else if constexpr (std::is_same_v<T, component::AnimationPlayer>) {
        auto c = animation_player::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::AnimationPlayer));
    } else if constexpr (std::is_same_v<T, component::SoftBody>) {
        auto c = softbody::create(info, *this);
        assert(c.is_valid());
        set_component_bit(_id, static_cast<u8>(component_bit::SoftBody));
    }
}

template<typename T>
void entity::Remove() {
    if constexpr (std::is_same_v<T, component::Transform>) {
        transform::component tc{ transform::transform_id{_id} };
        transform::remove(tc);
        clear_component_bit(_id, static_cast<u8>(component_bit::Transform));
    } else if constexpr (std::is_same_v<T, component::Script>) {
        script::remove_for_entity(_id);
        clear_component_bit(_id, static_cast<u8>(component_bit::Script));
    } else if constexpr (std::is_same_v<T, component::Mesh>) {
        mesh::component mc{ mesh::mesh_id{_id} };
        mesh::remove(mc);
        clear_component_bit(_id, static_cast<u8>(component_bit::Mesh));
    } else if constexpr (std::is_same_v<T, component::Particle>) {
        particle::remove_for_entity(_id);
        clear_component_bit(_id, static_cast<u8>(component_bit::Particle));
    } else if constexpr (std::is_same_v<T, component::Cluster>) {
        cluster::component cc{ _id };
        cluster::remove(cc);
        clear_component_bit(_id, static_cast<u8>(component_bit::Cluster));
    } else if constexpr (std::is_same_v<T, component::Geometry>) {
        geometry::component::remove(_id);
        clear_component_bit(_id, static_cast<u8>(component_bit::Geometry));
    } else if constexpr (std::is_same_v<T, component::Material>) {
        material::component mc{ material::material_component_id{_id} };
        material::remove(mc);
        clear_component_bit(_id, static_cast<u8>(component_bit::Material));
    } else if constexpr (std::is_same_v<T, component::Light>) {
        light::component lc{ light::light_component_id{_id} };
        light::remove(lc);
        clear_component_bit(_id, static_cast<u8>(component_bit::Light));
    } else if constexpr (std::is_same_v<T, component::Camera>) {
        camera::component cc{ camera::camera_component_id{_id} };
        camera::remove(cc);
        clear_component_bit(_id, static_cast<u8>(component_bit::Camera));
    } else if constexpr (std::is_same_v<T, component::Collider>) {
        collider::component cc{ collider::collider_component_id{_id} };
        collider::remove(cc);
        clear_component_bit(_id, static_cast<u8>(component_bit::Collider));
    } else if constexpr (std::is_same_v<T, component::RigidBody>) {
        rigidbody::component rc{ rigidbody::rigidbody_component_id{_id} };
        rigidbody::remove(rc);
        clear_component_bit(_id, static_cast<u8>(component_bit::RigidBody));
    } else if constexpr (std::is_same_v<T, component::AnimationPlayer>) {
        animation_player::component ac{ animation_player::animation_player_component_id{_id} };
        animation_player::remove(ac);
        clear_component_bit(_id, static_cast<u8>(component_bit::AnimationPlayer));
    } else if constexpr (std::is_same_v<T, component::SoftBody>) {
        softbody::component sc{ softbody::softbody_component_id{_id} };
        softbody::remove(sc);
        clear_component_bit(_id, static_cast<u8>(component_bit::SoftBody));
    }
}

} // namespace game_entity
} // namespace prism
