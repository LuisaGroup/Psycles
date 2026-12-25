#include <psycles/render/integrators/transport/volume/shadow_interval.h>

#include <psycles/render/integrators/transport/surface/ray.h>

#include <utility>

namespace psycles::render {

luisa::compute::Bool VolumeShadowHitHistory::contains(
    luisa::compute::Expr<luisa::uint> instance,
    luisa::compute::Expr<luisa::uint> primitive) const noexcept {
    using namespace luisa::compute;
    return any((instances == make_uint4(instance)) && (primitives == make_uint4(primitive)));
}

void VolumeShadowHitHistory::observe(
    luisa::compute::Expr<luisa::uint> instance,
    luisa::compute::Expr<luisa::uint> primitive) noexcept {
    using namespace luisa::compute;
    instances = make_uint4(instance, instances.xyz());
    primitives = make_uint4(primitive, primitives.xyz());
}

VolumeShadowIntervalCursor::
    VolumeShadowIntervalCursor(
        luisa::compute::Float minimum) noexcept
    : _minimum{std::move(minimum)} {}

luisa::compute::Float
VolumeShadowIntervalCursor::minimum()
    const noexcept {
    return _minimum;
}

luisa::compute::Float
VolumeShadowIntervalCursor::shader_ray_length()
    const noexcept {
    return 0.0f;
}

luisa::compute::Float
VolumeShadowIntervalCursor::advance(
    luisa::compute::Float committed_t) noexcept {
    _minimum = committed_t;
    return surface_ray::
        intersection_t_offset(
            std::move(committed_t));
}

}// namespace psycles::render
