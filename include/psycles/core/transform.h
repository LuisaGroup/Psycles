#pragma once

#include <cstddef>
#include <psycles/core/math.h>

namespace psycles::core::transform {

[[nodiscard]] constexpr Vec3f axis(
    const Mat4f &matrix, std::size_t column) noexcept {
    const auto offset = column * 4u;
    return {matrix.elements[offset], matrix.elements[offset + 1u],
            matrix.elements[offset + 2u]};
}

[[nodiscard]] constexpr Vec3f translation(const Mat4f &matrix) noexcept {
    return axis(matrix, 3u);
}

// Cycles' affine Transform inverse in Psycles' column-major Mat4f storage.
// This is a host scene/graph-compilation operation; it is never emitted as device
// work or used to pre-bake Blender scene data.
[[nodiscard]] Mat4f
inverse_affine(const Mat4f &transform) noexcept;

// Intersection and BVH identity use a separate divide per cofactor.
// Multiplication by a rounded reciprocal can move a vertex by one ULP.
[[nodiscard]] Mat4f inverse_affine_by_division(const Mat4f &transform) noexcept;

[[nodiscard]] Vec3f point(const Mat4f &transform, Vec3f value) noexcept;

} // namespace psycles::core::transform
