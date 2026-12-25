#include <psycles/core/transform.h>

#include <cmath>
#include <limits>

namespace psycles::core::transform {
namespace {

[[nodiscard]] Vec3f cross(Vec3f a, Vec3f b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
          a.x * b.y - a.y * b.x};
}

[[nodiscard]] float dot(Vec3f a, Vec3f b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

template<typename Divide>
[[nodiscard]] Mat4f invert(const Mat4f &transform, Divide divide) noexcept {
  const auto &e = transform.elements;
  auto x = Vec3f{e[0u], e[1u], e[2u]};
  auto y = Vec3f{e[4u], e[5u], e[6u]};
  auto z = Vec3f{e[8u], e[9u], e[10u]};
  const auto w = Vec3f{e[12u], e[13u], e[14u]};

  auto determinant = dot(x, cross(y, z));
  if (determinant == 0.0f) {
    x.x += 1.0e-8f;
    y.y += 1.0e-8f;
    z.z += 1.0e-8f;
    determinant = dot(x, cross(y, z));
    if (determinant == 0.0f) {
      determinant = std::numeric_limits<float>::max();
    }
  }

  const auto inverse_x = divide(cross(y, z), determinant);
  const auto inverse_y = divide(cross(z, x), determinant);
  const auto inverse_z = divide(cross(x, y), determinant);
  Mat4f result;
  result.elements = {
      inverse_x.x, inverse_y.x, inverse_z.x, 0.0f,
      inverse_x.y, inverse_y.y, inverse_z.y, 0.0f,
      inverse_x.z, inverse_y.z, inverse_z.z, 0.0f,
      -dot(inverse_x, w), -dot(inverse_y, w), -dot(inverse_z, w), 1.0f};
  return result;
}

} // namespace

Mat4f inverse_affine(const Mat4f &transform) noexcept {
  return invert(transform, [](Vec3f value, float divisor) {
    const auto inverse = 1.0f / divisor;
    return Vec3f{value.x * inverse, value.y * inverse, value.z * inverse};
  });
}

Mat4f inverse_affine_by_division(const Mat4f &transform) noexcept {
  return invert(transform, [](Vec3f value, float divisor) {
    return Vec3f{value.x / divisor, value.y / divisor, value.z / divisor};
  });
}

Vec3f point(const Mat4f &transform, Vec3f value) noexcept {
  const auto &e = transform.elements;
  const auto row = [&](unsigned i) {
    return std::fma(value.x, e[i],
                    std::fma(value.y, e[4u + i], std::fma(value.z, e[8u + i], e[12u + i])));
  };
  return {row(0u), row(1u), row(2u)};
}

} // namespace psycles::core::transform
