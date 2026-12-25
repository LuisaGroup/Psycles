// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>

namespace psycles::render::detail::shift {

// A finite edge changes measure at its destination. Callers choose which
// sides of the target can emit or scatter and reject singular endpoints.
inline constexpr float min_cosine = 1.0e-5f;

[[nodiscard]] inline auto accepts(const auto &distance, const auto &cosine,
                                  const auto &minimum) noexcept {
  return (distance >= minimum) & (cosine > min_cosine);
}

// GDPT needs a fully rough vertex. ReSTIR may select only its rough
// component. Each estimator supplies that decision and its depth policy.
[[nodiscard]] inline auto reconnect_surface(
    const auto &previous_rough, const auto &eligible, const auto &curve,
    const auto &distance, const auto &cosine, const auto &minimum) noexcept {
  return previous_rough & eligible & !curve & accepts(distance, cosine, minimum);
}

[[nodiscard]] inline auto area_pdf(
    const auto &solid_angle_pdf, const auto &cosine, const auto &distance_squared) noexcept {
  return solid_angle_pdf * cosine / distance_squared;
}

[[nodiscard]] inline auto solid_angle_pdf(
    const auto &area_density, const auto &cosine, const auto &distance_squared) noexcept {
  return area_density * distance_squared / cosine;
}

// For the same area patch seen from two origins this is d omega_y / d omega_x.
// Preserve the product order and guard on the combined denominator.
[[nodiscard]] inline auto jacobian(const auto &cos_x, const auto &distance_x_squared,
                                   const auto &cos_y, const auto &distance_y_squared) noexcept {
  using std::max;
  return (cos_y * distance_x_squared) / max(distance_y_squared * cos_x, 1.0e-20f);
}

} // namespace psycles::render::detail::shift
