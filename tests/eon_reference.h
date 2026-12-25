// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>

#include <luisa/core/basic_types.h>

namespace psycles::test_support::eon {

// Independent double-precision reference for the complete, colored BRDF.
// EON, JCGT 14(1), Listing 1. https://jcgt.org/published/0014/01/06/
// mu_i and mu_o are cosines in the positive reflection hemisphere.
inline constexpr double pi = std::numbers::pi_v<double>;

struct Model {
  double roughness;
  double a;
  double average;

  explicit Model(double r) noexcept
      : roughness{r}, a{1.0 / (1.0 + r * (0.5 - 2.0 / (3.0 * pi)))},
        average{a * (1.0 + r * (2.0 / 3.0 - 28.0 / (15.0 * pi)))} {}

  [[nodiscard]] double directional(double mu) const noexcept {
    mu = std::clamp(mu, 0.0, 1.0);
    const double s = std::sqrt(1.0 - mu * mu);
    // Rationalize (1 - sin^3) / cos to avoid a grazing-angle singularity.
    const double g = s * (std::acos(mu) - 2.0 / 3.0 - s * mu) +
                     (2.0 / 3.0) * s * mu * (1.0 + s + s * s) / (1.0 + s);
    return a * (1.0 + roughness * g / pi);
  }

  [[nodiscard]] double multiple(double rho) const noexcept {
    return rho * rho * average / (1.0 - rho * (1.0 - average));
  }

  [[nodiscard]] double reflectance(double rho, double mu_i) const noexcept {
    const double e = directional(mu_i);
    return rho * e + multiple(rho) * (1.0 - e);
  }

  [[nodiscard]] double projected(double rho, double mu_i, double mu_o,
                                 double wi_dot_wo) const noexcept {
    const double s = wi_dot_wo - mu_i * mu_o;
    const double t = s > 0.0 ? s / std::max(mu_i, mu_o) : s;
    const double single = rho * a * (1.0 + roughness * t);
    const double multi = roughness == 0.0 ? 0.0 :
        multiple(rho) * (1.0 - directional(mu_i)) *
        (1.0 - directional(mu_o)) / (1.0 - average);
    return (single + multi) * mu_o / pi;
  }

  // The closure stores the view-dependent coefficient per unit outer weight.
  [[nodiscard]] luisa::float3 coefficient(luisa::float3 color, double mu_i) const noexcept {
    const auto component = [&](double rho) {
      if (rho == 0.0 || roughness == 0.0) { return 0.0f; }
      return static_cast<float>(multiple(rho) * (1.0 - directional(mu_i)) /
                                (rho * pi * (1.0 - average)));
    };
    return {component(color.x), component(color.y), component(color.z)};
  }
};

} // namespace psycles::test_support::eon
