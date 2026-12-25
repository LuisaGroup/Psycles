// SPDX-License-Identifier: Apache-2.0
#include "../src/render/integrators/transport/shift/measure.h"

#include <array>
#include <cmath>
#include <iostream>

namespace shift = psycles::render::detail::shift;

int main() {
  // A fixed area patch subtends cos(theta) / r^2 steradians per unit area.
  // Translating the origin must preserve probability in both directions.
  constexpr std::array cosines{0.125f, 0.375f, 0.75f, 1.0f};
  constexpr std::array squared{0.25f, 1.0f, 2.25f, 25.0f};
  const auto close = [](float a, double b) {
    return std::isfinite(a) && std::abs(a - b) <= 3.e-7 * std::abs(b);
  };
  for (const auto cx : cosines) {
    for (const auto cy : cosines) {
      for (const auto x : squared) {
        for (const auto y : squared) {
          const double dx = static_cast<double>(cx) / x;
          const double dy = static_cast<double>(cy) / y;
          const float j = shift::jacobian(cx, x, cy, y);
          if (!close(j, dy / dx) || !close(j * shift::jacobian(cy, y, cx, x), 1.0)) { return 1; }
          const float area = shift::area_pdf(0.75f, cx, x);
          if (!close(area, 0.75 * dx) || !close(shift::solid_angle_pdf(area, cy, y) * j, 0.75)) {
            return 2;
          }
        }
      }
    }
  }

  // Distance is inclusive. A grazing direction at the threshold is rejected.
  const float grazing = shift::min_cosine;
  if (shift::accepts(1.f, grazing, 1.f) ||
      !shift::accepts(1.f, std::nextafter(grazing, 1.f), 1.f) ||
      shift::accepts(std::nextafter(1.f, 0.f), 1.f, 1.f)) { return 3; }
  for (unsigned mask = 0u; mask < 8u; ++mask) {
    const bool connect = shift::reconnect_surface(
        (mask & 1u) != 0u, (mask & 2u) != 0u, (mask & 4u) != 0u, 2.f, 1.f, 1.f);
    if (connect != (mask == 3u)) { return 4; }
  }
  std::cout << "Path shift projection, inverse density and eligibility passed\n";
}
