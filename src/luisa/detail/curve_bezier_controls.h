#pragma once

#include <cstddef>
#include <vector>

namespace psycles::luisa_backend::detail {

// A cardinal segment has endpoint derivatives (end - before) / 2 and
// (after - begin) / 2. Solve for its two exterior controls from the cubic
// Bezier handles. The visible endpoints do not change. A virtual exterior
// radius may be negative even when the entire visible curve is nonnegative.
[[nodiscard]] inline float cardinal_exterior(float handle, float near_point,
                                             float far_point) noexcept {
  return static_cast<float>(far_point + 6.0 * (static_cast<double>(near_point) - handle));
}

template<typename V>
[[nodiscard]] V cardinal_exterior(V h, const V &a, const V &b) noexcept {
  h.x = cardinal_exterior(h.x, a.x, b.x);
  h.y = cardinal_exterior(h.y, a.y, b.y);
  if constexpr (requires { h.z; }) { h.z = cardinal_exterior(h.z, a.z, b.z); }
  if constexpr (requires { h.w; }) { h.w = cardinal_exterior(h.w, a.w, b.w); }
  return h;
}

// Apply only to the device payload. The source scene retains the authored
// controls. Both the shared SVM table and the standalone BLAS path use this.
template<typename T>
void bezier_to_cardinal(std::vector<T> &values) noexcept {
  for (std::size_t i = 0; i + 3 < values.size(); i += 4) {
    values[i] = cardinal_exterior(values[i], values[i + 1], values[i + 2]);
    values[i + 3] = cardinal_exterior(values[i + 3], values[i + 2], values[i + 1]);
  }
}

} // namespace psycles::luisa_backend::detail
