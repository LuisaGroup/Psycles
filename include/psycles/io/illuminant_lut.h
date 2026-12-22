// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <psycles/io/linear_light.h>
#include <cstdint>

namespace psycles::io::illuminants {
// RGB illuminants use max(R,G,B) == 0.5 after normalization. Only the
// adjacent planes are reachable. This is NOT a table for surface albedo.
inline constexpr unsigned edge=64, planes=2, faces=3;
inline constexpr unsigned profiles=4, samples=471;
inline constexpr unsigned plane=edge*edge, entries=faces*planes*plane;
inline constexpr unsigned blend_index=samples;
static_assert(static_cast<unsigned>(LinearLightSpace::rec709)==0 &&
              static_cast<unsigned>(LinearLightSpace::aces2065_1)==1 &&
              static_cast<unsigned>(LinearLightSpace::display_p3)==2 &&
              static_cast<unsigned>(LinearLightSpace::rec2020)==3);
// xyz are sigmoid coefficients for wavelengths in nm. Pack the sampled
// illuminant and z fraction into unused w slots to avoid extra allocations.
[[nodiscard]] Vec4f entry(unsigned profile, unsigned index) noexcept;
[[nodiscard]] float evaluate(LinearLightSpace space, Vec3f rgb, float lambda_nm) noexcept;
} // namespace psycles::io::illuminants
