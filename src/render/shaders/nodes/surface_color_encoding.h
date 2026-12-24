#pragma once

#include <psycles/render/dsl/types.h>

namespace psycles::render::detail {

[[nodiscard]] Float srgb_to_linear(Float value) noexcept;
[[nodiscard]] Float3 srgb_to_linear(Float3 value) noexcept;

}// namespace psycles::render::detail
