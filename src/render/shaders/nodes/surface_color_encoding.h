#pragma once

#include <psycles/platform/device_types.h>

namespace psycles::render::detail {

using namespace platform::device_types;

[[nodiscard]] Float srgb_to_linear(Float value) noexcept;
[[nodiscard]] Float3 srgb_to_linear(Float3 value) noexcept;

}// namespace psycles::render::detail
