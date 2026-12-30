// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string_view>

namespace psycles::render::detail {

inline constexpr std::string_view vt_extension_schema =
    "org.psycles.texture_cache";
inline constexpr std::string_view vt_extension_binding = "page_id";

inline constexpr std::string_view ooc_accel_extension_schema = "psycles.ooc_accel";
inline constexpr std::string_view ooc_accel_extension_binding = "geometry_index";

inline constexpr std::string_view ooc_part_extension_schema =
    "psycles.ooc_part";
inline constexpr std::string_view ooc_part_extension_binding =
    "cell_index";

} // namespace psycles::render::detail
