/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/schedule/renderer.h>
#include <charconv>
#include <stdexcept>
#include <string_view>

namespace psycles::examples {

// Film windows control device accumulation only. They never change the
// camera, requested crop, texture page size, or sampling sequence.
inline luisa_backend::LuisaPathTracerOptions::BatchFilm batch_film(
    std::string_view value, std::uint32_t samples, bool single_batch) {
    if (value == "off") return {};
    if (value == "auto") return {.samples = single_batch ? samples : 0u};
    const auto x = value.find('x');
    const auto extent = [](std::string_view s) {
        std::uint32_t v{};
        const auto end = s.data() + s.size();
        const auto result = std::from_chars(s.data(), end, v);
        if (result.ec != std::errc{} || result.ptr != end || !v) {
            throw std::invalid_argument("--film-tile expects auto, off or positive WIDTHxHEIGHT");
        }
        return v;
    };
    if (x == value.npos || !single_batch) {
        throw std::invalid_argument("--film-tile WIDTHxHEIGHT requires a single complete render batch");
    }
    return {.samples = samples, .tile_limit = {extent(value.substr(0, x)), extent(value.substr(x + 1u))}};
}

} // namespace psycles::examples
