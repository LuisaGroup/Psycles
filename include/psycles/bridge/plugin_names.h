#pragma once

#include <initializer_list>
#include <string_view>

namespace psycles::bridge {

// Old input spellings stay at the parser boundary. An unknown name is a
// possible third-party plugin, so never fold its case or reject it here.
[[nodiscard]] constexpr std::string_view integrator_id(
    std::string_view value, std::string_view builtin_key = {}) noexcept {
    if (builtin_key.empty()) builtin_key = value;
    if (builtin_key == "cycles_path") return "path";
    if (builtin_key == "direct") return "direct_lighting";
    if (builtin_key == "albedo") return "debug_albedo";
    if (builtin_key == "normal") return "debug_normal";
    if (builtin_key == "ao") return "debug_ao";
    if (builtin_key == "veach") return "veach_mlt";
    if (builtin_key == "gradient_domain") return "gdpt";
    if (builtin_key == "restir") return "restir_pt";
    if (builtin_key == "neural_radiance_cache") return "nrc";
    // Blender exports these builtins in either case.
    if (value != builtin_key) {
        constexpr std::string_view names[]{
            "path", "direct_lighting", "debug_albedo", "debug_normal", "debug_ao",
            "bdpt", "pssmlt", "mmlt", "veach_mlt", "gdpt", "restir_pt", "nrc"};
        for (const auto name : names) {
            if (builtin_key == name) return name;
        }
    }
    return value;
}

[[nodiscard]] constexpr std::string_view sampler_id(
    std::string_view value, std::string_view builtin_key) noexcept {
    for (const auto name : {"tabulated_sobol", "sobol_burley", "pmj02bn", "independent"}) {
        if (builtin_key == name) return name;
    }
    return value;
}

} // namespace psycles::bridge
