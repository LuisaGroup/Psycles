#pragma once

#include <psycles/compiler/graph/shader_frontend.h>
#include <psycles/scene/render.h>

#include <initializer_list>
#include <string_view>

namespace psycles::adapter {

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
            "sppm", "bdpt", "pssmlt", "mmlt", "veach_mlt", "gdpt", "restir_pt", "nrc"};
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

[[nodiscard]] constexpr std::string_view spectrum_id(
    std::string_view value, std::string_view builtin_key = {}) noexcept {
    if (builtin_key.empty()) builtin_key = value;
    if (builtin_key == "none" || builtin_key == "srgb") return "srgb";
    if (builtin_key == "hero4" || builtin_key == "hero_4") return "hero_4";
    if (builtin_key == "hero8" || builtin_key == "hero_8") return "hero_8";
    if (builtin_key == "xyz3" || builtin_key == "one") return builtin_key;
    return value;
}

[[nodiscard]] inline scene::SpectrumConfig spectrum_config(scene::SpectralMode mode) {
    using enum scene::SpectralMode;
    return {.plugin_name = mode == xyz3 ? "xyz3" : mode == hero4 ? "hero_4" : "srgb"};
}

// Preserve the three historical metadata labels for CLI log consumers.
[[nodiscard]] constexpr scene::SpectralMode spectral_mode(std::string_view name) noexcept {
    using enum scene::SpectralMode;
    return name == "srgb" ? none : name == "xyz3" ? xyz3 : hero4;
}

// Each caller owns its registrations. Constructing the compiler alone never
// loads a format adapter or registers a global plugin.
[[nodiscard]] compiler::ShaderFrontendRegistry make_graph_registry();

} // namespace psycles::adapter
