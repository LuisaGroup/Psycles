#pragma once

#include "../common/device.h"
#include <psycles/scene/render.h>
#include <psycles/render/schedule/renderer.h>

#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace psycles::apps::blender {

template<typename T>
[[nodiscard]] std::optional<T> parse_unsigned(std::string_view text) {
    T result{};
  const auto parsed =
      std::from_chars(text.data(), text.data() + text.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        return std::nullopt;
    }
    return result;
}

// Own the positional argv view together with the storage for parsed options.
struct Command {
    psycles::render::LuisaVirtualTextureCacheOptions vt_options{};
    bool trace_vram = false;
    bool combined_only = false;
    bool depth_pass = false;
    std::optional<psycles::scene::PixelWindow> crop;
    std::uint32_t required_free_mib = 0u;
    psycles::render::LuisaOocAccelCacheOptions ooc_accel_options{};
    psycles::render::LuisaTextureMipMode direct_texture_mip_mode =
        psycles::render::LuisaTextureMipMode::mip0;
    std::optional<bool> spectral_override;
    std::optional<psycles::scene::SpectralMode> spectral_mode_override;
    std::optional<psycles::scene::SpectrumConfig> spectrum_override;
    std::optional<psycles::scene::SamplerConfig> sampler_override;
    std::optional<psycles::scene::IntegratorConfig> integrator_override;
    std::optional<std::uint32_t> ao_samples_override;
    std::optional<float> ao_distance_override;
    std::optional<std::uint32_t> mlt_bootstrap_override;
    std::optional<std::uint32_t> mlt_chains_override;
    std::optional<float> mlt_large_step_override;
    std::optional<float> mlt_sigma_override;
    std::optional<float> veach_manifold_prob_override;
    std::optional<float> gdpt_roughness_threshold_override;
    std::optional<float> gdpt_min_distance_override;
    std::optional<float> gdpt_alpha_override;
    std::optional<std::uint32_t> gdpt_reconstruct_mode_override;
    std::optional<std::uint32_t> gdpt_reconstruct_iters_override;
    std::optional<std::string> caustics_override;
    std::optional<bool> sms_unbiased_override;
    std::optional<std::uint32_t> sms_max_trials_override;
    psycles::apps::RenderDeviceOptions devices;
    using Parse = psycles::apps::RenderDeviceOptions::Parse;
    bool show_help = false;
    std::vector<char *> positional_argv;

    [[nodiscard]] int parse(int argc, char **argv);
    [[nodiscard]] int run();
};

} // namespace psycles::apps::blender
