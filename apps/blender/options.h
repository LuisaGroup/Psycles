#pragma once

#include "../common/device.h"
#include <psycles/scene/render.h>
#include <psycles/render/schedule/renderer.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace psycles::apps::blender {

struct Command {
    const char *executable{};
    std::filesystem::path bundle;
    std::filesystem::path output;
    psycles::render::EngineConfig backend_options{};
    std::optional<std::uint32_t> width_override, height_override, samples_override;
    std::optional<std::uint32_t> wavefront_capacity;
    std::uint32_t progressive_chunk{};
    std::uint32_t sample_first{};
    std::optional<std::uint32_t> sample_count_override;
    std::optional<std::uint32_t> trace_x, trace_y, trace_sample;
    std::uint32_t probe_chunk_size{1u};
    bool probe_full_frame{};
    std::optional<std::filesystem::path> path_trace_output;
    std::optional<std::filesystem::path> sample_chunk_output;
    std::optional<std::filesystem::path> surface_closure_count_histogram_output;
    bool trace_vram = false;
    bool combined_only = false;
    bool depth_pass = false;
    std::optional<psycles::scene::PixelWindow> crop;
    std::uint32_t required_free_mib = 0u;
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
    [[nodiscard]] Parse parse_render_option(int &index, int argc, char **argv);

    [[nodiscard]] int parse(int argc, char **argv);
    [[nodiscard]] int run();
};

} // namespace psycles::apps::blender
