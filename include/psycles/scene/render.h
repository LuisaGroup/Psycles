#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <psycles/scene/scene.h>

namespace psycles::contract {

enum class PassKind : std::uint16_t {
    combined,
    depth,
    normal,
    position,
    albedo,
    emission,
    diffuse_direct,
    diffuse_indirect,
    glossy_direct,
    glossy_indirect,
    transmission_direct,
    transmission_indirect,
    volume_direct,
    volume_indirect,
    mist,
    shadow_catcher,
    cryptomatte_object,
    cryptomatte_material,
    denoising_normal,
    denoising_albedo,
    sample_count,
    aov_color,
    aov_value,
    glossy_color,
    transmission_color,
    environment,
    geometric_normal,
    object_id,
    // Additive radiance from refractive photon gathering, before display.
    sppm_caustic,
    sppm_volume_caustic
};

struct PassRequest {
    PassKind kind{PassKind::combined};
    std::string name;
    std::string light_group;
    std::uint32_t channels{4u};
};

struct ImageExtent {
    std::uint32_t width{};
    std::uint32_t height{};
};

struct PixelWindow {
    std::uint32_t x{};
    std::uint32_t y{};
    std::uint32_t width{};
    std::uint32_t height{};
};

// Matches the reconstruction filters exposed by Cycles. The filter is part of
// the camera sampling contract: it changes primary-ray raster positions and
// therefore must be evaluated by the Luisa program, not applied as a host-side
// post-process.
enum class PixelFilter : std::uint8_t {
    box,
    gaussian,
    blackman_harris,
    // 16-bin truncated Gaussian on [-1, 1] pixels with sigma = width/3.
    truncated_gaussian,
    // Separable finite Gaussian with the boundary density subtracted.
    // Width denotes the support radius, and sigma is measured in pixels.
    edge_subtracted_gaussian,
};

enum class DirectLightSampling : std::uint8_t {
    multiple_importance_sampling,
    forward_path_tracing,
    next_event_estimation
};

enum class CausticsMethod : std::uint8_t {
    none,
    mnee,
    sms,
    sppm
};

// Stochastic progressive photon mapping for selected caustic paths.
// A budget of zero emits one photon per render-window pixel per iteration.
// Radii use the same world-space units as positions in the scene snapshot.
struct SppmConfig {
    std::uint32_t photons_per_iteration{};
    float initial_radius{0.01f};
    bool statistics{false};
    bool volume{false};
    // Zero inherits the surface radius. Each domain has its own photon map.
    float volume_radius{};
    // Supply-side streaming RIS candidates per photon (0 = auto, 1 = off, 2..128 = fixed).
    std::uint32_t ris_candidates{0u};
    // Closed-loop caster-block guiding with projective screen-area/frustum prior.
    bool guiding{true};
    // Use the sampled world instead of marked analytic emitters. This
    // proposal is independent of the analytic-light RIS block hierarchy.
    bool environment_only{false};

    [[nodiscard]] bool operator==(const SppmConfig &) const noexcept = default;
};

enum class SpectralMode : std::uint8_t {
    none,
    hero4,
    xyz3
};

enum class SpectrumKind : std::uint8_t {
    srgb,
    xyz3,           // 3-channel CIE XYZ-importance-sampled spectral transport (Float3)
    hero_4,         // 4-wavelength Hero Wavelength Spectral Sampling (Float4)
    hero_8,         // 8-wavelength Hero Wavelength Spectral Sampling (2x Float4)
    one_wavelength, // 1-wavelength single-hero spectral transport (Float)
    custom
};

// An immutable film response, independent of the wavelength sampling strategy.
// Each nonempty entry contains the channel responses at 1 nm intervals
// from 360 through 830 nm, normalized to the incident radiance units. An
// empty vector selects CIE 1931 sensitivities with a calibrated transform.
struct SpectralDetector {
    std::vector<Vec3f> sensitivity;
    std::array<Vec3f, 3> to_rgb;
};

struct SpectrumConfig {
    SpectrumKind kind{SpectrumKind::srgb};
    std::string plugin_name;
    float lambda_min_nm{360.0f};
    float lambda_max_nm{830.0f};
    std::shared_ptr<const SpectralDetector> detector;

    [[nodiscard]] bool operator==(const SpectrumConfig &) const noexcept = default;
};

enum class SamplerKind : std::uint8_t {
    tabulated_sobol, // default: exact Cycles 5.3 parity
    sobol_burley,    // zero-table Owen-scrambled Sobol-Burley
    pmj02bn,         // screen-space blue-noise PMJ02BN (low-spp viewport quality)
    independent,     // counter-based PCG / Hash-Prospector baseline
    custom
};

struct SamplerConfig {
    SamplerKind kind{SamplerKind::tabulated_sobol};
    std::string plugin_name;

    [[nodiscard]] bool operator==(const SamplerConfig &) const noexcept = default;
};

enum class IntegratorKind : std::uint8_t {
    cycles_path = 0u,
    direct_lighting = 1u,
    debug_albedo = 2u,
    debug_normal = 3u,
    debug_ao = 4u,
    bdpt = 5u,
    pssmlt = 6u,
    mmlt = 7u,
    veach_mlt = 8u,
    gdpt = 9u,
    restir_pt = 10u,
    nrc = 11u,
    custom = 255u
};

struct IntegratorConfig {
    IntegratorKind kind{IntegratorKind::cycles_path};
    std::string plugin_name;
    std::uint32_t ao_samples{1u};
    float ao_distance{1.0f};
    std::int32_t bdpt_debug_s{-1};
    std::int32_t bdpt_debug_t{-1};
    std::uint32_t mlt_bootstrap_samples{65536u};
    std::uint32_t mlt_num_chains{0u};
    float mlt_large_step_prob{0.3f};
    float mlt_sigma{0.01f};
    float veach_bidir_prob{0.35f};
    float veach_lens_prob{0.25f};
    float veach_caustic_prob{0.20f};
    float veach_multichain_prob{0.10f};
    float veach_manifold_prob{0.10f};
    float veach_lens_r1{0.1f};
    float veach_lens_r2{0.05f};
    float veach_caustic_r1{0.0001f};
    float veach_caustic_r2{0.1f};
    std::uint32_t veach_manifold_max_iters{20u};
    float veach_manifold_tol{1.0e-5f};
    float veach_manifold_step_scale{1.0f};
    float gdpt_roughness_threshold{0.2f};
    float gdpt_min_distance{0.1f};
    float gdpt_alpha{0.2f};
    std::uint32_t gdpt_reconstruct_mode{0u}; // 0=L2 (unbiased), 1=L1 IRLS, 2=primal-only, 3=raw Gx, 4=raw Gy
    std::uint32_t gdpt_reconstruct_iters{100u};
    float gdpt_l1_eps{1.0e-4f};
    std::uint32_t restir_spatial_rounds{3u};
    std::uint32_t restir_spatial_neighbors{6u};
    float restir_spatial_radius{24.0f};
    std::uint32_t restir_m_cap{20u};
    bool restir_temporal_reuse{false};
    float restir_roughness_threshold{0.2f};
    float restir_min_distance{0.1f};
    float nrc_learning_rate{1.0e-2f};
    float nrc_ema_decay{0.99f};
    float nrc_area_spread_threshold{0.01f};
    std::uint32_t nrc_train_batch_size{4096u};
    std::uint32_t nrc_train_steps_per_pass{4u};
    std::uint32_t nrc_warmup_steps{16u};
    std::uint32_t nrc_hash_table_log2{15u};
    std::uint32_t nrc_train_suffix_bounces{4u};
    bool nrc_self_training{true};
    bool nrc_persist_weights{true};
    std::uint32_t nrc_mode{0u}; // 0=standard NRC, 1=cache_vis (primary hit), 2=path_only
    // Opt into the transport cache on the ordinary Cycles path. The
    // standalone NRC estimator remains an independent comparison entry.
    bool use_nrc{false};

    [[nodiscard]] constexpr bool caches_path() const noexcept {
        return use_nrc && (nrc_mode & 0xffu) != 2u;
    }

    [[nodiscard]] bool operator==(const IntegratorConfig &) const noexcept = default;
};

// Transport controls are part of the render contract, not backend tuning.
// A scene imported from Blender must carry the same values that Cycles uses so
// a backend cannot silently render with convenient hard-coded limits.
struct PathIntegratorSettings {
    std::uint32_t max_bounces{12u};
    std::uint32_t min_bounces{};
    std::uint32_t diffuse_bounces{4u};
    std::uint32_t glossy_bounces{4u};
    std::uint32_t transmission_bounces{12u};
    std::uint32_t volume_bounces{};
    std::uint32_t transparent_min_bounces{};
    std::uint32_t transparent_max_bounces{8u};
    // Effective Cycles Fast GI replacement state. Blender's authored
    // use_fast_gi/method/world controls are resolved by the scene adapter so
    // every backend observes the same transport contract as
    // KernelIntegrator::ao_bounces rather than reinterpreting UI policy.
    std::uint32_t ambient_occlusion_bounces{};
    float ambient_occlusion_factor{};
    float ambient_occlusion_additive_factor{};
    float ambient_occlusion_distance{10.0f};
    float sample_clamp_direct{};
    float sample_clamp_indirect{};
    // Blender exposes this as `blur_glossy`; Cycles stores the same scene
    // value as Integrator::filter_glossy and converts it to a reciprocal
    // device threshold during scene synchronization. Zero disables filtering.
    float filter_glossy{};
    // Cycles uses film exposure when converting the UI light-sampling
    // threshold into the device-side shadow-ray roulette threshold.
    float film_exposure{1.0f};
    float light_sampling_threshold{0.01f};
    bool reflective_caustics{true};
    bool refractive_caustics{true};
    bool use_light_tree{false};
    bool spectral_rendering{false};
    SpectralMode spectral_mode{SpectralMode::none};
    SpectrumConfig spectrum{};
    SamplerConfig sampler{};
    IntegratorConfig integrator_config{};
    CausticsMethod caustics_method{CausticsMethod::mnee};
    bool sms_unbiased{true};
    std::uint32_t sms_max_trials{8u};
    SppmConfig sppm{};
    DirectLightSampling direct_light_sampling{
        DirectLightSampling::multiple_importance_sampling};
    // Optional event budget shared by diffuse and glossy reflections. A
    // transmission consumes only the transmission and total limits. Unlike
    // Cycles socket values this is an actual event count. Zero disables it.
    std::uint32_t surface_reflection_limit{};
    // Pre-shadow NEE streaming RIS candidates per bounce (0 = auto, 1 = off, 2..64 = M).
    std::uint32_t nee_ris_candidates{0u};
    // Per-16x16 screen-tile x depth-band adaptive NEE RIS gated by early probe ESS and visibility survival.
    bool nee_ris_adaptive{true};
    // By default maximum bounce counts follow the Cycles UI, where zero
    // still permits direct illumination. Other frontends can specify the
    // total number of scattering events, including the first one. This
    // does not change transparency limits or the roulette threshold.
    bool maximum_bounces_include_direct{false};
};

[[nodiscard]] inline SpectrumConfig effective_spectrum_config(
    const PathIntegratorSettings &settings) noexcept {
    if (settings.spectrum.kind != SpectrumKind::srgb ||
        !settings.spectrum.plugin_name.empty()) {
        return settings.spectrum;
    }
    if (settings.spectral_mode == SpectralMode::xyz3) {
        SpectrumConfig cfg{};
        cfg.kind = SpectrumKind::xyz3;
        return cfg;
    }
    if (settings.spectral_mode == SpectralMode::hero4 ||
        settings.spectral_rendering) {
        SpectrumConfig cfg{};
        cfg.kind = SpectrumKind::hero_4;
        return cfg;
    }
    SpectrumConfig cfg{};
    cfg.kind = SpectrumKind::srgb;
    return cfg;
}

[[nodiscard]] inline SpectralMode effective_spectral_mode(
    const PathIntegratorSettings &settings) noexcept {
    if (settings.spectrum.kind != SpectrumKind::srgb ||
        !settings.spectrum.plugin_name.empty()) {
        switch (settings.spectrum.kind) {
            case SpectrumKind::srgb:
                return settings.spectrum.plugin_name.empty()
                           ? SpectralMode::none
                           : SpectralMode::hero4;
            case SpectrumKind::xyz3:
                return SpectralMode::xyz3;
            case SpectrumKind::hero_4:
            case SpectrumKind::hero_8:
            case SpectrumKind::one_wavelength:
            case SpectrumKind::custom:
                return SpectralMode::hero4;
        }
    }
    if (settings.spectral_mode != SpectralMode::none) {
        return settings.spectral_mode;
    }
    return settings.spectral_rendering ? SpectralMode::hero4
                                       : SpectralMode::none;
}

// Filter textures after a diffuse or rough scattering event. A projected
// footprint reconstructs a pixel at the new hit when the camera differential
// is no longer correlated with the sampled direction.
enum class SecondaryFootprint : std::uint8_t { ray_cone, projected };

// Optional per-camera-sample RGB sensor saturation for Combined. Rows take
// scene-linear RGB to the sensor primaries. A single scale is applied to all
// three color channels using the exposed sensor maximum. Alpha, coverage,
// auxiliary passes and the integrator's per-event light clamps are independent.
struct FilmSampleLimit {
    float max_component{};
    Vec3f red{1.f, 0.f, 0.f};
    Vec3f green{0.f, 1.f, 0.f};
    Vec3f blue{0.f, 0.f, 1.f};
    enum class Mode : std::uint8_t {
        sensor,     // PBRT per-sample maxcomponentvalue (default).
        hue,        // Preserve raw chromaticity with bounded luminance.
        consistent  // Recover supported residual energy at film resolve.
    };
    Mode mode{Mode::sensor};

    [[nodiscard]] constexpr std::size_t scratch_planes() const noexcept {
        return mode == Mode::sensor ? 1u : 2u;
    }
};

struct RenderSettings {
    ImageExtent full_extent;
    PixelWindow window;
    std::uint32_t seed{};
    bool transparent_background{false};
    PixelFilter pixel_filter{PixelFilter::box};
    float filter_width{1.0f};
    float pass_alpha_threshold{0.5f};
    PathIntegratorSettings integrator;
    std::vector<PassRequest> passes;
    // Trace texture footprints per AA stratum. The legacy setting uses a
    // full pixel for every sample, including progressive sample ranges.
    bool sample_scaled_differentials{false};
    SecondaryFootprint secondary_footprint{SecondaryFootprint::ray_cone};
    float filter_sigma{0.5f};
    std::optional<FilmSampleLimit> sample_limit;
};

struct SampleRange {
    std::uint32_t first{};
    std::uint32_t count{};
    std::uint32_t offset{};
    // Total AA samples for the render, not the size of this progressive
    // dispatch. Sampling tables and other whole-sequence state must be
    // derived from this value so chunking does not change the random stream.
    std::uint32_t total{};
};

struct PassTile {
    PassRequest pass;
    PixelWindow window;
    ImageExtent full_extent;
    std::span<const float> pixels;
};

class OutputSink {

public:
    virtual ~OutputSink() noexcept = default;
    virtual void begin(const RenderSettings &settings) = 0;
    virtual void write(const PassTile &tile) = 0;
    virtual void end(bool cancelled) = 0;
};

struct RenderDiagnostic {
    std::string message;
};

struct SceneUpdateResult {
    bool updated{false};
    bool requires_session_reset{false};
    bool blas_rebuilt{false};
    bool tlas_rebuilt{false};
    bool lights_rebuilt{false};
    bool materials_rebuilt{false};
    bool runtime_parameters_updated{false};
    std::uint64_t applied_changes{};
    std::uint64_t new_revision{};
    std::vector<RenderDiagnostic> diagnostics;
};

class CompiledScene {

public:
    virtual ~CompiledScene() noexcept = default;
    [[nodiscard]] virtual std::uint64_t source_revision() const noexcept = 0;
    [[nodiscard]] virtual SceneUpdateResult apply_delta(
        const SceneSnapshot &snapshot,
        const SceneDelta &delta,
        std::uint64_t change_mask) {
        (void)snapshot;
        (void)delta;
        (void)change_mask;
        return {};
    }
    [[nodiscard]] virtual std::uint64_t blas_build_count() const noexcept {
        return 0u;
    }
    [[nodiscard]] virtual std::uint64_t tlas_build_count() const noexcept {
        return 0u;
    }
};

struct SceneCompilation {
    std::unique_ptr<CompiledScene> scene;
    std::vector<RenderDiagnostic> diagnostics;

    [[nodiscard]] bool ok() const noexcept { return scene != nullptr; }
};

struct RenderSampleTimings {
    double integration_seconds{};
    double pass_output_seconds{};
    double render_call_seconds{};
};

class RenderSession {

public:
    virtual ~RenderSession() noexcept = default;
    virtual void reset(const RenderSettings &settings) = 0;
    virtual bool update_camera(
        const CameraDesc &camera,
        const RenderSettings &settings) {
        (void)camera;
        (void)settings;
        return false;
    }
    virtual bool render_samples(const SampleRange &samples, OutputSink &output) = 0;
    virtual void cancel() noexcept = 0;
    [[nodiscard]] virtual std::optional<RenderSampleTimings>
    last_render_timings() const noexcept {
        return std::nullopt;
    }
    [[nodiscard]] virtual std::uint64_t executor_build_count() const noexcept {
        return 0u;
    }
};

class RendererBackend {

public:
    virtual ~RendererBackend() noexcept = default;
    [[nodiscard]] virtual SceneCompilation compile_scene(
        const SceneSnapshot &snapshot) = 0;
    [[nodiscard]] virtual std::unique_ptr<RenderSession> create_session(
        const CompiledScene &scene,
        const RenderSettings &settings) = 0;
};

}// namespace psycles::contract
