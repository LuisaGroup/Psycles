#pragma once

#include "executor.h"
#include "kernel_signature.h"
#include "memory/oidn3_readback.h"
#include "../sensors/film/pass_accessor.h"
#include "../sensors/film/oidn3/filter.h"
#include "../integrators/transport/volume/guiding_filter.h"
#include "../world/scene_data.h"

#include <psycles/render/integrators/integrator.h>
#include <psycles/render/samplers/sampler.h>
#include <psycles/render/spectra/spectrum.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace psycles::render::detail {

struct BackgroundSamplingDistribution;

struct PathDiagnosticBufferLayout {
    std::size_t path_trace_slot_count{};
    std::size_t surface_closure_count_histogram_base{};
    std::size_t surface_closure_count_histogram_slot_count{};
    std::size_t allocation_slot_count{};
};

[[nodiscard]] PathDiagnosticBufferLayout path_diagnostic_buffer_layout(
    const EngineConfig &options) noexcept;

[[nodiscard]] bool valid_transport_settings(
    const SceneData &scene, const RenderSettings &settings) noexcept;

class DeviceSession final : public scene::RenderSession {
    friend struct TileGuidingTestAccess;

private:
    std::shared_ptr<SceneData> _scene;
    std::shared_ptr<const FilmPassAccessorGpu> _film_pass_accessor;
    EngineConfig _options;
    RenderSettings _settings;
    CameraDesc _camera;
    PixelWindow _window;
    Stream _stream;
    Buffer<luisa::float4> _combined;
    // The first optional plane spans all contributions to the current
    // camera sample, including deferred shadow work and replayed texture hits.
    // An optional second plane carries either the raw sum and retained
    // luminance (hue), or the excess sum and scaled sensor moment (consistent).
    // Consistent mode keeps the bounded sum in _combined and resolves to
    // the first scratch plane after the last complete sample of each call.
    // For an unrestricted complementary walk, plane 0 is the resolved
    // sum and plane 1 persists the independent walk across reconstructions.
    Buffer<luisa::float4> _sample_combined;
    bool _sample_response_layers{};
    using FilmMode = scene::FilmSampleLimit::Mode;
    FilmMode _sample_response_mode{FilmMode::sensor};
    std::optional<luisa::compute::Shader1D<
        Buffer<luisa::float4>, Buffer<luisa::float4>, luisa::uint, luisa::uint,
        luisa::uint, float, luisa::float3, luisa::float3, luisa::float3>> _sample_response;
    Buffer<luisa::float4> _normal;
    Buffer<luisa::float4> _albedo;
    std::unique_ptr<oidn3::Filter> _spatial_denoiser;
    std::unique_ptr<scheduler::OidnReadback> _spatial_readback;
    Buffer<luisa::float4> _light_passes;
    Buffer<luisa::uint> _sample_count;
    Buffer<luisa::float4> _volume_guiding_raw;
    Buffer<luisa::uint> _volume_guiding_denoised;
    Buffer<luisa::uint> _volume_guiding_intermediate;
    Buffer<luisa::float4> _path_trace;
    Buffer<luisa::float4> _diagnostic_aovs;
    Buffer<luisa::float4> _lod_telemetry_pixels;
    Buffer<luisa::uint> _lod_telemetry_stats;
    Buffer<luisa::uint> _nee_ris_tile_m;
    Buffer<luisa::uint> _nee_ris_tile_stats;
    std::optional<luisa::compute::Shader1D<luisa::compute::Buffer<luisa::float4>,
                                           luisa::uint>>
        _clear_lod_pixels_shader;
    std::optional<luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>,
                                           luisa::uint>>
        _clear_lod_stats_shader;
    std::shared_ptr<const SpectrumInstance> _spectrum;
    std::shared_ptr<SamplerInstance> _sampler;
    std::shared_ptr<IntegratorInstance> _integrator;
    Buffer<float> _pixel_filter_table;
    Buffer<luisa::uint> _sample_mismatch_flag;
    Buffer<luisa::uint> _off_camera_partition_witness;
    Buffer<float> _resolved_pass_staging;
    std::vector<float> _resolved_pass_host;
    // Second host pass buffer for OPT-19 cross-pass ping-pong: lets the CPU
    // emit pass p while the device resolves and downloads pass p+1.
    std::vector<float> _resolved_pass_host_secondary;
    std::size_t _allocated_pixel_count{};
    std::size_t _allocated_path_trace_slots{};
    std::size_t _allocated_diagnostic_aov_slots{};
    std::size_t _allocated_lod_pixel_slots{};
    std::size_t _allocated_nee_ris_slots{};
    std::uint64_t _built_lod_pixel_buffer_handle{
        luisa::compute::invalid_resource_handle};
    std::uint64_t _built_lod_stat_buffer_handle{
        luisa::compute::invalid_resource_handle};
    std::uint64_t _built_nee_ris_tile_m_handle{
        luisa::compute::invalid_resource_handle};
    std::uint64_t _built_nee_ris_tile_stats_handle{
        luisa::compute::invalid_resource_handle};
    scene::PixelFilter _allocated_filter{scene::PixelFilter::box};
    float _allocated_filter_width{-1.0f};
    float _allocated_filter_sigma{-1.0f};
    scene::CameraModelKind _allocated_model_kind{scene::CameraModelKind::standard};
    std::shared_ptr<const scene::CompoundLens> _allocated_lens;
    scene::OpenCvPinholeCoefficients _allocated_opencv_pinhole{};
    scene::EquidistantCoefficients _allocated_equidistant{};
    std::shared_ptr<const BackgroundSamplingDistribution> _background_sampling;
    std::shared_ptr<const VolumeMajorantRuntime> _volume_majorants;
    std::uint32_t _total_aa_samples{};
    std::uint32_t _rendered_samples{};
    bool _nee_ris_initialized_for_film{false};
    bool _nee_ris_table_frozen{false};
    std::uint32_t _nee_ris_probe_spp{0u};
    std::uint32_t _configured_nee_ris_max_candidates{1u};
    RenderKernelParameters _kernel_parameters{};
    SessionKernelSignature _kernel_signature{};
    std::shared_ptr<class PhotonMap> _photon_map;
    std::shared_ptr<CustomIntegratorRunner> _custom_integrator_runner;
    PathKernelExecutor _render_executor;
    std::unique_ptr<VolumeGuidingFilter>
        _volume_guiding_filter;
    bool _path_trace_delivered{false};
    std::optional<scene::RenderSampleTimings> _last_render_timings;
    std::atomic_bool _cancelled{false};
    std::uint64_t _executor_build_count{0u};
    std::uint64_t _built_structural_generation{0u};
    std::uint64_t _synced_scene_revision{0u};

public:
    [[nodiscard]] std::uint64_t executor_build_count()
        const noexcept override {
        return _executor_build_count;
    }

private:
    void refresh_environment_and_volume_runtime();
    [[nodiscard]] std::size_t pixel_count() const noexcept;
    void prepare_pass_staging();
    void validate_camera_support(const SessionKernelSignature &signature) const;
    void prepare_camera_sample_table(const RenderSettings &settings);
    void prepare_film_buffers(std::size_t count, const RenderSettings &settings,
                              bool clear_now = true);
    void clear_film_buffers(std::size_t count);
    [[nodiscard]] SessionKernelSignature update_kernel_parameters(
        const RenderSettings &settings);
    [[nodiscard]] bool audit_runner_depth_memory(
        const SessionKernelSignature &signature,
        std::size_t count,
        RunnerMemoryAuditPhase phase,
        std::uint64_t *out_full_residency_target = nullptr);
    void initialize_executor(const SessionKernelSignature &signature,
                             std::size_t count, bool clear_film_on_build,
                             bool skip_vt_preflight = false);
    void initialize(const RenderSettings &settings,
                    const CameraDesc *camera_override = nullptr);
    [[nodiscard]] bool write_passes(scene::OutputSink &output);
    void deliver_path_trace();
    void deliver_surface_closure_count_histogram();
    void deliver_texture_lod_telemetry();

  public:
    DeviceSession(
        std::shared_ptr<SceneData> scene,
        EngineConfig options,
        const RenderSettings &settings,
        std::shared_ptr<const FilmPassAccessorGpu> film_pass_accessor);

    void reset(const RenderSettings &settings) override;
    bool update_camera(
        const CameraDesc &camera,
        const RenderSettings &settings) override;
    bool render_samples(
        const SampleRange &samples,
        scene::OutputSink &output) override;
    void cancel() noexcept override;
    [[nodiscard]] std::optional<scene::RenderSampleTimings>
    last_render_timings() const noexcept override;
};

}// namespace psycles::render::detail
