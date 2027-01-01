#pragma once

#include <psycles/platform/device_features.h>
#include "../integrators/transport/manifold/plugin.h"
#include "../sensors/film/auxiliary.h"

#include "../sensors/film/light_pass.h"
#include "../world/volume_majorant_resources.h"
#include <psycles/platform/device_execution.h>
#include "../integrators/transport/direct/task.h"
#include "../integrators/transport/ris/nee_tiles.h"
#include "../integrators/transport/traversal/plan.h"
#include "stage_policy.h"
#include "../integrators/transport/volume/state.h"
#include "../sensors/camera.h"
#include "../world/lights/environment.h"
#include "../integrators/transport/traversal/shadow_intersection.h"
#include "../integrators/transport/lighting/distribution.h"
#include "../integrators/transport/lighting/tree.h"
#include "../integrators/transport/mis/light.h"
#include "../integrators/transport/surface/context.h"
#include "sorting/ray_key.h"

#include <psycles/render/integrators/integrator.h>
#include <psycles/render/samplers/sampler.h>
#include <psycles/render/spectra/spectrum.h>
#include <psycles/render/integrators/transport/surface/ray.h>
#include <psycles/render/integrators/transport/volume/guiding.h>
#include <psycles/render/world/lights/distribution.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>

namespace luisa::compute {
template <typename T> class Coroutine;
}// namespace luisa::compute

namespace psycles::render::detail {

class SurfaceCache;
struct CausticsTaskEvaluator;
class DirectLightTraceRecorder;
struct MegakernelStageProfileState;
struct PathSurfaceBucketPlan;

using RenderKernelSignature = void(Buffer<luisa::float4>, Buffer<luisa::float4>,
                                   Buffer<luisa::float4>, Buffer<luisa::float4>,
                                   Buffer<luisa::uint>, Buffer<luisa::float4>,
                                   Buffer<luisa::uint>, Buffer<luisa::float4>,
                                   Buffer<luisa::float4>,
                                   std::uint32_t, std::uint32_t,
                                   Buffer<float>,
    RenderKernelParameters);

template <typename Signature> struct RenderProgramTypes;

template <typename... Args> struct RenderProgramTypes<void(Args...)> {
    using SerialKernel = luisa::compute::Kernel2D<Args...>;
    using SerialCompiledShader = luisa::compute::Shader2D<Args...>;
    using SampleKernel = luisa::compute::Kernel3D<Args...>;
    using SampleCompiledShader = luisa::compute::Shader3D<Args...>;
    using Coroutine = luisa::compute::Coroutine<void(Args...)>;
};

using RenderSerialKernel =
    RenderProgramTypes<RenderKernelSignature>::SerialKernel;
using RenderSerialCompiledShader =
    RenderProgramTypes<RenderKernelSignature>::SerialCompiledShader;
using RenderSampleKernel =
    RenderProgramTypes<RenderKernelSignature>::SampleKernel;
using RenderSampleCompiledShader =
    RenderProgramTypes<RenderKernelSignature>::SampleCompiledShader;
using RenderCoroutine = RenderProgramTypes<RenderKernelSignature>::Coroutine;

// All data in this object exists on the host while Luisa records the kernel
// AST. Components may use ordinary C++ dispatch over it; the device still sees
// one fused path-tracing kernel and no extra Callable boundary.
struct PathKernelConfig {
    std::shared_ptr<SceneData> scene;
    CameraProgram camera{};
    bool project_secondary_footprint{};
    bool medium_emission_requires_bounce{};
    bool next_event_estimation{};
    bool use_light_tree{};
    bool reflective_caustics{};
    bool refractive_caustics{};
    bool has_filter_glossy{true};
    std::uint32_t surface_reflection_limit{};
    bool has_subsurface{};
    // Host/JIT capability only: the authored bounce count remains a kernel
    // parameter, while a scene with replacement Fast GI disabled records no
    // AO-bounce predicate, object-distance load, or endpoint transfer at all.
    bool ambient_occlusion_bounce_approximation{};
    bool path_trace_enabled{};
    DiagnosticPassStorage diagnostics{};
    // Host/JIT diagnostic policy. When false, no histogram operation or
    // device-side enable predicate is recorded. The base addresses a private
    // suffix of the existing diagnostic buffer and is independent of image
    // dimensions and dispatch chunking.
    bool surface_closure_count_histogram_enabled{};
    std::uint32_t surface_closure_count_histogram_base{};
    bool staged_surface_sorting{};
    // Graph/persistent compatibility paths retain the legacy export ABI.
    // Host wavefront uses the application's typed Extension/Handler instead.
    bool staged_surface_sort_annotation{};
    std::optional<RaySpatialGrid> staged_main_ray_order;
    // Enabled only when the chosen scheduler can run sibling tasks.
    bool parallel_surface_tasks{};
  std::shared_ptr<const SurfaceCache> surface_cache;
  std::shared_ptr<const PathSurfaceBucketPlan> cached_surface_buckets;
    std::uint32_t volume_stack_size{};
    std::uint32_t transparent_max_bounces{~0u};
    std::uint32_t max_volume_shadow_steps{1024u};
    bool camera_may_be_inside_volume{};
  std::shared_ptr<const SamplerInstance> sampler;
  std::shared_ptr<const PathVolumeStateComponent> volume_state;
  // Host specialization. The surface estimator owns the sample and
  // unscattered transfer. This camera walk deposits the complement.
  bool scattered_radiance_only{};
    LightTransportCallables light_transport;
    LightDistributionSampleCallable light_distribution_sample;
    LightTreeCallables light_tree;
    SurfaceCallables surfaces;
    std::shared_ptr<const BackgroundSamplingDistribution> background_sampling;
    std::shared_ptr<const VolumeMajorantRuntime> volume_majorants;
    // Returns the bounded hit batch as a complete value. Split kernels retain
    // that value across INTERSECT_SHADOW -> SHADE_SHADOW; synchronous consumers
    // keep it local. Storage policy is selected while recording the DSL.
    std::shared_ptr<const ShadowIntersectionComponent> intersect_shadow;
    EvaluateShadowSurfaceCallable shade_shadow_surface;
    TraceShadowCallable trace_shadow;
    const luisa::compute::Buffer<luisa::ulong> *megakernel_stage_profile_buffer{
        nullptr};
    const luisa::compute::Buffer<luisa::float4> *texture_lod_pixel_buffer{
        nullptr};
    const luisa::compute::Buffer<luisa::uint> *texture_lod_stat_buffer{
        nullptr};
    bool enable_virtual_texture_cache{false};
    bool enable_ooc_accel_cache{false};
    bool enable_ooc_instance_partition{false};
    const luisa::compute::Buffer<luisa::uint> *off_camera_partition_witness{nullptr};
    std::shared_ptr<const SpectrumInstance> spectrum;
    std::shared_ptr<const IntegratorInstance> integrator;
    bool xyz3_force_collapse{false};
    RenderTuningConfig tuning{};
    std::shared_ptr<const CausticsSolverPlugin> caustics;
    bool sms_unbiased{true};
    std::uint32_t sms_max_trials{8u};
    scene::SppmConfig sppm{};
    NeeRisTileTableBinding nee_ris_table{};
    std::shared_ptr<class PhotonMap> photon_map{};
    bool transparent_background{true};
    // Resolved device capabilities for this recording. Host/JIT branches read
    // only these booleans; kernel code never re-probes.
    core::device::FeatureSet device_features{};

    [[nodiscard]] bool is_spectral() const noexcept {
        return spectrum && spectrum->is_spectral();
    }
    [[nodiscard]] std::uint32_t spectral_dimension() const noexcept {
        return spectrum ? spectrum->dimension() : 3u;
    }
    [[nodiscard]] bool is_xyz3() const noexcept {
        return spectrum && spectrum->is_xyz3();
    }
    [[nodiscard]] bool needs_wavefront_pdf_ratio() const noexcept {
        return spectrum && scene &&
               spectrum->needs_wavefront_pdf_ratio(
                   scene->has_dispersive_materials);
    }
    [[nodiscard]] bool needs_rough_dispersion_lane_pdf() const noexcept {
        return spectrum && scene &&
               spectrum->needs_rough_dispersion_lane_pdf(
                   scene->has_dispersive_materials);
    }

    [[nodiscard]] bool caustics_active() const noexcept {
        return caustics != nullptr;
    }
    [[nodiscard]] bool tracks_caustic_receivers() const noexcept {
        return caustics && caustics->tracks_receiver();
    }
    [[nodiscard]] bool has_paged_textures() const noexcept;
    [[nodiscard]] bool inline_constant_background() const noexcept {
        if (!staged_surface_sort_annotation || path_trace_enabled || !scene) {
            return false;
        }
        if (!scene->environment_emission_is_constant ||
            scene->environment_in_light_distribution) {
            return false;
        }
        return tuning.inline_constant_background;
    }
};

struct MegakernelStageProfileState {
    static constexpr std::uint32_t stage_setup_and_film = 0u;
    static constexpr std::uint32_t stage_closest_trace = 1u;
    static constexpr std::uint32_t stage_volume_and_background = 2u;
    static constexpr std::uint32_t stage_surface_geometry = 3u;
    static constexpr std::uint32_t stage_surface_svm_shading = 4u;
    static constexpr std::uint32_t stage_nee_light_and_bsdf_eval = 5u;
    static constexpr std::uint32_t stage_bsdf_scatter = 6u;
    static constexpr std::uint32_t stage_shadow_trace = 7u;
    static constexpr std::uint32_t stage_subsurface_trace = 8u;
    static constexpr std::uint32_t stage_shadow_light_nee = 9u;
    static constexpr std::uint32_t stage_count = 10u;

    static constexpr std::uint32_t count_closest_traces = 0u;
    static constexpr std::uint32_t count_surface_shades = 1u;
    static constexpr std::uint32_t count_nee_evals = 2u;
    static constexpr std::uint32_t count_shadow_traces = 3u;
    static constexpr std::uint32_t count_subsurface_traces = 4u;
    static constexpr std::uint32_t counter_count = 5u;
    static constexpr std::uint32_t stripe_stride = 16u;
    static constexpr std::uint32_t stripe_count = 64u;

    luisa::compute::ArrayVar<luisa::ulong, stage_count> cycles;
    luisa::compute::ArrayVar<luisa::ulong, counter_count> counts;
    luisa::compute::ULong t_last;
    luisa::compute::UInt current_stage;

    void enter(std::uint32_t next_stage) noexcept {
        const auto now = luisa::compute::device_clock();
        cycles[current_stage] += now - t_last;
        t_last = now;
        current_stage = next_stage;
    }

    void bump(std::uint32_t counter_index) noexcept {
        counts[counter_index] += 1ull;
    }
};

// A zero scene population is an exact proof that the corresponding emitter
// kind can never be returned by either the flat distribution or the light
// tree. Keep this as a host-stage plan: recording a device-side kind check for
// a provably absent emitter still retains the complete component AST and makes
// kernel size depend on unsupported alternatives rather than scene
// capabilities. Positive populations remain conservative because individual
// zero-weight emitters are intentionally not inferred from aggregate counts.
struct DirectLightingStagePlan {
    bool environment{};
    bool emissive_mesh{};
    bool analytic{};

    [[nodiscard]] constexpr std::size_t size() const noexcept {
        return static_cast<std::size_t>(environment) +
               static_cast<std::size_t>(emissive_mesh) +
               static_cast<std::size_t>(analytic);
    }

    // Proposal generation is specialized per reachable emitter kind, but
    // every accepted proposal has the same shadow-transport continuation.
    // The continuation is therefore recorded exactly once whenever at least
    // one proposal stage exists, independently of the number of kinds.
  [[nodiscard]] constexpr std::size_t transport_stage_count() const noexcept {
        return size() == 0u ? 0u : 1u;
    }
};

struct PathKernelSceneStagePlan {
    // Analytic lamps are transparent path endpoints in Cycles, independently
    // of whether next-event estimation is enabled. A zero uploaded population
    // proves that neither the software intersection loop nor forward-light
    // shading can be reached.
    bool analytic_light_endpoints{};
    SceneTraversalStagePlan traversal{};
    DirectLightingStagePlan direct_lighting{};
};

[[nodiscard]] constexpr DirectLightingStagePlan
make_direct_lighting_stage_plan(bool next_event_estimation,
    bool environment_in_distribution,
    std::uint32_t emissive_triangle_count,
    std::uint32_t analytic_light_count) noexcept {
  return {.environment = next_event_estimation && environment_in_distribution,
        .emissive_mesh =
              next_event_estimation && emissive_triangle_count != 0u,
          .analytic = next_event_estimation && analytic_light_count != 0u};
}

[[nodiscard]] constexpr PathKernelSceneStagePlan
make_path_kernel_scene_stage_plan(
    bool next_event_estimation, bool environment_in_distribution,
    std::uint32_t emissive_triangle_count, std::uint32_t analytic_light_count,
    std::size_t triangle_geometry_count,
    std::size_t curve_geometry_count,
    std::optional<std::uint32_t> intersectable_analytic_light_count =
        std::nullopt,
    bool ooc_accel_cache = false) noexcept {
  const auto endpoint_light_count =
      intersectable_analytic_light_count.value_or(analytic_light_count);
  return {.analytic_light_endpoints = endpoint_light_count != 0u,
          .traversal = make_scene_traversal_stage_plan(
              triangle_geometry_count, curve_geometry_count, ooc_accel_cache),
          .direct_lighting = make_direct_lighting_stage_plan(
              next_event_estimation, environment_in_distribution,
              emissive_triangle_count, analytic_light_count)};
}

// Use the same uploaded populations for JIT recording, dispatch planning
// and stage validation. The caller supplies its actual traversal policy.
[[nodiscard]] inline PathKernelSceneStagePlan make_path_kernel_scene_stage_plan(
    const SceneData &scene, bool next_event_estimation, bool ooc_accel_cache) noexcept {
  return make_path_kernel_scene_stage_plan(
      next_event_estimation, scene.environment_in_light_distribution,
      scene.emissive_triangle_count, scene.light_count,
      scene.geometries.size(), scene.curve_geometries.size(),
      scene.intersectable_light_count, ooc_accel_cache);
}

// Keep resident emitter evaluation at the vertex. A rejected candidate
// then needs no continuation. A pageable shader keeps a separate retry
// boundary. Ready visibility rays still share the intersection stage.
[[nodiscard]] constexpr bool stage_emitter_evaluation(
    bool shared_visibility, bool occlusion_only, bool texture_replay) noexcept {
  return shared_visibility && !occlusion_only && texture_replay;
}

// Diagnostic path tracing observes events in order in the parent.
[[nodiscard]] constexpr bool
can_split_surface_tasks(bool requested, bool path_trace_enabled,
                             const PathKernelSceneStagePlan &plan) noexcept {
  return requested && !path_trace_enabled &&
         !plan.traversal.primitives.empty() &&
         plan.direct_lighting.transport_stage_count() != 0u;
}

// Host AST-construction state, never a device-side branch. Serial film
// accumulation has one writer per pixel; per-sample 3D dispatch follows
// Cycles GPU and atomically contributes each sample to the shared film.
enum class PathFilmAccumulation : std::uint8_t {
    serial,
    atomic,
    warp_reduce,
};

[[nodiscard]] inline bool simd_sample_parallel_enabled(
    const PathKernelConfig &config) noexcept {
    if (!config.scene || !static_cast<bool>(config.scene->device)) {
        return false;
    }
    if (!platform::execution_policy(config.scene->device).is_vector_cpu() ||
        config.scene->device.compute_warp_size() != 8u ||
        config.path_trace_enabled || config.parallel_surface_tasks) {
        return false;
    }
    if (config.tuning.simd_warp_width != 8u) {
        return false;
    }
    return config.tuning.simd_sample_parallel;
}

} // namespace psycles::render::detail
