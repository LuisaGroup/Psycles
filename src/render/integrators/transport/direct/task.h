#pragma once

#include "../traversal/shadow_intersection.h"
#include "../../../lights/lighting.h"
#include "../../../lights/nee_ris_tile_table.h"

#include <psycles/render/spectra/spectrum.h>

#include <functional>
#include <memory>
#include <optional>
#include <type_traits>

namespace psycles::render::detail {

struct PathKernelConfig;
struct PathSampleContext;
struct DirectLightTransportState;
class DirectLightEmissionComponent;

[[nodiscard]] ShadowTraceEmitter make_resident_shadow_trace(
    const PathSampleContext &sample, bool volume = false) noexcept;

// Minimal state crossing the surface -> shadow-work boundary. Material
// closures and surface temporaries deliberately do not escape this record:
// proposal generation reduces them to an unshadowed contribution and two
// light-pass weights before publication.
struct DirectLightTaskCall {
  luisa::float3 ray_origin{};
  luisa::float3 ray_direction{};
  // Before SHADE_LIGHT_NEE this is the receiving BSDF factor in the local
  // light-sample domain. That stage multiplies the deferred light shader,
  // applies roulette in that same domain, then replaces the field with the
  // complete path-space unshadowed contribution.
  luisa::float3 unshadowed_contribution{};
  // Path throughput is deliberately separate from the roulette domain.
  // Cycles evaluates light termination before multiplying by path throughput.
  luisa::float3 nee_path_throughput{};
  luisa::float3 light_shader{};
  // Running shadow-path throughput. INTERSECT_SHADOW never mutates it;
  // SHADE_SHADOW alone applies transparent closure extinction.
  luisa::float3 shadow_throughput{};
  luisa::float3 diffuse_weight{};
  luisa::float3 glossy_weight{};
  float ray_minimum{};
  float ray_maximum{};
  float ray_dP{};
  float ray_dD{};
  float ray_time{};
  float light_terminate_sample{};
  luisa::uint sample_index{};
  luisa::uint rng_hash{};
  luisa::uint rng_offset{};
  luisa::uint source_object{};
  luisa::uint source_primitive{};
  luisa::uint light_object{};
  luisa::uint light_primitive{};
  luisa::uint constant_light_shader{};
  luisa::uint shader_flags{};
  luisa::uint pixel{};
  luisa::uint path_depth{};
  luisa::uint path_flags{};
  luisa::uint path_visibility{};
  float shadow_mis_weight{1.f};
  // Both lanes are already 16-bit counters in the staged queue.
  std::uint16_t diffuse_depth{};
  std::uint16_t glossy_depth{};
  // Original IntegratorShadowState stores both counters as uint16_t. Keep
  // that domain and the existing record footprint instead of rounding a new
  // uint32 field up to another 16-byte block in the array-of-structs path.
  std::uint16_t transparent_depth{};
  std::uint16_t portal_depth{};
  luisa::uint transmission_depth{};
  luisa::uint volume_bounds_bounce{};
};

static_assert(std::is_trivially_copyable_v<DirectLightTaskCall>);
// This is the invariant shadow-path state. The four-hit traversal batch is
// deliberately not a member: it is live only on the
// INTERSECT_SHADOW -> SHADE_SHADOW edge, while a fused shadow consumer never
// needs it at all. Keeping the types disjoint makes that lifetime true before
// optimization instead of relying on aggregate DCE.
static_assert(sizeof(DirectLightTaskCall) == 224u);

struct DirectLightTaskFilm {
  const BufferFloat4 &combined;
  const BufferFloat4 &light_passes;
  const BufferFloat4 &volume_guiding_raw;
};

// The SHADE_SHADOW transition is a total, disjoint state transition:
//
//   transparent hit -> continue_shadow
//   miss            -> visible
//   opaque hit      -> neither (occluded terminal)
//
// Keeping the two terminal outcomes explicit avoids encoding scheduler
// control in a renderer-specific sentinel or conflating a visible miss with
// an opaque termination.
struct DirectLightShadowStep {
  Bool continue_shadow;
  Bool visible;
};

// Finalizes one light sample without changing its roulette measure. The local
// unshadowed value determines survival and inverse probability; path
// throughput is applied exactly once, after that decision.
[[nodiscard]] Float3 finalize_direct_light_sample(
    const LightSampleRouletteCallable &light_sample_roulette,
    Float3 local_unshadowed, Float3 path_throughput,
    Float light_terminate_sample, Float inverse_threshold) noexcept;

[[nodiscard]] SampledSpectrum finalize_direct_light_sample_spectral(
    const LightSampleRouletteCallable &light_sample_roulette,
    const SampledSpectrum &local_unshadowed,
    const SampledSpectrum &path_throughput, Bool secondary_terminated,
    Float light_terminate_sample, Float inverse_threshold) noexcept;

struct DirectLightTaskEvaluator {
  std::shared_ptr<const ShadowIntersectionComponent> intersect_shadow;
  EvaluateShadowSurfaceCallable shade_shadow_surface;
  TraceShadowCallable trace_shadow;
  LightSampleRouletteCallable light_sample_roulette;
  ClampLightContributionCallable clamp_contribution;
  std::shared_ptr<const DirectLightEmissionComponent> light_emission;
  std::shared_ptr<const SpectrumInstance> spectrum;
  std::shared_ptr<const OocInstancePartitionCache> ooc_part_cache;
  bool defer_mis{};
  std::shared_ptr<const SceneData> photon_scene;
  bool volume_guiding{};
  NeeRisTileTableBinding nee_ris_table{};

  [[nodiscard]] bool is_spectral() const noexcept {
    return spectrum && spectrum->is_spectral();
  }

  [[nodiscard]] Var<ShadowTraceResultCall>
  trace(const Var<DirectLightTaskCall> &task,
        const Var<RenderKernelParameters> &parameters,
        const PathSampleContext *sample = nullptr) const noexcept;
  void trace_shadow_loop(
      Var<DirectLightTaskCall> &task,
      const Var<RenderKernelParameters> &parameters, Bool &active,
      Bool &visible, bool is_coro,
      const std::function<void(Expr<luisa::uint>)> &vt_wait_resident = {},
      DirectLightSpectrumExtension *spectral = nullptr,
      const std::function<void(Expr<luisa::uint>)> &ooc_wait_resident = {},
      const std::function<void(Expr<luisa::uint>)> &part_wait_resident = {})
      const noexcept;
  void
  trace_spectral(Var<DirectLightTaskCall> &task,
                 DirectLightSpectrumExtension &spectral,
                 const Var<RenderKernelParameters> &parameters, Bool &visible,
                 const std::function<void(Expr<luisa::uint>)> &vt_wait_resident =
                     {}) const noexcept;
  // The production coroutine driver. The traversal batch is live only on
  // the INTERSECT_SHADOW -> SHADE_SHADOW edge, never in the invariant task.
  void
  trace_staged(Var<DirectLightTaskCall> &task,
               const Var<RenderKernelParameters> &parameters, Bool &active,
               Bool &visible,
               const std::function<void(Expr<luisa::uint>)> &vt_wait_resident =
                   {},
               DirectLightSpectrumExtension *spectral = nullptr,
               const std::function<void(Expr<luisa::uint>)> &ooc_wait_resident =
                   {},
               const std::function<void(Expr<luisa::uint>)> &part_wait_resident =
                   {}) const noexcept;
  [[nodiscard]] Bool
  shade_light_nee(Var<DirectLightTaskCall> &task,
                  const Var<RenderKernelParameters> &parameters,
                  UInt *vt_miss_page = nullptr,
                  DirectLightSpectrumExtension *spectral = nullptr) const noexcept;
  [[nodiscard]] Var<ShadowIntersectionBatchCall>
  intersect(const Var<DirectLightTaskCall> &task,
            const Var<RenderKernelParameters> &parameters,
            Expr<luisa::uint2> previous_triangle = luisa::make_uint2(~0u),
            const ShadowCacheWait &wait_geometry = {}) const noexcept;
  [[nodiscard]] DirectLightShadowStep
  shade_shadow(Var<DirectLightTaskCall> &task,
               const Var<ShadowIntersectionBatchCall> &shadow_batch,
               const Var<RenderKernelParameters> &parameters,
               UInt *vt_miss_page = nullptr,
               DirectLightSpectrumExtension *spectral = nullptr,
               UInt2 *previous_triangle = nullptr) const noexcept;
  [[nodiscard]] Float3
  contribution(const Var<DirectLightTaskCall> &task, Float3 throughput,
               const Var<RenderKernelParameters> &parameters,
               const DirectLightSpectrumExtension *spectral = nullptr) const noexcept;
  void accumulate_passes(PathSampleContext &sample,
                         const Var<DirectLightTaskCall> &task,
                         Float3 contribution) const noexcept;
  void accumulate_passes_atomic(const BufferFloat4 &film, UInt base,
                                const Var<DirectLightTaskCall> &task,
                                Float3 contribution) const noexcept;
};

[[nodiscard]] DirectLightTaskEvaluator
make_direct_light_task_evaluator(const PathKernelConfig &config,
                                 bool include_light_emission = true) noexcept;

void prepare_surface_shadow_pass(Var<DirectLightTaskCall> &task,
                                 const PathSampleContext &sample,
                                 const DirectLightTransportState &transport) noexcept;

void accumulate_volume_light_film(PathSampleContext &sample,
                                  Float3 contribution, Bool direct) noexcept;

class DirectLightTaskSink {

public:
  virtual ~DirectLightTaskSink() noexcept = default;
  virtual void emit(
      Var<DirectLightTaskCall> task,
      Expr<std::uint32_t> runtime_capacity,
      const DirectLightSpectrumExtension *spectral = nullptr) const noexcept = 0;
};

} // namespace psycles::render::detail

LUISA_STRUCT(psycles::render::detail::DirectLightTaskCall, ray_origin,
             ray_direction, unshadowed_contribution, nee_path_throughput,
             light_shader, shadow_throughput, diffuse_weight, glossy_weight,
             ray_minimum, ray_maximum, ray_dP, ray_dD, ray_time,
             light_terminate_sample, sample_index, rng_hash, rng_offset,
             source_object, source_primitive,
             light_object, light_primitive, constant_light_shader, shader_flags,
             pixel, path_depth, path_flags, path_visibility, shadow_mis_weight, diffuse_depth,
             glossy_depth, transparent_depth, portal_depth, transmission_depth,
             volume_bounds_bounce){};

namespace psycles::render::detail {

// A surface vertex produces at most one direct-light task. `valid` is the
// device control predicate; the zero-initialized task makes the value total
// even on the no-proposal edge and therefore keeps XIR definite-assignment
// independent of later control-flow simplification.
struct DirectLightTransportPreparation {
  Var<DirectLightTaskCall> task;
  Bool valid;
  std::optional<DirectLightSpectrumExtension> spectral{};
};

} // namespace psycles::render::detail
