#include "task.h"

#include "solver.h"
#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../../../schedule/builder.h"
#include "../../../sensors/film/accumulator.h"
#include "../direct/emission.h"
#include "../../../schedule/memory/vt/cache.h"

namespace psycles::render::detail {

using namespace luisa::compute;

Float3 CausticsTaskEvaluator::evaluate(
    const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters,
    Bool &valid,
    Float3 *out_diffuse_weight,
    Float3 *out_glossy_weight,
    const SampledSpectrum *ext_path_throughput,
    const SampledSpectrum *ext_light_shader,
    UInt *vt_miss_page,
    UInt *ooc_miss_geom) const noexcept {
  valid = false;
  if (out_diffuse_weight != nullptr) {
    *out_diffuse_weight = make_float3(0.0f);
  }
  if (out_glossy_weight != nullptr) {
    *out_glossy_weight = make_float3(0.0f);
  }
  if (!solver || !scene || !scene->shader_runtime || !scene->shader_runtime->geometry ||
      !scene->shader_runtime->objects) {
    return make_float3(0.0f);
  }
  return solver->evaluate(*this, task, parameters, valid, out_diffuse_weight,
                          out_glossy_weight, ext_path_throughput,
                          ext_light_shader, vt_miss_page, ooc_miss_geom);
}

void CausticsTaskEvaluator::evaluate_and_accumulate(
    const FilmAccumulator &film, const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters,
    const SampledSpectrum *ext_path_throughput,
    const SampledSpectrum *ext_light_shader,
    UInt *vt_miss_page,
    UInt *ooc_miss_geom) const noexcept {
  Bool valid = false;
  Float3 diff_w = make_float3(0.0f);
  Float3 gloss_w = make_float3(0.0f);
  const auto contrib = evaluate(task, parameters, valid, &diff_w, &gloss_w,
                                ext_path_throughput, ext_light_shader,
                                vt_miss_page, ooc_miss_geom);
  Bool should_accumulate = valid & any(contrib != 0.0f);
  if (vt_miss_page != nullptr) {
    should_accumulate = should_accumulate & (*vt_miss_page == vt_invalid_page);
  }
  if (ooc_miss_geom != nullptr) {
    should_accumulate = should_accumulate & (*ooc_miss_geom == ooc_invalid_geometry);
  }
  $if(should_accumulate) {
    accumulate_caustic_to_film(film, task, contrib, diff_w, gloss_w);
  };
}

void CausticsTaskEvaluator::evaluate_and_accumulate_atomic(
    const Var<CausticTaskCall> &task, const DirectLightTaskFilm &film,
    const Var<RenderKernelParameters> &parameters,
    const SampledSpectrum *ext_path_throughput,
    const SampledSpectrum *ext_light_shader,
    UInt *vt_miss_page,
    UInt *ooc_miss_geom) const noexcept {
  const AtomicBufferFilmAccumulator acc{film, volume_guiding};
  evaluate_and_accumulate(acc, task, parameters, ext_path_throughput,
                          ext_light_shader, vt_miss_page, ooc_miss_geom);
}

void CausticsTaskEvaluator::evaluate_and_accumulate_sample(
    PathSampleContext &sample, const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters,
    const SampledSpectrum *ext_path_throughput,
    const SampledSpectrum *ext_light_shader) const noexcept {
  const LocalRegisterFilmAccumulator acc{sample};
  const bool vt = static_cast<bool>(sample.vt_wait_resident);
  const bool ooc = static_cast<bool>(sample.ooc_wait_resident);
  if (!vt && !ooc) {
    evaluate_and_accumulate(acc, task, parameters, ext_path_throughput,
                            ext_light_shader);
    return;
  }
  // The solver writes only completed samples. A miss reuses the same
  // light, receiver, dimensions and path throughput on resumption.
  $loop {
    UInt page = vt_invalid_page;
    UInt geometry = ooc_invalid_geometry;
    evaluate_and_accumulate(acc, task, parameters, ext_path_throughput,
                            ext_light_shader, vt ? &page : nullptr, ooc ? &geometry : nullptr);
    if (vt) {
      $if(page != vt_invalid_page) {
        sample.vt_wait_resident(page);
        $continue;
      };
    }
    if (ooc) {
      $if(geometry != ooc_invalid_geometry) {
        sample.ooc_wait_resident(geometry);
        $continue;
      };
    }
    $break;
  };
}

CausticsTaskEvaluator
make_caustics_task_evaluator(const PathKernelConfig &config) noexcept {
  return {.scene = config.scene,
          .clamp_contribution = config.light_transport.clamp_light_contribution,
          .light_component_ratio = config.light_transport.light_component_ratio,
          .light_emission = make_light_emission_component(
              config.scene, config.camera.projection,
              config.reflective_caustics, config.refractive_caustics),
          .spectrum = config.spectrum,
          .camera_projection = config.camera.projection,
          .volume_guiding = config.volume_state != nullptr,
          .reflective_caustics = config.reflective_caustics,
          .refractive_caustics = config.refractive_caustics,
          .solver = config.caustics ? config.caustics->create() : nullptr,
          .sms_unbiased = config.sms_unbiased,
          .sms_max_trials = config.sms_max_trials};
}

} // namespace psycles::render::detail
