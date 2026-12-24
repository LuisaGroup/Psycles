#include "primary_closest.h"

#include "../../../shaders/context/surface.h"
#include "../traversal/scene.h"

#include <utility>

namespace psycles::luisa_backend::detail {

PrimaryProgram::PrimaryProgram(const PathKernelConfig &config, PrimaryOptions options)
    : _plan{make_path_kernel_scene_stage_plan(
          *config.scene, options.next_event_estimation, /*ooc_accel_cache=*/false)},
      _setup{make_path_bounce_setup_stage(
          _plan.traversal, /*has_subsurface=*/false, /*ambient_occlusion_bounce_approximation=*/false)},
      _closest{make_closest_event_stage(
          _plan.analytic_light_endpoints, _plan.traversal.primitives,
          /*ambient_occlusion_bounce_approximation=*/false)} {
  if (_plan.traversal.primitives.empty()) { return; }
  if (options.require_ao_traversal || config.scene->has_ambient_occlusion) {
    _ao_traversal = make_scene_traversal_component(_plan.traversal);
  }
  _geometry = make_surface_geometry_stage(_plan.traversal.primitives);
  SurfaceShadingStageOptions shading{
      .traversal = _ao_traversal,
      .may_have_emission = options.may_have_emission,
      .may_have_holdout = options.may_have_holdout};
  if (config.surfaces.population) {
    shading.population = make_cycles_svm_surface_population_component(config.scene);
  }
  _shading = make_surface_shading_stage(std::move(shading));
}

} // namespace psycles::luisa_backend::detail
