#include "primary_closest.h"

#include "../../../schedule/coro/residency.h"
#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../../../schedule/memory/ooc/instance_partition_cache.h"
#include "../../../schedule/memory/vt/cache.h"
#include "../../../schedule/transitions.h"
#include "../surface/population.h"
#include "../traversal/scene.h"

#include <utility>

namespace psycles::render::detail {

PrimaryProgram::PrimaryProgram(const PathKernelConfig &config, PrimaryOptions options)
    : _plan{make_path_kernel_scene_stage_plan(
          *config.scene, options.next_event_estimation, config.enable_ooc_accel_cache)},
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
    shading.population = make_surface_population_component(config.scene);
  }
  _shading = make_surface_shading_stage(std::move(shading));
}

void PrimaryProgram::bind_residency(PathSampleContext &sample,
                                    PathCoroutineCutPolicy policy) const noexcept {
  const bool is_coro = policy == PathCoroutineCutPolicy::staged;
  const auto &pipeline_config = sample.invocation.config;
  const auto pipeline_vt =
      (is_coro && pipeline_config.enable_virtual_texture_cache &&
       pipeline_config.scene && pipeline_config.scene->virtual_texture_cache &&
       pipeline_config.scene->virtual_texture_cache->has_virtual_images())
          ? pipeline_config.scene->virtual_texture_cache
          : std::shared_ptr<VirtualTextureCache>{};
  if (pipeline_vt) {
    sample.vt_wait_resident = scheduler::wait_texture;
  }
  const auto pipeline_ooc =
      (is_coro && pipeline_config.enable_ooc_accel_cache &&
       pipeline_config.scene && pipeline_config.scene->ooc_accel_cache &&
       pipeline_config.scene->ooc_accel_cache->has_ooc_geometries())
          ? pipeline_config.scene->ooc_accel_cache
          : std::shared_ptr<OocAccelCache>{};
  if (pipeline_ooc) {
    sample.ooc_wait_resident = scheduler::wait_geometry;
  }
  const auto pipeline_ooc_part =
      (is_coro && pipeline_config.enable_ooc_instance_partition &&
       pipeline_config.scene &&
       pipeline_config.scene->ooc_instance_partition_cache != nullptr)
          ? pipeline_config.scene->ooc_instance_partition_cache
          : std::shared_ptr<OocInstancePartitionCache>{};
  if (pipeline_ooc_part) {
    sample.part_wait_resident =
        [pipeline_ooc_part](luisa::compute::Expr<luisa::uint> cell_index) noexcept {
      scheduler::wait_partition(*pipeline_ooc_part, cell_index);
    };
  }
}

PathBounceContext PrimaryProgram::trace_closest_bounce(
    PathSampleContext &sample, const UInt &path_step,
    PathCoroutineCutPolicy policy) const noexcept {
  using namespace luisa::compute;
  const bool is_coro = policy == PathCoroutineCutPolicy::staged;
  suspend_before_closest_intersection(
      policy, /*has_subsurface=*/false, sample.pending_subsurface_exit);
  auto bounce = _setup->emit(sample, path_step);
  const auto &pipeline_config = sample.invocation.config;
  if (pipeline_config.scene &&
      pipeline_config.scene->ooc_instance_partition_cache) {
    const auto &part_cache = *pipeline_config.scene->ooc_instance_partition_cache;
    bounce.partition_hit = PartitionHitPayload{
        .global_part_id = ooc_part_invalid_id,
        .o2w_r0 = make_float4(1.0f, 0.0f, 0.0f, 0.0f),
        .o2w_r1 = make_float4(0.0f, 1.0f, 0.0f, 0.0f),
        .o2w_r2 = make_float4(0.0f, 0.0f, 1.0f, 0.0f)};
    maybe_suspend(is_coro && part_cache.split_partition_trace(),
                  path_transition::intersect_partitions);
    Float best_t = select(bounce.effective_tmax.value_or(sample.ray->t_max()),
                          bounce.hit->committed_ray_t,
                          !bounce.hit->miss());
    UInt4 tested_lo = make_uint4(0u);
    UInt4 tested_hi = make_uint4(0u);
    Bool hit_is_part = false;
    UInt part_tpl_inst = 0u;
    UInt part_prim = 0u;
    UInt part_gid = ooc_part_invalid_id;
    Float2 part_bary = make_float2(0.0f);
    Float4 r0 = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    Float4 r1 = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
    Float4 r2 = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
    part_cache.emit_trace_closest_step(
        sample.ray, sample.traversal_ray_visibility(),
        sample.ray_source_object, sample.ray_source_primitive,
        tested_lo, tested_hi, best_t, hit_is_part, part_tpl_inst,
        part_prim, part_gid, part_bary, r0, r1, r2,
        sample.part_wait_resident);
    $if(hit_is_part) {
      bounce.hit->inst = part_tpl_inst;
      bounce.hit->prim = part_prim;
      bounce.hit->bary = part_bary;
      bounce.hit->hit_type = static_cast<std::uint32_t>(HitType::Surface);
      bounce.hit->committed_ray_t = best_t;
      bounce.partition_hit->global_part_id = part_gid;
      bounce.partition_hit->o2w_r0 = r0;
      bounce.partition_hit->o2w_r1 = r1;
      bounce.partition_hit->o2w_r2 = r2;
    };
  }
  return bounce;
}

} // namespace psycles::render::detail
