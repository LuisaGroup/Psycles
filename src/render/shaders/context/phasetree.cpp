#include "phasetree.h"

#include "../../world/geometry/phasetree_intersection.h"
#include "evaluation.h"

#include <psycles/core/device/transform.h>
#include <psycles/scene/phasetree.h>

namespace psycles::render::detail {
namespace abi = compiler::svm;

void setup_phasetree_shader_data(
    const std::shared_ptr<SceneData> &scene,
    const shaders::TransformState &transforms,
    Expr<unsigned> instance_id,
    const Var<luisa::compute::Ray> &ray,
    shaders::ShaderData &sd) noexcept {
  const auto map = (*scene->phasetree_instance_map_buffer)->read(instance_id);
  const auto header_index = map.x;
  const auto pt_slot = map.y;

  const auto w2o = transforms.fetch_world_to_object();
  const auto local_origin = core::transform::point(w2o, ray->origin());
  const auto local_dir = core::transform::direction(w2o, ray->direction());
  const auto local_ray = make_ray(local_origin, local_dir, ray->t_min(), ray->t_max());

  const auto sample = evaluate_phasetree_surface(
      *scene->phasetree_header_buffer,
      *scene->phasetree_op_buffer,
      header_index,
      local_ray,
      sd.ray_length);

  sd.type = static_cast<unsigned>(abi::PRIMITIVE_PHASETREE);
  sd.prim = 0u;
  sd.u = 0.0f;
  sd.v = 0.0f;

  sd.P = core::transform::point(
      transforms.fetch_object_to_world(), sample.object_position);
  sd.Ng = sample.object_normal;
  shaders::detail::object_normal_transform(sd.Ng, transforms, sd, false);
  sd.N = sd.Ng;

  // Orthonormal tangent basis (Duff/Frisvad) so set_shader_uv_differentials
  // produces exact analytical dPdx/dPdy differentials for Cycles Bump nodes.
  const auto s = select(1.0f, -1.0f, sd.Ng.z < 0.0f);
  const auto k = -1.0f / (s + sd.Ng.z);
  const auto xy = sd.Ng.x * sd.Ng.y * k;
  sd.dPdu = make_float3(1.0f + s * sd.Ng.x * sd.Ng.x * k, s * xy, -s * sd.Ng.x);
  sd.dPdv = make_float3(xy, s + sd.Ng.y * sd.Ng.y * k, -sd.Ng.y);

  const auto phase_clamped =
      min(sample.material_phase, scene::phasetree_max_phases - 1u);
  sd.shader = (*scene->phasetree_phase_shader_buffer)
                  ->read(pt_slot * scene::phasetree_max_phases + phase_clamped);
  sd.phasetree_phase_id = sample.material_phase;
  sd.phasetree_inner_phase_id = sample.inner_phase;
  sd.phasetree_phase_proximity = sample.phase_proximity;
  sd.phasetree_object_p = sample.object_position;
  sd.phasetree_sculpt_depth = sample.sculpt_depth;
  sd.phasetree_glaze_thickness = sample.glaze_thickness;
  sd.phasetree_groove_depth = sample.groove_depth;
}

} // namespace psycles::render::detail
