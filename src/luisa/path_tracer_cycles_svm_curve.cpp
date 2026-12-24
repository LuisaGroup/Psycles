/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "path_tracer_cycles_svm_curve.h"

#include "../render/world/geometry/curve_intersection.h"
#include "path_kernel_curve_primitive.h"
#include "../render/shaders/context/evaluation.h"

#include <psycles/luisa/cycles_transform.h>

namespace psycles::luisa_backend::detail {
namespace svm = cycles_svm;
namespace abi = compiler::cycles_svm;

void cycles_svm_curve_shader_setup(
    const std::shared_ptr<LuisaSceneData> &scene,
    const svm::KernelGlobals &kg, const svm::TransformState &transforms,
    const Var<InstanceGpu> &instance, Expr<unsigned> segment_id,
    const Var<luisa::compute::Ray> &ray, svm::ShaderData &sd) noexcept {
  const auto geometry = scene->geometry_buffer->read(instance.geometry_index);
  const auto segment = scene->heap->buffer<CurveSegmentGpu>(geometry.bindless_base)
                           .read(segment_id);
  sd.prim = geometry.cycles_primitive_offset + curve_segment_curve_index(segment);
  const auto curve = kg.curve(sd.prim);
  const auto segment_index = segment.key_begin - curve.first_key.cast<unsigned>();
  sd.type = curve.type.cast<unsigned>() | (segment_index << svm::primitive_num_bits);
  const auto tag = geometry.curve_subdivision_level;
  const auto first = curve.first_key;
  const auto k0 = first + segment_index.cast<int>();
  const auto k1 = k0 + 1;
  const auto position_offset = kg.object_position_offset(sd.object);
  const CurveControlPoints keys{
      .before = kg.curve_key(position_offset + max(k0 - 1, first)),
      .begin = kg.curve_key(position_offset + k0),
      .end = kg.curve_key(position_offset + k1),
      .after = kg.curve_key(position_offset + min(k1 + 1, first + curve.num_keys - 1)),
      .orientation = load_curve_normals(scene, geometry.bindless_base, tag, segment)};
  const auto applied = (sd.object_flag & svm::shader_data_object_transform_applied) != 0u;
  Float3 P = ray->origin(), D = ray->direction();
  $if(!applied) {
    const auto w2o = transforms.fetch_world_to_object();
    P = cycles_transform::point(w2o, P);
    D = cycles_transform::direction(w2o, D);
  };
  const auto ribbon = make_curve_ribbon_component();
  // A procedural CommittedHit has no u/v payload. Reconstruct the same
  // intersection coordinates without replacing its committed world ray t.
  const auto local_ray = make_ray(P, D, ray->t_min(), ray->t_max());
  const auto intersection =
      intersect_curve(*ribbon, scene->curve_models, local_ray, keys, tag);
  sd.u = intersection.u;
  sd.v = intersection.v;

  // Cycles curve_shader_setup transforms D*t and uses safe_normalize_len,
  // whereas the procedural intersection above permits a non-unit direction.
  Float t = sd.ray_length;
  $if(!applied) {
    D = cycles_transform::direction(transforms.fetch_world_to_object(), ray->direction() * t);
    t = length(D);
    D = select(D, D / t, t != 0.0f);
  };
  P += D * t;
  const auto frame = curve_frame(*ribbon, scene->curve_models, keys, tag,
                                 sd.u, sd.v, P, D);
  sd.dPdu = frame.dpdu;
  sd.N = frame.normal;
  $if(!applied) {
    P = cycles_transform::point(transforms.fetch_object_to_world(), P);
    svm::detail::object_normal_transform(sd.N, transforms, sd, false);
    svm::detail::object_dir_transform(sd.dPdu, transforms, sd, false);
  };
  sd.P = P;
  sd.N = curve_world_normal(scene->curve_models, tag, sd.N, sd.dPdu, sd.wi);
  sd.Ng = select(sd.wi, sd.N, (tag & (curve_round_flag | curve_oriented_flag | curve_profile_flag)) != 0u);
  sd.dPdv = cross(sd.dPdu, sd.Ng);
  sd.shader = curve.shader_id.cast<unsigned>();
}

} // namespace psycles::luisa_backend::detail
