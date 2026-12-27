// SPDX-License-Identifier: Apache-2.0
#include "connection_surface.h"
#include "pdf.h"

namespace psycles::render::detail::bidir {
namespace {

// Keep closure storage local to one orientation. In particular, backface
// tests, normal maps, Fresnel weights and dielectric IOR all depend on wi.
[[nodiscard]] Var<BidirBsdfEval> evaluate_side(
    const ConnectionSurface &surface, const Var<BidirVertexGpu> &v, BsdfTransport transport,
    const Float3 &wi, const Float3 &wo, const Float &distance,
    const UInt &light_shader_flags = UInt{shaders::shader_use_mis},
    const UInt &light_obj = UInt{kInvalidId}) noexcept {
  Var<BidirBsdfEval> result{};
  const auto ray = make_ray(v.p + wi * distance, -wi, 0.0f, kInfDist);
  visit_surface_hit(surface.scene, surface.context, surface.params, ray,
                    v.inst_id, v.prim_id, v.bary, distance, SurfaceHistory{v.incident_history},
                    [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                        const shaders::TransformState &, const shaders::TriangleVertices &,
                        const shaders::TriangleNormals &, Bool) noexcept {
                      result = bidir_bsdf_eval(
                          surface.context, sd, pool, wo, transport, light_shader_flags, light_obj);
                    });
  return result;
}

} // namespace

Float ConnectionSurface::reverse_pdf(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Float3 &to_previous, const Float &distance) const noexcept {
  transport.mode = transport.mode == TransportMode::radiance ?
                       TransportMode::importance : TransportMode::radiance;
  const auto reverse = evaluate_side(*this, from, transport, outgoing, to_previous, distance);
  return bidir_convert_pdf(reverse.pdf_w, from, previous);
}

ConnectionEvaluation ConnectionSurface::evaluate(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Float3 &to_previous, const Float &distance,
    const Var<BidirVertexGpu> *target) const noexcept {
  ConnectionEvaluation result;
  BidirLightVertexMeta lmeta{};
  Bool recv_ok = true;
  $if(unpack_type(previous.packed_type_flags) == kVertLight) {
    lmeta = bidir_light_vertex_meta(*scene, previous);
    if (scene->has_receiver_links) {
      recv_ok = !excludes_light_path(
          *scene, lmeta.light_obj, bidir_instance_source_object(scene, from.inst_id), false);
    }
  };
  if (target != nullptr) {
    $if(unpack_type(target->packed_type_flags) == kVertLight) {
      lmeta = bidir_light_vertex_meta(*scene, *target);
    };
  }
  $if(recv_ok) {
    const auto forward = evaluate_side(
        *this, from, transport, from.wo, outgoing, from.incident_distance,
        lmeta.shader_flags, lmeta.light_obj);
    result.f_cos = forward.f_cos;
    if (compute_pdfs) {
      $if(!is_black(result.f_cos)) {
        if (target) {
          result.target_pdf = bidir_convert_pdf(forward.pdf_w, from, *target);
        }
        // The balance walk stops at the sensor, so it never reads its reverse PDF.
        $if(unpack_type(previous.packed_type_flags) != kVertCamera) {
          result.previous_pdf = reverse_pdf(transport, from, previous, outgoing, to_previous, distance);
        };
      };
    }
  };
  return result;
}

ConnectionEvaluation ConnectionSurface::evaluate_camera(
    const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous,
    const Float3 &wi_to_cam,
    const Float3 &to_previous,
    const Float &cam_distance,
    const SurfaceHistory &camera_history) const noexcept {
  ConnectionEvaluation result;
  BidirLightVertexMeta lmeta{};
  Bool recv_ok = true;
  $if(unpack_type(previous.packed_type_flags) == kVertLight) {
    lmeta = bidir_light_vertex_meta(*scene, previous);
    if (scene->has_receiver_links) {
      recv_ok = !excludes_light_path(
          *scene, lmeta.light_obj, bidir_instance_source_object(scene, from.inst_id), false);
    }
  };
  $if(recv_ok) {
  const auto forward = evaluate_side(
      *this, from, adjoint_importance, from.wo, wi_to_cam, from.incident_distance,
      lmeta.shader_flags, lmeta.light_obj);
  result.f_cos = forward.f_cos;
  $if(!is_black(result.f_cos)) {
    const bool may_holdout = bidir_scene_may_have_holdout(*scene);
    if (compute_pdfs || may_holdout) {
      Var<BidirBsdfEval> cam_eval{};
      Bool blocked = false;
      const auto ray = make_ray(
          from.p + wi_to_cam * cam_distance, -wi_to_cam, 0.0f, kInfDist);
      visit_surface_hit(
          scene, context, params, ray, from.inst_id, from.prim_id, from.bary,
          cam_distance, camera_history,
          [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
              const shaders::TransformState &, const shaders::TriangleVertices &,
              const shaders::TriangleNormals &, Bool) noexcept {
            const auto holdout = bidir_apply_surface_holdout(
                *scene, sd, camera_history, make_float3(1.0f));
            $if(holdout.terminated) {
              blocked = true;
            }
            $else {
              if (may_holdout) {
                blocked = ((sd.object_flag &
                            unsigned(compiler::svm::SD_OBJECT_HOLDOUT_MASK)) != 0u) &
                          camera_history.transparent_background();
              }
              if (compute_pdfs) {
                cam_eval = bidir_bsdf_eval(
                    context, sd, pool, to_previous, physical_radiance);
              }
            };
          });
      $if(blocked) {
        result.f_cos = make_float3(0.0f);
      }
      $elif(unpack_type(previous.packed_type_flags) != kVertCamera) {
        if (compute_pdfs) {
          result.previous_pdf = bidir_convert_pdf(cam_eval.pdf_w, from, previous);
        }
      };
    }
  };
  };
  return result;
}

} // namespace psycles::render::detail::bidir
