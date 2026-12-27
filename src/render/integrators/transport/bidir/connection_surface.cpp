// SPDX-License-Identifier: Apache-2.0
#include "connection_surface.h"
#include "pdf.h"
#include "subsurface.h"

namespace psycles::render::detail::bidir {
namespace {

struct ReversePdfEval {
  Float pdf{0.0f};
  Float camera_branch_prob{1.0f};
};

// Keep closure storage local to one orientation. In particular, backface
// tests, normal maps, Fresnel weights and dielectric IOR all depend on wi.
[[nodiscard]] Var<BidirBsdfEval> evaluate_side(
    const ConnectionSurface &surface, const Var<BidirVertexGpu> &v, BsdfTransport transport,
    const Float3 &wi, const Float3 &wo, const Float &distance,
    const UInt &light_shader_flags = UInt{shaders::shader_use_mis},
    const UInt &light_obj = UInt{kInvalidId},
    Float *out_bsdf_prob = nullptr) noexcept {
  Var<BidirBsdfEval> result{};
  const auto ray = make_ray(v.p + wi * distance, -wi, 0.0f, kInfDist);
  const SurfaceHistory incident_hist{v.incident_history};
  const Bool has_v_lcg = (v.lcg_hash != 0u) | (v.sample_idx != 0u);
  const UInt fallback_lcg = core::device::lookup3::hash(
      v.inst_id ^ 0xb4bc3953u, v.prim_id, incident_hist.bounce());
  const Bool has_v_diffs = (v.incident_dP > 0.0f) | (v.incident_dI > 0.0f);
  const Float fallback_dP =
      bidir_projected_footprint_dP(surface.context.projection, surface.params, v.p);
  BidirSurfaceEvalInput eval_in{};
  eval_in.ray_dP = select(fallback_dP, v.incident_dP, has_v_diffs);
  eval_in.ray_dD = select(0.0f, v.incident_dI, has_v_diffs);
  eval_in.has_ray_differentials = true;
  eval_in.dP_is_at_hit = true;
  eval_in.ray_time = kBidirDefaultRayTime;
  eval_in.lcg_state = select(
      fallback_lcg,
      bidir_shader_lcg_state(v.lcg_hash, incident_hist.rng_offset(), v.sample_idx),
      has_v_lcg);
  eval_in.has_explicit_lcg = true;
  visit_surface_hit(surface.scene, surface.context, surface.params, ray,
                    v.inst_id, v.prim_id, v.bary, distance, incident_hist,
                    [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                        const shaders::TransformState &, const shaders::TriangleVertices &,
                        const shaders::TriangleNormals &, Bool) noexcept {
                      result = bidir_bsdf_eval(
                          surface.context, sd, pool, wo, transport, light_shader_flags, light_obj);
                      if (out_bsdf_prob != nullptr && bidir_scene_has_subsurface(*surface.scene)) {
                        *out_bsdf_prob = bidir_pool_bsdf_selection_prob(*surface.scene, sd, pool);
                      }
                    },
                    eval_in);
  return result;
}

[[nodiscard]] ReversePdfEval reverse_pdf_with_branch_prob(
    const ConnectionSurface &surface,
    BsdfTransport transport,
    const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous,
    const Float3 &outgoing,
    const Float3 &to_previous,
    const Float &distance) noexcept {
  ReversePdfEval out{};
  const bool need_cam_prob =
      (transport.mode == TransportMode::importance) &&
      surface.scene && bidir_scene_has_subsurface(*surface.scene);
  transport.mode = transport.mode == TransportMode::radiance ?
                       TransportMode::importance : TransportMode::radiance;
  Float cam_pB = 1.0f;
  auto reverse = evaluate_side(
      surface, from, transport, outgoing, to_previous, distance,
      UInt{shaders::shader_use_mis}, UInt{kInvalidId},
      need_cam_prob ? &cam_pB : nullptr);
  if (need_cam_prob) {
    out.camera_branch_prob = cam_pB;
    reverse.pdf_w = select(0.0f, reverse.pdf_w / max(cam_pB, 1.0e-6f), cam_pB > 1.0e-6f);
  }
  out.pdf = bidir_convert_pdf(reverse.pdf_w, from, previous);
  if (need_cam_prob) {
    out.pdf *= previous.sss_weight.y;
  }
  return out;
}

} // namespace

Float ConnectionSurface::reverse_pdf(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Float3 &to_previous, const Float &distance) const noexcept {
  return reverse_pdf_with_branch_prob(
             *this, transport, from, previous, outgoing, to_previous, distance)
      .pdf;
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
    Var<BidirBsdfEval> forward{};
    if (bidir_scene_has_subsurface(*scene)) {
      $if(has_flag(from, kFlagSubsurfaceExit)) {
        forward = bidir_eval_subsurface_exit(
            context, from, outgoing, transport, lmeta.shader_flags, lmeta.light_obj);
      }
      $else {
        forward = evaluate_side(
            *this, from, transport, from.wo, outgoing, from.incident_distance,
            lmeta.shader_flags, lmeta.light_obj);
      };
    } else {
      forward = evaluate_side(
          *this, from, transport, from.wo, outgoing, from.incident_distance,
          lmeta.shader_flags, lmeta.light_obj);
    }
    result.f_cos = forward.f_cos;
    if (compute_pdfs) {
      $if(!is_black(result.f_cos)) {
        if (target) {
          Float fwd_pdf_w = forward.pdf_w;
          if (bidir_scene_has_subsurface(*scene)) {
            $if(has_flag(from, kFlagBssrdfEntryBsdfBranch)) {
              fwd_pdf_w *= from.sss_weight.x;
            };
          }
          result.target_pdf = bidir_convert_pdf(fwd_pdf_w, from, *target);
        }
        // The balance walk stops at the sensor, so it never reads its reverse PDF,
        // and stops at a subsurface exit vertex because light paths cannot enter BSSRDFs.
        $if((unpack_type(previous.packed_type_flags) != kVertCamera) &
            !has_flag(from, kFlagSubsurfaceExit)) {
          const auto rev = reverse_pdf_with_branch_prob(
              *this, transport, from, previous, outgoing, to_previous, distance);
          result.previous_pdf = rev.pdf;
          result.camera_branch_prob = rev.camera_branch_prob;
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
      Float cam_pB = 1.0f;
      Bool blocked = false;
      const auto ray = make_ray(
          from.p + wi_to_cam * cam_distance, -wi_to_cam, 0.0f, kInfDist);
      const Bool has_from_lcg = (from.lcg_hash != 0u) | (from.sample_idx != 0u);
      const UInt cam_fallback_lcg = core::device::lookup3::hash(
          from.inst_id ^ 0xb4bc3953u, from.prim_id, camera_history.bounce());
      BidirSurfaceEvalInput cam_eval_in{};
      cam_eval_in.ray_time = kBidirDefaultRayTime;
      cam_eval_in.lcg_state = select(
          cam_fallback_lcg,
          bidir_shader_lcg_state(from.lcg_hash, camera_history.rng_offset(), from.sample_idx),
          has_from_lcg);
      cam_eval_in.has_explicit_lcg = true;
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
                if (bidir_scene_has_subsurface(*scene)) {
                  cam_pB = bidir_pool_bsdf_selection_prob(*scene, sd, pool);
                  cam_eval.pdf_w = select(
                      0.0f, cam_eval.pdf_w / max(cam_pB, 1.0e-6f), cam_pB > 1.0e-6f);
                }
              }
            };
          },
          cam_eval_in);
      $if(blocked) {
        result.f_cos = make_float3(0.0f);
      }
      $else {
        if (compute_pdfs) {
          result.camera_branch_prob = cam_pB;
        }
        $if(unpack_type(previous.packed_type_flags) != kVertCamera) {
          if (compute_pdfs) {
            result.previous_pdf = bidir_convert_pdf(cam_eval.pdf_w, from, previous);
            if (bidir_scene_has_subsurface(*scene)) {
              result.previous_pdf *= previous.sss_weight.y;
            }
          }
        };
      };
    }
  };
  };
  return result;
}

} // namespace psycles::render::detail::bidir
