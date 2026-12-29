// SPDX-License-Identifier: Apache-2.0
#include "connection_surface.h"
#include "pdf.h"
#include "residency.h"
#include "subsurface.h"

namespace psycles::render::detail::bidir {

void visit_connection_surface(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &context,
    const Var<RenderKernelParameters> &params, const Var<BidirVertexGpu> &v,
    const Float3 &wi, const Float &distance, const SurfaceCallback &callback) noexcept {
  const auto ray = make_ray(v.p + wi * distance, -wi, 0.0f, kInfDist);
  const SurfaceHistory incident_hist{v.incident_history};
  const Bool has_v_lcg = (v.lcg_hash != 0u) | (v.sample_idx != 0u);
  const UInt fallback_lcg = core::device::lookup3::hash(
      v.inst_id ^ 0xb4bc3953u, v.prim_id, incident_hist.bounce());
  const Bool has_v_diffs = (v.incident_dP > 0.0f) | (v.incident_dI > 0.0f);
  const Float fallback_dP =
      bidir_projected_footprint_dP(context.projection, params, v.p);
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
  eval_in.minimum_bsdf_pdf = v.min_bsdf_pdf;
  visit_surface_hit(scene, context, params, ray, v.inst_id, v.prim_id,
                    v.bary, distance, incident_hist, callback, eval_in);
}

namespace {

struct ReversePdfEval {
  Float pdf{0.0f};
  Float pdf_w{0.0f};
  Float camera_branch_prob{1.0f};
};

[[nodiscard]] Var<BidirEvalSideResult> evaluate_side_impl(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &context,
    const Var<RenderKernelParameters> &params,
    const Var<BidirVertexGpu> &v,
    BsdfTransport transport,
    const Float3 &wi,
    const Float3 &wo,
    const Float &distance,
    const UInt &light_shader_flags,
    const UInt &light_obj,
    bool compute_bsdf_prob) noexcept {
  Var<BidirEvalSideResult> out{};
  out.f_cos = make_float3(0.0f);
  out.diffuse_f_cos = make_float3(0.0f);
  out.glossy_f_cos = make_float3(0.0f);
  out.pdf_w = 0.0f;
  out.bsdf_prob = 1.0f;
  visit_connection_surface(
      scene, context, params, v, wi, distance,
      [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
          const shaders::TransformState &, const shaders::TriangleVertices &,
          const shaders::TriangleNormals &, Bool) noexcept {
        const auto ev = bidir_bsdf_eval(
            context, sd, pool, wo, transport, light_shader_flags, light_obj);
        out.f_cos = ev.f_cos;
        out.diffuse_f_cos = ev.diffuse_f_cos;
        out.glossy_f_cos = ev.glossy_f_cos;
        out.pdf_w = ev.pdf_w;
        if (compute_bsdf_prob && bidir_scene_has_subsurface(*scene)) {
          out.bsdf_prob = bidir_pool_bsdf_selection_prob(*scene, sd, pool);
        }
      });
  return out;
}

[[nodiscard]] constexpr std::size_t eval_side_callable_index(
    BsdfTransport transport, bool want_bsdf_prob) noexcept {
  const std::size_t mode_bit = (transport.mode == TransportMode::importance) ? 8u : 0u;
  const std::size_t rad_bit =
      (transport.radiance == RadianceConvention::Reduced) ? 4u : 0u;
  const std::size_t dom_bit =
      (transport.domain == ClosureDomain::SpecularInterfaces) ? 2u : 0u;
  const std::size_t prob_bit = want_bsdf_prob ? 1u : 0u;
  return mode_bit | rad_bit | dom_bit | prob_bit;
}

// Keep closure storage local to one orientation. In particular, backface
// tests, normal maps, Fresnel weights and dielectric IOR all depend on wi.
// Reuse a kernel-scoped Callable across all endpoints; when Coro VT or OOC
// geometry replay is active, coro_call lowers the suspendable Callable into a
// single shared suspendable region per (actual transport, want_bsdf_prob) key.
[[nodiscard]] Var<BidirBsdfEval> evaluate_side(
    const ConnectionSurface &surface, const Var<BidirVertexGpu> &v, BsdfTransport transport,
    const Float3 &wi, const Float3 &wo, const Float &distance,
    const UInt &light_shader_flags = UInt{shaders::shader_use_mis},
    const UInt &light_obj = UInt{kInvalidId},
    Float *out_bsdf_prob = nullptr) noexcept {
  const bool want_bsdf_prob =
      out_bsdf_prob != nullptr && bidir_scene_has_subsurface(*surface.scene);
  auto &slot = surface.context.eval_side_callables[eval_side_callable_index(
      transport, want_bsdf_prob)];
  if (!slot.has_value()) {
    const auto sc = surface.scene;
    const auto proj = surface.context.projection;
    const auto opts = surface.context.options.without_lod_telemetry();
    slot.emplace(
        [sc, proj, opts, transport, want_bsdf_prob](
            Var<RenderKernelParameters> params, Var<BidirVertexGpu> vert,
            Float3 in_wi, Float3 in_wo, Float in_dist,
            UInt in_flags, UInt in_light_obj,
            Bool in_caust_refl, Bool in_caust_refr) noexcept {
          BidirSurfaceContext local_ctx{sc, params, proj, opts};
          BidirCausticsScope caustics_scope{local_ctx.kg, in_caust_refl, in_caust_refr};
          return evaluate_side_impl(
              sc, local_ctx, params, vert, transport, in_wi, in_wo,
              in_dist, in_flags, in_light_obj, want_bsdf_prob);
        });
  }
  const auto evaluated = (*slot)(
      surface.params, v, wi, wo, distance, light_shader_flags, light_obj,
      surface.context.kg.caustics_reflective(),
      surface.context.kg.caustics_refractive());
  if (out_bsdf_prob != nullptr) {
    *out_bsdf_prob = evaluated.bsdf_prob;
  }
  Var<BidirBsdfEval> result{};
  result.f_cos = evaluated.f_cos;
  result.diffuse_f_cos = evaluated.diffuse_f_cos;
  result.glossy_f_cos = evaluated.glossy_f_cos;
  result.pdf_w = evaluated.pdf_w;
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
  out.pdf_w = reverse.pdf_w;
  out.pdf = bidir_convert_pdf(reverse.pdf_w, from, previous);
  if (need_cam_prob) {
    out.pdf *= previous.sss_weight.y;
  }
  return out;
}

} // namespace

Bool ConnectionSurface::can_scatter_to(
    const Var<BidirVertexGpu> &from, const Float3 &outgoing) const noexcept {
  if (!scene->curve_geometries.empty()) {
    return Bool{true};
  }
  return has_flag(from, kFlagHasTransmission | kFlagSubsurfaceExit) |
         (dot(from.ng, outgoing) > 0.0f);
}

Float ConnectionSurface::reverse_pdf(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Float3 &to_previous, const Float &distance) const noexcept {
  return reverse_pdf_with_branch_prob(
             *this, transport, from, previous, outgoing, to_previous, distance)
      .pdf;
}

ConnectionEvaluation ConnectionSurface::forward_result(
    const Var<BidirVertexGpu> &from, const Var<BidirBsdfEval> &forward,
    const Var<BidirVertexGpu> *target) const noexcept {
  ConnectionEvaluation result;
  result.f_cos = forward.f_cos;
  result.diffuse_f_cos = forward.diffuse_f_cos;
  result.glossy_f_cos = forward.glossy_f_cos;
  if (compute_pdfs || context.options.has_filter_glossy) {
    $if(!is_black(result.f_cos)) {
      Float fwd_pdf_w = forward.pdf_w;
      if (bidir_scene_has_subsurface(*scene)) {
        $if(has_flag(from, kFlagBssrdfEntryBsdfBranch)) {
          fwd_pdf_w *= from.sss_weight.x;
        };
      }
      result.fwd_pdf_w = fwd_pdf_w;
      if (compute_pdfs && target != nullptr) {
        result.target_pdf = bidir_convert_pdf(fwd_pdf_w, from, *target);
      }
    };
  }
  return result;
}

ConnectionEvaluation ConnectionSurface::evaluate_forward(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Var<BidirVertexGpu> *target) const noexcept {
  ConnectionEvaluation result;
  $if(can_scatter_to(from, outgoing)) {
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
      result = forward_result(from, forward, target);
    };
  };
  return result;
}

ReverseEvaluation ConnectionSurface::evaluate_reverse(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Float3 &to_previous, const Float &distance,
    std::optional<Expr<bool>> rev_caustics_reflective,
    std::optional<Expr<bool>> rev_caustics_refractive) const noexcept {
  ReverseEvaluation result;
  if (compute_pdfs || context.options.has_filter_glossy) {
    // The balance walk stops at the sensor, so it never reads its reverse PDF,
    // and stops at a subsurface/portal exit vertex because light paths cannot reverse them.
    $if((unpack_type(previous.packed_type_flags) != kVertCamera) &
        !has_flag(from, kFlagSubsurfaceExit | kFlagPortalExit)) {
      std::optional<BidirCausticsScope> rev_scope;
      if (rev_caustics_reflective.has_value() || rev_caustics_refractive.has_value()) {
        rev_scope.emplace(context.kg, rev_caustics_reflective, rev_caustics_refractive);
      }
      const auto rev = reverse_pdf_with_branch_prob(
          *this, transport, from, previous, outgoing, to_previous, distance);
      result.cam_pdf_w = rev.pdf_w;
      if (compute_pdfs) {
        result.previous_pdf = rev.pdf;
        result.camera_branch_prob = rev.camera_branch_prob;
      }
    };
  }
  return result;
}

ConnectionEvaluation ConnectionSurface::evaluate(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Float3 &to_previous, const Float &distance,
    const Var<BidirVertexGpu> *target,
    std::optional<Expr<bool>> rev_caustics_reflective,
    std::optional<Expr<bool>> rev_caustics_refractive) const noexcept {
  auto result = evaluate_forward(transport, from, previous, outgoing, target);
  if (compute_pdfs || context.options.has_filter_glossy) {
    $if(!is_black(result.f_cos)) {
      const auto rev = evaluate_reverse(
          transport, from, previous, outgoing, to_previous, distance,
          rev_caustics_reflective, rev_caustics_refractive);
      result.cam_pdf_w = rev.cam_pdf_w;
      if (compute_pdfs) {
        result.previous_pdf = rev.previous_pdf;
        result.camera_branch_prob = rev.camera_branch_prob;
      }
    };
  }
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
  $if(can_scatter_to(from, wi_to_cam)) {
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
  Var<BidirBsdfEval> forward{};
  {
    BidirCausticsScope cam_caustics{context.kg, Bool{true}, Bool{true}};
    forward = evaluate_side(
        *this, from, adjoint_importance, from.wo, wi_to_cam, from.incident_distance,
        lmeta.shader_flags, lmeta.light_obj);
  }
  result.f_cos = forward.f_cos;
  result.diffuse_f_cos = forward.diffuse_f_cos;
  result.glossy_f_cos = forward.glossy_f_cos;
  $if(!is_black(result.f_cos)) {
    const bool may_holdout = bidir_scene_may_have_holdout(*scene);
    const bool uses_light_path =
        context.entry_usage.node_types_used[compiler::svm::NODE_LIGHT_PATH];
    if ((compute_pdfs || context.options.has_filter_glossy) &&
        !may_holdout && !uses_light_path &&
        !bidir_scene_has_subsurface(*scene)) {
      // Reuse the shared radiance Callable when no holdout or Light Path check is required.
      // Reset min_bsdf_pdf to unblurred primary-camera state so filter_glossy does not
      // inherit the light subpath's minimum BSDF PDF.
      auto cam_v = from;
      cam_v.min_bsdf_pdf = std::numeric_limits<float>::max();
      $if(unpack_type(previous.packed_type_flags) != kVertCamera) {
        const auto cam_eval = evaluate_side(
            *this, cam_v, physical_radiance, wi_to_cam, to_previous, cam_distance);
        result.cam_pdf_w = cam_eval.pdf_w;
        if (compute_pdfs) {
          result.previous_pdf = bidir_convert_pdf(cam_eval.pdf_w, from, previous);
        }
      };
    } else if (compute_pdfs || may_holdout || context.options.has_filter_glossy) {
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
              if (compute_pdfs || context.options.has_filter_glossy) {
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
        result.diffuse_f_cos = make_float3(0.0f);
        result.glossy_f_cos = make_float3(0.0f);
      }
      $else {
        if (compute_pdfs || context.options.has_filter_glossy) {
          result.cam_pdf_w = cam_eval.pdf_w;
        }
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
  };
  return result;
}

} // namespace psycles::render::detail::bidir
