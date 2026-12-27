// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "sampling.h"
#include "../bidir/common.h"
#include "../bidir/history.h"
#include "../../../schedule/coro/coro_transitions.h"
#include "../../../schedule/coro/residency.h"

namespace psycles::render::detail::nrc {

struct PendingNrcNee {
  Bool active{false};
  Var<BidirLightLiSample> li{};
  Float3 f_cos{make_float3(0.0f)};
  Float pdf_w{0.0f};
  Float3 beta{make_float3(1.0f)};
  UInt train_slot{0u};
};

// A local recording context. These references never become a device payload.
// Estimators can sample only the operations they need at this surface.
struct RadianceHit {
  const std::shared_ptr<SceneData> &scene;
  const BidirLightMeta &lights;
  const Var<RenderKernelParameters> &params;
  const BidirSurfaceContext &surface;
  shaders::ShaderData &sd;
  const shaders::ClosurePool &pool;
  const Var<BidirDiffGeom> &dg;
  const Float3 &wi;
  const Float &distance;
  const UInt &inst;
  const UInt &prim;
  const bidir::SurfaceHistory &history;
  NrcStream &rng;
  Bool has_trans{false};
  UInt hit_obj{kInvalidId};

  Bool continued = false;
  Float3 origin = make_float3(0.0f);
  Float3 direction = make_float3(0.0f);
  Float pdf = 0.0f;
  Float roughness_sq = 0.0f;
  Bool delta = false;
  Bool is_transparent = false;
  UInt next_label = 0u;
  UInt next_shader_flags = 0u;
  PendingNrcNee pending_nee{};

  [[nodiscard]] bidir::BidirLightReceiverContext receiver() const noexcept {
    return bidir::make_shading_receiver_context(
        dg.p, dg.ns, has_trans, hit_obj, history.traversal_visibility(),
        Bool{true}, history.bounce() == 0u, history.bounce());
  }

  [[nodiscard]] Float3 direct() const noexcept {
    const auto rcvr = receiver();
    return nrc_eval_nee(
        scene, lights, params, surface, sd, pool, dg.p, dg.ng, inst, prim,
        history, rng, &rcvr);
  }

  void sample_pending_direct(const Float3 &scale, const UInt &slot) noexcept {
    const auto light = rng.light();
    if (lights.light_dist_count == 0u) {
      return;
    }
    const auto rcvr = receiver();
    const auto li = bidir_light_sample_li(
        scene, lights, params, dg.p, light.choice, light.uv, nullptr, &rcvr);
    $if(li.valid & (li.pdf_solid > 0.0f)) {
      const auto ev = bidir_bsdf_eval(
          surface, sd, pool, li.wi, reduced_radiance, li.shader_flags, li.light_obj);
      $if(!is_black(ev.f_cos)) {
        pending_nee.active = true;
        pending_nee.li = li;
        pending_nee.f_cos = ev.f_cos;
        pending_nee.pdf_w = ev.pdf_w;
        pending_nee.beta = scale;
        pending_nee.train_slot = slot;
      };
    };
  }

  void queue_direct_radiance(const Float3 &scale) noexcept {
    sample_pending_direct(scale, UInt{0u});
  }

  void queue_direct_training(const UInt &slot) noexcept {
    sample_pending_direct(make_float3(1.0f), slot);
  }

  [[nodiscard]] Var<BidirBsdfSample> sample() const noexcept {
    return bidir_bsdf_sample(surface, sd, pool, rng.triple(), reduced_radiance);
  }

  void advance(const Var<BidirBsdfSample> &bs, const Bool &is_delta) noexcept {
    origin = offset_ray_origin_dir(dg.p, dg.ng, bs.wo);
    direction = bs.wo;
    pdf = bs.pdf_w;
    roughness_sq = bs.roughness_sq;
    delta = is_delta;
    is_transparent = is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
    next_label = bs.label;
    next_shader_flags = sd.flag;
    continued = true;
  }
};

// The standalone reference and training rays share traversal, visibility,
// emission and MIS. A prefix accumulates camera radiance. A training path
// resets its weight and radiance at every recorded rough vertex. The regular
// path integrator attaches the surface cache to its own transport instead.
struct RadianceWalk {
  const std::shared_ptr<SceneData> &scene;
  const BidirLightMeta &lights;
  const BidirSurfaceContext &surface;
  const Var<RenderKernelParameters> &params;
  const UInt &max_bounces;
  const Float &tri_area_pdf;
  const Float &light_sel_pdf;

  Float3 beta = make_float3(1.0f);
  Float3 radiance = make_float3(0.0f);
  UInt bounce = 0u;
  Float prev_pdf = 0.0f;
  Bool prev_delta = true;

  [[nodiscard]] Float emission_weight(const Float &area_pdf, const Float &distance,
                                      const Float3 &normal, const Float3 &wi,
                                      bool triangle) const noexcept {
    Float weight = 1.0f;
    const auto evaluate = [&] {
      const Float cosine = max(abs(dot(normal, wi)), 1.0e-6f);
      const Float pdf = area_pdf * (distance * distance) / cosine;
      weight = nrc_mis_weight(prev_pdf, pdf);
    };
    if (triangle) {
      $if(!prev_delta & (bounce > 0u) & (area_pdf > 0.0f)) { evaluate(); };
    } else {
      $if(!prev_delta & (bounce > 0u)) { evaluate(); };
    }
    return weight;
  }

  void environment(const Float3 &ray_o, const Float3 &ray_d,
                   const bidir::SurfaceHistory &history,
                   const bidir::BidirLightReceiverContext *rcvr = nullptr,
                   Float ray_dD = 0.0f,
                   std::optional<UInt> lcg_state = std::nullopt) noexcept {
    if (lights.has_background) {
      const Float3 env = bidir_eval_env_radiance(
          scene, lights, params, ray_o, ray_d, history,
          BackgroundEvaluation::forward, rcvr, ray_dD, lcg_state);
      Float weight = 1.0f;
      const Bool env_linked =
          scene->has_shadow_links
              ? uses_linked_shadows(*scene, UInt{scene->source_background_object_index})
              : Bool{false};
      $if(!prev_delta & (bounce > 0u) & (lights.has_env_in_dist != 0u) &
          ((scene->background_shader_flags & shaders::shader_use_mis) != 0u) &
          !env_linked) {
        const Float pdf =
            lights.use_light_tree
                ? bidir::bidir_env_forward_pdf_dir(scene, lights, params, ray_o, ray_d, rcvr)
                : bidir_env_pdf_dir(scene, lights, params, ray_o, ray_d, max(light_sel_pdf, 0.0f));
        weight = select(1.0f, nrc_mis_weight(prev_pdf, pdf), pdf > 0.0f);
      };
      radiance += sanitize_radiance(beta * env * weight);
    }
  }

  template<typename Visit>
  void trace(const Var<BidirCameraRay> &camera, NrcStream &rng,
             PathCoroutineCutPolicy cuts, Float *background_alpha, Visit &&visit,
             const std::function<void(const UInt &, const Float3 &)> &commit_train_direct = {},
             UInt rng_hash = UInt{0u},
             UInt sample_index = UInt{0u},
             UInt full_pixel_idx = UInt{0u},
             bool record_lod_telemetry = false,
             bool has_rng = false) noexcept {
    Float3 ray_o = camera.origin;
    Float3 ray_d = camera.dir;
    Float ray_dP = camera.dP;
    Float ray_dD = camera.dD;
    UInt prev_inst = kInvalidId;
    UInt prev_prim = kInvalidId;
    bidir::SurfaceHistory history = bidir::SurfaceHistory::camera();
    Bool has_mis_origin = false;
    Float3 mis_origin_p = make_float3(0.0f);
    Float3 mis_origin_ns = make_float3(0.0f, 0.0f, 1.0f);
    Bool mis_origin_has_trans = false;
    UInt mis_origin_obj = kInvalidId;
    const Bool opaque_bg = scheduler::pin_coro_predicate(params.transparent_background == 0u);
    Bool active = bounce <= max_bounces;
    $while(active) {
      maybe_suspend(cuts, path_transition::intersect_closest);
      const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
      const auto hit = bidir_trace_closest(
          scene, ray, prev_inst, prev_prim, history.traversal_visibility());
      const auto fwd_rcvr = bidir::make_forward_receiver_context(
          has_mis_origin, mis_origin_p, mis_origin_ns, mis_origin_has_trans,
          mis_origin_obj, history.traversal_visibility(), bounce == 0u);
      const Bool miss = hit->miss();
      const Float distance = select(hit->committed_ray_t, kInfDist, miss);
      Bool terminated = false;
      $if(bounce == 0u) {
        const auto al = bidir::bidir_accumulate_forward_analytic_lights(
            scene, lights, params, ray_o, ray_d, distance, history, Bool{false}, &fwd_rcvr);
        radiance += sanitize_radiance(beta * al.radiance);
        terminated = al.terminated;
      }
      $else {
        const auto light = bidir_intersect_analytic_area_light(
            scene, lights, params, ray_o, ray_d, distance, history,
            mis_origin_has_trans, &fwd_rcvr);
        $if(light.valid) {
          const Float weight = select(
              1.0f, emission_weight(light.pdf_pos, light.t, light.ng, -ray_d, false),
              light.use_mis);
          radiance += sanitize_radiance(beta * light.Le * weight);
          terminated = true;
        };
      };
      $if(terminated) {
        active = false;
      }
      $elif(miss) {
        const auto dist_hit = bidir::bidir_intersect_distant_light(
            scene, lights, params, ray_o, ray_d, history, &fwd_rcvr);
        $if(dist_hit.valid) {
          Float weight = 1.0f;
          $if(!prev_delta & (bounce > 0u) & dist_hit.use_mis & (dist_hit.pdf_dir > 0.0f)) {
            weight = nrc_mis_weight(prev_pdf, dist_hit.pdf_dir);
          };
          radiance += sanitize_radiance(beta * dist_hit.Le * weight);
        };
        const std::optional<UInt> env_lcg =
            has_rng
                ? std::optional<UInt>{bidir::bidir_shader_lcg_state(
                      rng_hash, history.rng_offset(), sample_index)}
                : std::nullopt;
        if (background_alpha) {
          $if(!opaque_bg & history.transparent_background()) {
            *background_alpha += bidir::average_transparency(beta);
          }
          $else {
            environment(ray_o, ray_d, history, &fwd_rcvr, ray_dD, env_lcg);
          };
        } else {
          environment(ray_o, ray_d, history, &fwd_rcvr, ray_dD, env_lcg);
        }
        active = false;
      }
      $else {
        Bool continued = false;
        PendingNrcNee pending{};
        Float3 hit_p = make_float3(0.0f);
        Float3 hit_ng = make_float3(0.0f);
        Float next_dP = ray_dP;
        Float next_dD = ray_dD;
        const bidir::SurfaceHistory hit_history = history;
        bidir::BidirSurfaceEvalInput eval_in{};
        eval_in.ray_dP = ray_dP;
        eval_in.ray_dD = ray_dD;
        eval_in.has_ray_differentials = true;
        eval_in.dP_is_at_hit = false;
        eval_in.ray_time = bidir::kBidirDefaultRayTime;
        eval_in.rng_hash = rng_hash;
        eval_in.rng_offset = history.rng_offset();
        eval_in.sample_index = sample_index;
        eval_in.has_rng = has_rng;
        eval_in.full_pixel_idx = full_pixel_idx;
        eval_in.record_lod_telemetry = record_lod_telemetry;
        visit_surface_hit(
            scene, surface, params, ray, hit.inst, hit.prim, hit.bary, distance, history,
            [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                const shaders::TransformState &transforms,
                const shaders::TriangleVertices &verts,
                const shaders::TriangleNormals &norms, Bool backfacing) noexcept {
              const auto holdout = bidir_apply_surface_holdout(*scene, sd, history, beta);
              if (background_alpha) {
                $if(holdout.transparency_add > 0.0f) {
                  *background_alpha += holdout.transparency_add;
                };
              }
              $if(!holdout.terminated) {
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                const Float3 wi = -ray_d;
                const Bool has_trans = bidir::bidir_pool_has_transmission(pool);
                const UInt hit_obj = bidir::bidir_instance_source_object(scene, hit.inst);
                const auto hs = history.shader_state();
                const Bool em_vis = bidir::bidir_forward_emission_visible(
                    *scene, sd.shader, hit_obj, hs.visibility, hs.flag, &fwd_rcvr);
                const Float3 em =
                    bidir_shader_emission_radiance(sd) *
                    bidir::bidir_apply_forward_light_contribution(
                        *scene, hit_obj, hs.visibility, hs.flag);
                $if(em_vis & !is_black(em)) {
                  const auto faces = bidir::sampled_faces(scene, sd, hit.inst);
                  const Bool tri_linked =
                      scene->has_shadow_links
                          ? uses_linked_shadows(*scene, hit_obj)
                          : Bool{false};
                  const Bool tri_use_mis = faces.samples(backfacing) & !tri_linked;
                  const Float eff_tri_pdf = select(
                      0.0f,
                      lights.use_light_tree
                          ? bidir::bidir_emissive_triangle_area_pdf(
                                scene, lights, hit.inst, hit.prim, &fwd_rcvr)
                          : tri_area_pdf,
                      tri_use_mis);
                  const Float weight = emission_weight(eff_tri_pdf, distance, dg.ng, wi, true);
                  radiance += sanitize_radiance(beta * em * weight);
                };
                RadianceHit event{scene, lights, params, surface, sd, pool, dg, wi, distance,
                                  hit.inst, hit.prim, history, rng, has_trans, hit_obj};
                visit(event);
                pending = event.pending_nee;
                hit_p = dg.p;
                hit_ng = dg.ng;
                $if(event.continued) {
                  $if(!(event.delta & ((event.next_label & shaders::closure::label_transparent) != 0u))) {
                    has_mis_origin = true;
                    mis_origin_p = dg.p;
                    mis_origin_ns = dg.ns;
                    mis_origin_has_trans = has_trans;
                    mis_origin_obj = hit_obj;
                  };
                  ray_o = event.origin;
                  ray_d = event.direction;
                  bidir::advance_bidir_ray_cone(
                      ray_dP, ray_dD, distance, event.roughness_sq,
                      event.is_transparent, event.delta, next_dP, next_dD);
                  prev_inst = hit.inst;
                  prev_prim = hit.prim;
                  prev_pdf = event.pdf;
                  prev_delta = event.delta;
                  history = history.scatter(event.next_label, event.next_shader_flags);
                  continued = true;
                };
              };
            },
            eval_in);
        $if(pending.active) {
          const Float3 tr = bidir::connection_transmittance(
              scene, params, hit_p, hit_ng, hit.inst, hit.prim,
              pending.li.light_p, pending.li.shadow_inst, pending.li.shadow_prim,
              pending.li.is_infinite, hit_history);
          $if(!bidir::is_black(tr)) {
            const Float mis_w = select(
                nrc_mis_weight(pending.li.pdf_solid, pending.pdf_w),
                1.0f, pending.li.is_delta | !pending.li.use_mis);
            const Float3 L_nee = sanitize_radiance(
                pending.f_cos * tr * (pending.li.Le / pending.li.pdf_solid) * mis_w);
            if (commit_train_direct) {
              commit_train_direct(pending.train_slot, L_nee);
            } else {
              radiance += sanitize_radiance(pending.beta * L_nee);
            }
          };
        };
        $if(!continued) {
          active = false;
        }
        $else {
          ray_dP = next_dP;
          ray_dD = next_dD;
          bounce += 1u;
          active = bounce <= max_bounces;
        };
      };
    };
  }
};

} // namespace psycles::render::detail::nrc
