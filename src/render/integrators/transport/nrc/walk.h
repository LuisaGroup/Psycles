// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../bidir/continuation.h"
#include "sampling.h"
#include "../bidir/shadow.h"
#include "../shift/visibility.h"
#include "../bidir/common.h"
#include "../bidir/history.h"
#include "../bidir/medium_segment.h"
#include "../bidir/subsurface.h"
#include "../../../schedule/coro/coro_transitions.h"
#include "../../../schedule/coro/residency.h"

#include <limits>

namespace psycles::render::detail::nrc {

struct PendingNrcNee {
  Bool active{false};
  Var<BidirLightLiSample> li{};
  Float3 f_cos{make_float3(0.0f)};
  Float pdf_w{0.0f};
  Float3 beta{make_float3(1.0f)};
  UInt train_slot{kInvalidId};
};

struct PendingNrcSubsurface {
  bidir::BidirSubsurfaceRequest req{};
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
  const shaders::TransformState &transforms;
  Bool has_trans{false};
  UInt hit_obj{kInvalidId};
  Bool backfacing{false};
  Float min_bsdf_pdf{std::numeric_limits<float>::max()};

  Bool continued = false;
  Float3 origin = make_float3(0.0f);
  Float3 direction = make_float3(0.0f);
  Float pdf = 0.0f;
  Float roughness_sq = 0.0f;
  Bool delta = false;
  Bool is_transparent = false;
  Bool is_portal = false;
  Bool portal_teleported = false;
  Float3 portal_p = make_float3(0.0f);
  UInt next_label = 0u;
  UInt next_shader_flags = 0u;
  PendingNrcNee pending_nee{};
  PendingNrcSubsurface pending_sss{};

  [[nodiscard]] bidir::BidirLightReceiverContext receiver() const noexcept {
    return bidir::make_shading_receiver_context(
        dg.p, dg.ns, has_trans, hit_obj, history.traversal_visibility(),
        Bool{true}, history.bounce() == 0u, history.bounce())
        .with_history(history);
  }

  void sample_pending_direct(const Float3 &scale, const UInt &slot) noexcept {
    const auto light = rng.light();
    if (lights.light_dist_count == 0u) {
      return;
    }
    const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
    const auto rcvr = receiver();
    const auto li = bidir_light_sample_li(
        scene, lights, params, dg.p, light.choice, light.uv, nullptr, &rcvr);
    $if(li.valid & (li.pdf_solid > 0.0f)) {
      const auto ev = bidir_bsdf_eval(
          surface, sd, pool, li.wi, reduced_radiance, li.shader_flags, li.light_obj);
      $if(!bidir::is_zero_radiance(ev.f_cos, allow_signed)) {
        pending_nee.active = true;
        pending_nee.li = li;
        pending_nee.f_cos = ev.f_cos;
        pending_nee.pdf_w = ev.pdf_w;
        pending_nee.beta = scale;
        pending_nee.train_slot = slot;
      };
    };
  }

  void prepare_direct_radiance(const Float3 &scale) noexcept {
    sample_pending_direct(scale, UInt{kInvalidId});
  }

  void prepare_direct_training(const UInt &slot) noexcept {
    sample_pending_direct(make_float3(1.0f), slot);
  }

  [[nodiscard]] Var<BidirBsdfSample> sample() const noexcept {
    return bidir_bsdf_sample(surface, sd, pool, rng.triple(), reduced_radiance, &transforms);
  }

  [[nodiscard]] Var<BidirBsdfSample> sample_or_subsurface(
      const UInt &rng_hash, const UInt &sample_index) noexcept {
    if (!bidir::bidir_scene_has_subsurface(*scene)) {
      return sample();
    }
    const auto pick = shaders::bsdf::pick_closure(sd, rng.triple(), reduced_radiance.domain);
    pending_sss.req = bidir::bidir_extract_picked_subsurface(
        *scene, sd, pool, pick, dg.p, dg.ng, dg.ns, wi, inst, prim,
        backfacing, history.bits, rng_hash, sample_index);
    Var<BidirBsdfSample> out{};
    $if(!pending_sss.req.active) {
      out = bidir::bidir_bsdf_sample_picked(
          surface, sd, pool, pick, reduced_radiance, &transforms);
    };
    return out;
  }

  void advance(const Var<BidirBsdfSample> &bs, const Bool &is_delta) noexcept {
    is_portal = bs.is_portal;
    portal_teleported = bs.portal_teleported;
    portal_p = bs.portal_p;
    origin = bidir::continuation_origin(bs, dg.p, dg.ng);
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
                   std::optional<UInt> lcg_state = std::nullopt,
                   Bool ao_bounce = Bool{false},
                   bool allow_signed = false) noexcept {
    if (lights.has_background) {
      Float3 env = bidir_eval_env_radiance(
          scene, lights, params, ray_o, ray_d, history,
          BackgroundEvaluation::forward, rcvr, ray_dD, lcg_state);
      $if(ao_bounce) {
        env = sanitize_radiance(env * params.ambient_occlusion_factor, allow_signed);
      };
      Float weight = 1.0f;
      const Bool env_linked =
          scene->has_shadow_links
              ? uses_linked_shadows(*scene, UInt{scene->source_background_object_index})
              : Bool{false};
      $if(!ao_bounce & !prev_delta & (bounce > 0u) & (lights.has_env_in_dist != 0u) &
          ((scene->background_shader_flags & shaders::shader_use_mis) != 0u) &
          !env_linked) {
        const Float pdf =
            lights.use_light_tree
                ? bidir::bidir_env_forward_pdf_dir(scene, lights, params, ray_o, ray_d, rcvr)
                : bidir_env_pdf_dir(scene, lights, params, ray_o, ray_d, max(light_sel_pdf, 0.0f));
        weight = select(1.0f, nrc_mis_weight(prev_pdf, pdf), pdf > 0.0f);
      };
      radiance += sanitize_radiance(beta * env * weight, allow_signed);
    }
  }

  template<typename Visit, typename ExitVisit = std::nullptr_t>
  void trace(const Var<BidirCameraRay> &camera, NrcStream &rng,
             PathCoroutineCutPolicy cuts, Float *background_alpha, Visit &&visit,
             const std::function<void(const UInt &, const Float3 &)> &commit_train_direct = {},
             UInt rng_hash = UInt{0u},
             UInt sample_index = UInt{0u},
             UInt full_pixel_idx = UInt{0u},
             bool record_lod_telemetry = false,
             bool has_rng = false,
             ExitVisit &&visit_exit = nullptr) noexcept {
    const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
    const auto limits =
        bidir::bidir_state_limits(params, surface.options.surface_reflection_limit);
    // Surface and subsurface exits use one suspendable visibility query.
    // Keep MIS, the path weight and the training slot with the caller.
    Callable<luisa::float3(luisa::compute::Ray, luisa::uint4, luisa::uint2, luisa::uint2)>
        visibility = [&](Var<luisa::compute::Ray> ray, UInt4 skip, UInt2 history, UInt2 key) {
          maybe_suspend(cuts, path_transition::intersect_shadow);
          return bidir::connection_transmittance(
              scene, params, ray, skip.x, skip.y, skip.z, skip.w,
              bidir::SurfaceHistory{history}, surface.options, {key.x, key.y});
        };
    const auto resolve_direct =
        [&](const Float3 &p, const Float3 &ng, const UInt &inst, const UInt &prim,
            const bidir::SurfaceHistory &incident, const Var<BidirLightLiSample> &light,
            const Float3 &f_cos, const Float &pdf, const Float3 &scale,
            const UInt &train_slot) noexcept {
          Float3 tr = make_float3(0.0f);
          shift::trace_connection(p, ng, light.light_p, light.is_infinite, [&](const auto &ray) {
            tr = visibility(ray, make_uint4(inst, prim, light.shadow_inst, light.shadow_prim),
                            incident.bits, make_uint2(rng_hash, sample_index));
          });
          $if(!bidir::is_black(tr)) {
            const Float weight = select(
                nrc_mis_weight(light.pdf_solid, pdf), 1.0f,
                light.is_delta | !light.use_mis);
            const Float3 direct = sanitize_radiance(
                f_cos * tr * (light.Le / light.pdf_solid) * weight, allow_signed);
            const auto accumulate = [&] {
              radiance += sanitize_radiance(scale * direct, allow_signed);
            };
            if (commit_train_direct) {
              $if(train_slot != kInvalidId) { commit_train_direct(train_slot, direct); }
              $else { accumulate(); };
            } else {
              accumulate();
            }
          };
        };
    Float3 ray_o = camera.origin;
    Float3 ray_d = camera.dir;
    Float ray_dP = camera.dP;
    Float ray_dD = camera.dD;
    UInt prev_inst = kInvalidId;
    UInt prev_prim = kInvalidId;
    bidir::SurfaceHistory history = bidir::SurfaceHistory::camera(params.max_bounces);
    Float min_bsdf_pdf = std::numeric_limits<float>::max();
    Bool has_mis_origin = false;
    Float3 mis_origin_p = make_float3(0.0f);
    Float3 mis_origin_ns = make_float3(0.0f, 0.0f, 1.0f);
    Bool mis_origin_has_trans = false;
    UInt mis_origin_obj = kInvalidId;
    const Bool opaque_bg = params.transparent_background == 0u;
    const auto &media = surface.options.media;
    std::optional<MediumTrack> track;
    if (media) { track.emplace(media->stack_size()); }
    UInt steps = 0u;
    const UInt max_steps = max_bounces + params.transparent_max_bounces + 16u;
    Bool active = Bool{true};
    $while(active & (steps < max_steps)) {
      steps += 1u;
      maybe_suspend(cuts, path_transition::intersect_closest);
      const Bool is_primary_cam = history.is_primary_camera_ray();
      const Bool ao_bounce =
          surface.options.ambient_occlusion_bounce_approximation
              ? bidir::bidir_is_ao_bounce(history, params)
              : Bool{false};
      const Float ray_tmax =
          surface.options.ambient_occlusion_bounce_approximation
              ? bidir::bidir_ao_ray_tmax(scene, params, ao_bounce, mis_origin_obj)
              : Float{kInfDist};
      const auto ray = make_ray(ray_o, ray_d, 0.0f, ray_tmax);
      const auto hit = bidir_trace_closest(
          scene, ray, prev_inst, prev_prim, history.traversal_visibility(),
          surface.options.residency);
      const auto fwd_rcvr = bidir::make_forward_receiver_context(
          has_mis_origin, mis_origin_p, mis_origin_ns, mis_origin_has_trans,
          mis_origin_obj, history.traversal_visibility(), is_primary_cam)
          .with_history(history);
      const Bool miss = hit->miss();
      const Float distance = select(hit->committed_ray_t, ray_tmax, miss);
      bidir::MediumSegment medium{media, track ? &*track : nullptr, params, history,
                                  ray_o, ray_d, distance, prev_inst, prev_prim,
                                  rng_hash, sample_index};
      Bool terminated = false;
      $if(!ao_bounce) {
        $if(is_primary_cam) {
          const auto al = bidir::bidir_accumulate_forward_analytic_lights(
              scene, lights, params, ray_o, ray_d, distance, history, Bool{false}, &fwd_rcvr,
              medium.input());
          medium.limit(al.opaque_t);
          radiance += sanitize_radiance(beta * al.radiance, allow_signed);
          terminated = al.terminated;
        }
        $else {
          const auto light = bidir_intersect_analytic_area_light(
              scene, lights, params, ray_o, ray_d, distance, history,
              mis_origin_has_trans, &fwd_rcvr);
          $if(light.valid) {
            const Float mis_dist = select(
                light.t, length(light.hit_p - mis_origin_p), has_mis_origin);
            const Float weight = select(
                1.0f, emission_weight(light.pdf_pos, mis_dist, light.ng, -ray_d, false),
                light.use_mis);
            if (const auto *incident = medium.input()) {
              const Float3 tr = incident->transmittance(make_ray(ray_o, ray_d, 0.f, light.t));
              radiance += sanitize_radiance(beta * tr * light.Le * weight, allow_signed);
              medium.limit(light.t);
            } else {
              radiance += sanitize_radiance(beta * light.Le * weight, allow_signed);
            }
            terminated = true;
          };
        };
      };
      medium.advance(beta, [&](const Float3 &emission) {
        radiance += sanitize_radiance(emission, allow_signed);
      });
      $if(terminated) {
        active = false;
      }
      $elif(miss) {
        Var<BidirDistantLightHit> dist_hit{};
        dist_hit.valid = false;
        $if(!ao_bounce) {
          dist_hit = bidir::bidir_intersect_distant_light(
              scene, lights, params, ray_o, ray_d, history, &fwd_rcvr);
        };
        $if(dist_hit.valid) {
          Float weight = 1.0f;
          $if(!prev_delta & (bounce > 0u) & dist_hit.use_mis & (dist_hit.pdf_dir > 0.0f)) {
            weight = nrc_mis_weight(prev_pdf, dist_hit.pdf_dir);
          };
          radiance += sanitize_radiance(beta * dist_hit.Le * weight, allow_signed);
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
            environment(ray_o, ray_d, history, &fwd_rcvr, ray_dD, env_lcg,
                        ao_bounce, allow_signed);
          };
        } else {
          environment(ray_o, ray_d, history, &fwd_rcvr, ray_dD, env_lcg,
                      ao_bounce, allow_signed);
        }
        active = false;
      }
      $else {
        Bool ao_term_imm = false;
        UInt ao_def_flags = 0u;
        if (surface.options.ambient_occlusion_bounce_approximation) {
          $if(ao_bounce) {
            bidir::bidir_ao_surface_decision(
                scene, ao_bounce, hit.inst, hit.prim, ao_term_imm, ao_def_flags);
          };
        }
        $if(ao_term_imm) {
          active = false;
        }
        $else {
        Bool continued = false;
        Bool next_same_depth = false;
        PendingNrcNee pending{};
        PendingNrcSubsurface pending_sss{};
        Float3 hit_p = make_float3(0.0f);
        Float3 hit_ng = make_float3(0.0f);
        Float next_dP = ray_dP;
        Float next_dD = ray_dD;
        const bidir::SurfaceHistory eval_hist =
            surface.options.ambient_occlusion_bounce_approximation
                ? history.with_flags(ao_def_flags)
                : history;
        bidir::BidirSurfaceEvalInput eval_in{};
        eval_in.ray_dP = ray_dP;
        eval_in.ray_dD = ray_dD;
        eval_in.has_ray_differentials = true;
        eval_in.dP_is_at_hit = false;
        eval_in.ray_time = bidir::kBidirDefaultRayTime;
        eval_in.rng_hash = rng_hash;
        eval_in.rng_offset = eval_hist.rng_offset();
        eval_in.sample_index = sample_index;
        eval_in.has_rng = has_rng;
        eval_in.is_primary_camera_ray = is_primary_cam;
        eval_in.has_primary_override = true;
        eval_in.full_pixel_idx = full_pixel_idx;
        eval_in.record_lod_telemetry = record_lod_telemetry;
        eval_in.minimum_bsdf_pdf = min_bsdf_pdf;
        visit_surface_hit(
            scene, surface, params, ray, hit.inst, hit.prim, hit.bary, distance, eval_hist,
            [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                const shaders::TransformState &transforms,
                const shaders::TriangleVertices &verts,
                const shaders::TriangleNormals &norms, Bool backfacing) noexcept {
              const auto holdout = bidir_apply_surface_holdout(*scene, sd, eval_hist, beta);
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
                const auto hs = eval_hist.shader_state();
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
                  const Float mis_dist = select(
                      distance, length(dg.p - mis_origin_p), has_mis_origin);
                  const Float weight = emission_weight(eff_tri_pdf, mis_dist, dg.ng, wi, true);
                  radiance += sanitize_radiance(beta * em * weight, allow_signed);
                };
                RadianceHit event{scene, lights, params, surface, sd, pool, dg, wi, distance,
                                  hit.inst, hit.prim, eval_hist, rng, transforms,
                                  has_trans, hit_obj, backfacing, min_bsdf_pdf};
                visit(event);
                pending = event.pending_nee;
                pending_sss = event.pending_sss;
                hit_p = dg.p;
                hit_ng = dg.ng;
                $if(event.continued) {
                  const auto next_hist =
                      eval_hist.scatter(event.next_label, event.next_shader_flags, limits);
                  const Bool is_non_adv = event.is_transparent | event.is_portal;
                  const auto step = bidir::SurfaceContinuation::make(
                      eval_hist, next_hist, is_non_adv, event.is_portal);
                  $if(!is_non_adv) {
                    has_mis_origin = true;
                    mis_origin_p = dg.p;
                    mis_origin_ns = dg.ns;
                    mis_origin_has_trans = has_trans;
                    mis_origin_obj = hit_obj;
                    prev_inst = hit.inst;
                    prev_prim = hit.prim;
                    prev_pdf = event.pdf;
                    prev_delta = event.delta;
                    min_bsdf_pdf = select(
                        min_bsdf_pdf, min(min_bsdf_pdf, event.pdf), event.pdf > 0.0f);
                  }
                  $elif(step.reset_mis) {
                    has_mis_origin = false;
                    mis_origin_obj = kInvalidId;
                    prev_pdf = 0.0f;
                    prev_delta = true;
                    prev_inst = select(
                        hit.inst, UInt{kInvalidId}, event.is_portal & event.portal_teleported);
                    prev_prim = select(
                        hit.prim, UInt{kInvalidId}, event.is_portal & event.portal_teleported);
                  }
                  $else {
                    prev_pdf = step.edge_pdf(event.pdf, prev_pdf, prev_delta);
                    prev_inst = hit.inst;
                    prev_prim = hit.prim;
                  };
                  ray_o = bidir::crossing_origin(
                      media != nullptr, event.origin, event.is_transparent, event.is_portal,
                      ray_o, ray_d, distance);
                  ray_d = event.direction;
                  bidir::advance_bidir_ray_cone(
                      ray_dP, ray_dD, distance, event.roughness_sq,
                      is_non_adv, event.delta, next_dP, next_dD);
                  history = next_hist;
                  continued = true;
                  next_same_depth = is_non_adv;
                };
              };
            },
            eval_in);
        $if(pending.active) {
          resolve_direct(hit_p, hit_ng, hit.inst, hit.prim, eval_hist,
                         pending.li, pending.f_cos, pending.pdf_w,
                         pending.beta, pending.train_slot);
        };
        if constexpr (!std::is_same_v<std::decay_t<ExitVisit>, std::nullptr_t>) {
          if (bidir::bidir_scene_has_subsurface(*scene)) {
            $if(!continued & pending_sss.req.active) {
              const Float2 u_entry = rng.pair();
              const Float u_resample = rng();
              const UInt lcg_seed = cast<luisa::uint>(rng() * 16777216.0f);
              const auto exit = bidir::bidir_run_subsurface_transport(
                  scene, surface, params, pending_sss.req, u_entry, u_resample, lcg_seed,
                  [&](UInt, UInt) noexcept { return rng(); });
              $if(exit.valid) {
                const Float3 walk_w = sanitize_radiance(
                    pending_sss.req.entry_weight * exit.walk_throughput, allow_signed);
                beta = sanitize_radiance(beta * walk_w, allow_signed);
                $if(!bidir::is_zero_radiance(beta, allow_signed)) {
                  const bidir::SurfaceHistory exit_hist = eval_hist.subsurface_exit();
                  const UInt exit_obj = bidir::bidir_instance_source_object(scene, exit.inst);
                  Bool exit_continued = false;
                  Float3 exit_next_o = make_float3(0.0f);
                  Float3 exit_next_d = make_float3(0.0f);
                  Float exit_next_pdf = 0.0f;
                  UInt exit_next_label = 0u;
                  const auto evaluate_exit_direct = [&](const Float3 &scale, const UInt &slot) noexcept {
                    if (lights.light_dist_count == 0u) { return; }
                    const auto light = rng.light();
                    const auto rcvr = bidir::make_shading_receiver_context(
                        exit.p, exit.normal, Bool{false}, exit_obj,
                        exit_hist.traversal_visibility(), Bool{true},
                        exit_hist.bounce() == 0u, exit_hist.bounce())
                        .with_history(exit_hist);
                    const auto li = bidir_light_sample_li(
                        scene, lights, params, exit.p, light.choice, light.uv, nullptr, &rcvr);
                    $if(li.valid & (li.pdf_solid > 0.0f) & (dot(exit.ng, li.wi) > 0.0f)) {
                      const auto ev = bidir::bidir_eval_subsurface_exit(
                          surface, exit.p, exit.ng, exit.ns, exit.normal,
                          exit.bump_map_correction, exit.diffusion_table, exit.walk_dir,
                          li.wi, reduced_radiance, li.shader_flags, li.light_obj);
                      $if(!bidir::is_zero_radiance(ev.f_cos, allow_signed) & (ev.pdf_w > 0.0f)) {
                        resolve_direct(exit.p, exit.ng, exit.inst, exit.prim, exit_hist,
                                       li, ev.f_cos, ev.pdf_w, scale, slot);
                      };
                    };
                  };
                  const auto sample_exit = [&]() noexcept {
                    return bidir::bidir_sample_subsurface_exit(
                        surface, exit, rng.pair(), reduced_radiance);
                  };
                  const auto advance_exit = [&](const Var<BidirBsdfSample> &bs_exit) noexcept {
                    exit_next_o = offset_ray_origin_dir(exit.p, exit.ng, bs_exit.wo);
                    exit_next_d = bs_exit.wo;
                    exit_next_pdf = bs_exit.pdf_w;
                    exit_next_label = bs_exit.label;
                    exit_continued = true;
                  };
                  visit_exit(exit, exit_hist, distance, evaluate_exit_direct, sample_exit, advance_exit);
                  $if(exit_continued) {
                    has_mis_origin = true;
                    mis_origin_p = exit.p;
                    mis_origin_ns = exit.normal;
                    mis_origin_has_trans = false;
                    mis_origin_obj = exit_obj;
                    ray_o = exit_next_o;
                    ray_d = exit_next_d;
                    bidir::advance_bidir_ray_cone(
                        ray_dP, ray_dD, distance, 1.0f, Bool{false}, Bool{false}, next_dP, next_dD);
                    prev_inst = exit.inst;
                    prev_prim = exit.prim;
                    prev_pdf = exit_next_pdf;
                    prev_delta = false;
                    min_bsdf_pdf = select(
                        min_bsdf_pdf, min(min_bsdf_pdf, exit_next_pdf), exit_next_pdf > 0.0f);
                    history = exit_hist.scatter(exit_next_label, UInt{0u}, limits);
                    continued = true;
                    next_same_depth = false;
                  };
                };
              };
            };
          }
        }
        $if(!continued) {
          active = false;
        }
        $else {
          ray_dP = next_dP;
          ray_dD = next_dD;
          bounce += select(1u, 0u, next_same_depth);
          active = Bool{true};
        };
        }; // $if(!ao_term_imm)
      };
    };
  }
};

} // namespace psycles::render::detail::nrc
