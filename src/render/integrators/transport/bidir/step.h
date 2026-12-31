// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "connection_surface.h"
#include "pdf.h"
#include "subsurface.h"

namespace psycles::render::detail::bidir {

// Incoming edge, independent of the walk's storage and sampling strategy.
// The transport mode is fixed at recording time. The parallel first edge
// is either an orthographic camera ray or a ray from an infinite emitter.
struct SubpathEdge {
  BsdfTransport transport;
  Expr<bool> parallel;
  const UInt &index;
  const Var<BidirVertexGpu> &previous;
  const Float3 &origin;
  const Float3 &direction;
  const Float3 &beta;
  const Float &pdf;

  [[nodiscard]] bool from_camera() const noexcept {
    return transport.mode == TransportMode::radiance;
  }

  // At i the actual length of (i-1 -> i) is known for the first time.
  // A strategy shifting the split past i-1 needs the density at i-2.
  // Aborted walks and the sensor never need a speculative reverse SVM.
  template<typename Vertices>
  void complete(Vertices &&vertices, const ConnectionSurface &surface, const Float &distance) const noexcept {
    const auto first = from_camera() ? 3u : 2u;
    $if((index >= first) & !has_flag(previous, kFlagDelta | kFlagSubsurfaceExit | kFlagPortalExit)) {
      auto prior = vertices[index - 2u];
      prior.pdf_rev = surface.reverse_pdf(transport, previous, prior, direction, previous.wo, distance);
      vertices.write(index - 2u, prior);
    };
  }

  [[nodiscard]] Float forward_density(const Var<BidirVertexGpu> &v) const noexcept {
    const Float3 delta = v.p - previous.p;
    const Float d2 = max(dot(delta, delta), 1.0e-12f);
    const Float cosine = abs(dot(v.ng, -direction));
    const Float area_pdf = pdf * cosine / d2;
    const Float parallel_pdf = from_camera() ? pdf : pdf * cosine;
    return select(select(0.0f, area_pdf, !has_flag(previous, kFlagDelta)),
                  select(area_pdf, parallel_pdf, parallel), index == 1u);
  }

  [[nodiscard]] Var<BidirVertexGpu> analytic_light(
      const Var<BidirAnalyticAreaHit> &hit) const noexcept {
    Var<BidirVertexGpu> v{};
    v.p = hit.hit_p;
    v.ng = hit.ng;
    v.ns = hit.ng;
    v.emission = hit.Le;
    v.wo = -direction;
    v.beta = beta;
    v.incident_history = previous.scattered_history;
    v.pdf_fwd = forward_density(v);
    v.pdf_rev = 0.0f;
    v.spec_eta = 1.0f;
    v.inst_id = kInvalidId;
    v.prim_id = kAnalyticLightTag | hit.light_idx;
    v.light_dist_idx = hit.shader_id;
    v.portal_seg_beta = make_float3(1.0f);
    v.packed_type_flags = pack_type_flags(
        kVertLight, kFlagEmissive | select(0u, kFlagCameraOnlyEmission, !hit.use_mis));
    return v;
  }

  [[nodiscard]] Var<BidirVertexGpu> distant_light(
      const BidirLightMeta &meta, const Var<BidirDistantLightHit> &hit) const noexcept {
    Var<BidirVertexGpu> v{};
    v.p = origin + direction * (meta.scene_radius * 2.0f);
    v.ng = -direction;
    v.ns = -direction;
    v.emission = hit.Le;
    v.wo = -direction;
    v.beta = beta;
    v.incident_history = previous.scattered_history;
    v.pdf_fwd = pdf;
    v.pdf_rev = 0.0f;
    v.spec_eta = 1.0f;
    v.inst_id = kInvalidId;
    v.prim_id = kAnalyticLightTag | hit.light_idx;
    v.light_dist_idx = hit.shader_id;
    v.portal_seg_beta = make_float3(1.0f);
    v.packed_type_flags = pack_type_flags(
        kVertLight, kFlagInfiniteLight | kFlagEmissive | select(0u, kFlagCameraOnlyEmission, !hit.use_mis));
    return v;
  }

  [[nodiscard]] Var<BidirVertexGpu> environment(
      const std::shared_ptr<SceneData> &scene,
      const BidirLightMeta &meta,
      const Var<RenderKernelParameters> &params,
      const BidirLightReceiverContext *receiver = nullptr,
      Float ray_dD = 0.0f,
      std::optional<UInt> lcg_state = std::nullopt) const noexcept {
    Var<BidirVertexGpu> v{};
    v.p = origin + direction * (meta.scene_radius * 2.0f);
    v.emission = bidir_eval_env_radiance(
        scene, meta, params, origin, direction,
        SurfaceHistory{previous.scattered_history}, BackgroundEvaluation::forward,
        receiver, ray_dD, lcg_state);
    v.ng = -direction;
    v.ns = -direction;
    v.wo = -direction;
    v.beta = beta;
    v.incident_history = previous.scattered_history;
    v.pdf_fwd = pdf;
    v.pdf_rev = 0.0f;
    v.spec_eta = 1.0f;
    v.inst_id = kInvalidId;
    v.prim_id = kInvalidId;
    v.light_dist_idx = 0u;
    v.portal_seg_beta = make_float3(1.0f);
    UInt env_mis_flag =
        ((scene->background_shader_flags & shaders::shader_use_mis) == 0u)
            ? UInt{kFlagCameraOnlyEmission}
            : UInt{0u};
    if (scene->has_shadow_links) {
      $if(uses_linked_shadows(*scene, UInt{scene->source_background_object_index})) {
        env_mis_flag |= kFlagCameraOnlyEmission;
      };
    }
    v.packed_type_flags = pack_type_flags(
        kVertLight, UInt{kFlagInfiniteLight | kFlagEmissive} | env_mis_flag);
    return v;
  }
};

// When portals, analytic lights, or LightTree weight s=1 NEE by local geometry,
// adjust v0/v1 forward PDFs so ui=1 yields p_{s=1}/p_{s=2} while v0.pdf_fwd * v1.pdf_fwd stays invariant.
template<typename WriteV0>
inline void adjust_infinite_light_first_hit(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    const Bool &is_first_nontrans,
    const Var<BidirVertexGpu> &prev,
    const Float3 &ray_d,
    Var<BidirVertexGpu> &step_vertex,
    WriteV0 &&write_v0) noexcept {
  const auto rcvr = make_shading_receiver_context(
      step_vertex.p, step_vertex.ns, has_flag(step_vertex, kFlagHasTransmission),
      bidir_instance_source_object(scene, step_vertex.inst_id))
      .with_history(SurfaceHistory{step_vertex.incident_history});
  if ((scene->background_portal_weight > 0.0f || meta.use_light_tree) && meta.has_env_in_dist != 0u) {
    $if(is_first_nontrans & has_flag(prev, kFlagInfiniteLight) &
        (prev.prim_id == kInvalidId) & !has_flag(prev, kFlagDelta)) {
      const Float p_pos = bidir_light_pdf_le(
          scene, meta, params, prev, ray_d, &step_vertex.p, &rcvr).pdf_dir;
      $if(p_pos > 0.0f) {
        auto v0 = prev;
        v0.pdf_fwd = p_pos;
        write_v0(v0);
        step_vertex.pdf_fwd *= prev.pdf_fwd / max(p_pos, 1.0e-20f);
      };
    };
  }
  if (meta.has_analytic_lights || meta.use_light_tree) {
    $if(is_first_nontrans & !has_flag(prev, kFlagDelta)) {
      const Bool is_analytic = (prev.prim_id != kInvalidId) & ((prev.prim_id & kAnalyticLightTag) != 0u);
      const Bool finite_ok = !has_flag(prev, kFlagInfiniteLight) &
                             (is_analytic | Bool{meta.use_light_tree});
      const Bool distant_lt = has_flag(prev, kFlagInfiniteLight) & is_analytic & Bool{meta.use_light_tree};
      $if(finite_ok) {
        const Float p_nee = bidir_light_pdf_le(
            scene, meta, params, prev, ray_d, &step_vertex.p, &rcvr).pdf_pos;
        $if(p_nee > 0.0f) {
          auto v0 = prev;
          v0.pdf_fwd = p_nee;
          write_v0(v0);
          step_vertex.pdf_fwd *= prev.pdf_fwd / max(p_nee, 1.0e-20f);
        };
      }
      $elif(distant_lt) {
        const Float p_nee = bidir_light_pdf_le(
            scene, meta, params, prev, ray_d, &step_vertex.p, &rcvr).pdf_dir;
        $if(p_nee > 0.0f) {
          auto v0 = prev;
          v0.pdf_fwd = p_nee;
          write_v0(v0);
          step_vertex.pdf_fwd *= prev.pdf_fwd / max(p_nee, 1.0e-20f);
        };
      };
    };
  }
}

struct BidirPcgSubsurfaceDraw {
  samplers::pcg::Stream &rng;
  [[nodiscard]] Float2 entry_or_disk() noexcept { return rng.next_float2(); }
  [[nodiscard]] Float resample() noexcept { return rng.next_float(); }
  [[nodiscard]] Float2 exit_bsdf() noexcept { return rng.next_float2(); }
  [[nodiscard]] UInt lcg_seed() noexcept { return rng.next_uint(); }
  [[nodiscard]] Float walk_step(UInt, UInt) noexcept { return rng.next_float(); }
};

// All entries are local DSL values. The caller chooses whether the next ray
// is traced inline, placed in a queue or resumed from a coroutine frame.
struct SurfaceStep {
  Var<BidirVertexGpu> vertex{};
  Float3 origin = make_float3(0.0f);
  Float3 direction = make_float3(0.0f);
  Float3 beta = make_float3(0.0f);
  Float3 step_weight = make_float3(1.0f);
  Float pdf = 0.0f;
  Float bsdf_pick_pdf = 1.0f;
  Float next_min_bsdf_pdf = std::numeric_limits<float>::max();
  Float transparency_add = 0.0f;
  Float roughness_sq = 0.0f;
  Bool is_transparent = false;
  Bool is_delta = false;
  Bool is_portal = false;
  Bool portal_teleported = false;
  Bool valid = false;
  Bool vertex_valid = true;
  UInt next_skip_inst = kInvalidId;
  UInt next_skip_prim = kInvalidId;

  template<typename Hit, typename Sample, typename SubsurfaceDraw = BidirPcgSubsurfaceDraw>
  void record(const SubpathEdge &edge,
              const std::shared_ptr<SceneData> &scene,
              const BidirSurfaceContext &surface,
              const Var<RenderKernelParameters> &params,
              const Var<luisa::compute::Ray> &ray, const Hit &hit,
              const Float &distance, const UInt &max_vertices,
              Sample &&sample,
              const BidirLightReceiverContext *fwd_rcvr = nullptr,
              const BidirSurfaceEvalInput &eval_in = {},
              SubsurfaceDraw *subsurface_draw = nullptr) noexcept {
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    const auto limits =
        edge.from_camera()
            ? bidir_state_limits(params, surface.options.surface_reflection_limit)
            : bidir_light_walk_limits(params);
    const Float3 incoming = -edge.direction;
    vertex.p = edge.origin + edge.direction * distance;
    vertex.wo = incoming;
    vertex.beta = edge.beta;
    vertex.pdf_rev = 0.0f;
    vertex.inst_id = hit.inst;
    vertex.prim_id = hit.prim;
    vertex.bary = hit.bary;
    vertex.light_dist_idx = kInvalidId;
    vertex.spec_eta = 1.0f;
    vertex.min_bsdf_pdf = eval_in.minimum_bsdf_pdf;
    vertex.sss_weight = make_float3(1.0f);
    vertex.diffusion_table = 0u;
    vertex.portal_seg_beta = make_float3(1.0f);
    vertex.pre_portal_dir = make_float3(0.0f);
    next_min_bsdf_pdf = eval_in.minimum_bsdf_pdf;
    next_skip_inst = hit.inst;
    next_skip_prim = hit.prim;
    vertex_valid = true;

    const SurfaceHistory history{edge.previous.scattered_history};
    const Bool term_on_next = history.terminate_on_next_surface();
    const Bool term_after_trans = history.terminate_after_transparent();
    vertex.incident_history = history.bits;
    vertex.incident_distance = distance;
    BidirSubsurfaceRequest sss_req{};
    visit_surface_hit(
        scene, surface, params, ray, hit.inst, hit.prim, hit.bary, distance, history,
        [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
            const shaders::TransformState &transforms,
            const shaders::TriangleVertices &verts,
            const shaders::TriangleNormals &norms, Bool backfacing) noexcept {
          vertex.incident_dP = sd.dP;
          vertex.incident_dI = sd.dI;
          vertex.lcg_hash = eval_in.rng_hash;
          vertex.sample_idx = eval_in.sample_index;
          const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
          vertex.ng = dg.ng;
          vertex.ns = dg.ns;
          const auto holdout = bidir_apply_surface_holdout(*scene, sd, history, edge.beta);
          transparency_add = holdout.transparency_add;
          $if(holdout.terminated) {
            vertex.packed_type_flags = pack_type_flags(kVertSurface, kFlagDelta);
            vertex.pdf_fwd = edge.forward_density(vertex);
          }
          $else {
          UInt flags = select(0u, kFlagTerminal, term_on_next | term_after_trans);
          $if(backfacing) { flags |= kFlagBackfacing; };
          $if(dg.smooth) { flags |= kFlagSmooth; };
          const Bool has_trans = bidir_pool_has_transmission(pool);
          $if(has_trans) { flags |= kFlagHasTransmission; };
          if (surface.options.has_filter_glossy) {
            const Bool has_gt = bidir_pool_has_glossy_or_transmission(pool);
            $if(has_gt) { flags |= kFlagHasGlossyOrTransmission; };
            if (edge.from_camera()) {
              const Float blur_pdf = params.filter_glossy * eval_in.minimum_bsdf_pdf;
              $if((params.filter_glossy < std::numeric_limits<float>::max()) &
                  (eval_in.minimum_bsdf_pdf < 1.0e30f) &
                  (blur_pdf < 1.0f) &
                  has_gt) {
                flags |= kFlagFilterGlossyBlurred;
              };
            }
          }
          const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
          if (edge.from_camera()) {
            const UInt hit_obj = bidir_instance_source_object(scene, hit.inst);
            const auto hs = history.shader_state();
            const Bool em_vis = bidir_forward_emission_visible(
                *scene, sd.shader, hit_obj, hs.visibility, hs.flag, fwd_rcvr);
            const Float3 emission =
                bidir_shader_emission_radiance(sd) *
                bidir_apply_forward_light_contribution(*scene, hit_obj, hs.visibility, hs.flag);
            $if(!is_black(emission) & em_vis) {
              const auto faces = sampled_faces(scene, sd, hit.inst);
              flags |= kFlagEmissive;
              $if(faces.front & faces.back) { flags |= kFlagTwoSidedLight; };
              const Bool linked_shadows =
                  scene->has_shadow_links ? uses_linked_shadows(*scene, hit_obj) : Bool{false};
              $if(!faces.samples(backfacing) | linked_shadows) {
                flags |= kFlagCameraOnlyEmission;
              };
              // The graph may depend on UVs, ray direction or backfacing.
              // A shader index alone cannot reproduce this camera hit.
              vertex.emission = emission;
              vertex.light_dist_idx = bidir_surface_emissive_shader_flags(
                  scene, hit.inst, sd.shader, (flags & kFlagCameraOnlyEmission) == 0u);
            };
            $if((term_on_next | !connectable) & (is_black(emission) | !em_vis)) { flags |= kFlagDelta; };
          } else {
            $if(term_on_next | !connectable) { flags |= kFlagDelta; };
            if (bidir_scene_has_subsurface(*scene)) {
              $if(!term_on_next & !term_after_trans & bidir_pool_has_bssrdf(*scene, pool)) {
                vertex.sss_weight.y = bidir_pool_bsdf_selection_prob(*scene, sd, pool);
              };
            }
          }

          const auto record_sampled_bsdf = [&](const Var<BidirBsdfSample> &bs) noexcept {
            $if(bs.valid & (bs.pdf_w > 0.0f)) {
              const Float3 weight = sanitize_radiance(edge.beta * bs.weight, allow_signed);
              $if(is_finite3(weight) & !is_zero_radiance(weight, allow_signed)) {
                direction = bs.wo;
                is_portal = bs.is_portal;
                portal_teleported = bs.portal_teleported;
                is_transparent =
                    bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                $if(bs.is_portal) {
                  origin = bs.portal_p;
                  $if(bs.portal_teleported) {
                    next_skip_inst = kInvalidId;
                    next_skip_prim = kInvalidId;
                  };
                }
                $else {
                  origin = offset_ray_origin_dir(vertex.p, vertex.ng, direction);
                };
                beta = weight;
                step_weight = sanitize_radiance(bs.weight, allow_signed);
                pdf = bs.pdf_w;
                bsdf_pick_pdf = bs.pdf_w;
                roughness_sq = bs.roughness_sq;
                is_delta = bs.is_delta;
                next_min_bsdf_pdf = select(
                    eval_in.minimum_bsdf_pdf,
                    min(eval_in.minimum_bsdf_pdf, bs.pdf_w),
                    !is_transparent & !bs.is_portal & (bs.pdf_w > 0.0f));
                vertex.spec_eta = bs.eta;
                vertex.scattered_history = history.scatter(bs.label, sd.flag, limits).bits;
                $if(bs.is_delta) {
                  UInt delta = select(kFlagDelta, kFlagDelta | kFlagSpecTransmit, bs.is_transmit);
                  $if(is_transparent) {
                    delta |= kFlagTransparentPass;
                  };
                  vertex.packed_type_flags = pack_type_flags(kVertSurface, flags | delta);
                  pdf = 0.0f;
                };
                valid = true;
              };
            };
          };

          $if(term_on_next) {
            vertex.packed_type_flags = pack_type_flags(kVertSurface, flags);
            vertex.pdf_fwd = edge.forward_density(vertex);
          }
          $else {
          if (edge.from_camera() && bidir_scene_has_subsurface(*scene) &&
              subsurface_draw != nullptr) {
            $if(!term_after_trans & bidir_pool_has_bssrdf(*scene, pool)) {
              const Float3 u3 = sample();
              const Float p_B = bidir_pool_bsdf_selection_prob(*scene, sd, pool);
              const auto pick = shaders::bsdf::pick_closure(sd, u3, edge.transport.domain);
              sss_req = bidir_extract_picked_subsurface(
                  *scene, sd, pool, pick, vertex.p, dg.ng, dg.ns, incoming,
                  hit.inst, hit.prim, backfacing, history.bits,
                  eval_in.rng_hash, eval_in.sample_index);
              $if(!sss_req.active) {
                $if(p_B <= 1.0e-6f) {
                  vertex.packed_type_flags = pack_type_flags(kVertSurface, flags);
                  vertex.pdf_fwd = 0.0f;
                  vertex_valid = false;
                }
                $else {
                  const Float inv_pB = 1.0f / p_B;
                  flags |= kFlagBssrdfEntryBsdfBranch;
                  vertex.beta = edge.beta * inv_pB;
                  vertex.sss_weight = make_float3(inv_pB, p_B, 1.0f);
                  vertex.packed_type_flags = pack_type_flags(kVertSurface, flags);
                  vertex.pdf_fwd = edge.forward_density(vertex) * p_B;
                  $if((edge.index + 1u < max_vertices) |
                      bidir_pool_has_transparent(pool) |
                      (scene && bidir_scene_may_have_ray_portal(*scene))) {
                    const auto bs = bidir_bsdf_sample_picked(
                        surface, sd, pool, pick, edge.transport, &transforms);
                    record_sampled_bsdf(bs);
                    $if(valid & !is_delta) {
                      pdf *= inv_pB;
                    };
                  };
                };
              };
            }
            $else {
              vertex.packed_type_flags = pack_type_flags(kVertSurface, flags);
              vertex.pdf_fwd = edge.forward_density(vertex);
              $if((edge.index + 1u < max_vertices) |
                  bidir_pool_has_transparent(pool) |
                  (scene && bidir_scene_may_have_ray_portal(*scene))) {
                record_sampled_bsdf(
                    bidir_bsdf_sample(surface, sd, pool, sample(), edge.transport, &transforms));
              };
            };
          } else {
            vertex.packed_type_flags = pack_type_flags(kVertSurface, flags);
            vertex.pdf_fwd = edge.forward_density(vertex);

            // Sample only if another vertex fits (or non-advancing transparent/portal pass-through).
            // A rejected endpoint must not consume a primary-sample dimension in MLT streams.
            $if((edge.index + 1u < max_vertices) |
                bidir_pool_has_transparent(pool) |
                (edge.from_camera() && scene && bidir_scene_may_have_ray_portal(*scene))) {
              record_sampled_bsdf(
                  bidir_bsdf_sample(surface, sd, pool, sample(), edge.transport, &transforms));
            };
          }
          };
          };
        },
        eval_in);

    if (edge.from_camera() && bidir_scene_has_subsurface(*scene) &&
        subsurface_draw != nullptr) {
      $if(sss_req.active) {
        const Float2 u_entry = subsurface_draw->entry_or_disk();
        const Float u_res = subsurface_draw->resample();
        const Float2 u_exit = subsurface_draw->exit_bsdf();
        const UInt lcg = subsurface_draw->lcg_seed();
        const auto exit = bidir_run_subsurface_transport(
            scene, surface, params, sss_req, u_entry, u_res, lcg,
            [&](UInt st, UInt sl) noexcept { return subsurface_draw->walk_step(st, sl); });
        const Float3 sss_factor = sanitize_radiance(sss_req.entry_weight * exit.walk_throughput);
        const Float3 exit_beta = sanitize_radiance(edge.beta * sss_factor, allow_signed);
        $if(!exit.valid | is_zero_radiance(exit_beta, allow_signed)) {
          vertex_valid = false;
          valid = false;
        }
        $else {
          const SurfaceHistory exit_hist = history.subsurface_exit();
          vertex.p = exit.p;
          vertex.ng = exit.ng;
          vertex.ns = exit.normal;
          vertex.wo = exit.walk_dir;
          vertex.beta = exit_beta;
          vertex.emission = exit.ns;
          vertex.bary = exit.bary;
          vertex.pdf_fwd = 1.0f;
          vertex.pdf_rev = 0.0f;
          vertex.spec_eta = 1.0f;
          vertex.min_bsdf_pdf = eval_in.minimum_bsdf_pdf;
          vertex.portal_seg_beta = make_float3(1.0f);
          vertex.pre_portal_dir = make_float3(0.0f);
          vertex.inst_id = exit.inst;
          vertex.prim_id = exit.prim;
          vertex.light_dist_idx = kInvalidId;
          const UInt exit_flags =
              kFlagSubsurfaceExit |
              select(0u, kFlagSmooth, exit.smooth) |
              select(0u, kFlagBumpMapCorrection, exit.bump_map_correction);
          vertex.packed_type_flags = pack_type_flags(kVertSurface, exit_flags);
          vertex.incident_history = exit_hist.bits;
          vertex.scattered_history = exit_hist.bits;
          vertex.sss_weight = sss_factor;
          vertex.diffusion_table = exit.diffusion_table;
          next_skip_inst = exit.inst;
          next_skip_prim = exit.prim;
          vertex_valid = true;
          $if(edge.index + 1u < max_vertices) {
            const auto bs_exit = bidir_sample_subsurface_exit(
                surface, exit, u_exit, edge.transport);
            const Float3 cb = sanitize_radiance(exit_beta * bs_exit.weight, allow_signed);
            $if(bs_exit.valid & (bs_exit.pdf_w > 0.0f) & !is_zero_radiance(cb, allow_signed)) {
              direction = bs_exit.wo;
              origin = offset_ray_origin_dir(exit.p, exit.ng, direction);
              beta = cb;
              step_weight = sanitize_radiance(bs_exit.weight, allow_signed);
              pdf = bs_exit.pdf_w;
              bsdf_pick_pdf = bs_exit.pdf_w;
              next_min_bsdf_pdf = select(
                  eval_in.minimum_bsdf_pdf,
                  min(eval_in.minimum_bsdf_pdf, bs_exit.pdf_w),
                  bs_exit.pdf_w > 0.0f);
              roughness_sq = 1.0f;
              is_transparent = false;
              is_delta = false;
              vertex.scattered_history =
                  exit_hist.scatter(bs_exit.label, UInt{0u}, limits).bits;
              valid = true;
            };
          };
        };
      };
    }
  }
};

struct BidirCameraWalkReceiver {
  BidirLightReceiverContext rcvr{};
  Bool prev_had_transmission{false};
};

template<typename Vertices>
[[nodiscard]] inline BidirCameraWalkReceiver bidir_camera_walk_receiver(
    const std::shared_ptr<SceneData> &scene,
    const Vertices &cam_verts,
    const UInt &cur_idx,
    const SurfaceHistory &history) noexcept {
  Bool valid = false;
  Float3 origin = make_float3(0.0f);
  Float3 ns = make_float3(0.0f, 0.0f, 1.0f);
  Bool has_trans = false;
  UInt obj = kInvalidId;
  Int j = cast<int>(cur_idx) - 1;
  $while(j > 0) {
    const auto cand = cam_verts[cast<luisa::uint>(j)];
    $if(!has_flag(cand, kFlagTransparentPass)) {
      valid = true;
      origin = cand.p;
      ns = cand.ns;
      has_trans = has_flag(cand, kFlagHasTransmission);
      obj = bidir_instance_source_object(scene, cand.inst_id);
      $break;
    };
    j -= 1;
  };
  return {.rcvr = make_forward_receiver_context(
              valid, origin, ns, has_trans, obj, history.traversal_visibility(), cur_idx == 1u)
              .with_history(history),
          .prev_had_transmission = has_trans};
}

template<typename Vertices, typename WriteV0>
[[nodiscard]] inline Bool bidir_complete_light_first_hit(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Vertices &light_verts,
    const UInt &cur_idx,
    const UInt &hit_inst,
    const Float3 &ray_d,
    SurfaceStep &step,
    WriteV0 &&write_v0) noexcept {
  Bool prior_nontrans = false;
  UInt k = 1u;
  $while((k < cur_idx) & !prior_nontrans) {
    prior_nontrans = !has_flag(light_verts[k], kFlagTransparentPass);
    k += 1u;
  };
  const Bool first_nontrans = !prior_nontrans & !has_flag(step.vertex, kFlagTransparentPass);
  Bool recv_ok = true;
  $if(first_nontrans) {
    const auto v0 = light_verts[0u];
    const auto v0_meta = bidir_light_vertex_meta(scene, v0);
    if (scene->has_receiver_links) {
      recv_ok = !excludes_light_path(
          *scene, v0_meta.light_obj, bidir_instance_source_object(scene, hit_inst), false);
    }
    $if(recv_ok) {
      adjust_infinite_light_first_hit(
          scene, light_meta, params, Bool{true}, v0, ray_d, step.vertex, write_v0);
      $if(step.valid) {
        const auto nh = SurfaceHistory{step.vertex.scattered_history}.shader_state();
        $if(!light_shader_visible(v0_meta.shader_flags, nh.visibility, nh.flag)) {
          step.valid = false;
        }
        $else {
          step.beta *= bidir_apply_forward_light_contribution(
              *scene, v0_meta.light_obj, nh.visibility, nh.flag);
          $if(is_black(step.beta)) {
            step.valid = false;
          };
        };
      };
    }
    $else {
      step.valid = false;
    };
  };
  return recv_ok;
}

} // namespace psycles::render::detail::bidir
