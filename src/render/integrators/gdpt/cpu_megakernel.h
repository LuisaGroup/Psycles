#pragma once

#include "../transport/bidir/traversal.h"
#include "../../sensors/pixel_index.h"
#include "../transport/bidir/light.h"
#include "../transport/bidir/surface.h"
#include "../transport/surface/partition.h"
#include "subsurface.h"
#include "types.h"

#include "../transport/shift/visibility.h"

namespace psycles::render::detail::gdpt {

using luisa::compute::isinf;
using luisa::compute::isnan;

using GdptCpuMegaShader = Shader1D<
    Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
    RenderKernelParameters, bidir::BidirCameraParams,
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    float, float>;

// Single-dispatch CPU megakernel for GDPT (ReSTIR PT hybrid shift mapping).
// Runs all base bounces, inline shadow/SSS/reconnection rays, and all 4 neighbor shifts
// in stack-local L1 memory with zero per-bounce dispatches and at most 4 gradient atomics per pixel.
[[nodiscard]] inline GdptCpuMegaShader gdpt_compile_cpu_megakernel(
    const std::shared_ptr<SceneData> &scene,
    CameraProjection proj,
    const bidir::BidirLightMeta &light_meta,
    bool has_sss,
    const ShaderOption &opt,
    bidir::BidirSurfaceContextOptions surf_opts = {}) {
  Kernel1D k = [scene, proj, light_meta, has_sss, surf_opts](
                   BufferFloat accum_primal,
                   BufferFloat accum_gx,
                   BufferFloat accum_gy,
                   BufferFloat accum_transparency,
                   Var<RenderKernelParameters> params,
                   Var<bidir::BidirCameraParams> cam,
                   UInt pixel_count,
                   UInt sample_first,
                   UInt total_samples,
                   UInt max_d,
                   Float tau_r,
                   Float d_min) noexcept {
    set_block_size(64u);
    const UInt pix = dispatch_x();
    $if(pix < pixel_count) {
      const Int W = cast<int>(cam.window_w);
      const Int H = cast<int>(cam.window_h);
      const UInt x = pix % cam.window_w;
      const UInt y = pix / cam.window_w;
      const UInt raster = sensors::full_raster_pixel(cam, x, y);
      const Int px = cast<int>(x);
      const Int py = cast<int>(y);
      bidir::BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};

      Float3 acc_p = make_float3(0.0f);
      Float acc_trans = 0.0f;
      Float3 acc_gx_self = make_float3(0.0f);
      Float3 acc_gx_left = make_float3(0.0f);
      Float3 acc_gy_self = make_float3(0.0f);
      Float3 acc_gy_up = make_float3(0.0f);

      ArrayVar<GdptBaseBounceRecGpu, kGdptMaxDepth + 1u> base_recs;
      ArrayVar<float3, kGdptMaxDepth + 1u> base_nee_replay_rgb;
      ArrayVar<float3, kGdptMaxDepth + 1u> base_sss_nee_rgb;

      UInt s_i = 0u;
      $while(s_i < total_samples) {
        const UInt sample_id = sample_first + s_i;
        const UInt path_seed = gdpt_path_seed(params.seed, raster, sample_id);
        const Float2 sub_u = gdpt_rand_subpixel(path_seed);
        Float2 lens_u = make_float2(0.0f);
        $if(cam.has_dof != 0u) {
          lens_u = gdpt_rand_lens(path_seed);
        };

        Var<GdptReconnectRecGpu> rc{};
        rc.rc_depth = kGdptNoReconnect;
        rc.base_max_d = 0u;
        rc.flags = 0u;
        rc.x_k_inst = kInvalidId;
        rc.x_k_prim = kInvalidId;
        rc.rc_nee_shader_flags = shaders::shader_use_mis;
        rc.rc_nee_light_obj = kInvalidId;
        Bool base_rc_nee_vis = false;
        Float3 rc_L_deeper = make_float3(0.0f);
        Float3 rc_base_C_deeper = make_float3(0.0f);
        Bool base_valid = false;

        // ============================================================
        // Phase 1: Base path (stack-local, inline shadow & SSS)
        // ============================================================
        const auto cr0 = bidir::bidir_camera_generate_ray(
            cam, cast<luisa::uint>(px), cast<luisa::uint>(py), sub_u, lens_u);
        $if(!cr0.valid) {
          acc_trans += 1.0f;
        }
        $else {
          base_valid = true;
          Float3 ray_o = cr0.origin;
          Float3 ray_d = cr0.dir;
          Float ray_dP = cr0.dP;
          Float ray_dD = cr0.dD;
          Float3 beta = make_float3(1.0f);
          Float3 beta_sub = make_float3(1.0f);
          Float prev_bsdf_pdf = 0.0f;
          Float3 prev_p = cr0.origin;
          UInt skip_inst = kInvalidId;
          UInt skip_prim = kInvalidId;
          UInt rc_state = 0u;
          UInt prev_flags = kGdptPrevDelta | kGdptPrevTransBg;
          Float3 mis_origin_p = cr0.origin;
          UInt packed_mis_ns = 0u;
          UInt mis_receiver_obj = kInvalidId;
          bidir::SurfaceHistory history = bidir::SurfaceHistory::camera();

          UInt depth = 0u;
          $while(depth <= max_d) {
            const Bool prev_is_delta = (prev_flags & kGdptPrevDelta) != 0u;
            const Bool prev_is_rough = (prev_flags & kGdptPrevRough) != 0u;
            const Bool prev_has_trans = (prev_flags & kGdptPrevHasTrans) != 0u;
            const Bool prev_valid_mis = (prev_flags & kGdptPrevValidMis) != 0u;
            const Bool prev_trans_bg = history.transparent_background();
            const auto fwd_rcvr = bidir::make_forward_receiver_context(
                prev_valid_mis, mis_origin_p,
                bidir::bidir_unpack_octahedral_normal(packed_mis_ns),
                prev_has_trans, mis_receiver_obj, history.traversal_visibility(),
                depth == 0u);

            $if(rc_state == 0u) {
              rc.base_max_d = depth;
              Var<GdptBaseBounceRecGpu> empty_r{};
              empty_r.flags = 0u;
              empty_r.em_rc_inst = kInvalidId;
              empty_r.em_rc_prim = kInvalidId;
              empty_r.em_rc_shader_flags = shaders::shader_use_mis;
              empty_r.em_rc_light_obj = kInvalidId;
              base_recs[depth] = empty_r;
              base_nee_replay_rgb[depth] = make_float3(0.0f);
              if (has_sss) {
                base_sss_nee_rgb[depth] = make_float3(0.0f);
              }
            };

            const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
            const auto hit = bidir::bidir_trace_closest(
                scene, ray, skip_inst, skip_prim, history.traversal_visibility());
            const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
            Var<bidir::BidirAnalyticAreaHit> al_hit{};
            al_hit.valid = false;
            Bool terminated_by_analytic = false;
            $if(depth == 0u) {
              const auto al = bidir::bidir_accumulate_forward_analytic_lights(
                  scene, light_meta, params, ray_o, ray_d, tri_t, history,
                  Bool{false}, &fwd_rcvr);
              const Float3 C_al = bidir::sanitize_radiance(beta * al.radiance);
              $if(!bidir::is_black(C_al)) {
                acc_p += C_al;
                $if(rc_state == 0u) {
                  base_recs[depth].C_em_replay += C_al;
                  base_recs[depth].flags |= kGdptBounceEmReplayValid;
                };
              };
              terminated_by_analytic = al.terminated;
            }
            $else {
              al_hit = bidir::bidir_intersect_analytic_area_light(
                  scene, light_meta, params, ray_o, ray_d, tri_t, history,
                  prev_has_trans, &fwd_rcvr);
            };

            auto handle_emission_hit = [&](Float3 Le, Float l_pdf_w, Float3 hit_p,
                                           Float3 hit_ng, Float hit_t,
                                           UInt em_inst, UInt em_prim,
                                           Bool is_finite_em, Bool is_env,
                                           Bool two_sided, Float em_pdf_pos,
                                           UInt em_shader_flags = UInt{shaders::shader_use_mis},
                                           UInt em_light_obj = UInt{kInvalidId}) noexcept {
              Float mis_w = 1.0f;
              $if(!prev_is_delta & (l_pdf_w > 0.0f)) {
                mis_w = prev_bsdf_pdf / max(prev_bsdf_pdf + l_pdf_w, 1.0e-12f);
              };
              const Float3 unit_em = bidir::sanitize_radiance(Le * mis_w);
              const Float3 C_em = bidir::sanitize_radiance(beta * unit_em);
              $if(!bidir::is_black(C_em)) {
                acc_p += C_em;
                $if(rc_state == 0u) {
                  auto rec = base_recs[depth];
                  const Float cos_l = abs(dot(hit_ng, -ray_d));
                  const Bool do_em_rc = is_finite_em & (depth >= 1u) & prev_is_rough &
                                        shift::accepts(hit_t, cos_l, d_min);
                  $if(do_em_rc) {
                    rec.em_rc_p = hit_p;
                    rec.em_rc_ng = hit_ng;
                    rec.em_rc_Le = bidir::sanitize_radiance(Le);
                    rec.em_rc_prev_p = prev_p;
                    rec.em_rc_base_C = C_em;
                    rec.em_rc_pdf_pos = em_pdf_pos;
                    rec.em_rc_prev_pdf = prev_bsdf_pdf;
                    rec.em_rc_inst = em_inst;
                    rec.em_rc_prim = em_prim;
                    rec.em_rc_shader_flags = em_shader_flags;
                    rec.em_rc_light_obj = em_light_obj;
                    rec.flags |= kGdptBounceEmRcValid | select(0u, kGdptBounceEmRcTwoSided, two_sided);
                  }
                  $else {
                    rec.C_em_replay += C_em;
                    rec.flags |= kGdptBounceEmReplayValid | select(0u, kGdptBounceEmIsEnv, is_env);
                  };
                  base_recs[depth] = rec;
                }
                $elif(rc_state == 2u) {
                  rc.rc_next_em_Le = bidir::sanitize_radiance(Le);
                  rc.rc_next_em_l_pdf_w = l_pdf_w;
                  rc.rc_next_em_base_C = C_em;
                  rc.flags |= kGdptRcNextEmValid;
                }
                $else {
                  rc_base_C_deeper += C_em;
                  rc_L_deeper += bidir::sanitize_radiance(beta_sub * unit_em);
                };
              };
            };

            $if(terminated_by_analytic) {
              $break;
            };
            $if(al_hit.valid) {
              const Float cos_l = max(abs(dot(al_hit.ng, -ray_d)), 1.0e-6f);
              const Float l_pdf_w = select(
                  0.0f, al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l, al_hit.use_mis);
              const UInt em_prim = select(
                  kInvalidId, bidir::kAnalyticLightTag | al_hit.light_idx,
                  bidir::bidir_analytic_light_is_constant_emission(
                      scene, light_meta, al_hit.light_idx));
              UInt al_shader_flags = UInt{shaders::shader_use_mis};
              UInt al_light_obj = UInt{kInvalidId};
              if (scene->light_count > 0u) {
                const auto al_light =
                    scene->light_buffer->read(min(al_hit.light_idx, scene->light_count - 1u));
                al_shader_flags = al_light.source_shader_flags;
                al_light_obj = al_light.source_object_index;
              }
              handle_emission_hit(al_hit.Le, l_pdf_w, al_hit.hit_p, al_hit.ng, al_hit.t,
                                  kInvalidId, em_prim, Bool{true}, Bool{false}, Bool{false},
                                  select(0.0f, al_hit.pdf_pos, al_hit.use_mis),
                                  al_shader_flags, al_light_obj);
              $break;
            };
            $if(!!hit->miss()) {
              $if((params.transparent_background != 0u) & prev_trans_bg) {
                acc_trans += bidir::average_transparency(beta);
              };
              const auto dist_hit = bidir::bidir_intersect_distant_light(
                  scene, light_meta, params, ray_o, ray_d, history, &fwd_rcvr);
              $if(dist_hit.valid) {
                handle_emission_hit(dist_hit.Le, select(0.0f, dist_hit.pdf_dir, dist_hit.use_mis),
                                    ray_o, -ray_d, kInfDist,
                                    kInvalidId, kInvalidId, Bool{false}, Bool{true}, Bool{false},
                                    0.0f);
              }
              $elif((params.transparent_background == 0u) | !prev_trans_bg) {
                if (light_meta.has_background) {
                  const UInt env_lcg = bidir::bidir_shader_lcg_state(
                      path_seed, history.rng_offset(), UInt{0u});
                  const Float3 env_L = bidir::bidir_eval_env_radiance(
                      scene, light_meta, params, ray_o, ray_d, history,
                      BackgroundEvaluation::forward, &fwd_rcvr, ray_dD, env_lcg);
                  const Bool env_linked =
                      scene->has_shadow_links
                          ? uses_linked_shadows(*scene, UInt{scene->source_background_object_index})
                          : Bool{false};
                  const Bool env_use_mis =
                      Bool{(light_meta.has_env_in_dist != 0u) &&
                           ((scene->background_shader_flags & shaders::shader_use_mis) != 0u)} &
                      !env_linked;
                  const Float l_pdf_w = select(
                      0.0f, bidir::bidir_env_forward_pdf_dir(
                          scene, light_meta, params, ray_o, ray_d, &fwd_rcvr),
                      env_use_mis);
                  handle_emission_hit(env_L, l_pdf_w, ray_o, -ray_d, kInfDist,
                                      kInvalidId, kInvalidId, Bool{false}, Bool{true}, Bool{false},
                                      0.0f);
                }
              };
              $break;
            };

            const Float hit_t = hit->committed_ray_t;
            Float3 hit_p = ray_o + ray_d * hit_t;
            const UInt hit_inst = hit.inst;
            const UInt hit_prim = hit.prim;
            const Float2 hit_bary = hit.bary;
            const Float3 wi = -ray_d;

            Float3 next_o = make_float3(0.0f);
            Float3 next_d = make_float3(0.0f);
            Float3 next_beta = make_float3(0.0f);
            Float3 next_beta_sub = beta_sub;
            Float next_pdf = 0.0f;
            Float3 next_prev_p = hit_p;
            UInt next_skip_inst = hit_inst;
            UInt next_skip_prim = hit_prim;
            UInt next_prev_flags = 0u;
            UInt next_rc_state = rc_state;
            bidir::SurfaceHistory next_history = history;
            Float3 next_mis_p = mis_origin_p;
            UInt next_mis_ns = packed_mis_ns;
            UInt next_mis_obj = mis_receiver_obj;
            Float next_dP = ray_dP;
            Float next_dD = ray_dD;
            Bool keep_going = false;

            Bool do_sss_walk = false;
            Var<GdptSssWalkItemGpu> sss_item{};

            const bidir::BidirSurfaceEvalInput base_eval{
                .ray_dP = ray_dP,
                .ray_dD = ray_dD,
                .has_ray_differentials = true,
                .dP_is_at_hit = false,
                .ray_time = bidir::kBidirDefaultRayTime,
                .rng_hash = path_seed,
                .rng_offset = history.rng_offset(),
                .sample_index = 0u,
                .has_rng = true,
                .full_pixel_idx = raster,
                .record_lod_telemetry = true,
            };
            bidir::visit_surface_hit(
                scene, surf_ctx, params, ray, hit_inst, hit_prim, hit_bary, hit_t, history,
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &pool,
                    const shaders::TransformState &transforms,
                    const shaders::TriangleVertices &verts,
                    const shaders::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const auto holdout = bidir::bidir_apply_surface_holdout(*scene, sd, history, beta);
                  $if(holdout.transparency_add > 0.0f) {
                    acc_trans += holdout.transparency_add;
                  };
                  $if(!holdout.terminated) {
                  const auto dg = bidir::bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                  hit_p = dg.p;
                  next_prev_p = hit_p;
                  const Bool is_curve =
                      (sd.type & static_cast<unsigned>(compiler::svm::PRIMITIVE_CURVE)) != 0u;
                  const UInt hit_obj = bidir::bidir_instance_source_object(scene, hit_inst);
                  const Bool has_trans = bidir::bidir_pool_has_transmission(pool);
                  const auto hs = history.shader_state();
                  const Bool em_vis = bidir::bidir_forward_emission_visible(
                      *scene, sd.shader, hit_obj, hs.visibility, hs.flag, &fwd_rcvr);
                  const Float3 em = bidir::bidir_shader_emission_radiance(sd) *
                                    bidir::bidir_apply_forward_light_contribution(
                                        *scene, hit_obj, hs.visibility, hs.flag);
                  $if(em_vis & !bidir::is_black(em)) {
                    const auto faces = bidir::sampled_faces(scene, sd, hit_inst);
                    const Bool tri_linked =
                        scene->has_shadow_links ? uses_linked_shadows(*scene, hit_obj) : Bool{false};
                    const Bool tri_use_mis = faces.samples(backfacing) & !tri_linked;
                    const Float tri_area_p = select(
                        0.0f,
                        bidir::bidir_emissive_triangle_area_pdf(
                            scene, light_meta, hit_inst, hit_prim, &fwd_rcvr),
                        tri_use_mis);
                    const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                    const Float l_pdf_w = tri_area_p * (hit_t * hit_t) / cos_l;
                    const UInt em_shader_flags =
                        bidir::bidir_surface_emissive_shader_flags(
                            scene, hit_inst, sd.shader, tri_use_mis);
                    handle_emission_hit(em, l_pdf_w, hit_p, dg.ng, hit_t,
                                        hit_inst, hit_prim, Bool{true}, Bool{false},
                                        faces.front & faces.back, tri_area_p, em_shader_flags, hit_obj);
                  };

                  Bool has_bsdf = false;
                  Bool has_bssrdf = false;
                  Bool is_pure_rough = false;
                  partitioned_bsdf::classify(pool, tau_r, has_bsdf, has_bssrdf, is_pure_rough);

                  const auto rcvr = bidir::make_shading_receiver_context(
                      hit_p, dg.ns, has_trans, hit_obj, history.traversal_visibility(),
                      Bool{true}, depth == 0u, history.bounce());

                  const auto record_mis_step = [&](const Var<partitioned_bsdf::Sample> &bs,
                                                   UInt &out_flags,
                                                   Float3 &out_p, UInt &out_ns, UInt &out_obj) noexcept {
                    const Bool is_trans_pass =
                        bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                    bidir::advance_bidir_ray_cone(ray_dP, ray_dD, hit_t, bs.roughness_sq,
                                                  is_trans_pass, bs.is_delta, next_dP, next_dD);
                    $if(is_trans_pass) {
                      out_flags |= select(0u, kGdptPrevHasTrans, prev_has_trans) |
                                   select(0u, kGdptPrevValidMis, prev_valid_mis);
                    }
                    $else {
                      out_flags |= kGdptPrevValidMis | select(0u, kGdptPrevHasTrans, has_trans);
                      out_p = hit_p;
                      out_ns = bidir::bidir_pack_octahedral_normal(dg.ns);
                      out_obj = hit_obj;
                    };
                  };

                  const Bool do_rc = (rc_state == 0u) & (depth >= 1u) &
                                     shift::reconnect_surface(prev_is_rough, is_pure_rough, is_curve,
                                                              hit_t, abs(dot(dg.ng, wi)), d_min);

                  $if(do_rc) {
                    rc.rc_depth = depth;
                    rc.x_k_inst = hit_inst;
                    rc.x_k_prim = hit_prim;
                    rc.x_k_p = hit_p;
                    rc.x_k_ng = dg.ng;
                    rc.x_k_bary = hit_bary;
                    rc.x_prev_p = prev_p;
                    rc.prev_bsdf_pdf = prev_bsdf_pdf;
                    rc.rc_nee_shader_flags = shaders::shader_use_mis;
                    rc.rc_nee_light_obj = kInvalidId;
                    rc.flags &= ~(kGdptRcHasBsdfCont | kGdptRcNeeIsDelta);

                    if (light_meta.light_dist_count > 0u) {
                      $if(depth < max_d) {
                        const Float u_l = gdpt_rand_nee_light(path_seed, depth);
                        const Float2 u_2d = gdpt_rand_nee_2d(path_seed, depth);
                        const auto li = bidir::bidir_light_sample_li(
                            scene, light_meta, params, hit_p, u_l, u_2d, nullptr, &rcvr);
                        $if(li.valid & (li.pdf_solid > 0.0f)) {
                          const auto ev_r = partitioned_bsdf::evaluate_partition(
                              surf_ctx, sd, pool, li.wi, Bool{true}, tau_r,
                              li.shader_flags, li.light_obj);
                          $if(!bidir::is_black(ev_r.f_cos)) {
                            const Float mis_w = select(
                                li.pdf_solid / max(li.pdf_solid + ev_r.pdf_w, 1.0e-12f),
                                1.0f, li.is_delta | !li.use_mis);
                            const Float3 Le_over_pdf = bidir::sanitize_radiance(li.Le / li.pdf_solid);
                            const Float3 contrib_p = bidir::sanitize_radiance(beta * ev_r.f_cos * Le_over_pdf * mis_w);
                            $if(!bidir::is_black(contrib_p)) {
                              rc.rc_nee_wi = li.wi;
                              rc.rc_nee_Le_over_pdf = Le_over_pdf;
                              rc.rc_nee_pdf_solid = li.pdf_solid;
                              rc.rc_nee_base_C = contrib_p;
                              rc.rc_nee_shader_flags = li.shader_flags;
                              rc.rc_nee_light_obj = li.light_obj;
                              rc.flags |= select(0u, kGdptRcNeeIsDelta, li.is_delta | !li.use_mis);

                              const Float3 o = bidir::offset_ray_origin_dir(hit_p, dg.ng, li.wi);
                              const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                              const Bool missed = bidir::segment_visible(
                                  scene, make_ray(o, li.wi, 0.0f, tmax),
                                  hit_inst, hit_prim, li.shadow_inst, li.shadow_prim,
                                  UInt{kGdptShadowVisibility});
                              $if(missed) {
                                acc_p += contrib_p;
                                base_rc_nee_vis = true;
                              };
                            };
                          };
                        };
                      };
                    }

                    $if(depth < max_d) {
                      const Float3 u3 = gdpt_rand_bsdf(path_seed, depth);
                      const auto bs = partitioned_bsdf::sample(surf_ctx, sd, pool, u3, tau_r);
                      $if(bs.valid & (bs.pdf_w > 0.0f)) {
                        const Float3 cb = beta * bs.weight;
                        $if(bidir::is_finite3(cb) & !bidir::is_black(cb)) {
                          rc.x_k_wo = bs.wo;
                          rc.x_k_bsdf_pdf = bs.pdf_w;
                          rc.flags |= kGdptRcHasBsdfCont;
                          next_d = bs.wo;
                          next_o = bidir::offset_ray_origin_dir(hit_p, dg.ng, next_d);
                          next_beta = cb;
                          next_beta_sub = make_float3(1.0f);
                          next_pdf = bs.pdf_w;
                          next_history = history.scatter(bs.label, sd.flag);
                          next_prev_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                                            select(0u, kGdptPrevRough, bs.is_rough) |
                                            select(0u, kGdptPrevTransBg,
                                                   next_history.transparent_background());
                          record_mis_step(bs, next_prev_flags, next_mis_p, next_mis_ns, next_mis_obj);
                          next_rc_state = 2u;
                          keep_going = true;
                        };
                      };
                    };
                  }
                  $elif((depth < max_d) & (has_bsdf | has_bssrdf)) {
                    if (light_meta.light_dist_count > 0u) {
                      $if(has_bsdf) {
                        const Float u_l = gdpt_rand_nee_light(path_seed, depth);
                        const Float2 u_2d = gdpt_rand_nee_2d(path_seed, depth);
                        const auto li = bidir::bidir_light_sample_li(
                            scene, light_meta, params, hit_p, u_l, u_2d, nullptr, &rcvr);
                        $if(li.valid & (li.pdf_solid > 0.0f)) {
                          const auto ev = partitioned_bsdf::evaluate_both(
                              surf_ctx, sd, pool, li.wi, tau_r, li.shader_flags, li.light_obj);
                          const Float mis_r = select(
                              li.pdf_solid / max(li.pdf_solid + ev.pdf_rough, 1.0e-12f),
                              1.0f, li.is_delta | !li.use_mis);
                          const Float mis_s = select(
                              li.pdf_solid / max(li.pdf_solid + ev.pdf_smooth, 1.0e-12f),
                              1.0f, li.is_delta | !li.use_mis);
                          const Float3 unit_nee = bidir::sanitize_radiance(
                              (ev.f_rough * mis_r + ev.f_smooth * mis_s) * (li.Le / li.pdf_solid));
                          const Float3 contrib_p = bidir::sanitize_radiance(beta * unit_nee);
                          $if(!bidir::is_black(contrib_p)) {
                            const Float3 o = bidir::offset_ray_origin_dir(hit_p, dg.ng, li.wi);
                            const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                            const Bool missed = bidir::segment_visible(
                                scene, make_ray(o, li.wi, 0.0f, tmax),
                                hit_inst, hit_prim, li.shadow_inst, li.shadow_prim,
                                UInt{kGdptShadowVisibility});
                            $if(missed) {
                              acc_p += contrib_p;
                              $if(rc_state == 0u) {
                                base_nee_replay_rgb[depth] = contrib_p;
                              }
                              $else {
                                rc_L_deeper += bidir::sanitize_radiance(beta_sub * unit_nee);
                                rc_base_C_deeper += contrib_p;
                              };
                            };
                          };
                        };
                      };
                    }

                    const Float3 u3 = gdpt_rand_bsdf(path_seed, depth);
                    const auto bs = partitioned_bsdf::sample(surf_ctx, sd, pool, u3, tau_r);
                    $if(bs.valid) {
                      if (has_sss) {
                        $if(bs.is_bssrdf) {
                          const Float3 cb = beta * bs.weight;
                          $if(bidir::is_finite3(cb) & !bidir::is_black(cb)) {
                            $if(rc_state == 0u) {
                              auto rec = base_recs[depth];
                              rec.flags |= kGdptBounceIsBssrdf;
                              base_recs[depth] = rec;
                            };
                            sss_item = make_sss_item(
                                hit_p, hit_inst, dg.ng, hit_prim, wi, bs,
                                cb, select(beta_sub, beta_sub * bs.weight, rc_state >= 2u),
                                depth, path_seed, rc_state, history.bits);
                            do_sss_walk = true;
                          };
                        }
                        $elif(bs.pdf_w > 0.0f) {
                          const Float3 cb = beta * bs.weight;
                          $if(bidir::is_finite3(cb) & !bidir::is_black(cb)) {
                            next_d = bs.wo;
                            next_o = bidir::offset_ray_origin_dir(hit_p, dg.ng, next_d);
                            next_beta = cb;
                            next_beta_sub = select(beta_sub, beta_sub * bs.weight, rc_state >= 2u);
                            next_pdf = bs.pdf_w;
                            next_history = history.scatter(bs.label, sd.flag);
                            next_prev_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                                              select(0u, kGdptPrevRough, bs.is_rough) |
                                              select(0u, kGdptPrevTransBg,
                                                     next_history.transparent_background());
                            record_mis_step(bs, next_prev_flags, next_mis_p, next_mis_ns, next_mis_obj);
                            next_rc_state = select(rc_state, UInt{3u}, rc_state == 2u);
                            keep_going = true;
                          };
                        };
                      } else {
                        $if(!bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                          const Float3 cb = beta * bs.weight;
                          $if(bidir::is_finite3(cb) & !bidir::is_black(cb)) {
                            next_d = bs.wo;
                            next_o = bidir::offset_ray_origin_dir(hit_p, dg.ng, next_d);
                            next_beta = cb;
                            next_beta_sub = select(beta_sub, beta_sub * bs.weight, rc_state >= 2u);
                            next_pdf = bs.pdf_w;
                            next_history = history.scatter(bs.label, sd.flag);
                            next_prev_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                                              select(0u, kGdptPrevRough, bs.is_rough) |
                                              select(0u, kGdptPrevTransBg,
                                                     next_history.transparent_background());
                            record_mis_step(bs, next_prev_flags, next_mis_p, next_mis_ns, next_mis_obj);
                            next_rc_state = select(rc_state, UInt{3u}, rc_state == 2u);
                            keep_going = true;
                          };
                        };
                      }
                    };
                  };
                  };
                },
                base_eval);

            if (has_sss) {
              $if(do_sss_walk) {
                const UInt sss_seed = gdpt_sss_seed(path_seed, depth);
                const auto res = gdpt_run_sss_random_walk(scene, params, proj, sss_item, sss_seed);
                $if(res.valid) {
                  const Float3 exit_beta = bidir::sanitize_radiance(sss_item.beta * res.walk_throughput);
                  const Float3 exit_beta_sub = bidir::sanitize_radiance(sss_item.beta_sub * res.walk_throughput);
                  visit_exit_light(scene, light_meta, params, res, sss_seed,
                                   bidir::SurfaceHistory{sss_item.history}.bounce(), [&](const ExitLighting &light) {
                    const Float3 unit_nee = light.unit();
                    const Float3 contrib_p = bidir::sanitize_radiance(exit_beta * unit_nee);
                    $if(!bidir::is_black(contrib_p)) {
                      const Bool missed = light.visible(scene);
                      $if(missed) {
                        acc_p += contrib_p;
                        $if(rc_state == 0u) {
                          base_sss_nee_rgb[depth] = contrib_p;
                        }
                        $else {
                          rc_L_deeper += bidir::sanitize_radiance(exit_beta_sub * unit_nee);
                          rc_base_C_deeper += contrib_p;
                        };
                      };
                    };
                  });

                  const Float3 wo = sample_exit_direction(res.exit_ns, sss_seed);
                  const Float cos_o = dot(res.exit_ns, wo);
                  $if((dot(res.exit_ng, wo) > 0.0f) & (cos_o > 0.0f) &
                      bidir::is_finite3(exit_beta) & !bidir::is_black(exit_beta)) {
                    next_o = bidir::offset_ray_origin_dir(res.exit_p, res.exit_ng, wo);
                    next_d = wo;
                    next_beta = exit_beta;
                    next_beta_sub = exit_beta_sub;
                    next_pdf = cos_o * kInvPi;
                    next_prev_p = res.exit_p;
                    next_skip_inst = res.exit_inst;
                    next_skip_prim = res.exit_prim;
                    next_rc_state = select(rc_state, UInt{3u}, rc_state == 2u);
                    next_prev_flags = kGdptPrevValidMis;
                    next_mis_ns = bidir::bidir_pack_octahedral_normal(res.exit_ns);
                    next_mis_p = res.exit_p;
                    next_mis_obj = bidir::bidir_instance_source_object(scene, res.exit_inst);
                    next_history = bidir::SurfaceHistory{sss_item.history}.scatter(
                        UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect}, UInt{0u});
                    bidir::advance_bidir_ray_cone(
                        bidir::bidir_projected_footprint_dP(proj, params, res.exit_p), 0.0f, 0.0f,
                        1.0f, Bool{false}, Bool{false}, next_dP, next_dD);
                    keep_going = true;
                  };
                };
              };
            }

            $if(!keep_going) { $break; };
            ray_o = next_o;
            ray_d = next_d;
            ray_dP = next_dP;
            ray_dD = next_dD;
            beta = next_beta;
            beta_sub = next_beta_sub;
            prev_bsdf_pdf = next_pdf;
            prev_p = next_prev_p;
            skip_inst = next_skip_inst;
            skip_prim = next_skip_prim;
            rc_state = next_rc_state;
            prev_flags = next_prev_flags;
            mis_origin_p = next_mis_p;
            packed_mis_ns = next_mis_ns;
            mis_receiver_obj = next_mis_obj;
            history = next_history;
            depth += 1u;
          };
        };

        // ============================================================
        // Phase 2: 4-neighbor hybrid shifts (stack-local)
        // ============================================================
        $if(base_valid) {
          const UInt base_max_d = rc.base_max_d;

          UInt n_idx = 0u;
          $while(n_idx < kGdptNeighborCount) {
            Int qx = px;
            Int qy = py;
            Bool n_valid = false;
            $if(n_idx == 0u) {
              qx = px + 1;
              n_valid = qx < W;
            }
            $elif(n_idx == 1u) {
              qx = px - 1;
              n_valid = qx >= 0;
            }
            $elif(n_idx == 2u) {
              qy = py + 1;
              n_valid = qy < H;
            }
            $else {
              qy = py - 1;
              n_valid = qy >= 0;
            };

            $if(n_valid) {
              const auto cr_n = bidir::bidir_camera_generate_ray(
                  cam, cast<luisa::uint>(qx), cast<luisa::uint>(qy), sub_u, lens_u);
              $if(cr_n.valid) {
                Float3 g_delta = make_float3(0.0f);

                auto add_rc_flush = [&]() noexcept {
                  Float3 sum = make_float3(0.0f);
                  $if(base_rc_nee_vis) { sum += rc.rc_nee_base_C; };
                  $if((rc.flags & kGdptRcNextEmValid) != 0u) { sum += rc.rc_next_em_base_C; };
                  sum += rc_base_C_deeper;
                  g_delta -= sum;
                };

                auto flush_failed_from = [&](UInt start_d, Bool inc_em_replay_start,
                                             Bool inc_nee_replay_start,
                                             Bool inc_sss_nee_start,
                                             Bool inc_em_rc_start_p1,
                                             UInt min_rc_d) noexcept {
                  Float3 sum = make_float3(0.0f);
                  UInt j = start_d;
                  $while(j <= base_max_d) {
                    const auto br = base_recs[j];
                    $if(((j > start_d) | inc_em_replay_start) &
                        ((br.flags & kGdptBounceEmReplayValid) != 0u)) {
                      sum += br.C_em_replay;
                    };
                    $if((j > start_d) | inc_nee_replay_start) {
                      sum += base_nee_replay_rgb[j];
                    };
                    if (has_sss) {
                      $if((j > start_d) | inc_sss_nee_start) {
                        sum += base_sss_nee_rgb[j];
                      };
                    }
                    $if(((j > start_d + 1u) | ((j == start_d + 1u) & inc_em_rc_start_p1)) &
                        ((br.flags & kGdptBounceEmRcValid) != 0u)) {
                      sum += br.em_rc_base_C;
                    };
                    j += 1u;
                  };
                  $if((rc.rc_depth != kGdptNoReconnect) & (rc.rc_depth >= min_rc_d)) {
                    $if(base_rc_nee_vis) { sum += rc.rc_nee_base_C; };
                    $if((rc.flags & kGdptRcNextEmValid) != 0u) { sum += rc.rc_next_em_base_C; };
                    sum += rc_base_C_deeper;
                  };
                  g_delta -= sum;
                };

                Float3 sw_ray_o = cr_n.origin;
                Float3 sw_ray_d = cr_n.dir;
                Float sw_ray_dP = cr_n.dP;
                Float sw_ray_dD = cr_n.dD;
                Float3 sw_beta = make_float3(1.0f);
                Float sw_prev_bsdf_pdf = 0.0f;
                Float3 sw_prev_p = cr_n.origin;
                UInt sw_skip_inst = kInvalidId;
                UInt sw_skip_prim = kInvalidId;
                UInt sw_prev_flags = kGdptPrevDelta | kGdptPrevTransBg;
                Float3 sw_mis_p = cr_n.origin;
                UInt sw_mis_ns = 0u;
                UInt sw_mis_obj = kInvalidId;
                bidir::SurfaceHistory sw_history = bidir::SurfaceHistory::camera();

                UInt depth = 0u;
                $while(depth <= max_d) {
                  const Bool prev_is_delta_y = (sw_prev_flags & kGdptPrevDelta) != 0u;
                  const Bool prev_is_rough_y = (sw_prev_flags & kGdptPrevRough) != 0u;
                  const Bool prev_has_trans_y = (sw_prev_flags & kGdptPrevHasTrans) != 0u;
                  const Bool prev_valid_mis_y = (sw_prev_flags & kGdptPrevValidMis) != 0u;
                  const Bool prev_trans_bg_y = sw_history.transparent_background();
                  const auto fwd_rcvr_y = bidir::make_forward_receiver_context(
                      prev_valid_mis_y, sw_mis_p,
                      bidir::bidir_unpack_octahedral_normal(sw_mis_ns),
                      prev_has_trans_y, sw_mis_obj, sw_history.traversal_visibility(),
                      depth == 0u);
                  const Bool within_base = depth <= base_max_d;
                  Var<GdptBaseBounceRecGpu> rec_d{};
                  $if(within_base) { rec_d = base_recs[depth]; };
                  const Bool has_em_replay = within_base & ((rec_d.flags & kGdptBounceEmReplayValid) != 0u);

                  Float3 C_al_y = make_float3(0.0f);
                  auto emit_em_replay_delta = [&](Bool has_y_em, Float3 Le_y, Float l_pdf_w_y,
                                                  Bool is_finite_y, Float hit_t_y, Float3 ng_y) noexcept {
                    $if(has_em_replay) {
                      const Bool blocked_by_rc = is_finite_y & (depth >= 1u) & prev_is_rough_y &
                                                 shift::accepts(hit_t_y, abs(dot(ng_y, -sw_ray_d)), d_min);
                      Float3 C_em_y = C_al_y;
                      $if(has_y_em & !blocked_by_rc) {
                        Float mis_y = 1.0f;
                        $if(!prev_is_delta_y & (l_pdf_w_y > 0.0f)) {
                          mis_y = sw_prev_bsdf_pdf / max(sw_prev_bsdf_pdf + l_pdf_w_y, 1.0e-12f);
                        };
                        C_em_y += bidir::sanitize_radiance(sw_beta * Le_y * mis_y);
                      };
                      $if(!bidir::is_black(C_em_y)) {
                        g_delta += 0.5f * (C_em_y - rec_d.C_em_replay);
                      }
                      $else {
                        g_delta -= rec_d.C_em_replay;
                      };
                    };
                  };

                  const auto ray = make_ray(sw_ray_o, sw_ray_d, 0.0f, kInfDist);
                  const auto hit = bidir::bidir_trace_closest(
                      scene, ray, sw_skip_inst, sw_skip_prim, sw_history.traversal_visibility());
                  const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
                  Var<bidir::BidirAnalyticAreaHit> al_hit{};
                  al_hit.valid = false;
                  Bool terminated_by_analytic = false;
                  $if(depth == 0u) {
                    const auto al = bidir::bidir_accumulate_forward_analytic_lights(
                        scene, light_meta, params, sw_ray_o, sw_ray_d, tri_t, sw_history,
                        Bool{false}, &fwd_rcvr_y);
                    C_al_y = bidir::sanitize_radiance(sw_beta * al.radiance);
                    terminated_by_analytic = al.terminated;
                  }
                  $else {
                    al_hit = bidir::bidir_intersect_analytic_area_light(
                        scene, light_meta, params, sw_ray_o, sw_ray_d, tri_t, sw_history,
                        prev_has_trans_y, &fwd_rcvr_y);
                  };

                  $if(terminated_by_analytic) {
                    emit_em_replay_delta(Bool{false}, make_float3(0.0f), 0.0f, Bool{false}, kInfDist, -sw_ray_d);
                    flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
                    $break;
                  };
                  $if(al_hit.valid) {
                    const Float cos_l = max(abs(dot(al_hit.ng, -sw_ray_d)), 1.0e-6f);
                    const Float l_pdf_w = select(
                        0.0f, al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l, al_hit.use_mis);
                    emit_em_replay_delta(Bool{true}, al_hit.Le, l_pdf_w, Bool{true}, al_hit.t, al_hit.ng);
                    flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
                    $break;
                  };
                  $if(!!hit->miss()) {
                    const Bool suppress_env = (params.transparent_background != 0u) & prev_trans_bg_y;
                    const auto dist_hit = bidir::bidir_intersect_distant_light(
                        scene, light_meta, params, sw_ray_o, sw_ray_d, sw_history, &fwd_rcvr_y);
                    Bool has_y_em = dist_hit.valid;
                    Float3 env_L = dist_hit.Le;
                    Float l_pdf_w = select(0.0f, dist_hit.pdf_dir, dist_hit.use_mis);
                    if (light_meta.has_background) {
                      $if(!dist_hit.valid & !suppress_env) {
                        has_y_em = true;
                        const UInt env_lcg = bidir::bidir_shader_lcg_state(
                            path_seed, sw_history.rng_offset(), UInt{0u});
                        env_L = bidir::bidir_eval_env_radiance(
                            scene, light_meta, params, sw_ray_o, sw_ray_d, sw_history,
                            BackgroundEvaluation::forward, &fwd_rcvr_y, sw_ray_dD, env_lcg);
                        const Bool env_linked =
                            scene->has_shadow_links
                                ? uses_linked_shadows(*scene, UInt{scene->source_background_object_index})
                                : Bool{false};
                        const Bool env_use_mis =
                            Bool{(light_meta.has_env_in_dist != 0u) &&
                                 ((scene->background_shader_flags & shaders::shader_use_mis) != 0u)} &
                            !env_linked;
                        l_pdf_w = select(
                            0.0f, bidir::bidir_env_forward_pdf_dir(
                                scene, light_meta, params, sw_ray_o, sw_ray_d, &fwd_rcvr_y),
                            env_use_mis);
                      };
                    }
                    emit_em_replay_delta(has_y_em, env_L, l_pdf_w,
                                         Bool{false}, kInfDist, -sw_ray_d);
                    flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
                    $break;
                  };

                  const Float hit_t = hit->committed_ray_t;
                  Float3 y_p = sw_ray_o + sw_ray_d * hit_t;
                  const UInt hit_inst = hit.inst;
                  const UInt hit_prim = hit.prim;
                  const Float2 hit_bary = hit.bary;
                  const Float3 wi = -sw_ray_d;

                  Bool advance = false;
                  Float3 next_o = make_float3(0.0f);
                  Float3 next_d = make_float3(0.0f);
                  Float3 next_beta = make_float3(0.0f);
                  Float next_pdf = 0.0f;
                  Float3 next_prev_p = y_p;
                  UInt next_skip_inst = hit_inst;
                  UInt next_skip_prim = hit_prim;
                  UInt next_prev_flags = 0u;
                  bidir::SurfaceHistory next_sw_history = sw_history;
                  Float3 next_mis_p = sw_mis_p;
                  UInt next_mis_ns = sw_mis_ns;
                  UInt next_mis_obj = sw_mis_obj;
                  Float next_sw_dP = sw_ray_dP;
                  Float next_sw_dD = sw_ray_dD;

                  Bool do_rc_eval_xk = false;
                  Float3 rc_y_prev_p = make_float3(0.0f);
                  Float3 rc_pref = make_float3(0.0f);
                  Float rc_r_prev = 0.0f;

                  Bool do_shift_sss = false;
                  Var<GdptSssWalkItemGpu> shift_sss_item{};

                  const bidir::BidirSurfaceEvalInput shift_eval{
                      .ray_dP = sw_ray_dP,
                      .ray_dD = sw_ray_dD,
                      .has_ray_differentials = true,
                      .dP_is_at_hit = false,
                      .ray_time = bidir::kBidirDefaultRayTime,
                      .rng_hash = path_seed,
                      .rng_offset = sw_history.rng_offset(),
                      .sample_index = 0u,
                      .has_rng = true,
                      .record_lod_telemetry = false,
                  };
                  bidir::visit_surface_hit(
                      scene, surf_ctx, params, ray, hit_inst, hit_prim, hit_bary, hit_t, sw_history,
                      [&](shaders::ShaderData &sd,
                          const shaders::ClosurePool &pool,
                          const shaders::TransformState &transforms,
                          const shaders::TriangleVertices &verts,
                          const shaders::TriangleNormals &norms,
                          Bool backfacing) noexcept {
                        const auto holdout =
                            bidir::bidir_apply_surface_holdout(*scene, sd, sw_history, sw_beta);
                        $if(holdout.terminated) {
                          flush_failed_from(depth, Bool{true}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
                        }
                        $else {
                        const auto dg = bidir::bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                        y_p = dg.p;
                        next_prev_p = y_p;
                        const Bool y_is_curve =
                            (sd.type & static_cast<unsigned>(compiler::svm::PRIMITIVE_CURVE)) != 0u;
                        const UInt y_obj = bidir::bidir_instance_source_object(scene, hit_inst);
                        const Bool has_trans_y = bidir::bidir_pool_has_transmission(pool);
                        const auto hs_y = sw_history.shader_state();
                        const Bool em_vis_y = bidir::bidir_forward_emission_visible(
                            *scene, sd.shader, y_obj, hs_y.visibility, hs_y.flag, &fwd_rcvr_y);
                        const Float3 em = bidir::bidir_shader_emission_radiance(sd) *
                                          bidir::bidir_apply_forward_light_contribution(
                                              *scene, y_obj, hs_y.visibility, hs_y.flag);
                        const Bool has_em = em_vis_y & !bidir::is_black(em);
                        Float em_l_pdf_w = 0.0f;
                        $if(has_em) {
                          const auto faces = bidir::sampled_faces(scene, sd, hit_inst);
                          const Bool tri_linked =
                              scene->has_shadow_links ? uses_linked_shadows(*scene, y_obj) : Bool{false};
                          $if(faces.samples(backfacing) & !tri_linked) {
                            const Float cos_em = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                            const Float area_p = bidir::bidir_emissive_triangle_area_pdf(
                                scene, light_meta, hit_inst, hit_prim, &fwd_rcvr_y);
                            $if(area_p > 0.0f) {
                              em_l_pdf_w = area_p * (hit_t * hit_t) / cos_em;
                            };
                          };
                        };
                        emit_em_replay_delta(has_em, em, em_l_pdf_w, has_em, hit_t, dg.ng);

                        const auto y_rcvr = bidir::make_shading_receiver_context(
                            y_p, dg.ns, has_trans_y, y_obj, sw_history.traversal_visibility(),
                            Bool{true}, depth == 0u, sw_history.bounce());

                        Bool y_has_bsdf = false;
                        Bool y_has_bssrdf = false;
                        Bool y_is_pure_rough = false;
                        partitioned_bsdf::classify(pool, tau_r, y_has_bsdf, y_has_bssrdf, y_is_pure_rough);

                        const Bool prefix_triggered_rc =
                            (depth >= 1u) &
                            shift::reconnect_surface(prev_is_rough_y, y_is_pure_rough, y_is_curve,
                                                     hit_t, abs(dot(dg.ng, wi)), d_min);

                        $if(prefix_triggered_rc) {
                          flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
                        }
                        $else {
                          // 1. NEE Replay at depth d
                          const Float3 C_nee_x = select(make_float3(0.0f), base_nee_replay_rgb[depth], within_base);
                          $if(!bidir::is_black(C_nee_x)) {
                            Bool handled = false;
                            if (light_meta.light_dist_count > 0u) {
                              $if(y_has_bsdf) {
                                const Float u_l = gdpt_rand_nee_light(path_seed, depth);
                                const Float2 u_2d = gdpt_rand_nee_2d(path_seed, depth);
                                const auto li = bidir::bidir_light_sample_li(
                                    scene, light_meta, params, y_p, u_l, u_2d, nullptr, &y_rcvr);
                                $if(li.valid & (li.pdf_solid > 0.0f)) {
                                  const auto ev = partitioned_bsdf::evaluate_both(
                                      surf_ctx, sd, pool, li.wi, tau_r,
                                      li.shader_flags, li.light_obj);
                                  const Float mis_r = select(
                                      li.pdf_solid / max(li.pdf_solid + ev.pdf_rough, 1.0e-12f),
                                      1.0f, li.is_delta | !li.use_mis);
                                  const Float mis_s = select(
                                      li.pdf_solid / max(li.pdf_solid + ev.pdf_smooth, 1.0e-12f),
                                      1.0f, li.is_delta | !li.use_mis);
                                  const Float3 C_nee_y = bidir::sanitize_radiance(
                                      sw_beta * (ev.f_rough * mis_r + ev.f_smooth * mis_s) *
                                      (li.Le / li.pdf_solid));
                                  $if(!bidir::is_black(C_nee_y)) {
                                    const Float3 o = bidir::offset_ray_origin_dir(y_p, dg.ng, li.wi);
                                    const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                                    const Bool missed = bidir::segment_visible(
                                        scene, make_ray(o, li.wi, 0.0f, tmax),
                                        hit_inst, hit_prim, li.shadow_inst, li.shadow_prim,
                                        UInt{kGdptShadowVisibility});
                                    g_delta += select(-C_nee_x, 0.5f * (C_nee_y - C_nee_x), missed);
                                    handled = true;
                                  };
                                };
                              };
                            }
                            $if(!handled) {
                              g_delta -= C_nee_x;
                            };
                          };

                          // 2. Finite-emitter reconnection em_rc at depth d + 1
                          $if((depth + 1u <= base_max_d) & (depth + 1u <= max_d)) {
                            const auto rec_p1 = base_recs[depth + 1u];
                            $if((rec_p1.flags & kGdptBounceEmRcValid) != 0u) {
                              const auto edge = shift::Reconnection::project(
                                  y_p, rec_p1.em_rc_p, rec_p1.em_rc_ng, (rec_p1.flags & kGdptBounceEmRcTwoSided) != 0u);
                              const Float3 dir_y = edge.direction;
                              Bool handled = false;
                              $if(bidir::bidir_receiver_allows_light(
                                      *scene, rec_p1.em_rc_light_obj, &y_rcvr) &
                                  edge.supported(d_min, rec_p1.em_rc_prev_pdf)) {
                                const UInt rc_light_obj = select(
                                    UInt{bidir::kInvalidId}, rec_p1.em_rc_light_obj,
                                    (rec_p1.em_rc_prim != bidir::kInvalidId) &
                                        ((rec_p1.em_rc_prim & bidir::kAnalyticLightTag) != 0u));
                                const auto ev_r = partitioned_bsdf::evaluate_partition(
                                    surf_ctx, sd, pool, dir_y, Bool{true}, tau_r,
                                    rec_p1.em_rc_shader_flags, rc_light_obj);
                                $if((ev_r.pdf_w > 0.0f) & !bidir::is_black(ev_r.f_cos)) {
                                  const Float J = edge.jacobian_from(rec_p1.em_rc_prev_p, rec_p1.em_rc_p, rec_p1.em_rc_ng);
                                  Float3 em_Le_y = rec_p1.em_rc_Le;
                                  Float em_pdf_pos_y = rec_p1.em_rc_pdf_pos;
                                  $if((rec_p1.em_rc_prim != kInvalidId) & ((rec_p1.em_rc_prim & bidir::kAnalyticLightTag) != 0u)) {
                                    em_Le_y = bidir::sanitize_radiance(bidir::bidir_eval_finite_vertex_emission(
                                        scene, light_meta, rec_p1.em_rc_prim, kInvalidId,
                                        rec_p1.em_rc_ng, -dir_y,
                                        (rec_p1.flags & kGdptBounceEmRcTwoSided) != 0u, &y_p));
                                    Var<bidir::BidirVertexGpu> v_em{};
                                    v_em.p = rec_p1.em_rc_p;
                                    v_em.ng = rec_p1.em_rc_ng;
                                    v_em.inst_id = kInvalidId;
                                    v_em.prim_id = rec_p1.em_rc_prim;
                                    v_em.packed_type_flags = bidir::pack_type_flags(bidir::kVertLight, bidir::kFlagEmissive);
                                    em_pdf_pos_y = select(
                                        0.0f,
                                        bidir::bidir_light_pdf_le(
                                            scene, light_meta, params, v_em, -dir_y, &y_p, &y_rcvr).pdf_pos,
                                        rec_p1.em_rc_pdf_pos > 0.0f);
                                  }
                                  $elif(Bool{light_meta.use_light_tree} &
                                        (rec_p1.em_rc_inst != kInvalidId) &
                                        (rec_p1.em_rc_pdf_pos > 0.0f)) {
                                    em_pdf_pos_y = bidir::bidir_emissive_triangle_area_pdf(
                                        scene, light_meta, rec_p1.em_rc_inst, rec_p1.em_rc_prim,
                                        &y_rcvr);
                                  };
                                  const Float l_pdf_w_y = select(
                                      0.0f, shift::solid_angle_pdf(em_pdf_pos_y, edge.cosine, edge.distance_squared),
                                      em_pdf_pos_y > 0.0f);
                                  const Float mis_y = select(
                                      ev_r.pdf_w / max(ev_r.pdf_w + l_pdf_w_y, 1.0e-12f),
                                      1.0f, rec_p1.em_rc_pdf_pos <= 0.0f);
                                  const Float inv_px = 1.0f / rec_p1.em_rc_prev_pdf;
                                  const Float3 C_off = bidir::sanitize_radiance(
                                      sw_beta * (ev_r.f_cos * (J * inv_px)) * em_Le_y * mis_y);
                                  const Float r = (ev_r.pdf_w * inv_px) * J;
                                  $if(bidir::is_finite3(C_off) & !bidir::is_black(C_off) &
                                      !isnan(r) & !isinf(r) & (r >= 0.0f)) {
                                    const Float w = 1.0f / (1.0f + r);
                                    const auto segment = shift::trimmed_segment(y_p, dg.ng, dir_y, edge.distance, Bool{false});
                                    const Float3 o = segment.origin;
                                    const Float tmax = segment.maximum;
                                    const Bool missed = bidir::segment_visible(
                                        scene, make_ray(o, dir_y, 0.0f, tmax),
                                        hit_inst, hit_prim, rec_p1.em_rc_inst,
                                        select(rec_p1.em_rc_prim, rec_p1.em_rc_light_obj,
                                               rec_p1.em_rc_inst == kInvalidId),
                                        select(ev_r.traversal_visibility,
                                               UInt{kGdptRoughScatterVisibility},
                                               ev_r.traversal_visibility == 0u));
                                    g_delta += select(-rec_p1.em_rc_base_C, w * (C_off - rec_p1.em_rc_base_C), missed);
                                    handled = true;
                                  };
                                };
                              };
                              $if(!handled) {
                                g_delta -= rec_p1.em_rc_base_C;
                              };
                            };
                          };

                          // 3. Scattering reconnection at rc_depth == depth + 1, OR continue replay
                          $if(rc.rc_depth == depth + 1u) {
                            const auto edge = shift::Reconnection::project(
                                y_p, rc.x_k_p, rc.x_k_ng, Bool{true});
                            const Float3 dir_y = edge.direction;
                            Bool rc_ok = false;
                            $if(edge.supported(d_min, rc.prev_bsdf_pdf)) {
                              const auto ev_r = partitioned_bsdf::evaluate_partition(
                                  surf_ctx, sd, pool, dir_y, Bool{true}, tau_r);
                              $if((ev_r.pdf_w > 0.0f) & !bidir::is_black(ev_r.f_cos)) {
                                const Float J = edge.jacobian_from(rc.x_prev_p, rc.x_k_p, rc.x_k_ng);
                                const Float inv_px = 1.0f / rc.prev_bsdf_pdf;
                                const Float3 pref = bidir::sanitize_radiance(sw_beta * (ev_r.f_cos * (J * inv_px)));
                                const Float r_prev = (ev_r.pdf_w * inv_px) * J;
                                $if(bidir::is_finite3(pref) & !bidir::is_black(pref) &
                                    !isnan(r_prev) & !isinf(r_prev) & (r_prev >= 0.0f)) {
                                  const auto segment = shift::trimmed_segment(y_p, dg.ng, dir_y, edge.distance, Bool{false});
                                  const Float3 o = segment.origin;
                                  const Float tmax = segment.maximum;
                                  const Bool missed = bidir::segment_visible(
                                      scene, make_ray(o, dir_y, 0.0f, tmax),
                                      hit_inst, hit_prim, rc.x_k_inst, rc.x_k_prim,
                                      select(ev_r.traversal_visibility,
                                             UInt{kGdptRoughScatterVisibility},
                                             ev_r.traversal_visibility == 0u));
                                  $if(missed) {
                                    do_rc_eval_xk = true;
                                    rc_y_prev_p = y_p;
                                    rc_pref = pref;
                                    rc_r_prev = r_prev;
                                    rc_ok = true;
                                  };
                                };
                              };
                            };
                            $if(!rc_ok) {
                              add_rc_flush();
                            };
                          }
                          $elif((depth + 1u <= base_max_d) | (within_base & ((rec_d.flags & kGdptBounceIsBssrdf) != 0u))) {
                            const Bool base_was_bssrdf = within_base & ((rec_d.flags & kGdptBounceIsBssrdf) != 0u);
                            Bool replayed = false;
                            const auto record_shift_mis = [&](const Var<partitioned_bsdf::Sample> &bs) noexcept {
                              const Bool is_trans_pass =
                                  bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                              bidir::advance_bidir_ray_cone(
                                  sw_ray_dP, sw_ray_dD, hit_t, bs.roughness_sq,
                                  is_trans_pass, bs.is_delta, next_sw_dP, next_sw_dD);
                              UInt pf = select(0u, kGdptPrevDelta, bs.is_delta) |
                                        select(0u, kGdptPrevRough, bs.is_rough) |
                                        select(0u, kGdptPrevTransBg,
                                               next_sw_history.transparent_background());
                              $if(is_trans_pass) {
                                pf |= select(0u, kGdptPrevHasTrans, prev_has_trans_y) |
                                      select(0u, kGdptPrevValidMis, prev_valid_mis_y);
                              }
                              $else {
                                pf |= kGdptPrevValidMis | select(0u, kGdptPrevHasTrans, has_trans_y);
                                next_mis_p = y_p;
                                next_mis_ns = bidir::bidir_pack_octahedral_normal(dg.ns);
                                next_mis_obj = y_obj;
                              };
                              next_prev_flags = pf;
                            };
                            $if((depth < max_d) & (y_has_bsdf | y_has_bssrdf)) {
                              const Float3 u3 = gdpt_rand_bsdf(path_seed, depth);
                              const auto bs = partitioned_bsdf::sample(surf_ctx, sd, pool, u3, tau_r);
                              $if(bs.valid) {
                                if (has_sss) {
                                  $if(base_was_bssrdf) {
                                    $if(bs.is_bssrdf) {
                                      const Float3 cb = sw_beta * bs.weight;
                                      $if(bidir::is_finite3(cb) & !bidir::is_black(cb)) {
                                        shift_sss_item = make_sss_item(
                                            y_p, hit_inst, dg.ng, hit_prim, wi, bs,
                                            cb, make_float3(0.0f), depth, path_seed, 0u, sw_history.bits);
                                        do_shift_sss = true;
                                        replayed = true;
                                      };
                                    };
                                  }
                                  $elif(!bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                                    const Float3 cb = sw_beta * bs.weight;
                                    $if(bidir::is_finite3(cb) & !bidir::is_black(cb)) {
                                      next_o = bidir::offset_ray_origin_dir(y_p, dg.ng, bs.wo);
                                      next_d = bs.wo;
                                      next_beta = cb;
                                      next_pdf = bs.pdf_w;
                                      next_sw_history = sw_history.scatter(bs.label, sd.flag);
                                      record_shift_mis(bs);
                                      advance = true;
                                      replayed = true;
                                    };
                                  };
                                } else {
                                  $if(!base_was_bssrdf & !bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                                    const Float3 cb = sw_beta * bs.weight;
                                    $if(bidir::is_finite3(cb) & !bidir::is_black(cb)) {
                                      next_o = bidir::offset_ray_origin_dir(y_p, dg.ng, bs.wo);
                                      next_d = bs.wo;
                                      next_beta = cb;
                                      next_pdf = bs.pdf_w;
                                      next_sw_history = sw_history.scatter(bs.label, sd.flag);
                                      record_shift_mis(bs);
                                      advance = true;
                                      replayed = true;
                                    };
                                  };
                                }
                              };
                            };
                            $if(!replayed) {
                              if (has_sss) {
                                $if(base_was_bssrdf) {
                                  g_delta -= base_sss_nee_rgb[depth];
                                };
                              }
                              flush_failed_from(depth + 1u, Bool{true}, Bool{true}, Bool{true}, Bool{true}, depth + 2u);
                            };
                          };
                        };
                        };
                      },
                      shift_eval);

                  // Inline x_k SVM evaluation outside the y_{k-1} SVM callback (avoids nested SVM stack frame)
                  $if(do_rc_eval_xk) {
                    const Float3 wi_world = bidir::safe_normalize(rc_y_prev_p - rc.x_k_p);
                    bidir::bidir_with_surface_svm(
                        scene, surf_ctx, params, rc.x_k_inst, rc.x_k_prim, rc.x_k_bary, wi_world,
                        [&](shaders::ShaderData &sd,
                            const shaders::ClosurePool &pool,
                            const shaders::TransformState &,
                            const shaders::TriangleVertices &,
                            const shaders::TriangleNormals &,
                            Bool) noexcept {
                          // 1. rc_nee at x_k
                          $if(base_rc_nee_vis) {
                            const auto ev_nee = partitioned_bsdf::evaluate_partition(
                                surf_ctx, sd, pool, rc.rc_nee_wi, Bool{true}, tau_r,
                                rc.rc_nee_shader_flags, rc.rc_nee_light_obj);
                            const Bool is_delta_l = (rc.flags & kGdptRcNeeIsDelta) != 0u;
                            const Float mis_nee_y = select(
                                rc.rc_nee_pdf_solid / max(rc.rc_nee_pdf_solid + ev_nee.pdf_w, 1.0e-12f),
                                1.0f, is_delta_l);
                            const Float3 C_off_nee = bidir::sanitize_radiance(
                                rc_pref * ev_nee.f_cos * rc.rc_nee_Le_over_pdf * mis_nee_y);
                            $if((ev_nee.pdf_w > 0.0f) & !bidir::is_black(ev_nee.f_cos) &
                                bidir::is_finite3(C_off_nee) & !bidir::is_black(C_off_nee)) {
                              const Float w_nee = 1.0f / (1.0f + rc_r_prev);
                              g_delta += w_nee * (C_off_nee - rc.rc_nee_base_C);
                            }
                            $else {
                              g_delta -= rc.rc_nee_base_C;
                            };
                          };

                          // 2. rc_next_em + L_rc_deeper
                          $if((rc.flags & kGdptRcHasBsdfCont) != 0u) {
                            const Bool next_em_valid = (rc.flags & kGdptRcNextEmValid) != 0u;
                            const Float3 C_base_suf =
                                select(make_float3(0.0f), rc.rc_next_em_base_C, next_em_valid) +
                                rc_base_C_deeper;
                            $if(!bidir::is_black(C_base_suf)) {
                              const auto ev_k = partitioned_bsdf::evaluate_partition(
                                  surf_ctx, sd, pool, rc.x_k_wo, Bool{true}, tau_r);
                              $if((ev_k.pdf_w > 0.0f) & (rc.x_k_bsdf_pdf > 0.0f) & !bidir::is_black(ev_k.f_cos)) {
                                const Float mis_next_y = select(
                                    ev_k.pdf_w / max(ev_k.pdf_w + rc.rc_next_em_l_pdf_w, 1.0e-12f),
                                    1.0f, rc.rc_next_em_l_pdf_w <= 0.0f);
                                const Float3 L_after_k =
                                    select(make_float3(0.0f), rc.rc_next_em_Le * mis_next_y, next_em_valid) +
                                    rc_L_deeper;
                                const Float ratio_k = ev_k.pdf_w / rc.x_k_bsdf_pdf;
                                const Float3 C_off_suf = bidir::sanitize_radiance(
                                    rc_pref * (ev_k.f_cos / rc.x_k_bsdf_pdf) * L_after_k);
                                const Float r_tot = rc_r_prev * ratio_k;
                                $if(bidir::is_finite3(C_off_suf) & !bidir::is_black(C_off_suf) &
                                    !isnan(r_tot) & !isinf(r_tot) & (r_tot >= 0.0f)) {
                                  const Float w_suf = 1.0f / (1.0f + r_tot);
                                  g_delta += w_suf * (C_off_suf - C_base_suf);
                                }
                                $else {
                                  g_delta -= C_base_suf;
                                };
                              }
                              $else {
                                g_delta -= C_base_suf;
                              };
                            };
                          };
                        });
                  };

                  // Inline shift SSS walk
                  if (has_sss) {
                    $if(do_shift_sss) {
                      const UInt sss_seed = gdpt_sss_seed(path_seed, depth);
                      const Float3 C_sss_x = base_sss_nee_rgb[depth];
                      const auto res = gdpt_run_sss_random_walk(scene, params, proj, shift_sss_item, sss_seed);
                      $if(!res.valid) {
                        g_delta -= C_sss_x;
                        flush_failed_from(depth + 1u, Bool{true}, Bool{true}, Bool{true}, Bool{true}, depth + 2u);
                      }
                      $else {
                        const Float3 exit_beta = bidir::sanitize_radiance(shift_sss_item.beta * res.walk_throughput);
                        $if(!bidir::is_black(C_sss_x)) {
                          Bool handled = false;
                          visit_exit_light(scene, light_meta, params, res, sss_seed,
                                           bidir::SurfaceHistory{shift_sss_item.history}.bounce(), [&](const ExitLighting &light) {
                            const Float3 C_sss_y = light.shifted(exit_beta);
                            $if(!bidir::is_black(C_sss_y)) {
                              const Bool missed = light.visible(scene);
                              g_delta += select(-C_sss_x, 0.5f * (C_sss_y - C_sss_x), missed);
                              handled = true;
                            };
                          });
                          $if(!handled) {
                            g_delta -= C_sss_x;
                          };
                        };

                        $if(depth + 1u <= base_max_d) {
                          const Float3 wo = sample_exit_direction(res.exit_ns, sss_seed);
                          const Float cos_o = dot(res.exit_ns, wo);
                          $if((dot(res.exit_ng, wo) > 0.0f) & (cos_o > 0.0f) &
                              bidir::is_finite3(exit_beta) & !bidir::is_black(exit_beta)) {
                            next_o = bidir::offset_ray_origin_dir(res.exit_p, res.exit_ng, wo);
                            next_d = wo;
                            next_beta = exit_beta;
                            next_pdf = cos_o * kInvPi;
                            next_prev_p = res.exit_p;
                            next_skip_inst = res.exit_inst;
                            next_skip_prim = res.exit_prim;
                            next_prev_flags = kGdptPrevValidMis;
                            next_mis_ns = bidir::bidir_pack_octahedral_normal(res.exit_ns);
                            next_mis_p = res.exit_p;
                            next_mis_obj = bidir::bidir_instance_source_object(scene, res.exit_inst);
                            next_sw_history = bidir::SurfaceHistory{shift_sss_item.history}.scatter(
                                UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect}, UInt{0u});
                            bidir::advance_bidir_ray_cone(
                                bidir::bidir_projected_footprint_dP(proj, params, res.exit_p), 0.0f, 0.0f,
                                1.0f, Bool{false}, Bool{false}, next_sw_dP, next_sw_dD);
                            advance = true;
                          }
                          $else {
                            flush_failed_from(depth + 1u, Bool{true}, Bool{true}, Bool{true}, Bool{true}, depth + 2u);
                          };
                        };
                      };
                    };
                  }

                  $if(!advance) { $break; };
                  sw_ray_o = next_o;
                  sw_ray_d = next_d;
                  sw_ray_dP = next_sw_dP;
                  sw_ray_dD = next_sw_dD;
                  sw_beta = next_beta;
                  sw_prev_bsdf_pdf = next_pdf;
                  sw_prev_p = next_prev_p;
                  sw_skip_inst = next_skip_inst;
                  sw_skip_prim = next_skip_prim;
                  sw_prev_flags = next_prev_flags;
                  sw_mis_p = next_mis_p;
                  sw_mis_ns = next_mis_ns;
                  sw_mis_obj = next_mis_obj;
                  sw_history = next_sw_history;
                  depth += 1u;
                };

                $if(bidir::is_finite3(g_delta)) {
                  $if(n_idx == 0u) {
                    acc_gx_self += g_delta;
                  }
                  $elif(n_idx == 1u) {
                    acc_gx_left -= g_delta;
                  }
                  $elif(n_idx == 2u) {
                    acc_gy_self += g_delta;
                  }
                  $else {
                    acc_gy_up -= g_delta;
                  };
                };
              };
            };
            n_idx += 1u;
          };
        };

        s_i += 1u;
      };

      // Flush per-pixel accumulators once per pixel per batch
      $if(bidir::is_finite3(acc_p)) {
        const Float3 prev_p = gdpt_read_rgb3(accum_primal, pix);
        gdpt_write_rgb3(accum_primal, pix, prev_p + acc_p);
      };
      const Float safe_trans = select(0.0f, acc_trans, !isnan(acc_trans) & !isinf(acc_trans));
      accum_transparency.write(pix, accum_transparency.read(pix) + safe_trans);
      $if(px + 1 < W) {
        gdpt_atomic_add_signed_rgb3(accum_gx, pix, acc_gx_self);
      };
      $if(px > 0) {
        gdpt_atomic_add_signed_rgb3(accum_gx, pix - 1u, acc_gx_left);
      };
      $if(py + 1 < H) {
        gdpt_atomic_add_signed_rgb3(accum_gy, pix, acc_gy_self);
      };
      $if(py > 0) {
        gdpt_atomic_add_signed_rgb3(accum_gy, pix - cam.window_w, acc_gy_up);
      };
    };
  };
  k.function()->set_name("gdpt_cpu_megakernel");
  return scene->device.compile(k, opt);
}

} // namespace psycles::render::detail::gdpt
