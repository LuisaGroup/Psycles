#include "candidates.h"
#include "bounce.h"

#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/coro/subpath_walk.h"
#include "../transport/bidir/subsurface.h"
#include "../transport/ris/candidate.h"

#include "../../samplers/pcg.h"
#include "../../sensors/raster_layout.h"
#include "../transport/lighting/tree.h"
#include "../transport/ris/shift.h"
#include "../transport/shift/visibility.h"

#include <psycles/compiler/svm/types.h>
#include <psycles/render/shaders/closures/closure.h>

#include <algorithm>

namespace psycles::render::detail::restir_pt {

using namespace bidir;
using namespace ris;
using luisa::compute::isinf;
using luisa::compute::isnan;

void CandidateKernels::compile(
    const std::shared_ptr<SceneData> &scene, scene::CameraProjection proj,
    bool is_cpu, bool has_non_lambertian,
    const PathKernelExecutorConfig &execution,
    std::shared_ptr<const BackgroundSamplingDistribution> background_sampling,
    bool use_light_tree,
    BidirSurfaceContextOptions surf_opts) {
  const ShaderOption opt{.enable_cache = execution.shader_option.enable_cache};
  const auto light_meta =
      build_bidir_light_meta(scene, std::move(background_sampling), use_light_tree);
  const auto m_di_cands =
      (light_meta.use_light_tree && light_meta.light_tree.has_value())
          ? std::min<std::uint32_t>(light_meta.light_dist_count, 8u)
          : ((light_meta.light_dist_count >= 4u)
                 ? std::min<std::uint32_t>(light_meta.light_dist_count, 16u)
                 : 1u);
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;

  // Select a light at the first rough vertex, then evaluate the chosen BSDF once.
  const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
  auto emit_di_nee_at_primary = [scene, m_di_cands, allow_signed](
                                    const BidirLightMeta &light_meta,
                                    const BidirSurfaceContext &surf_ctx,
                                    shaders::ShaderData &sd,
                                    const shaders::ClosurePool &pool,
                                    Float3 sp, Float3 ng, Float3 ns,
                                    UInt hit_inst, UInt hit_prim,
                                    Float3 prim_beta,
                                    Bool is_rough_diff, Bool is_pure_rough,
                                    Float3 diff_albedo, Float diff_pdf_scale,
                                    const SurfaceHistory &eval_hist,
                                    UInt pix, UInt cur_bounce, UInt path_seed, UInt pass_id,
                                    const Var<RenderKernelParameters> &params,
                                    Float tau_r,
                                    BufferVar<RestirShadowRayGpu> &di_rays,
                                    BufferFloat4 &di_fw_pl,
                                    BufferVar<RestirDiGeomGpu> &di_geom_pl,
                                    BufferUInt &counters,
                                    UInt cnt_idx,
                                    UInt di_cap) noexcept {
    const Bool pure_diff_surface = is_rough_diff & is_pure_rough;
    const Bool has_trans = !pure_diff_surface & bidir_pool_has_transmission(pool);
    const UInt hit_obj = bidir_instance_source_object(scene, hit_inst);
    const Bool is_prim_cam =
        (cur_bounce == 0u) & (eval_hist.transparent_bounce() == 0u) &
        (eval_hist.portal_bounce() == 0u);
    const auto rcvr = make_shading_receiver_context(
        sp, ns, has_trans, hit_obj, eval_hist.traversal_visibility(),
        Bool{true}, is_prim_cam, cur_bounce).with_history(eval_hist);
    UInt di_rng = samplers::pcg::mix(path_seed ^ 0x3c6ef372u, pass_id + 3u);
    Float di_wsum = 0.0f;
    Float best_q = 0.0f;
    Float best_unif_pdf_s = 0.0f;
    Var<BidirLightLiSample> best_li{};
    best_li.valid = false;

    if (m_di_cands == 1u) {
      const Float u_l = restir_next_u(di_rng);
      const UInt raster = sensors::full_raster_pixel(params, pix);
      const Float2 u_2d = restir_r2_2d(params.seed, raster, pass_id, 0x2468ace0u);
      Float unif_ps = 0.0f;
      auto li = bidir_light_sample_li(
          scene, light_meta, params, sp, u_l, u_2d, &unif_ps, &rcvr);
      $if(li.valid & (li.pdf_solid > 0.0f)) {
        best_li = li;
        best_unif_pdf_s = unif_ps;
        best_q = 1.0f;
        di_wsum = 1.0f;
      };
    } else {
      UInt mi = 0u;
      $while(mi < m_di_cands) {
        const Float u_l = restir_next_u(di_rng);
        const Float2 u_2d = make_float2(restir_next_u(di_rng), restir_next_u(di_rng));
        Float unif_ps = 0.0f;
        const auto li = bidir_light_sample_li(
            scene, light_meta, params, sp, u_l, u_2d, &unif_ps, &rcvr);
        $if(li.valid & (li.pdf_solid > 0.0f)) {
          const Float ndl = dot(ns, li.wi);
          const Float cos_p = select(max(ndl, 0.05f), max(ndl, 0.0f), pure_diff_surface);
          const Float q = cos_p * restir_target_pdf(li.Le, allow_signed) / max(li.pdf_solid, 1.0e-20f);
          $if(q > 0.0f) {
            $if(stream_candidate(di_wsum, q, di_rng)) {
              best_li = li;
              best_unif_pdf_s = unif_ps;
              best_q = q;
            };
          };
        };
        mi += 1u;
      };
    }

    $if(best_li.valid & (best_q > 0.0f)) {
      const Float W_ris = (m_di_cands == 1u)
                              ? Float{1.0f}
                              : ((di_wsum / static_cast<float>(m_di_cands)) /
                                 max(best_q, 1.0e-20f));
      const Float unif_p = max(best_unif_pdf_s, 1.0e-20f);
      Float3 f_r = make_float3(0.0f);
      Float pdf_r = 0.0f;
      Float3 f_s = make_float3(0.0f);
      Float pdf_s = 0.0f;
      $if(pure_diff_surface) {
        const Float cos_o = max(dot(ns, best_li.wi), 0.0f);
        const Float diff_scale = bidir_diffuse_light_scale(
            *scene, best_li.shader_flags, best_li.light_obj);
        f_r = diff_albedo * (kInvPi * cos_o * diff_scale);
        pdf_r = diff_pdf_scale * (kInvPi * cos_o);
      }
      $else {
        const auto ev_b = partitioned_bsdf::evaluate_both(
            surf_ctx, sd, pool, best_li.wi, tau_r,
            best_li.shader_flags, best_li.light_obj);
        f_r = ev_b.f_rough;
        pdf_r = ev_b.pdf_rough;
        f_s = ev_b.f_smooth;
        pdf_s = ev_b.pdf_smooth;
      };

      Float3 base_ro = offset_ray_origin_dir(sp, ng, best_li.wi);
      Float3 base_rd = best_li.wi;
      Float base_tmax = kInfDist;
      $if(!best_li.is_infinite) {
        const auto ray = shift::offset_segment(sp, ng, best_li.light_p,
                                               best_li.light_ng, !best_li.is_delta);
        base_ro = ray.origin;
        base_rd = ray.direction;
        base_tmax = ray.maximum;
      };

      $if(!is_zero_radiance(f_s, allow_signed)) {
        const Float mis_s = select(
            unif_p / max(unif_p + pdf_s, 1.0e-20f),
            1.0f, best_li.is_delta | !best_li.use_mis);
        const Float3 F_s = sanitize_radiance(
            prim_beta * f_s * (best_li.Le * mis_s * W_ris / best_li.pdf_solid), allow_signed);
        $if(!is_zero_radiance(F_s, allow_signed)) {
          const UInt nslot = counters.atomic(cnt_idx).fetch_add(1u);
          $if(nslot < di_cap) {
            Var<RestirShadowRayGpu> sr{};
            sr.origin_tmax = make_float4(base_ro, base_tmax);
            sr.dir_pix = make_float4(base_rd, as<float>(pix));
            sr.skip = make_uint4(hit_inst, hit_prim, best_li.shadow_inst, best_li.shadow_prim);
            sr.history_pad = make_uint4(eval_hist.bits.x, eval_hist.bits.y, 0u, 0u);
            di_rays.write(nslot, sr);
            di_fw_pl.write(nslot, make_float4(F_s, -1.0f));
          };
        };
      };

      $if(!is_zero_radiance(f_r, allow_signed)) {
        const Float mis_r = select(
            unif_p / max(unif_p + pdf_r, 1.0e-20f),
            1.0f, best_li.is_delta | !best_li.use_mis);
        const Float3 F_r = sanitize_radiance(
            prim_beta * f_r * (best_li.Le * mis_r / unif_p), allow_signed);
        const Float W_di = W_ris * (unif_p / max(best_li.pdf_solid, 1.0e-20f));
        $if(!is_zero_radiance(F_r, allow_signed) & (W_di > 0.0f)) {
          const UInt nslot = counters.atomic(cnt_idx).fetch_add(1u);
          $if(nslot < di_cap) {
            Var<RestirShadowRayGpu> sr{};
            sr.origin_tmax = make_float4(base_ro, base_tmax);
            sr.dir_pix = make_float4(base_rd, as<float>(pix));
            sr.skip = make_uint4(hit_inst, hit_prim, best_li.shadow_inst, best_li.shadow_prim);
            sr.history_pad = make_uint4(eval_hist.bits.x, eval_hist.bits.y, 0u, 0u);
            di_rays.write(nslot, sr);
            di_fw_pl.write(nslot, make_float4(F_r, W_di));

            const Bool is_analytic_const =
                !best_li.is_infinite &
                (best_li.light_prim != kInvalidId) &
                ((best_li.light_prim & kAnalyticLightTag) != 0u) &
                bidir_analytic_light_is_constant_emission(
                    scene, light_meta, best_li.light_prim & 0x7fffffffu);
            Float3 pl_rc_p = make_float3(0.0f);
            Float pl_rc_pdf = 0.0f;
            Float3 pl_l_tail = make_float3(0.0f);
            $if(best_li.is_infinite) {
              pl_rc_p = best_li.wi;
              pl_rc_pdf = unif_p;
              pl_l_tail = sanitize_radiance(best_li.Le / unif_p);
            }
            $elif(best_li.is_delta) {
              pl_rc_p = best_li.light_p;
              pl_rc_pdf = 0.0f;
              pl_l_tail = select(
                  sanitize_radiance((best_li.Le / unif_p) * (best_li.dist * best_li.dist)),
                  make_float3(1.0f / max(unif_p, 1.0e-20f)),
                  is_analytic_const);
            }
            $else {
              const Float cos_l = select(
                  max(dot(best_li.light_ng, -best_li.wi), 0.0f),
                  abs(dot(best_li.light_ng, -best_li.wi)),
                  best_li.two_sided);
              const Float eff_pdf =
                  unif_p * cos_l / max(best_li.dist * best_li.dist, 1.0e-20f);
              pl_rc_p = best_li.light_p;
              pl_rc_pdf = eff_pdf;
              pl_l_tail = select(
                  sanitize_radiance(best_li.Le / max(eff_pdf, 1.0e-20f)),
                  make_float3(1.0f / max(eff_pdf, 1.0e-20f)),
                  is_analytic_const);
            };
            Var<RestirDiGeomGpu> dg_pl{};
            dg_pl.rc_p_pdf = make_float4(pl_rc_p, pl_rc_pdf);
            dg_pl.rc_ng_inst = make_float4(best_li.light_ng, as<float>(best_li.shadow_inst));
            dg_pl.L_tail_prim = make_float4(pl_l_tail, as<float>(best_li.shadow_prim));
            dg_pl.flags_pad = make_uint4(
                kRcFlagIsNee | select(0u, kRcFlagIsInfinite, best_li.is_infinite) |
                    select(0u, kRcFlagIsDeltaLight, best_li.is_delta) |
                    select(0u, kRcFlagTwoSided, best_li.two_sided) |
                    select(0u, kRcFlagNoMis, !best_li.use_mis & !best_li.is_delta),
                select(UInt{kInvalidId}, best_li.light_prim, is_analytic_const),
                best_li.shader_flags, best_li.light_obj);
            di_geom_pl.write(nslot, dg_pl);
          };
        };
      };
    };
  };

  // The primary hit initializes a compact set of indirect candidates.
  {
    primary.emplace().compile(
        scene, execution, bidir::ResidencyDomain::shading_only,
        "restir_pt_init_primary", block_sz,
        [scene, proj, light_meta, emit_di_nee_at_primary, surf_opts, allow_signed](
            scheduler::ReplayStages residency) {
          return [scene, proj, light_meta = light_meta.with_residency(residency),
                  emit_di_nee_at_primary, surf_opts = surf_opts.with_residency(residency),
                  allow_signed](
            BufferVar<WfTraceRayGpu> cam_rays,
            BufferVar<WfTraceHitGpu> trace_hits,
            BufferVar<RestirInitWalkGpu> walks,
            BufferFloat4 prim_ng_depth,
            BufferFloat4 prim_p_flags,
            BufferFloat4 prim_ns_scale,
            BufferFloat4 prim_alb,
            BufferFloat4 prim_beta,
            BufferFloat4 prim_wi_bu,
            BufferUInt4 prim_ip_bv,
            BufferUInt prim_fb,
            BufferFloat2 m_pair,
            BufferFloat direct_emit,
            BufferFloat pass_transparency,
            BufferUInt active_out,
            BufferVar<RestirShadowRayGpu> di_rays,
            BufferFloat4 di_fw_pl,
            BufferVar<RestirDiGeomGpu> di_geom_pl,
            BufferUInt counters,
            UInt pixel_count,
            Var<RenderKernelParameters> params,
            UInt max_depth,
            UInt pass_id,
            Float tau_r) noexcept {
      const UInt pix = dispatch_x();
      const Bool opaque_bg = params.transparent_background == 0u;
      $if(pix < pixel_count) {
        const auto cr = cam_rays.read(pix);
        const auto hit = trace_hits.read(pix);
        const UInt raster = sensors::full_raster_pixel(params, pix);
        const UInt path_seed = restir_path_seed(params.seed, raster, pass_id);

        const auto cam_hist = SurfaceHistory::camera(params.max_bounces);
        const auto limits = bidir_state_limits(params, surf_opts.surface_reflection_limit);
        const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
        $if(cr.t_max >= 0.0f) {
          const Float2 cam_diff = prim_wi_bu.read(pix).xy();
          const auto al0 = bidir_accumulate_forward_analytic_lights(
              scene, light_meta, params, cr.origin, cr.dir, tri_t, cam_hist);
          const Float3 c0_al = sanitize_radiance(al0.radiance, allow_signed);
          $if(!is_zero_radiance(c0_al, allow_signed)) {
            direct_emit.write(pix * 3u + 0u, c0_al.x);
            direct_emit.write(pix * 3u + 1u, c0_al.y);
            direct_emit.write(pix * 3u + 2u, c0_al.z);
          };

          $if(al0.terminated) {
          }
          $elif(hit.hit == 0u) {
            $if(!opaque_bg) {
              pass_transparency.write(pix, 1.0f);
            }
            $else {
              if (light_meta.has_background) {
                const UInt env_lcg = bidir_shader_lcg_state(
                    path_seed, cam_hist.rng_offset(), pass_id);
                const Float3 c0 = c0_al + sanitize_radiance(bidir_eval_env_radiance(
                    scene, light_meta, params, cr.origin, cr.dir,
                    cam_hist, BackgroundEvaluation::forward,
                    nullptr, cam_diff.y, env_lcg), allow_signed);
                direct_emit.write(pix * 3u + 0u, c0.x);
                direct_emit.write(pix * 3u + 1u, c0.y);
                direct_emit.write(pix * 3u + 2u, c0.z);
              }
            };
          }
          $else {
          const Float3 wi = -cr.dir;
          BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
          const BidirSurfaceEvalInput prim_eval{
              .ray_dP = cam_diff.x,
              .ray_dD = cam_diff.y,
              .has_ray_differentials = true,
              .dP_is_at_hit = false,
              .ray_time = kBidirDefaultRayTime,
              .rng_hash = path_seed,
              .rng_offset = cam_hist.rng_offset(),
              .sample_index = pass_id,
              .has_rng = true,
              .full_pixel_idx = raster,
              .record_lod_telemetry = true,
              .minimum_bsdf_pdf = std::numeric_limits<float>::max(),
          };
          BidirSubsurfaceRequest sss_req{};
          const std::uint32_t di_mult = bidir_scene_has_subsurface(*scene) ? 3u : 2u;
          visit_surface_hit(
              scene, surf_ctx, params, make_ray(cr.origin, cr.dir, 0.0f, kInfDist),
              hit.inst, hit.prim, hit.bary, hit.t, cam_hist,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &transforms,
                  const shaders::TriangleVertices &verts,
                  const shaders::TriangleNormals &norms,
                  Bool backfacing) noexcept {
                const auto holdout =
                    bidir_apply_surface_holdout(*scene, sd, cam_hist, make_float3(1.0f));
                $if(holdout.transparency_add > 0.0f) {
                  pass_transparency.write(
                      pix, pass_transparency.read(pix) + holdout.transparency_add);
                };
                $if(!holdout.terminated) {
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                const Float3 sp = dg.p;
                const Bool is_curve =
                    (sd.type & static_cast<unsigned>(compiler::svm::PRIMITIVE_CURVE)) != 0u;

                const UInt hit_obj = bidir_instance_source_object(scene, hit.inst);
                const auto hs = cam_hist.shader_state();
                const Bool em_vis = bidir_forward_emission_visible(
                    *scene, sd.shader, hit_obj, hs.visibility, hs.flag, nullptr);
                const Float3 em = sanitize_radiance(
                    bidir_shader_emission_radiance(sd) *
                    bidir_apply_forward_light_contribution(
                        *scene, hit_obj, hs.visibility, hs.flag), allow_signed);
                $if(em_vis & !is_zero_radiance(em, allow_signed)) {
                  const Float3 c0_tot = em + c0_al;
                  direct_emit.write(pix * 3u + 0u, c0_tot.x);
                  direct_emit.write(pix * 3u + 1u, c0_tot.y);
                  direct_emit.write(pix * 3u + 2u, c0_tot.z);
                };

                Bool has_bsdf = false;
                Bool has_bssrdf = false;
                Bool is_pure_rough = false;
                partitioned_bsdf::classify(pool, tau_r, has_bsdf, has_bssrdf, is_pure_rough);

                Bool is_rough_diff = false;
                Float3 diff_albedo = make_float3(0.0f);
                Float diff_pdf_scale = 0.0f;
                restir_detect_rough_diffuse(
                    pool, dg.ng, dg.ns, tau_r, is_rough_diff, diff_albedo, diff_pdf_scale);

                Bool has_rough = is_pure_rough | is_rough_diff;
                $if(!has_rough & has_bsdf) {
                  UInt ci = 0u;
                  $while(ci < pool.count()) {
                    $if(partitioned_bsdf::closure_is_rough(pool, ci, tau_r)) {
                      has_rough = true;
                    };
                    ci += 1u;
                  };
                };

                const Bool can_advance = (params.max_bounces >= 1u) & (max_depth >= 1u) &
                                         !cam_hist.terminate_on_next_surface() &
                                         !cam_hist.terminate_after_transparent();
                const Bool can_pass_through =
                    !cam_hist.terminate_on_next_surface() &
                    (bidir_pool_has_transparent(pool) | Bool{allow_signed});

                // If d==1 has rough lobes, record PrimaryHit right here; otherwise defer to d==2..3 (MistBox/Water/Glass)!
                UInt prim_bounce = 0u;
                $if(has_rough & can_advance) {
                  prim_bounce = 1u;
                  const UInt pflags = kPrimValid |
                                      select(0u, kPrimPureLambert, is_rough_diff) |
                                      kPrimHasRough |
                                      select(0u, kPrimPureRough, is_pure_rough) |
                                      select(0u, kPrimIsCurve, is_curve);
                  const UInt fb = restir_pack_prim_fb(pflags, 1u);
                  prim_ng_depth.write(pix, make_float4(dg.ng, hit.t));
                  prim_p_flags.write(pix, make_float4(sp, 0.0f));
                  prim_ns_scale.write(pix, make_float4(dg.ns, diff_pdf_scale));
                  prim_alb.write(pix, make_float4(diff_albedo, 0.0f));
                  prim_beta.write(pix, make_float4(1.0f, 1.0f, 1.0f, 0.0f));
                  prim_wi_bu.write(pix, make_float4(wi, hit.bary.x));
                  prim_ip_bv.write(pix, make_uint4(hit.inst, hit.prim, as<luisa::uint>(hit.bary.y), fb));
                  prim_fb.write(pix, fb);
                  m_pair.write(pix, make_float2(1.0f, 1.0f));
                };

                $if(has_bsdf & can_advance) {
                  emit_di_nee_at_primary(
                      light_meta,
                      surf_ctx, sd, pool, sp, dg.ng, dg.ns, hit.inst, hit.prim,
                      make_float3(1.0f), is_rough_diff, is_pure_rough, diff_albedo, diff_pdf_scale,
                      cam_hist, pix, UInt{0u}, path_seed, pass_id, params, tau_r,
                      di_rays, di_fw_pl, di_geom_pl, counters, 2u, pixel_count * di_mult);
                };

                $if((can_advance | can_pass_through) & (has_bsdf | has_bssrdf)) {
                  const auto bs = partitioned_bsdf::sample(
                      surf_ctx, sd, pool, restir_rand_bsdf(path_seed, 1u), tau_r, &transforms);
                  if (bidir_scene_has_subsurface(*scene)) {
                    $if(can_advance & bs.valid & bs.is_bssrdf) {
                      const Float3 bw = sanitize_radiance(bs.weight, allow_signed);
                      $if(!is_zero_radiance(bw, allow_signed)) {
                        sss_req.active = true;
                        sss_req.entry_p = sp;
                        sss_req.entry_ng = dg.ng;
                        sss_req.entry_ns = dg.ns;
                        sss_req.wi = wi;
                        sss_req.entry_inst = hit.inst;
                        sss_req.entry_prim = hit.prim;
                        sss_req.backfacing = backfacing;
                        sss_req.entry_weight = bw;
                        sss_req.albedo = bs.bssrdf_albedo;
                        sss_req.radius = bs.bssrdf_radius;
                        sss_req.bssrdf_normal = bs.bssrdf_normal;
                        sss_req.ior = bs.bssrdf_ior;
                        sss_req.roughness = bs.bssrdf_roughness;
                        sss_req.anisotropy = bs.bssrdf_anisotropy;
                        sss_req.method = bs.bssrdf_method;
                        sss_req.diffusion_table = bs.bssrdf_table;
                        sss_req.history_bits = cam_hist.bits;
                        sss_req.rng_hash = path_seed;
                        sss_req.sample_index = pass_id;
                      };
                    };
                  }
                  const Bool is_trans_pass =
                      bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                  const Bool is_non_adv = is_trans_pass | bs.is_portal;
                  $if((can_advance | is_non_adv) & bs.valid & !bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                    const Float3 nb = sanitize_radiance(bs.weight, allow_signed);
                    $if(!is_zero_radiance(nb, allow_signed)) {
                      Var<RestirInitWalkGpu> ws{};
                      Float3 next_o = offset_ray_origin_dir(sp, dg.ng, bs.wo);
                      UInt next_skip_inst = hit.inst;
                      UInt next_skip_prim = hit.prim;
                      $if(bs.is_portal) {
                        next_o = bs.portal_p;
                        $if(bs.portal_teleported) {
                          next_skip_inst = kInvalidId;
                          next_skip_prim = kInvalidId;
                        };
                      };
                      ws.ray_o_pdf = make_float4(next_o, select(bs.pdf_w, 0.0f, is_non_adv));
                      ws.ray_d_skip_inst = make_float4(bs.wo, as<float>(next_skip_inst));
                      ws.beta_skip_prim = make_float4(nb, as<float>(next_skip_prim));
                      ws.beta_after_rc_seed = make_float4(make_float3(1.0f), as<float>(path_seed));
                      ws.rc_p_q0 = make_float4(0.0f); // rc_p = 0, rc_q0_times_pgen = 0
                      ws.rc_ng_inst = make_float4(make_float3(0.0f), as<float>(kInvalidId));
                      ws.rc_wo_prim = make_float4(make_float3(0.0f), as<float>(kInvalidId));
                      const auto next_hist = cam_hist.scatter(bs.label, sd.flag, limits);
                      Float next_dP = cam_diff.x;
                      Float next_dD = cam_diff.y;
                      advance_bidir_ray_cone(cam_diff.x, cam_diff.y, hit.t, bs.roughness_sq,
                                             is_non_adv, bs.is_delta, next_dP, next_dD);
                      ws.bary_flags_dist = make_float4(0.0f, 0.0f, next_dD, hit.t);
                      const Bool has_trans = !is_non_adv & bidir_pool_has_transmission(pool);
                      const UInt walk_prev_flags =
                          select(0u, kWalkPrevDelta, is_non_adv | bs.is_delta) |
                          select(0u, kWalkPrevRough, bs.is_rough & !is_non_adv) |
                          select(0u, kWalkPrevTransBg, next_hist.transparent_background()) |
                          select(0u, kWalkPrevHasTrans, has_trans) |
                          select(0u, kWalkPrevValidMis, !is_non_adv) |
                          select(0u, kWalkPrevSameDepth, is_non_adv);
                      ws.mis_origin_pad = make_float4(
                          select(make_float3(0.0f), sp, !is_non_adv), next_dP);
                      const UInt next_mis_obj = select(UInt{kInvalidId}, hit_obj, !is_non_adv);
                      const Float next_min_pdf = select(
                          std::numeric_limits<float>::max(), bs.pdf_w, !is_non_adv);
                      const Float next_tmax =
                          surf_opts.ambient_occlusion_bounce_approximation
                              ? bidir_ao_ray_tmax(
                                    scene, params, bidir_is_ao_bounce(next_hist, params), next_mis_obj)
                              : Float{kInfDist};
                      ws.bounce_flags_pad = make_uint4(
                          restir_walk_pack_state(UInt{0u}, prim_bounce, walk_prev_flags, UInt{0u}),
                          select(UInt{0u}, bidir_pack_octahedral_normal(dg.ns), !is_non_adv),
                          next_mis_obj,
                          next_hist.bits.x);
                      ws.hist_min_pdf_pad = make_uint4(
                          next_hist.bits.y, as<luisa::uint>(next_min_pdf), as<luisa::uint>(next_tmax), 0u);
                      walks.write(pix, ws);

                      const UInt oslot = counters.atomic(1u).fetch_add(1u);
                      $if(oslot < pixel_count) {
                        active_out.write(oslot, pix);
                      };
                    };
                  };
                };
                };
              },
              prim_eval);

          if (bidir_scene_has_subsurface(*scene)) {
            $if(sss_req.active) {
              const UInt sss_seed = restir_sss_seed(path_seed, UInt{0u});
              const auto exit = bidir_run_subsurface_transport(
                  scene, surf_ctx, params, sss_req,
                  restir_rand_sss_entry(sss_seed), restir_rand_sss_resample(sss_seed), sss_seed,
                  [&](UInt step, UInt slot) noexcept {
                    return restir_rand_sss_step(sss_seed, step, slot);
                  });
              $if(exit.valid) {
                const Float3 exit_beta = sanitize_radiance(sss_req.entry_weight * exit.walk_throughput, allow_signed);
                const SurfaceHistory exit_hist = SurfaceHistory{sss_req.history_bits}.subsurface_exit();
                const UInt exit_vis = exit_hist.traversal_visibility();
                const UInt exit_obj = bidir_instance_source_object(scene, exit.inst);
                const UInt di_cap = pixel_count * di_mult;
                if (light_meta.light_dist_count > 0u) {
                  $if((params.max_bounces >= 1u) & (max_depth >= 1u) & !is_zero_radiance(exit_beta, allow_signed)) {
                    const auto rcvr = make_shading_receiver_context(
                        exit.p, exit.normal, Bool{false}, exit_obj,
                        exit_vis, Bool{true}, Bool{true}, exit_hist.bounce())
                        .with_history(exit_hist);
                    const auto li = bidir_light_sample_li(
                        scene, light_meta, params, exit.p,
                        restir_rand_sss_nee_light(sss_seed),
                        restir_rand_sss_nee_2d(sss_seed), nullptr, &rcvr);
                    $if(li.valid & (li.pdf_solid > 0.0f) & (dot(exit.ng, li.wi) > 0.0f)) {
                      const auto ev = bidir_eval_subsurface_exit(
                          surf_ctx, exit.p, exit.ng, exit.ns, exit.normal,
                          exit.bump_map_correction, exit.diffusion_table, exit.walk_dir,
                          li.wi, physical_radiance, li.shader_flags, li.light_obj);
                      $if(!is_black(ev.f_cos) & (ev.pdf_w > 0.0f)) {
                        const Float mis_w = select(
                            li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-20f),
                            1.0f, li.is_delta | !li.use_mis);
                        const Float3 F_sss = sanitize_radiance(
                            exit_beta * ev.f_cos * li.Le * (mis_w / li.pdf_solid), allow_signed);
                        $if(!is_zero_radiance(F_sss, allow_signed)) {
                          Float3 base_ro = offset_ray_origin_dir(exit.p, exit.ng, li.wi);
                          Float3 base_rd = li.wi;
                          Float base_tmax = kInfDist;
                          $if(!li.is_infinite) {
                            const auto seg = shift::offset_segment(
                                exit.p, exit.ng, li.light_p, li.light_ng, !li.is_delta);
                            base_ro = seg.origin;
                            base_rd = seg.direction;
                            base_tmax = seg.maximum;
                          };
                          const UInt nslot = counters.atomic(2u).fetch_add(1u);
                          $if(nslot < di_cap) {
                            Var<RestirShadowRayGpu> sr{};
                            sr.origin_tmax = make_float4(base_ro, base_tmax);
                            sr.dir_pix = make_float4(base_rd, as<float>(pix));
                            sr.skip = make_uint4(exit.inst, exit.prim, li.shadow_inst, li.shadow_prim);
                            sr.history_pad = make_uint4(exit_hist.bits.x, exit_hist.bits.y, 0u, 0u);
                            di_rays.write(nslot, sr);
                            di_fw_pl.write(nslot, make_float4(F_sss, -1.0f));
                          };
                        };
                      };
                    };
                  };
                }

                $if((params.max_bounces >= 1u) & (max_depth >= 1u) & !is_zero_radiance(exit_beta, allow_signed)) {
                  const auto bs_exit = bidir_sample_subsurface_exit(
                      surf_ctx, exit, restir_rand_sss_exit_bsdf(sss_seed), physical_radiance);
                  const Float3 nb = sanitize_radiance(exit_beta * bs_exit.weight, allow_signed);
                  $if(bs_exit.valid & (bs_exit.pdf_w > 0.0f) & !is_zero_radiance(nb, allow_signed)) {
                    const Float3 no = offset_ray_origin_dir(exit.p, exit.ng, bs_exit.wo);
                    Var<RestirInitWalkGpu> ws{};
                    ws.ray_o_pdf = make_float4(no, bs_exit.pdf_w);
                    ws.ray_d_skip_inst = make_float4(bs_exit.wo, as<float>(exit.inst));
                    ws.beta_skip_prim = make_float4(nb, as<float>(exit.prim));
                    ws.beta_after_rc_seed = make_float4(make_float3(1.0f), as<float>(path_seed));
                    ws.rc_p_q0 = make_float4(0.0f);
                    ws.rc_ng_inst = make_float4(make_float3(0.0f), as<float>(kInvalidId));
                    ws.rc_wo_prim = make_float4(make_float3(0.0f), as<float>(kInvalidId));
                    const auto next_hist = exit_hist.scatter(bs_exit.label, UInt{0u}, limits);
                    Float next_dP = cam_diff.x;
                    Float next_dD = cam_diff.y;
                    advance_bidir_ray_cone(cam_diff.x, cam_diff.y, hit.t, 1.0f,
                                           Bool{false}, Bool{false}, next_dP, next_dD);
                    ws.bary_flags_dist = make_float4(0.0f, 0.0f, next_dD, hit.t);
                    const UInt walk_prev_flags =
                        kWalkPrevValidMis |
                        kWalkCrossedSubsurface |
                        select(0u, kWalkPrevTransBg, next_hist.transparent_background());
                    ws.mis_origin_pad = make_float4(exit.p, next_dP);
                    const Float next_tmax =
                        surf_opts.ambient_occlusion_bounce_approximation
                            ? bidir_ao_ray_tmax(
                                  scene, params, bidir_is_ao_bounce(next_hist, params), exit_obj)
                            : Float{kInfDist};
                    ws.bounce_flags_pad = make_uint4(
                        restir_walk_pack_state(UInt{0u}, UInt{0u}, walk_prev_flags, UInt{0u}),
                        bidir_pack_octahedral_normal(exit.normal),
                        exit_obj,
                        next_hist.bits.x);
                    ws.hist_min_pdf_pad = make_uint4(
                        next_hist.bits.y, as<luisa::uint>(std::numeric_limits<float>::max()),
                        as<luisa::uint>(next_tmax), 0u);
                    walks.write(pix, ws);

                    const UInt oslot = counters.atomic(1u).fetch_add(1u);
                    $if(oslot < pixel_count) {
                      active_out.write(oslot, pix);
                    };
                  };
                };
              };
            };
          }
          };
        };
      };
          };
        },
    65536u, opt);
  }

  const auto mode = scheduler::select_subpath_mode(scene->device, execution.scheduler);
  if (mode != scheduler::SubpathMode::queued) {
    auto config = execution;
    if (mode == scheduler::SubpathMode::scalar) { config.scheduler = PathScheduler::megakernel; }
    program.emplace();
    bidir::compile_staged_subpath(
        *program, scene, config, "restir_candidates",
        [&](PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
      return [scene, proj, light_meta = light_meta.with_residency(residency), is_cpu, cuts,
              residency, emit_di_nee_at_primary, delayed_di = has_non_lambertian,
              surf_opts = surf_opts.with_residency(residency)](
                 BufferVar<RestirInitWalkGpu> walks,
                 BufferUInt active_in,
                 BufferFloat4 prim_ng_depth,
                 BufferFloat4 prim_p_flags,
                 BufferFloat4 prim_ns_scale,
                 BufferFloat4 prim_alb,
                 BufferFloat4 prim_beta,
                 BufferFloat4 prim_wi_bu,
                 BufferUInt4 prim_ip_bv,
                 BufferUInt prim_fb,
                 BufferFloat2 m_pair,
                 BufferFloat direct_emit,
                 BufferFloat pass_transparency,
                 BufferFloat4 di_em_fw,
                 BufferVar<RestirDiGeomGpu> di_em_geom,
                 BufferFloat4 gi_fw,
                 BufferVar<RestirGiGeomGpu> gi_geom,
                 BufferFloat gi_init_wsum,
                 BufferUInt gi_init_rng,
                 BufferVar<RestirRcMetaGpu> rc_meta,
                 BufferUInt rc_meta_valid,
                 BufferFloat rc_sum_F,
                 BufferFloat rc_sum_Ltail,
                 BufferVar<RestirShadowRayGpu> deep_nee_rays,
                 BufferVar<RestirDeepNeePayloadGpu> deep_nee_payloads,
                 BufferVar<RestirShadowRayGpu> delayed_di_rays,
                 BufferFloat4 delayed_di_fw_pl,
                 BufferVar<RestirDiGeomGpu> delayed_di_geom_pl,
                 BufferUInt counters,
                 UInt pixel_count,
                 UInt deep_cap,
                 UInt di_cap,
                 Var<RenderKernelParameters> params,
                 UInt max_depth,
                 UInt pass_id,
                 Float tau_r,
                 Float d_min) noexcept {
        // The primary stage compacts successful continuations into B. Lanes
        // may be refilled in any order, but each one owns a unique pixel.
        const UInt lane = dispatch_x();
        $if(lane >= min(counters.read(1u), pixel_count)) { $return(); };
        const UInt pix = active_in.read(lane);
        const recording::IndirectBounce bounce{
            prim_ng_depth, prim_p_flags, prim_ns_scale, prim_alb, prim_beta, prim_wi_bu, prim_ip_bv,
            prim_fb, m_pair, direct_emit, pass_transparency, di_em_fw, di_em_geom, gi_fw, gi_geom, gi_init_wsum, gi_init_rng,
            rc_meta, rc_meta_valid, rc_sum_F, rc_sum_Ltail, deep_nee_rays, deep_nee_payloads,
            delayed_di_rays, delayed_di_fw_pl, delayed_di_geom_pl, counters, deep_cap, di_cap,
            params, max_depth, pass_id, tau_r, d_min, surf_opts};
        scheduler::record_subpath_walk(
            cuts, 1u, max_depth + 2u,
            [&](const auto &emit) noexcept { emit(); },
            [&]() noexcept {
              struct Vertex {
                Var<RestirInitWalkGpu> walk;
                Var<WfTraceHitGpu> hit;
              };
              const auto ws = walks.read(pix);
              return Vertex{ws, trace_candidate(scene, continuation_ray(ws), is_cpu, residency)};
            },
            [&](UInt depth, const auto &vertex, const auto &emit, const auto &emit_same) noexcept {
              Float4 value_meta = make_float4(0.0f);
              Float3 shadow_tr = make_float3(1.0f);
              UInt flags = 0u;
              const bool allow_signed_s = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
              scheduler::record_shadow_step<RestirShadowRayGpu>(
                  cuts,
                  [&](const auto &shadow) noexcept {
                    auto ws = vertex.walk;
                    bounce.shade(
                        scene, proj, light_meta, delayed_di, emit_di_nee_at_primary,
                        pix, depth, vertex.hit, ws,
                        [&](const auto &sr, const auto &pl) noexcept {
                          value_meta = make_float4(pl.F0_pdf.xyz(), pl.wo_seed.w);
                          flags = as<luisa::uint>(pl.L_tail_mode.w) >> 4u;
                          shadow(sr);
                        },
                        [&](const auto &next) noexcept {
                          walks.write(pix, next);
                          emit();
                        },
                        [&](const auto &next) noexcept {
                          walks.write(pix, next);
                          emit_same();
                        });
                  },
                  [&](const auto &sr) noexcept {
                    shadow_tr = candidate_transmittance(scene, params, sr, residency);
                    return !is_black(shadow_tr);
                  },
                  [&](const auto &) noexcept {
                    commit_smooth(pix, sanitize_radiance(value_meta.xyz() * shadow_tr, allow_signed_s),
                                  flags, as<luisa::uint>(value_meta.w),
                                  gi_fw, gi_geom, gi_init_wsum, gi_init_rng, allow_signed_s);
                  });
            },
            path_transition::intersect_closest,
            (bidir_scene_may_have_transparent_surface(*scene) ||
             bidir_scene_may_have_ray_portal(*scene))
                ? params.transparent_max_bounces + 16u
                : UInt{0u});
      };
    });
    return;
  }

  // Queue reference for indirect bounces, including the primary specular chain.
  {
    Kernel1D k = [scene, proj, light_meta, block_sz,
                  emit_di_nee_at_primary, delayed_di = has_non_lambertian, surf_opts](
                     BufferVar<RestirInitWalkGpu> walks,
                     BufferUInt active_in,
                     BufferVar<WfTraceHitGpu> trace_hits,
                     BufferFloat4 prim_ng_depth,
                     BufferFloat4 prim_p_flags,
                     BufferFloat4 prim_ns_scale,
                     BufferFloat4 prim_alb,
                     BufferFloat4 prim_beta,
                     BufferFloat4 prim_wi_bu,
                     BufferUInt4 prim_ip_bv,
                     BufferUInt prim_fb,
                     BufferFloat2 m_pair,
                     BufferFloat direct_emit,
                     BufferFloat pass_transparency,
                     BufferFloat4 di_em_fw,
                     BufferVar<RestirDiGeomGpu> di_em_geom,
                     BufferFloat4 gi_fw,
                     BufferVar<RestirGiGeomGpu> gi_geom,
                     BufferFloat gi_init_wsum,
                     BufferUInt gi_init_rng,
                     BufferVar<RestirRcMetaGpu> rc_meta,
                     BufferUInt rc_meta_valid,
                     BufferFloat rc_sum_F,
                     BufferFloat rc_sum_Ltail,
                     BufferUInt active_out,
                     BufferVar<RestirShadowRayGpu> deep_nee_rays,
                     BufferVar<RestirDeepNeePayloadGpu> deep_nee_payloads,
                     BufferVar<RestirShadowRayGpu> smooth_nee_rays,
                     BufferVar<RestirDeepNeePayloadGpu> smooth_nee_payloads,
                     BufferVar<RestirShadowRayGpu> delayed_di_rays,
                     BufferFloat4 delayed_di_fw_pl,
                     BufferVar<RestirDiGeomGpu> delayed_di_geom_pl,
                     BufferUInt counters,
                     UInt in_off,
                     UInt out_off,
                     UInt pixel_count,
                     UInt deep_cap,
                     UInt di_cap,
                     Var<RenderKernelParameters> params,
                     UInt depth,
                     UInt max_depth,
                     UInt pass_id,
                     Float tau_r,
                     Float d_min) noexcept {
      set_block_size(block_sz);
      const UInt active_n = min(counters.read(in_off), pixel_count);
      const recording::IndirectBounce bounce{
          prim_ng_depth, prim_p_flags, prim_ns_scale, prim_alb, prim_beta, prim_wi_bu, prim_ip_bv,
          prim_fb, m_pair, direct_emit, pass_transparency, di_em_fw, di_em_geom, gi_fw, gi_geom, gi_init_wsum, gi_init_rng,
          rc_meta, rc_meta_valid, rc_sum_F, rc_sum_Ltail, deep_nee_rays, deep_nee_payloads,
          delayed_di_rays, delayed_di_fw_pl, delayed_di_geom_pl, counters, deep_cap, di_cap,
          params, max_depth, pass_id, tau_r, d_min, surf_opts};
      UInt tid = dispatch_x();
      $while(tid < active_n) {
        const UInt pix = active_in.read(tid);
        const auto hit = trace_hits.read(tid);
        auto ws = walks.read(pix);
        const auto resume_fn = [&](const auto &next) noexcept {
          walks.write(pix, next);
          const UInt oslot = counters.atomic(out_off).fetch_add(1u);
          $if(oslot < pixel_count) {
            active_out.write(oslot, pix);
          };
        };
        bounce.shade(
            scene, proj, light_meta, delayed_di, emit_di_nee_at_primary,
            pix, depth, hit, ws,
            [&](const auto &sr, const auto &pl) noexcept {
              const UInt nslot = counters.atomic(2u).fetch_add(1u);
              $if(nslot < pixel_count) {
                smooth_nee_rays.write(nslot, sr);
                smooth_nee_payloads.write(nslot, pl);
              };
            },
            resume_fn, resume_fn);
        tid += dispatch_size_x();
      };
    };
    k.function()->set_name("restir_pt_init_indirect");
    indirect = scene->device.compile(k, opt);
  }
}

} // namespace psycles::render::detail::restir_pt
