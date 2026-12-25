#include "candidates.h"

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

void CandidateKernels::compile(const std::shared_ptr<SceneData> &scene, scene::CameraProjection proj,
                               bool is_cpu, bool has_non_lambertian, const ShaderOption &opt) {
  const auto light_meta = build_bidir_light_meta(*scene);
  const bool use_lt =
      (scene->light_tree_node_count > 0u) &&
      (scene->light_tree_emitter_count > 0u) &&
      (scene->light_tree_root != ~std::uint32_t{0u}) &&
      (light_meta.light_dist_count >= 8u);
  const auto m_di_cands = use_lt
                              ? std::min<std::uint32_t>(light_meta.light_dist_count, 8u)
                              : ((light_meta.light_dist_count >= 4u)
                                     ? std::min<std::uint32_t>(light_meta.light_dist_count, 16u)
                                     : 1u);
  const std::uint32_t m_gi_cands = 1u;
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;
  std::optional<LightTreeCallables> lt_callables;
  if (use_lt) {
    lt_callables = make_light_tree_callables(scene, false);
  }

  // Select a light at the first rough vertex, then evaluate the chosen BSDF once.
  auto emit_di_nee_at_primary = [scene, light_meta, m_di_cands, use_lt, lt_callables](
                                    const BidirSurfaceContext &surf_ctx,
                                    shaders::ShaderData &sd,
                                    const shaders::ClosurePool &pool,
                                    Float3 sp, Float3 ng, Float3 ns,
                                    UInt hit_inst, UInt hit_prim,
                                    Float3 prim_beta,
                                    Bool is_rough_diff, Bool is_pure_rough,
                                    Float3 diff_albedo, Float diff_pdf_scale,
                                    UInt pix, UInt path_seed, UInt pass_id,
                                    const Var<RenderKernelParameters> &params,
                                    Float tau_r,
                                    BufferVar<RestirShadowRayGpu> &di_rays,
                                    BufferFloat4 &di_fw_pl,
                                    BufferVar<RestirDiGeomGpu> &di_geom_pl,
                                    BufferUInt &counters,
                                    UInt cnt_idx,
                                    UInt di_cap) noexcept {
    const Bool pure_diff_surface = is_rough_diff & is_pure_rough;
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
      auto li = bidir_light_sample_li(scene, light_meta, params, sp, u_l, u_2d);
      $if(li.valid & (li.pdf_solid > 0.0f)) {
        best_li = li;
        best_unif_pdf_s = li.pdf_solid;
        best_q = 1.0f;
        di_wsum = 1.0f;
      };
    } else {
      UInt mi = 0u;
      $while(mi < m_di_cands) {
        const Float u_l = restir_next_u(di_rng);
        const Float2 u_2d = make_float2(restir_next_u(di_rng), restir_next_u(di_rng));
        Float unif_ps = 0.0f;
        Var<BidirLightLiSample> li{};
        if (use_lt) {
          const auto sel = lt_callables->surface_sample(u_l, sp, ns, 0.0f, !pure_diff_surface);
          li = bidir_light_sample_li_selected(scene, light_meta, params, sp, sel, u_2d, unif_ps);
        } else {
          li = bidir_light_sample_li(scene, light_meta, params, sp, u_l, u_2d);
          unif_ps = li.pdf_solid;
        }
        $if(li.valid & (li.pdf_solid > 0.0f)) {
          const Float ndl = dot(ns, li.wi);
          const Float cos_p = select(max(ndl, 0.05f), max(ndl, 0.0f), pure_diff_surface);
          const Float q = cos_p * restir_target_pdf(li.Le) / max(li.pdf_solid, 1.0e-20f);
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
        f_r = diff_albedo * (kInvPi * cos_o);
        pdf_r = diff_pdf_scale * (kInvPi * cos_o);
      }
      $else {
        const auto ev_b = partitioned_bsdf::evaluate_both(surf_ctx, sd, pool, best_li.wi, tau_r);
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

      $if(!is_black(f_s)) {
        const Float mis_s = select(
            unif_p / max(unif_p + pdf_s, 1.0e-20f),
            1.0f, best_li.is_delta);
        const Float3 F_s = sanitize_radiance(
            prim_beta * f_s * (best_li.Le * mis_s * W_ris / best_li.pdf_solid));
        $if(!is_black(F_s)) {
          const UInt nslot = counters.atomic(cnt_idx).fetch_add(1u);
          $if(nslot < di_cap) {
            Var<RestirShadowRayGpu> sr{};
            sr.origin_tmax = make_float4(base_ro, base_tmax);
            sr.dir_pix = make_float4(base_rd, as<float>(pix));
            sr.skip = make_uint4(hit_inst, hit_prim, best_li.shadow_inst, best_li.shadow_prim);
            di_rays.write(nslot, sr);
            di_fw_pl.write(nslot, make_float4(F_s, -1.0f));
          };
        };
      };

      $if(!is_black(f_r)) {
        const Float mis_r = select(
            unif_p / max(unif_p + pdf_r, 1.0e-20f),
            1.0f, best_li.is_delta);
        const Float3 F_r = sanitize_radiance(
            prim_beta * f_r * (best_li.Le * mis_r / unif_p));
        const Float W_di = W_ris * (unif_p / max(best_li.pdf_solid, 1.0e-20f));
        $if(!is_black(F_r) & (W_di > 0.0f)) {
          const UInt nslot = counters.atomic(cnt_idx).fetch_add(1u);
          $if(nslot < di_cap) {
            Var<RestirShadowRayGpu> sr{};
            sr.origin_tmax = make_float4(base_ro, base_tmax);
            sr.dir_pix = make_float4(base_rd, as<float>(pix));
            sr.skip = make_uint4(hit_inst, hit_prim, best_li.shadow_inst, best_li.shadow_prim);
            di_rays.write(nslot, sr);
            di_fw_pl.write(nslot, make_float4(F_r, W_di));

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
              pl_l_tail = sanitize_radiance(
                  (best_li.Le / unif_p) * (best_li.dist * best_li.dist));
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
              pl_l_tail = sanitize_radiance(best_li.Le / max(eff_pdf, 1.0e-20f));
            };
            Var<RestirDiGeomGpu> dg_pl{};
            dg_pl.rc_p_pdf = make_float4(pl_rc_p, pl_rc_pdf);
            dg_pl.rc_ng_inst = make_float4(best_li.light_ng, as<float>(best_li.shadow_inst));
            dg_pl.L_tail_prim = make_float4(pl_l_tail, as<float>(best_li.shadow_prim));
            dg_pl.flags_pad = make_uint4(
                kRcFlagIsNee | select(0u, kRcFlagIsInfinite, best_li.is_infinite) |
                    select(0u, kRcFlagIsDeltaLight, best_li.is_delta) |
                    select(0u, kRcFlagTwoSided, best_li.two_sided),
                0u, 0u, 0u);
            di_geom_pl.write(nslot, dg_pl);
          };
        };
      };
    };
  };

  // 2a. Lean Primary Shade Kernel (d == 1, writes coalesced SoA PrimaryHit + walks!)
  {
    Kernel1D k = [scene, proj, light_meta, block_sz, emit_di_nee_at_primary](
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
                     BufferUInt active_out,
                     BufferVar<WfTraceRayGpu> trace_rays,
                     BufferVar<RestirShadowRayGpu> di_rays,
                     BufferFloat4 di_fw_pl,
                     BufferVar<RestirDiGeomGpu> di_geom_pl,
                     BufferUInt counters,
                     UInt pixel_count,
                     Var<RenderKernelParameters> params,
                     UInt max_depth,
                     UInt pass_id,
                     Float tau_r) noexcept {
      set_block_size(block_sz);
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const auto cr = cam_rays.read(pix);
        const auto hit = trace_hits.read(pix);
        const UInt raster = sensors::full_raster_pixel(params, pix);
        const UInt path_seed = restir_path_seed(params.seed, raster, pass_id);

        const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
        const auto al_hit = bidir_intersect_analytic_area_light(
            scene, light_meta, params, cr.origin, cr.dir, tri_t);

        $if(al_hit.valid) {
          const Float3 c0 = sanitize_radiance(al_hit.Le);
          direct_emit.write(pix * 3u + 0u, c0.x);
          direct_emit.write(pix * 3u + 1u, c0.y);
          direct_emit.write(pix * 3u + 2u, c0.z);
        }
        $elif(hit.hit == 0u) {
          if (light_meta.has_background) {
            const Float3 c0 = sanitize_radiance(bidir_eval_env_radiance(scene, light_meta, cr.dir));
            direct_emit.write(pix * 3u + 0u, c0.x);
            direct_emit.write(pix * 3u + 1u, c0.y);
            direct_emit.write(pix * 3u + 2u, c0.z);
          }
        }
        $else {
          const Float3 hit_p_est = cr.origin + cr.dir * hit.t;
          const Float3 wi = -cr.dir;
          BidirSurfaceContext surf_ctx{scene, params, proj};
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, hit_p_est, hit.inst, hit.prim, hit.bary, wi,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &transforms,
                  const shaders::TriangleVertices &verts,
                  const shaders::TriangleNormals &norms,
                  Bool backfacing) noexcept {
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                const Float3 sp = dg.p;
                const Bool is_curve =
                    (sd.type & static_cast<unsigned>(compiler::svm::PRIMITIVE_CURVE)) != 0u;

                const Float3 em = sanitize_radiance(bidir_shader_emission_radiance(sd));
                $if(!is_black(em)) {
                  direct_emit.write(pix * 3u + 0u, em.x);
                  direct_emit.write(pix * 3u + 1u, em.y);
                  direct_emit.write(pix * 3u + 2u, em.z);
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

                // If d==1 has rough lobes, record PrimaryHit right here; otherwise defer to d==2..3 (MistBox/Water/Glass)!
                UInt prim_bounce = 0u;
                $if(has_rough) {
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

                $if(has_bsdf) {
                  emit_di_nee_at_primary(
                      surf_ctx, sd, pool, sp, dg.ng, dg.ns, hit.inst, hit.prim,
                      make_float3(1.0f), is_rough_diff, is_pure_rough, diff_albedo, diff_pdf_scale,
                      pix, path_seed, pass_id, params, tau_r,
                      di_rays, di_fw_pl, di_geom_pl, counters, 2u, pixel_count * 2u);

                  const auto bs = partitioned_bsdf::sample(
                      surf_ctx, sd, pool, restir_rand_bsdf(path_seed, 1u), tau_r);
                  $if(bs.valid & !bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                    const Float3 nb = sanitize_radiance(bs.weight);
                    $if(!is_black(nb)) {
                      const Float3 no = offset_ray_origin_dir(sp, dg.ng, bs.wo);
                      Var<RestirInitWalkGpu> ws{};
                      ws.ray_o_pdf = make_float4(no, bs.pdf_w);
                      ws.ray_d_skip_inst = make_float4(bs.wo, as<float>(hit.inst));
                      ws.beta_skip_prim = make_float4(nb, as<float>(hit.prim));
                      ws.beta_after_rc_seed = make_float4(make_float3(1.0f), as<float>(path_seed));
                      ws.rc_p_q0 = make_float4(0.0f); // rc_p = 0, rc_q0_times_pgen = 0
                      ws.rc_ng_inst = make_float4(make_float3(0.0f), as<float>(kInvalidId));
                      ws.rc_wo_prim = make_float4(make_float3(0.0f), as<float>(kInvalidId));
                      ws.bary_flags_dist = make_float4(0.0f, 0.0f, 0.0f, hit.t); // bary=0, rc_flags=0
                      ws.bounce_flags_pad = make_uint4(
                          0u,
                          select(0u, kWalkPrevDelta, bs.is_delta) |
                              select(0u, kWalkPrevRough, bs.is_rough),
                          prim_bounce, 0u);
                      walks.write(pix, ws);

                      const UInt oslot = counters.atomic(1u).fetch_add(1u);
                      $if(oslot < pixel_count) {
                        active_out.write(oslot, pix);
                        Var<WfTraceRayGpu> tr{};
                        tr.origin = no;
                        tr.t_max = kInfDist;
                        tr.dir = bs.wo;
                        tr.skip_inst = hit.inst;
                        tr.skip_prim = hit.prim;
                        trace_rays.write(oslot, tr);
                      };
                    };
                  };
                };
              });
        };
      };
    };
    k.function()->set_name("restir_pt_init_primary");
    primary = scene->device.compile(k, opt);
  }

  // 2b. Lean Indirect Bounce Kernel (d >= 2 + Primary Specular Chain + Light Tree RIS!)
  {
    Kernel1D k = [scene, proj, light_meta, m_gi_cands, use_lt, lt_callables, block_sz,
                  emit_di_nee_at_primary, delayed_di = has_non_lambertian](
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
                     BufferVar<WfTraceRayGpu> trace_rays,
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
      UInt tid = dispatch_x();
      $while(tid < active_n) {
        const UInt pix = active_in.read(tid);
        const auto hit = trace_hits.read(tid);
        auto ws = walks.read(pix);
        const UInt prev_flags = ws.bounce_flags_pad.y;
        const UInt prim_bounce = ws.bounce_flags_pad.z;
        const UInt rc_bounce = ws.bounce_flags_pad.x;
        const UInt path_seed = as<luisa::uint>(ws.beta_after_rc_seed.w);
        const Bool prev_is_delta = (prev_flags & kWalkPrevDelta) != 0u;
        const Bool prev_is_rough = (prev_flags & kWalkPrevRough) != 0u;

        const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
        const auto al_hit = bidir_intersect_analytic_area_light(
            scene, light_meta, params, ws.ray_o_pdf.xyz(), ws.ray_d_skip_inst.xyz(), tri_t);

        auto handle_em_hit = [&](Float3 Le, Float l_pdf_w, Float3 hp, Float3 hng, Float ht,
                                 UInt em_inst, UInt em_prim,
                                 Bool is_env, Bool two_sided, Float em_pdf_pos) noexcept {
          Float mis_w = 1.0f;
          $if(!prev_is_delta & (l_pdf_w > 0.0f)) {
            mis_w = ws.ray_o_pdf.w / max(ws.ray_o_pdf.w + l_pdf_w, 1.0e-20f);
          };
          const Float3 F_em = sanitize_radiance(ws.beta_skip_prim.xyz() * Le * mis_w);
          $if(!is_black(F_em)) {
            $if(prim_bounce == 0u) {
              // Still in primary specular chain (e.g. direct sky/light seen through glass/MistBox!)
              wf_atomic_add_rgb3(direct_emit, pix, F_em);
            }
            $elif(depth == prim_bounce + 1u) {
              // First rough bounce emission hit -> merge into ReSTIR DI for spatial reuse!
              const Float cos_l = abs(dot(hng, -ws.ray_d_skip_inst.xyz()));
              const Bool to_di = prev_is_rough & (is_env | ((ht > 1.0e-4f) & (cos_l > shift::min_cosine)));
              $if(to_di) {
                di_em_fw.write(pix, make_float4(F_em, 1.0f));
                Float3 em_rc_p;
                Float em_pdf = 0.0f;
                Float3 em_lt;
                $if(is_env) {
                  em_rc_p = ws.ray_d_skip_inst.xyz();
                  em_pdf = l_pdf_w;
                  em_lt = sanitize_radiance(Le / max(ws.ray_o_pdf.w, 1.0e-20f));
                }
                $else {
                  const Float q0 = ws.ray_o_pdf.w * cos_l / max(ht * ht, 1.0e-20f);
                  em_rc_p = hp;
                  em_pdf = em_pdf_pos;
                  em_lt = sanitize_radiance(Le / max(q0, 1.0e-20f));
                };
                Var<RestirDiGeomGpu> dg_em{};
                dg_em.rc_p_pdf = make_float4(em_rc_p, em_pdf);
                dg_em.rc_ng_inst = make_float4(hng, as<float>(em_inst));
                dg_em.L_tail_prim = make_float4(em_lt, as<float>(em_prim));
                dg_em.flags_pad = make_uint4(
                    select(0u, kRcFlagIsInfinite, is_env) |
                        select(0u, kRcFlagTwoSided, two_sided),
                    0u, 0u, 0u);
                di_em_geom.write(pix, dg_em);
              }
              $else {
                wf_atomic_add_rgb3(direct_emit, pix, F_em);
              };
            }
            $else {
              $if(rc_bounce == 0u) {
                Float4 gfw = gi_fw.read(pix);
                Float wsum = gi_init_wsum.read(pix);
                UInt grng = gi_init_rng.read(pix);
                auto gg = gi_geom.read(pix);
                Bool won = false;
                const UInt meta = restir_pack_meta(kRcPureReplay, 0u, depth - 1u);
                const UInt flags = select(0u, kRcFlagTargetIsEnv, is_env);
                restir_init_ris_update_soa(
                    gfw, wsum, grng, gg, F_em, make_float3(0.0f), make_float3(0.0f),
                    make_float3(0.0f), make_float3(0.0f), make_float2(0.0f), 0.0f,
                    kInvalidId, kInvalidId, flags, meta, path_seed, won);
                gi_init_wsum.write(pix, wsum);
                gi_init_rng.write(pix, grng);
                $if(won) {
                  gi_fw.write(pix, gfw);
                  gi_geom.write(pix, gg);
                };
              }
              $else {
                const UInt ws_rc_flags = as<luisa::uint>(ws.bary_flags_dist.z);
                const Bool is_lamb = (ws_rc_flags & kRcFlagX2Lambert) != 0u;
                const Bool one_after_rc = (depth == rc_bounce + 1u);
                $if(one_after_rc & !is_lamb & (l_pdf_w > 0.0f)) {
                  Float4 gfw = gi_fw.read(pix);
                  Float wsum = gi_init_wsum.read(pix);
                  UInt grng = gi_init_rng.read(pix);
                  auto gg = gi_geom.read(pix);
                  Bool won = false;
                  const Float3 lt = sanitize_radiance(Le / max(ws.rc_p_q0.w, 1.0e-20f));
                  restir_init_ris_update_soa(
                      gfw, wsum, grng, gg, F_em, lt,
                      ws.rc_p_q0.xyz(), ws.rc_ng_inst.xyz(), ws.rc_wo_prim.xyz(), ws.bary_flags_dist.xy(),
                      l_pdf_w, as<luisa::uint>(ws.rc_ng_inst.w), as<luisa::uint>(ws.rc_wo_prim.w),
                      ws_rc_flags | kRcFlagX2NextBsdfLight,
                      restir_pack_meta(kRcDirectSurface, rc_bounce, 0u), path_seed, won);
                  gi_init_wsum.write(pix, wsum);
                  gi_init_rng.write(pix, grng);
                  $if(won) {
                    gi_fw.write(pix, gfw);
                    gi_geom.write(pix, gg);
                  };
                }
                $else {
                  const Float3 lt = sanitize_radiance(
                      ws.beta_after_rc_seed.xyz() * Le * mis_w / max(ws.rc_p_q0.w, 1.0e-20f));
                  wf_atomic_add_rgb3(rc_sum_F, pix, F_em);
                  wf_atomic_add_rgb3(rc_sum_Ltail, pix, lt);
                };
              };
            };
          };
        };

        $if(al_hit.valid) {
          const Float cos_l = max(abs(dot(al_hit.ng, -ws.ray_d_skip_inst.xyz())), 1.0e-6f);
          const Float l_pdf_w = al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l;
          handle_em_hit(al_hit.Le, l_pdf_w, al_hit.hit_p, al_hit.ng, al_hit.t,
                        kInvalidId, kInvalidId, Bool{false}, Bool{false}, al_hit.pdf_pos);
        }
        $elif(hit.hit == 0u) {
          if (light_meta.has_background) {
            const Float3 env_L = bidir_eval_env_radiance(scene, light_meta, ws.ray_d_skip_inst.xyz());
            const Float l_pdf_w = (light_meta.has_env_in_dist != 0u)
                                      ? (std::max(light_meta.light_selection_pdf, 0.0f) * kInv4Pi)
                                      : 0.0f;
            handle_em_hit(env_L, l_pdf_w, ws.ray_o_pdf.xyz(), -ws.ray_d_skip_inst.xyz(), kInfDist,
                          kInvalidId, kInvalidId, Bool{true}, Bool{false}, 0.0f);
          }
        }
        $else {
          const Float3 hit_p_est = ws.ray_o_pdf.xyz() + ws.ray_d_skip_inst.xyz() * hit.t;
          const Float3 wi = -ws.ray_d_skip_inst.xyz();
          BidirSurfaceContext surf_ctx{scene, params, proj};
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, hit_p_est, hit.inst, hit.prim, hit.bary, wi,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &transforms,
                  const shaders::TriangleVertices &verts,
                  const shaders::TriangleNormals &norms,
                  Bool backfacing) noexcept {
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                const Float3 sp = dg.p;
                const Bool is_curve =
                    (sd.type & static_cast<unsigned>(compiler::svm::PRIMITIVE_CURVE)) != 0u;

                const Float3 em = bidir_shader_emission_radiance(sd);
                $if(!is_black(em)) {
                  const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                  const Float l_pdf_w =
                      (light_meta.triangle_area_pdf > 0.0f)
                          ? (light_meta.triangle_area_pdf * (hit.t * hit.t) / cos_l)
                          : 0.0f;
                  handle_em_hit(em, l_pdf_w, sp, dg.ng, hit.t,
                                hit.inst, hit.prim, Bool{false}, Bool{true},
                                std::max(light_meta.triangle_area_pdf, 0.0f));
                };

                $if(depth <= max_depth) {
                  Bool has_bsdf = false;
                  Bool has_bssrdf = false;
                  Bool is_pure_rough = false;
                  partitioned_bsdf::classify(pool, tau_r, has_bsdf, has_bssrdf, is_pure_rough);

                  Bool has_rough = is_pure_rough;
                  $if(!has_rough & has_bsdf) {
                    UInt ci = 0u;
                    $while(ci < pool.count()) {
                      $if(partitioned_bsdf::closure_is_rough(pool, ci, tau_r)) {
                        has_rough = true;
                      };
                      ci += 1u;
                    };
                  };

                  $if(has_bsdf) {
                    // ---- Case A: Primary Specular Chain Landing (d == 2..3 behind MistBox/Water/Glass!) ----
                    const Bool landing_primary =
                        (prim_bounce == 0u) & (depth <= kRestirMaxPrimBounce) & has_rough;
                    $if(landing_primary) {
                      Bool is_rough_diff = false;
                      Float3 diff_albedo = make_float3(0.0f);
                      Float diff_pdf_scale = 0.0f;
                      restir_detect_rough_diffuse(
                          pool, dg.ng, dg.ns, tau_r, is_rough_diff, diff_albedo, diff_pdf_scale);
                      const UInt pflags = kPrimValid |
                                          select(0u, kPrimPureLambert, is_rough_diff) |
                                          kPrimHasRough |
                                          select(0u, kPrimPureRough, is_pure_rough) |
                                          select(0u, kPrimIsCurve, is_curve);
                      const UInt fb = restir_pack_prim_fb(pflags, depth);
                      const Float cum_d = ws.bary_flags_dist.w + hit.t;
                      prim_ng_depth.write(pix, make_float4(dg.ng, cum_d));
                      prim_p_flags.write(pix, make_float4(sp, 0.0f));
                      prim_ns_scale.write(pix, make_float4(dg.ns, diff_pdf_scale));
                      prim_alb.write(pix, make_float4(diff_albedo, 0.0f));
                      prim_beta.write(pix, make_float4(ws.beta_skip_prim.xyz(), 0.0f));
                      prim_wi_bu.write(pix, make_float4(wi, hit.bary.x));
                      prim_ip_bv.write(pix, make_uint4(hit.inst, hit.prim, as<luisa::uint>(hit.bary.y), fb));
                      prim_fb.write(pix, fb);
                      m_pair.write(pix, make_float2(1.0f, 1.0f));

                      if (delayed_di) {
                        emit_di_nee_at_primary(
                            surf_ctx, sd, pool, sp, dg.ng, dg.ns, hit.inst, hit.prim,
                            ws.beta_skip_prim.xyz(), is_rough_diff, is_pure_rough, diff_albedo, diff_pdf_scale,
                            pix, path_seed, pass_id, params, tau_r,
                            delayed_di_rays, delayed_di_fw_pl, delayed_di_geom_pl,
                            counters, 4u, di_cap);
                      }

                      ws.bounce_flags_pad.z = depth; // prim_bounce = depth
                    }
                    $else {
                      // ---- Case B: Standard Indirect GI Bounce ----
                      Bool is_pure_lambert = false;
                      Float3 lambert_albedo = make_float3(0.0f);
                      restir_detect_pure_lambert(pool, dg.ng, dg.ns, is_pure_lambert, lambert_albedo);

                      const Bool trigger_surf_rc =
                          (prim_bounce > 0u) & (depth == prim_bounce + 1u) &
                          (rc_bounce == 0u) & shift::reconnect_surface(
                              prev_is_rough, has_rough, is_curve, hit.t, abs(dot(dg.ng, wi)), d_min);
                      const Float cos_kx = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                      const Float q0_xk = shift::area_pdf(ws.ray_o_pdf.w, cos_kx, max(hit.t * hit.t, 1.0e-20f));

                      // Light-Tree / Fast-proxy M_gi pre-shadow RIS + 1 exact BSDF eval
                      const Bool use_multi_nee =
                          (m_gi_cands > 1u) & ((rc_bounce > 0u) | trigger_surf_rc);
                      const UInt n_cands = select(1u, m_gi_cands, use_multi_nee);
                      UInt nee_rng = samplers::pcg::mix(path_seed ^ (depth * 0x9e3779b9u), 71u);
                      Float nee_wsum = 0.0f;
                      Float best_q = 0.0f;
                      Float best_unif_pdf_s = 0.0f;
                      Var<BidirLightLiSample> best_li{};
                      best_li.valid = false;

                      $if(!use_multi_nee) {
                        const Float u_l = restir_rand_nee_light(path_seed, depth);
                        const Float2 u_2d = restir_rand_nee_2d(path_seed, depth);
                        Float unif_ps = 0.0f;
                        Var<BidirLightLiSample> li{};
                        if (use_lt) {
                          const auto sel = lt_callables->surface_sample(u_l, sp, dg.ns, 0.0f, !is_pure_lambert);
                          li = bidir_light_sample_li_selected(scene, light_meta, params, sp, sel, u_2d, unif_ps);
                        } else {
                          li = bidir_light_sample_li(scene, light_meta, params, sp, u_l, u_2d);
                          unif_ps = li.pdf_solid;
                        }
                        $if(li.valid & (li.pdf_solid > 0.0f)) {
                          best_li = li;
                          best_unif_pdf_s = unif_ps;
                          best_q = 1.0f;
                          nee_wsum = 1.0f;
                        };
                      }
                      $else {
                        UInt mi = 0u;
                        $while(mi < n_cands) {
                          const Float u_l = restir_next_u(nee_rng);
                          const Float2 u_2d = make_float2(restir_next_u(nee_rng), restir_next_u(nee_rng));
                          Float unif_ps = 0.0f;
                          Var<BidirLightLiSample> li{};
                          if (use_lt) {
                            const auto sel = lt_callables->surface_sample(u_l, sp, dg.ns, 0.0f, !is_pure_lambert);
                            li = bidir_light_sample_li_selected(scene, light_meta, params, sp, sel, u_2d, unif_ps);
                          } else {
                            li = bidir_light_sample_li(scene, light_meta, params, sp, u_l, u_2d);
                            unif_ps = li.pdf_solid;
                          }
                          $if(li.valid & (li.pdf_solid > 0.0f)) {
                            const Float ndl = dot(dg.ns, li.wi);
                            const Float cos_p = select(max(ndl, 0.05f), max(ndl, 0.0f), is_pure_lambert);
                            const Float q = cos_p * restir_target_pdf(li.Le) / max(li.pdf_solid, 1.0e-20f);
                            $if(q > 0.0f) {
                              $if(stream_candidate(nee_wsum, q, nee_rng)) {
                                best_li = li;
                                best_unif_pdf_s = unif_ps;
                                best_q = q;
                              };
                            };
                          };
                          mi += 1u;
                        };
                      };

                      $if(best_li.valid & (best_q > 0.0f)) {
                        const Float W_nee = select(
                            1.0f,
                            (nee_wsum / cast<float>(n_cands)) / max(best_q, 1.0e-20f),
                            use_multi_nee);
                        const Float unif_p = max(best_unif_pdf_s, 1.0e-20f);
                        Float3 f_r = make_float3(0.0f);
                        Float pdf_r = 0.0f;
                        Float3 f_s = make_float3(0.0f);
                        Float pdf_s = 0.0f;
                        $if(is_pure_lambert) {
                          const Float cos_o = max(dot(dg.ns, best_li.wi), 0.0f);
                          f_r = lambert_albedo * (kInvPi * cos_o);
                          pdf_r = cos_o * kInvPi;
                        }
                        $else {
                          const auto ev_b = partitioned_bsdf::evaluate_both(
                              surf_ctx, sd, pool, best_li.wi, tau_r);
                          f_r = ev_b.f_rough;
                          pdf_r = ev_b.pdf_rough;
                          f_s = ev_b.f_smooth;
                          pdf_s = ev_b.pdf_smooth;
                        };
                        const Float mis_r = select(
                            unif_p / max(unif_p + pdf_r, 1.0e-20f),
                            1.0f, best_li.is_delta);
                        const Float mis_s = select(
                            unif_p / max(unif_p + pdf_s, 1.0e-20f),
                            1.0f, best_li.is_delta);
                        const Float3 beta_v = ws.beta_skip_prim.xyz();
                        const Float3 F_r = sanitize_radiance(
                            beta_v * f_r * (best_li.Le * mis_r * W_nee / best_li.pdf_solid));
                        const Float3 F_s = sanitize_radiance(
                            beta_v * f_s * (best_li.Le * mis_s * W_nee / best_li.pdf_solid));
                        const Bool ok_r = !is_black(F_r);
                        const Bool ok_s = !is_black(F_s);

                        $if(ok_r | ok_s) {
                          Float3 sr_ro = offset_ray_origin_dir(sp, dg.ng, best_li.wi);
                          Float3 sr_rd = best_li.wi;
                          Float sr_tmax = kInfDist;
                          $if(!best_li.is_infinite) {
                            const auto ray = shift::offset_segment(
                                sp, dg.ng, best_li.light_p, best_li.light_ng, !best_li.is_delta);
                            sr_ro = ray.origin;
                            sr_rd = ray.direction;
                            sr_tmax = ray.maximum;
                          };
                          Var<RestirShadowRayGpu> sr{};
                          sr.origin_tmax = make_float4(sr_ro, sr_tmax);
                          sr.dir_pix = make_float4(sr_rd, as<float>(pix));
                          sr.skip = make_uint4(hit.inst, hit.prim, best_li.shadow_inst, best_li.shadow_prim);

                          $if(ws.bounce_flags_pad.x > 0u) {
                            Var<RestirDeepNeePayloadGpu> pl{};
                            const Float3 unit_L = sanitize_radiance(
                                (f_r * mis_r + f_s * mis_s) *
                                (best_li.Le * W_nee / best_li.pdf_solid));
                            const Float3 lt = sanitize_radiance(
                                ws.beta_after_rc_seed.xyz() * unit_L / max(ws.rc_p_q0.w, 1.0e-20f));
                            pl.F0_pdf = make_float4(sanitize_radiance(F_r + F_s), 0.0f);
                            pl.L_tail_mode = make_float4(lt, as<float>(kInitNeeToGiSum));
                            pl.wo_seed = make_float4(0.0f);
                            const UInt nslot = counters.atomic(3u).fetch_add(1u);
                            $if(nslot < deep_cap) {
                              deep_nee_rays.write(nslot, sr);
                              deep_nee_payloads.write(nslot, pl);
                            };
                          }
                          $elif(trigger_surf_rc) {
                            $if(ok_r) {
                              Var<RestirDeepNeePayloadGpu> pl{};
                              $if(is_pure_lambert) {
                                const Float3 lt = sanitize_radiance(
                                    (f_r * mis_r * best_li.Le * W_nee) /
                                    max(q0_xk * best_li.pdf_solid, 1.0e-20f));
                                pl.F0_pdf = make_float4(F_r, 0.0f);
                                pl.L_tail_mode = make_float4(lt, as<float>(kInitNeeToGiSum));
                                pl.wo_seed = make_float4(0.0f);
                              }
                              $else {
                                const Float3 lt = sanitize_radiance(
                                    (best_li.Le * W_nee) / max(q0_xk * best_li.pdf_solid, 1.0e-20f));
                                pl.F0_pdf = make_float4(F_r, unif_p);
                                pl.L_tail_mode = make_float4(
                                    lt, as<float>(kInitNeeToX2Nee |
                                                  ((1u | select(0u, 2u, best_li.is_delta)) << 4u)));
                                pl.wo_seed = make_float4(best_li.wi, 0.0f);
                              };
                              const UInt nslot = counters.atomic(3u).fetch_add(1u);
                              $if(nslot < deep_cap) {
                                deep_nee_rays.write(nslot, sr);
                                deep_nee_payloads.write(nslot, pl);
                              };
                            };
                            $if(ok_s) {
                              Var<RestirDeepNeePayloadGpu> pl{};
                              pl.F0_pdf = make_float4(F_s, 0.0f);
                              pl.L_tail_mode = make_float4(
                                  make_float3(0.0f),
                                  as<float>(kInitNeeToGiRes | (kRcFlagTargetIsNee << 4u)));
                              pl.wo_seed = make_float4(
                                  make_float3(0.0f),
                                  as<float>(restir_pack_meta(kRcPureReplay, 0u, depth)));
                              const UInt nslot = counters.atomic(2u).fetch_add(1u);
                              $if(nslot < pixel_count) {
                                smooth_nee_rays.write(nslot, sr);
                                smooth_nee_payloads.write(nslot, pl);
                              };
                            };
                          }
                          $else {
                            $if(prim_bounce == 0u) {
                              // Still in primary specular chain -> goes straight to direct_emit!
                              Var<RestirDeepNeePayloadGpu> pl{};
                              pl.F0_pdf = make_float4(sanitize_radiance(F_r + F_s), 0.0f);
                              pl.L_tail_mode = make_float4(
                                  make_float3(0.0f), as<float>(kInitNeeToDirectEmit));
                              pl.wo_seed = make_float4(0.0f);
                              const UInt nslot = counters.atomic(3u).fetch_add(1u);
                              $if(nslot < deep_cap) {
                                deep_nee_rays.write(nslot, sr);
                                deep_nee_payloads.write(nslot, pl);
                              };
                            }
                            $else {
                              Var<RestirDeepNeePayloadGpu> pl{};
                              pl.F0_pdf = make_float4(sanitize_radiance(F_r + F_s), 0.0f);
                              pl.L_tail_mode = make_float4(
                                  make_float3(0.0f),
                                  as<float>(kInitNeeToGiRes | (kRcFlagTargetIsNee << 4u)));
                              pl.wo_seed = make_float4(
                                  make_float3(0.0f),
                                  as<float>(restir_pack_meta(kRcPureReplay, 0u, depth)));
                              const UInt nslot = counters.atomic(2u).fetch_add(1u);
                              $if(nslot < pixel_count) {
                                smooth_nee_rays.write(nslot, sr);
                                smooth_nee_payloads.write(nslot, pl);
                              };
                            };
                          };
                        };
                      };

                      // Record rc_meta ONCE deterministically when trigger_surf_rc fires!
                      $if(trigger_surf_rc) {
                        Var<RestirRcMetaGpu> rm{};
                        rm.rc_p_inst = make_float4(sp, as<float>(hit.inst));
                        rm.rc_ng_prim = make_float4(dg.ng, as<float>(hit.prim));
                        rm.rc_wo_meta = make_float4(
                            make_float3(0.0f),
                            as<float>(restir_pack_meta(kRcDirectSurface, depth, 0u)));
                        rm.bary_flags_seed = make_float4(
                            hit.bary, as<float>(select(0u, kRcFlagX2Lambert, is_pure_lambert)),
                            as<float>(path_seed | 1u));
                        rc_meta.write(pix, rm);
                        rc_meta_valid.write(pix, 1u);
                      };
                    };

                    // ---- BSDF continuation (shared by Case A and Case B!) ----
                    const auto bs = partitioned_bsdf::sample(
                        surf_ctx, sd, pool, restir_rand_bsdf(path_seed, depth), tau_r);
                    $if(bs.valid & !bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                      // Use live bounce_flags_pad values: landing_primary may update prim_bounce above.
                      const UInt cur_prim_bounce = ws.bounce_flags_pad.z;
                      const UInt cur_rc_bounce = ws.bounce_flags_pad.x;
                      const Bool trigger_surf_rc_cont =
                          !landing_primary & (cur_prim_bounce > 0u) &
                          (depth == cur_prim_bounce + 1u) & (cur_rc_bounce == 0u) &
                          shift::reconnect_surface(prev_is_rough, has_rough, is_curve,
                                                   hit.t, abs(dot(dg.ng, wi)), d_min) & bs.is_rough;

                      Float3 nb = sanitize_radiance(ws.beta_skip_prim.xyz() * bs.weight);
                      Float3 nb_after = ws.beta_after_rc_seed.xyz();
                      UInt next_rc_bounce = cur_rc_bounce;
                      UInt next_rc_flags = as<luisa::uint>(ws.bary_flags_dist.z);
                      Float3 next_rc_p = ws.rc_p_q0.xyz();
                      Float3 next_rc_ng = ws.rc_ng_inst.xyz();
                      Float3 next_rc_wo = ws.rc_wo_prim.xyz();
                      Float2 next_rc_bary = ws.bary_flags_dist.xy();
                      UInt next_rc_inst = as<luisa::uint>(ws.rc_ng_inst.w);
                      UInt next_rc_prim = as<luisa::uint>(ws.rc_wo_prim.w);
                      Float next_rc_q0p = ws.rc_p_q0.w;

                      $if(trigger_surf_rc_cont) {
                        Bool is_pl = false;
                        Float3 pl_alb = make_float3(0.0f);
                        restir_detect_pure_lambert(pool, dg.ng, dg.ns, is_pl, pl_alb);
                        const Float cos_kx = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                        const Float q0_xk = shift::area_pdf(ws.ray_o_pdf.w, cos_kx, max(hit.t * hit.t, 1.0e-20f));
                        next_rc_bounce = depth;
                        next_rc_p = sp;
                        next_rc_ng = dg.ng;
                        next_rc_wo = bs.wo;
                        next_rc_bary = hit.bary;
                        next_rc_inst = hit.inst;
                        next_rc_prim = hit.prim;
                        next_rc_q0p = q0_xk * bs.pdf_w;
                        auto rm = rc_meta.read(pix);
                        rm.rc_wo_meta = make_float4(bs.wo, rm.rc_wo_meta.w);
                        rc_meta.write(pix, rm);
                        $if(is_pl) {
                          next_rc_flags = kRcFlagX2Lambert;
                          nb_after = bs.f_cos;
                        }
                        $else {
                          next_rc_flags = 0u;
                          nb_after = make_float3(1.0f);
                        };
                      }
                      $elif(cur_rc_bounce > 0u) {
                        nb_after = sanitize_radiance(nb_after * bs.weight);
                      };

                      Bool alive = !is_black(nb);
                      $if(alive & (depth >= 3u) & (cur_prim_bounce > 0u)) {
                        const Float q_rr = clamp(max(nb.x, max(nb.y, nb.z)), 0.1f, 0.95f);
                        $if(restir_rand_rr(path_seed, depth) < q_rr) {
                          nb = nb / q_rr;
                          $if(next_rc_bounce > 0u) {
                            nb_after = nb_after / q_rr;
                          };
                        }
                        $else {
                          alive = false;
                        };
                      };

                      $if(alive) {
                        const Float3 no = offset_ray_origin_dir(sp, dg.ng, bs.wo);
                        ws.ray_o_pdf = make_float4(no, bs.pdf_w);
                        ws.ray_d_skip_inst = make_float4(bs.wo, as<float>(hit.inst));
                        ws.beta_skip_prim = make_float4(nb, as<float>(hit.prim));
                        ws.beta_after_rc_seed = make_float4(nb_after, ws.beta_after_rc_seed.w);
                        ws.rc_p_q0 = make_float4(next_rc_p, next_rc_q0p);
                        ws.rc_ng_inst = make_float4(next_rc_ng, as<float>(next_rc_inst));
                        ws.rc_wo_prim = make_float4(next_rc_wo, as<float>(next_rc_prim));
                        ws.bary_flags_dist = make_float4(
                            next_rc_bary, as<float>(next_rc_flags), ws.bary_flags_dist.w + hit.t);
                        ws.bounce_flags_pad = make_uint4(
                            next_rc_bounce,
                            select(0u, kWalkPrevDelta, bs.is_delta) |
                                select(0u, kWalkPrevRough, bs.is_rough),
                            cur_prim_bounce, 0u);
                        walks.write(pix, ws);

                        const UInt oslot = counters.atomic(out_off).fetch_add(1u);
                        $if(oslot < pixel_count) {
                          active_out.write(oslot, pix);
                          Var<WfTraceRayGpu> tr{};
                          tr.origin = no;
                          tr.t_max = kInfDist;
                          tr.dir = bs.wo;
                          tr.skip_inst = hit.inst;
                          tr.skip_prim = hit.prim;
                          trace_rays.write(oslot, tr);
                        };
                      };
                    };
                  };
                };
              });
        };
        tid += dispatch_size_x();
      };
    };
    k.function()->set_name("restir_pt_init_indirect");
    indirect = scene->device.compile(k, opt);
  }
}

} // namespace psycles::render::detail::restir_pt
