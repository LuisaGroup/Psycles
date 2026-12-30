#pragma once

#include "../bidir/residency.h"
#include "../../../schedule/coro/coro_transitions.h"
#include "../bidir/traversal.h"
#include "../bidir/wavefront.h"
#include "shift.h"

namespace psycles::render::detail::ris {

struct RestirShiftKernels {
  // Lambertian spatial shifts and visibility.
  // Also records non-Lambertian pixels into nonlamb_queue if any exist.
  std::optional<bidir::ResidencyProgram1D<
      Buffer<luisa::float4>, // prim_ng_depth
      Buffer<RestirPrefixGpu>, // prim_prefix
      Buffer<luisa::float4>, // prim_ns_scale
      Buffer<luisa::float4>, // prim_alb
      Buffer<luisa::uint4>,  // prim_ip_bv
      Buffer<luisa::float4>, // di_fw
      Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, // gi_fw
      Buffer<RestirGiGeomGpu>,
      Buffer<luisa::float2>, // m_pair (di_M, gi_M)
      Buffer<luisa::uint>,   // prim_fb (pure uint flags|bounce, zero denormal bitcast!)
      Buffer<luisa::float4>, // shift_di
      Buffer<luisa::float4>, // shift_gi
      Buffer<RestirRcVisItemGpu>,
      Buffer<luisa::uint>,   // x2_svm_queue
      Buffer<luisa::uint>,   // nonlamb_queue
      Buffer<luisa::uint>,   // counters: [0]=vis_cnt, [1]=x2_cnt, [2]=nonlamb_cnt
      std::uint32_t,         // vis_cap
      RenderKernelParameters,
      std::uint32_t,         // w
      std::uint32_t,         // h
      RestirSpatialOffsetsGpu,
      float,                 // d_min
      std::uint32_t,         // w_mul
      std::uint32_t>> spatial_shift_lambert_k;

  // Both temporal directions and non-Lambertian spatial shifts use this pass.
  std::optional<bidir::ResidencyProgram1D<
      Buffer<RestirRcVisItemGpu>,
      Buffer<luisa::uint>,
      std::uint32_t,
      std::uint32_t,
      std::uint32_t,
      Buffer<luisa::uint>,
      Buffer<RestirDiGeomGpu>,
      Buffer<RestirGiGeomGpu>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<RestirPrefixGpu>,
      std::uint32_t, RenderKernelParameters,
      std::uint32_t>> trace_rc_vis_k;

  // Compacted pure-CUDA SVM evaluation at non-Lambertian reconnection vertex x_k
  // (evaluates BOTH BSDF continuation branch AND d==k NEE branch in a single SVM pass!).
  std::optional<bidir::ResidencyProgram1D<
      Buffer<RestirRcVisItemGpu>,
      Buffer<luisa::uint>,
      Buffer<luisa::uint>,
      std::uint32_t,
      std::uint32_t,
      Buffer<RestirGiGeomGpu>,
      Buffer<RestirX2NeeGpu>,
      Buffer<luisa::float4>,
      RenderKernelParameters,
      float,
      std::uint32_t>> eval_x2_svm_k;
};

inline void restir_compile_shift_kernels(
    const std::shared_ptr<SceneData> &scene,
    CameraProjection proj,
    const bidir::BidirLightMeta &light_meta,
    bool is_cpu,
    bool has_non_lambertian,
    const PathKernelExecutorConfig &exec_cfg,
    const ShaderOption &opt,
    RestirShiftKernels &out,
    bidir::BidirSurfaceContextOptions surf_opts = {}) {
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;
  const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);

  const auto visibility_domain = scene->has_transparent_shadow_materials
                                     ? bidir::ResidencyDomain::rays_and_shading
                                     : bidir::ResidencyDomain::rays_only;
  // Lambertian shifts can evaluate the new shadow edge immediately.
  if (!out.spatial_shift_lambert_k) {
    out.spatial_shift_lambert_k.emplace().compile(
        scene, exec_cfg, visibility_domain,
        "restir_pt_spatial_shift_lambert", block_sz,
        [scene, light_meta, has_non_lambertian, allow_signed, surf_opts](
            PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
          return [scene, light_meta = light_meta.with_residency(residency),
                  has_non_lambertian, allow_signed, surf_opts, cuts, residency](
              BufferFloat4 prim_ng_depth,
            BufferVar<RestirPrefixGpu> prim_prefix,
            BufferFloat4 prim_ns_scale,
            BufferFloat4 prim_alb,
            BufferUInt4 prim_ip_bv,
            BufferFloat4 di_fw,
            BufferVar<RestirDiGeomGpu> di_geom,
            BufferFloat4 gi_fw,
            BufferVar<RestirGiGeomGpu> gi_geom,
            BufferFloat2 m_pair,
            BufferUInt prim_fb,
            BufferFloat4 shift_di,
            BufferFloat4 shift_gi,
            BufferVar<RestirRcVisItemGpu> rc_vis_items,
            BufferUInt x2_svm_queue,
            BufferUInt nonlamb_queue,
            BufferUInt counters,
            UInt vis_cap,
            Var<RenderKernelParameters> params,
            UInt w,
            UInt h,
            Var<RestirSpatialOffsetsGpu> off,
            Float d_min,
            UInt w_mul,
            UInt w_shift) noexcept {
      const UInt pix = dispatch_x();
      const UInt pixel_count = w * h;
      $if(pix < pixel_count) {
        const UInt slot_base = pix * off.k_count;
        const UInt fb_dst = prim_fb.read(pix);
        const UInt fl_dst = restir_prim_flags(fb_dst);
        (void)m_pair;

        $if(((fl_dst & kPrimValid) == 0u) | ((fl_dst & kPrimHasRough) == 0u)) {
          UInt zi = 0u;
          $while(zi < off.k_count) {
            shift_di.write(slot_base + zi, make_float4(0.0f));
            shift_gi.write(slot_base + zi, make_float4(0.0f));
            zi += 1u;
          };
        }
        $elif((fl_dst & kPrimPureLambert) == 0u) {
          // Non-Lambertian rough surface -> enqueue for wavefront SVM prep + vis.
          UInt zi = 0u;
          $while(zi < off.k_count) {
            shift_di.write(slot_base + zi, make_float4(0.0f));
            shift_gi.write(slot_base + zi, make_float4(0.0f));
            zi += 1u;
          };
          if (has_non_lambertian) {
            const UInt nslot = counters.atomic(2u).fetch_add(1u);
            $if(nslot < pixel_count) {
              nonlamb_queue.write(nslot, pix);
            };
          }
        }
        $else {
          // Pure Lambertian rough partition: ZERO SVM, ZERO global atomics, direct hardware RT!
          const UInt py = psycles::core::device::fast_div_u32(pix, w_mul, w_shift);
          const UInt px = pix - py * w;
          const Float4 ng_d_dst = prim_ng_depth.read(pix);
          const auto prefix = prim_prefix.read(pix);
          const Float3 y_p = prefix.position_beta_x.xyz();
          const Float4 ns_sc = prim_ns_scale.read(pix);
          const Float3 y_ns = ns_sc.xyz();
          const Float pdf_sc = ns_sc.w;
          const Float3 y_alb = prim_alb.read(pix).xyz();
          const Float3 y_beta = restir_throughput(prefix);
          const UInt4 ip_dst = prim_ip_bv.read(pix);

          UInt ki = 0u;
          $while(ki < off.k_count) {
            maybe_suspend(cuts, "restir_lambert_nbr_step");
            Float4 out_di = make_float4(0.0f);
            Float4 out_gi = make_float4(0.0f);
            Bool in_b = false;
            UInt nbr = 0u;
            restir_xor_pair_pixel(px, py, w, h, off, ki, in_b, nbr);
            $if(in_b) {
              const UInt fb_src = prim_fb.read(nbr);
              const Float4 ng_d_src = prim_ng_depth.read(nbr);
              $if(restir_primary_similar_soa(ng_d_dst, fb_dst, ng_d_src, fb_src)) {
                // 1. DI shift + immediate hardware RT visibility!
                const Float4 sdi_fw = di_fw.read(nbr);
                $if(restir_target_pdf(sdi_fw.xyz(), allow_signed) > 0.0f) {
                  const auto sdi_g = di_geom.read(nbr);
                  const Float3 dir_y = restir_di_target_dir(y_p, sdi_g);
                  const Float cos_o = max(dot(y_ns, dir_y), 0.0f);
                  const Float diff_scale = bidir::bidir_diffuse_light_scale(
                      *scene, sdi_g.flags_pad.z,
                      select(UInt{bidir::kInvalidId}, sdi_g.flags_pad.w,
                             ((sdi_g.flags_pad.x & kRcFlagIsNee) != 0u) |
                                 (sdi_g.flags_pad.y != bidir::kInvalidId)));
                  const Float3 f_r = y_alb * (kInvPi * cos_o * diff_scale);
                  const Float pdf_r = pdf_sc * (kInvPi * cos_o);
                  Bool v_ok = false;
                  Float3 A_val = make_float3(0.0f);
                  Float3 ro = make_float3(0.0f);
                  Float3 rd = make_float3(0.0f, 0.0f, 1.0f);
                  Float rtmax = 0.0f;
                  shifted_prefix<RestirDiGeomGpu>(
                      scene, light_meta,
                      y_p, ng_d_dst.xyz(), y_beta, f_r, pdf_r, sdi_g, 0.0f,
                      v_ok, A_val, ro, rd, rtmax,
                      bidir::bidir_instance_source_object(scene, ip_dst.x));
                  $if(v_ok) {
                    Float3 tr = make_float3(1.0f);
                    $if(rtmax > 0.0f) {
                      const auto ray = make_ray(ro, rd, 0.0f, rtmax);
                      tr = restir_shift_transmittance(
                          scene, params, ray, ip_dst.x, ip_dst.y,
                          as<luisa::uint>(sdi_g.rc_ng_inst.w), as<luisa::uint>(sdi_g.L_tail_prim.w),
                          restir_lambert_reconnection_visibility(sdi_g.flags_pad.x),
                          (sdi_g.flags_pad.x & kRcFlagIsNee) != 0u,
                          [&] { return prefix.history; }, residency);
                    };
                    $if(!bidir::is_black(tr)) {
                      const Float3 F_sh = bidir::sanitize_radiance(
                          A_val * sdi_g.L_tail_prim.xyz() * tr, allow_signed);
                      $if(!bidir::is_zero_radiance(F_sh, allow_signed)) {
                        out_di = make_float4(F_sh, 1.0f);
                      };
                    };
                  };
                };

                // 2. GI Direct-RC shift + immediate hardware RT visibility!
                const Float4 sgi_fw = gi_fw.read(nbr);
                $if(restir_target_pdf(sgi_fw.xyz(), allow_signed) > 0.0f) {
                  const auto sgi_g = gi_geom.read(nbr);
                  const UInt rc_type = restir_meta_type(as<luisa::uint>(sgi_g.L_tail_meta.w));
                  const Bool is_direct_rc = (rc_type == kRcDirectLight) | (rc_type == kRcDirectSurface);
                  const auto limits =
                      bidir::bidir_state_limits(params, surf_opts.surface_reflection_limit);
                  const Bool y_is_cam_primary = (restir_prim_bounce(fb_dst) == 1u);
                  const Bool refl_lim_ok =
                      (limits.surface_reflection_limit == 0u)
                          ? Bool{true}
                          : Bool{1u < limits.surface_reflection_limit};
                  const Bool diff_surf_allowed =
                      (rc_type != kRcDirectSurface) | !y_is_cam_primary |
                      ((1u < limits.maximum) & (1u < limits.maximum_diffuse) & refl_lim_ok);
                  $if(is_direct_rc & diff_surf_allowed) {
                    const Float3 dir_y = restir_rc_target_dir(y_p, sgi_g);
                    const Float cos_o = max(dot(y_ns, dir_y), 0.0f);
                    const Float3 f_r = y_alb * (kInvPi * cos_o);
                    const Float pdf_r = pdf_sc * (kInvPi * cos_o);
                    Bool v_ok = false;
                    Float3 A_val = make_float3(0.0f);
                    Float3 ro = make_float3(0.0f);
                    Float3 rd = make_float3(0.0f, 0.0f, 1.0f);
                    Float rtmax = 0.0f;
                    shifted_prefix<RestirGiGeomGpu>(
                        scene, light_meta,
                        y_p, ng_d_dst.xyz(), y_beta, f_r, pdf_r, sgi_g, d_min,
                        v_ok, A_val, ro, rd, rtmax);
                    $if(v_ok) {
                      Bool vis = true;
                      $if(rtmax > 0.0f) {
                        const auto ray = make_ray(ro, rd, 0.0f, rtmax);
                        vis = restir_traverse_any_visible(
                            scene, ray, ip_dst.x, ip_dst.y,
                            as<luisa::uint>(sgi_g.rc_ng_inst.w), as<luisa::uint>(sgi_g.rc_wo_prim.w),
                            restir_lambert_reconnection_visibility(as<luisa::uint>(sgi_g.bary_flags_seed.z)),
                            residency);
                      };
                      $if(vis) {
                        const Bool is_lamb_x2 = (as<luisa::uint>(sgi_g.bary_flags_seed.z) & kRcFlagX2Lambert) != 0u;
                        $if((rc_type == kRcDirectLight) | is_lamb_x2) {
                          const Float3 F_sh = bidir::sanitize_radiance(A_val * sgi_g.L_tail_meta.xyz(), allow_signed);
                          $if(!bidir::is_zero_radiance(F_sh, allow_signed)) {
                            out_gi = make_float4(F_sh, 1.0f);
                          };
                        }
                        $else {
                          // Visible non-Lambertian x2 -> store top-down in rc_vis_items (zero overlap with 0..vis_cnt)!
                          // meta.x holds reconnection vis_mask; eval_x2_svm_k reads 30-bit src_pix via meta.w
                          // and fetches x2 rc_ng_inst.w / rc_wo_prim.w directly from gi_geom_src[src_pix].
                          const UInt qslot = counters.atomic(1u).fetch_add(1u);
                          $if(qslot < vis_cap) {
                            const UInt vidx = vis_cap - 1u - qslot;
                            Var<RestirRcVisItemGpu> vi{};
                            vi.origin_tmax = make_float4(0.0f); // t_max = 0: already visibility-tested
                            vi.dir_skip_inst0 = make_float4(rd, 0.0f);
                            vi.A_val_skip_prim0 = make_float4(A_val, 0.0f);
                            vi.meta = make_uint4(
                                restir_lambert_reconnection_visibility(
                                    as<luisa::uint>(sgi_g.bary_flags_seed.z)),
                                as<luisa::uint>(pdf_r), slot_base + ki,
                                restir_vis_pack_src_mode(nbr, kVisModeGiX2Svm));
                            rc_vis_items.write(vidx, vi);
                            x2_svm_queue.write(qslot, vidx);
                          };
                        };
                      };
                    };
                  };
                };
              };
            };
            shift_di.write(slot_base + ki, out_di);
            shift_gi.write(slot_base + ki, out_gi);
            ki += 1u;
          };
        };
      };
          };
        },
    65536u, opt);
  }

  if (!out.trace_rc_vis_k) {
    out.trace_rc_vis_k.emplace().compile(
        scene, exec_cfg, visibility_domain,
        "restir_pt_trace_rc_vis", block_sz,
        [scene, allow_signed](PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
          return [scene, allow_signed, cuts, residency](
              BufferVar<RestirRcVisItemGpu> items,
              BufferUInt counters,
              UInt in_cnt_off,
              UInt x2_cnt_off,
              UInt max_items,
              BufferUInt x2_queue,
              BufferVar<RestirDiGeomGpu> di_geom_src,
              BufferVar<RestirGiGeomGpu> gi_geom_src,
              BufferFloat4 shift_di_out,
              BufferFloat4 shift_gi_out,
              BufferVar<RestirPrefixGpu> dst_prefix,
              UInt slots_per_pixel,
              Var<RenderKernelParameters> params,
              UInt grid_stride) noexcept {
      const UInt n = min(counters.read(in_cnt_off), max_items);
      UInt tid = dispatch_x();
      $while(tid < n) {
        maybe_suspend(cuts, "restir_rc_vis_step");
        const auto it = items.read(tid);
        const UInt src_pix = restir_vis_src_pix(it.meta.w);
        const UInt vis_mode = restir_vis_mode(it.meta.w);
        const Bool is_di = vis_mode == kVisModeDiDirect;
        const auto src_di = di_geom_src.read(src_pix);
        const auto src_gi = gi_geom_src.read(src_pix);
        Float3 tr = make_float3(1.0f);
        $if(it.origin_tmax.w > 0.0f) {
          const UInt rc_flags = select(
              as<luisa::uint>(src_gi.bary_flags_seed.z), src_di.flags_pad.x, is_di);
          const UInt skip_inst1 = select(
              as<luisa::uint>(src_gi.rc_ng_inst.w),
              as<luisa::uint>(src_di.rc_ng_inst.w),
              is_di);
          const UInt skip_prim1 = select(
              as<luisa::uint>(src_gi.rc_wo_prim.w),
              as<luisa::uint>(src_di.L_tail_prim.w),
              is_di);
          const UInt seg_vis = select(
              it.meta.x, restir_reconnection_visibility(rc_flags), it.meta.x == 0u);
          const auto ray = make_ray(it.origin_tmax.xyz(), it.dir_skip_inst0.xyz(), 0.0f, it.origin_tmax.w);
          tr = restir_shift_transmittance(
              scene, params, ray, as<luisa::uint>(it.dir_skip_inst0.w),
              as<luisa::uint>(it.A_val_skip_prim0.w), skip_inst1, skip_prim1,
              seg_vis, is_di & ((rc_flags & kRcFlagIsNee) != 0u),
              [&] { return dst_prefix.read(it.meta.z / slots_per_pixel).history; }, residency);
        };
        $if(!bidir::is_black(tr)) {
          $if(is_di) {
            const Float3 F_sh = bidir::sanitize_radiance(it.A_val_skip_prim0.xyz() * src_di.L_tail_prim.xyz() * tr, allow_signed);
            $if(!bidir::is_zero_radiance(F_sh, allow_signed)) {
              shift_di_out.write(it.meta.z, make_float4(F_sh, 1.0f));
            };
          }
          $elif(vis_mode == kVisModeGiDirect) {
            const Float3 F_sh = bidir::sanitize_radiance(it.A_val_skip_prim0.xyz() * src_gi.L_tail_meta.xyz(), allow_signed);
            $if(!bidir::is_zero_radiance(F_sh, allow_signed)) {
              shift_gi_out.write(it.meta.z, make_float4(F_sh, 1.0f));
            };
          }
          $else {
            const UInt slot = counters.atomic(x2_cnt_off).fetch_add(1u);
            $if(slot < max_items) {
              x2_queue.write(slot, tid);
            };
          };
        };
        tid += grid_stride;
      };
          };
        },
    65536u, opt);
  }

  if (has_non_lambertian && !out.eval_x2_svm_k) {
    const auto eval_surf_opts = surf_opts.without_lod_telemetry();
    out.eval_x2_svm_k.emplace().compile(
        scene, exec_cfg, bidir::ResidencyDomain::shading_only,
        "restir_pt_eval_x2_svm", block_sz,
        [scene, proj, eval_surf_opts, allow_signed](
            PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
          return [scene, proj, eval_surf_opts = eval_surf_opts.with_residency(residency),
                  allow_signed, cuts](
              BufferVar<RestirRcVisItemGpu> items,
              BufferUInt x2_queue,
              BufferUInt counters,
              UInt x2_cnt_off,
              UInt max_items,
              BufferVar<RestirGiGeomGpu> gi_geom_src,
              BufferVar<RestirX2NeeGpu> x2_nee_src,
              BufferFloat4 shift_out,
              Var<RenderKernelParameters> params,
              Float tau_r,
              UInt grid_stride) noexcept {
      const UInt n = min(counters.read(x2_cnt_off), max_items);
      UInt qid = dispatch_x();
      $while(qid < n) {
        maybe_suspend(cuts, "restir_x2_svm_step");
        const UInt tid = x2_queue.read(qid);
        const auto it = items.read(tid);
        const UInt src_pix = restir_vis_src_pix(it.meta.w);
        const auto src = gi_geom_src.read(src_pix);
        const auto xn = x2_nee_src.read(src_pix);
        const UInt src_flags = as<luisa::uint>(src.bary_flags_seed.z);
        const UInt xn_flags = as<luisa::uint>(xn.wo_flags.w);
        const Float3 wi_new = -it.dir_skip_inst0.xyz();
        const auto x2_limits = bidir::bidir_state_limits(params, eval_surf_opts.surface_reflection_limit);
        const Float x2_min_pdf = as<float>(it.meta.y);
        bidir::BidirSurfaceEvalInput x2_eval{};
        x2_eval.minimum_bsdf_pdf =
            select(std::numeric_limits<float>::max(), x2_min_pdf, x2_min_pdf > 0.0f);
        bidir::BidirSurfaceContext surf_ctx{scene, params, proj, eval_surf_opts};
        bidir::bidir_with_surface_svm_at(
            scene, surf_ctx, params,
            src.rc_p_pdf.xyz(), as<luisa::uint>(src.rc_ng_inst.w),
            as<luisa::uint>(src.rc_wo_prim.w), src.bary_flags_seed.xy(), wi_new,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              Float3 sum_x2 = make_float3(0.0f);
              $if(!bidir::is_zero_radiance(src.L_tail_meta.xyz(), allow_signed)) {
                const auto ev = partitioned_bsdf::evaluate_partition(
                    surf_ctx, sd, pool, src.rc_wo_prim.xyz(), Bool{true}, tau_r,
                    UInt{shaders::shader_use_mis}, UInt{bidir::kInvalidId}, nullptr, &x2_limits);
                $if(!bidir::is_black(ev.f_cos) & (ev.pdf_w > 0.0f)) {
                  Float mis_w = 1.0f;
                  const Bool next_nee = (src_flags & kRcFlagX2NextNee) != 0u;
                  const Bool next_bsdf_l = (src_flags & kRcFlagX2NextBsdfLight) != 0u;
                  const Bool next_delta_l = (src_flags & kRcFlagX2NextDeltaLight) != 0u;
                  $if(next_nee & !next_delta_l) {
                    mis_w = src.rc_p_pdf.w / max(src.rc_p_pdf.w + ev.pdf_w, 1.0e-20f);
                  }
                  $elif(next_bsdf_l & (src.rc_p_pdf.w > 0.0f)) {
                    mis_w = ev.pdf_w / max(ev.pdf_w + src.rc_p_pdf.w, 1.0e-20f);
                  };
                  sum_x2 += ev.f_cos * (mis_w * src.L_tail_meta.xyz());
                };
              };
              $if((xn_flags & 1u) != 0u) {
                const auto ev_n = partitioned_bsdf::evaluate_partition(
                    surf_ctx, sd, pool, xn.wo_flags.xyz(), Bool{true}, tau_r,
                    UInt{shaders::shader_use_mis}, UInt{bidir::kInvalidId}, nullptr, &x2_limits);
                $if(!bidir::is_black(ev_n.f_cos) & (ev_n.pdf_w > 0.0f)) {
                  const Bool is_delta = (xn_flags & 2u) != 0u;
                  const Float mis_n = select(
                      xn.L_tail_pdf.w / max(xn.L_tail_pdf.w + ev_n.pdf_w, 1.0e-20f),
                      1.0f, is_delta);
                  sum_x2 += ev_n.f_cos * (mis_n * xn.L_tail_pdf.xyz());
                };
              };
              const Float3 F_sh = bidir::sanitize_radiance(it.A_val_skip_prim0.xyz() * sum_x2, allow_signed);
              $if(!bidir::is_zero_radiance(F_sh, allow_signed)) {
                shift_out.write(it.meta.z, make_float4(F_sh, 1.0f));
              };
            },
            x2_eval);
        qid += grid_stride;
      };
          };
        },
    65536u, opt);
  }
}

} // namespace psycles::render::detail::ris
