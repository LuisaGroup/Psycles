#pragma once

#include "../../../samplers/pcg.h"
#include "../../../schedule/coro/coro_transitions.h"
#include "../bidir/residency.h"
#include "shift.h"
#include "../../../sensors/raster_layout.h"

namespace psycles::render::detail::ris {

struct RestirReuseKernels {
  // Compacted SVM shift prep ONLY for non-Lambertian rough primary hits (nonlamb_queue).
  std::optional<bidir::ResidencyProgram1D<
      Buffer<luisa::uint>,   // nonlamb_queue
      Buffer<luisa::float4>, // prim_ng_depth
      Buffer<luisa::float4>, // prim_p_flags
      Buffer<luisa::float4>, // prim_beta
      Buffer<luisa::float4>, // prim_wi_bu
      Buffer<luisa::uint4>,  // prim_ip_bv
      Buffer<luisa::float4>, // di_fw
      Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, // gi_fw
      Buffer<RestirGiGeomGpu>,
      Buffer<luisa::uint>,   // prim_fb
      Buffer<RestirRcVisItemGpu>,
      Buffer<luisa::uint>,   // counters: [0]=vis_cnt, [2]=nonlamb_cnt
      std::uint32_t,         // vis_cap
      RenderKernelParameters,
      std::uint32_t,         // w
      std::uint32_t,         // h
      RestirSpatialOffsetsGpu,
      float,
      float,
      std::uint32_t,         // w_mul
      std::uint32_t,         // w_shift
      std::uint32_t>> spatial_prep_nonlamb_k;

  // Ultra-fast coalesced SoA float4 Pairwise MIS resample for BOTH DI and GI!
  std::optional<Shader1D<
      Buffer<luisa::float4>, // prim_ng_depth
      Buffer<luisa::float4>, // di_fw_in
      Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, // gi_fw_in
      Buffer<RestirGiGeomGpu>,
      Buffer<RestirX2NeeGpu>,
      Buffer<luisa::float2>, // m_pair_in
      Buffer<luisa::uint>,   // prim_fb
      Buffer<luisa::float4>, // shift_di
      Buffer<luisa::float4>, // shift_gi
      Buffer<luisa::float4>, // di_fw_out
      Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, // gi_fw_out
      Buffer<RestirGiGeomGpu>,
      Buffer<RestirX2NeeGpu>,
      Buffer<luisa::float2>, // m_pair_out
      std::uint32_t,
      std::uint32_t,
      RestirSpatialOffsetsGpu,
      float,
      std::uint32_t,
      std::uint32_t,
      sensors::RasterLayout>> spatial_resample_k;

  std::optional<bidir::ResidencyProgram1D<
      Buffer<luisa::float4>, // prim_ng_depth_dst
      Buffer<luisa::float4>, // prim_p_flags_dst
      Buffer<luisa::float4>, // prim_ns_scale_dst
      Buffer<luisa::float4>, // prim_alb_dst
      Buffer<luisa::float4>, // prim_beta_dst
      Buffer<luisa::float4>, // prim_wi_bu_dst
      Buffer<luisa::uint4>,  // prim_ip_bv_dst
      Buffer<luisa::float4>, // prim_ng_depth_src
      Buffer<luisa::uint>,   // prim_fb_dst
      Buffer<luisa::uint>,   // prim_fb_src
      Buffer<luisa::float4>, // di_fw_src
      Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, // gi_fw_src
      Buffer<RestirGiGeomGpu>,
      Buffer<luisa::float4>, // shift_di
      Buffer<luisa::float4>, // shift_gi
      Buffer<RestirRcVisItemGpu>,
      Buffer<luisa::uint>,
      std::uint32_t,
      std::uint32_t,
      std::uint32_t,
      RenderKernelParameters,
      float,
      float>> temporal_prep_k;

  std::optional<Shader1D<
      Buffer<luisa::float4>, // prim_ng_depth_cur
      Buffer<luisa::float4>, // prim_ng_depth_prev
      Buffer<luisa::float4>, // di_fw_cur
      Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, // di_fw_prev
      Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, // gi_fw_cur
      Buffer<RestirGiGeomGpu>,
      Buffer<luisa::float4>, // gi_fw_prev
      Buffer<RestirGiGeomGpu>,
      Buffer<RestirX2NeeGpu>,
      Buffer<RestirX2NeeGpu>,
      Buffer<luisa::float2>, // m_pair_cur
      Buffer<luisa::float2>, // m_pair_prev
      Buffer<luisa::uint>,   // prim_fb_cur
      Buffer<luisa::uint>,   // prim_fb_prev
      Buffer<luisa::float4>, // shift_di
      Buffer<luisa::float4>, // shift_gi
      Buffer<luisa::float4>, // di_fw_out
      Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, // gi_fw_out
      Buffer<RestirGiGeomGpu>,
      Buffer<RestirX2NeeGpu>,
      Buffer<luisa::float2>, // m_pair_out
      std::uint32_t,
      float,
      std::uint32_t, sensors::RasterLayout>> temporal_merge_k;
};

inline void restir_compile_reuse_kernels(
    const std::shared_ptr<SceneData> &scene,
    CameraProjection proj,
    const bidir::BidirLightMeta &light_meta,
    bool is_cpu,
    bool compile_temporal,
    bool has_non_lambertian,
    const PathKernelExecutorConfig &exec_cfg,
    const ShaderOption &opt,
    RestirReuseKernels &out,
    bidir::BidirSurfaceContextOptions surf_opts = {}) {
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;
  const auto reuse_surf_opts = surf_opts.without_lod_telemetry();
  const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);

  auto emit_nonlamb_pair = [scene, allow_signed](
                              const bidir::BidirLightMeta &light_meta,
                              Float3 y_p,
                              Float3 y_ng,
                              Float3 y_beta,
                              UInt y_inst,
                              UInt y_prim,
                              UInt src_pix,
                              UInt dst_slot,
                              Float4 sdi_fw,
                              const BufferVar<RestirDiGeomGpu> &di_geom,
                              Float4 sgi_fw,
                              const BufferVar<RestirGiGeomGpu> &gi_geom,
                              const std::function<void(Float3, UInt, UInt, Bool, Float3 &, Float &, UInt &)> &eval_dst_rough,
                              BufferVar<RestirRcVisItemGpu> &rc_vis_items,
                              BufferUInt &counters,
                              UInt vis_cap,
                              Float d_min) noexcept {
    $if(restir_target_pdf(sdi_fw.xyz(), allow_signed) > 0.0f) {
      const auto sdi = di_geom.read(src_pix);
      const Float3 dir_y = restir_di_target_dir(y_p, sdi);
      Float3 f_r = make_float3(0.0f);
      Float pdf_r = 0.0f;
      UInt vis_r = 0u;
      eval_dst_rough(
          dir_y, sdi.flags_pad.z,
          select(UInt{bidir::kInvalidId}, sdi.flags_pad.w,
                 ((sdi.flags_pad.x & kRcFlagIsNee) != 0u) |
                     (sdi.flags_pad.y != bidir::kInvalidId)),
          Bool{false}, f_r, pdf_r, vis_r);
      Bool v_ok = false;
      Float3 A_val = make_float3(0.0f);
      Float3 ro = make_float3(0.0f);
      Float3 rd = make_float3(0.0f, 0.0f, 1.0f);
      Float rtmax = 0.0f;
      shifted_prefix<RestirDiGeomGpu>(
          scene, light_meta, y_p, y_ng, y_beta, f_r, pdf_r, sdi, 0.0f,
          v_ok, A_val, ro, rd, rtmax,
          bidir::bidir_instance_source_object(scene, y_inst));
      $if(v_ok) {
        const UInt vslot = counters.atomic(0u).fetch_add(1u);
        $if(vslot < vis_cap) {
          Var<RestirRcVisItemGpu> vi{};
          vi.origin_tmax = make_float4(ro, rtmax);
          vi.dir_skip_inst0 = make_float4(rd, as<float>(y_inst));
          vi.A_val_skip_prim0 = make_float4(A_val, as<float>(y_prim));
          const UInt di_vis = restir_lobe_reconnection_visibility(sdi.flags_pad.x, vis_r);
          vi.meta = make_uint4(di_vis,
                               0u,
                               dst_slot,
                               restir_vis_pack_src_mode(src_pix, kVisModeDiDirect));
          rc_vis_items.write(vslot, vi);
        };
      };
    };

    $if(restir_target_pdf(sgi_fw.xyz(), allow_signed) > 0.0f) {
      const auto sgi = gi_geom.read(src_pix);
      const UInt rc_type = restir_meta_type(as<luisa::uint>(sgi.L_tail_meta.w));
      const Bool is_direct_rc = (rc_type == kRcDirectLight) | (rc_type == kRcDirectSurface);
      $if(is_direct_rc) {
        const Float3 dir_y = restir_rc_target_dir(y_p, sgi);
        Float3 f_r = make_float3(0.0f);
        Float pdf_r = 0.0f;
        UInt vis_r = 0u;
        eval_dst_rough(
            dir_y, UInt{shaders::shader_use_mis}, UInt{kInvalidId},
            rc_type == kRcDirectSurface, f_r, pdf_r, vis_r);
        Bool v_ok = false;
        Float3 A_val = make_float3(0.0f);
        Float3 ro = make_float3(0.0f);
        Float3 rd = make_float3(0.0f, 0.0f, 1.0f);
        Float rtmax = 0.0f;
        shifted_prefix<RestirGiGeomGpu>(
            scene, light_meta, y_p, y_ng, y_beta, f_r, pdf_r, sgi, d_min,
            v_ok, A_val, ro, rd, rtmax);
        $if(v_ok) {
          const UInt vslot = counters.atomic(0u).fetch_add(1u);
          $if(vslot < vis_cap) {
            Var<RestirRcVisItemGpu> vi{};
            vi.origin_tmax = make_float4(ro, rtmax);
            vi.dir_skip_inst0 = make_float4(rd, as<float>(y_inst));
            vi.A_val_skip_prim0 = make_float4(A_val, as<float>(y_prim));
            const Bool is_lamb_x2 = (as<luisa::uint>(sgi.bary_flags_seed.z) & kRcFlagX2Lambert) != 0u;
            const UInt vis_mode = select(kVisModeGiDirect, kVisModeGiX2Svm,
                                         (rc_type == kRcDirectSurface) & !is_lamb_x2);
            const UInt gi_vis = restir_lobe_reconnection_visibility(
                as<luisa::uint>(sgi.bary_flags_seed.z), vis_r);
            vi.meta = make_uint4(gi_vis,
                                 as<luisa::uint>(pdf_r),
                                 dst_slot,
                                 restir_vis_pack_src_mode(src_pix, vis_mode));
            rc_vis_items.write(vslot, vi);
          };
        };
      };
    };
  };

  // 1. Compacted SVM prep ONLY for non-Lambertian rough primary hits
  if (has_non_lambertian && !out.spatial_prep_nonlamb_k) {
    out.spatial_prep_nonlamb_k.emplace().compile(
        scene, exec_cfg, bidir::ResidencyDomain::shading_only,
        "restir_pt_spatial_prep_nonlamb", block_sz,
        [scene, proj, light_meta, emit_nonlamb_pair, reuse_surf_opts](
            PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
          return [scene, proj, light_meta = light_meta.with_residency(residency),
                  emit_nonlamb_pair,
                  reuse_surf_opts = reuse_surf_opts.with_residency(residency), cuts](
              BufferUInt nonlamb_queue,
              BufferFloat4 prim_ng_depth,
              BufferFloat4 prim_p_flags,
              BufferFloat4 prim_beta,
              BufferFloat4 prim_wi_bu,
              BufferUInt4 prim_ip_bv,
              BufferFloat4 di_fw,
              BufferVar<RestirDiGeomGpu> di_geom,
              BufferFloat4 gi_fw,
              BufferVar<RestirGiGeomGpu> gi_geom,
              BufferUInt prim_fb,
              BufferVar<RestirRcVisItemGpu> rc_vis_items,
              BufferUInt counters,
              UInt vis_cap,
              Var<RenderKernelParameters> params,
              UInt w,
              UInt h,
              Var<RestirSpatialOffsetsGpu> off,
              Float tau_r,
              Float d_min,
              UInt w_mul,
              UInt w_shift,
              UInt grid_stride) noexcept {
      const UInt pixel_count = w * h;
      const UInt n = min(counters.read(2u), pixel_count);
      UInt tid = dispatch_x();
      $while(tid < n) {
        maybe_suspend(cuts, "restir_nonlamb_step");
        const UInt pix = nonlamb_queue.read(tid);
        const UInt py = psycles::core::device::fast_div_u32(pix, w_mul, w_shift);
        const UInt px = pix - py * w;
        const Float4 ng_d_dst = prim_ng_depth.read(pix);
        const UInt fb_dst = prim_fb.read(pix);

        // Quick pre-check: skip SVM if no neighbor is similar!
        UInt sim_mask = 0u;
        UInt ki = 0u;
        $while(ki < off.k_count) {
          Bool in_b = false;
          UInt nbr = 0u;
          restir_xor_pair_pixel(px, py, w, h, off, ki, in_b, nbr);
          $if(in_b) {
            const UInt fb_src = prim_fb.read(nbr);
            $if(restir_primary_similar_soa(ng_d_dst, fb_dst, prim_ng_depth.read(nbr), fb_src)) {
              sim_mask |= (1u << ki);
            };
          };
          ki += 1u;
        };

        $if(sim_mask != 0u) {
          const Float3 y_p = prim_p_flags.read(pix).xyz();
          const Float3 y_beta = prim_beta.read(pix).xyz();
          const Float4 wi_bu = prim_wi_bu.read(pix);
          const UInt4 ip_bv = prim_ip_bv.read(pix);
          const Float2 bary = make_float2(wi_bu.w, as<float>(ip_bv.z));
          const UInt slot_base = pix * off.k_count;

          const UInt y_b = restir_prim_bounce(fb_dst);
          const auto cam_hist = bidir::SurfaceHistory::camera(params.max_bounces);
          const auto limits =
              bidir::bidir_state_limits(params, reuse_surf_opts.surface_reflection_limit);
          bidir::BidirSurfaceContext surf_ctx{scene, params, proj, reuse_surf_opts};
          bidir::bidir_with_surface_svm_at(
              scene, surf_ctx, params, y_p, ip_bv.x, ip_bv.y, bary, wi_bu.xyz(),
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &,
                  const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &,
                  Bool) noexcept {
                UInt k2 = 0u;
                $while(k2 < off.k_count) {
                  $if((sim_mask & (1u << k2)) != 0u) {
                    Bool in_b = false;
                    UInt nbr = 0u;
                    restir_xor_pair_pixel(px, py, w, h, off, k2, in_b, nbr);
                    emit_nonlamb_pair(
                        light_meta,
                        y_p, ng_d_dst.xyz(), y_beta, ip_bv.x, ip_bv.y,
                        nbr, slot_base + k2,
                        di_fw.read(nbr), di_geom, gi_fw.read(nbr), gi_geom,
                        [&](Float3 dir_y, UInt l_flags, UInt l_obj, Bool is_rc_surf,
                            Float3 &f_r, Float &pdf_r, UInt &vis_r) noexcept {
                          const Bool apply_lobe = is_rc_surf & (y_b == 1u);
                          const auto ev = partitioned_bsdf::evaluate_partition(
                              surf_ctx, sd, pool, dir_y, Bool{true}, tau_r, l_flags, l_obj,
                              &cam_hist, &limits, apply_lobe);
                          f_r = ev.f_cos;
                          pdf_r = ev.pdf_w;
                          vis_r = ev.traversal_visibility;
                        },
                        rc_vis_items, counters, vis_cap, d_min);
                  };
                  k2 += 1u;
                };
              });
        };
        tid += grid_stride;
      };
          };
        },
    65536u, opt);
  }

  // 2. Ultra-fast coalesced SoA float4 Pairwise MIS Resample (1 cold read per winner!)
  if (!out.spatial_resample_k) {
    Kernel1D k = [block_sz, has_non_lambertian, allow_signed](
                     BufferFloat4 prim_ng_depth,
                     BufferFloat4 di_fw_in,
                     BufferVar<RestirDiGeomGpu> di_geom_in,
                     BufferFloat4 gi_fw_in,
                     BufferVar<RestirGiGeomGpu> gi_geom_in,
                     BufferVar<RestirX2NeeGpu> x2_nee_in,
                     BufferFloat2 m_pair_in,
                     BufferUInt prim_fb,
                     BufferFloat4 shift_di,
                     BufferFloat4 shift_gi,
                     BufferFloat4 di_fw_out,
                     BufferVar<RestirDiGeomGpu> di_geom_out,
                     BufferFloat4 gi_fw_out,
                     BufferVar<RestirGiGeomGpu> gi_geom_out,
                     BufferVar<RestirX2NeeGpu> x2_nee_out,
                     BufferFloat2 m_pair_out,
                     UInt w,
                     UInt h,
                     Var<RestirSpatialOffsetsGpu> off,
                     Float m_cap,
                     UInt round_seed,
                     UInt copy_geom,
                     Var<sensors::RasterLayout> layout) noexcept {
      set_block_size(block_sz);
      const UInt pix = dispatch_x();
      const UInt pixel_count = w * h;
      $if(pix < pixel_count) {
        const Float2 mp_q = m_pair_in.read(pix);
        const UInt fb_q = prim_fb.read(pix);
        const UInt fl_q = restir_prim_flags(fb_q);
        const Float4 di_q = di_fw_in.read(pix);
        const Float4 gi_q = gi_fw_in.read(pix);

        $if((fl_q & kPrimValid) == 0u) {
          di_fw_out.write(pix, di_q);
          gi_fw_out.write(pix, gi_q);
          m_pair_out.write(pix, mp_q);
        }
        $else {
          const UInt py = core::device::fast_div_u32(
              pix, layout.window_width_div_mul, layout.window_width_div_shift);
          const UInt px = pix - py * w;
          const UInt raster = sensors::full_raster_pixel(layout, px, py);
          const Float4 ng_d_q = prim_ng_depth.read(pix);
          UInt rng = samplers::pcg::mix(round_seed ^ (raster * 0x9e3779b9u + 7u), 19u);

          // Single pass over K neighbors to build similarity bitmask + c_nbr_di + c_nbr_gi!
          UInt sim_mask = 0u;
          Float c_nbr_di = 0.0f;
          Float c_nbr_gi = 0.0f;
          UInt ki = 0u;
          $while(ki < off.k_count) {
            Bool in_b = false;
            UInt nbr = 0u;
            restir_xor_pair_pixel(px, py, w, h, off, ki, in_b, nbr);
            $if(in_b) {
              const UInt fb_i = prim_fb.read(nbr);
              $if(restir_primary_similar_soa(ng_d_q, fb_q, prim_ng_depth.read(nbr), fb_i)) {
                const Float2 mp_i = m_pair_in.read(nbr);
                sim_mask |= (1u << ki);
                c_nbr_di += max(mp_i.x, 0.0f);
                c_nbr_gi += max(mp_i.y, 0.0f);
              };
            };
            ki += 1u;
          };

          const Bool do_di = ((fl_q & kPrimHasRough) != 0u) & (c_nbr_di > 0.0f);
          const Bool do_gi = (c_nbr_gi > 0.0f);

          Float out_di_m = mp_q.x;
          Float out_gi_m = mp_q.y;
          Float4 out_di_fw = di_q;
          Float4 out_gi_fw = gi_q;
          UInt win_di = pix;
          UInt win_gi = pix;
          Bool di_nbr_won = false;
          Bool gi_nbr_won = false;

          $if(do_di | do_gi) {
            const Float c_q_di = max(mp_q.x, 1.0f);
            const Float c_q_gi = max(mp_q.y, 1.0f);
            const Float lam_di = select(1.0f, c_nbr_di / c_q_di, do_di);
            const Float lam_gi = select(1.0f, c_nbr_gi / c_q_gi, do_gi);
            const Float inv_di = select(0.0f, 1.0f / max(c_nbr_di, 1.0e-20f), do_di);
            const Float inv_gi = select(0.0f, 1.0f / max(c_nbr_gi, 1.0e-20f), do_gi);
            const Float phat_q_di = restir_target_pdf(di_q.xyz(), allow_signed);
            const Float phat_q_gi = restir_target_pdf(gi_q.xyz(), allow_signed);

            Float wsum_di = 0.0f;
            Float m0_di = 0.0f;
            Float3 win_F_di = di_q.xyz();

            Float wsum_gi = 0.0f;
            Float m0_gi = 0.0f;
            Float3 win_F_gi = gi_q.xyz();

            ki = 0u;
            $while(ki < off.k_count) {
              $if((sim_mask & (1u << ki)) != 0u) {
                Bool in_b = false;
                UInt nbr = 0u;
                restir_xor_pair_pixel(px, py, w, h, off, ki, in_b, nbr);
                const Float2 mp_i = m_pair_in.read(nbr);

                $if(do_di & (mp_i.x > 0.0f)) {
                  const Float beta_i = mp_i.x * inv_di;
                  const Float4 di_i = di_fw_in.read(nbr);
                  const Float4 fwd4 = shift_di.read(pix * off.k_count + ki);
                  const Float phat_fwd = select(0.0f, restir_target_pdf(fwd4.xyz(), allow_signed), fwd4.w > 0.5f);
                  const Float phat_i = restir_target_pdf(di_i.xyz(), allow_signed);
                  $if((phat_fwd > 0.0f) & (phat_i > 0.0f) & (di_i.w > 0.0f)) {
                    const Float m_i = beta_i * (lam_di * phat_i) /
                                      max(phat_fwd + lam_di * phat_i, 1.0e-20f);
                    const Float w_i = m_i * phat_fwd * di_i.w;
                    $if((w_i > 0.0f) & !luisa::compute::dsl::isnan(w_i) & !luisa::compute::dsl::isinf(w_i)) {
                      $if(stream_candidate(wsum_di, w_i, rng)) {
                        win_di = nbr;
                        win_F_di = fwd4.xyz();
                        di_nbr_won = true;
                      };
                    };
                  };
                  const Float4 rev4 = shift_di.read(nbr * off.k_count + ki);
                  const Float phat_rev = select(0.0f, restir_target_pdf(rev4.xyz(), allow_signed), rev4.w > 0.5f);
                  const Float denom0 = phat_q_di + lam_di * phat_rev;
                  m0_di += beta_i * select(1.0f, phat_q_di / max(denom0, 1.0e-20f), denom0 > 0.0f);
                };

                $if(do_gi & (mp_i.y > 0.0f)) {
                  const Float beta_i = mp_i.y * inv_gi;
                  const Float4 gi_i = gi_fw_in.read(nbr);
                  const Float4 fwd4 = shift_gi.read(pix * off.k_count + ki);
                  const Float phat_fwd = select(0.0f, restir_target_pdf(fwd4.xyz(), allow_signed), fwd4.w > 0.5f);
                  const Float phat_i = restir_target_pdf(gi_i.xyz(), allow_signed);
                  $if((phat_fwd > 0.0f) & (phat_i > 0.0f) & (gi_i.w > 0.0f)) {
                    const Float m_i = beta_i * (lam_gi * phat_i) /
                                      max(phat_fwd + lam_gi * phat_i, 1.0e-20f);
                    const Float w_i = m_i * phat_fwd * gi_i.w;
                    $if((w_i > 0.0f) & !luisa::compute::dsl::isnan(w_i) & !luisa::compute::dsl::isinf(w_i)) {
                      $if(stream_candidate(wsum_gi, w_i, rng)) {
                        win_gi = nbr;
                        win_F_gi = fwd4.xyz();
                        gi_nbr_won = true;
                      };
                    };
                  };
                  const Float4 rev4 = shift_gi.read(nbr * off.k_count + ki);
                  const Float phat_rev = select(0.0f, restir_target_pdf(rev4.xyz(), allow_signed), rev4.w > 0.5f);
                  const Float denom0 = phat_q_gi + lam_gi * phat_rev;
                  m0_gi += beta_i * select(1.0f, phat_q_gi / max(denom0, 1.0e-20f), denom0 > 0.0f);
                };
              };
              ki += 1u;
            };

            $if(do_di) {
              $if((phat_q_di > 0.0f) & (di_q.w > 0.0f) & (m0_di > 0.0f)) {
                const Float w_0 = m0_di * phat_q_di * di_q.w;
                $if((w_0 > 0.0f) & !luisa::compute::dsl::isnan(w_0) & !luisa::compute::dsl::isinf(w_0)) {
                  $if(stream_candidate(wsum_di, w_0, rng)) {
                    win_di = pix;
                    win_F_di = di_q.xyz();
                    di_nbr_won = false;
                  };
                };
              };
              const Float wp = restir_target_pdf(win_F_di, allow_signed);
              const Float out_W = reuse_weight(wsum_di, wp);
              out_di_fw = make_float4(win_F_di, out_W);
              out_di_m = min(c_q_di + c_nbr_di, m_cap);
            };

            $if(do_gi) {
              $if((phat_q_gi > 0.0f) & (gi_q.w > 0.0f) & (m0_gi > 0.0f)) {
                const Float w_0 = m0_gi * phat_q_gi * gi_q.w;
                $if((w_0 > 0.0f) & !luisa::compute::dsl::isnan(w_0) & !luisa::compute::dsl::isinf(w_0)) {
                  $if(stream_candidate(wsum_gi, w_0, rng)) {
                    win_gi = pix;
                    win_F_gi = gi_q.xyz();
                    gi_nbr_won = false;
                  };
                };
              };
              const Float wp = restir_target_pdf(win_F_gi, allow_signed);
              const Float out_W = reuse_weight(wsum_gi, wp);
              out_gi_fw = make_float4(win_F_gi, out_W);
              out_gi_m = min(c_q_gi + c_nbr_gi, m_cap);
            };
          };

          di_fw_out.write(pix, out_di_fw);
          gi_fw_out.write(pix, out_gi_fw);
          m_pair_out.write(pix, make_float2(out_di_m, out_gi_m));
          // Copy cold geometry ONLY when another spatial/temporal round follows!
          $if(copy_geom != 0u) {
            $if(restir_target_pdf(out_di_fw.xyz(), allow_signed) > 0.0f) {
              di_geom_out.write(pix, di_geom_in.read(win_di));
            };
            $if(restir_target_pdf(out_gi_fw.xyz(), allow_signed) > 0.0f) {
              gi_geom_out.write(pix, gi_geom_in.read(win_gi));
              if (has_non_lambertian) {
                x2_nee_out.write(pix, x2_nee_in.read(win_gi));
              }
            };
          };
        };
      };
    };
    k.function()->set_name("restir_pt_spatial_resample");
    out.spatial_resample_k = scene->device.compile(k, opt);
  }

  // 3. Optional temporal kernels (compiled ONLY when temporal reuse is requested!)
  if (compile_temporal && !out.temporal_prep_k) {
    out.temporal_prep_k.emplace().compile(
        scene, exec_cfg, bidir::ResidencyDomain::shading_only,
        "restir_pt_temporal_prep", block_sz,
        [scene, proj, light_meta, emit_nonlamb_pair, reuse_surf_opts](
            scheduler::ReplayStages residency) {
          return [scene, proj, light_meta = light_meta.with_residency(residency),
                  emit_nonlamb_pair,
                  reuse_surf_opts = reuse_surf_opts.with_residency(residency)](
            BufferFloat4 prim_ng_depth_dst,
            BufferFloat4 prim_p_flags_dst,
            BufferFloat4 prim_ns_scale_dst,
            BufferFloat4 prim_alb_dst,
            BufferFloat4 prim_beta_dst,
            BufferFloat4 prim_wi_bu_dst,
            BufferUInt4 prim_ip_bv_dst,
            BufferFloat4 prim_ng_depth_src,
            BufferUInt prim_fb_dst,
            BufferUInt prim_fb_src,
            BufferFloat4 di_fw_src,
            BufferVar<RestirDiGeomGpu> di_geom_src,
            BufferFloat4 gi_fw_src,
            BufferVar<RestirGiGeomGpu> gi_geom_src,
            BufferFloat4 shift_di,
            BufferFloat4 shift_gi,
            BufferVar<RestirRcVisItemGpu> rc_vis_items,
            BufferUInt counters,
            UInt vis_cap,
            UInt pixel_count,
            UInt slot_offset,
            Var<RenderKernelParameters> params,
            Float tau_r,
            Float d_min) noexcept {
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const UInt slot = pix * 2u + slot_offset;
        shift_di.write(slot, make_float4(0.0f));
        shift_gi.write(slot, make_float4(0.0f));
        const UInt fb_dst = prim_fb_dst.read(pix);
        const UInt fb_src = prim_fb_src.read(pix);
        const Float4 ng_d_dst = prim_ng_depth_dst.read(pix);
        const Float4 ng_d_src = prim_ng_depth_src.read(pix);
        const UInt fl_dst = restir_prim_flags(fb_dst);
        $if(restir_primary_similar_soa(ng_d_dst, fb_dst, ng_d_src, fb_src) &
            ((fl_dst & kPrimHasRough) != 0u)) {
          const Float3 y_p = prim_p_flags_dst.read(pix).xyz();
          const Float3 y_beta = prim_beta_dst.read(pix).xyz();
          const UInt4 ip_bv = prim_ip_bv_dst.read(pix);
          const Bool is_lamb = (fl_dst & kPrimPureLambert) != 0u;
          const UInt y_b = restir_prim_bounce(fb_dst);
          const auto cam_hist = bidir::SurfaceHistory::camera(params.max_bounces);
          const auto limits =
              bidir::bidir_state_limits(params, reuse_surf_opts.surface_reflection_limit);
          const Bool refl_lim_ok =
              (limits.surface_reflection_limit == 0u)
                  ? Bool{true}
                  : Bool{1u < limits.surface_reflection_limit};
          $if(is_lamb) {
            const Float4 ns_sc = prim_ns_scale_dst.read(pix);
            const Float3 y_alb = prim_alb_dst.read(pix).xyz();
            emit_nonlamb_pair(
                light_meta,
                y_p, ng_d_dst.xyz(), y_beta, ip_bv.x, ip_bv.y,
                pix, slot, di_fw_src.read(pix), di_geom_src, gi_fw_src.read(pix), gi_geom_src,
                [&](Float3 dir_y, UInt l_flags, UInt l_obj, Bool is_rc_surf,
                    Float3 &f_r, Float &pdf_r, UInt &vis_r) noexcept {
                  const Bool allowed =
                      !is_rc_surf | (y_b != 1u) |
                      ((1u < limits.maximum) & (1u < limits.maximum_diffuse) & refl_lim_ok);
                  const Float cos_o = max(dot(ns_sc.xyz(), dir_y), 0.0f);
                  const Float diff_scale = bidir::bidir_diffuse_light_scale(*scene, l_flags, l_obj);
                  f_r = select(make_float3(0.0f), y_alb * (kInvPi * cos_o * diff_scale), allowed);
                  pdf_r = select(0.0f, ns_sc.w * (kInvPi * cos_o), allowed);
                  vis_r = UInt{kRestirDiffuseVisibility};
                },
                rc_vis_items, counters, vis_cap, d_min);
          }
          $else {
            const Float4 wi_bu = prim_wi_bu_dst.read(pix);
            const Float2 bary = make_float2(wi_bu.w, as<float>(ip_bv.z));
            bidir::BidirSurfaceContext surf_ctx{scene, params, proj, reuse_surf_opts};
            bidir::bidir_with_surface_svm_at(
                scene, surf_ctx, params, y_p, ip_bv.x, ip_bv.y, bary, wi_bu.xyz(),
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &pool,
                    const shaders::TransformState &,
                    const shaders::TriangleVertices &,
                    const shaders::TriangleNormals &,
                    Bool) noexcept {
                  emit_nonlamb_pair(
                      light_meta,
                      y_p, ng_d_dst.xyz(), y_beta, ip_bv.x, ip_bv.y,
                      pix, slot, di_fw_src.read(pix), di_geom_src, gi_fw_src.read(pix), gi_geom_src,
                      [&](Float3 dir_y, UInt l_flags, UInt l_obj, Bool is_rc_surf,
                          Float3 &f_r, Float &pdf_r, UInt &vis_r) noexcept {
                        const Bool apply_lobe = is_rc_surf & (y_b == 1u);
                        const auto ev = partitioned_bsdf::evaluate_partition(
                            surf_ctx, sd, pool, dir_y, Bool{true}, tau_r, l_flags, l_obj,
                            &cam_hist, &limits, apply_lobe);
                        f_r = ev.f_cos;
                        pdf_r = ev.pdf_w;
                        vis_r = ev.traversal_visibility;
                      },
                      rc_vis_items, counters, vis_cap, d_min);
                });
          };
        };
      };
          };
        },
        65536u, opt);
  }

  if (compile_temporal && !out.temporal_merge_k) {
    Kernel1D k = [block_sz, has_non_lambertian, allow_signed](
                     BufferFloat4 prim_ng_depth_cur,
                     BufferFloat4 prim_ng_depth_prev,
                     BufferFloat4 di_fw_cur,
                     BufferVar<RestirDiGeomGpu> di_geom_cur,
                     BufferFloat4 di_fw_prev,
                     BufferVar<RestirDiGeomGpu> di_geom_prev,
                     BufferFloat4 gi_fw_cur,
                     BufferVar<RestirGiGeomGpu> gi_geom_cur,
                     BufferFloat4 gi_fw_prev,
                     BufferVar<RestirGiGeomGpu> gi_geom_prev,
                     BufferVar<RestirX2NeeGpu> x2_cur,
                     BufferVar<RestirX2NeeGpu> x2_prev,
                     BufferFloat2 m_pair_cur,
                     BufferFloat2 m_pair_prev,
                     BufferUInt prim_fb_cur,
                     BufferUInt prim_fb_prev,
                     BufferFloat4 shift_di,
                     BufferFloat4 shift_gi,
                     BufferFloat4 di_fw_out,
                     BufferVar<RestirDiGeomGpu> di_geom_out,
                     BufferFloat4 gi_fw_out,
                     BufferVar<RestirGiGeomGpu> gi_geom_out,
                     BufferVar<RestirX2NeeGpu> x2_out,
                     BufferFloat2 m_pair_out,
                     UInt pixel_count,
                     Float temp_m_cap,
                     UInt t_seed,
                     Var<sensors::RasterLayout> layout) noexcept {
      set_block_size(block_sz);
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const Float2 mp_q = m_pair_cur.read(pix);
        const Float2 mp_p = m_pair_prev.read(pix);
        const UInt fb_q = prim_fb_cur.read(pix);
        const UInt fb_p = prim_fb_prev.read(pix);
        const Bool sim = restir_primary_similar_soa(
            prim_ng_depth_cur.read(pix), fb_q, prim_ng_depth_prev.read(pix), fb_p);
        const Float4 dq = di_fw_cur.read(pix);
        const Float4 gq = gi_fw_cur.read(pix);
        const UInt raster = sensors::full_raster_pixel(layout, pix);
        UInt rng = samplers::pcg::mix(t_seed ^ (raster * 0x9e3779b9u + 3u), 29u);

        Float out_di_m = mp_q.x;
        Float4 out_di_fw = dq;
        Bool di_picked_prev = false;
        $if(sim & (mp_p.x > 0.0f) & ((restir_prim_flags(fb_q) & kPrimHasRough) != 0u)) {
          const Float4 dp = di_fw_prev.read(pix);
          const Float c_q = max(mp_q.x, 1.0f);
          const Float c_p = min(mp_p.x, temp_m_cap);
          const Float lam = c_p / c_q;
          const Float phat_q = restir_target_pdf(dq.xyz(), allow_signed);
          const Float phat_p = restir_target_pdf(dp.xyz(), allow_signed);
          const Float4 fwd4 = shift_di.read(pix * 2u + 0u);
          const Float4 rev4 = shift_di.read(pix * 2u + 1u);
          const Float phat_fwd = select(0.0f, restir_target_pdf(fwd4.xyz(), allow_signed), fwd4.w > 0.5f);
          const Float phat_rev = select(0.0f, restir_target_pdf(rev4.xyz(), allow_signed), rev4.w > 0.5f);
          Float w_p = 0.0f;
          $if((phat_fwd > 0.0f) & (phat_p > 0.0f) & (dp.w > 0.0f)) {
            w_p = ((lam * phat_p) / max(phat_fwd + lam * phat_p, 1.0e-20f)) * phat_fwd * dp.w;
          };
          const Float denom0 = phat_q + lam * phat_rev;
          const Float m_0 = select(1.0f, phat_q / max(denom0, 1.0e-20f), denom0 > 0.0f);
          const Float w_0 = select(0.0f, m_0 * phat_q * dq.w, (phat_q > 0.0f) & (dq.w > 0.0f));
          const Float w_sum = w_0 + w_p;
          Float3 win_F = dq.xyz();
          $if((w_p > 0.0f) & (replaces(w_sum, w_p, restir_next_u(rng)))) {
            win_F = fwd4.xyz();
            di_picked_prev = true;
          };
          const Float wp = restir_target_pdf(win_F, allow_signed);
          out_di_fw = make_float4(win_F, reuse_weight(w_sum, wp));
          out_di_m = min(c_q + c_p, temp_m_cap + 1.0f);
        };

        Float out_gi_m = mp_q.y;
        Float4 out_gi_fw = gq;
        Bool gi_picked_prev = false;
        $if(sim & (mp_p.y > 0.0f)) {
          const Float4 gp = gi_fw_prev.read(pix);
          const Float c_q = max(mp_q.y, 1.0f);
          const Float c_p = min(mp_p.y, temp_m_cap);
          const Float lam = c_p / c_q;
          const Float phat_q = restir_target_pdf(gq.xyz(), allow_signed);
          const Float phat_p = restir_target_pdf(gp.xyz(), allow_signed);
          const Float4 fwd4 = shift_gi.read(pix * 2u + 0u);
          const Float4 rev4 = shift_gi.read(pix * 2u + 1u);
          const Float phat_fwd = select(0.0f, restir_target_pdf(fwd4.xyz(), allow_signed), fwd4.w > 0.5f);
          const Float phat_rev = select(0.0f, restir_target_pdf(rev4.xyz(), allow_signed), rev4.w > 0.5f);
          Float w_p = 0.0f;
          $if((phat_fwd > 0.0f) & (phat_p > 0.0f) & (gp.w > 0.0f)) {
            w_p = ((lam * phat_p) / max(phat_fwd + lam * phat_p, 1.0e-20f)) * phat_fwd * gp.w;
          };
          const Float denom0 = phat_q + lam * phat_rev;
          const Float m_0 = select(1.0f, phat_q / max(denom0, 1.0e-20f), denom0 > 0.0f);
          const Float w_0 = select(0.0f, m_0 * phat_q * gq.w, (phat_q > 0.0f) & (gq.w > 0.0f));
          const Float w_sum = w_0 + w_p;
          Float3 win_F = gq.xyz();
          $if((w_p > 0.0f) & (replaces(w_sum, w_p, restir_next_u(rng)))) {
            win_F = fwd4.xyz();
            gi_picked_prev = true;
          };
          const Float wp = restir_target_pdf(win_F, allow_signed);
          out_gi_fw = make_float4(win_F, reuse_weight(w_sum, wp));
          out_gi_m = min(c_q + c_p, temp_m_cap + 1.0f);
        };

        di_fw_out.write(pix, out_di_fw);
        gi_fw_out.write(pix, out_gi_fw);
        m_pair_out.write(pix, make_float2(out_di_m, out_gi_m));
        $if(di_picked_prev) {
          di_geom_out.write(pix, di_geom_prev.read(pix));
        }
        $else {
          di_geom_out.write(pix, di_geom_cur.read(pix));
        };
        $if(gi_picked_prev) {
          gi_geom_out.write(pix, gi_geom_prev.read(pix));
          if (has_non_lambertian) {
            x2_out.write(pix, x2_prev.read(pix));
          }
        }
        $else {
          gi_geom_out.write(pix, gi_geom_cur.read(pix));
          if (has_non_lambertian) {
            x2_out.write(pix, x2_cur.read(pix));
          }
        };
      };
    };
    k.function()->set_name("restir_pt_temporal_merge");
    out.temporal_merge_k = scene->device.compile(k, opt);
  }
}

} // namespace psycles::render::detail::ris
