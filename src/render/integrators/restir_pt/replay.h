#pragma once

#include "../../transport/bidir_traversal.h"
#include "../../transport/bidir_wavefront.h"
#include "shift.h"

namespace psycles::luisa_backend::detail::restir_pt {

struct RestirShiftKernels {
  // Grid-stride pure-hardware-RT closest-hit ray tracer (resets next counter inline!).
  std::optional<Shader1D<
      Buffer<bidir::WfTraceRayGpu>,
      Buffer<bidir::WfTraceHitGpu>,
      Buffer<luisa::uint>,
      std::uint32_t,
      std::uint32_t,
      std::uint32_t>> trace_closest_gs_k;

  // Fused ZERO-SVM, ZERO-ATOMIC Lambertian spatial shift + hardware intersect_any!
  // Also records non-Lambertian pixels into nonlamb_queue if any exist.
  std::optional<Shader1D<
      Buffer<luisa::float4>, // prim_ng_depth
      Buffer<luisa::float4>, // prim_p_flags
      Buffer<luisa::float4>, // prim_ns_scale
      Buffer<luisa::float4>, // prim_alb
      Buffer<luisa::float4>, // prim_beta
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
      std::uint32_t,         // w
      std::uint32_t,         // h
      RestirSpatialOffsetsGpu,
      float,                 // d_min
      std::uint32_t,         // enable_nonlamb_queue
      std::uint32_t,         // w_mul
      std::uint32_t>> spatial_shift_lambert_k;

  // Compacted pure-hardware-RT visibility pass for non-Lambertian spatial shifts only.
  std::optional<Shader1D<
      Buffer<RestirRcVisItemGpu>,
      Buffer<luisa::uint>,
      std::uint32_t,
      std::uint32_t,
      std::uint32_t,
      Buffer<luisa::uint>,
      Buffer<RestirDiGeomGpu>,
      Buffer<RestirGiGeomGpu>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>>> trace_rc_vis_k;

  // Compacted pure-CUDA SVM evaluation at non-Lambertian reconnection vertex x_k
  // (evaluates BOTH BSDF continuation branch AND d==k NEE branch in a single SVM pass!).
  std::optional<Shader1D<
      Buffer<RestirRcVisItemGpu>,
      Buffer<luisa::uint>,
      Buffer<luisa::uint>,
      std::uint32_t,
      std::uint32_t,
      Buffer<RestirGiGeomGpu>,
      Buffer<RestirX2NeeGpu>,
      Buffer<luisa::float4>,
      RenderKernelParameters,
      float>> eval_x2_svm_k;
};

inline void restir_compile_shift_kernels(
    const std::shared_ptr<LuisaSceneData> &scene,
    CameraProjection proj,
    bool is_cpu,
    const ShaderOption &opt,
    RestirShiftKernels &out) {
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;

  if (!out.trace_closest_gs_k) {
    Kernel1D k = [scene, block_sz, is_cpu](
                     BufferVar<bidir::WfTraceRayGpu> rays,
                     BufferVar<bidir::WfTraceHitGpu> hits,
                     BufferUInt counters,
                     UInt cnt_off,
                     UInt reset_off,
                     UInt max_items) noexcept {
      set_block_size(block_sz);
      const UInt n = min(counters.read(cnt_off), max_items);
      UInt tid = dispatch_x();
      $if((tid == 0u) & (reset_off != kInvalidId)) {
        counters.write(reset_off, 0u);
      };
      $while(tid < n) {
        const auto r = rays.read(tid);
        const auto ray = make_ray(r.origin, r.dir, 0.0f, r.t_max);
        Var<bidir::WfTraceHitGpu> ho{};
        if (scene->curve_geometries.empty() && !is_cpu) {
          auto sh = scene->accel->intersect(ray, {.visibility_mask = 0xffu});
          $if(!sh->miss() & (r.skip_inst != kInvalidId) &
              (sh.inst == r.skip_inst) & (sh.prim == r.skip_prim)) {
            const auto ray2 = make_ray(r.origin, r.dir, sh.committed_ray_t + kRayEps, r.t_max);
            sh = scene->accel->intersect(ray2, {.visibility_mask = 0xffu});
          };
          $if(sh->miss()) {
            ho.hit = 0u;
            ho.t = kInfDist;
            ho.inst = kInvalidId;
            ho.prim = kInvalidId;
          }
          $else {
            ho.hit = 1u;
            ho.t = sh.committed_ray_t;
            ho.bary = sh.bary;
            ho.inst = sh.inst;
            ho.prim = sh.prim;
          };
        } else {
          const auto q = bidir::bidir_trace_closest(scene, ray, r.skip_inst, r.skip_prim);
          $if(q->miss()) {
            ho.hit = 0u;
            ho.t = kInfDist;
            ho.inst = kInvalidId;
            ho.prim = kInvalidId;
          }
          $else {
            ho.hit = 1u;
            ho.t = q->committed_ray_t;
            ho.bary = q.bary;
            ho.inst = q.inst;
            ho.prim = q.prim;
          };
        }
        hits.write(tid, ho);
        tid += dispatch_size_x();
      };
    };
    k.function()->set_name("restir_pt_trace_closest_gs");
    out.trace_closest_gs_k = scene->device.compile(k, opt);
  }

  // Fused ZERO-SVM, ZERO-ATOMIC Lambertian spatial shift + hardware intersect_any!
  if (!out.spatial_shift_lambert_k) {
    Kernel1D k = [scene, block_sz](
                     BufferFloat4 prim_ng_depth,
                     BufferFloat4 prim_p_flags,
                     BufferFloat4 prim_ns_scale,
                     BufferFloat4 prim_alb,
                     BufferFloat4 prim_beta,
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
                     UInt w,
                     UInt h,
                     Var<RestirSpatialOffsetsGpu> off,
                     Float d_min,
                     UInt enable_nonlamb_queue,
                     UInt w_mul,
                     UInt w_shift) noexcept {
      set_block_size(block_sz);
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
          $if(enable_nonlamb_queue != 0u) {
            const UInt nslot = counters.atomic(2u).fetch_add(1u);
            $if(nslot < pixel_count) {
              nonlamb_queue.write(nslot, pix);
            };
          };
        }
        $else {
          // Pure Lambertian rough partition: ZERO SVM, ZERO global atomics, direct hardware RT!
          const UInt py = psycles::luisa_backend::detail::fast_div_u32(pix, w_mul, w_shift);
          const UInt px = pix - py * w;
          const Float4 ng_d_dst = prim_ng_depth.read(pix);
          const Float3 y_p = prim_p_flags.read(pix).xyz();
          const Float4 ns_sc = prim_ns_scale.read(pix);
          const Float3 y_ns = ns_sc.xyz();
          const Float pdf_sc = ns_sc.w;
          const Float3 y_alb = prim_alb.read(pix).xyz();
          const Float3 y_beta = prim_beta.read(pix).xyz();
          const UInt4 ip_dst = prim_ip_bv.read(pix);

          UInt ki = 0u;
          $while(ki < off.k_count) {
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
                $if(restir_target_pdf(sdi_fw.xyz()) > 0.0f) {
                  const auto sdi_g = di_geom.read(nbr);
                  const Float3 dir_y = restir_di_target_dir(y_p, sdi_g);
                  const Float cos_o = max(dot(y_ns, dir_y), 0.0f);
                  const Float3 f_r = y_alb * (kInvPi * cos_o);
                  const Float pdf_r = pdf_sc * (kInvPi * cos_o);
                  Bool v_ok = false;
                  Float3 A_val = make_float3(0.0f);
                  Float3 ro = make_float3(0.0f);
                  Float3 rd = make_float3(0.0f, 0.0f, 1.0f);
                  Float rtmax = 0.0f;
                  restir_eval_di_prefix_factor(
                      y_p, ng_d_dst.xyz(), y_beta, f_r, pdf_r, sdi_g,
                      v_ok, A_val, ro, rd, rtmax);
                  $if(v_ok) {
                    Bool vis = true;
                    $if(rtmax > 0.0f) {
                      const auto ray = make_ray(ro, rd, 0.0f, rtmax);
                      vis = restir_traverse_any_visible(
                          scene, ray, ip_dst.x, ip_dst.y,
                          as<luisa::uint>(sdi_g.rc_ng_inst.w), as<luisa::uint>(sdi_g.L_tail_prim.w));
                    };
                    $if(vis) {
                      const Float3 F_sh = bidir::sanitize_radiance(A_val * sdi_g.L_tail_prim.xyz());
                      $if(!bidir::is_black(F_sh)) {
                        out_di = make_float4(F_sh, 1.0f);
                      };
                    };
                  };
                };

                // 2. GI Direct-RC shift + immediate hardware RT visibility!
                const Float4 sgi_fw = gi_fw.read(nbr);
                $if(restir_target_pdf(sgi_fw.xyz()) > 0.0f) {
                  const auto sgi_g = gi_geom.read(nbr);
                  const UInt rc_type = restir_meta_type(as<luisa::uint>(sgi_g.L_tail_meta.w));
                  const Bool is_direct_rc = (rc_type == kRcDirectLight) | (rc_type == kRcDirectSurface);
                  $if(is_direct_rc) {
                    const Float3 dir_y = restir_rc_target_dir(y_p, sgi_g);
                    const Float cos_o = max(dot(y_ns, dir_y), 0.0f);
                    const Float3 f_r = y_alb * (kInvPi * cos_o);
                    const Float pdf_r = pdf_sc * (kInvPi * cos_o);
                    Bool v_ok = false;
                    Float3 A_val = make_float3(0.0f);
                    Float3 ro = make_float3(0.0f);
                    Float3 rd = make_float3(0.0f, 0.0f, 1.0f);
                    Float rtmax = 0.0f;
                    restir_eval_rc_prefix_factor(
                        y_p, ng_d_dst.xyz(), y_beta, f_r, pdf_r, sgi_g, d_min,
                        v_ok, A_val, ro, rd, rtmax);
                    $if(v_ok) {
                      Bool vis = true;
                      $if(rtmax > 0.0f) {
                        const auto ray = make_ray(ro, rd, 0.0f, rtmax);
                        vis = restir_traverse_any_visible(
                            scene, ray, ip_dst.x, ip_dst.y,
                            as<luisa::uint>(sgi_g.rc_ng_inst.w), as<luisa::uint>(sgi_g.rc_wo_prim.w));
                      };
                      $if(vis) {
                        const Bool is_lamb_x2 = (as<luisa::uint>(sgi_g.bary_flags_seed.z) & kRcFlagX2Lambert) != 0u;
                        $if((rc_type == kRcDirectLight) | is_lamb_x2) {
                          const Float3 F_sh = bidir::sanitize_radiance(A_val * sgi_g.L_tail_meta.xyz());
                          $if(!bidir::is_black(F_sh)) {
                            out_gi = make_float4(F_sh, 1.0f);
                          };
                        }
                        $else {
                          // Visible non-Lambertian x2 -> store top-down in rc_vis_items (zero overlap with 0..vis_cnt)!
                          const UInt qslot = counters.atomic(1u).fetch_add(1u);
                          $if(qslot < vis_cap) {
                            const UInt vidx = vis_cap - 1u - qslot;
                            Var<RestirRcVisItemGpu> vi{};
                            vi.origin_tmax = make_float4(0.0f); // t_max = 0: already visibility-tested
                            vi.dir_skip_inst0 = make_float4(rd, 0.0f);
                            vi.A_val_skip_prim0 = make_float4(A_val, 0.0f);
                            vi.meta = make_uint4(
                                0u, 0u, slot_base + ki,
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
    k.function()->set_name("restir_pt_spatial_shift_lambert");
    out.spatial_shift_lambert_k = scene->device.compile(k, opt);
  }

  if (!out.trace_rc_vis_k) {
    Kernel1D k = [scene, block_sz](
                     BufferVar<RestirRcVisItemGpu> items,
                     BufferUInt counters,
                     UInt in_cnt_off,
                     UInt x2_cnt_off,
                     UInt max_items,
                     BufferUInt x2_queue,
                     BufferVar<RestirDiGeomGpu> di_geom_src,
                     BufferVar<RestirGiGeomGpu> gi_geom_src,
                     BufferFloat4 shift_di_out,
                     BufferFloat4 shift_gi_out) noexcept {
      set_block_size(block_sz);
      const UInt n = min(counters.read(in_cnt_off), max_items);
      UInt tid = dispatch_x();
      $while(tid < n) {
        const auto it = items.read(tid);
        const UInt src_pix = restir_vis_src_pix(it.meta.w);
        Bool vis = true;
        $if(it.origin_tmax.w > 0.0f) {
          const auto ray = make_ray(it.origin_tmax.xyz(), it.dir_skip_inst0.xyz(), 0.0f, it.origin_tmax.w);
          vis = restir_traverse_any_visible(
              scene, ray, as<luisa::uint>(it.dir_skip_inst0.w),
              as<luisa::uint>(it.A_val_skip_prim0.w), it.meta.x, it.meta.y);
        };
        $if(vis) {
          $if(restir_vis_mode(it.meta.w) == kVisModeDiDirect) {
            const auto src = di_geom_src.read(src_pix);
            const Float3 F_sh = bidir::sanitize_radiance(it.A_val_skip_prim0.xyz() * src.L_tail_prim.xyz());
            $if(!bidir::is_black(F_sh)) {
              shift_di_out.write(it.meta.z, make_float4(F_sh, 1.0f));
            };
          }
          $elif(restir_vis_mode(it.meta.w) == kVisModeGiDirect) {
            const auto src = gi_geom_src.read(src_pix);
            const Float3 F_sh = bidir::sanitize_radiance(it.A_val_skip_prim0.xyz() * src.L_tail_meta.xyz());
            $if(!bidir::is_black(F_sh)) {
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
        tid += dispatch_size_x();
      };
    };
    k.function()->set_name("restir_pt_trace_rc_vis");
    out.trace_rc_vis_k = scene->device.compile(k, opt);
  }

  if (!out.eval_x2_svm_k) {
    Kernel1D k = [scene, proj, block_sz](
                     BufferVar<RestirRcVisItemGpu> items,
                     BufferUInt x2_queue,
                     BufferUInt counters,
                     UInt x2_cnt_off,
                     UInt max_items,
                     BufferVar<RestirGiGeomGpu> gi_geom_src,
                     BufferVar<RestirX2NeeGpu> x2_nee_src,
                     BufferFloat4 shift_out,
                     Var<RenderKernelParameters> params,
                     Float tau_r) noexcept {
      set_block_size(block_sz);
      const UInt n = min(counters.read(x2_cnt_off), max_items);
      UInt qid = dispatch_x();
      $while(qid < n) {
        const UInt tid = x2_queue.read(qid);
        const auto it = items.read(tid);
        const UInt src_pix = restir_vis_src_pix(it.meta.w);
        const auto src = gi_geom_src.read(src_pix);
        const auto xn = x2_nee_src.read(src_pix);
        const UInt src_flags = as<luisa::uint>(src.bary_flags_seed.z);
        const UInt xn_flags = as<luisa::uint>(xn.wo_flags.w);
        const Float3 wi_new = -it.dir_skip_inst0.xyz();
        bidir::BidirSurfaceContext surf_ctx{scene, params, proj};
        bidir::bidir_with_surface_svm_at(
            scene, surf_ctx, params,
            src.rc_p_pdf.xyz(), as<luisa::uint>(src.rc_ng_inst.w),
            as<luisa::uint>(src.rc_wo_prim.w), src.bary_flags_seed.xy(), wi_new,
            [&](cycles_svm::ShaderData &sd,
                const cycles_svm::ClosurePool &pool,
                const cycles_svm::TransformState &,
                const cycles_svm::TriangleVertices &,
                const cycles_svm::TriangleNormals &,
                Bool) noexcept {
              Float3 sum_x2 = make_float3(0.0f);
              $if(!bidir::is_black(src.L_tail_meta.xyz())) {
                const auto ev = partitioned_bsdf::evaluate_partition(
                    surf_ctx, sd, pool, src.rc_wo_prim.xyz(), Bool{true}, tau_r);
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
                    surf_ctx, sd, pool, xn.wo_flags.xyz(), Bool{true}, tau_r);
                $if(!bidir::is_black(ev_n.f_cos) & (ev_n.pdf_w > 0.0f)) {
                  const Bool is_delta = (xn_flags & 2u) != 0u;
                  const Float mis_n = select(
                      xn.L_tail_pdf.w / max(xn.L_tail_pdf.w + ev_n.pdf_w, 1.0e-20f),
                      1.0f, is_delta);
                  sum_x2 += ev_n.f_cos * (mis_n * xn.L_tail_pdf.xyz());
                };
              };
              const Float3 F_sh = bidir::sanitize_radiance(it.A_val_skip_prim0.xyz() * sum_x2);
              $if(!bidir::is_black(F_sh)) {
                shift_out.write(it.meta.z, make_float4(F_sh, 1.0f));
              };
            });
        qid += dispatch_size_x();
      };
    };
    k.function()->set_name("restir_pt_eval_x2_svm");
    out.eval_x2_svm_k = scene->device.compile(k, opt);
  }
}

} // namespace psycles::luisa_backend::detail::restir_pt
