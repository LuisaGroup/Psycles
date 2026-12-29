#pragma once

#include "../../../samplers/pcg.h"
#include "../../../schedule/coro/coro_transitions.h"
#include "candidate.h"
#include "../bidir/residency.h"
#include "../bidir/wavefront.h"
#include "shift.h"
#include "../../../sensors/raster_layout.h"

#include <psycles/render/sensors/filter_sampling.h>

#include <memory>
#include <optional>

namespace psycles::render::detail::ris {

using luisa::compute::isinf;
using luisa::compute::isnan;

struct RestirInitAuxKernels {
  std::optional<Shader1D<
        Buffer<bidir::WfTraceRayGpu>, Buffer<luisa::float4>,
        Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float2>,
        Buffer<luisa::uint>, Buffer<float>, Buffer<luisa::uint>,
      Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
      Buffer<RestirX2NeeGpu>, Buffer<float>, Buffer<float>, Buffer<luisa::uint>,
      Buffer<float>, std::uint32_t, RenderKernelParameters, bidir::BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> init_cam_k;

  std::optional<bidir::ResidencyProgram1D<
      Buffer<RestirShadowRayGpu>, Buffer<luisa::float4>, Buffer<RestirDiGeomGpu>,
      Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      Buffer<float>, Buffer<luisa::float4>, Buffer<RestirDiGeomGpu>,
      RenderKernelParameters, std::uint32_t>> init_di_vis_k;

  std::optional<bidir::ResidencyProgram1D<
      Buffer<RestirShadowRayGpu>, Buffer<RestirDeepNeePayloadGpu>,
      Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      Buffer<float>, Buffer<luisa::float4>, Buffer<RestirGiGeomGpu>,
      Buffer<float>, Buffer<luisa::uint>,
      Buffer<float>, Buffer<float>, Buffer<RestirX2NeeGpu>,
      RenderKernelParameters, std::uint32_t>> init_deep_vis_k;

  std::optional<Shader1D<
      Buffer<luisa::float4>, Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, Buffer<RestirGiGeomGpu>,
      Buffer<float>, Buffer<luisa::uint>, Buffer<luisa::float2>,
      Buffer<RestirRcMetaGpu>, Buffer<luisa::uint>,
      Buffer<float>, Buffer<float>, Buffer<RestirX2NeeGpu>,
      std::uint32_t, std::uint32_t, sensors::RasterLayout>> init_finalize_k;

  std::optional<Shader1D<
      Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::float4>,
      Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<luisa::float4>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t>> accum_k;

  std::optional<bidir::ResidencyProgram1D<
      Buffer<bidir::WfTraceRayGpu>, Buffer<bidir::WfTraceHitGpu>, std::uint32_t>> trace_primary_k;

  // Only the explicit queue walk needs a separate indirect trace.
  std::optional<Shader1D<
      Buffer<RestirInitWalkGpu>, Buffer<luisa::uint>, Buffer<bidir::WfTraceHitGpu>,
      Buffer<luisa::uint>, std::uint32_t, std::uint32_t, std::uint32_t>> trace_closest_gs_k;
};

inline void restir_compile_init_aux_kernels(
    const std::shared_ptr<SceneData> &scene,
    bool is_cpu, bool queued,
    const PathKernelExecutorConfig &exec_cfg,
    const ShaderOption &opt,
    RestirInitAuxKernels &out) {
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;
  const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);

  if (!out.init_cam_k) {
    Kernel1D k = [block_sz](
                     BufferVar<bidir::WfTraceRayGpu> trace_rays,
                     BufferFloat4 prim_wi_bu,
                     BufferFloat4 di_fw,
                     BufferFloat4 di_em_fw,
                     BufferFloat4 gi_fw,
                     BufferFloat2 m_pair,
                     BufferUInt prim_fb,
                     BufferFloat gi_init_wsum,
                     BufferUInt gi_init_rng,
                     BufferUInt rc_meta_valid,
                     BufferFloat rc_sum_F,
                     BufferFloat rc_sum_Ltail,
                     BufferVar<RestirX2NeeGpu> x2_nee,
                     BufferFloat direct_emit,
                     BufferFloat pass_transparency,
                     BufferUInt counters,
                     BufferFloat filter_table,
                     UInt has_filter,
                     Var<RenderKernelParameters> params,
                     Var<bidir::BidirCameraParams> cam,
                     UInt pixel_count,
                     UInt pass_id,
                     UInt w_mul,
                     UInt w_shift) noexcept {
      set_block_size(block_sz);
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const UInt py = psycles::core::device::fast_div_u32(pix, w_mul, w_shift);
        const UInt px = pix - py * cam.window_w;
        const UInt raster = sensors::full_raster_pixel(cam, px, py);
        const UInt seed = restir_path_seed(params.seed, raster, pass_id);
        Float2 u_sub = restir_r2_2d(params.seed, raster, pass_id, 0x13579bdfu);
        $if(has_filter != 0u) {
          const Float jx = sensors::film::filter::sample(filter_table, u_sub.x);
          const Float jy = sensors::film::filter::sample(filter_table, u_sub.y);
          u_sub = make_float2(jx, 1.0f - jy);
        };
        Float2 u_lens = make_float2(0.0f);
        $if(cam.has_dof != 0u) {
          const UInt lens_seed = samplers::pcg::mix(seed, 0x243f6a88u);
          u_lens = make_float2(samplers::pcg::sample(lens_seed, 0u),
                               samplers::pcg::sample(lens_seed, 1u));
        };
        const auto cr = bidir::bidir_camera_generate_ray(cam, px, py, u_sub, u_lens);

        const UInt b3 = pix * 3u;
        direct_emit.write(b3 + 0u, 0.0f);
        direct_emit.write(b3 + 1u, 0.0f);
        direct_emit.write(b3 + 2u, 0.0f);
        rc_sum_F.write(b3 + 0u, 0.0f);
        rc_sum_F.write(b3 + 1u, 0.0f);
        rc_sum_F.write(b3 + 2u, 0.0f);
        rc_sum_Ltail.write(b3 + 0u, 0.0f);
        rc_sum_Ltail.write(b3 + 1u, 0.0f);
        rc_sum_Ltail.write(b3 + 2u, 0.0f);

        di_fw.write(pix, make_float4(0.0f));
        di_em_fw.write(pix, make_float4(0.0f));
        gi_fw.write(pix, make_float4(0.0f));
        m_pair.write(pix, make_float2(0.0f));
        prim_fb.write(pix, 0u);
        const UInt gi_rng = samplers::pcg::mix(seed ^ 0x6a09e667u, pass_id + 13u);
        gi_init_wsum.write(pix, 0.0f);
        gi_init_rng.write(pix, gi_rng);
        rc_meta_valid.write(pix, 0u);
        Var<RestirX2NeeGpu> xn0{};
        xn0.wo_flags = make_float4(0.0f);
        x2_nee.write(pix, xn0);

        Var<bidir::WfTraceRayGpu> tr{};
        tr.origin = cr.origin;
        tr.t_max = select(-1.0f, kInfDist, cr.valid);
        tr.dir = cr.dir;
        tr.skip_inst = kInvalidId;
        tr.skip_prim = kInvalidId;
        tr.history = bidir::SurfaceHistory::camera(params.max_bounces).bits;
        trace_rays.write(pix, tr);
        prim_wi_bu.write(pix, make_float4(cr.dP, cr.dD, 0.0f, 0.0f));
        pass_transparency.write(pix, select(1.0f, 0.0f, cr.valid));
        $if(pix == 0u) {
          counters.write(1u, 0u);
          counters.write(2u, 0u);
          counters.write(3u, 0u);
          counters.write(4u, 0u);
        };
      };
    };
    k.function()->set_name("restir_pt_init_cam");
    out.init_cam_k = scene->device.compile(k, opt);
  }

  const auto vis_domain = scene->has_transparent_shadow_materials
                              ? bidir::ResidencyDomain::rays_and_shading
                              : bidir::ResidencyDomain::rays_only;

  if (!out.init_di_vis_k) {
    out.init_di_vis_k.emplace().compile(
        scene, exec_cfg, vis_domain,
        "restir_pt_init_di_vis", block_sz,
        [scene, allow_signed](PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
          return [scene, allow_signed, cuts, residency](
              BufferVar<RestirShadowRayGpu> rays,
              BufferFloat4 fw_pl,
              BufferVar<RestirDiGeomGpu> geom_pl,
              BufferUInt counters,
              UInt cnt_off,
              UInt max_items,
              BufferFloat direct_emit,
              BufferFloat4 di_fw,
              BufferVar<RestirDiGeomGpu> di_geom,
              Var<RenderKernelParameters> params,
              UInt grid_stride) noexcept {
      const UInt n = min(counters.read(cnt_off), max_items);
      UInt tid = dispatch_x();
      $while(tid < n) {
        maybe_suspend(cuts, "restir_init_di_vis_step");
        const auto sr = rays.read(tid);
        const Float3 tr = candidate_transmittance(scene, params, sr, residency);
        $if(!bidir::is_black(tr)) {
          const Float4 fw = fw_pl.read(tid);
          const Float3 vis_F = fw.xyz() * tr;
          const UInt pix = as<luisa::uint>(sr.dir_pix.w);
          $if(fw.w < 0.0f) {
            bidir::wf_atomic_add_rgb3(direct_emit, pix, vis_F, allow_signed);
          }
          $else {
            di_fw.write(pix, make_float4(vis_F, fw.w));
            di_geom.write(pix, geom_pl.read(tid));
          };
        };
        tid += grid_stride;
      };
          };
        },
    65536u, opt);
  }

  if (!out.init_deep_vis_k) {
    out.init_deep_vis_k.emplace().compile(
        scene, exec_cfg, vis_domain,
        "restir_pt_init_deep_vis", block_sz,
        [scene, allow_signed](PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
          return [scene, allow_signed, cuts, residency](
              BufferVar<RestirShadowRayGpu> rays,
              BufferVar<RestirDeepNeePayloadGpu> payloads,
              BufferUInt counters,
              UInt cnt_off,
              UInt max_items,
              BufferFloat direct_emit,
              BufferFloat4 gi_fw,
              BufferVar<RestirGiGeomGpu> gi_geom,
              BufferFloat gi_init_wsum,
              BufferUInt gi_init_rng,
              BufferFloat rc_sum_F,
              BufferFloat rc_sum_Ltail,
              BufferVar<RestirX2NeeGpu> x2_nee,
              Var<RenderKernelParameters> params,
              UInt grid_stride) noexcept {
      const UInt n = min(counters.read(cnt_off), max_items);
      UInt tid = dispatch_x();
      $while(tid < n) {
        maybe_suspend(cuts, "restir_init_deep_vis_step");
        const auto sr = rays.read(tid);
        const Float3 tr = candidate_transmittance(scene, params, sr, residency);
        $if(!bidir::is_black(tr)) {
          const auto pl = payloads.read(tid);
          const UInt mode_flags = as<luisa::uint>(pl.L_tail_mode.w);
          const UInt mode = mode_flags & 0xfu;
          const UInt pix = as<luisa::uint>(sr.dir_pix.w);
          const Float3 vis_F0 = pl.F0_pdf.xyz() * tr;
          const Float3 vis_Lt = pl.L_tail_mode.xyz() * tr;
          $if(mode == kInitNeeToGiSum) {
            bidir::wf_atomic_add_rgb3(rc_sum_F, pix, vis_F0, allow_signed);
            bidir::wf_atomic_add_rgb3(rc_sum_Ltail, pix, vis_Lt, allow_signed);
          }
          $elif(mode == kInitNeeToX2Nee) {
            bidir::wf_atomic_add_rgb3(rc_sum_F, pix, vis_F0, allow_signed);
            Var<RestirX2NeeGpu> xn{};
            xn.L_tail_pdf = make_float4(vis_Lt, pl.F0_pdf.w);
            xn.wo_flags = make_float4(pl.wo_seed.xyz(), as<float>(mode_flags >> 4u));
            x2_nee.write(pix, xn);
          }
          $elif(mode == kInitNeeToDirectEmit) {
            bidir::wf_atomic_add_rgb3(direct_emit, pix, vis_F0, allow_signed);
          }
          $else {
            commit_smooth(pix, vis_F0, mode_flags >> 4u, as<luisa::uint>(pl.wo_seed.w),
                          gi_fw, gi_geom, gi_init_wsum, gi_init_rng, allow_signed);
          };
        };
        tid += grid_stride;
      };
          };
        },
    65536u, opt);
  }

  if (!out.init_finalize_k) {
    Kernel1D k = [block_sz, allow_signed](
                     BufferFloat4 di_fw,
                     BufferVar<RestirDiGeomGpu> di_geom,
                     BufferFloat4 di_em_fw,
                     BufferVar<RestirDiGeomGpu> di_em_geom,
                     BufferFloat4 gi_fw,
                     BufferVar<RestirGiGeomGpu> gi_geom,
                     BufferFloat gi_init_wsum,
                     BufferUInt gi_init_rng,
                     BufferFloat2 m_pair,
                     BufferVar<RestirRcMetaGpu> rc_meta,
                     BufferUInt rc_meta_valid,
                     BufferFloat rc_sum_F,
                     BufferFloat rc_sum_Ltail,
                     BufferVar<RestirX2NeeGpu> x2_nee,
                     UInt pixel_count,
                     UInt pass_id,
                     Var<sensors::RasterLayout> layout) noexcept {
      set_block_size(block_sz);
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const Float4 em_fw = di_em_fw.read(pix);
        const Float p_em = restir_target_pdf(em_fw.xyz(), allow_signed);
        $if(p_em > 0.0f) {
          Float4 cur_di = di_fw.read(pix);
          const Float p_nee = restir_target_pdf(cur_di.xyz(), allow_signed);
          const Float w_nee = p_nee * cur_di.w;
          const Float w_tot = w_nee + p_em;
          const UInt raster = sensors::full_raster_pixel(layout, pix);
          UInt drng = samplers::pcg::mix(raster ^ (pass_id * 0x9e3779b9u + 97u), 11u);
          $if(restir_next_u(drng) * w_tot < p_em) {
            di_fw.write(pix, make_float4(em_fw.xyz(), w_tot / max(p_em, 1.0e-20f)));
            di_geom.write(pix, di_em_geom.read(pix));
          }
          $else {
            cur_di.w = select(0.0f, w_tot / max(p_nee, 1.0e-20f), p_nee > 0.0f);
            di_fw.write(pix, cur_di);
          };
        };

        Float4 gfw = gi_fw.read(pix);
        Float wsum = gi_init_wsum.read(pix);
        UInt grng = gi_init_rng.read(pix);
        Bool rc_sum_won = false;
        $if(rc_meta_valid.read(pix) != 0u) {
          const UInt b3 = pix * 3u;
          const Float3 sF = bidir::sanitize_radiance(make_float3(
              rc_sum_F.read(b3 + 0u), rc_sum_F.read(b3 + 1u), rc_sum_F.read(b3 + 2u)), allow_signed);
          const Float w = restir_target_pdf(sF, allow_signed);
          $if(w > 0.0f) {
            const Float3 sL = bidir::sanitize_radiance(make_float3(
                rc_sum_Ltail.read(b3 + 0u), rc_sum_Ltail.read(b3 + 1u), rc_sum_Ltail.read(b3 + 2u)), allow_signed);
            $if(stream_candidate(wsum, w, grng)) {
              rc_sum_won = true;
              const auto rm = rc_meta.read(pix);
              gfw = make_float4(sF, 0.0f);
              Var<RestirGiGeomGpu> gg{};
              gg.rc_p_pdf = make_float4(rm.rc_p_inst.xyz(), 0.0f);
              gg.rc_ng_inst = make_float4(rm.rc_ng_prim.xyz(), rm.rc_p_inst.w);
              gg.rc_wo_prim = make_float4(rm.rc_wo_meta.xyz(), rm.rc_ng_prim.w);
              gg.L_tail_meta = make_float4(sL, rm.rc_wo_meta.w);
              gg.bary_flags_seed = rm.bary_flags_seed;
              gi_geom.write(pix, gg);
            };
          };
        };
        $if(!rc_sum_won) {
          const auto xn = x2_nee.read(pix);
          $if(as<luisa::uint>(xn.wo_flags.w) != 0u) {
            Var<RestirX2NeeGpu> xn0{};
            xn0.wo_flags = make_float4(0.0f);
            x2_nee.write(pix, xn0);
          };
        };
        const Float phat = restir_target_pdf(gfw.xyz(), allow_signed);
        gfw.w = reuse_weight(wsum, phat);
        gi_fw.write(pix, gfw);
        (void)m_pair;
      };
    };
    k.function()->set_name("restir_pt_init_finalize");
    out.init_finalize_k = scene->device.compile(k, opt);
  }

  if (!out.accum_k) {
    Kernel1D k = [block_sz, allow_signed](
                     BufferFloat direct_emit,
                     BufferFloat4 di_fw,
                     BufferFloat4 gi_fw,
                     BufferFloat accum_rgb,
                     BufferFloat pass_transparency,
                     BufferFloat accum_transparency,
                     BufferFloat4 combined,
                     BufferUInt sample_count,
                     UInt pixel_count,
                     UInt accum_passes) noexcept {
      set_block_size(block_sz);
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const UInt b3 = pix * 3u;
        const Float3 em = make_float3(direct_emit.read(b3 + 0u),
                                      direct_emit.read(b3 + 1u),
                                      direct_emit.read(b3 + 2u));
        const Float4 di = di_fw.read(pix);
        const Float4 gi = gi_fw.read(pix);
        const Float3 pass_c = bidir::sanitize_radiance(em + di.xyz() * di.w + gi.xyz() * gi.w, allow_signed);
        const Float3 prev_a = make_float3(accum_rgb.read(b3 + 0u),
                                          accum_rgb.read(b3 + 1u),
                                          accum_rgb.read(b3 + 2u));
        const Float3 new_a = prev_a + pass_c;
        accum_rgb.write(b3 + 0u, new_a.x);
        accum_rgb.write(b3 + 1u, new_a.y);
        accum_rgb.write(b3 + 2u, new_a.z);
        const Float raw_t = pass_transparency.read(pix);
        const Float pass_t = select(0.0f, max(raw_t, 0.0f), !isnan(raw_t) & !isinf(raw_t));
        const Float new_t = accum_transparency.read(pix) + pass_t;
        accum_transparency.write(pix, new_t);
        combined.write(pix, make_float4(new_a, clamp(new_t, 0.0f, cast<float>(accum_passes))));
        sample_count.write(pix, accum_passes);
      };
    };
    k.function()->set_name("restir_pt_accum");
    out.accum_k = scene->device.compile(k, opt);
  }

  if (!out.trace_primary_k) {
    out.trace_primary_k.emplace().compile(
        scene, exec_cfg, bidir::ResidencyDomain::rays_only,
        "restir_pt_trace_primary", block_sz,
        [scene, is_cpu](scheduler::ReplayStages residency) {
          return [scene, is_cpu, residency](
              BufferVar<bidir::WfTraceRayGpu> rays,
              BufferVar<bidir::WfTraceHitGpu> hits,
              UInt pixel_count) noexcept {
            const UInt pix = dispatch_x();
            $if(pix < pixel_count) {
              hits.write(pix, trace_candidate(scene, rays.read(pix), is_cpu, residency));
            };
          };
        },
        65536u, opt);
  }

  if (queued && !out.trace_closest_gs_k) {
    Kernel1D k = [scene, block_sz, is_cpu](
                     BufferVar<RestirInitWalkGpu> walks,
                     BufferUInt active,
                     BufferVar<bidir::WfTraceHitGpu> hits,
                     BufferUInt counters,
                     UInt cnt_off,
                     UInt reset_off,
                     UInt max_items) noexcept {
      set_block_size(block_sz);
      const UInt n = min(counters.read(cnt_off), max_items);
      UInt tid = dispatch_x();
      $if(tid == 0u) {
        counters.write(reset_off, 0u);
      };
      $while(tid < n) {
        const auto r = continuation_ray(walks.read(active.read(tid)));
        hits.write(tid, trace_candidate(scene, r, is_cpu));
        tid += dispatch_size_x();
      };
    };
    k.function()->set_name("restir_pt_trace_closest_gs");
    out.trace_closest_gs_k = scene->device.compile(k, opt);
  }
}

} // namespace psycles::render::detail::ris
