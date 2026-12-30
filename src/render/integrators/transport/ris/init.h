#pragma once

#include "../../../samplers/pcg.h"
#include "../../../schedule/coro/coro_transitions.h"
#include "candidate.h"
#include "../bidir/residency.h"
#include "shift.h"
#include "../../../sensors/raster_layout.h"

#include <memory>
#include <optional>

namespace psycles::render::detail::ris {

using luisa::compute::isinf;
using luisa::compute::isnan;

struct RestirInitAuxKernels {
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
};

inline void restir_compile_init_aux_kernels(
    const std::shared_ptr<SceneData> &scene, bool is_cpu,
    const ShaderOption &opt, RestirInitAuxKernels &out) {
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;
  const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);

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
}

} // namespace psycles::render::detail::ris
