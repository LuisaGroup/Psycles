#pragma once

#include "../../../schedule/coro/subpath_program.h"
#include "../../../schedule/coro/tasks.h"
#include "../bidir/residency.h"
#include "../bidir/traversal.h"
#include "shift.h"

namespace psycles::render::detail::ris {

// The source reservoir is immutable for this complete reuse pass. Only carry
// the changed segment and the factors evaluated at its new receiver.
struct ShiftEdge {
  Bool valid{false};
  Float3 factor{make_float3(0.f)};
  Float3 origin{make_float3(0.f)};
  Float3 direction{make_float3(0.f, 0.f, 1.f)};
  Float distance{0.f};
  Float pdf{0.f};
  UInt visibility{0u};
};

class ReconnectionProgram {
private:
  scheduler::SubpathProgram<
      Buffer<luisa::float4>, Buffer<RestirPrefixGpu>, Buffer<luisa::float4>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::uint4>,
      Buffer<luisa::float4>, Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<luisa::float4>, Buffer<RestirDiGeomGpu>, Buffer<luisa::float4>,
      Buffer<RestirGiGeomGpu>, Buffer<RestirX2NeeGpu>,
      Buffer<luisa::float4>, Buffer<luisa::float4>,
      RenderKernelParameters, RestirSpatialOffsetsGpu,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      std::uint32_t, std::uint32_t, float, float> _program;

public:
  [[nodiscard]] scheduler::ReplayStages bound_residency() const noexcept {
    return _program.bound_residency();
  }

  [[nodiscard]] auto device_memory_usage() const noexcept {
    return _program.device_memory_usage();
  }

  template<typename Primary, typename Reservoirs>
  void dispatch(Stream &stream, const Primary &dst, const Primary &src,
                const Reservoirs &source, Buffer<luisa::float4> &di,
                Buffer<luisa::float4> &gi, const RenderKernelParameters &params,
                const RestirSpatialOffsetsGpu &offsets, std::uint32_t width,
                std::uint32_t height, std::uint32_t direction, std::uint32_t pass_id, float tau_r, float d_min) {
    const auto div = core::make_fast_div_u32(width);
    _program.dispatch(stream, width * height, dst.ng_depth, dst.prefix, dst.ns_scale,
                      dst.alb, dst.wi_bu, dst.ip_bv, src.ng_depth, dst.fb, src.fb,
                      source.di_fw, source.di_geom, source.gi_fw, source.gi_geom,
                      source.x2_nee, di, gi, params, offsets, width, height,
                      div.mul, div.shift, direction, pass_id, tau_r, d_min);
  }

  void compile(const std::shared_ptr<SceneData> &scene, CameraProjection proj,
               const bidir::BidirLightMeta &light_meta, bool has_non_lambertian,
               const PathKernelExecutorConfig &execution,
               bidir::BidirSurfaceContextOptions surf_opts) {
    const auto allow_signed = bidir::bidir_scene_may_have_ray_portal(*scene);
    bidir::compile_staged_subpath(
        _program, scene, execution, "restir_reconnect",
        [&](PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
          return [scene, proj, light_meta = light_meta.with_residency(residency),
                  allow_signed, has_non_lambertian, cuts, residency,
                  options = surf_opts.without_lod_telemetry().with_residency(residency)](
              BufferFloat4 ng_depth, BufferVar<RestirPrefixGpu> prefixes,
              BufferFloat4 ns_scale, BufferFloat4 albedo, BufferFloat4 wi_bary,
              BufferUInt4 hit, BufferFloat4 source_ng, BufferUInt flags, BufferUInt source_flags,
              BufferFloat4 di_fw, BufferVar<RestirDiGeomGpu> di_geom, BufferFloat4 gi_fw,
              BufferVar<RestirGiGeomGpu> gi_geom, BufferVar<RestirX2NeeGpu> x2_nee,
              BufferFloat4 shift_di, BufferFloat4 shift_gi, Var<RenderKernelParameters> params,
              Var<RestirSpatialOffsetsGpu> off, UInt width, UInt height, UInt w_mul,
              UInt w_shift, UInt direction, UInt pass_id, Float tau_r, Float d_min) noexcept {
            // Direct and indirect reconnections have different visibility
            // semantics. Only a sampled light segment can carry a filter.
            Callable<luisa::float4(luisa::uint, luisa::uint2, luisa::uint2, luisa::uint,
                                   luisa::float3, luisa::float3, float, luisa::float3)> direct =
                [&](UInt src_pix, UInt2 receiver, UInt2 history, UInt visibility,
                    Float3 origin, Float3 rd, Float distance, Float3 factor) {
              maybe_suspend(cuts, "restir_di_visibility");
              const auto src = di_geom.read(src_pix);
              Float3 tr = make_float3(1.f);
              $if(distance > 0.f) {
                const auto ray = make_ray(origin, rd, 0.f, distance);
                tr = restir_shift_transmittance(
                    scene, params, ray, receiver.x, receiver.y, as<luisa::uint>(src.rc_ng_inst.w),
                    as<luisa::uint>(src.L_tail_prim.w), visibility,
                    (src.flags_pad.x & kRcFlagIsNee) != 0u, [&] { return history; }, options,
                    {sensors::full_raster_pixel(params, src_pix), pass_id});
              };
              Float4 result = make_float4(0.f);
              $if(!bidir::is_black(tr)) {
                const auto f = bidir::sanitize_radiance(factor * src.L_tail_prim.xyz() * tr, allow_signed);
                $if(!bidir::is_zero_radiance(f, allow_signed)) { result = make_float4(f, 1.f); };
              };
              return result;
            };
            Callable<luisa::float4(luisa::uint, luisa::uint2, luisa::uint2, luisa::uint, luisa::float3,
                                   luisa::float3, float, luisa::float3, float)> indirect =
                [&](UInt src_pix, UInt2 receiver, UInt2 history, UInt visibility, Float3 origin,
                    Float3 rd, Float distance, Float3 factor, Float pdf) {
              maybe_suspend(cuts, "restir_gi_visibility");
              const auto src = gi_geom.read(src_pix);
              Bool visible = true;
              $if(distance > 0.f) {
                const auto ray = make_ray(origin, rd, 0.f, distance);
                const Float3 tr = restir_scatter_transmittance(
                    scene, params, ray, receiver.x, receiver.y, as<luisa::uint>(src.rc_ng_inst.w),
                    as<luisa::uint>(src.rc_wo_prim.w), visibility, [&] { return history; }, options,
                    {sensors::full_raster_pixel(params, src_pix), pass_id});
                visible = !bidir::is_black(tr);
                if (options.media) { factor *= tr; }
              };
              Float4 result = make_float4(0.f);
              $if(visible) {
                const auto rc = restir_meta_type(as<luisa::uint>(src.L_tail_meta.w));
                const auto src_flags = as<luisa::uint>(src.bary_flags_seed.z);
                $if((rc == kRcDirectLight) | ((src_flags & kRcFlagX2Lambert) != 0u)) {
                  const auto f = bidir::sanitize_radiance(factor * src.L_tail_meta.xyz(), allow_signed);
                  $if(!bidir::is_zero_radiance(f, allow_signed)) { result = make_float4(f, 1.f); };
                }
                $else {
                  if (has_non_lambertian) {
                    maybe_suspend(cuts, "restir_x2");
                    const auto xn = x2_nee.read(src_pix);
                    const UInt xn_flags = as<luisa::uint>(xn.wo_flags.w);
                    const Float3 wi_new = -rd;
                    const auto x2_limits = bidir::bidir_state_limits(params, options.surface_reflection_limit);
                    const Float x2_min_pdf = pdf;
                    bidir::BidirSurfaceEvalInput x2_eval{};
                    x2_eval.minimum_bsdf_pdf =
                        select(std::numeric_limits<float>::max(), x2_min_pdf, x2_min_pdf > 0.0f);
                    bidir::BidirSurfaceContext surf_ctx{scene, params, proj, options};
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
                          const Float3 F_sh = bidir::sanitize_radiance(factor * sum_x2, allow_signed);
                          $if(!bidir::is_zero_radiance(F_sh, allow_signed)) {
                            result = make_float4(F_sh, 1.0f);
                          };
                        },
                        x2_eval);
                  }
                };
              };
              return result;
            };

            maybe_suspend(cuts, "restir_receiver");
            const UInt pix = dispatch_x();
            const UInt py = core::device::fast_div_u32(pix, w_mul, w_shift);
            const UInt px = pix - py * width;
            // Temporal passes take the same pixel in the other frame, one
            // direction per invocation. Spatial passes visit k XOR neighbours.
            const Bool temporal = off.k_count == 0u;
            const UInt count = select(off.k_count, 1u, temporal);
            const UInt stride = select(off.k_count, 2u, temporal);
            const UInt base = restir_shift_slot(pix, stride, direction);
            const auto neighbor = [&](UInt k, Bool &inside, UInt &source) {
              $if(temporal) {
                inside = true;
                source = pix;
              }
              $else { restir_xor_pair_pixel(px, py, width, height, off, k, inside, source); };
            };
            const auto fb = flags.read(pix);
            const auto ng = ng_depth.read(pix);
            const auto fl = restir_prim_flags(fb);
            UInt mask = 0u;
            UInt scan = 0u;
            $while(scan < count) {
              Bool inside = false;
              UInt src = 0u;
              neighbor(scan, inside, src);
              $if(inside & ((fl & kPrimHasRough) != 0u)) {
                $if(restir_primary_similar_soa(ng, fb, source_ng.read(src), source_flags.read(src))) {
                  mask |= 1u << scan;
                };
              };
              // A receiver which yields no closure must not inherit a
              // stale result from the previous reuse round.
              shift_di.write(base + scan, make_float4(0.f));
              shift_gi.write(base + scan, make_float4(0.f));
              scan += 1u;
            };
            $if(mask == 0u) { $return(); };
            const auto prefix = prefixes.read(pix);
            const Float3 y_p = prefix.position_beta_x.xyz();
            const Float3 y_beta = restir_throughput(prefix);
            const auto id = hit.read(pix);
            const UInt y_b = restir_prim_bounce(fb);
            const bidir::SurfaceHistory incident{prefix.history};
            const auto limits = bidir::bidir_state_limits(params, options.surface_reflection_limit);
            const auto evaluate = [&](auto &&eval) {
              UInt k = 0u;
              $while(k < count) {
                $if((mask & (1u << k)) != 0u) {
                  Bool inside = false;
                  UInt source = 0u;
                  neighbor(k, inside, source);
                  ShiftEdge di, gi;
                  $if(restir_target_pdf(di_fw.read(source).xyz(), allow_signed) > 0.f) {
                    const auto sdi = di_geom.read(source);
                    const auto flags = sdi.flags_pad;
                    Float3 f = make_float3(0.f);
                    UInt vis = 0u;
                    eval(restir_di_target_dir(y_p, sdi), flags.z,
                         select(UInt{kInvalidId}, flags.w,
                                ((flags.x & kRcFlagIsNee) != 0u) | (flags.y != kInvalidId)),
                         Bool{false}, f, di.pdf, vis);
                    shifted_prefix<RestirDiGeomGpu>(
                        scene, light_meta, y_p, ng.xyz(), y_beta, f, di.pdf, sdi, 0.f,
                        di.valid, di.factor, di.origin, di.direction, di.distance,
                        bidir::bidir_instance_source_object(scene, id.x));
                    di.visibility = restir_lobe_reconnection_visibility(flags.x, vis);
                  };
                  $if(restir_target_pdf(gi_fw.read(source).xyz(), allow_signed) > 0.f) {
                    const auto sgi = gi_geom.read(source);
                    const auto type = restir_meta_type(as<luisa::uint>(sgi.L_tail_meta.w));
                    $if((type == kRcDirectLight) | (type == kRcDirectSurface)) {
                      Float3 f = make_float3(0.f);
                      UInt vis = 0u;
                      eval(restir_rc_target_dir(y_p, sgi), UInt{shaders::shader_use_mis},
                           UInt{kInvalidId}, type == kRcDirectSurface, f, gi.pdf, vis);
                      shifted_prefix<RestirGiGeomGpu>(
                          scene, light_meta, y_p, ng.xyz(), y_beta, f, gi.pdf, sgi, d_min,
                          gi.valid, gi.factor, gi.origin, gi.direction, gi.distance);
                      gi.visibility = restir_lobe_reconnection_visibility(
                          as<luisa::uint>(sgi.bary_flags_seed.z), vis);
                    };
                  };
                  Float4 out_di = make_float4(0.f);
                  Float4 out_gi = make_float4(0.f);
                  scheduler::await_tasks(cuts, [&](auto &&job) {
                    job("direct", [&] {
                      $if(di.valid) {
                        out_di = direct(source, id.xy(), prefix.history, di.visibility,
                                        di.origin, di.direction, di.distance, di.factor);
                      };
                    });
                    job("indirect", [&] {
                      $if(gi.valid) {
                        out_gi = indirect(source, id.xy(), prefix.history, gi.visibility, gi.origin,
                                          gi.direction, gi.distance, gi.factor, gi.pdf);
                      };
                    });
                  });
                  shift_di.write(base + k, out_di);
                  shift_gi.write(base + k, out_gi);
                };
                k += 1u;
              };
            };
            $if((fl & kPrimPureLambert) != 0u) {
              const auto ns_sc = ns_scale.read(pix);
              const auto y_alb = albedo.read(pix).xyz();
              const Bool refl_lim_ok = (limits.surface_reflection_limit == 0u)
                                            ? Bool{true}
                                            : Bool{1u < limits.surface_reflection_limit};
              evaluate([&](Float3 dir_y, UInt l_flags, UInt l_obj, Bool is_rc_surf,
                           Float3 &f_r, Float &pdf_r, UInt &vis_r) noexcept {
                const Bool allowed =
                    !is_rc_surf | (y_b != 1u) |
                    ((1u < limits.maximum) & (1u < limits.maximum_diffuse) & refl_lim_ok);
                const Float cos_o = max(dot(ns_sc.xyz(), dir_y), 0.0f);
                const Float diff_scale = bidir::bidir_diffuse_light_scale(*scene, l_flags, l_obj);
                f_r = select(make_float3(0.0f), y_alb * (kInvPi * cos_o * diff_scale), allowed);
                pdf_r = select(0.0f, ns_sc.w * (kInvPi * cos_o), allowed);
                vis_r = UInt{kRestirDiffuseVisibility};
              });
            }
            $else {
              if (has_non_lambertian) {
                const auto wi_bu = wi_bary.read(pix);
                const auto bary = make_float2(wi_bu.w, as<float>(id.z));
                bidir::BidirSurfaceContext surf_ctx{scene, params, proj, options};
                bidir::bidir_with_surface_svm_at(
                    scene, surf_ctx, params, y_p, id.x, id.y, bary, wi_bu.xyz(),
                    [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                        const shaders::TransformState &, const shaders::TriangleVertices &,
                        const shaders::TriangleNormals &, Bool) noexcept {
                      evaluate([&](Float3 dir_y, UInt l_flags, UInt l_obj, Bool is_rc_surf,
                                   Float3 &f_r, Float &pdf_r, UInt &vis_r) noexcept {
                        const Bool apply_lobe = is_rc_surf & (y_b == 1u);
                        const auto ev = partitioned_bsdf::evaluate_partition(
                            surf_ctx, sd, pool, dir_y, Bool{true}, tau_r, l_flags, l_obj,
                            &incident, &limits, apply_lobe);
                        f_r = ev.f_cos;
                        pdf_r = ev.pdf_w;
                        vis_r = ev.traversal_visibility;
                      });
                    });
              }
            };
          };
        }, {"restir_receiver"});
  }
};

} // namespace psycles::render::detail::ris
