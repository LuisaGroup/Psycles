#pragma once

#include "bidir_traversal.h"
#include "bidir_common.h"
#include "bidir_light.h"
#include "bidir_surface.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/transport/transport.h>

namespace psycles::luisa_backend::detail::bidir {

struct BidirConnectResult {
  luisa::float3 L{};
  luisa::float3 splat_L{};
  luisa::float2 splat_pixel{};
  luisa::uint splat_px{};
  luisa::uint splat_py{};
  bool is_splat{};
  BidirVertexGpu sampled_v0{};
};

} // namespace psycles::luisa_backend::detail::bidir

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirConnectResult,
             L, splat_L, splat_pixel, splat_px, splat_py, is_splat, sampled_v0){};

namespace psycles::luisa_backend::detail::bidir {

// Convert solid-angle PDF at `from` toward `to` into area PDF at `to`.
[[nodiscard]] inline Float bidir_convert_pdf(
    Float pdf_w,
    const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &to) noexcept {
  Float result = 0.0f;
  const Bool to_inf = (unpack_type(to.packed_type_flags) == kVertLight) &
                      has_flag(to, kFlagInfiniteLight);
  $if(to_inf) {
    result = pdf_w;
  }
  $else {
    const Float3 d = to.p - from.p;
    const Float d2 = dot(d, d);
    $if(d2 > 1.0e-12f) {
      const Float inv_d = rsqrt(d2);
      const Float3 dir = d * inv_d;
      const Bool on_surf = unpack_type(to.packed_type_flags) != kVertCamera;
      const Float cos_to = select(1.0f, abs(dot(to.ng, dir)), on_surf);
      result = pdf_w * cos_to / d2;
    };
  };
  return result;
}

[[nodiscard]] inline Float bidir_remap0(Float v) noexcept {
  return select(1.0f, v, v != 0.0f);
}

// Compute solid-angle PDF at vertex `v` with explicit incoming direction `wi_dir`
// scattering toward `target` (using SVM evaluation).
[[nodiscard]] inline Float bidir_eval_vertex_pdf_area(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const Var<BidirVertexGpu> &v,
    Float3 wi_dir,
    const Var<BidirVertexGpu> &target,
    BsdfTransport transport) noexcept {
  Float pdf_area = 0.0f;
  const UInt vtype = unpack_type(v.packed_type_flags);
  $if(vtype == kVertCamera) {
    const Float3 d = target.p - v.p;
    const Float d2 = dot(d, d);
    $if(d2 > 1.0e-12f) {
      const Float3 dir = d * rsqrt(d2);
      const Float pdf_w = bidir_camera_pdf_we_dir(cam, dir);
      pdf_area = bidir_convert_pdf(pdf_w, v, target);
    };
  }
  $elif(vtype == kVertSurface) {
    $if(!has_flag(v, kFlagDelta)) {
      const Float3 d = target.p - v.p;
      const Float d2 = dot(d, d);
      $if(d2 > 1.0e-12f) {
        const Float3 wo_target = d * rsqrt(d2);
        Float pdf_w = 0.0f;
        bidir_with_surface_svm(
            scene, surf_ctx, params, v.inst_id, v.prim_id, v.bary, wi_dir,
            [&](cycles_svm::ShaderData &sd,
                const cycles_svm::ClosurePool &pool,
                const cycles_svm::TransformState &,
                const cycles_svm::TriangleVertices &,
                const cycles_svm::TriangleNormals &,
                Bool) noexcept {
              const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, wo_target, transport);
              pdf_w = ev.pdf_w;
            });
        pdf_area = bidir_convert_pdf(pdf_w, v, target);
      };
    };
  };
  return pdf_area;
}

// Compute reverse area PDF at `target` for light origin/direction densities.
[[nodiscard]] inline Float bidir_eval_light_pdf_dir_area(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirLightMeta &light_meta,
    const Var<BidirVertexGpu> &v_light,
    const Var<BidirVertexGpu> &target) noexcept {
  Float pdf_area = 0.0f;
  const Float3 d = target.p - v_light.p;
  const Float d2 = dot(d, d);
  $if(d2 > 1.0e-12f) {
    const Float3 dir = d * rsqrt(d2);
    const auto lp = bidir_light_pdf_le(scene, light_meta, v_light, dir);
    $if(has_flag(v_light, kFlagInfiniteLight)) {
      pdf_area = lp.pdf_pos * abs(dot(target.ng, dir));
    }
    $else {
      pdf_area = bidir_convert_pdf(lp.pdf_dir, v_light, target);
    };
  };
  return pdf_area;
}

[[nodiscard]] inline Float bidir_eval_light_origin_pdf(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirLightMeta &light_meta,
    const Var<BidirVertexGpu> &v_light,
    const Var<BidirVertexGpu> &prev_on_cam) noexcept {
  Float3 dir = -prev_on_cam.wo;
  const Float3 d = prev_on_cam.p - v_light.p;
  const Float d2 = dot(d, d);
  $if(d2 > 1.0e-12f) {
    dir = d * rsqrt(d2);
  };
  const auto lp = bidir_light_pdf_le(scene, light_meta, v_light, dir);
  return select(lp.pdf_pos, lp.pdf_dir, has_flag(v_light, kFlagInfiniteLight));
}

// Generate camera subpath into `cam_verts[base .. base + max_verts)`. Returns vertex count.
template <typename SamplerT>
[[nodiscard]] UInt bidir_generate_camera_subpath(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    UInt px,
    UInt py,
    Float2 sub_u,
    UInt max_verts,
    const BufferVar<BidirVertexGpu> &cam_verts,
    UInt base,
    SamplerT &sampler,
    bool disable_rr = false) noexcept {
  UInt n_verts = 0u;
  $if(max_verts == 0u) {
    n_verts = 0u;
  }
  $else {
    const auto cam_ray = bidir_camera_generate_ray(cam, px, py, sub_u);
    $if(cam_ray.valid) {
      Var<BidirVertexGpu> v0{};
      v0.p = cam_ray.origin;
      v0.ng = cam.cam_forward;
      v0.ns = cam.cam_forward;
      v0.wo = make_float3(0.0f);
      v0.beta = make_float3(1.0f);
      v0.pdf_fwd = 1.0f;
      v0.pdf_rev = 0.0f;
      v0.spec_eta = 1.0f;
      v0.inst_id = kInvalidId;
      v0.prim_id = kInvalidId;
      v0.light_dist_idx = kInvalidId;
      v0.packed_type_flags = pack_type_flags(kVertCamera, 0u);
      cam_verts.write(base + 0u, v0);
      n_verts = 1u;

      Float3 ray_o = cam_ray.origin;
      Float3 ray_d = cam_ray.dir;
      Float3 beta = make_float3(1.0f);
      Float pdf_fwd = cam_ray.pdf_we_dir;
      UInt skip_inst = kInvalidId;
      UInt skip_prim = kInvalidId;

      $while(n_verts < max_verts) {
        const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
        const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
        const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
        const auto al_hit = bidir_intersect_analytic_area_light(
            scene, light_meta, ray_o, ray_d, tri_t);
        $if(al_hit.valid) {
          Var<BidirVertexGpu> prev = cam_verts.read(base + n_verts - 1u);
          Var<BidirVertexGpu> vl{};
          vl.p = al_hit.hit_p;
          vl.ng = al_hit.ng;
          vl.ns = al_hit.ng;
          vl.wo = -ray_d;
          vl.beta = beta;
          const Float3 d_prev = vl.p - prev.p;
          const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
          const Float cos_here = abs(dot(al_hit.ng, -ray_d));
          $if(n_verts == 1u) {
            vl.pdf_fwd = select(pdf_fwd * cos_here / d2, pdf_fwd, cam.is_ortho != 0u);
          }
          $else {
            vl.pdf_fwd = select(0.0f, pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta));
          };
          vl.pdf_rev = 0.0f;
          vl.spec_eta = 1.0f;
          vl.inst_id = kInvalidId;
          vl.prim_id = kAnalyticLightTag | al_hit.light_idx;
          vl.light_dist_idx = al_hit.shader_id;
          vl.packed_type_flags = pack_type_flags(kVertLight, kFlagEmissive);
          cam_verts.write(base + n_verts, vl);
          n_verts += 1u;
          $break;
        };
        $if(!!hit->miss()) {
          // Missed into environment/background.
          if (light_meta.has_background) {
            Var<BidirVertexGpu> venv{};
            venv.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
            venv.ng = -ray_d;
            venv.ns = -ray_d;
            venv.wo = -ray_d;
            venv.beta = beta;
            venv.pdf_fwd = pdf_fwd;
            venv.pdf_rev = 0.0f;
            venv.spec_eta = 1.0f;
            venv.inst_id = kInvalidId;
            venv.prim_id = kInvalidId;
            venv.light_dist_idx = 0u;
            venv.packed_type_flags = pack_type_flags(kVertLight, kFlagInfiniteLight | kFlagEmissive);
            cam_verts.write(base + n_verts, venv);
            n_verts += 1u;
          }
          $break;
        };

        const Float hit_t = hit->committed_ray_t;
        const Float3 hit_p = ray_o + ray_d * hit_t;
        const UInt hit_inst = hit.inst;
        const UInt hit_prim = hit.prim;
        const Float2 hit_bary = hit.bary;
        const Float3 wi_to_prev = -ray_d;

        Var<BidirVertexGpu> v{};
        v.p = hit_p;
        v.wo = wi_to_prev;
        v.beta = beta;
        v.inst_id = hit_inst;
        v.prim_id = hit_prim;
        v.bary = hit_bary;
        v.light_dist_idx = kInvalidId;
        v.pdf_rev = 0.0f;
        v.spec_eta = 1.0f;

        Float3 next_o = make_float3(0.0f);
        Float3 next_d = make_float3(0.0f);
        Float3 next_beta = make_float3(0.0f);
        Float next_pdf_fwd = 0.0f;
        Bool keep_going = false;

        const UInt cur_idx = n_verts;
        Var<BidirVertexGpu> prev = cam_verts.read(base + cur_idx - 1u);

        bidir_with_ray_hit_svm(
            scene, surf_ctx, params, ray, hit_inst, hit_prim, hit_bary, hit_t,
            [&](cycles_svm::ShaderData &sd,
                const cycles_svm::ClosurePool &pool,
                const cycles_svm::TransformState &transforms,
                const cycles_svm::TriangleVertices &verts,
                const cycles_svm::TriangleNormals &norms,
                Bool backfacing) noexcept {
              const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
              v.ng = dg.ng;
              v.ns = dg.ns;
              UInt flags = 0u;
              $if(backfacing) { flags |= kFlagBackfacing; };
              $if(dg.smooth) { flags |= kFlagSmooth; };

              const Float3 em = bidir_shader_emission_radiance(sd);
              $if(!is_black(em)) {
                flags |= kFlagEmissive | kFlagTwoSidedLight;
                v.light_dist_idx = sd.shader;
              };

              const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
              // Emissive surfaces have continuous area density, not a delta BSDF.
              $if(!connectable & is_black(em)) {
                flags |= kFlagDelta;
              };
              v.packed_type_flags = pack_type_flags(kVertSurface, flags);

              // Compute forward area PDF from prev to v.
              const Float3 d_prev = v.p - prev.p;
              const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
              const Float cos_here = abs(dot(v.ng, wi_to_prev));
              $if(cur_idx == 1u) {
                v.pdf_fwd = select(pdf_fwd * cos_here / d2, pdf_fwd, cam.is_ortho != 0u);
              }
              $else {
                v.pdf_fwd = select(0.0f, pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta));
              };

              // Sample next bounce if budget remains.
              $if(cur_idx + 1u < max_verts) {
                const Float3 u3 = sampler.next_float3();
                const auto bs = bidir_bsdf_sample(
                    surf_ctx, sd, pool, u3, physical_radiance);
                $if(bs.valid & (bs.pdf_w > 0.0f)) {
                  const Float3 cand_beta = beta * bs.weight;
                  $if(is_finite3(cand_beta) & !is_black(cand_beta)) {
                    next_d = bs.wo;
                    next_o = offset_ray_origin_dir(v.p, v.ng, next_d);
                    next_beta = cand_beta;
                    next_pdf_fwd = bs.pdf_w;
                    v.spec_eta = bs.eta;
                    $if(bs.is_delta) {
                      const UInt df = select(kFlagDelta, kFlagDelta | kFlagSpecTransmit, bs.is_transmit);
                      v.packed_type_flags = pack_type_flags(kVertSurface, flags | df);
                      next_pdf_fwd = 0.0f;
                    }
                    $else {
                      // Precompute reverse area PDF at prev (with prev->v flipped).
                      $if(cur_idx >= 2u) {
                        const auto saved_wi = sd.wi;
                        sd.wi = next_d;
                        const auto rev_ev = bidir_bsdf_eval(
                            surf_ctx, sd, pool, wi_to_prev, physical_radiance);
                        sd.wi = saved_wi;
                        prev.pdf_rev = bidir_convert_pdf(rev_ev.pdf_w, v, prev);
                      };
                    };
                    keep_going = true;
                  };
                };
              };
            });

        $if(cur_idx >= 2u) {
          cam_verts.write(base + cur_idx - 1u, prev);
        };
        cam_verts.write(base + cur_idx, v);
        n_verts += 1u;

        $if(!keep_going) {
          $break;
        };

        // Russian roulette after depth 3.
        if (!disable_rr) {
          $if(n_verts >= 4u) {
            const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
            $if(sampler.next_float() > q) {
              $break;
            };
            next_beta /= q;
          };
        }

        ray_o = next_o;
        ray_d = next_d;
        beta = next_beta;
        pdf_fwd = next_pdf_fwd;
        skip_inst = hit_inst;
        skip_prim = hit_prim;
      };
    };
  };
  return n_verts;
}

// Generate light subpath into `light_verts[base .. base + max_verts)`. Returns vertex count.
template <typename SamplerT>
[[nodiscard]] UInt bidir_generate_light_subpath(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    UInt max_verts,
    const BufferVar<BidirVertexGpu> &light_verts,
    UInt base,
    SamplerT &sampler,
    bool disable_rr = false) noexcept {
  UInt n_verts = 0u;
  $if((max_verts > 0u) & (light_meta.light_dist_count > 0u)) {
    const Float u_light = sampler.next_float();
    const Float2 u_pos = sampler.next_float2();
    const Float2 u_dir = sampler.next_float2();
    const auto le = bidir_light_sample_le(scene, light_meta, u_light, u_pos, u_dir);
    $if(le.valid & (le.pdf_pos > 0.0f) & (le.pdf_dir > 0.0f)) {
      const Float cos_l = select(max(0.0f, dot(le.ng, le.dir)),
                                 abs(dot(le.ng, le.dir)),
                                 le.two_sided);
      const Float cos_factor = select(cos_l, 1.0f, le.is_infinite | le.is_delta);
      const Float3 beta0 = le.Le * (cos_factor / (le.pdf_pos * le.pdf_dir));
      $if(is_finite3(beta0) & !is_black(beta0)) {
        UInt flags0 = kFlagEmissive;
        $if(le.is_delta) { flags0 |= kFlagDelta; };
        $if(le.is_infinite) { flags0 |= kFlagInfiniteLight; };
        $if(le.two_sided) { flags0 |= kFlagTwoSidedLight; };

        Var<BidirVertexGpu> v0{};
        v0.p = le.origin;
        v0.ng = le.ng;
        v0.ns = le.ng;
        v0.wo = le.dir;
        v0.beta = beta0;
        v0.pdf_fwd = select(le.pdf_pos, le.pdf_dir, le.is_infinite);
        v0.pdf_rev = 0.0f;
        v0.spec_eta = 1.0f;
        v0.inst_id = kInvalidId;
        v0.prim_id = le.light_prim;
        v0.light_dist_idx = le.shader_id;
        v0.packed_type_flags = pack_type_flags(kVertLight, flags0);
        light_verts.write(base + 0u, v0);
        n_verts = 1u;

        Float3 ray_o = select(offset_ray_origin_dir(le.origin, le.ng, le.dir),
                              le.origin, le.is_infinite);
        Float3 ray_d = le.dir;
        Float3 beta = beta0;
        Float pdf_fwd_dir = select(le.pdf_dir, le.pdf_pos, le.is_infinite);
        Bool prev_is_inf = le.is_infinite;
        UInt skip_inst = kInvalidId;
        UInt skip_prim = kInvalidId;

        $while(n_verts < max_verts) {
          const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
          const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
          $if(!!hit->miss()) {
            $break;
          };
          const Float hit_t = hit->committed_ray_t;
          const Float3 hit_p = ray_o + ray_d * hit_t;
          const UInt hit_inst = hit.inst;
          const UInt hit_prim = hit.prim;
          const Float2 hit_bary = hit.bary;
          const Float3 wi_to_prev = -ray_d;

          Var<BidirVertexGpu> v{};
          v.p = hit_p;
          v.wo = wi_to_prev;
          v.beta = beta;
          v.inst_id = hit_inst;
          v.prim_id = hit_prim;
          v.bary = hit_bary;
          v.light_dist_idx = kInvalidId;
          v.pdf_rev = 0.0f;
          v.spec_eta = 1.0f;

          Float3 next_o = make_float3(0.0f);
          Float3 next_d = make_float3(0.0f);
          Float3 next_beta = make_float3(0.0f);
          Float next_pdf_dir = 0.0f;
          Bool keep_going = false;

          const UInt cur_idx = n_verts;
          Var<BidirVertexGpu> prev = light_verts.read(base + cur_idx - 1u);

          bidir_with_ray_hit_svm(
              scene, surf_ctx, params, ray, hit_inst, hit_prim, hit_bary, hit_t,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &transforms,
                  const cycles_svm::TriangleVertices &verts,
                  const cycles_svm::TriangleNormals &norms,
                  Bool backfacing) noexcept {
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                v.ng = dg.ng;
                v.ns = dg.ns;
                UInt flags = 0u;
                $if(backfacing) { flags |= kFlagBackfacing; };
                $if(dg.smooth) { flags |= kFlagSmooth; };

                const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
                $if(!connectable) { flags |= kFlagDelta; };
                v.packed_type_flags = pack_type_flags(kVertSurface, flags);

                const Float3 d_prev = v.p - prev.p;
                const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
                const Float cos_here = abs(dot(v.ng, wi_to_prev));
                $if(cur_idx == 1u) {
                  v.pdf_fwd = select(pdf_fwd_dir * cos_here / d2,
                                     pdf_fwd_dir * cos_here,
                                     prev_is_inf);
                }
                $else {
                  v.pdf_fwd = select(0.0f, pdf_fwd_dir * cos_here / d2, !has_flag(prev, kFlagDelta));
                };

                $if(cur_idx + 1u < max_verts) {
                  const Float3 u3 = sampler.next_float3();
                  const auto bs = bidir_bsdf_sample(
                      surf_ctx, sd, pool, u3, adjoint_importance);
                  $if(bs.valid & (bs.pdf_w > 0.0f)) {
                    const Float3 cand_beta = beta * bs.weight;
                    $if(is_finite3(cand_beta) & !is_black(cand_beta)) {
                      next_d = bs.wo;
                      next_o = offset_ray_origin_dir(v.p, v.ng, next_d);
                      next_beta = cand_beta;
                      next_pdf_dir = bs.pdf_w;
                      v.spec_eta = bs.eta;
                      $if(bs.is_delta) {
                        const UInt df = select(kFlagDelta, kFlagDelta | kFlagSpecTransmit, bs.is_transmit);
                        v.packed_type_flags = pack_type_flags(kVertSurface, flags | df);
                        next_pdf_dir = 0.0f;
                      }
                      $else {
                        $if(cur_idx >= 1u) {
                          const auto saved_wi = sd.wi;
                          sd.wi = next_d;
                          const auto rev_ev = bidir_bsdf_eval(
                              surf_ctx, sd, pool, wi_to_prev, adjoint_importance);
                          sd.wi = saved_wi;
                          prev.pdf_rev = bidir_convert_pdf(rev_ev.pdf_w, v, prev);
                        };
                      };
                      keep_going = true;
                    };
                  };
                };
              });

          $if(cur_idx >= 1u) {
            light_verts.write(base + cur_idx - 1u, prev);
          };
          light_verts.write(base + cur_idx, v);
          n_verts += 1u;
          prev_is_inf = false;

          $if(!keep_going) {
            $break;
          };

          if (!disable_rr) {
            $if(n_verts >= 4u) {
              const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
              $if(sampler.next_float() > q) {
                $break;
              };
              next_beta /= q;
            };
          }

          ray_o = next_o;
          ray_d = next_d;
          beta = next_beta;
          pdf_fwd_dir = next_pdf_dir;
          skip_inst = hit_inst;
          skip_prim = hit_prim;
        };
      };
    };
  };
  return n_verts;
}

// Zero-SVM balance-heuristic MIS weight for coalesced SoA wavefront kernels.
// Caller supplies reverse PDFs computed inside its single SVM callback at pt and qs.
[[nodiscard]] inline Float bidir_mis_weight_precomputed(
    const BidirLightMeta &light_meta,
    const BufferVar<BidirVertexGpu> &light_verts,
    UInt light_base,
    const BufferVar<BidirVertexGpu> &cam_verts,
    UInt cam_base,
    UInt vert_stride,
    const Var<BidirVertexGpu> &sampled_end,
    UInt s,
    UInt t,
    Float pt_rev,
    Float pt_minus_rev,
    Float qs_rev,
    Float qs_minus_rev,
    Bool pt_delta,
    Bool qs_delta) noexcept {
  Float weight = 1.0f;
  $if(s + t > 2u) {
    const Var<BidirVertexGpu> pt = cam_verts.read(cam_base + (t - 1u) * vert_stride);
    const Bool unguided_env_s0 =
        (s == 0u) & has_flag(pt, kFlagInfiniteLight) &
        (pt.prim_id == kInvalidId) & Bool{light_meta.has_env_in_dist == 0u};
    $if(!unguided_env_s0) {
      Float sum_ri = 0.0f;

      // Walk along camera subpath
      {
        Float ri = 1.0f;
        Int i = cast<int>(t) - 1;
        $while(i > 0) {
          const UInt ui = cast<luisa::uint>(i);
          const auto vi = cam_verts.read(cam_base + ui * vert_stride);
          const Float fi = vi.pdf_fwd;
          const Float r_i = select(select(vi.pdf_rev, pt_minus_rev, (t >= 2u) & (ui == t - 2u)),
                                   pt_rev, ui == t - 1u);
          const Bool di = select(has_flag(vi, kFlagDelta), pt_delta, ui == t - 1u);
          ri *= bidir_remap0(r_i) / bidir_remap0(fi);

          const auto vp = cam_verts.read(cam_base + (ui - 1u) * vert_stride);
          const Bool dp = select(has_flag(vp, kFlagDelta), pt_delta, ui - 1u == t - 1u);
          const Bool prev_forbids = (i > 1) & dp;
          $if(!di & !prev_forbids) {
            $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
              sum_ri = 1.0e20f;
              $break;
            };
            sum_ri += ri;
          };
          i -= 1;
        };
      }

      // Walk along light subpath
      $if(sum_ri < 1.0e19f) {
        Float ri = 1.0f;
        Int i = cast<int>(s) - 1;
        $while(i >= 0) {
          const UInt ui = cast<luisa::uint>(i);
          Var<BidirVertexGpu> vi{};
          $if((s == 1u) & (ui == 0u)) { vi = sampled_end; }
          $else { vi = light_verts.read(light_base + ui * vert_stride); };
          const Float fi = vi.pdf_fwd;
          const Float r_i = select(select(vi.pdf_rev, qs_minus_rev, (s >= 2u) & (ui == s - 2u)),
                                   qs_rev, ui == s - 1u);
          const Bool di = select(has_flag(vi, kFlagDelta), qs_delta, ui == s - 1u);
          ri *= bidir_remap0(r_i) / bidir_remap0(fi);

          Bool forbid = di;
          $if(i > 0) {
            const auto vp = light_verts.read(light_base + (ui - 1u) * vert_stride);
            const Bool dp = has_flag(vp, kFlagDelta);
            forbid = di | ((i - 1 > 0) & dp);
          };
          $if(!forbid) {
            $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
              sum_ri = 1.0e20f;
              $break;
            };
            sum_ri += ri;
          };
          i -= 1;
        };
      };

      weight = select(0.0f, 1.0f / (1.0f + sum_ri),
                      !isnan(sum_ri) & !isinf(sum_ri) & (sum_ri < 1.0e19f));
    };
  };
  return weight;
}

// Balance-heuristic MIS weight matching rrender/core/bdpt_core.hpp:513-635.
[[nodiscard]] inline Float bidir_mis_weight(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<BidirVertexGpu> &light_verts,
    UInt light_base,
    const BufferVar<BidirVertexGpu> &cam_verts,
    UInt cam_base,
    const Var<BidirVertexGpu> &sampled_end,
    UInt s,
    UInt t) noexcept {
  Float weight = 1.0f;
  $if(s + t > 2u) {
    const Var<BidirVertexGpu> pt = cam_verts.read(cam_base + t - 1u);
    const Bool unguided_env_s0 =
        (s == 0u) & has_flag(pt, kFlagInfiniteLight) &
        (pt.prim_id == kInvalidId) & Bool{light_meta.has_env_in_dist == 0u};
    $if(!unguided_env_s0) {
      Var<BidirVertexGpu> pt_minus{};
    $if(t >= 2u) { pt_minus = cam_verts.read(cam_base + t - 2u); };
    Var<BidirVertexGpu> qs{};
    $if(s == 1u) { qs = sampled_end; }
    $elif(s >= 2u) { qs = light_verts.read(light_base + s - 1u); };
    Var<BidirVertexGpu> qs_minus{};
    $if(s >= 2u) { qs_minus = light_verts.read(light_base + s - 2u); };

    Float pt_rev = pt.pdf_rev;
    Float pt_minus_rev = select(0.0f, pt_minus.pdf_rev, t >= 2u);
    Float qs_rev = select(0.0f, qs.pdf_rev, s >= 1u);
    Float qs_minus_rev = select(0.0f, qs_minus.pdf_rev, s >= 2u);
    Bool pt_delta = false;
    Bool qs_delta = false;

    $if(s == 1u) {
      qs_delta = has_flag(sampled_end, kFlagDelta);
      qs_rev = bidir_eval_vertex_pdf_area(
          scene, surf_ctx, params, cam, pt, pt.wo, sampled_end, physical_radiance);
      pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, sampled_end, pt);
      $if(t >= 2u) {
        const Float3 wi_from_light = safe_normalize(sampled_end.p - pt.p);
        pt_minus_rev = bidir_eval_vertex_pdf_area(
            scene, surf_ctx, params, cam, pt, wi_from_light, pt_minus, adjoint_importance);
      };
    }
    $elif(t == 1u) {
      qs_rev = bidir_eval_vertex_pdf_area(
          scene, surf_ctx, params, cam, sampled_end, make_float3(0.0f), qs, physical_radiance);
      $if(s >= 2u) {
        const Float3 wi_from_cam = safe_normalize(sampled_end.p - qs.p);
        qs_minus_rev = bidir_eval_vertex_pdf_area(
            scene, surf_ctx, params, cam, qs, wi_from_cam, qs_minus, physical_radiance);
      };
    }
    $elif(s == 0u) {
      pt_delta = has_flag(pt, kFlagDelta);
      $if(t >= 2u) {
        pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, pt, pt_minus);
        pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, pt, pt_minus);
      };
    }
    $else {
      // s >= 2 && t >= 2
      pt_rev = bidir_eval_vertex_pdf_area(
          scene, surf_ctx, params, cam, qs, qs.wo, pt, adjoint_importance);
      qs_rev = bidir_eval_vertex_pdf_area(
          scene, surf_ctx, params, cam, pt, pt.wo, qs, physical_radiance);
      $if(t >= 2u) {
        const Float3 wi_from_qs = safe_normalize(qs.p - pt.p);
        pt_minus_rev = bidir_eval_vertex_pdf_area(
            scene, surf_ctx, params, cam, pt, wi_from_qs, pt_minus, adjoint_importance);
      };
      $if(s >= 2u) {
        const Float3 wi_from_pt = safe_normalize(pt.p - qs.p);
        qs_minus_rev = bidir_eval_vertex_pdf_area(
            scene, surf_ctx, params, cam, qs, wi_from_pt, qs_minus, physical_radiance);
      };
    };

    Float sum_ri = 0.0f;

    // Walk along camera subpath
    {
      Float ri = 1.0f;
      Int i = cast<int>(t) - 1;
      $while(i > 0) {
        const UInt ui = cast<luisa::uint>(i);
        const auto vi = cam_verts.read(cam_base + ui);
        const Float fi = vi.pdf_fwd;
        const Float r_i = select(select(vi.pdf_rev, pt_minus_rev, (t >= 2u) & (ui == t - 2u)),
                                 pt_rev, ui == t - 1u);
        const Bool di = select(has_flag(vi, kFlagDelta), pt_delta, ui == t - 1u);
        ri *= bidir_remap0(r_i) / bidir_remap0(fi);

        const auto vp = cam_verts.read(cam_base + ui - 1u);
        const Bool dp = select(has_flag(vp, kFlagDelta), pt_delta, ui - 1u == t - 1u);
        const Bool prev_forbids = (i > 1) & dp;
        $if(!di & !prev_forbids) {
          $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
            sum_ri = 1.0e20f;
            $break;
          };
          sum_ri += ri;
        };
        i -= 1;
      };
    }

    // Walk along light subpath
    $if(sum_ri < 1.0e19f) {
      Float ri = 1.0f;
      Int i = cast<int>(s) - 1;
      $while(i >= 0) {
        const UInt ui = cast<luisa::uint>(i);
        Var<BidirVertexGpu> vi{};
        $if((s == 1u) & (ui == 0u)) { vi = sampled_end; }
        $else { vi = light_verts.read(light_base + ui); };
        const Float fi = vi.pdf_fwd;
        const Float r_i = select(select(vi.pdf_rev, qs_minus_rev, (s >= 2u) & (ui == s - 2u)),
                                 qs_rev, ui == s - 1u);
        const Bool di = select(has_flag(vi, kFlagDelta), qs_delta, ui == s - 1u);
        ri *= bidir_remap0(r_i) / bidir_remap0(fi);

        Bool forbid = di;
        $if(i > 0) {
          const auto vp = light_verts.read(light_base + ui - 1u);
          const Bool dp = has_flag(vp, kFlagDelta);
          forbid = di | ((i - 1 > 0) & dp);
        };
        $if(!forbid) {
          $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
            sum_ri = 1.0e20f;
            $break;
          };
          sum_ri += ri;
        };
        i -= 1;
      };
    };

      weight = select(0.0f, 1.0f / (1.0f + sum_ri), !isnan(sum_ri) & !isinf(sum_ri) & (sum_ri < 1.0e19f));
      if (false) { (void)weight; }
    };
  };
  return weight;
}

// Connect light subpath prefix of length `s` with camera subpath prefix of length `t`.
template <typename SamplerT>
[[nodiscard]] Var<BidirConnectResult> bidir_connect(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<BidirVertexGpu> &light_verts,
    UInt light_base,
    const BufferVar<BidirVertexGpu> &cam_verts,
    UInt cam_base,
    UInt s,
    UInt t,
    Bool disable_mis,
    SamplerT &sampler) noexcept {
  Var<BidirConnectResult> out{};
  out.L = make_float3(0.0f);
  out.splat_L = make_float3(0.0f);
  out.is_splat = false;

  $if((t > 0u) & (s + t >= 2u) & !((s == 1u) & (t == 1u))) {
    Var<BidirVertexGpu> sampled_end{};

    // Case 1: s == 0 (camera path directly hit an emitter or environment)
    $if(s == 0u) {
      const auto pt = cam_verts.read(cam_base + t - 1u);
      Float3 L_raw = make_float3(0.0f);
      $if(has_flag(pt, kFlagEmissive)) {
        L_raw = bidir_eval_vertex_emission(
                    scene, light_meta, pt.prim_id, pt.light_dist_idx, pt.ng, pt.wo,
                    has_flag(pt, kFlagInfiniteLight), has_flag(pt, kFlagTwoSidedLight)) * pt.beta;
      };
      L_raw = sanitize_radiance(L_raw);
      $if(!is_black(L_raw)) {
        Float mis_w = 1.0f;
        $if(!disable_mis) {
          mis_w = bidir_mis_weight(scene, surf_ctx, light_meta, params, cam,
                                   light_verts, light_base, cam_verts, cam_base,
                                   sampled_end, s, t);
        };
        out.L = sanitize_radiance(L_raw * mis_w);
      };
    }
    // Case 2: t == 1 (light subpath connects directly to camera -> splat!)
    $elif(t == 1u) {
      const auto qs = light_verts.read(light_base + s - 1u);
      $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
        const auto cw = bidir_camera_sample_wi(cam, qs.p);
        $if(cw.valid & (cw.dist > 1.0e-5f)) {
          const Float3 wi_to_cam = -cw.wi_from_cam;
          Float3 f_cos = make_float3(0.0f);
          bidir_with_surface_svm(
              scene, surf_ctx, params, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                // adjoint_importance already includes Veach's normal correction AND |dot(wo, Ng)|!
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, wi_to_cam, adjoint_importance);
                f_cos = ev.f_cos;
              });
          $if(!is_black(f_cos)) {
            const Bool vis = bidir_test_visibility(
                scene, qs.p, qs.ng, qs.inst_id, qs.prim_id,
                cw.cam_pos, cam.cam_forward, kInvalidId, kInvalidId, false);
            $if(vis) {
              const Float d2 = cw.dist * cw.dist;
              const Float3 L_raw = sanitize_radiance(qs.beta * f_cos * (cw.we_splat / d2));
              $if(!is_black(L_raw)) {
                sampled_end.p = cw.cam_pos;
                sampled_end.ng = cam.cam_forward;
                sampled_end.ns = cam.cam_forward;
                sampled_end.inst_id = kInvalidId;
                sampled_end.prim_id = kInvalidId;
                sampled_end.packed_type_flags = pack_type_flags(kVertCamera, 0u);
                Float mis_w = 1.0f;
                $if(!disable_mis) {
                  mis_w = bidir_mis_weight(scene, surf_ctx, light_meta, params, cam,
                                           light_verts, light_base, cam_verts, cam_base,
                                           sampled_end, s, t);
                };
                out.splat_L = sanitize_radiance(L_raw * mis_w);
                out.splat_pixel = cw.pixel;
                out.splat_px = cw.px;
                out.splat_py = cw.py;
                out.is_splat = !is_black(out.splat_L);
              };
            };
          };
        };
      };
    }
    // Case 3: s == 1, t >= 2 (Next-event estimation)
    $elif(s == 1u) {
      const auto pt = cam_verts.read(cam_base + t - 1u);
      $if((unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta)) {
        const Float u_light = sampler.next_float();
        const Float2 u_2d = sampler.next_float2();
        const auto li = bidir_light_sample_li(scene, light_meta, pt.p, u_light, u_2d);
        $if(li.valid & (li.pdf_solid > 0.0f)) {
          Float3 f_cos = make_float3(0.0f);
          bidir_with_surface_svm(
              scene, surf_ctx, params, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                // physical_radiance already includes |dot(wo, Ns)|!
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, li.wi, physical_radiance);
                f_cos = ev.f_cos;
              });
          $if(!is_black(f_cos)) {
            const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
            const Bool vis = bidir_test_visibility(
                scene, pt.p, pt.ng, pt.inst_id, pt.prim_id,
                li.light_p, li.light_ng, kInvalidId, prim1, li.is_infinite);
            $if(vis) {
              const Float3 L_raw = sanitize_radiance(pt.beta * f_cos * li.Le / li.pdf_solid);
              $if(!is_black(L_raw)) {
                UInt lflags = kFlagEmissive;
                $if(li.is_delta) { lflags |= kFlagDelta; };
                $if(li.is_infinite) { lflags |= kFlagInfiniteLight; };
                $if(li.two_sided) { lflags |= kFlagTwoSidedLight; };
                sampled_end.p = li.light_p;
                sampled_end.ng = li.light_ng;
                sampled_end.ns = li.light_ng;
                sampled_end.pdf_fwd = select(li.pdf_pos, li.pdf_dir, li.is_infinite);
                sampled_end.inst_id = kInvalidId;
                sampled_end.prim_id = li.light_prim;
                sampled_end.light_dist_idx = li.shader_id;
                sampled_end.packed_type_flags = pack_type_flags(kVertLight, lflags);
                Float mis_w = 1.0f;
                $if(!disable_mis) {
                  mis_w = bidir_mis_weight(scene, surf_ctx, light_meta, params, cam,
                                           light_verts, light_base, cam_verts, cam_base,
                                           sampled_end, s, t);
                };
                out.L = sanitize_radiance(L_raw * mis_w);
                out.sampled_v0 = sampled_end;
              };
            };
          };
        };
      };
    }
    // Case 4: s >= 2, t >= 2 (surface-to-surface connection)
    $else {
      const auto pt = cam_verts.read(cam_base + t - 1u);
      const auto qs = light_verts.read(light_base + s - 1u);
      $if((unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta) &
          (unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
        const Float3 d = qs.p - pt.p;
        const Float d2 = dot(d, d);
        $if(d2 > 1.0e-10f) {
          const Float3 w_zy = d * rsqrt(d2);
          const Float3 w_yz = -w_zy;
          Float3 f_z_cos = make_float3(0.0f);
          Float3 f_y_cos = make_float3(0.0f);
          bidir_with_surface_svm(
              scene, surf_ctx, params, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                f_z_cos = bidir_bsdf_eval(surf_ctx, sd, pool, w_zy, physical_radiance).f_cos;
              });
          $if(!is_black(f_z_cos)) {
            bidir_with_surface_svm(
                scene, surf_ctx, params, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &,
                    const cycles_svm::TriangleVertices &,
                    const cycles_svm::TriangleNormals &,
                    Bool) noexcept {
                  f_y_cos = bidir_bsdf_eval(surf_ctx, sd, pool, w_yz, adjoint_importance).f_cos;
                });
            $if(!is_black(f_y_cos)) {
              const Bool vis = bidir_test_visibility(
                  scene, pt.p, pt.ng, pt.inst_id, pt.prim_id,
                  qs.p, qs.ng, qs.inst_id, qs.prim_id, false);
              $if(vis) {
                // Both evals already include their respective cosines (and adjoint correction on qs).
                const Float3 L_raw = sanitize_radiance(pt.beta * qs.beta * f_z_cos * f_y_cos / d2);
                $if(!is_black(L_raw)) {
                  Float mis_w = 1.0f;
                  $if(!disable_mis) {
                    mis_w = bidir_mis_weight(scene, surf_ctx, light_meta, params, cam,
                                             light_verts, light_base, cam_verts, cam_base,
                                             sampled_end, s, t);
                  };
                  out.L = sanitize_radiance(L_raw * mis_w);
                out.sampled_v0 = sampled_end;
                };
              };
            };
          };
        };
      };
    };
  };
  return out;
}

// Unidirectional path tracer with NEE + MIS (used by PSSMLT).
template <typename SamplerT>
[[nodiscard]] Float3 bidir_trace_unidir_path(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    UInt px,
    UInt py,
    Float2 sub_u,
    UInt max_depth,
    SamplerT &sampler) noexcept {
  Float3 L = make_float3(0.0f);
  const auto cam_ray = bidir_camera_generate_ray(cam, px, py, sub_u);
  $if(cam_ray.valid) {
    Float3 ray_o = cam_ray.origin;
    Float3 ray_d = cam_ray.dir;
    Float3 beta = make_float3(1.0f);
    Float prev_bsdf_pdf = 0.0f;
    Bool specular_bounce = true;
    UInt skip_inst = kInvalidId;
    UInt skip_prim = kInvalidId;
    UInt depth = 0u;

    $while(depth <= max_depth) {
      const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
      const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
      const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
      const auto al_hit = bidir_intersect_analytic_area_light(
          scene, light_meta, ray_o, ray_d, tri_t);
      $if(al_hit.valid) {
        Float mis_w = 1.0f;
        $if(!specular_bounce) {
          const Float cos_l = max(abs(dot(al_hit.ng, -ray_d)), 1.0e-6f);
          const Float l_pdf_w = al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l;
          mis_w = prev_bsdf_pdf / max(prev_bsdf_pdf + l_pdf_w, 1.0e-12f);
        };
        L += sanitize_radiance(beta * al_hit.Le * mis_w);
        $break;
      };
      $if(!!hit->miss()) {
        if (light_meta.has_background) {
          const Float3 env_L = bidir_eval_env_radiance(scene, light_meta, ray_d);
          Float mis_w = 1.0f;
          $if(!specular_bounce & (light_meta.has_env_in_dist != 0u)) {
            const Float l_pdf = std::max(light_meta.light_selection_pdf, 0.0f) * kInv4Pi;
            mis_w = prev_bsdf_pdf / max(prev_bsdf_pdf + l_pdf, 1.0e-12f);
          };
          L += sanitize_radiance(beta * env_L * mis_w);
        }
        $break;
      };

      const Float hit_t = hit->committed_ray_t;
      const Float3 hit_p = ray_o + ray_d * hit_t;
      const UInt hit_inst = hit.inst;
      const UInt hit_prim = hit.prim;
      const Float2 hit_bary = hit.bary;
      const Float3 wi = -ray_d;

      Float3 next_o = make_float3(0.0f);
      Float3 next_d = make_float3(0.0f);
      Float3 next_beta = make_float3(0.0f);
      Float next_pdf = 0.0f;
      Bool next_spec = false;
      Bool keep_going = false;

      bidir_with_ray_hit_svm(
          scene, surf_ctx, params, ray, hit_inst, hit_prim, hit_bary, hit_t,
          [&](cycles_svm::ShaderData &sd,
              const cycles_svm::ClosurePool &pool,
              const cycles_svm::TransformState &transforms,
              const cycles_svm::TriangleVertices &verts,
              const cycles_svm::TriangleNormals &norms,
              Bool backfacing) noexcept {
            const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);

            // Direct emission hit.
            const Float3 em = bidir_shader_emission_radiance(sd);
            $if(!is_black(em)) {
              Float mis_w = 1.0f;
              $if(!specular_bounce & (light_meta.triangle_area_pdf > 0.0f)) {
                const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                const Float l_pdf_w = light_meta.triangle_area_pdf * (hit_t * hit_t) / cos_l;
                mis_w = prev_bsdf_pdf / max(prev_bsdf_pdf + l_pdf_w, 1.0e-12f);
              };
              L += sanitize_radiance(beta * em * mis_w);
            };

            // NEE direct lighting.
            $if((depth < max_depth) & bidir_pool_has_connectable_bsdf(pool) & (light_meta.light_dist_count > 0u)) {
              const Float u_l = sampler.next_float();
              const Float2 u_2d = sampler.next_float2();
              const auto li = bidir_light_sample_li(scene, light_meta, hit_p, u_l, u_2d);
              $if(li.valid & (li.pdf_solid > 0.0f)) {
                const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, li.wi, physical_radiance);
                $if(!is_black(ev.f_cos)) {
                  const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
                  const Bool vis = bidir_test_visibility(
                      scene, hit_p, dg.ng, hit_inst, hit_prim,
                      li.light_p, li.light_ng, kInvalidId, prim1, li.is_infinite);
                  $if(vis) {
                    const Float mis_w = select(
                        li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-12f),
                        1.0f, li.is_delta);
                    L += sanitize_radiance(beta * ev.f_cos * li.Le * (mis_w / li.pdf_solid));
                  };
                };
              };
            };

            // BSDF continuation.
            $if(depth < max_depth) {
              const Float3 u3 = sampler.next_float3();
              const auto bs = bidir_bsdf_sample(surf_ctx, sd, pool, u3, physical_radiance);
              $if(bs.valid & (bs.pdf_w > 0.0f)) {
                const Float3 cb = beta * bs.weight;
                $if(is_finite3(cb) & !is_black(cb)) {
                  next_d = bs.wo;
                  next_o = offset_ray_origin_dir(hit_p, dg.ng, next_d);
                  next_beta = cb;
                  next_pdf = bs.pdf_w;
                  next_spec = bs.is_delta;
                  keep_going = true;
                };
              };
            };
          });

      $if(!keep_going) {
        $break;
      };
      $if(depth >= 3u) {
        const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
        $if(sampler.next_float() > q) {
          $break;
        };
        next_beta /= q;
      };

      ray_o = next_o;
      ray_d = next_d;
      beta = next_beta;
      prev_bsdf_pdf = next_pdf;
      specular_bounce = next_spec;
      skip_inst = hit_inst;
      skip_prim = hit_prim;
      depth += 1u;
    };
  };
  return sanitize_radiance(L);
}

} // namespace psycles::luisa_backend::detail::bidir
