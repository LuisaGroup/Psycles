#pragma once

#include "traversal.h"
#include "common.h"
#include "light.h"
#include "mis.h"
#include "surface.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/surfaces/transport.h>

namespace psycles::render::detail::bidir {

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

// Compute solid-angle PDF at vertex `v` with explicit incoming direction `wi_dir`
// scattering toward `target` (using SVM evaluation).
[[nodiscard]] inline Float bidir_eval_vertex_pdf_area(
    const std::shared_ptr<SceneData> &scene,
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
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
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
    const std::shared_ptr<SceneData> &scene,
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
    const std::shared_ptr<SceneData> &scene,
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
    const std::shared_ptr<SceneData> &scene,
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
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &transforms,
                const shaders::TriangleVertices &verts,
                const shaders::TriangleNormals &norms,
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
    const std::shared_ptr<SceneData> &scene,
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
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &transforms,
                  const shaders::TriangleVertices &verts,
                  const shaders::TriangleNormals &norms,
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

} // namespace psycles::render::detail::bidir
