#pragma once

#include "types.h"
#include "../transport/shift/geometry.h"
#include "../transport/bidir/pdf.h"
#include "../transport/bidir/subsurface.h"
#include "../../schedule/coro/coro_transitions.h"

namespace psycles::render::detail::bidir {

[[nodiscard]] inline Bool veach_has_flag(const Var<VeachVertexGpu> &v,
                                         std::uint32_t flag) noexcept {
  return (unpack_flags(v.packed_type_flags) & flag) != 0u;
}

[[nodiscard]] inline Bool veach_is_delta(const Var<VeachVertexGpu> &v) noexcept {
  return veach_has_flag(v, kFlagDelta);
}

[[nodiscard]] inline Bool veach_is_infinite(const Var<VeachVertexGpu> &v) noexcept {
  return veach_has_flag(v, kFlagInfiniteLight);
}

[[nodiscard]] inline Bool veach_is_spec_transmission(const Var<VeachVertexGpu> &v) noexcept {
  return veach_has_flag(v, kVeachFlagSpecTransmit);
}

inline void veach_set_flag(Var<VeachVertexGpu> &v,
                           std::uint32_t flag,
                           Expr<bool> on) noexcept {
  const UInt t = unpack_type(v.packed_type_flags);
  const UInt f = unpack_flags(v.packed_type_flags);
  v.packed_type_flags = pack_type_flags(t, select(f & ~flag, f | flag, on));
}

[[nodiscard]] inline Var<VeachVertexGpu> veach_from_bidir(
    const Var<BidirVertexGpu> &b) noexcept {
  Var<VeachVertexGpu> v{};
  v.p = b.p;
  v.spec_eta = b.spec_eta;
  v.ng = b.ng;
  v.inst_id = b.inst_id;
  v.ns = b.ns;
  v.prim_id = b.prim_id;
  v.bary = b.bary;
  v.light_dist_idx = b.light_dist_idx;
  v.packed_type_flags = b.packed_type_flags;
  v.sss_weight = b.sss_weight;
  v.diffusion_table = b.diffusion_table;
  v.sss_walk_dir = b.wo;
  v.sss_exit_ns = select(b.ns, b.emission, has_flag(b, kFlagSubsurfaceExit));
  return v;
}

[[nodiscard]] inline Float3 veach_dir_between(const Var<VeachVertexGpu> &a,
                                              const Var<VeachVertexGpu> &b) noexcept {
  Float3 res = safe_normalize(b.p - a.p);
  $if(veach_is_infinite(b)) { res = safe_normalize(-b.ng); }
  $elif(veach_is_infinite(a)) { res = safe_normalize(a.ng); };
  return res;
}

[[nodiscard]] inline Float veach_dist2_between(const Var<VeachVertexGpu> &a,
                                               const Var<VeachVertexGpu> &b) noexcept {
  return shift::Edge{a.p, b.p}.distance_squared;
}

[[nodiscard]] inline Bool veach_camera_edge_valid(
    const Var<BidirCameraParams> &cam,
    const Var<VeachVertexGpu> &vcam,
    const Var<VeachVertexGpu> &vprev) noexcept {
  Bool ok = false;
  const Float3 d = vprev.p - vcam.p;
  const Float d2 = dot(d, d);
  $if(d2 > 1.0e-12f) {
    const Float3 w = d * rsqrt(d2);
    $if(cam.is_ortho != 0u) {
      const Float3 fwd = safe_normalize(cam.cam_forward, make_float3(0.0f, 0.0f, -1.0f));
      $if(dot(w, fwd) > 0.9999f) {
        const Float3 p_cam = core::transform::point(cam.world_to_cam, vcam.p);
        const Float3 r = core::transform::perspective(
            cam.cam_to_raster, make_float3(p_cam.x, p_cam.y, 0.0f));
        ok = (r.x >= -1.0e-3f) & (r.x <= cast<float>(cam.full_width) + 1.0e-3f) &
             (r.y >= -1.0e-3f) & (r.y <= cast<float>(cam.full_height) + 1.0e-3f);
      };
    }
    $else {
      ok = bidir_camera_pdf_we_dir(cam, vcam.p, w) > 0.0f;
    };
  };
  return ok;
}

inline void veach_copy_path(const BufferVar<VeachVertexGpu> &dst, UInt dst_base,
                            const BufferVar<VeachVertexGpu> &src, UInt src_base,
                            UInt len) noexcept {
  UInt i = 0u;
  $while(i < len) {
    dst.write(dst_base + i, src.read(src_base + i));
    i += 1u;
  };
}

// Convert a BidirVertexGpu hit into a VeachVertexGpu by computing its SVM diff geom.
[[nodiscard]] inline Var<VeachVertexGpu> veach_vertex_from_hit(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const Var<luisa::compute::Ray> &ray,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float hit_t,
    const SurfaceHistory &history,
    Bool &out_is_delta,
    Float &out_eta,
    Bool &out_holdout_terminated) noexcept {
  Var<VeachVertexGpu> v{};
  v.p = ray->origin() + ray->direction() * hit_t;
  v.inst_id = inst_id;
  v.prim_id = prim_id;
  v.bary = bary;
  v.light_dist_idx = kInvalidId;
  v.spec_eta = 1.0f;
  out_is_delta = false;
  out_eta = 1.0f;
  out_holdout_terminated = false;

  visit_surface_hit(
      scene, surf_ctx, params, ray, inst_id, prim_id, bary, hit_t, history,
      [&](shaders::ShaderData &sd,
          const shaders::ClosurePool &pool,
          const shaders::TransformState &transforms,
          const shaders::TriangleVertices &verts,
          const shaders::TriangleNormals &norms,
          Bool backfacing) noexcept {
        const auto holdout = bidir_apply_surface_holdout(*scene, sd, history, make_float3(1.0f));
        out_holdout_terminated =
            holdout.terminated |
            (((sd.object_flag & unsigned(compiler::svm::SD_OBJECT_HOLDOUT_MASK)) != 0u) &
             history.transparent_background());
        const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
        v.ng = dg.ng;
        v.ns = dg.ns;
        UInt flags = 0u;
        $if(backfacing) { flags |= kFlagBackfacing; };
        $if(dg.smooth) { flags |= kFlagSmooth; };
        $if(bidir_pool_has_transmission(pool)) { flags |= kFlagHasTransmission; };
        const UInt hit_obj = bidir_instance_source_object(scene, inst_id);
        const auto hs = history.shader_state();
        const Bool em_vis = bidir_forward_emission_visible(
            *scene, sd.shader, hit_obj, hs.visibility, hs.flag, nullptr);
        const Float3 em = bidir_shader_emission_radiance(sd) *
                          bidir_apply_forward_light_contribution(
                              *scene, hit_obj, hs.visibility, hs.flag);
        $if(em_vis & !is_black(em)) {
          const auto faces = sampled_faces(scene, sd, inst_id);
          flags |= kFlagEmissive;
          $if(faces.front & faces.back) { flags |= kFlagTwoSidedLight; };
          const Bool linked_shadows =
              scene->has_shadow_links ? uses_linked_shadows(*scene, hit_obj) : Bool{false};
          $if(!faces.samples(backfacing) | linked_shadows) {
            flags |= kFlagCameraOnlyEmission;
          };
          v.light_dist_idx = bidir_surface_emissive_shader_flags(
              scene, inst_id, sd.shader, (flags & kFlagCameraOnlyEmission) == 0u);
        };
        Bool pure_delta = false;
        Float eta = 1.0f;
        Bool is_gr = false;
        bidir_pool_primary_specular_info(pool, pure_delta, eta, is_gr);
        $if(pure_delta) {
          flags |= kFlagDelta;
        };
        if (bidir_scene_has_subsurface(*scene)) {
          $if(bidir_pool_has_bssrdf(*scene, pool)) {
            flags |= kFlagBssrdfEntryBsdfBranch;
          };
        }
        out_is_delta = pure_delta;
        out_eta = eta;
        v.spec_eta = eta;
        v.packed_type_flags = pack_type_flags(kVertSurface, flags);
      });
  return v;
}

[[nodiscard]] inline Var<VeachVertexGpu> veach_vertex_from_hit(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const Var<luisa::compute::Ray> &ray,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float hit_t,
    Bool &out_is_delta,
    Float &out_eta) noexcept {
  Bool dummy_holdout = false;
  return veach_vertex_from_hit(
      scene, surf_ctx, params, ray, inst_id, prim_id, bary, hit_t,
      SurfaceHistory{UInt{0x100fu}}, out_is_delta, out_eta, dummy_holdout);
}

// Re-analyze path vertices for applicable Veach perturbations (matching rrender/veach_mlt_core.hpp:331-454).
[[nodiscard]] inline Var<VeachPerturbAnalysis> veach_analyze_path(
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len) noexcept {
  Var<VeachPerturbAnalysis> out{};
  out.lens_a = -1;
  out.caustic_a = -1;
  out.mc_b = -1;
  out.mf_c = -1;
  out.mf_b = -1;

  Bool has_sss = false;
  UInt sss_chk = 1u;
  $while(sss_chk + 1u < len) {
    has_sss |= veach_has_flag(
        verts.read(base + sss_chk), kFlagSubsurfaceExit | kFlagBssrdfEntryBsdfBranch);
    sss_chk += 1u;
  };

  $if((len >= 2u) & !has_sss) {
    const Int k = cast<int>(len) - 1;
    Int a = k - 1;
    $while((a > 0) & veach_is_delta(verts.read(base + cast<luisa::uint>(a)))) {
      a -= 1;
    };
    const auto va = verts.read(base + cast<luisa::uint>(a));

    // 1. Lens perturbation: E S* (L_non_delta | D (non-delta))
    $if(a == 0) {
      $if(!veach_is_delta(va)) { out.lens_a = 0; };
    }
    $else {
      Bool prev_ok = (a == 1);
      $if(!prev_ok) {
        prev_ok = !veach_is_delta(verts.read(base + cast<luisa::uint>(a - 1)));
      };
      $if((unpack_type(va.packed_type_flags) == kVertSurface) & prev_ok) {
        out.lens_a = a;
      };
    };

    // 2. Caustic perturbation: len >= 4, v[k-1] non-delta surface, v[k-2] delta
    $if(len >= 4u) {
      const auto vk1 = verts.read(base + cast<luisa::uint>(k - 1));
      const auto vk2 = verts.read(base + cast<luisa::uint>(k - 2));
      $if((unpack_type(vk1.packed_type_flags) == kVertSurface) & !veach_is_delta(vk1) & veach_is_delta(vk2)) {
        Int ca = k - 2;
        $while((ca > 0) & veach_is_delta(verts.read(base + cast<luisa::uint>(ca)))) {
          ca -= 1;
        };
        const auto vca = verts.read(base + cast<luisa::uint>(ca));
        $if(ca == 0) {
          $if(!veach_is_infinite(vca)) { out.caustic_a = 0; };
        }
        $elif(!veach_is_delta(vca)) {
          out.caustic_a = ca;
        };
      };
    };

    // 3. Multi-chain perturbation
    $if((a >= 2) & (unpack_type(va.packed_type_flags) == kVertSurface)) {
      $if(veach_is_delta(verts.read(base + cast<luisa::uint>(k - 1))) &
          veach_is_delta(verts.read(base + cast<luisa::uint>(a - 1)))) {
        Int cur = a;
        Bool valid_mc = true;
        $while(cur > 0) {
          $if(!veach_is_delta(verts.read(base + cast<luisa::uint>(cur - 1)))) {
            $break;
          };
          Int nxt = cur - 1;
          $while((nxt > 0) & veach_is_delta(verts.read(base + cast<luisa::uint>(nxt)))) {
            nxt -= 1;
          };
          $if(nxt == 0) {
            cur = 0;
            $break;
          };
          const auto vnxt = verts.read(base + cast<luisa::uint>(nxt));
          $if((unpack_type(vnxt.packed_type_flags) != kVertSurface) | veach_is_delta(vnxt)) {
            valid_mc = false;
            $break;
          };
          cur = nxt;
          Bool keep_mc = false;
          $if(cur >= 2) {
            keep_mc = veach_is_delta(verts.read(base + cast<luisa::uint>(cur - 1)));
          };
          $if(!keep_mc) {
            $break;
          };
        };
        $if(valid_mc) {
          $if(cur == 0) {
            $if(!veach_is_delta(verts.read(base + 0u))) { out.mc_b = 0; };
          }
          $elif((cur == 1) | !veach_is_delta(verts.read(base + cast<luisa::uint>(cur - 1)))) {
            out.mc_b = cur;
          };
        };
      };
    };

    // 4. Manifold Exploration: E S* v[b] S^{1..kMaxManifoldChain} v[c]
    $if((a >= 2) & (unpack_type(va.packed_type_flags) == kVertSurface) & !veach_is_delta(va)) {
      $if(veach_is_delta(verts.read(base + cast<luisa::uint>(a - 1)))) {
        Int c = a - 1;
        $while((c > 0) & veach_is_delta(verts.read(base + cast<luisa::uint>(c)))) {
          c -= 1;
        };
        const Int m_spec = a - c - 1;
        $if((m_spec >= 1) & (m_spec <= static_cast<int>(kMaxManifoldChain))) {
          Bool specs_ok = true;
          Int j = c + 1;
          $while(j < a) {
            const auto vj = verts.read(base + cast<luisa::uint>(j));
            $if((unpack_type(vj.packed_type_flags) != kVertSurface) | (vj.inst_id == kInvalidId)) {
              specs_ok = false;
              $break;
            };
            j += 1;
          };
          const auto vc = verts.read(base + cast<luisa::uint>(c));
          Bool anchor_ok = false;
          $if(c == 0) {
            anchor_ok = !veach_is_infinite(vc);
          }
          $else {
            anchor_ok = (unpack_type(vc.packed_type_flags) == kVertSurface) & !veach_is_delta(vc);
          };
          $if(specs_ok & anchor_ok) {
            out.mf_c = c;
            out.mf_b = a;
          };
        };
      };
    };
  };
  return out;
}

[[nodiscard]] inline Var<VeachMutProbs> veach_mutation_probs(
    const Var<VeachPerturbAnalysis> &pa,
    const scene::IntegratorConfig &cfg) noexcept {
  const Float w0 = std::max(0.0f, cfg.veach_bidir_prob);
  const Float w1 = select(0.0f, std::max(0.0f, cfg.veach_lens_prob), pa.lens_a >= 0);
  const Float w2 = select(0.0f, std::max(0.0f, cfg.veach_caustic_prob), pa.caustic_a >= 0);
  const Float w3 = select(0.0f, std::max(0.0f, cfg.veach_multichain_prob), pa.mc_b >= 0);
  const Float w4 = select(0.0f, std::max(0.0f, cfg.veach_manifold_prob), (pa.mf_c >= 0) & (pa.mf_b >= 2));
  const Float sum = w0 + w1 + w2 + w3 + w4;
  Var<VeachMutProbs> out{};
  $if(sum <= 1.0e-12f) {
    out.p0 = 1.0f;
  }
  $else {
    const Float inv = 1.0f / sum;
    out.p0 = w0 * inv;
    out.p1 = w1 * inv;
    out.p2 = w2 * inv;
    out.p3 = w3 * inv;
    out.p4 = w4 * inv;
  };
  return out;
}

[[nodiscard]] inline Var<VeachMutProbs> veach_mutation_probs(
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    const scene::IntegratorConfig &cfg) noexcept {
  return veach_mutation_probs(veach_analyze_path(verts, base, len), cfg);
}

// Compute path-space measurement contribution factor for unchanged prefix/suffix, normalized by max_component.
[[nodiscard]] inline Float3 veach_eval_unchanged_spectrum(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    Int l,
    Int m,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  Float3 S = make_float3(1.0f);
  Bool ok = true;

  // Prefix 0 .. l-1 (up to incoming edge into v[l])
  bidir::BidirLightVertexMeta v0_meta{};
  Bool has_sss = false;
  UInt sss_chk = 1u;
  $while(sss_chk + 1u < len) {
    has_sss |= veach_has_flag(
        verts.read(base + sss_chk), kFlagSubsurfaceExit | kFlagBssrdfEntryBsdfBranch);
    sss_chk += 1u;
  };

  $if((len >= 2u) & !has_sss) {
    const auto v0_all = verts.read(base + 0u);
    v0_meta = bidir_light_vertex_meta(
        scene, v0_all.packed_type_flags, v0_all.inst_id, v0_all.prim_id, v0_all.light_dist_idx);
  };
  $if(l >= 1) {
    const auto v0 = verts.read(base + 0u);
    const auto v1 = verts.read(base + 1u);
    if (scene->has_receiver_links) {
      $if(excludes_light_path(
              *scene, v0_meta.light_obj, bidir_instance_source_object(scene, v1.inst_id), false)) {
        ok = false;
      };
    }
    const Float3 w0 = veach_dir_between(v0, v1);
    const Float3 Le = bidir_eval_vertex_emission(
        scene, light_meta, params, v0.prim_id, v0.light_dist_idx, v1.p,
        v0.ng, w0, veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight));
    $if(!ok) {
    }
    $elif(veach_is_infinite(v0)) {
      S *= Le;
    }
    $elif(veach_is_delta(v0)) {
      const Float d2 = veach_dist2_between(v0, v1);
      $if(d2 <= 1.0e-12f) { ok = false; }
      $else { S *= Le / d2; };
    }
    $else {
      const Float d2 = veach_dist2_between(v0, v1);
      const Float cos0 = select(max(0.0f, dot(v0.ng, w0)), abs(dot(v0.ng, w0)),
                                veach_has_flag(v0, kFlagTwoSidedLight));
      $if((cos0 <= 1.0e-8f) | (d2 <= 1.0e-12f)) { ok = false; }
      $else { S *= Le * (cos0 / d2); };
    };

    Int i = 1;
    $while((i < l) & ok) {
      maybe_suspend(cuts, "veach_unchanged_prefix");
      const auto vi = verts.read(base + cast<luisa::uint>(i));
      const auto vp = verts.read(base + cast<luisa::uint>(i - 1));
      const auto vn = verts.read(base + cast<luisa::uint>(i + 1));
      const Float3 w_prev = veach_dir_between(vi, vp);
      const Float3 w_next = veach_dir_between(vi, vn);
      const Float d2 = veach_dist2_between(vi, vn);
      $if(d2 <= 1.0e-12f) {
        ok = false;
      }
      $else {
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_next,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              $if(veach_is_delta(vi)) {
                const auto sp = bidir_bsdf_eval_specular_existing(
                    surf_ctx, sd, pool, w_prev, physical_radiance);
                $if(!sp.valid) { ok = false; }
                $else {
                  Float lc = 1.0f;
                  $if(i == 1) {
                    const auto sh = SurfaceHistory::camera().scatter(sp.label, sd.flag).shader_state();
                    $if(!light_shader_visible(v0_meta.shader_flags, sh.visibility, sh.flag)) {
                      ok = false;
                    };
                    lc = bidir_apply_forward_light_contribution(
                        *scene, v0_meta.light_obj, sh.visibility, sh.flag);
                  };
                  const Float cos_out = abs(dot(w_next, vi.ng));
                  S *= (sp.weight * sp.pdf_w * lc) * (cos_out / d2);
                };
              }
              $else {
                const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, i == 1);
                const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, i == 1);
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, w_prev, physical_radiance, l_flags, l_obj);
                const Float cos_out = abs(dot(w_next, vi.ng));
                S *= ev.f_cos * (cos_out / d2);
              };
            });
        const Float mc = max_component(S);
        $if((mc <= 0.0f) | isnan(mc) | isinf(mc)) {
          ok = false;
        }
        $else {
          S /= mc;
          i += 1;
        };
      };
    };

    $if(ok & (l < cast<int>(len) - 1)) {
      const auto vl = verts.read(base + cast<luisa::uint>(l));
      const auto vlm = verts.read(base + cast<luisa::uint>(l - 1));
      const Float3 wp = veach_dir_between(vl, vlm);
      S *= abs(dot(wp, vl.ns));
    };
  };

  // Suffix m+1 .. len-1
  $if(ok & (m >= 0) & (m < cast<int>(len) - 1)) {
    const auto vm = verts.read(base + cast<luisa::uint>(m));
    const auto vmp = verts.read(base + cast<luisa::uint>(m + 1));
    $if(unpack_type(vm.packed_type_flags) == kVertSurface) {
      S *= abs(dot(veach_dir_between(vm, vmp), vm.ng));
    };

    Int i = m + 1;
    $while((i < cast<int>(len) - 1) & ok) {
      maybe_suspend(cuts, "veach_unchanged_suffix");
      const auto vi = verts.read(base + cast<luisa::uint>(i));
      const auto vp = verts.read(base + cast<luisa::uint>(i - 1));
      const auto vn = verts.read(base + cast<luisa::uint>(i + 1));
      const Float3 w_prev = veach_dir_between(vi, vp);
      const Float3 w_next = veach_dir_between(vi, vn);
      const Float d2 = veach_dist2_between(vi, vp);
      $if(d2 <= 1.0e-12f) {
        ok = false;
      }
      $else {
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_next,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              $if(veach_is_delta(vi)) {
                const auto sp = bidir_bsdf_eval_specular_existing(
                    surf_ctx, sd, pool, w_prev, physical_radiance);
                $if(!sp.valid) { ok = false; }
                $else {
                  Float lc = 1.0f;
                  $if(i == 1) {
                    const auto sh = SurfaceHistory::camera().scatter(sp.label, sd.flag).shader_state();
                    $if(!light_shader_visible(v0_meta.shader_flags, sh.visibility, sh.flag)) {
                      ok = false;
                    };
                    lc = bidir_apply_forward_light_contribution(
                        *scene, v0_meta.light_obj, sh.visibility, sh.flag);
                  };
                  const Float cos_out = abs(dot(w_next, vi.ng));
                  S *= (sp.weight * sp.pdf_w * lc) * (cos_out / d2);
                };
              }
              $else {
                const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, i == 1);
                const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, i == 1);
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, w_prev, physical_radiance, l_flags, l_obj);
                const Float cos_out = abs(dot(w_next, vi.ng));
                S *= ev.f_cos * (cos_out / d2);
              };
            });
        const Float mc = max_component(S);
        $if((mc <= 0.0f) | isnan(mc) | isinf(mc)) {
          ok = false;
        }
        $else {
          S /= mc;
          i += 1;
        };
      };
    };

    $if(ok) {
      const auto vcam = verts.read(base + len - 1u);
      const auto vprev = verts.read(base + len - 2u);
      $if(cam.is_ortho != 0u) {
        $if(!veach_camera_edge_valid(cam, vcam, vprev)) { ok = false; }
        $else { S *= 1.0f / max(cam.image_area, 1.0e-12f); };
      }
      $else {
        const Float3 w_c = veach_dir_between(vcam, vprev);
        const Float d2 = veach_dist2_between(vcam, vprev);
        const Float we = bidir_camera_pdf_we_dir(cam, vcam.p, w_c);
        $if((we <= 0.0f) | (d2 <= 1.0e-12f)) { ok = false; }
        $else { S *= (we / d2); };
      };
    };
  };

  Float3 res = make_float3(0.0f);
  $if(ok) {
    const Float mc = max_component(S);
    $if((mc > 0.0f) & !isnan(mc) & !isinf(mc)) {
      res = S / mc;
    };
  };
  return res;
}

} // namespace psycles::render::detail::bidir
