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
  v.incident_history = b.incident_history;
  v.portal_seg_beta = b.portal_seg_beta;
  v.pre_portal_dir = b.pre_portal_dir;
  return v;
}

[[nodiscard]] inline Var<VeachVertexGpu> veach_from_bidir_camera(
    const Var<BidirVertexGpu> &b) noexcept {
  auto v = veach_from_bidir(b);
  veach_set_flag(v, kVeachFlagFromCamera, true);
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

struct VeachLobeMask {
  Bool diffuse_ok{true};
  Bool glossy_ok{true};
  Bool transmit_ok{true};
};

[[nodiscard]] inline VeachLobeMask veach_cam_lobe_mask(
    const BidirSurfaceContext &surf_ctx,
    const SurfaceHistory &cam_hist,
    const integrators::transport::state::Limits &limits,
    const Bool &is_interior) noexcept {
  const Bool refl_ok =
      (limits.surface_reflection_limit == 0u)
          ? Bool{true}
          : ((cam_hist.diffuse_bounce() + cam_hist.glossy_bounce() + 1u) <
             limits.surface_reflection_limit);
  const Bool prev_diff = cam_hist.diffuse_bounce() > 0u;
  const Bool d_ok =
      (cam_hist.diffuse_bounce() < limits.maximum_diffuse) &
      (!is_interior |
       (((cam_hist.diffuse_bounce() + 1u) < limits.maximum_diffuse) & refl_ok));
  const Bool g_ok =
      (cam_hist.glossy_bounce() < limits.maximum_glossy) &
      (Bool{surf_ctx.options.reflective_caustics} | !prev_diff) &
      (!is_interior |
       (((cam_hist.glossy_bounce() + 1u) < limits.maximum_glossy) & refl_ok));
  const Bool t_ok =
      (cam_hist.transmission_bounce() < limits.maximum_transmission) &
      (Bool{surf_ctx.options.refractive_caustics} | !prev_diff) &
      (!is_interior |
       ((cam_hist.transmission_bounce() + 1u) < limits.maximum_transmission));
  return {d_ok, g_ok, t_ok};
}

[[nodiscard]] inline Bool veach_delta_lobe_allowed(
    const UInt &label,
    const VeachLobeMask &mask) noexcept {
  const Bool is_diff = (label & shaders::closure::label_diffuse) != 0u;
  const Bool is_glos = (label & shaders::closure::label_glossy) != 0u;
  const Bool is_tran = (label & shaders::closure::label_transmit) != 0u;
  return (!is_diff | mask.diffuse_ok) & (!is_glos | mask.glossy_ok) & (!is_tran | mask.transmit_ok);
}

inline void veach_filter_bsdf_lobes(
    const Var<BidirBsdfEval> &ev,
    const VeachLobeMask &mask,
    Float3 &out_f,
    UInt &out_lbl) noexcept {
  const Float3 d_c = ev.diffuse_f_cos;
  const Float3 g_c = ev.glossy_f_cos;
  const Float3 t_c = max(ev.f_cos - d_c - g_c, make_float3(0.0f));
  const Float3 d_use = select(make_float3(0.0f), d_c, mask.diffuse_ok);
  const Float3 g_use = select(make_float3(0.0f), g_c, mask.glossy_ok);
  const Float3 t_use = select(make_float3(0.0f), t_c, mask.transmit_ok);
  out_f = select(d_use + g_use + t_use, ev.f_cos,
                 mask.diffuse_ok & mask.glossy_ok & mask.transmit_ok);
  const Float wd = luminance(abs(d_use));
  const Float wg = luminance(abs(g_use));
  const Float wt = luminance(abs(t_use));
  out_lbl = select(
      select(UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect},
             UInt{shaders::closure::label_transmit},
             (wt > 0.0f) & (wt > wd)),
      UInt{shaders::closure::label_glossy | shaders::closure::label_reflect},
      (wg > 0.0f) & (wg >= wd) & (wg >= wt));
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
    Bool &out_holdout_terminated,
    const BidirSurfaceEvalInput &eval_in = {}) noexcept {
  Var<VeachVertexGpu> v{};
  v.p = ray->origin() + ray->direction() * hit_t;
  v.inst_id = inst_id;
  v.prim_id = prim_id;
  v.bary = bary;
  v.light_dist_idx = kInvalidId;
  v.spec_eta = 1.0f;
  v.portal_seg_beta = make_float3(1.0f);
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
        if (surf_ctx.options.has_filter_glossy) {
          const Bool has_gt = bidir_pool_has_glossy_or_transmission(pool);
          $if(has_gt) { flags |= kFlagHasGlossyOrTransmission; };
          const Float blur_pdf = params.filter_glossy * eval_in.minimum_bsdf_pdf;
          $if((params.filter_glossy < std::numeric_limits<float>::max()) &
              (eval_in.minimum_bsdf_pdf < 1.0e30f) & (blur_pdf < 1.0f) & has_gt) {
            flags |= kFlagFilterGlossyBlurred;
          };
        }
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
      },
      eval_in);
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
      SurfaceHistory{make_uint2(0x100fu, 0u)}, out_is_delta, out_eta, dummy_holdout);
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
  Bool any_interior_gt = false;
  UInt sss_chk = 0u;
  $while(sss_chk + 1u < len) {
    const auto v_chk = verts.read(base + sss_chk);
    has_sss |= veach_has_flag(
        v_chk, kFlagSubsurfaceExit | kFlagBssrdfEntryBsdfBranch | kFlagPortalExit);
    $if((sss_chk >= 1u) & (sss_chk + 2u < len)) {
      any_interior_gt |= veach_has_flag(v_chk, kFlagHasGlossyOrTransmission);
    };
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
    Bool lens_prefix_gt = false;
    Int u_gt = 1;
    $while(u_gt <= a - 2) {
      lens_prefix_gt |= veach_has_flag(
          verts.read(base + cast<luisa::uint>(u_gt)), kFlagHasGlossyOrTransmission);
      u_gt += 1;
    };
    $if(!lens_prefix_gt) {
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
    };

    // 2. Caustic perturbation: len >= 4, v[k-1] non-delta surface, v[k-2] delta
    $if((len >= 4u) & !any_interior_gt) {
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
    $if(!any_interior_gt & (a >= 2) & (unpack_type(va.packed_type_flags) == kVertSurface)) {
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
    $if(!any_interior_gt & (a >= 2) & (unpack_type(va.packed_type_flags) == kVertSurface) &
        !veach_is_delta(va)) {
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

inline void veach_clear_from_camera_prefix(
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt count) noexcept {
  UInt ci = 0u;
  $while(ci < count) {
    auto v = verts.read(base + ci);
    veach_set_flag(v, kVeachFlagFromCamera, false);
    verts.write(base + ci, v);
    ci += 1u;
  };
}

inline void veach_validate_prefix_limits(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    const BidirLightVertexMeta &v0_meta,
    const integrators::transport::state::Limits &limits,
    Int top_idx,
    SurfaceHistory &cam_hist,
    Float &cam_min_pdf,
    Bool &ok,
    PathCoroutineCutPolicy cuts) noexcept {
  Int k = top_idx;
  $while((k >= 1) & ok) {
    maybe_suspend(cuts, "veach_q_prefix_limits");
    $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
      ok = false;
    }
    $else {
      const auto vk = verts.read(base + cast<luisa::uint>(k));
      const Float3 w_prev = veach_dir_between(vk, verts.read(base + cast<luisa::uint>(k - 1)));
      const Float3 w_next = veach_dir_between(vk, verts.read(base + cast<luisa::uint>(k + 1)));
      const auto mask_k = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{k > 1});
      UInt step_lbl = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
      UInt step_flag = 0u;
      Float step_pdf = 0.0f;
      BidirSurfaceEvalInput eval_k{};
      eval_k.minimum_bsdf_pdf = cam_min_pdf;
      bidir_with_surface_svm_at(
          scene, surf_ctx, params, vk.p, vk.inst_id, vk.prim_id, vk.bary, w_next,
          [&](shaders::ShaderData &sd,
              const shaders::ClosurePool &pool,
              const shaders::TransformState &,
              const shaders::TriangleVertices &,
              const shaders::TriangleNormals &,
              Bool) noexcept {
            step_flag = sd.flag;
            $if(veach_is_delta(vk)) {
              const auto sp = bidir_bsdf_eval_specular_existing(
                  surf_ctx, sd, pool, w_prev, physical_radiance);
              step_lbl = sp.label;
              $if(!sp.valid | !veach_delta_lobe_allowed(sp.label, mask_k)) { ok = false; }
              $else {
                $if(k == 1) {
                  const auto sh = cam_hist.scatter(sp.label, sd.flag, limits).shader_state();
                  $if(!light_shader_visible(v0_meta.shader_flags, sh.visibility, sh.flag)) {
                    ok = false;
                  };
                };
              };
            }
            $else {
              const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, k == 1);
              const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, k == 1);
              const auto ev = bidir_bsdf_eval(
                  surf_ctx, sd, pool, w_prev, physical_radiance, l_flags, l_obj);
              Float3 eff_f = make_float3(0.0f);
              veach_filter_bsdf_lobes(ev, mask_k, eff_f, step_lbl);
              step_pdf = ev.pdf_w;
              $if(is_black(eff_f) | (ev.pdf_w <= 1.0e-12f)) { ok = false; };
            };
          },
          eval_k);
      cam_hist = cam_hist.scatter(step_lbl, step_flag, limits);
      cam_min_pdf = select(
          cam_min_pdf, min(cam_min_pdf, step_pdf),
          !veach_is_delta(vk) & (step_pdf > 0.0f));
      $if((cam_hist.bounce() > limits.maximum) |
          (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
          (cam_hist.glossy_bounce() > limits.maximum_glossy) |
          (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
        ok = false;
      };
      k -= 1;
    };
  };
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
  const auto limits = bidir_state_limits(params, surf_ctx.options.surface_reflection_limit);

  // Prefix 0 .. l-1 (up to incoming edge into v[l])
  bidir::BidirLightVertexMeta v0_meta{};
  Bool has_sss = false;
  UInt sss_chk = 0u;
  $while(sss_chk + 1u < len) {
    has_sss |= veach_has_flag(
        verts.read(base + sss_chk),
        kFlagSubsurfaceExit | kFlagBssrdfEntryBsdfBranch | kFlagPortalExit);
    sss_chk += 1u;
  };

  $if((len >= 2u) & !has_sss) {
    const auto v0_all = verts.read(base + 0u);
    v0_meta = bidir_light_vertex_meta(
        scene, v0_all.packed_type_flags, v0_all.inst_id, v0_all.prim_id, v0_all.light_dist_idx);
  };
  $if(l >= 1) {
    maybe_suspend(cuts, "veach_unchanged_v0");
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
        v0.ng, w0, veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight),
        nullptr, v0.inst_id);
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

    // Prefix 1 .. l-1 (ordered light-to-cam in array, evaluate limits/caustics camera-to-light l-1 .. 1)
    Int i = l - 1;
    $while((i >= 1) & ok) {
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
        const auto mask = veach_cam_lobe_mask(
            surf_ctx, SurfaceHistory::camera(params.max_bounces), limits, Bool{i > 1});
        BidirCausticsScope prefix_caustics{
            surf_ctx.kg, Bool{surf_ctx.options.reflective_caustics} | Bool{i == 1},
            Bool{surf_ctx.options.refractive_caustics} | Bool{i == 1}};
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
                $if(!sp.valid | !veach_delta_lobe_allowed(sp.label, mask)) { ok = false; }
                $else {
                  Float lc = 1.0f;
                  $if(i == 1) {
                    const auto sh = SurfaceHistory::camera(params.max_bounces)
                                        .scatter(sp.label, sd.flag, limits)
                                        .shader_state();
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
                Float3 eff_f = make_float3(0.0f);
                UInt unused_lbl = 0u;
                veach_filter_bsdf_lobes(ev, mask, eff_f, unused_lbl);
                const Float cos_out = abs(dot(w_next, vi.ng));
                S *= eff_f * (cos_out / d2);
              };
            });
        const Float mc = max_component(S);
        $if((mc <= 0.0f) | isnan(mc) | isinf(mc)) {
          ok = false;
        }
        $else {
          S /= mc;
          i -= 1;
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

  // Suffix len-2 .. m+1 (camera-to-light so cam_hist and min_pdf track exactly)
  $if(ok & (m >= 0) & (m < cast<int>(len) - 1)) {
    const auto vm = verts.read(base + cast<luisa::uint>(m));
    const auto vmp = verts.read(base + cast<luisa::uint>(m + 1));
    $if(unpack_type(vm.packed_type_flags) == kVertSurface) {
      S *= abs(dot(veach_dir_between(vm, vmp), vm.ng));
    };

    SurfaceHistory cam_hist = SurfaceHistory::camera(params.max_bounces);
    Float cam_min_pdf = std::numeric_limits<float>::max();
    Int i = cast<int>(len) - 2;
    $while((i >= m + 1) & ok) {
      maybe_suspend(cuts, "veach_unchanged_suffix");
      $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
        ok = false;
      }
      $else {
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
          const auto mask = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{i > 1});
          BidirSurfaceEvalInput eval_i{};
          eval_i.minimum_bsdf_pdf = cam_min_pdf;
          UInt step_lbl = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
          UInt step_flag = 0u;
          Float step_pdf = 0.0f;
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_next,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &,
                  const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &,
                  Bool) noexcept {
                step_flag = sd.flag;
                $if(veach_is_delta(vi)) {
                  const auto sp = bidir_bsdf_eval_specular_existing(
                      surf_ctx, sd, pool, w_prev, physical_radiance);
                  step_lbl = sp.label;
                  $if(!sp.valid | !veach_delta_lobe_allowed(sp.label, mask)) { ok = false; }
                  $else {
                    Float lc = 1.0f;
                    $if(i == 1) {
                      const auto sh = cam_hist.scatter(sp.label, sd.flag, limits).shader_state();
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
                  Float3 eff_f = make_float3(0.0f);
                  veach_filter_bsdf_lobes(ev, mask, eff_f, step_lbl);
                  step_pdf = ev.pdf_w;
                  const Float cos_out = abs(dot(w_next, vi.ng));
                  S *= eff_f * (cos_out / d2);
                };
              },
              eval_i);
          cam_hist = cam_hist.scatter(step_lbl, step_flag, limits);
          cam_min_pdf = select(
              cam_min_pdf, min(cam_min_pdf, step_pdf),
              !veach_is_delta(vi) & (step_pdf > 0.0f));
          const Float mc = max_component(S);
          $if((mc <= 0.0f) | isnan(mc) | isinf(mc)) {
            ok = false;
          }
          $else {
            S /= mc;
            i -= 1;
          };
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
