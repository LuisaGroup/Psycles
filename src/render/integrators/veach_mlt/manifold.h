#pragma once

#include "../transport/bidir/traversal.h"
#include "path.h"
#include "../../schedule/coro/coro_transitions.h"

namespace psycles::render::detail::bidir {

// 2x2 matrix stored row-major as float4(m00, m01, m10, m11).
[[nodiscard]] inline Float4 mf_mat_mul(Float4 a, Float4 b) noexcept {
  return make_float4(
      a.x * b.x + a.y * b.z,
      a.x * b.y + a.y * b.w,
      a.z * b.x + a.w * b.z,
      a.z * b.y + a.w * b.w);
}

[[nodiscard]] inline Float2 mf_mat_vec(Float4 m, Float2 v) noexcept {
  return make_float2(m.x * v.x + m.y * v.y, m.z * v.x + m.w * v.y);
}

[[nodiscard]] inline Float4 mf_mat_inv(Float4 m, Bool &ok) noexcept {
  const Float det = m.x * m.w - m.y * m.z;
  ok = (abs(det) > 1.0e-12f) & !isnan(det) & !isinf(det);
  const Float inv_det = select(0.0f, 1.0f / det, ok);
  return make_float4(m.w * inv_det, -m.y * inv_det, -m.z * inv_det, m.x * inv_det);
}

[[nodiscard]] inline Float mf_mat_det(Float4 m) noexcept {
  return m.x * m.w - m.y * m.z;
}

// Compute specular manifold constraint C_j = (dot(h, T1), dot(h, T2)) and 2x2 Jacobian blocks
// (A_j, B_j, C_jmat) for vertex z[j] (1 <= j <= m) using Psycles' smooth differential geometry.
// Note: stores z[0..m+1] in buffer scratch `work` (at `work_base`).
inline void mf_eval_system(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const BufferVar<VeachVertexGpu> &z_buf,
    UInt z_base,
    UInt m,
    ArrayVar<float2, kMaxManifoldChain> &out_C,
    ArrayVar<float4, kMaxManifoldChain> &out_A,
    ArrayVar<float4, kMaxManifoldChain> &out_B,
    ArrayVar<float4, kMaxManifoldChain> &out_Cmat,
    ArrayVar<float3, kMaxManifoldChain> &out_T1,
    ArrayVar<float3, kMaxManifoldChain> &out_T2,
    Float &out_max_err,
    Bool &out_ok,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none,
    const char *sys_stage = "veach_mf_sys_vertex") noexcept {
  out_ok = (m >= 1u) & (m <= kMaxManifoldChain);
  out_max_err = 0.0f;

  ArrayVar<float3, kMaxManifoldChain + 2u> dg_T1;
  ArrayVar<float3, kMaxManifoldChain + 2u> dg_T2;
  ArrayVar<float3, kMaxManifoldChain + 2u> dg_dn_dx;
  ArrayVar<float3, kMaxManifoldChain + 2u> dg_dn_dy;
  ArrayVar<float, kMaxManifoldChain + 2u> dg_ior;

  // Fill differential frames for anchor z[0], specular chain z[1..m], and target z[m+1].
  $if(out_ok) {
    UInt j = 0u;
    $while((j <= m + 1u) & out_ok) {
      maybe_suspend(cuts, sys_stage);
      dg_ior[j] = 1.0f;
      const auto zj = z_buf.read(z_base + j);
      $if((unpack_type(zj.packed_type_flags) == kVertSurface) & (zj.inst_id != kInvalidId)) {
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, zj.p, zj.inst_id, zj.prim_id, zj.bary, zj.ns,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &transforms,
                const shaders::TriangleVertices &verts,
                const shaders::TriangleNormals &norms,
                Bool backfacing) noexcept {
              const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
              dg_T1[j] = dg.T1;
              dg_T2[j] = dg.T2;
              dg_dn_dx[j] = dg.dn_dx;
              dg_dn_dy[j] = dg.dn_dy;
              Bool tmp_delta = false;
              Float tmp_eta = 1.0f;
              Bool tmp_gr = false;
              bidir_pool_primary_specular_info(pool, tmp_delta, tmp_eta, tmp_gr);
              dg_ior[j] = select(
                  select(zj.spec_eta, 1.0f / max(zj.spec_eta, 1.0e-4f), zj.spec_eta < 1.0f),
                  tmp_eta, tmp_gr & (tmp_eta > 1.0e-4f));
            });
      }
      $else {
        const auto zn = z_buf.read(z_base + select(j - 1u, 1u, j == 0u));
        const Float3 d = zn.p - zj.p;
        Float3 s = make_float3(1.0f, 0.0f, 0.0f);
        Float3 t = make_float3(0.0f, 1.0f, 0.0f);
        build_onb(safe_normalize(d), s, t);
        dg_T1[j] = s;
        dg_T2[j] = t;
        dg_dn_dx[j] = make_float3(0.0f);
        dg_dn_dy[j] = make_float3(0.0f);
      };
      j += 1u;
    };

    j = 1u;
    $while((j <= m) & out_ok) {
      const auto z_prev = z_buf.read(z_base + j - 1u);
      const auto z_cur = z_buf.read(z_base + j);
      const auto z_next = z_buf.read(z_base + j + 1u);

      const Float3 d_prev = z_prev.p - z_cur.p;
      const Float3 d_next = z_next.p - z_cur.p;
      const Float dist_i = length(d_prev);
      const Float dist_o = length(d_next);
      $if((dist_i <= 1.0e-6f) | (dist_o <= 1.0e-6f)) {
        out_ok = false;
        $break;
      };
      const Float3 w_i = d_prev / dist_i;
      const Float3 w_o = d_next / dist_o;

      const Float cos_i_ns = dot(w_i, z_cur.ns);
      const Float cos_o_ns = dot(w_o, z_cur.ns);
      const Bool is_tr = veach_is_spec_transmission(z_cur);

      Float eta_i = 1.0f;
      Float eta_o = 1.0f;
      $if(!is_tr) {
        $if(cos_i_ns * cos_o_ns <= 0.0f) {
          out_ok = false;
          $break;
        };
      }
      $else {
        $if(cos_i_ns * cos_o_ns >= 0.0f) {
          out_ok = false;
          $break;
        };
        const Float ior = max(dg_ior[j], 1.0e-4f);
        $if(cos_o_ns > 0.0f) {
          eta_o = 1.0f;
          eta_i = ior;
        }
        $else {
          eta_o = ior;
          eta_i = 1.0f;
        };
        $if(abs(eta_i - eta_o) <= 1.0e-5f) {
          out_ok = false;
          $break;
        };
      };

      const Float3 H = eta_i * w_i + eta_o * w_o;
      const Float L = length(H);
      $if((L <= 1.0e-6f) | isnan(L) | isinf(L)) {
        out_ok = false;
        $break;
      };
      const Float3 h = H / L;
      const Float3 T1j = dg_T1[j];
      const Float3 T2j = dg_T2[j];
      const Float3 dnj_dx = dg_dn_dx[j];
      const Float3 dnj_dy = dg_dn_dy[j];
      out_T1[j - 1u] = T1j;
      out_T2[j - 1u] = T2j;

      const Float cs = dot(h, T1j);
      const Float ct = dot(h, T2j);
      out_C[j - 1u] = make_float2(cs, ct);
      out_max_err = max(out_max_err, max(abs(cs), abs(ct)));

      auto fill_neighbor = [&](Float3 w, Float eta, Float dist, Float3 dp_u, Float3 dp_v) -> Float4 {
        const Float coef = eta / max(dist * L, 1.0e-12f);
        const Float3 dw_u = (dp_u - dot(dp_u, w) * w) * coef;
        const Float3 dw_v = (dp_v - dot(dp_v, w) * w) * coef;
        const Float3 dh_u = dw_u - h * dot(dw_u, h);
        const Float3 dh_v = dw_v - h * dot(dw_v, h);
        return make_float4(dot(dh_u, T1j), dot(dh_v, T1j), dot(dh_u, T2j), dot(dh_v, T2j));
      };

      out_A[j - 1u] = fill_neighbor(w_i, eta_i, dist_i, dg_T1[j - 1u], dg_T2[j - 1u]);
      out_Cmat[j - 1u] = fill_neighbor(w_o, eta_o, dist_o, dg_T1[j + 1u], dg_T2[j + 1u]);

      auto eval_dh_self = [&](Float3 dp) -> Float3 {
        const Float ci = -eta_i / max(dist_i * L, 1.0e-12f);
        const Float co = -eta_o / max(dist_o * L, 1.0e-12f);
        const Float3 dH = ci * (dp - dot(dp, w_i) * w_i) + co * (dp - dot(dp, w_o) * w_o);
        return dH - h * dot(dH, h);
      };

      const Float3 dh_su = eval_dh_self(T1j);
      const Float3 dh_sv = eval_dh_self(T2j);
      const Float h_dot_n = dot(h, z_cur.ns);
      const Float4 Bj = make_float4(
          dot(dh_su, T1j) - h_dot_n * dot(dnj_dx, T1j),
          dot(dh_sv, T1j) - h_dot_n * dot(dnj_dy, T1j),
          dot(dh_su, T2j) - h_dot_n * dot(dnj_dx, T2j),
          dot(dh_sv, T2j) - h_dot_n * dot(dnj_dy, T2j));
      out_B[j - 1u] = Bj;
      j += 1u;
    };
  };
}

// 2x2 block-tridiagonal Thomas solver (m <= kMaxManifoldChain).
inline void mf_solve_tridiag(
    UInt m,
    const ArrayVar<float4, kMaxManifoldChain> &A,
    const ArrayVar<float4, kMaxManifoldChain> &B,
    const ArrayVar<float4, kMaxManifoldChain> &Cmat,
    const ArrayVar<float2, kMaxManifoldChain> &rhs,
    ArrayVar<float2, kMaxManifoldChain> &out_x,
    Bool &out_ok) noexcept {
  ArrayVar<float4, kMaxManifoldChain> cp;
  ArrayVar<float2, kMaxManifoldChain> dp;
  Bool ok = false;
  const Float4 b0_inv = mf_mat_inv(B[0u], ok);
  out_ok = ok;
  $if(ok) {
    $if(m > 1u) { cp[0u] = mf_mat_mul(b0_inv, Cmat[0u]); };
    dp[0u] = mf_mat_vec(b0_inv, rhs[0u]);

    UInt j = 1u;
    $while((j < m) & out_ok) {
      const Float4 denom = B[j] - mf_mat_mul(A[j], cp[j - 1u]);
      Bool step_ok = false;
      const Float4 denom_inv = mf_mat_inv(denom, step_ok);
      $if(!step_ok) {
        out_ok = false;
        $break;
      };
      $if(j + 1u < m) { cp[j] = mf_mat_mul(denom_inv, Cmat[j]); };
      const Float2 r = rhs[j] - mf_mat_vec(A[j], dp[j - 1u]);
      dp[j] = mf_mat_vec(denom_inv, r);
      j += 1u;
    };

    $if(out_ok) {
      out_x[m - 1u] = dp[m - 1u];
      Int k = cast<int>(m) - 2;
      $while(k >= 0) {
        const UInt uk = cast<luisa::uint>(k);
        const Float2 cx = mf_mat_vec(cp[uk], out_x[uk + 1u]);
        out_x[uk] = dp[uk] - cx;
        k -= 1;
      };
    };
  };
}

// Analytical manifold Jacobian dw_{b -> b-1} / dA_c (matching rrender/veach_mlt_core.hpp:1901-1937).
[[nodiscard]] inline Float mf_eval_jacobian_det(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const BufferVar<VeachVertexGpu> &z_buf,
    UInt z_base,
    UInt m,
    Bool &out_ok,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none,
    const char *sys_stage = "veach_mf_jac_sys") noexcept {
  ArrayVar<float2, kMaxManifoldChain> C;
  ArrayVar<float4, kMaxManifoldChain> A;
  ArrayVar<float4, kMaxManifoldChain> B;
  ArrayVar<float4, kMaxManifoldChain> Cmat;
  ArrayVar<float3, kMaxManifoldChain> T1;
  ArrayVar<float3, kMaxManifoldChain> T2;
  Float max_err = 0.0f;
  Bool sys_ok = false;
  mf_eval_system(scene, surf_ctx, params, z_buf, z_base, m, C, A, B, Cmat, T1, T2,
                 max_err, sys_ok, cuts, sys_stage);

  Float dw_dA0 = 0.0f;
  out_ok = false;
  $if(sys_ok & (max_err <= 5.0e-3f)) {
    ArrayVar<float2, kMaxManifoldChain> rhs0;
    ArrayVar<float2, kMaxManifoldChain> rhs1;
    ArrayVar<float2, kMaxManifoldChain> sol0;
    ArrayVar<float2, kMaxManifoldChain> sol1;
    UInt i = 0u;
    $while(i < m) {
      rhs0[i] = make_float2(0.0f);
      rhs1[i] = make_float2(0.0f);
      i += 1u;
    };
    const Float4 A0 = A[0u];
    rhs0[0u] = make_float2(-A0.x, -A0.z);
    rhs1[0u] = make_float2(-A0.y, -A0.w);
    Bool ok0 = false, ok1 = false;
    mf_solve_tridiag(m, A, B, Cmat, rhs0, sol0, ok0);
    mf_solve_tridiag(m, A, B, Cmat, rhs1, sol1, ok1);
    $if(ok0 & ok1) {
      const Float2 s0 = sol0[m - 1u];
      const Float2 s1 = sol1[m - 1u];
      const Float det_T = abs(s0.x * s1.y - s1.x * s0.y);
      const auto zm = z_buf.read(z_base + m);
      const auto zb = z_buf.read(z_base + m + 1u);
      const Float3 d_mb = zb.p - zm.p;
      const Float d2_mb = dot(d_mb, d_mb);
      $if(d2_mb > 1.0e-12f) {
        const Float3 w_mb = d_mb * rsqrt(d2_mb);
        const Float cos_m = abs(dot(w_mb, zm.ng));
        const Float val = (cos_m / d2_mb) * det_T;
        $if((val > 1.0e-20f) & !isnan(val) & !isinf(val)) {
          dw_dA0 = val;
          out_ok = true;
        };
      };
    };
  };
  return dw_dA0;
}

// Damped Newton Manifold Walk projecting specular vertices onto same instance (`orig_inst`).
inline void mf_walk(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const BufferVar<VeachVertexGpu> &z_buf,
    UInt z_base,
    UInt m,
    UInt max_iters,
    Float conv_tol,
    Float step_scale,
    Bool require_verify,
    Float verify_tol,
    Bool &out_ok,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none,
    const char *iter_stage = "veach_mf_walk_iter",
    const char *sys_stage = "veach_mf_walk_sys",
    const char *proj_stage = "veach_mf_walk_proj") noexcept {
  out_ok = false;
  ArrayVar<luisa::uint, kMaxManifoldChain> orig_inst;
  ArrayVar<luisa::uint, kMaxManifoldChain> orig_tr;
  ArrayVar<float3, kMaxManifoldChain> p_target;

  UInt init_i = 0u;
  $while(init_i < m) {
    const auto zi = z_buf.read(z_base + init_i + 1u);
    orig_inst[init_i] = zi.inst_id;
    orig_tr[init_i] = select(0u, 1u, veach_is_spec_transmission(zi));
    init_i += 1u;
  };

  Float beta_step = min(1.0f, max(0.05f, step_scale));
  Bool projected = !require_verify;

  UInt iter = 0u;
  Bool walk_active = iter < max_iters;
  $while(walk_active) {
    maybe_suspend(cuts, iter_stage);
    ArrayVar<float2, kMaxManifoldChain> C;
    ArrayVar<float4, kMaxManifoldChain> A;
    ArrayVar<float4, kMaxManifoldChain> B;
    ArrayVar<float4, kMaxManifoldChain> Cmat;
    ArrayVar<float3, kMaxManifoldChain> T1;
    ArrayVar<float3, kMaxManifoldChain> T2;
    Float max_err = 0.0f;
    Bool sys_ok = false;
    mf_eval_system(scene, surf_ctx, params, z_buf, z_base, m, C, A, B, Cmat, T1, T2,
                   max_err, sys_ok, cuts, sys_stage);
    $if(!sys_ok) {
      walk_active = false;
    }
    $else {
      const Bool converged = max_err < conv_tol;
      $if(converged & projected) {
        out_ok = true;
        walk_active = false;
      }
      $else {
        const Bool verify = converged;
        Bool step_ok = true;
        $if(verify) {
          UInt j = 0u;
          $while(j < m) {
            p_target[j] = z_buf.read(z_base + j + 1u).p;
            j += 1u;
          };
        }
        $else {
          ArrayVar<float2, kMaxManifoldChain> rhs;
          ArrayVar<float2, kMaxManifoldChain> dx;
          UInt j = 0u;
          $while(j < m) {
            rhs[j] = -C[j];
            j += 1u;
          };
          mf_solve_tridiag(m, A, B, Cmat, rhs, dx, step_ok);
          $if(!step_ok) {
            walk_active = false;
          }
          $else {
            j = 0u;
            $while(j < m) {
              const Float2 d = dx[j] * beta_step;
              const Float3 pz = z_buf.read(z_base + j + 1u).p;
              p_target[j] = pz + d.x * T1[j] + d.y * T2[j];
              j += 1u;
            };
          };
        };

        $if(walk_active) {
          // Project updated vertices onto same instance by shooting from neighbor j+1 toward p_target[j-1].
          Bool proj_ok = true;
          Var<VeachVertexGpu> prev_proj = z_buf.read(z_base + m + 1u);
          ArrayVar<float3, kMaxManifoldChain> backup_p;
          ArrayVar<float3, kMaxManifoldChain> backup_ng;
          ArrayVar<float3, kMaxManifoldChain> backup_ns;
          ArrayVar<float2, kMaxManifoldChain> backup_bary;
          ArrayVar<luisa::uint, kMaxManifoldChain> backup_prim;
          ArrayVar<float, kMaxManifoldChain> backup_eta;
          ArrayVar<luisa::uint, kMaxManifoldChain> backup_pf;

          UInt bi = 0u;
          $while(bi < m) {
            const auto bz = z_buf.read(z_base + bi + 1u);
            backup_p[bi] = bz.p;
            backup_ng[bi] = bz.ng;
            backup_ns[bi] = bz.ns;
            backup_bary[bi] = bz.bary;
            backup_prim[bi] = bz.prim_id;
            backup_eta[bi] = bz.spec_eta;
            backup_pf[bi] = bz.packed_type_flags;
            bi += 1u;
          };

          Int j = cast<int>(m);
          $while((j >= 1) & proj_ok) {
            maybe_suspend(cuts, proj_stage);
            const UInt uj = cast<luisa::uint>(j);
            const Float3 pt = p_target[uj - 1u];
            const Bool on_surf = unpack_type(prev_proj.packed_type_flags) == kVertSurface;
            Float3 d_raw = pt - prev_proj.p;
            $if(dot(d_raw, d_raw) <= 1.0e-12f) {
              proj_ok = false;
            }
            $else {
              Float3 dir = normalize(d_raw);
              Float3 ray_o = select(prev_proj.p, offset_ray_origin_dir(prev_proj.p, prev_proj.ng, dir), on_surf);
              const Float3 d_adj = pt - ray_o;
              $if(dot(d_adj, d_adj) <= 1.0e-12f) {
                proj_ok = false;
              }
              $else {
                dir = normalize(d_adj);
                const auto ray = make_ray(ray_o, dir, 0.0f, kInfDist);
                const auto hit = bidir_trace_closest(
                    scene, ray, prev_proj.inst_id, prev_proj.prim_id, 0xffu,
                    surf_ctx.options.residency);
                $if(!!hit->miss() | (hit.inst != orig_inst[uj - 1u])) {
                  proj_ok = false;
                }
                $else {
                  Bool is_d = false;
                  Float eta = 1.0f;
                  Var<VeachVertexGpu> zh = veach_vertex_from_hit(
                      scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary,
                      hit->committed_ray_t, is_d, eta);
                  $if(!is_d | veach_has_flag(zh, kFlagBssrdfEntryBsdfBranch)) {
                    proj_ok = false;
                  }
                  $else {
                    veach_set_flag(zh, kVeachFlagSpecTransmit, orig_tr[uj - 1u] != 0u);
                    $if(verify & (length(zh.p - pt) > verify_tol)) {
                      proj_ok = false;
                    }
                    $else {
                      z_buf.write(z_base + uj, zh);
                      prev_proj = zh;
                      j -= 1;
                    };
                  };
                };
              };
            };
          };

          $if(verify) {
            out_ok = proj_ok;
            walk_active = false;
          }
          $elif(proj_ok) {
            projected = true;
            beta_step = min(1.0f, beta_step * 2.0f);
            iter += 1u;
            walk_active = iter < max_iters;
          }
          $else {
            // Restore backup before halving step.
            UInt ri = 0u;
            $while(ri < m) {
              Var<VeachVertexGpu> rv{};
              rv.p = backup_p[ri];
              rv.ng = backup_ng[ri];
              rv.ns = backup_ns[ri];
              rv.bary = backup_bary[ri];
              rv.inst_id = orig_inst[ri];
              rv.prim_id = backup_prim[ri];
              rv.spec_eta = backup_eta[ri];
              rv.light_dist_idx = kInvalidId;
              rv.packed_type_flags = backup_pf[ri];
              rv.portal_seg_beta = make_float3(1.0f);
              z_buf.write(z_base + ri + 1u, rv);
              ri += 1u;
            };
            beta_step *= 0.5f;
            $if(beta_step < 1.0e-3f) {
              walk_active = false;
            }
            $else {
              iter += 1u;
              walk_active = iter < max_iters;
            };
          };
        };
      };
    };
  };
}

// Evaluate Q_manifold such that S_unchanged(c, len) * Q_manifold = path contribution / manifold proposal pdf.
[[nodiscard]] inline Float3 mf_eval_Q(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    const BufferVar<VeachVertexGpu> &work,
    UInt work_base,
    UInt len,
    UInt c,
    UInt b,
    Bool &out_ok,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  out_ok = false;
  Float3 Q = make_float3(1.0f);
  const UInt m_spec = b - c - 1u;
  $if((b >= 2u) & (b + 2u <= len) & (m_spec >= 1u) & (m_spec <= kMaxManifoldChain)) {
    const auto vcam = verts.read(base + len - 1u);
    const auto vprev = verts.read(base + len - 2u);
    $if(veach_camera_edge_valid(cam, vcam, vprev)) {
      Bool chain_ok = true;
      const auto limits = bidir_state_limits(params, surf_ctx.options.surface_reflection_limit);
      SurfaceHistory cam_hist = SurfaceHistory::camera(params.max_bounces);
      const auto v0_mf = verts.read(base + 0u);
      const auto v0_meta = bidir_light_vertex_meta(
          scene, v0_mf.packed_type_flags, v0_mf.inst_id, v0_mf.prim_id, v0_mf.light_dist_idx);
      const UInt bounce_chk = select(UInt{0u}, len - 3u, len >= 3u);
      $if(lighting::select_reached_max_bounces(bounce_chk, v0_meta.max_bounces)) {
        chain_ok = false;
      };
      if (scene->has_receiver_links) {
        const auto v1_mf = verts.read(base + 1u);
        $if(excludes_light_path(
                *scene, v0_meta.light_obj,
                bidir_instance_source_object(scene, v1_mf.inst_id), false)) {
          chain_ok = false;
        };
      }

      // Camera-side specular chain v[len-2] .. v[b+1]
      Int i = cast<int>(len) - 2;
      $while((i > cast<int>(b)) & chain_ok) {
        maybe_suspend(cuts, "veach_mf_q_cam_spec");
        $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
          chain_ok = false;
        }
        $else {
          const auto vi = verts.read(base + cast<luisa::uint>(i));
          const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
          const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_in,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &,
                  const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &,
                  Bool) noexcept {
                const auto sp = bidir_bsdf_eval_specular_existing(
                    surf_ctx, sd, pool, w_out, physical_radiance);
                $if(!sp.valid) { chain_ok = false; }
                $else {
                  cam_hist = cam_hist.scatter(sp.label, sd.flag, limits);
                  $if((cam_hist.bounce() > limits.maximum) |
                      (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                      (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                      (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                    chain_ok = false;
                  };
                  Q *= sp.weight * sp.pdf_w;
                };
              });
        };
        i -= 1;
      };

      // Non-delta surface v[b] (f_cos already includes |dot(w_b_spec, ns_b)|!)
      $if(chain_ok) {
        maybe_suspend(cuts, "veach_mf_q_vb");
        $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
          chain_ok = false;
        }
        $else {
          const auto vb = verts.read(base + b);
          const Float3 w_b_cam = veach_dir_between(vb, verts.read(base + b + 1u));
          const Float3 w_b_spec = veach_dir_between(vb, verts.read(base + b - 1u));
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vb.p, vb.inst_id, vb.prim_id, vb.bary, w_b_cam,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &,
                  const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &,
                  Bool) noexcept {
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, w_b_spec, physical_radiance);
                const Bool use_diff =
                    !is_black(ev.diffuse_f_cos) &
                    (luminance(ev.diffuse_f_cos) >= luminance(ev.glossy_f_cos));
                const UInt b_lbl = select(
                    select(UInt{shaders::closure::label_glossy},
                           UInt{shaders::closure::label_glossy | shaders::closure::label_reflect},
                           !is_black(ev.glossy_f_cos)),
                    UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect},
                    use_diff);
                cam_hist = cam_hist.scatter(b_lbl, sd.flag, limits);
                $if((cam_hist.bounce() > limits.maximum) |
                    (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                    (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                    (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                  chain_ok = false;
                };
                Q *= ev.f_cos;
              });
          $if(is_black(Q)) { chain_ok = false; };
        };
      };

      // Specular manifold chain v[b-1] .. v[c+1] (Radiance mode)
      i = cast<int>(b) - 1;
      $while((i > cast<int>(c)) & chain_ok) {
        maybe_suspend(cuts, "veach_mf_q_chain_spec");
        $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
          chain_ok = false;
        }
        $else {
          const auto vi = verts.read(base + cast<luisa::uint>(i));
          const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
          const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_in,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &,
                  const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &,
                  Bool) noexcept {
                const auto sp = bidir_bsdf_eval_specular_existing(
                    surf_ctx, sd, pool, w_out, physical_radiance);
                $if(!sp.valid) { chain_ok = false; }
                $else {
                  cam_hist = cam_hist.scatter(sp.label, sd.flag, limits);
                  $if((cam_hist.bounce() > limits.maximum) |
                      (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                      (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                      (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                    chain_ok = false;
                  };
                  Float lc = 1.0f;
                  $if(chain_ok & (i == 1)) {
                    const auto sh = cam_hist.shader_state();
                    $if(!light_shader_visible(v0_meta.shader_flags, sh.visibility, sh.flag)) {
                      chain_ok = false;
                    };
                    lc = bidir_apply_forward_light_contribution(
                        *scene, v0_meta.light_obj, sh.visibility, sh.flag);
                  };
                  Q *= sp.weight * sp.pdf_w * lc;
                };
              });
        };
        i -= 1;
      };

      // Analytical manifold Jacobian dw_{b->b-1} / dA_c (includes cos_0!).
      maybe_suspend(cuts, path_transition::veach_manifold_jacobian);
      $if(chain_ok) {
        UInt zi = 0u;
        $while(zi <= m_spec + 1u) {
          work.write(work_base + zi, verts.read(base + c + zi));
          zi += 1u;
        };
        Bool j_ok = false;
        const Float dw_dA0 = mf_eval_jacobian_det(
            scene, surf_ctx, params, work, work_base, m_spec, j_ok, cuts, "veach_mf_q_jac_sys");
        $if(!j_ok) { chain_ok = false; }
        $else { Q *= dw_dA0; };
      };

      // Anchor vertex v[c] factor (without double-counting cos_0).
      $if(chain_ok) {
        maybe_suspend(cuts, "veach_mf_q_vc");
        const auto vc = verts.read(base + c);
        const auto vc_next = verts.read(base + c + 1u);
        const Float3 w_c_out = veach_dir_between(vc, vc_next);
        $if(c == 0u) {
          $if(veach_is_infinite(vc)) {
            chain_ok = false;
          }
          $elif(veach_is_delta(vc)) {
            Q *= bidir_eval_finite_vertex_emission(
                scene, light_meta, vc.prim_id, vc.light_dist_idx,
                vc.ng, w_c_out, Bool{false}, &vc_next.p);
          }
          $else {
            $if(!veach_has_flag(vc, kFlagTwoSidedLight) & (dot(vc.ng, w_c_out) <= 1.0e-8f)) {
              chain_ok = false;
            }
            $else {
              Q *= bidir_eval_finite_vertex_emission(
                  scene, light_meta, vc.prim_id, vc.light_dist_idx,
                  vc.ng, w_c_out, veach_has_flag(vc, kFlagTwoSidedLight), &vc_next.p);
            };
          };
        }
        $else {
          $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
            chain_ok = false;
          }
          $else {
            const Float3 w_c_prev = veach_dir_between(vc, verts.read(base + c - 1u));
            const Float cos_c_out = max(abs(dot(w_c_out, vc.ng)), 1.0e-8f);
            const Float cos_c_prev = max(abs(dot(w_c_prev, vc.ng)), 1.0e-8f);
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, vc.p, vc.inst_id, vc.prim_id, vc.bary, w_c_prev,
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &pool,
                    const shaders::TransformState &,
                    const shaders::TriangleVertices &,
                    const shaders::TriangleNormals &,
                    Bool) noexcept {
                  // adjoint_importance includes |cos(w_c_out, ng_c)|; divide both cos_c_out & cos_c_prev.
                  const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, c == 1u);
                  const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, c == 1u);
                  const auto ev = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_c_out, adjoint_importance, l_flags, l_obj);
                  Q *= ev.f_cos / (cos_c_out * cos_c_prev);
                });
          };
        };
      };

      Q = sanitize_radiance(Q);
      $if(chain_ok & !is_black(Q)) {
        out_ok = true;
      };
    };
  };
  return Q;
}

} // namespace psycles::render::detail::bidir
