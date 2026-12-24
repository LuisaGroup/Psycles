#include "manifold_walk_core.h"

#include "../../schedule/memory/ooc/accel_cache.h"

#include <psycles/render/shaders/context/shader.h>

namespace psycles::luisa_backend::detail {
namespace {

using namespace luisa::compute;
namespace svm = cycles_svm;
namespace abi = compiler::cycles_svm;

class MneeCausticsSolver final : public CausticsSolver {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "mnee";
  }

  [[nodiscard]] Float3 evaluate(
      const CausticsTaskEvaluator &eval,
      const Var<CausticTaskCall> &task,
      const Var<RenderKernelParameters> &parameters,
      Bool &valid,
      Float3 *out_diffuse_weight,
      Float3 *out_glossy_weight,
      const SampledSpectrum *ext_path_throughput,
      const SampledSpectrum *ext_light_shader,
      UInt *vt_miss_page,
      UInt *ooc_miss_geom) const noexcept override {
    const auto &scene = eval.scene;
    Float3 result_rgb = make_float3(0.0f);
    Bool eval_valid = false;
    Float3 eval_diff_w = make_float3(0.0f);
    Float3 eval_gloss_w = make_float3(0.0f);
    UInt local_ooc_miss = ooc_invalid_geometry;
    UInt *const local_ooc_ptr =
        ooc_miss_geom != nullptr ? &local_ooc_miss : nullptr;
    const bool need_weights =
        out_diffuse_weight != nullptr && out_glossy_weight != nullptr;
    const char *outline_name =
        caustics_outline_name("mnee", eval.spectrum.get());

    $outline_with_name(outline_name) {
      const CausticsSpectralContext ctx{
          eval, task, parameters, need_weights,
          ext_path_throughput, ext_light_shader, vt_miss_page};

      const auto eval_caster_hit =
          [&](const MnTraceHit &hit, const Var<luisa::compute::Ray> &ray,
              CasterVertexVar &v, Bool &found_refractive,
              Bool &any_disp_out, SampledSpectrum *out_transmittance,
              Bool force_backfacing_from_v,
              Bool fixed_backfacing,
              Bool reject_wrong_side) noexcept {
            found_refractive = false;
            evaluate_caster_surface_svm(
                eval, ctx, task, parameters, hit, ray,
                [&](const svm::ShaderData &sd,
                    const svm::ClosurePool &closures,
                    const svm::TransformState &transforms,
                    const svm::TriangleVertices &vertices,
                    const svm::TriangleNormals &normals) noexcept {
                  const auto sel = select_refractive_closure(closures);
                  $if(sel.found) {
                    const auto actual_backfacing =
                        (sd.flag & static_cast<unsigned>(abi::SD_BACKFACING)) != 0u;
                    const auto side_mismatch =
                        reject_wrong_side & (actual_backfacing != fixed_backfacing);
                    $if(!side_mismatch) {
                      found_refractive = true;
                      const auto bf = select(actual_backfacing, fixed_backfacing,
                                             force_backfacing_from_v);
                      build_caster_geometry_frame(
                          sd, transforms, vertices, normals, bf, v);
                      v.inst = hit.inst;
                      v.prim = hit.prim;
                      v.cycles_object = hit.cycles_object;

                      Float eta_d = sel.eta_d;
                      $if(force_backfacing_from_v &
                          (actual_backfacing != fixed_backfacing)) {
                        eta_d = 1.0f / max(eta_d, 1.0e-5f);
                      };
                      if (ctx.swl) {
                        const Float abbe =
                            ctx.kg_caster.has_dispersive_materials()
                                ? ctx.kg_caster.shader_dispersion_abbe(sd.shader)
                                : Float{0.0f};
                        v.eta = eval.spectrum->hero_ior(eta_d, abbe, *ctx.swl);
                      } else {
                        v.eta = eta_d;
                      }
                      if (out_transmittance != nullptr) {
                        const auto cos_i = abs(dot(-ray->direction(), v.n));
                        *out_transmittance = eval_caster_transmission(
                            ctx.kg_caster, closures, sel.index, sd.shader,
                            cos_i, eta_d,
                            ctx.spectral ? eval.spectrum.get() : nullptr,
                            ctx.swl ? &*ctx.swl : nullptr, any_disp_out);
                      }
                    };
                  };
                });
          };

      const Var<LightGpu> light = scene->light_buffer->read(task.light_index);
      const auto is_distant =
          light.type == static_cast<std::uint32_t>(LightType::distant);
      const auto is_area =
          light.type == static_cast<std::uint32_t>(LightType::area);

      // Step A: Seed chain discovery from receiver toward light.
      std::array<CasterVertexVar, kMaxChainLen> v;
      UInt chain_len = 0u;
      Bool chain_ok = true;
      Bool unused_disp = false;
      {
        Float3 cur_p = task.receiver_p;
        UInt skip_inst = task.receiver_inst;
        UInt skip_prim = task.receiver_prim;
        Bool done_seed = false;
        UInt seed_i = 0u;
        $while((seed_i < kMaxChainLen) & !done_seed & chain_ok) {
          Float3 seed_dir = task.light_dir;
          Float tmax = cycles_light::distant_ray_length;
          $if(!is_distant) {
            const auto offset = task.light_p - cur_p;
            const auto dist = length(offset);
            $if(dist <= 1.0e-5f) {
              chain_ok = false;
              done_seed = true;
            }
            $else {
              seed_dir = offset / dist;
              tmax = max(dist - kRayEps, 0.0f);
            };
          };
          $if(!done_seed & chain_ok) {
            const auto seed_ray = make_ray(cur_p, seed_dir, kRayEps, tmax);
            const auto h = trace_mnee_surface(
                scene, seed_ray, skip_inst, skip_prim,
                surface_ray::invalid_primitive, surface_ray::invalid_primitive,
                surface_ray::invalid_primitive, task.light_cycles_object,
                local_ooc_ptr);
            if (local_ooc_ptr != nullptr) {
              $if(local_ooc_miss != ooc_invalid_geometry) {
                chain_ok = false;
                done_seed = true;
              };
            }
            $if(!done_seed & chain_ok) {
            $if(!h.hit) { done_seed = true; }
            $else {
              const auto is_caster =
                  (h.object_flags &
                   static_cast<unsigned>(abi::SD_OBJECT_CAUSTICS_CASTER)) != 0u;
              $if(!is_caster) {
                chain_ok = false;
                done_seed = true;
              }
              $else {
                Bool found_refr = false;
                CasterVertexVar hit_v{};
                eval_caster_hit(h, seed_ray, hit_v, found_refr, unused_disp,
                                nullptr, false, false, false);
                $if(!found_refr) {
                  chain_ok = false;
                  done_seed = true;
                }
                $else {
                  mux_store(v, seed_i, hit_v);
                  cur_p = hit_v.p;
                  skip_inst = h.inst;
                  skip_prim = h.prim;
                  chain_len += 1u;
                };
              };
            };
            };
          };
          seed_i += 1u;
        };
        $if(chain_ok & (chain_len == kMaxChainLen)) {
          Float3 tail_dir = task.light_dir;
          Float tmax = cycles_light::distant_ray_length;
          $if(!is_distant) {
            const auto off = task.light_p - cur_p;
            const auto d = length(off);
            tail_dir =
                select(task.light_dir, off / max(d, 1.0e-6f), d > 1.0e-5f);
            tmax = max(d - kRayEps, 0.0f);
          };
          const auto tail_ray = make_ray(cur_p, tail_dir, kRayEps, tmax);
          const auto tail_h = trace_mnee_surface(
              scene, tail_ray, skip_inst, skip_prim,
              surface_ray::invalid_primitive, surface_ray::invalid_primitive,
              surface_ray::invalid_primitive, task.light_cycles_object,
              local_ooc_ptr);
          if (local_ooc_ptr != nullptr) {
            $if(local_ooc_miss != ooc_invalid_geometry) { chain_ok = false; };
          }
          $if(tail_h.hit) { chain_ok = false; };
        };
      }

      chain_ok &= (chain_len >= 1u) &
                  (task.path_depth + chain_len <= parameters.max_bounces) &
                  (task.transmission_depth + chain_len <=
                   parameters.max_transmission_bounces);

      // Step B: Damped Block-Tridiagonal Newton Manifold Walk.
      const auto &eval_cv = eval_mnee_constraint_vertex_callable();
      const auto eval_mnee_vertex =
          [&](const CasterVertexVar &vi, const CasterVertexVar &v_prev,
              const CasterVertexVar &v_next, Expr<bool> has_prev,
              Expr<bool> has_next, Expr<luisa::float3> light_e1,
              Expr<luisa::float3> light_e2) noexcept {
            const Float3 p_prev = select(task.receiver_p, v_prev.p, has_prev);
            const Float3 T1_prev =
                select(make_float3(0.0f), v_prev.T1, has_prev);
            const Float3 T2_prev =
                select(make_float3(0.0f), v_prev.T2, has_prev);
            const Float3 p_light =
                select(task.light_p, task.light_dir, is_distant);
            const Float3 p_next = select(p_light, v_next.p, has_next);
            return eval_cv(p_prev, vi.p, p_next, vi.n, vi.T1, vi.T2, vi.dn_dx,
                           vi.dn_dy, vi.eta, T1_prev, T2_prev, v_next.T1,
                           v_next.T2, has_prev, has_next, is_distant, light_e1,
                           light_e2);
          };

      Bool converged = false;
      $if(chain_ok) {
        const NewtonWalkConfig walk_cfg{
            .max_iters = kMaxNewtonIters,
            .conv_tol = kConvTol,
            .step_converged_err_tol = 5.0e-4f,
            .use_adaptive_step_cap = false,
            .allow_any_caster_projection = true};
        converged = run_newton_walk(
            scene, task, v, chain_len, walk_cfg, eval_mnee_vertex,
            [&](const MnTraceHit &hit, const Var<luisa::compute::Ray> &proj_ray,
                const CasterVertexVar &prev_v, CasterVertexVar &proj_v) noexcept {
              Bool found_refr = false;
              eval_caster_hit(hit, proj_ray, proj_v, found_refr, unused_disp,
                              nullptr, true, prev_v.backfacing, true);
              return found_refr;
            },
            local_ooc_ptr);
        if (local_ooc_ptr != nullptr) {
          $if(local_ooc_miss != ooc_invalid_geometry) { converged = false; };
        }
      };

      // Step C: Full-Scene Occlusion Check.
      $if(converged) {
        const auto last_v = mux_load(v, chain_len - 1u);
        eval_valid = check_chain_visibility(
            scene, task, v, chain_len, last_v, is_distant, local_ooc_ptr);
        if (local_ooc_ptr != nullptr) {
          $if(local_ooc_miss != ooc_invalid_geometry) { eval_valid = false; };
        }

        // Step D: Generalized Geometric Term G_manifold & Radiance Contribution.
        $if(eval_valid) {
          const auto light_basis = compute_light_tangent_basis(
              task, light, last_v.p, is_area, is_distant);

          std::array<Float4, kMaxChainLen> A_prev;
          std::array<Float4, kMaxChainLen> A_diag;
          std::array<Float4, kMaxChainLen> A_next;
          std::array<Float4, kMaxChainLen> B_cols;
          for (std::uint32_t k = 0u; k < kMaxChainLen; ++k) {
            A_prev[k] = make_float4(0.0f);
            A_diag[k] = make_float4(0.0f);
            A_next[k] = make_float4(0.0f);
            B_cols[k] = make_float4(0.0f);
          }
          Float eta_prod = 1.0f;
          SampledSpectrum chain_transmittance =
              SampledSpectrum::one(ctx.spec_dim);
          Bool any_dispersive = false;
          Bool chain_valid = true;

          UInt d_i = 0u;
          $while(d_i < chain_len) {
            const Bool has_prev = (d_i > 0u);
            const Bool has_next = (d_i + 1u < chain_len);
            const auto vi = mux_load(v, d_i);
            const auto v_prev = mux_load(v, select(0u, d_i - 1u, has_prev));
            const auto v_next =
                mux_load(v, min(d_i + 1u, kMaxChainLen - 1u));
            const Float3 p_prev = select(task.receiver_p, v_prev.p, has_prev);

            const auto cv = eval_mnee_vertex(
                vi, v_prev, v_next, has_prev, has_next, light_basis.e1,
                light_basis.e2);
            mux_store(A_prev, d_i, cv.A_prev);
            mux_store(A_diag, d_i, cv.A_diag);
            mux_store(A_next, d_i, cv.A_next);
            $if(!has_next) { mux_store(B_cols, d_i, -cv.B_light); };
            chain_valid &= cv.orientation_ok & (dot(cv.h, vi.n) > 0.99f);
            eta_prod *= vi.eta;

            const auto seg_vec = vi.p - p_prev;
            const auto seg_d = max(length(seg_vec), 1.0e-6f);
            const auto cam_ray = make_ray(
                p_prev, seg_vec / seg_d, kRayEps,
                cycles_light::distant_ray_length);
            MnTraceHit dummy_h{.hit = true,
                               .inst = vi.inst,
                               .prim = vi.prim,
                               .bary = vi.bary,
                               .t = seg_d,
                               .cycles_object = vi.cycles_object,
                               .object_flags = 0u};
            CasterVertexVar unused_v{};
            Bool found_refr = false;
            SampledSpectrum trans = SampledSpectrum::zero(ctx.spec_dim);
            eval_caster_hit(dummy_h, cam_ray, unused_v, found_refr,
                            any_dispersive, &trans, true, vi.backfacing, false);
            chain_valid &= found_refr;
            chain_transmittance *= trans;
            d_i += 1u;
          };

          Bool sens_ok = false;
          std::array<Float4, kMaxChainLen> Y_cols;
          solve_block_tridiagonal(A_prev, A_diag, A_next, B_cols, chain_len,
                                  sens_ok, Y_cols);
          chain_valid &= sens_ok;

          LightFactorResult light_factor{ctx.spec_dim};
          $if(chain_valid) {
            light_factor = evaluate_light_factor(
                eval, ctx, task, parameters, light, light_basis, last_v.p,
                is_area, is_distant, chain_len, 0u, chain_len);
          };

          $if(chain_valid & light_factor.ok) {
            const auto eta_sq_factor =
                1.0f / max(eta_prod * eta_prod, 1.0e-8f);
            eval_valid = evaluate_receiver_radiance(
                eval, ctx, task, parameters, v[0u], Y_cols[0u], eta_sq_factor,
                chain_transmittance, light_factor, any_dispersive, chain_len,
                true, result_rgb, eval_diff_w, eval_gloss_w);
          }
          $else {
            eval_valid = false;
          };
        };
      };
    };

    if (ooc_miss_geom != nullptr) {
      *ooc_miss_geom = select(*ooc_miss_geom, local_ooc_miss,
                              *ooc_miss_geom == ooc_invalid_geometry);
    }
    valid = eval_valid;
    if (need_weights) {
      *out_diffuse_weight = eval_diff_w;
      *out_glossy_weight = eval_gloss_w;
    }
    return result_rgb;
  }
};

class MneeCausticsSolverPlugin final : public CausticsSolverPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "mnee";
  }

  [[nodiscard]] contract::CausticsMethod method() const noexcept override {
    return contract::CausticsMethod::mnee;
  }

  [[nodiscard]] std::shared_ptr<const CausticsSolver> create() const override {
    return std::make_shared<MneeCausticsSolver>();
  }
};

} // namespace

std::shared_ptr<const CausticsSolverPlugin>
make_mnee_caustics_solver_plugin() noexcept {
  return std::make_shared<MneeCausticsSolverPlugin>();
}

} // namespace psycles::luisa_backend::detail
