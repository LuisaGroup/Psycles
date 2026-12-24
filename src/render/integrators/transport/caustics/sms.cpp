#include "manifold_walk_core.h"

#include "../../../samplers/dimensions.h"
#include "../../../schedule/memory/ooc/accel_cache.h"

#include <psycles/platform/lookup3.h>
#include <psycles/render/shaders/context/shader.h>

#include <algorithm>

namespace psycles::render::detail {
namespace {

using namespace luisa::compute;
namespace abi = compiler::svm;

class SmsCausticsSolver final : public CausticsSolver {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "sms";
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
    const bool need_weights =
        out_diffuse_weight != nullptr && out_glossy_weight != nullptr;
    const char *outline_name =
        caustics_outline_name("sms", eval.spectrum.get());
    Float3 result_rgb = make_float3(0.0f);
    Bool eval_valid = false;
    Float3 eval_diff_w = make_float3(0.0f);
    Float3 eval_gloss_w = make_float3(0.0f);
    UInt local_ooc_miss = ooc_invalid_geometry;
    UInt *const local_ooc_ptr =
        ooc_miss_geom != nullptr ? &local_ooc_miss : nullptr;

    $outline_with_name(outline_name) {
      // Per-task 32-bit PCG PRNG.
      UInt rng_state = platform::lookup3::hash(
          task.rng_hash ^ (task.pixel * 0x9e3779b1u + 0x517cc1b7u),
          task.rng_offset ^ (task.path_depth * 0x85ebca6bu),
          task.sample_index ^ 0x27d4eb2fu) | 1u;
      const auto next_float = [&]() noexcept -> Float {
        rng_state = rng_state * 747796405u + 2891336453u;
        const auto word =
            ((rng_state >> ((rng_state >> 28u) + 4u)) ^ rng_state) * 277803737u;
        const auto bits = (word >> 22u) ^ word;
        return min(bits.cast<float>() * (1.0f / 4294967296.0f), 0.99999994f);
      };

      // Fixed world reference tangent direction and fixed canonical microfacet
      // random draws shared across ALL trials of this task.
      const auto z_ref = 1.0f - 2.0f * next_float();
      const auto r_ref = sqrt(max(1.0f - z_ref * z_ref, 0.0f));
      const auto phi_ref = 6.28318530717958647692f * next_float();
      const Float3 ref_T =
          make_float3(r_ref * cos(phi_ref), r_ref * sin(phi_ref), z_ref);
      std::array<Float2, kMaxChainLen> u_h;
      for (std::uint32_t k = 0u; k < kMaxChainLen; ++k) {
        u_h[k] = samplers::draw_2d(next_float);
      }

      const CausticsSpectralContext ctx{
          eval, task, parameters, need_weights,
          ext_path_throughput, ext_light_shader, vt_miss_page};

      const auto eval_sms_caster =
          [&](const MnTraceHit &hit, const Var<luisa::compute::Ray> &ray,
              CasterVertexVar &v, UInt mode_select,
              Expr<bool> want_fixed_refl, Expr<bool> force_backfacing_from_v,
              Expr<bool> fixed_backfacing, Expr<bool> reject_wrong_side,
              SmsClosureSelection *out_sel, Float *out_alpha2,
              Bool *out_is_beckmann, SampledSpectrum *out_weight,
              Bool &any_disp_out, Expr<bool> eval_weight_at_conv,
              Expr<float> cos_ih_eval, Expr<float> cos_hn_eval,
              Expr<float3> wo_eval, Expr<float> seed_alpha2_eval,
              Expr<bool> seed_is_beck_eval) noexcept -> Bool {
        Bool found = false;
        evaluate_caster_surface_svm(
            eval, ctx, task, parameters, hit, ray,
            [&](const shaders::ShaderData &sd,
                const shaders::ClosurePool &closures,
                const shaders::TransformState &transforms,
                const shaders::TriangleVertices &vertices,
                const shaders::TriangleNormals &normals) noexcept {
              const auto actual_backfacing =
                  (sd.flag & static_cast<unsigned>(abi::SD_BACKFACING)) != 0u;
              const auto side_mismatch =
                  reject_wrong_side & (actual_backfacing != fixed_backfacing);
              $if(!side_mismatch) {
                const auto bf = select(actual_backfacing, fixed_backfacing,
                                       force_backfacing_from_v);
                const auto cos_macro = abs(dot(-ray->direction(), sd.Ng));
                const auto sel =
                    select_sms_closures(ctx.kg_caster, closures, cos_macro);
                if (out_sel != nullptr) {
                  *out_sel = sel;
                }
                Bool has_mode = sel.has_refl | sel.has_refr;
                $if(mode_select == 1u) {
                  has_mode = select(sel.has_refr, sel.has_refl, want_fixed_refl);
                };
                $if(has_mode) {
                  found = true;
                  build_caster_geometry_frame(
                      sd, transforms, vertices, normals, bf, v);
                  v.inst = hit.inst;
                  v.prim = hit.prim;
                  v.cycles_object = hit.cycles_object;

                  const auto is_refl = want_fixed_refl;
                  Float eta_d = select(sel.refr_eta_d, 1.0f, is_refl);
                  $if(!is_refl & force_backfacing_from_v &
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
                  if (out_alpha2 != nullptr && out_is_beckmann != nullptr) {
                    *out_alpha2 =
                        select(sel.refr_alpha2, sel.refl_alpha2, is_refl);
                    *out_is_beckmann = select(
                        sel.refr_is_beckmann, sel.refl_is_beckmann, is_refl);
                  }
                  if (out_weight != nullptr) {
                    $if(eval_weight_at_conv) {
                      const auto c_idx =
                          select(sel.refr_index, sel.refl_index, is_refl);
                      const auto cos_in_val = abs(dot(-ray->direction(), v.n));
                      const auto cos_on_val = abs(dot(wo_eval, v.n));
                      *out_weight = eval_sms_caster_weight(
                          ctx.kg_caster, closures, c_idx, sd.shader, is_refl,
                          cos_ih_eval, cos_in_val, cos_on_val, cos_hn_eval,
                          eta_d, seed_alpha2_eval, seed_is_beck_eval,
                          ctx.spectral ? eval.spectrum.get() : nullptr,
                          ctx.swl ? &*ctx.swl : nullptr, any_disp_out);
                    };
                  }
                };
              };
            });
        return found;
      };

      const Var<LightGpu> light = scene->light_buffer->read(task.light_index);
      const auto is_distant =
          light.type == static_cast<std::uint32_t>(LightType::distant);
      const auto is_area =
          light.type == static_cast<std::uint32_t>(LightType::area);
      const auto &caster_tris = *scene->caustics_caster_triangles;
      const auto &caster_objs = *scene->caustics_caster_objects;
      const std::uint32_t obj_count = scene->caustics_caster_object_count;

      const Float3 recv_n =
          select(-task.receiver_ng, task.receiver_ng,
                 dot(task.receiver_ng, task.receiver_wi) >= 0.0f);
      const auto caster_solid_angle_weight =
          [&](const Var<CausticsCasterObjectGpu> &obj) noexcept -> Float {
            const Float3 obj_center = obj.center_radius.xyz();
            const Float obj_radius = obj.center_radius.w;
            const Float3 to_c = obj_center - task.receiver_p;
            const Float dist2 =
                max(length_squared(to_c), obj_radius * obj_radius);
            const Bool above_horizon =
                (dot(to_c, recv_n) + obj_radius) > -1.0e-3f;
            return select(0.0f, obj.area / max(dist2, 1.0e-6f), above_horizon);
          };

      Float sum_omega = 0.0f;
      UInt vis_count = 0u;
      if (obj_count == 1u) {
        const auto w0 = caster_solid_angle_weight(caster_objs->read(0u));
        $if(w0 > 0.0f) {
          sum_omega = w0;
          vis_count = 1u;
        };
      } else {
        UInt oi = 0u;
        $while(oi < obj_count) {
          const auto w = caster_solid_angle_weight(caster_objs->read(oi));
          $if(w > 0.0f) {
            sum_omega += w;
            vis_count += 1u;
          };
          oi += 1u;
        };
      }

      const auto sample_caster_object =
          [&](Expr<float> u_obj, UInt &out_offset, UInt &out_count,
              Float &out_pdf) noexcept {
            if (obj_count == 1u) {
              const auto obj0 = caster_objs->read(0u);
              out_offset = obj0.tri_offset;
              out_count = obj0.tri_count;
              out_pdf = 1.0f;
              return;
            }
            constexpr float kSolidAngleMix = 0.85f;
            constexpr float kUniformMix = 0.15f;
            const Float inv_vis = 1.0f / max(vis_count.cast<float>(), 1.0f);
            const Float inv_sum = 1.0f / max(sum_omega, 1.0e-20f);
            Float cdf = 0.0f;
            Bool picked = false;
            out_offset = 0u;
            out_count = 1u;
            out_pdf = inv_vis;
            UInt oi = 0u;
            $while(oi < obj_count) {
              const auto obj = caster_objs->read(oi);
              const auto w = caster_solid_angle_weight(obj);
              $if(w > 0.0f) {
                const Float pm =
                    kSolidAngleMix * (w * inv_sum) + kUniformMix * inv_vis;
                cdf += pm;
                $if(!picked) {
                  out_offset = obj.tri_offset;
                  out_count = obj.tri_count;
                  out_pdf = pm;
                  $if(u_obj <= cdf) { picked = true; };
                };
              };
              oi += 1u;
            };
          };

      const auto sample_caster_seed_point =
          [&](Expr<std::uint32_t> tri_offset, Expr<std::uint32_t> tri_count_obj,
              Float3 &out_p, UInt &out_cobj) noexcept {
            const auto u_tri = next_float();
            const auto ub0 = next_float();
            const auto ub1 = next_float();
            UInt lo = tri_offset;
            UInt hi = tri_offset + tri_count_obj - 1u;
            $while(lo < hi) {
              const auto mid = (lo + hi) >> 1u;
              const auto c = caster_tris->read(mid).cdf;
              $if(c < u_tri) { lo = mid + 1u; }
              $else { hi = mid; };
            };
            const auto rec = caster_tris->read(lo);
            out_cobj = rec.cycles_object_index;
            const auto inst = scene->instance_buffer->read(rec.instance_id);
            const auto cprim = inst.cycles_primitive_offset + rec.primitive_id;
            const auto indices = ctx.kg_caster.triangle_vertex_indices(cprim);
            const auto obj =
                scene->shader_runtime->objects->read_object(out_cobj);
            const auto obj_flag =
                scene->shader_runtime->objects->object_flag_buffer->read(out_cobj);
            const auto pos_offset = obj.position_offset.cast<unsigned>();
            const auto &vbuf = scene->shader_runtime->geometry->triangle_vertex_buffer;
            const auto unpack_v = [](Var<abi::packed_float3> pv) noexcept {
              return make_float3(pv.x, pv.y, pv.z);
            };
            Float3 p0 = unpack_v(vbuf.read(pos_offset + indices.x));
            Float3 p1 = unpack_v(vbuf.read(pos_offset + indices.y));
            Float3 p2 = unpack_v(vbuf.read(pos_offset + indices.z));
            const auto tfm_applied =
                (obj_flag &
                 static_cast<unsigned>(abi::SD_OBJECT_TRANSFORM_APPLIED)) != 0u;
            $if(!tfm_applied) {
              const auto &t = obj.tfm;
              const auto o2w = shaders::detail::transform_from_rows(
                  make_float4(t.x.x, t.x.y, t.x.z, t.x.w),
                  make_float4(t.y.x, t.y.y, t.y.z, t.y.w),
                  make_float4(t.z.x, t.z.y, t.z.z, t.z.w));
              p0 = platform::transform::point(o2w, p0);
              p1 = platform::transform::point(o2w, p1);
              p2 = platform::transform::point(o2w, p2);
            };
            const auto s_b = sqrt(ub0);
            const auto b0 = 1.0f - s_b;
            const auto b1 = ub1 * s_b;
            const auto b2 = 1.0f - b0 - b1;
            out_p = b0 * p0 + b1 * p1 + b2 * p2;
          };

      const std::uint32_t max_bernoulli =
          eval.sms_unbiased
              ? std::max<std::uint32_t>(eval.sms_max_trials * 8u, 64u)
              : std::max<std::uint32_t>(eval.sms_max_trials, 1u);
      const std::uint32_t max_loop_iters =
          eval.sms_unbiased ? (1u + max_bernoulli) : max_bernoulli;

      const auto &eval_cv = eval_sms_constraint_vertex_callable();
      const auto eval_sms_vertex =
          [&](const CasterVertexVar &vi, const CasterVertexVar &v_prev,
              const CasterVertexVar &v_next, Expr<bool> has_prev,
              Expr<bool> has_next, Expr<luisa::float3> light_e1,
              Expr<luisa::float3> light_e2) noexcept {
            const Float3 p_light =
                select(task.light_p, task.light_dir, is_distant);
            Var<SmsConstraintInput> cin{};
            cin.p_prev = select(task.receiver_p, v_prev.p, has_prev);
            cin.p = vi.p;
            cin.p_next = select(p_light, v_next.p, has_next);
            cin.n = vi.n;
            cin.T1 = vi.T1;
            cin.T2 = vi.T2;
            cin.dn_dx = vi.dn_dx;
            cin.dn_dy = vi.dn_dy;
            cin.eta = vi.eta;
            cin.T1_prev = select(make_float3(0.0f), v_prev.T1, has_prev);
            cin.T2_prev = select(make_float3(0.0f), v_prev.T2, has_prev);
            cin.T1_next = v_next.T1;
            cin.T2_next = v_next.T2;
            cin.has_prev = has_prev;
            cin.has_next = has_next;
            cin.is_distant = is_distant;
            cin.light_e1 = light_e1;
            cin.light_e2 = light_e2;
            cin.is_reflection = vi.is_reflection;
            cin.h_offset = vi.h_offset;
            cin.ref_T = ref_T;
            return eval_cv(cin);
          };

      $if(vis_count > 0u) {
        UInt chosen_offset = 0u;
        UInt chosen_count = 1u;
        Float chosen_pdf = 1.0f;
        if (eval.sms_unbiased) {
          sample_caster_object(next_float(), chosen_offset, chosen_count,
                               chosen_pdf);
        }

        UInt phase = 0u;
        UInt trial_idx = 0u;
        Bool loop_done = false;
        Float inv_prob = 1.0f;

        UInt star_len = 0u;
        UInt star_mode_mask = 0u;
        Float3 star_d0 = make_float3(0.0f);
        Float3 star_dlast = make_float3(0.0f);
        std::array<Float2, kMaxChainLen> star_h_offsets;
        for (std::uint32_t k = 0u; k < kMaxChainLen; ++k) {
          star_h_offsets[k] = make_float2(0.0f);
        }
        Float3 star_contrib = make_float3(0.0f);
        Float3 star_diff_w = make_float3(0.0f);
        Float3 star_gloss_w = make_float3(0.0f);

        constexpr std::uint32_t kMaxUnique = 4u;
        UInt unique_count = 0u;
        std::array<UInt, kMaxUnique> uniq_len;
        std::array<UInt, kMaxUnique> uniq_mode;
        std::array<Float3, kMaxUnique> uniq_d0;
        std::array<Float3, kMaxUnique> uniq_dlast;
        for (std::uint32_t k = 0u; k < kMaxUnique; ++k) {
          uniq_len[k] = 0u;
          uniq_mode[k] = 0u;
          uniq_d0[k] = make_float3(0.0f);
          uniq_dlast[k] = make_float3(0.0f);
        }
        Float3 biased_accum = make_float3(0.0f);
        Float3 biased_diff_w = make_float3(0.0f);
        Float3 biased_gloss_w = make_float3(0.0f);
        UInt biased_max_depth = task.path_depth;

        $while((trial_idx < max_loop_iters) & !loop_done) {
          const Bool in_bernoulli =
              eval.sms_unbiased ? (phase == 1u) : Bool{false};

          // Step A: Solid-Angle Conditioned Area-Weighted Chain Seeding.
          std::array<CasterVertexVar, kMaxChainLen> v;
          UInt chain_len = 0u;
          UInt mode_mask = 0u;
          UInt num_refl = 0u;
          UInt num_refr = 0u;
          Bool chain_ok = true;
          Bool unused_disp = false;

          Float3 p_seed = make_float3(0.0f);
          UInt seed_cobj = 0u;
          if (eval.sms_unbiased) {
            sample_caster_seed_point(chosen_offset, chosen_count, p_seed,
                                     seed_cobj);
          } else {
            UInt trial_offset = 0u;
            UInt trial_count = 1u;
            Float trial_pdf = 1.0f;
            sample_caster_object(next_float(), trial_offset, trial_count,
                                 trial_pdf);
            static_cast<void>(trial_pdf);
            sample_caster_seed_point(trial_offset, trial_count, p_seed,
                                     seed_cobj);
          }

          {
            const auto off0 = p_seed - task.receiver_p;
            const auto dist0 = length(off0);
            Bool done_seed = false;
            Float3 cur_p = task.receiver_p;
            Float3 cur_dir = make_float3(0.0f, 0.0f, 1.0f);
            UInt skip_inst = task.receiver_inst;
            UInt skip_prim = task.receiver_prim;
            UInt cur_target_cobj = seed_cobj;

            $if(dist0 <= 1.0e-5f) {
              chain_ok = false;
              done_seed = true;
            }
            $else {
              cur_dir = off0 / dist0;
            };

            UInt seed_i = 0u;
            $while((seed_i < kMaxChainLen) & !done_seed & chain_ok) {
              const auto coin_u = next_float();
              const auto stop_u = next_float();
              const auto seed_ray = make_ray(
                  cur_p, cur_dir, kRayEps, lights::distant_ray_length);
              const auto h = trace_mnee_surface(
                  scene, seed_ray, skip_inst, skip_prim,
                  surfaces::ray::invalid_primitive,
                  surfaces::ray::invalid_primitive, cur_target_cobj,
                  task.light_cycles_object, local_ooc_ptr);
              cur_target_cobj = surfaces::ray::invalid_primitive;
              if (local_ooc_ptr != nullptr) {
                $if(local_ooc_miss != ooc_invalid_geometry) {
                  chain_ok = false;
                  done_seed = true;
                };
              }

              $if(!h.hit) {
                $if(seed_i == 0u) { chain_ok = false; };
                done_seed = true;
              }
              $else {
                const auto is_caster =
                    (h.object_flags &
                     static_cast<unsigned>(abi::SD_OBJECT_CAUSTICS_CASTER)) != 0u;
                $if(!is_caster) {
                  $if(seed_i == 0u) { chain_ok = false; };
                  done_seed = true;
                }
                $else {
                  CasterVertexVar hit_v{};
                  SmsClosureSelection sel{};
                  const Bool found_any = eval_sms_caster(
                      h, seed_ray, hit_v, 0u, false, false, false, false, &sel,
                      nullptr, nullptr, nullptr, unused_disp, false, 0.0f, 1.0f,
                      make_float3(0.0f), 0.0f, false);
                  $if(!found_any) {
                    chain_ok = false;
                    done_seed = true;
                  }
                  $else {
                    Bool is_refl = false;
                    $if(sel.has_refl & !sel.has_refr) { is_refl = true; }
                    $elif(!sel.has_refl & sel.has_refr) { is_refl = false; }
                    $else {
                      const auto p_refl = clamp(sel.refl_approx_f, 0.05f, 0.45f);
                      is_refl = coin_u < p_refl;
                    };

                    const auto c_alpha2 =
                        select(sel.refr_alpha2, sel.refl_alpha2, is_refl);
                    const auto c_is_beck = select(
                        sel.refr_is_beckmann, sel.refl_is_beckmann, is_refl);
                    Float eta_v = 1.0f;
                    $if(!is_refl) { eta_v = hit_v.eta; };

                    const auto u_pair = mux_load(u_h, seed_i);
                    const auto sampled_off =
                        sample_sms_h_offset(c_alpha2, c_is_beck, u_pair);
                    const auto fixed_off = mux_load(star_h_offsets, seed_i);
                    const auto h_off =
                        select(sampled_off, fixed_off, in_bernoulli);
                    const auto frame = smooth_sms_tangent_frame(
                        hit_v.n, ref_T, hit_v.T1, hit_v.T2);
                    const auto hz =
                        sqrt(max(1.0f - dot(h_off, h_off), 1.0e-6f));
                    const auto h_seed = normalize(
                        h_off.x * frame.s + h_off.y * frame.t + hz * hit_v.n);

                    const auto wi_v = -cur_dir;
                    const auto cos_ih = dot(wi_v, h_seed);
                    $if(cos_ih <= 1.0e-4f) {
                      chain_ok = false;
                      done_seed = true;
                    }
                    $else {
                      Float3 wo_spec = make_float3(0.0f);
                      Bool step_valid = true;
                      $if(is_refl) {
                        wo_spec = normalize(2.0f * cos_ih * h_seed - wi_v);
                        step_valid = dot(wo_spec, hit_v.n) > 1.0e-5f;
                      }
                      $else {
                        const auto inv_eta = 1.0f / max(eta_v, 1.0e-5f);
                        const auto cos2_t =
                            1.0f - inv_eta * inv_eta * (1.0f - cos_ih * cos_ih);
                        $if(cos2_t <= 1.0e-6f) {
                          $if(sel.has_refl) {
                            is_refl = true;
                            eta_v = 1.0f;
                            wo_spec = normalize(2.0f * cos_ih * h_seed - wi_v);
                            step_valid = dot(wo_spec, hit_v.n) > 1.0e-5f;
                          }
                          $else { step_valid = false; };
                        }
                        $else {
                          wo_spec = normalize(
                              (inv_eta * cos_ih - sqrt(cos2_t)) * h_seed -
                              inv_eta * wi_v);
                          step_valid = dot(wo_spec, hit_v.n) < -1.0e-5f;
                        };
                      };

                      $if(!step_valid) {
                        chain_ok = false;
                        done_seed = true;
                      }
                      $else {
                        hit_v.eta = eta_v;
                        hit_v.is_reflection = is_refl;
                        hit_v.h_offset = h_off;
                        hit_v.seed_alpha2 = c_alpha2;
                        hit_v.seed_is_beckmann = c_is_beck;
                        mux_store(v, seed_i, hit_v);
                        mode_mask |= select(0u, 1u << seed_i, is_refl);
                        num_refl += select(0u, 1u, is_refl);
                        num_refr += select(1u, 0u, is_refl);
                        chain_len += 1u;

                        const Bool stays_inside_or_enters =
                            sel.has_refr & ((!is_refl & !hit_v.backfacing) |
                                            (is_refl & hit_v.backfacing));
                        cur_p = hit_v.p;
                        cur_dir = wo_spec;
                        skip_inst = h.inst;
                        skip_prim = h.prim;

                        $if(seed_i + 1u == kMaxChainLen) {
                          $if(stays_inside_or_enters) { chain_ok = false; };
                          done_seed = true;
                        }
                        $elif(!stays_inside_or_enters) {
                          $if(stop_u < 0.75f) { done_seed = true; };
                        };
                      };
                    };
                  };
                };
              };
              seed_i += 1u;
            };
          }

          chain_ok &= (chain_len >= 1u) &
                      (task.path_depth + chain_len <= parameters.max_bounces) &
                      (task.transmission_depth + num_refr <=
                       parameters.max_transmission_bounces) &
                      (task.glossy_depth + num_refl <=
                       parameters.max_glossy_bounces);

          // Step B: Damped Block-Tridiagonal Newton Walk.
          Bool converged = false;
          $if(chain_ok) {
            const NewtonWalkConfig walk_cfg{
                .max_iters = kSmsMaxNewtonIters,
                .conv_tol = kSmsConvTol,
                .step_converged_err_tol = 1.0e-4f,
                .use_adaptive_step_cap = true};
            converged = run_newton_walk(
                scene, task, v, chain_len, walk_cfg, eval_sms_vertex,
                [&](const MnTraceHit &hit,
                    const Var<luisa::compute::Ray> &proj_ray,
                    const CasterVertexVar &prev_v,
                    CasterVertexVar &proj_v) noexcept {
                  const Bool ok = eval_sms_caster(
                      hit, proj_ray, proj_v, 1u, prev_v.is_reflection, true,
                      prev_v.backfacing, true, nullptr, nullptr, nullptr,
                      nullptr, unused_disp, false, 0.0f, 1.0f,
                      make_float3(0.0f), 0.0f, false);
                  $if(ok) {
                    proj_v.is_reflection = prev_v.is_reflection;
                    proj_v.h_offset = prev_v.h_offset;
                    proj_v.seed_alpha2 = prev_v.seed_alpha2;
                    proj_v.seed_is_beckmann = prev_v.seed_is_beckmann;
                  };
                  return ok;
                },
                local_ooc_ptr);
            if (local_ooc_ptr != nullptr) {
              $if(local_ooc_miss != ooc_invalid_geometry) { converged = false; };
            }
          };

          const auto conv_last_v =
              mux_load(v, select(0u, chain_len - 1u, chain_len > 0u));
          const auto conv_p0 = v[0u].p;
          const auto conv_plast = conv_last_v.p;
          const Float3 conv_d0_raw = conv_p0 - task.receiver_p;
          const Float3 conv_d0 =
              conv_d0_raw / max(length(conv_d0_raw), 1.0e-8f);
          const Float3 conv_dlast_seg =
              select(task.light_p - conv_plast, conv_plast - conv_p0,
                     is_distant & (chain_len > 1u));
          const Float3 conv_dlast_raw =
              select(conv_dlast_seg, conv_d0, is_distant & (chain_len <= 1u));
          const Float3 conv_dlast =
              conv_dlast_raw / max(length(conv_dlast_raw), 1.0e-8f);

          $if(in_bernoulli) {
            const auto matched =
                converged & (chain_len == star_len) &
                (mode_mask == star_mode_mask) &
                (dot(conv_d0, star_d0) > 0.99998f) &
                (dot(conv_dlast, star_dlast) > 0.99998f);
            $if(matched) { loop_done = true; }
            $else { inv_prob += 1.0f; };
          }
          $else {
            Bool should_eval_cd = converged;
            if (!eval.sms_unbiased) {
              Bool already_seen = false;
              for (std::uint32_t k = 0u; k < kMaxUnique; ++k) {
                $if(UInt{k} < unique_count) {
                  const auto same =
                      (chain_len == uniq_len[k]) &
                      (mode_mask == uniq_mode[k]) &
                      (dot(conv_d0, uniq_d0[k]) > 0.99998f) &
                      (dot(conv_dlast, uniq_dlast[k]) > 0.99998f);
                  already_seen |= same;
                };
              }
              should_eval_cd &= !already_seen & (unique_count < kMaxUnique);
            }

            Bool cd_valid = false;
            Float3 cd_rgb = make_float3(0.0f);
            Float3 cd_diff_w = make_float3(0.0f);
            Float3 cd_gloss_w = make_float3(0.0f);

            // Step C & Step D.
            $if(should_eval_cd) {
              const Bool vis_ok = check_chain_visibility(
                  scene, task, v, chain_len, conv_last_v, is_distant,
                  local_ooc_ptr);
              $if(vis_ok & (local_ooc_miss == ooc_invalid_geometry)) {
                const auto light_basis = compute_light_tangent_basis(
                    task, light, conv_plast, is_area, is_distant);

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
                SampledSpectrum chain_weight =
                    SampledSpectrum::one(ctx.spec_dim);
                Bool any_refr_dispersive = false;
                Bool chain_valid = true;

                UInt d_i = 0u;
                $while(d_i < chain_len) {
                  const Bool has_prev = (d_i > 0u);
                  const Bool has_next = (d_i + 1u < chain_len);
                  const auto vi = mux_load(v, d_i);
                  const auto v_prev =
                      mux_load(v, select(0u, d_i - 1u, has_prev));
                  const auto v_next =
                      mux_load(v, min(d_i + 1u, kMaxChainLen - 1u));
                  const Float3 p_prev =
                      select(task.receiver_p, v_prev.p, has_prev);

                  const auto cv = eval_sms_vertex(
                      vi, v_prev, v_next, has_prev, has_next, light_basis.e1,
                      light_basis.e2);
                  mux_store(A_prev, d_i, cv.A_prev);
                  mux_store(A_diag, d_i, cv.A_diag);
                  mux_store(A_next, d_i, cv.A_next);
                  $if(!has_next) { mux_store(B_cols, d_i, -cv.B_light); };
                  chain_valid &= cv.orientation_ok & (cv.c_err < 5.0e-4f) &
                                 (dot(cv.h, vi.n) > 1.0e-4f);

                  const auto seg_vec = vi.p - p_prev;
                  const auto seg_d = max(length(seg_vec), 1.0e-6f);
                  const auto cam_ray = make_ray(
                      p_prev, seg_vec / seg_d, kRayEps,
                      lights::distant_ray_length);
                  MnTraceHit dummy_h{.hit = true,
                                     .inst = vi.inst,
                                     .prim = vi.prim,
                                     .bary = vi.bary,
                                     .t = seg_d,
                                     .cycles_object = vi.cycles_object,
                                     .object_flags = 0u};
                  CasterVertexVar unused_v{};
                  SampledSpectrum vert_w = SampledSpectrum::zero(ctx.spec_dim);
                  const auto cos_ih_val = dot(cv.wi, cv.h);
                  const auto cos_hn_val = dot(cv.h, vi.n);
                  const Bool found_w = eval_sms_caster(
                      dummy_h, cam_ray, unused_v, 1u, vi.is_reflection, true,
                      vi.backfacing, false, nullptr, nullptr, nullptr, &vert_w,
                      any_refr_dispersive, true, cos_ih_val, cos_hn_val, cv.wo,
                      vi.seed_alpha2, vi.seed_is_beckmann);
                  chain_valid &= found_w;
                  chain_weight *= vert_w;
                  d_i += 1u;
                };

                Bool sens_ok = false;
                std::array<Float4, kMaxChainLen> Y_cols;
                solve_block_tridiagonal(A_prev, A_diag, A_next, B_cols,
                                        chain_len, sens_ok, Y_cols);
                chain_valid &= sens_ok;

                LightFactorResult light_factor{ctx.spec_dim};
                $if(chain_valid) {
                  light_factor = evaluate_light_factor(
                      eval, ctx, task, parameters, light, light_basis,
                      conv_plast, is_area, is_distant, chain_len, num_refl,
                      num_refr);
                };

                // SMS must defer sample clamping until after inv_prob / biased
                // summation, so apply_clamp == false here.
                $if(chain_valid & light_factor.ok) {
                  cd_valid = evaluate_receiver_radiance(
                      eval, ctx, task, parameters, v[0u], Y_cols[0u], 1.0f,
                      chain_weight, light_factor, any_refr_dispersive,
                      chain_len, false, cd_rgb, cd_diff_w, cd_gloss_w);
                };
              };
            };

            if (eval.sms_unbiased) {
              $if(cd_valid) {
                star_len = chain_len;
                star_mode_mask = mode_mask;
                star_d0 = conv_d0;
                star_dlast = conv_dlast;
                for (std::uint32_t k = 0u; k < kMaxChainLen; ++k) {
                  star_h_offsets[k] = v[k].h_offset;
                }
                star_contrib = cd_rgb;
                star_diff_w = cd_diff_w;
                star_gloss_w = cd_gloss_w;
                phase = 1u;
                inv_prob = 1.0f;
              }
              $else {
                loop_done = true;
              };
            } else {
              $if(cd_valid) {
                for (std::uint32_t k = 0u; k < kMaxUnique; ++k) {
                  $if(unique_count == k) {
                    uniq_len[k] = chain_len;
                    uniq_mode[k] = mode_mask;
                    uniq_d0[k] = conv_d0;
                    uniq_dlast[k] = conv_dlast;
                  };
                }
                unique_count += 1u;
                biased_accum += cd_rgb;
                $if(unique_count == 1u) {
                  biased_diff_w = cd_diff_w;
                  biased_gloss_w = cd_gloss_w;
                };
                biased_max_depth =
                    max(biased_max_depth, task.path_depth + chain_len);
              };
            }
          };
          trial_idx += 1u;
        };

        if (eval.sms_unbiased) {
          $if(phase == 1u) {
            const auto unbiased_rgb =
                star_contrib * (inv_prob / max(chosen_pdf, 1.0e-6f));
            eval_valid = validate_and_clamp_caustic_rgb(
                eval, parameters, unbiased_rgb, task.path_depth + star_len,
                ctx.allow_neg_rgb, true, result_rgb);
            if (need_weights) {
              eval_diff_w = star_diff_w;
              eval_gloss_w = star_gloss_w;
            }
          };
        } else {
          $if(unique_count > 0u) {
            eval_valid = validate_and_clamp_caustic_rgb(
                eval, parameters, biased_accum, biased_max_depth,
                ctx.allow_neg_rgb, true, result_rgb);
            if (need_weights) {
              eval_diff_w = biased_diff_w;
              eval_gloss_w = biased_gloss_w;
            }
          };
        }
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

class SmsCausticsSolverPlugin final : public CausticsSolverPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "sms";
  }

  [[nodiscard]] bool tracks_receiver() const noexcept override { return true; }

  [[nodiscard]] std::string_view fallback(const SceneData &scene) const noexcept override {
    // Without explicit caster samples SMS reduces to the deterministic solver.
    if (!scene.caustics_caster_triangles || scene.caustics_caster_triangle_count == 0u ||
        !scene.caustics_caster_objects || scene.caustics_caster_object_count == 0u) {
      return "mnee";
    }
    return {};
  }

  [[nodiscard]] std::shared_ptr<const CausticsSolver> create() const override {
    return std::make_shared<SmsCausticsSolver>();
  }
};

} // namespace

std::shared_ptr<const CausticsSolverPlugin>
make_sms_caustics_solver_plugin() noexcept {
  return std::make_shared<SmsCausticsSolverPlugin>();
}

} // namespace psycles::render::detail
