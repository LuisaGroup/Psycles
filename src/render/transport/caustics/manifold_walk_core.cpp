#include "manifold_walk_core.h"
#include "../../../luisa/detail/svm_compilation_policy.h"

#include "../../surfaces/microfacet_fresnel.h"
#include "../../shaders/closures/surface_shader.h"
#include "../../schedule/memory/ooc/accel_cache.h"
#include "../../lights/area_light.h"
#include "../../../luisa/path_kernel_builder.h"
#include "../../../luisa/path_tracer_cycles_svm_light.h"
#include "../../../luisa/path_tracer_cycles_svm_shadow.h"

#include <psycles/luisa/analytic_light_sampling.h>
#include <psycles/luisa/cycles_noise.h>
#include <psycles/luisa/cycles_path_state.h>
#include <psycles/luisa/cycles_sample_mapping.h>
#include <psycles/luisa/cycles_transform.h>

#include <algorithm>
#include <utility>

namespace psycles::luisa_backend::detail {

[[nodiscard]] std::shared_ptr<const CausticsSolverPlugin>
make_mnee_caustics_solver_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const CausticsSolverPlugin>
make_sms_caustics_solver_plugin() noexcept;

CausticsSolverRegistry::CausticsSolverRegistry() noexcept {
  _plugins.push_back(make_mnee_caustics_solver_plugin());
  _plugins.push_back(make_sms_caustics_solver_plugin());
}

CausticsSolverRegistry &CausticsSolverRegistry::instance() noexcept {
  static CausticsSolverRegistry registry;
  return registry;
}

void CausticsSolverRegistry::register_plugin(
    std::shared_ptr<const CausticsSolverPlugin> plugin) {
  LUISA_ASSERT(plugin != nullptr, "Cannot register null CausticsSolverPlugin.");
  std::lock_guard lock{_mutex};
  for (auto &existing : _plugins) {
    if (existing->name() == plugin->name()) {
      existing = std::move(plugin);
      return;
    }
  }
  _plugins.push_back(std::move(plugin));
}

std::shared_ptr<const CausticsSolverPlugin>
CausticsSolverRegistry::find(std::string_view name) const noexcept {
  std::lock_guard lock{_mutex};
  for (const auto &p : _plugins) {
    if (p->name() == name) {
      return p;
    }
  }
  return nullptr;
}

std::shared_ptr<const CausticsSolverPlugin>
CausticsSolverRegistry::find(contract::CausticsMethod method) const noexcept {
  std::lock_guard lock{_mutex};
  for (const auto &p : _plugins) {
    if (p->method() == method) {
      return p;
    }
  }
  return nullptr;
}

std::shared_ptr<const CausticsSolver>
CausticsSolverRegistry::create(contract::CausticsMethod method,
                               const LuisaSceneData *scene) const {
  auto effective_method = method;
  if (effective_method == contract::CausticsMethod::sms &&
      (scene == nullptr || !scene->caustics_caster_triangles ||
       scene->caustics_caster_triangle_count == 0u ||
       !scene->caustics_caster_objects ||
       scene->caustics_caster_object_count == 0u)) {
    effective_method = contract::CausticsMethod::mnee;
  }
  const auto plugin = find(effective_method);
  if (!plugin) {
    LUISA_ERROR_WITH_LOCATION(
        "Unknown CausticsSolverPlugin requested for method={}.",
        static_cast<unsigned>(effective_method));
  }
  return plugin->create();
}

std::shared_ptr<const CausticsSolver>
make_caustics_solver(contract::CausticsMethod method,
                     const LuisaSceneData *scene) {
  return CausticsSolverRegistry::instance().create(method, scene);
}

using namespace luisa::compute;
namespace svm = cycles_svm;
namespace svm_detail = svm::detail;
namespace abi = compiler::cycles_svm;

namespace {

[[nodiscard]] Float microfacet_lambda_sms(Expr<float> alpha2,
                                          Expr<float> cos_theta,
                                          Expr<bool> is_beckmann) noexcept {
  const auto c2 = max(cos_theta * cos_theta, 1.0e-8f);
  const auto sq_tan = alpha2 * max(1.0f / c2 - 1.0f, 0.0f);
  Float out = 0.0f;
  $if(is_beckmann) {
    $if(sq_tan >= 0.39f) {
      const auto a = rsqrt(sq_tan);
      out = ((0.396f * a - 1.259f) * a + 1.0f) / ((2.181f * a + 3.535f) * a);
    };
  }
  $else {
    out = 0.5f * (sqrt(1.0f + sq_tan) - 1.0f);
  };
  return out;
}

[[nodiscard]] Float microfacet_ndf_sms(Expr<float> alpha2,
                                       Expr<float> cos_h,
                                       Expr<bool> is_beckmann) noexcept {
  const auto c2 = min(max(cos_h * cos_h, 1.0e-8f), 1.0f);
  const auto s2 = 1.0f - c2;
  Float out = 0.0f;
  $if(is_beckmann) {
    out = 1.0f / (exp(s2 / max(c2 * alpha2, 1.0e-12f)) *
                  3.14159265358979323846f * alpha2 * c2 * c2);
  }
  $else {
    const auto denom = s2 + alpha2 * c2;
    out = alpha2 / (3.14159265358979323846f * denom * denom);
  };
  return out;
}

} // namespace

CausticsSpectralContext::CausticsSpectralContext(
    const CausticsTaskEvaluator &eval,
    const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters,
    bool need_weights_in,
    const SampledSpectrum *ext_path_throughput,
    const SampledSpectrum *ext_light_shader,
    UInt *vt_miss_page_in) noexcept
    : need_weights{need_weights_in},
      spectral{eval.is_spectral()},
      is_xyz3{spectral && eval.spectrum->is_xyz3()},
      allow_neg_rgb{spectral && eval.spectrum->allows_negative_rgb()},
      spec_dim{spectral ? eval.spectrum->dimension() : 3u},
      path_tp{ext_path_throughput != nullptr
                  ? *ext_path_throughput
                  : reconstruct_caustic_canon_from_task4(
                        spec_dim, task.path_throughput)},
      light_sh_canon{ext_light_shader != nullptr
                         ? *ext_light_shader
                         : reconstruct_caustic_canon_from_task4(
                               spec_dim, task.light_shader)},
      hero_cf{is_xyz3 ? task.path_throughput.w : Float{1.0f}},
      swl{spectral ? std::optional<SampledWavelengths>{
                         eval.spectrum->reconstruct_wavelengths_from_u(
                             task.u_lambda, task.path_flags)}
                   : std::nullopt},
      vt_miss_page{vt_miss_page_in},
      kg_caster{eval.scene,
                parameters,
                eval.camera_projection,
                true,
                true,
                PathCyclesSvmShaderDomain::surface_only,
                eval.scene->caustics_caster_shader_mask,
                false,
                vt_miss_page_in,
                nullptr,
                spectral ? eval.spectrum.get() : nullptr},
      caster_closure_types{svm_detail::closure_types_for_kernel_features(
          eval.scene->cycles_svm->kernel_features)},
      caster_pool_opts{
          closure_pool_options_for_kg(kg_caster, spectral ? spec_dim : 0u)},
      closure_cap{std::clamp<std::size_t>(
          std::max<std::size_t>(
              eval.scene->cycles_svm->compilation.max_surface_closures, 2u),
          2u, svm::maximum_closure_capacity)} {}

const Callable<MnInv2x2(luisa::float4)> &invert_2x2_callable() noexcept {
  static auto callable = []() noexcept {
    // 2x2 matrix stored row-major as (m00, m01, m10, m11).
    Callable result{[](Float4 m) noexcept {
      Var<MnInv2x2> out{};
      const auto det = m.x * m.w - m.y * m.z;
      const auto ok = abs(det) > 1.0e-12f;
      const auto inv_det = select(0.0f, 1.0f / det, ok);
      out.ok = ok;
      out.inv = make_float4(m.w * inv_det, -m.y * inv_det,
                            -m.z * inv_det, m.x * inv_det);
      return out;
    }};
    result.set_name("mnee_invert_2x2");
    return result;
  }();
  return callable;
}

const Callable<luisa::float4(luisa::float4, luisa::float4)> &
mul_2x2_callable() noexcept {
  static auto callable = []() noexcept {
    Callable result{[](Float4 a, Float4 b) noexcept {
      return make_float4(
          a.x * b.x + a.y * b.z,
          a.x * b.y + a.y * b.w,
          a.z * b.x + a.w * b.z,
          a.z * b.y + a.w * b.w);
    }};
    result.set_name("mnee_mul_2x2");
    return result;
  }();
  return callable;
}

const Callable<ConstraintVertexEval(
    luisa::float3, luisa::float3, luisa::float3, luisa::float3, luisa::float3,
    luisa::float3, luisa::float3, luisa::float3, float, luisa::float3,
    luisa::float3, luisa::float3, luisa::float3, bool, bool, bool,
    luisa::float3, luisa::float3)> &
eval_mnee_constraint_vertex_callable() noexcept {
  static auto callable = []() noexcept {
    Callable result{[](Float3 p_prev, Float3 p, Float3 p_next, Float3 n,
                       Float3 T1, Float3 T2, Float3 dn_dx, Float3 dn_dy,
                       Float eta, Float3 T1_prev, Float3 T2_prev,
                       Float3 T1_next, Float3 T2_next, Bool has_prev,
                       Bool has_next, Bool is_distant, Float3 light_e1,
                       Float3 light_e2) noexcept {
      Var<ConstraintVertexEval> out{};
      const auto d_in = p_prev - p;
      const auto il = max(length(d_in), 1.0e-8f);
      const auto wi = d_in / il;

      Float3 wo = p_next; // distant unit direction when is_distant & !has_next
      Float ol = 1.0f;
      $if(has_next | !is_distant) {
        const auto d_out = p_next - p;
        ol = max(length(d_out), 1.0e-8f);
        wo = d_out / ol;
      };

      const auto s_eta = select(-1.0f, 1.0f, eta < 1.0f);
      const auto h_raw = s_eta * (wi + eta * wo);
      const auto h_len = max(length(h_raw), 1.0e-8f);
      const auto h = h_raw / h_len;

      const auto s_raw = T1 - n * dot(n, T1);
      const auto s_len2 = dot(s_raw, s_raw);
      const auto s_alt = T2 - n * dot(n, T2);
      const auto s_cand = select(s_alt, s_raw, s_len2 > 1.0e-6f);
      const auto s = normalize(s_cand);
      const auto t = cross(n, s);

      out.C = make_float2(dot(s, h), dot(t, h));
      out.c_err = length(out.C);
      out.h = h;
      out.wi = wi;
      out.wo = wo;
      out.orientation_ok =
          (dot(h, n) > 0.0f) & (dot(wi, n) > 0.0f) & (dot(wo, n) < 0.0f);

      const auto dwi_dq = [&](Float3 dp_prev_minus_dp) noexcept {
        return (dp_prev_minus_dp - wi * dot(wi, dp_prev_minus_dp)) / il;
      };
      const auto dwo_dq = [&](Float3 dp_next_minus_dp) noexcept {
        return select(make_float3(0.0f),
                      (dp_next_minus_dp - wo * dot(wo, dp_next_minus_dp)) / ol,
                      has_next | !is_distant);
      };
      const auto dh_from_dwi_dwo = [&](Float3 dwi, Float3 dwo) noexcept {
        const auto dh_raw = s_eta * (dwi + eta * dwo);
        return (dh_raw - h * dot(h, dh_raw)) / h_len;
      };
      const auto block_from_cols = [&](Float3 col_x, Float3 col_y) noexcept {
        return make_float4(dot(s, col_x), dot(s, col_y),
                           dot(t, col_x), dot(t, col_y));
      };

      const auto dh_diag_x =
          dh_from_dwi_dwo(dwi_dq(-T1), dwo_dq(-T1)) - dot(h, n) * dn_dx;
      const auto dh_diag_y =
          dh_from_dwi_dwo(dwi_dq(-T2), dwo_dq(-T2)) - dot(h, n) * dn_dy;
      out.A_diag = block_from_cols(dh_diag_x, dh_diag_y);

      $if(has_prev) {
        const auto dh_px = dh_from_dwi_dwo(dwi_dq(T1_prev), make_float3(0.0f));
        const auto dh_py = dh_from_dwi_dwo(dwi_dq(T2_prev), make_float3(0.0f));
        out.A_prev = block_from_cols(dh_px, dh_py);
      };

      $if(has_next) {
        const auto dh_nx = dh_from_dwi_dwo(make_float3(0.0f), dwo_dq(T1_next));
        const auto dh_ny = dh_from_dwi_dwo(make_float3(0.0f), dwo_dq(T2_next));
        out.A_next = block_from_cols(dh_nx, dh_ny);
      };

      $if(!has_next) {
        Float3 dwo_lx;
        Float3 dwo_ly;
        $if(is_distant) {
          dwo_lx = light_e1;
          dwo_ly = light_e2;
        }
        $else {
          dwo_lx = (light_e1 - wo * dot(wo, light_e1)) / ol;
          dwo_ly = (light_e2 - wo * dot(wo, light_e2)) / ol;
        };
        const auto dh_lx = dh_from_dwi_dwo(make_float3(0.0f), dwo_lx);
        const auto dh_ly = dh_from_dwi_dwo(make_float3(0.0f), dwo_ly);
        out.B_light = block_from_cols(dh_lx, dh_ly);
      };
      return out;
    }};
    result.set_name("mnee_eval_constraint_vertex");
    return result;
  }();
  return callable;
}

const Callable<ConstraintVertexEval(SmsConstraintInput)> &
eval_sms_constraint_vertex_callable() noexcept {
  static auto callable = []() noexcept {
    Callable result{[](Var<SmsConstraintInput> in) noexcept {
      Var<ConstraintVertexEval> out{};
      const auto d_in = in.p_prev - in.p;
      const auto il = max(length(d_in), 1.0e-8f);
      const auto wi = d_in / il;

      Float3 wo = in.p_next;
      Float ol = 1.0f;
      $if(in.has_next | !in.is_distant) {
        const auto d_out = in.p_next - in.p;
        ol = max(length(d_out), 1.0e-8f);
        wo = d_out / ol;
      };

      const auto eta_eff = select(in.eta, 1.0f, in.is_reflection);
      const auto s_eta =
          select(select(-1.0f, 1.0f, in.eta < 1.0f), 1.0f, in.is_reflection);
      const auto H = s_eta * (wi + eta_eff * wo);
      const auto h_len = max(length(H), 1.0e-8f);
      const auto h = H / h_len;

      const auto frame =
          smooth_sms_tangent_frame(in.n, in.ref_T, in.T1, in.T2);
      const auto s = frame.s;
      const auto t = frame.t;
      const auto hz = sqrt(max(1.0f - dot(in.h_offset, in.h_offset), 1.0e-6f));

      out.C = make_float2(dot(s, H) * hz - in.h_offset.x * dot(in.n, H),
                          dot(t, H) * hz - in.h_offset.y * dot(in.n, H));
      out.c_err = length(make_float2(dot(s, h) - in.h_offset.x,
                                     dot(t, h) - in.h_offset.y));
      out.h = h;
      out.wi = wi;
      out.wo = wo;

      const auto refl_ok = (dot(h, in.n) > 1.0e-4f) & (dot(wi, in.n) > 0.0f) &
                           (dot(wo, in.n) > 0.0f) & (dot(wi, h) > 0.0f) &
                           (dot(wo, h) > 0.0f);
      const auto refr_ok = (dot(h, in.n) > 1.0e-4f) & (dot(wi, in.n) > 0.0f) &
                           (dot(wo, in.n) < 0.0f) & (dot(wi, h) > 0.0f) &
                           (dot(wo, h) < 0.0f);
      out.orientation_ok = select(refr_ok, refl_ok, in.is_reflection);

      const auto dwi_dq = [&](Float3 dp_prev_minus_dp) noexcept {
        return (dp_prev_minus_dp - wi * dot(wi, dp_prev_minus_dp)) / il;
      };
      const auto dwo_dq = [&](Float3 dp_next_minus_dp) noexcept {
        return select(make_float3(0.0f),
                      (dp_next_minus_dp - wo * dot(wo, dp_next_minus_dp)) / ol,
                      in.has_next | !in.is_distant);
      };
      const auto dH_from_dwi_dwo = [&](Float3 dwi, Float3 dwo) noexcept {
        return s_eta * (dwi + eta_eff * dwo);
      };
      const auto block_from_dH_cols = [&](Float3 col_x, Float3 col_y) noexcept {
        return make_float4(
            dot(s, col_x) * hz - in.h_offset.x * dot(in.n, col_x),
            dot(s, col_y) * hz - in.h_offset.x * dot(in.n, col_y),
            dot(t, col_x) * hz - in.h_offset.y * dot(in.n, col_x),
            dot(t, col_y) * hz - in.h_offset.y * dot(in.n, col_y));
      };

      const auto compute_ds = [&](Float3 dn) noexcept {
        const auto dsr =
            -dn * dot(in.n, frame.ref_axis) - in.n * dot(dn, frame.ref_axis);
        return (dsr - s * dot(s, dsr)) * frame.inv_s;
      };
      const auto ds_dx = compute_ds(in.dn_dx);
      const auto ds_dy = compute_ds(in.dn_dy);
      const auto dt_dx = cross(in.dn_dx, s) + cross(in.n, ds_dx);
      const auto dt_dy = cross(in.dn_dy, s) + cross(in.n, ds_dy);

      const auto dH_dx = dH_from_dwi_dwo(dwi_dq(-in.T1), dwo_dq(-in.T1));
      const auto dH_dy = dH_from_dwi_dwo(dwi_dq(-in.T2), dwo_dq(-in.T2));
      out.A_diag = make_float4(
          (dot(s, dH_dx) + dot(ds_dx, H)) * hz -
              in.h_offset.x * (dot(in.n, dH_dx) + dot(in.dn_dx, H)),
          (dot(s, dH_dy) + dot(ds_dy, H)) * hz -
              in.h_offset.x * (dot(in.n, dH_dy) + dot(in.dn_dy, H)),
          (dot(t, dH_dx) + dot(dt_dx, H)) * hz -
              in.h_offset.y * (dot(in.n, dH_dx) + dot(in.dn_dx, H)),
          (dot(t, dH_dy) + dot(dt_dy, H)) * hz -
              in.h_offset.y * (dot(in.n, dH_dy) + dot(in.dn_dy, H)));

      $if(in.has_prev) {
        const auto dH_px =
            dH_from_dwi_dwo(dwi_dq(in.T1_prev), make_float3(0.0f));
        const auto dH_py =
            dH_from_dwi_dwo(dwi_dq(in.T2_prev), make_float3(0.0f));
        out.A_prev = block_from_dH_cols(dH_px, dH_py);
      };

      $if(in.has_next) {
        const auto dH_nx =
            dH_from_dwi_dwo(make_float3(0.0f), dwo_dq(in.T1_next));
        const auto dH_ny =
            dH_from_dwi_dwo(make_float3(0.0f), dwo_dq(in.T2_next));
        out.A_next = block_from_dH_cols(dH_nx, dH_ny);
      };

      $if(!in.has_next) {
        Float3 dwo_lx;
        Float3 dwo_ly;
        $if(in.is_distant) {
          dwo_lx = in.light_e1;
          dwo_ly = in.light_e2;
        }
        $else {
          dwo_lx = (in.light_e1 - wo * dot(wo, in.light_e1)) / ol;
          dwo_ly = (in.light_e2 - wo * dot(wo, in.light_e2)) / ol;
        };
        const auto dH_lx = dH_from_dwi_dwo(make_float3(0.0f), dwo_lx);
        const auto dH_ly = dH_from_dwi_dwo(make_float3(0.0f), dwo_ly);
        out.B_light = block_from_dH_cols(dH_lx, dH_ly);
      };
      return out;
    }};
    result.set_name("sms_eval_constraint_vertex");
    return result;
  }();
  return callable;
}

void solve_block_tridiagonal(
    const std::array<Float4, kMaxChainLen> &A_prev,
    const std::array<Float4, kMaxChainLen> &A_diag,
    const std::array<Float4, kMaxChainLen> &A_next,
    std::array<Float4, kMaxChainLen> &rhs_cols,
    Expr<std::uint32_t> k,
    Bool &ok,
    std::array<Float4, kMaxChainLen> &sol_cols) noexcept {
  const auto &inv2x2 = invert_2x2_callable();
  const auto &mul2x2 = mul_2x2_callable();
  std::array<Float4, kMaxChainLen> M_inv;
  std::array<Float4, kMaxChainLen> modified_diag;
  for (std::uint32_t i = 0u; i < kMaxChainLen; ++i) {
    M_inv[i] = make_float4(0.0f);
    modified_diag[i] = A_diag[i];
    sol_cols[i] = make_float4(0.0f);
  }
  ok = true;
  for (std::uint32_t i = 0u; i < kMaxChainLen; ++i) {
    $if(ok & (UInt{i} < k)) {
      if (i > 0u) {
        const auto factor = mul2x2(A_prev[i], M_inv[i - 1u]);
        modified_diag[i] = A_diag[i] - mul2x2(factor, A_next[i - 1u]);
        rhs_cols[i] = rhs_cols[i] - mul2x2(factor, rhs_cols[i - 1u]);
      }
      const auto inv = inv2x2(modified_diag[i]);
      M_inv[i] = inv.inv;
      ok &= inv.ok;
    };
  }
  $if(ok) {
    for (int idx = static_cast<int>(kMaxChainLen) - 1; idx >= 0; --idx) {
      const auto ui = static_cast<std::uint32_t>(idx);
      $if(UInt{ui} < k) {
        Float4 r = rhs_cols[ui];
        if (ui + 1u < kMaxChainLen) {
          $if(UInt{ui + 1u} < k) {
            r -= mul2x2(A_next[ui], sol_cols[ui + 1u]);
          };
        }
        sol_cols[ui] = mul2x2(M_inv[ui], r);
      };
    }
  };
}

svm::ClosurePool::Options closure_pool_options_for_kg(
    const PathCyclesSvmKernelGlobals &kg, std::uint32_t spectral_dim) noexcept {
  const auto usage = kg.closure_usage();
  return {.may_have_thin_film = kg.may_have_thin_film(),
          .may_have_anisotropic_microfacet =
              usage.has_fresnel(abi::ClosureUsage::fresnel_anisotropic),
          .may_have_custom_generalized_schlick =
              usage.has_fresnel(abi::ClosureUsage::fresnel_custom_generalized_schlick),
          .may_have_positive_exponent =
              usage.has_fresnel(abi::ClosureUsage::fresnel_positive_exponent),
          .may_have_extra_fresnel =
              usage.has_fresnel(abi::ClosureUsage::fresnel_extra),
          .spectral_dim = spectral_dim};
}

void evaluate_masked_svm(
    const std::shared_ptr<LuisaSceneData> &scene,
    const PathCyclesSvmKernelGlobals &kg,
    const svm::TransformState &transforms,
    svm::ShaderData &sd,
    const svm::PathState &path_state,
    std::span<const std::uint8_t> shader_mask) noexcept {
  const auto usage = shader_mask.empty()
                         ? cycles_svm_domain_entry_usage(
                               *scene, PathCyclesSvmShaderDomain::surface_only)
                         : cycles_svm_masked_entry_usage(*scene, shader_mask);
  const auto svm_policy = svm_compilation_policy(scene->device);
  if (sd.closure != nullptr) {
    svm_detail::surface_shader_initialize_closures(
        *sd.closure, path_state.visibility, path_state.flag);
  }
  svm::translate_svm_nodes_assume_valid(
      with_cycles_svm_tuning(
          *scene,
          svm::SvmTranslationRequest{
              .kernel_globals = kg,
              .table = scene->cycles_svm->compilation.table,
              .words = *scene->cycles_svm->word_buffer,
              .shader_type = abi::SHADER_TYPE_SURFACE,
              .kernel_features = scene->cycles_svm->kernel_features,
              .node_feature_mask = svm::kernel_feature_node_mask_surface_shadow,
              .node_types_used = usage.node_types_used,
              .transform_state = transforms,
              .shader_data = sd,
              .path_state = path_state,
              .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
              .noise_usage = usage.noise_usage,
              .active_shader_mask = shader_mask,
              .max_groups_per_outlined_chunk = svm_policy.chunk_groups,
              .max_chunk_jit_weight = svm_policy.chunk_weight,
              .outline_chunk_dispatcher = !svm_policy.outline_evaluation}),
      svm_policy.strategy);
}

void evaluate_caster_surface_svm(
    const CausticsTaskEvaluator &eval,
    const CausticsSpectralContext &ctx,
    const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters,
    const MnTraceHit &hit,
    const Var<luisa::compute::Ray> &ray,
    const CasterSvmCallback &on_evaluated, bool light_path) noexcept {
  svm::ClosurePool closures{ctx.closure_cap, ctx.caster_pool_opts};
  svm::TriangleVertices vertices{};
  svm::TriangleNormals normals{};
  Var<InstanceGpu> inst_gpu{};
  const auto lcg = cycles_noise::hash_uint3(
      task.rng_hash ^ 0x6c8e9cf5u, task.rng_offset, task.sample_index);
  auto setup = setup_cycles_svm_ray_shader_data(
      eval.scene, ctx.kg_caster, ray, hit.inst, hit.prim, hit.bary, hit.t,
      task.ray_dP, task.ray_dD, task.ray_time, lcg, parameters,
      &inst_gpu, &vertices, &normals);
  auto &sd = setup.shader_data;
  sd.closure = &closures;
  if (ctx.swl) {
    sd.spectrum = eval.spectrum.get();
    sd.wavelengths = *ctx.swl;
  }
  const svm::PathState state{
        light_path ? UInt{task.path_visibility} :
            UInt{svm::path_ray_visibility_diffuse | svm::path_ray_visibility_transmit},
      0u,
      task.path_depth + (light_path ? 0u : 1u),
      task.transparent_depth,
      task.diffuse_depth,
      task.glossy_depth,
      task.transmission_depth,
      task.portal_depth};
  evaluate_masked_svm(eval.scene, ctx.kg_caster, setup.transforms, sd, state,
                      eval.scene->caustics_caster_shader_mask);
  on_evaluated(sd, closures, setup.transforms, vertices, normals);
}

void build_caster_geometry_frame(
    const svm::ShaderData &sd,
    const svm::TransformState &transforms,
    const svm::TriangleVertices &vertices,
    const svm::TriangleNormals &normals,
    Bool backfacing,
    CasterVertexVar &v) noexcept {
  const auto transform_applied =
      (sd.object_flag & static_cast<unsigned>(abi::SD_OBJECT_TRANSFORM_APPLIED)) != 0u;
  const auto o2w = transforms.fetch_object_to_world();
  const auto w2o = transforms.fetch_world_to_object();

  Float3 dp_du = vertices.v1 - vertices.v0;
  Float3 dp_dv = vertices.v2 - vertices.v0;
  $if(!transform_applied) {
    dp_du = cycles_transform::direction(o2w, dp_du);
    dp_dv = cycles_transform::direction(o2w, dp_dv);
  };

  const auto L_u = max(length(dp_du), 1.0e-8f);
  v.T1 = dp_du / L_u;
  const auto proj = dot(v.T1, dp_dv);
  const auto w = dp_dv - proj * v.T1;
  const auto L_w = max(length(w), 1.0e-8f);
  v.T2 = w / L_w;

  const auto negative_scale_applied =
      (sd.object_flag & static_cast<unsigned>(abi::SD_OBJECT_NEGATIVE_SCALE)) != 0u;
  const auto ng_raw = svm_detail::safe_normalize_cycles(
      select(cross(dp_du, dp_dv), cross(dp_dv, dp_du), negative_scale_applied));
  const auto side_sign = select(1.0f, -1.0f, backfacing);
  v.ng = side_sign * ng_raw;

  v.p = sd.P;
  v.bary = make_float2(sd.u, sd.v);
  v.backfacing = backfacing;

  const auto smooth = (sd.shader & svm::shader_smooth_normal) != 0u;
  $if(smooth) {
    auto wn0 = normals.n0;
    auto wn1 = normals.n1;
    auto wn2 = normals.n2;
    $if(!transform_applied) {
      wn0 = cycles_transform::direction_transposed(w2o, wn0);
      wn1 = cycles_transform::direction_transposed(w2o, wn1);
      wn2 = cycles_transform::direction_transposed(w2o, wn2);
    };
    const auto N_unnorm =
        (1.0f - sd.u - sd.v) * wn0 + sd.u * wn1 + sd.v * wn2;
    const auto n_mag = length(N_unnorm);
    $if(n_mag > 1.0e-8f) {
      const auto inv_len = 1.0f / n_mag;
      const auto n_raw = N_unnorm * inv_len;
      const auto outward_match =
          select(1.0f, -1.0f, dot(n_raw, ng_raw) < 0.0f);
      const auto flip_s = outward_match * side_sign;
      v.n = flip_s * n_raw;
      const auto dN_du = wn1 - wn0;
      const auto dN_dv = wn2 - wn0;
      const auto dn_du = (dN_du - n_raw * dot(n_raw, dN_du)) * inv_len;
      const auto dn_dv = (dN_dv - n_raw * dot(n_raw, dN_dv)) * inv_len;
      v.dn_dx = flip_s * (dn_du / L_u);
      v.dn_dy = flip_s * ((dn_dv - (proj / L_u) * dn_du) / L_w);
    }
    $else {
      v.n = v.ng;
      v.dn_dx = make_float3(0.0f);
      v.dn_dy = make_float3(0.0f);
    };
  }
  $else {
    v.n = v.ng;
    v.dn_dx = make_float3(0.0f);
    v.dn_dy = make_float3(0.0f);
  };
}

MnTraceHit trace_mnee_surface(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    Expr<std::uint32_t> skip_inst0, Expr<std::uint32_t> skip_prim0,
    Expr<std::uint32_t> skip_inst1, Expr<std::uint32_t> skip_prim1,
    Expr<std::uint32_t> target_cycles_object,
    Expr<std::uint32_t> ignore_light_cycles_object,
    UInt *ooc_miss_geom) noexcept {
  MnTraceHit result{};
  const bool check_ooc =
      (ooc_miss_geom != nullptr) && (scene != nullptr) &&
      (scene->ooc_accel_cache != nullptr) &&
      scene->ooc_accel_cache->has_ooc_geometries();
  const auto accept_candidate_object =
      [&](Expr<std::uint32_t> cobj) noexcept -> Bool {
    Bool accept = true;
    $if(target_cycles_object == kTargetAnyCausticsCaster) {
      const auto obj_flags =
          scene->cycles_svm->objects->object_flag_buffer->read(cobj);
      accept &= (obj_flags &
                 static_cast<unsigned>(abi::SD_OBJECT_CAUSTICS_CASTER)) != 0u;
    }
        $elif(target_cycles_object == kTargetCausticsVertex) {
            const auto flags =
                scene->cycles_svm->objects->object_flag_buffer->read(cobj);
            accept &= (flags & (unsigned(abi::SD_OBJECT_CAUSTICS_CASTER) |
                                unsigned(abi::SD_OBJECT_CAUSTICS_RECEIVER))) != 0u;
        }
    $elif(target_cycles_object == kTargetAnyCausticsReceiver) {
      const auto obj_flags =
          scene->cycles_svm->objects->object_flag_buffer->read(cobj);
      accept &= (obj_flags &
                 static_cast<unsigned>(abi::SD_OBJECT_CAUSTICS_RECEIVER)) != 0u;
    }
    $else {
      $if(target_cycles_object != surface_ray::invalid_primitive) {
        accept &= (cobj == target_cycles_object);
      };
    };
    $if(ignore_light_cycles_object != surface_ray::invalid_primitive) {
      accept &= (cobj != ignore_light_cycles_object);
    };
    return accept;
  };
  auto query =
      scene->accel->traverse(ray, {.visibility_mask = 0xffu})
          .on_surface_candidate([&](auto &candidate) noexcept {
            const auto h = candidate.hit();
            const auto skipped0 =
                (h->inst == skip_inst0) & (h->prim == skip_prim0);
            const auto skipped1 =
                (h->inst == skip_inst1) & (h->prim == skip_prim1);
            $if(!skipped0 & !skipped1) {
              const auto instance = scene->instance_buffer->read(h->inst);
              const auto cobj = instance.cycles_object_index;
              const Bool accept = accept_candidate_object(cobj);
              $if(accept) {
                if (check_ooc) {
                  scene->ooc_accel_cache->record_resident_hit(
                      instance.geometry_index);
                }
                candidate.commit();
              };
            };
          });
  Var<luisa::compute::CommittedHit> committed;
  if (check_ooc) {
    UInt best_miss_geom = ooc_invalid_geometry;
    Float best_miss_t = ray->t_max();
    committed =
        std::move(query)
            .on_procedural_candidate(
                [&](auto &candidate) noexcept {
                  const auto h = candidate.hit();
                  const auto instance = scene->instance_buffer->read(h->inst);
                  const auto geom_idx = instance.geometry_index;
                  const auto geom = scene->geometry_buffer->read(geom_idx);
                  const auto cobj = instance.cycles_object_index;
                  const Bool accept_proxy =
                      (geom.primitive_kind != geometry_kind_curve) &
                      accept_candidate_object(cobj);
                  $if(accept_proxy) {
                    const auto bounds =
                        scene->ooc_accel_cache->proxy_bounds(geom_idx);
                    const auto object_ray = candidate.object_ray();
                    const auto o = object_ray->origin();
                    const auto d = object_ray->direction();
                    Float t0 = object_ray->t_min();
                    Float t1 = object_ray->t_max();
                    Bool inside_parallel = true;
                    const auto clip_axis = [&](Expr<float> ox, Expr<float> dx,
                                               Expr<float> bmin,
                                               Expr<float> bmax) noexcept {
                      $if(abs(dx) < 1.0e-12f) {
                        inside_parallel &= (ox >= bmin) & (ox <= bmax);
                      }
                      $else {
                        const auto inv_d = 1.0f / dx;
                        const auto a = (bmin - ox) * inv_d;
                        const auto b = (bmax - ox) * inv_d;
                        t0 = max(t0, min(a, b));
                        t1 = min(t1, max(a, b));
                      };
                    };
                    clip_axis(o.x, d.x, bounds.first.x, bounds.second.x);
                    clip_axis(o.y, d.y, bounds.first.y, bounds.second.y);
                    clip_axis(o.z, d.z, bounds.first.z, bounds.second.z);
                    const Bool slab_hit =
                        inside_parallel & (t0 <= t1) &
                        (t1 >= object_ray->t_min());
                    const Float t_enter =
                        min(object_ray->t_max(), max(t0, object_ray->t_min()));
                    $if(slab_hit & (t_enter < best_miss_t)) {
                      best_miss_t = t_enter;
                      best_miss_geom = geom_idx;
                    };
                  };
                })
            .trace();
    $if((best_miss_geom != ooc_invalid_geometry) &
        ((committed->miss()) | (best_miss_t <= committed->committed_ray_t))) {
      *ooc_miss_geom = select(*ooc_miss_geom, best_miss_geom,
                              *ooc_miss_geom == ooc_invalid_geometry);
    };
  } else {
    committed = std::move(query).trace();
  }
  result.hit = committed->miss() == false;
  $if(result.hit) {
    result.inst = committed->inst;
    result.prim = committed->prim;
    result.bary = committed->bary;
    result.t = committed->committed_ray_t;
    const auto instance = scene->instance_buffer->read(result.inst);
    result.cycles_object = instance.cycles_object_index;
    result.object_flags =
        scene->cycles_svm->objects->object_flag_buffer->read(result.cycles_object);
  };
  return result;
}

SampledSpectrum eval_caster_transmission(
    const PathCyclesSvmKernelGlobals &kg,
    const svm::ClosurePool &closures,
    Expr<std::uint32_t> closure_idx,
    Expr<std::uint32_t> shader_id,
    Expr<float> cos_i,
    Expr<float> adjusted_ior,
    const SpectrumInstance *spectrum,
    const SampledWavelengths *swl,
    Bool &any_dispersive) noexcept {
  const auto microfacet = closures.microfacet(closure_idx);
  const auto common = microfacet.common;
  const auto is_fresnel_glass =
      microfacet.param.fresnel_type !=
      static_cast<std::uint32_t>(svm::MicrofacetFresnel::none);

  if (spectrum != nullptr && spectrum->is_spectral() && swl != nullptr) {
    const SampledSpectrum rgb_up =
        spectrum->decode_reflectance_eval(common.weight, *swl);
    const SampledSpectrum base_weight = spec_select(
        rgb_up, closures.spectral_weight(closure_idx),
        closures.has_spectral_weight(closure_idx));
    const Float abbe =
        kg.has_dispersive_materials() ? kg.shader_dispersion_abbe(shader_id)
                                      : Float{0.0f};
    const Bool is_disp =
        kg.has_dispersive_materials() ? (abbe > 0.0f) : Bool{false};
    any_dispersive |= is_disp;
    SampledSpectrum transmittance = spectrum->one();
    $if(is_fresnel_glass) {
      const SampledSpectrum eta_spec =
          kg.has_dispersive_materials()
              ? spectrum->lane_iors(adjusted_ior, abbe, swl->lambdas)
              : spectrum->constant(adjusted_ior);
      const auto fresnel_res = svm_detail::microfacet_fresnel_spectral(
          kg, microfacet, cos_i, eta_spec, *spectrum, *swl, is_disp, true);
      transmittance = fresnel_res.transmittance;
    };
    return base_weight * transmittance;
  }

  Float3 transmittance = make_float3(1.0f);
  $if(is_fresnel_glass) {
    const auto fresnel_res =
        svm_detail::microfacet_fresnel(kg, microfacet, cos_i, true);
    transmittance = fresnel_res.transmittance;
  };
  return SampledSpectrum::from_vec3(common.weight * transmittance);
}

SelectedRefractiveClosure
select_refractive_closure(const svm::ClosurePool &closures) noexcept {
  SelectedRefractiveClosure out{};
  Float best_weight = -1.0f;
  UInt i = 0u;
  $while(i < closures.count()) {
    const auto common = closures.common(i);
    const auto is_refr =
        cycles_closure::is_glass(common.type) |
        cycles_closure::is_refraction_microfacet(common.type);
    $if(is_refr) {
      const auto m = closures.microfacet(i);
      const auto ok = (abs(m.param.ior - 1.0f) > 1.0e-4f) &
                      (common.sample_weight > best_weight);
      $if(ok) {
        best_weight = common.sample_weight;
        out.found = true;
        out.index = i;
        out.eta_d = m.param.ior;
      };
    };
    i += 1u;
  };
  return out;
}

SmsTangentFrame smooth_sms_tangent_frame(
    Float3 n, Float3 ref_T, Float3 T1, Float3 T2) noexcept {
  const auto s0 = ref_T - n * dot(n, ref_T);
  const auto s1 = T1 - n * dot(n, T1);
  const auto s2 = T2 - n * dot(n, T2);
  const auto use_ref = dot(s0, s0) > 1.0e-6f;
  const auto use_t1 = dot(s1, s1) > 1.0e-6f;
  const auto ref_axis = select(select(T2, T1, use_t1), ref_T, use_ref);
  const auto s_raw = select(select(s2, s1, use_t1), s0, use_ref);
  const auto inv_s = rsqrt(max(dot(s_raw, s_raw), 1.0e-12f));
  const auto s = s_raw * inv_s;
  const auto t = cross(n, s);
  return {.s = s, .t = t, .ref_axis = ref_axis, .inv_s = inv_s};
}

SmsClosureSelection select_sms_closures(
    const PathCyclesSvmKernelGlobals &kg,
    const svm::ClosurePool &closures,
    Expr<float> cos_wi_macro) noexcept {
  SmsClosureSelection out{};
  Float best_refl_w = -1.0f;
  Float best_refr_w = -1.0f;
  UInt i = 0u;
  $while(i < closures.count()) {
    const auto common = closures.common(i);
    const auto is_glass_cl = cycles_closure::is_glass(common.type);
    const auto is_refl_cl =
        cycles_closure::is_reflection_microfacet(common.type) | is_glass_cl;
    const auto is_refr_cl =
        cycles_closure::is_refraction_microfacet(common.type) | is_glass_cl;
    $if(is_refl_cl | is_refr_cl) {
      const auto m = closures.microfacet(i);
      const auto alpha2 = m.param.alpha_x * m.param.alpha_y;
      const auto rough_ok = alpha2 <= kMaxSmsAlphaSquared;
      const auto is_beckmann = cycles_closure::is_beckmann_microfacet(common.type);
      $if(is_refl_cl & rough_ok & (common.sample_weight > best_refl_w)) {
        Float fresnel_approx = 1.0f;
        $if(is_glass_cl) {
          const auto fr = svm_detail::microfacet_fresnel(
              kg, m, max(cos_wi_macro, 1.0e-4f), true);
          const auto r_l = (fr.reflectance.x + fr.reflectance.y + fr.reflectance.z) *
                           (1.0f / 3.0f);
          const auto t_l = (fr.transmittance.x + fr.transmittance.y +
                            fr.transmittance.z) *
                           (1.0f / 3.0f);
          const auto denom = r_l + t_l;
          fresnel_approx = select(0.5f, r_l / denom, denom > 1.0e-6f);
        };
        $if(!is_glass_cl | (fresnel_approx > 1.0e-5f)) {
          best_refl_w = common.sample_weight;
          out.has_refl = true;
          out.refl_index = i;
          out.refl_alpha2 = alpha2;
          out.refl_is_beckmann = is_beckmann;
          out.refl_approx_f = fresnel_approx;
        };
      };
      $if(is_refr_cl & rough_ok & (abs(m.param.ior - 1.0f) > 1.0e-4f) &
          (common.sample_weight > best_refr_w)) {
        best_refr_w = common.sample_weight;
        out.has_refr = true;
        out.refr_index = i;
        out.refr_eta_d = m.param.ior;
        out.refr_alpha2 = alpha2;
        out.refr_is_beckmann = is_beckmann;
      };
    };
    i += 1u;
  };
  return out;
}

Float2 sample_sms_h_offset(Expr<float> alpha2,
                           Expr<bool> is_beckmann,
                           Expr<luisa::float2> u_rand) noexcept {
  Float2 out = make_float2(0.0f);
  $if(alpha2 > cycles_closure::microfacet_singular_alpha_product) {
    const auto u1 = clamp(u_rand.x, 1.0e-6f, 1.0f - 1.0e-6f);
    const auto u2 = clamp(u_rand.y, 1.0e-6f, 1.0f - 1.0e-6f);
    Float cos2_theta = 1.0f;
    $if(is_beckmann) {
      const auto tan2 = -alpha2 * log(max(1.0f - u1, 1.0e-7f));
      cos2_theta = 1.0f / (1.0f + max(tan2, 0.0f));
    }
    $else {
      cos2_theta = (1.0f - u1) / max(1.0f + (alpha2 - 1.0f) * u1, 1.0e-12f);
    };
    cos2_theta = clamp(cos2_theta, 1.0e-6f, 1.0f);
    const auto sin_theta = sqrt(max(1.0f - cos2_theta, 0.0f));
    const auto phi = 6.28318530717958647692f * u2;
    out = make_float2(sin_theta * cos(phi), sin_theta * sin(phi));
  };
  return out;
}

SampledSpectrum eval_sms_caster_weight(
    const PathCyclesSvmKernelGlobals &kg,
    const svm::ClosurePool &closures,
    Expr<std::uint32_t> closure_idx,
    Expr<std::uint32_t> shader_id,
    Expr<bool> is_reflection,
    Expr<float> cos_ih,
    Expr<float> cos_in,
    Expr<float> cos_on,
    Expr<float> cos_hn,
    Expr<float> adjusted_ior,
    Expr<float> seed_alpha2,
    Expr<bool> seed_is_beckmann,
    const SpectrumInstance *spectrum,
    const SampledWavelengths *swl,
    Bool &any_refr_dispersive) noexcept {
  const auto microfacet = closures.microfacet(closure_idx);
  const auto common = microfacet.common;
  const auto sol_alpha2 = microfacet.param.alpha_x * microfacet.param.alpha_y;
  const auto sol_is_beckmann =
      cycles_closure::is_beckmann_microfacet(common.type);
  const auto is_fresnel =
      microfacet.param.fresnel_type !=
      static_cast<std::uint32_t>(svm::MicrofacetFresnel::none);

  Float glossy_factor = 1.0f;
  $if(sol_alpha2 > cycles_closure::microfacet_singular_alpha_product) {
    const auto l_i = microfacet_lambda_sms(sol_alpha2, cos_in, sol_is_beckmann);
    const auto l_o = microfacet_lambda_sms(sol_alpha2, cos_on, sol_is_beckmann);
    const auto G2 = 1.0f / (1.0f + l_i + l_o);
    const auto energy_scale =
        select(microfacet.param.energy_scale, 1.0f, sol_is_beckmann);
    Float ndf_ratio = 1.0f;
    $if((seed_alpha2 > cycles_closure::microfacet_singular_alpha_product) &
        ((abs(sol_alpha2 - seed_alpha2) > 1.0e-6f) |
         (sol_is_beckmann != seed_is_beckmann))) {
      const auto d_sol = microfacet_ndf_sms(sol_alpha2, cos_hn, sol_is_beckmann);
      const auto d_seed =
          microfacet_ndf_sms(seed_alpha2, cos_hn, seed_is_beckmann);
      ndf_ratio = select(0.0f, d_sol / d_seed, d_seed > 1.0e-12f);
    };
    glossy_factor = energy_scale * G2 *
                    max(cos_ih, 0.0f) / max(abs(cos_in) * abs(cos_hn), 1.0e-8f) *
                    ndf_ratio;
  };

  if (spectrum != nullptr && spectrum->is_spectral() && swl != nullptr) {
    const SampledSpectrum rgb_up =
        spectrum->decode_reflectance_eval(common.weight, *swl);
    const SampledSpectrum base_weight = spec_select(
        rgb_up, closures.spectral_weight(closure_idx),
        closures.has_spectral_weight(closure_idx));
    const Float abbe =
        kg.has_dispersive_materials() ? kg.shader_dispersion_abbe(shader_id)
                                      : Float{0.0f};
    const Bool is_disp =
        kg.has_dispersive_materials() ? (abbe > 0.0f) : Bool{false};
    any_refr_dispersive |= (is_disp & !is_reflection);
    SampledSpectrum fresnel_val = spectrum->one();
    $if(is_fresnel) {
      const SampledSpectrum eta_spec =
          kg.has_dispersive_materials()
              ? spectrum->lane_iors(adjusted_ior, abbe, swl->lambdas)
              : spectrum->constant(adjusted_ior);
      const auto fresnel_res = svm_detail::microfacet_fresnel_spectral(
          kg, microfacet, max(cos_ih, 0.0f), eta_spec, *spectrum, *swl,
          is_disp, true);
      fresnel_val = spec_select(fresnel_res.transmittance,
                                fresnel_res.reflectance, is_reflection);
    };
    return base_weight * fresnel_val * glossy_factor;
  }

  Float3 fresnel_val = make_float3(1.0f);
  $if(is_fresnel) {
    const auto fresnel_res = svm_detail::microfacet_fresnel(
        kg, microfacet, max(cos_ih, 0.0f), true);
    fresnel_val = select(fresnel_res.transmittance, fresnel_res.reflectance,
                         is_reflection);
  };
  return SampledSpectrum::from_vec3(common.weight * fresnel_val *
                                    glossy_factor);
}

Bool manifold_jacobian_within_bounds(
    Expr<float> cos_v0, Expr<float> det_Y0, Expr<float> G_term) noexcept {
  constexpr float kMaxManifoldJacobian = 1.0e4f;
  return (cos_v0 > 1.0e-4f) & (det_Y0 <= kMaxManifoldJacobian) &
         (G_term <= kMaxManifoldJacobian) &
         !(luisa::compute::isnan(G_term) | luisa::compute::isinf(G_term));
}

SampledSpectrum reconstruct_caustic_canon_from_task4(
    std::uint32_t dim, Expr<luisa::float4> v4) noexcept {
  if (dim == 1u) {
    return SampledSpectrum::from_scalar(v4.x);
  }
  if (dim == 3u) {
    return SampledSpectrum::from_vec3(v4.xyz());
  }
  if (dim == 4u) {
    return SampledSpectrum::from_vec4(v4);
  }
  if (dim == 8u) {
    return SampledSpectrum::from_vec8(v4, make_float4(0.0f));
  }
  luisa::vector<Float4> chunks((dim + 3u) / 4u, make_float4(0.0f));
  chunks[0u] = v4;
  return SampledSpectrum::from_chunks(dim, std::move(chunks));
}

const char *caustics_outline_name(
    std::string_view solver_prefix,
    const SpectrumInstance *spectrum) noexcept {
  const bool spectral = spectrum != nullptr && spectrum->is_spectral();
  const bool is_xyz3 = spectral && spectrum->is_xyz3();
  const std::uint32_t spec_dim = spectral ? spectrum->dimension() : 3u;
  if (solver_prefix == "sms") {
    if (is_xyz3) {
      return "sms_evaluate_xyz3";
    }
    if (!spectral) {
      return "sms_evaluate_rgb";
    }
    if (spec_dim == 8u) {
      return "sms_evaluate_hero_8";
    }
    if (spec_dim == 1u) {
      return "sms_evaluate_one";
    }
    return "sms_evaluate_spectral";
  }
  if (is_xyz3) {
    return "mnee_evaluate_xyz3";
  }
  if (!spectral) {
    return "mnee_evaluate_rgb";
  }
  if (spec_dim == 8u) {
    return "mnee_evaluate_hero_8";
  }
  if (spec_dim == 1u) {
    return "mnee_evaluate_one";
  }
  return "mnee_evaluate_spectral";
}

Bool validate_and_clamp_caustic_rgb(
    const CausticsTaskEvaluator &eval,
    const Var<RenderKernelParameters> &parameters,
    Expr<luisa::float3> raw_rgb,
    Expr<std::uint32_t> bounce_depth,
    bool allow_neg_rgb,
    bool apply_clamp,
    Float3 &out_rgb) noexcept {
  const Float3 val =
      apply_clamp
          ? Float3{eval.clamp_contribution(raw_rgb, bounce_depth,
                                           parameters.sample_clamp_direct,
                                           parameters.sample_clamp_indirect)}
          : Float3{raw_rgb};
  const Bool valid_rgb = allow_neg_rgb ? any(val != 0.0f) : any(val > 0.0f);
  const Bool finite_ok =
      !(any(luisa::compute::isnan(val)) | any(luisa::compute::isinf(val))) &
      valid_rgb;
  out_rgb = select(make_float3(0.0f),
                   allow_neg_rgb ? val : max(val, make_float3(0.0f)),
                   finite_ok);
  return finite_ok;
}

Bool run_newton_walk(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<CausticTaskCall> &task,
    std::array<CasterVertexVar, kMaxChainLen> &v,
    Expr<std::uint32_t> chain_len,
    const NewtonWalkConfig &walk_config,
    const EvalConstraintVertexFn &eval_vertex_constraint,
    const ProjectCasterVertexFn &project_vertex,
    UInt *ooc_miss_geom) noexcept {
  Bool converged = false;
  Float beta = 1.0f;
  Bool stop_walk = false;
  UInt iter = 0u;
  const Float3 zero_tangent = make_float3(0.0f);

  $while((iter < walk_config.max_iters) & !stop_walk) {
    std::array<Float4, kMaxChainLen> A_prev;
    std::array<Float4, kMaxChainLen> A_diag;
    std::array<Float4, kMaxChainLen> A_next;
    std::array<Float4, kMaxChainLen> rhs_cols;
    for (std::uint32_t k = 0u; k < kMaxChainLen; ++k) {
      A_prev[k] = make_float4(0.0f);
      A_diag[k] = make_float4(0.0f);
      A_next[k] = make_float4(0.0f);
      rhs_cols[k] = make_float4(0.0f);
    }
    Float max_err = 0.0f;
    Bool all_orient_ok = true;

    UInt cv_i = 0u;
    $while(cv_i < chain_len) {
      const Bool has_prev = (cv_i > 0u);
      const Bool has_next = (cv_i + 1u < chain_len);
      const auto vi = mux_load(v, cv_i);
      const auto v_prev = mux_load(v, select(0u, cv_i - 1u, has_prev));
      const auto v_next = mux_load(v, min(cv_i + 1u, kMaxChainLen - 1u));
      const auto cv = eval_vertex_constraint(
          vi, v_prev, v_next, has_prev, has_next, zero_tangent, zero_tangent);
      mux_store(A_prev, cv_i, cv.A_prev);
      mux_store(A_diag, cv_i, cv.A_diag);
      mux_store(A_next, cv_i, cv.A_next);
      mux_store(rhs_cols, cv_i, make_float4(cv.C.x, 0.0f, cv.C.y, 0.0f));
      max_err = max(max_err, cv.c_err);
      all_orient_ok &= cv.orientation_ok;
      cv_i += 1u;
    };

    $if((max_err < walk_config.conv_tol) & all_orient_ok) {
      converged = true;
      stop_walk = true;
    }
    $else {
      Bool solve_ok = false;
      std::array<Float4, kMaxChainLen> delta_cols;
      solve_block_tridiagonal(A_prev, A_diag, A_next, rhs_cols, chain_len,
                              solve_ok, delta_cols);
      $if(!solve_ok) { stop_walk = true; }
      $else {
        Float max_step = 0.0f;
        for (std::uint32_t k = 0u; k < kMaxChainLen; ++k) {
          $if(UInt{k} < chain_len) {
            const auto d2 = make_float2(delta_cols[k].x, delta_cols[k].z);
            max_step = max(max_step, length(d2));
          };
        }
        $if((max_step < 1.0e-6f) &
            (max_err < walk_config.step_converged_err_tol) & all_orient_ok) {
          converged = true;
          stop_walk = true;
        }
        $else {
          Float step_cap = 1.0f;
          if (walk_config.use_adaptive_step_cap) {
            Float min_seg = length(v[0u].p - task.receiver_p);
            for (std::uint32_t k = 1u; k < kMaxChainLen; ++k) {
              $if(UInt{k} < chain_len) {
                min_seg = min(min_seg, length(v[k].p - v[k - 1u].p));
              };
            }
            step_cap = clamp(0.45f * min_seg, 1.0e-3f, 100.0f);
          }
          const Float step_scale =
              select(1.0f, step_cap / max_step, max_step > step_cap);

          std::array<CasterVertexVar, kMaxChainLen> next_v;
          Bool step_accepted = true;
          Float3 prev_p = task.receiver_p;
          UInt skip_inst = task.receiver_inst;
          UInt skip_prim = task.receiver_prim;

          UInt pi = 0u;
          $while(step_accepted & (pi < chain_len)) {
            const auto vi = mux_load(v, pi);
            const auto dc = mux_load(delta_cols, pi);
            const auto d2 = make_float2(dc.x, dc.z) * (beta * step_scale);
            const auto p_prop = vi.p - d2.x * vi.T1 - d2.y * vi.T2;
            const auto dir_vec = p_prop - prev_p;
            const auto dir_len = length(dir_vec);
            $if(dir_len <= 1.0e-7f) { step_accepted = false; }
            $else {
              const auto proj_ray = make_ray(
                  prev_p, dir_vec / dir_len, kRayEps,
                  cycles_light::distant_ray_length);
              const auto proj_target_cobj =
                  walk_config.allow_any_caster_projection
                      ? UInt{kTargetAnyCausticsCaster}
                      : vi.cycles_object;
              const auto h = trace_mnee_surface(
                  scene, proj_ray, skip_inst, skip_prim,
                  surface_ray::invalid_primitive,
                  surface_ray::invalid_primitive, proj_target_cobj,
                  surface_ray::invalid_primitive, ooc_miss_geom);
              $if(!h.hit) { step_accepted = false; }
              $else {
                CasterVertexVar proj_v{};
                $if(!project_vertex(h, proj_ray, vi, proj_v)) {
                  step_accepted = false;
                }
                $else {
                  mux_store(next_v, pi, proj_v);
                  prev_p = proj_v.p;
                  skip_inst = h.inst;
                  skip_prim = h.prim;
                };
              };
            };
            pi += 1u;
          };

          $if(step_accepted) {
            for (std::uint32_t k = 0u; k < kMaxChainLen; ++k) {
              $if(UInt{k} < chain_len) { v[k] = next_v[k]; };
            }
            beta = min(1.0f, 2.0f * beta);
          }
          $else {
            beta *= 0.5f;
            $if(beta < kMinStepBeta) { stop_walk = true; };
          };
        };
      };
    };
    iter += 1u;
  };
  return converged;
}

Bool check_chain_visibility(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<CausticTaskCall> &task,
    const std::array<CasterVertexVar, kMaxChainLen> &v,
    Expr<std::uint32_t> chain_len,
    const CasterVertexVar &last_v,
    Expr<bool> is_distant,
    UInt *ooc_miss_geom) noexcept {
  Bool vis_ok = true;
  UInt vis_i = 0u;
  $while(vis_ok & (vis_i < chain_len)) {
    const auto has_prev = (vis_i > 0u);
    const auto vp = mux_load(v, select(0u, vis_i - 1u, has_prev));
    const auto vi = mux_load(v, vis_i);
    const Float3 prev_p = select(task.receiver_p, vp.p, has_prev);
    const UInt p_inst = select(task.receiver_inst, vp.inst, has_prev);
    const UInt p_prim = select(task.receiver_prim, vp.prim, has_prev);
    const auto seg = vi.p - prev_p;
    const auto seg_len = length(seg);
    $if(seg_len <= 1.0e-5f) { vis_ok = false; }
    $else {
      const auto seg_ray = make_ray(
          prev_p, seg / seg_len, kRayEps, max(seg_len - kRayEps, kRayEps));
      const auto blk = trace_mnee_surface(
          scene, seg_ray, p_inst, p_prim, vi.inst, vi.prim,
          surface_ray::invalid_primitive, task.light_cycles_object,
          ooc_miss_geom);
      $if(blk.hit) { vis_ok = false; };
    };
    vis_i += 1u;
  };
  $if(vis_ok) {
    Float3 to_light_dir = task.light_dir;
    Float tmax = cycles_light::distant_ray_length;
    $if(!is_distant) {
      const auto off = task.light_p - last_v.p;
      const auto dist = length(off);
      $if(dist <= 1.0e-5f) { vis_ok = false; }
      $else {
        to_light_dir = off / dist;
        tmax = max(dist - kRayEps, kRayEps);
      };
    };
    $if(vis_ok) {
      const auto l_ray = make_ray(last_v.p, to_light_dir, kRayEps, tmax);
      const auto blk = trace_mnee_surface(
          scene, l_ray, last_v.inst, last_v.prim,
          surface_ray::invalid_primitive, surface_ray::invalid_primitive,
          surface_ray::invalid_primitive, task.light_cycles_object,
          ooc_miss_geom);
      $if(blk.hit) { vis_ok = false; };
    };
  };
  return vis_ok;
}

LightTangentBasis compute_light_tangent_basis(
    const Var<CausticTaskCall> &task,
    const Var<LightGpu> &light,
    Expr<luisa::float3> conv_plast,
    Expr<bool> is_area,
    Expr<bool> is_distant) noexcept {
  Float3 last_wo = task.light_dir;
  Float last_dist = cycles_light::distant_ray_length;
  $if(!is_distant) {
    const auto off = task.light_p - conv_plast;
    last_dist = max(length(off), 1.0e-6f);
    last_wo = off / last_dist;
  };

  Float3 light_e1 = make_float3(1.0f, 0.0f, 0.0f);
  Float3 light_e2 = make_float3(0.0f, 1.0f, 0.0f);
  $if(is_area) {
    light_e1 = light_gpu_axis_x(light);
    light_e2 = light_gpu_axis_y(light);
  }
  $elif(is_distant) {
    const auto basis = cycles_sample_mapping::make_orthonormals(last_wo);
    light_e1 = basis.tangent;
    light_e2 = basis.bitangent;
  }
  $else {
    const auto basis_ref =
        select(last_wo, task.light_normal, light_gpu_radius(light) > 0.0f);
    const auto basis = cycles_sample_mapping::make_orthonormals(basis_ref);
    light_e1 = basis.tangent;
    light_e2 = basis.bitangent;
  };
  return {.last_wo = last_wo,
          .last_dist = last_dist,
          .e1 = light_e1,
          .e2 = light_e2};
}

LightFactorResult evaluate_light_factor(
    const CausticsTaskEvaluator &eval,
    const CausticsSpectralContext &ctx,
    const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters,
    const Var<LightGpu> &light,
    const LightTangentBasis &light_basis,
    Expr<luisa::float3> emission_origin,
    Expr<bool> is_area,
    Expr<bool> is_distant,
    Expr<std::uint32_t> chain_len,
    Expr<std::uint32_t> num_refl,
    Expr<std::uint32_t> num_refr) noexcept {
  LightFactorResult out{ctx.spec_dim};
  Float scalar_eval_over_pdf = 0.0f;
  $if(is_area) {
    const auto area_hit = AreaLightSampling{}.from_intersection(
        area_light_sample_input(light, emission_origin, make_float2(0.5f)),
        light_basis.last_wo, light_basis.last_dist);
    out.ok = area_hit.valid;
    scalar_eval_over_pdf =
        area_hit.evaluation_factor / max(task.light_area_pdf, 1.0e-20f);
  }
  $elif(light.type == static_cast<std::uint32_t>(LightType::cylinder)) {
    out.ok = dot(-light_basis.last_wo, task.light_normal) > 0.0f;
    scalar_eval_over_pdf = analytic_light_sampling::inverse_pi /
                           max(task.light_area_pdf, 1.0e-20f);
  }
  $elif(is_distant) {
    const auto half_angle = 0.5f * max(light_gpu_angle(light), 0.0f);
    const auto finite = half_angle > 0.0f;
    const auto sine_half = sin(half_angle);
    const auto disk_area = pi * sine_half * sine_half;
    const auto normalize_power = (light.flags & light_flag_normalize) != 0u;
    const auto distant_eval =
        select(1.0f, 1.0f / max(disk_area, 1.0e-20f),
               normalize_power & finite);
    out.ok = true;
    scalar_eval_over_pdf = distant_eval / max(task.light_area_pdf, 1.0e-20f);
  }
  $else {
    const auto spot = light.type == static_cast<std::uint32_t>(LightType::spot);
    const auto normalize_power = (light.flags & light_flag_normalize) != 0u;
    const auto pt_factor = analytic_light_sampling::point_eval_factor(
        light_gpu_radius(light), normalize_power);
    Float atten = 1.0f;
    Bool side_ok = (light_gpu_radius(light) == 0.0f) |
                   (dot(-light_basis.last_wo, task.light_normal) > 0.0f);
    $if(spot) {
      const auto l_tfm = analytic_light_sampling::light_linear_transform(
          light_gpu_axis_x(light), light_gpu_axis_y(light), light_gpu_axis_z(light), light_gpu_axis_scale(light));
      const auto local_ray = analytic_light_sampling::spot_light_to_local(
          -light_basis.last_wo, l_tfm);
      atten = analytic_light_sampling::spot_light_attenuation(
          local_ray, light.spot);
    };
    out.ok = side_ok & (atten > 0.0f);
    scalar_eval_over_pdf =
        (pt_factor * atten) / max(task.light_area_pdf, 1.0e-20f);
  };

  $if(out.ok & (scalar_eval_over_pdf > 0.0f)) {
    Float3 shader_rgb = task.light_shader.xyz();
    std::optional<SampledSpectrum> shader_spec;
    if (ctx.spectral && ctx.swl) {
      shader_spec.emplace(
          eval.spectrum->to_eval_order(ctx.light_sh_canon, *ctx.swl));
    }
    $if(task.light_constant_shader == 0u) {
      Var<DirectLightTaskCall> dl_task{};
      dl_task.ray_origin = emission_origin;
      dl_task.ray_direction = light_basis.last_wo;
      dl_task.ray_minimum = kRayEps;
      dl_task.ray_maximum = light_basis.last_dist;
      dl_task.ray_dP = task.ray_dP;
      dl_task.ray_dD = task.ray_dD;
      dl_task.ray_time = task.ray_time;
      dl_task.sample_index = task.sample_index;
      dl_task.rng_hash = task.rng_hash;
      dl_task.rng_offset = task.rng_offset;
      dl_task.light_object = task.light_cycles_object;
      dl_task.light_primitive = task.light_index;
      dl_task.shader_flags = task.light_shader_flags;
      dl_task.path_depth = task.path_depth + chain_len;
      dl_task.diffuse_depth = task.diffuse_depth;
      dl_task.glossy_depth = task.glossy_depth + num_refl;
      dl_task.transmission_depth = task.transmission_depth + num_refr;
      dl_task.transparent_depth = task.transparent_depth.cast<std::uint16_t>();
      dl_task.portal_depth = task.portal_depth.cast<std::uint16_t>();
      if (ctx.spectral && ctx.swl) {
        *shader_spec = eval.light_emission->evaluate_spectral(
            dl_task, parameters, *eval.spectrum, *ctx.swl);
      } else {
        shader_rgb = eval.light_emission->evaluate(dl_task, parameters);
      }
    };
    if (ctx.spectral && ctx.swl) {
      const auto color_spec =
          eval.spectrum->decode_reflectance_eval(light_gpu_color(light), *ctx.swl);
      out.spec =
          color_spec * *shader_spec * (light_gpu_power(light) * scalar_eval_over_pdf);
    } else {
      out.rgb =
          light_gpu_color(light) * shader_rgb * (light_gpu_power(light) * scalar_eval_over_pdf);
    }
  };
  return out;
}

Bool evaluate_receiver_radiance(
    const CausticsTaskEvaluator &eval,
    const CausticsSpectralContext &ctx,
    const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters,
    const CasterVertexVar &v0,
    const Float4 &Y0,
    Expr<float> eta_sq_factor,
    const SampledSpectrum &chain_weight,
    const LightFactorResult &light_factor,
    Expr<bool> any_dispersive,
    Expr<std::uint32_t> chain_len,
    bool apply_clamp,
    Float3 &out_rgb,
    Float3 &out_diff_w,
    Float3 &out_gloss_w) noexcept {
  Bool out_valid = false;
  out_rgb = make_float3(0.0f);
  out_diff_w = make_float3(0.0f);
  out_gloss_w = make_float3(0.0f);

  const auto det_Y0 = abs(Y0.x * Y0.w - Y0.y * Y0.z);
  const auto to_v0 = v0.p - task.receiver_p;
  const auto dist0_sq = max(length_squared(to_v0), 1.0e-12f);
  const auto wo_receiver = to_v0 / sqrt(dist0_sq);
  const auto cos_v0 = abs(dot(wo_receiver, v0.ng));
  const auto G_term = (cos_v0 / dist0_sq) * det_Y0 * eta_sq_factor;

  $if(manifold_jacobian_within_bounds(cos_v0, det_Y0, G_term)) {
    const PathCyclesSvmKernelGlobals kg_recv{
        eval.scene,
        parameters,
        eval.camera_projection,
        true,
        true,
        PathCyclesSvmShaderDomain::surface_only,
        eval.scene->caustics_receiver_shader_mask,
        false,
        ctx.vt_miss_page,
        nullptr,
        ctx.spectral ? eval.spectrum.get() : nullptr};
    const auto recv_pool_opts = closure_pool_options_for_kg(
        kg_recv, ctx.spectral ? ctx.spec_dim : 0u);
    svm::ClosurePool recv_closures{ctx.closure_cap, recv_pool_opts};
    const auto recv_cam_ray =
        make_ray(task.receiver_p + task.receiver_wi, -task.receiver_wi, 0.0f, 2.0f);
    const auto recv_lcg = cycles_noise::hash_uint3(
        task.rng_hash ^ 0x9e3779b9u, task.rng_offset, task.sample_index);
    auto recv_setup = setup_cycles_svm_ray_shader_data(
        eval.scene, kg_recv, recv_cam_ray, task.receiver_inst,
        task.receiver_prim, task.receiver_bary, 0.0f, task.ray_dP, task.ray_dD,
        task.ray_time, recv_lcg, parameters);
    auto &sd_recv = recv_setup.shader_data;
    sd_recv.closure = &recv_closures;
    if (ctx.swl) {
      sd_recv.spectrum = eval.spectrum.get();
      sd_recv.wavelengths = *ctx.swl;
    }
    const svm::PathState recv_state{
        task.path_visibility,
        0u,
        task.path_depth,
        task.transparent_depth,
        task.diffuse_depth,
        task.glossy_depth,
        task.transmission_depth,
        task.portal_depth};
    evaluate_masked_svm(eval.scene, kg_recv, recv_setup.transforms, sd_recv,
                        recv_state, eval.scene->caustics_receiver_shader_mask);
    const auto bsdf_eval = svm_detail::surface_shader_bsdf_eval(
        kg_recv, sd_recv, wo_receiver, task.light_shader_flags,
        ctx.caster_closure_types);

    if (ctx.spectral && ctx.swl) {
      const auto bsdf_spec =
          bsdf_eval.spectral_sum.value_or(eval.spectrum->zero());
      const auto prod_eval =
          bsdf_spec * chain_weight * light_factor.spec * G_term;
      const auto raw_rgb = eval.spectrum->evaluate_caustic_rgb(
          ctx.path_tp, ctx.hero_cf, prod_eval, any_dispersive, *ctx.swl);
      $if(validate_and_clamp_caustic_rgb(
              eval, parameters, raw_rgb, task.path_depth + chain_len,
              ctx.allow_neg_rgb, apply_clamp, out_rgb)) {
        out_valid = true;
        if (ctx.need_weights) {
          const auto bsdf_rgb = eval.spectrum->caustic_bsdf_to_rgb(
              bsdf_spec, any_dispersive, *ctx.swl);
          const auto diff_rgb = eval.spectrum->caustic_bsdf_to_rgb(
              bsdf_eval.spectral_diffuse.value_or(eval.spectrum->zero()),
              any_dispersive, *ctx.swl);
          const auto gloss_rgb = eval.spectrum->caustic_bsdf_to_rgb(
              bsdf_eval.spectral_glossy.value_or(eval.spectrum->zero()),
              any_dispersive, *ctx.swl);
          out_diff_w = eval.light_component_ratio(diff_rgb, bsdf_rgb);
          out_gloss_w = eval.light_component_ratio(gloss_rgb, bsdf_rgb);
        }
      };
    } else {
      const auto raw_rgb = task.path_throughput.xyz() * bsdf_eval.sum *
                           chain_weight.vec3() * light_factor.rgb * G_term;
      $if(validate_and_clamp_caustic_rgb(
              eval, parameters, raw_rgb, task.path_depth + chain_len, false,
              apply_clamp, out_rgb)) {
        out_valid = true;
        if (ctx.need_weights) {
          out_diff_w = eval.light_component_ratio(
              bsdf_eval.diffuse, bsdf_eval.sum);
          out_gloss_w = eval.light_component_ratio(
              bsdf_eval.glossy, bsdf_eval.sum);
        }
      };
    }
  };
  return out_valid;
}

} // namespace psycles::luisa_backend::detail
