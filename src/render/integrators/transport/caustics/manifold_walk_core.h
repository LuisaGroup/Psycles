#pragma once

#include "solver.h"
#include "../../../shaders/context/evaluation.h"
#include "../../../shaders/context/kernel_globals.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/lights/light.h>
#include <psycles/compiler/lowering/translator.h>
#include <psycles/render/spectra/spectrum.h>
#include <psycles/render/surfaces/surface_ray.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

namespace psycles::luisa_backend::detail {

inline constexpr std::uint32_t kMaxChainLen = 4u;
inline constexpr std::uint32_t kMaxNewtonIters = 20u;
inline constexpr float kConvTol = 1.0e-4f;
inline constexpr std::uint32_t kSmsMaxNewtonIters = 24u;
inline constexpr float kSmsConvTol = 2.0e-5f;
inline constexpr float kMinStepBeta = 1.0e-3f;
inline constexpr float kRayEps = 1.0e-4f;
inline constexpr std::uint32_t kTargetAnyCausticsCaster =
    surface_ray::invalid_primitive - 1u;
inline constexpr std::uint32_t kTargetAnyCausticsReceiver =
    surface_ray::invalid_primitive - 2u;
inline constexpr std::uint32_t kTargetCausticsVertex =
    surface_ray::invalid_primitive - 3u;

// Compact geometric state for a smooth specular caster vertex during manifold
// seed discovery and Newton iteration. Keeping closure payload out of this
// struct avoids carrying Fresnel weights across Newton steps.
struct CasterVertexVar {
  luisa::compute::Float3 p{luisa::compute::make_float3(0.0f)};
  luisa::compute::Float3 T1{luisa::compute::make_float3(1.0f, 0.0f, 0.0f)};
  luisa::compute::Float3 T2{luisa::compute::make_float3(0.0f, 1.0f, 0.0f)};
  luisa::compute::Float3 n{luisa::compute::make_float3(0.0f, 0.0f, 1.0f)};
  luisa::compute::Float3 dn_dx{luisa::compute::make_float3(0.0f)};
  luisa::compute::Float3 dn_dy{luisa::compute::make_float3(0.0f)};
  luisa::compute::Float3 ng{luisa::compute::make_float3(0.0f, 0.0f, 1.0f)};
  luisa::compute::Float2 bary{luisa::compute::make_float2(0.0f)};
  luisa::compute::Float eta{1.0f};
  luisa::compute::UInt inst{surface_ray::invalid_primitive};
  luisa::compute::UInt prim{surface_ray::invalid_primitive};
  luisa::compute::UInt cycles_object{0u};
  luisa::compute::Bool backfacing{false};
  // SMS fields (unused by MNEE).
  luisa::compute::Bool is_reflection{false};
  luisa::compute::Float2 h_offset{luisa::compute::make_float2(0.0f)};
  luisa::compute::Float seed_alpha2{0.0f};
  luisa::compute::Bool seed_is_beckmann{false};
};

// Outlined 2x2 matrix inversion and manifold constraint callables to keep
// cold HIP/DX/VK JIT compact. Structs must stay registered with LUISA_STRUCT
// before instantiating Var/Callable.
struct MnInv2x2 {
  luisa::float4 inv{};
  bool ok{};
};

struct ConstraintVertexEval {
  luisa::float2 C{};
  luisa::float4 A_prev{};
  luisa::float4 A_diag{};
  luisa::float4 A_next{};
  luisa::float4 B_light{};
  luisa::float3 h{};
  luisa::float3 wi{};
  luisa::float3 wo{};
  float c_err{};
  bool orientation_ok{};
};

struct SmsConstraintInput {
  luisa::float3 p_prev{};
  luisa::float3 p{};
  luisa::float3 p_next{};
  luisa::float3 n{};
  luisa::float3 T1{};
  luisa::float3 T2{};
  luisa::float3 dn_dx{};
  luisa::float3 dn_dy{};
  float eta{};
  luisa::float3 T1_prev{};
  luisa::float3 T2_prev{};
  luisa::float3 T1_next{};
  luisa::float3 T2_next{};
  bool has_prev{};
  bool has_next{};
  bool is_distant{};
  luisa::float3 light_e1{};
  luisa::float3 light_e2{};
  bool is_reflection{};
  luisa::float2 h_offset{};
  luisa::float3 ref_T{};
};

} // namespace psycles::luisa_backend::detail

LUISA_STRUCT(psycles::luisa_backend::detail::MnInv2x2, inv, ok){};
LUISA_STRUCT(psycles::luisa_backend::detail::ConstraintVertexEval,
             C, A_prev, A_diag, A_next, B_light, h, wi, wo, c_err,
             orientation_ok){};
LUISA_STRUCT(psycles::luisa_backend::detail::SmsConstraintInput,
             p_prev, p, p_next, n, T1, T2, dn_dx, dn_dy, eta, T1_prev, T2_prev,
             T1_next, T2_next, has_prev, has_next, is_distant, light_e1,
             light_e2, is_reflection, h_offset, ref_T){};

namespace psycles::luisa_backend::detail {

struct MnTraceHit {
  luisa::compute::Bool hit{false};
  luisa::compute::UInt inst{surface_ray::invalid_primitive};
  luisa::compute::UInt prim{surface_ray::invalid_primitive};
  luisa::compute::Float2 bary{luisa::compute::make_float2(0.0f)};
  luisa::compute::Float t{0.0f};
  luisa::compute::UInt cycles_object{0u};
  luisa::compute::UInt object_flags{0u};
};

struct SmsTangentFrame {
  luisa::compute::Float3 s;
  luisa::compute::Float3 t;
  luisa::compute::Float3 ref_axis;
  luisa::compute::Float inv_s;
};

struct SmsClosureSelection {
  luisa::compute::Bool has_refl{false};
  luisa::compute::UInt refl_index{0u};
  luisa::compute::Float refl_alpha2{0.0f};
  luisa::compute::Bool refl_is_beckmann{false};
  luisa::compute::Float refl_approx_f{0.0f};

  luisa::compute::Bool has_refr{false};
  luisa::compute::UInt refr_index{0u};
  luisa::compute::Float refr_eta_d{1.0f};
  luisa::compute::Float refr_alpha2{0.0f};
  luisa::compute::Bool refr_is_beckmann{false};
};

struct CausticsSpectralContext {
  CausticsSpectralContext(
      const CausticsTaskEvaluator &eval,
      const luisa::compute::Var<CausticTaskCall> &task,
      const luisa::compute::Var<RenderKernelParameters> &parameters,
      bool need_weights_in,
      const SampledSpectrum *ext_path_throughput,
      const SampledSpectrum *ext_light_shader,
      luisa::compute::UInt *vt_miss_page_in = nullptr) noexcept;

  CausticsSpectralContext(const CausticsSpectralContext &) = delete;
  CausticsSpectralContext &operator=(const CausticsSpectralContext &) = delete;

  bool need_weights{false};
  bool spectral{false};
  bool is_xyz3{false};
  bool allow_neg_rgb{false};
  std::uint32_t spec_dim{3u};
  SampledSpectrum path_tp;
  SampledSpectrum light_sh_canon;
  luisa::compute::Float hero_cf{1.0f};
  std::optional<SampledWavelengths> swl;
  luisa::compute::UInt *vt_miss_page{nullptr};
  PathCyclesSvmKernelGlobals kg_caster;
  cycles_svm::detail::ClosureTypeMask caster_closure_types{};
  cycles_svm::ClosurePool::Options caster_pool_opts{};
  std::size_t closure_cap{2u};
};

struct LightTangentBasis {
  luisa::compute::Float3 last_wo;
  luisa::compute::Float last_dist;
  luisa::compute::Float3 e1;
  luisa::compute::Float3 e2;
};

struct LightFactorResult {
  explicit LightFactorResult(std::uint32_t spec_dim) noexcept
      : ok{false},
        rgb{luisa::compute::make_float3(0.0f)},
        spec{SampledSpectrum::zero(spec_dim)} {}

  luisa::compute::Bool ok{false};
  luisa::compute::Float3 rgb{luisa::compute::make_float3(0.0f)};
  SampledSpectrum spec;
};

struct NewtonWalkConfig {
  std::uint32_t max_iters{kMaxNewtonIters};
  float conv_tol{kConvTol};
  float step_converged_err_tol{5.0e-4f};
  bool use_adaptive_step_cap{false};
  bool allow_any_caster_projection{false};
};

// SSA mux load/store helpers (zero GPU Local<T> allocation).
template <typename T, std::size_t N>
[[nodiscard]] inline T mux_load(
    const std::array<T, N> &arr,
    luisa::compute::Expr<std::uint32_t> idx) noexcept {
  T res = arr[0u];
  for (std::size_t k = 1u; k < N; ++k) {
    res = luisa::compute::select(
        res, arr[k], idx == static_cast<std::uint32_t>(k));
  }
  return res;
}

template <std::size_t N>
[[nodiscard]] inline CasterVertexVar mux_load(
    const std::array<CasterVertexVar, N> &arr,
    luisa::compute::Expr<std::uint32_t> idx) noexcept {
  CasterVertexVar res = arr[0u];
  for (std::size_t k = 1u; k < N; ++k) {
    $if(idx == static_cast<std::uint32_t>(k)) { res = arr[k]; };
  }
  return res;
}

template <typename T, std::size_t N>
inline void mux_store(std::array<T, N> &arr,
                      luisa::compute::Expr<std::uint32_t> idx,
                      const T &val) noexcept {
  for (std::size_t k = 0u; k < N; ++k) {
    $if(idx == static_cast<std::uint32_t>(k)) { arr[k] = val; };
  }
}

template <std::size_t N>
inline void mux_store(std::array<luisa::compute::Float4, N> &arr,
                      luisa::compute::Expr<std::uint32_t> idx,
                      luisa::compute::Expr<luisa::float4> val) noexcept {
  for (std::size_t k = 0u; k < N; ++k) {
    $if(idx == static_cast<std::uint32_t>(k)) { arr[k] = val; };
  }
}

template <std::size_t N>
inline void mux_store(std::array<luisa::compute::Float2, N> &arr,
                      luisa::compute::Expr<std::uint32_t> idx,
                      luisa::compute::Expr<luisa::float2> val) noexcept {
  for (std::size_t k = 0u; k < N; ++k) {
    $if(idx == static_cast<std::uint32_t>(k)) { arr[k] = val; };
  }
}

[[nodiscard]] const luisa::compute::Callable<MnInv2x2(luisa::float4)> &
invert_2x2_callable() noexcept;

[[nodiscard]] const luisa::compute::Callable<luisa::float4(luisa::float4, luisa::float4)> &
mul_2x2_callable() noexcept;

[[nodiscard]] const luisa::compute::Callable<ConstraintVertexEval(
    luisa::float3, luisa::float3, luisa::float3, luisa::float3, luisa::float3,
    luisa::float3, luisa::float3, luisa::float3, float, luisa::float3,
    luisa::float3, luisa::float3, luisa::float3, bool, bool, bool,
    luisa::float3, luisa::float3)> &
eval_mnee_constraint_vertex_callable() noexcept;

[[nodiscard]] const luisa::compute::Callable<ConstraintVertexEval(SmsConstraintInput)> &
eval_sms_constraint_vertex_callable() noexcept;

void solve_block_tridiagonal(
    const std::array<luisa::compute::Float4, kMaxChainLen> &A_prev,
    const std::array<luisa::compute::Float4, kMaxChainLen> &A_diag,
    const std::array<luisa::compute::Float4, kMaxChainLen> &A_next,
    std::array<luisa::compute::Float4, kMaxChainLen> &rhs_cols,
    luisa::compute::Expr<std::uint32_t> k,
    luisa::compute::Bool &ok,
    std::array<luisa::compute::Float4, kMaxChainLen> &sol_cols) noexcept;

[[nodiscard]] cycles_svm::ClosurePool::Options closure_pool_options_for_kg(
    const PathCyclesSvmKernelGlobals &kg, std::uint32_t spectral_dim) noexcept;

void evaluate_masked_svm(
    const std::shared_ptr<LuisaSceneData> &scene,
    const PathCyclesSvmKernelGlobals &kg,
    const cycles_svm::TransformState &transforms,
    cycles_svm::ShaderData &sd,
    const cycles_svm::PathState &path_state,
    std::span<const std::uint8_t> shader_mask) noexcept;

using CasterSvmCallback = std::function<void(
    cycles_svm::ShaderData &,
    const cycles_svm::ClosurePool &,
    const cycles_svm::TransformState &,
    const cycles_svm::TriangleVertices &,
    const cycles_svm::TriangleNormals &)>;

void evaluate_caster_surface_svm(
    const CausticsTaskEvaluator &eval,
    const CausticsSpectralContext &ctx,
    const luisa::compute::Var<CausticTaskCall> &task,
    const luisa::compute::Var<RenderKernelParameters> &parameters,
    const MnTraceHit &hit,
    const luisa::compute::Var<luisa::compute::Ray> &ray,
    const CasterSvmCallback &on_evaluated, bool light_path = false) noexcept;

void build_caster_geometry_frame(
    const cycles_svm::ShaderData &sd,
    const cycles_svm::TransformState &transforms,
    const cycles_svm::TriangleVertices &vertices,
    const cycles_svm::TriangleNormals &normals,
    luisa::compute::Bool backfacing,
    CasterVertexVar &v) noexcept;

[[nodiscard]] MnTraceHit trace_mnee_surface(
    const std::shared_ptr<LuisaSceneData> &scene,
    const luisa::compute::Var<luisa::compute::Ray> &ray,
    luisa::compute::Expr<std::uint32_t> skip_inst0,
    luisa::compute::Expr<std::uint32_t> skip_prim0,
    luisa::compute::Expr<std::uint32_t> skip_inst1,
    luisa::compute::Expr<std::uint32_t> skip_prim1,
    luisa::compute::Expr<std::uint32_t> target_cycles_object,
    luisa::compute::Expr<std::uint32_t> ignore_light_cycles_object,
    luisa::compute::UInt *ooc_miss_geom = nullptr) noexcept;

[[nodiscard]] SampledSpectrum eval_caster_transmission(
    const PathCyclesSvmKernelGlobals &kg,
    const cycles_svm::ClosurePool &closures,
    luisa::compute::Expr<std::uint32_t> closure_idx,
    luisa::compute::Expr<std::uint32_t> shader_id,
    luisa::compute::Expr<float> cos_i,
    luisa::compute::Expr<float> adjusted_ior,
    const SpectrumInstance *spectrum,
    const SampledWavelengths *swl,
    luisa::compute::Bool &any_dispersive) noexcept;

struct SelectedRefractiveClosure {
  luisa::compute::Bool found{false};
  luisa::compute::UInt index{0u};
  luisa::compute::Float eta_d{1.0f};
};

[[nodiscard]] SelectedRefractiveClosure
select_refractive_closure(const cycles_svm::ClosurePool &closures) noexcept;

[[nodiscard]] SmsTangentFrame smooth_sms_tangent_frame(
    luisa::compute::Float3 n,
    luisa::compute::Float3 ref_T,
    luisa::compute::Float3 T1,
    luisa::compute::Float3 T2) noexcept;

[[nodiscard]] SmsClosureSelection select_sms_closures(
    const PathCyclesSvmKernelGlobals &kg,
    const cycles_svm::ClosurePool &closures,
    luisa::compute::Expr<float> cos_wi_macro) noexcept;

[[nodiscard]] luisa::compute::Float2 sample_sms_h_offset(
    luisa::compute::Expr<float> alpha2,
    luisa::compute::Expr<bool> is_beckmann,
    luisa::compute::Expr<luisa::float2> u_rand) noexcept;

[[nodiscard]] SampledSpectrum eval_sms_caster_weight(
    const PathCyclesSvmKernelGlobals &kg,
    const cycles_svm::ClosurePool &closures,
    luisa::compute::Expr<std::uint32_t> closure_idx,
    luisa::compute::Expr<std::uint32_t> shader_id,
    luisa::compute::Expr<bool> is_reflection,
    luisa::compute::Expr<float> cos_ih,
    luisa::compute::Expr<float> cos_in,
    luisa::compute::Expr<float> cos_on,
    luisa::compute::Expr<float> cos_hn,
    luisa::compute::Expr<float> adjusted_ior,
    luisa::compute::Expr<float> seed_alpha2,
    luisa::compute::Expr<bool> seed_is_beckmann,
    const SpectrumInstance *spectrum,
    const SampledWavelengths *swl,
    luisa::compute::Bool &any_refr_dispersive) noexcept;

[[nodiscard]] luisa::compute::Bool manifold_jacobian_within_bounds(
    luisa::compute::Expr<float> cos_v0,
    luisa::compute::Expr<float> det_Y0,
    luisa::compute::Expr<float> G_term) noexcept;

[[nodiscard]] SampledSpectrum reconstruct_caustic_canon_from_task4(
    std::uint32_t dim,
    luisa::compute::Expr<luisa::float4> v4) noexcept;

[[nodiscard]] const char *caustics_outline_name(
    std::string_view solver_prefix,
    const SpectrumInstance *spectrum) noexcept;

[[nodiscard]] luisa::compute::Bool validate_and_clamp_caustic_rgb(
    const CausticsTaskEvaluator &eval,
    const luisa::compute::Var<RenderKernelParameters> &parameters,
    luisa::compute::Expr<luisa::float3> raw_rgb,
    luisa::compute::Expr<std::uint32_t> bounce_depth,
    bool allow_neg_rgb,
    bool apply_clamp,
    luisa::compute::Float3 &out_rgb) noexcept;

using EvalConstraintVertexFn = std::function<
    luisa::compute::Var<ConstraintVertexEval>(
        const CasterVertexVar &vi,
        const CasterVertexVar &v_prev,
        const CasterVertexVar &v_next,
        luisa::compute::Expr<bool> has_prev,
        luisa::compute::Expr<bool> has_next,
        luisa::compute::Expr<luisa::float3> light_e1,
        luisa::compute::Expr<luisa::float3> light_e2)>;

using ProjectCasterVertexFn = std::function<luisa::compute::Bool(
    const MnTraceHit &hit,
    const luisa::compute::Var<luisa::compute::Ray> &proj_ray,
    const CasterVertexVar &prev_v,
    CasterVertexVar &proj_v)>;

[[nodiscard]] luisa::compute::Bool run_newton_walk(
    const std::shared_ptr<LuisaSceneData> &scene,
    const luisa::compute::Var<CausticTaskCall> &task,
    std::array<CasterVertexVar, kMaxChainLen> &v,
    luisa::compute::Expr<std::uint32_t> chain_len,
    const NewtonWalkConfig &walk_config,
    const EvalConstraintVertexFn &eval_vertex_constraint,
    const ProjectCasterVertexFn &project_vertex,
    luisa::compute::UInt *ooc_miss_geom = nullptr) noexcept;

[[nodiscard]] luisa::compute::Bool check_chain_visibility(
    const std::shared_ptr<LuisaSceneData> &scene,
    const luisa::compute::Var<CausticTaskCall> &task,
    const std::array<CasterVertexVar, kMaxChainLen> &v,
    luisa::compute::Expr<std::uint32_t> chain_len,
    const CasterVertexVar &last_v,
    luisa::compute::Expr<bool> is_distant,
    luisa::compute::UInt *ooc_miss_geom = nullptr) noexcept;

[[nodiscard]] LightTangentBasis compute_light_tangent_basis(
    const luisa::compute::Var<CausticTaskCall> &task,
    const luisa::compute::Var<LightGpu> &light,
    luisa::compute::Expr<luisa::float3> conv_plast,
    luisa::compute::Expr<bool> is_area,
    luisa::compute::Expr<bool> is_distant) noexcept;

[[nodiscard]] LightFactorResult evaluate_light_factor(
    const CausticsTaskEvaluator &eval,
    const CausticsSpectralContext &ctx,
    const luisa::compute::Var<CausticTaskCall> &task,
    const luisa::compute::Var<RenderKernelParameters> &parameters,
    const luisa::compute::Var<LightGpu> &light,
    const LightTangentBasis &light_basis,
    luisa::compute::Expr<luisa::float3> emission_origin,
    luisa::compute::Expr<bool> is_area,
    luisa::compute::Expr<bool> is_distant,
    luisa::compute::Expr<std::uint32_t> chain_len,
    luisa::compute::Expr<std::uint32_t> num_refl,
    luisa::compute::Expr<std::uint32_t> num_refr) noexcept;

[[nodiscard]] luisa::compute::Bool evaluate_receiver_radiance(
    const CausticsTaskEvaluator &eval,
    const CausticsSpectralContext &ctx,
    const luisa::compute::Var<CausticTaskCall> &task,
    const luisa::compute::Var<RenderKernelParameters> &parameters,
    const CasterVertexVar &v0,
    const luisa::compute::Float4 &Y0,
    luisa::compute::Expr<float> eta_sq_factor,
    const SampledSpectrum &chain_weight,
    const LightFactorResult &light_factor,
    luisa::compute::Expr<bool> any_dispersive,
    luisa::compute::Expr<std::uint32_t> chain_len,
    bool apply_clamp,
    luisa::compute::Float3 &out_rgb,
    luisa::compute::Float3 &out_diff_w,
    luisa::compute::Float3 &out_gloss_w) noexcept;

} // namespace psycles::luisa_backend::detail
