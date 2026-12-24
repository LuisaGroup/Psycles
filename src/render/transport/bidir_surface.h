#pragma once

#include "bidir_common.h"
#include "../shaders/closures/surface_shader.h"
#include "../../luisa/path_tracer_cycles_svm_kernel_globals.h"
#include "../../luisa/path_tracer_cycles_svm_shadow.h"

namespace psycles::luisa_backend::detail::bidir {

struct BidirBsdfSample {
  luisa::float3 wo{};
  luisa::float3 weight{}; // f * cos / pdf (already adjoint-corrected if importance)
  float pdf_w{};
  float eta{1.0f};
  bool is_delta{};
  bool is_transmit{};
  bool valid{};
};

struct BidirBsdfEval {
  luisa::float3 f_cos{}; // f * |cos| (already adjoint-corrected if importance)
  float pdf_w{};
};

struct BidirDiffGeom {
  luisa::float3 p{};
  luisa::float3 ng{};
  luisa::float3 ns{};
  luisa::float3 T1{};
  luisa::float3 T2{};
  luisa::float3 dn_dx{};
  luisa::float3 dn_dy{};
  bool smooth{};
  bool backfacing{};
};

} // namespace psycles::luisa_backend::detail::bidir

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirBsdfSample,
             wo, weight, pdf_w, eta, is_delta, is_transmit, valid){};

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirBsdfEval,
             f_cos, pdf_w){};

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirDiffGeom,
             p, ng, ns, T1, T2, dn_dx, dn_dy, smooth, backfacing){};

namespace psycles::luisa_backend::detail {
class CurveRibbonComponent;
}

namespace psycles::luisa_backend::detail::bidir {

void bidir_handle_curve_procedural_candidate(
    const std::shared_ptr<LuisaSceneData> &scene,
    const CurveRibbonComponent &ribbon,
    const SceneCandidate<luisa::compute::ProceduralCandidate> &candidate,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1) noexcept;

struct BidirSurfaceContext {
  PathCyclesSvmKernelGlobals kg;
  cycles_svm::detail::ClosureTypeMask closure_types{};
  cycles_svm::ClosurePool::Options pool_opts{};
  std::size_t closure_cap{2u};
  std::vector<std::uint8_t> shader_mask;
  compiler::cycles_svm::ShaderEntryUsage entry_usage{};

  BidirSurfaceContext(const std::shared_ptr<LuisaSceneData> &scene,
                      const Var<RenderKernelParameters> &parameters,
                      CameraProjection projection) noexcept;
};

[[nodiscard]] Var<CommittedHit> bidir_trace_closest(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst,
    UInt skip_prim) noexcept;

[[nodiscard]] Var<CommittedHit> bidir_trace_object(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt target_inst,
    UInt skip_inst,
    UInt skip_prim) noexcept;

[[nodiscard]] Bool bidir_test_visibility(
    const std::shared_ptr<LuisaSceneData> &scene,
    Float3 p0, Float3 ng0, UInt inst0, UInt prim0,
    Float3 p1, Float3 ng1, UInt inst1, UInt prim1,
    Bool is_infinite_p1) noexcept;

// Compute world-space triangle position for (inst, prim, bary).
[[nodiscard]] Float3 bidir_triangle_world_pos(
    const std::shared_ptr<LuisaSceneData> &scene,
    UInt inst_id,
    UInt prim_id,
    Float2 bary) noexcept;

// Evaluate Cycles SVM shader at a known world-space hit point (supports triangles and curves).
void bidir_with_surface_svm_at(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    Float3 world_p,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float3 wi_world,
    const std::function<void(cycles_svm::ShaderData &,
                             const cycles_svm::ClosurePool &,
                             const cycles_svm::TransformState &,
                             const cycles_svm::TriangleVertices &,
                             const cycles_svm::TriangleNormals &,
                             Bool backfacing)> &callback) noexcept;

// Evaluate Cycles SVM shader at a surface hit and pass populated ShaderData & ClosurePool to callback.
void bidir_with_surface_svm(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float3 wi_world,
    const std::function<void(cycles_svm::ShaderData &,
                             const cycles_svm::ClosurePool &,
                             const cycles_svm::TransformState &,
                             const cycles_svm::TriangleVertices &,
                             const cycles_svm::TriangleNormals &,
                             Bool backfacing)> &callback) noexcept;

// Same, taking a concrete ray + hit distance (used when tracing primary/bounce rays).
void bidir_with_ray_hit_svm(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    const Var<luisa::compute::Ray> &ray,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float hit_t,
    const std::function<void(cycles_svm::ShaderData &,
                             const cycles_svm::ClosurePool &,
                             const cycles_svm::TransformState &,
                             const cycles_svm::TriangleVertices &,
                             const cycles_svm::TriangleNormals &,
                             Bool backfacing)> &callback) noexcept;

[[nodiscard]] Var<BidirBsdfSample> bidir_bsdf_sample(
    const BidirSurfaceContext &ctx,
    cycles_svm::ShaderData &sd,
    const cycles_svm::ClosurePool &pool,
    Float3 u3,
    BsdfTransport transport) noexcept;

[[nodiscard]] Var<BidirBsdfEval> bidir_bsdf_eval(
    const BidirSurfaceContext &ctx,
    cycles_svm::ShaderData &sd,
    const cycles_svm::ClosurePool &pool,
    Float3 wo,
    BsdfTransport transport) noexcept;

// Evaluate pure specular/delta lobe weight & discrete branch probability for an existing pair (wi, wo).
[[nodiscard]] Var<BidirBsdfSample> bidir_bsdf_eval_specular_existing(
    const BidirSurfaceContext &ctx,
    cycles_svm::ShaderData &sd,
    const cycles_svm::ClosurePool &pool,
    Float3 wo,
    BsdfTransport transport) noexcept;

// Sample a deterministic specular/delta branch (reflection or transmission) across all closures.
[[nodiscard]] Var<BidirBsdfSample> bidir_bsdf_sample_specular_branch(
    const BidirSurfaceContext &ctx,
    cycles_svm::ShaderData &sd,
    const cycles_svm::ClosurePool &pool,
    Bool want_transmit,
    BsdfTransport transport) noexcept;

// Check if the ClosurePool contains any non-delta connectable BSDF closure.
[[nodiscard]] Bool bidir_pool_has_connectable_bsdf(
    const cycles_svm::ClosurePool &pool) noexcept;

// Extract emission radiance from evaluated ShaderData.
[[nodiscard]] Float3 bidir_shader_emission_radiance(
    const cycles_svm::ShaderData &sd) noexcept;

// Check if the ClosurePool is a pure specular dielectric interface (glass/refraction/mirror) and return eta.
void bidir_pool_primary_specular_info(
    const cycles_svm::ClosurePool &pool,
    Bool &is_pure_delta,
    Float &eta,
    Bool &is_glass_or_refr) noexcept;

// Build smooth differential geometry frame (p, ng, ns, T1, T2, dn_dx, dn_dy) for manifold exploration.
[[nodiscard]] Var<BidirDiffGeom> bidir_build_diff_geom(
    const cycles_svm::ShaderData &sd,
    const cycles_svm::TransformState &transforms,
    const cycles_svm::TriangleVertices &vertices,
    const cycles_svm::TriangleNormals &normals,
    Bool backfacing) noexcept;

} // namespace psycles::luisa_backend::detail::bidir
