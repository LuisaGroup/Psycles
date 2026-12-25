#pragma once

#include "common.h"
#include "../../../surfaces/mixture.h"
#include "../../../shaders/context/kernel_globals.h"
#include "../../../shaders/context/shadow.h"

namespace psycles::render::detail::bidir {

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

} // namespace psycles::render::detail::bidir

LUISA_STRUCT(psycles::render::detail::bidir::BidirBsdfSample,
             wo, weight, pdf_w, eta, is_delta, is_transmit, valid){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirBsdfEval,
             f_cos, pdf_w){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirDiffGeom,
             p, ng, ns, T1, T2, dn_dx, dn_dy, smooth, backfacing){};

namespace psycles::render::detail::bidir {

struct BidirSurfaceContext {
  SceneKernelGlobals kg;
  shaders::detail::ClosureTypeMask closure_types{};
  shaders::ClosurePool::Options pool_opts{};
  std::size_t closure_cap{2u};
  std::vector<std::uint8_t> shader_mask;
  compiler::svm::ShaderEntryUsage entry_usage{};

  BidirSurfaceContext(const std::shared_ptr<SceneData> &scene,
                      const Var<RenderKernelParameters> &parameters,
                      CameraProjection projection) noexcept;
};

// Compute world-space triangle position for (inst, prim, bary).
[[nodiscard]] Float3 bidir_triangle_world_pos(
    const std::shared_ptr<SceneData> &scene,
    UInt inst_id,
    UInt prim_id,
    Float2 bary) noexcept;

// Evaluate Cycles SVM shader at a known world-space hit point (supports triangles and curves).
void bidir_with_surface_svm_at(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    Float3 world_p,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float3 wi_world,
    const std::function<void(shaders::ShaderData &,
                             const shaders::ClosurePool &,
                             const shaders::TransformState &,
                             const shaders::TriangleVertices &,
                             const shaders::TriangleNormals &,
                             Bool backfacing)> &callback) noexcept;

// Evaluate Cycles SVM shader at a surface hit and pass populated ShaderData & ClosurePool to callback.
void bidir_with_surface_svm(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float3 wi_world,
    const std::function<void(shaders::ShaderData &,
                             const shaders::ClosurePool &,
                             const shaders::TransformState &,
                             const shaders::TriangleVertices &,
                             const shaders::TriangleNormals &,
                             Bool backfacing)> &callback) noexcept;

// Same, taking a concrete ray + hit distance (used when tracing primary/bounce rays).
void bidir_with_ray_hit_svm(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    const Var<luisa::compute::Ray> &ray,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float hit_t,
    const std::function<void(shaders::ShaderData &,
                             const shaders::ClosurePool &,
                             const shaders::TransformState &,
                             const shaders::TriangleVertices &,
                             const shaders::TriangleNormals &,
                             Bool backfacing)> &callback) noexcept;

[[nodiscard]] Var<BidirBsdfSample> bidir_bsdf_sample(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 u3,
    BsdfTransport transport) noexcept;

[[nodiscard]] Var<BidirBsdfEval> bidir_bsdf_eval(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 wo,
    BsdfTransport transport) noexcept;

// Evaluate pure specular/delta lobe weight & discrete branch probability for an existing pair (wi, wo).
[[nodiscard]] Var<BidirBsdfSample> bidir_bsdf_eval_specular_existing(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 wo,
    BsdfTransport transport) noexcept;

// Sample a deterministic specular/delta branch (reflection or transmission) across all closures.
[[nodiscard]] Var<BidirBsdfSample> bidir_bsdf_sample_specular_branch(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Bool want_transmit,
    BsdfTransport transport) noexcept;

// Check if the ClosurePool contains any non-delta connectable BSDF closure.
[[nodiscard]] Bool bidir_pool_has_connectable_bsdf(
    const shaders::ClosurePool &pool) noexcept;

struct TriangleEmissionSides {
  Bool front;
  Bool back;

  [[nodiscard]] Bool samples(const Bool &backfacing) const noexcept {
    return select(front, back, backfacing);
  }
};

[[nodiscard]] TriangleEmissionSides sampled_faces(
    const std::shared_ptr<SceneData> &scene, const shaders::ShaderData &sd,
    const UInt &instance) noexcept;

// Extract emission radiance from evaluated ShaderData.
[[nodiscard]] Float3 bidir_shader_emission_radiance(
    const shaders::ShaderData &sd) noexcept;

// Check if the ClosurePool is a pure specular dielectric interface (glass/refraction/mirror) and return eta.
void bidir_pool_primary_specular_info(
    const shaders::ClosurePool &pool,
    Bool &is_pure_delta,
    Float &eta,
    Bool &is_glass_or_refr) noexcept;

// Build smooth differential geometry frame (p, ng, ns, T1, T2, dn_dx, dn_dy) for manifold exploration.
[[nodiscard]] Var<BidirDiffGeom> bidir_build_diff_geom(
    const shaders::ShaderData &sd,
    const shaders::TransformState &transforms,
    const shaders::TriangleVertices &vertices,
    const shaders::TriangleNormals &normals,
    Bool backfacing) noexcept;

} // namespace psycles::render::detail::bidir
