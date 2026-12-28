#pragma once

#include "common.h"
#include "history.h"
#include "light.h"
#include "traversal.h"
#include "../surface/mixture.h"
#include "../../../shaders/context/kernel_globals.h"
#include "../../../shaders/context/shadow.h"

namespace psycles::render::detail::bidir {

struct BidirBsdfSample {
  luisa::float3 wo{};
  luisa::float3 weight{}; // f * cos / pdf (already adjoint-corrected if importance)
  float pdf_w{};
  float eta{1.0f};
  float roughness_sq{0.0f};
  luisa::uint label{};
  bool is_delta{};
  bool is_transmit{};
  bool valid{};
};

struct BidirBsdfEval {
  luisa::float3 f_cos{}; // f * |cos| (already adjoint-corrected if importance)
  float pdf_w{};
  luisa::uint traversal_visibility{0u};
};

struct BidirEvalSideResult {
  luisa::float3 f_cos{};
  float pdf_w{};
  float bsdf_prob{1.0f};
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
             wo, weight, pdf_w, eta, roughness_sq, label, is_delta, is_transmit, valid){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirBsdfEval,
             f_cos, pdf_w, traversal_visibility){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirEvalSideResult,
             f_cos, pdf_w, bsdf_prob){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirDiffGeom,
             p, ng, ns, T1, T2, dn_dx, dn_dy, smooth, backfacing){};

namespace psycles::render::detail::bidir {

struct ResolvedBidirInstance {
  Bool is_part{false};
  UInt template_inst{kInvalidId};
  UInt source_prim_offset{0u};
  PartitionHitPayload part{
      .global_part_id = UInt{ooc_part_invalid_id},
      .o2w_r0 = luisa::compute::make_float4(1.0f, 0.0f, 0.0f, 0.0f),
      .o2w_r1 = luisa::compute::make_float4(0.0f, 1.0f, 0.0f, 0.0f),
      .o2w_r2 = luisa::compute::make_float4(0.0f, 0.0f, 1.0f, 0.0f)};
};

[[nodiscard]] ResolvedBidirInstance resolve_bidir_instance(
    const std::shared_ptr<SceneData> &scene,
    luisa::compute::Expr<luisa::uint> inst_id) noexcept;

struct BidirSurfaceContextOptions {
  bool project_secondary_footprint{false};
  const luisa::compute::Buffer<luisa::float4> *texture_lod_pixel_buffer{nullptr};
  const luisa::compute::Buffer<luisa::uint> *texture_lod_stat_buffer{nullptr};

  [[nodiscard]] BidirSurfaceContextOptions without_lod_telemetry() const noexcept {
    return {.project_secondary_footprint = project_secondary_footprint,
            .texture_lod_pixel_buffer = nullptr,
            .texture_lod_stat_buffer = nullptr};
  }
};

struct BidirSurfaceEvalInput {
  Float ray_dP{0.0f};
  Float ray_dD{0.0f};
  bool has_ray_differentials{false};
  bool dP_is_at_hit{false};
  Float ray_time{kBidirDefaultRayTime};
  UInt lcg_state{1u};
  bool has_explicit_lcg{false};
  UInt rng_hash{0u};
  UInt rng_offset{0u};
  UInt sample_index{0u};
  bool has_rng{false};
  Bool is_primary_camera_ray{false};
  bool has_primary_override{false};
  UInt full_pixel_idx{0u};
  bool record_lod_telemetry{false};
  Bool lod_telemetry_active{true};
};

struct BidirSurfaceContext {
  using EvalSideCallable = luisa::compute::Callable<BidirEvalSideResult(
      RenderKernelParameters, BidirVertexGpu,
      luisa::float3, luisa::float3, float, luisa::uint, luisa::uint)>;

  mutable std::optional<UInt> active_vt_miss{};
  mutable std::optional<PartitionHitPayload> active_partition_hit{};
  mutable std::optional<EvalSideCallable> eval_radiance_callable{};
  mutable std::optional<EvalSideCallable> eval_importance_callable{};
  mutable std::optional<EvalSideCallable> eval_importance_bssrdf_callable{};
  SceneKernelGlobals kg;
  shaders::closure::ClosureTypeMask closure_types{};
  shaders::ClosurePool::Options pool_opts{};
  std::size_t closure_cap{2u};
  std::vector<std::uint8_t> shader_mask;
  compiler::svm::ShaderEntryUsage entry_usage{};
  std::shared_ptr<SceneData> scene{};
  CameraProjection projection{CameraProjection::perspective};
  BidirSurfaceContextOptions options{};

  BidirSurfaceContext(const std::shared_ptr<SceneData> &scene,
                      const Var<RenderKernelParameters> &parameters,
                      CameraProjection projection,
                      BidirSurfaceContextOptions options = {}) noexcept;
  BidirSurfaceContext(const BidirSurfaceContext &) = delete;
  BidirSurfaceContext &operator=(const BidirSurfaceContext &) = delete;
  BidirSurfaceContext(BidirSurfaceContext &&) = delete;
  BidirSurfaceContext &operator=(BidirSurfaceContext &&) = delete;
};

using SurfaceCallback = std::function<void(
    shaders::ShaderData &, const shaders::ClosurePool &, const shaders::TransformState &,
    const shaders::TriangleVertices &, const shaders::TriangleNormals &, Bool)>;

// Replay the material with a specific incident ray. The storage of closures
// and attributes ends with the callback and does not cross a suspension.
void visit_surface_hit(
    const std::shared_ptr<SceneData> &scene, const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters, const Var<luisa::compute::Ray> &ray,
    UInt instance, UInt primitive, Float2 bary, Float distance, const SurfaceHistory &history,
    const SurfaceCallback &callback,
    const BidirSurfaceEvalInput &eval_in = {}) noexcept;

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
    const SurfaceCallback &callback,
    const BidirSurfaceEvalInput &eval_in = {}) noexcept;

// Evaluate Cycles SVM shader at a surface hit and pass populated ShaderData & ClosurePool to callback.
void bidir_with_surface_svm(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float3 wi_world,
    const SurfaceCallback &callback,
    const BidirSurfaceEvalInput &eval_in = {}) noexcept;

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
    const SurfaceCallback &callback,
    const BidirSurfaceEvalInput &eval_in = {}) noexcept;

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
    BsdfTransport transport,
    UInt light_shader_flags = UInt{shaders::shader_use_mis},
    UInt light_object = UInt{kInvalidId}) noexcept;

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

struct BidirHoldoutResult {
  Float transparency_add{0.0f};
  Bool terminated{false};
};

// Host gate matching SurfaceShadingStage so scenes without holdout emit zero instructions.
[[nodiscard]] bool bidir_scene_may_have_holdout(
    const SceneData &scene) noexcept;

// Host gate indicating whether any surface shader in the scene may emit transparent closures.
[[nodiscard]] bool bidir_scene_may_have_transparent_surface(
    const SceneData &scene) noexcept;
[[nodiscard]] bool bidir_scene_may_have_transparent_surface(
    const SceneData &scene, const BidirSurfaceContext &ctx) noexcept;
[[nodiscard]] bool bidir_can_defer_camera_segment_transparency(
    const SceneData &scene) noexcept;
[[nodiscard]] bool bidir_can_defer_camera_segment_transparency(
    const SceneData &scene, const BidirSurfaceContext &ctx) noexcept;

// Check whether an instance is visible to primary camera rays.
[[nodiscard]] Bool bidir_instance_camera_visible(
    const std::shared_ptr<SceneData> &scene,
    UInt inst_id) noexcept;

// Test camera-side holdout / object holdout masking at a hit vertex evaluated with `camera_history`.
[[nodiscard]] Bool bidir_vertex_is_camera_holdout(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &params,
    Float3 cam_pos,
    Float3 wi_from_cam,
    Float cam_dist,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    const SurfaceHistory &camera_history) noexcept;

// Trace a camera segment from `cam_pos` along `wi_from_cam` to `(target_inst, target_prim)`
// at distance `cam_dist` using `RayVisibility::camera`, honoring analytic area lights and
// intermediate transparent/holdout surfaces.
[[nodiscard]] Float3 bidir_camera_segment_transmittance(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    Float3 cam_pos,
    Float3 wi_from_cam,
    Float cam_dist,
    UInt target_inst,
    UInt target_prim,
    SurfaceHistory &out_cam_history) noexcept;

// Apply holdout closures or object holdout flags along a camera-transparent chain.
[[nodiscard]] BidirHoldoutResult bidir_apply_surface_holdout(
    const SceneData &scene,
    shaders::ShaderData &sd,
    const SurfaceHistory &history,
    const Float3 &beta) noexcept;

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
