#pragma once

#include "common.h"
#include "history.h"
#include "light_linking.h"
#include "../lighting/tree.h"
#include "../../../schedule/coro/residency.h"
#include "../../../shaders/context/environment.h"
#include <psycles/render/shaders/context/shader.h>

#include <optional>

namespace psycles::render::detail {
struct BackgroundSamplingDistribution;
}

namespace psycles::render::detail::bidir {

struct IncidentMedium;

struct BidirLightMeta {
  luisa::float3 scene_center{};
  float scene_radius{10.0f};
  float world_area{1.0f};
  std::uint32_t emissive_tri_count{0u};
  std::uint32_t light_dist_count{0u};
  std::uint32_t has_env_in_dist{0u};
  float triangle_area_pdf{0.0f};
  float light_selection_pdf{0.0f};
  luisa::float3 background{};
  bool has_background{false};
  bool needs_light_graph{false};
  bool has_forward_analytic_lights{false};
  bool has_camera_opaque_analytic_lights{false};
  bool has_analytic_lights{false};
  bool use_light_tree{false};
  std::optional<LightTreeCallables> light_tree{};
  std::shared_ptr<const BackgroundSamplingDistribution> background_sampling{};
  scheduler::ReplayStages residency{};

  [[nodiscard]] BidirLightMeta with_residency(
      scheduler::ReplayStages stages) const noexcept {
    auto copy = *this;
    copy.residency = stages;
    return copy;
  }
};

struct BidirLightLeSample {
  luisa::float3 origin{};
  luisa::float3 dir{};
  luisa::float3 ng{};
  luisa::float3 Le{};
  float pdf_pos{};
  float pdf_dir{};
  luisa::uint light_dist_idx{kInvalidId};
  luisa::uint shader_id{kInvalidId};
  luisa::uint light_obj{kInvalidId};
  luisa::uint light_prim{kInvalidId};
  luisa::uint shadow_inst{kInvalidId};
  luisa::uint shadow_prim{kInvalidId};
  luisa::uint shader_flags{shaders::shader_use_mis};
  bool is_delta{};
  bool is_infinite{};
  bool two_sided{};
  bool use_mis{true};
  bool valid{};
};

struct BidirLightLiSample {
  luisa::float3 wi{};
  luisa::float3 light_p{};
  luisa::float3 light_ng{};
  luisa::float3 Le{};
  float dist{};
  float pdf_solid{};
  float pdf_pos{};
  float pdf_dir{};
  // Traversal uses the hardware instance and its local primitive.
  // light_obj/light_prim below index the shader tables and light PDF.
  luisa::uint shadow_inst{kInvalidId};
  luisa::uint shadow_prim{kInvalidId};
  luisa::uint light_dist_idx{kInvalidId};
  luisa::uint shader_id{kInvalidId};
  luisa::uint light_obj{kInvalidId};
  luisa::uint light_prim{kInvalidId};
  luisa::uint shader_flags{shaders::shader_use_mis};
  bool is_delta{};
  bool is_infinite{};
  bool two_sided{};
  bool use_mis{true};
  bool valid{};
};

struct BidirLightPdfPair {
  float pdf_pos{};
  float pdf_dir{};
};

struct BidirAnalyticAreaHit {
  luisa::float3 hit_p{};
  luisa::float3 ng{};
  luisa::float3 Le{};
  float t{};
  float pdf_pos{};
  float pdf_solid{};
  luisa::uint light_idx{kInvalidId};
  luisa::uint shader_id{kInvalidId};
  bool terminates_ray{};
  bool use_mis{true};
  bool valid{};
};

struct BidirForwardAnalyticAccum {
  luisa::float3 radiance{};
  float opaque_t{1.0e30f};
  bool terminated{};
};

struct BidirDistantLightHit {
  luisa::float3 Le{};
  float pdf_dir{};
  float unif_pdf_dir{};
  luisa::uint light_idx{kInvalidId};
  luisa::uint shader_id{kInvalidId};
  bool use_mis{true};
  bool valid{};
};

} // namespace psycles::render::detail::bidir

LUISA_STRUCT(psycles::render::detail::bidir::BidirLightLeSample,
             origin, dir, ng, Le, pdf_pos, pdf_dir, light_dist_idx, shader_id,
             light_obj, light_prim, shadow_inst, shadow_prim, shader_flags,
             is_delta, is_infinite, two_sided, use_mis, valid){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirLightLiSample,
             wi, light_p, light_ng, Le, dist, pdf_solid, pdf_pos, pdf_dir,
             shadow_inst, shadow_prim, light_dist_idx, shader_id, light_obj,
             light_prim, shader_flags, is_delta, is_infinite,
             two_sided, use_mis, valid){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirLightPdfPair,
             pdf_pos, pdf_dir){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirAnalyticAreaHit,
             hit_p,
             ng,
             Le,
             t,
             pdf_pos,
             pdf_solid,
             light_idx,
             shader_id,
             terminates_ray,
             use_mis,
             valid){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirForwardAnalyticAccum,
             radiance,
             opaque_t,
             terminated){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirDistantLightHit,
             Le, pdf_dir, unif_pdf_dir, light_idx, shader_id, use_mis, valid){};

namespace psycles::render::detail::bidir {

[[nodiscard]] BidirLightMeta build_bidir_light_meta(
    const SceneData &scene,
    std::shared_ptr<const BackgroundSamplingDistribution> background_sampling = {}) noexcept;

[[nodiscard]] BidirLightMeta build_bidir_light_meta(
    const std::shared_ptr<SceneData> &scene,
    std::shared_ptr<const BackgroundSamplingDistribution> background_sampling = {},
    bool use_light_tree = false) noexcept;

// Position-dependent directional environment sampling PDF (including portals).
[[nodiscard]] Float bidir_env_pdf_dir(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ref_p,
    Float3 ray_dir,
    Float selection_pdf) noexcept;

[[nodiscard]] Float bidir_env_forward_pdf_dir(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_o,
    Float3 ray_dir,
    const BidirLightReceiverContext *receiver = nullptr) noexcept;

[[nodiscard]] Float bidir_emissive_triangle_area_pdf(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    UInt inst_id,
    UInt local_prim_id,
    const BidirLightReceiverContext *receiver = nullptr) noexcept;

// Position-independent directional environment PDF (2D map + guided sun, no portals).
[[nodiscard]] Float bidir_env_pdf_dir_infinite(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_dir,
    Float selection_pdf) noexcept;

// Evaluate constant emission for a scene light or emissive triangle shader.
[[nodiscard]] Float3 bidir_eval_light_emission(
    const SceneData &scene,
    UInt shader_id,
    Float3 color,
    Float power) noexcept;

// Sample an outgoing light ray (position + direction) for light subpaths.
[[nodiscard]] Var<BidirLightLeSample> bidir_light_sample_le(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float u_light,
    Float2 u_pos,
    Float2 u_dir) noexcept;

// Sample a point on a light for NEE (s = 1) connections.
[[nodiscard]] Var<BidirLightLiSample> bidir_light_sample_li(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ref_p,
    Float u_light,
    Float2 u_2d,
    Float *out_unif_pdf_solid = nullptr,
    const BidirLightReceiverContext *receiver = nullptr) noexcept;

// Sample a point on a pre-selected emitter (e.g. from Light Tree), also returning
// canonical uniform-distribution solid-angle PDF for position-independent MIS.
[[nodiscard]] Var<BidirLightLiSample> bidir_light_sample_li_selected(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ref_p,
    const Var<LightDistributionGpu> &sel,
    Float2 u_2d,
    Float &unif_pdf_solid,
    const BidirLightReceiverContext *receiver = nullptr) noexcept;

// Evaluate emission PDFs (pdf_pos, pdf_dir) for a light vertex v_light emitting along dir_out.
// Pass non-null `ref_p` when evaluating position-dependent s=1 NEE (e.g. portals).
[[nodiscard]] Var<BidirLightPdfPair> bidir_light_pdf_le(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirVertexGpu> &v_light,
    Float3 dir_out,
    const Float3 *ref_p = nullptr,
    const BidirLightReceiverContext *receiver = nullptr) noexcept;

// Evaluate direct radiance from an emissive surface vertex (s = 0) given outgoing direction toward camera.
[[nodiscard]] Float3 bidir_eval_area_emission(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    UInt packed_shader_id,
    Float3 ng,
    Float3 dir_out,
    Bool two_sided) noexcept;

// Evaluate background/environment radiance along world direction ray_dir from `origin`.
[[nodiscard]] Float3 bidir_eval_env_radiance(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 origin,
    Float3 ray_dir,
    SurfaceHistory history = SurfaceHistory::camera(),
    BackgroundEvaluation evaluation = BackgroundEvaluation::forward,
    const BidirLightReceiverContext *receiver = nullptr,
    Float ray_dD = 0.0f,
    std::optional<UInt> lcg_state = std::nullopt) noexcept;

// Evaluate emission from non-infinite emitters (analytic lights or emissive triangles).
[[nodiscard]] Float3 bidir_eval_finite_vertex_emission(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    UInt prim_id,
    UInt shader_id,
    Float3 ng,
    Float3 dir_out,
    Bool two_sided,
    const Float3 *ref_origin = nullptr) noexcept;

// Evaluate radiance emitted by any light vertex (analytic light, infinite environment, or emissive triangle).
[[nodiscard]] Float3 bidir_eval_vertex_emission(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    UInt prim_id,
    UInt shader_id,
    Float3 ref_origin,
    Float3 ng,
    Float3 dir_out,
    Bool is_infinite,
    Bool two_sided,
    const BidirLightReceiverContext *receiver = nullptr,
    UInt inst_id = UInt{kInvalidId}) noexcept;

// Intersect a ray against forward-intersectable analytic lights within (1e-4, max_t).
[[nodiscard]] Var<BidirAnalyticAreaHit> bidir_intersect_analytic_area_light(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_o,
    Float3 ray_d,
    Float max_t,
    const SurfaceHistory &history = SurfaceHistory::camera(),
    Bool prev_had_transmission = false,
    const BidirLightReceiverContext *receiver = nullptr) noexcept;

// Accumulate additive forward analytic light hits along (1e-4, max_t), stopping
// at the earliest camera-opaque hit when `out.terminated` is true.
[[nodiscard]] Var<BidirForwardAnalyticAccum> bidir_accumulate_forward_analytic_lights(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_o,
    Float3 ray_d,
    Float max_t,
    const SurfaceHistory &history,
    Bool prev_had_transmission = false,
    const BidirLightReceiverContext *receiver = nullptr,
    const IncidentMedium *incident = nullptr) noexcept;

// Return true if any camera-opaque analytic light blocks the ray on (1e-4, max_t).
[[nodiscard]] Bool bidir_analytic_light_occludes_camera(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    Float3 ray_o,
    Float3 ray_d,
    Float max_t,
    const SurfaceHistory &history = SurfaceHistory::camera()) noexcept;

// Canonical uniform-selection area PDF used for finite analytic light MIS.
[[nodiscard]] Float bidir_analytic_light_canonical_area_pdf(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    UInt light_idx,
    Float3 ref_p,
    Float3 hit_p,
    Float3 light_ng) noexcept;

// Return true if the analytic light uses constant shader emission (safe to re-evaluate
// light emission during spatial/temporal reconnection without SVM execution).
[[nodiscard]] Bool bidir_analytic_light_is_constant_emission(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    UInt light_idx) noexcept;

// Intersect a non-camera miss ray against MIS-enabled finite-angle distant lights.
[[nodiscard]] Var<BidirDistantLightHit> bidir_intersect_distant_light(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_o,
    Float3 ray_d,
    const SurfaceHistory &history,
    const BidirLightReceiverContext *receiver = nullptr) noexcept;

} // namespace psycles::render::detail::bidir
