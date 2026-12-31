// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "surface.h"

#include <functional>

namespace psycles::render::detail::bidir {

struct BidirSubsurfaceRequest {
  Bool active{false};
  Float3 entry_p{make_float3(0.0f)};
  Float3 entry_ng{make_float3(0.0f, 0.0f, 1.0f)};
  Float3 entry_ns{make_float3(0.0f, 0.0f, 1.0f)};
  Float3 wi{make_float3(0.0f, 0.0f, 1.0f)};
  UInt entry_inst{kInvalidId};
  UInt entry_prim{kInvalidId};
  Bool backfacing{false};
  Float3 entry_weight{make_float3(0.0f)};
  Float3 albedo{make_float3(0.0f)};
  Float3 radius{make_float3(0.0f)};
  Float3 bssrdf_normal{make_float3(0.0f, 0.0f, 1.0f)};
  Float ior{1.4f};
  Float roughness{0.0f};
  Float anisotropy{0.0f};
  UInt method{0u};
  UInt diffusion_table{0u};
  UInt2 history_bits{make_uint2(0u)};
  UInt rng_hash{0u};
  UInt sample_index{0u};
};

struct BidirSubsurfaceExit {
  Bool valid{false};
  Float3 p{make_float3(0.0f)};
  Float3 ng{make_float3(0.0f, 0.0f, 1.0f)};
  Float3 ns{make_float3(0.0f, 0.0f, 1.0f)};
  Float3 normal{make_float3(0.0f, 0.0f, 1.0f)};
  Float3 walk_dir{make_float3(0.0f, 0.0f, 1.0f)};
  Float3 walk_throughput{make_float3(0.0f)};
  UInt inst{kInvalidId};
  UInt prim{kInvalidId};
  Float2 bary{make_float2(0.0f)};
  Bool smooth{false};
  Bool bump_map_correction{false};
  UInt diffusion_table{0u};
};

[[nodiscard]] bool bidir_scene_has_subsurface(const SceneData &scene) noexcept;
[[nodiscard]] bool bidir_scene_has_classic_bssrdf(const SceneData &scene) noexcept;
[[nodiscard]] bool bidir_scene_has_burley_bssrdf(const SceneData &scene) noexcept;
[[nodiscard]] bool bidir_scene_has_beam_subsurface(const SceneData &scene) noexcept;
[[nodiscard]] bool bidir_scene_may_have_bssrdf_bump(const SceneData &scene) noexcept;

// True iff the closure pool contains at least one active BSSRDF or
// subsurface-scattering closure. Emits Bool{false} at host compile time if
// the scene has no subsurface closures/acceleration.
[[nodiscard]] Bool bidir_pool_has_bssrdf(
    const SceneData &scene, const shaders::ClosurePool &pool) noexcept;

// Probability p_B that pick_closure stays on a surface BSDF branch at `sd`
// rather than entering spatial subsurface transport.
[[nodiscard]] Float bidir_pool_bsdf_selection_prob(
    const SceneData &scene,
    const shaders::ShaderData &sd,
    const shaders::ClosurePool &pool) noexcept;

// Extract BSSRDF request from an already-drawn shaders::bsdf::ClosurePick. Sets
// req.active=true if spatial subsurface transport is entered; otherwise callers
// should sample the ordinary BSDF at `pick` via bidir_bsdf_sample_picked.
[[nodiscard]] BidirSubsurfaceRequest bidir_extract_picked_subsurface(
    const SceneData &scene,
    const shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    const shaders::bsdf::ClosurePick &pick,
    const Float3 &entry_p,
    const Float3 &entry_ng,
    const Float3 &entry_ns,
    const Float3 &wi,
    const UInt &entry_inst,
    const UInt &entry_prim,
    const Bool &backfacing,
    const UInt2 &history_bits,
    const UInt &rng_hash,
    const UInt &sample_index) noexcept;

// Sample a non-subsurface closure selected by an existing shaders::bsdf::ClosurePick.
[[nodiscard]] Var<BidirBsdfSample> bidir_bsdf_sample_picked(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    const shaders::bsdf::ClosurePick &pick,
    BsdfTransport transport,
    const shaders::TransformState *transforms = nullptr) noexcept;

struct BidirSubsurfaceRawExit {
  Bool hit{false};
  UInt inst{kInvalidId};
  UInt prim{kInvalidId};
  Float2 bary{make_float2(0.0f)};
  Float3 thr{make_float3(0.0f)};
  Float3 ray_o{make_float3(0.0f)};
  Float3 ray_d{make_float3(0.0f, 0.0f, 1.0f)};
  Float ray_t{1.0f};
};

// Pure ray-tracing phase of Burley, Dwivedi random walk, or PBRT-v4 beam
// diffusion. Contains zero SVM shading so wavefront callers can run it in a
// tiny OptiX kernel and finalize exit shading / BSSRDF bump in pure Compute.
[[nodiscard]] BidirSubsurfaceRawExit bidir_trace_subsurface_transport(
    const std::shared_ptr<SceneData> &scene,
    const BidirSubsurfaceRequest &req,
    const Float2 &u_entry_or_disk,
    const Float &u_resample,
    const UInt &lcg_seed,
    const std::function<Float(UInt, UInt)> &step_rand) noexcept;

// Pure Compute exit finalization: rebuilds exit differential geometry and,
// when the exit shader has BSSRDF bump, evaluates the exit surface SVM.
[[nodiscard]] BidirSubsurfaceExit bidir_finalize_subsurface_exit(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const BidirSubsurfaceRawExit &raw,
    const UInt2 &history_bits,
    const UInt &rng_hash,
    const UInt &sample_index,
    const UInt &diffusion_table) noexcept;

// Execute Cycles-exact Burley, Dwivedi random walk (up to 256 steps), or
// PBRT-v4 beam diffusion from `req` using caller-supplied random variates.
[[nodiscard]] BidirSubsurfaceExit bidir_run_subsurface_transport(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const BidirSubsurfaceRequest &req,
    const Float2 &u_entry_or_disk,
    const Float &u_resample,
    const UInt &lcg_seed,
    const std::function<Float(UInt, UInt)> &step_rand) noexcept;

// Convenience overload matching an entry hit setup (evaluates the exit diffuse
// or Fresnel-exit closure at a BSSRDF exit vertex without re-running SVM).
[[nodiscard]] Var<BidirBsdfEval> bidir_eval_subsurface_exit(
    const BidirSurfaceContext &ctx,
    const Float3 &exit_p,
    const Float3 &exit_ng,
    const Float3 &exit_ns,
    const Float3 &exit_normal,
    const Bool &bump_map_correction,
    const UInt &diffusion_table,
    const Float3 &wi,
    const Float3 &wo,
    BsdfTransport transport,
    UInt light_shader_flags = UInt{shaders::shader_use_mis},
    UInt light_object = UInt{kInvalidId}) noexcept;

[[nodiscard]] Var<BidirBsdfEval> bidir_eval_subsurface_exit(
    const BidirSurfaceContext &ctx,
    const Var<BidirVertexGpu> &exit_v,
    const Float3 &wo,
    BsdfTransport transport,
    UInt light_shader_flags = UInt{shaders::shader_use_mis},
    UInt light_object = UInt{kInvalidId}) noexcept;

[[nodiscard]] Var<BidirBsdfSample> bidir_sample_subsurface_exit(
    const BidirSurfaceContext &ctx,
    const BidirSubsurfaceExit &exit,
    const Float2 &u2,
    BsdfTransport transport) noexcept;

} // namespace psycles::render::detail::bidir
