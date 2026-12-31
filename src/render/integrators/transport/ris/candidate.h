#pragma once

#include "../bidir/shadow.h"
#include "../bidir/traversal.h"
#include "../surface/partition.h"
#include "shift.h"

namespace psycles::render::detail::ris {

// The primary pass and every surviving bounce write the same packed ray.
inline void store_continuation(Var<RestirInitWalkGpu> &walk, const Float3 &origin,
                               const Var<partitioned_bsdf::Sample> &sample, const Float3 &beta,
                               const Var<bidir::SubpathHit> &hit,
                               const Float &t_max = Float{kInfDist}) noexcept {
  walk.ray_o_pdf = make_float4(origin, sample.pdf_w);
  walk.ray_d_skip_inst = make_float4(sample.wo, as<float>(hit.inst));
  walk.beta_skip_prim = make_float4(beta, as<float>(hit.prim));
  walk.hist_min_pdf_pad.z = as<luisa::uint>(t_max);
}

// Continuations already keep the outgoing ray in their path record. Decode
// after resumption so only the pixel ID has to cross the intersection cut.
// The two IDs share float lanes with direction and throughput, bit for bit.
[[nodiscard]] inline Var<bidir::SubpathRay> continuation_ray(
    const Var<RestirInitWalkGpu> &walk) noexcept {
  Var<bidir::SubpathRay> ray{};
  ray.origin = walk.ray_o_pdf.xyz();
  ray.t_max = as<float>(walk.hist_min_pdf_pad.z);
  ray.dir = walk.ray_d_skip_inst.xyz();
  ray.skip_inst = as<luisa::uint>(walk.ray_d_skip_inst.w);
  ray.skip_prim = as<luisa::uint>(walk.beta_skip_prim.w);
  ray.history = make_uint2(walk.bounce_flags_pad.w, walk.hist_min_pdf_pad.x);
  return ray;
}

// Inactive camera samples have negative range. Active rays share the same
// volume-boundary filtering, self-intersection and replay as all subpaths.
[[nodiscard]] inline Var<bidir::SubpathHit> trace_candidate(
    const std::shared_ptr<SceneData> &scene, const Var<bidir::SubpathRay> &r,
    scheduler::ReplayStages residency = {}) noexcept {
  Var<bidir::SubpathHit> hit{};
  hit.hit = 0u;
  hit.t = kInfDist;
  hit.inst = kInvalidId;
  hit.prim = kInvalidId;
  $if(r.t_max >= 0.0f) {
    hit = bidir::intersect_closest_task(scene, r, residency);
  };
  return hit;
}

[[nodiscard]] inline Bool candidate_visible(
    const std::shared_ptr<SceneData> &scene, const Var<RestirShadowRayGpu> &sr,
    scheduler::ReplayStages residency = {}) noexcept {
  Bool vis = true;
  $if(sr.origin_tmax.w > 0.0f) {
    const auto ray = make_ray(sr.origin_tmax.xyz(), sr.dir_pix.xyz(), 0.0f, sr.origin_tmax.w);
    vis = restir_traverse_any_visible(
        scene, ray, sr.skip.x, sr.skip.y, sr.skip.z, sr.skip.w,
        UInt{kRestirShadowVisibility}, residency);
  };
  return vis;
}

[[nodiscard]] inline Float3 candidate_transmittance(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &params,
    const Var<RestirShadowRayGpu> &sr,
    const bidir::BidirSurfaceContextOptions &options, bidir::EdgeAddress address) noexcept {
  Float3 tr = make_float3(1.0f);
  $if(sr.origin_tmax.w > 0.0f) {
    if (scene->has_transparent_shadow_materials || options.media) {
      const auto ray = make_ray(sr.origin_tmax.xyz(), sr.dir_pix.xyz(), 0.0f, sr.origin_tmax.w);
      tr = bidir::connection_transmittance(
          scene, params, ray, sr.skip.x, sr.skip.y, sr.skip.z, sr.skip.w,
          bidir::SurfaceHistory{sr.history_pad.xy()}, options, address);
    } else {
      tr = select(make_float3(0.0f), make_float3(1.0f), candidate_visible(scene, sr, options.residency));
    }
  };
  return tr;
}

// A visible smooth-lobe sample updates this pixel before the next bounce.
// The same update consumes a queued payload or a suspended shadow.
inline void commit_smooth(UInt pix, Float3 contribution, UInt flags, UInt meta,
                          BufferFloat4 &gi_fw, BufferVar<RestirGiGeomGpu> &gi_geom,
                          BufferFloat &gi_init_wsum, BufferUInt &gi_init_rng,
                          bool allow_signed = false) noexcept {
  Float4 gfw = gi_fw.read(pix);
  Float wsum = gi_init_wsum.read(pix);
  UInt grng = gi_init_rng.read(pix);
  auto gg = gi_geom.read(pix);
  Bool won = false;
  restir_init_ris_update_soa(
      gfw, wsum, grng, gg, contribution, make_float3(0.0f), make_float3(0.0f),
      make_float3(0.0f), make_float3(0.0f), make_float2(0.0f), 0.0f,
      kInvalidId, kInvalidId, flags, meta, 0u, won, allow_signed);
  gi_init_wsum.write(pix, wsum);
  gi_init_rng.write(pix, grng);
  $if(won) {
    gi_fw.write(pix, gfw);
    gi_geom.write(pix, gg);
  };
}

} // namespace psycles::render::detail::ris
