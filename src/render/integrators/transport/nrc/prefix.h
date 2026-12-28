#pragma once

#include "../../../schedule/coro/residency.h"
#include "../bidir/surface.h"
#include "film.h"

namespace psycles::render::detail::nrc {

// Two host-selected ways to finish a prefix. A path without a cache writes
// directly to film and has no model, optimizer, query or scratch allocation.
struct DirectFilm {
  using Slot = luisa::uint;

  template<typename Nee, typename Scatter>
  void surface(const Var<NrcSurfaceFeatures> &feat, Nee nee, Scatter scatter) {
    $if(!feat.is_delta_only) { nee(); };
    scatter();
  }

  void finish(BufferVar<Slot> &counts, BufferFloat4 &film, BufferFloat4 &normal,
              BufferFloat4 &albedo, UInt pid, Float4 rad, Float4 n, Float4 a,
              UInt write_aux) {
    nrc_finish_sample(film, counts, normal, albedo, pid, rad, write_aux,
                      [&] { return n; }, [&] { return a; });
  }
};

// Reject spatial cache lookup when filter_glossy has broadened a glossy or
// transmissive closure (path-dependent roughness) or a finite per-lobe cap
// leaves at most one bounce before truncation.
[[nodiscard]] inline Bool nrc_filter_glossy_blurred(
    bool has_filter_glossy,
    const Var<RenderKernelParameters> &params,
    const Float &min_bsdf_pdf,
    const shaders::ClosurePool &pool) noexcept {
  if (!has_filter_glossy) {
    return Bool{false};
  }
  return (params.filter_glossy < std::numeric_limits<float>::max()) &
         (min_bsdf_pdf < 1.0e30f) &
         ((params.filter_glossy * min_bsdf_pdf) < 1.0f) &
         bidir::bidir_pool_has_glossy_or_transmission(pool);
}

[[nodiscard]] inline Bool nrc_lobe_cap_near(
    const Var<RenderKernelParameters> &params,
    const UInt &d_b,
    const UInt &g_b,
    const UInt &t_b,
    std::uint32_t surface_reflection_limit,
    const Bool &has_diffuse,
    const Bool &has_specular) noexcept {
  const Bool refl_near =
      (surface_reflection_limit > 0u)
          ? ((d_b + g_b + 2u) >= surface_reflection_limit)
          : Bool{false};
  const Bool diff_near =
      has_diffuse & (((d_b + 2u) >= params.max_diffuse_bounces) | refl_near);
  const Bool spec_near =
      has_specular &
      (((g_b + 2u) >= params.max_glossy_bounces) |
       ((t_b + 2u) >= params.max_transmission_bounces) | refl_near);
  return diff_near | spec_near;
}

[[nodiscard]] inline bool nrc_scene_has_portal_light_path(
    const SceneData &scene) noexcept {
  constexpr std::uint32_t kMask =
      shaders::kernel_feature_node_portal |
      shaders::kernel_feature_node_light_path;
  return scene.shader_runtime != nullptr &&
         (scene.shader_runtime->kernel_features & kMask) == kMask;
}

// One instance per traced sample, constructed during DSL recording. It
// stores the prefix only. Inference owns the single eventual film commit.
struct CachedPrefix {
  using Slot = NrcQueryRecordGpu;
  Var<Slot> query = nrc_make_empty_query();
  Float primary_t = 0.0f;
  Float primary_area = 0.0f;
  Float spread_lin = 0.0f;
  Bool seen_rough = false;

  template<typename Nee, typename Scatter>
  void surface(const Var<NrcSurfaceFeatures> &feat, Nee nee, Scatter scatter,
               UInt mode, UInt ready, Float threshold, UInt bounce,
               Float hit_t, Bool prev_delta, Float prev_pdf,
               Float3 p, Float3 wi, Float3 ns, Float3 beta,
               Bool allow_query = Bool{true}) {
    observe_unqueried(bounce, hit_t, prev_delta, prev_pdf, wi, ns, Bool{false});
    const Bool spread = seen_rough & ((spread_lin * spread_lin) > (threshold * primary_area));
    const auto branch = [](Bool condition, auto yes, auto no) noexcept {
      $if(condition) { yes(); }
      $else { no(); };
    };
    visit_nrc_surface(mode, (ready != 0u) & allow_query, feat.is_delta_only, spread, branch,
        [&] {
          query = nrc_pack_query(p, wi, ns, feat.roughness, feat.diffuse_albedo,
                                 feat.specular_albedo, sanitize_radiance(beta));
        },
        [&] { nee(); seen_rough = true; }, scatter);
  }

  void observe_unqueried(UInt bounce, Float hit_t, Bool prev_delta, Float prev_pdf,
                         Float3 wi, Float3 ns, Bool mark_rough) {
    // Muller et al. 2021, Eq. 3. Never treat a delta event as a cache hit.
    const Float cos_i = max(abs(dot(ns, wi)), 0.05f);
    $if(bounce == 0u) {
      // Accumulate primary ray length across transparent/portal segments so
      // `primary_area` tracks total distance from the camera rather than the last sheet.
      primary_t += hit_t;
      primary_area = (primary_t * primary_t) / (4.0f * kPi * cos_i);
    }
    $elif(!prev_delta) {
      spread_lin += sqrt((hit_t * hit_t) / (max(prev_pdf, 1.0e-4f) * cos_i));
    };
    seen_rough |= mark_rough;
  }

  void finish(BufferVar<Slot> &queries, BufferFloat4 &prefix, BufferFloat4 &normal,
              BufferFloat4 &albedo, UInt pid, Float4 rad, Float4 n, Float4 a,
              UInt write_aux) {
    queries.write(pid, query);
    prefix.write(pid, rad);
    $if(write_aux != 0u) {
      normal.write(pid, n);
      albedo.write(pid, a);
    };
  }
};

} // namespace psycles::render::detail::nrc
