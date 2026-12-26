#pragma once

#include "../../../schedule/builder.h"

namespace psycles::render::detail {

struct PreparedSurfaceScatter {
  Float3 wo;
  SampledSpectrum throughput_weight;
  Float3 diffuse_ratio;
  Float3 glossy_ratio;
  Float pdf;
  Float average_roughness_squared;
  Float3 shading_normal;
  Float dP;
  Float ray_length;
  UInt label;
  UInt sd_flag;
  SurfaceSample bssrdf_sample;
  Bool subsurface;
  Bool valid;
  std::optional<Bool> spectral_terminated_secondary{};
  std::optional<Bool> sms_caster_eligible{};
  std::optional<Float3> xyz3_next_pdf_ratio{};

  [[nodiscard]] static PreparedSurfaceScatter
  empty(const PathKernelConfig &config) noexcept;
  [[nodiscard]] Bool needs_triangle_ray_origin() const noexcept;
  void accept(const PreparedSurfaceScatter &other,
              bool include_bssrdf) noexcept;
};

// Samples the continuation closure from ShaderData/ClosurePool without mutating
// PathSampleContext so ClosurePool can die before NEE ray-offset / queue stores
// and continuation ray-offset geometry loads.
[[nodiscard]] PreparedSurfaceScatter
sample_surface_continuation(
    DirectLightingContext &context,
    const SurfaceState &native,
    bool may_have_bssrdf) noexcept;

[[nodiscard]] SurfaceScatterStage::Result
commit_surface_continuation(
    DirectLightingContext &context,
    const PreparedSurfaceScatter &prepared,
    bool may_have_bssrdf) noexcept;

// Direct consumer of the one retained native ShaderData/closure population.
// Native labels stay native through continuation; SurfaceSample is populated
// only for the existing BSSRDF entry-parameter handoff.
[[nodiscard]] SurfaceScatterStage::Result emit_surface_scatter(
    DirectLightingContext &context, const SurfaceState &native) noexcept;

// Transparent/ray-portal pass-through continuation for primary-only
// estimators such as direct_lighting (path_depth stays 0, stops on any
// non-transparent BSDF or exceeded transparent bounce budget).
[[nodiscard]] Bool emit_transparent_surface_continuation(
    DirectLightingContext &context, const SurfaceState &native) noexcept;

} // namespace psycles::render::detail
