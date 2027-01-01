#pragma once

#include "../../../schedule/builder.h"

namespace psycles::render::detail {

struct PortalExit {
  Float3 origin;
  UInt object;
};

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
  std::optional<PortalExit> portal{};
  // Inline consumers apply the entry weight after the closure weight.
  // accept() folds it into the deferred multiplier before capturing it.
  std::optional<Float> entry_weight{};

  [[nodiscard]] static PreparedSurfaceScatter
  empty(const PathKernelConfig &config) noexcept;
  void accept(const PreparedSurfaceScatter &other,
              bool include_bssrdf) noexcept;
};

// Sample once from the live closure pool. Applying the result never reads
// the closures, including for portals and subsurface entry.
[[nodiscard]] PreparedSurfaceScatter
sample_surface_continuation(
    DirectLightingContext &context,
    const SurfaceState &native,
    bool may_have_bssrdf) noexcept;

// Minimal boundary transition saved when updating sample.volume.stack is
// deferred past the NEE shadow join so shadow volume transmittance reads the
// unmodified incoming stack without duplicating VolumeStack in the coro frame.
struct DeferredContinuationMedium {
  VolumeStackEntry entry{VolumeStackEntry::none()};
  Bool back_facing{false};
  Bool surface_has_volume{false};
  Bool crosses_or_into_medium{false};
};

[[nodiscard]] SurfaceScatterStage::Result
commit_surface_continuation(
    DirectLightingContext &context,
    const PreparedSurfaceScatter &prepared,
    bool may_have_bssrdf,
    bool defer_volume_update = false,
    DeferredContinuationMedium *deferred_medium = nullptr) noexcept;

void apply_deferred_continuation_medium(
    const PathKernelConfig &config,
    PathSampleContext &sample,
    const DeferredContinuationMedium &deferred) noexcept;

// Direct estimators continue only transparent or portal events.
// Selecting the lobe is read-only. The parent owns every path update.
struct TransparentSelection {
  UInt index{0u};
  Float3 random{luisa::make_float3(0.f)};
};

[[nodiscard]] bool has_transparent_continuation(
    const SurfaceState &native) noexcept;
void select_transparent_continuation(
    DirectLightingContext &context, const SurfaceState &native,
    TransparentSelection &selection) noexcept;
[[nodiscard]] Bool commit_transparent_continuation(
    DirectLightingContext &context, const SurfaceState &native,
    const TransparentSelection &selection) noexcept;

} // namespace psycles::render::detail
