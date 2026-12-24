#pragma once

#include <psycles/scene/render.h>

#include <string_view>

namespace psycles::luisa_backend::detail::nrc {

// The current model predicts a single scene-linear RGB surface suffix.
// Never silently reinterpret a spectral value or a decomposed light pass
// as that prediction. Uncached renders do not use these restrictions.
[[nodiscard]] inline std::string_view attachment_error(
    const contract::RenderSettings &settings, bool volumes, bool manifold_caustics) noexcept {
  const auto &path = settings.integrator;
  const auto &config = path.integrator_config;
  if (!config.use_nrc) { return {}; }
  if (config.plugin_name.empty() ? config.kind != contract::IntegratorKind::cycles_path
                                 : config.plugin_name != "cycles_path") {
    return "NRC attachment requires the cycles_path integrator.";
  }
  if ((config.nrc_mode & 0xffu) > 2u) { return "Unknown NRC surface cache mode."; }
  if (!config.caches_path()) { return {}; }
  const auto spectrum = contract::effective_spectrum_config(path);
  if (spectrum.plugin_name.empty() ? spectrum.kind != contract::SpectrumKind::srgb
                                   : spectrum.plugin_name != "srgb") {
    return "The NRC surface cache currently predicts RGB radiance only.";
  }
  if (volumes) { return "NRC training suffixes do not yet evaluate participating media."; }
  if (path.caustics_method == contract::CausticsMethod::sppm ||
      (manifold_caustics && path.caustics_method != contract::CausticsMethod::none)) {
    return "NRC training suffixes do not include photon or manifold caustics.";
  }
  if (path.sample_clamp_direct > 0.f || path.sample_clamp_indirect > 0.f) {
    return "A summed NRC suffix cannot reproduce per-event light clamps.";
  }
  for (const auto &pass : settings.passes) {
    using enum contract::PassKind;
    switch (pass.kind) {
      case combined: case normal: case albedo: case sample_count:
      case denoising_normal: case denoising_albedo: case geometric_normal:
      case depth: case position: case object_id: break;
      default: return "A single NRC prediction cannot be split into light passes.";
    }
  }
  return {};
}

} // namespace psycles::luisa_backend::detail::nrc
