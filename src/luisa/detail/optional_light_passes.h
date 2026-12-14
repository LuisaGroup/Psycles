#pragma once

#include <luisa/dsl/sugar.h>
#include <psycles/contract/render.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <string_view>

namespace psycles::luisa_backend::detail {

// Process-wide kernel recording option. Keep the default graph intact on
// backends without buffer-size queries. A single element is the sentinel
// for an unrequested light-pass buffer in the atomic wavefront path.
[[nodiscard]] inline bool optional_light_passes() noexcept {
  static const bool enabled = [] {
    const auto *value = std::getenv("PSYCLES_OPTIONAL_LIGHT_PASSES");
    return value && std::string_view{value} == "1";
  }();
  return enabled;
}

template<class Buffer, class Emit>
void with_light_storage(const Buffer &buffer, Emit emit) noexcept {
  if (optional_light_passes()) {
    $if(buffer.size() > 1u) { emit(); };
  } else {
    emit();
  }
}

// Restrict the smaller layout to Combined-only renders. In particular, diffuse
// passes need the albedo denominator even without an explicit albedo request.
[[nodiscard]] inline std::size_t normal_albedo_slots(
    std::size_t pixels, bool optional_staged,
    std::span<const contract::PassRequest> passes) noexcept {
  const bool combined_only = optional_staged && !passes.empty() &&
      std::all_of(passes.begin(), passes.end(), [](const auto &pass) {
        return pass.kind == contract::PassKind::combined;
      });
  return combined_only ? 1u : pixels;
}

// Normal and albedo have one element per window pixel. A one-element view is
// real storage for a one-pixel window, so compare against the Combined view.
template<class Buffer, class Emit>
void with_pixel_pass_storage(const Buffer &buffer, const Buffer &combined, Emit emit) noexcept {
  if (optional_light_passes()) {
    $if(buffer.size() == combined.size()) { emit(); };
  } else {
    emit();
  }
}

} // namespace psycles::luisa_backend::detail
