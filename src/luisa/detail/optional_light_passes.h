#pragma once

#include <luisa/dsl/sugar.h>

#include <cstdlib>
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

} // namespace psycles::luisa_backend::detail
