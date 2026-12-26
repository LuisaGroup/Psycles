#pragma once

#include <psycles/platform/host_profiler.h>

namespace psycles::render::detail {

inline void maybe_register_host_profile_dump() {
  platform::host_profiler::register_dump();
}

// Keep zone names alive for the lifetime of the trace.
[[nodiscard]] inline auto host_profile_zone(const char *name) noexcept {
  return platform::host_profiler::zone(name);
}

} // namespace psycles::render::detail
