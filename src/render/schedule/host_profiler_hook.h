#pragma once

#include <cstdlib>
#include <mutex>
#include <string>

#if __has_include(<luisa/core/host_profiler.h>)
#include <luisa/core/host_profiler.h>
#define PSYCLES_HOST_PROFILER_HOOK_AVAILABLE 1
#else
#define PSYCLES_HOST_PROFILER_HOOK_AVAILABLE 0
#endif

namespace psycles::luisa_backend::detail {

// Registers a one-shot atexit dump of the Luisa host profile JSON report when
// PSYCLES_HOST_PROFILE_JSON is set and host profiling is enabled. Compiles to
// nothing when disabled or when LuisaCompute lacks host_profiler.h.
inline void maybe_register_host_profile_dump() {
#if PSYCLES_HOST_PROFILER_HOOK_AVAILABLE
  if constexpr (luisa::host_profiler::enabled) {
    static std::once_flag once;
    std::call_once(once, [] {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#elif defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
      const char *env = std::getenv("PSYCLES_HOST_PROFILE_JSON");
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__clang__)
#pragma clang diagnostic pop
#endif
      if (env != nullptr && env[0] != '\0') {
        static const std::string path(env);
        std::atexit([] {
          luisa::host_profiler::store(path.c_str());
        });
      }
    });
  }
#endif
}

#if PSYCLES_HOST_PROFILER_HOOK_AVAILABLE
// `name` must be a string literal (or have static storage duration).
[[nodiscard]] inline luisa::host_profiler::zone_scope
host_profile_zone(const char *name) noexcept {
  return luisa::host_profiler::zone(name);
}
#else
struct host_profile_zone_noop {};
[[nodiscard]] inline host_profile_zone_noop
host_profile_zone(const char *) noexcept {
  return {};
}
#endif

} // namespace psycles::luisa_backend::detail
