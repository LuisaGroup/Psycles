#include <psycles/platform/host_profiler.h>

#if defined(LUISA_ENABLE_TRACY) && LUISA_ENABLE_TRACY
#include <luisa/core/platform.h>
#include <cstdlib>

namespace psycles::platform::host_profiler {

void register_dump() {
  static const auto path = luisa::get_environment_variable("PSYCLES_HOST_PROFILE_JSON");
  if (path && !path->empty()) {
    [[maybe_unused]] static const auto registered = std::atexit([] {
      luisa::host_profiler::store(path->c_str());
    });
  }
}

} // namespace psycles::platform::host_profiler
#endif
