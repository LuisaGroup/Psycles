#pragma once

#include <cstdint>
#if __has_include(<luisa/core/host_profiler.h>)
#include <luisa/core/host_profiler.h>
#endif

namespace psycles::platform::host_profiler {

// Luisa retains label pointers. Use literals even when the plugin or pass
// being profiled is selected dynamically.
#if __has_include(<luisa/core/host_profiler.h>)
using luisa::host_profiler::enabled;
using luisa::host_profiler::frame_mark;
using luisa::host_profiler::plot_int;
using luisa::host_profiler::zone;
#else
inline constexpr bool enabled = false;
struct EmptyZone {};
[[nodiscard]] inline EmptyZone zone(const char *) noexcept { return {}; }
inline void frame_mark(const char *) noexcept {}
inline void plot_int(const char *, std::int64_t) noexcept {}
#endif

// The engine and a benchmark can live in different shared libraries. Register
// one exit callback in their common platform library for the entire process.
#if defined(LUISA_ENABLE_TRACY) && LUISA_ENABLE_TRACY
void register_dump();
#else
inline void register_dump() noexcept {}
#endif

} // namespace psycles::platform::host_profiler
