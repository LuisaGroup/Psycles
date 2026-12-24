#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include <psycles/render/integrators/transport/trace_schema.h>

namespace psycles::render {

struct LuisaPathTrace {
  using Slot = std::array<float, 4u>;

  std::uint32_t pixel_x{};
  // Cycles film convention: zero is the lower row of the full image.
  std::uint32_t pixel_y{};
  std::uint32_t sample{};
  std::array<Slot, integrators::transport::trace::slot_count> slots{};
};

class LuisaPathTraceSink {

public:
  virtual ~LuisaPathTraceSink() noexcept = default;
  virtual void write(const LuisaPathTrace &trace) = 0;
};

struct LuisaPathTraceRequest {
  std::uint32_t pixel_x{};
  // Cycles film convention: zero is the lower row of the full image.
  std::uint32_t pixel_y{};
  std::uint32_t sample{};
  std::shared_ptr<LuisaPathTraceSink> sink;
};

// Hit-weighted diagnostic over the post-population ShaderData-equivalent
// closure count. Cycles and Psycles both cap the retained surface closure
// sequence at 64, so the map is injective: bin i records exactly count == i.
// This is intentionally not a material census; one event is recorded for
// every surface-shading invocation that reaches closure population.
inline constexpr std::uint32_t luisa_surface_closure_count_histogram_max = 64u;
inline constexpr std::size_t luisa_surface_closure_count_histogram_bin_count =
    static_cast<std::size_t>(luisa_surface_closure_count_histogram_max) + 1u;

struct LuisaSurfaceClosureCountHistogram {
  std::array<std::uint64_t, luisa_surface_closure_count_histogram_bin_count>
      counts{};
  // Device counters are four-way sharded IEEE-754 floats. `exact` is false
  // if any shard reached the largest consecutive integer or contained an
  // invalid/non-integral value; callers must then reject quantitative use.
  bool exact{};
};

class LuisaSurfaceClosureCountHistogramSink {

public:
  virtual ~LuisaSurfaceClosureCountHistogramSink() noexcept = default;
  virtual void write(const LuisaSurfaceClosureCountHistogram &histogram) = 0;
};

struct LuisaSurfaceClosureCountHistogramRequest {
  std::shared_ptr<LuisaSurfaceClosureCountHistogramSink> sink;
};

struct LuisaTextureLodTelemetry {
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint64_t primary_hit_count{0};
  std::uint64_t secondary_hit_count{0};
  std::uint64_t primary_mismatch_count{0};
  std::uint64_t secondary_mismatch_count{0};
  double primary_max_abs_diff{0.0};
  double secondary_max_abs_diff{0.0};
  double primary_mean_continuous_lod{0.0};
  double primary_mean_requested_mip{0.0};
  double primary_mean_sampled_mip{0.0};
  double primary_mean_aniso_ratio{1.0};
  double primary_mean_tap_count{1.0};
  double secondary_mean_continuous_lod{0.0};
  double secondary_mean_requested_mip{0.0};
  double secondary_mean_sampled_mip{0.0};
  double secondary_mean_aniso_ratio{1.0};
  double secondary_mean_tap_count{1.0};
  std::array<std::uint64_t, 16> primary_requested_mip_hist{};
  std::array<std::uint64_t, 16> primary_sampled_mip_hist{};
  std::array<std::uint64_t, 16> secondary_requested_mip_hist{};
  std::array<std::uint64_t, 16> secondary_sampled_mip_hist{};
  std::vector<float> primary_lod_rgba;
  std::vector<float> secondary_lod_rgba;
  std::vector<float> primary_extra_rgba;
  std::vector<float> secondary_extra_rgba;
};

using LuisaTextureLodTelemetrySink =
    std::function<void(const LuisaTextureLodTelemetry &)>;

struct LuisaTextureLodTelemetryRequest {
  bool capture_per_pixel{true};
  LuisaTextureLodTelemetrySink callback{};
};

} // namespace psycles::render
