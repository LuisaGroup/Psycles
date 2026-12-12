#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace psycles::luisa_backend::detail {

// Headroom heuristic for optional BLAS admission, never a request to
// allocate additional paths. Leave the existing 1.5 GiB for remaining
// scene state, plus room for coroutine, shadow and sorting storage.
[[nodiscard]] constexpr std::uint64_t post_geometry_reserve(
    std::uint32_t wavefront_frames) noexcept {
  return (1536ull << 20u) + std::uint64_t{wavefront_frames} * 3072u;
}

struct GeometryResidencyPlan {
  // A zero threshold selects the standard device-only upload path.
  std::uint64_t host_threshold{};
  std::uint64_t mapped_bytes{};
  std::uint64_t local_bytes{};
};

// Consider complete immutable arrays in descending byte order. Equal-size
// arrays are placed together so a single stored threshold describes the
// actual allocation and upload decision. Never change an array's contents.
template<std::size_t N>
[[nodiscard]] constexpr GeometryResidencyPlan plan_geometry_residency(
    std::array<std::uint64_t, N> sizes, std::uint64_t blas_deficit,
    std::uint64_t local_allowance, std::uint64_t host_allowance,
    bool retain_local) noexcept {
  constexpr auto min_mapping = std::uint64_t{64} << 20u;
  std::uint64_t total = 0;
  for (const auto bytes : sizes) {
    if (bytes > std::numeric_limits<std::uint64_t>::max() - total) { return {}; }
    total += bytes;
  }
  const GeometryResidencyPlan unmapped{0, 0, total};
  if (!blas_deficit || !host_allowance) { return unmapped; }
  std::sort(sizes.begin(), sizes.end());
  std::uint64_t mapped = 0;
  for (std::size_t i = N; i > 0;) {
    const auto bytes = sizes[--i];
    if (bytes < min_mapping) { break; }
    mapped += bytes;
    if (i && sizes[i - 1] == bytes) { continue; }
    if (mapped > host_allowance) { break; }
    if (retain_local && mapped >= blas_deficit && total - mapped <= local_allowance) {
      return {bytes, mapped, total - mapped};
    }
  }
  // When even the most aggressive placement won't cover the BLAS set,
  // allow the regular cache to do its job. No credit for partial coverage.
  if (mapped < blas_deficit || mapped > host_allowance) { return unmapped; }
  return {min_mapping, mapped, total - mapped};
}

struct GeometryAccessPlan {
  GeometryResidencyPlan placement;
  bool keep_candidate_local{};
};

// Classify by use before size. Random control data is fetched for every
// procedural candidate (including misses). Reserve it ahead of post-hit
// shading arrays, but only if the full BLAS set still fits. With adaptive
// retention off, no post-hit array changes tier in the paired experiment.
template<std::size_t N>
[[nodiscard]] constexpr GeometryAccessPlan plan_geometry_access(
    const std::array<std::uint64_t, N> &post_hit, std::uint64_t candidate,
    std::uint64_t deficit, std::uint64_t local, std::uint64_t host,
    bool retain_local, bool prefer_candidate) noexcept {
  if (prefer_candidate && candidate && candidate <= local) {
    auto preferred = plan_geometry_residency(post_hit, deficit, local - candidate,
                                             host, retain_local);
    if (preferred.host_threshold && preferred.local_bytes <= local - candidate) {
      preferred.local_bytes += candidate;
      return {preferred, candidate >= preferred.host_threshold};
    }
  }
  std::array<std::uint64_t, N + 1> all{};
  std::copy(post_hit.begin(), post_hit.end(), all.begin());
  all.back() = candidate;
  return {plan_geometry_residency(all, deficit, local, host, retain_local), false};
}

} // namespace psycles::luisa_backend::detail
