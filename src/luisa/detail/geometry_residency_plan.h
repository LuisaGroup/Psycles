#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <string_view>
#include <tuple>

namespace psycles::luisa_backend::detail {

// A missing override enables the budgeted policy. Resolve it at upload,
// where we know whether mapped geometry can actually be allocated.
[[nodiscard]] constexpr bool host_geometry_enabled(const char *setting) noexcept {
  return !setting || std::string_view{setting} == "1";
}

// Once geometry has been uploaded, only measured savings and the live OS
// allowance count. Reserve the scene's remaining allocations before BLAS.
[[nodiscard]] constexpr bool fits_resident_blas(
    std::uint64_t credit_needed, std::uint64_t credit_granted, std::uint64_t incoming,
    std::uint64_t headroom, std::uint64_t scene_reserve) noexcept {
  return credit_needed <= credit_granted && scene_reserve <= headroom &&
         incoming <= headroom - scene_reserve;
}

inline constexpr std::uint64_t wavefront_reserve_per_frame = 3072u;

// Optional geometry and BLAS admission must leave room for the film,
// coroutine frames, shadow and sorting queues. Retain the legacy floor for
// small or unknown films. The VT atlas has already been charged at this point.
[[nodiscard]] constexpr std::uint64_t post_geometry_reserve(
    std::uint32_t wavefront_frames, std::uint64_t film_bytes = 0u) noexcept {
  const auto queues = std::uint64_t{wavefront_frames} * wavefront_reserve_per_frame;
  const auto post = std::max<std::uint64_t>(1536ull << 20u, film_bytes);
  return queues + std::min(post, UINT64_MAX - queues);
}

struct GeometryResidencyPlan {
  // A zero threshold selects the standard device-only upload path.
  std::uint64_t host_threshold{};
  std::uint64_t mapped_bytes{};
  std::uint64_t local_bytes{};
};

// Fast path for complete immutable arrays. Try a size threshold first,
// moving equally sized arrays together without changing their contents.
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
  // A mask can split equal-size arrays and protect frequently accessed data.
  std::uint64_t subset{};

  template<std::size_t N>
  [[nodiscard]] constexpr std::uint64_t mapped_tables(
      const std::array<std::uint64_t, N> &post_hit, std::uint64_t candidate) const noexcept {
    static_assert(N < 64);
    if (subset || !placement.host_threshold) { return subset; }
    std::uint64_t mask = 0;
    for (std::size_t i = 0; i < N; ++i) {
      if (post_hit[i] >= placement.host_threshold) { mask |= 1ull << i; }
    }
    if (!keep_candidate_local && candidate >= placement.host_threshold) { mask |= 1ull << N; }
    return mask;
  }
};

// A single large array can exceed the host allowance while a combination
// of smaller arrays fits. Equal-size arrays may also have to be split.
// Search only under real pressure after the threshold policies. There are
// 15 table types in the current scene layout, independent of mesh count.
template<std::size_t N>
[[nodiscard]] constexpr GeometryAccessPlan plan_table_subset(
    const std::array<std::uint64_t, N> &post_hit, std::uint64_t candidate,
    std::uint64_t total, std::uint64_t required, std::uint64_t target,
    std::uint64_t host, bool prefer_candidate) noexcept {
  static_assert(N < 64);
  auto best = GeometryAccessPlan{{0, 0, total}};
  const auto score = [&](std::uint64_t bytes, std::uint64_t mask) {
    // First try to fund BLAS admission. Then prefer local intersection
    // data, fewer host bytes and fewer separate allocations, in that order.
    return std::tuple{bytes < target, prefer_candidate && (mask & (1ull << N)),
                      bytes, std::popcount(mask), mask};
  };
  const auto search = [&](auto &&self, std::size_t i, std::uint64_t remaining,
                          std::uint64_t bytes, std::uint64_t mask) constexpr -> void {
    if (bytes + remaining < required) { return; }
    if (bytes >= required) {
      if (!best.subset || score(bytes, mask) < score(best.placement.mapped_bytes, best.subset)) {
        const auto keep = candidate && prefer_candidate && !(mask & (1ull << N));
        best = {{0, bytes, total - bytes}, keep, mask};
      }
      if (bytes >= target) { return; }
    }
    if (i > N) { return; }
    const auto size = i == N ? candidate : post_hit[i];
    self(self, i + 1u, remaining - size, bytes, mask);
    if (size && size <= host - bytes) {
      self(self, i + 1u, remaining - size, bytes + size, mask | (1ull << i));
    }
  };
  search(search, 0u, total, 0u, 0u);
  return best;
}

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

// BLAS admission and immutable shading data consume the same device heap.
// Even when every BLAS is within its cache budget, allocating all the
// post-hit data on the device can exceed the remaining physical budget.
template<std::size_t N>
[[nodiscard]] constexpr GeometryAccessPlan plan_scene_access(
    const std::array<std::uint64_t, N> &post_hit, std::uint64_t candidate,
    std::uint64_t deficit, std::uint64_t local, std::uint64_t host,
    bool retain_local, bool prefer_candidate) noexcept {
  auto bytes = candidate;
  for (const auto size : post_hit) {
    if (size > UINT64_MAX - bytes) { return {}; }
    bytes += size;
  }
  const auto shortfall = bytes - std::min(bytes, local);
  const auto target = std::max(deficit, shortfall);
  auto plan = plan_geometry_access(post_hit, candidate, target, local, host,
                                   retain_local, prefer_candidate);
  if (!plan.placement.host_threshold && deficit > shortfall && shortfall) {
    // The full BLAS set may be too large to admit. Keep normal mesh paging
    // and still make the scene tables fit. Admission rechecks actual credit.
    plan = plan_geometry_access(post_hit, candidate, shortfall, local, host,
                                retain_local, prefer_candidate);
  }
  if (!plan.placement.host_threshold && shortfall && shortfall <= host) {
    // The normal admission heuristic leaves small arrays local. If these
    // alone exceed the remaining heap, declining the entire plan would
    // put *all* the large arrays back on that heap. Relax the size floor
    // only for a real shortfall, never for optional BLAS credit alone.
    std::array<std::uint64_t, N + 1> sizes{};
    std::copy(post_hit.begin(), post_hit.end(), sizes.begin());
    sizes.back() = candidate;
    std::sort(sizes.begin(), sizes.end());
    std::uint64_t mapped = 0;
    for (auto i = sizes.size(); i > 0;) {
      const auto size = sizes[--i];
      if (!size || size > host - mapped) { break; }
      mapped += size;
      if (i && sizes[i - 1] == size) { continue; }
      if (mapped >= shortfall) {
        plan = {{size, mapped, bytes - mapped}, false};
        break;
      }
    }
    if (!plan.placement.host_threshold) {
      return plan_table_subset(post_hit, candidate, bytes, shortfall, target, host, prefer_candidate);
    }
  }
  // A feasible threshold can still spill the intersection table solely
  // because the other tables are small or tied. Only reconsider a spill
  // under actual pressure. The subset score keeps BLAS admission first.
  if (retain_local && prefer_candidate && shortfall && candidate <= local &&
      plan.placement.host_threshold && !plan.keep_candidate_local &&
      candidate >= plan.placement.host_threshold) {
    const auto alternative = plan_table_subset(post_hit, candidate, bytes, shortfall,
                                               target, host, true);
    if (alternative.keep_candidate_local) { return alternative; }
  }
  return plan;
}

// Device headroom here is net of the OS guard, the VT atlas, existing
// allocations and mandatory object arrays. No mapped buffer or queue is
// allocated until we have a consistent plan for the entire working set.
struct SceneMemoryBudget {
  std::uint64_t available{};
  std::uint64_t host{};
  std::uint64_t incoming_blas{};
  std::uint64_t cache_remaining{};
  std::uint64_t blas_deficit{};
  std::uint64_t local_limit{UINT64_MAX};
  std::uint64_t scene_reserve{}; // Includes the entire requested queue.
  std::uint32_t adaptive_frames{}; // Zero means an explicitly sized queue.
  std::uint64_t frame_bytes{wavefront_reserve_per_frame};
  // Transient bytes above the steady reserve. A soft preference only for
  // post-hit data when the initial OS budget is still provisional.
  std::uint64_t transient_headroom{};
};

struct SceneMemoryPlan {
  GeometryAccessPlan access;
  std::uint64_t local_allowance{};
  std::uint64_t scene_reserve{};
  std::uint32_t frames{};
};

template<std::size_t N>
[[nodiscard]] constexpr SceneMemoryPlan plan_scene_memory(
    const std::array<std::uint64_t, N> &post_hit, std::uint64_t candidate,
    const SceneMemoryBudget &b, bool retain_local, bool prefer_candidate) noexcept {
  const auto plan = [&](std::uint32_t frames, bool full) {
    const auto released =
        static_cast<std::uint64_t>(b.adaptive_frames - frames) * b.frame_bytes;
    const auto reserve = b.scene_reserve - std::min(b.scene_reserve, released);
    const auto room = b.available - std::min(b.available, reserve);
    const bool fits = full && b.incoming_blas <= room;
    const auto charge = fits ? b.incoming_blas : std::min(b.incoming_blas, b.cache_remaining);
    const auto local = std::min(b.local_limit, room - std::min(room, charge));
    auto access = plan_scene_access(post_hit, candidate, fits ? b.blas_deficit : 0u, local,
                                    b.host, retain_local, prefer_candidate);
    // The large-table threshold is a preference. A smaller table, or a
    // subset of tied arrays, can be the last bit of credit needed to avoid
    // streaming the entire BLAS set. Only pay for the search in that case.
    if (b.adaptive_frames && fits && access.placement.mapped_bytes < b.blas_deficit) {
      const auto total = access.placement.local_bytes + access.placement.mapped_bytes;
      const auto required = std::max(b.blas_deficit, total - std::min(total, local));
      if (required <= total && required <= b.host) {
        const auto extra = plan_table_subset(post_hit, candidate, total,
                                             required, required, b.host, prefer_candidate);
        if (extra.subset) { access = extra; }
      }
    }
    // Whole tables are indivisible. A small fluctuation in the initial
    // budget can otherwise keep a large optional table on device, then force
    // non-resident traversal once the actual queue and film are allocated.
    // Spend spare host credit on the peak only for an already split scene.
    // Never shrink the queue, displace intersection data or forfeit full
    // BLAS residency just to meet this soft preference.
    if (fits && b.incoming_blas && retain_local && b.transient_headroom &&
        access.placement.mapped_bytes &&
        access.placement.mapped_bytes < b.host && access.placement.local_bytes <= local) {
      const auto spare = room - charge;
      const auto peak_local = spare - std::min(spare, b.transient_headroom);
      const auto old_bytes = access.placement.local_bytes;
      if (old_bytes > peak_local &&
          old_bytes - peak_local <= b.host - access.placement.mapped_bytes) {
        const auto peak = plan_scene_access(post_hit, candidate, b.blas_deficit, peak_local,
                                            b.host, retain_local, prefer_candidate);
        const auto old_mask = access.mapped_tables(post_hit, candidate);
        const auto new_mask = peak.mapped_tables(post_hit, candidate);
        if (peak.placement.local_bytes <= peak_local &&
            peak.placement.mapped_bytes >= b.blas_deficit &&
            peak.placement.mapped_bytes <= b.host &&
            (new_mask & old_mask) == old_mask &&
            !((new_mask ^ old_mask) & (1ull << N))) {
          access = peak;
        }
      }
    }
    return SceneMemoryPlan{access, local, reserve, frames};
  };
  if (!b.adaptive_frames) { return plan(0u, true); }

  // Search largest first. Protect complete BLAS residency before increasing
  // parallelism. If it cannot be funded, keep the ordinary paging budget.
  // Keep a small working queue (96 MiB reserved) even under severe pressure.
  const auto floor = std::min(b.adaptive_frames, 1u << 15u);
  for (const bool full : {true, false}) {
    const auto needed = full ? b.blas_deficit : 0u;
    const auto charge = full ? b.incoming_blas : std::min(b.incoming_blas, b.cache_remaining);
    if (needed > b.host) { continue; }
    auto frames = b.adaptive_frames;
    for (;;) {
      const auto trial = plan(frames, full);
      const auto &tables = trial.access.placement;
      if (tables.local_bytes <= trial.local_allowance &&
          fits_resident_blas(needed, tables.mapped_bytes, charge,
                             b.available, trial.scene_reserve)) {
        return trial;
      }
      if (frames == floor) { break; }
      frames = std::max(floor, std::bit_floor(frames - 1u));
    }
  }
  // No feasible estimate. Minimize queue pressure and retain the existing
  // measured runtime checks for host credit and actual BLAS admission.
  return plan(floor, false);
}

// A single field ordering drives both accounting and upload. Field identity
// is the vector object, not its size or its data pointer (empty vectors can
// share a null pointer). No address survives a move of the scene image.
template<class Image, class Project>
[[nodiscard]] auto post_hit_tables(const Image &image, Project project) {
  const auto &a = image.attributes;
  return std::array{
      project(a.attribute_map), project(a.attributes_float), project(a.attributes_float2),
      project(a.attributes_float3), project(a.attributes_float4), project(a.attributes_uchar4),
      project(a.attributes_normal), project(a.tri_verts), project(a.points),
      project(image.triangle_vertex_indices), project(image.triangle_shaders),
      project(image.curves), project(image.volume_grids), project(image.volume_voxel_data)};
}

template<class Image>
[[nodiscard]] auto mapped_geometry_tables(const Image &image, std::uint64_t mask) {
  const auto tables = post_hit_tables(image, [](const auto &v) -> const void * { return &v; });
  const void *candidate = &image.attributes.curve_keys;
  return [tables, candidate, mask](const auto &source) noexcept {
    if (!mask) { return false; }
    const void *field = &source;
    if (field == candidate) { return (mask & (1ull << tables.size())) != 0; }
    const auto it = std::find(tables.begin(), tables.end(), field);
    return it != tables.end() && (mask & (1ull << (it - tables.begin())));
  };
}

} // namespace psycles::luisa_backend::detail
