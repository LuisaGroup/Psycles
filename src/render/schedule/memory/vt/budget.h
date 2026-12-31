#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace psycles::render::detail {

// All full atlases have the maximum number of columns. For a single
// atlas use the smallest power of two covering the side of a square.
[[nodiscard]] constexpr std::uint32_t vt_atlas_columns(
    std::uint32_t slots, std::uint32_t axis_limit) noexcept {
  if (!slots) return 1;
  const auto exponent = (std::bit_width(slots - 1u) + 1u) / 2u;
  return std::min(1u << exponent, axis_limit);
}

// Ptex needs an exact normalized translation in both axes. A final group
// of e.g. 11 rows can use 8 + 2 + 1 rows without allocating another texel.
// The column count is already a power of two. Non-Ptex pools keep a single
// rectangular tail. Both layouts have the same resident byte quote.
struct VtAtlasLayout {
  struct Address {
    std::uint32_t atlas, x, y;
  };

  std::uint32_t columns{1u};
  std::uint32_t full{};
  std::uint32_t tail{};
  bool split{};

  [[nodiscard]] static constexpr VtAtlasLayout make(
      std::uint32_t slots, std::uint32_t axis_limit, bool ptex) noexcept {
    const auto width = vt_atlas_columns(slots, axis_limit);
    const auto rows = slots / width + (slots % width != 0u);
    const auto last = rows % width;
    return {width, rows / width, last, ptex && last && !std::has_single_bit(last)};
  }

  [[nodiscard]] constexpr std::uint32_t count() const noexcept {
    return full + (split ? std::popcount(tail) : (tail != 0u));
  }

  [[nodiscard]] constexpr std::uint32_t height(std::uint32_t atlas) const noexcept {
    if (atlas < full) { return columns; }
    auto rows = tail;
    if (!split) { return rows; }
    for (auto i = full; i < atlas; ++i) { rows -= std::bit_floor(rows); }
    return std::bit_floor(rows);
  }

  [[nodiscard]] constexpr Address address(std::uint32_t slot) const noexcept {
    const auto row = slot / columns;
    Address p{row / columns, slot % columns, row % columns};
    if (split && p.atlas == full) {
      // The highest differing bit selects a band. Higher set bits count
      // complete bands before this row. Lower bits give its local index.
      const auto mask = std::bit_floor(p.y ^ tail) - 1u;
      p.atlas += std::popcount(p.y & ~mask);
      p.y &= mask;
    }
    return p;
  }
};

struct VtPoolDemand {
  std::uint32_t pages;
  std::uint32_t tile_bytes;
  std::uint32_t metadata_bytes;
  std::uint32_t axis_limit;
  std::uint32_t minimum;
  std::uint32_t world_pages{};
  std::uint32_t simultaneous_pages{};

  [[nodiscard]] constexpr std::uint64_t resident_bytes(std::uint32_t slots) const noexcept {
    const auto columns = vt_atlas_columns(slots, axis_limit);
    const auto rows = (std::uint64_t{slots} + columns - 1u) / columns;
    return rows * columns * tile_bytes + std::uint64_t{slots} * metadata_bytes;
  }

  [[nodiscard]] constexpr std::uint32_t fitting_slots(
      std::uint32_t lo, std::uint32_t hi, std::uint64_t target) const noexcept {
    while (lo < hi) {
      const auto mid = hi - (hi - lo) / 2u;
      if (resident_bytes(mid) <= target) lo = mid;
      else hi = mid - 1u;
    }
    return lo;
  }
};

enum class VtCompletion { nearby, world };

// A pool that fits its entire range never has to evict. Use a bounded part
// of the proportional allocation to cross this threshold for pools already
// at least halfway there. Under pressure retain both the normal minimum
// and at least seven eighths of donor slots for nearby completions.
// A second pass may use surplus above each donor's fair share for an
// oversized world footprint, retaining at least half its previous slots.
inline void vt_complete_pools(std::span<const VtPoolDemand> pools,
                              std::span<std::uint32_t> slots,
                              std::uint64_t budget,
                              VtCompletion goal = VtCompletion::nearby) {
  if (pools.size() < 2u || slots.size() != pools.size()) return;
  struct Change {
    std::size_t index;
    std::uint64_t bytes;
    std::uint32_t limit;
    std::uint64_t foregone{};
  };
  std::vector<Change> requests, donors;
  std::uint64_t used = 0;
  std::uint64_t reclaimable = 0;
  for (std::size_t i = 0; i < pools.size(); ++i) {
    const auto &pool = pools[i];
    const auto n = slots[i];
    const auto bytes = pool.resident_bytes(n);
    used += bytes;
    if (!n || n >= pool.pages) continue;
    const auto fair = budget / pools.size();
    const bool world = goal == VtCompletion::world;
    // An environment can be sampled across the sphere even in one film tile.
    // In a dedicated pool every extra slot serves that footprint. Let it
    // reach a row-aligned fair share even when the full pyramid cannot fit.
    // In a mixed pool, only completing the format guarantees world coverage.
    const auto target = world && pool.world_pages == pool.pages
                            ? pool.fitting_slots(0u, pool.pages, fair)
                            : pool.pages;
    const auto cost = pool.resident_bytes(target);
    const bool request = world ? (n < std::min(target, pool.world_pages) && cost <= fair)
                               : (std::uint64_t{n} * 2u >= pool.pages);
    if (request) {
      requests.push_back({i, cost - bytes, target});
      if (world || bytes <= fair) continue;
    }
    // Even a nearly resident pool can have a large surplus. Let it
    // contribute only above its fair share and preserve any world pages
    // already covered. A pool must never finance its own completion.
    const auto keep = std::max({pool.minimum, (world || request) ? pool.world_pages : 0u,
        world ? n - n / 2u : n - n / 8u,
        (world || request) ? pool.fitting_slots(0u, n, fair) : 0u});
    if (keep >= n) continue;
    const auto slack = bytes - pool.resident_bytes(keep);
    if (!slack) continue;
    if (request) requests.back().foregone = slack;
    donors.push_back({i, slack, keep});
    reclaimable += slack;
  }
  if (requests.empty() || used - reclaimable > budget) return;
  // Fund the most requests with the available bytes. Use stable ordering
  // for equally sized formats and avoid touching a donor unnecessarily.
  std::stable_sort(requests.begin(), requests.end(),
                   [](auto a, auto b) {
                     return a.bytes + a.foregone < b.bytes + b.foregone;
                   });
  bool completed = false;
  for (auto request : requests) {
    if (request.bytes + request.foregone > budget - (used - reclaimable)) break;
    reclaimable -= request.foregone;
    slots[request.index] = request.limit;
    used += request.bytes;
    completed = true;
  }
  if (!completed || used <= budget) return;
  std::stable_sort(donors.begin(), donors.end(),
                   [](auto a, auto b) { return a.bytes > b.bytes; });
  for (auto donor : donors) {
    if (used <= budget) break;
    const auto &pool = pools[donor.index];
    auto &capacity = slots[donor.index];
    if (capacity == pool.pages) continue;
    const auto before = pool.resident_bytes(capacity);
    const auto target = before - std::min(donor.bytes, used - budget);
    capacity = pool.fitting_slots(donor.limit, capacity, target);
    used -= before - pool.resident_bytes(capacity);
  }
}

// Keep the exact same row geometry as the image allocator. Reserve the
// dual-mip working set even for an infeasible user budget and report its
// true cost. A useful but optional share of each format comes next.
struct VtPoolPlan {
  std::vector<std::uint32_t> slots;
  std::uint64_t resident_bytes{};
  std::uint64_t minimum_bytes{};
};

[[nodiscard]] inline VtPoolPlan vt_plan_pools(
    std::vector<VtPoolDemand> pools, std::uint64_t budget,
    std::uint32_t simultaneous_pages) {
  VtPoolPlan plan;
  if (pools.empty()) return plan;
  auto &slots = plan.slots;
  slots.reserve(pools.size());
  const auto required = [&](const VtPoolDemand &pool) {
    return std::min(pool.pages,
                    std::max({simultaneous_pages, pool.simultaneous_pages, 1u}));
  };
  const auto slot_bytes = [](const VtPoolDemand &pool) {
    return std::uint64_t{pool.tile_bytes} + pool.metadata_bytes;
  };
  const auto share = budget / (4u * pools.size());
  std::uint64_t floor = 0, demand = 0;
  for (auto &pool : pools) {
    const auto bytes = slot_bytes(pool);
    const auto min_slots = required(pool);
    plan.minimum_bytes += pool.resident_bytes(min_slots);
    auto allowance = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        2048u, share / std::max<std::uint64_t>(1u, bytes)));
    pool.minimum = std::min(pool.pages, std::max(min_slots, allowance));
    floor += pool.minimum * bytes;
    demand += pool.pages * bytes;
    slots.push_back(min_slots);
  }
  if (plan.minimum_bytes >= budget) {
    plan.resident_bytes = plan.minimum_bytes;
    return plan;
  }
  if (floor > budget) {
    floor = 0;
    for (auto &pool : pools) {
      pool.minimum = required(pool);
      floor += pool.minimum * slot_bytes(pool);
    }
  }

  // Compute the proportional quotas in payload bytes first. Preserve the
  // threshold for completing a small pool before accounting for partial rows.
  for (std::size_t i = 0; i < pools.size(); ++i) {
    const auto &pool = pools[i];
    if (demand <= budget || pool.pages == pool.minimum) {
      slots[i] = pool.pages;
      continue;
    }
    const auto bytes = slot_bytes(pool);
    const double ratio = static_cast<double>((pool.pages - pool.minimum) * bytes) /
                         static_cast<double>(demand - floor);
    const auto extra = static_cast<std::uint64_t>(static_cast<double>(budget - floor) * ratio);
    slots[i] = pool.minimum + static_cast<std::uint32_t>(
        std::min<std::uint64_t>(pool.pages - pool.minimum, extra / bytes));
  }
  vt_complete_pools(pools, slots, budget);
  if (std::any_of(pools.begin(), pools.end(), [](const auto &p) { return p.world_pages; })) {
    vt_complete_pools(pools, slots, budget, VtCompletion::world);
  }
  for (std::size_t i = 0; i < pools.size(); ++i) {
    plan.resident_bytes += pools[i].resident_bytes(slots[i]);
  }
  if (plan.resident_bytes <= budget) return plan;

  // A partial atlas row can push even a single-format cache over budget.
  // First trim the largest nonresident pool. Only touch fully resident
  // formats or their proportional floor when there is no other choice.
  struct Trim {
    std::size_t index;
    std::uint64_t available;
    std::uint32_t keep;
    bool complete;
  };
  std::vector<Trim> trim;
  for (const bool protect_floor : {true, false}) {
    trim.clear();
    for (std::size_t i = 0; i < pools.size(); ++i) {
      const auto &pool = pools[i];
      const auto keep = protect_floor ? pool.minimum : required(pool);
      const auto available = pool.resident_bytes(slots[i]) - pool.resident_bytes(keep);
      if (available) trim.push_back({i, available, keep, slots[i] == pool.pages});
    }
    std::stable_sort(trim.begin(), trim.end(), [](auto a, auto b) {
      if (a.complete != b.complete) return !a.complete;
      return a.available > b.available;
    });
    for (const auto &t : trim) {
      const auto &pool = pools[t.index];
      auto &capacity = slots[t.index];
      const auto before = pool.resident_bytes(capacity);
      const auto target = before - std::min(t.available, plan.resident_bytes - budget);
      capacity = pool.fitting_slots(t.keep, capacity, target);
      plan.resident_bytes -= before - pool.resident_bytes(capacity);
      if (plan.resident_bytes <= budget) return plan;
    }
  }
  return plan;
}

} // namespace psycles::render::detail
