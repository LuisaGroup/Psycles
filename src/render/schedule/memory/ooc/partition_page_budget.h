#pragma once

#include "partition_page_lifetimes.h"

#include <luisa/core/logging.h>
#include <luisa/runtime/device.h>
#include <algorithm>
#include <cstdint>
#include <optional>

#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/aabb.h>

namespace psycles::render::detail {

struct PartitionPageBudget {
  std::uint32_t banks{}, slots{};
  bool allow_update{};
  std::uint64_t coarse_bytes{}, reserved_bytes{}, fixed_bytes{}, scratch_bytes{}, upload_bytes{};
};

inline constexpr std::uint64_t partition_memory_margin = 512ull << 20u;

// The mandatory local bindings remain live while each bank is built. A
// zero allowance still permits host placement. No value means the required
// allocations alone would exceed the original budget or live local memory.
[[nodiscard]] constexpr std::optional<std::uint64_t> partition_local_headroom(
    const PartitionPageBudget &plan, std::uint64_t available,
    std::uint64_t persistent, std::uint64_t temporary) noexcept {
  if (plan.reserved_bytes > plan.coarse_bytes ||
      persistent > plan.coarse_bytes - plan.reserved_bytes) { return {}; }
  for (auto cost : {partition_memory_margin, plan.reserved_bytes, persistent, temporary}) {
    if (cost > available) { return {}; }
    available -= cost;
  }
  return std::min(available, plan.coarse_bytes - plan.reserved_bytes - persistent);
}

// Each extra bank adds another traversal target. Try every count in order
// because the per-bank size limit and the aggregate budget pull in opposite directions.
[[nodiscard]] constexpr PartitionPageBudget first_fitting_host_plan(
    std::uint32_t banks, std::uint32_t cells, auto &&candidate) {
  const auto limit = std::min(cells, 16u);
  for (auto n = std::min(banks, limit); n && n <= limit; ++n) {
    if (auto plan = candidate(n); plan.banks) { return plan; }
  }
  return {};
}

// Keep local allocations bounded by the original coarse-page configuration.
// When dynamic build sizes are unavailable, count only the known coarse
// descriptor and identity bytes as credit for new persistent data. Temporary
// static allocations are checked against live device headroom separately.
[[nodiscard]] inline PartitionPageBudget plan_partition_pages(
    const luisa::compute::Device &device, std::uint32_t coarse_cells,
    std::uint32_t coarse_records, std::uint32_t banks,
    std::uint32_t cells, std::uint32_t page_records, bool measure_page_lifetimes, bool merge_live_demand,
    bool request_host, auto &&admit_host) {
  const bool known = luisa::compute::Accel::query_dynamic_sizes(device, 1u, false, false, false).storage_bytes != 0u;
  if (!known && !request_host) { return {}; }
  const auto align = [](std::uint64_t n, std::uint64_t a) { return (n + a - 1) / a * a; };
  const auto footprint = [&](std::uint32_t page_count, std::uint32_t records,
                             std::uint32_t physical, std::uint32_t logical, bool update,
                             bool mapped = false) {
    PartitionPageBudget plan{physical, logical, update};
    // Mapping, residency and demand are always present. Tracking waits
    // across continuation boundaries adds one word per page.
    const auto words = merge_live_demand ? 4u : 3u;
    plan.fixed_bytes = (sizeof(luisa::compute::AABB) + words * sizeof(std::uint32_t)) *
                           std::uint64_t{page_count} + sizeof(std::uint32_t) * std::uint64_t{logical};
    // Mapped TLAS use one tiny traversal binding per bank and a local
    // (bank, first, count, reserved) lookup per page. Account nonlocal AS,
    // build inputs, scratch and hit records separately in the runtime.
    if (mapped) { plan.fixed_bytes += std::uint64_t{page_count} * 16u; }
    if (measure_page_lifetimes) {
      // The old 256-shard page counters are already common to both arms.
      plan.fixed_bytes += PartitionPageLifetimes::extra_device_bytes(logical);
    }
    plan.upload_bytes = plan.fixed_bytes;
    const auto include_as = [&](std::uint32_t count, bool bottom, bool trace, bool update) {
      if (!known) { return; }
      const auto s = luisa::compute::Accel::query_dynamic_sizes(device, count, bottom, trace, update);
      LUISA_ASSERT(s.storage_bytes, "Missing dynamic acceleration structure size.");
      plan.fixed_bytes += bottom ? align(s.storage_bytes, 65536) : s.storage_bytes;
      plan.scratch_bytes += align(std::max(s.build_scratch_bytes, s.update_scratch_bytes), 256) + 256;
    };
    include_as(page_count, true, true, false);
    include_as(1u, false, true, false);
    plan.fixed_bytes += 65536; // Native instance buffer of the single proxy TLAS.
    plan.upload_bytes += 64;
    for (std::uint32_t bank = 0; bank < physical; ++bank) {
      const auto ranges = (logical - 1 - bank) / physical + 1;
      const auto count64 = mapped ? std::uint64_t{1} : std::uint64_t{records} * ranges;
      // Packed update indices have a 24-bit range.
      if (count64 > (1ull << 24)) {
        plan.reserved_bytes = UINT64_MAX;
        return plan;
      }
      const auto count = static_cast<std::uint32_t>(count64);
      include_as(count, false, false, update);
      plan.fixed_bytes += align(std::uint64_t{count} * 64u, 65536);
      const auto identities = std::uint64_t{count} * 2 * sizeof(std::uint32_t);
      plan.fixed_bytes += identities;
      plan.upload_bytes += std::uint64_t{count} * 64 + identities;
    }
    plan.reserved_bytes = plan.fixed_bytes + plan.scratch_bytes + plan.upload_bytes;
    return plan;
  };
  const auto baseline = footprint(coarse_cells, coarse_records, banks, banks, false);
  LUISA_ASSERT(baseline.reserved_bytes != UINT64_MAX, "Coarse bank exceeds native TLAS instance index range.");
  const auto max_slots = static_cast<std::uint32_t>(std::min<std::uint64_t>(
      cells, std::uint64_t{banks} * coarse_records / page_records));
  PartitionPageBudget best{};
  if (request_host) {
    // Test the actual page boundaries and native sizes for each layout.
    // An oversized bank or transient can fit after adding another bank.
    return first_fitting_host_plan(banks, cells, [&](std::uint32_t n) -> PartitionPageBudget {
      auto p = footprint(cells, page_records, n, cells, false, true);
      if (p.reserved_bytes <= baseline.reserved_bytes && p.fixed_bytes <= baseline.fixed_bytes &&
          p.scratch_bytes <= baseline.scratch_bytes && p.upload_bytes <= baseline.upload_bytes) {
        p.coarse_bytes = baseline.reserved_bytes;
        if (admit_host(p)) { return p; }
      }
      return {};
    });
  }
  // Preserve the original bank count so an accepted page visits the same
  // sized hardware structure. Tiny fixtures can require fewer physical banks
  // simply to pay for the extra proxy bounds and mappings.
  for (std::uint32_t physical = std::min(banks, max_slots); physical; --physical) {
    for (const bool update : {false, true}) {
      std::uint32_t lo = physical, hi = max_slots;
      while (lo <= hi) {
        const auto mid = lo + (hi - lo) / 2;
        auto p = footprint(cells, page_records, physical, mid, update);
        if (p.reserved_bytes <= baseline.reserved_bytes &&
            p.fixed_bytes <= baseline.fixed_bytes && p.scratch_bytes <= baseline.scratch_bytes &&
            p.upload_bytes <= baseline.upload_bytes) {
          if (p.slots >= best.slots) {
            best = p;
          }
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
    }
    if (best.slots) { break; }
  }
  if (!best.slots) { return {}; }
  best.coarse_bytes = baseline.reserved_bytes;
  return best;
}

} // namespace psycles::render::detail
