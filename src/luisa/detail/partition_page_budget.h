#pragma once

#include "partition_page_lifetimes.h"

#include <luisa/core/logging.h>
#include <luisa/runtime/device.h>
#include <algorithm>
#include <cstdint>

#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/aabb.h>

namespace psycles::luisa_backend::detail {

struct PartitionPageBudget {
  std::uint32_t banks{}, slots{};
  bool allow_update{};
  std::uint64_t coarse_bytes{}, reserved_bytes{}, fixed_bytes{}, scratch_bytes{}, upload_bytes{};
};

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
    std::uint32_t cells, std::uint32_t page_records, bool measure_page_lifetimes = false,
    std::uint64_t host_records = 0) {
  const bool known = luisa::compute::Accel::query_dynamic_sizes(device, 1u, false, false, false).storage_bytes != 0u;
  if (!known && !host_records) { return {}; }
  const auto align = [](std::uint64_t n, std::uint64_t a) { return (n + a - 1) / a * a; };
  const auto footprint = [&](std::uint32_t page_count, std::uint32_t records,
                             std::uint32_t physical, std::uint32_t logical, bool update,
                             bool mapped = false) {
    PartitionPageBudget plan{physical, logical, update};
    // One proxy AABB per page; mapping, residency and two demand words per page.
    plan.fixed_bytes = (sizeof(luisa::compute::AABB) + 4 * sizeof(std::uint32_t)) *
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
  if (host_records) {
    // Limit individual nonlocal structures and hit tables. Additional
    // banks change only the storage grouping, never the page directory.
    return first_fitting_host_plan(banks, cells, [&](std::uint32_t n) -> PartitionPageBudget {
      const auto largest = (host_records + n - 1u) / n + page_records;
      if (largest > (1ull << 22u)) { return {}; }
      const auto bytes = luisa::compute::Accel::query_static_sizes(device, static_cast<std::uint32_t>(largest));
      if (!bytes.host_bytes || bytes.host_bytes > (2ull << 30u) ||
          bytes.temporary_local_bytes > (1ull << 30u)) { return {}; }
      auto p = footprint(cells, page_records, n, cells, false, true);
      if (p.reserved_bytes <= baseline.reserved_bytes && p.fixed_bytes <= baseline.fixed_bytes &&
          p.scratch_bytes <= baseline.scratch_bytes && p.upload_bytes <= baseline.upload_bytes) {
        p.coarse_bytes = baseline.reserved_bytes;
        return p;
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

} // namespace psycles::luisa_backend::detail
