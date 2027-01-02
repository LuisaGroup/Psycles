/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../../../sensors/film/grid.h"
#include "budget.h"
#include "../vram_residency_planner.h"
#include <optional>
#include <utility>

namespace psycles::render::detail {

// A fixed budget is the historical atlas + per-slot decode limit. In automatic
// mode these resources compete with other allocations on the same heap.
struct VtResidencyDemand {
  std::uint64_t full{};       // physical rows, including unused texels
  std::uint64_t minimum{};    // one complete simultaneous sampling set
  std::uint64_t world{};      // known accesses during importance-map construction
  std::uint64_t overhead{};   // tables, epochs and transfer rings, outside atlas
  std::uint64_t world_images{}; // temporary direct bindings for the world bake
  std::uint64_t world_upload{}; // bounded transfer scratch for those bindings
};

[[nodiscard]] inline VtResidencyDemand vt_residency_demand(
    std::span<const VtPoolDemand> pools, std::uint32_t simultaneous_pages,
    std::uint64_t overhead) noexcept {
  VtResidencyDemand d{};
  d.overhead = overhead;
  for (const auto &p : pools) {
    const auto n = std::min(p.pages,
                            std::max({1u, simultaneous_pages, p.simultaneous_pages}));
    d.full = saturating_add_u64(d.full, p.resident_bytes(p.pages));
    d.minimum = saturating_add_u64(d.minimum, p.resident_bytes(n));
    d.world = saturating_add_u64(d.world,
        p.resident_bytes(std::clamp(p.world_pages, n, p.pages)));
  }
  return d;
}

// Hold a bounded share for cold demand while admitting optional geometry. This
// is released before the final query; it is neither allocated nor charged twice.
[[nodiscard]] inline std::uint64_t vt_admission_reserve(
    const VtResidencyDemand &d, std::uint64_t room) noexcept {
  const auto allowance = saturating_sub_u64(room, d.overhead);
  const auto target = std::max(allowance / 16u, std::min(d.world, allowance / 8u));
  return saturating_add_u64(d.overhead, std::clamp(target, d.minimum, d.full));
}

struct VtResidencyPlan {
  std::uint64_t budget{};
  std::uint64_t headroom{};
  std::uint64_t remaining_peak{};
  std::uint64_t guard{};
  // Space for the atlas, metadata and film at the bake peak. At that
  // point the executor and its queues have not been allocated yet.
  std::uint64_t bake_window{UINT64_MAX};

  [[nodiscard]] std::uint64_t bake_limit(std::uint64_t film) const noexcept {
    return saturating_sub_u64(bake_window, film);
  }

  [[nodiscard]] std::uint64_t storage_limit(std::uint64_t film) const noexcept {
    return std::min(bake_limit(film), saturating_sub_u64(
        headroom, saturating_add_u64(remaining_peak, guard)));
  }
  const char *reason{"fixed"};
  bool automatic{};
  bool fits{true};
};

[[nodiscard]] inline VtResidencyPlan plan_vt_residency(
    const VtResidencyDemand &d, std::uint64_t explicit_bytes,
    const PlannerBudgetTelemetry &t, const StageLifetimeLedger &ledger) noexcept {
  VtResidencyPlan plan{};
  if (explicit_bytes) {
    plan.budget = explicit_bytes;
    return plan;
  }
  plan.automatic = true;
  const auto live = compute_steady_local_ceiling(t);
  // This boundary is after the TLAS build fence. Geometry, BLAS, TLAS,
  // descriptors already uploaded and any unreleased allocator blocks are
  // present in usage. Only future allocations belong on this side of it.
  plan.remaining_peak = saturating_add_u64(
      ledger.stage_d_steady_bytes(), ledger.stage_d_transient_scratch_bytes);
  const bool os_live = t.local_budget_bytes && t.local_usage_bytes && !t.stale;
  const bool runtime_live = t.runtime_free_bytes && !t.stale;
  const bool adapter_live = t.device_local_total_bytes && t.adapter_usage_bytes &&
                            !t.stale && !t.is_cpu;
  const bool cpu_live = t.is_cpu && t.system_available_bytes && !t.stale;
  if (!os_live && !runtime_live && !cpu_live && !adapter_live) {
    constexpr std::uint64_t fallback = 256ull << 20u;
    plan.budget = std::min(d.full, std::max(d.minimum, fallback));
    plan.reason = "missing_telemetry";
    return plan;
  }
  plan.headroom = live.live_headroom_bytes;
  if (t.is_cpu && (cpu_live || runtime_live)) {
    // Avoid promising all unified memory to device images on a host that
    // will also decode textures and keep host-side geometry.
    plan.headroom = std::min(t.system_available_bytes.value_or(UINT64_MAX),
                             t.runtime_free_bytes.value_or(UINT64_MAX)) / 4u;
  } else if (runtime_live) {
    const auto free = saturating_sub_u64(*t.runtime_free_bytes, live.safety_margin_bytes);
    plan.headroom = os_live || cpu_live ? std::min(plan.headroom, free) : free;
  }
  if (adapter_live) {
    // Both figures already include the renderer. Subtract neither the
    // process usage nor the other processes twice.
    const auto available = saturating_sub_u64(*t.device_local_total_bytes, *t.adapter_usage_bytes);
    const auto free = saturating_sub_u64(available, live.safety_margin_bytes);
    plan.headroom = os_live || runtime_live ? std::min(plan.headroom, free) : free;
  }
  // Keep an allocation band for late pipeline/driver allocations and changing
  // external pressure, in addition to the OS ceiling's safety margin.
  // Budget estimates exclude driver caches, alignment and memory in flight.
  // Reserve a tenth of capacity but consume at most a third of scarce room.
  plan.guard = std::min(plan.headroom / 3u,
      std::max(planner_hysteresis_band_bytes, t.device_local_total_bytes.value_or(0u) / 10u));
  if (d.world_images) {
    // The short-lived bake may use idle pipeline slack. Bound it separately
    // by the minimum observed free space, retaining a driver allocation band.
    // The steady ceiling, guard and queue reserve still apply at render time.
    auto free = t.runtime_free_bytes.value_or(UINT64_MAX);
    if (os_live) free = std::min(free, saturating_sub_u64(*t.local_budget_bytes, *t.local_usage_bytes));
    if (adapter_live) free = std::min(free, saturating_sub_u64(*t.device_local_total_bytes, *t.adapter_usage_bytes));
    if (cpu_live) free = std::min(free, *t.system_available_bytes);
    const auto images = saturating_add_u64(d.world_images, d.world_upload);
    const auto cdf = saturating_add_u64(ledger.stage_d_session_misc_bytes,
                                        ledger.stage_d_environment_scratch_bytes);
    const auto peak = saturating_add_u64(images, saturating_add_u64(ledger.stage_d_pass_bytes, cdf));
    // Raw free memory excludes neither the OS safety margin nor allocator
    // growth between the atlas decision and the first world image upload.
    const auto reserve = saturating_add_u64(live.safety_margin_bytes, planner_hysteresis_band_bytes);
    plan.bake_window = saturating_sub_u64(free, saturating_add_u64(peak, reserve));
  }
  const auto room = saturating_sub_u64(plan.storage_limit(ledger.stage_d_film_bytes), d.overhead);
  plan.budget = std::min(d.full, std::max(d.minimum, room));
  // The next admission check may still shrink the adaptive wavefront. Do
  // not turn an estimated peak into a hard failure if today's floor fits.
  plan.fits = saturating_add_u64(d.overhead, d.minimum) <=
              std::min(plan.headroom, plan.bake_limit(ledger.stage_d_film_bytes));
  plan.reason = !plan.fits ? "insufficient_headroom" :
                room >= d.full ? "all_pages" :
                room < d.minimum ? "sampling_floor" : "available_headroom";
  return plan;
}

// A desktop counter provider can be expensive to initialize. Avoid the
// extra survey when even the projected full texture set, tables and future
// allocations use less than half of the available process headroom.
[[nodiscard]] inline bool vt_needs_adapter_survey(
    const VtResidencyDemand &d, const PlannerBudgetTelemetry &t,
    const VtResidencyPlan &p) noexcept {
  if (!p.automatic || !d.full || !t.adapter_luid.value_or(0u) || t.is_cpu ||
      t.stale || !t.device_local_total_bytes.value_or(0u)) return false;
  const auto peak = std::max(p.remaining_peak, saturating_add_u64(d.world_images, d.world_upload));
  return saturating_add_u64(saturating_add_u64(d.full, d.overhead), peak)
         >= p.headroom / 2u;
}

// Page tables depend on virtual addresses. Epochs and metadata update
// rings depend on physical capacity only. Charging them for every virtual
// page can exhaust headroom on large, sparsely visited assets.
[[nodiscard]] inline std::uint64_t vt_slot_overhead(
    std::span<const VtPoolDemand> pools, std::span<const std::uint32_t> slots,
    std::uint64_t ring_size) noexcept {
  std::uint64_t total = 0;
  for (std::size_t i = 0; i < pools.size(); ++i) {
    // One epoch, two page updates, one epoch update, and per-word range updates.
    const auto updates = 3u + pools[i].metadata_bytes / sizeof(std::uint32_t);
    const auto bytes = sizeof(std::uint32_t) + ring_size * updates * 2u * sizeof(std::uint32_t);
    total = saturating_add_u64(total, slots[i] * bytes);
  }
  return total;
}

// The last host-only negotiation is after geometry admission and before
// creating any atlas, film or queue. Compare work rectangles including halo,
// reserve the actual allocation peaks, then leave all surplus to paging.
// Neither the film nor any live atlas changes size during sampling.
inline void plan_frame_residency(
    FrameResidency &frame, StageLifetimeLedger &ledger,
    const VtResidencyDemand &d, const VtResidencyPlan &live,
    std::span<const VtPoolDemand> pools, std::uint32_t simultaneous_pages,
    std::uint64_t ring_size) {
  if (!live.automatic || !live.headroom || !d.full ||
      (!frame.auto_tile && !frame.adaptive_frames)) return;

  constexpr std::uint32_t base_frames = 512u * 512u;
  constexpr std::uint64_t base_atlas = 2ull << 30u;
  constexpr std::uint64_t normal_tile_pixels = 2048ull * 1024u;
  const auto limit = frame.adaptive_frames;
  const auto floor = std::min(limit, base_frames);
  const auto fixed = saturating_sub_u64(live.remaining_peak,
      saturating_add_u64(ledger.stage_d_film_bytes,
                         limit ? ledger.stage_d_wavefront_steady_bytes : 0ull));
  const auto room = saturating_sub_u64(live.headroom,
      saturating_add_u64(fixed, saturating_add_u64(d.overhead, live.guard)));
  auto grid = frame.grid;
  auto best_grid = grid;
  auto best_frames = floor;
  auto best_film = ledger.stage_d_film_bytes;
  std::uint64_t best_room = 0u;
  bool found = false;

  // Grow the queue and its target working set together. A small pool gives
  // back all unused credit. A fixed queue has already been reserved in fixed.
  // Never override an earlier decision to protect resident acceleration.
  for (auto frames = limit;; frames = std::max(floor, std::bit_floor(frames - 1u))) {
    const auto target = std::min(d.full, std::max({
        d.world, base_atlas, std::uint64_t{frames} * (base_atlas / base_frames)}));
    const auto split = vt_plan_pools({pools.begin(), pools.end()}, target, simultaneous_pages);
    const auto overhead = vt_slot_overhead(pools, split.slots, ring_size);
    const auto render = saturating_sub_u64(room,
        saturating_add_u64(std::uint64_t{frames} * frame.frame_bytes, overhead));
    const auto bake = saturating_sub_u64(live.bake_window,
                                         saturating_add_u64(d.overhead, overhead));
    const auto available = std::min(render, bake);
    grid = frame.grid;
    for (;;) {
      const auto film = grid.tiled() && frame.auto_tile
          ? frame.film_bytes(grid.pixels()) : ledger.stage_d_film_bytes;
      const auto free = saturating_sub_u64(available, film);
      // A small gap between virtual demand and residency alone is not
      // evidence of thrashing. Prefer a larger window inside this band.
      const auto tolerance = (target - std::min(target, d.minimum)) / 8u;
      const auto enough = free >= target - tolerance;
      if (enough || ((frames == floor || bake <= render) &&
                     free > saturating_add_u64(best_room, best_room / 8u))) {
        best_grid = grid;
        best_film = film;
        best_frames = frames;
        best_room = free;
      }
      if (enough) { found = true; break; }
      if (!frame.auto_tile || !frame.film_bytes) break;
      const auto work = grid.tile(0).work;
      // Avoid trading dispatch and halo work for the last few MiB, except
      // when even the minimum simultaneous sampling set is at risk.
      if (grid.pixels() <= (free < d.minimum ? base_frames : normal_tile_pixels)) break;
      const auto old_pixels = grid.pixels();
      if (work.width >= work.height) grid.columns *= 2u;
      else grid.rows *= 2u;
      if (grid.pixels() >= old_pixels) break;
    }
    // Shrinking a queue that does not exist during baking cannot raise this limit.
    if (found || frames == floor || bake <= render) break;
  }
  frame.grid = best_grid;
  frame.adaptive_frames = best_frames;
  ledger.stage_d_film_bytes = best_film;
  if (limit) {
    ledger.stage_d_wavefront_steady_bytes = std::uint64_t{best_frames} * frame.frame_bytes;
  }
}

// The host LRU retains decoded sources, whereas the device atlas holds
// sampled pages. A miss in a PNG or JPEG can require decoding the entire
// source again even with no device eviction. Expand only to retain the
// complete regular set when it fits. Leave room for parallel decode scratch,
// host film outputs and changes in system commit. Never use zero as a cap:
// it means the caller explicitly requested eager decoding.
[[nodiscard]] constexpr std::uint64_t plan_vt_host_cache(
    std::uint64_t requested, std::uint64_t regular_bytes,
    std::optional<std::uint64_t> available, std::uint64_t future_peak) noexcept {
  if (requested != UINT64_MAX) return requested;
  constexpr std::uint64_t fallback = 6ull << 30u;
  if (!available) return fallback;
  const auto room = std::max<std::uint64_t>(
      1u, saturating_sub_u64(*available, future_peak) / 4u);
  if (regular_bytes > fallback && regular_bytes <= room) return regular_bytes;
  return std::min(fallback, room);
}

struct VtStoragePlan {
  VtResidencyPlan residency;
  VtPoolPlan allocation;
  std::uint64_t overhead{};
};

[[nodiscard]] inline VtStoragePlan plan_vt_storage(
    const std::vector<VtPoolDemand> &pools, std::uint32_t simultaneous_pages,
    std::uint64_t ring_size, const VtResidencyDemand &d, std::uint64_t explicit_bytes,
    const PlannerBudgetTelemetry &t, const StageLifetimeLedger &ledger) {
  auto decision = plan_vt_residency(d, explicit_bytes, t, ledger);
  auto allocation = vt_plan_pools(pools, decision.budget, simultaneous_pages);
  const auto overhead = [&] {
    return saturating_add_u64(d.overhead, vt_slot_overhead(pools, allocation.slots, ring_size));
  };
  if (!decision.automatic || !decision.headroom || !decision.fits) {
    const auto extra = overhead();
    return {decision, std::move(allocation), extra};
  }

  // The actual format split can change at row and pool completion boundaries.
  // Negotiate on the host only. Each correction strictly decreases the cap;
  // in the unlikely case of an unstable split, use a conservative upper bound.
  const auto available = decision.storage_limit(ledger.stage_d_film_bytes);
  for (unsigned i = 0; allocation.resident_bytes > d.minimum &&
       saturating_add_u64(allocation.resident_bytes, overhead()) > available; ++i) {
    auto extra = overhead();
    if (i == 4u) {
      std::uint64_t worst = 0;
      for (const auto &p : pools) {
        const auto words = 3u + p.metadata_bytes / sizeof(std::uint32_t);
        const auto bytes = sizeof(std::uint32_t) + ring_size * words * 2u * sizeof(std::uint32_t);
        worst = std::max(worst, (available / std::max(1u, p.tile_bytes)) * bytes);
      }
      extra = saturating_add_u64(d.overhead, worst);
    }
    decision.budget = std::max(d.minimum, saturating_sub_u64(available, extra));
    decision.reason = decision.budget == d.minimum ? "sampling_floor" : "available_headroom";
    allocation = vt_plan_pools(pools, decision.budget, simultaneous_pages);
  }
  const auto extra = overhead();
  decision.fits = saturating_add_u64(allocation.resident_bytes, extra) <=
                  std::min(decision.headroom, decision.bake_limit(ledger.stage_d_film_bytes));
  if (!decision.fits) decision.reason = "insufficient_headroom";
  return {decision, std::move(allocation), extra};
}

}// namespace psycles::render::detail
