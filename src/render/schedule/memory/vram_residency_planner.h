/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/core/render_memory.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace psycles::render::detail {

[[nodiscard]] constexpr std::uint64_t saturating_add_u64(std::uint64_t a,
                                                         std::uint64_t b) noexcept {
  return (b > (std::numeric_limits<std::uint64_t>::max)() - a)
             ? (std::numeric_limits<std::uint64_t>::max)()
             : (a + b);
}

[[nodiscard]] constexpr std::uint64_t saturating_sub_u64(std::uint64_t a,
                                                         std::uint64_t b) noexcept {
  return a > b ? (a - b) : 0ull;
}

inline constexpr std::uint64_t kMinNonReplayHostSafetyReserveBytes =
    4ull << 30u;

struct NonReplayMemoryTelemetry {
  std::optional<std::uint64_t> total_bytes{};
  std::optional<std::uint64_t> free_bytes{};
  std::optional<std::uint64_t> nonlocal_free_bytes{};
  std::optional<std::uint64_t> local_budget_bytes{};
  std::optional<std::uint64_t> local_usage_bytes{};
  std::optional<std::uint64_t> nonlocal_budget_bytes{};
  std::optional<std::uint64_t> nonlocal_usage_bytes{};
  std::optional<std::uint64_t> system_available_bytes{};
  std::optional<std::uint64_t> discrete_host_mapping{};
};

struct NonReplayMemoryLimits {
  std::optional<std::uint64_t> local_available_bytes{};
  std::optional<std::uint64_t> host_available_bytes{};
  std::optional<std::uint64_t> local_usage_bytes{};
  std::optional<std::uint64_t> local_budget_bytes{};
};

[[nodiscard]] constexpr NonReplayMemoryLimits
resolve_non_replay_memory_limits(const NonReplayMemoryTelemetry &t) noexcept {
  NonReplayMemoryLimits out{};
  const auto tighten = [](std::optional<std::uint64_t> &slot,
                          std::uint64_t cap) noexcept {
    slot = slot.has_value() ? std::min(*slot, cap)
                            : std::optional<std::uint64_t>{cap};
  };

  out.local_usage_bytes = t.local_usage_bytes;
  if (t.local_budget_bytes.has_value()) {
    const std::uint64_t eff_budget =
        t.total_bytes.has_value()
            ? std::min(*t.local_budget_bytes, *t.total_bytes)
            : *t.local_budget_bytes;
    out.local_budget_bytes = eff_budget;
    const std::uint64_t budget_headroom =
        t.local_usage_bytes.has_value()
            ? saturating_sub_u64(eff_budget, *t.local_usage_bytes)
            : eff_budget;
    tighten(out.local_available_bytes, budget_headroom);
  }
  if (t.total_bytes.has_value()) {
    const std::uint64_t total_headroom =
        t.local_usage_bytes.has_value()
            ? saturating_sub_u64(*t.total_bytes, *t.local_usage_bytes)
            : *t.total_bytes;
    tighten(out.local_available_bytes, total_headroom);
  }
  if (t.free_bytes.has_value()) {
    tighten(out.local_available_bytes, *t.free_bytes);
  }

  if (t.system_available_bytes.has_value()) {
    tighten(out.host_available_bytes, *t.system_available_bytes);
  }
  // Discrete GPUs expose an independent non-local host-visible heap; UMA
  // adapters report discrete_host_mapping=0 with no separate non-local pool.
  const bool allow_nonlocal = !t.discrete_host_mapping.has_value() ||
                              *t.discrete_host_mapping != 0ull;
  if (allow_nonlocal) {
    if (t.nonlocal_free_bytes.has_value()) {
      tighten(out.host_available_bytes, *t.nonlocal_free_bytes);
    }
    if (t.nonlocal_budget_bytes.has_value()) {
      const std::uint64_t nl_headroom =
          t.nonlocal_usage_bytes.has_value()
              ? saturating_sub_u64(*t.nonlocal_budget_bytes,
                                   *t.nonlocal_usage_bytes)
              : *t.nonlocal_budget_bytes;
      tighten(out.host_available_bytes, nl_headroom);
    }
  }
  return out;
}

[[nodiscard]] constexpr bool exceeds_non_replay_eager_memory_budget(
    std::uint64_t need_vt_bytes,
    std::uint64_t need_ooc_bytes,
    const NonReplayMemoryLimits &limits) noexcept {
  const std::uint64_t total_device_need =
      saturating_add_u64(need_vt_bytes, need_ooc_bytes);
  if (total_device_need == 0ull) {
    return false;
  }
  if (limits.local_available_bytes.has_value() &&
      total_device_need > *limits.local_available_bytes) {
    return true;
  }
  if (limits.host_available_bytes.has_value()) {
    if (*limits.host_available_bytes == 0ull) {
      return true;
    }
    if (need_vt_bytes > 0ull &&
        saturating_add_u64(need_vt_bytes,
                           kMinNonReplayHostSafetyReserveBytes) >
            *limits.host_available_bytes) {
      return true;
    }
  }
  return false;
}

/// Below this threshold, explicit OOC budgets are treated as intentional
/// test/tight explicit budgets and are never relaxed upward or overridden.
inline constexpr std::uint64_t planner_synthetic_budget_threshold_bytes =
    128ull << 20u;

/// Conservative fallback film reserve when full_extent is unknown at compile
/// time (for example, delayed resolution or --next-camera).
inline constexpr std::uint64_t planner_unknown_film_fallback_bytes =
    512ull << 20u;

/// Hysteresis band governing safe-point OOC trim/reclaim decisions so small
/// OS budget jitter does not trigger oscillation. The enter threshold sits directly
/// at `steady_local_ceiling_bytes` (which already includes `safety_margin_bytes`).
inline constexpr std::uint64_t planner_hysteresis_band_bytes =
    256ull << 20u;
inline constexpr std::uint64_t planner_reclaim_enter_margin_bytes = 0ull;
inline constexpr std::uint64_t planner_reclaim_exit_margin_bytes =
    planner_hysteresis_band_bytes;

enum class BudgetHealth : std::uint8_t {
  healthy_live,
  pre_clamp_guarded,
  conservative_fallback,
  zero_budget_emergency,
};

[[nodiscard]] constexpr const char *budget_health_name(BudgetHealth h) noexcept {
  switch (h) {
    case BudgetHealth::healthy_live: return "healthy_live";
    case BudgetHealth::pre_clamp_guarded: return "pre_clamp_guarded";
    case BudgetHealth::conservative_fallback: return "conservative_fallback";
    case BudgetHealth::zero_budget_emergency: return "zero_budget_emergency";
  }
  return "unknown";
}

struct PlannerBudgetTelemetry {
  std::optional<std::uint64_t> device_local_total_bytes{};
  std::optional<std::uint64_t> local_budget_bytes{};
  std::optional<std::uint64_t> local_usage_bytes{};
  std::optional<std::uint64_t> peak_local_budget_bytes{};
  std::optional<std::uint64_t> system_available_bytes{};
  std::optional<std::uint64_t> explicit_ooc_budget_bytes{};
  bool is_cpu{false};
  bool stale{false};
  bool allow_headroom_expansion{true};
  std::optional<std::uint64_t> runtime_free_bytes{};
  std::optional<std::uint64_t> adapter_luid{};
  std::optional<std::uint64_t> adapter_usage_bytes{};
};

struct SteadyBudgetEstimate {
  std::uint64_t steady_local_ceiling_bytes{0ull};
  std::uint64_t live_headroom_bytes{0ull};
  std::uint64_t safety_margin_bytes{0ull};
  std::uint64_t host_svm_credit_bytes{0ull};
  std::uint64_t reclaim_enter_margin_bytes{planner_reclaim_enter_margin_bytes};
  std::uint64_t reclaim_exit_margin_bytes{planner_reclaim_exit_margin_bytes};
  BudgetHealth health{BudgetHealth::healthy_live};
  const char *reason{"unspecified"};
};

/// Computes steady-state local VRAM ceiling and host SVM credit purely from
/// generic runtime memory telemetry. Pre-clamp idle budgets near physical total
/// are guarded via a generic shared-OS headroom fraction until live WDDM/OS
/// clamping begins, and missing/stale telemetry falls back conservatively.
[[nodiscard]] inline SteadyBudgetEstimate compute_steady_local_ceiling(
    const PlannerBudgetTelemetry &telemetry) noexcept {
  SteadyBudgetEstimate out{};

  if (telemetry.system_available_bytes.has_value()) {
    const auto sys = *telemetry.system_available_bytes;
    const auto reserve =
        std::min(sys, std::max<std::uint64_t>(sys / 8ull, 512ull << 20u));
    out.host_svm_credit_bytes = saturating_sub_u64(sys, reserve);
  }

  if (telemetry.is_cpu) {
    out.steady_local_ceiling_bytes = (std::numeric_limits<std::uint64_t>::max)();
    out.live_headroom_bytes =
        telemetry.system_available_bytes.value_or(out.steady_local_ceiling_bytes);
    out.safety_margin_bytes = 0ull;
    out.reclaim_enter_margin_bytes = 0ull;
    out.reclaim_exit_margin_bytes = 0ull;
    out.health = BudgetHealth::healthy_live;
    out.reason = "cpu_unified_memory";
    return out;
  }

  if (telemetry.stale || !telemetry.local_budget_bytes.has_value()) {
    out.health = BudgetHealth::conservative_fallback;
    out.reason = telemetry.stale ? "stale_telemetry_conservative_fallback"
                                 : "missing_budget_conservative_fallback";
    if (telemetry.device_local_total_bytes.has_value() &&
        *telemetry.device_local_total_bytes > 0ull) {
      const auto total = *telemetry.device_local_total_bytes;
      out.safety_margin_bytes =
          std::clamp<std::uint64_t>(total / 16ull, 64ull << 20u, 256ull << 20u);
      const auto conservative_cap = (total * 65ull) / 100ull;
      out.steady_local_ceiling_bytes =
          saturating_sub_u64(conservative_cap, out.safety_margin_bytes);
    } else if (telemetry.explicit_ooc_budget_bytes.has_value() &&
               *telemetry.explicit_ooc_budget_bytes > 0ull) {
      const auto usage = telemetry.local_usage_bytes.value_or(0ull);
      out.safety_margin_bytes = std::min<std::uint64_t>(
          128ull << 20u, *telemetry.explicit_ooc_budget_bytes / 8ull);
      out.steady_local_ceiling_bytes =
          saturating_add_u64(usage, *telemetry.explicit_ooc_budget_bytes);
    } else {
      out.safety_margin_bytes = 128ull << 20u;
      out.steady_local_ceiling_bytes = 2048ull << 20u;
    }
    out.reclaim_enter_margin_bytes = 0ull;
    out.reclaim_exit_margin_bytes =
        (out.steady_local_ceiling_bytes >= (1024ull << 20u))
            ? planner_hysteresis_band_bytes
            : (out.steady_local_ceiling_bytes / 8ull);
    const auto usage = telemetry.local_usage_bytes.value_or(0ull);
    out.live_headroom_bytes =
        saturating_sub_u64(out.steady_local_ceiling_bytes, usage);
    return out;
  }

  const auto budget = *telemetry.local_budget_bytes;
  if (budget == 0ull) {
    out.health = BudgetHealth::zero_budget_emergency;
    out.reason = "zero_local_budget";
    out.steady_local_ceiling_bytes = 0ull;
    out.live_headroom_bytes = 0ull;
    out.safety_margin_bytes = 0ull;
    out.reclaim_enter_margin_bytes = 0ull;
    out.reclaim_exit_margin_bytes = 0ull;
    return out;
  }

  const auto usage = telemetry.local_usage_bytes.value_or(0ull);
  out.safety_margin_bytes =
      (budget >= (256ull << 20u))
          ? std::clamp<std::uint64_t>(budget / 32ull, 64ull << 20u,
                                      256ull << 20u)
          : (budget / 16ull);
  out.reclaim_enter_margin_bytes = 0ull;
  out.reclaim_exit_margin_bytes =
      (budget >= (1024ull << 20u)) ? planner_hysteresis_band_bytes
                                   : (budget / 8ull);

  const bool already_clamped =
      telemetry.peak_local_budget_bytes.has_value() &&
      *telemetry.peak_local_budget_bytes >
          saturating_add_u64(budget, 64ull << 20u);
  const bool pre_clamp_early =
      telemetry.device_local_total_bytes.has_value() &&
      *telemetry.device_local_total_bytes >= (2ull << 30u) && !already_clamped &&
      budget >= ((*telemetry.device_local_total_bytes * 86ull) / 100ull);

  const auto live_ceiling = saturating_sub_u64(budget, out.safety_margin_bytes);
  if (pre_clamp_early) {
    // On shared OS display adapters (e.g. Windows WDDM), local_budget_bytes
    // often remains at an idle ceiling (~90-95% of physical VRAM) even after
    // process usage crosses 50% VRAM, clamping down toward ~84-86% under full
    // multi-stage load; guard pre-clamp decisions at 83% minus safety_margin_bytes
    // so Stage-B SVM placement cannot trust transient idle headroom.
    const auto shared_os_ceiling = saturating_sub_u64(
        (*telemetry.device_local_total_bytes * 83ull) / 100ull,
        out.safety_margin_bytes);
    out.steady_local_ceiling_bytes =
        std::min(live_ceiling, shared_os_ceiling);
    out.health = BudgetHealth::pre_clamp_guarded;
    out.reason = "pre_clamp_shared_os_guard";
  } else {
    out.steady_local_ceiling_bytes = live_ceiling;
    out.health = BudgetHealth::healthy_live;
    out.reason = already_clamped ? "live_clamped_local_budget"
                                 : "live_local_budget";
  }
  out.live_headroom_bytes =
      saturating_sub_u64(out.steady_local_ceiling_bytes, usage);
  return out;
}

struct WavefrontMemoryEstimateInput {
  bool enabled{false};
  std::uint32_t frame_capacity{0u};
  bool spectral_enabled{false};
  bool volume_enabled{false};
  bool ptex_enabled{false};
  bool subsurface_enabled{false};
  bool caustics_active{false};
  std::uint64_t known_coro_frame_bytes{0ull};
  bool surface_sort_scratch{true};
};

struct WavefrontMemoryEstimate {
  std::uint64_t frame_bytes{0ull};
  std::uint64_t steady_bytes{0ull};
  std::uint64_t transient_scratch_bytes{0ull};
};

[[nodiscard]] constexpr std::uint64_t estimate_coro_frame_bytes(
    const WavefrontMemoryEstimateInput &in) noexcept {
  // At scene upload the camera graph does not yet exist. Reserve a KiB
  // per path for the base camera, visibility and indexing state, before
  // adding feature storage. The geometry-only safety reserve would also
  // charge space for work already counted in the scene ledger.
  // Once recorded, the scheduler quotes the full layout at each capacity.
  constexpr auto camera_budget = 1024ull;
  return in.known_coro_frame_bytes > 0ull
          ? (in.known_coro_frame_bytes + 64ull)
          : (camera_budget +
             (in.spectral_enabled ? 192ull : 0ull) +
             (in.volume_enabled ? 128ull : 0ull) +
             (in.ptex_enabled ? 48ull : 0ull) +
             (in.subsurface_enabled ? 96ull : 0ull) +
             (in.caustics_active ? 128ull : 0ull));
}

/// Early residency allowance before shader graphs and suspend sites exist.
/// The bound program quotes its own frames, queues and scratch at preparation.
[[nodiscard]] constexpr WavefrontMemoryEstimate estimate_wavefront_bytes(
    const WavefrontMemoryEstimateInput &in) noexcept {
  if (!in.enabled || in.frame_capacity == 0u) {
    return {};
  }
  const auto frame_bytes = estimate_coro_frame_bytes(in);
  return WavefrontMemoryEstimate{
      .frame_bytes = frame_bytes,
      .steady_bytes = static_cast<std::uint64_t>(in.frame_capacity) * frame_bytes,
      .transient_scratch_bytes =
          in.surface_sort_scratch ? (256ull << 20u) : 0ull,
  };
}

struct StageCLedgerInputs {
  std::uint64_t tlas_instance_count{0ull};
  std::uint64_t source_object_count{0ull};
  std::uint64_t light_count{0ull};
  std::uint64_t emissive_tri_count{0ull};
  std::uint64_t light_tree_node_count{0ull};
  bool has_ambient_occlusion{false};
  bool ooc_partition_enabled{false};
  std::uint32_t partition_slot_count{0u};
  std::uint64_t partition_page_record_count{0ull};
  std::uint64_t partition_estimated_bytes{0ull};
  bool caustics_caster_enabled{false};
  std::uint64_t caustics_caster_tri_count{0ull};
  std::uint64_t caustics_caster_obj_count{0ull};
  std::uint64_t bindless_slots{0ull};

  // Exact post-upload overrides filled after upload_scene_instances/tables.
  std::optional<std::uint64_t> measured_partition_bytes{};
  std::optional<std::uint64_t> measured_caustics_caster_bytes{};
  std::optional<std::uint64_t> measured_tlas_persistent_bytes{};
  std::optional<std::uint64_t> measured_stage_c_tables_bytes{};
};

// An equal-area map stores an exclusive float2 CDF per row plus the
// marginal row (both with an end sentinel), and one temporary float/texel.
// The texture remains at its original resolution under all budgets.
struct EnvironmentCdfMemory {
  std::uint64_t resident{};
  std::uint64_t temporary{};
  [[nodiscard]] constexpr std::uint64_t peak() const noexcept {
    return saturating_add_u64(resident, temporary);
  }
};

[[nodiscard]] constexpr EnvironmentCdfMemory equal_area_cdf_memory(
    std::uint32_t side) noexcept {
  if (!side || side > 65535u) { return {}; } // 32-bit conditional indices
  const std::uint64_t n = side;
  return {8ull * (n + 1u) * (n + 1u), 4ull * n * n};
}

[[nodiscard]] constexpr std::uint32_t fit_equal_area_cdf(
    std::uint32_t side, std::uint64_t available) noexcept {
  if (!side || side > 65535u) { return 0u; }
  while (side > 1u && equal_area_cdf_memory(side).peak() > available) {
    side = (side + 1u) / 2u;
  }
  return side;
}

struct StageDLedgerInputs {
  std::uint64_t film_bytes{0ull};
  std::uint64_t sppm_bytes{0ull};
  WavefrontMemoryEstimate wavefront{};
  std::uint64_t resolved_staging_bytes{0ull};
  std::uint64_t session_misc_bytes{16ull << 20u};
  EnvironmentCdfMemory environment_cdf{};

  // Optional film override after prepare_film_buffers.
  std::optional<std::uint64_t> measured_film_bytes{};
  // Only between VT layout and atlas allocation. Not part of live heap usage.
  std::uint64_t pending_vt_bytes{};
  // Persistent pass payloads, including reusable training and query scratch.
  core::RenderMemoryPlan pass_memory{};
  // Calibration follows the pixel filter in the session's camera table.
  std::uint64_t calibration_bytes{};
};

struct StageLifetimeLedger {
  std::uint64_t stage_a_resident_bytes{0ull};
  std::uint64_t stage_b_svm_and_objects_bytes{0ull};
  std::uint64_t stage_b_incoming_blas_bytes{0ull};

  std::uint64_t stage_c_partition_bytes{0ull};
  std::uint64_t stage_c_caustics_caster_bytes{0ull};
  std::uint64_t stage_c_tables_bytes{0ull};
  std::uint64_t stage_c_tlas_persistent_bytes{0ull};
  std::uint64_t stage_c_tlas_scratch_bytes{0ull};

  std::uint64_t stage_d_film_bytes{0ull};
  std::uint64_t stage_d_sppm_bytes{0ull};
  std::uint64_t stage_d_wavefront_steady_bytes{0ull};
  std::uint64_t stage_d_session_misc_bytes{0ull};
  std::uint64_t stage_d_transient_scratch_bytes{0ull};
  std::uint64_t stage_d_environment_scratch_bytes{0ull};
  std::uint64_t stage_d_pass_bytes{0ull};

  [[nodiscard]] constexpr std::uint64_t stage_c_steady_bytes() const noexcept {
    return saturating_add_u64(
        saturating_add_u64(stage_c_partition_bytes, stage_c_caustics_caster_bytes),
        saturating_add_u64(stage_c_tables_bytes, stage_c_tlas_persistent_bytes));
  }

  [[nodiscard]] constexpr std::uint64_t stage_d_steady_bytes() const noexcept {
    return saturating_add_u64(
        saturating_add_u64(saturating_add_u64(stage_d_film_bytes, stage_d_sppm_bytes),
                           stage_d_pass_bytes),
        saturating_add_u64(stage_d_wavefront_steady_bytes,
                           stage_d_session_misc_bytes));
  }

  /// Steady-state allocations added AFTER Stage B SVM + BLAS planning:
  /// Stage C (instances/partition/casters/tables/TLAS) + Stage D steady.
  /// Stage C build scratch and Stage D compile scratch do NOT overlap with
  /// each other, so peak post-BLAS reserve is the max of their overlapping peaks.
  [[nodiscard]] constexpr std::uint64_t post_blas_steady_bytes() const noexcept {
    return saturating_add_u64(stage_c_steady_bytes(), stage_d_steady_bytes());
  }

  [[nodiscard]] constexpr std::uint64_t post_blas_peak_reserve_bytes()
      const noexcept {
    const auto steady = post_blas_steady_bytes();
    const auto peak_stage_c =
        saturating_add_u64(stage_c_steady_bytes(), stage_c_tlas_scratch_bytes);
    const auto peak_stage_d =
        saturating_add_u64(steady, stage_d_transient_scratch_bytes);
    return std::max(peak_stage_c, peak_stage_d);
  }
};

[[nodiscard]] inline StageLifetimeLedger build_stage_lifetime_ledger(
    std::uint64_t stage_a_resident_bytes,
    std::uint64_t stage_b_svm_and_objects_bytes,
    std::uint64_t stage_b_incoming_blas_bytes,
    const StageCLedgerInputs &stage_c,
    const StageDLedgerInputs &stage_d) noexcept {
  StageLifetimeLedger l{};
  l.stage_a_resident_bytes = stage_a_resident_bytes;
  l.stage_b_svm_and_objects_bytes = stage_b_svm_and_objects_bytes;
  l.stage_b_incoming_blas_bytes = stage_b_incoming_blas_bytes;

  if (stage_c.measured_partition_bytes.has_value()) {
    l.stage_c_partition_bytes = *stage_c.measured_partition_bytes;
  } else if (stage_c.ooc_partition_enabled) {
    if (stage_c.partition_estimated_bytes > 0ull) {
      l.stage_c_partition_bytes = stage_c.partition_estimated_bytes;
    } else {
      const std::uint64_t slots =
          std::max<std::uint64_t>(stage_c.partition_slot_count, 1u);
      l.stage_c_partition_bytes = (32ull << 20u) + slots * (12ull << 20u);
    }
  }

  if (stage_c.measured_caustics_caster_bytes.has_value()) {
    l.stage_c_caustics_caster_bytes = *stage_c.measured_caustics_caster_bytes;
  } else if (stage_c.caustics_caster_enabled &&
             stage_c.caustics_caster_tri_count > 0ull) {
    l.stage_c_caustics_caster_bytes =
        stage_c.caustics_caster_tri_count * 16ull +
        stage_c.caustics_caster_obj_count * 32ull;
  }

  if (stage_c.measured_stage_c_tables_bytes.has_value()) {
    l.stage_c_tables_bytes = *stage_c.measured_stage_c_tables_bytes;
  } else {
    const std::uint64_t inst_tables =
        stage_c.tlas_instance_count * 112ull +
        stage_c.source_object_count * 16ull;
    const std::uint64_t light_tables =
        stage_c.light_count * 128ull +
        stage_c.emissive_tri_count * 64ull +
        stage_c.light_tree_node_count * 96ull;
    const std::uint64_t bindless_tables = stage_c.bindless_slots * 16ull;
    l.stage_c_tables_bytes =
        inst_tables + light_tables + bindless_tables;
  }

  if (stage_c.measured_tlas_persistent_bytes.has_value()) {
    l.stage_c_tlas_persistent_bytes = *stage_c.measured_tlas_persistent_bytes;
    l.stage_c_tlas_scratch_bytes =
        stage_c.measured_tlas_persistent_bytes.value() / 2ull;
  } else {
    const std::uint64_t capped_insts =
        std::min<std::uint64_t>(stage_c.tlas_instance_count, 16'777'215ull);
    const std::uint64_t ao_extra =
        stage_c.has_ambient_occlusion ? (16ull << 20u) : 0ull;
    l.stage_c_tlas_persistent_bytes = capped_insts * 128ull + ao_extra;
    l.stage_c_tlas_scratch_bytes = capped_insts * 64ull + ao_extra / 2ull;
  }

  l.stage_d_film_bytes =
      stage_d.measured_film_bytes.value_or(stage_d.film_bytes);
  l.stage_d_sppm_bytes = stage_d.sppm_bytes;
  l.stage_d_pass_bytes = stage_d.pass_memory.retained;
  l.stage_d_environment_scratch_bytes = stage_d.environment_cdf.temporary;
  l.stage_d_wavefront_steady_bytes = stage_d.wavefront.steady_bytes;
  l.stage_d_session_misc_bytes = saturating_add_u64(
      saturating_add_u64(stage_d.resolved_staging_bytes,
                         saturating_add_u64(stage_d.session_misc_bytes, stage_d.calibration_bytes)),
      saturating_add_u64(stage_d.environment_cdf.resident, stage_d.pending_vt_bytes));
  // Background baking completes before the wavefront executor is created.
  const auto retiring = saturating_sub_u64(stage_d.pass_memory.peak(),
                                             stage_d.pass_memory.retained);
  l.stage_d_transient_scratch_bytes = std::max({stage_d.wavefront.transient_scratch_bytes,
                                                stage_d.environment_cdf.temporary, retiring});
  return l;
}

struct VramResidencyPlanDecision {
  SteadyBudgetEstimate budget{};
  StageLifetimeLedger ledger{};
  std::uint64_t post_blas_reserve_bytes{0ull};
  std::uint64_t effective_ooc_blas_budget_bytes{0ull};
  bool explicit_budget_honored{true};
  bool admit_all_candidate_blas{false};
  const char *policy_reason{"unspecified"};
};

/// Resolves coherent Stage-B/Stage-C/Stage-D reserve and OOC BLAS residency
/// limits without scene-specific constants.
[[nodiscard]] inline VramResidencyPlanDecision plan_vram_residency(
    const PlannerBudgetTelemetry &telemetry,
    const StageLifetimeLedger &ledger,
    bool ooc_enabled) noexcept {
  VramResidencyPlanDecision out{};
  out.budget = compute_steady_local_ceiling(telemetry);
  out.ledger = ledger;
  // `out.budget.steady_local_ceiling_bytes` already deducts `safety_margin_bytes`
  // for transient build/compile scratch, so reserve only the steady Stage-C/D heap.
  out.post_blas_reserve_bytes = ledger.post_blas_steady_bytes();

  if (!ooc_enabled) {
    out.effective_ooc_blas_budget_bytes =
        telemetry.explicit_ooc_budget_bytes.value_or(0ull);
    out.admit_all_candidate_blas = true;
    out.policy_reason = "ooc_disabled_full_residency";
    return out;
  }

  const auto explicit_opt = telemetry.explicit_ooc_budget_bytes;
  const bool has_explicit = explicit_opt.has_value() && *explicit_opt > 0ull;
  const bool is_tiny_synthetic =
      has_explicit &&
      *explicit_opt < planner_synthetic_budget_threshold_bytes;

  if (telemetry.is_cpu) {
    out.effective_ooc_blas_budget_bytes =
        has_explicit ? *explicit_opt : ledger.stage_b_incoming_blas_bytes;
    out.admit_all_candidate_blas =
        !has_explicit ||
        *explicit_opt >= ledger.stage_b_incoming_blas_bytes;
    out.policy_reason =
        has_explicit ? "cpu_explicit_ooc_budget" : "cpu_admit_all";
    return out;
  }

  if (is_tiny_synthetic) {
    out.effective_ooc_blas_budget_bytes = *explicit_opt;
    out.explicit_budget_honored = true;
    out.admit_all_candidate_blas =
        ledger.stage_b_incoming_blas_bytes <= *explicit_opt;
    out.policy_reason = "synthetic_small_explicit_budget";
    return out;
  }

  const std::uint64_t avail_after_reserve = saturating_sub_u64(
      saturating_sub_u64(out.budget.live_headroom_bytes,
                         ledger.stage_b_svm_and_objects_bytes),
      out.post_blas_reserve_bytes);

  if (out.budget.health == BudgetHealth::zero_budget_emergency) {
    out.effective_ooc_blas_budget_bytes = 0ull;
    out.explicit_budget_honored = !has_explicit;
    out.admit_all_candidate_blas =
        (ledger.stage_b_incoming_blas_bytes == 0ull);
    out.policy_reason = "zero_budget_emergency_evict_cold";
    return out;
  }

  if (out.budget.health == BudgetHealth::conservative_fallback) {
    // Missing or stale telemetry: stay conservative and honor explicit cap if
    // it fits within the fallback safe headroom; never admit_all blindly if
    // incoming exceeds conservative headroom.
    const std::uint64_t safe_cap = avail_after_reserve;
    if (has_explicit) {
      out.effective_ooc_blas_budget_bytes = std::min(*explicit_opt, safe_cap);
      out.explicit_budget_honored = (*explicit_opt <= safe_cap);
    } else {
      out.effective_ooc_blas_budget_bytes = safe_cap;
    }
    out.admit_all_candidate_blas =
        ledger.stage_b_incoming_blas_bytes <= safe_cap &&
        (!has_explicit || *explicit_opt >= ledger.stage_b_incoming_blas_bytes);
    out.policy_reason = out.admit_all_candidate_blas
                            ? "conservative_fallback_fits"
                            : "conservative_fallback_partial";
    return out;
  }

  // Full residency is an expansion too. In particular, a smaller film
  // can make the whole archive appear affordable without changing the
  // caller's fixed paging budget.
  const bool fixed_cap = has_explicit && !telemetry.allow_headroom_expansion;
  out.admit_all_candidate_blas =
      ledger.stage_b_incoming_blas_bytes <= avail_after_reserve &&
      (!fixed_cap || ledger.stage_b_incoming_blas_bytes <= *explicit_opt);
  if (out.admit_all_candidate_blas) {
    out.effective_ooc_blas_budget_bytes =
        has_explicit ? std::max(*explicit_opt, ledger.stage_b_incoming_blas_bytes)
                     : avail_after_reserve;
    out.policy_reason = "live_budget_full_blas_admitted";
    return out;
  }

  if (fixed_cap) {
    if (*explicit_opt <= avail_after_reserve) {
      out.effective_ooc_blas_budget_bytes = *explicit_opt;
      out.explicit_budget_honored = true;
      out.policy_reason = "live_budget_partial_explicit_honored";
    } else {
      out.effective_ooc_blas_budget_bytes = avail_after_reserve;
      out.explicit_budget_honored = false;
      out.policy_reason = "live_budget_partial_clamped_explicit";
    }
  } else if (has_explicit) {
    out.effective_ooc_blas_budget_bytes =
        std::min(ledger.stage_b_incoming_blas_bytes, avail_after_reserve);
    out.explicit_budget_honored = (*explicit_opt <= avail_after_reserve);
    if (*explicit_opt < out.effective_ooc_blas_budget_bytes) {
      out.policy_reason = "live_budget_partial_expanded_to_headroom";
    } else if (*explicit_opt == out.effective_ooc_blas_budget_bytes) {
      out.policy_reason = "live_budget_partial_explicit_honored";
    } else {
      out.policy_reason = "live_budget_partial_clamped_explicit";
    }
  } else {
    out.effective_ooc_blas_budget_bytes =
        std::min(ledger.stage_b_incoming_blas_bytes, avail_after_reserve);
    out.policy_reason = "live_budget_partial_auto";
  }
  return out;
}

struct HysteresisTrimDecision {
  bool should_trim{false};
  bool in_hysteresis_band{false};
  std::uint64_t target_reclaim_bytes{0ull};
  std::uint64_t projected_usage_bytes{0ull};
  std::uint64_t effective_ceiling_bytes{0ull};
};

/// Evaluates whether a safe-point eviction/trim is required while preventing
/// boundary oscillation.
/// - `was_trim_active`: sticky state across batches within a session.
/// - Enter trim when `projected > ceiling - enter_margin`.
/// - Exit trim state only once `projected <= ceiling - exit_margin`.
[[nodiscard]] constexpr HysteresisTrimDecision trim_hysteresis_decision(
    std::uint64_t live_usage_bytes,
    std::uint64_t upcoming_delta_bytes,
    const SteadyBudgetEstimate &budget,
    bool was_trim_active) noexcept {
  HysteresisTrimDecision d{};
  d.effective_ceiling_bytes = budget.steady_local_ceiling_bytes;
  d.projected_usage_bytes =
      saturating_add_u64(live_usage_bytes, upcoming_delta_bytes);
  if (budget.steady_local_ceiling_bytes ==
      (std::numeric_limits<std::uint64_t>::max)()) {
    return d;
  }
  const auto enter_threshold = saturating_sub_u64(
      budget.steady_local_ceiling_bytes, budget.reclaim_enter_margin_bytes);
  const auto exit_threshold = saturating_sub_u64(
      budget.steady_local_ceiling_bytes, budget.reclaim_exit_margin_bytes);

  if (budget.health == BudgetHealth::zero_budget_emergency ||
      d.projected_usage_bytes > enter_threshold) {
    d.should_trim = true;
    d.target_reclaim_bytes =
        saturating_sub_u64(d.projected_usage_bytes, exit_threshold);
    return d;
  }
  if (was_trim_active && d.projected_usage_bytes > exit_threshold) {
    // Still inside the hysteresis band [exit_threshold, enter_threshold]:
    // keep previously active trim pressure rather than ping-ponging back up,
    // OR hold steady if not growing further. Require small proactive trim only
    // when growth enters within enter_threshold or active trim target remains.
    d.in_hysteresis_band = true;
    d.should_trim = false;
    return d;
  }
  return d;
}

enum class RunnerMemoryAuditPhase : std::uint8_t {
  none = 0u,
  first_build,
  rebuild,
  reuse,
};

[[nodiscard]] constexpr const char *runner_memory_audit_phase_name(
    RunnerMemoryAuditPhase phase) noexcept {
  switch (phase) {
    case RunnerMemoryAuditPhase::first_build: return "first_build";
    case RunnerMemoryAuditPhase::rebuild: return "rebuild";
    case RunnerMemoryAuditPhase::reuse: return "reuse";
    case RunnerMemoryAuditPhase::none:
    default: return "none";
  }
}

struct RunnerMemoryAuditSnapshot {
  std::uint32_t count{0u};
  RunnerMemoryAuditPhase phase{RunnerMemoryAuditPhase::none};
  std::uint64_t runner_current_bytes{0ull};
  std::uint64_t runner_retained_bytes{0ull};
  std::uint64_t upcoming_additional_bytes{0ull};
  std::uint64_t trimmed_blas_bytes{0ull};
};

/// Complete scene-compile to Stage-3 runtime planner state stored on SceneData.
struct VramResidencyPlanContext {
  bool initialized{false};
  bool ooc_enabled{false};
  std::uint32_t requested_wavefront_frames{0u};
  std::uint64_t unknown_film_fallback_bytes{planner_unknown_film_fallback_bytes};
  StageCLedgerInputs stage_c_inputs{};
  StageDLedgerInputs stage_d_inputs{};
  StageLifetimeLedger initial_ledger{};
  SteadyBudgetEstimate initial_budget{};
  VramResidencyPlanDecision initial_decision{};
  bool batch_trim_hysteresis_active{false};
  std::uint64_t last_trim_batch_index{0ull};
  std::uint64_t total_trimmed_bytes{0ull};
  std::uint32_t trim_events{0u};
  RunnerMemoryAuditSnapshot last_runner_depth_audit{};

  [[nodiscard]] StageLifetimeLedger current_ledger(
      std::uint64_t stage_a_bytes,
      std::uint64_t stage_b_svm_bytes,
      std::uint64_t stage_b_blas_bytes) const noexcept {
    return build_stage_lifetime_ledger(
        stage_a_bytes, stage_b_svm_bytes, stage_b_blas_bytes,
        stage_c_inputs, stage_d_inputs);
  }
};

} // namespace psycles::render::detail
