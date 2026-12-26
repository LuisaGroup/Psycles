/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/platform/host_profiler.h>
#include "accel_cache_impl.h"

namespace psycles::render::detail {

namespace {
// Warp-coalesced global atomic increment: active lanes hitting the same key
// merge their increments into one atomic. Coherent warps take the equal-key
// fast path; otherwise up to four distinct keys per warp are peeled and
// aggregated before any remaining lanes fall back to individual atomics.
// `warp_size` is host-computed so scalar (CPU) devices never execute warp ops.
void warp_aggregated_increment(
    const luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>> &buffer,
    const luisa::compute::Expr<luisa::uint> &key,
    std::uint32_t warp_size) noexcept {
  if (warp_size <= 1u) {
    static_cast<void>(buffer.atomic(key).fetch_add(1u));
    return;
  }
  $if (luisa::compute::warp_active_all_equal(key)) {
    const auto total = luisa::compute::warp_active_count_bits(true);
    $if (luisa::compute::warp_is_first_active_lane()) {
      static_cast<void>(buffer.atomic(key).fetch_add(total));
    };
  } $else {
    luisa::compute::Bool remaining = true;
    for (std::uint32_t round = 0u; round < 4u; ++round) {
      $if (remaining) {
        const auto peer_key =
            luisa::compute::warp_read_first_active_lane(key);
        const auto match = key == peer_key;
        const auto group_total =
            luisa::compute::warp_active_count_bits(match);
        $if (match & luisa::compute::warp_is_first_active_lane()) {
          static_cast<void>(
              buffer.atomic(peer_key).fetch_add(group_total));
        };
        remaining = remaining & (!match);
      };
    }
    $if (remaining) {
      static_cast<void>(buffer.atomic(key).fetch_add(1u));
    };
  };
}

// Warp-coalesced global atomic fetch_or for bitset words.
void warp_aggregated_fetch_or(
    const luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>> &buffer,
    const luisa::compute::Expr<luisa::uint> &key,
    const luisa::compute::Expr<luisa::uint> &value,
    std::uint32_t warp_size) noexcept {
  if (warp_size <= 1u) {
    static_cast<void>(buffer.atomic(key).fetch_or(value));
    return;
  }
  $if (luisa::compute::warp_active_all_equal(key)) {
    const auto merged = luisa::compute::warp_active_bit_or(value);
    $if (luisa::compute::warp_is_first_active_lane()) {
      static_cast<void>(buffer.atomic(key).fetch_or(merged));
    };
  } $else {
    luisa::compute::Bool remaining = true;
    for (std::uint32_t round = 0u; round < 4u; ++round) {
      $if (remaining) {
        const auto peer_key =
            luisa::compute::warp_read_first_active_lane(key);
        const auto match = key == peer_key;
        const auto merged = luisa::compute::warp_active_bit_or(
            luisa::compute::select(luisa::compute::def(0u), value, match));
        $if (match & luisa::compute::warp_is_first_active_lane()) {
          static_cast<void>(
              buffer.atomic(peer_key).fetch_or(merged));
        };
        remaining = remaining & (!match);
      };
    }
    $if (remaining) {
      static_cast<void>(buffer.atomic(key).fetch_or(value));
    };
  };
}

[[nodiscard]] std::uint64_t hash_frame_layout(
    const luisa::compute::coro::CoroFrameStorageLayout &layout) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  h ^= static_cast<std::uint64_t>(layout.frame_stride);
  h *= 1099511628211ull;
  h ^= static_cast<std::uint64_t>(layout.has_runtime_capacity() ? 1u : 0u);
  h *= 1099511628211ull;
  for (const auto off : layout.field_offsets) {
    h ^= static_cast<std::uint64_t>(off);
    h *= 1099511628211ull;
  }
  for (const auto st : layout.field_strides) {
    h ^= static_cast<std::uint64_t>(st);
    h *= 1099511628211ull;
  }
  for (const auto cs : layout.field_capacity_strides) {
    h ^= static_cast<std::uint64_t>(cs);
    h *= 1099511628211ull;
  }
  return h;
}

} // namespace

OocImportCapacity ooc_import_capacity(
    std::uint64_t peak_budget, std::optional<std::uint64_t> current_budget,
    std::uint64_t current_usage, std::uint64_t cache_budget) noexcept {
  constexpr std::uint64_t max_batch = 128ull << 20u;
  constexpr std::uint64_t peak_reserve = 2048ull << 20u;
  constexpr std::uint64_t live_reserve = 512ull << 20u;
  OocImportCapacity capacity{
      .os_hard_cap = std::nullopt,
      .step_import_cap = cache_budget ? std::min(cache_budget, max_batch)
                                      : max_batch};
  // A reported zero limits imports even when the previous budget was large.
  // Only a missing report can fall back to the last known peak.
  peak_budget = std::max(peak_budget, current_budget.value_or(0u));
  if (!current_budget && peak_budget == 0u) {
    return capacity;
  }
  // WDDM can reduce the live budget under pressure. Keep the full allowance
  // against the peak, and separately reserve space for import/TLAS transients
  // against the live budget.
  auto cap = peak_budget - std::min(peak_budget, peak_reserve);
  if (current_budget) {
    cap = std::min(cap, *current_budget - std::min(*current_budget, live_reserve));
  }
  capacity.os_hard_cap = cap;
  const auto headroom = cap - std::min(cap, current_usage);
  capacity.step_import_cap = std::min(capacity.step_import_cap, headroom / 2u);
  return capacity;
}

bool query_os_local_vram(const luisa::compute::Device &device,
                         std::uint64_t &usage, std::uint64_t &budget) noexcept {
  usage = budget = 0;
  if (auto info = device.query<luisa::compute::DeviceMemoryInfo>();
      info && info->local_usage_bytes && info->local_budget_bytes) {
    usage = *info->local_usage_bytes;
    budget = *info->local_budget_bytes;
    return true;
  }
  return false;
}

bool query_geometry_budget(const luisa::compute::Device &device, GeometryMemoryBudget &out) noexcept {
  out = {};
  const auto info = device.query<luisa::compute::DeviceMemoryInfo>();
  if (!info || !info->discrete_host_mapping.value_or(0u) ||
      !info->local_budget_bytes || !info->local_usage_bytes ||
      !info->nonlocal_budget_bytes || !info->nonlocal_usage_bytes) {
    return false;
  }
  // Runtime availability and per-process headroom are independent ceilings.
  // An explicitly reported zero must never fall back to the other ceiling.
  const auto headroom = [](std::uint64_t budget, std::uint64_t usage) noexcept {
    return budget - std::min(budget, usage);
  };
  out.adapter_luid = info->adapter_luid.value_or(0u);
  out.local_usage = *info->local_usage_bytes;
  out.local_budget = std::min(*info->local_budget_bytes, info->total_bytes.value_or(UINT64_MAX));
  out.local_available = std::min(info->free_bytes.value_or(UINT64_MAX),
                                 headroom(out.local_budget, out.local_usage));
  out.host_available = std::min({headroom(*info->nonlocal_budget_bytes, *info->nonlocal_usage_bytes),
                                 info->nonlocal_free_bytes.value_or(UINT64_MAX),
                                 info->system_available_bytes.value_or(UINT64_MAX)});
  return out.local_budget && out.host_available;
}

PlannerBudgetTelemetry query_planner_budget_telemetry(
    const luisa::compute::Device &device,
    std::uint64_t peak_os_budget_bytes,
    std::optional<std::uint64_t> explicit_ooc_budget_bytes,
    bool stale) noexcept {
  PlannerBudgetTelemetry t{};
  t.is_cpu = platform::execution_policy(device).is_cpu();
  t.explicit_ooc_budget_bytes = explicit_ooc_budget_bytes;
  t.stale = stale;
  if (peak_os_budget_bytes > 0ull) {
    t.peak_local_budget_bytes = peak_os_budget_bytes;
  }
  const auto info = device.query<luisa::compute::DeviceMemoryInfo>();
  if (!info) {
    t.stale = true;
    return t;
  }
  t.device_local_total_bytes = info->total_bytes;
  if (info->local_budget_bytes.has_value()) {
    const auto raw_b = *info->local_budget_bytes;
    t.local_budget_bytes = info->total_bytes.has_value()
                               ? std::min(raw_b, *info->total_bytes)
                               : raw_b;
  }
  t.local_usage_bytes = info->local_usage_bytes;
  t.runtime_free_bytes = t.is_cpu && info->system_available_bytes
                             ? info->system_available_bytes : info->free_bytes;
  t.adapter_luid = info->adapter_luid;
  if (!t.is_cpu && info->discrete_host_mapping.value_or(0u) != 0u &&
      info->nonlocal_budget_bytes.has_value() &&
      info->nonlocal_usage_bytes.has_value()) {
    const auto nl_headroom =
        *info->nonlocal_budget_bytes -
        std::min(*info->nonlocal_budget_bytes, *info->nonlocal_usage_bytes);
    t.system_available_bytes = std::min({
        nl_headroom,
        info->nonlocal_free_bytes.value_or(UINT64_MAX),
        info->system_available_bytes.value_or(UINT64_MAX),
    });
  }
  return t;
}

NonReplayMemoryLimits query_non_replay_memory_limits(
    const luisa::compute::Device &device) noexcept {
  const auto info = device.query<luisa::compute::DeviceMemoryInfo>();
  if (!info) {
    return {};
  }
  return resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .total_bytes = info->total_bytes,
      .free_bytes = info->free_bytes,
      .nonlocal_free_bytes = info->nonlocal_free_bytes,
      .local_budget_bytes = info->local_budget_bytes,
      .local_usage_bytes = info->local_usage_bytes,
      .nonlocal_budget_bytes = info->nonlocal_budget_bytes,
      .nonlocal_usage_bytes = info->nonlocal_usage_bytes,
      .system_available_bytes = info->system_available_bytes,
      .discrete_host_mapping = info->discrete_host_mapping,
  });
}

void trace_vram(const luisa::compute::Device &device, std::string_view phase,
                luisa::compute::Stream *stream) {
  const auto *trace = std::getenv("PSYCLES_VRAM_TRACE");
  if (!trace || std::string_view{trace} != "1") {
    return;
  }
  if (stream != nullptr) {
    *stream << luisa::compute::synchronize();
  }
  std::uint64_t usage_bytes = 0ull;
  std::uint64_t budget_bytes = 0ull;
  query_os_local_vram(device, usage_bytes, budget_bytes);
  constexpr double kMiB = 1024.0 * 1024.0;
  LUISA_INFO("[VRAM] {} usage_mib={:.1f} budget_mib={:.1f}", phase,
             static_cast<double>(usage_bytes) / kMiB,
             static_cast<double>(budget_bytes) / kMiB);
}

std::string OocAccelCacheStats::stats_json() const {
  std::ostringstream os;
  os << "{"
     << "\"supported\":" << (supported ? "true" : "false")
     << ",\"storage_mode\":\""
     << ooc_accel_storage_mode_name(storage_mode) << "\""
     << ",\"total_geometries\":" << total_geometries
     << ",\"ooc_eligible_geometries\":" << ooc_eligible_geometries
     << ",\"pinned_geometries\":" << pinned_geometries
     << ",\"required_resident_geometries\":" << required_resident_geometries
     << ",\"initial_resident_geometries\":" << initial_resident_geometries
     << ",\"paging_proxies_built\":" << paging_proxies_built
     << ",\"full_residency\":" << (full_residency ? "true" : "false")
     << ",\"host_geometry_full_residency\":"
     << (host_geometry_full_residency ? "true" : "false")
     << ",\"archive_cache_hits\":" << archive_cache_hits
     << ",\"archive_cache_builds\":" << archive_cache_builds
     << ",\"archive_exports\":" << archive_exports
     << ",\"demand_service_passes\":" << demand_service_passes
     << ",\"aux_service_passes\":" << aux_service_passes
     << ",\"blas_imports\":" << blas_imports
     << ",\"direct_file_imports\":" << direct_file_imports
     << ",\"pinned_staging_imports\":" << pinned_staging_imports
     << ",\"host_buffer_imports\":" << host_buffer_imports
     << ",\"fallback_rebuilds\":" << fallback_rebuilds
     << ",\"evictions\":" << evictions
     << ",\"thrash_guard_expansions\":" << thrash_guard_expansions
     << ",\"tlas_rebuilds\":" << tlas_rebuilds
     << ",\"total_archive_bytes_on_disk\":" << total_archive_bytes_on_disk
     << ",\"total_unpacked_blas_bytes\":" << total_unpacked_blas_bytes
     << ",\"blas_allocation_alignment\":" << blas_allocation_alignment
     << ",\"total_charged_blas_bytes\":" << total_charged_blas_bytes
     << ",\"resident_blas_bytes\":" << resident_blas_bytes
     << ",\"peak_resident_blas_bytes\":" << peak_resident_blas_bytes
     << ",\"gpu_budget_bytes\":" << gpu_budget_bytes
     << ",\"bytes_imported\":" << bytes_imported
     << ",\"os_vram_usage_bytes\":" << os_vram_usage_bytes
     << ",\"os_vram_budget_bytes\":" << os_vram_budget_bytes
     << ",\"compile_build_ms\":" << compile_build_ms
     << ",\"compile_export_ms\":" << compile_export_ms
     << ",\"compile_validate_ms\":" << compile_validate_ms
     << ",\"import_ms\":" << import_ms
     << ",\"evict_ms\":" << evict_ms
     << ",\"tlas_rebuild_ms\":" << tlas_rebuild_ms
     << ",\"backend_supports_direct_file\":"
     << (backend_supports_direct_file ? "true" : "false")
     << ",\"backend_supports_pinned_staging\":"
     << (backend_supports_pinned_staging ? "true" : "false")
     << ",\"backend_requires_geometry_rebind\":"
     << (backend_requires_geometry_rebind ? "true" : "false")
     << "}";
  return os.str();
}

[[nodiscard]] bool OocAccelCache::Impl::can_admit_all(
    SceneData &target_scene) const noexcept {
  // Both automatic and explicitly requested placement use the same
  // allocations. Disabled or unsupported placement contributes no bytes.
  const auto *geometry = target_scene.shader_runtime
                             ? target_scene.shader_runtime->geometry.get()
                             : nullptr;
  const auto mapped = geometry ? geometry->host_backed_bytes : 0ull;
  const auto credit = geometry ? geometry->host_backing_credit : 0ull;
  const auto total = stats.total_charged_blas_bytes;
  const bool strict_synthetic_budget =
      (options.gpu_budget_bytes > 0ull &&
       options.gpu_budget_bytes < planner_synthetic_budget_threshold_bytes);
  if (options.initial_resident_limit.has_value() ||
      stats.ooc_eligible_geometries == 0u ||
      (strict_synthetic_budget && !mapped &&
       total > options.gpu_budget_bytes)) {
    return false;
  }

  // Charge the complete set, including required pins, to the configured
  // BLAS budget plus only the SVM bytes actually moved out of local memory.
  const auto base_credit_needed =
      (strict_synthetic_budget && options.gpu_budget_bytes > 0ull)
          ? (total - std::min(total, options.gpu_budget_bytes))
          : 0ull;
  const auto incoming = total - std::min(total, stats.resident_blas_bytes);
  if (platform::execution_policy(target_scene.device).is_cpu()) {
    GeometryMemoryBudget live{};
    if (!query_geometry_budget(target_scene.device, live)) {
      LUISA_WARNING("OocAccelCache: cannot revalidate geometry budget, retaining mesh paging");
      return false;
    }
    return false;
  }

  const auto info = target_scene.device.query<luisa::compute::DeviceMemoryInfo>();
  const auto telemetry = query_planner_budget_telemetry(
      target_scene.device, peak_os_budget_bytes,
      options.gpu_budget_bytes > 0ull
          ? std::optional{options.gpu_budget_bytes}
          : std::nullopt);
  const auto steady = compute_steady_local_ceiling(telemetry);
  if (steady.health == BudgetHealth::zero_budget_emergency) {
    LUISA_INFO(
        "[ResidencyPlanner] Stage-B BLAS admission: health={} reason={} "
        "incoming_blas={} admit_all=false",
        budget_health_name(steady.health), steady.reason, incoming);
    return false;
  }

  std::uint64_t credit_needed = base_credit_needed;
  if (steady.health == BudgetHealth::conservative_fallback &&
      options.gpu_budget_bytes > 0ull) {
    if (!mapped && total > options.gpu_budget_bytes) {
      return false;
    }
    credit_needed = total - std::min(total, options.gpu_budget_bytes);
  }

  std::uint64_t headroom = steady.live_headroom_bytes;
  if (info && info->free_bytes.has_value()) {
    headroom = std::min(headroom, *info->free_bytes);
  }
  const auto scene_reserve = target_scene.ooc_post_geometry_reserve;
  bool admit = fits_resident_blas(
      credit_needed, credit, incoming, headroom, scene_reserve);
  if (steady.health == BudgetHealth::conservative_fallback &&
      options.gpu_budget_bytes > 0ull &&
      incoming > steady.live_headroom_bytes) {
    admit = false;
  }
  const auto usage = telemetry.local_usage_bytes.value_or(0ull);
  const auto budget = telemetry.local_budget_bytes.value_or(0ull);
  LUISA_INFO("OocAccelCache: host_backed_bytes={} credit_granted_bytes={} credit_needed_bytes={} "
             "incoming_blas_bytes={} os_usage_bytes={} os_budget_bytes={} "
             "os_cap_bytes={} scene_reserve_bytes={} admit_all={}",
             mapped, credit, credit_needed, incoming, usage,
             budget, steady.steady_local_ceiling_bytes, scene_reserve, admit);
  LUISA_INFO(
      "[ResidencyPlanner] Stage-B BLAS admission: health={} reason={} steady_ceiling={} "
      "headroom={} incoming={} scene_reserve={} credit_needed={} credit={} admit_all={}",
      budget_health_name(steady.health), steady.reason,
      steady.steady_local_ceiling_bytes, headroom, incoming, scene_reserve,
      credit_needed, credit, admit);
  return admit;
}

void OocAccelCache::Impl::prepare_initial_residency(SceneData &target_scene,
                               luisa::compute::Stream &stream) {
  std::lock_guard lock{mutex};
  scene = &target_scene;
  if (const auto info = target_scene.device.query<luisa::compute::DeviceMemoryInfo>();
      info && info->local_budget_bytes.has_value()) {
    peak_os_budget_bytes =
        std::max(peak_os_budget_bytes, *info->local_budget_bytes);
  }
  stats.full_residency = false;
  stats.host_geometry_full_residency = false;
  std::uint64_t pinned_count = 0ull;
  std::vector<std::uint32_t> init_indices;
  init_indices.reserve(geometries.size());
  std::vector<bool> planned(geometries.size(), false);
  std::uint64_t planned_bytes = 0ull;

  stats.required_resident_geometries = 0u;
  for (auto &entry : geometries) {
    if (entry.external) { continue; }
    if (entry.pin == OocGeometryPin::required ||
        (options.pin_auxiliary_geometries && entry.pin == OocGeometryPin::auxiliary)) {
      if (entry.pin == OocGeometryPin::required) {
        ++stats.required_resident_geometries;
      }
      ++pinned_count;
      init_indices.push_back(entry.geometry_index);
      planned[entry.geometry_index] = true;
      planned_bytes += entry.charged_as_size;
    }
  }
  stats.pinned_geometries = pinned_count;
  stats.ooc_eligible_geometries =
      stats.total_geometries > pinned_count
          ? (stats.total_geometries - pinned_count)
          : 0ull;

  // The usual warm-up and demand eviction policy remains in effect
  // whenever even one unpinned BLAS would still require paging.
  const bool admit_all = can_admit_all(target_scene);
  if (!admit_all) {
    if (!platform::execution_policy(target_scene.device).is_cpu() &&
        (options.gpu_budget_bytes == 0ull ||
         options.gpu_budget_bytes >= planner_synthetic_budget_threshold_bytes)) {
      auto telemetry = query_planner_budget_telemetry(
          target_scene.device, peak_os_budget_bytes,
          options.gpu_budget_bytes > 0ull
              ? std::optional{options.gpu_budget_bytes}
              : std::nullopt);
      telemetry.allow_headroom_expansion =
          !options.initial_resident_limit.has_value();
      // Local SVM buffers uploaded during Stage B are already included in live local_usage_bytes.
      const auto ledger =
          target_scene.vram_plan.initialized
              ? target_scene.vram_plan.current_ledger(
                    telemetry.local_usage_bytes.value_or(0ull),
                    0ull,
                    stats.total_charged_blas_bytes -
                        std::min(stats.total_charged_blas_bytes,
                                 stats.resident_blas_bytes))
              : build_stage_lifetime_ledger(
                    telemetry.local_usage_bytes.value_or(0ull),
                    0ull,
                    stats.total_charged_blas_bytes -
                        std::min(stats.total_charged_blas_bytes,
                                 stats.resident_blas_bytes),
                    StageCLedgerInputs{},
                    StageDLedgerInputs{});
      const auto decision =
          plan_vram_residency(telemetry, ledger, /*ooc_enabled=*/true);
      options.gpu_budget_bytes = decision.effective_ooc_blas_budget_bytes;
      stats.gpu_budget_bytes = decision.effective_ooc_blas_budget_bytes;
      LUISA_INFO(
          "[ResidencyPlanner] Stage-B partial OOC BLAS budget: effective={} "
          "explicit_honored={} policy_reason={} post_blas_reserve={}",
          options.gpu_budget_bytes, decision.explicit_budget_honored,
          decision.policy_reason, decision.post_blas_reserve_bytes);
    }
    build_paging_proxies(stream);
  }
  const auto warm_limit = options.initial_resident_limit.value_or(0u);
  std::uint32_t warmed_ooc = 0u;
  for (auto &entry : geometries) {
    if (!admit_all && warmed_ooc >= warm_limit) {
      break;
    }
    if (planned[entry.geometry_index] || entry.resident) {
      continue;
    }
    if (admit_all ||
        stats.resident_blas_bytes + planned_bytes + entry.charged_as_size <=
            options.gpu_budget_bytes) {
      init_indices.push_back(entry.geometry_index);
      planned[entry.geometry_index] = true;
      planned_bytes += entry.charged_as_size;
      ++warmed_ooc;
    }
  }
  {
    char plan_buf[192];
    std::snprintf(
        plan_buf, sizeof(plan_buf),
        "ooc_init_residency_plan pinned=%llu total_init=%zu planned_mib=%.1f",
        static_cast<unsigned long long>(pinned_count), init_indices.size(),
        static_cast<double>(planned_bytes) / (1024.0 * 1024.0));
    trace_vram(device, plan_buf, nullptr);
  }
  if (!init_indices.empty()) {
    import_geometries_batch_unlocked(init_indices, stream);
  }
  stats.initial_resident_geometries = static_cast<std::uint64_t>(init_indices.size());
  stream << luisa::compute::synchronize();
  // Freeze the shader choice before TLAS emplacement. A normal warm-up,
  // manual pin or temporary eager restore must never switch a paging scene
  // to non-paging shaders. No demand service can evict a mesh in this mode.
  stats.full_residency =
      admit_all && stats.initial_resident_geometries == stats.total_geometries &&
      stats.resident_blas_bytes == stats.total_charged_blas_bytes &&
      std::all_of(geometries.begin(), geometries.end(), [&](const auto &entry) {
        const auto g = entry.geometry_index;
        if (entry.external) { return true; }
        return entry.resident && g < resident_flags_host.size() &&
               resident_flags_host[g] != 0u && g < target_scene.geometries.size() &&
               target_scene.geometries[g].mesh;
      });
  // Never omit evictable proxies on the basis of a forecast alone.
  // All primary and auxiliary TLAS placements are made after this point.
  if (!stats.full_residency) { build_paging_proxies(stream); }
  stats.host_geometry_full_residency =
      stats.full_residency && target_scene.shader_runtime &&
      target_scene.shader_runtime->geometry &&
      target_scene.shader_runtime->geometry->host_backed_bytes != 0u;
}

[[nodiscard]] std::uint64_t OocAccelCache::Impl::trim_to_target_bytes(
    std::uint64_t target_resident_bytes,
    luisa::compute::Stream &stream,
    bool allow_disable_full_residency) {
  std::lock_guard lock{mutex};
  if (!supported || scene == nullptr || geometries.empty() ||
      stats.resident_blas_bytes <= target_resident_bytes) {
    return 0ull;
  }
  if (stats.full_residency && !allow_disable_full_residency) {
    return 0ull;
  }

  const bool was_full_residency = stats.full_residency;
  if (was_full_residency) {
    build_paging_proxies(stream);
  }

  std::vector<bool> chosen_victim(geometries.size(), false);
  std::vector<std::uint32_t> victims;
  std::uint64_t planned_free_bytes = 0ull;

  while (stats.resident_blas_bytes - planned_free_bytes >
         target_resident_bytes) {
    std::int64_t best_idx = -1;
    double best_score = -1.0;
    std::uint64_t best_size = 0ull;
    for (std::size_t g = 0u; g < geometries.size(); ++g) {
      const auto &cand = geometries[g];
      if (cand.external || !cand.resident || chosen_victim[g]) {
        continue;
      }
      if (cand.pin == OocGeometryPin::required ||
          (options.pin_auxiliary_geometries &&
           cand.pin == OocGeometryPin::auxiliary)) {
        continue;
      }
      if (!cand.has_memory_archive && !cand.has_disk_archive) {
        continue;
      }
      if (caps.requires_geometry_rebind &&
          (g >= scene->geometries.size() ||
           !scene->geometries[g].positions ||
           !scene->geometries[g].triangles)) {
        continue;
      }
      const double age = static_cast<double>(
          service_step >= cand.last_used_step
              ? (service_step - cand.last_used_step)
              : 0ull);
      const double size_units =
          static_cast<double>(
              std::max<std::uint64_t>(cand.charged_as_size, 65536ull)) /
          65536.0;
      const double freq_weight =
          1.0 + static_cast<double>(cand.recent_use_hits) +
          2.0 * static_cast<double>(cand.reimport_count);
      const double score = (age * std::pow(size_units, 0.75)) / freq_weight;
      if (best_idx < 0 || score > best_score ||
          (score == best_score &&
           (cand.last_used_step <
                geometries[static_cast<std::size_t>(best_idx)].last_used_step ||
            (cand.last_used_step ==
                 geometries[static_cast<std::size_t>(best_idx)].last_used_step &&
             cand.charged_as_size > best_size)))) {
        best_idx = static_cast<std::int64_t>(g);
        best_score = score;
        best_size = cand.charged_as_size;
      }
    }
    if (best_idx < 0) {
      break;
    }
    const auto vg = static_cast<std::uint32_t>(best_idx);
    chosen_victim[vg] = true;
    victims.push_back(vg);
    planned_free_bytes += geometries[vg].charged_as_size;
  }

  if (victims.empty()) {
    return 0ull;
  }

  const auto t_ev0 = std::chrono::steady_clock::now();
  if (was_full_residency) {
    stats.full_residency = false;
    stats.host_geometry_full_residency = false;
  }

  bool touched_main = false;
  bool touched_ao = false;
  luisa::vector<std::uint64_t> victim_handles;
  victim_handles.reserve(victims.size());
  for (const auto vg : victims) {
    auto &v = geometries[vg];
    if (vg < scene->geometries.size() && scene->geometries[vg].mesh) {
      victim_handles.push_back(scene->geometries[vg].mesh.handle());
    }
    set_instance_bindings_for_geometry(v, false, touched_main, touched_ao);
    v.resident = false;
    v.ever_evicted = true;
    v.last_evicted_step = service_step;
    if (vg < resident_flags_host.size()) {
      resident_flags_host[vg] = 0u;
    }
    stats.resident_blas_bytes -=
        std::min<std::uint64_t>(stats.resident_blas_bytes, v.charged_as_size);
    ++stats.evictions;
  }
  if (ext != nullptr && !victim_handles.empty()) {
    ext->release_mesh_blas_batch(stream.handle(), victim_handles);
  }
  for (const auto vg : victims) {
    if (vg < scene->geometries.size()) {
      scene->geometries[vg].mesh = luisa::compute::Mesh{};
    }
  }
  if (gpu_tables_uploaded && resident_flags_gpu &&
      !resident_flags_host.empty()) {
    stream << resident_flags_gpu.copy_from(luisa::span{resident_flags_host});
  }
  rebuild_dirty_tlases_unlocked(stream, touched_main, touched_ao);
  stream << luisa::compute::synchronize();
  stats.evict_ms += blas_storage::steady_ms_since(t_ev0);
  LUISA_INFO(
      "[ResidencyPlanner] OOC BLAS trim: victims={} freed_bytes={} resident_blas_bytes={} "
      "target_bytes={} full_residency_before={} full_residency_after={}",
      victims.size(), planned_free_bytes, stats.resident_blas_bytes,
      target_resident_bytes, was_full_residency, stats.full_residency);
  return planned_free_bytes;
}

void OocAccelCache::Impl::upload_device_tables(luisa::compute::Stream &stream) {
  std::lock_guard lock{mutex};
  if (geometries.empty()) {
    return;
  }
  const auto n = geometries.size();
  proxy_bounds_gpu = device.create_buffer<luisa::float4>(n * 2u);
  resident_flags_gpu = device.create_buffer<luisa::uint>(n);
  demand_counts_gpu = device.create_buffer<luisa::uint>(n);
  const auto bitset_words = std::max<std::size_t>((n + 31u) / 32u, 1u);
  resident_used_bitset_gpu = device.create_buffer<luisa::uint>(bitset_words);
  aux_demand_counts_gpu = device.create_buffer<luisa::uint>(n);
  demand_counts_host.assign(n, 0u);
  resident_used_bitset_host.assign(bitset_words, 0u);
  aux_demand_counts_host.assign(n, 0u);

  clear_u32_buffer_shader = vt_clear::compile(
      device, "ooc_accel_clear_u32");

  stream << proxy_bounds_gpu.copy_from(luisa::span{proxy_bounds_host})
         << resident_flags_gpu.copy_from(luisa::span{resident_flags_host})
         << vt_clear::dispatch(clear_u32_buffer_shader, demand_counts_gpu,
                               static_cast<luisa::uint>(n))
         << vt_clear::dispatch(clear_u32_buffer_shader,
                               resident_used_bitset_gpu,
                               static_cast<luisa::uint>(bitset_words))
         << vt_clear::dispatch(clear_u32_buffer_shader, aux_demand_counts_gpu,
                               static_cast<luisa::uint>(n));
  gpu_tables_uploaded = true;
}

void OocAccelCache::Impl::apply_resident_used_bitset_locked(std::uint64_t stamp_step) noexcept {
  if (geometries.empty() || resident_used_bitset_host.empty()) {
    return;
  }
  const std::size_t n = geometries.size();
  for (std::size_t wi = 0u; wi < resident_used_bitset_host.size(); ++wi) {
    luisa::uint word = resident_used_bitset_host[wi];
    while (word != 0u) {
      const std::size_t bit = static_cast<std::size_t>(std::countr_zero(word));
      word &= (word - 1u);
      const std::size_t g = (wi << 5u) + bit;
      if (g >= n) {
        break;
      }
      auto &entry = geometries[g];
      if (entry.resident) {
        entry.last_used_step = stamp_step;
        ++entry.recent_use_hits;
      }
    }
  }
}

void OocAccelCache::Impl::service_demands_locked(
    luisa::compute::Stream &stream,
    std::vector<std::pair<std::uint32_t, std::uint32_t>> &demands,
    bool from_aux) noexcept {
  [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.ooc.service_geometry");
  if (scene == nullptr || geometries.empty() || demands.empty()) {
    return;
  }
  ++service_step;
  if (from_aux) {
    ++stats.aux_service_passes;
  } else {
    ++stats.demand_service_passes;
  }
  if ((service_step & 7ull) == 0ull) {
    for (auto &entry : geometries) {
      entry.recent_use_hits = (entry.recent_use_hits * 3u) / 4u;
    }
  }
  apply_resident_used_bitset_locked(service_step);

  std::vector<bool> demanded_now(geometries.size(), false);
  std::vector<std::uint32_t> weights(geometries.size(), 0u);
  std::vector<std::uint32_t> missing;
  missing.reserve(demands.size());
  for (const auto &[g, weight] : demands) {
    if (g >= geometries.size() || weight == 0u) {
      continue;
    }
    demanded_now[g] = true;
    weights[g] = std::max(weights[g], weight);
    auto &entry = geometries[g];
    if (entry.resident) {
      entry.last_used_step = service_step;
      ++entry.recent_use_hits;
    } else {
      missing.push_back(g);
    }
  }
  if (missing.empty()) {
    return;
  }

  // Sort by demand density (hits per byte of unpacked BLAS) descending so
  // tiny hot meshes load immediately while avoiding starving budget on huge
  // lightly-hit meshes.
  std::sort(missing.begin(), missing.end(), [&](std::uint32_t a, std::uint32_t b) {
    const double da =
        static_cast<double>(weights[a]) /
        static_cast<double>(std::max<std::uint64_t>(geometries[a].charged_as_size, 65536ull));
    const double db =
        static_cast<double>(weights[b]) /
        static_cast<double>(std::max<std::uint64_t>(geometries[b].charged_as_size, 65536ull));
    if (da != db) {
      return da > db;
    }
    const auto wa = weights[a];
    const auto wb = weights[b];
    if (wa != wb) {
      return wa > wb;
    }
    return a < b;
  });

  std::uint64_t os_usage_bytes = 0ull;
  std::uint64_t os_budget_bytes = 0ull;
  const auto measured = query_os_local_vram(device, os_usage_bytes, os_budget_bytes);
  peak_os_budget_bytes = std::max(peak_os_budget_bytes, os_budget_bytes);
  const auto capacity = ooc_import_capacity(
      peak_os_budget_bytes, measured ? std::optional{os_budget_bytes} : std::nullopt,
      os_usage_bytes, options.gpu_budget_bytes);
  const auto os_hard_cap = capacity.os_hard_cap.value_or(0ull);
  const auto step_import_cap = capacity.step_import_cap;

  const std::size_t max_imports =
      std::max<std::size_t>(1u, options.max_imports_per_step);
  if (missing.size() > max_imports) {
    missing.resize(max_imports);
  }
  // Admit one indivisible geometry even when it exceeds the batch limit.
  if (missing.size() > 1u) {
    std::uint64_t cumulative = geometries[missing[0]].charged_as_size;
    std::size_t keep = 1u;
    while (keep < missing.size()) {
      const std::uint64_t next_sz = geometries[missing[keep]].charged_as_size;
      if (cumulative + next_sz > step_import_cap) {
        break;
      }
      cumulative += next_sz;
      ++keep;
    }
    missing.resize(keep);
  }

  // Detect ping-pong thrashing (a geometry re-requested within 8 steps of
  // eviction) and temporarily pin both it and currently demanded/used
  // co-resident geometries with staggered horizons so overlapping meshes make
  // forward progress instead of sawtooth eviction cliffs.
  bool thrash_detected = false;
  const std::uint64_t base_thrash_pin =
      std::max<std::uint64_t>(static_cast<std::uint64_t>(options.lru_pin_steps) * 2ull,
                              16ull);
  for (const auto g : missing) {
    auto &entry = geometries[g];
    if (entry.ever_evicted && (service_step - entry.last_evicted_step) <= 8ull) {
      thrash_detected = true;
      const auto horizon =
          service_step + base_thrash_pin + (static_cast<std::uint64_t>(g) % 5ull);
      entry.thrash_pin_until = std::max<std::uint64_t>(entry.thrash_pin_until, horizon);
    }
  }
  if (thrash_detected) {
    ++stats.thrash_guard_expansions;
    for (std::size_t g = 0u; g < geometries.size(); ++g) {
      auto &entry = geometries[g];
      if (entry.resident &&
          (demanded_now[g] || entry.last_used_step == service_step)) {
        const auto horizon =
            service_step + base_thrash_pin + (static_cast<std::uint64_t>(g) % 5ull);
        entry.thrash_pin_until = std::max<std::uint64_t>(entry.thrash_pin_until, horizon);
      }
    }
  }

  std::uint64_t incoming_bytes = 0ull;
  for (const auto g : missing) {
    incoming_bytes += geometries[g].charged_as_size;
  }

  const std::uint64_t hard_cap_bytes =
      (options.gpu_budget_bytes > 0ull)
          ? std::max<std::uint64_t>(options.gpu_budget_bytes * 2ull,
                                    options.gpu_budget_bytes + (512ull << 20u))
          : std::numeric_limits<std::uint64_t>::max();

  // Select GDSF victims when incoming + resident exceeds budget.
  std::vector<std::uint32_t> victims;
  std::uint64_t planned_free_bytes = 0ull;
  std::vector<bool> chosen_victim(geometries.size(), false);
  const auto select_victim = [&](bool respect_soft_pin,
                                 bool respect_thrash_pin,
                                 bool allow_pinned) -> std::int64_t {
    std::int64_t best_idx = -1;
    double best_score = -1.0;
    for (std::size_t g = 0u; g < geometries.size(); ++g) {
      const auto &cand = geometries[g];
      if (cand.external || !cand.resident || chosen_victim[g] || demanded_now[g] ||
          cand.pin == OocGeometryPin::required) {
        continue;
      }
      if (!allow_pinned && options.pin_auxiliary_geometries &&
          cand.pin == OocGeometryPin::auxiliary) {
        continue;
      }
      if (respect_thrash_pin && service_step < cand.thrash_pin_until) {
        continue;
      }
      if (respect_soft_pin &&
          (service_step - cand.last_loaded_step) < options.lru_pin_steps) {
        continue;
      }
      const double age = static_cast<double>(
          service_step >= cand.last_used_step ? (service_step - cand.last_used_step) : 0ull);
      const double size_units =
          static_cast<double>(std::max<std::uint64_t>(cand.charged_as_size, 65536ull)) /
          65536.0;
      const double freq_weight =
          1.0 + static_cast<double>(cand.recent_use_hits) +
          2.0 * static_cast<double>(cand.reimport_count);
      const double score = (age * std::pow(size_units, 0.75)) / freq_weight;
      if (best_idx < 0 || score > best_score ||
          (score == best_score &&
           cand.last_used_step <
               geometries[static_cast<std::size_t>(best_idx)].last_used_step)) {
        best_idx = static_cast<std::int64_t>(g);
        best_score = score;
      }
    }
    return best_idx;
  };

  while (stats.resident_blas_bytes + incoming_bytes - planned_free_bytes >
         options.gpu_budget_bytes) {
    std::int64_t v = select_victim(true, true, false);
    if (v < 0 && !thrash_detected) {
      v = select_victim(false, true, false);
    }
    if (v < 0) {
      // Co-residency guard: all other resident meshes are currently active or
      // thrash-pinned; allow temporary co-residency over soft budget.
      break;
    }
    const auto vg = static_cast<std::uint32_t>(v);
    chosen_victim[vg] = true;
    victims.push_back(vg);
    planned_free_bytes += geometries[vg].charged_as_size;
  }

  // Hard VRAM cap guard: never let thrash-pinning expand resident BLASes past
  // physical OS VRAM budget or twice the configured OOC budget.
  const std::uint64_t os_emergency_cap =
      (capacity.os_hard_cap.has_value()) ? (os_hard_cap + (256ull << 20u)) : 0ull;
  const std::uint64_t os_evict_floor =
      (os_emergency_cap > 0ull && os_usage_bytes > os_emergency_cap)
          ? (256ull << 20u)
          : (options.gpu_budget_bytes > 0ull
                 ? std::min<std::uint64_t>(
                       options.gpu_budget_bytes,
                       std::max<std::uint64_t>(options.gpu_budget_bytes / 2ull,
                                               512ull << 20u))
                 : (512ull << 20u));
  const auto over_hard_ceiling = [&]() noexcept {
    if (stats.resident_blas_bytes + incoming_bytes <= planned_free_bytes) {
      return false;
    }
    const std::uint64_t projected_resident =
        stats.resident_blas_bytes + incoming_bytes - planned_free_bytes;
    if (projected_resident > hard_cap_bytes) {
      return true;
    }
    if (capacity.os_hard_cap.has_value() &&
        projected_resident > os_evict_floor &&
        (os_usage_bytes + incoming_bytes > os_hard_cap + planned_free_bytes)) {
      return true;
    }
    return false;
  };
  while (over_hard_ceiling()) {
    std::int64_t v = select_victim(false, false, false);
    if (v < 0) {
      v = select_victim(false, false, true);
    }
    if (v < 0) {
      // The remaining handles must stay resident. Retry lower-priority
      // demands on later passes rather than importing the entire batch.
      while (missing.size() > 1u && over_hard_ceiling()) {
        incoming_bytes -= geometries[missing.back()].charged_as_size;
        missing.pop_back();
      }
      break;
    }
    const auto vg = static_cast<std::uint32_t>(v);
    chosen_victim[vg] = true;
    victims.push_back(vg);
    planned_free_bytes += geometries[vg].charged_as_size;
  }

  // Single-phase Eviction + Batched Import + Single TLAS Rebuild:
  // Because the preceding demand readback already executed synchronize(),
  // victim BLASes have no in-flight GPU work. Rebind victim TLAS/AO slots to
  // proxies, batch-release BLAS backing geometry on backends that require
  // explicit sync (HIP), destroy victim Mesh objects, batch-import incoming
  // meshes, and rebuild dirty TLASes ONCE.
  if (const char *vram_trace = std::getenv("PSYCLES_VRAM_TRACE");
      vram_trace != nullptr && std::strcmp(vram_trace, "1") == 0) {
    LUISA_INFO(
        "[VRAM] ooc_service step={} missing={} incoming_mib={:.1f} victims={} "
        "free_mib={:.1f} resident_mib={:.1f} os_usage_mib={:.1f} "
        "os_hard_cap_mib={:.1f} auxiliary={}",
        service_step, missing.size(),
        static_cast<double>(incoming_bytes) / (1024.0 * 1024.0),
        victims.size(),
        static_cast<double>(planned_free_bytes) / (1024.0 * 1024.0),
        static_cast<double>(stats.resident_blas_bytes) / (1024.0 * 1024.0),
        static_cast<double>(os_usage_bytes) / (1024.0 * 1024.0),
        static_cast<double>(os_hard_cap) / (1024.0 * 1024.0), from_aux);
  }
  bool touched_main = false;
  bool touched_ao = false;
  if (!victims.empty()) {
    const auto t_ev0 = std::chrono::steady_clock::now();
    luisa::vector<std::uint64_t> victim_handles;
    victim_handles.reserve(victims.size());
    for (const auto vg : victims) {
      auto &v = geometries[vg];
      if (scene->geometries[vg].mesh) {
        victim_handles.push_back(scene->geometries[vg].mesh.handle());
      }
      set_instance_bindings_for_geometry(v, false, touched_main, touched_ao);
      v.resident = false;
      v.ever_evicted = true;
      v.last_evicted_step = service_step;
      resident_flags_host[vg] = 0u;
      stats.resident_blas_bytes -=
          std::min<std::uint64_t>(stats.resident_blas_bytes, v.charged_as_size);
      ++stats.evictions;
    }
    if (ext != nullptr && !victim_handles.empty()) {
      ext->release_mesh_blas_batch(stream.handle(), victim_handles);
    }
    for (const auto vg : victims) {
      scene->geometries[vg].mesh = luisa::compute::Mesh{};
    }
    stream << luisa::compute::synchronize();
    stats.evict_ms += blas_storage::steady_ms_since(t_ev0);
  }

  import_geometries_batch_unlocked(missing, stream);
  for (const auto g : missing) {
    set_instance_bindings_for_geometry(geometries[g], true, touched_main,
                                       touched_ao);
  }
  if (gpu_tables_uploaded) {
    stream << resident_flags_gpu.copy_from(luisa::span{resident_flags_host});
  }
  rebuild_dirty_tlases_unlocked(stream, touched_main, touched_ao);
  stream << luisa::compute::synchronize();
}

void OocAccelCache::Impl::ensure_all_resident_eager(SceneData &target_scene) {
  std::lock_guard lock{mutex};
  scene = &target_scene;
  if (geometries.empty()) {
    return;
  }
  std::vector<std::uint32_t> eager_indices;
  eager_indices.reserve(geometries.size());
  for (auto &entry : geometries) {
    if (!entry.resident) {
      eager_indices.push_back(entry.geometry_index);
    }
  }
  if (eager_indices.empty()) {
    return;
  }
  auto stream = device.create_stream();
  import_geometries_batch_unlocked(eager_indices, stream);
  bool touched_main = false;
  bool touched_ao = false;
  for (const auto g : eager_indices) {
    set_instance_bindings_for_geometry(geometries[g], true, touched_main,
                                       touched_ao);
  }
  if (gpu_tables_uploaded) {
    stream << resident_flags_gpu.copy_from(luisa::span{resident_flags_host});
  }
  rebuild_dirty_tlases_unlocked(stream, touched_main, touched_ao);
  stream << luisa::compute::synchronize();
}

namespace {

class OocAccelWavefrontExtensionHandler final
    : public luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler {

private:
  std::shared_ptr<OocAccelCache> _cache;
  const OocAccelCache::CollectShader *_collect_shader{nullptr};
  const OocAccelCache::FilterReadyShader *_filter_shader{nullptr};

public:
  OocAccelWavefrontExtensionHandler(
      std::shared_ptr<OocAccelCache> cache,
      const OocAccelCache::CollectShader *collect_shader,
      const OocAccelCache::FilterReadyShader *filter_shader) noexcept
      : _cache{std::move(cache)},
        _collect_shader{collect_shader},
        _filter_shader{filter_shader} {}

  [[nodiscard]] luisa::string_view name() const noexcept override {
    return ooc_accel_extension_schema;
  }

  [[nodiscard]] luisa::compute::coro::WavefrontCoroExtensionExecution
  execution() const noexcept override {
    return luisa::compute::coro::WavefrontCoroExtensionExecution::stage;
  }

  [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override {
    return true;
  }

  [[nodiscard]] bool prefer_deferred_entry_drain() const noexcept override {
    return _cache && _cache->prefer_deferred_entry_drain();
  }

  [[nodiscard]] bool supports_filtered_advance() const noexcept override {
    return _filter_shader != nullptr;
  }

  void encode_advance_filter(
      const luisa::compute::coro::WavefrontCoroAdvanceFilterContext &ctx)
      noexcept override {
    if (_cache && _filter_shader != nullptr && ctx.frame_count > 0u) {
      _cache->encode_wavefront_filter_ready(ctx, *_filter_shader);
    }
  }

  void dispatch(
      const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx)
      noexcept override {
    if (!_cache || _collect_shader == nullptr || ctx.frame_count == 0u) {
      return;
    }
    _cache->dispatch_wavefront_collect(ctx, *_collect_shader);
    if (ctx.command_list != nullptr && !ctx.command_list->empty()) {
      // service_demands() synchronously reads and resets demand_counts_gpu on
      // ctx.stream, so any batched collect commands must be submitted first.
      ctx.stream << ctx.command_list->commit();
    }
    _cache->service_demands(ctx.stream);
  }
};

} // namespace

OocAccelCache::OocAccelCache(luisa::compute::Device device,
                             const OocAccelCacheOptions &options)
    : _impl{std::make_unique<Impl>(std::move(device), options)} {}

OocAccelCache::~OocAccelCache() noexcept = default;

bool OocAccelCache::supported() const noexcept { return _impl->supported; }

bool OocAccelCache::has_ooc_geometries() const noexcept {
  return _impl->supported && _impl->stats.ooc_eligible_geometries > 0ull &&
         !_impl->stats.full_residency;
}

std::uint64_t OocAccelCache::peak_os_budget_bytes() const noexcept {
  std::lock_guard lock{_impl->mutex};
  return _impl->peak_os_budget_bytes;
}

void OocAccelCache::set_effective_gpu_budget_bytes(
    std::uint64_t bytes) noexcept {
  std::lock_guard lock{_impl->mutex};
  _impl->options.gpu_budget_bytes = bytes;
  _impl->stats.gpu_budget_bytes = bytes;
}

std::uint64_t OocAccelCache::trim_to_target_bytes(
    std::uint64_t target_resident_bytes,
    luisa::compute::Stream &stream,
    bool allow_disable_full_residency) {
  return _impl->trim_to_target_bytes(
      target_resident_bytes, stream, allow_disable_full_residency);
}

const OocAccelCacheOptions &OocAccelCache::options() const noexcept {
  return _impl->options;
}

void OocAccelCache::build_and_archive_all(
    SceneData &scene, luisa::compute::Stream &stream,
    std::span<const OocAccelGeometryInit> inits) {
  _impl->build_and_archive_all(scene, stream, inits);
}

bool OocAccelCache::prepare_paging_proxies() {
  std::lock_guard lock{_impl->mutex};
  if (_impl->proxy_aabbs || !_impl->stats.total_geometries) { return false; }
  // The final geometry budget is not known at archive time. Complete these
  // builds before the placement pass accounts for their actual footprint.
  auto stream = _impl->device.create_stream();
  _impl->build_paging_proxies(stream);
  return true;
}

void OocAccelCache::pin_geometry(std::uint32_t geometry_index, OocGeometryPin pin) noexcept {
  std::lock_guard lock{_impl->mutex};
  if (geometry_index < _impl->geometries.size()) {
    auto &current = _impl->geometries[geometry_index].pin;
    current = std::max(current, pin);
  }
}

bool OocAccelCache::has_archive(std::uint32_t geometry_index) const noexcept {
  std::lock_guard lock{_impl->mutex};
  if (geometry_index >= _impl->geometries.size()) {
    return false;
  }
  const auto &entry = _impl->geometries[geometry_index];
  return entry.has_memory_archive || entry.has_disk_archive;
}

void OocAccelCache::prepare_initial_residency(SceneData &scene,
                                              luisa::compute::Stream &stream) {
  _impl->prepare_initial_residency(scene, stream);
}

void OocAccelCache::register_tlas_instance(std::uint32_t geometry_index,
                                           std::uint32_t accel_index) noexcept {
  std::lock_guard lock{_impl->mutex};
  if (geometry_index < _impl->geometries.size()) {
    _impl->geometries[geometry_index].tlas_instances.push_back(accel_index);
  }
}

void OocAccelCache::register_ao_local_instance(
    std::uint32_t geometry_index, std::uint32_t ao_accel_index) noexcept {
  std::lock_guard lock{_impl->mutex};
  if (geometry_index < _impl->geometries.size()) {
    _impl->geometries[geometry_index].ao_local_instances.push_back(
        ao_accel_index);
  }
}

bool OocAccelCache::is_geometry_resident_host(
    std::uint32_t geometry_index) const noexcept {
  std::lock_guard lock{_impl->mutex};
  return geometry_index < _impl->geometries.size() &&
         _impl->geometries[geometry_index].resident;
}

const luisa::compute::ProceduralPrimitive &
OocAccelCache::proxy_primitive(std::uint32_t geometry_index) const noexcept {
  return _impl->geometries[geometry_index].proxy_primitive;
}

void OocAccelCache::upload_device_tables(luisa::compute::Stream &stream) {
  _impl->upload_device_tables(stream);
}

void OocAccelCache::ensure_all_resident_eager(SceneData &scene) {
  _impl->ensure_all_resident_eager(scene);
}

void OocAccelCache::service_demands(luisa::compute::Stream &stream) {
  std::lock_guard lock{_impl->mutex};
  if (_impl->stats.full_residency ||
      !_impl->gpu_tables_uploaded || _impl->geometries.empty()) {
    return;
  }
  const auto n = _impl->geometries.size();
  const auto bitset_words = _impl->resident_used_bitset_host.size();
  luisa::compute::CommandList cmds;
  cmds << _impl->demand_counts_gpu.copy_to(_impl->demand_counts_host.data())
       << _impl->resident_used_bitset_gpu.copy_to(
              _impl->resident_used_bitset_host.data())
       << vt_clear::dispatch(_impl->clear_u32_buffer_shader,
                             _impl->demand_counts_gpu,
                             static_cast<luisa::uint>(n))
       << vt_clear::dispatch(_impl->clear_u32_buffer_shader,
                             _impl->resident_used_bitset_gpu,
                             static_cast<luisa::uint>(bitset_words));
  stream << cmds.commit() << luisa::compute::synchronize();

  std::vector<std::pair<std::uint32_t, std::uint32_t>> demands;
  demands.resize(n);
  bool any_nonzero = false;
  for (std::size_t i = 0u; i < n; ++i) {
    demands[i] = {static_cast<std::uint32_t>(i), _impl->demand_counts_host[i]};
    any_nonzero |= (_impl->demand_counts_host[i] != 0u);
  }
  if (_impl->trace_primary_batch) {
    std::uint64_t valid_count = 0u;
    std::uint32_t printed = 0u;
    for (const auto &[id, count] : demands) {
      valid_count += count;
      if (count && printed < 8u) {
        LUISA_INFO("OOC queue demand geometry={} count={} resident={}", id, count,
                   _impl->resident_flags_host[id]);
        ++printed;
      }
    }
    LUISA_INFO("OOC queue valid demand count={}", valid_count);
  }
  if (any_nonzero) {
    _impl->service_demands_locked(stream, demands, false);
  } else {
    bool any_used = false;
    for (const auto w : _impl->resident_used_bitset_host) {
      any_used |= (w != 0u);
    }
    if (any_used) {
      ++_impl->service_step;
      _impl->apply_resident_used_bitset_locked(_impl->service_step);
    }
  }
}

void OocAccelCache::service_aux_misses(luisa::compute::Stream &stream) {
  std::lock_guard lock{_impl->mutex};
  if (_impl->stats.full_residency ||
      !_impl->gpu_tables_uploaded || _impl->geometries.empty()) {
    return;
  }
  const auto n = _impl->geometries.size();
  const auto bitset_words = _impl->resident_used_bitset_host.size();
  luisa::compute::CommandList cmds;
  cmds << _impl->aux_demand_counts_gpu.copy_to(
            _impl->aux_demand_counts_host.data())
       << _impl->resident_used_bitset_gpu.copy_to(
              _impl->resident_used_bitset_host.data())
       << vt_clear::dispatch(_impl->clear_u32_buffer_shader,
                             _impl->aux_demand_counts_gpu,
                             static_cast<luisa::uint>(n))
       << vt_clear::dispatch(_impl->clear_u32_buffer_shader,
                             _impl->resident_used_bitset_gpu,
                             static_cast<luisa::uint>(bitset_words));
  stream << cmds.commit() << luisa::compute::synchronize();

  std::vector<std::pair<std::uint32_t, std::uint32_t>> demands;
  demands.resize(n);
  bool any_set = false;
  for (std::size_t g = 0u; g < n; ++g) {
    const luisa::uint weight = _impl->aux_demand_counts_host[g];
    demands[g] = {static_cast<std::uint32_t>(g), weight};
    any_set |= (weight != 0u);
  }
  if (any_set) {
    _impl->service_demands_locked(stream, demands, true);
  } else {
    bool any_used = false;
    for (const auto w : _impl->resident_used_bitset_host) {
      any_used |= (w != 0u);
    }
    if (any_used) {
      ++_impl->service_step;
      _impl->apply_resident_used_bitset_locked(_impl->service_step);
    }
  }
}

luisa::compute::Bool OocAccelCache::is_resident(
    luisa::compute::Expr<luisa::uint> geometry_index) const noexcept {
  const auto n = static_cast<luisa::uint>(_impl->geometries.size());
  luisa::compute::Bool res = false;
  $if(geometry_index < n) {
    res = _impl->resident_flags_gpu->read(geometry_index) != 0u;
  };
  return res;
}

std::pair<luisa::compute::Float3, luisa::compute::Float3>
OocAccelCache::proxy_bounds(
    luisa::compute::Expr<luisa::uint> geometry_index) const noexcept {
  const auto base = geometry_index * 2u;
  const auto bmin = _impl->proxy_bounds_gpu->read(base).xyz();
  const auto bmax = _impl->proxy_bounds_gpu->read(base + 1u).xyz();
  return {bmin, bmax};
}

void OocAccelCache::record_resident_hit(
    luisa::compute::Expr<luisa::uint> geometry_index) const noexcept {
  const auto n = static_cast<luisa::uint>(_impl->geometries.size());
  $if(geometry_index < n) {
    const auto word = geometry_index >> 5u;
    const auto bit = 1u << (geometry_index & 31u);
    const auto prev = _impl->resident_used_bitset_gpu->read(word);
    $if((prev & bit) == 0u) {
      warp_aggregated_fetch_or(
          luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{
              _impl->resident_used_bitset_gpu},
          word, bit, _impl->warp_size);
    };
  };
}

void OocAccelCache::record_aux_miss(
    luisa::compute::Expr<luisa::uint> geometry_index) const noexcept {
  const auto n = static_cast<luisa::uint>(_impl->geometries.size());
  $if(geometry_index < n) {
    warp_aggregated_increment(
        luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{
            _impl->aux_demand_counts_gpu},
        geometry_index, _impl->warp_size);
  };
}

bool OocAccelCache::prefer_deferred_entry_drain() const noexcept {
  std::lock_guard lock{_impl->mutex};
  const auto budget = _impl->options.gpu_budget_bytes;
  if (budget == 0ull) {
    return false;
  }
  return _impl->stats.resident_blas_bytes * 100ull >= budget * 85ull;
}

const OocAccelCacheStats &OocAccelCache::stats() const noexcept {
  return _impl->stats;
}

std::string OocAccelCache::stats_json() const {
  std::lock_guard lock{_impl->mutex};
  auto snapshot = _impl->stats;
  query_os_local_vram(_impl->device, snapshot.os_vram_usage_bytes, snapshot.os_vram_budget_bytes);
  return snapshot.stats_json();
}

void OocAccelCache::encode_wavefront_filter_ready(
    const luisa::compute::coro::WavefrontCoroAdvanceFilterContext &ctx,
    const FilterReadyShader &filter_shader) noexcept {
  ctx.command_list << filter_shader(ctx.frame_buffer, ctx.frame_indices,
                                    _impl->resident_flags_gpu, ctx.ready_flags,
                                    ctx.frame_capacity, ctx.frame_count)
                          .dispatch(ctx.frame_count);
}

void OocAccelCache::dispatch_wavefront_collect(
    const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx,
    const CollectShader &collect_shader) {
  _impl->trace_primary_batch = _impl->queue_trace.dispatch("BLAS", ctx);
  if (ctx.command_list != nullptr) {
    *ctx.command_list << collect_shader(ctx.frame_buffer, ctx.frame_indices,
                                        _impl->demand_counts_gpu,
                                        ctx.frame_capacity, ctx.frame_count)
                             .dispatch(ctx.frame_count);
  } else {
    ctx.stream << collect_shader(ctx.frame_buffer, ctx.frame_indices,
                                 _impl->demand_counts_gpu,
                                 ctx.frame_capacity, ctx.frame_count)
                      .dispatch(ctx.frame_count);
  }
}

std::function<luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
    const luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
    const luisa::compute::coro::WavefrontCoroExtensionStage &)>
OocAccelCache::make_wavefront_extension_handler() {
  auto self = shared_from_this();
  return [self](const luisa::compute::coro::WavefrontCoroExtensionPrepareContext &ctx,
                const luisa::compute::coro::WavefrontCoroExtensionStage &stage)
      -> luisa::unique_ptr<
          luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler> {
    if (stage.extension == nullptr ||
        stage.extension->schema() != ooc_accel_extension_schema) {
      return nullptr;
    }
    const auto &geom_binding = stage.binding(ooc_accel_extension_binding);
    const auto pieces = geom_binding.pieces();
    const bool single_field =
        (pieces.size() == 1u) && pieces.front().access_chain.empty() &&
        !pieces.front().bit_offset.has_value() &&
        pieces.front().logical_type == pieces.front().physical_type;
    const std::size_t field_index =
        single_field ? pieces.front().field_index : 0u;
    const auto layout = ctx.frame_layout;
    const auto layout_hash = hash_frame_layout(layout);
    const blas_storage::CollectShaderKey key{
        .soa = ctx.global_memory_soa,
        .single_field = single_field,
        .field_index = field_index,
        .layout_hash = layout_hash,
        .frame_desc = single_field ? nullptr : &ctx.frame_desc,
        .boundary_index = (single_field || stage.boundary == nullptr)
                              ? 0u
                              : static_cast<luisa::uint>(stage.boundary->index)};

    const CollectShader *cached_collect = nullptr;
    const FilterReadyShader *cached_filter = nullptr;
    {
      std::lock_guard lock{self->_impl->mutex};
      for (const auto &entry : self->_impl->collect_shader_cache) {
        if (entry.key == key) {
          cached_collect = &entry.shader;
          cached_filter = &entry.filter_shader;
          break;
        }
      }
      if (cached_collect == nullptr) {
        const auto total_geoms =
            static_cast<luisa::uint>(self->_impl->geometries.size());
        const luisa::compute::coro::CoroSlotAccess *binding_ptr = &geom_binding;
        const luisa::compute::CoroFrameDesc *desc_ptr = &ctx.frame_desc;
        const auto fields = stage.dataflow != nullptr
                                ? stage.dataflow->reconstruct_slot_span()
                                : geom_binding.reconstruct_slots();
        luisa::vector<std::size_t> fields_copy{fields.begin(), fields.end()};
        auto emit_read_geom_id =
            [single_field, field_index, binding_ptr, desc_ptr,
             fields_copy = std::move(fields_copy), layout,
             frame_soa = ctx.global_memory_soa](
                const luisa::compute::ByteBufferVar &storage,
                const luisa::compute::UInt &idx,
                const luisa::compute::UInt &capacity) noexcept
            -> luisa::compute::UInt {
          if (single_field) {
            return layout.has_runtime_capacity()
                       ? luisa::compute::coro::coro_frame_read_field<luisa::uint>(
                             storage, idx, capacity, layout, frame_soa,
                             field_index)
                       : luisa::compute::coro::coro_frame_read_field<luisa::uint>(
                             storage, idx, layout, frame_soa, field_index);
          }
          auto frame = luisa::compute::CoroFrame::create(desc_ptr);
          if (layout.has_runtime_capacity()) {
            luisa::compute::coro::coro_frame_load_into(
                frame, storage, idx, capacity, layout, frame_soa, fields_copy,
                false, false);
          } else {
            luisa::compute::coro::coro_frame_load_into(
                frame, storage, idx, layout, frame_soa, fields_copy, false,
                false);
          }
          return binding_ptr->read<luisa::uint>(frame);
        };

        const auto warp_size = self->_impl->warp_size;
        luisa::compute::Kernel1D collect =
            [total_geoms, emit_read_geom_id, warp_size](
                luisa::compute::ByteBufferVar storage,
                luisa::compute::BufferUInt indices,
                luisa::compute::BufferUInt demand_counts,
                luisa::compute::UInt capacity,
                luisa::compute::UInt n) noexcept {
              luisa::compute::set_block_size(256u);
              const auto x = luisa::compute::dispatch_x();
              $if(x >= n) { $return(); };
              const auto idx = indices.read(x);
              const auto geom_id = emit_read_geom_id(storage, idx, capacity);
              $if(geom_id < total_geoms) {
                warp_aggregated_increment(demand_counts, geom_id, warp_size);
              };
            };

        luisa::compute::Kernel1D filter_ready =
            [total_geoms, emit_read_geom_id](
                luisa::compute::ByteBufferVar storage,
                luisa::compute::BufferUInt indices,
                luisa::compute::BufferUInt resident_flags,
                luisa::compute::BufferUInt ready_flags,
                luisa::compute::UInt capacity,
                luisa::compute::UInt n) noexcept {
              luisa::compute::set_block_size(256u);
              const auto x = luisa::compute::dispatch_x();
              $if(x >= n) { $return(); };
              const auto idx = indices.read(x);
              const auto geom_id = emit_read_geom_id(storage, idx, capacity);
              luisa::compute::UInt ready = luisa::compute::def(1u);
              $if(geom_id < total_geoms) {
                ready = luisa::compute::select(
                    0u, 1u, resident_flags.read(geom_id) != 0u);
              };
              ready_flags.write(x, ready);
            };

        auto &emplaced = self->_impl->collect_shader_cache.emplace_back(
            Impl::CollectShaderEntry{
                .key = key,
                .shader = ctx.device.compile(
                    collect, platform::with_cost_model_option(ctx.device, ctx.shader_option, "ooc_accel_collect")),
                .filter_shader = ctx.device.compile(
                    filter_ready, platform::with_cost_model_option(ctx.device, ctx.shader_option, "ooc_accel_filter_ready"))});
        cached_collect = &emplaced.shader;
        cached_filter = &emplaced.filter_shader;
      }
    }

    return luisa::make_unique<OocAccelWavefrontExtensionHandler>(
        self, cached_collect, cached_filter);
  };
}

} // namespace psycles::render::detail
