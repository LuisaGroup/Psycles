#include <psycles/platform/host_profiler.h>
#include "instance_partition_impl.h"

namespace psycles::render::detail {

std::string OocInstancePartitionStats::stats_json() const {
  std::ostringstream os;
  os << "{\"cells\":" << cells
     << ",\"records\":" << records
     << ",\"templates\":" << templates
     << ",\"active_slots\":" << active_slots
     << ",\"physical_banks\":" << physical_banks
     << ",\"page_max_records\":" << page_max_records
     << ",\"portable_record_capacity\":" << portable_record_capacity
     << ",\"coarse_budget_bytes\":" << coarse_budget_bytes
     << ",\"reserved_bytes\":" << reserved_bytes
     << ",\"fixed_bytes\":" << fixed_bytes
     << ",\"build_scratch_bytes\":" << build_scratch_bytes
     << ",\"upload_reserve_bytes\":" << upload_reserve_bytes
     << ",\"host_as_bytes\":" << host_as_bytes
     << ",\"host_as_scratch_bytes\":" << host_as_scratch_bytes
     << ",\"host_as_input_bytes\":" << host_as_input_bytes
     << ",\"host_hit_record_bytes\":" << host_hit_record_bytes
     << ",\"refit_requests\":" << refit_requests
     << ",\"loads\":" << loads
     << ",\"evictions\":" << evictions
     << ",\"demand_batches\":" << demand_batches
     << ",\"aux_miss_batches\":" << aux_miss_batches
     << ",\"instances_uploaded\":" << instances_uploaded
     << ",\"peak_slot_instances\":" << peak_slot_instances
     << ",\"tlas_build_ms\":" << tlas_build_ms << "}";
  return os.str();
}

OocInstancePartitionCache::OocInstancePartitionCache(
    luisa::compute::Device device,
    const OocInstancePartitionOptions &options,
    std::shared_ptr<const scene::InstancedPartitionSet> partition_set,
    luisa::vector<OocInstancePartitionTemplateInit> templates,
    std::shared_ptr<const TriangleSelfMap> triangle_self_map)
    : _impl{std::make_unique<Impl>(std::move(device), options,
                                  std::move(partition_set),
                                  std::move(templates))} {
  if (triangle_self_map) {
    const auto &offsets = triangle_self_map->geometry_offsets;
    for (const auto &tpl : _impl->templates) {
      if (std::find(offsets.begin(), offsets.end(), tpl.source_primitive_offset) != offsets.end()) {
        _triangle_self_map = std::move(triangle_self_map);
        break;
      }
    }
  }
}

OocInstancePartitionCache::~OocInstancePartitionCache() noexcept = default;

std::uint32_t OocInstancePartitionCache::cell_count() const noexcept {
  return _impl->cell_count;
}

RaySpatialGrid OocInstancePartitionCache::ray_spatial_grid() const noexcept {
  const auto &cells = _impl->partition_set->cells;
  const auto &first = cells.front();
  const auto point = [](const Vec3f &v) { return luisa::make_float3(v.x, v.y, v.z); };
  auto lower = point(first.bounds_min);
  auto upper = point(first.bounds_max);
  for (const auto &cell : cells) {
    const auto lo = point(cell.bounds_min);
    const auto hi = point(cell.bounds_max);
    for (unsigned axis = 0; axis < 3u; ++axis) {
      lower[axis] = std::min(lower[axis], lo[axis]);
      upper[axis] = std::max(upper[axis], hi[axis]);
    }
  }
  RaySpatialGrid grid{.minimum = lower};
  for (unsigned axis = 0; axis < 3u; ++axis) {
    const double extent = static_cast<double>(upper[axis]) - lower[axis];
    grid.inverse_extent[axis] = extent > 1.e-20 ? static_cast<float>(1.0 / extent) : 0.0f;
  }
  return grid;
}

std::uint32_t OocInstancePartitionCache::active_slots() const noexcept {
  return _impl->active_slots;
}

bool OocInstancePartitionCache::split_partition_trace() const noexcept {
  return _impl->split_trace;
}

bool OocInstancePartitionCache::all_cells_resident_eager() const noexcept {
  return _impl->cell_count <= _impl->active_slots;
}

const OocInstancePartitionStats &OocInstancePartitionCache::stats() const
    noexcept {
  return _impl->stats;
}

std::string OocInstancePartitionCache::stats_json() const {
  std::lock_guard lock{_impl->mutex};
  return _impl->stats.stats_json();
}

bool OocInstancePartitionCache::dispatch_telemetry_enabled() const noexcept {
  return _impl->telemetry.has_value();
}

bool OocInstancePartitionCache::sample_milestones_enabled() const noexcept {
  return _impl->milestones.has_value();
}

void OocInstancePartitionCache::change_sample_credit(
    luisa::compute::Expr<luisa::uint> sample, luisa::compute::Expr<luisa::uint> pixel,
    bool acquire) const noexcept {
  if (_impl->milestones) { _impl->milestones->change(sample, pixel, acquire); }
}

void OocInstancePartitionCache::begin_dispatch_telemetry(
    luisa::compute::Stream &stream, std::uint32_t first, std::uint32_t count,
    std::uint32_t pixels, bool staged) {
  std::lock_guard lock{_impl->mutex};
  if (_impl->telemetry) { _impl->telemetry->begin(_impl->cell_count); }
  if (_impl->page_lifetimes) { _impl->page_lifetimes->begin_epoch(); }
  if (_impl->milestones) { _impl->milestones->begin(stream, first, count, pixels, staged); }
}

void OocInstancePartitionCache::synchronize_sample_milestones(luisa::compute::Stream &stream) {
  std::lock_guard lock{_impl->mutex};
  const auto read_begin = std::chrono::steady_clock::now();
  _impl->milestones->enqueue_poll(stream, true);
  stream << luisa::compute::synchronize();
  _impl->observe_sample_mask(read_begin, true);
}

std::string OocInstancePartitionCache::end_dispatch_telemetry_json(luisa::compute::Stream &stream) {
  std::lock_guard lock{_impl->mutex};
  if (!_impl->telemetry || !_impl->telemetry->active) { return "{}"; }
  auto &t = *_impl->telemetry;
  t.active = false;
  const auto t0 = std::chrono::steady_clock::now();
  auto counters = _impl->ray_zeros;
  luisa::vector<luisa::uint> remaining_main, remaining_aux;
  if (uses_merged_demand()) {
    remaining_main.resize(_impl->cell_count);
    remaining_aux.resize(_impl->cell_count);
    stream << _impl->live_main_demand_gpu.copy_to(remaining_main.data())
           << _impl->aux_miss_counts_gpu.copy_to(remaining_aux.data());
  }
  stream << _impl->ray_metrics_gpu.copy_to(counters.data())
         << _impl->ray_metrics_gpu.copy_from(_impl->ray_zeros.data())
         << luisa::compute::synchronize();
  const auto readback_ms = partition_storage::steady_ms_since(t0);
  std::array<std::uint64_t, Impl::ray_counters + Impl::bank_counters> rays{};
  if (_impl->page_lifetimes) {
    const auto page_words = _impl->page_snapshot.size();
    std::vector<std::uint64_t> heat(_impl->export_heat ? _impl->cell_count : 0u);
    const auto tests = _impl->page_lifetimes->observe(std::span{counters}.first(page_words), true, heat);
    if (!heat.empty()) { _impl->log_heat(heat); }
    rays[0] = tests[0];
    rays[2] = tests[1];
    for (unsigned i = 0; i < Impl::ray_shards; ++i) {
      rays[1] += counters[page_words + i];
      rays[3] += counters[page_words + Impl::ray_shards + i];
      if (_impl->use_bank_mask) {
        rays[4] += counters[page_words + 2u * Impl::ray_shards + i];
        rays[5] += counters[page_words + 3u * Impl::ray_shards + i];
      }
    }
  } else {
    for (std::size_t i = 0; i < counters.size(); ++i) rays[i / Impl::ray_shards] += counters[i];
  }
  std::ostringstream j;
  j << "{\"version\":1,\"cells\":" << _impl->cell_count
    << ",\"merged_live_demand\":" << (uses_merged_demand() ? "true" : "false")
    << ",\"remaining_main_waits\":" << std::accumulate(remaining_main.begin(), remaining_main.end(), 0ull)
    << ",\"remaining_aux_waits\":" << std::accumulate(remaining_aux.begin(), remaining_aux.end(), 0ull)
    << ",\"slots\":" << _impl->active_slots
    << ",\"service_batches\":" << t.batch
    << ",\"ray_counter_readback_ms\":" << readback_ms
    << ",\"closest_page_tests\":" << rays[0]
    << ",\"closest_resolved_segments\":" << rays[1]
    << ",\"shadow_page_tests\":" << rays[2]
    << ",\"shadow_resolved_segments\":" << rays[3];
  if (_impl->use_bank_mask) {
    j << ",\"bank_mask\":true,\"page_test_kind\":\"intersected_proxy_pages\""
      << ",\"closest_bank_tests\":" << rays[4]
      << ",\"shadow_bank_tests\":" << rays[5];
    if (!_impl->proxy_rows.empty()) { j << ",\"proxy_nodes\":" << (_impl->proxy_rows.size() / 2u); }
    if (_impl->split_trace) { j << ",\"split_trace_requested\":true"; }
    if (_impl->use_single_pass) { j << ",\"single_pass_closest\":true"; }
  }
  for (unsigned source = 0; source < t.by.size(); ++source) {
    const auto &d = t.by[source];
    j << (source ? ",\"aux\":{" : ",\"main\":{")
      << "\"service_batches\":" << d.batches << ",\"load_batches\":" << d.load_batches
      << ",\"demand_frames\":" << d.requests << ",\"page_batch_requests\":" << d.page_requests
      << ",\"distinct_demanded_pages\":" << std::count(d.pages_seen.begin(), d.pages_seen.end(), true)
      << ",\"missing_demand_frames\":" << d.missing_requests
      << ",\"missing_page_batch_requests\":" << d.missing_pages
      << ",\"admitted_demand_frames\":" << d.admitted_requests
      << ",\"nonadmitted_demand_frames\":" << d.missing_requests - d.admitted_requests
      << ",\"nonadmitted_page_batch_requests\":" << d.missing_pages - d.admitted_pages
      << ",\"imports_other_cohort_only\":" << d.imports_other_cohort_only
      << ",\"imports_outside_selected_boundary\":" << d.imports_outside_selected_boundary
      << ",\"imports_with_other_demand\":" << d.imports_with_other_demand
      << ",\"other_demand_frames_at_import\":" << d.other_demand_frames_at_import
      << ",\"resident_page_retentions_with_other_demand\":" << d.retained_with_other_demand
      << ",\"imports\":" << d.loads << ",\"evictions\":" << d.evictions
      << ",\"authored_records_imported\":" << d.records << ",\"sub_tlas_builds\":" << d.builds
      << ",\"transform_payload_bytes\":" << d.descriptors * 12ull * sizeof(float)
      << ",\"identity_metadata_upload_bytes\":" << d.identities * sizeof(luisa::uint2)
      << ",\"mapping_upload_bytes\":" << d.mapping_upload_bytes;
    _impl->append_update_metrics(j, d.descriptors);
    j << ",\"touched_slot_intervals_across_domains\":" << d.touched_slots
      << ",\"resident_slot_intervals\":" << d.resident_slots_observed
      << ",\"service_wall_ms\":" << d.service_ms
      << ",\"demand_read_reset_and_sync_ms\":" << d.demand_read_reset_wait_ms
      << ",\"build_encode_host_ms\":" << d.encode_ms
      << ",\"build_submit_host_ms\":" << d.submit_ms
      << ",\"build_sync_host_ms\":" << d.sync_ms
      << ",\"gpu_timed_build_batches\":" << d.timed_gpu_batches
      << ",\"gpu_build_command_buffer_ns\":";
    if (d.timed_gpu_batches) { j << d.gpu_command_buffer_ns; } else { j << "null"; }
    j << ",\"next_service_main\":" << t.transitions[source][0]
      << ",\"next_service_aux\":" << t.transitions[source][1]
      << ",\"eviction_first_rerequest\":[";
    for (std::size_t i = 0; i < t.horizons.size(); ++i) {
      if (i) { j << ','; }
      const auto &w = t.windows[source][i];
      j << "{\"within_service_batches\":" << t.horizons[i]
        << ",\"exposed_evictions\":" << w.exposed
        << ",\"right_censored_evictions\":" << d.evictions - w.exposed
        << ",\"first_main\":" << w.requested[0] << ",\"first_aux\":" << w.requested[1]
        << ",\"first_main_not_admitted\":" << w.not_admitted[0]
        << ",\"first_aux_not_admitted\":" << w.not_admitted[1] << '}';
    }
    j << "]}";
  }
  if (_impl->page_lifetimes) { _impl->page_lifetimes->json(j); }
  if (_impl->milestones) { _impl->milestones->summary(j); }
  j << '}';
  return j.str();
}

void OocInstancePartitionCache::preload_initial(
    luisa::compute::Stream &stream) {
  std::unique_lock lock{_impl->mutex};
  // Benchmark runs can require full residency and fail before tracing if
  // the selected plan (including a retry) would otherwise start paging.
  if (const auto *required = std::getenv("PSYCLES_OOC_PART_REQUIRE_STATIC");
      required && std::string_view{required} == "1" && !_impl->mapped_banks) {
    throw std::runtime_error("Full partition residency was required but unavailable.");
  }
  const auto t0 = std::chrono::steady_clock::now();
  luisa::compute::CommandList cmds;
  const std::uint32_t preload_count =
      std::min<std::uint32_t>(_impl->cell_count, _impl->active_slots);
  for (std::uint32_t s = 0u; s < preload_count; ++s) {
    if (_impl->slots[s].loaded_cell == ooc_part_invalid_id) {
      _impl->load_cell_into_slot_locked(s, s, cmds);
    }
  }
  _impl->ensure_device_initialized_locked(cmds);
  _impl->upload_tables_locked(cmds);
  if (!_impl->submit_preload_locked(stream, cmds)) {
    // Preload is synchronous and precedes scene publication. Release every
    // partial bank before retrying, so no kernel binds a mixed layout.
    LUISA_WARNING("Static TLAS build unavailable. Retrying with dynamic pages.");
    auto device = _impl->device;
    auto options = _impl->options;
    auto set = _impl->partition_set;
    auto templates = std::move(_impl->templates);
    lock.unlock();
    _impl.reset();
    _impl = std::make_unique<Impl>(std::move(device), options, std::move(set), std::move(templates), false);
    preload_initial(stream);
    return;
  }
  _impl->stats.tlas_build_ms += partition_storage::steady_ms_since(t0);
}

void OocInstancePartitionCache::upload_device_tables(
    luisa::compute::Stream &stream) {
  std::lock_guard lock{_impl->mutex};
  luisa::compute::CommandList cmds;
  _impl->ensure_device_initialized_locked(cmds);
  _impl->upload_tables_locked(cmds);
  stream << cmds.commit() << luisa::compute::synchronize();
}

void OocInstancePartitionCache::service_demands(
    luisa::compute::Stream &stream) {
  [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.ooc.service_partitions");
  std::lock_guard lock{_impl->mutex};
  _impl->service_counts_locked(stream, _impl->demand_counts_gpu, false);
}

void OocInstancePartitionCache::service_aux_misses(
    luisa::compute::Stream &stream) {
  [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.ooc.service_aux_partitions");
  std::lock_guard lock{_impl->mutex};
  _impl->service_counts_locked(stream, _impl->aux_miss_counts_gpu, true);
}

void OocInstancePartitionCache::record_aux_miss(
    luisa::compute::Expr<luisa::uint> cell_index) const noexcept {
  $if(cell_index < _impl->cell_count) {
    partition_storage::warp_aggregated_increment(
        luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{
            _impl->aux_miss_counts_gpu},
        cell_index, _impl->warp_size);
  };
}

bool OocInstancePartitionCache::uses_merged_demand() const noexcept {
  return static_cast<bool>(_impl->live_main_demand_gpu);
}

void OocInstancePartitionCache::record_main_wait(
    luisa::compute::Expr<luisa::uint> cell, bool waiting) const noexcept {
  if (!uses_merged_demand()) return;
  $if(cell < _impl->cell_count) {
    if (waiting) static_cast<void>(_impl->live_main_demand_gpu->atomic(cell).fetch_add(1u));
    else static_cast<void>(_impl->live_main_demand_gpu->atomic(cell).fetch_sub(1u));
  };
}

void OocInstancePartitionCache::begin_aux_intersections(luisa::compute::CommandList &commands) const noexcept {
  if (uses_merged_demand()) {
    commands << _impl->aux_miss_counts_gpu.copy_from(_impl->zero_cells_host.data());
  }
}

bool OocInstancePartitionCache::has_caustics_receiver_templates(
    const SceneData &scene) const noexcept {
  if (!scene.has_caustics_receivers || !_impl->partition_set ||
      !scene.shader_runtime || !scene.shader_runtime->objects) {
    return false;
  }
  const auto &id_map = scene.shader_runtime->object_identities.instance_indices;
  const auto &flags = scene.shader_runtime->objects->image.object_flags;
  for (const auto &ptpl : _impl->partition_set->templates) {
    const auto it = id_map.find(ptpl.template_instance_id);
    if (it != id_map.end() && it->second < flags.size() &&
        (flags[it->second] &
         static_cast<std::uint32_t>(
             compiler::svm::SD_OBJECT_CAUSTICS_RECEIVER)) != 0u) {
      return true;
    }
  }
  return false;
}


} // namespace psycles::render::detail
