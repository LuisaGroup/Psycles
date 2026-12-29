#pragma once

#include "../../../world/geometry/triangle_self_map.h"
#include "instance_partition_cache.h"
#include "../../../integrators/transport/lighting/links.h"
#include <psycles/platform/device_execution.h>
#include "partition_heat.h"
#include "partition_proxy_bvh.h"
#include "accel_cache.h"
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/runtime/rtx/accel.h>
#include <atomic>
#include <charconv>
#include <cstring>
#include "../cache_queue_trace.h"
#include "partition_page_budget.h"
#include "partition_page_lifetimes.h"
#include "partition_sample_milestones.h"

#include "../../../world/scene_data.h"

#include <psycles/platform/cost_model.h>
#include <psycles/render/integrators/transport/surface/ray.h>

#include <luisa/core/logging.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/schedulers/wavefront_extension.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/rtx/aabb.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <string_view>
#include <stdexcept>
#include <vector>

namespace psycles::render::detail {

namespace partition_storage {

// Warp-coalesced global atomic increment: active lanes hitting the same key
// merge their increments into one atomic. Coherent warps take the equal-key
// fast path; otherwise up to four distinct keys per warp are peeled and
// aggregated before any remaining lanes fall back to individual atomics.
// `warp_size` is host-computed so scalar (CPU) devices never execute warp ops.
inline void warp_aggregated_increment(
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

[[nodiscard]] inline double steady_ms_since(
    std::chrono::steady_clock::time_point start) noexcept {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

inline void pad_degenerate_aabb(luisa::float3 &bmin, luisa::float3 &bmax) noexcept {
  constexpr float kEps = 1.0e-4f;
  if (!(bmin.x <= bmax.x) || !(bmin.y <= bmax.y) || !(bmin.z <= bmax.z)) {
    bmin = luisa::make_float3(-kEps);
    bmax = luisa::make_float3(kEps);
    return;
  }
  if (bmax.x - bmin.x < kEps) {
    bmin.x -= kEps * 0.5f;
    bmax.x += kEps * 0.5f;
  }
  if (bmax.y - bmin.y < kEps) {
    bmin.y -= kEps * 0.5f;
    bmax.y += kEps * 0.5f;
  }
  if (bmax.z - bmin.z < kEps) {
    bmin.z -= kEps * 0.5f;
    bmax.z += kEps * 0.5f;
  }
}

// Native queries may prune candidates at t_max. Admit the exact distance
// of a previous triangle without changing which distances the reducer accepts.
[[nodiscard]] inline luisa::compute::Float partition_tie_upper_bound(
    luisa::compute::Expr<float> t, luisa::compute::Expr<float> original_limit) noexcept {
  using namespace luisa::compute;
  const auto bits = t.as<luisa::uint>();
  const auto next = ite(t == 0.0f, 1u, ite(t < 0.0f, bits - 1u, bits + 1u));
  return ite(t < original_limit, min(next.as<float>(), original_limit), original_limit);
}

[[nodiscard]] inline luisa::compute::Bool partition_triangle_precedes(
    luisa::compute::Expr<luisa::uint> gid, luisa::compute::Expr<luisa::uint> prim,
    luisa::compute::Expr<luisa::uint> other_gid, luisa::compute::Expr<luisa::uint> other_prim) noexcept {
  // On exactly coincident authored placements, the later placement wins.
  // Keep triangle order local to that occurrence for edge ties.
  return (gid > other_gid) | ((gid == other_gid) & (prim < other_prim));
}

[[nodiscard]] inline luisa::compute::AccelOption
partition_sub_tlas_accel_option() noexcept {
  luisa::compute::AccelOption opt{};
  opt.hint = luisa::compute::AccelOption::UsageHint::FAST_BUILD;
  opt.allow_compaction = false;
  opt.allow_update = false;
  return opt;
}

[[nodiscard]] inline std::uint64_t hash_frame_layout(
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

struct CollectShaderKey {
  bool soa{false};
  bool single_field{false};
  std::size_t field_index{0u};
  std::uint64_t layout_hash{0ull};
  const luisa::compute::CoroFrameDesc *frame_desc{nullptr};
  luisa::uint boundary_index{0u};
  [[nodiscard]] bool operator==(const CollectShaderKey &) const noexcept =
      default;
};

[[nodiscard]] inline luisa::compute::Bool test_cell_bit(
    const luisa::compute::UInt4 &lo,
    const luisa::compute::UInt4 &hi,
    luisa::compute::Expr<luisa::uint> cell) noexcept {
  const auto bit = 1u << (cell & 31u);
  const auto lane = cell >> 5u;
  const auto lo_w = luisa::compute::select(
      luisa::compute::select(lo.x, lo.y, lane == 1u),
      luisa::compute::select(lo.z, lo.w, lane == 3u),
      lane >= 2u);
  const auto hi_w = luisa::compute::select(
      luisa::compute::select(hi.x, hi.y, lane == 5u),
      luisa::compute::select(hi.z, hi.w, lane == 7u),
      lane >= 6u);
  return (luisa::compute::select(hi_w, lo_w, lane < 4u) & bit) != 0u;
}

inline void set_cell_bit(luisa::compute::UInt4 &lo,
                  luisa::compute::UInt4 &hi,
                  luisa::compute::Expr<luisa::uint> cell) noexcept {
  const auto bit = 1u << (cell & 31u);
  const auto lane = cell >> 5u;
  lo.x |= luisa::compute::select(0u, bit, lane == 0u);
  lo.y |= luisa::compute::select(0u, bit, lane == 1u);
  lo.z |= luisa::compute::select(0u, bit, lane == 2u);
  lo.w |= luisa::compute::select(0u, bit, lane == 3u);
  hi.x |= luisa::compute::select(0u, bit, lane == 4u);
  hi.y |= luisa::compute::select(0u, bit, lane == 5u);
  hi.z |= luisa::compute::select(0u, bit, lane == 6u);
  hi.w |= luisa::compute::select(0u, bit, lane == 7u);
}

// The static instance inputs and hit metadata must use exactly the same
// permutation. Stage one physical bank at a time.
template<typename F>
inline void for_each_bank_record(const scene::InstancedPartitionSet &set,
                          std::span<const std::uint32_t> order, std::uint32_t first,
                          std::uint32_t count, F emit) {
  if (order.empty()) {
    for (std::uint32_t i = 0; i < count; ++i) { emit(i, set.records[first + i]); }
    return;
  }
  std::uint32_t cursor = 0;
  for (const auto page : order) {
    const auto &c = set.cells[page];
    if (cursor >= first) {
      LUISA_ASSERT(c.record_count <= first + count - cursor, "Page crosses a bank boundary.");
      for (std::uint32_t i = 0; i < c.record_count; ++i) {
        emit(cursor - first + i, set.records[c.first_record + i]);
      }
    } else {
      LUISA_ASSERT(c.record_count <= first - cursor, "Bank starts inside a page.");
    }
    cursor += c.record_count;
    if (cursor == first + count) { return; }
  }
  LUISA_ERROR("Incomplete page permutation.");
}

} // namespace partition_storage

struct OocInstancePartitionCache::Impl {
  std::weak_ptr<const SceneData> shadow_scene;
  // Observations are grouped by the service call that read the demand buffer.
  // A re-request counts even if that service could not admit the requested page.
  struct ServiceMetrics {
    std::uint64_t batches{}, load_batches{}, requests{}, page_requests{};
    std::uint64_t missing_requests{}, missing_pages{}, admitted_requests{};
    std::uint64_t admitted_pages{}, imports_other_cohort_only{}, imports_outside_selected_boundary{};
    std::uint64_t imports_with_other_demand{}, other_demand_frames_at_import{}, retained_with_other_demand{};
    std::uint64_t loads{}, evictions{}, records{}, builds{}, descriptors{}, identities{};
    std::uint64_t touched_slots{}, resident_slots_observed{}, mapping_upload_bytes{};
    double demand_read_reset_wait_ms{}, encode_ms{}, submit_ms{}, sync_ms{}, service_ms{};
    std::uint64_t timed_gpu_batches{}, gpu_command_buffer_ns{};
    std::vector<bool> pages_seen;
  };
  struct Eviction {
    std::uint64_t batch;
    std::uint32_t page, evictor, requester{2u};
    bool not_admitted{};
  };
  struct Horizon {
    std::uint64_t exposed{};
    std::array<std::uint64_t, 2> requested{}, not_admitted{};
  };
  struct DispatchMetrics {
    static constexpr std::array<unsigned, 3> horizons{1, 2, 4};
    std::array<ServiceMetrics, 2> by;
    std::array<std::array<Horizon, 3>, 2> windows{};
    std::array<std::array<std::uint64_t, 2>, 2> transitions{};
    std::deque<Eviction> recent;
    std::uint64_t batch{};
    unsigned source{2u};
    bool active{};

    void begin(unsigned cell_count) {
      *this = {};
      for (auto &d : by) { d.pages_seen.resize(cell_count); }
      active = true;
    }

    void observe(unsigned domain, const luisa::vector<luisa::uint> &counts,
                 const luisa::vector<luisa::uint> &mapping, const luisa::vector<luisa::uint> &touched,
                 const luisa::vector<luisa::uint> &resident_flags) {
      if (source < by.size()) { ++transitions[source][domain]; }
      source = domain;
      ++batch;
      auto &d = by[domain];
      ++d.batches;
      d.touched_slots += std::count_if(touched.begin(), touched.end(), [](auto n) { return n != 0u; });
      d.resident_slots_observed += std::count(resident_flags.begin(), resident_flags.end(), 1u);
      for (std::size_t page = 0; page < counts.size(); ++page) {
        if (!counts[page]) { continue; }
        d.pages_seen[page] = true;
        ++d.page_requests;
        d.requests += counts[page];
        if (mapping[page] == ooc_part_invalid_id) {
          ++d.missing_pages;
          d.missing_requests += counts[page];
        }
      }
    }

    void finish_batch(const luisa::vector<luisa::uint> &requests,
                      const luisa::vector<luisa::uint> &mapping) {
      for (auto &ev : recent) {
        const auto age = batch - ev.batch;
        if (!age) { continue; }
        if (ev.requester == 2u && requests[ev.page]) {
          ev.requester = source;
          ev.not_admitted = mapping[ev.page] == ooc_part_invalid_id;
        }
        for (unsigned i = 0; i < horizons.size(); ++i) {
          if (age != horizons[i]) { continue; }
          auto &h = windows[ev.evictor][i];
          ++h.exposed;
          if (ev.requester < 2u) {
            ++h.requested[ev.requester];
            h.not_admitted[ev.requester] += ev.not_admitted;
          }
        }
      }
      while (!recent.empty() && batch - recent.front().batch >= horizons.back()) {
        recent.pop_front();
      }
    }
  };
  static constexpr unsigned ray_shards = 256u;
  static constexpr unsigned ray_counters = 4u;
  static constexpr unsigned bank_counters = 2u;
  std::optional<DispatchMetrics> telemetry;
  std::optional<PartitionSampleMilestones> milestones;
  std::uint64_t instance_update_stride{};

  void append_update_metrics(std::ostream &out, std::uint64_t descriptors) const {
    out << ",\"rhi_modifications\":" << descriptors
        << ",\"instance_update_upload_bytes\":";
    if (instance_update_stride) {
      out << descriptors * instance_update_stride;
    } else {
      out << "null";
    }
  }

  void observe_sample_mask(std::chrono::steady_clock::time_point read_begin, bool final) {
    if (!milestones) { return; }
    milestones->observe(read_begin, final,
        [&](const auto &ids, auto begin_us, auto lower_us, auto upper_us, bool end_of_batch) {
      const auto &main = telemetry->by[0];
      const auto &aux = telemetry->by[1];
      const auto descriptors = main.descriptors + aux.descriptors;
      std::ostringstream j;
      j << "{\"sample_indices_zero_based\":[" << ids << "],\"batch_begin_us\":" << begin_us
        << ",\"previous_observation_begin_us\":" << lower_us << ",\"observation_end_us\":" << upper_us
        << ",\"final_observation\":" << (end_of_batch ? "true" : "false")
        << ",\"overlapping_batch_cumulative\":{\"main_imports\":" << main.loads
        << ",\"aux_imports\":" << aux.loads << ",\"evictions\":" << main.evictions + aux.evictions
        << ",\"authored_records\":" << main.records + aux.records
        << ",\"sub_tlas_builds\":" << main.builds + aux.builds
        << ",\"transform_payload_bytes\":" << descriptors * 48ull
        << ",\"identity_upload_bytes\":" << (main.identities + aux.identities) * sizeof(luisa::uint2)
        << ",\"mapping_upload_bytes\":" << main.mapping_upload_bytes + aux.mapping_upload_bytes;
      append_update_metrics(j, descriptors);
      j << ",\"demand_read_reset_and_sync_ms\":" << main.demand_read_reset_wait_ms + aux.demand_read_reset_wait_ms
        << ",\"build_encode_ms\":" << main.encode_ms + aux.encode_ms
        << ",\"build_submit_ms\":" << main.submit_ms + aux.submit_ms
        << ",\"build_sync_ms\":" << main.sync_ms + aux.sync_ms
        << ",\"gpu_timed_build_batches\":" << main.timed_gpu_batches + aux.timed_gpu_batches
        << ",\"gpu_build_command_buffer_ns\":";
      if (main.timed_gpu_batches || aux.timed_gpu_batches) {
        j << main.gpu_command_buffer_ns + aux.gpu_command_buffer_ns;
      } else { j << "null"; }
      j << "}}";
      LUISA_INFO("PSYCLES_SPP_OBSERVED_JSON={}", j.str());
    });
  }
  luisa::compute::Buffer<luisa::uint> ray_metrics_gpu;
  std::vector<luisa::uint> ray_zeros;
  std::optional<PartitionPageLifetimes> page_lifetimes;
  std::vector<luisa::uint> page_snapshot;

  void record_ray_event(unsigned event, luisa::compute::Expr<luisa::uint> count = 1u) const noexcept {
    if (telemetry) {
      const auto shard = luisa::compute::dispatch_x() & (ray_shards - 1u);
      // Lifetime mode replaces both page counters with per-slot counters.
      // Segment counters and optional bank counters follow that array.
      const auto index = event < ray_counters ? event / 2u : event - 2u;
      const auto base = page_lifetimes ? page_snapshot.size() + index * ray_shards : event * ray_shards;
      static_cast<void>(ray_metrics_gpu->atomic(static_cast<luisa::uint>(base) + shard).fetch_add(count));
    }
  }

  void record_page_query(unsigned event, luisa::compute::Expr<luisa::uint> slot) const noexcept {
    if (!page_lifetimes) { record_ray_event(event); return; }
    record_page_lifetime(event, slot, luisa::compute::dispatch_x() & (page_lifetimes->shards - 1u));
  }

  void record_page_lifetime(unsigned event, luisa::compute::Expr<luisa::uint> slot,
                            luisa::compute::Expr<luisa::uint> lane) const noexcept {
    const auto shards = page_lifetimes->shards;
    const auto base = (slot * 2u + event / 2u) * (shards + 1u);
    const auto old = ray_metrics_gpu->atomic(base + lane).fetch_add(1u);
    $if(old == std::numeric_limits<luisa::uint>::max()) {
      static_cast<void>(ray_metrics_gpu->atomic(base + shards).fetch_add(1u));
    };
  }

  void record_sub_tlas_build(std::uint64_t modified_records, std::uint64_t identity_records) {
    if (telemetry && telemetry->active && telemetry->source < 2u) {
      auto &d = telemetry->by[telemetry->source];
      ++d.builds;
      d.descriptors += modified_records;
      d.identities += identity_records;
    }
  }
  struct SlotState {
    luisa::compute::Accel accel;
    luisa::compute::Buffer<luisa::uint2> instance_meta_gpu;
    luisa::compute::Buffer<luisa::uint4> host_hits;
    luisa::vector<luisa::uint2> scratch_instance_meta;
    std::uint32_t loaded_cell{ooc_part_invalid_id};
    std::uint64_t last_used_tick{0ull};
  };

  struct CollectShaderEntry {
    partition_storage::CollectShaderKey key;
    CollectShader shader;
    FilterReadyShader filter_shader;
  };

  luisa::compute::Device device;
  std::uint32_t warp_size{0u};
  OocInstancePartitionOptions options;
  std::shared_ptr<const scene::InstancedPartitionSet> partition_set;
  luisa::vector<OocInstancePartitionTemplateInit> templates;

  std::uint32_t cell_count{0u};
  std::uint32_t active_slots{0u};
  std::uint32_t max_cell_records{1u};
  std::uint32_t physical_banks{};
  PartitionPageBudget page_budget;
  // Each physical TLAS contains fixed index ranges for multiple resident pages.
  // Bank b owns logical slots b, b + physical_banks, ... .
  std::vector<std::uint32_t> previous_cells;
  std::vector<bool> bank_built;
  bool paged() const noexcept { return partition_set->coarse_cell_count != 0u; }

  luisa::vector<luisa::compute::AABB> cell_aabbs_host;
  luisa::compute::Buffer<luisa::compute::AABB> cell_aabbs_gpu;
  luisa::compute::ProceduralPrimitive proxy_primitive;
  luisa::compute::Accel proxy_accel;
  std::vector<luisa::uint4> proxy_rows;
  luisa::compute::Buffer<luisa::uint4> proxy_nodes;

  luisa::vector<SlotState> slots;
  bool portable_pages{};
  bool mapped_banks{};
  bool use_bank_mask{};
  bool export_heat{};
  bool use_single_pass{};
  bool split_trace{};
  luisa::vector<luisa::uint4> page_ranges;
  luisa::compute::Buffer<luisa::uint4> page_ranges_gpu;
  bool host_built{};
  std::vector<std::uint32_t> host_bank_starts;
  std::vector<std::uint32_t> host_page_order;
  std::uint64_t host_footprint{}, hot_local_cap{};
  luisa::vector<luisa::uint> cell_to_slot_host;
  luisa::vector<luisa::uint> resident_flags_host;
  luisa::vector<luisa::uint> zero_cells_host;
  luisa::vector<luisa::uint> zero_slots_host;

  luisa::compute::Buffer<luisa::uint> cell_to_slot_gpu;
  luisa::compute::Buffer<luisa::uint> resident_flags_gpu;
  luisa::compute::Buffer<luisa::uint> demand_counts_gpu;
  luisa::compute::Buffer<luisa::uint> aux_miss_counts_gpu;
  luisa::compute::Buffer<luisa::uint> live_main_demand_gpu;
  luisa::compute::Buffer<luisa::uint> slot_touched_gpu;
  std::uint32_t records_table_count{0u};
  luisa::vector<luisa::uint4> records_table_host;
  luisa::compute::Buffer<luisa::uint4> records_table_gpu;

  bool initialized_on_device{false};
  std::uint64_t tick{0ull};
  OocInstancePartitionStats stats{};
  bool trace_residency{false};
  CacheQueueTrace queue_trace;
  bool trace_primary_batch{false};
  std::chrono::steady_clock::time_point next_trace{};
  std::deque<CollectShaderEntry> collect_shader_cache;
  std::mutex mutex;

  Impl(luisa::compute::Device dev,
       const OocInstancePartitionOptions &opts,
       std::shared_ptr<const scene::InstancedPartitionSet> pset,
       luisa::vector<OocInstancePartitionTemplateInit> tpls, bool allow_static = true)
      : device{std::move(dev)},
        warp_size{static_cast<std::uint32_t>(device.compute_warp_size())},
        options{opts},
        partition_set{std::move(pset)},
        templates{std::move(tpls)} {
    if (const char *trace = std::getenv("PSYCLES_VRAM_TRACE")) {
      trace_residency = std::string_view{trace} == "1";
    }
    if (const char *trace = std::getenv("PSYCLES_OOC_PART_TELEMETRY");
        trace && std::string_view{trace} == "1") {
      telemetry = DispatchMetrics{};
      instance_update_stride = platform::execution_policy(device).instance_update_stride();
      if (const char *mode = std::getenv("PSYCLES_OOC_SPP_MILESTONES");
          mode && std::string_view{mode} == "1") {
        milestones.emplace(device);
      }
    }
    LUISA_ASSERT(partition_set != nullptr && !partition_set->cells.empty() &&
                     !partition_set->records.empty(),
                 "OocInstancePartitionCache requires non-empty partition set.");
    LUISA_ASSERT(!templates.empty(),
                 "OocInstancePartitionCache requires resolved templates.");
    LUISA_ASSERT(paged() || partition_set->cells.size() <= ooc_part_max_cells,
                 "Partition cell count {} exceeds hardware bitset limit {}.",
                 partition_set->cells.size(), ooc_part_max_cells);

    cell_count = static_cast<std::uint32_t>(partition_set->cells.size());
    const std::uint32_t req_slots = std::max<std::uint32_t>(1u, opts.max_resident_slots);
    active_slots = std::clamp<std::uint32_t>(
        req_slots, 1u, std::min<std::uint32_t>(ooc_part_max_slots, cell_count));

    cell_aabbs_host.resize(cell_count);
    for (std::uint32_t ci = 0u; ci < cell_count; ++ci) {
      const auto &cell = partition_set->cells[ci];
      max_cell_records = std::max<std::uint32_t>(max_cell_records, cell.record_count);
      luisa::float3 bmin = luisa::make_float3(
          cell.bounds_min.x, cell.bounds_min.y, cell.bounds_min.z);
      luisa::float3 bmax = luisa::make_float3(
          cell.bounds_max.x, cell.bounds_max.y, cell.bounds_max.z);
      partition_storage::pad_degenerate_aabb(bmin, bmax);
      auto &dst = cell_aabbs_host[ci];
      dst.packed_min[0] = bmin.x;
      dst.packed_min[1] = bmin.y;
      dst.packed_min[2] = bmin.z;
      dst.packed_max[0] = bmax.x;
      dst.packed_max[1] = bmax.y;
      dst.packed_max[2] = bmax.z;
    }

    // Both instance indices and user IDs have a portable 24-bit range.
    LUISA_ASSERT(max_cell_records < (1u << 24u),
                 "Partition exceeds the 24-bit instance range. Use smaller partition pages.");
    for (const auto &tpl : templates) {
      LUISA_ASSERT(tpl.template_object_index < (1u << 24u),
                   "Template index {} exceeds the instance ID range.", tpl.template_object_index);
    }

    const auto *use_lives = std::getenv("PSYCLES_OOC_PART_PAGE_LIFETIMES");
    const bool measure_page_lifetimes = telemetry && use_lives && std::string_view{use_lives} == "1";
    physical_banks = active_slots;
    if (paged()) {
      const auto enabled = [](const char *key) {
        const auto *v = std::getenv(key);
        return v && std::string_view{v} == "1";
      };
      physical_banks = std::min(physical_banks, partition_set->coarse_cell_count);
      const auto coarse_banks = physical_banks;
      const auto plan = [&](bool request_host) {
        return plan_partition_pages(device, partition_set->coarse_cell_count,
            partition_set->coarse_max_records, physical_banks, cell_count, max_cell_records,
            measure_page_lifetimes, request_host, [&](const PartitionPageBudget &candidate) {
              return plan_host_banks(candidate.banks) &&
                     host_plan_fits(host_bank_starts, candidate, &host_footprint);
            });
      };
      if (allow_static && enabled("PSYCLES_OOC_PART_HOST_AS")) {
        if (!enabled("PSYCLES_OOC_PART_MERGED_DEMAND")) {
          page_budget = plan(true);
          mapped_banks = page_budget.banks != 0u;
        }
        if (!mapped_banks) {
          host_bank_starts.clear();
          page_ranges.clear();
          LUISA_WARNING("Static TLAS unavailable or over budget. Using exact dynamic partition paging.");
        }
      }
      if (!mapped_banks) {
        page_budget = plan(false);
        portable_pages = page_budget.banks == 0u;
        if (portable_pages) { page_budget.banks = page_budget.slots = physical_banks; }
      }
      physical_banks = page_budget.banks;
      active_slots = page_budget.slots;
      if (enabled("PSYCLES_OOC_PART_BANK_MASK")) {
        auto extra_bytes = telemetry ? sizeof(luisa::uint) * bank_counters * ray_shards : 0u;
        use_bank_mask = mapped_banks && active_slots == cell_count &&
                        physical_banks > 0u && physical_banks <= 32u &&
                        page_budget.reserved_bytes + 2u * extra_bytes <= page_budget.coarse_bytes;
        if (use_bank_mask) {
          // Preserve the native traversal on unsupported or tight budgets.
          // Charge both persistent and staging storage conservatively.
          if (enabled("PSYCLES_OOC_PART_PROXY_BVH") && cell_count <= 0x40000000u) {
            const auto bytes = (4ull * cell_count - 2ull) * sizeof(luisa::uint4);
            if (page_budget.coarse_bytes - page_budget.reserved_bytes >= 2u * (extra_bytes + bytes)) {
              proxy_rows = build_partition_proxy_bvh(cell_aabbs_host);
              if (!proxy_rows.empty()) {
                proxy_nodes = device.create_buffer<luisa::uint4>(proxy_rows.size());
                extra_bytes += proxy_rows.size() * sizeof(luisa::uint4);
                LUISA_INFO("Threaded partition proxy: {} nodes, {} bytes.",
                           proxy_rows.size() / 2u, bytes);
              }
            }
          }
          page_budget.fixed_bytes += extra_bytes;
          page_budget.upload_bytes += extra_bytes;
          page_budget.reserved_bytes += 2u * extra_bytes;
          export_heat = measure_page_lifetimes && enabled("PSYCLES_OOC_PART_HEAT_OUT");
          if (const auto *path = std::getenv("PSYCLES_OOC_PART_HEAT_IN");
              path && !apply_heat_layout(path, enabled("PSYCLES_OOC_PART_HOT_LOCAL"),
                                         coarse_banks, measure_page_lifetimes, extra_bytes)) {
            LUISA_WARNING("Partition heat hint incompatible or over budget. Keeping the original banks.");
          }
          LUISA_INFO("Mapped partition bank mask enabled: {} banks, {} pages.", physical_banks, cell_count);
        } else {
          LUISA_WARNING("Bank mask requires immutable mapped residency, 1-32 banks and space for telemetry. Using page traversal.");
        }
      }
      if (portable_pages) {
        stats.portable_record_capacity = std::uint64_t{active_slots} * max_cell_records;
        LUISA_INFO("Exact partition subpages: {} pages of at most {} records, {} resident slots, "
                   "capacity {} records (native TLAS byte budget unavailable).",
                   cell_count, max_cell_records, active_slots, stats.portable_record_capacity);
      } else {
        previous_cells.resize(active_slots, ooc_part_invalid_id);
        bank_built.resize(physical_banks, false);
        stats.coarse_budget_bytes = page_budget.coarse_bytes;
        stats.reserved_bytes = page_budget.reserved_bytes;
        stats.fixed_bytes = page_budget.fixed_bytes;
        stats.build_scratch_bytes = page_budget.scratch_bytes;
        stats.upload_reserve_bytes = page_budget.upload_bytes;
        LUISA_INFO("Exact partition subpages: {} pages of at most {} records, {} resident in {} banks, "
                   "reserved {}/{} bytes including build scratch and uploads, updates {}.",
                   cell_count, max_cell_records, active_slots, physical_banks, page_budget.reserved_bytes,
                   page_budget.coarse_bytes, page_budget.allow_update);
      }
    }

    if (telemetry) {
      static_assert(ray_shards == PartitionPageLifetimes::old_page_shards);
      auto words = std::size_t{ray_counters} * ray_shards;
      if (measure_page_lifetimes) {
        page_lifetimes.emplace(active_slots);
        page_snapshot.resize(PartitionPageLifetimes::words_for(active_slots));
        words = std::max(words, page_snapshot.size() + 2u * ray_shards);
      }
      if (use_bank_mask) { words += std::size_t{bank_counters} * ray_shards; }
      ray_zeros.resize(words, 0u);
      ray_metrics_gpu = device.create_buffer<luisa::uint>(words);
    }
    if (proxy_rows.empty()) {
      cell_aabbs_gpu = device.create_buffer<luisa::compute::AABB>(cell_count);
      proxy_primitive = device.create_procedural_primitive(
          cell_aabbs_gpu.view(), static_scene_accel_option());
      proxy_accel = device.create_accel(static_scene_accel_option());
      proxy_accel.emplace_back_handle(
          proxy_primitive.handle(), luisa::make_float4x4(1.0f),
          std::uint8_t{0xffu}, false, 0u);
    }

    cell_to_slot_host.assign(cell_count, ooc_part_invalid_id);
    resident_flags_host.assign(cell_count, 0u);
    zero_cells_host.assign(cell_count, 0u);
    zero_slots_host.assign(active_slots, 0u);

    cell_to_slot_gpu = device.create_buffer<luisa::uint>(cell_count);
    resident_flags_gpu = device.create_buffer<luisa::uint>(cell_count);
    demand_counts_gpu = device.create_buffer<luisa::uint>(cell_count);
    aux_miss_counts_gpu = device.create_buffer<luisa::uint>(cell_count);
    if (const char *value = std::getenv("PSYCLES_OOC_PART_MERGED_DEMAND");
        value && std::string_view{value} == "1") {
      live_main_demand_gpu = device.create_buffer<luisa::uint>(cell_count);
    }
    slot_touched_gpu = device.create_buffer<luisa::uint>(active_slots);

    auto slot_opt = partition_storage::partition_sub_tlas_accel_option();
    slot_opt.allow_update = page_budget.allow_update;
    slots.resize(active_slots);
    if (mapped_banks) { page_ranges_gpu = device.create_buffer<luisa::uint4>(cell_count); }
    for (std::uint32_t b = 0u; b < physical_banks; ++b) {
      auto &st = slots[b];
      const auto records = mapped_banks ? 1u : ((active_slots - 1u - b) / physical_banks + 1u) * max_cell_records;
      // Choose immutable storage only after the proxy has been built and
      // both heaps have been checked again at preload.
      if (!mapped_banks) { st.accel = device.create_accel(slot_opt); }
      st.instance_meta_gpu = device.create_buffer<luisa::uint2>(records);
      st.scratch_instance_meta.resize(records);
    }
    stats.physical_banks = physical_banks;
    stats.page_max_records = max_cell_records;

    stats.cells = cell_count;
    stats.records = partition_set->records.size();
    stats.templates = templates.size();
    stats.active_slots = active_slots;

    if (!mapped_banks) {
      std::uint32_t max_gid = 0u;
      for (const auto &rec : partition_set->records) {
        LUISA_ASSERT(rec.global_id < ooc_part_source_object_bit,
                     "Partition global_id {} exceeds 31-bit placement limit.",
                     rec.global_id);
        LUISA_ASSERT(rec.template_index < templates.size(),
                     "Invalid partition template index.");
        max_gid = std::max(max_gid, rec.global_id);
      }
      records_table_count = max_gid + 1u;
      records_table_host.resize(
          static_cast<std::size_t>(records_table_count) * 4u,
          luisa::make_uint4(0u));
      for (const auto &rec : partition_set->records) {
        const auto &tpl = templates[rec.template_index];
        const auto row = static_cast<std::size_t>(rec.global_id) * 4u;
        records_table_host[row] = luisa::make_uint4(
            rec.global_id, tpl.source_primitive_offset,
            tpl.template_object_index, 0u);
        static_assert(sizeof(rec.transform_3x4) == sizeof(luisa::uint4) * 3u);
        std::memcpy(records_table_host.data() + row + 1u,
                    rec.transform_3x4.data(), sizeof(rec.transform_3x4));
      }
      records_table_gpu = device.create_buffer<luisa::uint4>(
          records_table_host.size());
    }
  }

  // Keep the exact proxy traversal and per-page cursor in both layouts. A
  // host bank stores a contiguous run of whole pages without slot padding.
  void locate_page(luisa::compute::Expr<luisa::uint> slot,
                   luisa::compute::UInt &bank, luisa::compute::UInt &base,
                   luisa::compute::UInt &count) const noexcept {
    if (mapped_banks) {
      const auto range = page_ranges_gpu->read(slot);
      bank = range.x;
      base = range.y;
      count = range.z;
    } else if (paged()) {
      bank = slot % physical_banks;
      base = slot / physical_banks * max_cell_records;
    }
  }

  [[nodiscard]] luisa::compute::UInt2 identity(std::uint32_t bank,
      luisa::compute::Expr<luisa::uint> instance) const noexcept {
    if (mapped_banks) { return slots[bank].host_hits->read(instance * 4u).xy(); }
    return slots[bank].instance_meta_gpu->read(instance);
  }

  // Immutable TLAS banks contain complete pages without padding. Use the
  // original page AABBs to find relevant banks once, then accept geometry
  // anywhere in a selected bank. No paging cursor or continuation is needed.
  template<typename Visit>
  void visit_mapped_banks(const luisa::compute::Var<luisa::compute::Ray> &ray,
                          unsigned event, const Visit &visit) const noexcept {
    using namespace luisa::compute;
    const auto origin = ray->origin();
    const auto direction = ray->direction();
    const auto limit = ray->t_max();
    UInt mask = 0u;
    UInt first_bit = 0u;
    Float first_t = limit;
    UInt pages = 0u;
    // Avoid dispatch built-ins in procedural callbacks (implicit callable
    // arguments in XIR). Use the ray's existing data to stripe diagnostics.
    UInt lifetime_lane = 0u;
    if (page_lifetimes) {
      const auto bits = as<luisa::uint3>(direction);
      lifetime_lane = (bits.x ^ bits.y ^ bits.z) & (page_lifetimes->shards - 1u);
    }
    const auto visit_box = [&](Expr<luisa::float3> lo, Expr<luisa::float3> hi,
                               const auto &on_hit) {
      Float t0 = ray->t_min();
      Float t1 = limit;
      Bool inside = true;
      const auto clip = [&](Expr<float> o, Expr<float> d, Expr<float> lo, Expr<float> hi) {
        $if(d == 0.0f) {
          inside &= (o >= lo) & (o <= hi);
        } $else {
          const Float a = (lo - o) / d;
          const Float b = (hi - o) / d;
          t0 = max(t0, min(a, b));
          t1 = min(t1, max(a, b));
        };
      };
      clip(origin.x, direction.x, lo.x, hi.x);
      clip(origin.y, direction.y, lo.y, hi.y);
      clip(origin.z, direction.z, lo.z, hi.z);
      $if(inside & (t0 <= t1) & (t0 < limit)) {
        on_hit(t0);
      };
    };
    const auto visit_cell = [&](Expr<luisa::uint> cell, Expr<float> t0) {
      const auto bit = 1u << page_ranges_gpu->read(cell).x;
      mask |= bit;
      $if(t0 < first_t) {
        first_bit = bit;
        first_t = t0;
      };
      // The immutable preload maps each page to its own slot.
      if (page_lifetimes) { record_page_lifetime(event, cell, lifetime_lane); }
      else if (telemetry) { pages += 1u; }
    };
    if (!proxy_rows.empty()) {
      // Each subtree is a contiguous preorder interval. Descend on hit
      // and skip the complete subtree on miss. A leaf escapes to i+1.
      UInt cursor = 0u;
      $while(cursor < static_cast<luisa::uint>(proxy_rows.size() / 2u)) {
        const UInt node = cursor;
        const auto a = proxy_nodes->read(node * 2u);
        const auto b = proxy_nodes->read(node * 2u + 1u);
        cursor = a.w;
        visit_box(as<luisa::float3>(a.xyz()), as<luisa::float3>(b.xyz()), [&](Expr<float> t) {
          cursor = node + 1u;
          $if(b.w < cell_count) { visit_cell(b.w, t); };
        });
      };
    } else {
      static_cast<void>(proxy_accel->traverse(ray, {.visibility_mask = 0xffu})
          .on_procedural_candidate([&](ProceduralCandidate &cand) noexcept {
            const auto cell = cand.hit()->prim;
            $if(cell < cell_count) {
              const auto aabb = cell_aabbs_gpu->read(cell);
              visit_box(make_float3(aabb.packed_min[0], aabb.packed_min[1], aabb.packed_min[2]),
                        make_float3(aabb.packed_max[0], aabb.packed_max[1], aabb.packed_max[2]),
                        [&](Expr<float> t) { visit_cell(cell, t); });
            };
          }).trace());
    }
    if (telemetry && !page_lifetimes) {
      $if(pages != 0u) { record_ray_event(event, pages); };
    }
    // Visit the nearest proxy's bank first. For shadow rays the caller
    // stops this loop at the first visible, non-self triangle.
    $while(mask != 0u) {
      const UInt bank = ctz(first_bit);
      mask &= ~first_bit;
      first_bit = mask & (0u - mask);
      record_ray_event(ray_counters + event / 2u);
      visit(bank);
    };
  }

  // For banked pages the order key is independent of residency. The ray and
  // its t_min stay fixed across a suspend, so the same slab produces the same
  // entry value. A page advances the cursor only after a resident query.
  [[nodiscard]] luisa::compute::Bool page_unvisited(const luisa::compute::UInt4 &lo,
      const luisa::compute::UInt4 &hi, luisa::compute::Expr<luisa::uint> page,
      luisa::compute::Expr<float> t) const noexcept {
    if (!paged()) { return !partition_storage::test_cell_bit(lo, hi, page); }
    const auto entry = lo.y.as<float>();
    return (lo.x == 0u) | (t > entry) | ((t == entry) & (page >= lo.x));
  }

  [[nodiscard]] luisa::compute::Bool earlier_page(luisa::compute::Expr<float> t,
      luisa::compute::Expr<luisa::uint> page, luisa::compute::Expr<float> current_t,
      luisa::compute::Expr<luisa::uint> current_page) const noexcept {
    if (!paged()) { return t < current_t; }
    return (t < current_t) | ((t == current_t) & (page < current_page));
  }

  [[nodiscard]] std::span<const scene::PartitionedInstanceRecord>
  records_for_cell(std::uint32_t cell_idx) const noexcept {
    if (cell_idx == ooc_part_invalid_id) { return {}; }
    const auto &cell = partition_set->cells[cell_idx];
    return std::span{partition_set->records}.subspan(cell.first_record, cell.record_count);
  }

  void encode_slot_build(SlotState &slot, std::uint32_t cell_idx,
                         luisa::compute::CommandList &cmds) {
    using luisa::compute::AccelBuildCommand;
    const auto records = records_for_cell(cell_idx);
    const auto count = static_cast<std::uint32_t>(records.size());
    const auto build_count = std::max(1u, count);
    record_sub_tlas_build(build_count, build_count);
    luisa::vector<AccelBuildCommand::Modification> modifications;
    modifications.reserve(build_count);
    if (records.empty()) {
      // Even an empty slot must bind a valid TLAS. Its sole instance is invisible.
      auto &mod = modifications.emplace_back(0u);
      mod.set_primitive(templates[0].mesh_handle);
      mod.set_transform(luisa::make_float4x4(1.0f));
      mod.set_visibility(0u);
      mod.set_opaque(false);
      mod.set_user_id(0u);
      slot.scratch_instance_meta[0] = luisa::make_uint2(0u, 0u);
    } else {
      // This slot may be resized on every swap. Publish complete rows so
      // builds do not depend on preservation of a previous native buffer.
      for (std::uint32_t i = 0u; i < count; ++i) {
        const auto &rec = records[i];
        const auto &tpl = templates[rec.template_index];
        auto &mod = modifications.emplace_back(i);
        mod.set_transform_data(rec.transform_3x4.data());
        mod.set_primitive(tpl.mesh_handle);
        mod.set_visibility(tpl.ray_visibility);
        // Non-opaque candidates run the exact global primitive self-exclusion test.
        mod.set_opaque(false);
        mod.set_user_id(tpl.template_object_index);
        slot.scratch_instance_meta[i] = luisa::make_uint2(rec.global_id, tpl.source_primitive_offset);
      }
    }
    // Slot state belongs to this cache. Submit the dense descriptors directly,
    // bypassing Accel's per-instance mutation map while retaining the RHI build.
    cmds << slot.instance_meta_gpu.view(0u, build_count).copy_from(slot.scratch_instance_meta.data())
         << luisa::make_unique<AccelBuildCommand>(slot.accel.handle(), build_count,
                luisa::compute::AccelBuildRequest::FORCE_BUILD, std::move(modifications), false);
  }

  // Keep every bank at a fixed native instance count. Padding remains a valid
  // pinned BLAS with a zero visibility mask, so a range can be filled again
  // without changing the build geometry. Never expose neighboring ranges.
  void flush_page_banks(luisa::compute::CommandList &cmds) {
    using luisa::compute::AccelBuildCommand;
    for (std::uint32_t b = 0; b < physical_banks; ++b) {
      auto &bank = slots[b];
      const bool first = !bank_built[b];
      luisa::vector<AccelBuildCommand::Modification> mods;
      std::uint64_t identities = 0;
      bool primitive_changed = first;
      for (auto s = b; s < active_slots; s += physical_banks) {
        const auto previous_cell = previous_cells[s];
        const auto cell = slots[s].loaded_cell;
        if (!first && previous_cell == cell) { continue; }
        const auto previous = records_for_cell(previous_cell);
        const auto records = records_for_cell(cell);
        const auto base = (s / physical_banks) * max_cell_records;
        const auto count = static_cast<std::uint32_t>(records.size());
        const auto dirty = first ? max_cell_records : std::max(count, static_cast<std::uint32_t>(previous.size()));
        for (std::uint32_t i = 0; i < dirty; ++i) {
          auto &mod = mods.emplace_back(base + i);
          if (i < count) {
            const auto &rec = records[i];
            const auto &tpl = templates[rec.template_index];
            mod.set_transform_data(rec.transform_3x4.data());
            if (i >= previous.size() || previous[i].template_index != rec.template_index) {
              mod.set_primitive(tpl.mesh_handle);
              mod.set_visibility(tpl.ray_visibility);
              mod.set_opaque(false);
              mod.set_user_id(tpl.template_object_index);
              primitive_changed = true;
            }
            bank.scratch_instance_meta[base + i] = luisa::make_uint2(rec.global_id, tpl.source_primitive_offset);
          } else {
            if (first) {
              mod.set_primitive(templates[0].mesh_handle);
              mod.set_transform(luisa::make_float4x4(1.0f));
              mod.set_opaque(false);
              mod.set_user_id(0u);
            }
            mod.set_visibility(0u);
          }
        }
        if (count) {
          cmds << bank.instance_meta_gpu.view(base, count).copy_from(bank.scratch_instance_meta.data() + base);
          identities += count;
        }
        previous_cells[s] = cell;
      }
      if (mods.empty()) { continue; }
      const auto refit = page_budget.allow_update && !primitive_changed;
      const auto request = refit ? luisa::compute::AccelBuildRequest::PREFER_UPDATE :
                                   luisa::compute::AccelBuildRequest::FORCE_BUILD;
      stats.refit_requests += refit ? 1u : 0u;
      record_sub_tlas_build(mods.size(), identities);
      cmds << luisa::make_unique<AccelBuildCommand>(bank.accel.handle(),
          static_cast<luisa::uint>(bank.scratch_instance_meta.size()), request, std::move(mods), false);
      bank_built[b] = true;
    }
  }

  void ensure_device_initialized_locked(luisa::compute::CommandList &cmds) {
    if (initialized_on_device) {
      return;
    }
    if (proxy_rows.empty()) {
      cmds << cell_aabbs_gpu.copy_from(cell_aabbs_host.data())
           << proxy_primitive.build()
           << proxy_accel.build(luisa::compute::Accel::BuildRequest::FORCE_BUILD);
    } else {
      cmds << proxy_nodes.copy_from(proxy_rows.data());
    }
    cmds << demand_counts_gpu.copy_from(zero_cells_host.data())
         << aux_miss_counts_gpu.copy_from(zero_cells_host.data())
         << slot_touched_gpu.copy_from(zero_slots_host.data());
    if (live_main_demand_gpu) cmds << live_main_demand_gpu.copy_from(zero_cells_host.data());
    if (records_table_gpu) {
      cmds << records_table_gpu.copy_from(records_table_host.data());
    }
    if (paged() && !portable_pages) {
      if (!mapped_banks) { flush_page_banks(cmds); }
    } else {
      for (auto &slot : slots) {
        if (slot.loaded_cell == ooc_part_invalid_id) {
          encode_slot_build(slot, ooc_part_invalid_id, cmds);
        }
      }
    }
    if (telemetry) { cmds << ray_metrics_gpu.copy_from(ray_zeros.data()); }
    initialized_on_device = true;
  }

  void load_cell_into_slot_locked(std::uint32_t cell_idx,
                                  std::uint32_t slot_idx,
                                  luisa::compute::CommandList &cmds,
                                  PartitionPageLifetimes::Source source = PartitionPageLifetimes::preload) {
    if (page_lifetimes) page_lifetimes->replace(slot_idx, source);
    auto &st = slots[slot_idx];
    if (st.loaded_cell != ooc_part_invalid_id &&
        st.loaded_cell < cell_count) {
      cell_to_slot_host[st.loaded_cell] = ooc_part_invalid_id;
      resident_flags_host[st.loaded_cell] = 0u;
      ++stats.evictions;
    }

    if (!paged() || portable_pages) { encode_slot_build(st, cell_idx, cmds); }
    const auto count = partition_set->cells[cell_idx].record_count;

    st.loaded_cell = cell_idx;
    st.last_used_tick = ++tick;
    cell_to_slot_host[cell_idx] = slot_idx;
    resident_flags_host[cell_idx] = 1u;

    ++stats.loads;
    stats.instances_uploaded += count;
    stats.peak_slot_instances = std::max<std::uint32_t>(
        stats.peak_slot_instances, count);
  }

  void upload_tables_locked(luisa::compute::CommandList &cmds) {
    if (paged() && !portable_pages && !mapped_banks) { flush_page_banks(cmds); }
    cmds << cell_to_slot_gpu.copy_from(cell_to_slot_host.data())
         << resident_flags_gpu.copy_from(resident_flags_host.data());
  }

  // A layout hint is only a permutation of complete logical pages, never
  // geometry. Fingerprint the directory in logical ID order to reject stale
  // or differently partitioned captures without scanning the instance array.
  std::uint64_t heat_signature() const {
    std::uint64_t h = 14695981039346656037ull;
    auto mix = [&](std::uint32_t word) { h = (h ^ word) * 1099511628211ull; };
    for (const auto &c : partition_set->cells) {
      mix(c.first_record);
      mix(c.record_count);
      mix(partition_set->records[c.first_record].global_id);
      mix(partition_set->records[c.first_record + c.record_count - 1u].global_id);
      for (const auto &v : {c.bounds_min, c.bounds_max}) {
        mix(std::bit_cast<std::uint32_t>(v.x));
        mix(std::bit_cast<std::uint32_t>(v.y));
        mix(std::bit_cast<std::uint32_t>(v.z));
      }
    }
    return h;
  }

  void log_heat(std::span<const std::uint64_t> queries) const {
    std::ostringstream j;
    j << "{\"version\":1,\"signature\":" << heat_signature() << ",\"cells\":" << cell_count
      << ",\"records\":" << partition_set->records.size() << ",\"queries\":[";
    for (std::uint32_t p = 0; p < cell_count; ++p) { j << (p ? "," : "") << queries[p]; }
    j << "],\"sizes\":[";
    for (std::uint32_t p = 0; p < cell_count; ++p) {
      j << (p ? "," : "") << partition_set->cells[p].record_count;
    }
    j << "]}";
    LUISA_INFO("PSYCLES_PART_HEAT_JSON={}", j.str());
  }

  bool apply_heat_layout(const char *path, bool request_local, std::uint32_t coarse_banks,
                         bool measure_page_lifetimes, std::uint64_t extra_bytes) {
    if (!host_footprint || !physical_banks || !use_bank_mask) { return false; }
    const auto &set = *partition_set;
    std::ifstream in(path);
    std::string tag;
    std::uint64_t signature{}, cells{}, records{};
    in.width(32);
    if (!(in >> tag >> signature >> cells >> records) || tag != "PSYCLES_PART_HEAT_V1" ||
        cells != cell_count || records != set.records.size() || signature != heat_signature()) {
      return false;
    }
    std::vector<std::uint64_t> queries(cell_count);
    std::uint64_t total = 0;
    for (auto &q : queries) {
      in >> std::ws;
      if (in.peek() == '-' || !(in >> q) || q > UINT64_MAX - total) { return false; }
      total += q;
    }
    if (!(in >> std::ws).eof() || in.bad()) { return false; }

    // Reserving a small hot bank can put the other banks over a native
    // build limit. Try larger bank counts within the original coarse budget
    // before falling back to the already validated, unpermuted layout.
    std::vector<std::uint32_t> order, starts;
    std::uint64_t target{};
    const auto heat_plan = plan_partition_pages(
        device, set.coarse_cell_count, set.coarse_max_records, coarse_banks,
        cell_count, max_cell_records, measure_page_lifetimes, true,
        [&](PartitionPageBudget candidate) {
          if (candidate.banks < physical_banks ||
              candidate.reserved_bytes + 2u * extra_bytes > candidate.coarse_bytes) {
            return false;
          }
          candidate.reserved_bytes += 2u * extra_bytes;
          target = (candidate.coarse_bytes - candidate.reserved_bytes) / 2u;
          const auto limit = target >= host_footprint ? records :
              static_cast<std::uint64_t>(records * (static_cast<double>(target) / host_footprint) * 0.95);
          return plan_partition_heat(set, candidate.banks, limit, queries, order, starts) &&
                 host_plan_fits(starts, candidate);
        });
    if (!heat_plan.banks) { return false; }
    physical_banks = heat_plan.banks;
    page_budget = heat_plan;
    page_budget.fixed_bytes += extra_bytes;
    page_budget.upload_bytes += extra_bytes;
    page_budget.reserved_bytes += 2u * extra_bytes;
    std::uint32_t bank = 0, dest = 0, hot_pages = 0;
    std::uint64_t hot_queries = 0;
    for (const auto page : order) {
      if (dest == starts[bank + 1u]) { ++bank; }
      const auto n = set.cells[page].record_count;
      LUISA_ASSERT(dest + n <= starts[bank + 1u], "Incomplete heat bank.");
      page_ranges[page] = luisa::make_uint4(bank, dest - starts[bank], n, 0u);
      if (bank == 0) { ++hot_pages; hot_queries += queries[page]; }
      dest += n;
    }
    LUISA_ASSERT(dest == records && bank + 1u == physical_banks, "Incomplete heat layout.");
    host_bank_starts.swap(starts);
    host_page_order.swap(order);
    if (request_local) { hot_local_cap = target; }
    std::ostringstream j;
    j << "{\"signature\":" << signature << ",\"cells\":" << cells << ",\"records\":" << records
      << ",\"hot_pages\":" << hot_pages << ",\"hot_records\":" << host_bank_starts[1]
      << ",\"hot_queries\":" << hot_queries << ",\"queries\":" << total
      << ",\"target_bytes\":" << target << '}';
    LUISA_INFO("PSYCLES_PART_LAYOUT_JSON={}", j.str());
    return true;
  }

  bool plan_host_banks(std::uint32_t bank_count) {
    const auto &set = *partition_set;
    const auto records = set.records.size();
    if (records > ooc_part_source_object_mask || !bank_count || bank_count > cell_count) {
      LUISA_WARNING("Host partition TLAS cannot address {} records in {} banks.", records, bank_count);
      return false;
    }
    // Choose only boundaries between pages. Each input range is dense and
    // retains its original record order, including repeated transforms.
    auto &starts = host_bank_starts;
    starts = {0u};
    // Logical page indices are also cursor tie-breakers. Permuted page
    // directories must not change either page identity or the record order.
    page_ranges.resize(cell_count);
    std::vector<std::uint32_t> order(cell_count);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
      return set.cells[a].first_record < set.cells[b].first_record;
    });
    std::uint32_t next = 0;
    for (std::uint32_t rank = 0; rank < cell_count; ++rank) {
      const auto page = order[rank];
      const auto &c = set.cells[page];
      if (c.first_record != next || !c.record_count || c.record_count > records - next) {
        LUISA_WARNING("Non-dense mapped partition at page {}.", page);
        return false;
      }
      if (starts.size() < bank_count && next != starts.back() &&
          (next >= records * starts.size() / bank_count ||
           cell_count - rank == bank_count - starts.size())) {
        starts.push_back(next);
      }
      page_ranges[page] = luisa::make_uint4(static_cast<luisa::uint>(starts.size() - 1u),
                                           next - starts.back(), c.record_count, 0u);
      next += c.record_count;
    }
    if (next != records || starts.size() != bank_count) {
      LUISA_WARNING("Incomplete mapped partition.");
      return false;
    }
    starts.push_back(next);
    return true;
  }

  // One whole-bank build at a time. Estimates come from the bound device,
  // so the reservation includes its largest temporary working set only once.
  bool host_plan_fits(std::span<const std::uint32_t> starts,
                      const PartitionPageBudget &plan, std::uint64_t *footprint = nullptr,
                      std::uint64_t *promotion_limit = nullptr) {
    if (starts.size() != plan.banks + 1u) { return false; }
    auto *pinned = device.extension<luisa::compute::PinnedMemoryExt>();
    GeometryMemoryBudget live{};
    if (!pinned || pinned->device() != device.impl() || !query_geometry_budget(device, live)) {
      return false;
    }
    std::uint64_t host = 0u, local = 0u, temporary = 0u, transient_local = 0u;
    for (std::size_t i = 1; i < starts.size(); ++i) {
      const auto n = starts[i] - starts[i - 1u];
      if (!n || n > (1u << 22u)) { return false; }
      const auto sizes = luisa::compute::Accel::query_static_sizes(device, n);
      if (!sizes.host_bytes || sizes.host_bytes > (1ull << 30u) ||
          sizes.temporary_local_bytes > (1ull << 30u) ||
          sizes.local_bytes > plan.coarse_bytes - std::min(plan.coarse_bytes, local) ||
          sizes.input_bytes > UINT64_MAX - sizes.scratch_bytes) { return false; }
      host += sizes.host_bytes;
      local += sizes.local_bytes;
      const auto temp = sizes.input_bytes + sizes.scratch_bytes;
      if (sizes.temporary_local_bytes > temp) { return false; }
      // The command holds a dense, growing vector of instance descriptors.
      // Include growth during staging and overlap with native build inputs.
      const auto dense = std::uint64_t{n} * sizeof(luisa::compute::Accel::Modification);
      const auto host_inputs = temp - sizes.temporary_local_bytes;
      temporary = std::max(temporary, std::max(3u * dense, 2u * dense + host_inputs));
      transient_local = std::max(transient_local, sizes.temporary_local_bytes);
    }
    const auto hits = std::uint64_t{starts.back()} * 64u;
    if (temporary > UINT64_MAX - hits - host) { return false; }
    const auto total = host + hits + temporary;
    if (const auto *env = std::getenv("PSYCLES_OOC_PART_HOST_LIMIT_MIB")) {
      std::uint64_t mib{};
      const auto end = env + std::strlen(env);
      const auto r = std::from_chars(env, end, mib);
      if (r.ec != std::errc{} || r.ptr != end || mib > (UINT64_MAX >> 20u) ||
          total > (mib << 20u)) { return false; }
    }
    const auto headroom = partition_local_headroom(plan, live.local_available, local, transient_local);
    if (!headroom || live.host_available < partition_memory_margin ||
        total > live.host_available - partition_memory_margin) {
      LUISA_WARNING("Static TLAS budget insufficient: host={} available={}, local={} transient={} available={}.",
                    total, live.host_available, local, transient_local, live.local_available);
      return false;
    }
    if (footprint) { *footprint = host; }
    if (promotion_limit) { *promotion_limit = std::min(*promotion_limit, *headroom); }
    LUISA_INFO("Static TLAS preflight: {} banks, {} host AS, {} hit, {} temporary host, "
               "{} local, {} temporary local bytes.", plan.banks, host, hits, temporary, local, transient_local);
    return true;
  }

  bool build_host_banks(luisa::compute::Stream &stream) {
    if (host_built) { return true; }
    const auto &set = *partition_set;
    const auto &starts = host_bank_starts;
    if (active_slots != cell_count ||
        !host_plan_fits(starts, page_budget, nullptr, &hot_local_cap)) { return false; }
    auto *pinned = device.extension<luisa::compute::PinnedMemoryExt>();
    std::uint64_t before{}, after{}, os_budget{}, local_bytes{}, temporary_local{};
    query_os_local_vram(device, before, os_budget);
    for (std::uint32_t b = 0; b < physical_banks; ++b) {
      const auto count = starts[b + 1u] - starts[b];
      const auto sizes = luisa::compute::Accel::query_static_sizes(device, count);
      if (!sizes.host_bytes) { return false; }
      using Storage = luisa::compute::AccelOption::Storage;
      if (b == 0u && sizes.host_bytes > hot_local_cap) { hot_local_cap = 0u; }
      const auto promote = b == 0u ? hot_local_cap : 0ull;
      auto slot_opt = partition_storage::partition_sub_tlas_accel_option();
      slot_opt.storage = promote ? Storage::PREFER_DEVICE : Storage::HOST;
      auto &accel = slots[b].accel;
      accel = device.create_accel(slot_opt);
      temporary_local = std::max(temporary_local, sizes.temporary_local_bytes);
      stats.host_as_input_bytes = std::max(stats.host_as_input_bytes, sizes.input_bytes);
      stats.host_as_scratch_bytes = std::max(stats.host_as_scratch_bytes, sizes.scratch_bytes);
      auto &hits = slots[b].host_hits;
      hits = pinned->allocate_pinned_memory<luisa::uint4>(
          count * 4u, {.write_combined = true, .prefer_host = true});
      static_assert(sizeof(luisa::uint4) == 16u);
      if (!hits) { return false; }
      auto *out = static_cast<luisa::uint4 *>(hits.native_handle());
      if (!out || hits.size_bytes() != count * 64ull) { return false; }
      // Generate the two arrays together. Traversal indices always refer
      // to the same identity and original transform used in shading.
      partition_storage::for_each_bank_record(set, host_page_order, starts[b], count, [&](std::uint32_t i, const auto &rec) {
        LUISA_ASSERT(rec.template_index < templates.size(), "Invalid mapped template index.");
        const auto &tpl = templates[rec.template_index];
        out[4u * i] = luisa::make_uint4(rec.global_id, tpl.source_primitive_offset,
                                        tpl.template_object_index, 0u);
        const auto &m = rec.transform_3x4;
        const auto transform = luisa::make_float4x4(
            luisa::make_float4(m[0], m[4], m[8], 0.f),
            luisa::make_float4(m[1], m[5], m[9], 0.f),
            luisa::make_float4(m[2], m[6], m[10], 0.f),
            luisa::make_float4(m[3], m[7], m[11], 1.f));
        accel.emplace_back_handle(tpl.mesh_handle, transform, tpl.ray_visibility, false,
                                  tpl.template_object_index);
        static_assert(sizeof(m) == sizeof(luisa::uint4) * 3u);
        std::memcpy(out + 4u * i + 1u, m.data(), sizeof(m));
      });
      std::atomic_thread_fence(std::memory_order_seq_cst);
      pinned->flush_range(hits.handle(), 0, hits.size_bytes());
      stats.host_hit_record_bytes += hits.size_bytes();
      stream << accel.build() << luisa::compute::synchronize();
      const auto built = accel.storage_info();
      if (accel.size() != count || (!built.host_bytes && !built.local_bytes) ||
          built.host_bytes > sizes.host_bytes ||
          built.local_bytes > sizes.local_bytes + promote) {
        LUISA_WARNING("Static TLAS bank {} of {} failed its placement contract ({} host, {} local).",
                      b, physical_banks, built.host_bytes, built.local_bytes);
        return false;
      }
      stats.host_as_bytes += built.host_bytes;
      local_bytes += built.local_bytes;
      LUISA_INFO("Static TLAS bank {}: {} instances, {} host, {} local bytes.",
                 b, count, built.host_bytes, built.local_bytes);
    }
    if (local_bytes > page_budget.coarse_bytes - page_budget.reserved_bytes) { return false; }
    stream << page_ranges_gpu.copy_from(page_ranges.data()) << luisa::compute::synchronize();
    query_os_local_vram(device, after, os_budget);
    const auto allowance = page_budget.coarse_bytes - page_budget.reserved_bytes;
    // Driver pools may retain build scratch or allocate in larger chunks.
    // The actual persistent allocations are capped above. Check *live*
    // headroom in both heaps after the last build instead of treating the
    // process-wide delta as another persistent TLAS allocation.
    const auto growth = after - std::min(before, after);
    GeometryMemoryBudget live{};
    if (!query_geometry_budget(device, live) || live.host_available < partition_memory_margin ||
        live.local_available < partition_memory_margin + page_budget.reserved_bytes) {
      LUISA_WARNING("Static TLAS post-build budget insufficient: host={} local={} reserved={}.",
                    live.host_available, live.local_available, page_budget.reserved_bytes);
      return false;
    }
    LUISA_INFO("Static TLAS local growth={} persistent={} temporary={} allowance={} "
               "remaining_local={} remaining_host={} bytes.",
               growth, local_bytes, temporary_local, allowance, live.local_available, live.host_available);
    // Only split the static bank path. Faultable traversal keeps its
    // original suspend points and per-ray tested-cell state.
    if (const auto *v = std::getenv("PSYCLES_SPLIT_PARTITION_TRACE");
        use_bank_mask && v) {
      split_trace = std::string_view{v} == "1";
    }
    if (const auto *v = std::getenv("PSYCLES_OOC_PART_SINGLE_PASS");
        use_bank_mask && v && std::string_view{v} == "1") {
      use_single_pass = true;
      LUISA_INFO("Mapped partition single-pass closest traversal enabled.");
    }
    stats.fixed_bytes += local_bytes;
    stats.reserved_bytes += local_bytes;
    LUISA_INFO("PSYCLES_PART_PLACEMENT_JSON={{\"local_bytes\":{},\"host_bytes\":{},\"local_cap\":{}}}",
               local_bytes, stats.host_as_bytes, hot_local_cap);
    LUISA_INFO("Hardware partition TLAS: {} banks, {} records, {} host AS bytes, "
               "{} hit bytes, {} transient scratch and {} input bytes.",
               physical_banks, set.records.size(), stats.host_as_bytes, stats.host_hit_record_bytes,
               stats.host_as_scratch_bytes, stats.host_as_input_bytes);
    host_built = true;
    return true;
  }

  bool submit_preload_locked(luisa::compute::Stream &stream, luisa::compute::CommandList &cmds) {
    for (auto flag : {"PSYCLES_OOC_PART_VK_DIRECT", "PSYCLES_OOC_PART_PINNED_COPY"}) {
      if (const auto *request = std::getenv(flag); request && std::string_view{request} == "1") {
        LUISA_WARNING("{} has been retired. Using standard acceleration structure builds.", flag);
      }
    }
    stream << cmds.commit() << luisa::compute::synchronize();
    return !mapped_banks || build_host_banks(stream);
  }

  void service_counts_locked(luisa::compute::Stream &stream,
                             luisa::compute::Buffer<luisa::uint> &counts_buf,
                             bool is_aux) {
    auto *trace = telemetry && telemetry->active ? &*telemetry : nullptr;
    const unsigned source = is_aux ? 1u : 0u;
    const auto service_start = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    luisa::vector<luisa::uint> host_counts(cell_count, 0u);
    luisa::vector<luisa::uint> host_touched(active_slots, 0u);
    luisa::compute::CommandList init_cmds;
    ensure_device_initialized_locked(init_cmds);
    if (!init_cmds.empty()) {
      stream << init_cmds.commit();
    }
    luisa::vector<luisa::uint> live_main, live_aux;
    if (live_main_demand_gpu) {
      live_main.resize(cell_count);
      stream << live_main_demand_gpu.copy_to(live_main.data());
      if (!is_aux) {
        live_aux.resize(cell_count);
        stream << aux_miss_counts_gpu.copy_to(live_aux.data());
      }
    }
    if (page_lifetimes) {
      stream << ray_metrics_gpu.view(0u, page_snapshot.size()).copy_to(page_snapshot.data());
    }
    if (trace && milestones) { milestones->enqueue_poll(stream, false); }
    stream << counts_buf.copy_to(host_counts.data())
           << slot_touched_gpu.copy_to(host_touched.data());
    if (!live_main_demand_gpu || !is_aux) {
      stream << counts_buf.copy_from(zero_cells_host.data());
    }
    stream << slot_touched_gpu.copy_from(zero_slots_host.data())
           << luisa::compute::synchronize();
    if (page_lifetimes) { page_lifetimes->observe(page_snapshot, false); }
    if (trace) {
      trace->by[source].demand_read_reset_wait_ms += partition_storage::steady_ms_since(service_start);
      observe_sample_mask(service_start, false);
      trace->observe(source, host_counts, cell_to_slot_host, host_touched, resident_flags_host);
    }
    const auto finish_trace = [&] {
      if (trace) {
        trace->finish_batch(host_counts, cell_to_slot_host);
        trace->by[source].service_ms += partition_storage::steady_ms_since(service_start);
      }
    };

    if (!is_aux && trace_primary_batch) {
      std::uint64_t valid = 0u, resident = 0u;
      std::uint32_t busiest = 0u;
      for (std::uint32_t c = 0u; c < cell_count; ++c) {
        valid += host_counts[c];
        if (resident_flags_host[c]) { resident += host_counts[c]; }
        if (host_counts[c] > host_counts[busiest]) { busiest = c; }
      }
      LUISA_INFO("Partition queue demands valid={} resident={} top_cell={} top_count={}",
                 valid, resident, busiest, cell_count ? host_counts[busiest] : 0u);
    }

    for (std::uint32_t s = 0u; s < active_slots; ++s) {
      if (host_touched[s] != 0u) {
        slots[s].last_used_tick = ++tick;
      }
    }

    struct DemandItem {
      std::uint32_t cell;
      luisa::uint count;
    };
    std::vector<DemandItem> missing;
    // A selected boundary must be able to advance. Reserve its most-wanted
    // page and use the remaining slots for the largest live joint cohorts.
    // Keeping resident pages on equal demand avoids replacing a useful AS.
    luisa::vector<luisa::uint> desired;
    if (live_main_demand_gpu) {
      const auto required = std::max_element(host_counts.begin(), host_counts.end());
      if (*required == 0u) {
        finish_trace();
        return;
      }
      const auto mandatory = static_cast<std::uint32_t>(required - host_counts.begin());
      struct RankedPage { std::uint32_t page; std::uint64_t count; };
      std::vector<RankedPage> candidates;
      for (std::uint32_t c = 0u; c < cell_count; ++c) {
        const auto main = is_aux ? live_main[c] : std::max(live_main[c], host_counts[c]);
        const auto aux = is_aux ? host_counts[c] : live_aux[c];
        const auto demand = static_cast<std::uint64_t>(main) + aux;
        if (demand != 0u) candidates.push_back({c, demand});
      }
      std::sort(candidates.begin(), candidates.end(), [&](const RankedPage &a, const RankedPage &b) {
        if ((a.page == mandatory) != (b.page == mandatory)) return a.page == mandatory;
        if (a.count != b.count) return a.count > b.count;
        if (resident_flags_host[a.page] != resident_flags_host[b.page]) return resident_flags_host[a.page] != 0u;
        return a.page < b.page;
      });
      desired.resize(cell_count, 0u);
      for (std::size_t i = 0; i < std::min<std::size_t>(active_slots, candidates.size()); ++i) {
        const auto page = candidates[i].page;
        desired[page] = 1u;
        if (trace && resident_flags_host[page] && (is_aux ? live_main[page] : live_aux[page])) {
          ++trace->by[source].retained_with_other_demand;
        }
      }
    }
    const auto &service_counts = live_main_demand_gpu ? desired : host_counts;
    missing.reserve(cell_count);
    for (std::uint32_t c = 0u; c < cell_count; ++c) {
      if (service_counts[c] > 0u && cell_to_slot_host[c] == ooc_part_invalid_id) {
        missing.push_back(DemandItem{.cell = c, .count = host_counts[c]});
      }
    }
    if (missing.empty()) {
      finish_trace();
      return;
    }

    if (is_aux) {
      ++stats.aux_miss_batches;
    } else {
      ++stats.demand_batches;
    }

    std::sort(missing.begin(), missing.end(),
              [](const DemandItem &a, const DemandItem &b) noexcept {
                if (a.count != b.count) {
                  return a.count > b.count;
                }
                return a.cell < b.cell;
              });

    std::vector<bool> slot_protected(active_slots, false);
    for (std::uint32_t s = 0u; s < active_slots; ++s) {
      const auto lc = slots[s].loaded_cell;
      if (lc != ooc_part_invalid_id && lc < cell_count && service_counts[lc] > 0u) {
        slot_protected[s] = true;
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    luisa::compute::CommandList cmds;
    bool loaded_any = false;
    for (const auto &item : missing) {
      if (cell_to_slot_host[item.cell] != ooc_part_invalid_id) {
        continue;
      }
      std::uint32_t victim = ooc_part_invalid_id;
      for (std::uint32_t s = 0u; s < active_slots; ++s) {
        if (slots[s].loaded_cell == ooc_part_invalid_id && !slot_protected[s]) {
          victim = s;
          break;
        }
      }
      if (victim == ooc_part_invalid_id) {
        std::uint64_t best_tick = std::numeric_limits<std::uint64_t>::max();
        for (std::uint32_t s = 0u; s < active_slots; ++s) {
          if (!slot_protected[s] && slots[s].last_used_tick <= best_tick) {
            best_tick = slots[s].last_used_tick;
            victim = s;
          }
        }
      }
      if (victim == ooc_part_invalid_id) {
        break;
      }
      if (trace) {
        auto &d = trace->by[source];
        ++d.loads;
        d.admitted_pages += item.count != 0u;
        if (live_main_demand_gpu) {
          const auto opposite = is_aux ? live_main[item.cell] : live_aux[item.cell];
          const auto same = is_aux ? item.count : std::max(item.count, live_main[item.cell]);
          d.imports_with_other_demand += opposite != 0u;
          d.other_demand_frames_at_import += opposite;
          d.imports_other_cohort_only += opposite != 0u && same == 0u;
          d.imports_outside_selected_boundary += item.count == 0u;
        }
        d.admitted_requests += item.count;
        d.records += partition_set->cells[item.cell].record_count;
        const auto previous = slots[victim].loaded_cell;
        if (previous != ooc_part_invalid_id) {
          ++d.evictions;
          trace->recent.push_back({trace->batch, previous, source});
        }
      }
      load_cell_into_slot_locked(item.cell, victim, cmds,
          is_aux ? PartitionPageLifetimes::auxiliary : PartitionPageLifetimes::main);
      slot_protected[victim] = true;
      loaded_any = true;
    }
    if (loaded_any) {
      upload_tables_locked(cmds);
      if (trace) {
        auto &d = trace->by[source];
        ++d.load_batches;
        d.mapping_upload_bytes += cell_to_slot_gpu.size_bytes() + resident_flags_gpu.size_bytes();
        d.encode_ms += partition_storage::steady_ms_since(t0);
        // The reference is independent of scheduler timing. Hold it across
        // this service's build submission and existing synchronization only.
        struct TimingRef {
          luisa::compute::Device &device;
          luisa::string disable;
          bool acquired{};
          ~TimingRef() {
            if (acquired) { static_cast<void>(device.impl()->query(disable)); }
          }
        } timing{device, {}};
        timing.acquired = device.impl()->query(
            luisa::format("stream_timing_enable:{}", stream.handle())) == "1";
        if (timing.acquired) {
          timing.disable = luisa::format("stream_timing_disable:{}", stream.handle());
        }
        const auto gpu_clock = [&]() {
          std::array<std::uint64_t, 3> v{};
          if (timing.acquired) {
            const auto answer = device.impl()->query(
                luisa::format("stream_timing_read:{}", stream.handle()));
            std::istringstream reader{answer.c_str()};
            reader >> v[0] >> v[1] >> v[2];
          }
          return v;
        };
        const auto gpu_begin = gpu_clock();
        const auto submit = std::chrono::steady_clock::now();
        stream << cmds.commit();
        d.submit_ms += partition_storage::steady_ms_since(submit);
        const auto wait = std::chrono::steady_clock::now();
        stream << luisa::compute::synchronize();
        d.sync_ms += partition_storage::steady_ms_since(wait);
        const auto gpu_end = gpu_clock();
        if (gpu_end[2] == gpu_begin[2] + 1u) {
          ++d.timed_gpu_batches;
          d.gpu_command_buffer_ns += gpu_end[0];
        }
      } else {
        stream << cmds.commit() << luisa::compute::synchronize();
      }
      stats.tlas_build_ms += partition_storage::steady_ms_since(t0);
      if (trace_residency && std::chrono::steady_clock::now() >= next_trace) {
        LUISA_INFO("PSYCLES_OOC_PART_PROGRESS_JSON={}", stats.stats_json());
        next_trace = std::chrono::steady_clock::now() + std::chrono::seconds{30};
      }
    }
    finish_trace();
  }

  void emit_trace_closest_step_impl(
      const std::shared_ptr<const TriangleSelfMap> &triangle_self_map,
      const SceneData *caustics_receiver_scene,
      const luisa::compute::Var<luisa::compute::Ray> &ray,
      luisa::compute::Expr<luisa::uint> visibility_mask,
      luisa::compute::Expr<luisa::uint> source_object,
      luisa::compute::Expr<luisa::uint> source_primitive,
      luisa::compute::UInt4 &tested_lo,
      luisa::compute::UInt4 &tested_hi,
      luisa::compute::Float &best_t,
      luisa::compute::Bool &hit_is_part,
      luisa::compute::UInt &part_tpl_obj,
      luisa::compute::UInt &part_prim,
      luisa::compute::UInt &part_gid,
      luisa::compute::Float2 &part_bary,
      luisa::compute::Float4 &o2w_r0,
      luisa::compute::Float4 &o2w_r1,
      luisa::compute::Float4 &o2w_r2,
      const std::function<void(luisa::compute::Expr<luisa::uint>)>
          &part_wait_resident,
      luisa::compute::UInt *miss_cell,
      luisa::compute::UInt *out_placement_id = nullptr) const noexcept;
};

} // namespace psycles::render::detail
