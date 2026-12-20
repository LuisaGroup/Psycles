#include "detail/triangle_self_map.h"
#include "ooc_instance_partition_cache.h"
#include "path_light_links.h"
#include <psycles/luisa/device_execution.h>
#include "detail/partition_heat.h"
#include "ooc_partition_proxy_bvh.h"
#include "ooc_accel_cache.h"
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/runtime/rtx/accel.h>
#include <atomic>
#include <charconv>
#include <cstring>
#include "detail/cache_queue_trace.h"
#include "detail/partition_page_budget.h"
#include "detail/partition_page_lifetimes.h"
#include "detail/partition_sample_milestones.h"

#include "path_tracer_internal.h"

#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/surface_ray.h>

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

namespace psycles::luisa_backend::detail {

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

[[nodiscard]] double steady_ms_since(
    std::chrono::steady_clock::time_point start) noexcept {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

void pad_degenerate_aabb(luisa::float3 &bmin, luisa::float3 &bmax) noexcept {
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
[[nodiscard]] luisa::compute::Float partition_tie_upper_bound(
    luisa::compute::Expr<float> t, luisa::compute::Expr<float> original_limit) noexcept {
  using namespace luisa::compute;
  const auto bits = t.as<luisa::uint>();
  const auto next = ite(t == 0.0f, 1u, ite(t < 0.0f, bits - 1u, bits + 1u));
  return ite(t < original_limit, min(next.as<float>(), original_limit), original_limit);
}

[[nodiscard]] luisa::compute::Bool partition_triangle_precedes(
    luisa::compute::Expr<luisa::uint> gid, luisa::compute::Expr<luisa::uint> prim,
    luisa::compute::Expr<luisa::uint> other_gid, luisa::compute::Expr<luisa::uint> other_prim) noexcept {
  // On exactly coincident authored placements, the later placement wins.
  // Keep triangle order local to that occurrence for edge ties.
  return (gid > other_gid) | ((gid == other_gid) & (prim < other_prim));
}

[[nodiscard]] luisa::compute::AccelOption
partition_sub_tlas_accel_option() noexcept {
  luisa::compute::AccelOption opt{};
  opt.hint = luisa::compute::AccelOption::UsageHint::FAST_BUILD;
  opt.allow_compaction = false;
  opt.allow_update = false;
  return opt;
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

[[nodiscard]] luisa::compute::Bool test_cell_bit(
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

void set_cell_bit(luisa::compute::UInt4 &lo,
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
void for_each_bank_record(const contract::InstancedPartitionSet &set,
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

class OocPartWavefrontExtensionHandler final
    : public luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler {

private:
  std::shared_ptr<OocInstancePartitionCache> _cache;
  const OocInstancePartitionCache::CollectShader *_collect_shader{nullptr};
  const OocInstancePartitionCache::FilterReadyShader *_filter_shader{nullptr};

public:
  OocPartWavefrontExtensionHandler(
      std::shared_ptr<OocInstancePartitionCache> cache,
      const OocInstancePartitionCache::CollectShader *collect_shader,
      const OocInstancePartitionCache::FilterReadyShader *filter_shader) noexcept
      : _cache{std::move(cache)},
        _collect_shader{collect_shader},
        _filter_shader{filter_shader} {}

  [[nodiscard]] luisa::string_view name() const noexcept override {
    return ooc_part_extension_schema;
  }

  [[nodiscard]] luisa::compute::coro::WavefrontCoroExtensionExecution
  execution() const noexcept override {
    return luisa::compute::coro::WavefrontCoroExtensionExecution::stage;
  }

  [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override {
    return true;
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
    _cache->service_demands(ctx.stream);
  }
};

} // namespace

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

struct OocInstancePartitionCache::Impl {
  std::weak_ptr<const LuisaSceneData> shadow_scene;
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
      const auto bytes = descriptors * instance_update_stride;
      // Deprecated aliases for existing Vulkan profiling receipts. The
      // native input stride comes from the device, never the RHI layout.
      out << bytes << ",\"vk_instance_update_upload_bytes\":" << bytes
          << ",\"vk_rhi_instance_update_upload_bytes\":" << bytes
          << ",\"vk_direct_builds\":0,\"vk_direct_descriptors\":0"
          << ",\"vk_direct_descriptor_upload_bytes\":0";
    } else {
      out << "null,\"vk_instance_update_upload_bytes\":0";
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
    CollectShaderKey key;
    CollectShader shader;
    FilterReadyShader filter_shader;
  };

  luisa::compute::Device device;
  std::uint32_t warp_size{0u};
  LuisaOocInstancePartitionOptions options;
  std::shared_ptr<const contract::InstancedPartitionSet> partition_set;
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
       const LuisaOocInstancePartitionOptions &opts,
       std::shared_ptr<const contract::InstancedPartitionSet> pset,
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
      telemetry.emplace();
      instance_update_stride = execution_policy(device).instance_update_stride();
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
      pad_degenerate_aabb(bmin, bmax);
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

    auto slot_opt = partition_sub_tlas_accel_option();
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
    if (!paged()) { return !test_cell_bit(lo, hi, page); }
    const auto entry = lo.y.as<float>();
    return (lo.x == 0u) | (t > entry) | ((t == entry) & (page >= lo.x));
  }

  [[nodiscard]] luisa::compute::Bool earlier_page(luisa::compute::Expr<float> t,
      luisa::compute::Expr<luisa::uint> page, luisa::compute::Expr<float> current_t,
      luisa::compute::Expr<luisa::uint> current_page) const noexcept {
    if (!paged()) { return t < current_t; }
    return (t < current_t) | ((t == current_t) & (page < current_page));
  }

  [[nodiscard]] std::span<const contract::PartitionedInstanceRecord>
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
        slot.scratch_instance_meta[i] = luisa::make_uint2(rec.global_id, tpl.cycles_primitive_offset);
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
            bank.scratch_instance_meta[base + i] = luisa::make_uint2(rec.global_id, tpl.cycles_primitive_offset);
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
      auto slot_opt = partition_sub_tlas_accel_option();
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
      for_each_bank_record(set, host_page_order, starts[b], count, [&](std::uint32_t i, const auto &rec) {
        LUISA_ASSERT(rec.template_index < templates.size(), "Invalid mapped template index.");
        const auto &tpl = templates[rec.template_index];
        out[4u * i] = luisa::make_uint4(rec.global_id, tpl.cycles_primitive_offset,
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
      trace->by[source].demand_read_reset_wait_ms += steady_ms_since(service_start);
      observe_sample_mask(service_start, false);
      trace->observe(source, host_counts, cell_to_slot_host, host_touched, resident_flags_host);
    }
    const auto finish_trace = [&] {
      if (trace) {
        trace->finish_batch(host_counts, cell_to_slot_host);
        trace->by[source].service_ms += steady_ms_since(service_start);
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
        d.encode_ms += steady_ms_since(t0);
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
        d.submit_ms += steady_ms_since(submit);
        const auto wait = std::chrono::steady_clock::now();
        stream << luisa::compute::synchronize();
        d.sync_ms += steady_ms_since(wait);
        const auto gpu_end = gpu_clock();
        if (gpu_end[2] == gpu_begin[2] + 1u) {
          ++d.timed_gpu_batches;
          d.gpu_command_buffer_ns += gpu_end[0];
        }
      } else {
        stream << cmds.commit() << luisa::compute::synchronize();
      }
      stats.tlas_build_ms += steady_ms_since(t0);
      if (trace_residency && std::chrono::steady_clock::now() >= next_trace) {
        LUISA_INFO("PSYCLES_OOC_PART_PROGRESS_JSON={}", stats.stats_json());
        next_trace = std::chrono::steady_clock::now() + std::chrono::seconds{30};
      }
    }
    finish_trace();
  }

  void emit_trace_closest_step_impl(
      const std::shared_ptr<const TriangleSelfMap> &triangle_self_map,
      const LuisaSceneData *caustics_receiver_scene,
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
      luisa::compute::UInt *miss_cell) const noexcept;
};

OocInstancePartitionCache::OocInstancePartitionCache(
    luisa::compute::Device device,
    const LuisaOocInstancePartitionOptions &options,
    std::shared_ptr<const contract::InstancedPartitionSet> partition_set,
    luisa::vector<OocInstancePartitionTemplateInit> templates,
    std::shared_ptr<const TriangleSelfMap> triangle_self_map)
    : _impl{std::make_unique<Impl>(std::move(device), options,
                                  std::move(partition_set),
                                  std::move(templates))} {
  if (triangle_self_map) {
    const auto &offsets = triangle_self_map->geometry_offsets;
    for (const auto &tpl : _impl->templates) {
      if (std::find(offsets.begin(), offsets.end(), tpl.cycles_primitive_offset) != offsets.end()) {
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
  const auto readback_ms = steady_ms_since(t0);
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
  _impl->stats.tlas_build_ms += steady_ms_since(t0);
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
  std::lock_guard lock{_impl->mutex};
  _impl->service_counts_locked(stream, _impl->demand_counts_gpu, false);
}

void OocInstancePartitionCache::service_aux_misses(
    luisa::compute::Stream &stream) {
  std::lock_guard lock{_impl->mutex};
  _impl->service_counts_locked(stream, _impl->aux_miss_counts_gpu, true);
}

void OocInstancePartitionCache::record_aux_miss(
    luisa::compute::Expr<luisa::uint> cell_index) const noexcept {
  $if(cell_index < _impl->cell_count) {
    warp_aggregated_increment(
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
    const LuisaSceneData &scene) const noexcept {
  if (!scene.has_caustics_receivers || !_impl->partition_set ||
      !scene.cycles_svm || !scene.cycles_svm->objects) {
    return false;
  }
  const auto &id_map = scene.cycles_svm->object_identities.instance_indices;
  const auto &flags = scene.cycles_svm->objects->image.object_flags;
  for (const auto &ptpl : _impl->partition_set->templates) {
    const auto it = id_map.find(ptpl.template_instance_id);
    if (it != id_map.end() && it->second < flags.size() &&
        (flags[it->second] &
         static_cast<std::uint32_t>(
             compiler::cycles_svm::SD_OBJECT_CAUSTICS_RECEIVER)) != 0u) {
      return true;
    }
  }
  return false;
}

void OocInstancePartitionCache::Impl::emit_trace_closest_step_impl(
    const std::shared_ptr<const TriangleSelfMap> &triangle_self_map,
    const LuisaSceneData *caustics_receiver_scene,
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
    luisa::compute::UInt *miss_cell) const noexcept {
  const auto *_impl = this;
  using namespace luisa::compute;
  const auto ray_orig = ray->origin();
  const auto ray_dir = ray->direction();
  const auto ray_tmin = ray->t_min();
  const auto is_part_src =
      (source_object != surface_ray::invalid_primitive) &
      ((source_object & ooc_part_source_object_bit) != 0u);
  const auto src_gid = source_object & ooc_part_source_object_mask;

  // This is the effective ray endpoint, or the existing primary TLAS hit.
  // An equal-t partition triangle never displaces that original result.
  const Float original_limit = best_t;
  // A mapped TLAS is immutable across this entire trace. Carry just the
  // winning bank and native instance index through traversal. Materializing
  // all 12 affine components for each intermediate winner creates many
  // long-lived values across every hardware query and every switch arm.
  UInt mapped_winner = ooc_part_invalid_id;
  const auto trace_bank = [&](const UInt &bank, Expr<luisa::uint> base,
                              Expr<luisa::uint> span, Expr<float> search_limit) noexcept {
    const auto sub_ray = make_ray(ray_orig, ray_dir, ray_tmin, search_limit);
    $switch(bank) {
      for (std::uint32_t k = 0u; k < _impl->physical_banks; ++k) {
        $case(k) {
          const auto &accel = _impl->slots[k].accel;
          const auto visit_candidate = [&](SurfaceCandidate &cand, const auto &visit) {
            const auto ch = cand.hit();
            const auto test_source = [&] {
              Bool visible = true;
              if (caustics_receiver_scene != nullptr &&
                  caustics_receiver_scene->cycles_svm &&
                  caustics_receiver_scene->cycles_svm->objects) {
                const auto tpl = _impl->mapped_banks
                    ? _impl->slots[k].host_hits->read(ch->inst * 4u).z
                    : _impl->slots[k].accel->instance_user_id(ch->inst);
                const auto cobj =
                    caustics_receiver_scene->instance_buffer->read(tpl).cycles_object_index;
                const auto flags =
                    caustics_receiver_scene->cycles_svm->objects->object_flag_buffer->read(cobj);
                visible &= (flags & static_cast<unsigned>(
                    compiler::cycles_svm::SD_OBJECT_CAUSTICS_RECEIVER)) != 0u;
              }
              $if(visible & is_part_src) {
                const auto meta = _impl->identity(k, ch->inst);
                visible = !matches_triangle_endpoint(triangle_self_map.get(),
                    meta.x == src_gid, source_primitive, meta.y + ch->prim);
              };
              $if(visible) { visit(ch); };
            };
            if (_impl->paged() && !_impl->use_bank_mask) {
              $if((ch->inst - base) < span) { test_source(); };
            } else { test_source(); }
          };
          const auto publish = [&](const Float &distance, const UInt &inst, const UInt &prim,
                                   const UInt &gid, const Float2 &bary) noexcept {
            $if((distance < best_t) | (hit_is_part & (distance == best_t) &
                partition_triangle_precedes(gid, prim, part_gid, part_prim))) {
              best_t = distance;
              hit_is_part = true;
              part_prim = prim;
              part_gid = gid;
              part_bary = bary;
              if (_impl->mapped_banks) {
                mapped_winner = (k << 24u) | inst;
              } else {
                part_tpl_obj = accel->instance_user_id(inst);
                const auto m = accel->instance_transform(inst);
                o2w_r0 = make_float4(m[0].x, m[1].x, m[2].x, m[3].x);
                o2w_r1 = make_float4(m[0].y, m[1].y, m[2].y, m[3].y);
                o2w_r2 = make_float4(m[0].z, m[1].z, m[2].z, m[3].z);
              }
            };
          };
          if (_impl->use_single_pass) {
            // A hardware commit at the current minimum may suppress another
            // triangle at exactly that t. Reduce winners in software. Only
            // commit a strictly farther candidate: its pruning bound remains
            // above this minimum and every subsequent (non-increasing) one.
            Float distance = best_t;
            UInt inst = ooc_part_invalid_id;
            UInt prim = 0u;
            Float2 bary = make_float2(0.0f);
            static_cast<void>(accel->traverse(sub_ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate([&](SurfaceCandidate &cand) noexcept {
                  visit_candidate(cand, [&](const auto &ch) {
                    const auto t = ch->committed_ray_t;
                    $if(t > distance) {
                      cand.commit();
                    } $elif(t <= distance) {
                      Bool take = (t < distance) | (inst == ooc_part_invalid_id);
                      $if(!take) {
                        // Mapped GIDs are needed only for exact ties and
                        // the final winner, in addition to self exclusion.
                        const auto id = _impl->identity(k, ch->inst).x;
                        const auto other = _impl->identity(k, inst).x;
                        take = partition_triangle_precedes(id, ch->prim, other, prim);
                      };
                      $if(take) {
                        distance = t;
                        inst = ch->inst;
                        prim = ch->prim;
                        bary = ch->bary;
                      };
                    };
                  });
                }).trace());
            $if(inst != ooc_part_invalid_id) {
              const UInt gid = _impl->identity(k, inst).x;
              publish(distance, inst, prim, gid, bary);
            };
          } else {
            const auto nearest = accel->traverse(sub_ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate([&](SurfaceCandidate &cand) noexcept {
                  visit_candidate(cand, [&](const auto &) { cand.commit(); });
                }).trace();
            $if(!nearest->miss() & ((nearest->committed_ray_t < best_t) |
                                    (hit_is_part & (nearest->committed_ray_t == best_t)))) {
              Float distance = nearest->committed_ray_t;
              UInt inst = nearest->inst;
              UInt prim = nearest->prim;
              UInt gid = _impl->identity(k, inst).x;
              Float2 bary = nearest->bary;
              // A committed triangle can hide its equal-distance neighbors in
              // the same TLAS. Revisit this nearest endpoint without committing,
              // keeping the original t_min and the exact native triangle t.
              const auto tie_ray = make_ray(ray_orig, ray_dir, ray_tmin,
                                             partition_tie_upper_bound(distance, search_limit));
              static_cast<void>(accel->traverse(tie_ray, {.visibility_mask = visibility_mask})
                  .on_surface_candidate([&](SurfaceCandidate &cand) noexcept {
                    visit_candidate(cand, [&](const auto &ch) {
                      const auto t = ch->committed_ray_t;
                      $if(t <= distance) {
                        const auto id = _impl->identity(k, ch->inst).x;
                        $if((t < distance) | ((t == distance) &
                            partition_triangle_precedes(id, ch->prim, gid, prim))) {
                          distance = t;
                          inst = ch->inst;
                          prim = ch->prim;
                          gid = id;
                          bary = ch->bary;
                        };
                      };
                    });
                  }).trace());
              publish(distance, inst, prim, gid, bary);
            };
          }
        };
      }
      $default {};
    };
  };
  const auto resolve_winner = [&] {
    if (!_impl->mapped_banks) { return; }
    // Each bank has <= 2^22 records. The high byte is the bank ID;
    // neither a miss nor a preexisting nonpartition hit changes the outputs.
    const UInt row = (mapped_winner & 0x00ffffffu) * 4u;
    $switch(mapped_winner >> 24u) {
      for (std::uint32_t k = 0u; k < _impl->physical_banks; ++k) {
        $case(k) {
          const auto &hits = _impl->slots[k].host_hits;
          part_tpl_obj = hits->read(row).z;
          o2w_r0 = hits->read(row + 1u).as<luisa::float4>();
          o2w_r1 = hits->read(row + 2u).as<luisa::float4>();
          o2w_r2 = hits->read(row + 3u).as<luisa::float4>();
        };
      }
      $default {};
    };
  };
  if (_impl->use_bank_mask) {
    const auto proxy_ray = make_ray(ray_orig, ray_dir, ray_tmin, original_limit);
    _impl->visit_mapped_banks(proxy_ray, 0u, [&](const UInt &bank) {
      const auto limit = ite(hit_is_part, partition_tie_upper_bound(best_t, original_limit), best_t);
      trace_bank(bank, 0u, 0u, limit);
    });
    resolve_winner();
    _impl->record_ray_event(1u);
    return;
  }
  $loop {
    UInt best_res_cell = ooc_part_invalid_id;
    Float best_res_t = best_t;
    UInt best_miss_cell = ooc_part_invalid_id;
    Float best_miss_t = best_t;

    const auto search_limit = ite(hit_is_part, partition_tie_upper_bound(best_t, original_limit), best_t);
    const auto proxy_ray = make_ray(ray_orig, ray_dir, ray_tmin, search_limit);
    static_cast<void>(
        _impl->proxy_accel
            ->traverse(proxy_ray, {.visibility_mask = 0xffu})
            .on_procedural_candidate(
                [&](ProceduralCandidate &cand) noexcept {
                  const auto cell = cand.hit()->prim;
                  $if(cell < _impl->cell_count) {
                    const auto aabb = _impl->cell_aabbs_gpu->read(cell);
                    Float t0 = ray_tmin;
                    Float t1 = search_limit;
                    Bool inside_parallel = true;
                    const auto clip_axis = [&](Expr<float> ox, Expr<float> dx,
                                               Expr<float> bmin,
                                               Expr<float> bmax) noexcept {
                      const Bool parallel = _impl->paged() ? dx == 0.0f : abs(dx) < 1.0e-12f;
                      $if(parallel) {
                        inside_parallel &= (ox >= bmin) & (ox <= bmax);
                      } $else {
                        const auto inv_d = 1.0f / dx;
                        const Float a = _impl->paged() ? (bmin - ox) / dx : (bmin - ox) * inv_d;
                        const Float b = _impl->paged() ? (bmax - ox) / dx : (bmax - ox) * inv_d;
                        t0 = max(t0, min(a, b));
                        t1 = min(t1, max(a, b));
                      };
                    };
                    clip_axis(ray_orig.x, ray_dir.x, aabb.packed_min[0],
                              aabb.packed_max[0]);
                    clip_axis(ray_orig.y, ray_dir.y, aabb.packed_min[1],
                              aabb.packed_max[1]);
                    clip_axis(ray_orig.z, ray_dir.z, aabb.packed_min[2],
                              aabb.packed_max[2]);
                    $if(inside_parallel & (t0 <= t1) & ((t0 < best_t) | (hit_is_part & (t0 == best_t))) &
                        _impl->page_unvisited(tested_lo, tested_hi, cell, t0)) {
                      const auto slot = _impl->cell_to_slot_gpu->read(cell);
                      $if(slot != ooc_part_invalid_id) {
                        $if((best_res_cell == ooc_part_invalid_id) |
                            _impl->earlier_page(t0, cell, best_res_t, best_res_cell)) {
                          best_res_t = t0;
                          best_res_cell = cell;
                        };
                      } $else {
                        $if((best_miss_cell == ooc_part_invalid_id) |
                            _impl->earlier_page(t0, cell, best_miss_t, best_miss_cell)) {
                          best_miss_t = t0;
                          best_miss_cell = cell;
                        };
                      };
                    };
                  };
                })
            .trace());

    Bool use_resident = best_res_cell != ooc_part_invalid_id;
    if (_impl->paged()) {
      use_resident &= (best_miss_cell == ooc_part_invalid_id) |
          _impl->earlier_page(best_res_t, best_res_cell, best_miss_t, best_miss_cell);
    }
    $if(use_resident) {
      if (_impl->paged()) {
        tested_lo.x = best_res_cell + 1u;
        tested_lo.y = best_res_t.as<luisa::uint>();
      } else {
        set_cell_bit(tested_lo, tested_hi, best_res_cell);
      }
      const auto slot = _impl->cell_to_slot_gpu->read(best_res_cell);
      $if(slot < _impl->active_slots) {
        _impl->record_page_query(0u, slot);
        $if(_impl->slot_touched_gpu->read(slot) == 0u) {
          _impl->slot_touched_gpu->write(slot, 1u);
        };
        UInt bank = slot;
        UInt base = 0u;
        UInt span = _impl->max_cell_records;
        _impl->locate_page(slot, bank, base, span);
        trace_bank(bank, base, span, search_limit);
      };
      $continue;
    } $elif(best_miss_cell != ooc_part_invalid_id) {
      if (part_wait_resident) {
        part_wait_resident(best_miss_cell);
        $continue;
      } else {
        if (miss_cell != nullptr) {
          *miss_cell = best_miss_cell;
        }
        $break;
      }
    } $else {
      _impl->record_ray_event(1u);
      $break;
    };
  };
  resolve_winner();
}

void OocInstancePartitionCache::emit_trace_closest_step(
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
        &part_wait_resident) const noexcept {
  _impl->emit_trace_closest_step_impl(
      _triangle_self_map, nullptr, ray, visibility_mask,
      source_object, source_primitive, tested_lo, tested_hi, best_t,
      hit_is_part, part_tpl_obj, part_prim, part_gid, part_bary,
      o2w_r0, o2w_r1, o2w_r2, part_wait_resident, nullptr);
}

void OocInstancePartitionCache::emit_trace_caustics_receiver_step(
    const LuisaSceneData &scene,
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
    luisa::compute::UInt *miss_cell) const noexcept {
  _impl->emit_trace_closest_step_impl(
      _triangle_self_map, &scene, ray, visibility_mask,
      source_object, source_primitive, tested_lo, tested_hi, best_t,
      hit_is_part, part_tpl_obj, part_prim, part_gid, part_bary,
      o2w_r0, o2w_r1, o2w_r2, {}, miss_cell);
}

void OocInstancePartitionCache::bind_shadow_scene(
    std::weak_ptr<const LuisaSceneData> owner) noexcept {
  _impl->shadow_scene = std::move(owner);
}

OocPartitionShadowStepResult OocInstancePartitionCache::emit_trace_shadow_any_step(
    const luisa::compute::Var<luisa::compute::Ray> &ray,
    luisa::compute::Expr<luisa::uint> visibility_mask,
    luisa::compute::Expr<luisa::uint> source_object,
    luisa::compute::Expr<luisa::uint> source_primitive,
    luisa::compute::UInt4 &tested_lo,
    luisa::compute::UInt4 &tested_hi,
    luisa::compute::Expr<luisa::uint> light_object) const noexcept {
  const auto shadow_scene = _impl->shadow_scene.lock();
  using namespace luisa::compute;
  const auto ray_orig = ray->origin();
  const auto ray_dir = ray->direction();
  const auto ray_tmin = ray->t_min();
  const auto ray_tmax = ray->t_max();
  const auto is_part_src =
      (source_object != surface_ray::invalid_primitive) &
      ((source_object & ooc_part_source_object_bit) != 0u);
  const auto src_gid = source_object & ooc_part_source_object_mask;

  Bool occluded = false;
  UInt miss_cell = ooc_part_invalid_id;
  const auto trace_bank = [&](const UInt &bank, Expr<luisa::uint> base,
                              Expr<luisa::uint> span) noexcept {
    Bool slot_occluded = false;
    $switch(bank) {
      for (std::uint32_t k = 0u; k < _impl->physical_banks; ++k) {
        $case(k) {
          const auto sub_hit =
              _impl->slots[k].accel
                  ->traverse_any(ray, {.visibility_mask = visibility_mask})
                  .on_surface_candidate(
                      [&](SurfaceCandidate &cand) noexcept {
                        const auto ch = cand.hit();
                        const auto check_source = [&] {
                          $if(!is_part_src) {
                            cand.commit();
                            cand.terminate();
                          } $else {
                            const auto meta =
                                _impl->identity(k, ch->inst);
                            $if(!matches_triangle_endpoint(_triangle_self_map.get(),
                                    meta.x == src_gid, source_primitive, meta.y + ch->prim)) {
                              cand.commit();
                              cand.terminate();
                            };
                          };
                        };
                        const auto commit_visible = [&] {
                          if (shadow_scene) {
                            const auto tpl = _impl->mapped_banks
                                ? _impl->slots[k].host_hits->read(ch->inst * 4u).z
                                : _impl->slots[k].accel->instance_user_id(ch->inst);
                            $if(!excluded_shadow_instance(*shadow_scene, light_object, tpl)) {
                              check_source();
                            };
                          } else { check_source(); }
                        };
                        if (_impl->paged() && !_impl->use_bank_mask) {
                          $if((ch->inst - base) < span) { commit_visible(); };
                        } else { commit_visible(); }
                      })
                  .trace();
          slot_occluded = !sub_hit->miss();
        };
      }
      $default {};
    };
    return slot_occluded;
  };
  if (_impl->use_bank_mask) {
    _impl->visit_mapped_banks(ray, 2u, [&](const UInt &bank) {
      $if(trace_bank(bank, 0u, 0u)) {
        occluded = true;
        $break;
      };
    });
    _impl->record_ray_event(3u);
    return {.occluded = std::move(occluded), .miss_cell = std::move(miss_cell)};
  }

  $loop {
    UInt best_res_cell = ooc_part_invalid_id;
    Float best_res_t = ray_tmax;
    UInt best_miss_cell = ooc_part_invalid_id;
    Float best_miss_t = ray_tmax;

    static_cast<void>(
        _impl->proxy_accel
            ->traverse(ray, {.visibility_mask = 0xffu})
            .on_procedural_candidate(
                [&](ProceduralCandidate &cand) noexcept {
                  const auto cell = cand.hit()->prim;
                  $if(cell < _impl->cell_count) {
                    const auto aabb = _impl->cell_aabbs_gpu->read(cell);
                    Float t0 = ray_tmin;
                    Float t1 = ray_tmax;
                    Bool inside_parallel = true;
                    const auto clip_axis = [&](Expr<float> ox, Expr<float> dx,
                                               Expr<float> bmin,
                                               Expr<float> bmax) noexcept {
                      const Bool parallel = _impl->paged() ? dx == 0.0f : abs(dx) < 1.0e-12f;
                      $if(parallel) {
                        inside_parallel &= (ox >= bmin) & (ox <= bmax);
                      } $else {
                        const auto inv_d = 1.0f / dx;
                        const Float a = _impl->paged() ? (bmin - ox) / dx : (bmin - ox) * inv_d;
                        const Float b = _impl->paged() ? (bmax - ox) / dx : (bmax - ox) * inv_d;
                        t0 = max(t0, min(a, b));
                        t1 = min(t1, max(a, b));
                      };
                    };
                    clip_axis(ray_orig.x, ray_dir.x, aabb.packed_min[0],
                              aabb.packed_max[0]);
                    clip_axis(ray_orig.y, ray_dir.y, aabb.packed_min[1],
                              aabb.packed_max[1]);
                    clip_axis(ray_orig.z, ray_dir.z, aabb.packed_min[2],
                              aabb.packed_max[2]);
                    $if(inside_parallel & (t0 <= t1) & (t0 < ray_tmax) &
                        _impl->page_unvisited(tested_lo, tested_hi, cell, t0)) {
                      const auto slot = _impl->cell_to_slot_gpu->read(cell);
                      $if(slot != ooc_part_invalid_id) {
                        $if((best_res_cell == ooc_part_invalid_id) |
                            _impl->earlier_page(t0, cell, best_res_t, best_res_cell)) {
                          best_res_t = t0;
                          best_res_cell = cell;
                        };
                      } $else {
                        $if((best_miss_cell == ooc_part_invalid_id) |
                            _impl->earlier_page(t0, cell, best_miss_t, best_miss_cell)) {
                          best_miss_t = t0;
                          best_miss_cell = cell;
                        };
                      };
                    };
                  };
                })
            .trace());

    Bool use_resident = best_res_cell != ooc_part_invalid_id;
    if (_impl->paged()) {
      use_resident &= (best_miss_cell == ooc_part_invalid_id) |
          _impl->earlier_page(best_res_t, best_res_cell, best_miss_t, best_miss_cell);
    }
    $if(use_resident) {
      if (_impl->paged()) {
        tested_lo.x = best_res_cell + 1u;
        tested_lo.y = best_res_t.as<luisa::uint>();
      } else {
        set_cell_bit(tested_lo, tested_hi, best_res_cell);
      }
      const auto slot = _impl->cell_to_slot_gpu->read(best_res_cell);
      $if(slot < _impl->active_slots) {
        _impl->record_page_query(2u, slot);
        $if(_impl->slot_touched_gpu->read(slot) == 0u) {
          _impl->slot_touched_gpu->write(slot, 1u);
        };
        UInt bank = slot;
        UInt base = 0u;
        UInt span = _impl->max_cell_records;
        _impl->locate_page(slot, bank, base, span);
        const auto slot_occluded = trace_bank(bank, base, span);
        $if(slot_occluded) {
          occluded = true;
          $break;
        };
      };
      $continue;
    } $elif(best_miss_cell != ooc_part_invalid_id) {
      miss_cell = best_miss_cell;
      $break;
    } $else {
      $break;
    };
  };

  if (_impl->telemetry) {
    $if(miss_cell == ooc_part_invalid_id) { _impl->record_ray_event(3u); };
  }
  return {.occluded = std::move(occluded), .miss_cell = std::move(miss_cell)};
}

void OocInstancePartitionCache::emit_trace_shadow_any_blocking(
    const luisa::compute::Var<luisa::compute::Ray> &ray,
    luisa::compute::Expr<luisa::uint> visibility_mask,
    luisa::compute::Expr<luisa::uint> source_object,
    luisa::compute::Expr<luisa::uint> source_primitive,
    luisa::compute::Bool &occluded,
    const std::function<void(luisa::compute::Expr<luisa::uint>)>
        &part_wait_resident,
    luisa::compute::Expr<luisa::uint> light_object) const noexcept {
  using namespace luisa::compute;
  UInt4 tested_lo = make_uint4(0u);
  UInt4 tested_hi = make_uint4(0u);
  $loop {
    const auto step = emit_trace_shadow_any_step(
        ray, visibility_mask, source_object, source_primitive,
        tested_lo, tested_hi, light_object);
    $if(step.occluded) {
      occluded = true;
      $break;
    };
    $if(step.miss_cell != ooc_part_invalid_id) {
      if (part_wait_resident) {
        part_wait_resident(step.miss_cell);
        $continue;
      } else {
        $break;
      }
    };
    $break;
  };
}

void OocInstancePartitionCache::encode_wavefront_filter_ready(
    const luisa::compute::coro::WavefrontCoroAdvanceFilterContext &ctx,
    const FilterReadyShader &filter_shader) noexcept {
  ctx.command_list << filter_shader(ctx.frame_buffer, ctx.frame_indices,
                                    _impl->resident_flags_gpu, ctx.ready_flags,
                                    ctx.frame_capacity, ctx.frame_count)
                          .dispatch(ctx.frame_count);
}

void OocInstancePartitionCache::dispatch_wavefront_collect(
    const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx,
    const CollectShader &collect_shader) {
  _impl->trace_primary_batch = _impl->queue_trace.dispatch("partition", ctx);
  if (ctx.command_list != nullptr && !ctx.command_list->empty()) {
    ctx.stream << ctx.command_list->commit();
  }
  ctx.stream << collect_shader(ctx.frame_buffer, ctx.frame_indices,
                               _impl->demand_counts_gpu, ctx.frame_capacity,
                               ctx.frame_count)
                    .dispatch(ctx.frame_count);
}

std::function<luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
    const luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
    const luisa::compute::coro::WavefrontCoroExtensionStage &)>
OocInstancePartitionCache::make_wavefront_extension_handler() {
  auto self = shared_from_this();
  return [self](const luisa::compute::coro::WavefrontCoroExtensionPrepareContext &ctx,
                const luisa::compute::coro::WavefrontCoroExtensionStage &stage)
      -> luisa::unique_ptr<
          luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler> {
    if (stage.extension == nullptr ||
        stage.extension->schema() != ooc_part_extension_schema) {
      return nullptr;
    }
    const auto &cell_binding = stage.binding(ooc_part_extension_binding);
    const auto pieces = cell_binding.pieces();
    const bool single_field =
        (pieces.size() == 1u) && pieces.front().access_chain.empty() &&
        !pieces.front().bit_offset.has_value() &&
        pieces.front().logical_type == pieces.front().physical_type;
    const std::size_t field_index =
        single_field ? pieces.front().field_index : 0u;
    const auto layout = ctx.frame_layout;
    const auto layout_hash = hash_frame_layout(layout);
    const CollectShaderKey key{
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
        const auto total_cells = self->_impl->cell_count;
        const luisa::compute::coro::CoroSlotAccess *binding_ptr = &cell_binding;
        const luisa::compute::CoroFrameDesc *desc_ptr = &ctx.frame_desc;
        const auto fields = stage.dataflow != nullptr
                                ? stage.dataflow->reconstruct_slot_span()
                                : cell_binding.reconstruct_slots();
        luisa::vector<std::size_t> fields_copy{fields.begin(), fields.end()};
        auto emit_read_cell_id =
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
            [total_cells, emit_read_cell_id, warp_size](
                luisa::compute::ByteBufferVar storage,
                luisa::compute::BufferUInt indices,
                luisa::compute::BufferUInt demand_counts,
                luisa::compute::UInt capacity,
                luisa::compute::UInt n) noexcept {
              luisa::compute::set_block_size(256u);
              const auto x = luisa::compute::dispatch_x();
              $if(x >= n) { $return(); };
              const auto idx = indices.read(x);
              const auto cell_id = emit_read_cell_id(storage, idx, capacity);
              $if(cell_id < total_cells) {
                warp_aggregated_increment(demand_counts, cell_id, warp_size);
              };
            };

        luisa::compute::Kernel1D filter_ready =
            [total_cells, emit_read_cell_id](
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
              const auto cell_id = emit_read_cell_id(storage, idx, capacity);
              luisa::compute::UInt ready = luisa::compute::def(1u);
              $if(cell_id < total_cells) {
                ready = luisa::compute::select(
                    0u, 1u, resident_flags.read(cell_id) != 0u);
              };
              ready_flags.write(x, ready);
            };

        auto &emplaced = self->_impl->collect_shader_cache.emplace_back(
            Impl::CollectShaderEntry{
                .key = key,
                .shader = ctx.device.compile(
                    collect, with_cost_model_option(ctx.device, ctx.shader_option, "ooc_partition_collect")),
                .filter_shader = ctx.device.compile(
                    filter_ready, with_cost_model_option(ctx.device, ctx.shader_option, "ooc_partition_filter_ready"))});
        cached_collect = &emplaced.shader;
        cached_filter = &emplaced.filter_shader;
      }
    }

    return luisa::make_unique<OocPartWavefrontExtensionHandler>(
        self, cached_collect, cached_filter);
  };
}

} // namespace psycles::luisa_backend::detail
