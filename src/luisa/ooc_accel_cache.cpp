/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "ooc_accel_cache.h"
#include "detail/cache_queue_trace.h"
#include "detail/geometry_residency_plan.h"
#include "detail/vram_residency_planner.h"
#include "detail/vt_clear_dispatch.h"

#include "path_tracer_internal.h"

#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/device_execution.h>
#include <psycles/luisa/device_features.h>
#include <psycles/luisa/dstorage_support.h>

#include <luisa/backends/ext/accel_archive_ext.hpp>
#include <luisa/core/logging.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/schedulers/wavefront_extension.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/rtx/aabb.h>

#include <luisa/runtime/rhi/device_memory_info.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

inline constexpr char kPackIdxMagic[8] = {'L', 'C', 'A', 'S', 'I', 'D', 'X', '1'};
inline constexpr std::uint32_t kPackIdxVersion = 1u;
inline constexpr std::uint64_t kPackAlignment = 4096ull;

struct PackIdxHeader {
  char magic[8]{};
  std::uint32_t version{0u};
  std::uint32_t backend_kind{0u};
  std::uint64_t record_count{0ull};
  std::uint64_t pack_file_size{0ull};
};

struct PackIdxRecord {
  std::uint8_t archive_key[16]{};
  std::uint64_t file_offset{0ull};
  std::uint64_t file_size{0ull};
  std::uint64_t payload_offset{0ull};
  std::uint64_t payload_size{0ull};
  std::uint64_t unpacked_as_size{0ull};
  std::uint32_t flags{0u};
  std::uint32_t reserved{0u};
};

static_assert(sizeof(PackIdxHeader) == 32u);
static_assert(sizeof(PackIdxRecord) == 64u);

[[nodiscard]] std::string pack_key_string(const std::uint8_t key[16]) {
  return std::string(reinterpret_cast<const char *>(key), 16u);
}

[[nodiscard]] double steady_ms_since(
    std::chrono::steady_clock::time_point t0) noexcept {
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

[[nodiscard]] std::uint64_t fnv1a_append(std::uint64_t h,
                                         std::string_view sv) noexcept {
  for (const unsigned char c : sv) {
    h ^= static_cast<std::uint64_t>(c);
    h *= 1099511628211ull;
  }
  h ^= 0xffull;
  h *= 1099511628211ull;
  return h;
}

[[nodiscard]] std::uint64_t compute_compat_tag(
    const luisa::compute::AccelArchiveCapabilities &caps) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  h = fnv1a_append(h, luisa::compute::to_string(caps.backend_kind));
  h = fnv1a_append(h, caps.device_fingerprint);
  h = fnv1a_append(h, caps.driver_fingerprint);
  h = fnv1a_append(h, caps.layout_info);
  return h;
}

[[nodiscard]] std::string format_hex64(std::uint64_t v) {
  char buf[20];
  std::snprintf(buf, sizeof(buf), "%016llx",
                static_cast<unsigned long long>(v));
  return std::string{buf};
}

[[nodiscard]] std::string format_hash128(const luisa::Hash128 &h) {
  std::string out;
  out.reserve(32u);
  const auto bytes = h.data();
  for (const std::uint8_t b : bytes) {
    char buf[4];
    std::snprintf(buf, sizeof(buf), "%02x", static_cast<unsigned>(b));
    out.append(buf, 2u);
  }
  return out;
}

void pad_degenerate_bounds(luisa::float3 &bmin, luisa::float3 &bmax) noexcept {
  const float sx = std::max(0.0f, bmax.x - bmin.x);
  const float sy = std::max(0.0f, bmax.y - bmin.y);
  const float sz = std::max(0.0f, bmax.z - bmin.z);
  const float max_extent = std::max({sx, sy, sz, 1.0f});
  const float eps = 1e-4f * max_extent;
  if (sx < eps) {
    bmin.x -= 0.5f * eps;
    bmax.x += 0.5f * eps;
  }
  if (sy < eps) {
    bmin.y -= 0.5f * eps;
    bmax.y += 0.5f * eps;
  }
  if (sz < eps) {
    bmin.z -= 0.5f * eps;
    bmax.z += 0.5f * eps;
  }
}

[[nodiscard]] bool read_file_bytes(const std::filesystem::path &path,
                                   luisa::vector<std::byte> &out) noexcept {
  std::error_code ec;
  const auto size = std::filesystem::file_size(path, ec);
  if (ec || size == 0u) {
    return false;
  }
  std::ifstream ifs{path, std::ios::binary};
  if (!ifs.is_open()) {
    return false;
  }
  out.resize(static_cast<std::size_t>(size));
  ifs.read(reinterpret_cast<char *>(out.data()),
           static_cast<std::streamsize>(size));
  return ifs.good() && static_cast<std::uint64_t>(ifs.gcount()) == size;
}

[[nodiscard]] bool write_file_atomic(
    const std::filesystem::path &path,
    std::span<const std::byte> data) noexcept {
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
  }
  const auto tmp = std::filesystem::path{path.string() + ".tmp"};
  {
    std::ofstream ofs{tmp, std::ios::binary | std::ios::trunc};
    if (!ofs.is_open()) {
      return false;
    }
    if (!data.empty()) {
      ofs.write(reinterpret_cast<const char *>(data.data()),
                static_cast<std::streamsize>(data.size()));
    }
    ofs.flush();
    if (!ofs.good()) {
      ofs.close();
      std::filesystem::remove(tmp, ec);
      return false;
    }
  }
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(path, ec);
    ec.clear();
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
      std::filesystem::remove(tmp, ec);
      return false;
    }
  }
  return true;
}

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

struct CollectShaderKey {
  bool soa{};
  bool single_field{};
  std::size_t field_index{};
  std::uint64_t layout_hash{};
  const luisa::compute::CoroFrameDesc *frame_desc{};
  luisa::uint boundary_index{};

  [[nodiscard]] bool operator==(const CollectShaderKey &rhs) const noexcept =
      default;
};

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
  t.is_cpu = execution_policy(device).is_cpu();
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

void trace_vram(const luisa::compute::Device &device, std::string_view phase,
                luisa::compute::Stream *stream) {
  static const bool enabled = []() noexcept {
    const char *v = std::getenv("PSYCLES_VRAM_TRACE");
    return v != nullptr && std::string_view{v} == "1";
  }();
  if (!enabled) {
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
     << luisa_ooc_accel_storage_mode_name(storage_mode) << "\""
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

struct OocAccelCache::Impl {
  struct GeometryEntry {
    std::uint32_t geometry_index{0u};
    std::size_t vertex_count{0u};
    std::size_t triangle_count{0u};
    bool use_cycles_intersection_positions{false};
    luisa::float3 bounds_min{};
    luisa::float3 bounds_max{};
    luisa::Hash128 geometry_content_hash{};
    luisa::Hash128 archive_key{};
    std::filesystem::path disk_path;
    luisa::vector<std::byte> memory_archive;
    bool has_memory_archive{false};
    bool has_disk_archive{false};
    bool in_pack_file{false};
    bool has_prevalidated_meta{false};
    bool archive_ready{false};
    std::uint64_t serialized_bytes{0ull};
    std::uint64_t unpacked_as_size{0ull};
    std::uint64_t charged_as_size{0ull};
    std::uint64_t pack_file_offset{0ull};
    std::uint64_t pack_file_size{0ull};
    std::uint64_t known_payload_offset{0ull};
    std::uint64_t known_payload_size{0ull};
    bool known_is_compacted{false};
    std::uint64_t memory_archive_lru_tick{0ull};

    luisa::compute::ProceduralPrimitive proxy_primitive;

    luisa::vector<std::uint32_t> tlas_instances;
    luisa::vector<std::uint32_t> ao_local_instances;

    OocGeometryPin pin{OocGeometryPin::none};
    bool resident{false};
    bool external{false};
    bool ever_evicted{false};
    std::uint64_t last_loaded_step{0ull};
    std::uint64_t last_used_step{0ull};
    std::uint64_t last_evicted_step{0ull};
    std::uint64_t thrash_pin_until{0ull};
    std::uint32_t recent_use_hits{0u};
    std::uint32_t reimport_count{0u};
  };

  struct CollectShaderEntry {
    CollectShaderKey key;
    CollectShader shader;
    FilterReadyShader filter_shader;
  };

  luisa::compute::Device device;
  std::uint32_t warp_size{0u};
  LuisaOocAccelCacheOptions options;
  std::unique_ptr<DStorageRuntime> dstorage_runtime;
  luisa::compute::AccelArchiveExt *ext{nullptr};
  luisa::compute::AccelArchiveCapabilities caps{};
  LuisaOocAccelStorageMode effective_storage_mode{LuisaOocAccelStorageMode::memory};
  std::filesystem::path disk_dir;
  std::filesystem::path env_stamp_path;
  std::filesystem::path pack_path;
  std::filesystem::path pack_index_path;
  std::string pack_path_str;
  std::string compat_tag_hex;
  bool env_stamp_matches{false};
  bool supported{false};

  std::mutex mutex;
  LuisaSceneData *scene{nullptr};
  // Each procedural primitive keeps a view, so its storage must outlive
  // the entries (including on CPU backends that retain the source pointer).
  luisa::compute::Buffer<luisa::compute::AABB> proxy_aabbs;
  std::vector<GeometryEntry> geometries;
  std::vector<PackIdxRecord> pack_records;
  std::unordered_map<std::string, PackIdxRecord> pack_index_map;
  std::uint64_t pack_file_committed_bytes{0ull};

  luisa::vector<luisa::float4> proxy_bounds_host;
  luisa::vector<luisa::uint> resident_flags_host;
  luisa::vector<luisa::uint> demand_counts_host;
  luisa::vector<luisa::uint> resident_used_bitset_host;
  luisa::vector<luisa::uint> aux_demand_counts_host;

  luisa::compute::Buffer<luisa::float4> proxy_bounds_gpu;
  luisa::compute::Buffer<luisa::uint> resident_flags_gpu;
  luisa::compute::Buffer<luisa::uint> demand_counts_gpu;
  luisa::compute::Buffer<luisa::uint> resident_used_bitset_gpu;
  luisa::compute::Buffer<luisa::uint> aux_demand_counts_gpu;
  luisa::compute::Buffer<luisa::float3> dummy_positions;
  luisa::compute::Buffer<luisa::compute::Triangle> dummy_triangles;
  luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>, luisa::uint>
      clear_u32_buffer_shader;
  bool gpu_tables_uploaded{false};

  std::deque<CollectShaderEntry> collect_shader_cache;
  OocAccelCacheStats stats{};
  std::uint64_t service_step{0ull};
  CacheQueueTrace queue_trace;
  bool trace_primary_batch{false};
  std::uint64_t memory_archive_bytes_used{0ull};
  std::uint64_t memory_archive_tick{0ull};
  std::uint64_t peak_os_budget_bytes{0ull};

  Impl(luisa::compute::Device dev, const LuisaOocAccelCacheOptions &opts)
      : device{std::move(dev)},
        warp_size{static_cast<std::uint32_t>(device.compute_warp_size())},
        options{opts} {
    stats.gpu_budget_bytes = options.gpu_budget_bytes;
    dstorage_runtime = std::make_unique<DStorageRuntime>(
        device, query_device_features(device));
    ext = device.extension<luisa::compute::AccelArchiveExt>();
    if (ext != nullptr) {
      caps = ext->capabilities();
    }
    supported = ext != nullptr && caps.supported && caps.static_triangle_blas;
    if (supported) {
      if (auto memory = device.query<luisa::compute::DeviceMemoryInfo>()) {
        peak_os_budget_bytes = memory->local_budget_bytes.value_or(0u);
        if (auto alignment = memory->blas_allocation_alignment_bytes) {
          LUISA_ASSERT(std::has_single_bit(*alignment), "Invalid archive BLAS placement alignment");
          stats.blas_allocation_alignment = *alignment;
        }
      }
    }
    stats.supported = supported;
    stats.backend_supports_direct_file = caps.supports_direct_file_import;
    stats.backend_supports_pinned_staging = caps.supports_pinned_staging;
    stats.backend_requires_geometry_rebind = caps.requires_geometry_rebind;

    if (options.storage_mode == LuisaOocAccelStorageMode::disk ||
        (options.storage_mode == LuisaOocAccelStorageMode::auto_select &&
         !options.disk_dir.empty())) {
      effective_storage_mode = LuisaOocAccelStorageMode::disk;
    } else {
      effective_storage_mode = LuisaOocAccelStorageMode::memory;
    }
    stats.storage_mode = effective_storage_mode;

    if (effective_storage_mode == LuisaOocAccelStorageMode::disk) {
      if (!options.disk_dir.empty()) {
        disk_dir = std::filesystem::path{options.disk_dir};
      } else {
        std::error_code ec;
        disk_dir = std::filesystem::temp_directory_path(ec) /
                   "psycles_ooc_accel_cache";
      }
      std::error_code ec;
      std::filesystem::create_directories(disk_dir, ec);
    }

    if (supported) {
      compat_tag_hex = format_hex64(compute_compat_tag(caps));
      if (effective_storage_mode == LuisaOocAccelStorageMode::disk) {
        const auto kind_sv = luisa::compute::to_string(caps.backend_kind);
        env_stamp_path =
            disk_dir / ("env_" + std::string{kind_sv} + "_" + compat_tag_hex +
                        ".stamp");
        pack_path =
            disk_dir / (std::string{kind_sv} + "_" + compat_tag_hex + ".lcaspack");
        pack_index_path =
            disk_dir / (std::string{kind_sv} + "_" + compat_tag_hex + ".lcasidx");
        pack_path_str = pack_path.string();
        const std::string expected_stamp =
            std::string{caps.device_fingerprint} + "\n" +
            std::string{caps.driver_fingerprint} + "\n" +
            std::string{caps.layout_info} + "\n";
        std::ifstream ifs{env_stamp_path, std::ios::binary};
        if (ifs.is_open()) {
          std::string existing((std::istreambuf_iterator<char>(ifs)),
                               std::istreambuf_iterator<char>());
          env_stamp_matches = (existing == expected_stamp);
        }
      }
    }
  }

  ~Impl() noexcept {
    if (dstorage_runtime) {
      dstorage_runtime->drain_and_evict_all();
    }
    if (ext != nullptr && !pack_path_str.empty()) {
      ext->invalidate_cached_file(pack_path_str);
    }
  }

  void ensure_env_stamp_written() noexcept {
    if (effective_storage_mode != LuisaOocAccelStorageMode::disk ||
        env_stamp_matches || env_stamp_path.empty()) {
      return;
    }
    const std::string expected_stamp =
        std::string{caps.device_fingerprint} + "\n" +
        std::string{caps.driver_fingerprint} + "\n" +
        std::string{caps.layout_info} + "\n";
    if (write_file_atomic(
            env_stamp_path,
            std::span{reinterpret_cast<const std::byte *>(expected_stamp.data()),
                      expected_stamp.size()})) {
      env_stamp_matches = true;
    }
  }

  [[nodiscard]] luisa::compute::AccelArchiveMeshDesc
  make_desc(const GeometryEntry &entry) const noexcept {
    luisa::compute::AccelArchiveMeshDesc desc{};
    desc.is_cluster = false;
    desc.has_cutout_mask = false;
    desc.option = static_scene_accel_option();
    desc.geometry_content_hash = entry.geometry_content_hash;
    desc.vertex_count = static_cast<std::uint64_t>(entry.vertex_count);
    desc.triangle_count = static_cast<std::uint64_t>(entry.triangle_count);
    desc.vertex_stride = sizeof(luisa::float3);
    return desc;
  }

  [[nodiscard]] bool validate_disk_archive_fast(
      const GeometryEntry &entry,
      std::uint64_t &out_unpacked,
      std::uint64_t &out_serialized) noexcept {
    const auto t0 = std::chrono::steady_clock::now();
    std::error_code ec;
    const auto file_size = std::filesystem::file_size(entry.disk_path, ec);
    if (ec || file_size < sizeof(luisa::compute::accel_archive::AccelArchiveEnvelopeHeader)) {
      stats.compile_validate_ms += steady_ms_since(t0);
      return false;
    }
    luisa::compute::accel_archive::AccelArchiveEnvelopeHeader hdr{};
    {
      std::ifstream ifs{entry.disk_path, std::ios::binary};
      if (!ifs.is_open()) {
        stats.compile_validate_ms += steady_ms_since(t0);
        return false;
      }
      ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
      if (!ifs.good()) {
        stats.compile_validate_ms += steady_ms_since(t0);
        return false;
      }
    }
    if (std::memcmp(hdr.magic,
                    luisa::compute::accel_archive::kEnvelopeMagic,
                    sizeof(hdr.magic)) != 0 ||
        hdr.version != luisa::compute::accel_archive::kEnvelopeVersion ||
        hdr.backend_kind != static_cast<std::uint32_t>(caps.backend_kind) ||
        hdr.header_size < sizeof(hdr) ||
        std::memcmp(hdr.archive_key, entry.archive_key.data().data(), 16u) != 0) {
      stats.compile_validate_ms += steady_ms_since(t0);
      return false;
    }
    const std::uint64_t expected_size =
        static_cast<std::uint64_t>(hdr.header_size) +
        static_cast<std::uint64_t>(hdr.compat_blob_size) + hdr.payload_size;
    if (expected_size != file_size) {
      stats.compile_validate_ms += steady_ms_since(t0);
      return false;
    }
    if (!env_stamp_matches || options.verify_checksum) {
      luisa::vector<std::byte> bytes;
      if (!read_file_bytes(entry.disk_path, bytes)) {
        stats.compile_validate_ms += steady_ms_since(t0);
        return false;
      }
      const auto desc = make_desc(entry);
      luisa::compute::AccelArchiveMetadata meta{};
      const auto res = ext->validate_mesh_archive(bytes, desc, &meta);
      if (!res) {
        stats.compile_validate_ms += steady_ms_since(t0);
        return false;
      }
      out_unpacked = meta.unpacked_as_size;
      out_serialized = file_size;
      stats.compile_validate_ms += steady_ms_since(t0);
      return true;
    }
    out_unpacked = hdr.unpacked_as_size;
    out_serialized = file_size;
    stats.compile_validate_ms += steady_ms_since(t0);
    return true;
  }

  void store_memory_archive(GeometryEntry &entry,
                            luisa::vector<std::byte> &&bytes) noexcept {
    if (entry.has_memory_archive) {
      memory_archive_bytes_used -=
          std::min<std::uint64_t>(memory_archive_bytes_used, entry.memory_archive.size());
      entry.memory_archive.clear();
      entry.memory_archive.shrink_to_fit();
      entry.has_memory_archive = false;
    }
    const std::uint64_t sz = bytes.size();
    if (options.host_archive_budget_bytes > 0ull &&
        sz > options.host_archive_budget_bytes) {
      return;
    }
    while (options.host_archive_budget_bytes > 0ull &&
           memory_archive_bytes_used + sz > options.host_archive_budget_bytes) {
      GeometryEntry *oldest = nullptr;
      for (auto &cand : geometries) {
        if (cand.geometry_index != entry.geometry_index &&
            cand.has_memory_archive) {
          if (oldest == nullptr ||
              cand.memory_archive_lru_tick < oldest->memory_archive_lru_tick) {
            oldest = &cand;
          }
        }
      }
      if (oldest == nullptr) {
        break;
      }
      memory_archive_bytes_used -= oldest->memory_archive.size();
      oldest->memory_archive.clear();
      oldest->memory_archive.shrink_to_fit();
      oldest->has_memory_archive = false;
    }
    if (options.host_archive_budget_bytes == 0ull ||
        memory_archive_bytes_used + sz <= options.host_archive_budget_bytes) {
      entry.memory_archive = std::move(bytes);
      entry.has_memory_archive = true;
      entry.memory_archive_lru_tick = ++memory_archive_tick;
      memory_archive_bytes_used += sz;
    }
  }

  void build_paging_proxies(luisa::compute::Stream &stream) {
    if (proxy_aabbs || !stats.total_geometries) { return; }
    luisa::vector<luisa::compute::AABB> bounds;
    bounds.reserve(stats.total_geometries);
    for (const auto &entry : geometries) {
      if (entry.external) { continue; }
      const auto lo = entry.bounds_min;
      const auto hi = entry.bounds_max;
      bounds.push_back({{lo.x, lo.y, lo.z}, {hi.x, hi.y, hi.z}});
    }

    proxy_aabbs = device.create_buffer<luisa::compute::AABB>(bounds.size());
    luisa::compute::CommandList cmds;
    cmds << proxy_aabbs.copy_from(bounds.data());
    std::size_t index = 0u;
    for (auto &entry : geometries) {
      if (entry.external) { continue; }
      entry.proxy_primitive = device.create_procedural_primitive(
          proxy_aabbs.view(index++, 1u), static_scene_accel_option());
      cmds << entry.proxy_primitive.build();
    }
    stream << cmds.commit() << luisa::compute::synchronize();
    stats.paging_proxies_built = bounds.size();
    trace_vram(device, "ooc_proxies_built", nullptr);
  }

  void load_pack_index_locked() noexcept {
    pack_records.clear();
    pack_index_map.clear();
    pack_file_committed_bytes = 0ull;
    if (effective_storage_mode != LuisaOocAccelStorageMode::disk ||
        pack_path.empty() || pack_index_path.empty()) {
      return;
    }
    std::error_code ec;
    const auto actual_pack_size = std::filesystem::file_size(pack_path, ec);
    if (ec || actual_pack_size == 0ull) {
      return;
    }
    luisa::vector<std::byte> idx_bytes;
    if (!read_file_bytes(pack_index_path, idx_bytes) ||
        idx_bytes.size() < sizeof(PackIdxHeader)) {
      return;
    }
    PackIdxHeader hdr{};
    std::memcpy(&hdr, idx_bytes.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, kPackIdxMagic, sizeof(kPackIdxMagic)) != 0 ||
        hdr.version != kPackIdxVersion ||
        hdr.backend_kind != static_cast<std::uint32_t>(caps.backend_kind) ||
        hdr.pack_file_size > actual_pack_size) {
      return;
    }
    const std::uint64_t expected_idx_bytes =
        sizeof(PackIdxHeader) + hdr.record_count * sizeof(PackIdxRecord);
    if (expected_idx_bytes != idx_bytes.size()) {
      return;
    }
    pack_records.resize(static_cast<std::size_t>(hdr.record_count));
    if (hdr.record_count > 0ull) {
      std::memcpy(pack_records.data(), idx_bytes.data() + sizeof(PackIdxHeader),
                  static_cast<std::size_t>(hdr.record_count) * sizeof(PackIdxRecord));
    }
    pack_index_map.reserve(pack_records.size());
    for (const auto &rec : pack_records) {
      pack_index_map[pack_key_string(rec.archive_key)] = rec;
    }
    pack_file_committed_bytes = hdr.pack_file_size;
  }

  [[nodiscard]] bool write_pack_index_locked() noexcept {
    if (pack_index_path.empty()) {
      return false;
    }
    PackIdxHeader hdr{};
    std::memcpy(hdr.magic, kPackIdxMagic, sizeof(kPackIdxMagic));
    hdr.version = kPackIdxVersion;
    hdr.backend_kind = static_cast<std::uint32_t>(caps.backend_kind);
    hdr.record_count = static_cast<std::uint64_t>(pack_records.size());
    hdr.pack_file_size = pack_file_committed_bytes;

    luisa::vector<std::byte> out(
        sizeof(PackIdxHeader) + pack_records.size() * sizeof(PackIdxRecord));
    std::memcpy(out.data(), &hdr, sizeof(PackIdxHeader));
    if (!pack_records.empty()) {
      std::memcpy(out.data() + sizeof(PackIdxHeader), pack_records.data(),
                  pack_records.size() * sizeof(PackIdxRecord));
    }
    return write_file_atomic(pack_index_path, out);
  }

  void build_and_archive_all(LuisaSceneData &target_scene,
                             luisa::compute::Stream &stream,
                             std::span<const OocAccelGeometryInit> inits) {
    std::lock_guard lock{mutex};
    scene = &target_scene;
    stats.full_residency = false;
    stats.host_geometry_full_residency = false;
    geometries.clear();
    proxy_aabbs = {};
    stats.paging_proxies_built = 0ull;
    geometries.resize(inits.size());
    proxy_bounds_host.assign(inits.size() * 2u, luisa::make_float4(0.0f));
    resident_flags_host.assign(inits.size(), 0u);
    stats.total_geometries = static_cast<std::uint64_t>(inits.size());
    stats.total_archive_bytes_on_disk = 0ull;
    stats.total_unpacked_blas_bytes = 0ull;
    stats.total_charged_blas_bytes = 0ull;

    load_pack_index_locked();
    std::ifstream pack_verify_ifs;
    bool pack_verify_opened = false;

    std::vector<const luisa::float3 *> host_pos_ptrs(inits.size(), nullptr);
    std::vector<const luisa::compute::Triangle *> host_tri_ptrs(inits.size(), nullptr);
    std::vector<std::uint32_t> uncached;
    uncached.reserve(inits.size());
    const auto kind_sv = luisa::compute::to_string(caps.backend_kind);
    const auto accel_opt = static_scene_accel_option();

    for (const auto &init : inits) {
      LUISA_ASSERT(init.geometry_index < geometries.size(),
                   "OOC geometry index out of bounds.");
      auto &entry = geometries[init.geometry_index];
      entry.geometry_index = init.geometry_index;
      if (init.external) {
        // Preserve resource indices without creating, counting or paging a
        // second (and geometrically wrong) mesh BLAS for the control cage.
        entry.external = true;
        entry.resident = true;
        resident_flags_host[init.geometry_index] = 1u;
        --stats.total_geometries;
        continue;
      }
      entry.vertex_count = init.vertex_count;
      entry.triangle_count = init.triangle_count;
      entry.use_cycles_intersection_positions =
          init.use_cycles_intersection_positions;
      entry.bounds_min = init.bounds_min;
      entry.bounds_max = init.bounds_max;
      entry.geometry_content_hash = init.geometry_content_hash;
      host_pos_ptrs[init.geometry_index] = init.host_positions;
      host_tri_ptrs[init.geometry_index] = init.host_triangles;
      pad_degenerate_bounds(entry.bounds_min, entry.bounds_max);
      proxy_bounds_host[static_cast<std::size_t>(init.geometry_index) * 2u + 0u] =
          luisa::make_float4(entry.bounds_min, 0.0f);
      proxy_bounds_host[static_cast<std::size_t>(init.geometry_index) * 2u + 1u] =
          luisa::make_float4(entry.bounds_max, 0.0f);

      const auto desc = make_desc(entry);
      entry.archive_key = luisa::compute::accel_archive::compute_archive_key(desc);
      if (effective_storage_mode == LuisaOocAccelStorageMode::disk) {
        const auto t_val0 = std::chrono::steady_clock::now();
        bool pack_hit = false;
        if (const auto it = pack_index_map.find(pack_key_string(entry.archive_key.data().data()));
            it != pack_index_map.end()) {
          const auto &rec = it->second;
          if (rec.file_size >= sizeof(luisa::compute::accel_archive::AccelArchiveEnvelopeHeader) &&
              rec.file_offset + rec.file_size <= pack_file_committed_bytes &&
              rec.payload_offset >= rec.file_offset &&
              rec.payload_offset + rec.payload_size <= rec.file_offset + rec.file_size) {
            if (env_stamp_matches && !options.verify_checksum) {
              pack_hit = true;
              entry.in_pack_file = true;
              entry.pack_file_offset = rec.file_offset;
              entry.pack_file_size = rec.file_size;
              entry.known_payload_offset = rec.payload_offset;
              entry.known_payload_size = rec.payload_size;
              entry.known_is_compacted = (rec.flags & 1u) != 0u;
              entry.has_prevalidated_meta = true;
              entry.has_disk_archive = true;
              entry.archive_ready = true;
              entry.serialized_bytes = rec.file_size;
              entry.unpacked_as_size =
                  rec.unpacked_as_size != 0ull
                      ? rec.unpacked_as_size
                      : std::max<std::uint64_t>(
                            rec.file_size,
                            static_cast<std::uint64_t>(entry.triangle_count) * 64ull);
            } else {
              if (!pack_verify_opened) {
                pack_verify_ifs.open(pack_path, std::ios::binary);
                pack_verify_opened = pack_verify_ifs.is_open();
              }
              if (pack_verify_opened) {
                luisa::vector<std::byte> bytes(static_cast<std::size_t>(rec.file_size));
                pack_verify_ifs.clear();
                pack_verify_ifs.seekg(static_cast<std::streamoff>(rec.file_offset), std::ios::beg);
                if (pack_verify_ifs.read(reinterpret_cast<char *>(bytes.data()),
                                         static_cast<std::streamsize>(rec.file_size))) {
                  luisa::compute::AccelArchiveMetadata meta{};
                  const auto res = ext->validate_mesh_archive(bytes, desc, &meta);
                  if (res && bytes.size() >= sizeof(luisa::compute::accel_archive::AccelArchiveEnvelopeHeader)) {
                    luisa::compute::accel_archive::AccelArchiveEnvelopeHeader ehdr{};
                    std::memcpy(&ehdr, bytes.data(), sizeof(ehdr));
                    pack_hit = true;
                    entry.in_pack_file = true;
                    entry.pack_file_offset = rec.file_offset;
                    entry.pack_file_size = rec.file_size;
                    entry.known_payload_offset =
                        rec.file_offset +
                        static_cast<std::uint64_t>(ehdr.header_size) +
                        static_cast<std::uint64_t>(ehdr.compat_blob_size);
                    entry.known_payload_size = ehdr.payload_size;
                    entry.known_is_compacted = meta.is_compacted;
                    entry.has_prevalidated_meta = true;
                    entry.has_disk_archive = true;
                    entry.archive_ready = true;
                    entry.serialized_bytes = rec.file_size;
                    entry.unpacked_as_size =
                        meta.unpacked_as_size != 0ull
                            ? meta.unpacked_as_size
                            : std::max<std::uint64_t>(
                                  rec.file_size,
                                  static_cast<std::uint64_t>(entry.triangle_count) * 64ull);
                  }
                }
              }
            }
          }
        }
        stats.compile_validate_ms += steady_ms_since(t_val0);
        if (pack_hit) {
          ++stats.archive_cache_hits;
          stats.total_archive_bytes_on_disk += entry.serialized_bytes;
          continue;
        }

        entry.disk_path =
            disk_dir / (std::string{kind_sv} + "_" + compat_tag_hex + "_" +
                        format_hash128(entry.archive_key) + ".lcas");
        std::uint64_t unpacked = 0ull;
        std::uint64_t serialized = 0ull;
        if (validate_disk_archive_fast(entry, unpacked, serialized)) {
          entry.has_disk_archive = true;
          entry.archive_ready = true;
          entry.serialized_bytes = serialized;
          entry.unpacked_as_size =
              unpacked != 0ull
                  ? unpacked
                  : std::max<std::uint64_t>(
                        serialized,
                        static_cast<std::uint64_t>(entry.triangle_count) * 64ull);
          ++stats.archive_cache_hits;
          stats.total_archive_bytes_on_disk += serialized;
          continue;
        }
      }
      uncached.push_back(entry.geometry_index);
    }
    if (pack_verify_opened) {
      pack_verify_ifs.close();
    }

    if (options.initial_resident_limit.has_value()) {
      build_paging_proxies(stream);
    }

    std::ofstream pack_ofs;
    std::uint64_t pack_write_pos = pack_file_committed_bytes;
    bool pack_append_active = false;
    bool pack_dirty = false;
    if (effective_storage_mode == LuisaOocAccelStorageMode::disk && !uncached.empty() &&
        !pack_path.empty()) {
      if (dstorage_runtime) {
        dstorage_runtime->drain_and_evict(pack_path);
      }
      if (ext != nullptr && !pack_path_str.empty()) {
        ext->invalidate_cached_file(pack_path_str);
      }
      if (!pack_records.empty() && std::filesystem::exists(pack_path)) {
        pack_ofs.open(pack_path, std::ios::binary | std::ios::in | std::ios::out);
        if (pack_ofs.is_open()) {
          pack_ofs.seekp(static_cast<std::streamoff>(pack_write_pos), std::ios::beg);
          pack_append_active = pack_ofs.good();
        }
      }
      if (!pack_append_active) {
        pack_records.clear();
        pack_index_map.clear();
        pack_file_committed_bytes = 0ull;
        pack_write_pos = 0ull;
        pack_ofs.clear();
        pack_ofs.open(pack_path, std::ios::binary | std::ios::out | std::ios::trunc);
        pack_append_active = pack_ofs.is_open();
      }
    }
    static constexpr std::byte kZeroPad[4096]{};

    constexpr std::uint64_t kMaxTrisPerBuildBatch = 4'000'000ull;
    const std::size_t batch_size =
        std::max<std::size_t>(1u, options.build_batch_size);
    std::size_t batch_idx = 0u;
    for (std::size_t offset = 0u; offset < uncached.size();) {
      std::size_t end = offset;
      std::uint64_t batch_tris = 0u;
      while (end < uncached.size() && (end - offset) < batch_size) {
        const auto tris = static_cast<std::uint64_t>(
            geometries[uncached[end]].triangle_count);
        if (end > offset && batch_tris + tris > kMaxTrisPerBuildBatch) {
          break;
        }
        batch_tris += tris;
        ++end;
      }
      const auto t_build0 = std::chrono::steady_clock::now();
      struct BatchTempBuffers {
        luisa::compute::Buffer<luisa::float3> positions;
        luisa::compute::Buffer<luisa::compute::Triangle> triangles;
      };
      std::vector<BatchTempBuffers> batch_temps;
      luisa::compute::CommandList build_cmds;
      for (std::size_t k = offset; k < end; ++k) {
        const auto g = uncached[k];
        auto &entry = geometries[g];
        auto &res = target_scene.geometries[g];
        const auto &pos_buf =
            (entry.use_cycles_intersection_positions &&
             res.cycles_intersection_positions)
                ? *res.cycles_intersection_positions
                : res.positions;
        if (static_cast<bool>(pos_buf) && static_cast<bool>(res.triangles)) {
          res.mesh = device.create_mesh(pos_buf, res.triangles, accel_opt);
        } else if (host_pos_ptrs[g] != nullptr && host_tri_ptrs[g] != nullptr &&
                   entry.vertex_count > 0u && entry.triangle_count > 0u) {
          auto &tmp = batch_temps.emplace_back();
          tmp.positions = device.create_buffer<luisa::float3>(entry.vertex_count);
          tmp.triangles =
              device.create_buffer<luisa::compute::Triangle>(entry.triangle_count);
          build_cmds << tmp.positions.copy_from(
                            luisa::span<const luisa::float3>{
                                host_pos_ptrs[g], entry.vertex_count})
                     << tmp.triangles.copy_from(
                            luisa::span<const luisa::compute::Triangle>{
                                host_tri_ptrs[g], entry.triangle_count});
          res.mesh = device.create_mesh(tmp.positions, tmp.triangles, accel_opt);
        } else {
          LUISA_ERROR_WITH_LOCATION(
              "OocAccelCache: missing both GPU and host source buffers for geometry {}.",
              g);
        }
        build_cmds << res.mesh.build();
        ++stats.archive_cache_builds;
      }
      if (!build_cmds.empty()) {
        stream << build_cmds.commit() << luisa::compute::synchronize();
      }
      trace_vram(device, "ooc_batch" + std::to_string(batch_idx) + "_built tris=" +
                     std::to_string(batch_tris),
                 nullptr);
      stats.compile_build_ms += steady_ms_since(t_build0);

      const auto t_exp0 = std::chrono::steady_clock::now();
      for (std::size_t k = offset; k < end; ++k) {
        const auto g = uncached[k];
        auto &entry = geometries[g];
        auto &res = target_scene.geometries[g];
        luisa::vector<std::byte> archive_bytes;
        const auto exp_res = luisa::compute::export_mesh_archive(
            ext, stream, res.mesh, accel_opt, entry.geometry_content_hash,
            archive_bytes);
        if (exp_res && !archive_bytes.empty()) {
          ++stats.archive_exports;
          entry.serialized_bytes = archive_bytes.size();
          entry.unpacked_as_size =
              exp_res.unpacked_as_size != 0ull
                  ? exp_res.unpacked_as_size
                  : std::max<std::uint64_t>(
                        entry.serialized_bytes,
                        static_cast<std::uint64_t>(entry.triangle_count) * 64ull);
          bool stored_disk = false;
          if (effective_storage_mode == LuisaOocAccelStorageMode::disk) {
            if (pack_append_active &&
                archive_bytes.size() >= sizeof(luisa::compute::accel_archive::AccelArchiveEnvelopeHeader)) {
              const std::uint64_t aligned_off =
                  ((pack_write_pos + kPackAlignment - 1ull) / kPackAlignment) * kPackAlignment;
              const std::uint64_t pad_bytes = aligned_off - pack_write_pos;
              if (pad_bytes > 0ull) {
                pack_ofs.write(reinterpret_cast<const char *>(kZeroPad),
                               static_cast<std::streamsize>(pad_bytes));
              }
              pack_ofs.write(reinterpret_cast<const char *>(archive_bytes.data()),
                             static_cast<std::streamsize>(archive_bytes.size()));
              if (pack_ofs.good()) {
                pack_write_pos = aligned_off + archive_bytes.size();
                luisa::compute::accel_archive::AccelArchiveEnvelopeHeader ehdr{};
                std::memcpy(&ehdr, archive_bytes.data(), sizeof(ehdr));
                const std::uint64_t rel_payload_off =
                    static_cast<std::uint64_t>(ehdr.header_size) +
                    static_cast<std::uint64_t>(ehdr.compat_blob_size);
                entry.in_pack_file = true;
                entry.pack_file_offset = aligned_off;
                entry.pack_file_size = archive_bytes.size();
                entry.known_payload_offset = aligned_off + rel_payload_off;
                entry.known_payload_size = ehdr.payload_size;
                entry.known_is_compacted =
                    (ehdr.option_flags & luisa::compute::accel_archive::kOptionIsCompacted) != 0u;
                entry.has_prevalidated_meta = true;
                entry.has_disk_archive = true;
                entry.archive_ready = true;
                stats.total_archive_bytes_on_disk += entry.serialized_bytes;

                PackIdxRecord rec{};
                std::memcpy(rec.archive_key, entry.archive_key.data().data(), 16u);
                rec.file_offset = aligned_off;
                rec.file_size = archive_bytes.size();
                rec.payload_offset = entry.known_payload_offset;
                rec.payload_size = ehdr.payload_size;
                rec.unpacked_as_size = entry.unpacked_as_size;
                rec.flags = entry.known_is_compacted ? 1u : 0u;
                pack_records.push_back(rec);
                pack_index_map[pack_key_string(rec.archive_key)] = rec;
                pack_dirty = true;
                stored_disk = true;
              } else {
                pack_append_active = false;
              }
            }
            if (!stored_disk && write_file_atomic(entry.disk_path, archive_bytes)) {
              entry.in_pack_file = false;
              entry.has_disk_archive = true;
              entry.archive_ready = true;
              stats.total_archive_bytes_on_disk += entry.serialized_bytes;
              ensure_env_stamp_written();
              stored_disk = true;
            }
          }
          if (!stored_disk) {
            store_memory_archive(entry, std::move(archive_bytes));
            entry.archive_ready = entry.has_memory_archive;
          }
        } else {
          entry.unpacked_as_size = std::max<std::uint64_t>(
              static_cast<std::uint64_t>(entry.triangle_count) * 64ull, 4096ull);
          LUISA_WARNING(
              "OocAccelCache: export_mesh_archive failed for geometry {}: {}",
              g, exp_res.message);
        }
        // Release temporary build BLAS & compaction memory before the next batch.
        res.mesh = luisa::compute::Mesh{};
      }
      stats.compile_export_ms += steady_ms_since(t_exp0);
      if (!batch_temps.empty()) {
        stream << luisa::compute::synchronize();
        batch_temps.clear();
      }
      trace_vram(device, "ooc_batch" + std::to_string(batch_idx) + "_exported_released",
                 &stream);
      ++batch_idx;
      offset = end;
    }

    if (pack_dirty && pack_ofs.is_open()) {
      pack_ofs.flush();
      const bool ok = pack_ofs.good();
      pack_ofs.close();
      if (ok) {
        pack_file_committed_bytes = pack_write_pos;
        (void)write_pack_index_locked();
        ensure_env_stamp_written();
      }
    }

    stream << luisa::compute::synchronize();
    // Pack hits, single-file hits and new exports share the same accounting.
    // Preserve unpacked_as_size for the on-disk index and native validation.
    for (auto &entry : geometries) {
      if (entry.external) { continue; }
      const auto charge = ooc_blas_charge(entry.unpacked_as_size, stats.blas_allocation_alignment);
      if (!charge || *charge > UINT64_MAX - stats.total_charged_blas_bytes) {
        throw std::overflow_error{"OOC BLAS allocation size overflow"};
      }
      entry.charged_as_size = *charge;
      stats.total_unpacked_blas_bytes += entry.unpacked_as_size;
      stats.total_charged_blas_bytes += entry.charged_as_size;
    }
    if (stats.blas_allocation_alignment > 1u) {
      LUISA_INFO("OocAccelCache: blas_allocation_alignment={} total_unpacked_blas_bytes={} "
                 "total_charged_blas_bytes={}", stats.blas_allocation_alignment,
                 stats.total_unpacked_blas_bytes, stats.total_charged_blas_bytes);
    }
    trace_vram(device, "ooc_all_done", nullptr);
  }

  void ensure_dummy_mesh_buffers() noexcept {
    if (dummy_positions && dummy_triangles) {
      return;
    }
    dummy_positions = device.create_buffer<luisa::float3>(3u);
    dummy_triangles = device.create_buffer<luisa::compute::Triangle>(1u);
  }

  [[nodiscard]] static bool has_geometry_source_buffers(
      const GeometryEntry &entry, const GeometryResource &res) noexcept {
    const bool use_cycles_pos =
        entry.use_cycles_intersection_positions &&
        static_cast<bool>(res.cycles_intersection_positions);
    const auto &pos_buf =
        use_cycles_pos ? *res.cycles_intersection_positions : res.positions;
    return static_cast<bool>(pos_buf) && static_cast<bool>(res.triangles);
  }

  bool create_import_mesh_unlocked(
      GeometryEntry &entry, GeometryResource &res,
      const luisa::compute::AccelOption &accel_opt) noexcept {
    if (has_geometry_source_buffers(entry, res)) {
      const auto &pos_buf =
          (entry.use_cycles_intersection_positions &&
           res.cycles_intersection_positions)
              ? *res.cycles_intersection_positions
              : res.positions;
      res.mesh = device.create_mesh(pos_buf, res.triangles, accel_opt);
      return true;
    }
    if (!caps.requires_geometry_rebind &&
        (entry.has_memory_archive || entry.has_disk_archive)) {
      ensure_dummy_mesh_buffers();
      res.mesh = device.create_mesh(dummy_positions, dummy_triangles, accel_opt);
      return false;
    }
    res.mesh = {};
    return false;
  }

  void import_geometries_chunk_unlocked(
      std::span<const std::uint32_t> geom_indices,
      luisa::compute::Stream &stream) noexcept {
    if (scene == nullptr || geom_indices.empty()) {
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto accel_opt = static_scene_accel_option();

    luisa::compute::AccelArchiveImportOptions import_opts{};
    import_opts.verify_payload_checksum = options.verify_checksum;
    import_opts.bypass_os_file_cache = options.bypass_os_file_cache;

    std::vector<std::uint32_t> batch_geom_indices;
    luisa::vector<luisa::compute::AccelArchiveBatchImportItem> batch_items;
    std::deque<std::string> temp_file_paths;
    std::vector<luisa::vector<std::byte>> temp_disk_buffers;
    std::vector<std::uint32_t> build_only_indices;
    std::vector<bool> item_uses_direct_file;

    batch_geom_indices.reserve(geom_indices.size());
    batch_items.reserve(geom_indices.size());
    item_uses_direct_file.reserve(geom_indices.size());

    // Plan 3 U1 (opt-in): batch-read pack slices via DStorageRuntime into
    // CPU-readable pinned memory before falling back to ifstream/direct-file.
    luisa::vector<luisa::vector<std::byte>> dstorage_pack_slices;
    std::unordered_map<std::uint32_t, std::size_t> dstorage_slice_by_geom;
    if (options.dstorage_upload &&
        effective_storage_mode == LuisaOocAccelStorageMode::disk &&
        !pack_path.empty() && dstorage_runtime &&
        dstorage_runtime->can_upload_file()) {
      luisa::vector<DStorageFileSliceRequest> slice_reqs;
      std::vector<std::uint32_t> slice_geoms;
      for (const auto g : geom_indices) {
        if (g >= geometries.size()) {
          continue;
        }
        const auto &e = geometries[g];
        if (e.resident || !e.has_disk_archive || !e.in_pack_file ||
            e.pack_file_size == 0ull ||
            (e.has_memory_archive && !e.memory_archive.empty())) {
          continue;
        }
        slice_reqs.push_back(DStorageFileSliceRequest{
            .offset_bytes = e.pack_file_offset,
            .size_bytes = static_cast<std::size_t>(e.pack_file_size)});
        slice_geoms.push_back(g);
      }
      if (!slice_reqs.empty() &&
          dstorage_runtime->read_file_slices(
              pack_path, luisa::span{slice_reqs}, options.bypass_os_file_cache,
              dstorage_pack_slices) &&
          dstorage_pack_slices.size() == slice_geoms.size()) {
        for (std::size_t i = 0u; i < slice_geoms.size(); ++i) {
          if (!dstorage_pack_slices[i].empty()) {
            dstorage_slice_by_geom.emplace(slice_geoms[i], i);
          }
        }
      }
    }

    for (const auto g : geom_indices) {
      if (g >= geometries.size()) {
        continue;
      }
      auto &entry = geometries[g];
      if (entry.resident) {
        continue;
      }
      auto &res = scene->geometries[g];
      const bool has_source = create_import_mesh_unlocked(entry, res, accel_opt);
      if (!res.mesh) {
        LUISA_ERROR_WITH_LOCATION(
            "OocAccelCache: cannot create import mesh for geometry {} (missing both source buffers and archive).",
            g);
      }
      static_cast<void>(has_source);
      const auto item_desc = make_desc(entry);
      const auto item_binding =
          luisa::compute::make_accel_archive_geometry_binding(res.mesh);

      if (const auto ds_it = dstorage_slice_by_geom.find(g);
          ds_it != dstorage_slice_by_geom.end()) {
        temp_disk_buffers.push_back(
            std::move(dstorage_pack_slices[ds_it->second]));
        luisa::compute::AccelArchiveBatchImportItem item{};
        item.mesh_handle = res.mesh.handle();
        item.expected_desc = item_desc;
        item.geometry_binding = item_binding;
        item.archive_bytes = temp_disk_buffers.back();
        batch_geom_indices.push_back(g);
        batch_items.push_back(std::move(item));
        item_uses_direct_file.push_back(false);
        continue;
      }

      if (effective_storage_mode == LuisaOocAccelStorageMode::disk &&
          entry.has_disk_archive && entry.in_pack_file &&
          (options.prefer_direct_storage || !caps.supports_direct_file_import)) {
        luisa::compute::AccelArchiveBatchImportItem item{};
        item.mesh_handle = res.mesh.handle();
        item.expected_desc = item_desc;
        item.geometry_binding = item_binding;
        item.file_path = pack_path_str;
        item.file_offset = entry.pack_file_offset;
        item.file_size = entry.pack_file_size;
        item.known_payload_offset = entry.known_payload_offset;
        item.known_payload_size = entry.known_payload_size;
        item.known_unpacked_size = entry.unpacked_as_size;
        item.known_is_compacted = entry.known_is_compacted;
        item.has_prevalidated_meta = entry.has_prevalidated_meta;
        batch_geom_indices.push_back(g);
        batch_items.push_back(std::move(item));
        item_uses_direct_file.push_back(caps.supports_direct_file_import);
        continue;
      }

      if (effective_storage_mode == LuisaOocAccelStorageMode::disk &&
          entry.has_disk_archive && !entry.in_pack_file &&
          options.prefer_direct_storage && caps.supports_direct_file_import) {
        temp_file_paths.push_back(entry.disk_path.string());
        luisa::compute::AccelArchiveBatchImportItem item{};
        item.mesh_handle = res.mesh.handle();
        item.expected_desc = item_desc;
        item.geometry_binding = item_binding;
        item.file_path = temp_file_paths.back();
        batch_geom_indices.push_back(g);
        batch_items.push_back(std::move(item));
        item_uses_direct_file.push_back(true);
        continue;
      }

      if (entry.has_memory_archive && !entry.memory_archive.empty()) {
        entry.memory_archive_lru_tick = ++memory_archive_tick;
        luisa::compute::AccelArchiveBatchImportItem item{};
        item.mesh_handle = res.mesh.handle();
        item.expected_desc = item_desc;
        item.geometry_binding = item_binding;
        item.archive_bytes = entry.memory_archive;
        batch_geom_indices.push_back(g);
        batch_items.push_back(std::move(item));
        item_uses_direct_file.push_back(false);
        continue;
      }

      if (effective_storage_mode == LuisaOocAccelStorageMode::disk &&
          entry.has_disk_archive) {
        luisa::vector<std::byte> slice_bytes;
        bool read_ok = false;
        if (entry.in_pack_file && entry.pack_file_size > 0ull) {
          std::ifstream ifs{pack_path, std::ios::binary};
          if (ifs.is_open()) {
            slice_bytes.resize(static_cast<std::size_t>(entry.pack_file_size));
            ifs.seekg(static_cast<std::streamoff>(entry.pack_file_offset), std::ios::beg);
            read_ok = static_cast<bool>(ifs.read(
                reinterpret_cast<char *>(slice_bytes.data()),
                static_cast<std::streamsize>(entry.pack_file_size)));
          }
        } else if (!entry.disk_path.empty()) {
          read_ok = read_file_bytes(entry.disk_path, slice_bytes);
        }
        if (read_ok && !slice_bytes.empty()) {
          temp_disk_buffers.push_back(std::move(slice_bytes));
          luisa::compute::AccelArchiveBatchImportItem item{};
          item.mesh_handle = res.mesh.handle();
          item.expected_desc = item_desc;
          item.geometry_binding = item_binding;
          item.archive_bytes = temp_disk_buffers.back();
          batch_geom_indices.push_back(g);
          batch_items.push_back(std::move(item));
          item_uses_direct_file.push_back(false);
          continue;
        }
      }

      build_only_indices.push_back(g);
    }

    if (!batch_items.empty()) {
      luisa::vector<luisa::compute::AccelArchiveResult> batch_results(batch_items.size());
      ext->import_mesh_archive_batch(stream.handle(), batch_items, import_opts, batch_results);
      for (std::size_t i = 0u; i < batch_items.size(); ++i) {
        const auto g = batch_geom_indices[i];
        auto &entry = geometries[g];
        if (batch_results[i]) {
          ++stats.blas_imports;
          if (item_uses_direct_file[i]) {
            ++stats.direct_file_imports;
          } else {
            ++stats.host_buffer_imports;
          }
          stats.bytes_imported +=
              !batch_items[i].archive_bytes.empty()
                  ? batch_items[i].archive_bytes.size()
                  : entry.serialized_bytes;
        } else {
          LUISA_WARNING(
              "OocAccelCache: import_mesh_archive_batch failed for geometry {}: {}; "
              "falling back to direct BLAS build.",
              g, batch_results[i].message);
          build_only_indices.push_back(g);
        }
      }
    }

    if (!build_only_indices.empty()) {
      luisa::compute::CommandList rebuild_cmds;
      for (const auto g : build_only_indices) {
        if (!has_geometry_source_buffers(geometries[g], scene->geometries[g])) {
          LUISA_ERROR_WITH_LOCATION(
              "OocAccelCache: fallback BLAS rebuild requested for geometry {} after source mesh buffers were released.",
              g);
        }
        rebuild_cmds << scene->geometries[g].mesh.build();
        ++stats.fallback_rebuilds;
      }
      stream << rebuild_cmds.commit() << luisa::compute::synchronize();
    }

    for (const auto g : geom_indices) {
      if (g >= geometries.size()) {
        continue;
      }
      auto &entry = geometries[g];
      if (entry.resident) {
        continue;
      }
      if (entry.ever_evicted) {
        ++entry.reimport_count;
      }
      entry.resident = true;
      entry.last_loaded_step = service_step;
      entry.last_used_step = service_step;
      if (g < resident_flags_host.size()) {
        resident_flags_host[g] = 1u;
      }
      stats.resident_blas_bytes += entry.charged_as_size;
      stats.peak_resident_blas_bytes =
          std::max(stats.peak_resident_blas_bytes, stats.resident_blas_bytes);
    }
    stats.import_ms += steady_ms_since(t0);
  }

  void import_geometries_batch_unlocked(
      std::span<const std::uint32_t> geom_indices,
      luisa::compute::Stream &stream) noexcept {
    if (scene == nullptr || geom_indices.empty()) {
      return;
    }
    constexpr std::uint64_t kMaxImportChunkBytes = 128ull << 20u;
    std::size_t pos = 0u;
    while (pos < geom_indices.size()) {
      std::size_t end = pos;
      std::uint64_t chunk_bytes = 0ull;
      while (end < geom_indices.size()) {
        const auto g = geom_indices[end];
        const std::uint64_t sz =
            (g < geometries.size()) ? geometries[g].charged_as_size : 0ull;
        if (end > pos && chunk_bytes + sz > kMaxImportChunkBytes) {
          break;
        }
        chunk_bytes += sz;
        ++end;
      }
      import_geometries_chunk_unlocked(geom_indices.subspan(pos, end - pos),
                                       stream);
      if (pos > 0u || end < geom_indices.size()) {
        stream << luisa::compute::synchronize();
      }
      pos = end;
    }
  }

  void import_geometry_unlocked(GeometryEntry &entry, GeometryResource &res,
                                luisa::compute::Stream &stream) noexcept {
    if (entry.resident) {
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto accel_opt = static_scene_accel_option();
    const bool has_source = create_import_mesh_unlocked(entry, res, accel_opt);
    if (!res.mesh) {
      LUISA_ERROR_WITH_LOCATION(
          "OocAccelCache: cannot create import mesh for geometry {} (missing both source buffers and archive).",
          entry.geometry_index);
    }

    luisa::compute::AccelArchiveImportOptions import_opts{};
    import_opts.verify_payload_checksum = options.verify_checksum;
    import_opts.bypass_os_file_cache = options.bypass_os_file_cache;

    bool imported = false;
    if (effective_storage_mode == LuisaOocAccelStorageMode::disk &&
        entry.has_disk_archive && options.prefer_direct_storage &&
        caps.supports_direct_file_import) {
      const auto path_str = entry.disk_path.string();
      const auto imp = luisa::compute::import_mesh_archive_file(
          ext, stream, res.mesh, accel_opt, entry.geometry_content_hash,
          path_str, import_opts);
      if (imp) {
        imported = true;
        ++stats.direct_file_imports;
        ++stats.blas_imports;
        stats.bytes_imported += entry.serialized_bytes;
      } else {
        LUISA_WARNING(
            "OocAccelCache: import_mesh_archive_file failed for geometry {}: {}; "
            "falling back to host buffer import.",
            entry.geometry_index, imp.message);
      }
    }

    if (!imported) {
      luisa::span<const std::byte> archive_span;
      luisa::vector<std::byte> disk_scratch;
      if (entry.has_memory_archive && !entry.memory_archive.empty()) {
        entry.memory_archive_lru_tick = ++memory_archive_tick;
        archive_span = entry.memory_archive;
      } else if (entry.has_disk_archive &&
                 read_file_bytes(entry.disk_path, disk_scratch)) {
        archive_span = disk_scratch;
      }

      if (!archive_span.empty()) {
        if (options.use_pinned_staging && caps.supports_pinned_staging) {
          auto staging = ext->acquire_staging_buffer(archive_span.size());
          if (staging.mapped_data != nullptr &&
              staging.capacity >= archive_span.size()) {
            std::memcpy(staging.mapped_data, archive_span.data(),
                        archive_span.size());
            const auto imp = luisa::compute::import_mesh_archive_with_options(
                ext, stream, res.mesh, accel_opt, entry.geometry_content_hash,
                luisa::span<const std::byte>{staging.mapped_data,
                                             archive_span.size()},
                import_opts);
            ext->release_staging_buffer(std::move(staging));
            if (imp) {
              imported = true;
              ++stats.pinned_staging_imports;
              ++stats.blas_imports;
              stats.bytes_imported += archive_span.size();
            }
          } else if (staging.handle != luisa::compute::invalid_resource_handle) {
            ext->release_staging_buffer(std::move(staging));
          }
        }
        if (!imported) {
          const auto imp = luisa::compute::import_mesh_archive_with_options(
              ext, stream, res.mesh, accel_opt, entry.geometry_content_hash,
              archive_span, import_opts);
          if (imp) {
            imported = true;
            ++stats.host_buffer_imports;
            ++stats.blas_imports;
            stats.bytes_imported += archive_span.size();
          }
        }
      }
    }

    if (!imported) {
      if (!has_source) {
        LUISA_ERROR_WITH_LOCATION(
            "OocAccelCache: fallback BLAS rebuild requested for geometry {} after source mesh buffers were released.",
            entry.geometry_index);
      }
      stream << res.mesh.build() << luisa::compute::synchronize();
      ++stats.fallback_rebuilds;
    }

    entry.resident = true;
    entry.last_loaded_step = service_step;
    entry.last_used_step = service_step;
    if (entry.geometry_index < resident_flags_host.size()) {
      resident_flags_host[entry.geometry_index] = 1u;
    }
    stats.resident_blas_bytes += entry.charged_as_size;
    stats.peak_resident_blas_bytes =
        std::max(stats.peak_resident_blas_bytes, stats.resident_blas_bytes);
    stats.import_ms += steady_ms_since(t0);
  }

  void set_instance_bindings_for_geometry(GeometryEntry &entry, bool to_mesh,
                                          bool &touched_main_tlas,
                                          bool &touched_ao_tlas) noexcept {
    if (scene == nullptr) {
      return;
    }
    const auto &res = scene->geometries[entry.geometry_index];
    for (const auto accel_idx : entry.tlas_instances) {
      if (accel_idx < scene->accel.size()) {
        if (to_mesh) {
          scene->accel.set_mesh(accel_idx, res.mesh);
        } else {
          scene->accel.set_procedural_primitive(accel_idx,
                                                entry.proxy_primitive);
        }
        touched_main_tlas = true;
      }
    }
    if (scene->ambient_occlusion_local_accel) {
      auto &ao = *scene->ambient_occlusion_local_accel;
      for (const auto ao_idx : entry.ao_local_instances) {
        if (ao_idx < ao.size()) {
          if (to_mesh) {
            ao.set_mesh(ao_idx, res.mesh);
            ao.set_visibility_on_update(ao_idx, 0xffu);
          } else {
            ao.set_procedural_primitive(ao_idx, entry.proxy_primitive);
            ao.set_visibility_on_update(ao_idx, 0x00u);
          }
          touched_ao_tlas = true;
        }
      }
    }
  }

  void rebuild_dirty_tlases_unlocked(luisa::compute::Stream &stream,
                                     bool rebuild_main,
                                     bool rebuild_ao) noexcept {
    if (scene == nullptr || (!rebuild_main && !rebuild_ao)) {
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    luisa::compute::CommandList cmds;
    if (rebuild_main) {
      scene->accel.append_rebuilds(cmds);
      ++stats.tlas_rebuilds;
    }
    if (rebuild_ao && scene->ambient_occlusion_local_accel) {
      cmds << scene->ambient_occlusion_local_accel->build(
          luisa::compute::Accel::BuildRequest::FORCE_BUILD);
    }
    stream << cmds.commit();
    stats.tlas_rebuild_ms += steady_ms_since(t0);
  }

  [[nodiscard]] bool can_admit_all(
      LuisaSceneData &target_scene) const noexcept {
    // Both automatic and explicitly requested placement use the same
    // allocations. Disabled or unsupported placement contributes no bytes.
    const auto *geometry = target_scene.cycles_svm
                               ? target_scene.cycles_svm->geometry.get()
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
    if (execution_policy(target_scene.device).is_cpu()) {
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

  void prepare_initial_residency(LuisaSceneData &target_scene,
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
      if (!execution_policy(target_scene.device).is_cpu() &&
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
        stats.full_residency && target_scene.cycles_svm &&
        target_scene.cycles_svm->geometry &&
        target_scene.cycles_svm->geometry->host_backed_bytes != 0u;
  }

  [[nodiscard]] std::uint64_t trim_to_target_bytes(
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
    stats.evict_ms += steady_ms_since(t_ev0);
    LUISA_INFO(
        "[ResidencyPlanner] OOC BLAS trim: victims={} freed_bytes={} resident_blas_bytes={} "
        "target_bytes={} full_residency_before={} full_residency_after={}",
        victims.size(), planned_free_bytes, stats.resident_blas_bytes,
        target_resident_bytes, was_full_residency, stats.full_residency);
    return planned_free_bytes;
  }

  void upload_device_tables(luisa::compute::Stream &stream) {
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

  void apply_resident_used_bitset_locked(std::uint64_t stamp_step) noexcept {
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

  void service_demands_locked(
      luisa::compute::Stream &stream,
      std::vector<std::pair<std::uint32_t, std::uint32_t>> &demands,
      bool from_aux) noexcept {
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
      stats.evict_ms += steady_ms_since(t_ev0);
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

  void ensure_all_resident_eager(LuisaSceneData &target_scene) {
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
};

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
                             const LuisaOocAccelCacheOptions &options)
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

const LuisaOocAccelCacheOptions &OocAccelCache::options() const noexcept {
  return _impl->options;
}

void OocAccelCache::build_and_archive_all(
    LuisaSceneData &scene, luisa::compute::Stream &stream,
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

void OocAccelCache::prepare_initial_residency(LuisaSceneData &scene,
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

void OocAccelCache::ensure_all_resident_eager(LuisaSceneData &scene) {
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
                    collect, with_cost_model_option(ctx.device, ctx.shader_option, "ooc_accel_collect")),
                .filter_shader = ctx.device.compile(
                    filter_ready, with_cost_model_option(ctx.device, ctx.shader_option, "ooc_accel_filter_ready"))});
        cached_collect = &emplaced.shader;
        cached_filter = &emplaced.filter_shader;
      }
    }

    return luisa::make_unique<OocAccelWavefrontExtensionHandler>(
        self, cached_collect, cached_filter);
  };
}

} // namespace psycles::luisa_backend::detail
