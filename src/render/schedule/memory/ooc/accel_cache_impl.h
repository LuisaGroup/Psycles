/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../../coro/residency_request.h"
#include "accel_cache.h"
#include "../cache_queue_trace.h"
#include "../geometry_residency_plan.h"
#include "../vram_residency_planner.h"
#include "../vt/clear_dispatch.h"

#include "../../../world/scene_data.h"

#include <psycles/platform/cost_model.h>
#include <psycles/platform/device_execution.h>
#include <psycles/platform/device_features.h>
#include <psycles/platform/dstorage_support.h>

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

namespace psycles::render::detail {

namespace blas_storage {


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

[[nodiscard]] inline std::string pack_key_string(const std::uint8_t key[16]) {
  return std::string(reinterpret_cast<const char *>(key), 16u);
}

[[nodiscard]] inline double steady_ms_since(
    std::chrono::steady_clock::time_point t0) noexcept {
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

[[nodiscard]] inline std::uint64_t fnv1a_append(std::uint64_t h,
                                         std::string_view sv) noexcept {
  for (const unsigned char c : sv) {
    h ^= static_cast<std::uint64_t>(c);
    h *= 1099511628211ull;
  }
  h ^= 0xffull;
  h *= 1099511628211ull;
  return h;
}

[[nodiscard]] inline std::uint64_t compute_compat_tag(
    const luisa::compute::AccelArchiveCapabilities &caps) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  h = fnv1a_append(h, luisa::compute::to_string(caps.backend_kind));
  h = fnv1a_append(h, caps.device_fingerprint);
  h = fnv1a_append(h, caps.driver_fingerprint);
  h = fnv1a_append(h, caps.layout_info);
  return h;
}

[[nodiscard]] inline std::string format_hex64(std::uint64_t v) {
  char buf[20];
  std::snprintf(buf, sizeof(buf), "%016llx",
                static_cast<unsigned long long>(v));
  return std::string{buf};
}

[[nodiscard]] inline std::string format_hash128(const luisa::Hash128 &h) {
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

inline void pad_degenerate_bounds(luisa::float3 &bmin, luisa::float3 &bmax) noexcept {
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

[[nodiscard]] inline bool read_file_bytes(const std::filesystem::path &path,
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

[[nodiscard]] inline bool write_file_atomic(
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

} // namespace blas_storage

struct OocAccelCache::Impl {
  struct GeometryEntry {
    std::uint32_t geometry_index{0u};
    std::size_t vertex_count{0u};
    std::size_t triangle_count{0u};
    bool use_intersection_positions{false};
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
    scheduler::RequestShaderKey key;
    CollectShader shader;
    FilterReadyShader filter_shader;
  };

  luisa::compute::Device device;
  std::uint32_t warp_size{0u};
  OocAccelCacheOptions options;
  std::unique_ptr<platform::DStorageRuntime> dstorage_runtime;
  luisa::compute::AccelArchiveExt *ext{nullptr};
  luisa::compute::AccelArchiveCapabilities caps{};
  OocAccelStorageMode effective_storage_mode{OocAccelStorageMode::memory};
  std::filesystem::path disk_dir;
  std::filesystem::path env_stamp_path;
  std::filesystem::path pack_path;
  std::filesystem::path pack_index_path;
  std::string pack_path_str;
  std::string compat_tag_hex;
  bool env_stamp_matches{false};
  bool supported{false};

  std::mutex mutex;
  SceneData *scene{nullptr};
  // Each procedural primitive keeps a view, so its storage must outlive
  // the entries (including on CPU backends that retain the source pointer).
  luisa::compute::Buffer<luisa::compute::AABB> proxy_aabbs;
  std::vector<GeometryEntry> geometries;
  std::vector<blas_storage::PackIdxRecord> pack_records;
  std::unordered_map<std::string, blas_storage::PackIdxRecord> pack_index_map;
  std::uint64_t pack_file_committed_bytes{0ull};

  luisa::vector<luisa::float4> proxy_bounds_host;
  luisa::vector<luisa::uint> resident_flags_host;
  luisa::vector<luisa::uint> demand_counts_host;
  luisa::vector<luisa::uint> resident_used_bitset_host;

  luisa::compute::Buffer<luisa::float4> proxy_bounds_gpu;
  luisa::compute::Buffer<luisa::uint> resident_flags_gpu;
  luisa::compute::Buffer<luisa::uint> demand_counts_gpu;
  luisa::compute::Buffer<luisa::uint> resident_used_bitset_gpu;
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

  Impl(luisa::compute::Device dev, const OocAccelCacheOptions &opts)
      : device{std::move(dev)},
        warp_size{static_cast<std::uint32_t>(device.compute_warp_size())},
        options{opts} {
    stats.gpu_budget_bytes = options.gpu_budget_bytes;
    dstorage_runtime = std::make_unique<platform::DStorageRuntime>(
        device, platform::query_device_features(device));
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

    if (options.storage_mode == OocAccelStorageMode::disk ||
        (options.storage_mode == OocAccelStorageMode::auto_select &&
         !options.disk_dir.empty())) {
      effective_storage_mode = OocAccelStorageMode::disk;
    } else {
      effective_storage_mode = OocAccelStorageMode::memory;
    }
    stats.storage_mode = effective_storage_mode;

    if (effective_storage_mode == OocAccelStorageMode::disk) {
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
      compat_tag_hex = blas_storage::format_hex64(blas_storage::compute_compat_tag(caps));
      if (effective_storage_mode == OocAccelStorageMode::disk) {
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
    if (effective_storage_mode != OocAccelStorageMode::disk ||
        env_stamp_matches || env_stamp_path.empty()) {
      return;
    }
    const std::string expected_stamp =
        std::string{caps.device_fingerprint} + "\n" +
        std::string{caps.driver_fingerprint} + "\n" +
        std::string{caps.layout_info} + "\n";
    if (blas_storage::write_file_atomic(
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
      stats.compile_validate_ms += blas_storage::steady_ms_since(t0);
      return false;
    }
    luisa::compute::accel_archive::AccelArchiveEnvelopeHeader hdr{};
    {
      std::ifstream ifs{entry.disk_path, std::ios::binary};
      if (!ifs.is_open()) {
        stats.compile_validate_ms += blas_storage::steady_ms_since(t0);
        return false;
      }
      ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
      if (!ifs.good()) {
        stats.compile_validate_ms += blas_storage::steady_ms_since(t0);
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
      stats.compile_validate_ms += blas_storage::steady_ms_since(t0);
      return false;
    }
    const std::uint64_t expected_size =
        static_cast<std::uint64_t>(hdr.header_size) +
        static_cast<std::uint64_t>(hdr.compat_blob_size) + hdr.payload_size;
    if (expected_size != file_size) {
      stats.compile_validate_ms += blas_storage::steady_ms_since(t0);
      return false;
    }
    if (!env_stamp_matches || options.verify_checksum) {
      luisa::vector<std::byte> bytes;
      if (!blas_storage::read_file_bytes(entry.disk_path, bytes)) {
        stats.compile_validate_ms += blas_storage::steady_ms_since(t0);
        return false;
      }
      const auto desc = make_desc(entry);
      luisa::compute::AccelArchiveMetadata meta{};
      const auto res = ext->validate_mesh_archive(bytes, desc, &meta);
      if (!res) {
        stats.compile_validate_ms += blas_storage::steady_ms_since(t0);
        return false;
      }
      out_unpacked = meta.unpacked_as_size;
      out_serialized = file_size;
      stats.compile_validate_ms += blas_storage::steady_ms_since(t0);
      return true;
    }
    out_unpacked = hdr.unpacked_as_size;
    out_serialized = file_size;
    stats.compile_validate_ms += blas_storage::steady_ms_since(t0);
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

  [[nodiscard]] std::size_t build_batch_size() const noexcept {
    return std::max<std::size_t>(1u, options.build_batch_size);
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
    // This can run during eviction, while the original BLAS are still live.
    // Retire each batch's build scratch before submitting the next one.
    const auto limit = build_batch_size();
    auto next = geometries.begin();
    std::size_t index = 0u;
    while (index < bounds.size()) {
      const auto count = std::min(limit, bounds.size() - index);
      const auto end = index + count;
      auto cmds = luisa::compute::CommandList::create(count + (index == 0u));
      if (index == 0u) { cmds << proxy_aabbs.copy_from(bounds.data()); }
      while (index < end) {
        auto &entry = *next++;
        if (entry.external) { continue; }
        entry.proxy_primitive = device.create_procedural_primitive(
            proxy_aabbs.view(index++, 1u), static_scene_accel_option());
        cmds << entry.proxy_primitive.build();
      }
      stream << cmds.commit() << luisa::compute::synchronize();
      ++stats.paging_proxy_build_batches;
      stats.peak_paging_proxy_batch =
          std::max<std::uint64_t>(stats.peak_paging_proxy_batch, count);
    }
    stats.paging_proxies_built = bounds.size();
    trace_vram(device, "ooc_proxies_built", nullptr);
  }

  void load_pack_index_locked() noexcept {
    pack_records.clear();
    pack_index_map.clear();
    pack_file_committed_bytes = 0ull;
    if (effective_storage_mode != OocAccelStorageMode::disk ||
        pack_path.empty() || pack_index_path.empty()) {
      return;
    }
    std::error_code ec;
    const auto actual_pack_size = std::filesystem::file_size(pack_path, ec);
    if (ec || actual_pack_size == 0ull) {
      return;
    }
    luisa::vector<std::byte> idx_bytes;
    if (!blas_storage::read_file_bytes(pack_index_path, idx_bytes) ||
        idx_bytes.size() < sizeof(blas_storage::PackIdxHeader)) {
      return;
    }
    blas_storage::PackIdxHeader hdr{};
    std::memcpy(&hdr, idx_bytes.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, blas_storage::kPackIdxMagic, sizeof(blas_storage::kPackIdxMagic)) != 0 ||
        hdr.version != blas_storage::kPackIdxVersion ||
        hdr.backend_kind != static_cast<std::uint32_t>(caps.backend_kind) ||
        hdr.pack_file_size > actual_pack_size) {
      return;
    }
    const std::uint64_t expected_idx_bytes =
        sizeof(blas_storage::PackIdxHeader) + hdr.record_count * sizeof(blas_storage::PackIdxRecord);
    if (expected_idx_bytes != idx_bytes.size()) {
      return;
    }
    pack_records.resize(static_cast<std::size_t>(hdr.record_count));
    if (hdr.record_count > 0ull) {
      std::memcpy(pack_records.data(), idx_bytes.data() + sizeof(blas_storage::PackIdxHeader),
                  static_cast<std::size_t>(hdr.record_count) * sizeof(blas_storage::PackIdxRecord));
    }
    pack_index_map.reserve(pack_records.size());
    for (const auto &rec : pack_records) {
      pack_index_map[blas_storage::pack_key_string(rec.archive_key)] = rec;
    }
    pack_file_committed_bytes = hdr.pack_file_size;
  }

  [[nodiscard]] bool write_pack_index_locked() noexcept {
    if (pack_index_path.empty()) {
      return false;
    }
    blas_storage::PackIdxHeader hdr{};
    std::memcpy(hdr.magic, blas_storage::kPackIdxMagic, sizeof(blas_storage::kPackIdxMagic));
    hdr.version = blas_storage::kPackIdxVersion;
    hdr.backend_kind = static_cast<std::uint32_t>(caps.backend_kind);
    hdr.record_count = static_cast<std::uint64_t>(pack_records.size());
    hdr.pack_file_size = pack_file_committed_bytes;

    luisa::vector<std::byte> out(
        sizeof(blas_storage::PackIdxHeader) + pack_records.size() * sizeof(blas_storage::PackIdxRecord));
    std::memcpy(out.data(), &hdr, sizeof(blas_storage::PackIdxHeader));
    if (!pack_records.empty()) {
      std::memcpy(out.data() + sizeof(blas_storage::PackIdxHeader), pack_records.data(),
                  pack_records.size() * sizeof(blas_storage::PackIdxRecord));
    }
    return blas_storage::write_file_atomic(pack_index_path, out);
  }

  void build_and_archive_all(SceneData &target_scene,
                             luisa::compute::Stream &stream,
                             std::span<const OocAccelGeometryInit> inits);

  void ensure_dummy_mesh_buffers() noexcept {
    if (dummy_positions && dummy_triangles) {
      return;
    }
    dummy_positions = device.create_buffer<luisa::float3>(3u);
    dummy_triangles = device.create_buffer<luisa::compute::Triangle>(1u);
  }

  [[nodiscard]] static bool has_geometry_source_buffers(
      const GeometryEntry &entry, const GeometryResource &res) noexcept {
    const bool use_intersection_vertices =
        entry.use_intersection_positions &&
        static_cast<bool>(res.intersection_positions);
    const auto &pos_buf =
        use_intersection_vertices ? *res.intersection_positions : res.positions;
    return static_cast<bool>(pos_buf) && static_cast<bool>(res.triangles);
  }

  bool create_import_mesh_unlocked(
      GeometryEntry &entry, GeometryResource &res,
      const luisa::compute::AccelOption &accel_opt) noexcept {
    if (has_geometry_source_buffers(entry, res)) {
      const auto &pos_buf =
          (entry.use_intersection_positions &&
           res.intersection_positions)
              ? *res.intersection_positions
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
      luisa::compute::Stream &stream) noexcept;

  void import_geometries_batch_unlocked(
      std::span<const std::uint32_t> geom_indices,
      luisa::compute::Stream &stream) noexcept;

  void import_geometry_unlocked(GeometryEntry &entry, GeometryResource &res,
                                luisa::compute::Stream &stream) noexcept;

  void set_instance_bindings_for_geometry(GeometryEntry &entry, bool to_mesh,
                                          bool &touched_main_tlas,
                                          bool &touched_ao_tlas) noexcept;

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
    stats.tlas_rebuild_ms += blas_storage::steady_ms_since(t0);
  }

  [[nodiscard]] bool can_admit_all(
      SceneData &target_scene) const noexcept;

  void prepare_initial_residency(SceneData &target_scene,
                                 luisa::compute::Stream &stream);

  [[nodiscard]] std::uint64_t trim_to_target_bytes(
      std::uint64_t target_resident_bytes,
      luisa::compute::Stream &stream,
      bool allow_disable_full_residency);

  void upload_device_tables(luisa::compute::Stream &stream);

  void apply_resident_used_bitset_locked(std::uint64_t stamp_step) noexcept;

  void service_demands_locked(
      luisa::compute::Stream &stream,
      std::vector<std::pair<std::uint32_t, std::uint32_t>> &demands) noexcept;

  void ensure_all_resident_eager(SceneData &target_scene);
};

} // namespace psycles::render::detail
