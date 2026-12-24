/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "accel_cache_impl.h"

namespace psycles::render::detail {

void OocAccelCache::Impl::build_and_archive_all(LuisaSceneData &target_scene,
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
    blas_storage::pad_degenerate_bounds(entry.bounds_min, entry.bounds_max);
    proxy_bounds_host[static_cast<std::size_t>(init.geometry_index) * 2u + 0u] =
        luisa::make_float4(entry.bounds_min, 0.0f);
    proxy_bounds_host[static_cast<std::size_t>(init.geometry_index) * 2u + 1u] =
        luisa::make_float4(entry.bounds_max, 0.0f);

    const auto desc = make_desc(entry);
    entry.archive_key = luisa::compute::accel_archive::compute_archive_key(desc);
    if (effective_storage_mode == LuisaOocAccelStorageMode::disk) {
      const auto t_val0 = std::chrono::steady_clock::now();
      bool pack_hit = false;
      if (const auto it = pack_index_map.find(blas_storage::pack_key_string(entry.archive_key.data().data()));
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
      stats.compile_validate_ms += blas_storage::steady_ms_since(t_val0);
      if (pack_hit) {
        ++stats.archive_cache_hits;
        stats.total_archive_bytes_on_disk += entry.serialized_bytes;
        continue;
      }

      entry.disk_path =
          disk_dir / (std::string{kind_sv} + "_" + compat_tag_hex + "_" +
                      blas_storage::format_hash128(entry.archive_key) + ".lcas");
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
    stats.compile_build_ms += blas_storage::steady_ms_since(t_build0);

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
                ((pack_write_pos + blas_storage::kPackAlignment - 1ull) / blas_storage::kPackAlignment) * blas_storage::kPackAlignment;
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

              blas_storage::PackIdxRecord rec{};
              std::memcpy(rec.archive_key, entry.archive_key.data().data(), 16u);
              rec.file_offset = aligned_off;
              rec.file_size = archive_bytes.size();
              rec.payload_offset = entry.known_payload_offset;
              rec.payload_size = ehdr.payload_size;
              rec.unpacked_as_size = entry.unpacked_as_size;
              rec.flags = entry.known_is_compacted ? 1u : 0u;
              pack_records.push_back(rec);
              pack_index_map[blas_storage::pack_key_string(rec.archive_key)] = rec;
              pack_dirty = true;
              stored_disk = true;
            } else {
              pack_append_active = false;
            }
          }
          if (!stored_disk && blas_storage::write_file_atomic(entry.disk_path, archive_bytes)) {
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
    stats.compile_export_ms += blas_storage::steady_ms_since(t_exp0);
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

void OocAccelCache::Impl::import_geometries_chunk_unlocked(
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
    luisa::vector<platform::DStorageFileSliceRequest> slice_reqs;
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
      slice_reqs.push_back(platform::DStorageFileSliceRequest{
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
        read_ok = blas_storage::read_file_bytes(entry.disk_path, slice_bytes);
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
  stats.import_ms += blas_storage::steady_ms_since(t0);
}

void OocAccelCache::Impl::import_geometries_batch_unlocked(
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

void OocAccelCache::Impl::import_geometry_unlocked(GeometryEntry &entry, GeometryResource &res,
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
               blas_storage::read_file_bytes(entry.disk_path, disk_scratch)) {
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
  stats.import_ms += blas_storage::steady_ms_since(t0);
}

void OocAccelCache::Impl::set_instance_bindings_for_geometry(GeometryEntry &entry, bool to_mesh,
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


} // namespace psycles::render::detail
