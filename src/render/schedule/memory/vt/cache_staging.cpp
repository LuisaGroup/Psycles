#include "cache.h"
#include "cache_detail.h"

#include "cache_bc.h"

#include <psycles/core/parallel.h>
#include <psycles/io/image_path.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include <luisa/core/logging.h>

namespace psycles::render::detail {

using namespace luisa::compute;

namespace {

[[nodiscard]] bool vt_quantize_adaptive_tile(
    std::span<const float> rgba,
    std::uint32_t side,
    VtTileFormat fmt,
    std::span<std::uint8_t> quantized,
    std::array<float, vt_range_words> &bounds) noexcept {
  const std::size_t expected = 4u * static_cast<std::size_t>(side) * side;
  if (side == 0u || side > 128u || side % 4u ||
      rgba.size() != expected || quantized.size() < expected ||
      (fmt != VtTileFormat::bc7 && fmt != VtTileFormat::bc4)) {
    return false;
  }
  const auto stride = fmt == VtTileFormat::bc4 ? 4u : 1u;
  // Include apron texels in the same transform as the interior, after
  // the source transfer function, gamut transform and alpha operations.
  std::copy_n(rgba.data(), 4u, bounds.data());
  std::copy_n(rgba.data(), 4u, bounds.data() + 4u);
  for (std::size_t i = 0; i < rgba.size(); i += 4u) {
    if (stride == 4u && (rgba[i] != rgba[i+1] || rgba[i] != rgba[i+2] || rgba[i+3] != 1.f))
      return false;
    for (unsigned c = 0; c != 4; ++c) {
      const auto v = rgba[i + c];
      if (!std::isfinite(v)) return false;
      bounds[c] = std::min(v, bounds[c]);
      bounds[4u+c] = std::max(v, bounds[4u+c]);
    }
  }
  std::array<float, 4u> scale{};
  for (unsigned c = 0; c != 4; ++c) {
    float &span = bounds[4u+c];
    span -= bounds[c];
    if (!std::isfinite(span)) return false;
    // Encode constants exactly. Their BC value cannot affect the result.
    if (span > 0.f) scale[c] = 255.f / span;
  }
  if (stride == 4u) {
    for (std::size_t i = 0; i < rgba.size(); i += 4u) {
      const auto delta = rgba[i] - bounds[0];
      const auto q = std::isfinite(scale[0]) ? delta * scale[0] :
                     (delta / bounds[4]) * 255.f;
      if (!std::isfinite(q)) return false;
      const auto u = static_cast<std::uint8_t>(std::clamp(q, 0.f, 255.f) + 0.5f);
      quantized[i + 0u] = u;
      quantized[i + 1u] = u;
      quantized[i + 2u] = u;
      quantized[i + 3u] = 255u;
    }
  } else {
    for (std::size_t i = 0; i < rgba.size(); ++i) {
      const auto c = i & 3u;
      const auto delta = rgba[i] - bounds[c];
      const auto q = std::isfinite(scale[c]) ? delta * scale[c] :
                     (delta / bounds[4u+c]) * 255.f;
      if (!std::isfinite(q)) return false;
      quantized[i] = static_cast<std::uint8_t>(std::clamp(q, 0.f, 255.f) + 0.5f);
    }
  }
  return true;
}

} // namespace

bool vt_encode_native_page(std::span<const float> rgba, std::uint32_t side, VtTileFormat fmt,
                           std::span<std::uint8_t> dst, bool adaptive) {
  if (side == 0u || side > 128u || side % 4u || rgba.size() != 4u * side * side ||
      dst.size() != vt_tile_format_bytes(side, fmt) + (adaptive ? vt_range_bytes : 0u)) return false;
  thread_local std::array<std::uint8_t, 4u * 128u * 128u> quantized;
  const auto stride = fmt == VtTileFormat::bc4 ? 4u : 1u;
  if (adaptive) {
    std::array<float, vt_range_words> bounds{};
    if (!vt_quantize_adaptive_tile(rgba, side, fmt, quantized, bounds)) return false;
    auto data = dst.first(dst.size() - vt_range_bytes);
    if (fmt == VtTileFormat::bc7) vt_encode_bc7_tile(quantized.data(), side, data);
    else vt_encode_bc4_tile(quantized.data(), side, data);
    std::memcpy(dst.data() + data.size(), bounds.data(), vt_range_bytes);
    return true;
  }
  VtNativeRange range{};
  range.inspect(rgba);
  if (fmt == VtTileFormat::float1 && range.scalar && range.opaque) {
    for (std::size_t i = 0; i < rgba.size() / 4u; ++i)
      std::memcpy(dst.data() + sizeof(float) * i, &rgba[i * 4u], sizeof(float));
    return true;
  }
  if (fmt == VtTileFormat::bc6h && range.hdr && range.opaque) {
    vt_encode_bc6h_tile(rgba.data(), side, dst);
    return true;
  }
  if (!range.unit || !(fmt == VtTileFormat::bc7 ||
                         (fmt == VtTileFormat::bc4 && range.scalar && range.opaque))) return false;
  for (std::size_t i = 0; i < rgba.size(); i += stride)
    quantized[i] = static_cast<std::uint8_t>(rgba[i] * 255.0f + 0.5f);
  if (fmt == VtTileFormat::bc7) vt_encode_bc7_tile(quantized.data(), side, dst);
  else vt_encode_bc4_tile(quantized.data(), side, dst);
  return true;
}

namespace {

[[nodiscard]] double elapsed_ms_since(
    std::chrono::steady_clock::time_point t0) noexcept {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

template<typename Pack>
[[nodiscard]] bool pack_or_reuse_ptex(
    VtPtexReuseCache &cache, std::uint32_t page, std::uint32_t shelf_count,
    std::span<std::uint8_t> dst, const Pack &pack) noexcept {
  cache.lookups.fetch_add(1u, std::memory_order_relaxed);
  const std::uint32_t hash = page * 0x9e3779b1u;
  const auto set_index = (static_cast<std::uint64_t>(hash) * cache.set_count) >> 32u;
  auto &set = cache.sets[set_index];
  // Never block another staging worker behind an OpenPtex read.
  if (set.busy.test_and_set(std::memory_order_acquire)) {
    cache.busy_bypasses.fetch_add(1u, std::memory_order_relaxed);
    return pack(dst);
  }
  struct Release {
    std::atomic_flag &busy;
    ~Release() { busy.clear(std::memory_order_release); }
  } release{set.busy};
  const auto tile = [&](std::size_t i) {
    return cache.data.get() + (set_index * cache.ways + i) * cache.tile_bytes;
  };
  std::size_t victim = 0u;
  for (std::size_t i = 0; i < cache.ways; ++i) {
    auto &entry = set.entries[i];
    if (entry.priority && entry.page == page) {
      std::memcpy(dst.data(), tile(i), dst.size());
      if (entry.priority < std::numeric_limits<std::uint32_t>::max()) { ++entry.priority; }
      cache.hits.fetch_add(1u, std::memory_order_relaxed);
      return true;
    }
    if (entry.priority < set.entries[victim].priority) { victim = i; }
  }
  // Keep expensive multi-face shelves and previously reused tiles in
  // preference to a one-off page. The GPU victim policy stays independent.
  auto &entry = set.entries[victim];
  if (entry.priority) { cache.evictions.fetch_add(1u, std::memory_order_relaxed); }
  entry.priority = 0u;
  auto *bytes = tile(victim);
  if (!pack(std::span<std::uint8_t>{bytes, dst.size()})) { return false; }
  std::memcpy(dst.data(), bytes, dst.size());
  entry = {page, std::max(1u, shelf_count)};
  cache.fills.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

} // namespace

VirtualTextureCache::Impl::PackedChunkMeta
VirtualTextureCache::Impl::prepare_chunk_staging(
    std::uint32_t pool_idx,
    PoolRuntime &pool_rt,
    const PoolAdmissionPlan &plan,
    std::size_t chunk_begin,
    std::size_t chunk_end,
    std::size_t staging_cap,
    const ChunkStagingTarget &target,
    luisa::uint2 *pt_upd_dst,
    luisa::vector<luisa::uint2> &pt_upd_vec,
    std::size_t &pt_upd_count,
    luisa::uint2 *ep_upd_dst,
    luisa::vector<luisa::uint2> &ep_upd_vec,
    std::size_t &ep_upd_count,
    bool &gpu_state_dirty,
    std::uint32_t &prof_b4_loaded,
    std::uint32_t &prof_f4_loaded,
    std::uint32_t &prof_pool_loaded,
    PlanningScratch &scratch) {
  const auto &pool = pool_rt.config;
  auto &host_slots = pool_rt.host_slots;
  auto &slot_meta = pool_rt.host_slot_meta;
  const std::size_t chunk_count = chunk_end - chunk_begin;
  const std::size_t total_load = plan.misses.size();
  const std::size_t num_atlases = pool.atlases.size();
  const std::size_t tile_bytes = pool.tile_bytes;
  auto *const hints = _prepack_cache ? _prepack_cache->ptex_hints.get() : nullptr;
  if (hints) {
    // Once joined, staging workers only read the immutable CPU tile data.
    hints->join();
  }
  const bool use_prepack =
      (_options.prepack_mode != VirtualTexturePrepackMode::off) &&
      (_prepack_cache != nullptr) &&
      (_page_prepack_keys.size() == _pages.size());
  auto *const reuse = _ptex_reuse && !use_prepack && pool.format == VtTileFormat::rgba8 &&
                              _ptex_reuse->tile_bytes == tile_bytes
                          ? _ptex_reuse.get() : nullptr;
  const bool use_disk_prepack =
      use_prepack &&
      (_options.prepack_mode == VirtualTexturePrepackMode::disk) &&
      (_prepack_disk != nullptr) && _prepack_disk->enabled();

  auto *const upload_dst = reinterpret_cast<std::uint8_t *>(target.pack_base);
  // Keep the upload mapping write-only. An observed regular page is
  // captured *after* the regular CPU or GPU encoder has finished with it.
  const auto regular_page = [&](std::size_t k) {
    const auto &pm = _pages[plan.misses[chunk_begin+k].page];
    return !pm.is_ptex && !native_page_source(_sources[pm.source_index]) &&
           !_sources[pm.source_index].can_copy_blocks(pm.extension) &&
           !_sources[pm.source_index].load_failed;
  };
  auto regular_key = [&](std::uint32_t id) {
    auto key = _page_prepack_keys[id];
    // Disjoint from native EXRs and from different encoder quality settings.
    key.image.compression |= 0x40u;
    key.image.source.content_hash_hi ^=
        static_cast<std::uint64_t>(_options.compression_quality) * 0x9e3779b97f4a7c15ull;
    return key;
  };
  std::unique_ptr<std::uint8_t[]> capture;
  if (!use_prepack && regular_pack_enabled()) {
    for (std::size_t k = 0; k < chunk_count; ++k) {
      if (regular_page(k)) {
        capture = std::make_unique_for_overwrite<std::uint8_t[]>(chunk_count * tile_bytes);
        break;
      }
    }
  }
  auto *const pack_base_u8 = capture ? capture.get() : upload_dst;
  const auto page_has_range = [&](std::uint32_t pid) noexcept {
    return pool.has_native_ranges && vt_native_has_range(_page_prepack_keys[pid]);
  };
  const auto regular_record_bytes = [&](std::uint32_t pid) noexcept {
    return tile_bytes + (page_has_range(pid) ? vt_range_bytes : 0u);
  };
  std::vector<std::array<luisa::uint, vt_range_words>> regular_ranges;
  std::vector<std::uint8_t> regular_range_ready;
  if (pool.has_native_ranges) {
    regular_ranges.resize(chunk_count);
    regular_range_ready.assign(chunk_count, 0u);
  }

  auto &assigned = scratch.assigned;
  assigned.clear();
  assigned.reserve(chunk_count);

  struct PrepackUnpinGuard {
    VtPrepackedPageCache *cache{nullptr};
    const std::vector<VtPrepackedPageCache::ResolvedTileSlot> *slots{nullptr};
    double *pack_ms_out{nullptr};

    void release() noexcept {
      if (cache != nullptr && slots != nullptr && !slots->empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        cache->unpin_batch(*slots);
        if (pack_ms_out != nullptr) {
          *pack_ms_out += elapsed_ms_since(t0);
        }
      }
      cache = nullptr;
    }
    ~PrepackUnpinGuard() noexcept { release(); }
  };
  PrepackUnpinGuard prepack_unpin_guard;

  auto &chunk_page_ids = scratch.chunk_page_ids;
  chunk_page_ids.clear();
  auto &prepack_slots = scratch.prepack_slots;
  prepack_slots.clear();
  auto &prepack_hit_indices = scratch.prepack_hit_indices;
  prepack_hit_indices.clear();
  auto &slot_disk_ok = scratch.slot_disk_ok;
  slot_disk_ok.clear();
  auto &disk_read_indices = scratch.disk_read_indices;
  disk_read_indices.clear();

  if (use_prepack) {
    chunk_page_ids.resize(chunk_count);
    for (std::size_t k = 0u; k < chunk_count; ++k) {
      chunk_page_ids[k] = plan.misses[chunk_begin + k].page;
    }
    const auto res_t0 = std::chrono::steady_clock::now();
    _prepack_cache->resolve_batch_indexed(_page_prepack_keys, chunk_page_ids,
                                          tile_bytes, prepack_slots);
    _stats.pack_ms += elapsed_ms_since(res_t0);
    prepack_unpin_guard.cache = _prepack_cache.get();
    prepack_unpin_guard.slots = &prepack_slots;
    prepack_unpin_guard.pack_ms_out = &_stats.pack_ms;

    for (std::size_t k = 0u; k < chunk_count; ++k) {
      const auto &s = prepack_slots[k];
      if (s.is_hit && s.hit_ptr != nullptr) {
        prepack_hit_indices.push_back(static_cast<std::uint32_t>(k));
      }
    }

    slot_disk_ok.resize(chunk_count);
    std::fill(slot_disk_ok.begin(), slot_disk_ok.end(), std::uint8_t{0u});
    auto &slot_dstorage_ok = scratch.slot_dstorage_ok;
    auto &dstorage_slots = scratch.dstorage_slots;
    slot_dstorage_ok.assign(chunk_count, std::uint8_t{0u});
    const bool ds_enabled =
        use_disk_prepack && _dstorage_stream &&
        (pool.dstorage_mode != VirtualTextureDStorageMode::off);
    if (ds_enabled) {
      dstorage_slots.assign(chunk_count, DStorageTileDesc{});
    }
    if (use_disk_prepack) {
      struct DiskMemoEntry {
        VtPrepackedImageKey key;
        bool ok{false};
        const DStorageFile *ds_file{nullptr};
      };
      std::vector<DiskMemoEntry> disk_memo;
      const auto disk_chk_t0 = std::chrono::steady_clock::now();
      for (std::size_t k = 0u; k < chunk_count; ++k) {
        const auto &s = prepack_slots[k];
        if (s.is_hit || s.duplicate_of >= 0) {
          continue;
        }
        const auto &pm = _pages[chunk_page_ids[k]];
        const auto &src = _sources[pm.source_index];
        if (pm.is_ptex || src.has_mip(pm.mip_level) || src.load_failed) {
          continue;
        }
        const auto &img_key = _page_prepack_keys[chunk_page_ids[k]].image;
        DiskMemoEntry *memo = nullptr;
        for (auto &m : disk_memo) {
          if (m.key == img_key) {
            memo = &m;
            break;
          }
        }
        if (memo == nullptr) {
          DiskMemoEntry entry{.key = img_key};
          if (ds_enabled) {
            VtPrepackedDiskStore::DiskPageLocation loc{};
            if (_prepack_disk->lookup_page_location(
                    _page_prepack_keys[chunk_page_ids[k]], pm.tiles_x,
                    pm.tiles_y, loc) &&
                loc.size_bytes == tile_bytes) {
              entry.ok = true;
              entry.ds_file = acquire_dstorage_file(loc.file_path);
              if (entry.ds_file == nullptr) {
                ++_stats.dstorage_fallback_reads;
              }
            }
          } else {
            entry.ok = _prepack_disk->has_valid_file(img_key, pm.tiles_x,
                                                     pm.tiles_y);
          }
          disk_memo.push_back(entry);
          memo = &disk_memo.back();
        }
        if (memo->ok) {
          if (memo->ds_file != nullptr) {
            VtPrepackedDiskStore::DiskPageLocation loc{};
            if (_prepack_disk->lookup_page_location(
                    _page_prepack_keys[chunk_page_ids[k]], pm.tiles_x,
                    pm.tiles_y, loc) &&
                loc.size_bytes == tile_bytes) {
              slot_disk_ok[k] = 1u;
              slot_dstorage_ok[k] = 1u;
              prepack_slots[k].skip_populate = true;
              dstorage_slots[k] = DStorageTileDesc{
                  .file = memo->ds_file,
                  .offset_bytes = loc.offset_bytes,
                  .size_bytes = loc.size_bytes};
              continue;
            }
          }
          slot_disk_ok[k] = 1u;
          disk_read_indices.push_back(k);
        }
      }
      if (ds_enabled) {
        for (std::size_t k = 0u; k < chunk_count; ++k) {
          const auto &s = prepack_slots[k];
          if (s.duplicate_of < 0) {
            continue;
          }
          const std::size_t owner_k = static_cast<std::size_t>(s.duplicate_of);
          if (owner_k < chunk_count && slot_dstorage_ok[owner_k] != 0u) {
            slot_disk_ok[k] = 1u;
            slot_dstorage_ok[k] = 1u;
            dstorage_slots[k] = dstorage_slots[owner_k];
          }
        }
      }
      _stats.prepack_disk_ms += elapsed_ms_since(disk_chk_t0);
    }
  }

  // Sparse reads do not populate the host's full-image LRU. Leave prepacking,
  // already decoded sources and generated mips on the normal path.
  std::unique_ptr<std::uint8_t[]> cached;
  const std::size_t cache_stride = pool.slot_bytes();
  std::vector<std::uint8_t> native_ready;
#if defined(PSYCLES_WITH_OPENIMAGEIO)
  if (!use_prepack && (pool.format == VtTileFormat::float4 || pool.has_native_ranges ||
                       !_options.native_bc_catalog.empty())) {
    // Disk hits can also insert pages. Enforce the remaining shared RAM
    // budget before any insert instead of trimming only after the chunk.
    if (_native_pages) {
      const auto budget = _options.host_decoded_cache_budget_bytes;
      _native_pages->set_host_room(budget - std::min(budget, _host_decoded_bytes));
    }
    std::vector<std::size_t> sparse;
    const auto page_id = [&](std::size_t k) { return plan.misses[chunk_begin + k].page; };
    const auto output = [&](std::size_t k) {
      return std::span<std::uint8_t>{pack_base_u8 + k * tile_bytes, tile_bytes};
    };
    // Pinned upload memory may be write-combined. Keep it write-only, even
    // for checksums and during the first fill of the host cache.
    const auto lookup_start = std::chrono::steady_clock::now();
    auto packed = [&](std::size_t k) {
      return cached ? std::span<std::uint8_t>{cached.get() + k * cache_stride, cache_stride}
                    : output(k);
    };
    for (std::size_t k = 0; k < chunk_count; ++k) {
      const auto page = page_id(k);
      const auto &pm = _pages[page];
      if (pm.is_ptex || !native_page_source(_sources[pm.source_index])) continue;
      if (native_ready.empty()) native_ready.resize(chunk_count);
      if (!cached && (_native_pages || pool.has_native_ranges))
        cached = std::make_unique_for_overwrite<std::uint8_t[]>(chunk_count * cache_stride);
      if (_native_pages) {
        const auto hit = _native_pages->get(page, _page_prepack_keys[page], packed(k));
        if (hit != VtNativePages::Hit::miss) {
          native_ready[k] = 1u;
          _stats.native_ram_hits += hit == VtNativePages::Hit::memory;
          _stats.native_disk_hits += hit == VtNativePages::Hit::disk;
          continue;
        }
      }
      sparse.push_back(k);
    }
    if (!native_ready.empty()) {
      _stats.native_lookup_ms += elapsed_ms_since(lookup_start);
      const auto t0 = std::chrono::steady_clock::now();
      const bool encode = pool.format != VtTileFormat::float4;
      const auto count = static_cast<std::size_t>(_physical_tile_size) * _physical_tile_size * 4u;
      std::vector<float> raw;
      if (encode) raw.resize(sparse.size() * count);
      // Group only the CPU reads. The fault plan, upload slots, pack order
      // and addresses used to resume suspended paths remain unchanged.
      std::vector<std::size_t> order(sparse.size());
      for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
      const auto page_for = [&](std::size_t i) -> const auto & {
        return _pages[page_id(sparse[i])];
      };
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const auto &p = page_for(a);
        const auto &q = page_for(b);
        return std::tie(p.source_index, p.mip_level, p.tile_y, p.tile_x) <
               std::tie(q.source_index, q.mip_level, q.tile_y, q.tile_x);
      });
      // Split long runs so a single texture can still occupy the workers.
      const auto workers = psycles::default_parallel_threads();
      const auto grain = std::clamp<std::size_t>((order.size() + workers - 1u) / workers, 4u, 64u);
      struct Group { std::size_t start, end; };
      std::vector<Group> groups;
      for (std::size_t i = 0; i < order.size();) {
        const auto source = page_for(order[i]).source_index;
        auto j = i + 1u;
        while (j < order.size() && j - i < grain &&
               page_for(order[j]).source_index == source) ++j;
        groups.push_back({i, j});
        i = j;
      }
      _stats.native_exr_reader_opens += groups.size();
      psycles::parallel_for(groups.size(), [&](std::size_t g) {
        const auto [start, end] = groups[g];
        const auto &src = _sources[page_for(order[start]).source_index];
        io::NativeExrReader reader{io::image_path_from_utf8(src.source_path), src.probed_info};
        for (auto j = start; j < end; ++j) {
          const auto i = order[j];
          const auto k = sparse[i];
          const auto &pm = page_for(i);
          auto dst = packed(k);
          if (encode) dst = {reinterpret_cast<std::uint8_t *>(raw.data() + i * count),
                             count * sizeof(float)};
          native_ready[k] = vt_read_native_exr_page(
              reader, src.alpha_type, src.color_space,
              pm.mip_level, pm.tile_x, pm.tile_y, pm.extension, _physical_tile_size,
              _tile_border, dst);
        }
      });
      _stats.decode_ms += elapsed_ms_since(t0);
      if (encode) {
        const auto encode_start = std::chrono::steady_clock::now();
        psycles::parallel_for(sparse.size(), [&](std::size_t i) {
          const auto k = sparse[i];
          if (native_ready[k] && !vt_encode_native_page(
                 {raw.data() + i * count, count}, _physical_tile_size, pool.format, packed(k),
                 pool.has_native_ranges))
            native_ready[k] = 0u;
        });
        _stats.native_encode_ms += elapsed_ms_since(encode_start);
      }
      const auto store_start = std::chrono::steady_clock::now();
      for (const auto k : sparse) {
        const auto page = page_id(k);
        if (native_ready[k]) {
          ++_stats.images_decoded;
          ++_stats.native_exr_page_decodes;
          if (_native_pages) _native_pages->put(page, _page_prepack_keys[page], packed(k));
        } else if (encode) {
          // A changed source may no longer fit this pool. Do not clamp HDR,
          // discard alpha, or publish partial data as a successful render.
          record_fatal_error("Unable to encode native page using the inspected EXR range: " +
                             _sources[_pages[page].source_index].source_path);
          std::memset(packed(k).data(), 0, cache_stride);
          native_ready[k] = 1u;
        }
      }
      if (cached) {
        for (std::size_t k = 0; k < chunk_count; ++k)
          if (native_ready[k]) std::memcpy(output(k).data(), packed(k).data(), tile_bytes);
      }
      if (_native_pages) {
        _stats.native_disk_writes = _native_pages->disk_writes - _stats.regular_pack_writes;
        _stats.native_evictions = _native_pages->evictions;
        _stats.native_store_ms += elapsed_ms_since(store_start);
        _stats.peak_native_bytes = std::max(_stats.peak_native_bytes, _native_pages->bytes());
      }
    }
  }
#endif
  if (pool.has_source_blocks) {
    const auto start = std::chrono::steady_clock::now();
    if (native_ready.empty()) { native_ready.resize(chunk_count); }
    for (std::size_t k = 0; k < chunk_count; ++k) {
      const auto &pm = _pages[plan.misses[chunk_begin + k].page];
      if (pm.is_ptex) { continue; }
      const auto &src = _sources[pm.source_index];
      if (!src.can_copy_blocks(pm.extension)) { continue; }
      std::span<std::uint8_t> dst{pack_base_u8 + k * tile_bytes, tile_bytes};
      if (src.blocks.copy_repeat_page(src.encoded_data, pm.mip_level,
                                     pm.tile_x, pm.tile_y, _physical_tile_size,
                                     _tile_border, dst)) {
        ++_stats.source_bc_pages;
        _stats.source_bc_bytes += tile_bytes;
      } else {
        record_fatal_error("Invalid VT source block layout for " + src.name);
        std::memset(dst.data(), 0, tile_bytes);
      }
      native_ready[k] = 1u;
    }
    _stats.source_bc_copy_ms += elapsed_ms_since(start);
  }
  if (capture && _native_pages->reading()) {
    const auto start = std::chrono::steady_clock::now();
    const std::size_t range_stride = tile_bytes + vt_range_bytes;
    std::vector<std::size_t> batch_ks;
    std::vector<std::size_t> batch_range_idx;
    batch_ks.reserve(chunk_count);
    batch_range_idx.reserve(chunk_count);
    std::size_t num_range_items = 0u;
    for (std::size_t k = 0u; k < chunk_count; ++k) {
      if (!regular_page(k)) continue;
      const auto page = plan.misses[chunk_begin + k].page;
      batch_ks.push_back(k);
      if (page_has_range(page)) {
        batch_range_idx.push_back(num_range_items++);
      } else {
        batch_range_idx.push_back(std::numeric_limits<std::size_t>::max());
      }
    }
    if (!batch_ks.empty()) {
      std::vector<std::uint8_t> range_buf(num_range_items * range_stride);
      std::vector<VtNativePages::DiskBatchItem> batch_items;
      batch_items.reserve(batch_ks.size());
      for (std::size_t b = 0u; b < batch_ks.size(); ++b) {
        const std::size_t k = batch_ks[b];
        const auto page = plan.misses[chunk_begin + k].page;
        const std::span<std::uint8_t> dst =
            (batch_range_idx[b] != std::numeric_limits<std::size_t>::max())
                ? std::span<std::uint8_t>{range_buf.data() + batch_range_idx[b] * range_stride, range_stride}
                : std::span<std::uint8_t>{pack_base_u8 + k * tile_bytes, tile_bytes};
        batch_items.push_back(VtNativePages::DiskBatchItem{regular_key(page), dst});
      }
      std::vector<std::uint8_t> batch_hits(batch_ks.size(), 0u);
      _native_pages->get_batch_disk(batch_items, batch_hits);
      for (std::size_t b = 0u; b < batch_ks.size(); ++b) {
        if (!batch_hits[b]) continue;
        const std::size_t k = batch_ks[b];
        if (batch_range_idx[b] != std::numeric_limits<std::size_t>::max()) {
          const std::uint8_t *rec = range_buf.data() + batch_range_idx[b] * range_stride;
          std::memcpy(pack_base_u8 + k * tile_bytes, rec, tile_bytes);
          std::memcpy(regular_ranges[k].data(), rec + tile_bytes, vt_range_bytes);
          regular_range_ready[k] = 1u;
        }
        if (native_ready.empty()) native_ready.resize(chunk_count);
        native_ready[k] = 1u;
        ++_stats.regular_pack_reads;
      }
    }
    _stats.native_lookup_ms += elapsed_ms_since(start);
  }
  auto slot_needs_live_pack = [&](std::size_t k) noexcept {
    if (!native_ready.empty() && native_ready[k]) return false;
    if (!use_prepack) {
      return true;
    }
    const auto &s = prepack_slots[k];
    return !s.is_hit && (s.duplicate_of < 0) && (slot_disk_ok[k] == 0u);
  };

  auto push_pt = [&](luisa::uint page, luisa::uint val) noexcept {
    const auto u = luisa::make_uint2(page, val);
    if (pt_upd_dst != nullptr) {
      pt_upd_dst[pt_upd_count++] = u;
    } else {
      pt_upd_vec.push_back(u);
      ++pt_upd_count;
    }
  };
  auto push_ep = [&](luisa::uint idx, luisa::uint val) noexcept {
    const auto u = luisa::make_uint2(idx, val);
    if (ep_upd_dst != nullptr) {
      ep_upd_dst[ep_upd_count++] = u;
    } else {
      ep_upd_vec.push_back(u);
      ++ep_upd_count;
    }
  };

  auto copy_prepack_hits_chunk = [&]() {
    if (!use_prepack || prepack_hit_indices.empty()) {
      return;
    }
    const auto hit_t0 = std::chrono::steady_clock::now();
    const std::size_t n = prepack_hit_indices.size();
    if (n < 16u) {
      for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t k = prepack_hit_indices[i];
        std::memcpy(
            pack_base_u8 + static_cast<std::size_t>(k) * tile_bytes,
            prepack_slots[k].hit_ptr, tile_bytes);
      }
    } else {
      const std::size_t stripes = std::min<std::size_t>(8u, (n + 15u) / 16u);
      psycles::parallel_for(
          stripes,
          [&](std::size_t stripe) noexcept {
            const std::size_t begin_i = (stripe * n) / stripes;
            const std::size_t end_i = ((stripe + 1u) * n) / stripes;
            for (std::size_t i = begin_i; i < end_i; ++i) {
              const std::uint32_t k = prepack_hit_indices[i];
              std::memcpy(
                  pack_base_u8 + static_cast<std::size_t>(k) * tile_bytes,
                  prepack_slots[k].hit_ptr, tile_bytes);
            }
          },
          stripes);
    }
    _stats.pack_ms += elapsed_ms_since(hit_t0);
  };

  auto run_disk_reads = [&]() {
    if (!use_disk_prepack || disk_read_indices.empty()) {
      return;
    }
    const auto dr_t0 = std::chrono::steady_clock::now();
    auto read_one = [&](std::size_t idx_pos) noexcept {
      const std::size_t k = disk_read_indices[idx_pos];
      const auto pid = chunk_page_ids[k];
      const auto &pm = _pages[pid];
      const auto &key = _page_prepack_keys[pid];
      auto &s = prepack_slots[k];
      std::uint8_t *staging_ptr = pack_base_u8 + k * tile_bytes;
      bool ok = false;
      if (s.fill_ptr != nullptr) {
        ok = _prepack_disk->read_single_page(
            key, pm.tiles_x, pm.tiles_y,
            std::span<std::uint8_t>{s.fill_ptr, tile_bytes});
        if (ok) {
          std::memcpy(staging_ptr, s.fill_ptr, tile_bytes);
        } else {
          record_fatal_error(
              "Prepack disk read failed for virtual texture source '" +
              _sources[pm.source_index].name + "'");
          vt_fill_zero_tile(
              _physical_tile_size, pool.format,
              std::span<std::uint8_t>{s.fill_ptr, tile_bytes});
          std::memcpy(staging_ptr, s.fill_ptr, tile_bytes);
        }
      } else {
        ok = _prepack_disk->read_single_page(
            key, pm.tiles_x, pm.tiles_y,
            std::span<std::uint8_t>{staging_ptr, tile_bytes});
        if (!ok) {
          record_fatal_error(
              "Prepack disk read failed for virtual texture source '" +
              _sources[pm.source_index].name + "'");
          vt_fill_zero_tile(
              _physical_tile_size, pool.format,
              std::span<std::uint8_t>{staging_ptr, tile_bytes});
        }
      }
    };
    const std::size_t count = disk_read_indices.size();
    if (count >= 4u) {
      psycles::parallel_for(count, read_one);
    } else {
      for (std::size_t i = 0u; i < count; ++i) {
        read_one(i);
      }
    }
    _stats.prepack_disk_reads += count;
    _stats.prepack_disk_ms += elapsed_ms_since(dr_t0);
  };

  using PackSlots = std::span<const std::size_t>;
  auto ensure_disk_files_for_range = [&](PackSlots slots) {
    if (!use_disk_prepack) {
      return;
    }
    std::vector<VtPrepackedImageKey> checked_keys;
    const auto disk_wr_t0 = std::chrono::steady_clock::now();
    for (const auto k : slots) {
      if (!slot_needs_live_pack(k)) {
        continue;
      }
      const auto pid = chunk_page_ids[k];
      const auto &pm = _pages[pid];
      const auto &src = _sources[pm.source_index];
      if (pm.is_ptex || src.is_ptex || !src.has_mip(pm.mip_level) || src.load_failed) {
        continue;
      }
      const auto &img_key = _page_prepack_keys[pid].image;
      if (std::find(checked_keys.begin(), checked_keys.end(), img_key) !=
          checked_keys.end()) {
        continue;
      }
      checked_keys.push_back(img_key);
      if (!_prepack_disk->has_valid_file(img_key, pm.tiles_x, pm.tiles_y)) {
        const auto mip_view = source_mip_view(src, pm.mip_level);
        if (_prepack_disk->ensure_image_file(
                img_key, mip_view.unorm8_pixels, mip_view.float_pixels,
                pm.tiles_x, pm.tiles_y, _gpu_bc.get())) {
          ++_stats.prepack_disk_writes;
        }
      }
    }
    if (_gpu_bc) {
      _stats.gpu_bc_tiles_encoded = _gpu_bc->tiles_encoded();
      _stats.gpu_bc_ms = _gpu_bc->encode_ms();
    }
    // Reuse freshly created .vtpages bytes so cold uploads match warm disk reads
    // bit-for-bit without re-encoding those tiles on host or GPU.
    for (const auto k : slots) {
      if (!slot_needs_live_pack(k)) {
        continue;
      }
      const auto pid = chunk_page_ids[k];
      const auto &pm = _pages[pid];
      if (pm.is_ptex) {
        continue;
      }
      std::uint8_t *staging_dst = pack_base_u8 + k * tile_bytes;
      const bool has_fill =
          use_prepack && (prepack_slots[k].fill_ptr != nullptr);
      const std::span<std::uint8_t> dst_span{
          has_fill ? prepack_slots[k].fill_ptr : staging_dst, tile_bytes};
      if (_prepack_disk->read_single_page(
              _page_prepack_keys[pid], pm.tiles_x, pm.tiles_y, dst_span)) {
        if (has_fill) {
          std::memcpy(staging_dst, dst_span.data(), tile_bytes);
        }
        slot_disk_ok[k] = 1u;
      }
    }
    _stats.prepack_disk_ms += elapsed_ms_since(disk_wr_t0);
  };

  auto assign_tile = [&](std::size_t k) {
    const auto &miss = plan.misses[chunk_begin + k];
    const std::uint32_t page_id = miss.page;
    const std::uint32_t victim = plan.victim_slots[chunk_begin + k];
    if (pool.eviction_possible) {
      push_ep(pool.epoch_offset + victim, plan.new_slot_epoch);
      slot_meta[victim] = PoolSlotMeta{
          .load_wf = plan.wf_seq,
          .last_hit_wf = 0ull,
          .load_seq = plan.load_seq,
          .hotness = 0u,
          .initial_demand = miss.primary_demand};
    }
    const std::uint32_t old_page = host_slots[victim];
    if (old_page != vt_invalid_page) {
      _host_page_table[old_page] = 0u;
      push_pt(old_page, 0u);
      ++_stats.tiles_evicted;
      ++pool_rt.pages_evicted;
    }
    host_slots[victim] = page_id;
    _host_page_table[page_id] = vt_page_resident_bit | victim;
    // Publish the slot transform and the physical mapping together in
    // the existing scatter pass. Replacement never inherits old metadata.
    // Regular range-normalized tiles publish their transforms right after
    // live packing finishes (still before the page-table scatter pass).
    if (pool.has_native_ranges && vt_native_has_range(_page_prepack_keys[page_id]) &&
        native_page_source(_sources[_pages[page_id].source_index])) {
      LUISA_ASSERT(cached && native_ready[k], "Missing native VT transform.");
      const auto base = pool.decode_offset + victim * vt_range_words;
      std::array<luisa::uint, vt_range_words> words;
      std::memcpy(words.data(), cached.get() + k * cache_stride + tile_bytes, vt_range_bytes);
      for (unsigned j = 0; j < words.size(); ++j) push_pt(base + j, words[j]);
    }
    push_pt(page_id, vt_page_resident_bit | victim);
    record_tile_loaded_stats(page_id, pool_rt);
    ++prof_pool_loaded;
    if (pool.is_high_precision) {
      ++prof_f4_loaded;
    } else {
      ++prof_b4_loaded;
    }
    gpu_state_dirty = true;

    const auto dst = pool.layout.address(victim);
    assigned.push_back(AssignedTile{
        .page = page_id,
        .atlas_idx = dst.atlas,
        .dst_ox = dst.x * _physical_tile_size,
        .dst_oy = dst.y * _physical_tile_size,
        .staging_idx = static_cast<std::uint32_t>(k)});
  };

  auto pack_range = [&](PackSlots slots) {
    const auto pack_t0 = std::chrono::steady_clock::now();
    bool batch_has_ptex = false;
    for (const auto k : slots) {
      if (_pages[plan.misses[chunk_begin + k].page].is_ptex) {
        batch_has_ptex = true;
        break;
      }
    }
    const bool try_gpu_bc =
        !batch_has_ptex &&
        _gpu_bc && _gpu_bc->available() &&
        VtGpuBcCompressor::supports_format(pool.format);
    bool packed_by_gpu = false;
    if (try_gpu_bc && slots.size() >= _gpu_bc->min_batch_tiles()) {
      std::vector<VtGpuBcTileJob> gpu_jobs;
      std::vector<std::size_t> gpu_ks;
      std::vector<std::size_t> adaptive_ks;
      gpu_jobs.reserve(slots.size());
      gpu_ks.reserve(slots.size());
      const std::size_t tile_u8_bytes =
          static_cast<std::size_t>(_physical_tile_size) * _physical_tile_size * 4u;
      for (const auto k : slots) {
        if (!native_ready.empty() && native_ready[k]) continue;
        if (use_prepack) {
          if (slot_disk_ok[k] != 0u) {
            continue;
          }
          const auto &s = prepack_slots[k];
          if (s.duplicate_of >= 0 || (s.is_hit && s.hit_ptr != nullptr)) {
            continue;
          }
        }
        const auto pid = plan.misses[chunk_begin + k].page;
        if (page_has_range(pid)) {
          adaptive_ks.push_back(k);
        }
      }
      std::vector<std::uint8_t> adaptive_u8(adaptive_ks.size() * tile_u8_bytes);
      if (!adaptive_ks.empty()) {
        auto prep_adaptive = [&](std::size_t idx) noexcept {
          const std::size_t k = adaptive_ks[idx];
          const auto pid = plan.misses[chunk_begin + k].page;
          const auto &pm = _pages[pid];
          const auto &src = _sources[pm.source_index];
          const auto mip_view = source_mip_view(src, pm.mip_level);
          std::uint8_t *dst_u8 = adaptive_u8.data() + idx * tile_u8_bytes;
          std::array<float, vt_range_words> bounds{};
          bool ok = false;
          if (!src.load_failed && mip_view.float_pixels != nullptr) {
            thread_local std::array<luisa::float4, 128u * 128u> tmp_f4;
            const std::size_t f4_count =
                static_cast<std::size_t>(_physical_tile_size) * _physical_tile_size;
            vt_pack_float4_tile(
                mip_view.float_pixels, mip_view.width, mip_view.height,
                pm.tile_x, pm.tile_y, pm.extension, _physical_tile_size,
                _logical_tile_size, _tile_border,
                std::span<luisa::float4>{tmp_f4.data(), f4_count});
            ok = vt_quantize_adaptive_tile(
                std::span<const float>{reinterpret_cast<const float *>(tmp_f4.data()), f4_count * 4u},
                _physical_tile_size, pool.format,
                std::span<std::uint8_t>{dst_u8, tile_u8_bytes}, bounds);
          }
          if (!ok) {
            record_fatal_error(
                "Adaptive VT page quantization failed for source '" +
                (src.source_path.empty() ? src.name : src.source_path) + "'");
            std::memset(dst_u8, 0, tile_u8_bytes);
            bounds = {};
          }
          std::memcpy(regular_ranges[k].data(), bounds.data(), vt_range_bytes);
          regular_range_ready[k] = 1u;
        };
        if (adaptive_ks.size() >= 4u) {
          psycles::parallel_for(adaptive_ks.size(), prep_adaptive);
        } else {
          for (std::size_t i = 0u; i < adaptive_ks.size(); ++i) {
            prep_adaptive(i);
          }
        }
      }
      std::size_t adaptive_cursor = 0u;
      for (const auto k : slots) {
        if (!native_ready.empty() && native_ready[k]) continue;
        if (use_prepack) {
          if (slot_disk_ok[k] != 0u) {
            continue;
          }
          const auto &s = prepack_slots[k];
          if (s.duplicate_of >= 0 || (s.is_hit && s.hit_ptr != nullptr)) {
            continue;
          }
        }
        const auto pid = plan.misses[chunk_begin + k].page;
        const auto &pm = _pages[pid];
        const bool has_fill =
            use_prepack && (prepack_slots[k].fill_ptr != nullptr);
        std::uint8_t *pack_dst =
            has_fill ? prepack_slots[k].fill_ptr : (pack_base_u8 + k * tile_bytes);
        if (page_has_range(pid)) {
          const std::uint8_t *tile_u8 =
              adaptive_u8.data() + (adaptive_cursor++) * tile_u8_bytes;
          gpu_jobs.push_back(VtGpuBcTileJob{
              .unorm8_pixels = tile_u8,
              .float_pixels = nullptr,
              .width = _physical_tile_size,
              .height = _physical_tile_size,
              .tile_x = 0u,
              .tile_y = 0u,
              .extension = 2u,
              .physical_tile_size = _physical_tile_size,
              .logical_tile_size = _physical_tile_size,
              .border = 0u,
              .format = pool.format,
              .dst = pack_dst,
              .dst_bytes = tile_bytes});
        } else {
          const auto &src = _sources[pm.source_index];
          const auto mip_view = source_mip_view(src, pm.mip_level);
          gpu_jobs.push_back(VtGpuBcTileJob{
              .unorm8_pixels = mip_view.unorm8_pixels,
              .float_pixels = mip_view.float_pixels,
              .width = mip_view.width,
              .height = mip_view.height,
              .tile_x = pm.tile_x,
              .tile_y = pm.tile_y,
              .extension = pm.extension,
              .physical_tile_size = _physical_tile_size,
              .logical_tile_size = _logical_tile_size,
              .border = _tile_border,
              .format = pool.format,
              .dst = pack_dst,
              .dst_bytes = tile_bytes});
        }
        gpu_ks.push_back(k);
      }
      if (gpu_jobs.size() >= _gpu_bc->min_batch_tiles() &&
          _gpu_bc->compress_batch(gpu_jobs)) {
        for (std::size_t i = 0u; i < gpu_ks.size(); ++i) {
          const std::size_t k = gpu_ks[i];
          if (use_prepack && prepack_slots[k].fill_ptr != nullptr) {
            std::memcpy(pack_base_u8 + k * tile_bytes,
                        prepack_slots[k].fill_ptr, tile_bytes);
          }
        }
        _stats.gpu_bc_tiles_encoded = _gpu_bc->tiles_encoded();
        _stats.gpu_bc_ms = _gpu_bc->encode_ms();
        packed_by_gpu = true;
      }
    }
    if (!packed_by_gpu) {
      auto pack_one = [&](std::size_t offset) noexcept {
        const std::size_t k = slots[offset];
        if (!native_ready.empty() && native_ready[k]) return;
        if (use_prepack) {
          if (slot_disk_ok[k] != 0u) {
            return;
          }
          const auto &s = prepack_slots[k];
          if (s.duplicate_of >= 0 || (s.is_hit && s.hit_ptr != nullptr)) {
            return;
          }
        }
        const auto &pm = _pages[plan.misses[chunk_begin + k].page];
        std::uint8_t *staging_dst = pack_base_u8 + k * tile_bytes;
        const bool has_fill =
            use_prepack && (prepack_slots[k].fill_ptr != nullptr);
        const luisa::span<std::uint8_t> pack_dst =
            has_fill ? std::span<std::uint8_t>{prepack_slots[k].fill_ptr,
                                               tile_bytes}
                     : std::span<std::uint8_t>{staging_dst, tile_bytes};
        if (pm.is_ptex && pm.ptex_page_index < _ptex_pages.size()) {
          if (hints && hints->copy_if_ready(plan.misses[chunk_begin + k].page, pack_dst)) {
            return;
          }
          std::string ptex_err;
          const auto &desc = _ptex_pages[pm.ptex_page_index];
          const auto pack = [&](std::span<std::uint8_t> dst) noexcept {
            return vt_pack_ptex_page(
                _ptex_ctx, _ptex_source_paths, desc, _ptex_shelf_slots,
                _physical_tile_size, _logical_tile_size, _tile_border,
                pool.format, dst, nullptr, &ptex_err);
          };
          const bool ok = reuse ? pack_or_reuse_ptex(
              *reuse, plan.misses[chunk_begin + k].page, desc.shelf_count, pack_dst, pack)
                                : pack(pack_dst);
          if (!ok) {
            record_fatal_error(ptex_err);
            vt_fill_zero_tile(_physical_tile_size, pool.format, pack_dst);
          }
        } else if (page_has_range(plan.misses[chunk_begin + k].page)) {
          const auto &src = _sources[pm.source_index];
          const auto mip_view = source_mip_view(src, pm.mip_level);
          std::array<float, vt_range_words> bounds{};
          bool ok = false;
          if (!src.load_failed && mip_view.float_pixels != nullptr) {
            thread_local std::array<luisa::float4, 128u * 128u> tmp_f4;
            thread_local std::array<std::uint8_t, 4u * 128u * 128u> tmp_u8;
            const std::size_t f4_count =
                static_cast<std::size_t>(_physical_tile_size) * _physical_tile_size;
            vt_pack_float4_tile(
                mip_view.float_pixels, mip_view.width, mip_view.height,
                pm.tile_x, pm.tile_y, pm.extension, _physical_tile_size,
                _logical_tile_size, _tile_border,
                std::span<luisa::float4>{tmp_f4.data(), f4_count});
            if (vt_quantize_adaptive_tile(
                    std::span<const float>{reinterpret_cast<const float *>(tmp_f4.data()), f4_count * 4u},
                    _physical_tile_size, pool.format, tmp_u8, bounds)) {
              if (pool.format == VtTileFormat::bc7) {
                vt_encode_bc7_tile(tmp_u8.data(), _physical_tile_size, pack_dst);
              } else {
                vt_encode_bc4_tile(tmp_u8.data(), _physical_tile_size, pack_dst);
              }
              ok = true;
            }
          }
          if (!ok) {
            record_fatal_error(
                "Adaptive VT page pack failed for source '" +
                (src.source_path.empty() ? src.name : src.source_path) + "'");
            vt_fill_zero_tile(_physical_tile_size, pool.format, pack_dst);
            bounds = {};
          }
          std::memcpy(regular_ranges[k].data(), bounds.data(), vt_range_bytes);
          regular_range_ready[k] = 1u;
        } else {
          const auto &src = _sources[pm.source_index];
          const auto mip_view = source_mip_view(src, pm.mip_level);
          if (src.load_failed ||
              (mip_view.unorm8_pixels == nullptr &&
               mip_view.float_pixels == nullptr)) {
            record_fatal_error(
                "Virtual texture page pack failed for source '" +
                (src.source_path.empty() ? src.name : src.source_path) + "'");
          }
          vt_pack_tile_formatted(
              mip_view.unorm8_pixels, mip_view.float_pixels,
              mip_view.width, mip_view.height, pm.tile_x, pm.tile_y, pm.extension,
              _physical_tile_size, _logical_tile_size, _tile_border, pool.format,
              pack_dst);
        }
        if (has_fill) {
          std::memcpy(staging_dst, pack_dst.data(), tile_bytes);
        }
      };
      const std::size_t count = slots.size();
      const bool is_compressed =
          (pool.format == VtTileFormat::bc1 || pool.format == VtTileFormat::bc3 ||
           pool.format == VtTileFormat::bc4 || pool.format == VtTileFormat::bc5 ||
           pool.format == VtTileFormat::bc6h || pool.format == VtTileFormat::bc7);
      if (count >= (is_compressed ? 2u : (batch_has_ptex ? 4u : 16u))) {
        psycles::parallel_for(count, pack_one);
      } else {
        for (std::size_t offset = 0u; offset < count; ++offset) {
          pack_one(offset);
        }
      }
    }
    _stats.pack_ms += elapsed_ms_since(pack_t0);
  };

  run_disk_reads();
  copy_prepack_hits_chunk();

  // Publish in fault-plan order. Only the CPU packing work is regrouped.
  // Every upload, prepack owner and duplicate still uses the original slot.
  std::vector<std::size_t> live;
  live.reserve(chunk_count);
  for (std::size_t k = 0; k < chunk_count; ++k) {
    assign_tile(k);
    if (slot_needs_live_pack(k)) live.push_back(k);
  }
  const auto page_at = [&](std::size_t k) -> const VirtualPageMeta & {
    return _pages[plan.misses[chunk_begin + k].page];
  };
  std::stable_sort(live.begin(), live.end(), [&](std::size_t a, std::size_t b) {
    return page_at(a).source_index < page_at(b).source_index;
  });

  struct DecodeFootprint {
    std::uint64_t resident;
    std::uint64_t working;
  };
  struct SourceRun {
    std::uint32_t source;
    std::uint32_t first_mip;
    std::size_t begin, end;
    DecodeFootprint size;
  };
  const auto estimate = [&](const SourceImageEntry &src, std::uint32_t mip) {
    const bool mips = texture_mip_mode_uses_mipmaps(_options.mip_mode);
    const auto levels = mips ? vt_compute_mip_count(src.width, src.height) : 1u;
    const auto first = mips && src.probed_info.native_mip_count > 1u ? mip : 0u;
    const bool floats = src.storage == io::DecodedImageStorage::float32 ||
                        src.probed_info.is_floating_point;
    const auto bytes = vt_decoded_level_bytes(src.width, src.height, floats, first, levels);
    // The LRU owns the finished pyramid. Concurrent decoders also need
    // expansion or filtering space. Limit that separately so a temporary
    // float buffer cannot evict a useful tail from the resident cache.
    const auto pixels = [&](std::uint32_t x, std::uint32_t y) {
      return std::uint64_t{vt_mip_extent(src.width, x)} * vt_mip_extent(src.height, y);
    };
    const auto base_bytes = pixels(first, first) * (floats ? 16u : 4u);
    std::uint64_t scratch = 0u;
    if (levels > 1u && src.probed_info.native_mip_count <= 1u) {
      if (floats) {
        // Float output levels transfer ownership directly to the pyramid.
        scratch = pixels(1u, 0u) * 16u;
      } else {
        // Mip 1 is streamed in strips. During mip 2 the two float levels
        // and the half-width horizontal filter buffer can coexist.
        scratch = pixels(1u, 1u) * 16u;
        if (levels > 2u) scratch += (pixels(2u, 1u) + pixels(2u, 2u)) * 16u;
      }
    }
    return DecodeFootprint{bytes, std::max(base_bytes * 2u, bytes + scratch)};
  };
  std::vector<SourceRun> cold;
  std::vector<std::size_t> ready;
  const auto pack = [&](PackSlots slots) {
    if (slots.empty()) return;
    ensure_disk_files_for_range(slots);
    pack_range(slots);
  };
  for (std::size_t begin = 0; begin < live.size();) {
    const auto id = page_at(live[begin]).source_index;
    auto &src = _sources[id];
    std::uint32_t mip = page_at(live[begin]).mip_level;
    auto end = begin + 1u;
    while (end < live.size() && page_at(live[end]).source_index == id) {
      mip = std::min<std::uint32_t>(mip, page_at(live[end]).mip_level);
      ++end;
    }
    if (src.has_mip(mip) || src.is_ptex || src.load_failed) {
      if (!src.is_ptex && !src.load_failed) {
        src.last_use_seq = ++_decode_use_seq;
        if (src.min_resident_mip) _stats.host_tail_hits += end - begin;
      }
      ready.insert(ready.end(), live.begin() + begin, live.begin() + end);
    } else {
      cold.push_back({id, mip, begin, end, estimate(src, mip)});
    }
    begin = end;
  }

  const auto limit = _options.host_decoded_cache_budget_bytes;
  const auto batch_limit = limit ? std::max<std::uint64_t>(1u, limit / 2u)
                                 : std::numeric_limits<std::uint64_t>::max();
  const auto max_sources = std::max<std::size_t>(16u, psycles::default_parallel_threads());
  // A warm suffix must be packed before making space for cold sources.
  pack(ready);
  std::vector<std::uint32_t> indices, levels;
  std::vector<std::size_t> pending;
  for (std::size_t first = 0; first < cold.size();) {
    std::uint64_t bytes = 0u, working = 0u;
    auto end = first;
    const auto fits = [&](DecodeFootprint add) {
      return !limit || (working <= limit && add.working <= limit - working);
    };
    while (end < cold.size() && end - first < max_sources) {
      const auto add = cold[end].size;
      // A single source larger than the cache must still make progress.
      if (end != first && (bytes + add.resident > batch_limit || !fits(add))) break;
      bytes += add.resident;
      working += add.working;
      ++end;
    }
    // Look ahead only on proven pack misses. Account for the outstanding
    // decode as well as this batch when reserving room for the two.
    const bool prefetch = end < cold.size() && fits(cold[end].size);
    trim_host_decoded_cache(std::span<const std::uint32_t>{},
                            bytes + (prefetch ? cold[end].size.resident : 0u));
    if (prefetch) enqueue_bg_decode(cold[end].source, cold[end].first_mip, true);
    indices.clear();
    levels.clear();
    pending.clear();
    {
      std::lock_guard lock(_bg_mutex);
      for (auto j = first; j < end; ++j) {
        const auto &run = cold[j];
        if (!_bg_source_queued.empty() && _bg_source_queued[run.source]) {
          pending.push_back(j);
        } else {
          indices.push_back(run.source);
          levels.push_back(run.first_mip);
        }
      }
    }
    decode_sources_batch(indices, levels);
    for (const auto j : pending) {
      decode_source_on_demand(cold[j].source, cold[j].first_mip);
    }
    ready.clear();
    for (auto j = first; j < end; ++j) {
      ready.insert(ready.end(), live.begin() + cold[j].begin, live.begin() + cold[j].end);
    }
    pack(ready);
    first = end;
  }
  if (limit && !cold.empty()) trim_host_decoded_cache(std::span<const std::uint32_t>{});
  if (pool.has_native_ranges) {
    for (std::size_t k = 0; k < chunk_count; ++k) {
      const auto page_id = plan.misses[chunk_begin + k].page;
      if (!vt_native_has_range(_page_prepack_keys[page_id]) ||
          native_page_source(_sources[_pages[page_id].source_index])) {
        continue;
      }
      LUISA_ASSERT(k < regular_range_ready.size() && regular_range_ready[k],
                   "Missing regular adaptive VT transform.");
      const std::uint32_t victim = plan.victim_slots[chunk_begin + k];
      const auto base = pool.decode_offset + victim * vt_range_words;
      for (unsigned j = 0; j < vt_range_words; ++j) {
        push_pt(base + j, regular_ranges[k][j]);
      }
    }
  }
  // Skip indexed pages here. Staging will retry a corrupt record as a
  // live miss after checksum verification, even if lookahead skipped it.
  const auto lookahead_end = std::min(total_load, chunk_end + staging_cap);
  for (auto i = chunk_end; i < lookahead_end; ++i) {
    const auto pid = plan.misses[i].page;
    const auto &pm = _pages[pid];
    const auto &src = _sources[pm.source_index];
    if (pm.is_ptex || src.has_mip(pm.mip_level) || src.load_failed ||
        src.can_copy_blocks(pm.extension) || native_page_source(src)) continue;
    if (use_disk_prepack && _prepack_disk->has_valid_file(
            _page_prepack_keys[pid].image, pm.tiles_x, pm.tiles_y)) continue;
    if (!use_prepack && regular_pack_enabled() && _native_pages->reading() &&
        _native_pages->has_record(regular_key(pid), regular_record_bytes(pid))) continue;
    if (limit && estimate(src, pm.mip_level).working >
                     limit - std::min(limit, _host_decoded_bytes)) continue;
    enqueue_bg_decode(pm.source_index, pm.mip_level, !use_prepack);
    break;
  }

  if (use_prepack) {
    const auto dup_t0 = std::chrono::steady_clock::now();
    for (std::size_t k = 0u; k < chunk_count; ++k) {
      const auto &s = prepack_slots[k];
      if (s.duplicate_of < 0 ||
          (k < scratch.slot_dstorage_ok.size() &&
           scratch.slot_dstorage_ok[k] != 0u)) {
        continue;
      }
      const std::size_t owner_k = static_cast<std::size_t>(s.duplicate_of);
      const std::uint8_t *src_bytes = prepack_slots[owner_k].fill_ptr;
      const std::uint8_t *fallback = pack_base_u8 + owner_k * tile_bytes;
      std::memcpy(pack_base_u8 + k * tile_bytes,
                  src_bytes != nullptr ? src_bytes : fallback, tile_bytes);
    }
    _stats.pack_ms += elapsed_ms_since(dup_t0);
    prepack_unpin_guard.release();
  }

  if (capture) {
    if (_native_pages->writing() && !has_fatal_error()) {
      const auto start = std::chrono::steady_clock::now();
      const auto writes = _native_pages->disk_writes;
      std::vector<std::uint8_t> range_rec;
      if (pool.has_native_ranges) range_rec.resize(tile_bytes + vt_range_bytes);
      for (std::size_t k = 0; k < chunk_count; ++k) {
        if (!regular_page(k) || (!native_ready.empty() && native_ready[k])) continue;
        const auto page = plan.misses[chunk_begin + k].page;
        if (page_has_range(page)) {
          std::memcpy(range_rec.data(), capture.get() + k * tile_bytes, tile_bytes);
          std::memcpy(range_rec.data() + tile_bytes, regular_ranges[k].data(), vt_range_bytes);
          _native_pages->put(page, regular_key(page), range_rec, false);
        } else {
          const std::span<const std::uint8_t> bytes{capture.get() + k * tile_bytes, tile_bytes};
          _native_pages->put(page, regular_key(page), bytes, false);
        }
      }
      _stats.regular_pack_writes += _native_pages->disk_writes - writes;
      _stats.native_store_ms += elapsed_ms_since(start);
    }
    std::memcpy(upload_dst, capture.get(), chunk_count * tile_bytes);
  }
  PackedChunkMeta out_chunk;
  out_chunk.pool_index = pool_idx;
  out_chunk.chunk_slot = target.chunk_slot;
  out_chunk.chunk_count = static_cast<std::uint32_t>(chunk_count);
  const bool ds_chunk_enabled =
      use_disk_prepack && _dstorage_stream &&
      (pool.dstorage_mode != VirtualTextureDStorageMode::off);
  const bool ds_direct =
      ds_chunk_enabled &&
      (pool.dstorage_mode == VirtualTextureDStorageMode::direct_atlas);
  std::uint32_t cpu_upload_count = 0u;
  out_chunk.atlas_counts.assign(num_atlases, 0u);
  for (const auto &a : assigned) {
    const bool is_ds =
        ds_chunk_enabled &&
        (a.staging_idx < scratch.slot_dstorage_ok.size()) &&
        (scratch.slot_dstorage_ok[a.staging_idx] != 0u);
    if (is_ds) {
      const auto &ds = scratch.dstorage_slots[a.staging_idx];
      out_chunk.dstorage_reqs.push_back(DStorageChunkRequest{
          .file = ds.file,
          .file_offset_bytes = ds.offset_bytes,
          .size_bytes = ds.size_bytes,
          .staging_idx = a.staging_idx,
          .atlas_idx = a.atlas_idx,
          .dst_ox = a.dst_ox,
          .dst_oy = a.dst_oy});
      if (ds_direct) {
        out_chunk.dstorage_direct_bytes += ds.size_bytes;
      }
    } else if (ds_chunk_enabled && !ds_direct) {
      if (!out_chunk.cpu_staging_ranges.empty() &&
          out_chunk.cpu_staging_ranges.back().end_idx == a.staging_idx) {
        out_chunk.cpu_staging_ranges.back().end_idx = a.staging_idx + 1u;
      } else {
        out_chunk.cpu_staging_ranges.push_back(CpuStagingRange{
            .begin_idx = a.staging_idx,
            .end_idx = a.staging_idx + 1u});
      }
    }
    if (!ds_direct || !is_ds) {
      ++out_chunk.atlas_counts[a.atlas_idx];
      ++cpu_upload_count;
    }
  }
  out_chunk.dstorage_direct_atlas =
      ds_direct && !out_chunk.dstorage_reqs.empty();
  out_chunk.used_device_staging =
      (!ds_direct) && !out_chunk.dstorage_reqs.empty();
  if (!out_chunk.used_device_staging) {
    out_chunk.cpu_staging_ranges.clear();
  }
  out_chunk.cpu_upload_count = cpu_upload_count;
  if (!out_chunk.dstorage_reqs.empty()) {
    _stats.prepack_disk_reads += out_chunk.dstorage_reqs.size();
  }
  out_chunk.atlas_offsets.assign(num_atlases, 0u);
  for (std::size_t a = 1u; a < num_atlases; ++a) {
    out_chunk.atlas_offsets[a] =
        out_chunk.atlas_offsets[a - 1u] + out_chunk.atlas_counts[a - 1u];
  }
  auto &atlas_write_cursor = scratch.atlas_write_cursor;
  atlas_write_cursor.resize(num_atlases);
  std::copy(out_chunk.atlas_offsets.begin(), out_chunk.atlas_offsets.end(),
            atlas_write_cursor.begin());
  if (pool.use_batch_copy_upload || pool.atlas_storage == PixelStorage::BYTE4_SRGB) {
    out_chunk.atlas_regions.resize(cpu_upload_count);
    const std::uint64_t tile_bytes_u64 = static_cast<std::uint64_t>(tile_bytes);
    for (const auto &a : assigned) {
      if (ds_direct && (a.staging_idx < scratch.slot_dstorage_ok.size()) &&
          (scratch.slot_dstorage_ok[a.staging_idx] != 0u)) {
        continue;
      }
      const auto pos = atlas_write_cursor[a.atlas_idx]++;
      out_chunk.atlas_regions[pos] = BufferToTextureCopyRegion{
          .buffer_offset =
              static_cast<std::uint64_t>(a.staging_idx) * tile_bytes_u64,
          .buffer_row_length = 0u,
          .buffer_image_height = 0u,
          .mip_level = 0u,
          .texture_offset = luisa::make_uint3(a.dst_ox, a.dst_oy, 0u),
          .texture_extent = luisa::make_uint3(_physical_tile_size,
                                              _physical_tile_size, 1u)};
    }
  } else if (cpu_upload_count > 0u) {
    for (const auto &a : assigned) {
      if (ds_direct && (a.staging_idx < scratch.slot_dstorage_ok.size()) &&
          (scratch.slot_dstorage_ok[a.staging_idx] != 0u)) {
        continue;
      }
      const auto pos = atlas_write_cursor[a.atlas_idx]++;
      target.um_dst[pos] =
          luisa::make_uint4(a.staging_idx, a.dst_ox, a.dst_oy, a.atlas_idx);
    }
  }
  return out_chunk;
}

void VirtualTextureCache::Impl::emit_chunk_atlas_upload(
    CommandList &target_cmd,
    const PackedChunkMeta &chunk,
    std::uint64_t *atlas_bytes_out) noexcept {
  if (chunk.cpu_upload_count == 0u) {
    return;
  }
  const auto &pr = _pools[chunk.pool_index];
  const auto &pool = pr.config;
  const std::size_t num_atlases = pool.atlases.size();
  const auto &src_buf =
      (_use_host_cached_staging || chunk.used_device_staging)
          ? pr.device_staging[chunk.chunk_slot]
          : pr.staging[chunk.chunk_slot];
  const std::uint64_t tile_bytes = pool.tile_bytes;
  const std::uint64_t src_handle = src_buf.handle();
  const PixelStorage storage = pool.atlas_storage;

  for (std::size_t a = 0u; a < num_atlases; ++a) {
    const std::uint32_t count = chunk.atlas_counts[a];
    if (count == 0u) {
      continue;
    }
    const std::uint32_t off = chunk.atlas_offsets[a];
    if (pool.use_batch_copy_upload) {
      luisa::vector<BufferToTextureCopyRegion> regions;
      regions.reserve(count);
      std::uint64_t min_off = std::numeric_limits<std::uint64_t>::max();
      std::uint64_t max_end = 0ull;
      for (std::uint32_t i = 0u; i < count; ++i) {
        const auto &r = chunk.atlas_regions[off + i];
        min_off = std::min(min_off, r.buffer_offset);
        max_end = std::max(max_end, r.buffer_offset + tile_bytes);
        regions.push_back(r);
      }
      target_cmd << luisa::make_unique<BatchBufferToTextureCopyCommand>(
          src_handle, min_off, max_end - min_off, pool.atlases[a].handle(),
          storage, std::move(regions));
    } else if (storage == PixelStorage::BYTE4_SRGB) {
      // sRGB texture views cannot be storage-image destinations. Devices
      // without batched uploads can still copy an individual region.
      for (std::uint32_t i = 0u; i < count; ++i) {
        const auto &r = chunk.atlas_regions[off + i];
        target_cmd << luisa::make_unique<BufferToTextureCopyCommand>(
            src_handle, r.buffer_offset, pool.atlases[a].handle(), storage,
            r.mip_level, r.texture_extent, r.texture_offset);
      }
    } else if (pool.format == VtTileFormat::float4) {
      target_cmd << _upload_float4_shader(
                        pool.atlases[a], luisa::compute::ByteBufferView{src_buf},
                        pr.upload_meta[chunk.chunk_slot], off,
                        _physical_tile_size)
                        .dispatch(_physical_tile_size, _physical_tile_size,
                                  count);
    } else {
      target_cmd << _upload_byte4_shader(
                        pool.atlases[a], src_buf,
                        pr.upload_meta[chunk.chunk_slot], off,
                        _physical_tile_size)
                        .dispatch(_physical_tile_size, _physical_tile_size,
                                  count);
    }
    if (atlas_bytes_out != nullptr) {
      *atlas_bytes_out += static_cast<std::uint64_t>(count) * tile_bytes;
    }
  }
}

void VirtualTextureCache::Impl::append_staged_chunk_h2d(
    CommandList &target_cmd,
    std::uint32_t pool_index,
    std::size_t chunk_slot,
    std::size_t chunk_count,
    std::uint64_t *h2d_bytes_out) noexcept {
  if (!_use_host_cached_staging || !_use_copy_stream || chunk_count == 0u) {
    return;
  }
  const auto &pr = _pools[pool_index];
  const std::size_t elem_count =
      chunk_count * static_cast<std::size_t>(pr.config.tile_staging_u32s);
  target_cmd << pr.staging[chunk_slot]
                    .view(0u, elem_count)
                    .copy_to(pr.device_staging[chunk_slot].view(0u, elem_count));
  if (h2d_bytes_out != nullptr) {
    *h2d_bytes_out +=
        static_cast<std::uint64_t>(elem_count) * sizeof(luisa::uint);
  }
}

std::uint64_t VirtualTextureCache::Impl::submit_staged_batch_h2d(
    CommandList &h2d_cmd) noexcept {
  if (!_use_host_cached_staging || !_use_copy_stream || h2d_cmd.empty()) {
    return 0ull;
  }
  std::lock_guard lock{_copy_stream_mtx};
  auto sig = _copy_h2d_event.signal();
  const auto fence = sig.fence;
  if (_supports_stream_signal_event) {
    h2d_cmd << luisa::make_unique<StreamSignalEventCommand>(sig.handle, fence);
    _copy_stream << h2d_cmd.commit();
  } else {
    _copy_stream << h2d_cmd.commit() << std::move(sig);
  }
  return fence;
}

std::uint64_t VirtualTextureCache::Impl::submit_staged_chunk_h2d(
    std::uint32_t pool_index,
    std::size_t chunk_slot,
    std::size_t chunk_count,
    bool signal_event,
    std::uint64_t *h2d_bytes_out) noexcept {
  if (!_use_host_cached_staging || !_use_copy_stream || chunk_count == 0u) {
    return 0ull;
  }
  CommandList h2d_cmd;
  append_staged_chunk_h2d(h2d_cmd, pool_index, chunk_slot, chunk_count,
                          h2d_bytes_out);
  if (signal_event) {
    return submit_staged_batch_h2d(h2d_cmd);
  }
  std::lock_guard lock{_copy_stream_mtx};
  _copy_stream << h2d_cmd.commit();
  return 0ull;
}

std::uint64_t VirtualTextureCache::Impl::signal_copy_h2d_event() noexcept {
  if (!_use_copy_stream) {
    return 0ull;
  }
  std::lock_guard lock{_copy_stream_mtx};
  auto sig = _copy_h2d_event.signal();
  const auto fence = sig.fence;
  _copy_stream << std::move(sig);
  return fence;
}

void VirtualTextureCache::Impl::submit_direct_copy_chunks(
    Stream &stream,
    std::span<const PackedChunkMeta> chunks,
    std::uint64_t *atlas_bytes_out) noexcept {
  if (!_use_copy_stream || chunks.empty()) {
    return;
  }
  CommandList copy_cmd;
  for (const auto &c : chunks) {
    emit_chunk_atlas_upload(copy_cmd, c, atlas_bytes_out);
  }
  if (copy_cmd.empty()) {
    return;
  }
  auto acq = _copy_acquire_event.signal();
  const auto acq_fence = acq.fence;
  stream << std::move(acq);
  std::uint64_t done_fence = 0ull;
  {
    std::lock_guard lock{_copy_stream_mtx};
    auto done = _copy_done_event.signal();
    done_fence = done.fence;
    if (_supports_stream_signal_event) {
      copy_cmd << luisa::make_unique<StreamSignalEventCommand>(done.handle,
                                                               done_fence);
      _copy_stream << _copy_acquire_event.wait(acq_fence) << copy_cmd.commit();
    } else {
      _copy_stream << _copy_acquire_event.wait(acq_fence) << copy_cmd.commit()
                   << std::move(done);
    }
  }
  stream << _copy_done_event.wait(done_fence);
}

const luisa::compute::DStorageFile *
VirtualTextureCache::Impl::acquire_dstorage_file(
    const std::filesystem::path &file_path) noexcept {
  if (!_dstorage_stream || file_path.empty()) {
    return nullptr;
  }
  const auto u8 = file_path.u8string();
  std::string key{reinterpret_cast<const char *>(u8.data()), u8.size()};
  std::lock_guard lock{_dstorage_mtx};
  if (const auto it = _dstorage_files.find(key); it != _dstorage_files.end()) {
    return it->second ? &it->second : nullptr;
  }
  const DStorageFileOpenOption opt{
      .sequential_access = false,
      .bypass_os_cache = _options.dstorage_bypass_os_cache,
      .allow_full_mmap = false};
#if __has_include(<luisa/runtime/dstorage.h>)
  auto opened = _device.open_dstorage_file(key, opt);
#else
  auto opened = _dstorage_ext->open_file(key, opt);
#endif
  if (!opened) {
    return nullptr;
  }
  auto [it, inserted] = _dstorage_files.emplace(std::move(key), std::move(opened));
  return &it->second;
}

std::uint64_t VirtualTextureCache::Impl::submit_dstorage_chunks(
    std::span<const PackedChunkMeta> chunks) noexcept {
  if (!_dstorage_stream || chunks.empty()) {
    return 0ull;
  }
  std::size_t total_reqs = 0u;
  for (const auto &c : chunks) {
    total_reqs += c.dstorage_reqs.size();
  }
  if (total_reqs == 0u) {
    return 0ull;
  }
  const auto submit_t0 = std::chrono::steady_clock::now();
  luisa::vector<DStorageReadDesc> requests;
  requests.reserve(total_reqs);
  std::uint64_t staging_cnt = 0ull;
  std::uint64_t staging_bytes = 0ull;
  std::uint64_t direct_cnt = 0ull;
  std::uint64_t direct_bytes = 0ull;
  for (const auto &c : chunks) {
    if (c.dstorage_reqs.empty()) {
      continue;
    }
    const auto &pr = _pools[c.pool_index];
    const auto &pool = pr.config;
    if (c.dstorage_direct_atlas) {
      for (const auto &r : c.dstorage_reqs) {
        DStorageReadCommand::TextureRequest dst{};
        dst.handle = pool.atlases[r.atlas_idx].handle();
        dst.level = 0u;
        dst.storage = pool.atlas_storage;
        dst.offset[0] = r.dst_ox;
        dst.offset[1] = r.dst_oy;
        dst.offset[2] = 0u;
        dst.size[0] = _physical_tile_size;
        dst.size[1] = _physical_tile_size;
        dst.size[2] = 1u;
        dst.layout = DStorageTextureLayout::Tight;
        requests.push_back(DStorageReadDesc{
            .source = DStorageReadCommand::FileSource{
                .handle = r.file->handle(),
                .offset_bytes = r.file_offset_bytes,
                .size_bytes = r.size_bytes},
            .request = dst,
            .compression = DStorageCompression::None});
        ++direct_cnt;
        direct_bytes += r.size_bytes;
      }
    } else {
      const std::uint64_t dst_handle = pr.device_staging[c.chunk_slot].handle();
      const std::size_t tile_bytes_sz =
          static_cast<std::size_t>(pool.tile_bytes);
      for (const auto &r : c.dstorage_reqs) {
        requests.push_back(DStorageReadDesc{
            .source = DStorageReadCommand::FileSource{
                .handle = r.file->handle(),
                .offset_bytes = r.file_offset_bytes,
                .size_bytes = r.size_bytes},
            .request = DStorageReadCommand::BufferRequest{
                .handle = dst_handle,
                .offset_bytes = static_cast<std::size_t>(r.staging_idx) *
                                tile_bytes_sz,
                .size_bytes = r.size_bytes},
            .compression = DStorageCompression::None});
        ++staging_cnt;
        staging_bytes += r.size_bytes;
      }
    }
  }
  std::uint64_t fence = 0ull;
  {
    std::lock_guard lock{_dstorage_mtx};
    auto sig = _dstorage_event.signal();
    fence = sig.fence;
    VtDStorageCommandList ds_cmd;
    ds_cmd << luisa::make_unique<DStorageReadBatchCommand>(
        std::move(requests), DStorageBatchFlags::UnorderedDestinations);
    _dstorage_stream << ds_cmd.commit() << std::move(sig);
    _stats.dstorage_staging_reads += staging_cnt;
    _stats.dstorage_staging_bytes += staging_bytes;
    _stats.dstorage_direct_reads += direct_cnt;
    _stats.dstorage_direct_bytes += direct_bytes;
    _stats.dstorage_submit_ms += elapsed_ms_since(submit_t0);
  }
  return fence;
}

void VirtualTextureCache::Impl::emit_mixed_dstorage_cpu_staging_copy(
    CommandList &target_cmd,
    const PackedChunkMeta &chunk,
    const luisa::uint *opt_host_src) noexcept {
  if (!chunk.used_device_staging || chunk.cpu_staging_ranges.empty()) {
    return;
  }
  auto &pr = _pools[chunk.pool_index];
  const std::size_t tile_u32s =
      static_cast<std::size_t>(pr.config.tile_staging_u32s);
  if (tile_u32s == 0u) {
    return;
  }
  auto &dev_buf = pr.device_staging[chunk.chunk_slot];
  if (_use_pinned_upload) {
    const auto &src_buf = pr.staging[chunk.chunk_slot];
    for (const auto &r : chunk.cpu_staging_ranges) {
      const std::size_t begin_el = static_cast<std::size_t>(r.begin_idx) * tile_u32s;
      const std::size_t count_el =
          static_cast<std::size_t>(r.end_idx - r.begin_idx) * tile_u32s;
      target_cmd << src_buf.view(begin_el, count_el)
                        .copy_to(dev_buf.view(begin_el, count_el));
    }
  } else {
    const luisa::uint *host_ptr =
        (opt_host_src != nullptr) ? opt_host_src : chunk.fallback_staging.data();
    const std::size_t total_el =
        (opt_host_src != nullptr)
            ? static_cast<std::size_t>(chunk.chunk_count) * tile_u32s
            : chunk.fallback_staging.size();
    const luisa::span<const luisa::uint> host_span{host_ptr, total_el};
    for (const auto &r : chunk.cpu_staging_ranges) {
      const std::size_t begin_el = static_cast<std::size_t>(r.begin_idx) * tile_u32s;
      const std::size_t count_el =
          static_cast<std::size_t>(r.end_idx - r.begin_idx) * tile_u32s;
      target_cmd << dev_buf.view(begin_el, count_el)
                        .copy_from(host_span.subspan(begin_el, count_el));
    }
  }
}

} // namespace psycles::render::detail
