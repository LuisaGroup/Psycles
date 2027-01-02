#include "cache.h"
#include "preparation.h"

#include "../../../shaders/context/texture_sampling.h"
#include "../../../world/image_decode.h"
#include "../../../world/scene_data.h"
#include "../vram_residency_planner.h"
#include "cache_bc.h"
#include "cache_mipmap.h"
#include <atomic>
#include <thread>
#include <luisa/core/logging.h>

#include <psycles/core/parallel.h>
#include <psycles/io/image_path.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <luisa/dsl/syntax.h>

namespace psycles::render::detail {
namespace {

using namespace luisa::compute;
using DecodedSourcePayload = VirtualTextureCache::Impl::DecodedSourcePayload;

[[nodiscard]] std::uint8_t float_to_unorm8(float v) noexcept {
  const float c = std::clamp(v, 0.0f, 1.0f) * 255.0f;
  return static_cast<std::uint8_t>(std::clamp(std::lround(c), 0l, 255l));
}

[[nodiscard]] DecodedSourcePayload decode_source_payload(
    const VirtualTextureCache::Impl::SourceImageEntry &src,
    bool build_mips, std::uint32_t first_mip = 0u) noexcept {
  DecodedSourcePayload out;
  if (src.is_ptex) {
    out.ok = true;
    return out;
  }
  if (src.blocks.levels) {
    out.ok = decode_scene_blocks(src.encoded_data, src.blocks, build_mips,
                                 out.unorm8_pixels, out.float_pixels,
                                 out.unorm8_mips, out.float4_mips);
    out.width = src.blocks.width;
    out.height = src.blocks.height;
    return out;
  }
  if (build_mips && src.probed_info.native_mip_count > 1u) {
    io::DecodedImageRgba base;
    // A source modified or corrupted after the metadata probe must not
    // silently publish generated pixels under an authored-level cache key.
    if (!read_scene_native_mips(src.source_path, src.probed_info,
                                src.alpha_type, src.color_space, base, out.float4_mips,
                                first_mip))
      return out;
    out.ok = true;
    out.width = base.width;
    out.height = base.height;
    out.float_pixels = std::move(base.float_pixels);
    out.first_mip = first_mip;
    return out;
  }
  std::optional<std::vector<std::uint8_t>> disk_bytes;
  std::span<const std::uint8_t> encoded_span = src.encoded_data;
  if (encoded_span.empty() && !src.source_path.empty()) {
    disk_bytes = read_scene_image_file_bytes(src.source_path);
    if (!disk_bytes) {
      return out;
    }
    encoded_span = *disk_bytes;
  }
  auto decoded = decode_scene_image(encoded_span, src.name);
  if (!decoded) {
    return out;
  }
  disk_bytes.reset();
  apply_scene_image_alpha(*decoded, src.alpha_type, src.color_space);
  downscale_scene_image_to_limit(*decoded, src.texture_limit, src.color_space);
  out.ok = true;
  out.width = decoded->width;
  out.height = decoded->height;
  if (src.storage == io::DecodedImageStorage::unorm8) {
    if (decoded->storage == io::DecodedImageStorage::unorm8) {
      out.unorm8_pixels = std::move(decoded->unorm8_pixels);
    } else {
      out.unorm8_pixels.resize(decoded->float_pixels.size());
      for (std::size_t i = 0u; i < decoded->float_pixels.size(); ++i) {
        out.unorm8_pixels[i] = float_to_unorm8(decoded->float_pixels[i]);
      }
    }
    if (build_mips) {
      out.unorm8_mips = vt_build_unorm8_tail_mips(
          out.unorm8_pixels, out.width, out.height,
          src.color_space == scene::ImageColorSpace::srgb ||
          src.color_space == scene::ImageColorSpace::srgb_linear_filter);
    }
  } else {
    if (decoded->storage == io::DecodedImageStorage::float32) {
      out.float_pixels = std::move(decoded->float_pixels);
    } else {
      out.float_pixels.resize(decoded->unorm8_pixels.size());
      constexpr float inv255 = 1.0f / 255.0f;
      for (std::size_t i = 0u; i < decoded->unorm8_pixels.size(); ++i) {
        out.float_pixels[i] =
            static_cast<float>(decoded->unorm8_pixels[i]) * inv255;
      }
    }
    if (build_mips) {
      out.float4_mips = vt_build_float4_tail_mips(
          out.float_pixels, out.width, out.height);
    }
  }
  return out;
}

} // namespace

#if defined(PSYCLES_WITH_OPENIMAGEIO)
bool vt_read_native_exr_page(
    io::NativeExrReader &reader,
    scene::ImageAlphaType alpha, scene::ImageColorSpace color,
    std::uint32_t level, std::uint32_t tile_x, std::uint32_t tile_y,
    std::uint32_t extension, std::uint32_t side, std::uint32_t border,
    std::span<std::uint8_t> dst) {
  const auto &probe = reader.probe();
  if (level >= probe.native_mip_count || level >= 32u || side > 128u ||
      border >= side || side - border <= border || dst.size() != side * side * 4u * sizeof(float)) {
    return false;
  }
  const auto logical = side - 2u * border;
  std::array<std::int32_t, 128u> xs{}, ys{};
  std::array<bool, 128u> clip_x{}, clip_y{};
  bool clipped = false;
  const auto map_axis = [&](auto &coords, auto &clip, std::uint32_t tile, std::uint32_t size) {
    const auto extent = std::max(1u, size >> level);
    const auto start = static_cast<std::uint64_t>(tile) * logical;
    if (start >= extent || extent > INT32_MAX / 2u) return false;
    for (std::uint32_t i = 0; i < side; ++i) {
      const auto coord = static_cast<std::int32_t>(start + i) - static_cast<std::int32_t>(border);
      const auto index = vt_wrap_index(coord, static_cast<std::int32_t>(extent), extension);
      clip[i] = index < 0;
      clipped |= clip[i];
      coords[i] = clip[i] ? std::clamp(coord, 0, static_cast<int>(extent - 1u)) : index;
    }
    return true;
  };
  if (!map_axis(xs, clip_x, tile_x, probe.width) ||
      !map_axis(ys, clip_y, tile_y, probe.height)) return false;

  io::DecodedImageRgba page;
  if (!reader.read(level, std::span{xs}.first(side), std::span{ys}.first(side), page)) {
    return false;
  }
  apply_scene_image_alpha(page, alpha, color);
  // Clipped texels must remain transparent even for an alpha-ignored source.
  if (clipped) {
    for (std::uint32_t y = 0; y < side; ++y) {
      for (std::uint32_t x = 0; x < side; ++x) {
        if (clip_y[y] || clip_x[x]) {
          std::fill_n(page.float_pixels.data() + (y * side + x) * 4u, 4u, 0.0f);
        }
      }
    }
  }
  std::memcpy(dst.data(), page.float_pixels.data(), dst.size());
  return true;
}
#endif

void VirtualTextureCache::Impl::warm_native_pages() {
  const auto t0 = std::chrono::steady_clock::now();
  VtNativePages input(0u);
  if (!input.open(io::image_path_from_utf8(_options.native_warm_file),
                  _options.native_pack_limit_bytes, true)) {
    LUISA_WARNING("VT could not open the warm EXR pack, using source tiles.");
    return;
  }
  // Map immutable file keys to this scene. Lookup order or an added texture
  // can move every page ID without invalidating a single encoded page.
  std::unordered_map<VtNativeKey, std::size_t, VtNativeKeyHash> bases;
  for (std::size_t i = 0; i < _pages.size();) {
    const auto &pm = _pages[i];
    const auto step = static_cast<std::size_t>(pm.tiles_x) * pm.tiles_y;
    if (pm.is_ptex || pm.tile_x || pm.tile_y || !step || step > _pages.size() - i) {
      ++i;
      continue;
    }
    if (native_page_source(_sources[pm.source_index])) {
      auto key = _page_prepack_keys[i];
      key.image.compression = 0u;
      bases.emplace(vt_native_key(key), i);
    }
    i += step;
  }
  std::vector<std::uint32_t> ids;
  for (const auto &[offset, key] : input.ordered_pages()) {
    auto base_key = key;
    base_key[5] = 0;
    auto found = bases.find(base_key);
    if (found == bases.end()) continue;
    const auto &base = _pages[found->second];
    const auto x = key[5] >> 32, y = key[5] & UINT64_C(0xffffffff);
    if (x >= base.tiles_x || y >= base.tiles_y) continue;
    const auto index = found->second + y * base.tiles_x + x;
    auto expected = _page_prepack_keys[index];
    expected.image.compression = 0u;
    if (key == vt_native_key(expected)) ids.push_back(static_cast<std::uint32_t>(index));
  }

  constexpr std::size_t batch = 128;
  const auto values = static_cast<std::size_t>(_physical_tile_size) * _physical_tile_size * 4u;
  std::vector<float> raw(batch * values);
  std::vector<std::vector<std::uint8_t>> blocks(batch);
  std::size_t ready = 0;
  for (std::size_t begin = 0; begin < ids.size(); begin += batch) {
    const auto n = std::min(batch, ids.size() - begin);
    for (std::size_t i = 0; i < n; ++i) {
      const auto id = ids[begin + i];
      auto key = _page_prepack_keys[id];
      key.image.compression = 0u;
      auto *dst = reinterpret_cast<std::uint8_t *>(raw.data() + i * values);
      blocks[i].clear();
      if (input.get(id, key, {dst, values * sizeof(float)}) != VtNativePages::Hit::disk) continue;
      blocks[i].resize(vt_tile_format_bytes(_physical_tile_size, _pages[id].format) +
          (vt_native_has_range(_page_prepack_keys[id]) ? vt_range_bytes : 0u));
    }
    psycles::parallel_for(n, [&](std::size_t i) {
      if (blocks[i].empty()) return;
      const auto format = _pages[ids[begin + i]].format;
      auto *src = raw.data() + i * values;
      if (format == VtTileFormat::float4) std::memcpy(blocks[i].data(), src, values * sizeof(float));
      else if (!vt_encode_native_page({src, values}, _physical_tile_size, format, blocks[i],
                                      vt_native_has_range(_page_prepack_keys[ids[begin + i]])))
        blocks[i].clear();
    });
    for (std::size_t i = 0; i < n; ++i) {
      if (blocks[i].empty()) continue;
      const auto id = ids[begin + i];
      _native_pages->put(id, _page_prepack_keys[id], blocks[i]);
      ++ready;
    }
  }
  const auto ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  LUISA_INFO("VT EXR prepared before sampling: indexed={} match={} prepared={} bytes={} ms={:.3f}",
             input.indexed(), ids.size(), ready, _native_pages->bytes(), ms);
}

std::vector<VtTileFormat> VirtualTextureCache::Impl::prepare_native_formats() {
  std::vector<VtTileFormat> formats;
#if defined(PSYCLES_WITH_OPENIMAGEIO)
  const auto start = std::chrono::steady_clock::now();
  const auto path = io::image_path_from_utf8(_options.native_bc_catalog);
  struct Record {
    VtNativeKey key;
    std::uint64_t format;
    std::uint64_t hash;
  };
  static_assert(sizeof(Record) == 64u);
  constexpr std::uint64_t version = 0x565452414e474501ull;
  const auto checksum = [](const Record &r) {
    return luisa::hash64(r.key.data(), sizeof(r.key), version ^ r.format);
  };
  std::unordered_map<VtNativeKey, VtTileFormat, VtNativeKeyHash> existing;
  std::ifstream file{path, std::ios::binary};
  if (file) {
    Record record{};
    while (file.read(reinterpret_cast<char *>(&record), sizeof(record))) {
      if (record.hash != checksum(record) || record.format >= kVtTileFormatCount) continue;
      const auto format = static_cast<VtTileFormat>(record.format);
      if (format == VtTileFormat::bc4 || format == VtTileFormat::bc7 ||
          format == VtTileFormat::bc6h || format == VtTileFormat::float1 ||
          format == VtTileFormat::float4) existing.emplace(record.key, format);
    }
    file.close();
  }
  formats.resize(_sources.size(), VtTileFormat::float4);
  std::vector<std::size_t> pending;
  const auto key_for = [&](std::size_t i) {
    VtPrepackedPageKey page{};
    page.image.source = _sources[i].identity_key;
    return vt_native_key(page);
  };
  for (std::size_t i = 0; i < _sources.size(); ++i) {
    if (!native_page_source(_sources[i])) continue;
    if (const auto it = existing.find(key_for(i)); it != existing.end()) {
      formats[i] = it->second;
    } else {
      pending.push_back(i);
    }
    ++_stats.native_format_sources;
  }
  LUISA_INFO("VT native BC ranges: sources={} full_scans={}", _stats.native_format_sources, pending.size());
  std::atomic<std::uint32_t> failed{}, done{};
  std::vector<std::uint8_t> success(pending.size());
  // Limit concurrent band scratch, with no work done on cache hits.
  psycles::parallel_for(pending.size(), [&](std::size_t j) {
    const auto i = pending[j];
    const auto &source = _sources[i];
    VtNativeRange range{};
    const bool ok = io::visit_exr_native_bands(io::image_path_from_utf8(source.source_path),
        source.probed_info, [&](io::DecodedImageRgba &band) {
          apply_scene_image_alpha(band, source.alpha_type, source.color_space);
          range.inspect(band.float_pixels);
          return true;
        });
    if (ok) {
      formats[i] = range.format();
      success[j] = 1u;
    } else {
      ++failed;
    }
    const auto count = ++done;
    if ((count & 255u) == 0u) LUISA_INFO("VT native BC scanned {}/{}", count, pending.size());
  }, std::min<std::size_t>(12u, psycles::default_parallel_threads()));
  if (!pending.empty()) {
    VtNativeOutput out;
    bool published = false;
    if (out.open(path)) {
      for (std::size_t j = 0; j < pending.size(); ++j) {
        if (!success[j]) continue;
        const auto i = pending[j];
        Record r{key_for(i), static_cast<std::uint64_t>(formats[i]), 0u};
        if (!r.key[2]) continue;
        r.hash = checksum(r);
        out.stream.write(reinterpret_cast<const char *>(&r), sizeof(r));
      }
      published = out.publish();
    }
    if (!published) LUISA_WARNING("VT retained existing catalog. New ranges apply to this render only.");
  }
  _stats.native_format_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  if (failed.load()) LUISA_WARNING("VT native BC retaining float4 for {} incomplete scans", failed.load());
  LUISA_INFO("VT native BC classification ms={:.3f}", _stats.native_format_ms);
#else
  LUISA_WARNING("VT native BC unavailable without OpenImageIO.");
#endif
  return formats;
}

void VirtualTextureCache::Impl::apply_decoded_source_payload(
    SourceImageEntry &src,
    DecodedSourcePayload &&payload) noexcept {
  src.last_use_seq = ++_decode_use_seq;
  if (src.has_mip(payload.first_mip) || src.load_failed) {
    return;
  }
  if (!payload.ok) {
    src.load_failed = true;
    record_fatal_error(
        "Failed to decode virtual texture source '" +
        (src.source_path.empty() ? src.name : src.source_path) + "'");
  } else {
    ++_stats.images_decoded;
    src.width = payload.width;
    src.height = payload.height;
    src.unorm8_pixels = std::move(payload.unorm8_pixels);
    src.float_pixels = std::move(payload.float_pixels);
    src.unorm8_mips = std::move(payload.unorm8_mips);
    src.float4_mips = std::move(payload.float4_mips);
    // An upgrade replaces the previous suffix. Never charge those bytes twice.
    _host_decoded_bytes -= src.decoded_bytes();
    src.min_resident_mip = payload.first_mip;
    _stats.native_fine_levels_skipped += payload.first_mip;
    src.base_decoded_bytes =
        src.unorm8_pixels.size() + src.float_pixels.size() * sizeof(float);
    src.tail_mips_bytes = 0u;
    for (const auto &m : src.unorm8_mips) src.tail_mips_bytes += m.rgba.size();
    for (const auto &m : src.float4_mips) src.tail_mips_bytes += m.rgba.size() * sizeof(float);
    _host_decoded_bytes += src.decoded_bytes();
    _stats.peak_host_decoded_bytes =
        std::max(_stats.peak_host_decoded_bytes, _host_decoded_bytes);
  }
}

void VirtualTextureCache::Impl::decode_sources_batch(
    std::span<const std::uint32_t> source_indices,
    std::span<const std::uint32_t> first_mips) noexcept {
  if (source_indices.empty()) {
    return;
  }
  const bool build_mips =
      texture_mip_mode_uses_mipmaps(_options.mip_mode);
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<DecodedSourcePayload> payloads(source_indices.size());
  const auto decode = [&](std::size_t i) {
    payloads[i] = decode_source_payload(
        _sources[source_indices[i]], build_mips, first_mips.empty() ? 0u : first_mips[i]);
  };
  if (source_indices.size() > 1u) {
    psycles::parallel_for(source_indices.size(), decode);
  } else {
    decode(0u);
  }
  const auto t1 = std::chrono::steady_clock::now();
  _stats.decode_ms +=
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  for (std::size_t idx = 0u; idx < source_indices.size(); ++idx) {
    apply_decoded_source_payload(
        _sources[source_indices[idx]], std::move(payloads[idx]));
  }
}

void VirtualTextureCache::Impl::bg_decode_worker_loop() noexcept {
  while (true) {
    std::uint32_t idx = std::numeric_limits<std::uint32_t>::max();
    {
      std::unique_lock lock(_bg_mutex);
      _bg_cv.wait(lock, [&] {
        return _bg_stop || !_bg_pending_queue.empty();
      });
      if (_bg_stop) {
        return;
      }
      idx = _bg_pending_queue.front();
      _bg_pending_queue.pop_front();
      _bg_source_queued[idx] = 2u;
    }
    const bool build_mips =
        texture_mip_mode_uses_mipmaps(_options.mip_mode);
    DecodedSourcePayload payload =
        decode_source_payload(_sources[idx], build_mips);
    {
      std::lock_guard lock(_bg_mutex);
      if (_bg_stop) {
        _bg_source_queued[idx] = 0u;
        _bg_cv.notify_all();
        return;
      }
      _bg_ready_payloads[idx] = std::move(payload);
      _bg_source_queued[idx] = 3u;
    }
    _bg_cv.notify_all();
  }
}

void VirtualTextureCache::Impl::ensure_bg_decode_workers_started() noexcept {
  if (!_bg_workers.empty() || _bg_stop) {
    return;
  }
  const std::size_t worker_count = std::min<std::size_t>(
      2u, std::max<std::size_t>(1u, std::thread::hardware_concurrency() / 4u));
  _bg_workers.reserve(worker_count);
  for (std::size_t i = 0u; i < worker_count; ++i) {
    _bg_workers.emplace_back([this]() noexcept { bg_decode_worker_loop(); });
  }
}

void VirtualTextureCache::Impl::stop_bg_decode_workers() noexcept {
  {
    std::lock_guard lock(_bg_mutex);
    _bg_stop = true;
    _bg_pending_queue.clear();
  }
  _bg_cv.notify_all();
  for (auto &w : _bg_workers) {
    if (w.joinable()) {
      w.join();
    }
  }
  _bg_workers.clear();
}

void VirtualTextureCache::Impl::enqueue_bg_decode(
    std::uint32_t source_index, std::uint32_t mip, bool checked_pack_miss) noexcept {
  if (source_index >= _sources.size()) {
    return;
  }
  const auto &src = _sources[source_index];
  if (src.has_mip(mip) || src.load_failed || src.is_ptex || src.copy_blocks ||
      native_page_source(src) || src.probed_info.native_mip_count > 1u ||
      (!checked_pack_miss && regular_pack_enabled() && _native_pages->reading()) ||
      (src.encoded_data.empty() && src.source_path.empty())) {
    return;
  }
  ensure_bg_decode_workers_started();
  std::lock_guard lock(_bg_mutex);
  if (_bg_stop || _bg_source_queued[source_index] != 0u ||
      _bg_pending_queue.size() >= 8u) {
    return;
  }
  _bg_source_queued[source_index] = 1u;
  _bg_pending_queue.push_back(source_index);
  _bg_cv.notify_one();
}

void VirtualTextureCache::Impl::decode_source_on_demand(
    std::uint32_t source_index, std::uint32_t mip) noexcept {
  if (source_index >= _sources.size()) {
    return;
  }
  auto &src = _sources[source_index];
  src.last_use_seq = ++_decode_use_seq;
  if (src.has_mip(mip) || src.load_failed) {
    return;
  }
  bool need_sync_decode = false;
  DecodedSourcePayload bg_payload;
  bool have_bg_payload = false;
  if (!_bg_source_queued.empty()) {
    const auto wait_t0 = std::chrono::steady_clock::now();
    std::unique_lock lock(_bg_mutex);
    const auto state = _bg_source_queued[source_index];
    if (state == 3u && _bg_ready_payloads[source_index].has_value()) {
      bg_payload = std::move(*_bg_ready_payloads[source_index]);
      _bg_ready_payloads[source_index].reset();
      _bg_source_queued[source_index] = 0u;
      have_bg_payload = true;
    } else if (state == 1u) {
      const auto it = std::find(_bg_pending_queue.begin(),
                                _bg_pending_queue.end(), source_index);
      if (it != _bg_pending_queue.end()) {
        _bg_pending_queue.erase(it);
      }
      _bg_source_queued[source_index] = 0u;
      need_sync_decode = true;
    } else if (state == 2u) {
      _bg_cv.wait(lock, [&] {
        return _bg_stop || _bg_source_queued[source_index] != 2u;
      });
      if (_bg_source_queued[source_index] == 3u &&
          _bg_ready_payloads[source_index].has_value()) {
        bg_payload = std::move(*_bg_ready_payloads[source_index]);
        _bg_ready_payloads[source_index].reset();
        _bg_source_queued[source_index] = 0u;
        have_bg_payload = true;
      } else {
        _bg_source_queued[source_index] = 0u;
        need_sync_decode = true;
      }
    } else {
      need_sync_decode = true;
    }
    if (have_bg_payload) {
      const auto wait_t1 = std::chrono::steady_clock::now();
      _stats.decode_ms +=
          std::chrono::duration<double, std::milli>(wait_t1 - wait_t0).count();
    }
  } else {
    need_sync_decode = true;
  }
  if (have_bg_payload) {
    apply_decoded_source_payload(src, std::move(bg_payload));
    return;
  }
  if (need_sync_decode) {
    const std::array<std::uint32_t, 1u> single{source_index};
    const std::array<std::uint32_t, 1u> levels{mip};
    decode_sources_batch(single, levels);
  }
}

void VirtualTextureCache::Impl::trim_host_decoded_cache(
    std::uint32_t protect_source_index) noexcept {
  const std::array<std::uint32_t, 1u> single{protect_source_index};
  trim_host_decoded_cache(std::span<const std::uint32_t>{single});
}

void VirtualTextureCache::Impl::trim_host_decoded_cache(
    std::span<const std::uint32_t> protected_sources,
    std::uint64_t incoming_bytes) noexcept {
  const auto limit = _options.host_decoded_cache_budget_bytes;
  if (limit == 0ull) {
    return;
  }
  const auto budget = limit - std::min(limit, incoming_bytes);
  if (_native_pages) {
    _native_pages->shrink_to(budget - std::min(budget, _host_decoded_bytes));
  }
  // Prefer evicting level zero. Under additional pressure drop the largest
  // remaining level class first (e.g. a 2048-wide mip 1), LRU within each
  // class. A retained level is always the original, already filtered image.
  while (_host_decoded_bytes > budget) {
    SourceImageEntry *victim = nullptr;
    unsigned best = 0u;
    for (auto &s : _sources) {
      if (!s.decoded_bytes() || s.is_ptex ||
          (s.encoded_data.empty() && s.source_path.empty())) continue;
      const auto index = static_cast<std::uint32_t>(&s - _sources.data());
      if (std::find(protected_sources.begin(), protected_sources.end(), index) !=
          protected_sources.end()) continue;
      const unsigned rank = s.min_resident_mip == 0u
          ? std::numeric_limits<unsigned>::max()
          : std::bit_width(vt_mip_extent(std::max(s.width, s.height), s.min_resident_mip));
      if (!victim || rank > best || (rank == best && s.last_use_seq < victim->last_use_seq)) {
        victim = &s;
        best = rank;
      }
    }
    if (!victim) break;
    auto &v = *victim;
    if (v.min_resident_mip == 0u) {
      std::vector<std::uint8_t>{}.swap(v.unorm8_pixels);
      std::vector<float>{}.swap(v.float_pixels);
      _host_decoded_bytes -= v.base_decoded_bytes;
      v.base_decoded_bytes = 0u;
      ++_stats.host_decode_evictions;
    } else {
      const auto idx = v.min_resident_mip - 1u;
      auto release_level = [idx](auto &mips) {
        auto &pixels = mips[idx].rgba;
        const auto bytes = pixels.size() * sizeof(pixels[0]);
        std::remove_reference_t<decltype(pixels)>{}.swap(pixels);
        return bytes;
      };
      const auto bytes = v.unorm8_mips.empty() ? release_level(v.float4_mips)
                                                : release_level(v.unorm8_mips);
      v.tail_mips_bytes -= bytes;
      _host_decoded_bytes -= bytes;
      ++_stats.host_tail_evictions;
    }
    if (v.tail_mips_bytes) {
      ++v.min_resident_mip;
    } else {
      v.min_resident_mip = vt_max_mip_levels;
      std::vector<VtUnorm8MipLevel>{}.swap(v.unorm8_mips);
      std::vector<VtFloat4MipLevel>{}.swap(v.float4_mips);
    }
  }
}

std::uint64_t
VirtualTextureCache::Impl::estimated_eager_direct_bytes() const noexcept {
  if (_eager_fallback_uploaded) {
    return 0ull;
  }
  std::uint64_t direct_2d_bytes = 0ull;
  for (const auto &src : _sources) {
    if (src.load_failed || src.force_direct || src.is_ptex) {
      continue;
    }
    const std::uint32_t raw_w =
        src.width != 0u ? src.width : src.probed_info.width;
    const std::uint32_t raw_h =
        src.height != 0u ? src.height : src.probed_info.height;
    const auto [w, h] =
        compute_texture_limit_extent(raw_w, raw_h, src.texture_limit);
    const std::uint64_t bpp =
        (src.storage == io::DecodedImageStorage::unorm8) ? 4ull : 16ull;
    const std::uint64_t tex_bytes =
        static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h) * bpp;
    direct_2d_bytes = saturating_add_u64(direct_2d_bytes, tex_bytes);
  }
  std::uint64_t ptex_bytes = 0ull;
  if (_has_ptex_images) {
    for (const auto &pm : _pages) {
      if (pm.is_ptex) {
        ptex_bytes = saturating_add_u64(
            ptex_bytes,
            static_cast<std::uint64_t>(
                vt_tile_format_bytes(_physical_tile_size, pm.format)));
      }
    }
  }
  const std::uint64_t estimated = saturating_add_u64(direct_2d_bytes, ptex_bytes);
  return std::max(_stats.full_residency_bytes, estimated);
}

void VirtualTextureCache::Impl::ensure_eager_direct_textures_uploaded(
    SceneData &scene) {
  if (_eager_fallback_uploaded || _sources.empty() || !scene.shader_runtime) {
    _eager_fallback_uploaded = true;
    return;
  }
  auto stream = scene.device.create_stream();
  bool uploaded_any = false;
  std::uint32_t last_decoded_src = 0u;
  const auto &handles = scene.shader_runtime->compilation.images;
  const auto &bindings = scene.shader_runtime->image_bindings;

  if (_has_ptex_images && !scene.direct_ptex_store && scene.shader_runtime) {
    std::vector<VtProbedSceneImage> ptex_probed;
    ptex_probed.reserve(_sources.size());
    for (const auto &s : _sources) {
      if (!s.is_ptex) {
        continue;
      }
      ptex_probed.push_back(VtProbedSceneImage{
          .id = s.id,
          .name = s.name,
          .alpha_type = s.alpha_type,
          .color_space = s.color_space,
          .load_failed = s.load_failed,
          .force_direct = s.force_direct,
          .texture_limit = s.texture_limit,
          .probed = s.probed_info,
          .source_path = s.source_path,
          .is_ptex = true});
    }
    std::vector<std::string> ptex_diags;
    scene.direct_ptex_store = DirectPtexStore::create(
        scene.device, stream, ptex_probed,
        scene.shader_runtime->compilation.images,
        scene.shader_runtime->image_bindings,
        _options.mip_mode, _physical_tile_size, ptex_diags,
        _options.ptex_max_anisotropy);
    for (const auto &msg : ptex_diags) {
      LUISA_WARNING("{}", msg);
    }
    if (!ptex_diags.empty()) {
      record_fatal_error(ptex_diags.front());
    }
  }

  if (_options.host_decoded_cache_budget_bytes == 0ull) {
    std::vector<std::uint32_t> pending_sources;
    for (std::uint32_t idx = 0u; idx < _sources.size(); ++idx) {
      const auto &src = _sources[idx];
      if (!src.load_failed && !src.force_direct && !src.has_mip() && !src.is_ptex) {
        pending_sources.push_back(idx);
      }
    }
    decode_sources_batch(pending_sources);
  }

  const bool use_mips =
      texture_mip_mode_uses_mipmaps(_options.mip_mode) ||
      texture_mip_mode_uses_mipmaps(scene.direct_texture_mip_mode);
  const std::size_t mip_desc_count = std::max<std::size_t>(handles.size(), 1u);
  std::vector<luisa::uint4> mip_descs(
      mip_desc_count, luisa::make_uint4(1u, 1u, 1u, 0u));
  if (use_mips) {
    if (scene.direct_image_mip_descs &&
        scene.direct_image_mip_descs.size() >= mip_desc_count) {
      stream << scene.direct_image_mip_descs.view(0u, mip_desc_count)
                    .copy_to(mip_descs.data())
             << synchronize();
    } else {
      scene.direct_image_mip_descs =
          scene.device.create_buffer<luisa::uint4>(mip_desc_count);
    }
  }
  std::vector<std::vector<VtUnorm8MipLevel>> extra_unorm8_mips;
  std::vector<std::vector<VtFloat4MipLevel>> extra_float4_mips;

  for (std::uint32_t idx = 0u; idx < _sources.size(); ++idx) {
    auto &src = _sources[idx];
    if (src.load_failed || src.force_direct || src.is_ptex) {
      continue;
    }
    decode_source_on_demand(idx);
    last_decoded_src = idx;
    if (src.load_failed || src.width == 0u || src.height == 0u) {
      continue;
    }
    const bool is_unorm8 =
        (src.storage == io::DecodedImageStorage::unorm8) &&
        !src.unorm8_pixels.empty();
    const bool is_float32 =
        (src.storage == io::DecodedImageStorage::float32) &&
        !src.float_pixels.empty();
    if (!is_unorm8 && !is_float32) {
      continue;
    }
    const auto storage = !is_unorm8 ? PixelStorage::FLOAT4 :
        src.color_space == scene::ImageColorSpace::srgb_linear_filter
            ? PixelStorage::BYTE4_SRGB : PixelStorage::BYTE4;
    const std::vector<VtUnorm8MipLevel> *unorm8_mips = nullptr;
    const std::vector<VtFloat4MipLevel> *float4_mips = nullptr;
    std::uint32_t mip_levels = 1u;
    if (use_mips) {
      if (is_unorm8) {
        if (!src.unorm8_mips.empty()) {
          unorm8_mips = &src.unorm8_mips;
        } else if (src.width > 1u || src.height > 1u) {
          extra_unorm8_mips.push_back(vt_build_unorm8_tail_mips(
              src.unorm8_pixels, src.width, src.height,
              src.color_space == scene::ImageColorSpace::srgb ||
                  src.color_space ==
                      scene::ImageColorSpace::srgb_linear_filter));
          unorm8_mips = &extra_unorm8_mips.back();
        }
        if (unorm8_mips != nullptr) {
          mip_levels = static_cast<std::uint32_t>(1u + unorm8_mips->size());
        }
      } else {
        if (!src.float4_mips.empty()) {
          float4_mips = &src.float4_mips;
        } else if (src.width > 1u || src.height > 1u) {
          extra_float4_mips.push_back(vt_build_float4_tail_mips(
              src.float_pixels, src.width, src.height));
          float4_mips = &extra_float4_mips.back();
        }
        if (float4_mips != nullptr) {
          mip_levels = static_cast<std::uint32_t>(1u + float4_mips->size());
        }
      }
    }
    auto &resource = scene.images.emplace_back(
        scene.device.create_image<float>(
            storage, src.width, src.height, mip_levels));
    if (is_unorm8) {
      stream << resource.view(0u).copy_from(src.unorm8_pixels.data());
      if (unorm8_mips != nullptr) {
        for (std::size_t m = 0u; m < unorm8_mips->size(); ++m) {
          stream << resource.view(static_cast<std::uint32_t>(m + 1u))
                        .copy_from((*unorm8_mips)[m].rgba.data());
        }
      }
    } else {
      stream << resource.view(0u).copy_from(src.float_pixels.data());
      if (float4_mips != nullptr) {
        for (std::size_t m = 0u; m < float4_mips->size(); ++m) {
          stream << resource.view(static_cast<std::uint32_t>(m + 1u))
                        .copy_from((*float4_mips)[m].rgba.data());
        }
      }
    }
    scene.texture_heap.emplace_on_update(
        static_cast<std::uint32_t>(src.id.value), resource,
        Sampler::linear_point_repeat());
    for (std::size_t h_idx = 0u; h_idx < handles.size(); ++h_idx) {
      const auto &handle = handles[h_idx];
      if (!handle.nishita && handle.resource_id == src.id.value &&
          h_idx < bindings.size()) {
        scene.texture_heap.emplace_on_update(
            bindings[h_idx].texture_slot, resource,
            texture_sampler(handle.interpolation, handle.extension));
        if (use_mips) {
          mip_descs[h_idx] = luisa::make_uint4(
              std::max(src.width, 1u), std::max(src.height, 1u),
              std::max(mip_levels, 1u), bindings[h_idx].sampler);
        }
      }
    }
    uploaded_any = true;
  }

  if (uploaded_any) {
    if (use_mips && scene.direct_image_mip_descs &&
        scene.direct_image_mip_descs.size() >= mip_desc_count) {
      stream << scene.direct_image_mip_descs.view(0u, mip_desc_count)
                    .copy_from(mip_descs.data());
    }
    stream << scene.texture_heap.update();
  }
  stream << synchronize();
  if (uploaded_any) {
    trim_host_decoded_cache(last_decoded_src);
  }
  _eager_fallback_uploaded = true;
}

void WorldTextureUpload::enqueue(ImageView<float> level, const void *pixels) {
  const auto bytes = level.size_bytes();
  if (_pending && bytes > _limit - _pending) {
    _stream << synchronize();
    _pending = 0u;
  }
  if (bytes <= _limit) {
    _stream << level.copy_from(pixels);
    _pending += bytes;
    return;
  }

  // An ordinary image upload stages the entire mip, including for a paged
  // environment. The temporary binding is uncompressed RGBA8 or RGBA32F.
  const auto extent = level.size();
  const auto row_bytes = bytes / extent.y;
  LUISA_ASSERT(row_bytes && row_bytes <= _limit && row_bytes % sizeof(luisa::uint) == 0u,
               "Invalid temporary image upload row size {}.", row_bytes);
  const auto rows = static_cast<unsigned>(_limit / row_bytes);
  auto stripe = _device.create_buffer<luisa::uint>(rows * row_bytes / sizeof(luisa::uint));
  for (auto y = 0u; y < extent.y;) {
    const auto count = std::min(rows, extent.y - y);
    const auto words = count * row_bytes / sizeof(luisa::uint);
    const auto *begin = static_cast<const std::byte *>(pixels) + y * row_bytes;
    _stream << stripe.view(0u, words).copy_from(begin)
            << luisa::make_unique<BufferToTextureCopyCommand>(
                   stripe.handle(), 0u, level.handle(), level.storage(), level.level(),
                   luisa::uint3{extent.x, count, 1u}, luisa::uint3{0u, y, 0u})
            << synchronize();
    y += count;
  }
}

void VirtualTextureCache::Impl::populate_temporary_direct_textures(
    SceneData &scene,
    Stream &stream,
    const std::set<scene::ImageId> &image_ids,
    std::vector<Image<float>> &temp_images,
    std::vector<std::uint32_t> &rebound_slots) {
  if (image_ids.empty() || !scene.shader_runtime) {
    return;
  }
  const auto &handles = scene.shader_runtime->compilation.images;
  const auto &bindings = scene.shader_runtime->image_bindings;
  bool updated = false;
  std::uint32_t last_src = 0u;
  WorldTextureUpload upload{scene.device, stream};

  for (const auto image_id : image_ids) {
    const auto it = _id_to_source.find(image_id.value);
    if (it == _id_to_source.end()) {
      continue;
    }
    const auto src_idx = it->second;
    auto &src = _sources[src_idx];
    if (src.load_failed || src.force_direct || src.is_ptex) {
      continue;
    }
    decode_source_on_demand(src_idx);
    last_src = src_idx;
    if (src.load_failed || src.width == 0u || src.height == 0u) {
      continue;
    }
    const bool is_unorm8 =
        (src.storage == io::DecodedImageStorage::unorm8) &&
        !src.unorm8_pixels.empty();
    const bool is_float32 =
        (src.storage == io::DecodedImageStorage::float32) &&
        !src.float_pixels.empty();
    if (!is_unorm8 && !is_float32) {
      continue;
    }
    const auto storage = !is_unorm8 ? PixelStorage::FLOAT4 :
        src.color_space == scene::ImageColorSpace::srgb_linear_filter
            ? PixelStorage::BYTE4_SRGB : PixelStorage::BYTE4;
    const std::uint32_t mip_levels =
        is_unorm8
            ? static_cast<std::uint32_t>(1u + src.unorm8_mips.size())
            : static_cast<std::uint32_t>(1u + src.float4_mips.size());
    auto &resource = temp_images.emplace_back(
        scene.device.create_image<float>(
            storage, src.width, src.height, mip_levels));
    if (is_unorm8) {
      upload.enqueue(resource.view(0u), src.unorm8_pixels.data());
      for (std::size_t m = 0u; m < src.unorm8_mips.size(); ++m) {
        upload.enqueue(resource.view(static_cast<std::uint32_t>(m + 1u)), src.unorm8_mips[m].rgba.data());
      }
    } else {
      upload.enqueue(resource.view(0u), src.float_pixels.data());
      for (std::size_t m = 0u; m < src.float4_mips.size(); ++m) {
        upload.enqueue(resource.view(static_cast<std::uint32_t>(m + 1u)), src.float4_mips[m].rgba.data());
      }
    }
    const auto primary_slot = static_cast<std::uint32_t>(image_id.value);
    scene.texture_heap.emplace_on_update(primary_slot, resource,
                                         Sampler::linear_point_repeat());
    rebound_slots.push_back(primary_slot);
    for (std::size_t h_idx = 0u; h_idx < handles.size(); ++h_idx) {
      const auto &handle = handles[h_idx];
      if (!handle.nishita && handle.resource_id == image_id.value &&
          h_idx < bindings.size()) {
        const auto slot = bindings[h_idx].texture_slot;
        scene.texture_heap.emplace_on_update(
            slot, resource,
            texture_sampler(handle.interpolation, handle.extension));
        rebound_slots.push_back(slot);
      }
    }
    updated = true;
  }

  if (updated) {
    stream << scene.texture_heap.update() << synchronize();
    trim_host_decoded_cache(last_src);
  }
}


std::uint64_t VirtualTextureCache::estimated_eager_direct_bytes() const noexcept {
  return _impl->estimated_eager_direct_bytes();
}

void VirtualTextureCache::ensure_eager_direct_textures_uploaded(SceneData &scene) {
  _impl->ensure_eager_direct_textures_uploaded(scene);
}
bool VirtualTextureCache::Impl::pack_all_regular_pages(
    std::span<const std::uint32_t> demand_filter,
    bool expand_touched_sources) {
  if (!_native_pages || !_options.pack_regular_images) {
    LUISA_WARNING("VT pack-only: demand pack not enabled (pass --vt-pack <file>).");
    return false;
  }
  const auto regular_page = [&](std::uint32_t pid) noexcept {
    const auto &pm = _pages[pid];
    const auto &src = _sources[pm.source_index];
    return !pm.is_ptex && !native_page_source(src) &&
           !src.can_copy_blocks(pm.extension) && !src.load_failed;
  };
  const auto page_has_range = [&](std::uint32_t pid) noexcept {
    const auto &pool = _pools[_pages[pid].pool_index].config;
    return pool.has_native_ranges && vt_native_has_range(_page_prepack_keys[pid]);
  };
  const auto regular_key = [&](std::uint32_t pid) noexcept {
    auto key = _page_prepack_keys[pid];
    key.image.compression |= 0x40u;
    key.image.source.content_hash_hi ^=
        static_cast<std::uint64_t>(_options.compression_quality) * 0x9e3779b97f4a7c15ull;
    return key;
  };
  const auto record_bytes_for = [&](std::uint32_t pid) noexcept -> std::size_t {
    const auto &pool = _pools[_pages[pid].pool_index].config;
    return static_cast<std::size_t>(pool.tile_bytes) +
           (page_has_range(pid) ? vt_range_bytes : 0u);
  };

  std::vector<std::vector<std::uint32_t>> pages_by_source(_sources.size());
  std::uint64_t total_regular = 0u;
  std::uint64_t skipped_indexed = 0u;
  std::uint64_t pending_pages = 0u;
  const bool use_filter = demand_filter.size() == _pages.size();
  std::vector<std::uint8_t> selected_pages;
  if (use_filter) {
    selected_pages.assign(_pages.size(), 0u);
    std::vector<std::uint8_t> touched_src(_sources.size(), 0u);
    std::uint64_t exact_count = 0u;
    std::uint64_t touched_src_count = 0u;
    for (std::uint32_t pid = 0u; pid < static_cast<std::uint32_t>(_pages.size()); ++pid) {
      if (demand_filter[pid] == 0u || !regular_page(pid)) continue;
      selected_pages[pid] = 1u;
      ++exact_count;
      const auto si = _pages[pid].source_index;
      if (!touched_src[si]) { touched_src[si] = 1u; ++touched_src_count; }
    }
    if (expand_touched_sources && touched_src_count > 0u) {
      std::uint64_t expanded_count = 0u;
      for (std::uint32_t pid = 0u; pid < static_cast<std::uint32_t>(_pages.size()); ++pid) {
        if (regular_page(pid) && touched_src[_pages[pid].source_index]) ++expanded_count;
      }
      constexpr std::uint64_t max_expand_pages = 5500000ull;
      if (expanded_count <= max_expand_pages) {
        for (std::uint32_t pid = 0u; pid < static_cast<std::uint32_t>(_pages.size()); ++pid) {
          if (regular_page(pid) && touched_src[_pages[pid].source_index]) selected_pages[pid] = 1u;
        }
        LUISA_INFO("VT pack-only expanded {} demanded pages across {} touched sources -> {} whole-source pages.",
                   exact_count, touched_src_count, expanded_count);
      } else {
        // Dilate demanded tiles by +-2 tile neighborhood so jittered/anisotropic
        // rays hit cached neighbors while staying comfortably within disk budget.
        const bool pack_mips = texture_mip_mode_uses_mipmaps(_options.mip_mode);
        std::vector<std::uint8_t> dilated = selected_pages;
        std::uint64_t dilated_count = exact_count;
        std::uint64_t parent_mip_added = 0u;
        std::uint64_t coarse_tail_added = 0u;
        for (std::uint32_t pid = 0u; pid < static_cast<std::uint32_t>(_pages.size()); ++pid) {
          if (!selected_pages[pid]) continue;
          const auto &pm = _pages[pid];
          const std::int32_t tx0 = static_cast<std::int32_t>(pm.tile_x);
          const std::int32_t ty0 = static_cast<std::int32_t>(pm.tile_y);
          const std::int32_t nx = static_cast<std::int32_t>(pm.tiles_x);
          const std::int32_t ny = static_cast<std::int32_t>(pm.tiles_y);
          const std::uint32_t base = pid - (pm.tile_y * pm.tiles_x + pm.tile_x);
          for (std::int32_t dy = -2; dy <= 2; ++dy) {
            const std::int32_t ty = ty0 + dy;
            if (ty < 0 || ty >= ny) continue;
            for (std::int32_t dx = -2; dx <= 2; ++dx) {
              const std::int32_t tx = tx0 + dx;
              if (tx < 0 || tx >= nx) continue;
              const std::uint32_t npid = base + static_cast<std::uint32_t>(ty) * pm.tiles_x + static_cast<std::uint32_t>(tx);
              if (npid < _pages.size() && !dilated[npid] && regular_page(npid)) {
                dilated[npid] = 1u;
                ++dilated_count;
              }
            }
          }
          if (pack_mips) {
            // Include +-1 neighborhood in the parent mip level (mip + 1) for trilinear filtering.
            const std::uint32_t next_base = base + pm.tiles_x * pm.tiles_y;
            if (next_base < _pages.size()) {
              const auto &nm = _pages[next_base];
              if (nm.source_index == pm.source_index && nm.extension == pm.extension &&
                  nm.mip_level == pm.mip_level + 1u) {
                const std::int32_t pnx = static_cast<std::int32_t>(nm.tiles_x);
                const std::int32_t pny = static_cast<std::int32_t>(nm.tiles_y);
                const std::int32_t ptx0 = std::clamp(tx0 / 2, 0, pnx - 1);
                const std::int32_t pty0 = std::clamp(ty0 / 2, 0, pny - 1);
                for (std::int32_t dy = -1; dy <= 1; ++dy) {
                  const std::int32_t ty = pty0 + dy;
                  if (ty < 0 || ty >= pny) continue;
                  for (std::int32_t dx = -1; dx <= 1; ++dx) {
                    const std::int32_t tx = ptx0 + dx;
                    if (tx < 0 || tx >= pnx) continue;
                    const std::uint32_t ppid = next_base + static_cast<std::uint32_t>(ty) * nm.tiles_x + static_cast<std::uint32_t>(tx);
                    if (ppid < _pages.size() && !dilated[ppid] && regular_page(ppid)) {
                      dilated[ppid] = 1u;
                      ++dilated_count;
                      ++parent_mip_added;
                    }
                  }
                }
              }
            }
          }
        }
        if (pack_mips) {
          // Include coarse mip tails (<= 81 tiles per mip, e.g. 512x512 and smaller)
          // across all regular sources so deep indirect bounces avoid cold full-image decodes.
          constexpr std::uint32_t kCoarseTailMaxTiles = 81u;
          constexpr std::uint64_t kCoarseTailGlobalCap = 1500000ull;
          std::uint64_t all_coarse_candidates = 0u;
          for (std::uint32_t pid = 0u; pid < static_cast<std::uint32_t>(_pages.size()); ++pid) {
            if (dilated[pid] || !regular_page(pid)) continue;
            const auto &pm = _pages[pid];
            if (static_cast<std::uint64_t>(pm.tiles_x) * pm.tiles_y <= kCoarseTailMaxTiles) {
              ++all_coarse_candidates;
            }
          }
          const bool include_untouched_tails = all_coarse_candidates <= kCoarseTailGlobalCap;
          for (std::uint32_t pid = 0u; pid < static_cast<std::uint32_t>(_pages.size()); ++pid) {
            if (dilated[pid] || !regular_page(pid)) continue;
            const auto &pm = _pages[pid];
            if (!include_untouched_tails && !touched_src[pm.source_index]) continue;
            if (static_cast<std::uint64_t>(pm.tiles_x) * pm.tiles_y <= kCoarseTailMaxTiles) {
              dilated[pid] = 1u;
              ++dilated_count;
              ++coarse_tail_added;
            }
          }
        }
        selected_pages = std::move(dilated);
        LUISA_INFO("VT pack-only whole-source expansion ({} pages across {} sources) exceeded cap {}; "
                   "dilated {} demanded pages with +-2 halo (+{} parent_mip, +{} coarse_tail) -> {} pages.",
                   expanded_count, touched_src_count, max_expand_pages, exact_count,
                   parent_mip_added, coarse_tail_added, dilated_count);
      }
    }
  }
  const bool can_read = _native_pages->indexed() > 0u;
  for (std::uint32_t pid = 0u; pid < static_cast<std::uint32_t>(_pages.size()); ++pid) {
    if (use_filter && !selected_pages[pid]) continue;
    if (!regular_page(pid)) continue;
    ++total_regular;
    const auto rec_bytes = record_bytes_for(pid);
    if (can_read && _native_pages->has_record(regular_key(pid), rec_bytes)) {
      ++skipped_indexed;
      continue;
    }
    pages_by_source[_pages[pid].source_index].push_back(pid);
    ++pending_pages;
  }

  std::vector<std::uint32_t> work_sources;
  work_sources.reserve(_sources.size());
  for (std::uint32_t s = 0u; s < static_cast<std::uint32_t>(_sources.size()); ++s) {
    if (!pages_by_source[s].empty()) work_sources.push_back(s);
  }
  if (work_sources.empty()) {
    LUISA_INFO("VT pack-only: all {} regular pages already indexed (skipped={}).",
               total_regular, skipped_indexed);
    return true;
  }
  if (!_native_pages->writing()) {
    record_fatal_error(
        "VT pack-only: demand pack is not writable (check disk space and --vt-exr-pack-mb).");
    return false;
  }

  const auto hw = static_cast<std::size_t>(std::thread::hardware_concurrency());
  const std::size_t workers = std::clamp<std::size_t>(hw == 0u ? 1u : hw, 1u, 128u);
  const std::size_t wave_sources_cap = std::clamp<std::size_t>(workers / 4u, 4u, 24u);
  const bool build_mips = texture_mip_mode_uses_mipmaps(_options.mip_mode);
  const auto t_start = std::chrono::steady_clock::now();

  LUISA_INFO("VT pack-only: sources={} pending_pages={} skipped_indexed={} total_regular={} "
             "workers={} wave_sources={}.",
             work_sources.size(), pending_pages, skipped_indexed, total_regular,
             workers, wave_sources_cap);

  auto payload_mip_view = [](const DecodedSourcePayload &p, std::uint32_t mip_level) noexcept
      -> SourceMipView {
    if (!p.ok) return {};
    if (mip_level == 0u) {
      return {.unorm8_pixels = p.unorm8_pixels.empty() ? nullptr : p.unorm8_pixels.data(),
              .float_pixels = p.float_pixels.empty() ? nullptr : p.float_pixels.data(),
              .width = p.width,
              .height = p.height};
    }
    const std::size_t idx = static_cast<std::size_t>(mip_level) - 1u;
    if (!p.unorm8_mips.empty() && idx < p.unorm8_mips.size()) {
      const auto &m = p.unorm8_mips[idx];
      return {.unorm8_pixels = m.rgba.data(), .float_pixels = nullptr,
              .width = m.width, .height = m.height};
    }
    if (!p.float4_mips.empty() && idx < p.float4_mips.size()) {
      const auto &m = p.float4_mips[idx];
      return {.unorm8_pixels = nullptr, .float_pixels = m.rgba.data(),
              .width = m.width, .height = m.height};
    }
    return {};
  };

  struct WavePage {
    std::uint32_t page_id{};
    std::uint32_t local_src{};
    std::size_t offset{};
    std::size_t bytes{};
    bool has_range{};
  };

  std::uint64_t written_pages = 0u;
  std::uint64_t written_bytes = 0u;
  std::uint64_t failed_sources = 0u;
  bool disk_full = false;

  for (std::size_t w_begin = 0u; w_begin < work_sources.size() && !disk_full;) {
    const std::size_t w_end = std::min(work_sources.size(), w_begin + wave_sources_cap);
    const std::size_t w_count = w_end - w_begin;

    // 1. Decode this wave's sources in parallel (bounded host RAM footprint).
    std::vector<DecodedSourcePayload> payloads(w_count);
    {
      std::atomic<std::size_t> next_src{0u};
      const std::size_t dec_threads = std::min(w_count, workers);
      auto decode_worker = [&]() {
        while (true) {
          const std::size_t i = next_src.fetch_add(1u, std::memory_order_relaxed);
          if (i >= w_count) break;
          payloads[i] = decode_source_payload(_sources[work_sources[w_begin + i]], build_mips, 0u);
        }
      };
      if (dec_threads <= 1u) {
        decode_worker();
      } else {
        std::vector<std::thread> ts;
        ts.reserve(dec_threads - 1u);
        for (std::size_t t = 1u; t < dec_threads; ++t) ts.emplace_back(decode_worker);
        decode_worker();
        for (auto &th : ts) th.join();
      }
    }

    // 2. Flatten all pending pages in this wave into a contiguous record buffer.
    std::vector<WavePage> wave_pages;
    std::size_t total_wave_bytes = 0u;
    for (std::size_t i = 0u; i < w_count; ++i) {
      if (!payloads[i].ok) {
        ++failed_sources;
        const auto &src = _sources[work_sources[w_begin + i]];
        record_fatal_error("VT pack-only decode failed for '" +
                           (src.source_path.empty() ? src.name : src.source_path) + "'");
        continue;
      }
      for (const std::uint32_t pid : pages_by_source[work_sources[w_begin + i]]) {
        const std::size_t rb = record_bytes_for(pid);
        wave_pages.push_back(WavePage{
            .page_id = pid,
            .local_src = static_cast<std::uint32_t>(i),
            .offset = total_wave_bytes,
            .bytes = rb,
            .has_range = page_has_range(pid)});
        total_wave_bytes += rb;
      }
    }

    // 3. Encode all pages in this wave across all available CPU cores.
    std::vector<std::uint8_t> wave_buf(total_wave_bytes);
    std::vector<std::uint8_t> wave_ok(wave_pages.size(), 0u);
    if (!wave_pages.empty()) {
      std::atomic<std::size_t> next_page{0u};
      const std::size_t enc_threads = std::min(wave_pages.size(), workers);
      auto encode_worker = [&]() {
        thread_local std::array<luisa::float4, 128u * 128u> tmp_f4;
        const std::size_t f4_count =
            static_cast<std::size_t>(_physical_tile_size) * _physical_tile_size;
        while (true) {
          const std::size_t base = next_page.fetch_add(16u, std::memory_order_relaxed);
          if (base >= wave_pages.size()) break;
          const std::size_t stop = std::min(wave_pages.size(), base + 16u);
          for (std::size_t idx = base; idx < stop; ++idx) {
            const auto &wp = wave_pages[idx];
            const auto &pm = _pages[wp.page_id];
            const auto &pool = _pools[pm.pool_index].config;
            const auto mv = payload_mip_view(payloads[wp.local_src], pm.mip_level);
            if (mv.unorm8_pixels == nullptr && mv.float_pixels == nullptr) continue;
            const std::span<std::uint8_t> dst{wave_buf.data() + wp.offset, wp.bytes};
            if (wp.has_range) {
              if (mv.float_pixels == nullptr) continue;
              vt_pack_float4_tile(
                  mv.float_pixels, mv.width, mv.height, pm.tile_x, pm.tile_y,
                  pm.extension, _physical_tile_size, _logical_tile_size, _tile_border,
                  std::span<luisa::float4>{tmp_f4.data(), f4_count});
              wave_ok[idx] = vt_encode_native_page(
                  std::span<const float>{reinterpret_cast<const float *>(tmp_f4.data()), f4_count * 4u},
                  _physical_tile_size, pool.format, dst, /*adaptive=*/true) ? 1u : 0u;
            } else {
              vt_pack_tile_formatted(
                  mv.unorm8_pixels, mv.float_pixels, mv.width, mv.height,
                  pm.tile_x, pm.tile_y, pm.extension, _physical_tile_size,
                  _logical_tile_size, _tile_border, pool.format, dst);
              wave_ok[idx] = 1u;
            }
          }
        }
      };
      if (enc_threads <= 1u) {
        encode_worker();
      } else {
        std::vector<std::thread> ts;
        ts.reserve(enc_threads - 1u);
        for (std::size_t t = 1u; t < enc_threads; ++t) ts.emplace_back(encode_worker);
        encode_worker();
        for (auto &th : ts) th.join();
      }
    }

    // 4. Sequentially append encoded pages to the demand pack.
    for (std::size_t idx = 0u; idx < wave_pages.size(); ++idx) {
      const auto &wp = wave_pages[idx];
      if (!wave_ok[idx]) {
        const auto &src = _sources[_pages[wp.page_id].source_index];
        record_fatal_error("VT pack-only encode failed for '" +
                           (src.source_path.empty() ? src.name : src.source_path) + "'");
        continue;
      }
      const auto key = regular_key(wp.page_id);
      const std::span<const std::uint8_t> rec{wave_buf.data() + wp.offset, wp.bytes};
      const auto before = _native_pages->disk_writes;
      _native_pages->put(wp.page_id, key, rec, /*use_ram=*/false);
      if (_native_pages->disk_writes > before) {
        ++written_pages;
        written_bytes += wp.bytes;
      } else if (key.image.source.encoded_byte_size != 0u &&
                 !_native_pages->has_record(key, wp.bytes)) {
        record_fatal_error(
            "VT pack-only reached demand pack disk limit (increase --vt-exr-pack-mb or free disk).");
        disk_full = true;
        break;
      }
    }

    // Drop decoded payloads before the next wave to keep host RSS bounded.
    payloads.clear();
    payloads.shrink_to_fit();

    w_begin = w_end;
    const double elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    const double rate = elapsed_s > 0.0 ? static_cast<double>(written_pages) / elapsed_s : 0.0;
    LUISA_INFO("VT pack-only progress: sources={}/{} pages={}/{} written_mib={:.1f} "
               "elapsed={:.1f}s rate={:.0f} tiles/s",
               w_begin, work_sources.size(), written_pages, pending_pages,
               static_cast<double>(written_bytes) / (1024.0 * 1024.0),
               elapsed_s, rate);
  }

  _stats.regular_pack_writes += written_pages;
  if (_native_pages->writing() && _native_pages->disk_writes > 0u && !has_fatal_error()) {
    if (!_native_pages->publish()) {
      record_fatal_error("VT pack-only: failed to publish demand pack.");
      return false;
    }
  }
  const double total_s = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - t_start).count();
  LUISA_INFO("VT pack-only done: written_pages={} skipped_indexed={} written_mib={:.1f} "
             "failed_sources={} total_s={:.1f}s.",
             written_pages, skipped_indexed,
             static_cast<double>(written_bytes) / (1024.0 * 1024.0),
             failed_sources, total_s);
  return !has_fatal_error();
}

bool VirtualTextureCache::pack_all_regular_pages(
    std::span<const std::uint32_t> demand_filter,
    bool expand_touched_sources) {
  return _impl ? _impl->pack_all_regular_pages(demand_filter, expand_touched_sources) : false;
}

std::uint32_t VirtualTextureCache::preflight_stride() const noexcept {
  return _impl ? _impl->preflight_stride() : 2u;
}

std::uint32_t VirtualTextureCache::preflight_bounces() const noexcept {
  return _impl ? _impl->preflight_bounces() : 1u;
}

void VirtualTextureCache::populate_temporary_direct_textures(
    SceneData &scene,
    Stream &stream,
    const std::set<scene::ImageId> &image_ids,
    std::vector<Image<float>> &temp_images,
    std::vector<std::uint32_t> &rebound_slots) {
  _impl->populate_temporary_direct_textures(
      scene, stream, image_ids, temp_images, rebound_slots);
}

} // namespace psycles::render::detail
