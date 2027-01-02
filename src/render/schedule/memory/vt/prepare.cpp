#include <psycles/platform/cost_model.h>
#include <psycles/platform/device_execution.h>
#include "cache.h"
#include "../cache_queue_trace.h"
#include "cache_detail.h"
#include "residency.h"
#include "../ooc/accel_cache.h"
#include "preparation.h"

#include "../../../shaders/context/texture_sampling.h"
#include "../../../world/image_decode.h"
#include "../../../shaders/context/shader_identity.h"
#include "../../../world/scene_data.h"
#include "cache_bc.h"

#include <psycles/core/parallel.h>
#include <luisa/runtime/rhi/device_memory_info.h>
#include <psycles/io/image_path.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#include <PtexHalf.h>
#include <PtexUtils.h>
#endif

namespace psycles::render::detail {

using namespace luisa::compute;

namespace {

[[nodiscard]] std::uint32_t atlas_axis_limit(bool high_precision, std::uint32_t side) noexcept {
  return std::max((high_precision ? 4096u : 8192u) / side, 1u);
}

[[nodiscard]] constexpr std::uint32_t max_staging_pages(bool high_precision) noexcept {
  return high_precision ? 128u : 512u;
}

[[nodiscard]] constexpr std::size_t upload_chunks(
    std::size_t capacity, std::size_t staging) noexcept {
  const auto n = std::max<std::size_t>(1u, staging);
  return std::clamp<std::size_t>((capacity + n - 1u) / n, 1u, 4u);
}

} // namespace

void vt_init_pool_geometry(
    luisa::compute::Device &device,
    VirtualTextureCache::Impl::PoolConfig &pool,
    std::uint32_t tile_size,
    std::uint32_t capacity,
    std::uint32_t total_pages,
    std::uint32_t &next_bindless_slot) {
  pool.capacity = capacity;
  pool.eviction_possible = (capacity < total_pages);
  if (capacity == 0u) {
    return;
  }
  pool.layout = VtAtlasLayout::make(
      capacity, atlas_axis_limit(pool.is_high_precision, tile_size), pool.has_ptex);
  const auto num_atlases = pool.layout.count();
  pool.bindless_base = next_bindless_slot;
  next_bindless_slot += num_atlases * 2u;
  const auto storage = pool.atlas_storage;
  pool.atlases.reserve(num_atlases);
  pool.atlas_widths.reserve(num_atlases);
  pool.atlas_heights.reserve(num_atlases);
  for (std::uint32_t a = 0u; a < num_atlases; ++a) {
    const auto pw = pool.layout.columns * tile_size;
    const auto ph = pool.layout.height(a) * tile_size;
    pool.atlases.emplace_back(device.create_image<float>(storage, pw, ph));
    pool.atlas_widths.push_back(pw);
    pool.atlas_heights.push_back(ph);
  }
  pool.inv_width = 1.0f / static_cast<float>(pool.layout.columns * tile_size);
  pool.inv_tail_height = 1.0f / static_cast<float>(pool.atlas_heights.back());

  pool.staging_capacity = std::min(capacity, max_staging_pages(pool.is_high_precision));
  pool.chunks_per_batch_slot = upload_chunks(capacity, pool.staging_capacity);
}

[[nodiscard]] VtPoolConfigGpu vt_make_pool_config_gpu(
    const VirtualTextureCache::Impl::PoolConfig &pool) noexcept {
  return VtPoolConfigGpu{
      .num_atlases = static_cast<luisa::uint>(pool.atlases.size()),
      .atlas_tiles_x_log2 = static_cast<luisa::uint>(std::countr_zero(pool.layout.columns)),
      .atlas_tiles_x_mask = pool.layout.columns - 1u,
      .full_atlases = pool.layout.full,
      .split_rows = pool.layout.split ? pool.layout.tail : 0u,
      .bindless_base = pool.bindless_base,
      .epoch_offset = pool.epoch_offset,
      .channel_swizzle = static_cast<luisa::uint>(pool.swizzle),
      .inv_width = pool.inv_width,
      .inv_tail_height = pool.inv_tail_height};
}

std::set<scene::ImageId> world_surface_image_ids(
    const SceneData &scene, compiler::svm::ImageRayScope rays) {
  if (!scene.world_surface || !scene.shader_runtime ||
      scene.world_surface->source_shader_index == shaders::identity::invalid_index) {
    return {};
  }
  const std::array<std::uint32_t, 1u> shaders{scene.world_surface->source_shader_index};
  return scene.shader_runtime->compilation.image_ids(
      shaders, compiler::svm::SHADER_TYPE_SURFACE, rays);
}

TemporaryDirectTextureScope::TemporaryDirectTextureScope(
    std::shared_ptr<SceneData> scene,
    Stream &stream,
    const std::set<scene::ImageId> &image_ids)
    : _scene{std::move(scene)} {
  if (!_scene || !_scene->virtual_texture_cache || image_ids.empty()) {
    return;
  }
  _scene->virtual_texture_cache->populate_temporary_direct_textures(
      *_scene, stream, image_ids, _temp_images, _rebound_slots);
  _active = !_rebound_slots.empty();
}

TemporaryDirectTextureScope::TemporaryDirectTextureScope(
    TemporaryDirectTextureScope &&other) noexcept
    : _scene{std::move(other._scene)},
      _temp_images{std::move(other._temp_images)},
      _rebound_slots{std::move(other._rebound_slots)},
      _active{std::exchange(other._active, false)} {}

TemporaryDirectTextureScope &
TemporaryDirectTextureScope::operator=(TemporaryDirectTextureScope &&other) noexcept {
  if (this != &other) {
    release();
    _scene = std::move(other._scene);
    _temp_images = std::move(other._temp_images);
    _rebound_slots = std::move(other._rebound_slots);
    _active = std::exchange(other._active, false);
  }
  return *this;
}

TemporaryDirectTextureScope::~TemporaryDirectTextureScope() noexcept { release(); }

void TemporaryDirectTextureScope::release() noexcept {
  if (!_active || !_scene) {
    _temp_images.clear();
    _rebound_slots.clear();
    _active = false;
    return;
  }
  if (!_rebound_slots.empty() && !_scene->images.empty()) {
    const auto &dummy = _scene->images.front();
    for (const auto slot : _rebound_slots) {
      _scene->texture_heap.emplace_on_update(
          slot, dummy, Sampler::linear_point_repeat());
    }
    auto stream = _scene->device.create_stream();
    stream << _scene->texture_heap.update() << synchronize();
  }
  _rebound_slots.clear();
  _temp_images.clear();
  _active = false;
}

bool VirtualTextureCache::storage_pending() const noexcept {
  return _impl->_pending_storage != nullptr;
}

std::uint64_t VirtualTextureCache::storage_reserve_bytes(const StageLifetimeLedger &ledger) const {
  if (!storage_pending()) return 0u;
  const auto t = query_planner_budget_telemetry(_impl->_device);
  const auto live = compute_steady_local_ceiling(t);
  auto room = std::min(live.live_headroom_bytes,
                       t.runtime_free_bytes.value_or(UINT64_MAX));
  room = saturating_sub_u64(room, ledger.post_blas_peak_reserve_bytes());
  if (t.stale || (!t.local_usage_bytes && !t.runtime_free_bytes)) room = 0u;
  return vt_admission_reserve(_impl->_pending_storage->demand, room);
}

void VirtualTextureCache::commit_storage(Stream &stream, const StageLifetimeLedger &ledger) {
  auto copy = ledger;
  commit_storage(stream, copy, nullptr);
}

void VirtualTextureCache::commit_storage(Stream &stream, StageLifetimeLedger &ledger,
                                         FrameResidency *frame) {
  if (storage_pending()) _impl->commit_storage(stream, ledger, frame);
}

std::shared_ptr<VirtualTextureCache> VirtualTextureCache::create(
    Device &device,
    Stream &stream,
    const VirtualTextureCacheOptions &options,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::svm::ImageBinding> svm_image_handles,
    std::span<const ImageBindingGpu> svm_image_bindings,
    const compiler::svm::CompiledShaderTable *compilation,
    const RenderTuningConfig &tuning,
    std::vector<std::string> *diagnostics, bool defer_automatic_storage) {
  return std::make_shared<VirtualTextureCache>(
      device, stream, options, probed_images, svm_image_handles,
      svm_image_bindings, compilation, tuning, diagnostics, defer_automatic_storage);
}

VirtualTextureCache::Impl::Impl(
    Device device,
    Stream &stream,
    const VirtualTextureCacheOptions &options,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::svm::ImageBinding> svm_image_handles,
    std::span<const ImageBindingGpu> svm_image_bindings,
    const compiler::svm::CompiledShaderTable *compilation,
    const RenderTuningConfig &tuning,
    std::vector<std::string> *diagnostics, bool defer_automatic_storage)
    : _device{std::move(device)},
      _options{options},
      _tuning{tuning},
      _physical_tile_size{valid_virtual_texture_tile_size(options.physical_tile_size)
                              ? options.physical_tile_size
                              : 64u},
      _tile_border{vt_border_size},
      _logical_tile_size{_physical_tile_size - 2u * vt_border_size},
      _warp_size{static_cast<std::uint32_t>(_device.compute_warp_size())},
      _upload_event{_device.create_event()},
      _pinned_ext{_device.extension<PinnedMemoryExt>()} {
  using InitClock = std::chrono::steady_clock;
  const auto init_start = InitClock::now();
  const auto init_ms = [](InitClock::time_point begin, InitClock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
  };
  const auto init_enabled = [](const char *key) {
    const auto *value = std::getenv(key);
    return value && std::string_view{value} == "1";
  };
  const bool parallel_probe = init_enabled("PSYCLES_PARALLEL_COMPILE");
  const bool profile_init = parallel_probe || init_enabled("PSYCLES_VRAM_TRACE");
  double probe_ms = 0.0, layout_ms = 0.0;
  const auto capabilities = platform::execution_policy(_device).properties;
  _timeline_active = capabilities.timeline_active;
  const bool supports_batch_copy = capabilities.batch_copy_cmd;
  _compression_mode = _options.compression_mode;
  if (_compression_mode != VirtualTextureCompressionMode::off &&
      !supports_batch_copy) {
    LUISA_WARNING(
        "VT compression={} requires batch_copy_cmd; falling back to off.",
        virtual_texture_compression_mode_name(_compression_mode));
    _compression_mode = VirtualTextureCompressionMode::off;
  }
  _filtered_advance_enabled = _tuning.vt_filtered_advance;
  // Each probe opens and releases its own texture. Only immutable input and
  // disjoint results cross threads. Publish failures and source IDs in the
  // original sequence, before the serial page layout assigns any offsets.
  struct Probe {
    PtexProbedMetadata metadata{};
    std::string error;
    bool ok{};
  };
  constexpr auto probe_limit = PreparedStorage::probe_limit;
  std::vector<Probe> probes;
  if (parallel_probe) {
    const auto begin = InitClock::now();
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < probed_images.size(); ++i) {
      if (probed_images[i].is_ptex) { indices.push_back(i); }
    }
    probes.resize(indices.size());
    psycles::parallel_for(indices.size(), [&](std::size_t n) {
      auto &p = probes[n];
      p.ok = vt_probe_ptex_metadata(probed_images[indices[n]].source_path,
                                    p.metadata, &p.error);
    }, probe_limit);
    probe_ms = init_ms(begin, InitClock::now());
  }
  std::size_t probe_count = 0u;
  _sources.reserve(probed_images.size());
  for (std::size_t i = 0u; i < probed_images.size(); ++i) {
    const auto &src = probed_images[i];
    _id_to_source.emplace(src.id.value, static_cast<std::uint32_t>(i));
    SourceImageEntry entry;
    entry.id = src.id;
    entry.name = src.name;
    entry.encoded_data = src.encoded_data;
    entry.alpha_type = src.alpha_type;
    entry.color_space = src.color_space;
    entry.width = src.probed.width;
    entry.height = src.probed.height;
    entry.texture_limit = src.texture_limit;
    entry.storage = src.probed.storage;
    entry.probed_info = src.probed;
    if (entry.probed_info.channels == 0u) {
      entry.probed_info.channels = 4u;
    }
    if (entry.probed_info.bit_depth == 0u) {
      entry.probed_info.is_floating_point =
          (entry.storage == io::DecodedImageStorage::float32);
      entry.probed_info.bit_depth =
          entry.probed_info.is_floating_point ? 32u : 8u;
    }
    entry.load_failed = src.load_failed;
    entry.force_direct = src.force_direct;
    entry.source_path = src.source_path;
    entry.is_ptex = src.is_ptex;
    if (entry.is_ptex) {
      entry.min_resident_mip = 0u;
      Probe serial;
      if (!parallel_probe) {
        const auto begin = profile_init ? InitClock::now() : InitClock::time_point{};
        serial.ok = vt_probe_ptex_metadata(entry.source_path, serial.metadata, &serial.error);
        if (profile_init) { probe_ms += init_ms(begin, InitClock::now()); }
      }
      const auto &result = parallel_probe ? probes[probe_count] : serial;
      ++probe_count;
      const auto &pm = result.metadata;
      const bool was_failed = entry.load_failed;
      if (!result.ok) {
        entry.load_failed = true;
        const std::string msg =
            "VirtualTextureCache: Ptex probe failed for '" +
            entry.source_path + "': " + result.error;
        LUISA_WARNING("{}", msg);
        if (!was_failed) {
          if (diagnostics != nullptr) {
            diagnostics->push_back(msg);
          }
          record_fatal_error(msg);
        }
      } else {
        entry.ptex_face_count = pm.face_count;
        entry.ptex_u_border_mode = pm.u_border_mode;
        entry.ptex_v_border_mode = pm.v_border_mode;
        entry.ptex_format = pm.format;
        entry.storage = pm.storage;
        entry.probed_info.storage = pm.storage;
        entry.probed_info.channels = pm.channels;
        entry.probed_info.bit_depth = pm.bit_depth;
        entry.probed_info.is_floating_point = pm.is_floating_point;
        entry.probed_info.has_alpha = pm.has_alpha;
      }
    }
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    // Eligibility is immutable for this layout. In particular a preflight
    // pass must not change the representation of a compressed slot.
    entry.sparse_native = can_page_native(entry);
#endif
    if (!entry.is_ptex && !entry.load_failed && !entry.encoded_data.empty()) {
      entry.blocks = scene_image_blocks(entry.encoded_data, entry.alpha_type,
                                        entry.color_space, entry.texture_limit);
      if (entry.blocks.width != entry.width || entry.blocks.height != entry.height) {
        entry.blocks = {};
      }
    }
    entry.identity_key = vt_make_source_identity_key(
        entry.encoded_data, entry.width, entry.height, entry.storage,
        entry.alpha_type, entry.color_space, entry.source_path,
        texture_mip_mode_uses_mipmaps(_options.mip_mode)
            ? entry.probed_info.native_mip_count : std::uint8_t{0});
    if (entry.blocks.levels && texture_mip_mode_uses_mipmaps(_options.mip_mode)) {
      // Previous versions synthesized the entire tail from level zero.
      entry.identity_key.content_hash_hi ^= 0xe673bc29ad921ab1ull;
    }
    _sources.push_back(std::move(entry));
  }
  const auto sources_ready = InitClock::now();
  _bg_source_queued.assign(_sources.size(), 0u);
  _bg_ready_payloads.resize(_sources.size());

  _source_partners.resize(_sources.size());
  if (compilation != nullptr && compilation->table.ir.valid &&
      !compilation->images.empty()) {
    for (auto index = 0u; index < compilation->table.ir.shaders.size(); ++index) {
      const auto shader_img_ids = compilation->image_ids(
          std::array{index}, compiler::svm::SHADER_TYPE_SURFACE);
      if (shader_img_ids.size() < 2u) {
        continue;
      }
      std::vector<std::uint32_t> shader_sources;
      shader_sources.reserve(shader_img_ids.size());
      for (const auto img_id : shader_img_ids) {
        const auto it = _id_to_source.find(img_id.value);
        if (it == _id_to_source.end()) {
          continue;
        }
        const auto src_idx = it->second;
        const auto &src = _sources[src_idx];
        if (!src.load_failed && !src.force_direct) {
          shader_sources.push_back(src_idx);
        }
      }
      if (shader_sources.size() < 2u) {
        continue;
      }
      std::sort(shader_sources.begin(), shader_sources.end());
      shader_sources.erase(
          std::unique(shader_sources.begin(), shader_sources.end()),
          shader_sources.end());
      for (std::size_t i = 0u; i < shader_sources.size(); ++i) {
        const auto u = shader_sources[i];
        for (std::size_t j = 0u; j < shader_sources.size(); ++j) {
          if (i != j) {
            _source_partners[u].push_back(shader_sources[j]);
          }
        }
      }
    }
    for (auto &partners : _source_partners) {
      if (partners.size() > 1u) {
        std::sort(partners.begin(), partners.end());
        partners.erase(std::unique(partners.begin(), partners.end()),
                       partners.end());
      }
    }
  }

  const bool adaptive_bc = _options.native_adaptive_bc &&
                           _options.native_bc_catalog.empty() && supports_batch_copy;
  const auto adaptive_regular_u16 = [&](const SourceImageEntry &src) noexcept {
    return adaptive_bc &&
           _options.prepack_mode == VirtualTexturePrepackMode::off &&
           !src.is_ptex && !src.blocks.levels && !native_page_source(src) &&
           src.storage == io::DecodedImageStorage::float32 &&
           !src.probed_info.is_floating_point &&
           src.probed_info.bit_depth <= 16u;
  };
  if (_options.native_adaptive_bc && !supports_batch_copy)
    LUISA_WARNING("Native BC unavailable without batch texture copies, retaining EXR precision.");
  std::vector<VtTileFormat> native_formats;
  if (!_options.native_bc_catalog.empty()) {
    if (supports_batch_copy) {
      native_formats = prepare_native_formats();
    } else {
      LUISA_WARNING("VT native BC needs batch texture copies, retaining native precision.");
    }
  }
  // BC guards must start on block boundaries. Select the larger guard
  // only if an actual binding can reuse compressed texels unchanged.
  if (_options.copy_source_blocks && supports_batch_copy &&
      _options.prepack_mode == VirtualTexturePrepackMode::off) {
    for (std::size_t i = 0; i < svm_image_handles.size(); ++i) {
      const auto &h = svm_image_handles[i];
      const auto flags = svm_image_bindings[i].sampler;
      if (h.nishita ||
          (flags & (image_load_failed_flag | image_ptex_flag))) {
        continue;
      }
      const auto ext = (flags & image_extension_mask) >>
                       image_extension_shift;
      if (ext != 0u && ext != 2u) { continue; }
      const auto it = _id_to_source.find(h.resource_id);
      if (it == _id_to_source.end()) { continue; }
      auto &src = _sources[it->second];
      const auto required = texture_mip_mode_uses_mipmaps(_options.mip_mode)
                                ? src.blocks.levels : 1u;
      if (src.force_direct || !src.blocks.levels ||
          src.blocks.aligned_levels < required) { continue; }
      if (ext == 0u) {
        src.block_repeat = true;
      } else {
        // UDIM tiles extend at their own boundary. A cubic reconstruction
        // there needs a synthesized edge strip. All filters of a particular
        // (image, wrap) pair share a page range, so one such use opts it out.
        const auto filter = flags & image_interpolation_mask;
        src.block_extend |= filter <= 1u;
        src.cubic_extend |= filter > 1u;
      }
    }
    for (auto &src : _sources) {
      src.block_extend &= !src.cubic_extend;
      src.copy_blocks = src.block_repeat || src.block_extend;
      if (src.copy_blocks) {
        _tile_border = 4u;
        _logical_tile_size = _physical_tile_size - 2u * _tile_border;
      }
    }
  }
  const auto T = _logical_tile_size;
  struct PendingVirtualRange {
    std::uint32_t source_index{};
    std::uint32_t extension{};
    std::uint32_t tiles_x{};
    std::uint32_t tiles_y{};
    VtTileFormat format{VtTileFormat::rgba8};
    bool is_high_precision{false};
    bool is_ptex{false};
  };
  // Disk codecs are independent of the transfer function. The atlas
  // sampling view is not. Distinct pool keys keep linear and encoded
  // pages disjoint even when they use the same underlying byte layout.
  constexpr std::size_t pool_key_count = kVtTileFormatCount * 2u;
  using RangeRef = std::pair<std::size_t, std::size_t>;
  std::unordered_map<std::uint64_t, RangeRef> range_lookup;
  std::array<std::vector<PendingVirtualRange>, pool_key_count> ranges_by_format;
  std::vector<RangeRef> handle_range_ref(svm_image_handles.size());
  std::vector<std::size_t> pool_keys;

  _descs.resize(svm_image_handles.size());
  for (std::size_t i = 0u; i < svm_image_handles.size(); ++i) {
    const auto &h = svm_image_handles[i];
    const auto &b = svm_image_bindings[i];
    auto &desc = _descs[i];
    desc.direct_texture_slot = b.texture_slot;
    const auto interp = b.sampler & image_interpolation_mask;
    const auto ext =
        (b.sampler & image_extension_mask) >>
        image_extension_shift;
    const bool is_ptex_binding = (b.sampler & image_ptex_flag) != 0u;
    const bool load_failed =
        h.nishita.has_value()
            ? false
            : ((b.sampler & image_load_failed_flag) != 0u);
    desc.flags = (interp & 0x3u) | ((ext & 0x3u) << vt_desc_ext_shift) |
                 (load_failed ? vt_desc_flag_load_failed : 0u) |
                 (is_ptex_binding ? vt_desc_flag_ptex : 0u);
    if (h.nishita || load_failed) {
      continue;
    }
    const auto src_it = _id_to_source.find(h.resource_id);
    if (src_it == _id_to_source.end()) {
      desc.flags |= vt_desc_flag_load_failed;
      continue;
    }
    const auto &src = _sources[src_it->second];
    if (src.load_failed || (!src.is_ptex && (src.width == 0u || src.height == 0u))) {
      desc.flags |= vt_desc_flag_load_failed;
      continue;
    }
    if (src.is_ptex) {
      _has_ptex_images = true;
      desc.width = src.ptex_face_count;
      desc.height = 1u;
      desc.flags |= vt_desc_flag_ptex | vt_desc_flag_virtual;
      if (src.storage == io::DecodedImageStorage::float32) {
        desc.flags |= vt_desc_flag_float4;
      }
      desc.pad0 = static_cast<luisa::uint>(src.ptex_u_border_mode) |
                  (static_cast<luisa::uint>(src.ptex_v_border_mode) << 2u);
      const std::uint64_t dedup_key =
          (static_cast<std::uint64_t>(src_it->second) << 2u) | 3ull;
      if (const auto it = range_lookup.find(dedup_key); it != range_lookup.end()) {
        handle_range_ref[i] = it->second;
      } else {
        const VtTileFormat fmt = src.ptex_format;
        auto &vec = ranges_by_format[static_cast<std::size_t>(fmt)];
        const std::size_t idx = vec.size();
        vec.push_back(PendingVirtualRange{
            .source_index = src_it->second,
            .extension = 2u,
            .tiles_x = std::max(src.ptex_face_count, 1u),
            .tiles_y = 1u,
            .format = fmt,
            .is_high_precision = vt_tile_format_is_high_precision(fmt),
            .is_ptex = true});
        const RangeRef ref{static_cast<std::size_t>(fmt), idx};
        range_lookup.emplace(dedup_key, ref);
        handle_range_ref[i] = ref;
      }
      continue;
    }
    desc.width = src.width;
    desc.height = src.height;
    if (src.storage == io::DecodedImageStorage::float32) {
      desc.flags |= vt_desc_flag_float4;
    }
    if (src.force_direct) {
      desc.mip_count =
          texture_mip_mode_uses_mipmaps(_options.mip_mode)
              ? (src.blocks.levels ? src.blocks.levels
                                   : vt_compute_mip_count(src.width, src.height))
              : 1u;
      continue;
    }
    desc.flags |= vt_desc_flag_virtual;
    const std::uint32_t tx = (src.width + T - 1u) / T;
    const std::uint32_t ty = (src.height + T - 1u) / T;
    desc.tiles_x = tx;
    desc.tiles_y = ty;

    const std::uint64_t dedup_key =
        (static_cast<std::uint64_t>(src_it->second) << 2u) |
        static_cast<std::uint64_t>(ext & 0x3u);
    if (const auto it = range_lookup.find(dedup_key); it != range_lookup.end()) {
      handle_range_ref[i] = it->second;
    } else {
      auto fmt = vt_select_tile_format(
          _compression_mode, src.probed_info, src.alpha_type, src.color_space,
          ext & 0x3u, supports_batch_copy);
      if (src.blocks.levels) {
        const bool copy = src.can_copy_blocks(ext & 3u);
        fmt = src.blocks.format == VtSourceBlocks::Format::bc7_unorm
                  ? (copy ? VtTileFormat::bc7 : VtTileFormat::rgba8)
                  : (copy ? VtTileFormat::bc6h : VtTileFormat::float4);
      } else if (adaptive_bc && (native_page_source(src) || adaptive_regular_u16(src))) {
        // A single plane may be replicated into RGB only for gray-preserving
        // transforms. Clip extension needs the border's transparent alpha.
        const bool eff_alpha =
            (ext & 3u) == 1u ||
            (src.probed_info.has_alpha &&
             src.alpha_type != scene::ImageAlphaType::ignore);
        const bool gray_cs =
            native_page_source(src)
                ? (src.color_space == scene::ImageColorSpace::data)
                : (src.color_space == scene::ImageColorSpace::data ||
                   src.color_space == scene::ImageColorSpace::linear);
        const bool scalar = src.probed_info.channels == 1u && !eff_alpha && gray_cs;
        fmt = scalar ? VtTileFormat::bc4 : VtTileFormat::bc7;
      } else if (!native_formats.empty() && native_page_source(src)) {
        fmt = native_formats[src_it->second];
        // Single-channel and BC6H sampling synthesize alpha=1. A clip border
        // instead needs transparent black, so retain a four-channel format.
        if ((ext & 0x3u) == 1u && fmt != VtTileFormat::bc7) fmt = VtTileFormat::float4;
      }
      const bool srgb_view =
          src.color_space == scene::ImageColorSpace::srgb_linear_filter &&
          src.storage == io::DecodedImageStorage::unorm8;
      const auto key = static_cast<std::size_t>(fmt) +
                       (srgb_view ? kVtTileFormatCount : 0u);
      auto &vec = ranges_by_format[key];
      const std::size_t idx = vec.size();
      vec.push_back(PendingVirtualRange{
          .source_index = src_it->second,
          .extension = ext & 0x3u,
          .tiles_x = tx,
          .tiles_y = ty,
          .format = fmt,
          .is_high_precision = vt_tile_format_is_high_precision(fmt)});
      const RangeRef ref{key, idx};
      range_lookup.emplace(dedup_key, ref);
      handle_range_ref[i] = ref;
    }
  }

  struct PendingRangeAlloc {
    std::uint32_t mip_table_offset{};
    std::uint32_t mip_count{1u};
    std::uint32_t base_page_offset{};
  };
  const bool use_mips = texture_mip_mode_uses_mipmaps(_options.mip_mode);
  std::array<std::vector<PendingRangeAlloc>, pool_key_count>
      allocs_by_format;
  std::array<std::uint32_t, pool_key_count> world_pages{};
  std::array<std::uint32_t, pool_key_count> pool_index_by_format{};
  pool_index_by_format.fill(std::numeric_limits<std::uint32_t>::max());

  std::vector<std::uint32_t> src_max_tx(_sources.size(), 0u);
  std::vector<std::uint32_t> src_max_ty(_sources.size(), 0u);
  for (std::size_t fi = 0u; fi < pool_key_count; ++fi) {
    for (const auto &pr : ranges_by_format[fi]) {
      src_max_tx[pr.source_index] = std::max(src_max_tx[pr.source_index], pr.tiles_x);
      src_max_ty[pr.source_index] = std::max(src_max_ty[pr.source_index], pr.tiles_y);
    }
  }
  std::vector<std::uint32_t> src_blocks_x(_sources.size(), 0u);
  std::vector<std::uint32_t> src_block_offset(_sources.size(), 0u);
  _total_tile_blocks = 0u;
  for (std::size_t s = 0u; s < _sources.size(); ++s) {
    src_block_offset[s] = _total_tile_blocks;
    src_blocks_x[s] = (src_max_tx[s] + 7u) >> 3u;
    const std::uint32_t by = (src_max_ty[s] + 7u) >> 3u;
    _total_tile_blocks += src_blocks_x[s] * by;
  }

  std::uint32_t max_mip_count = 1u;
  std::uint32_t page_cursor = 0u;
  for (std::size_t fi = 0u; fi < pool_key_count; ++fi) {
    const auto &ranges = ranges_by_format[fi];
    if (ranges.empty()) {
      continue;
    }
    const auto fmt = ranges.front().format;
    const auto srgb_view = fi >= kVtTileFormatCount;
    const std::uint32_t pool_idx = static_cast<std::uint32_t>(_pools.size());
    pool_index_by_format[fi] = pool_idx;
    pool_keys.push_back(fi);
    _pools.emplace_back();
    auto &pool = _pools.back().config;
    pool.format = fmt;
    pool.swizzle = vt_tile_format_swizzle(fmt);
    pool.is_high_precision = vt_tile_format_is_high_precision(fmt);
    pool.atlas_storage = vt_tile_format_storage(fmt);
    if (srgb_view) {
      LUISA_ASSERT(fmt == VtTileFormat::rgba8 || fmt == VtTileFormat::bc7);
      pool.atlas_storage = fmt == VtTileFormat::bc7 ? PixelStorage::BC7_SRGB
                                                     : PixelStorage::BYTE4_SRGB;
    }
    pool.tile_bytes = vt_tile_format_bytes(_physical_tile_size, fmt);
    pool.tile_staging_u32s =
        (pool.tile_bytes +
         static_cast<std::uint32_t>(sizeof(luisa::uint)) - 1u) /
        static_cast<std::uint32_t>(sizeof(luisa::uint));
    pool.page_begin = page_cursor;

    auto &allocs = allocs_by_format[fi];
    allocs.resize(ranges.size());
    const std::uint8_t disk_comp = vt_disk_compression_tag(fmt);
    for (std::size_t r = 0u; r < ranges.size(); ++r) {
      const auto &pr = ranges[r];
      auto &src = _sources[pr.source_index];
      if (pr.is_ptex) {
        pool.has_ptex = true;
        const std::uint32_t ptex_src_idx =
            static_cast<std::uint32_t>(_ptex_source_paths.size());
        _ptex_source_paths.push_back(src.source_path);
        PtexLayoutBuildResult layout{};
        std::vector<std::string> ptex_diags;
        const auto begin = profile_init ? InitClock::now() : InitClock::time_point{};
        vt_build_ptex_source_layout(
            _ptex_ctx, pr.source_index, ptex_src_idx, src.source_path,
            _options.mip_mode, _physical_tile_size, _logical_tile_size,
            _ptex_faces, _ptex_mips, _ptex_const_faces, _ptex_pages,
            _ptex_shelf_slots, layout, ptex_diags);
        if (profile_init) { layout_ms += init_ms(begin, InitClock::now()); }
        for (const auto &d : ptex_diags) {
          LUISA_WARNING("VirtualTextureCache Ptex layout: {}", d);
          if (diagnostics != nullptr) {
            diagnostics->push_back(d);
          }
          record_fatal_error(d);
        }
        src.ptex_face_offset = layout.face_offset;
        src.ptex_face_count = layout.face_count;
        const std::int64_t page_shift =
            static_cast<std::int64_t>(page_cursor) -
            static_cast<std::int64_t>(layout.page_begin);
        for (std::uint32_t mi = 0u; mi < layout.mip_count; ++mi) {
          auto &mr = _ptex_mips[layout.mip_offset + mi];
          mr.page_offset = static_cast<luisa::uint>(
              static_cast<std::int64_t>(mr.page_offset) + page_shift);
        }
        allocs[r] = PendingRangeAlloc{
            .mip_table_offset = layout.face_offset,
            .mip_count = 1u,
            .base_page_offset = page_cursor};
        const VtPrepackedImageKey img_key{
            .source = src.identity_key,
            .extension = 2u,
            .physical_tile_size = _physical_tile_size,
            .tile_border = _tile_border,
            .compression = disk_comp,
            .mip_level = 0u};
        const std::uint32_t ptex_block_base = _total_tile_blocks;
        _total_tile_blocks += std::max(1u, (layout.page_count + 63u) >> 6u);
        for (std::uint32_t pi = 0u; pi < layout.page_count; ++pi) {
          const std::uint32_t ptex_pidx = layout.page_begin + pi;
          const auto &pd = _ptex_pages[ptex_pidx];
          max_mip_count = std::max(max_mip_count, pd.mip_level + 1u);
          _pages.push_back(VirtualPageMeta{
              .source_index = pr.source_index,
              .tile_x = pi,
              .tile_y = 0u,
              .tiles_x = std::max(layout.page_count, 1u),
              .tiles_y = 1u,
              .extension = 2u,
              .mip_level = pd.mip_level,
              .block_id = ptex_block_base + (pi >> 6u),
              .format = fmt,
              .pool_index = pool_idx,
              .is_high_precision = pool.is_high_precision,
              .is_ptex = true,
              .ptex_page_index = ptex_pidx});
          _page_prepack_keys.push_back(VtPrepackedPageKey{
              .image = img_key, .tile_x = pi, .tile_y = 0u});
          ++page_cursor;
        }
        continue;
      }
      const bool with_range =
          adaptive_bc && (native_page_source(src) || adaptive_regular_u16(src));
      pool.has_native_ranges |= with_range;
      pool.has_source_blocks |= src.can_copy_blocks(pr.extension);
      const auto tag = static_cast<std::uint8_t>(
          disk_comp | (with_range ? vt_native_range_flag : 0u));
      const std::uint32_t mip_count =
          !use_mips ? 1u : src.blocks.levels ? src.blocks.levels
                                             : vt_compute_mip_count(src.width, src.height);
      max_mip_count = std::max(max_mip_count, mip_count);
      allocs[r] = PendingRangeAlloc{
          .mip_table_offset = static_cast<std::uint32_t>(_mip_levels.size()),
          .mip_count = mip_count,
          .base_page_offset = page_cursor};
      for (std::uint32_t m = 0u; m < mip_count; ++m) {
        const std::uint32_t mw = vt_mip_extent(src.width, m);
        const std::uint32_t mh = vt_mip_extent(src.height, m);
        const std::uint32_t mtx = std::max(1u, (mw + T - 1u) / T);
        const std::uint32_t mty = std::max(1u, (mh + T - 1u) / T);
        const std::uint32_t mip_page_off = page_cursor;
        _mip_levels.push_back(VtMipLevelGpu{
            .width = mw,
            .height = mh,
            .tiles_x = mtx,
            .tiles_y = mty,
            .page_table_offset = mip_page_off,
            .page_count = mtx * mty});
        const VtPrepackedImageKey img_key{
            .source = src.identity_key,
            .extension = pr.extension,
            .physical_tile_size = _physical_tile_size,
            .tile_border = _tile_border,
            .compression = tag,
            .mip_level = m};
        for (std::uint32_t ty = 0u; ty < mty; ++ty) {
          const std::uint32_t block_row =
              src_block_offset[pr.source_index] +
              (ty >> 3u) * src_blocks_x[pr.source_index];
          for (std::uint32_t tx = 0u; tx < mtx; ++tx) {
            _pages.push_back(VirtualPageMeta{
                .source_index = pr.source_index,
                .tile_x = tx,
                .tile_y = ty,
                .tiles_x = mtx,
                .tiles_y = mty,
                .extension = pr.extension,
                .mip_level = m,
                .block_id = block_row + (tx >> 3u),
                .format = fmt,
                .pool_index = pool_idx,
                .is_high_precision = pool.is_high_precision});
            _page_prepack_keys.push_back(VtPrepackedPageKey{
                .image = img_key, .tile_x = tx, .tile_y = ty});
            ++page_cursor;
          }
        }
      }
      // Count each distinct VT page range, including its actual mip tail.
      // Repeated shader bindings to the same range cost no extra slots.
      if (probed_images[pr.source_index].used_by_world &&
          compilation && compilation->table.ir.valid) {
        world_pages[fi] += page_cursor - allocs[r].base_page_offset;
      }
    }
    pool.page_end = page_cursor;
    pool.virtual_pages = pool.page_end - pool.page_begin;
  }

  for (std::size_t i = 0u; i < svm_image_handles.size(); ++i) {
    if ((_descs[i].flags & vt_desc_flag_virtual) == 0u) {
      _descs[i].mip_count = 1u;
      continue;
    }
    const auto [fi, idx] = handle_range_ref[i];
    const auto &alloc = allocs_by_format[fi][idx];
    if ((_descs[i].flags & vt_desc_flag_ptex) != 0u) {
      _descs[i].page_table_offset = alloc.mip_table_offset;
      _descs[i].pool_index = pool_index_by_format[fi];
    } else {
      _descs[i].page_table_offset = alloc.base_page_offset;
      _descs[i].mip_table_offset = alloc.mip_table_offset;
      _descs[i].mip_count = alloc.mip_count;
      _descs[i].pool_index = pool_index_by_format[fi];
    }
  }
  _page_ever_loaded.assign(_pages.size(), 0u);
  _stats.active_mip_mode = _options.mip_mode;
  _stats.total_mip_pages = _pages.size();
  _stats.unique_pages_per_mip.assign(max_mip_count, 0ull);
  _stats.tiles_loaded_per_mip.assign(max_mip_count, 0ull);

  _stats.total_images = static_cast<std::uint32_t>(_sources.size());
  for (const auto &s : _sources) {
    if (!s.load_failed && !s.force_direct) {
      ++_stats.virtual_images;
      _stats.source_bc_images += s.blocks.levels != 0u;
      _stats.source_bc_direct += s.copy_blocks;
    }
  }
  _stats.physical_tile_size = _physical_tile_size;
  _stats.tile_border = _tile_border;
  _stats.logical_tile_size = _logical_tile_size;
  _stats.active_compression_mode = _compression_mode;

  // Both mip levels and all texture nodes within one shader routine can be
  // sampled by one suspended path before retrying. Bound per-pool simultaneous
  // slots from each shader routine's SVM IR so tight sampling floors cannot livelock.
  const std::uint32_t base_simultaneous =
      _options.mip_mode == TextureMipMode::mip0 ? 1u : 2u;
  std::vector<std::uint32_t> pool_simultaneous(_pools.size(), base_simultaneous);
  if (compilation != nullptr && compilation->table.ir.valid && !_pools.empty()) {
    std::vector<std::uint64_t> routine_pages(_pools.size(), 0ull);
    std::vector<std::uint64_t> routine_ops(_pools.size(), 0ull);
    const auto &words = compilation->table.words;
    auto count_block = [&](auto &self, const compiler::svm::SvmBlockIr &block) -> void {
      for (const auto &op : block) {
        if (op.is_conditional) {
          self(self, op.children);
          continue;
        }
        const auto opcode = op.instruction.opcode;
        std::uint64_t proj_taps = 0ull;
        if (opcode == compiler::svm::NODE_TEX_IMAGE ||
            opcode == compiler::svm::NODE_TEX_IMAGE_DERIVATIVE ||
            opcode == compiler::svm::NODE_TEX_ENVIRONMENT ||
            opcode == compiler::svm::NODE_TEX_ENVIRONMENT_DERIVATIVE) {
          proj_taps = 1ull;
        } else if (opcode == compiler::svm::NODE_TEX_IMAGE_BOX ||
                   opcode == compiler::svm::NODE_TEX_IMAGE_BOX_DERIVATIVE) {
          proj_taps = 3ull;
        } else {
          continue;
        }
        const auto offset = op.instruction.payload_offset;
        if (offset >= words.size()) {
          continue;
        }
        const auto binding_id = words[offset];
        if (binding_id < _descs.size() &&
            (_descs[binding_id].flags & vt_desc_flag_virtual) != 0u) {
          const auto &desc = _descs[binding_id];
          const auto p = desc.pool_index;
          if (p < _pools.size()) {
            const auto interp = desc.flags & vt_desc_interp_mask;
            const std::uint64_t filter_taps = (interp == 2u) ? 4ull : 1ull;
            routine_pages[p] += proj_taps * filter_taps * base_simultaneous;
            ++routine_ops[p];
          }
        } else if (binding_id < svm_image_handles.size() &&
                   binding_id < svm_image_bindings.size()) {
          const auto &h = svm_image_handles[binding_id];
          const auto sflags = svm_image_bindings[binding_id].sampler;
          if (!h.nishita && h.resource_id != 0u &&
              !_id_to_source.contains(h.resource_id) &&
              (sflags & image_load_failed_flag) == 0u) {
            const auto interp = sflags & image_interpolation_mask;
            const std::uint64_t filter_taps = (interp == 2u) ? 4ull : 1ull;
            const std::uint64_t taps = proj_taps * filter_taps * base_simultaneous;
            for (std::size_t p = 0u; p < _pools.size(); ++p) {
              routine_pages[p] += taps;
              ++routine_ops[p];
            }
          }
        }
      }
    };
    for (const auto &shader : compilation->table.ir.shaders) {
      for (const auto &routine : shader.routines) {
        std::fill(routine_pages.begin(), routine_pages.end(), 0ull);
        std::fill(routine_ops.begin(), routine_ops.end(), 0ull);
        count_block(count_block, routine);
        for (std::size_t p = 0u; p < _pools.size(); ++p) {
          if (routine_pages[p] == 0ull) {
            continue;
          }
          const std::uint64_t needed =
              (routine_ops[p] >= 2ull || routine_pages[p] > base_simultaneous)
                  ? std::max<std::uint64_t>(4ull, 2ull * routine_pages[p])
                  : routine_pages[p];
          const std::uint32_t clamped = static_cast<std::uint32_t>(std::min<std::uint64_t>(
              _pools[p].config.virtual_pages, needed));
          pool_simultaneous[p] = std::max(pool_simultaneous[p], clamped);
        }
      }
    }
  }
  std::vector<VtPoolDemand> demands;
  demands.reserve(_pools.size());
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    const auto &pc = _pools[p].config;
    demands.push_back({pc.virtual_pages, pc.tile_bytes, pc.slot_bytes() - pc.tile_bytes,
                       atlas_axis_limit(pc.is_high_precision, _physical_tile_size), 0u,
                       world_pages[pool_keys[p]], pool_simultaneous[p]});
  }
  auto &prepared = *(_pending_storage = std::make_unique<PreparedStorage>());
  prepared.pools = std::move(demands);
  prepared.simultaneous_pages = base_simultaneous;
  prepared.parallel_probe = parallel_probe;
  prepared.profile_init = profile_init;
  prepared.probe_count = probe_count;
  prepared.probe_ms = probe_ms;
  prepared.sources_ms = init_ms(init_start, sources_ready);
  prepared.layout_ms = layout_ms;

  // Budget device tables even for a streamed atlas. Decode ranges already
  // belong to resident_bytes(). Count each transfer ring once, allowing for
  // device staging if pinned allocation fails. Size for the largest candidate
  // so a change in the page split cannot borrow memory from a later stage.
  const auto nonempty = [](std::size_t n) { return std::max<std::size_t>(n, 1u); };
  const auto pages = nonempty(_pages.size());
  std::uint64_t overhead = 4u * sizeof(luisa::float4) +
      nonempty(_pools.size()) * (sizeof(VtPoolConfigGpu) + sizeof(luisa::uint)) +
      nonempty(_descs.size()) * sizeof(VtImageDescGpu) +
      nonempty(_mip_levels.size()) * sizeof(VtMipLevelGpu) +
      nonempty(_ptex_faces.size()) * sizeof(VtPtexFaceGpu) +
      nonempty(_ptex_mips.size()) * sizeof(VtPtexMipGpu) +
      nonempty(_ptex_const_faces.size()) * sizeof(luisa::float4) +
      (pages * 3u + (pages + 31u) / 32u) * sizeof(luisa::uint);
  const auto batches = _options.enable_async_worker
      ? std::clamp<std::uint32_t>(_options.async_batch_slots, 1u, 8u) : 1u;
  prepared.meta_ring = _options.enable_async_worker ? batches * 2u : kMetaRingSize;
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    const auto &pc = _pools[p].config;
    const auto staging = std::min(pc.virtual_pages, max_staging_pages(pc.is_high_precision));
    const auto ring = _options.enable_async_worker
        ? batches * upload_chunks(pc.virtual_pages, staging) : kSyncUploadRingSize;
    overhead += ring * staging * (pc.tile_bytes + sizeof(luisa::uint4));
    // Pools are disjoint. A spare byte or block-compressed slot cannot
    // satisfy a floating-point request. Count each physical source once,
    // even with several wrap modes or many sampler descriptors.
    const auto &ranges = ranges_by_format[pool_keys[p]];
    std::vector<std::uint32_t> sources;
    sources.reserve(ranges.size());
    for (const auto &range : ranges)
      sources.push_back(static_cast<std::uint32_t>(range.source_index));
    std::sort(sources.begin(), sources.end());
    const auto count = std::unique(sources.begin(), sources.end()) - sources.begin();
    _stats.working_sets.push_back({static_cast<std::uint32_t>(count),
                                   pc.virtual_pages, 0u});
  }
  prepared.demand = vt_residency_demand(prepared.pools, prepared.simultaneous_pages, overhead);
  // The bake binds one expanded image per world resource, even if several
  // samplers share it, or the paged representation stores compressed blocks.
  for (std::size_t i = 0u; i < _sources.size(); ++i) {
    const auto &image = _sources[i];
    if (!probed_images[i].used_by_world || probed_images[i].world_camera_only ||
        image.load_failed || image.is_ptex || image.force_direct ||
        !image.width || !image.height) continue;
    const auto levels = !use_mips ? 1u : image.blocks.levels ? image.blocks.levels
                                    : vt_compute_mip_count(image.width, image.height);
    const auto bytes = vt_decoded_level_bytes(image.width, image.height,
        image.storage == io::DecodedImageStorage::float32, 0u, levels);
    prepared.demand.world_images = saturating_add_u64(prepared.demand.world_images, bytes);
  }
  prepared.demand.world_upload = std::min<std::uint64_t>(
      prepared.demand.world_images, 2u * vt_world_stripe_bytes);
  prepared.prepare_ms = init_ms(init_start, InitClock::now());
  if (!defer_automatic_storage || options.gpu_cache_budget_bytes) {
    StageLifetimeLedger empty{};
    commit_storage(stream, empty, nullptr);
  }

  // The immutable Ptex layout is complete. Start the private CPU pack team
  // before geometry builds even when the device atlas will be admitted later.
  // This stays last in the constructor. On a deferred commit error or an
  // abandoned build, ~Impl joins the readers before destroying their inputs.
  if (const auto *file = std::getenv("PSYCLES_VT_HINTS_IN"); file && *file) {
    if (!start_ptex_hints(*this, file)) {
      LUISA_WARNING("PSYCLES_VT_HINTS_IN ignored (unavailable, incompatible or invalid), using demand packing: {}", file);
    }
  }
}


} // namespace psycles::render::detail
