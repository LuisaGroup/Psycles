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

// Warp-coalesced global atomic increment: active lanes hitting the same key
// merge their increments into one atomic. Coherent warps take the equal-key
// fast path; otherwise up to four distinct keys per warp are peeled and
// aggregated before any remaining lanes fall back to individual atomics.
// `warp_size` is host-computed so scalar (CPU) devices never execute warp ops.
void warp_aggregated_increment(
    const Expr<Buffer<luisa::uint>> &buffer,
    const Expr<luisa::uint> &key,
    std::uint32_t warp_size) noexcept {
  if (warp_size <= 1u) {
    static_cast<void>(buffer.atomic(key).fetch_add(1u));
    return;
  }
  $if (warp_active_all_equal(key)) {
    const auto total = warp_active_count_bits(true);
    $if (warp_is_first_active_lane()) {
      static_cast<void>(buffer.atomic(key).fetch_add(total));
    };
  } $else {
    Bool remaining = true;
    for (std::uint32_t round = 0u; round < 4u; ++round) {
      $if (remaining) {
        const auto peer_key = warp_read_first_active_lane(key);
        const auto match = key == peer_key;
        const auto group_total = warp_active_count_bits(match);
        $if (match & warp_is_first_active_lane()) {
          static_cast<void>(buffer.atomic(peer_key).fetch_add(group_total));
        };
        remaining = remaining & (!match);
      };
    }
    $if (remaining) {
      static_cast<void>(buffer.atomic(key).fetch_add(1u));
    };
  };
}


class VtWavefrontExtensionHandler final
    : public luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler {

public:
  using CollectShader = VirtualTextureCache::Impl::CollectShaderEntry;

private:
  CacheQueueTrace _queue_trace;
  std::shared_ptr<VirtualTextureCache> _cache;
  const VirtualTextureCache::CollectShader &_collect_shader;
  const VirtualTextureCache::FilterReadyShader &_filter_shader;
  bool _defer_service{true};

public:
  VtWavefrontExtensionHandler(
      std::shared_ptr<VirtualTextureCache> cache,
      const VirtualTextureCache::CollectShader &collect,
      const VirtualTextureCache::FilterReadyShader &filter)
      : _cache{std::move(cache)}, _collect_shader{collect}, _filter_shader{filter} {
    // In staged mode a deferred VT producer also blocks other deferred
    // handlers, including instance faults. Test early synchronous service
    // without changing page contents, residency or the asynchronous path.
    if (const auto *value = std::getenv("PSYCLES_VT_EARLY_SERVICE");
        value && std::string_view{value} == "1" && _cache && !_cache->async_worker_enabled()) {
      _defer_service = false;
    }
  }

  [[nodiscard]] luisa::string_view name() const noexcept override {
    return vt_extension_schema;
  }

  [[nodiscard]] luisa::compute::coro::WavefrontCoroExtensionExecution
  execution() const noexcept override {
    return (_cache && _cache->extension_memory_binding().blocking_async)
               ? coro::WavefrontCoroExtensionExecution::blocking_async
               : coro::WavefrontCoroExtensionExecution::stage;
  }

  [[nodiscard]] luisa::string_view async_domain() const noexcept override {
    return vt_extension_schema;
  }

  [[nodiscard]] luisa::uint max_async_in_flight_batches() const noexcept override {
    return _cache ? _cache->extension_memory_binding().max_in_flight : 1u;
  }

  [[nodiscard]] luisa::uint
  current_async_in_flight_limit() const noexcept override {
    return _cache ? _cache->current_async_in_flight_limit() : 1u;
  }

  void on_async_scheduler_progress(
      const coro::WavefrontCoroSchedulerSnapshot &snapshot,
      bool waiting_for_progress) noexcept override;

  [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override {
    return _defer_service;
  }

  [[nodiscard]] bool prefer_deferred_entry_drain() const noexcept override {
    return _cache && _cache->prefer_deferred_entry_drain();
  }

  [[nodiscard]] bool supports_command_list() const noexcept override {
    return true;
  }

  [[nodiscard]] bool supports_filtered_advance() const noexcept override {
    return _cache->extension_memory_binding().filtered_advance;
  }

  void encode_advance_filter(
      const coro::WavefrontCoroAdvanceFilterContext &ctx) noexcept override {
    _cache->encode_wavefront_filter_ready(ctx, _filter_shader);
  }

  [[nodiscard]] const VirtualTextureCache::CollectShader &collect_shader() const noexcept {
    return _collect_shader;
  }

  [[nodiscard]] bool submit_async(
      const coro::WavefrontCoroExtensionDispatchContext &ctx) noexcept override;
  [[nodiscard]] coro::WavefrontCoroAsyncPollResult
  poll_async() noexcept override;
  [[nodiscard]] bool poll_async_ready(
      coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept override;
  void wait_async() noexcept override;
  [[nodiscard]] bool wait_async_any(
      coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept override;
  void publish_async(
      const coro::WavefrontCoroAsyncPublishContext &ctx) noexcept override;

  void dispatch(const coro::WavefrontCoroExtensionDispatchContext &ctx) noexcept override;
};

} // namespace

bool VirtualTextureCache::Impl::is_virtual_binding(
    std::int32_t binding_id) const noexcept {
  if (binding_id < 0 ||
      static_cast<std::size_t>(binding_id) >= _descs.size()) {
    return false;
  }
  return (_descs[static_cast<std::size_t>(binding_id)].flags &
          vt_desc_flag_virtual) != 0u;
}

// VirtualTextureCache::stats_json() is implemented in virtual_texture_cache_mipmap.cpp.

void VirtualTextureCache::Impl::dump_profile_if_enabled() const noexcept {
  if (_profiler) {
    _profiler->write_json();
  }
}

std::uint64_t VirtualTextureCache::Impl::query_timeline_submit_seq() const noexcept {
  if (!_timeline_active || !_device) {
    return 0ull;
  }
  const auto res = _device.impl()->query("timeline_submit_seq");
  if (res.empty()) {
    return 0ull;
  }
  return static_cast<std::uint64_t>(std::strtoull(res.c_str(), nullptr, 10));
}

void VirtualTextureCache::Impl::register_timeline_labels_if_active() const noexcept {
  if (_timeline_labels_registered || !_device) {
    return;
  }
  if (!_timeline_active) {
    return;
  }
  _timeline_labels_registered = true;
  auto lbl = [&](const char *kind, std::uint64_t handle, const char *name) noexcept {
    if (handle == 0ull || handle == luisa::compute::invalid_resource_handle) {
      return;
    }
    char qbuf[192];
    std::snprintf(qbuf, sizeof(qbuf), "timeline_label:%s:%llu:%s", kind,
                  static_cast<unsigned long long>(handle), name);
    static_cast<void>(_device.impl()->query(qbuf));
  };
  if (_clear_u32_shader) { lbl("shader", _clear_u32_shader.handle(), "vt_clear_u32"); }
  if (_upload_byte4_shader) { lbl("shader", _upload_byte4_shader.handle(), "vt_upload_byte4"); }
  if (_upload_float4_shader) { lbl("shader", _upload_float4_shader.handle(), "vt_upload_float4"); }
  if (_collect_aux_pairs_shader) {
    lbl("shader", _collect_aux_pairs_shader.handle(), "vt_collect_aux_pairs");
  }
  if (_apply_page_table_updates_shader) {
    lbl("shader", _apply_page_table_updates_shader.handle(), "vt_apply_pt_or_epoch");
  }
  lbl("buffer", _demand_hist.handle(), "vt_demand_hist");
  lbl("buffer", _aux_demand_hist.handle(), "vt_aux_demand_hist");
  lbl("buffer", _miss_bitset.handle(), "vt_miss_bitset");
  lbl("buffer", _slot_epoch.handle(), "vt_slot_epoch");
  lbl("buffer", _current_epoch.handle(), "vt_current_epoch");
  lbl("buffer", _page_table.handle(), "vt_page_table");
  lbl("buffer", _pool_configs.handle(), "vt_pool_configs");
  lbl("buffer", _image_descs_buffer.handle(), "vt_image_descs");
  if (_use_pinned_readback) {
    lbl("buffer", _readback_demand_hist.handle(), "vt_readback_demand_hist");
    lbl("buffer", _readback_aux_demand_hist.handle(), "vt_readback_aux_demand_hist");
    lbl("buffer", _readback_miss_bitset.handle(), "vt_readback_miss_bitset");
    lbl("buffer", _readback_slot_epoch.handle(), "vt_readback_slot_epoch");
  }
  for (const auto &pr : _pools) {
    for (std::size_t i = 0u; i < pr.staging.size(); ++i) {
      lbl("buffer", pr.staging[i].handle(), "vt_staging");
      lbl("buffer", pr.upload_meta[i].handle(), "vt_upload_meta");
      if (i < pr.device_staging.size()) {
        lbl("buffer", pr.device_staging[i].handle(), "vt_dev_staging");
      }
    }
    for (const auto &atlas : pr.config.atlases) {
      lbl("texture", atlas.handle(),
          pr.config.is_high_precision ? "vt_atlas_hp" : "vt_atlas_lp");
    }
  }
  for (std::size_t i = 0u; i < _meta_ring_size; ++i) {
    lbl("buffer", _page_table_updates[i].handle(), "vt_page_table_updates");
    lbl("buffer", _slot_epoch_updates[i].handle(), "vt_slot_epoch_updates");
  }
  for (const auto &slot : _async_slots) {
    if (slot.pinned_demand_hist_ptr != nullptr) {
      lbl("buffer", slot.demand_hist.handle(), "vt_async_rb_demand");
      lbl("buffer", slot.miss_bitset.handle(), "vt_async_rb_bitset");
      lbl("buffer", slot.slot_epoch.handle(), "vt_async_rb_epoch");
    }
  }
}

namespace {

bool VtWavefrontExtensionHandler::submit_async(
    const coro::WavefrontCoroExtensionDispatchContext &ctx) noexcept {
  _queue_trace.dispatch("VT async", ctx);
  return _cache && _cache->submit_async_wavefront_collect(ctx, collect_shader());
}

void VtWavefrontExtensionHandler::on_async_scheduler_progress(
    const coro::WavefrontCoroSchedulerSnapshot &snapshot,
    bool waiting_for_progress) noexcept {
  if (_cache) {
    _cache->notify_async_scheduler_progress(snapshot, waiting_for_progress);
  }
}

coro::WavefrontCoroAsyncPollResult
VtWavefrontExtensionHandler::poll_async() noexcept {
  return _cache ? _cache->poll_async_wavefront()
                : coro::WavefrontCoroAsyncPollResult::idle;
}

bool VtWavefrontExtensionHandler::poll_async_ready(
    coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept {
  return _cache && _cache->poll_async_wavefront_ready(out_ticket);
}

void VtWavefrontExtensionHandler::wait_async() noexcept {
  if (_cache) {
    _cache->wait_async_wavefront();
  }
}

bool VtWavefrontExtensionHandler::wait_async_any(
    coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept {
  return _cache && _cache->wait_async_wavefront_any(out_ticket);
}

void VtWavefrontExtensionHandler::publish_async(
    const coro::WavefrontCoroAsyncPublishContext &ctx) noexcept {
  if (_cache) {
    _cache->publish_async_wavefront(ctx);
  }
}

void VtWavefrontExtensionHandler::dispatch(
    const coro::WavefrontCoroExtensionDispatchContext &ctx) noexcept {
  _queue_trace.dispatch("VT", ctx);
  if (_cache) {
    _cache->dispatch_wavefront_collect(ctx, collect_shader());
  }
}

} // namespace

void VirtualTextureCache::Impl::encode_wavefront_filter_ready(
    const coro::WavefrontCoroAdvanceFilterContext &ctx,
    const FilterReadyShader &filter_shader) noexcept {
  if (!has_virtual_images() || ctx.frame_count == 0u) {
    return;
  }
  ctx.command_list
      << filter_shader(ctx.frame_buffer, ctx.frame_indices, _page_table,
                       ctx.ready_flags, ctx.frame_capacity, ctx.frame_count)
             .dispatch(ctx.frame_count);
}

std::uint32_t VirtualTextureCache::Impl::encode_wavefront_demand(
    CommandList &cmd,
    const coro::WavefrontCoroExtensionDispatchContext &ctx,
    const CollectShader &collect_shader) noexcept {
  const auto pages = static_cast<luisa::uint>(_pages.size());
  const bool ids = ctx.frame_count <= _demand_id_limit;
  if (!ids) { cmd << clear_u32(_demand_hist, pages); }
  cmd << collect_shader(ctx.frame_buffer, ctx.frame_indices, _demand_hist,
                        ctx.frame_capacity, ctx.frame_count)
             .dispatch(ctx.frame_count);
  ++_wf_collects;
  _wf_id_collects += ids;
  _wf_collect_frames += ctx.frame_count;
  _wf_dense_bytes += sizeof(luisa::uint) * pages;
  _wf_demand_bytes += sizeof(luisa::uint) * (ids ? ctx.frame_count : pages);
  return ids ? ctx.frame_count : 0u;
}

void VirtualTextureCache::Impl::dispatch_wavefront_collect(
    const coro::WavefrontCoroExtensionDispatchContext &ctx,
    const CollectShader &collect_shader) noexcept {
  if (!has_virtual_images() || ctx.frame_count == 0u) {
    return;
  }
  const std::uint64_t enter_ns =
      _profiler ? VtProfileRecorder::steady_ns() : 0ull;
  CommandList fallback_collect_cmd;
  CommandList *active_cmd =
      ctx.command_list != nullptr ? ctx.command_list : &fallback_collect_cmd;
  const auto demand_id_count = encode_wavefront_demand(*active_cmd, ctx, collect_shader);
  if (ctx.command_list == nullptr) {
    ctx.stream << fallback_collect_cmd.commit();
  }
  if (_profiler) {
    const ServiceProfileContext prof_ctx{
        .collect_enter_ns = enter_ns,
        .queued_fault_frames = ctx.frame_count,
        .snapshot = ctx.scheduler_snapshot};
    service_misses_impl(ctx.stream, MissSource::wavefront_demand,
                        ctx.command_list, &prof_ctx, demand_id_count);
  } else {
    service_misses_impl(ctx.stream, MissSource::wavefront_demand,
                        ctx.command_list, nullptr, demand_id_count);
  }
}

luisa::move_only_function<
    luisa::unique_ptr<coro::WavefrontCoroSchedulerExtensionHandler>(
        coro::WavefrontCoroExtensionPrepareContext &,
        const coro::WavefrontCoroExtensionStage &)>
VirtualTextureCache::make_wavefront_extension_handler() noexcept {
  auto self = shared_from_this();
  return [self = std::move(self)](
             coro::WavefrontCoroExtensionPrepareContext &ctx,
             const coro::WavefrontCoroExtensionStage &stage)
             -> luisa::unique_ptr<coro::WavefrontCoroSchedulerExtensionHandler> {
    if (!stage.extension ||
        stage.extension->schema() != vt_extension_schema) {
      return nullptr;
    }
    const auto &page_binding = stage.binding(vt_extension_binding);
    const scheduler::ResidencyRequest emit_read_page_id{ctx, page_binding};
    const auto key = emit_read_page_id.shader_key();
    const CollectShader *cached_ptr = nullptr;
    const FilterReadyShader *cached_filter_ptr = nullptr;
    for (const auto &entry : self->_impl->_collect_shader_cache) {
      if (entry.key == key) {
        cached_ptr = &entry.shader;
        cached_filter_ptr = &entry.filter_shader;
        break;
      }
    }

    if (cached_ptr == nullptr) {
      const auto total_pages = static_cast<luisa::uint>(self->_impl->_pages.size());
      const auto id_limit = self->_impl->_demand_id_limit;
      const auto warp_size = self->_impl->_warp_size;
      Kernel1D collect = [total_pages, emit_read_page_id, id_limit, warp_size](
                             ByteBufferVar storage, BufferUInt indices,
                             BufferUInt demand_hist, UInt capacity,
                             UInt n) noexcept {
        set_block_size(256u, 1u, 1u);
        const auto x = dispatch_x();
        $if(x >= n) { $return(); };
        const auto idx = indices.read(x);
        const auto page_id = emit_read_page_id(storage, idx, capacity);
        if (id_limit != 0u) {
          $if(n <= id_limit) {
            // Every dispatched lane writes, including invalid IDs. The host
            // discards invalid IDs so the reused prefix never needs clearing.
            demand_hist.write(x, page_id);
            $return();
          };
        }
        $if(page_id < total_pages) {
          warp_aggregated_increment(demand_hist, page_id, warp_size);
        };
      };
      Kernel1D filter_ready = [total_pages, emit_read_page_id](
                                  ByteBufferVar storage, BufferUInt indices,
                                  BufferUInt page_table, BufferUInt ready_flags,
                                  UInt capacity, UInt n) noexcept {
        set_block_size(256u, 1u, 1u);
        const auto x = dispatch_x();
        $if(x >= n) { $return(); };
        const auto idx = indices.read(x);
        const auto page_id = emit_read_page_id(storage, idx, capacity);
        UInt ready = def(1u);
        $if(page_id < total_pages) {
          ready = select(
              0u, 1u, (page_table.read(page_id) & vt_page_resident_bit) != 0u);
        };
        ready_flags.write(x, ready);
      };
      auto &emplaced = self->_impl->_collect_shader_cache.emplace_back(Impl::CollectShaderEntry{
          .key = key,
          .shader = ctx.device.compile(
              collect, platform::with_cost_model_option(ctx.device, ctx.shader_option, "vt_collect")),
          .filter_shader = ctx.device.compile(
              filter_ready, platform::with_cost_model_option(ctx.device, ctx.shader_option, "vt_filter_ready"))});
      cached_ptr = &emplaced.shader;
      cached_filter_ptr = &emplaced.filter_shader;
      if (platform::execution_policy(ctx.device).properties.timeline_active) {
        char qbuf[192];
        std::snprintf(qbuf, sizeof(qbuf), "timeline_label:shader:%llu:vt_collect",
                      static_cast<unsigned long long>(emplaced.shader.handle()));
        static_cast<void>(ctx.device.impl()->query(qbuf));
        std::snprintf(
            qbuf, sizeof(qbuf), "timeline_label:shader:%llu:vt_filter_ready",
            static_cast<unsigned long long>(emplaced.filter_shader.handle()));
        static_cast<void>(ctx.device.impl()->query(qbuf));
      }
    }

    return luisa::make_unique<VtWavefrontExtensionHandler>(
        self, *cached_ptr, *cached_filter_ptr);
  };
}

VirtualTextureCache::Impl::~Impl() noexcept {
  if (_prepack_cache && _prepack_cache->ptex_hints) {
    _prepack_cache->ptex_hints->join();
  }
  stop_async_worker();
  stop_bg_decode_workers();
  if (_native_pages && _native_pages->writing() && _native_pages->disk_writes && !has_fatal_error()) {
    if (!_native_pages->publish()) LUISA_WARNING("VT could not publish demand pack.");
  }
  if (_use_copy_stream && _copy_stream) {
    _copy_stream.synchronize();
  }
  wait_all_upload_fences();
  if (_dstorage_stream) {
    if (_dstorage_event && _dstorage_event.last_fence() > 0ull) {
      _dstorage_event.synchronize();
    }
    _dstorage_stream.synchronize();
    std::lock_guard lock{_dstorage_mtx};
    _dstorage_files.clear();
  }
  dump_profile_if_enabled();
}


VirtualTextureCache::VirtualTextureCache(
    Device device,
    Stream &stream,
    const VirtualTextureCacheOptions &options,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::svm::ImageBinding> svm_image_handles,
    std::span<const ImageBindingGpu> svm_image_bindings,
    const compiler::svm::CompiledShaderTable *compilation,
    const RenderTuningConfig &tuning,
    std::vector<std::string> *diagnostics, bool defer_automatic_storage)
    : _impl{std::make_unique<Impl>(
          std::move(device), stream, options, probed_images,
          svm_image_handles, svm_image_bindings, compilation, tuning,
          diagnostics, defer_automatic_storage)} {}

VirtualTextureCache::~VirtualTextureCache() noexcept = default;

bool VirtualTextureCache::has_virtual_images() const noexcept {
  return _impl->has_virtual_images();
}
bool VirtualTextureCache::has_ptex_images() const noexcept {
  return _impl->has_ptex_images();
}
TextureMipMode VirtualTextureCache::mip_mode() const noexcept {
  return _impl->mip_mode();
}
bool VirtualTextureCache::async_worker_enabled() const noexcept {
  return _impl->async_worker_enabled();
}
std::uint32_t VirtualTextureCache::async_batch_slots() const noexcept {
  return _impl->async_batch_slots();
}
std::uint32_t VirtualTextureCache::current_async_in_flight_limit() const noexcept {
  return _impl->current_async_in_flight_limit();
}
VirtualTextureCopyQueueMode VirtualTextureCache::active_copy_queue_mode() const noexcept {
  return _impl->active_copy_queue_mode();
}
VirtualTextureCompressionMode VirtualTextureCache::active_compression_mode() const noexcept {
  return _impl->active_compression_mode();
}
bool VirtualTextureCache::prefer_deferred_entry_drain() const noexcept {
  return _impl->prefer_deferred_entry_drain();
}
bool VirtualTextureCache::filtered_advance_enabled() const noexcept {
  return _impl->filtered_advance_enabled();
}
bool VirtualTextureCache::eager_fallback_active() const noexcept {
  return _impl->eager_fallback_active();
}
bool VirtualTextureCache::is_virtual_binding(std::int32_t binding_id) const noexcept {
  return _impl->is_virtual_binding(binding_id);
}
std::size_t VirtualTextureCache::binding_count() const noexcept {
  return _impl->binding_count();
}
std::uint32_t VirtualTextureCache::physical_tile_size() const noexcept {
  return _impl->physical_tile_size();
}
std::uint32_t VirtualTextureCache::logical_tile_size() const noexcept {
  return _impl->logical_tile_size();
}
const VirtualTextureCacheStats &VirtualTextureCache::stats() const noexcept {
  return _impl->stats();
}
void VirtualTextureCache::dump_profile_if_enabled() const noexcept {
  _impl->dump_profile_if_enabled();
  if (const auto &cache = _impl->_ptex_reuse) {
    const auto lookups = cache->lookups.load(std::memory_order_relaxed);
    const auto hits = cache->hits.load(std::memory_order_relaxed);
    LUISA_INFO(
        "PSYCLES_VT_REUSE_JSON={{\"cache_bytes\":{},\"slots\":{},\"tile_bytes\":{},"
        "\"lookups\":{},\"hits\":{},\"misses\":{},\"fills\":{},\"evictions\":{},"
        "\"busy_bypasses\":{},\"reused_bytes\":{}}}",
        cache->allocated_bytes, cache->set_count * VtPtexReuseCache::ways, cache->tile_bytes,
        lookups, hits, lookups - hits, cache->fills.load(std::memory_order_relaxed),
        cache->evictions.load(std::memory_order_relaxed),
        cache->busy_bypasses.load(std::memory_order_relaxed), hits * cache->tile_bytes);
  }
  if (_impl->_prepack_cache && _impl->_prepack_cache->ptex_hints) {
    auto &hints = *_impl->_prepack_cache->ptex_hints;
    hints.join();
    const auto lookups = hints.lookups.load(std::memory_order_relaxed);
    const auto hits = hints.hits.load(std::memory_order_relaxed);
    LUISA_INFO(
        "PSYCLES_VT_HINTS requested={} selected={} packed={} failed={} "
        "lookups={} hits={} misses={} workers={} work_ms={:.3f} wait_ms={:.3f} cache_mib={:.3f}",
        hints.requested_pages, hints.tiles.size(), hints.packed_pages,
        hints.tiles.size() - hints.packed_pages, lookups, hits, lookups - hits,
        hints.workers, hints.work_ms, hints.wait_ms, hints.allocated_bytes / 1048576.0);
  }
  if (const auto *file = std::getenv("PSYCLES_VT_HINTS_OUT");
      file && *file && !_impl->_options.enable_async_worker) {
    if (!save_ptex_hints(*_impl, file)) {
      LUISA_WARNING("PSYCLES_VT_HINTS_OUT skipped (no pages, existing file or write failure): {}", file);
    }
  }
}
void VirtualTextureCache::Impl::record_fatal_error(
    std::string_view message) noexcept {
  {
    std::lock_guard lock{_fatal_error_mtx};
    if (_fatal_error_message.empty()) {
      _fatal_error_message = std::string(message);
    }
  }
  _fatal_error.store(true, std::memory_order_release);
}
bool VirtualTextureCache::has_fatal_error() const noexcept {
  return _impl && _impl->has_fatal_error();
}
std::string VirtualTextureCache::fatal_error_message() const {
  return _impl ? _impl->fatal_error_message() : std::string{};
}
std::uint32_t VirtualTextureCache::Impl::evict_pages_below_mip_for_test(
    Stream &stream, std::uint32_t min_keep_mip) {
  drain_async_if_in_flight(stream);
  stream << synchronize();
  std::uint32_t evicted = 0u;
  for (std::size_t pid = 0u; pid < _pages.size(); ++pid) {
    const luisa::uint entry = _host_page_table[pid];
    if ((entry & vt_page_resident_bit) == 0u) {
      continue;
    }
    const auto &pm = _pages[pid];
    bool evict = false;
    if (!pm.is_ptex) {
      evict = (pm.mip_level < min_keep_mip);
    } else if (pm.ptex_page_index < _ptex_pages.size()) {
      const auto &pp = _ptex_pages[pm.ptex_page_index];
      if (!pp.is_shelf) {
        evict = (pp.mip_level < min_keep_mip);
      } else {
        const std::size_t s_end = std::min<std::size_t>(
            pp.shelf_begin + pp.shelf_count, _ptex_shelf_slots.size());
        for (std::size_t si = pp.shelf_begin; si < s_end; ++si) {
          if (_ptex_shelf_slots[si].mip_level < min_keep_mip) {
            evict = true;
            break;
          }
        }
      }
    }
    if (!evict) {
      continue;
    }
    _host_page_table[pid] = 0u;
    const luisa::uint slot = entry & vt_page_slot_mask;
    if (pm.pool_index < _pools.size() &&
        slot < _pools[pm.pool_index].host_slots.size()) {
      _pools[pm.pool_index].host_slots[slot] = vt_invalid_page;
      _pools[pm.pool_index].host_slot_meta[slot] = PoolSlotMeta{};
    }
    ++evicted;
  }
  const std::uint32_t total_pages =
      static_cast<std::uint32_t>(std::max<std::size_t>(_pages.size(), 1u));
  const std::uint32_t bitset_words = (total_pages + 31u) / 32u;
  std::fill(_host_miss_bitset.begin(), _host_miss_bitset.end(), 0u);
  std::fill(_host_demand_hist.begin(), _host_demand_hist.end(), 0u);
  std::fill(_host_aux_demand_hist.begin(), _host_aux_demand_hist.end(), 0u);
  stream << _page_table.view(0u, _host_page_table.size()).copy_from(luisa::span{_host_page_table})
         << clear_u32(_miss_bitset, bitset_words)
         << clear_u32(_demand_hist, total_pages)
         << clear_u32(_aux_demand_hist, total_pages)
         << synchronize();
  return evicted;
}
void VirtualTextureCache::Impl::invalidate_host_cache_for_test(Stream &stream) {
  if (_prepack_cache && _prepack_cache->ptex_hints) {
    _prepack_cache->ptex_hints->join();
    _stats.host_allocated_vt_bytes -= _prepack_cache->ptex_hints->allocated_bytes;
  }
  drain_async_if_in_flight(stream);
  stream << synchronize();
  std::fill(_host_page_table.begin(), _host_page_table.end(), 0u);
  for (auto &pr : _pools) {
    pr.used_slots = 0u;
    std::fill(pr.host_slots.begin(), pr.host_slots.end(), vt_invalid_page);
    std::fill(pr.host_slot_meta.begin(), pr.host_slot_meta.end(), PoolSlotMeta{});
  }
  for (auto &src : _sources) {
    src.min_resident_mip = src.is_ptex ? 0u : vt_max_mip_levels;
    src.unorm8_pixels.clear();
    src.unorm8_pixels.shrink_to_fit();
    src.float_pixels.clear();
    src.float_pixels.shrink_to_fit();
    src.unorm8_mips.clear();
    src.unorm8_mips.shrink_to_fit();
    src.float4_mips.clear();
    src.float4_mips.shrink_to_fit();
    src.base_decoded_bytes = src.tail_mips_bytes = 0u;
  }
  _host_decoded_bytes = 0u;
  if (_native_pages) _native_pages->clear_memory();
  if (_ptex_reuse) {
    _stats.host_allocated_vt_bytes -= _ptex_reuse->allocated_bytes;
    _ptex_reuse.reset();
  }
  _prepack_cache.reset();
  _prepack_disk.reset();
#ifdef PSYCLES_HAS_PTEX
  {
    std::lock_guard lock{_ptex_ctx.io_mtx};
    if (_ptex_ctx.cache != nullptr) {
      _ptex_ctx.cache->release();
      _ptex_ctx.cache = nullptr;
    }
  }
#endif
  const std::uint32_t total_pages =
      static_cast<std::uint32_t>(std::max<std::size_t>(_pages.size(), 1u));
  const std::uint32_t bitset_words = (total_pages + 31u) / 32u;
  std::fill(_host_miss_bitset.begin(), _host_miss_bitset.end(), 0u);
  std::fill(_host_demand_hist.begin(), _host_demand_hist.end(), 0u);
  std::fill(_host_aux_demand_hist.begin(), _host_aux_demand_hist.end(), 0u);
  stream << _page_table.view(0u, _host_page_table.size()).copy_from(luisa::span{_host_page_table})
         << clear_u32(_miss_bitset, bitset_words)
         << clear_u32(_demand_hist, total_pages)
         << clear_u32(_aux_demand_hist, total_pages)
         << synchronize();
}
std::uint32_t VirtualTextureCache::evict_pages_below_mip_for_test(
    Stream &stream, std::uint32_t min_keep_mip) {
  return _impl ? _impl->evict_pages_below_mip_for_test(stream, min_keep_mip) : 0u;
}
void VirtualTextureCache::invalidate_host_cache_for_test(Stream &stream) {
  if (_impl) {
    _impl->invalidate_host_cache_for_test(stream);
  }
}
void VirtualTextureCache::prepare_timeline_labels_host() const noexcept {
  _impl->prepare_timeline_labels_host();
}
bool VirtualTextureCache::has_profiler() const noexcept {
  return _impl->has_profiler();
}
void VirtualTextureCache::encode_wavefront_filter_ready(
    const coro::WavefrontCoroAdvanceFilterContext &ctx,
    const FilterReadyShader &filter_shader) noexcept {
  _impl->encode_wavefront_filter_ready(ctx, filter_shader);
}
void VirtualTextureCache::dispatch_wavefront_collect(
    const coro::WavefrontCoroExtensionDispatchContext &ctx,
    const CollectShader &collect_shader) noexcept {
  _impl->dispatch_wavefront_collect(ctx, collect_shader);
}


} // namespace psycles::render::detail
