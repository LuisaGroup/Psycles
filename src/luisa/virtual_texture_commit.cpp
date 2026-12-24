#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/device_execution.h>
#include "virtual_texture_cache.h"
#include "../render/schedule/memory/cache_queue_trace.h"
#include "detail/virtual_texture_cache_detail.h"
#include "detail/virtual_texture_residency.h"
#include "../render/schedule/memory/ooc/accel_cache.h"
#include "detail/virtual_texture_preparation.h"

#include "cycles_texture_sampling.h"
#include "path_tracer_image_decode.h"
#include "../render/shaders/context/shader_identity.h"
#include "path_tracer_internal.h"
#include "virtual_texture_cache_bc.h"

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

namespace psycles::luisa_backend::detail {

using namespace luisa::compute;

namespace {

using namespace luisa::compute;

using VtUploadByte4Shader =
    Shader3D<Image<float>, Buffer<luisa::uint>, Buffer<luisa::uint4>,
             luisa::uint, luisa::uint>;
using VtUploadFloat4Shader =
    Shader3D<Image<float>, ByteBuffer, Buffer<luisa::uint4>, luisa::uint,
             luisa::uint>;

// Shared upload-kernel factories used by both VirtualTextureCache and
// DirectPtexStore. `enable_cache` stays enabled (the default) so identical
// kernels compiled under the Ptex cost-model name hit Luisa's shader cache.
[[nodiscard]] VtUploadByte4Shader compile_vt_upload_byte4_shader(
    Device &device, std::string_view kernel_name) {
  return device.compile<3>(
      [](ImageVar<float> atlas, BufferVar<luisa::uint> staging,
         BufferVar<luisa::uint4> meta, UInt meta_offset,
         UInt tile_size) noexcept {
        set_block_size(16u, 16u, 1u);
        const auto coord = dispatch_id();
        const auto m = meta.read(meta_offset + coord.z);
        const auto texel_idx =
            (m.x * tile_size + coord.y) * tile_size + coord.x;
        const auto packed = staging.read(texel_idx);
        constexpr float inv255 = 1.0f / 255.0f;
        const auto rgba = make_float4(
            cast<float>(packed & 0xffu) * inv255,
            cast<float>((packed >> 8u) & 0xffu) * inv255,
            cast<float>((packed >> 16u) & 0xffu) * inv255,
            cast<float>((packed >> 24u) & 0xffu) * inv255);
        atlas.write(make_uint2(m.y + coord.x, m.z + coord.y), rgba);
      },
      make_cost_model_option(device, kernel_name));
}

[[nodiscard]] VtUploadFloat4Shader compile_vt_upload_float4_shader(
    Device &device, std::string_view kernel_name) {
  return device.compile<3>(
      [](ImageVar<float> atlas, ByteBufferVar staging,
         BufferVar<luisa::uint4> meta, UInt meta_offset,
         UInt tile_size) noexcept {
        set_block_size(16u, 16u, 1u);
        const auto coord = dispatch_id();
        const auto m = meta.read(meta_offset + coord.z);
        const auto texel_idx =
            (m.x * tile_size + coord.y) * tile_size + coord.x;
        const auto rgba = staging.read<luisa::float4>(texel_idx * 16u);
        atlas.write(make_uint2(m.y + coord.x, m.z + coord.y), rgba);
      },
      make_cost_model_option(device, kernel_name));
}

} // namespace

void VirtualTextureCache::Impl::commit_storage(Stream &stream, StageLifetimeLedger &ledger,
                                               FrameResidency *frame) {
  using InitClock = std::chrono::steady_clock;
  const auto cpu_ready = InitClock::now();
  const auto init_ms = [](InitClock::time_point begin, InitClock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
  };
  const auto prepared = std::move(_pending_storage);
  const auto &demand = prepared->demand;
  const auto &demands = prepared->pools;
  const auto parallel_probe = prepared->parallel_probe;
  constexpr auto probe_limit = PreparedStorage::probe_limit;
  const auto capabilities = execution_policy(_device).properties;
  const bool supports_batch_copy = capabilities.batch_copy_cmd;
  auto telemetry = _options.gpu_cache_budget_bytes
      ? PlannerBudgetTelemetry{} : query_planner_budget_telemetry(_device);
  if (vt_needs_adapter_survey(demand, telemetry, plan_vt_residency(
          demand, _options.gpu_cache_budget_bytes, telemetry, ledger))) {
    telemetry.adapter_usage_bytes = query_adapter_dedicated_usage(*telemetry.adapter_luid);
  }
  if (frame) {
    const auto live = plan_vt_residency(demand, _options.gpu_cache_budget_bytes, telemetry, ledger);
    const auto org = frame->adaptive_frames;
    plan_frame_residency(*frame, ledger, demand, live, demands,
                         prepared->simultaneous_pages, prepared->meta_ring);
    if (org != frame->adaptive_frames) {
      LUISA_INFO("[ResidencyPlanner] Paired queue and VT: input_frames={} output_frames={} "
                 "bytes_per_frame={}", org, frame->adaptive_frames, frame->frame_bytes);
    }
  }
  const auto storage = plan_vt_storage(demands, prepared->simultaneous_pages,
      prepared->meta_ring, demand, _options.gpu_cache_budget_bytes, telemetry, ledger);
  const auto &decision = storage.residency;
  _options.gpu_cache_budget_bytes = decision.budget;
  _stats.gpu_budget_bytes = decision.budget;
  _stats.automatic_budget = decision.automatic;
  _stats.full_residency_bytes = demand.full;
  _stats.budget_headroom_bytes = decision.headroom;
  _stats.budget_peak_bytes = decision.remaining_peak;
  _stats.budget_overhead_bytes = storage.overhead;
  _stats.budget_guard_bytes = decision.guard;
  _stats.adapter_usage_bytes = telemetry.adapter_usage_bytes;
  _stats.budget_capacity_bytes = telemetry.device_local_total_bytes.value_or(0u);
  _stats.budget_reason = decision.reason;
  if (decision.automatic) {
    LUISA_INFO("[ResidencyPlanner] VT auto: reason={} budget={} full={} floor={} "
               "live_usage={} os_budget={} runtime_free={} adapter_usage={} capacity={} headroom={} "
               "remaining_peak={} metadata_and_staging={} guard={}",
               decision.reason, decision.budget, demand.full, demand.minimum,
               telemetry.local_usage_bytes.value_or(0u), telemetry.local_budget_bytes.value_or(0u),
               telemetry.runtime_free_bytes.value_or(0u),
               telemetry.adapter_usage_bytes.value_or(0u),
               telemetry.device_local_total_bytes.value_or(0u), decision.headroom,
               decision.remaining_peak, storage.overhead, decision.guard);
    if (!decision.fits) {
      record_fatal_error("Insufficient local memory for VT tables and minimum sampling set.");
      return;
    }
  }
  const auto &plan = storage.allocation;
  const auto &pool_caps = plan.slots;
  if (plan.minimum_bytes > decision.budget) {
    LUISA_WARNING("VT budget of {} bytes cannot hold the minimum sampling set of {} bytes.",
                  decision.budget, plan.minimum_bytes);
  }

  const auto need_weights = std::any_of(_descs.begin(), _descs.end(), [](const auto &desc) {
    return (desc.flags & (vt_desc_flag_virtual | vt_desc_flag_ptex)) == vt_desc_flag_virtual;
  });
  std::uint32_t next_bindless_slot = need_weights ? vt_linear_weights_slot + 1u : 0u;
  const auto total_pages = std::max<std::size_t>(_pages.size(), 1u);
  std::size_t decode_words = 0;
  std::uint32_t epoch_cursor = 0u;
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    auto &pc = _pools[p].config;
    if (const auto used = demands[p].world_pages) {
      LUISA_INFO("VT world texture pool: format={} world_pages={} virtual_pages={} capacity={}",
                 vt_tile_format_name(pc.format), used, pc.virtual_pages, pool_caps[p]);
    }
    vt_init_pool_geometry(_device, pc, _physical_tile_size, pool_caps[p],
                       pc.virtual_pages, next_bindless_slot);
    pc.epoch_offset = epoch_cursor;
    epoch_cursor += pool_caps[p];
    if (pc.has_native_ranges) {
      pc.decode_offset = static_cast<std::uint32_t>(total_pages + decode_words);
      decode_words += static_cast<std::size_t>(pc.capacity) * vt_range_words;
      LUISA_ASSERT(total_pages + decode_words <= UINT32_MAX,
                   "Native VT transforms exceed the page table address space.");
    }
  }
  if (decode_words) {
    // Ranges belong to physical slots. Fixed byte textures may share the
    // very same atlas, so only the transformed image descriptors opt in.
    std::size_t images = 0;
    for (auto &d : _descs) {
      if ((d.flags & (vt_desc_flag_virtual | vt_desc_flag_ptex)) == vt_desc_flag_virtual &&
          vt_native_has_range(_page_prepack_keys[d.page_table_offset])) {
        d.decode_offset = _pools[d.pool_index].config.decode_offset;
        ++images;
      }
    }
    LUISA_INFO("VT native adaptive BC: bindings={} resident_range_bytes={}",
               images, decode_words * sizeof(luisa::uint));
  }

  std::uint64_t b4_weighted_tb = 0ull;
  std::uint64_t b4_weight_sum = 0ull;
  std::uint64_t f4_weighted_tb = 0ull;
  std::uint64_t f4_weight_sum = 0ull;
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    const auto &pc = _pools[p].config;
    _stats.working_sets[p].slots = pc.capacity;
    if (p > 0u) {
      _stats.pool_summary += ",";
    }
    _stats.pool_summary += std::string(vt_tile_format_name(pc.format)) +
                           ((pc.atlas_storage == PixelStorage::BYTE4_SRGB ||
                             pc.atlas_storage == PixelStorage::BC7_SRGB) ? "_srgb:" : ":") +
                           std::to_string(pc.capacity) + "/" +
                           std::to_string(pc.virtual_pages);
    if (pc.is_high_precision) {
      _stats.float4_virtual_pages += pc.virtual_pages;
      _stats.float4_cache_capacity += pc.capacity;
      f4_weighted_tb +=
          static_cast<std::uint64_t>(pc.capacity) * pc.tile_bytes;
      f4_weight_sum += pc.capacity;
    } else {
      _stats.byte4_virtual_pages += pc.virtual_pages;
      _stats.byte4_cache_capacity += pc.capacity;
      b4_weighted_tb +=
          static_cast<std::uint64_t>(pc.capacity) * pc.tile_bytes;
      b4_weight_sum += pc.capacity;
    }
  }
  _stats.byte4_tile_bytes =
      b4_weight_sum > 0ull
          ? static_cast<std::uint32_t>((b4_weighted_tb + b4_weight_sum / 2ull) /
                                       b4_weight_sum)
          : vt_tile_format_bytes(_physical_tile_size, VtTileFormat::rgba8);
  _stats.float4_tile_bytes =
      f4_weight_sum > 0ull
          ? static_cast<std::uint32_t>((f4_weighted_tb + f4_weight_sum / 2ull) /
                                       f4_weight_sum)
          : vt_tile_format_bytes(_physical_tile_size, VtTileFormat::float4);

  const auto heap_slots = std::max<std::uint32_t>(next_bindless_slot, 1u);
  _atlas_heap = _device.create_bindless_array(heap_slots);
  if (need_weights) {
    // One constant footprint in slot zero lets the device supply its native
    // sub-texel weights without translating a fraction across a large atlas.
    _linear_weights = _device.create_image<float>(PixelStorage::FLOAT4, 2u, 2u);
    _atlas_heap.emplace_on_update(vt_linear_weights_slot, _linear_weights, Sampler::linear_point_edge());
  }
  for (const auto &pr : _pools) {
    const auto &pc = pr.config;
    for (std::size_t a = 0u; a < pc.atlases.size(); ++a) {
      const auto slot_base =
          pc.bindless_base + static_cast<std::uint32_t>(a) * 2u;
      _atlas_heap.emplace_on_update(slot_base, pc.atlases[a],
                                    Sampler::linear_point_edge());
      _atlas_heap.emplace_on_update(slot_base + 1u, pc.atlases[a],
                                    Sampler::point_edge());
      _stats.gpu_allocated_atlas_bytes += luisa::compute::pixel_storage_size(
          pc.atlas_storage,
          luisa::make_uint3(pc.atlas_widths[a], pc.atlas_heights[a], 1u));
    }
  }

  const auto desc_count = std::max<std::size_t>(_descs.size(), 1u);
  std::vector<VtImageDescGpu> desc_upload(desc_count);
  if (!_descs.empty()) {
    std::copy(_descs.begin(), _descs.end(), desc_upload.begin());
  }
  const std::size_t cfg_count = std::max<std::size_t>(_pools.size(), 1u);
  _pool_configs = _device.create_buffer<VtPoolConfigGpu>(cfg_count);
  std::vector<VtPoolConfigGpu> pool_cfg_upload(cfg_count);
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    pool_cfg_upload[p] = vt_make_pool_config_gpu(_pools[p].config);
  }
  _image_descs_buffer = _device.create_buffer<VtImageDescGpu>(desc_count);
  if (_mip_levels.empty()) {
    _mip_levels.push_back(VtMipLevelGpu{
        .width = 1u, .height = 1u, .tiles_x = 1u, .tiles_y = 1u,
        .page_table_offset = 0u, .page_count = 1u});
  }
  const std::size_t mip_level_count = _mip_levels.size();
  _mip_levels_buffer = _device.create_buffer<VtMipLevelGpu>(mip_level_count);

  if (_ptex_faces.empty()) {
    _ptex_faces.push_back(VtPtexFaceGpu{});
  }
  if (_ptex_mips.empty()) {
    _ptex_mips.push_back(VtPtexMipGpu{});
  }
  if (_ptex_const_faces.empty()) {
    _ptex_const_faces.push_back(luisa::make_float4(0.0f));
  }
  _ptex_faces_buffer =
      _device.create_buffer<VtPtexFaceGpu>(_ptex_faces.size());
  _ptex_mips_buffer =
      _device.create_buffer<VtPtexMipGpu>(_ptex_mips.size());
  _ptex_const_faces_buffer =
      _device.create_buffer<luisa::float4>(_ptex_const_faces.size());

  const auto bitset_words = (total_pages + 31u) / 32u;
  const auto total_slots = std::max<std::uint32_t>(epoch_cursor, 1u);
  _page_table = _device.create_buffer<luisa::uint>(total_pages + decode_words);
  _miss_bitset = _device.create_buffer<luisa::uint>(bitset_words);
  _slot_epoch = _device.create_buffer<luisa::uint>(total_slots);
  _current_epoch = _device.create_buffer<luisa::uint>(cfg_count);
  _demand_hist = _device.create_buffer<luisa::uint>(total_pages);
  _demand_id_limit = vt_demand_id_limit(total_pages, std::getenv("PSYCLES_VT_DEMAND_IDS"));
  _aux_demand_hist = _device.create_buffer<luisa::uint>(total_pages);

  _copy_queue_mode = _options.copy_queue_mode;
  // A batched texture copy says nothing about list-end timeline signals.
  // Older execution_info.v1 providers can still use normal stream events.
  _supports_stream_signal_event = []<typename T>(const T &properties) {
    if constexpr (requires { properties.stream_signal_event_cmd; }) {
      return properties.stream_signal_event_cmd;
    }
    return false;
  }(capabilities);
  switch (_copy_queue_mode) {
    case LuisaVirtualTextureCopyQueueMode::off:
      break;
    case LuisaVirtualTextureCopyQueueMode::direct:
      if (!supports_batch_copy) {
        LUISA_WARNING(
            "VT copy_queue_mode=direct requires batch_copy_cmd; falling back to off.");
        _copy_queue_mode = LuisaVirtualTextureCopyQueueMode::off;
      }
      break;
    case LuisaVirtualTextureCopyQueueMode::staged:
      if (_pinned_ext == nullptr) {
        LUISA_WARNING(
            "VT copy_queue_mode=staged requires PinnedMemoryExt; falling back to off.");
        _copy_queue_mode = LuisaVirtualTextureCopyQueueMode::off;
      } else if (!supports_batch_copy) {
        LUISA_WARNING(
            "VT copy_queue_mode=staged requires batch_copy_cmd; falling back to staged_shader.");
        _copy_queue_mode = LuisaVirtualTextureCopyQueueMode::staged_shader;
      }
      break;
    case LuisaVirtualTextureCopyQueueMode::staged_shader:
      if (_pinned_ext == nullptr) {
        LUISA_WARNING(
            "VT copy_queue_mode=staged_shader requires PinnedMemoryExt; falling back to off.");
        _copy_queue_mode = LuisaVirtualTextureCopyQueueMode::off;
      }
      break;
  }
  _use_copy_stream =
      (_copy_queue_mode != LuisaVirtualTextureCopyQueueMode::off);
  _use_host_cached_staging =
      (_copy_queue_mode == LuisaVirtualTextureCopyQueueMode::staged ||
       _copy_queue_mode == LuisaVirtualTextureCopyQueueMode::staged_shader);
  _use_batch_texture_copy =
      (_copy_queue_mode == LuisaVirtualTextureCopyQueueMode::direct ||
       _copy_queue_mode == LuisaVirtualTextureCopyQueueMode::staged);
  for (auto &pr : _pools) {
    pr.config.use_batch_copy_upload =
        _use_batch_texture_copy ||
        (supports_batch_copy && pr.config.atlas_storage == PixelStorage::BYTE4_SRGB) ||
        (pr.config.format != VtTileFormat::rgba8 &&
         pr.config.format != VtTileFormat::float4);
  }
  if (_use_copy_stream) {
    _copy_stream = _device.create_stream(StreamTag::COPY);
    _copy_h2d_event = _device.create_event();
    _copy_acquire_event = _device.create_event();
    _copy_done_event = _device.create_event();
  }

  if (_options.dstorage_mode != LuisaVirtualTextureDStorageMode::off) {
    if (_options.prepack_mode != LuisaVirtualTexturePrepackMode::disk) {
      if (_options.dstorage_mode !=
          LuisaVirtualTextureDStorageMode::auto_select) {
        LUISA_WARNING(
            "VT dstorage_mode={} requires prepack_mode=disk; falling back to off.",
            luisa_virtual_texture_dstorage_mode_name(_options.dstorage_mode));
      }
    } else if (!_pages.empty() && !_pools.empty()) {
#if __has_include(<luisa/runtime/dstorage.h>)
      _dstorage_caps = _device.query_dstorage_capabilities();
      if (_dstorage_caps.supports_upload) {
        _dstorage_stream = _device.create_dstorage_stream();
      }
#else
      _dstorage_ext = _device.extension<DStorageExt>();
      if (_dstorage_ext != nullptr) {
        _dstorage_caps = _dstorage_ext->query_capabilities();
        _dstorage_stream = _dstorage_ext->create_stream();
      }
#endif
      if (!_dstorage_stream) {
        if (_options.dstorage_mode !=
            LuisaVirtualTextureDStorageMode::auto_select) {
          LUISA_WARNING(
              "VT dstorage_mode={} requires DStorage upload support; falling back to off.",
              luisa_virtual_texture_dstorage_mode_name(_options.dstorage_mode));
        }
      } else {
        _stats.dstorage_hardware_direct_io =
            _dstorage_caps.hardware_direct_io;
        _dstorage_event = _device.create_event();
        std::size_t n_staging = 0u;
        std::size_t n_direct = 0u;
        for (auto &pr : _pools) {
          LuisaVirtualTextureDStorageMode chosen = _options.dstorage_mode;
          if (chosen == LuisaVirtualTextureDStorageMode::auto_select) {
            chosen = LuisaVirtualTextureDStorageMode::staging;
          }
          pr.config.dstorage_mode = chosen;
          if (chosen == LuisaVirtualTextureDStorageMode::staging) {
            ++n_staging;
          } else if (chosen == LuisaVirtualTextureDStorageMode::direct_atlas) {
            ++n_direct;
          }
        }
        if (n_staging > 0u && n_direct > 0u) {
          _dstorage_mode = LuisaVirtualTextureDStorageMode::auto_select;
        } else if (n_direct > 0u) {
          _dstorage_mode = LuisaVirtualTextureDStorageMode::direct_atlas;
        } else if (n_staging > 0u) {
          _dstorage_mode = LuisaVirtualTextureDStorageMode::staging;
        }
      }
    }
  }
  _stats.active_dstorage_mode = _dstorage_mode;

  _async_batch_slots =
      _options.enable_async_worker
          ? std::clamp<std::uint32_t>(_options.async_batch_slots, 1u, 8u)
          : 1u;
  _stats.async_batch_slots = _async_batch_slots;
  _meta_ring_size = _options.enable_async_worker
                        ? static_cast<std::size_t>(_async_batch_slots) * 2u
                        : kMetaRingSize;
  for (auto &pr : _pools) {
    const std::size_t pool_upload_slots =
        _options.enable_async_worker
            ? static_cast<std::size_t>(_async_batch_slots) *
                  pr.config.chunks_per_batch_slot
            : kSyncUploadRingSize;
    pr.staging.resize(pool_upload_slots);
    if (_use_host_cached_staging ||
        pr.config.dstorage_mode == LuisaVirtualTextureDStorageMode::staging) {
      pr.device_staging.resize(pool_upload_slots);
    }
    pr.upload_meta.resize(pool_upload_slots);
    pr.pinned_staging_ptr.assign(pool_upload_slots, nullptr);
    pr.pinned_upload_meta_ptr.assign(pool_upload_slots, nullptr);
    pr.slot_fence.assign(pool_upload_slots, 0ull);
    pr.slot_stream.assign(pool_upload_slots, 0ull);
    pr.slot_async_fence.assign(pool_upload_slots, 0ull);
  }
  _page_table_updates.resize(_meta_ring_size);
  _slot_epoch_updates.resize(_meta_ring_size);
  _pinned_page_table_updates_ptr.assign(_meta_ring_size, nullptr);
  _pinned_slot_epoch_updates_ptr.assign(_meta_ring_size, nullptr);
  _meta_slot_fence.assign(_meta_ring_size, 0ull);
  _meta_slot_stream.assign(_meta_ring_size, 0ull);
  _meta_slot_async_fence.assign(_meta_ring_size, 0ull);

  std::size_t max_meta_cap = 1u;
  for (const auto &pr : _pools) {
    const std::size_t mt_cap =
        std::max<std::size_t>(pr.config.staging_capacity, 1u);
    max_meta_cap = std::max(max_meta_cap, mt_cap);
  }
  const std::size_t pt_update_cap =
      std::max<std::size_t>(2ull * total_slots + decode_words, 1u);

  if (_pinned_ext != nullptr) {
    const bool use_wb_cached = _tuning.vt_staging_host_cached;
    const PinnedMemoryOption staging_opt =
        _use_host_cached_staging
            ? (use_wb_cached
                   ? PinnedMemoryOption{.write_combined = false,
                                        .host_cached_upload = true}
                   : PinnedMemoryOption{.write_combined = true,
                                        .prefer_host = true})
            : PinnedMemoryOption{.write_combined = true};
    bool upload_ok = true;
    for (auto &pr : _pools) {
      const std::size_t st_len = std::max<std::size_t>(
          static_cast<std::size_t>(pr.config.staging_capacity) *
              pr.config.tile_staging_u32s,
          1u);
      const std::size_t mt_cap =
          std::max<std::size_t>(pr.config.staging_capacity, 1u);
      for (std::size_t i = 0u; i < pr.staging.size(); ++i) {
        auto st = _pinned_ext->allocate_pinned_memory<luisa::uint>(
            st_len, staging_opt);
        auto um = _pinned_ext->allocate_pinned_memory<luisa::uint4>(
            mt_cap, PinnedMemoryOption{.write_combined = true});
        auto *p_st = static_cast<luisa::uint *>(st.native_handle());
        auto *p_um = static_cast<luisa::uint4 *>(um.native_handle());
        if (!st || !um || p_st == nullptr || p_um == nullptr) {
          upload_ok = false;
          break;
        }
        pr.staging[i] = std::move(st);
        pr.upload_meta[i] = std::move(um);
        pr.pinned_staging_ptr[i] = p_st;
        pr.pinned_upload_meta_ptr[i] = p_um;
      }
      if (!upload_ok) {
        break;
      }
    }
    if (upload_ok) {
      for (std::size_t i = 0u; i < _meta_ring_size; ++i) {
        auto ptu = _pinned_ext->allocate_pinned_memory<luisa::uint2>(
            pt_update_cap, PinnedMemoryOption{.write_combined = true});
        auto seu = _pinned_ext->allocate_pinned_memory<luisa::uint2>(
            total_slots, PinnedMemoryOption{.write_combined = true});
        auto *p_ptu = static_cast<luisa::uint2 *>(ptu.native_handle());
        auto *p_seu = static_cast<luisa::uint2 *>(seu.native_handle());
        if (!ptu || !seu || p_ptu == nullptr || p_seu == nullptr) {
          upload_ok = false;
          break;
        }
        _page_table_updates[i] = std::move(ptu);
        _slot_epoch_updates[i] = std::move(seu);
        _pinned_page_table_updates_ptr[i] = p_ptu;
        _pinned_slot_epoch_updates_ptr[i] = p_seu;
      }
    }
    if (upload_ok) {
      _use_pinned_upload = true;
    } else {
      for (auto &pr : _pools) {
        for (std::size_t i = 0u; i < pr.staging.size(); ++i) {
          pr.staging[i] = {};
          pr.upload_meta[i] = {};
          pr.pinned_staging_ptr[i] = nullptr;
          pr.pinned_upload_meta_ptr[i] = nullptr;
        }
      }
      for (std::size_t i = 0u; i < _meta_ring_size; ++i) {
        _page_table_updates[i] = {};
        _slot_epoch_updates[i] = {};
        _pinned_page_table_updates_ptr[i] = nullptr;
        _pinned_slot_epoch_updates_ptr[i] = nullptr;
      }
    }

    auto rb_dh = _pinned_ext->allocate_pinned_memory<luisa::uint>(
        total_pages, PinnedMemoryOption{.write_combined = false});
    auto rb_adh = _pinned_ext->allocate_pinned_memory<luisa::uint>(
        total_pages, PinnedMemoryOption{.write_combined = false});
    auto rb_mb = _pinned_ext->allocate_pinned_memory<luisa::uint>(
        bitset_words, PinnedMemoryOption{.write_combined = false});
    auto rb_se = _pinned_ext->allocate_pinned_memory<luisa::uint>(
        total_slots, PinnedMemoryOption{.write_combined = false});
    auto *p_dh = static_cast<luisa::uint *>(rb_dh.native_handle());
    auto *p_adh = static_cast<luisa::uint *>(rb_adh.native_handle());
    auto *p_mb = static_cast<luisa::uint *>(rb_mb.native_handle());
    auto *p_se = static_cast<luisa::uint *>(rb_se.native_handle());
    if (rb_dh && rb_adh && rb_mb && rb_se && p_dh != nullptr &&
        p_adh != nullptr && p_mb != nullptr && p_se != nullptr) {
      _readback_demand_hist = std::move(rb_dh);
      _readback_aux_demand_hist = std::move(rb_adh);
      _readback_miss_bitset = std::move(rb_mb);
      _readback_slot_epoch = std::move(rb_se);
      _pinned_demand_hist_ptr = p_dh;
      _pinned_aux_demand_hist_ptr = p_adh;
      _pinned_miss_bitset_ptr = p_mb;
      _pinned_slot_epoch_ptr = p_se;
      _use_pinned_readback = true;
    }
  }

  if (!_use_pinned_upload) {
    if (_use_host_cached_staging) {
      _use_host_cached_staging = false;
      for (auto &pr : _pools) {
        if (pr.config.dstorage_mode !=
            LuisaVirtualTextureDStorageMode::staging) {
          pr.device_staging.clear();
        }
      }
      _copy_queue_mode = _use_batch_texture_copy
                             ? LuisaVirtualTextureCopyQueueMode::direct
                             : LuisaVirtualTextureCopyQueueMode::off;
      _use_copy_stream =
          (_copy_queue_mode != LuisaVirtualTextureCopyQueueMode::off);
    }
    for (auto &pr : _pools) {
      const std::size_t st_len = std::max<std::size_t>(
          static_cast<std::size_t>(pr.config.staging_capacity) *
              pr.config.tile_staging_u32s,
          1u);
      const std::size_t mt_cap =
          std::max<std::size_t>(pr.config.staging_capacity, 1u);
      for (std::size_t i = 0u; i < pr.staging.size(); ++i) {
        pr.staging[i] = _device.create_buffer<luisa::uint>(st_len);
        pr.upload_meta[i] = _device.create_buffer<luisa::uint4>(mt_cap);
      }
    }
    for (std::size_t i = 0u; i < _meta_ring_size; ++i) {
      _page_table_updates[i] =
          _device.create_buffer<luisa::uint2>(pt_update_cap);
      _slot_epoch_updates[i] = _device.create_buffer<luisa::uint2>(total_slots);
    }
  }
  for (auto &pr : _pools) {
    if (_use_host_cached_staging ||
        pr.config.dstorage_mode == LuisaVirtualTextureDStorageMode::staging) {
      const std::size_t st_len = std::max<std::size_t>(
          static_cast<std::size_t>(pr.config.staging_capacity) *
              pr.config.tile_staging_u32s,
          1u);
      for (std::size_t i = 0u; i < pr.device_staging.size(); ++i) {
        pr.device_staging[i] = _device.create_buffer<luisa::uint>(st_len);
      }
    }
  }
  _stats.active_copy_queue_mode = _copy_queue_mode;

  if (_options.enable_async_worker) {
    _async_slots.resize(_async_batch_slots);
    for (auto &slot : _async_slots) {
      bool pinned_ok = false;
      if (_use_pinned_readback && _pinned_ext != nullptr) {
        auto s_dh = _pinned_ext->allocate_pinned_memory<luisa::uint>(
            total_pages, PinnedMemoryOption{.write_combined = false});
        auto s_mb = _pinned_ext->allocate_pinned_memory<luisa::uint>(
            bitset_words, PinnedMemoryOption{.write_combined = false});
        auto s_se = _pinned_ext->allocate_pinned_memory<luisa::uint>(
            total_slots, PinnedMemoryOption{.write_combined = false});
        auto *pdh = static_cast<luisa::uint *>(s_dh.native_handle());
        auto *pmb = static_cast<luisa::uint *>(s_mb.native_handle());
        auto *pse = static_cast<luisa::uint *>(s_se.native_handle());
        if (s_dh && s_mb && s_se && pdh != nullptr && pmb != nullptr &&
            pse != nullptr) {
          slot.demand_hist = std::move(s_dh);
          slot.miss_bitset = std::move(s_mb);
          slot.slot_epoch = std::move(s_se);
          slot.pinned_demand_hist_ptr = pdh;
          slot.pinned_miss_bitset_ptr = pmb;
          slot.pinned_slot_epoch_ptr = pse;
          pinned_ok = true;
        }
      }
      if (!pinned_ok) {
        slot.fallback_demand_hist.assign(total_pages, 0u);
        slot.fallback_miss_bitset.assign(bitset_words, 0u);
        slot.fallback_slot_epoch.assign(total_slots, 0u);
      }
    }
  }

  _page_evict_owner_mask.assign(total_pages, 0u);
  _page_load_inflight_slot.assign(total_pages, PoolRuntime::kInvalidAsyncSlot);
  _host_page_table.assign(total_pages, 0u);
  _host_demand_hist.assign(total_pages, 0u);
  _host_aux_demand_hist.assign(total_pages, 0u);
  _host_miss_bitset.assign(bitset_words, 0u);
  _host_slot_epoch.assign(total_slots, 0u);
  _host_current_epoch.assign(cfg_count, 0u);
  std::uint64_t host_sync_staging_bytes = 0ull;
  std::uint64_t upload_staging_bytes_total = 0ull;
  std::uint64_t dev_staging_bytes_total = 0ull;
  std::uint64_t upload_meta_bytes_total = 0ull;
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    auto &pr = _pools[p];
    pr.host_slots.assign(pr.config.capacity, vt_invalid_page);
    pr.host_slot_meta.assign(pr.config.capacity, PoolSlotMeta{});
    pr.slot_inflight_owner.assign(pr.config.capacity, PoolRuntime::kInvalidAsyncSlot);
    pr.slot_pin_consumer_seq.assign(pr.config.capacity, 0ull);
    pr.slot_pin_aux_seq.assign(pr.config.capacity, 0ull);
    pr.slot_pin_by_aux.assign(pr.config.capacity, 0u);
    pr.slot_publish_epoch.assign(pr.config.capacity, 0ull);
    pr.last_readback_gpu_epoch = 0u;
    _host_current_epoch[p] = pr.config.eviction_possible ? 2u : 0u;
    const std::size_t st_len = std::max<std::size_t>(
        static_cast<std::size_t>(pr.config.staging_capacity) *
            pr.config.tile_staging_u32s,
        1u);
    const std::size_t mt_cap =
        std::max<std::size_t>(pr.config.staging_capacity, 1u);
    upload_staging_bytes_total +=
        static_cast<std::uint64_t>(pr.staging.size()) * st_len * sizeof(luisa::uint);
    dev_staging_bytes_total +=
        static_cast<std::uint64_t>(pr.device_staging.size()) * st_len *
        sizeof(luisa::uint);
    upload_meta_bytes_total +=
        static_cast<std::uint64_t>(pr.upload_meta.size()) * mt_cap * sizeof(luisa::uint4);
    if (!_use_pinned_upload) {
      pr.host_staging.assign(st_len, 0u);
      host_sync_staging_bytes += static_cast<std::uint64_t>(st_len) * sizeof(luisa::uint);
    }
  }
  _published_gpu_epoch = _host_current_epoch;
  if (!_use_pinned_upload) {
    _host_upload_meta.resize(max_meta_cap);
    _host_page_table_updates.reserve(pt_update_cap);
    _host_slot_epoch_updates.reserve(total_slots);
  }
  const std::uint64_t meta_upd_bytes =
      static_cast<std::uint64_t>(_meta_ring_size) *
      (pt_update_cap + total_slots) * sizeof(luisa::uint2);
  const std::uint64_t resident_dev_meta_bytes =
      (need_weights ? 4u * sizeof(luisa::float4) : 0u) +
      cfg_count * sizeof(VtPoolConfigGpu) +
      desc_count * sizeof(VtImageDescGpu) +
      mip_level_count * sizeof(VtMipLevelGpu) +
      _ptex_faces.size() * sizeof(VtPtexFaceGpu) +
      _ptex_mips.size() * sizeof(VtPtexMipGpu) +
      _ptex_const_faces.size() * sizeof(luisa::float4) +
      (total_pages * 3u + bitset_words + total_slots + cfg_count + decode_words) *
          sizeof(luisa::uint);
  const std::uint64_t sync_rb_bytes =
      (total_pages * 2u + bitset_words + total_slots) * sizeof(luisa::uint);
  std::uint64_t async_rb_pinned_bytes = 0ull;
  std::uint64_t async_rb_host_bytes = 0ull;
  for (const auto &slot : _async_slots) {
    const std::uint64_t b =
        (total_pages + bitset_words + total_slots) * sizeof(luisa::uint);
    if (slot.pinned_demand_hist_ptr != nullptr) {
      async_rb_pinned_bytes += b;
    } else {
      async_rb_host_bytes += b;
    }
  }
  _stats.gpu_allocated_metadata_bytes =
      resident_dev_meta_bytes + upload_staging_bytes_total +
      upload_meta_bytes_total + meta_upd_bytes +
      (_use_pinned_readback ? sync_rb_bytes : 0ull) +
      dev_staging_bytes_total + async_rb_pinned_bytes;
  _stats.device_allocated_vt_bytes =
      _stats.gpu_allocated_atlas_bytes + resident_dev_meta_bytes +
      (_use_pinned_upload
           ? 0ull
           : (upload_staging_bytes_total + upload_meta_bytes_total + meta_upd_bytes)) +
      dev_staging_bytes_total;
  // A deferred cache can already own host-side Ptex hint storage.
  _stats.host_allocated_vt_bytes +=
      (_use_pinned_upload
           ? (upload_staging_bytes_total + upload_meta_bytes_total + meta_upd_bytes)
           : (host_sync_staging_bytes + max_meta_cap * sizeof(luisa::uint4) +
              (pt_update_cap + total_slots) * sizeof(luisa::uint2))) +
      (_use_pinned_readback ? sync_rb_bytes : 0ull) +
      async_rb_pinned_bytes + async_rb_host_bytes +
      static_cast<std::uint64_t>(total_pages * 3u + bitset_words + total_slots) *
          sizeof(luisa::uint) +
      static_cast<std::uint64_t>(_mip_levels.size()) * sizeof(VtMipLevelGpu) +
      static_cast<std::uint64_t>(_page_ever_loaded.size()) +
      static_cast<std::uint64_t>(_pages.size()) *
          (sizeof(VirtualPageMeta) + sizeof(VtPrepackedPageKey) +
           sizeof(std::uint32_t) * 2u) +
      static_cast<std::uint64_t>(total_slots) *
          (sizeof(luisa::uint) + sizeof(PoolSlotMeta) + sizeof(std::uint32_t) +
           sizeof(std::uint64_t) * 2u + sizeof(std::uint8_t));

  if (need_weights) {
    static const std::array<luisa::float4, 4u> weights{
        luisa::make_float4(0.f, 0.f, 0.f, 0.f), luisa::make_float4(1.f, 0.f, 0.f, 0.f),
        luisa::make_float4(0.f, 1.f, 0.f, 0.f), luisa::make_float4(1.f, 1.f, 0.f, 0.f)};
    stream << _linear_weights.copy_from(weights.data());
  }
  stream << _atlas_heap.update()
         << _pool_configs.copy_from(luisa::span{pool_cfg_upload})
         << _image_descs_buffer.copy_from(luisa::span{desc_upload})
         << _mip_levels_buffer.copy_from(luisa::span{_mip_levels})
         << _ptex_faces_buffer.copy_from(luisa::span{_ptex_faces})
         << _ptex_mips_buffer.copy_from(luisa::span{_ptex_mips})
         << _ptex_const_faces_buffer.copy_from(luisa::span{_ptex_const_faces})
         << _page_table.view(0u, _host_page_table.size()).copy_from(luisa::span{_host_page_table})
         << _miss_bitset.copy_from(luisa::span{_host_miss_bitset})
         << _slot_epoch.copy_from(luisa::span{_host_slot_epoch})
         << _current_epoch.copy_from(luisa::span{_host_current_epoch})
         << _demand_hist.copy_from(luisa::span{_host_demand_hist})
         << _aux_demand_hist.copy_from(luisa::span{_host_aux_demand_hist});

  _clear_u32_shader = vt_clear::compile(_device);
  _aux_pair_words = vt_aux_pair_words(total_pages, std::getenv("PSYCLES_VT_AUX_PAIRS"));
  if (_aux_pair_words != 0u) {
    const auto ws = static_cast<std::uint32_t>(_device.compute_warp_size());
    if (ws >= 16u && ws <= 64u && (256u % ws) == 0u) {
      // Two-level LDS privatization: each warp counts its nonzero pages,
      // warp 0 prefix-sums the per-warp totals and issues one global atomic
      // per 256-thread block per grid-stride iteration.
      const std::uint32_t warp_shift =
          static_cast<std::uint32_t>(std::countr_zero(ws));
      const std::uint32_t warp_mask = ws - 1u;
      const std::uint32_t num_warps = 256u / ws;
      _collect_aux_pairs_shader = _device.compile<1>(
          [ws, warp_shift, warp_mask, num_warps](
              BufferVar<luisa::uint> histogram, BufferVar<luisa::uint> pairs,
              UInt capacity, UInt total_pages) noexcept {
            set_block_size(256u, 1u, 1u);
            Shared<luisa::uint> warp_counts{num_warps};
            Shared<luisa::uint> block_base{1u};
            const auto tid = thread_x();
            const auto warp_id = tid >> warp_shift;
            const auto lane_id = tid & warp_mask;
            const auto stride = dispatch_size().x;
            UInt block_start = block_x() * 256u;
            $while(block_start < total_pages) {
              const UInt page_id = block_start + tid;
              Bool active = false;
              UInt count = 0u;
              $if(page_id < total_pages) {
                count = histogram.read(page_id);
                active = count != 0u;
              };
              const auto lane_prefix = warp_prefix_count_bits(active);
              $if(lane_id == ws - 1u) {
                warp_counts[warp_id] =
                    lane_prefix + select(0u, 1u, active);
              };
              sync_block();
              $if(warp_id == 0u) {
                UInt c = 0u;
                $if(lane_id < num_warps) { c = warp_counts[lane_id]; };
                const auto wp = warp_prefix_sum(c);
                $if(lane_id < num_warps) { warp_counts[lane_id] = wp; };
                $if(lane_id == num_warps - 1u) {
                  const auto total = wp + c;
                  $if(total != 0u) {
                    block_base[0u] = pairs.atomic(0u).fetch_add(total);
                  };
                };
              };
              sync_block();
              $if(active) {
                const auto index =
                    block_base[0u] + warp_counts[warp_id] + lane_prefix;
                $if(index < capacity) {
                  pairs.write(1u + index * 2u, page_id);
                  pairs.write(2u + index * 2u, count);
                };
              };
              // Compare the remaining distance before adding to avoid wraparound.
              $if(total_pages - block_start <= stride) { $break; };
              block_start += stride;
            };
          });
    } else {
      _collect_aux_pairs_shader = _device.compile<1>(
          [](BufferVar<luisa::uint> histogram, BufferVar<luisa::uint> pairs,
             UInt capacity, UInt total_pages) noexcept {
            set_block_size(256u, 1u, 1u);
            UInt page_id = dispatch_x();
            const UInt stride = dispatch_size().x;
            $while(page_id < total_pages) {
              const auto count = histogram.read(page_id);
              $if(count != 0u) {
                const auto index = pairs.atomic(0u).fetch_add(1u);
                $if(index < capacity) {
                  pairs.write(1u + index * 2u, page_id);
                  pairs.write(2u + index * 2u, count);
                };
              };
              // Compare the remaining distance before adding to avoid wraparound.
              $if(total_pages - page_id <= stride) { $break; };
              page_id += stride;
            };
          });
    }
  }

  bool need_b4_shader = false;
  bool need_f4_shader = false;
  for (const auto &pr : _pools) {
    if (!pr.config.use_batch_copy_upload) {
      if (pr.config.format == VtTileFormat::rgba8) {
        need_b4_shader = true;
      } else if (pr.config.format == VtTileFormat::float4) {
        need_f4_shader = true;
      }
    }
  }

  if (need_b4_shader) {
    _upload_byte4_shader =
        compile_vt_upload_byte4_shader(_device, "vt_upload_byte4");
  }

  if (need_f4_shader) {
    _upload_float4_shader =
        compile_vt_upload_float4_shader(_device, "vt_upload_float4");
  }

  _apply_page_table_updates_shader = _device.compile<1>(
      [](BufferVar<luisa::uint> page_table,
         BufferVar<luisa::uint2> updates, UInt count) noexcept {
        set_block_size(256u, 1u, 1u);
        const auto x = dispatch_x();
        $if(x < count) {
          const auto u = updates.read(x);
          page_table.write(u.x, u.y);
        };
      },
      make_cost_model_option(_device, "vt_apply_page_table_updates"));

  if (!_pages.empty()) {
    _sample_linear_repeat.emplace(record_linear_repeat_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size,
        decode_words != 0u, "vt_sample_linear_repeat", _warp_size));
    _sample_linear_any_ext.emplace(record_linear_any_ext_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size,
        decode_words != 0u, "vt_sample_linear_any_ext", _warp_size));
    _sample_general.emplace(record_general_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size,
        "vt_sample_general", decode_words != 0u, _warp_size));
    _preflight_demand_callable.emplace(record_preflight_demand_callable(
        _logical_tile_size, "vt_preflight_demand", _warp_size));
    if (luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)) {
      _sample_mip_linear_repeat.emplace(record_mip_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, true,
          "vt_sample_mip_linear_repeat", decode_words != 0u, _warp_size));
      _sample_mip_general.emplace(record_mip_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, false,
          "vt_sample_mip_general", decode_words != 0u, _warp_size));
      _preflight_mip_demand_callable.emplace(
          record_preflight_mip_demand_callable(
              _logical_tile_size, "vt_preflight_mip_demand", _warp_size));
    }
  }
  if (_has_ptex_images) {
    if (_options.mip_mode == LuisaTextureMipMode::anisotropic) {
      const auto max_aniso = std::max(_options.ptex_max_anisotropy, 1u);
      _sample_ptex_aniso.emplace(record_ptex_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, true,
          max_aniso, true, "vt_sample_ptex_aniso", _warp_size));
      _preflight_ptex_aniso.emplace(record_preflight_ptex_demand_callable(
          _logical_tile_size, true, max_aniso, "vt_preflight_ptex_aniso",
          _warp_size));
    } else if (_options.mip_mode == LuisaTextureMipMode::isotropic) {
      _sample_ptex_iso.emplace(record_ptex_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, true, 1u, true,
          "vt_sample_ptex_iso", _warp_size));
      _preflight_ptex_iso.emplace(record_preflight_ptex_demand_callable(
          _logical_tile_size, true, 1u, "vt_preflight_ptex_iso", _warp_size));
    } else {
      _sample_ptex_mip0.emplace(record_ptex_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, false, 1u, true,
          "vt_sample_ptex_mip0", _warp_size));
      _preflight_ptex_mip0.emplace(record_preflight_ptex_demand_callable(
          _logical_tile_size, false, 1u, "vt_preflight_ptex_mip0", _warp_size));
    }
  }

  if (!_pages.empty()) {
    const auto gpu_bc_quality = [&]() noexcept -> VtGpuBcQuality {
      switch (_options.compression_quality) {
        case LuisaVirtualTextureCompressionQuality::fast:
          return VtGpuBcQuality::fast;
        case LuisaVirtualTextureCompressionQuality::high:
          return VtGpuBcQuality::high;
        case LuisaVirtualTextureCompressionQuality::balanced:
        default:
          return VtGpuBcQuality::balanced;
      }
    }();
    const auto gpu_bc_mode = [&]() noexcept -> VtGpuBcMode {
      switch (_tuning.vt_gpu_bc_mode) {
        case LuisaVtGpuBcMode::force_ext:
          return VtGpuBcMode::force_ext;
        case LuisaVtGpuBcMode::force_dsl:
          return VtGpuBcMode::force_dsl;
        case LuisaVtGpuBcMode::off:
          return VtGpuBcMode::off;
        case LuisaVtGpuBcMode::auto_select:
        default:
          return VtGpuBcMode::auto_select;
      }
    }();
    _gpu_bc = std::make_unique<VtGpuBcCompressor>(_device, gpu_bc_mode,
                                                  gpu_bc_quality);
    _stats.gpu_bc_backend = _gpu_bc->backend_name();
    std::vector<VtTileFormat> pool_formats;
    pool_formats.reserve(_pools.size());
    for (const auto &pr : _pools) {
      if (VtGpuBcCompressor::supports_format(pr.config.format)) {
        pool_formats.push_back(pr.config.format);
      }
    }
    _gpu_bc->warmup(pool_formats);
  }

  if (_options.prepack_mode != LuisaVirtualTexturePrepackMode::off) {
    _prepack_cache = std::make_unique<VtPrepackedPageCache>(
        _options.host_prepacked_cache_budget_bytes);
    if (_options.prepack_mode == LuisaVirtualTexturePrepackMode::disk &&
        !_options.prepack_disk_dir.empty()) {
      _prepack_disk = std::make_unique<VtPrepackedDiskStore>(
          _options.prepack_disk_dir);
    }
    if (_options.prepack_warm_on_init && !_pages.empty()) {
      warm_prepack_on_init();
    }
  }

  _profiler = VtProfileRecorder::create(
      _tuning.vt_profile_json_path, _tuning.vt_profile_isolate_pub);
  register_timeline_labels_if_active();
  const auto before_sync = InitClock::now();
  stream << synchronize();
  if (prepared->profile_init) {
    const auto ready = InitClock::now();
    LUISA_INFO(
        "PSYCLES_VT_INIT_JSON={{\"parallel_probe\":{},\"probe_thread_limit\":{},"
        "\"sources\":{},\"ptex_probes\":{},\"ptex_layouts\":{},\"ptex_pages\":{},"
        "\"probe_ms\":{:.3f},\"sources_including_probes_ms\":{:.3f},"
        "\"ptex_layout_ms\":{:.3f},\"cpu_prepare_ms\":{:.3f},"
        "\"device_setup_ms\":{:.3f},\"final_sync_ms\":{:.3f},\"wall_ms\":{:.3f}}}",
        parallel_probe, parallel_probe ? probe_limit : 1u, _sources.size(), prepared->probe_count,
        _ptex_source_paths.size(), _ptex_pages.size(), prepared->probe_ms, prepared->sources_ms,
        prepared->layout_ms, prepared->prepare_ms, init_ms(cpu_ready, before_sync),
        init_ms(before_sync, ready), prepared->prepare_ms + init_ms(cpu_ready, ready));
  }
  init_ptex_reuse(*this);
  const bool regular = _options.pack_regular_images && !_options.native_page_file.empty() &&
      _options.prepack_mode == LuisaVirtualTexturePrepackMode::off;
  const bool native = std::any_of(_sources.begin(), _sources.end(), native_page_source);
  if (_options.enable_async_worker && !_options.native_page_file.empty()) {
    LUISA_WARNING("VT demand packs require synchronous cache service, using source images.");
  }
  const bool native_cache = !_options.enable_async_worker && (regular || native);
  auto &host_cap = _options.host_decoded_cache_budget_bytes;
  const bool automatic_host = host_cap == LuisaVirtualTextureCacheOptions::automatic_host_budget;
  std::optional<std::uint64_t> available_host;
  if (automatic_host || native_cache) {
    // Query after atlas allocation so shared heaps and driver commit
    // are charged only once, including when the GPU budget was fixed.
    if (const auto memory = _device.query<luisa::compute::DeviceMemoryInfo>()) {
      available_host = memory->system_available_bytes;
    }
  }
  if (automatic_host) {
    const bool mips = luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode);
    std::uint64_t decoded = 0u;
    for (const auto &s : _sources) {
      if (s.load_failed || s.force_direct || s.is_ptex || native_page_source(s) || s.copy_blocks) continue;
      const bool floats = s.storage == io::DecodedImageStorage::float32 || s.probed_info.is_floating_point;
      const auto levels = mips ? vt_compute_mip_count(s.width, s.height) : 1u;
      decoded = saturating_add_u64(decoded,
          vt_decoded_level_bytes(s.width, s.height, floats, 0u, levels));
    }
    const auto future = saturating_add_u64(
        ledger.stage_d_steady_bytes(), ledger.stage_d_transient_scratch_bytes);
    host_cap = plan_vt_host_cache(host_cap, decoded, available_host, future);
    LUISA_INFO("[ResidencyPlanner] VT host auto: limit={} regular={} available={} known={} reserve={}",
               host_cap, decoded, available_host.value_or(0u), available_host.has_value(), future);
  }
  if (native_cache) {
    const auto available = available_host.value_or(0u);
    const bool pressure = std::any_of(_pools.begin(), _pools.end(),
        [](const auto &p) { return p.config.eviction_possible; });
    const auto budget = vt_native_budget(_options.host_decoded_cache_budget_bytes, available,
        _options.gpu_cache_budget_bytes, _options.native_page_limit_bytes, native && pressure);
    if (budget || !_options.native_page_file.empty()) {
      const auto ceiling = budget ? vt_native_reuse_limit(
          _options.host_decoded_cache_budget_bytes, available, _options.native_page_limit_bytes) : 0u;
      _native_pages = std::make_unique<VtNativePages>(budget, ceiling);
      const auto open_start = InitClock::now();
      // Opening independent immutable packs is safe by default. Respect
      // an explicit serial compile and fall back to it on unknown RAM.
      const bool parallel_packs = parallel_probe || !std::getenv("PSYCLES_PARALLEL_COMPILE");
      if (!_options.native_page_file.empty() &&
          !_native_pages->open(io::image_path_from_utf8(_options.native_page_file),
                               _options.native_pack_limit_bytes, false, regular,
                               parallel_packs ? probe_limit : 1u, available / 16u)) {
        LUISA_WARNING("VT demand pack unavailable, reading source tiles on demand.");
      }
      LUISA_INFO("VT native EXR pages: host_budget={} available={} recording={} indexed={} "
                 "regular={} reuse_limit={} open_ms={:.3f} scan_width={}",
                 budget, available, _native_pages->writing(), _native_pages->indexed(), regular, ceiling,
                 init_ms(open_start, InitClock::now()), _native_pages->scan_width());
      if (!_options.native_warm_file.empty() && _native_pages->indexed() == 0u)
        warm_native_pages();
    }
  }
}

void VirtualTextureCache::Impl::sync_prepack_stats() noexcept {
  if (_prepack_cache) {
    const auto s = _prepack_cache->stats();
    _stats.prepack_hits = s.hits;
    _stats.prepack_misses = s.misses;
    _stats.prepack_evictions = s.evictions;
    _stats.prepack_resident_bytes = s.resident_bytes;
    _stats.peak_prepack_resident_bytes =
        std::max(_stats.peak_prepack_resident_bytes, s.resident_bytes);
  }
}

void VirtualTextureCache::Impl::warm_prepack_on_init() noexcept {
  if (!_prepack_cache || _pages.empty()) {
    return;
  }
  const std::uint32_t P = _physical_tile_size;
  const std::uint64_t saved_decode_evictions = _stats.host_decode_evictions;

  if (_options.prepack_mode == LuisaVirtualTexturePrepackMode::disk &&
      _prepack_disk && _prepack_disk->enabled()) {
    // A disk file holds one mip/extension of one source. Collect missing
    // files by source so we only decode the image once, even for many mips.
    std::vector<std::vector<std::size_t>> missing(_sources.size());
    for (std::size_t pid = 0u; pid < _pages.size(); ++pid) {
      const auto &pm = _pages[pid];
      if (pm.is_ptex) {
        continue;
      }
      const auto &key = _page_prepack_keys[pid].image;
      if (pid != 0u && _page_prepack_keys[pid - 1u].image == key) {
        continue;
      }
      if (!_prepack_disk->has_valid_file(key, pm.tiles_x, pm.tiles_y)) {
        missing[pm.source_index].push_back(pid);
      }
    }

    // Keep parallel decoding within the decoded-image budget. An oversized
    // source runs alone. A zero budget retains the unlimited-cache behavior.
    const auto limit = _options.host_decoded_cache_budget_bytes;
    std::vector<std::uint32_t> batch;
    std::uint64_t bytes = 0u;
    auto flush = [&]() noexcept {
      if (batch.empty()) {
        return;
      }
      trim_host_decoded_cache(batch, bytes);
      std::vector<std::uint32_t> undecoded;
      for (const auto index : batch) {
        if (!_sources[index].has_mip()) {
          undecoded.push_back(index);
        }
      }
      decode_sources_batch(undecoded);
      for (const auto index : batch) {
        const auto &src = _sources[index];
        if (!src.has_mip() || src.load_failed) {
          continue;
        }
        for (const auto pid : missing[index]) {
          const auto &pm = _pages[pid];
          const auto &key = _page_prepack_keys[pid].image;
          if (_prepack_disk->has_valid_file(key, pm.tiles_x, pm.tiles_y)) {
            continue;
          }
          const auto mv = source_mip_view(src, pm.mip_level);
          if (_prepack_disk->ensure_image_file(
                  key, mv.unorm8_pixels, mv.float_pixels, pm.tiles_x, pm.tiles_y,
                  _gpu_bc.get())) {
            ++_stats.prepack_disk_writes;
          }
        }
      }
      batch.clear();
      bytes = 0u;
    };
    for (std::uint32_t i = 0u; i < missing.size(); ++i) {
      const auto &src = _sources[i];
      if (missing[i].empty() || src.load_failed) {
        continue;
      }
      const auto levels = luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)
                              ? (src.blocks.levels ? src.blocks.levels
                                                   : vt_compute_mip_count(src.width, src.height))
                              : 1u;
      const auto stride = src.storage == io::DecodedImageStorage::unorm8 ? 4u : 16u;
      std::uint64_t size = 0u;
      for (std::uint32_t m = 0u; m < levels; ++m) {
        size += static_cast<std::uint64_t>(vt_mip_extent(src.width, m)) *
                vt_mip_extent(src.height, m) * stride;
      }
      if (limit && (bytes >= limit || size > limit - bytes)) {
        flush();
      }
      batch.push_back(i);
      bytes += size;
    }
    flush();
    trim_host_decoded_cache(std::span<const std::uint32_t>{});
  } else {
    std::vector<std::uint32_t> all_virtual_sources;
    for (std::uint32_t si = 0u; si < _sources.size(); ++si) {
      const auto &src = _sources[si];
      if (!src.load_failed && !src.force_direct && !src.has_mip()) {
        all_virtual_sources.push_back(si);
      }
    }
    if (!all_virtual_sources.empty()) {
      decode_sources_batch(all_virtual_sources);
    }
  }

  // Pack warm tiles up to host_prepacked_cache_budget_bytes across virtual pages.
  const std::uint64_t budget = _options.host_prepacked_cache_budget_bytes;
  if (budget > 0ull) {
    std::uint64_t packed_bytes = 0ull;
    constexpr std::size_t kWarmBatch = 256u;
    std::size_t max_tb = 1u;
    for (const auto &pr : _pools) {
      max_tb = std::max<std::size_t>(max_tb, pr.config.tile_bytes);
    }
    std::vector<std::uint8_t> scratch;
    for (std::size_t base = 0u; base < _pages.size() && packed_bytes < budget;
         base += kWarmBatch) {
      const std::size_t count = std::min(kWarmBatch, _pages.size() - base);
      scratch.resize(count * max_tb);
      std::array<std::uint8_t, kWarmBatch> skipped{};
      psycles::parallel_for(count, [&](std::size_t off) {
        const std::size_t pid = base + off;
        const auto &pm = _pages[pid];
        const auto &src = _sources[pm.source_index];
        std::uint8_t *dst = scratch.data() + off * max_tb;
        const std::size_t tb = _pools[pm.pool_index].config.tile_bytes;
        if (!pm.is_ptex &&
            _options.prepack_mode == LuisaVirtualTexturePrepackMode::disk &&
            _prepack_disk &&
            _prepack_disk->has_valid_file(_page_prepack_keys[pid].image,
                                          pm.tiles_x, pm.tiles_y)) {
          if (_prepack_disk->read_single_page(
                  _page_prepack_keys[pid], pm.tiles_x, pm.tiles_y,
                  std::span<std::uint8_t>{dst, tb})) {
            return;
          }
        }
        if (pm.is_ptex && pm.ptex_page_index < _ptex_pages.size()) {
          std::string pack_err;
          if (!vt_pack_ptex_page(
                  _ptex_ctx, _ptex_source_paths,
                  _ptex_pages[pm.ptex_page_index], _ptex_shelf_slots, P,
                  _logical_tile_size, _tile_border, pm.format,
                  std::span<std::uint8_t>{dst, tb}, nullptr, &pack_err)) {
            record_fatal_error(pack_err);
          }
        } else if (!src.has_mip() || src.load_failed) {
          // A failed disk read with an evicted source is an ordinary demand
          // miss. Do not cache texels built from an empty pixel buffer.
          skipped[off] = 1u;
        } else {
          const auto mv = source_mip_view(src, pm.mip_level);
          vt_pack_tile_formatted(
              mv.unorm8_pixels, mv.float_pixels, mv.width, mv.height,
              pm.tile_x, pm.tile_y, pm.extension, P, _logical_tile_size,
              _tile_border, pm.format, std::span<std::uint8_t>{dst, tb});
        }
      });
      for (std::size_t off = 0u; off < count; ++off) {
        if (skipped[off]) {
          continue;
        }
        const std::size_t pid = base + off;
        const std::size_t tb =
            _pools[_pages[pid].pool_index].config.tile_bytes;
        if (packed_bytes + tb > budget) {
          break;
        }
        const std::uint8_t *dst = scratch.data() + off * max_tb;
        if (_prepack_cache->insert_warm_tile(
                _page_prepack_keys[pid],
                std::span<const std::uint8_t>{dst, tb}, false)) {
          packed_bytes += tb;
        } else {
          packed_bytes = budget;
          break;
        }
      }
    }
  }
  // Warm-init cost belongs to initialization rather than render integration time.
  _stats.decode_ms = 0.0;
  _stats.prepack_disk_ms = 0.0;
  if (_gpu_bc) {
    _gpu_bc->reset_stats();
  }
  _stats.host_decode_evictions = saved_decode_evictions;
  sync_prepack_stats();
}

DirectPtexStore::Impl::Impl(
    Device device,
    Stream &stream,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
    std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
    LuisaTextureMipMode mip_mode,
    std::uint32_t physical_tile_size,
    std::vector<std::string> &diagnostics,
    std::uint32_t ptex_max_anisotropy)
    : _device{std::move(device)},
      _mip_mode{mip_mode},
      _ptex_max_anisotropy{std::max(ptex_max_anisotropy, 1u)},
      _physical_tile_size{std::clamp(
          std::bit_ceil(std::clamp(physical_tile_size, 32u, 256u)),
          32u, 256u)},
      _tile_border{vt_border_size},
      _logical_tile_size{_physical_tile_size - 2u * _tile_border} {
  std::unordered_map<std::uint64_t, std::uint32_t> id_to_ptex;
  struct DirectPtexSource {
    contract::ImageId id{};
    std::string source_path;
    VtTileFormat format{VtTileFormat::rgba8};
    std::uint32_t face_count{};
    std::uint8_t u_bm{};
    std::uint8_t v_bm{};
    std::uint32_t face_offset{};
    std::uint32_t mip_offset{};
    std::uint32_t mip_count{};
    std::uint32_t page_begin{};
    std::uint32_t page_count{};
    bool load_failed{false};
  };
  std::vector<DirectPtexSource> sources;
  for (const auto &img : probed_images) {
    if (!img.is_ptex) {
      continue;
    }
    const std::uint32_t idx = static_cast<std::uint32_t>(sources.size());
    id_to_ptex.emplace(img.id.value, idx);
    DirectPtexSource s;
    s.id = img.id;
    s.source_path = img.source_path;
    s.load_failed = img.load_failed;
    if (!s.load_failed) {
      PtexProbedMetadata pm{};
      std::string err;
      if (!vt_probe_ptex_metadata(s.source_path, pm, &err)) {
        s.load_failed = true;
        diagnostics.push_back(
            "DirectPtexStore failed to probe '" + s.source_path + "': " + err);
      } else {
        s.format = pm.format;
        s.face_count = pm.face_count;
        s.u_bm = pm.u_border_mode;
        s.v_bm = pm.v_border_mode;
      }
    }
    sources.push_back(std::move(s));
  }
  if (sources.empty()) {
    return;
  }

  _descs.resize(svm_image_handles.size());
  std::vector<std::uint32_t> binding_source_idx(
      svm_image_handles.size(), std::numeric_limits<std::uint32_t>::max());
  std::array<std::vector<std::uint32_t>, kVtTileFormatCount> sources_by_fmt;
  std::vector<std::uint8_t> source_queued(sources.size(), 0u);
  for (std::size_t i = 0u; i < svm_image_handles.size(); ++i) {
    const auto &h = svm_image_handles[i];
    const auto &b = svm_image_bindings[i];
    auto &desc = _descs[i];
    desc.direct_texture_slot = b.texture_slot;
    const auto interp = b.sampler & cycles_svm_image_interpolation_mask;
    const bool is_ptex = (b.sampler & cycles_svm_image_ptex_flag) != 0u;
    if (h.nishita || !is_ptex) {
      continue;
    }
    const auto it = id_to_ptex.find(h.resource_id);
    if (it == id_to_ptex.end() || sources[it->second].load_failed) {
      desc.flags = (interp & 0x3u) | vt_desc_flag_ptex | vt_desc_flag_load_failed;
      continue;
    }
    const std::uint32_t sidx = it->second;
    const auto &s = sources[sidx];
    _has_ptex_images = true;
    desc.width = s.face_count;
    desc.height = 1u;
    desc.flags = (interp & 0x3u) | vt_desc_flag_ptex |
                 (s.format == VtTileFormat::float4 ? vt_desc_flag_float4 : 0u);
    desc.pad0 = static_cast<luisa::uint>(s.u_bm) |
                (static_cast<luisa::uint>(s.v_bm) << 2u);
    binding_source_idx[i] = sidx;
    if (source_queued[sidx] == 0u) {
      source_queued[sidx] = 1u;
      sources_by_fmt[static_cast<std::size_t>(s.format)].push_back(sidx);
    }
  }
  if (!_has_ptex_images) {
    return;
  }

  std::vector<PtexPageDesc> ptex_pages;
  std::vector<PtexShelfSlot> ptex_shelf_slots;
  std::vector<std::uint32_t> source_pool_idx(sources.size(), 0u);
  std::uint32_t page_cursor = 0u;
  for (std::size_t fi = 0u; fi < kVtTileFormatCount; ++fi) {
    const auto &fmt_sources = sources_by_fmt[fi];
    if (fmt_sources.empty()) {
      continue;
    }
    const auto fmt = static_cast<VtTileFormat>(fi);
    const std::uint32_t pool_idx = static_cast<std::uint32_t>(_pools.size());
    _pools.emplace_back();
    auto &pc = _pools.back();
    pc.format = fmt;
    pc.swizzle = vt_tile_format_swizzle(fmt);
    pc.is_high_precision = vt_tile_format_is_high_precision(fmt);
    pc.atlas_storage = vt_tile_format_storage(fmt);
    pc.tile_bytes = vt_tile_format_bytes(_physical_tile_size, fmt);
    pc.tile_staging_u32s =
        (pc.tile_bytes + static_cast<std::uint32_t>(sizeof(luisa::uint)) - 1u) /
        static_cast<std::uint32_t>(sizeof(luisa::uint));
    pc.page_begin = page_cursor;

    for (const std::uint32_t sidx : fmt_sources) {
      source_pool_idx[sidx] = pool_idx;
      const std::uint32_t psrc_idx =
          static_cast<std::uint32_t>(_ptex_source_paths.size());
      _ptex_source_paths.push_back(sources[sidx].source_path);
      PtexLayoutBuildResult layout{};
      vt_build_ptex_source_layout(
          _ptex_ctx, sidx, psrc_idx, sources[sidx].source_path, _mip_mode,
          _physical_tile_size, _logical_tile_size, _ptex_faces, _ptex_mips,
          _ptex_const_faces, ptex_pages, ptex_shelf_slots, layout, diagnostics);
      sources[sidx].face_offset = layout.face_offset;
      sources[sidx].face_count = layout.face_count;
      sources[sidx].mip_offset = layout.mip_offset;
      sources[sidx].mip_count = layout.mip_count;
      sources[sidx].page_begin = layout.page_begin;
      sources[sidx].page_count = layout.page_count;
      const std::int64_t shift = static_cast<std::int64_t>(page_cursor) -
                                 static_cast<std::int64_t>(layout.page_begin);
      for (std::uint32_t mi = 0u; mi < layout.mip_count; ++mi) {
        auto &mr = _ptex_mips[layout.mip_offset + mi];
        mr.page_offset = static_cast<luisa::uint>(
            static_cast<std::int64_t>(mr.page_offset) + shift);
      }
      page_cursor += layout.page_count;
    }
    pc.page_end = page_cursor;
    pc.virtual_pages = pc.page_end - pc.page_begin;
  }

  for (std::size_t i = 0u; i < svm_image_handles.size(); ++i) {
    const auto sidx = binding_source_idx[i];
    if (sidx != std::numeric_limits<std::uint32_t>::max()) {
      _descs[i].page_table_offset = sources[sidx].face_offset;
      _descs[i].width = sources[sidx].face_count;
      _descs[i].pool_index = source_pool_idx[sidx];
    }
  }

  _total_pages = ptex_pages.size();
  _total_const_faces = _ptex_const_faces.size();

  std::uint32_t next_bindless_slot = 0u;
  std::vector<luisa::uint> page_table_host(
      std::max<std::size_t>(page_cursor, 1u), 0u);
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    auto &pc = _pools[p];
    vt_init_pool_geometry(_device, pc, _physical_tile_size, pc.virtual_pages,
                          pc.virtual_pages, next_bindless_slot);
    for (std::uint32_t pid = pc.page_begin; pid < pc.page_end; ++pid) {
      const std::uint32_t slot = pid - pc.page_begin;
      page_table_host[pid] = vt_page_resident_bit | slot;
    }
  }

  const auto heap_slots = std::max<std::uint32_t>(next_bindless_slot, 1u);
  _atlas_heap = _device.create_bindless_array(heap_slots);
  for (const auto &pc : _pools) {
    for (std::size_t a = 0u; a < pc.atlases.size(); ++a) {
      const auto slot_base =
          pc.bindless_base + static_cast<std::uint32_t>(a) * 2u;
      _atlas_heap.emplace_on_update(slot_base, pc.atlases[a],
                                    Sampler::linear_point_edge());
      _atlas_heap.emplace_on_update(slot_base + 1u, pc.atlases[a],
                                    Sampler::point_edge());
      _allocated_vram_bytes += luisa::compute::pixel_storage_size(
          pc.atlas_storage,
          luisa::make_uint3(pc.atlas_widths[a], pc.atlas_heights[a], 1u));
    }
  }

  const auto cfg_count = std::max<std::size_t>(_pools.size(), 1u);
  const auto desc_count = std::max<std::size_t>(_descs.size(), 1u);
  if (_ptex_faces.empty()) {
    _ptex_faces.push_back(VtPtexFaceGpu{});
  }
  if (_ptex_mips.empty()) {
    _ptex_mips.push_back(VtPtexMipGpu{});
  }
  if (_ptex_const_faces.empty()) {
    _ptex_const_faces.push_back(luisa::make_float4(0.0f));
  }
  std::vector<VtPoolConfigGpu> cfg_upload(cfg_count);
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    cfg_upload[p] = vt_make_pool_config_gpu(_pools[p]);
  }
  std::vector<VtImageDescGpu> desc_upload(desc_count);
  if (!_descs.empty()) {
    std::copy(_descs.begin(), _descs.end(), desc_upload.begin());
  }
  _pool_configs = _device.create_buffer<VtPoolConfigGpu>(cfg_count);
  _image_descs_buffer = _device.create_buffer<VtImageDescGpu>(desc_count);
  _ptex_faces_buffer =
      _device.create_buffer<VtPtexFaceGpu>(_ptex_faces.size());
  _ptex_mips_buffer = _device.create_buffer<VtPtexMipGpu>(_ptex_mips.size());
  _ptex_const_faces_buffer =
      _device.create_buffer<luisa::float4>(_ptex_const_faces.size());
  _page_table = _device.create_buffer<luisa::uint>(page_table_host.size());
  _dummy_u32 = _device.create_buffer<luisa::uint>(1u);
  const luisa::uint zero_u32 = 0u;

  stream << _atlas_heap.update()
         << _pool_configs.copy_from(luisa::span{cfg_upload})
         << _image_descs_buffer.copy_from(luisa::span{desc_upload})
         << _ptex_faces_buffer.copy_from(luisa::span{_ptex_faces})
         << _ptex_mips_buffer.copy_from(luisa::span{_ptex_mips})
         << _ptex_const_faces_buffer.copy_from(luisa::span{_ptex_const_faces})
         << _page_table.copy_from(luisa::span{page_table_host})
         << _dummy_u32.copy_from(&zero_u32)
         << synchronize();

#ifdef PSYCLES_HAS_PTEX
  if (!ptex_pages.empty()) {
    bool need_upload_byte4 = false;
    bool need_upload_float4 = false;
    for (const auto &pc : _pools) {
      if (pc.virtual_pages == 0u || pc.atlases.empty()) {
        continue;
      }
      if (pc.format == VtTileFormat::float4) {
        need_upload_float4 = true;
      } else {
        need_upload_byte4 = true;
      }
    }
    VtUploadByte4Shader upload_byte4;
    if (need_upload_byte4) {
      upload_byte4 =
          compile_vt_upload_byte4_shader(_device, "vt_ptex_upload_byte4");
    }
    VtUploadFloat4Shader upload_float4;
    if (need_upload_float4) {
      upload_float4 =
          compile_vt_upload_float4_shader(_device, "vt_ptex_upload_float4");
    }

    constexpr std::uint32_t kSlabPages = 512u;
    std::uint32_t max_tile_u32s = 1u;
    for (const auto &pc : _pools) {
      max_tile_u32s = std::max(max_tile_u32s, pc.tile_staging_u32s);
    }
    auto staging_buf = _device.create_buffer<luisa::uint>(
        static_cast<std::size_t>(kSlabPages) * max_tile_u32s);
    auto meta_buf = _device.create_buffer<luisa::uint4>(kSlabPages);
    luisa::vector<luisa::uint> host_staging;
    luisa::vector<luisa::uint4> host_meta;

    std::vector<Ptex::PtexTexture *> preopened_txs(_ptex_source_paths.size(), nullptr);
    {
      std::lock_guard lock(_ptex_ctx.io_mtx);
      if (_ptex_ctx.cache == nullptr) {
        _ptex_ctx.cache = Ptex::PtexCache::create(64, 2048ull << 20, false);
      }
    }
    for (std::size_t si = 0u; si < _ptex_source_paths.size(); ++si) {
      Ptex::String perr;
      preopened_txs[si] =
          _ptex_ctx.cache != nullptr
              ? _ptex_ctx.cache->get(_ptex_source_paths[si].c_str(), perr)
              : Ptex::PtexTexture::open(_ptex_source_paths[si].c_str(), perr, false);
      if (preopened_txs[si] == nullptr) {
        diagnostics.push_back(
            "DirectPtexStore failed to open '" + _ptex_source_paths[si] +
            "': " + perr.c_str());
      }
    }
    struct PreopenedTxCleanup {
      std::vector<Ptex::PtexTexture *> *vec;
      ~PreopenedTxCleanup() {
        for (auto *t : *vec) {
          if (t != nullptr) {
            t->release();
          }
        }
      }
    } preopened_cleanup{&preopened_txs};

    for (std::size_t p = 0u; p < _pools.size(); ++p) {
      const auto &pc = _pools[p];
      if (pc.virtual_pages == 0u || pc.atlases.empty()) {
        continue;
      }
      const std::uint32_t tile_bytes = pc.tile_bytes;
      const std::uint32_t tile_u32s = pc.tile_staging_u32s;
      const std::size_t num_atlases = pc.atlases.size();
      host_staging.resize(static_cast<std::size_t>(kSlabPages) * tile_u32s);

      for (std::uint32_t offset = 0u; offset < pc.virtual_pages;
           offset += kSlabPages) {
        const std::uint32_t count =
            std::min(kSlabPages, pc.virtual_pages - offset);
        const auto pack_t0 = std::chrono::steady_clock::now();
        std::mutex pack_err_mtx;
        std::string first_pack_err;
        psycles::parallel_for(count, [&](std::size_t k) {
          const std::uint32_t slot = offset + static_cast<std::uint32_t>(k);
          const std::uint32_t pid = pc.page_begin + slot;
          std::uint8_t *dst =
              reinterpret_cast<std::uint8_t *>(host_staging.data()) +
              k * tile_bytes;
          const auto &pd = ptex_pages[pid];
          Ptex::PtexTexture *ptx =
              (pd.source_index < preopened_txs.size())
                  ? preopened_txs[pd.source_index]
                  : nullptr;
          std::string pack_err;
          if (!vt_pack_ptex_page(
                  _ptex_ctx, _ptex_source_paths, pd, ptex_shelf_slots,
                  _physical_tile_size, _logical_tile_size, _tile_border,
                  pc.format, std::span<std::uint8_t>{dst, tile_bytes}, ptx,
                  &pack_err)) {
            std::lock_guard lock{pack_err_mtx};
            if (first_pack_err.empty()) {
              first_pack_err = std::move(pack_err);
            }
          }
        });
        if (!first_pack_err.empty()) {
          diagnostics.push_back(std::move(first_pack_err));
        }
        const auto pack_t1 = std::chrono::steady_clock::now();
        _pack_ms +=
            std::chrono::duration<double, std::milli>(pack_t1 - pack_t0).count();

        struct AtlasItem {
          std::uint32_t atlas_idx{};
          luisa::uint4 meta{};
        };
        std::vector<std::vector<luisa::uint4>> per_atlas_meta(num_atlases);
        for (std::uint32_t k = 0u; k < count; ++k) {
          const std::uint32_t slot = offset + k;
          const std::uint32_t atlas_idx =
              (num_atlases > 1u) ? (slot >> pc.slots_per_atlas_log2) : 0u;
          const std::uint32_t in_atlas =
              (num_atlases > 1u) ? (slot & pc.slots_per_atlas_mask) : slot;
          const std::uint32_t stx = in_atlas & pc.atlas_tiles_x_mask;
          const std::uint32_t sty = in_atlas >> pc.atlas_tiles_x_log2;
          per_atlas_meta[atlas_idx].push_back(luisa::make_uint4(
              k, stx * _physical_tile_size, sty * _physical_tile_size, 0u));
        }
        host_meta.clear();
        std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges(
            num_atlases, {0u, 0u});
        for (std::size_t a = 0u; a < num_atlases; ++a) {
          ranges[a].first = static_cast<std::uint32_t>(host_meta.size());
          ranges[a].second =
              static_cast<std::uint32_t>(per_atlas_meta[a].size());
          host_meta.insert(host_meta.end(), per_atlas_meta[a].begin(),
                           per_atlas_meta[a].end());
        }

        const auto up_t0 = std::chrono::steady_clock::now();
        stream << staging_buf.view(0u, static_cast<std::size_t>(count) * tile_u32s)
                      .copy_from(host_staging.data())
               << meta_buf.view(0u, host_meta.size())
                      .copy_from(host_meta.data());
        for (std::size_t a = 0u; a < num_atlases; ++a) {
          if (ranges[a].second == 0u) {
            continue;
          }
          if (pc.format == VtTileFormat::float4) {
            stream << upload_float4(
                pc.atlases[a], luisa::compute::ByteBufferView{staging_buf},
                meta_buf, ranges[a].first, _physical_tile_size)
                          .dispatch(_physical_tile_size, _physical_tile_size,
                                    ranges[a].second);
          } else {
            stream << upload_byte4(pc.atlases[a], staging_buf, meta_buf,
                                   ranges[a].first, _physical_tile_size)
                          .dispatch(_physical_tile_size, _physical_tile_size,
                                    ranges[a].second);
          }
        }
        stream << synchronize();
        const auto up_t1 = std::chrono::steady_clock::now();
        _upload_ms +=
            std::chrono::duration<double, std::milli>(up_t1 - up_t0).count();
      }
    }
  }
#endif

  const auto ptex_warp_size = _device.compute_warp_size();
  if (_mip_mode == LuisaTextureMipMode::anisotropic) {
    _sample_ptex_aniso.emplace(VirtualTextureCache::Impl::record_ptex_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size, true,
        _ptex_max_anisotropy, false, "direct_ptex_sample_aniso",
        ptex_warp_size));
  } else if (_mip_mode == LuisaTextureMipMode::isotropic) {
    _sample_ptex_iso.emplace(VirtualTextureCache::Impl::record_ptex_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size, true, 1u, false,
        "direct_ptex_sample_iso", ptex_warp_size));
  } else {
    _sample_ptex_mip0.emplace(VirtualTextureCache::Impl::record_ptex_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size, false, 1u, false,
        "direct_ptex_sample_mip0", ptex_warp_size));
  }
  LUISA_INFO(
      "DirectPtexStore: pages={} const_faces={} vram_mib={:.2f} pack_ms={:.2f} upload_ms={:.2f}",
      _total_pages, _total_const_faces,
      static_cast<double>(_allocated_vram_bytes) / (1024.0 * 1024.0),
      _pack_ms, _upload_ms);
}

DirectPtexStore::DirectPtexStore(
    Device device,
    Stream &stream,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
    std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
    LuisaTextureMipMode mip_mode,
    std::uint32_t physical_tile_size,
    std::vector<std::string> &diagnostics,
    std::uint32_t ptex_max_anisotropy)
    : _impl{std::make_unique<Impl>(
          std::move(device), stream, probed_images, svm_image_handles,
          svm_image_bindings, mip_mode, physical_tile_size, diagnostics,
          ptex_max_anisotropy)} {}

DirectPtexStore::~DirectPtexStore() noexcept = default;

std::shared_ptr<DirectPtexStore> DirectPtexStore::create(
    Device &device,
    Stream &stream,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
    std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
    LuisaTextureMipMode mip_mode,
    std::uint32_t physical_tile_size,
    std::vector<std::string> &diagnostics,
    std::uint32_t ptex_max_anisotropy) {
  auto store = std::make_shared<DirectPtexStore>(
      device, stream, probed_images, svm_image_handles, svm_image_bindings,
      mip_mode, physical_tile_size, diagnostics, ptex_max_anisotropy);
  if (!store->has_ptex_images()) {
    return nullptr;
  }
  return store;
}

bool DirectPtexStore::has_ptex_images() const noexcept {
  return _impl && _impl->_has_ptex_images;
}
LuisaTextureMipMode DirectPtexStore::mip_mode() const noexcept {
  return _impl ? _impl->_mip_mode : LuisaTextureMipMode::mip0;
}
std::uint64_t DirectPtexStore::allocated_vram_bytes() const noexcept {
  return _impl ? _impl->_allocated_vram_bytes : 0ull;
}
std::uint64_t DirectPtexStore::total_pages() const noexcept {
  return _impl ? _impl->_total_pages : 0ull;
}
std::uint64_t DirectPtexStore::total_const_faces() const noexcept {
  return _impl ? _impl->_total_const_faces : 0ull;
}
double DirectPtexStore::pack_ms() const noexcept {
  return _impl ? _impl->_pack_ms : 0.0;
}
double DirectPtexStore::upload_ms() const noexcept {
  return _impl ? _impl->_upload_ms : 0.0;
}

} // namespace psycles::luisa_backend::detail
