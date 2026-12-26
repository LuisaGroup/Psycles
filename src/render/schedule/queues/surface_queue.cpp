#include <psycles/platform/host_profiler.h>
#include "../../world/geometry/indexed_quad_access.h"
#include "surface_queue.h"

#include "../../shaders/context/shader_identity.h"
#include "surface_sort.h"
#include "warp_append_task_queue.h"

#include <psycles/core/parallel.h>
#include <psycles/platform/cost_model.h>
#include <psycles/render/shaders/context/shader.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <luisa/coro/radix_sort.h>

namespace psycles::render::detail {
namespace {

constexpr auto surface_sort_schema = "org.psycles.wavefront.surface_sort";
constexpr auto main_ray_sort_schema = "org.psycles.wavefront.main_ray_sort";
constexpr unsigned main_ray_sort_min_frames = 1024u;

struct ResumeSortDomain {
  const char *schema;
  const char *batch;
  const char *key;
  const char *profile;
};
constexpr ResumeSortDomain material_sort_domain{
    surface_sort_schema, "org.psycles.wavefront.surface_sort.batch.v1", "shader", "psycles_surface_sort"};
constexpr ResumeSortDomain main_ray_sort_domain{
    main_ray_sort_schema, "org.psycles.wavefront.main_ray_sort.batch.v1",
    "spatial_key", "psycles_main_spatial_ray_sort"};

struct FusedSurfaceSortShaders {
  luisa::compute::Shader1D<luisa::compute::ByteBuffer,
                           luisa::compute::Buffer<luisa::uint>, luisa::uint,
                           luisa::uint, luisa::uint, luisa::uint>
      single_block_sort;
  luisa::compute::Shader2D<luisa::compute::ByteBuffer,
                             luisa::compute::Buffer<luisa::uint>, luisa::uint,
                             luisa::uint, luisa::uint, luisa::uint,
                             luisa::uint, luisa::uint, luisa::uint>
        bucket;
  std::optional<luisa::compute::Shader1D<luisa::compute::ByteBuffer,
                                         luisa::uint>>
      prefix_bytes;
  std::optional<luisa::compute::Shader1D<
      luisa::compute::Buffer<luisa::uint>, luisa::uint>>
      prefix_u32;
  luisa::compute::Shader2D<luisa::compute::ByteBuffer,
                             luisa::compute::Buffer<luisa::uint>,
                             luisa::compute::Buffer<luisa::uint>, luisa::uint,
                             luisa::uint, luisa::uint, luisa::uint,
                             luisa::uint, luisa::uint, luisa::uint>
        scatter;
};

struct SurfaceSortShaderCacheKey {
  std::vector<std::uint64_t> words;
  luisa::string shader_name;
  luisa::string native_include;
  bool operator==(const SurfaceSortShaderCacheKey &) const noexcept = default;
};

struct RadixStreamScratch {
  luisa::compute::Buffer<luisa::uint> keys[2u];
  luisa::compute::Buffer<luisa::uint> indices[2u];
  luisa::compute::coro::radix_sort::temp_storage temporary;
  luisa::compute::coro::radix_sort::instance<
      luisa::compute::Buffer<luisa::uint>, luisa::compute::ByteBuffer,
      luisa::uint, luisa::uint, luisa::uint>
      sort;
  std::uint64_t bound_stream_handle{0ull};
  unsigned capacity{0u};
};

struct SharedRadixSortPool {
  using KeyCallable = luisa::compute::Callable<luisa::uint(
      luisa::uint, luisa::compute::Buffer<luisa::uint>,
      luisa::compute::ByteBuffer, luisa::uint, luisa::uint, luisa::uint)>;
  std::mutex mtx;
  luisa::compute::Device *device{nullptr};
  unsigned base_capacity{1u};
  bool use_bucket{false};
  bool needs_second_key{false};
  unsigned digit{1u};
  unsigned high_bit{0u};
  const char *profile_label{""};
  luisa::compute::ShaderOption shader_option{};
  KeyCallable key_callable;
  std::vector<std::shared_ptr<RadixStreamScratch>> slots;
  std::vector<std::shared_ptr<RadixStreamScratch>> retired;

  SharedRadixSortPool(luisa::compute::Device &dev, unsigned base_cap,
                      bool bucket_mode, bool need_key1, unsigned digit_cnt,
                      unsigned high_b, const char *profile,
                      const luisa::compute::ShaderOption &opt,
                      KeyCallable key_cb)
      : device{&dev},
        base_capacity{std::max(base_cap, 1u)},
        use_bucket{bucket_mode},
        needs_second_key{need_key1},
        digit{digit_cnt},
        high_bit{high_b},
        profile_label{profile},
        shader_option{opt},
        key_callable{std::move(key_cb)} {}

  [[nodiscard]] std::shared_ptr<RadixStreamScratch>
  create_slot(unsigned cap, std::uint64_t stream_handle) {
    using namespace luisa::compute;
    namespace radix = luisa::compute::coro::radix_sort;
    const unsigned safe_cap = std::max(cap, 1u);
    auto slot = std::make_shared<RadixStreamScratch>();
    slot->bound_stream_handle = stream_handle;
    slot->capacity = safe_cap;
    slot->indices[0u] = device->create_buffer<luisa::uint>(safe_cap);
    slot->keys[0u] = device->create_buffer<luisa::uint>(safe_cap);
    if (needs_second_key) {
      slot->keys[1u] = device->create_buffer<luisa::uint>(safe_cap);
    }
    slot->temporary = radix::temp_storage{*device, safe_cap, digit};
    Callable<luisa::uint(luisa::uint, Buffer<luisa::uint>, ByteBuffer,
                         luisa::uint, luisa::uint, luisa::uint)>
        index = [](UInt slot_idx, BufferUInt indices, ByteBufferVar, UInt, UInt,
                   UInt) { return indices.read(slot_idx); };
    slot->sort = radix::instance<Buffer<luisa::uint>, ByteBuffer, luisa::uint,
                                 luisa::uint, luisa::uint>{
        *device,
        safe_cap,
        slot->temporary,
        &key_callable,
        &index,
        &key_callable,
        use_bucket ? 1u : 0u,
        digit,
        0u,
        high_bit,
        profile_label,
        false,
        platform::with_cost_model_option(*device, shader_option,
                                         "surface_sort_radix")};
    return slot;
  }

  void prewarm_unbound(unsigned cap) {
    std::lock_guard lock{mtx};
    if (slots.empty()) {
      slots.push_back(create_slot(std::max(base_capacity, cap), 0ull));
    }
  }

  [[nodiscard]] std::shared_ptr<RadixStreamScratch>
  acquire_scratch(std::uint64_t stream_handle, unsigned req_cap) {
    const unsigned needed = std::max({base_capacity, req_cap, 1u});
    std::lock_guard lock{mtx};
    for (const auto &slot : slots) {
      if (slot->bound_stream_handle == stream_handle &&
          slot->capacity >= req_cap) {
        return slot;
      }
    }
    for (const auto &slot : slots) {
      if (slot->bound_stream_handle == 0ull && slot->capacity >= req_cap) {
        slot->bound_stream_handle = stream_handle;
        return slot;
      }
    }
    for (auto &slot : slots) {
      if (slot->bound_stream_handle == stream_handle &&
          slot->capacity < req_cap) {
        retired.push_back(slot);
        auto fresh = create_slot(needed, stream_handle);
        slot = fresh;
        return fresh;
      }
    }
    auto fresh = create_slot(needed, stream_handle);
    slots.push_back(fresh);
    return fresh;
  }
};

struct SurfaceSortShaderCache {
  std::mutex mtx;
  std::vector<std::pair<SurfaceSortShaderCacheKey,
                        std::shared_ptr<const FusedSurfaceSortShaders>>>
      entries;
  std::vector<std::pair<SurfaceSortShaderCacheKey,
                        std::shared_ptr<SharedRadixSortPool>>>
      radix_entries;
};

[[nodiscard]] std::optional<SurfaceSortShaderCacheKey>
make_fused_shader_cache_key(
    const luisa::compute::coro::WavefrontCoroExtensionPrepareContext &context,
    const luisa::compute::coro::CoroSlotAccess &binding,
    luisa::span<const std::size_t> fields,
    unsigned fused_lds_bins) noexcept {
  if (binding.pieces().empty()) {
    return std::nullopt;
  }
  SurfaceSortShaderCacheKey key;
  key.shader_name = context.shader_option.name;
  key.native_include = context.shader_option.native_include;
  auto &w = key.words;
  w.reserve(64u);
  w.push_back(reinterpret_cast<std::uintptr_t>(&context.device));
  w.push_back(static_cast<std::uint64_t>(fused_lds_bins));
  // Warp-width specialization constants (warp_shift/warp_mask/num_warps)
  // differ per device, so a cached shader must not cross subgroup widths.
  w.push_back(static_cast<std::uint64_t>(context.device.compute_warp_size()));
  const auto &opt = context.shader_option;
  const std::uint64_t opt_bits =
      (static_cast<std::uint64_t>(opt.enable_cache) << 0u) |
      (static_cast<std::uint64_t>(opt.enable_fast_math) << 1u) |
      (static_cast<std::uint64_t>(opt.enable_debug_info) << 2u) |
      (static_cast<std::uint64_t>(opt.compile_only) << 3u) |
      (static_cast<std::uint64_t>(opt.time_trace) << 4u) |
      (static_cast<std::uint64_t>(opt.enable_extended_accel_limits) << 5u) |
      (static_cast<std::uint64_t>(opt.enable_scalarizer) << 6u) |
      (static_cast<std::uint64_t>(opt.enable_ray_query_pipeline) << 7u) |
      (static_cast<std::uint64_t>(opt.force_ray_query_pipeline) << 8u) |
      (static_cast<std::uint64_t>(opt.assume_no_packed_textures) << 9u) |
      (static_cast<std::uint64_t>(opt.enable_driver_optimization) << 10u);
  w.push_back(opt_bits);
  w.push_back(opt.max_registers);
  const auto &layout = context.frame_layout;
  const bool runtime_cap = layout.has_runtime_capacity();
  w.push_back(static_cast<std::uint64_t>(context.global_memory_soa));
  w.push_back(layout.frame_stride);
  w.push_back(static_cast<std::uint64_t>(
      layout.size_bytes <= std::numeric_limits<luisa::uint>::max()));
  w.push_back(static_cast<std::uint64_t>(runtime_cap));
  auto append_field = [&](std::size_t f) noexcept {
    w.push_back(f);
    w.push_back(reinterpret_cast<std::uintptr_t>(
        f < context.frame_desc.frame_field_count()
            ? context.frame_desc.frame_field_type(f)
            : nullptr));
    w.push_back(f < layout.field_offsets.size() ? layout.field_offsets[f] : 0u);
    w.push_back(f < layout.field_strides.size() ? layout.field_strides[f] : 0u);
    w.push_back(runtime_cap && f < layout.field_capacity_strides.size()
                    ? layout.field_capacity_strides[f]
                    : 0u);
  };
  append_field(6u);
  w.push_back(fields.size());
  for (const auto f : fields) {
    append_field(f);
  }
  std::size_t matching_chunks = 0u;
  for (const auto &chunk : layout.packed_chunks) {
    bool touches = false;
    for (std::uint8_t lane = 0u; lane < chunk.width; ++lane) {
      if (std::find(fields.begin(), fields.end(), chunk.fields[lane]) !=
          fields.end()) {
        touches = true;
        break;
      }
    }
    if (!touches) {
      continue;
    }
    ++matching_chunks;
    w.push_back(chunk.capacity_stride);
    w.push_back(chunk.width);
    for (const auto cf : chunk.fields) {
      w.push_back(cf);
    }
  }
  w.push_back(matching_chunks);
  w.push_back(reinterpret_cast<std::uintptr_t>(binding.type()));
  w.push_back(static_cast<std::uint64_t>(binding.access()));
  w.push_back(static_cast<std::uint64_t>(binding.lifetime()));
  w.push_back(binding.pieces().size());
  for (const auto &piece : binding.pieces()) {
    w.push_back(piece.frame_value_index);
    w.push_back(piece.field_index);
    w.push_back(reinterpret_cast<std::uintptr_t>(piece.logical_type));
    w.push_back(reinterpret_cast<std::uintptr_t>(piece.physical_type));
    w.push_back(static_cast<std::uint64_t>(piece.bit_offset.has_value()));
    w.push_back(piece.bit_offset.value_or(0u));
    w.push_back(piece.access_chain.size());
    for (const auto idx : piece.access_chain) {
      w.push_back(idx);
    }
  }
  return key;
}

class IndexedResumeSortHandler
    : public luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler {
  using Prepare = luisa::compute::coro::WavefrontCoroExtensionPrepareContext;
  using Stage = luisa::compute::coro::WavefrontCoroExtensionStage;
  using Dispatch = luisa::compute::coro::WavefrontCoroExtensionDispatchContext;
  static constexpr unsigned compact_fused_shader_range = 256u;
  static constexpr unsigned extended_fused_shader_range = 4096u;
  static constexpr unsigned max_fused_composite_range = 16384u;
  static constexpr unsigned single_block_max_scan = 4096u;
  luisa::compute::Buffer<luisa::uint> _keys[1u];
  luisa::compute::Buffer<luisa::uint> _indices;
  luisa::compute::Buffer<luisa::uint> _bucket_hist;
  luisa::compute::Buffer<luisa::uint> _bucket_offsets;
  std::vector<luisa::compute::Buffer<luisa::uint>> _retired_fused_buffers;
  std::shared_ptr<const FusedSurfaceSortShaders> _fused_shaders;
  std::shared_ptr<SharedRadixSortPool> _radix_pool;
  luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>, luisa::uint>
      _bucket_clear_shader;
  luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>,
                           luisa::compute::ByteBuffer,
                           luisa::compute::Buffer<luisa::uint>,
                           luisa::compute::Buffer<luisa::uint>, luisa::uint,
                           luisa::uint, luisa::uint, luisa::uint>
      _bucket_hist_shader;
  luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>,
                           luisa::compute::Buffer<luisa::uint>,
                           luisa::compute::Buffer<luisa::uint>,
                           luisa::compute::Buffer<luisa::uint>, luisa::uint>
      _bucket_scatter_shader;
  unsigned _range;
  unsigned _partition;
  unsigned _composite_range;
  unsigned _fused_lds_bins{compact_fused_shader_range};
  unsigned _subblocks_per_partition{1u};
  unsigned _max_total_blocks{1u};
  unsigned _indices_cap{0u};
  unsigned _bucket_hist_cap{0u};
  unsigned _bucket_offsets_cap{0u};
  unsigned _keys_cap{0u};
  bool _use_fused_partition_sort{false};
  bool _fallback_shaders_compiled{false};
  const ResumeSortDomain &_domain;
  unsigned _min_sort_frames{512u};
  luisa::compute::Device *_device{nullptr};
  unsigned _frame_capacity{0u};
  luisa::compute::ShaderOption _shader_option{};
  std::optional<luisa::compute::Callable<luisa::uint(
      luisa::uint, luisa::compute::Buffer<luisa::uint>,
      luisa::compute::ByteBuffer, luisa::uint, luisa::uint, luisa::uint)>>
      _key_callable;

public:
  IndexedResumeSortHandler(Prepare &context, const Stage &stage, unsigned range,
                     unsigned partition, unsigned composite_range,
                     std::optional<unsigned> min_sort_frames = std::nullopt,
                     std::shared_ptr<SurfaceSortShaderCache> shader_cache = nullptr,
                     const ResumeSortDomain &domain = material_sort_domain)
      : _range{std::max(range, 1u)}, _partition{partition},
        _composite_range{std::max(composite_range, 1u)},
        _domain{domain},
        _device{&context.device},
        _frame_capacity{context.frame_capacity},
        _shader_option{context.shader_option} {
    using namespace luisa::compute;
    using namespace luisa::compute::coro;
    const auto ws = context.device.compute_warp_size();
    const auto max_shared = context.device.compute_max_shared_memory_size();
    const unsigned max_fused_range =
        max_shared >= 20480u ? extended_fused_shader_range
                             : compact_fused_shader_range;
    _use_fused_partition_sort =
        ws >= 16u && ws <= 64u && (256u % ws) == 0u &&
        _range <= max_fused_range &&
        _composite_range <= max_fused_composite_range;
    _fused_lds_bins =
        _range <= compact_fused_shader_range
            ? compact_fused_shader_range
            : std::min(extended_fused_shader_range,
                       static_cast<unsigned>(std::bit_ceil(_range)));
    if (min_sort_frames.has_value()) {
      _min_sort_frames = *min_sort_frames;
    }
    const auto *binding = &stage.binding(_domain.key);
    const auto *desc = &context.frame_desc;
    auto fields = binding->reconstruct_slots();
    Callable<luisa::uint(luisa::uint, ByteBuffer, luisa::uint)> read_shader =
        [binding, desc, fields, layout = context.frame_layout,
         soa = context.global_memory_soa](UInt index, ByteBufferVar storage,
                                          UInt capacity) {
          auto frame = CoroFrame::create(desc);
          coro_frame_load_into(frame, storage, index, capacity, layout, soa,
                               fields, false, false);
          return binding->read<luisa::uint>(frame);
        };
    _key_callable.emplace([read_shader](UInt slot, BufferUInt indices,
                                          ByteBufferVar storage, UInt capacity,
                                          UInt range_arg, UInt partition_arg) {
      auto index = indices.read(slot);
      auto shader = read_shader(index, storage, capacity);
      UInt locality = 0u;
      $if(partition_arg != 0u) { locality = index / partition_arg; };
      return shader + locality * range_arg;
    });

    if (_use_fused_partition_sort) {
      const std::uint32_t warp_shift =
          static_cast<std::uint32_t>(std::countr_zero(ws));
      const std::uint32_t warp_mask = ws - 1u;
      const std::uint32_t num_warps = 256u / ws;
      const auto max_partitions =
          _partition == 0u
              ? 1u
              : std::max(1u, (context.frame_capacity + _partition - 1u) /
                                 _partition);
      const unsigned target_blocks =
          context.frame_capacity >= 65536u
              ? 96u
              : (context.frame_capacity >= 4096u ? 24u : 1u);
      _subblocks_per_partition = std::clamp(
          (target_blocks + max_partitions - 1u) / max_partitions, 1u, 64u);
      _max_total_blocks = max_partitions * _subblocks_per_partition;

      const unsigned fused_lds_bins = _fused_lds_bins;
      const bool use_single_block_sort =
          fused_lds_bins <= compact_fused_shader_range;
      std::optional<SurfaceSortShaderCacheKey> cache_key;
      if (shader_cache != nullptr) {
        cache_key = make_fused_shader_cache_key(context, *binding, fields,
                                                fused_lds_bins);
        if (cache_key.has_value()) {
          std::lock_guard lock{shader_cache->mtx};
          for (const auto &[k, cached] : shader_cache->entries) {
            if (k == *cache_key) {
              _fused_shaders = cached;
              break;
            }
          }
        }
      }

      if (_fused_shaders == nullptr) {
        auto compiled = std::make_shared<FusedSurfaceSortShaders>();
        Kernel1D fused_single_block_sort_kernel =
            [read_shader, layout = context.frame_layout,
             soa = context.global_memory_soa,
             ws, warp_shift, warp_mask, num_warps](
                ByteBufferVar storage, BufferUInt indices_out, UInt capacity,
                UInt source_queue, UInt scan_count,
                UInt shader_range) noexcept {
              set_block_size(256u);
              Shared<uint> hist{compact_fused_shader_range};
              Shared<uint> warp_sums{num_warps};
              const auto tid = thread_x();
              const auto warp_id = tid >> warp_shift;
              const auto lane_id = tid & warp_mask;
              $if(tid < shader_range) { hist[tid] = 0u; };
              sync_block();

              UInt active_mask = 0u;
              // Single-block sort is dispatched only with
              // scan_count <= single_block_max_scan (4096) and 256 threads per
              // block, i.e. at most 16 iterations. shader_range <=
              // max_fused_shader_range (256), so every s_key fits in 8 bits
              // (s_key <= shader_range - 1 <= 255). Pack 16 keys into 4 scalar
              // UInt registers (4 x 8-bit per word) instead of dynamically
              // indexing an ArrayUInt<16u>, which XIR cannot SROA without a
              // loop-unroll pass and would spill 64 B/thread to local memory.
              UInt packed_keys0 = 0u;
              UInt packed_keys1 = 0u;
              UInt packed_keys2 = 0u;
              UInt packed_keys3 = 0u;
              UInt iter = 0u;
              UInt base_pos = 0u;
              $while(base_pos < scan_count) {
                const auto pos = base_pos + tid;
                $if(pos < scan_count) {
                  const auto tok = coro_frame_read_field<uint>(
                      storage, pos, capacity, layout, soa, 6u);
                  $if(tok == source_queue) {
                    const auto s_key = min(read_shader(pos, storage, capacity),
                                           shader_range - 1u);
                    active_mask |= (1u << iter);
                    const auto key_bits = s_key << ((iter & 3u) << 3u);
                    const auto word_idx = iter >> 2u;
                    packed_keys0 = select(packed_keys0, packed_keys0 | key_bits,
                                          word_idx == 0u);
                    packed_keys1 = select(packed_keys1, packed_keys1 | key_bits,
                                          word_idx == 1u);
                    packed_keys2 = select(packed_keys2, packed_keys2 | key_bits,
                                          word_idx == 2u);
                    packed_keys3 = select(packed_keys3, packed_keys3 | key_bits,
                                          word_idx == 3u);
                    warp_atomic_histogram_add_lds(hist, s_key, ws);
                  };
                };
                base_pos += 256u;
                iter += 1u;
              };
              sync_block();

              UInt val = 0u;
              $if(tid < shader_range) { val = hist[tid]; };
              const auto w_prefix = warp_prefix_sum(val);
              $if(lane_id == ws - 1u) { warp_sums[warp_id] = w_prefix + val; };
              sync_block();
              $if(warp_id == 0u) {
                UInt partial = 0u;
                $if(lane_id < num_warps) { partial = warp_sums[lane_id]; };
                const auto wp = warp_prefix_sum(partial);
                $if(lane_id < num_warps) { warp_sums[lane_id] = wp; };
              };
              sync_block();
              $if(tid < shader_range) {
                hist[tid] = warp_sums[warp_id] + w_prefix;
              };
              sync_block();

              iter = 0u;
              base_pos = 0u;
              $while(base_pos < scan_count) {
                $if((active_mask & (1u << iter)) != 0u) {
                  const auto word_lo = select(packed_keys0, packed_keys1,
                                              (iter & 4u) != 0u);
                  const auto word_hi = select(packed_keys2, packed_keys3,
                                              (iter & 4u) != 0u);
                  const auto packed =
                      select(word_lo, word_hi, (iter & 8u) != 0u);
                  const auto s_key = (packed >> ((iter & 3u) << 3u)) & 0xFFu;
                  const auto dst = warp_atomic_alloc_slot_lds(hist, s_key, ws);
                  indices_out.write(dst, base_pos + tid);
                };
                base_pos += 256u;
                iter += 1u;
              };
            };

        Kernel2D fused_bucket_kernel =
            [read_shader, layout = context.frame_layout,
             soa = context.global_memory_soa, ws, fused_lds_bins](
                ByteBufferVar storage, BufferUInt block_hist, UInt capacity,
                UInt source_queue, UInt scan_count, UInt partition_eff,
                UInt subblocks_per_part, UInt sub_size,
                UInt shader_range) noexcept {
              set_block_size(256u, 1u, 1u);
              Shared<uint> local_hist{fused_lds_bins};
              const auto tid = thread_x();
              if (fused_lds_bins <= compact_fused_shader_range) {
                $if(tid < shader_range) { local_hist[tid] = 0u; };
              } else {
                UInt bin = tid;
                $while(bin < shader_range) {
                  local_hist[bin] = 0u;
                  bin += 256u;
                };
              }
              sync_block();

              const auto s = block_x();
              const auto p = block_y();
              const auto part_begin = min(p * partition_eff, scan_count);
              const auto part_end = min(part_begin + partition_eff, scan_count);
              const auto sub_begin = min(part_begin + s * sub_size, part_end);
              const auto sub_end = min(sub_begin + sub_size, part_end);

              UInt base_pos = sub_begin;
              $while(base_pos < sub_end) {
                const auto pos0 = base_pos + tid;
                const auto pos1 = pos0 + 256u;
                const auto pos2 = pos0 + 512u;
                const auto pos3 = pos0 + 768u;
                const UInt miss_tok = ~source_queue;
                UInt tok0 = miss_tok;
                UInt tok1 = miss_tok;
                UInt tok2 = miss_tok;
                UInt tok3 = miss_tok;
                $if(pos0 < sub_end) {
                  tok0 = coro_frame_read_field<uint>(storage, pos0, capacity,
                                                     layout, soa, 6u);
                };
                $if(pos1 < sub_end) {
                  tok1 = coro_frame_read_field<uint>(storage, pos1, capacity,
                                                     layout, soa, 6u);
                };
                $if(pos2 < sub_end) {
                  tok2 = coro_frame_read_field<uint>(storage, pos2, capacity,
                                                     layout, soa, 6u);
                };
                $if(pos3 < sub_end) {
                  tok3 = coro_frame_read_field<uint>(storage, pos3, capacity,
                                                     layout, soa, 6u);
                };
                const auto count_match = [&](UInt pos, UInt tok) noexcept {
                  $if(tok == source_queue) {
                    const auto s_key = min(read_shader(pos, storage, capacity),
                                           shader_range - 1u);
                    warp_atomic_histogram_add_lds(local_hist, s_key, ws);
                  };
                };
                count_match(pos0, tok0);
                count_match(pos1, tok1);
                count_match(pos2, tok2);
                count_match(pos3, tok3);
                base_pos += 1024u;
              };
              sync_block();

              if (fused_lds_bins <= compact_fused_shader_range) {
                $if(tid < shader_range) {
                  const auto hist_idx =
                      (p * shader_range + tid) * subblocks_per_part + s;
                  block_hist.write(hist_idx, local_hist[tid]);
                };
              } else {
                UInt bin = tid;
                $while(bin < shader_range) {
                  const auto hist_idx =
                      (p * shader_range + bin) * subblocks_per_part + s;
                  block_hist.write(hist_idx, local_hist[bin]);
                  bin += 256u;
                };
              }
            };

        // SPIR-V assigns a kernel-argument ByteBuffer a direct buffer bias
        // alignment of 1, so byte-addressed accesses degrade to unaligned
        // byte-splitting loads/stores on Vulkan. Keep the vectorized uint4
        // ByteBuffer kernel on DXIL/CUDA and compile a typed Buffer<uint>
        // variant with the same scan schedule on SPIR-V.
        const bool use_byte_prefix = context.device.backend_name() != "vk";
        std::optional<Kernel1D<luisa::compute::ByteBuffer, luisa::uint>>
            fused_prefix_kernel_bytes;
        std::optional<Kernel1D<luisa::compute::Buffer<luisa::uint>, luisa::uint>>
            fused_prefix_kernel_u32;
        if (use_byte_prefix) {
          fused_prefix_kernel_bytes.emplace(
              [ws, warp_shift, warp_mask, num_warps](
                  ByteBufferVar hist, UInt total_buckets) noexcept {
                set_block_size(256u);
                Shared<uint> warp_sums{2u * num_warps};
                const auto tid = thread_x();
                const auto warp_id = tid >> warp_shift;
                const auto lane_id = tid & warp_mask;

                UInt base = 0u;
                UInt iter = 0u;
                UInt running_base = 0u;
                $while(base < total_buckets) {
                  const auto buf_off = (iter & 1u) * num_warps;
                  const auto idx0 = base + tid * 4u;
                  const auto idx1 = idx0 + 1u;
                  const auto idx2 = idx0 + 2u;
                  const auto idx3 = idx0 + 3u;
                  UInt v0 = 0u;
                  UInt v1 = 0u;
                  UInt v2 = 0u;
                  UInt v3 = 0u;
                  $if(idx0 + 4u <= total_buckets) {
                    const auto packed = hist.read<uint4>(idx0 * 4u);
                    v0 = packed.x;
                    v1 = packed.y;
                    v2 = packed.z;
                    v3 = packed.w;
                  }
                  $else {
                    $if(idx0 < total_buckets) { v0 = hist.read<uint>(idx0 * 4u); };
                    $if(idx1 < total_buckets) { v1 = hist.read<uint>(idx1 * 4u); };
                    $if(idx2 < total_buckets) { v2 = hist.read<uint>(idx2 * 4u); };
                    $if(idx3 < total_buckets) { v3 = hist.read<uint>(idx3 * 4u); };
                  };
                  const auto s1 = v0;
                  const auto s2 = s1 + v1;
                  const auto s3 = s2 + v2;
                  const auto t_sum = s3 + v3;
                  const auto w_prefix = warp_prefix_sum(t_sum);
                  $if(lane_id == ws - 1u) {
                    warp_sums[buf_off + warp_id] = w_prefix + t_sum;
                  };
                  sync_block();
                  $if(warp_id == 0u) {
                    UInt ws_val = 0u;
                    $if(lane_id < num_warps) {
                      ws_val = warp_sums[buf_off + lane_id];
                    };
                    const auto wp = warp_prefix_sum(ws_val);
                    $if(lane_id < num_warps) {
                      warp_sums[buf_off + lane_id] = running_base + wp;
                    };
                    const auto block_total =
                        warp_read_lane(wp + ws_val, num_warps - 1u);
                    running_base += block_total;
                  };
                  sync_block();
                  const auto t_base = warp_sums[buf_off + warp_id] + w_prefix;
                  $if(idx0 + 4u <= total_buckets) {
                    hist.write(idx0 * 4u, make_uint4(t_base, t_base + s1,
                                                     t_base + s2, t_base + s3));
                  }
                  $else {
                    $if(idx0 < total_buckets) { hist.write(idx0 * 4u, t_base); };
                    $if(idx1 < total_buckets) { hist.write(idx1 * 4u, t_base + s1); };
                    $if(idx2 < total_buckets) { hist.write(idx2 * 4u, t_base + s2); };
                    $if(idx3 < total_buckets) { hist.write(idx3 * 4u, t_base + s3); };
                  };
                  iter += 1u;
                  base += 1024u;
                };
              });
        } else {
          fused_prefix_kernel_u32.emplace(
              [ws, warp_shift, warp_mask, num_warps](
                  BufferUInt hist, UInt total_buckets) noexcept {
                set_block_size(256u);
                Shared<uint> warp_sums{2u * num_warps};
                const auto tid = thread_x();
                const auto warp_id = tid >> warp_shift;
                const auto lane_id = tid & warp_mask;

                UInt base = 0u;
                UInt iter = 0u;
                UInt running_base = 0u;
                $while(base < total_buckets) {
                  const auto buf_off = (iter & 1u) * num_warps;
                  const auto idx0 = base + tid * 4u;
                  const auto idx1 = idx0 + 1u;
                  const auto idx2 = idx0 + 2u;
                  const auto idx3 = idx0 + 3u;
                  UInt v0 = 0u;
                  UInt v1 = 0u;
                  UInt v2 = 0u;
                  UInt v3 = 0u;
                  $if(idx0 < total_buckets) { v0 = hist.read(idx0); };
                  $if(idx1 < total_buckets) { v1 = hist.read(idx1); };
                  $if(idx2 < total_buckets) { v2 = hist.read(idx2); };
                  $if(idx3 < total_buckets) { v3 = hist.read(idx3); };
                  const auto s1 = v0;
                  const auto s2 = s1 + v1;
                  const auto s3 = s2 + v2;
                  const auto t_sum = s3 + v3;
                  const auto w_prefix = warp_prefix_sum(t_sum);
                  $if(lane_id == ws - 1u) {
                    warp_sums[buf_off + warp_id] = w_prefix + t_sum;
                  };
                  sync_block();
                  $if(warp_id == 0u) {
                    UInt ws_val = 0u;
                    $if(lane_id < num_warps) {
                      ws_val = warp_sums[buf_off + lane_id];
                    };
                    const auto wp = warp_prefix_sum(ws_val);
                    $if(lane_id < num_warps) {
                      warp_sums[buf_off + lane_id] = running_base + wp;
                    };
                    const auto block_total =
                        warp_read_lane(wp + ws_val, num_warps - 1u);
                    running_base += block_total;
                  };
                  sync_block();
                  const auto t_base = warp_sums[buf_off + warp_id] + w_prefix;
                  $if(idx0 < total_buckets) { hist.write(idx0, t_base); };
                  $if(idx1 < total_buckets) { hist.write(idx1, t_base + s1); };
                  $if(idx2 < total_buckets) { hist.write(idx2, t_base + s2); };
                  $if(idx3 < total_buckets) { hist.write(idx3, t_base + s3); };
                  iter += 1u;
                  base += 1024u;
                };
              });
        }

        Kernel2D fused_scatter_kernel =
            [read_shader, layout = context.frame_layout,
             soa = context.global_memory_soa, ws, fused_lds_bins](
                ByteBufferVar storage, BufferUInt block_offsets,
                BufferUInt indices_out, UInt capacity, UInt source_queue,
                UInt scan_count, UInt partition_eff,
                UInt subblocks_per_part, UInt sub_size,
                UInt shader_range) noexcept {
              set_block_size(256u, 1u, 1u);
              Shared<uint> local_offsets{fused_lds_bins};
              const auto tid = thread_x();
              const auto s = block_x();
              const auto p = block_y();
              if (fused_lds_bins <= compact_fused_shader_range) {
                $if(tid < shader_range) {
                  const auto hist_idx =
                      (p * shader_range + tid) * subblocks_per_part + s;
                  local_offsets[tid] = block_offsets.read(hist_idx);
                };
              } else {
                UInt bin = tid;
                $while(bin < shader_range) {
                  const auto hist_idx =
                      (p * shader_range + bin) * subblocks_per_part + s;
                  local_offsets[bin] = block_offsets.read(hist_idx);
                  bin += 256u;
                };
              }
              sync_block();

              const auto part_begin = min(p * partition_eff, scan_count);
              const auto part_end = min(part_begin + partition_eff, scan_count);
              const auto sub_begin = min(part_begin + s * sub_size, part_end);
              const auto sub_end = min(sub_begin + sub_size, part_end);

              UInt base_pos = sub_begin;
              $while(base_pos < sub_end) {
                const auto pos0 = base_pos + tid;
                const auto pos1 = pos0 + 256u;
                const auto pos2 = pos0 + 512u;
                const auto pos3 = pos0 + 768u;
                const UInt miss_tok = ~source_queue;
                UInt tok0 = miss_tok;
                UInt tok1 = miss_tok;
                UInt tok2 = miss_tok;
                UInt tok3 = miss_tok;
                $if(pos0 < sub_end) {
                  tok0 = coro_frame_read_field<uint>(storage, pos0, capacity,
                                                     layout, soa, 6u);
                };
                $if(pos1 < sub_end) {
                  tok1 = coro_frame_read_field<uint>(storage, pos1, capacity,
                                                     layout, soa, 6u);
                };
                $if(pos2 < sub_end) {
                  tok2 = coro_frame_read_field<uint>(storage, pos2, capacity,
                                                     layout, soa, 6u);
                };
                $if(pos3 < sub_end) {
                  tok3 = coro_frame_read_field<uint>(storage, pos3, capacity,
                                                     layout, soa, 6u);
                };
                const auto scatter_match = [&](UInt pos, UInt tok) noexcept {
                  $if(tok == source_queue) {
                    const auto s_key = min(read_shader(pos, storage, capacity),
                                           shader_range - 1u);
                  const auto dst =
                      warp_atomic_alloc_slot_lds(local_offsets, s_key, ws);
                    indices_out.write(dst, pos);
                  };
                };
                scatter_match(pos0, tok0);
                scatter_match(pos1, tok1);
                scatter_match(pos2, tok2);
                scatter_match(pos3, tok3);
                base_pos += 1024u;
              };
            };

        if (fused_bucket_kernel.function()->name().empty()) {
          fused_bucket_kernel.function()->set_name("surface_sort_fused_bucket");
        }
        if (fused_prefix_kernel_bytes.has_value()) {
          if (fused_prefix_kernel_bytes->function()->name().empty()) {
            fused_prefix_kernel_bytes->function()->set_name(
                "surface_sort_fused_prefix");
          }
        } else if (fused_prefix_kernel_u32.has_value()) {
          if (fused_prefix_kernel_u32->function()->name().empty()) {
            fused_prefix_kernel_u32->function()->set_name(
                "surface_sort_fused_prefix");
          }
        }
        if (fused_scatter_kernel.function()->name().empty()) {
          fused_scatter_kernel.function()->set_name("surface_sort_fused_scatter");
        }
        if (use_single_block_sort &&
            fused_single_block_sort_kernel.function()->name().empty()) {
          fused_single_block_sort_kernel.function()->set_name(
              "surface_sort_fused_single_block");
        }
        psycles::parallel_for(use_single_block_sort ? 4u : 3u, [&](std::size_t idx) {
          switch (idx) {
            case 0u:
              compiled->bucket = context.device.compile(
                  fused_bucket_kernel,
                  platform::with_cost_model_option(context.device, context.shader_option,
                                         "surface_sort_fused_bucket"));
              break;
            case 1u:
              if (fused_prefix_kernel_bytes.has_value()) {
                compiled->prefix_bytes = context.device.compile(
                    *fused_prefix_kernel_bytes,
                    platform::with_cost_model_option(context.device, context.shader_option,
                                           "surface_sort_fused_prefix"));
              } else {
                compiled->prefix_u32 = context.device.compile(
                    *fused_prefix_kernel_u32,
                    platform::with_cost_model_option(context.device, context.shader_option,
                                           "surface_sort_fused_prefix"));
              }
              break;
            case 2u:
              compiled->scatter = context.device.compile(
                  fused_scatter_kernel,
                  platform::with_cost_model_option(context.device, context.shader_option,
                                         "surface_sort_fused_scatter"));
              break;
            default:
              compiled->single_block_sort = context.device.compile(
                  fused_single_block_sort_kernel,
                  platform::with_cost_model_option(context.device, context.shader_option,
                                         "surface_sort_fused_single_block"));
              break;
          }
        });
        if (use_single_block_sort) {
          compiled->single_block_sort.set_name(
              "psycles_fused_surface_single_block_sort");
        }
        compiled->bucket.set_name("psycles_fused_surface_bucket");
        if (compiled->prefix_bytes.has_value()) {
          compiled->prefix_bytes->set_name("psycles_fused_surface_prefix");
        } else {
          compiled->prefix_u32->set_name("psycles_fused_surface_prefix");
        }
        compiled->scatter.set_name("psycles_fused_surface_scatter");
        _fused_shaders = compiled;
        if (shader_cache != nullptr && cache_key.has_value()) {
          std::lock_guard lock{shader_cache->mtx};
          shader_cache->entries.emplace_back(std::move(*cache_key),
                                             std::move(compiled));
        }
      }
    } else {
      const unsigned safe_base_cap = std::max(context.frame_capacity, 1u);
      std::optional<SurfaceSortShaderCacheKey> radix_key;
      if (shader_cache != nullptr) {
        radix_key = make_fused_shader_cache_key(context, *binding, fields, 0u);
        if (radix_key.has_value()) {
          auto &w = radix_key->words;
          w.push_back(static_cast<std::uint64_t>(_range));
          w.push_back(static_cast<std::uint64_t>(_partition));
          w.push_back(static_cast<std::uint64_t>(_composite_range));
          const std::string_view profile_sv{_domain.profile};
          w.push_back(static_cast<std::uint64_t>(profile_sv.size()));
          for (const unsigned char c : profile_sv) {
            w.push_back(static_cast<std::uint64_t>(c));
          }
          std::lock_guard lock{shader_cache->mtx};
          for (const auto &[k, cached] : shader_cache->radix_entries) {
            if (k == *radix_key) {
              _radix_pool = cached;
              break;
            }
          }
        }
      }
      if (_radix_pool == nullptr) {
        auto high_bit = 0u;
        while (_composite_range > (1u << (high_bit + 1u))) {
          ++high_bit;
        }
        auto use_bucket = _composite_range <= radix_sort::hist_block_size;
        const auto max_shared_mem =
            context.device.compute_max_shared_memory_size();
        const auto max_onesweep_warps =
            radix_sort::onesweep_block_size / radix_sort::warp_size;
        const auto max_single_pass_digit =
            max_shared_mem >= 4096u
                ? static_cast<unsigned>(
                      (max_shared_mem / sizeof(luisa::uint) - 1u) /
                      (max_onesweep_warps + 1u))
                : 512u;
        const auto single_pass_onesweep =
            !use_bucket && _composite_range <= max_single_pass_digit;
        auto digit = use_bucket
                         ? _composite_range
                         : (single_pass_onesweep ? _composite_range
                                                 : radix_sort::hist_block_size);
        const unsigned radix_bits =
            static_cast<unsigned>(std::countr_zero(radix_sort::hist_block_size));
        // Bucket mode writes temp_key[1], and >2-pass onesweep ping-pongs
        // between keys[0] and keys[1]; 2-pass emit_final_keys=false ends in
        // onesweep_last without overwriting keys[0].
        const bool needs_second_key =
            !use_bucket && !single_pass_onesweep &&
            (high_bit >= 2u * radix_bits);
        auto pool = std::make_shared<SharedRadixSortPool>(
            context.device, safe_base_cap, use_bucket, needs_second_key, digit,
            high_bit, _domain.profile, context.shader_option, *_key_callable);
        pool->prewarm_unbound(safe_base_cap);
        _radix_pool = std::move(pool);
        if (shader_cache != nullptr && radix_key.has_value()) {
          std::lock_guard lock{shader_cache->mtx};
          shader_cache->radix_entries.emplace_back(std::move(*radix_key),
                                                   _radix_pool);
        }
      } else {
        _radix_pool->prewarm_unbound(safe_base_cap);
      }
    }
    LUISA_INFO("Psycles {} Handler: boundary={} keys={} "
               "partition_size={} composite_keys={} fused_partition={} "
               "lds_bins={}.",
               _domain.schema, stage.boundary->index, range, partition,
               composite_range, _use_fused_partition_sort,
               _use_fused_partition_sort ? _fused_lds_bins : 0u);
  }
  void _ensure_fused_buffers(luisa::uint required_frames,
                             luisa::uint required_buckets) noexcept {
    const unsigned req_idx = std::max({_frame_capacity, required_frames, 1u});
    if (!_indices || _indices_cap < req_idx) {
      if (_indices) {
        _retired_fused_buffers.push_back(std::move(_indices));
      }
      _indices = _device->create_buffer<luisa::uint>(req_idx);
      _indices_cap = req_idx;
    }
    const unsigned req_hist = std::max(
        {_max_total_blocks * _range, _composite_range, required_buckets, 1u});
    if (!_bucket_hist || _bucket_hist_cap < req_hist) {
      if (_bucket_hist) {
        _retired_fused_buffers.push_back(std::move(_bucket_hist));
      }
      _bucket_hist = _device->create_buffer<luisa::uint>(req_hist);
      _bucket_hist_cap = req_hist;
    }
    const unsigned req_offsets = std::max(_composite_range, 1u);
    if (!_bucket_offsets || _bucket_offsets_cap < req_offsets) {
      if (_bucket_offsets) {
        _retired_fused_buffers.push_back(std::move(_bucket_offsets));
      }
      _bucket_offsets = _device->create_buffer<luisa::uint>(req_offsets);
      _bucket_offsets_cap = req_offsets;
    }
  }

  void _ensure_fallback_shaders() noexcept {
    if (_fallback_shaders_compiled) {
      return;
    }
    using namespace luisa::compute;
    const auto buckets = _composite_range;
    const auto ws = _device->compute_warp_size();
    // OPT-06: privatize the histogram in block-local LDS when it fits (<= 1024
    // bins = 4 KiB per 256-thread block), and aggregate the global fallback
    // with warp match-peeling otherwise. `use_lds_hist` and `lds_bins` are
    // baked into the kernel closure, so the generated AST (and Luisa's
    // content-addressed shader cache) is specialized by regime and bucket
    // count.
    constexpr unsigned lds_hist_max_bins = 1024u;
    const bool use_lds_hist = buckets <= lds_hist_max_bins;
    const auto lds_bins = use_lds_hist ? buckets : 1u;
    Kernel1D clear_kernel = [](BufferUInt hist, UInt n) noexcept {
      set_block_size(256u);
      $if(dispatch_x() < n) { hist.write(dispatch_x(), 0u); };
    };
    Kernel1D hist_kernel =
        [key = *_key_callable, buckets, lds_bins, use_lds_hist, ws](
            BufferUInt indices, ByteBufferVar storage, BufferUInt keys_out,
            BufferUInt global_hist, UInt count, UInt capacity, UInt range_arg,
            UInt partition_arg) noexcept {
          set_block_size(256u);
          const auto slot = dispatch_x();
          if (use_lds_hist) {
            // Block-private LDS histogram: the host rounds the dispatch up to
            // whole 256-thread blocks, so every dispatched thread participates
            // in the block-uniform barriers. Only `slot < count` threads run
            // the payload; no thread returns early before `sync_block()`.
            Shared<uint> local_hist{lds_bins};
            const auto tid = thread_x();
            UInt bin = tid;
            $while(bin < lds_bins) {
              local_hist[bin] = 0u;
              bin += 256u;
            };
            sync_block();
            $if(slot < count) {
              auto k = key(slot, indices, storage, capacity, range_arg,
                           partition_arg);
              k = min(k, buckets - 1u);
              keys_out.write(slot, k);
              warp_atomic_histogram_add_lds(local_hist, k, ws);
            };
            sync_block();
            bin = tid;
            UInt bin_count = 0u;
            $while(bin < lds_bins) {
              bin_count = local_hist[bin];
              $if(bin_count != 0u) {
                global_hist.atomic(bin).fetch_add(bin_count);
              };
              bin += 256u;
            };
          } else {
            $if(slot < count) {
              auto k = key(slot, indices, storage, capacity, range_arg,
                           partition_arg);
              k = min(k, buckets - 1u);
              keys_out.write(slot, k);
              warp_atomic_histogram_add(global_hist, k, ws);
            };
          };
        };
    Kernel1D scatter_kernel =
        [ws](BufferUInt indices_in, BufferUInt keys_in, BufferUInt indices_out,
             BufferUInt global_offsets, UInt count) noexcept {
          set_block_size(256u);
          const auto slot = dispatch_x();
          $if(slot < count) {
            const auto k = keys_in.read(slot);
            const auto rank =
                warp_atomic_alloc_slot(global_offsets, k, ws);
            indices_out.write(rank, indices_in.read(slot));
          };
        };
    if (clear_kernel.function()->name().empty()) {
      clear_kernel.function()->set_name("surface_sort_bucket_clear");
    }
    if (hist_kernel.function()->name().empty()) {
      hist_kernel.function()->set_name("surface_sort_bucket_hist");
    }
    if (scatter_kernel.function()->name().empty()) {
      scatter_kernel.function()->set_name("surface_sort_bucket_scatter");
    }
    psycles::parallel_for(3u, [&](std::size_t idx) {
      switch (idx) {
        case 0u:
          _bucket_clear_shader = _device->compile(
              clear_kernel, platform::with_cost_model_option(
                                *_device, _shader_option,
                                "surface_sort_bucket_clear"));
          break;
        case 1u:
          _bucket_hist_shader = _device->compile(
              hist_kernel, platform::with_cost_model_option(
                                *_device, _shader_option,
                                "surface_sort_bucket_hist"));
          break;
        default:
          _bucket_scatter_shader = _device->compile(
              scatter_kernel, platform::with_cost_model_option(
                                  *_device, _shader_option,
                                  "surface_sort_bucket_scatter"));
          break;
      }
    });
    _bucket_clear_shader.set_name("psycles_surface_bucket_clear");
    _bucket_hist_shader.set_name("psycles_surface_bucket_hist");
    _bucket_scatter_shader.set_name("psycles_surface_bucket_scatter");
    _fallback_shaders_compiled = true;
  }

protected:
  [[nodiscard]] const auto &frame_key() const noexcept { return *_key_callable; }

public:
  [[nodiscard]] luisa::string_view name() const noexcept override {
    return _domain.schema;
  }
  [[nodiscard]] luisa::compute::coro::WavefrontCoroExtensionExecution
  execution() const noexcept override {
    return luisa::compute::coro::WavefrontCoroExtensionExecution::before_resume;
  }
  [[nodiscard]] luisa::string_view batching_identity() const noexcept override {
    // Key policy is determined entirely by the normalized annotation and the
    // scheduler's shared capacity/layout. Any compatible instance can sort
    // the union: neither predecessor identity nor per-boundary calls matter.
    // Luisa still proves identical typed bindings and resident certificates.
    return _domain.batch;
  }
  [[nodiscard]] bool supports_command_list() const noexcept override {
    return true;
  }
  [[nodiscard]] bool gathers_selected_frames() const noexcept override {
    return _use_fused_partition_sort;
  }
  [[nodiscard]] bool gathers_selected_frames_for(
      luisa::uint frame_count, luisa::uint scan_count) const noexcept override {
    if (!_use_fused_partition_sort) {
      return false;
    }
    if (frame_count <= _min_sort_frames &&
        (_fused_lds_bins > compact_fused_shader_range ||
         scan_count > single_block_max_scan)) {
      return false;
    }
    return true;
  }
  [[nodiscard]] luisa::compute::BufferView<luisa::uint>
  dispatch_queue(const Dispatch &context) noexcept override {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.queue.surface_sort");
    if (!context.ungathered_scan &&
        (_fused_lds_bins > compact_fused_shader_range ||
         context.scan_count > single_block_max_scan) &&
        context.frame_count <= _min_sort_frames) {
      return context.frame_indices;
    }
    if (_use_fused_partition_sort) {
      if (context.ungathered_scan) {
        if (context.frame_count == 0u || context.scan_count == 0u) {
          return luisa::compute::BufferView<luisa::uint>{};
        }
        const auto scan_count = context.scan_count;
        const auto partition_eff =
            _partition == 0u ? scan_count : _partition;
        const auto active_partitions =
            std::max(1u, (scan_count + partition_eff - 1u) / partition_eff);
        const auto max_subblocks_by_buf =
            std::max(1u, _max_total_blocks / active_partitions);
        const auto max_subblocks_by_work =
            std::max(1u, scan_count / (active_partitions * 2048u));
        const auto subblocks = std::clamp(
            std::min(max_subblocks_by_buf, max_subblocks_by_work), 1u, 64u);
        const auto total_buckets = active_partitions * _range * subblocks;
        _ensure_fused_buffers(context.frame_count, total_buckets);
        auto out_indices = _indices.view().subview(0u, context.frame_count);
        if (_fused_lds_bins <= compact_fused_shader_range &&
            active_partitions == 1u &&
            scan_count <= single_block_max_scan) {
          auto encode_single = [&](luisa::compute::CommandList &cmds) noexcept {
            cmds << _fused_shaders->single_block_sort(
                        context.frame_buffer, out_indices,
                        context.frame_capacity, context.source_queue_token,
                        scan_count, _range)
                        .dispatch(256u);
          };
          if (context.command_list != nullptr) {
            encode_single(*context.command_list);
          } else {
            auto cmds = luisa::compute::CommandList::create(1u);
            encode_single(cmds);
            context.stream << cmds.commit();
          }
          return out_indices;
        }
        const auto sub_size =
            (partition_eff + subblocks - 1u) / subblocks;
        auto encode = [&](luisa::compute::CommandList &cmds) noexcept {
          cmds << _fused_shaders->bucket(
                      context.frame_buffer, _bucket_hist.view(),
                      context.frame_capacity, context.source_queue_token,
                      scan_count, partition_eff, subblocks, sub_size, _range)
                      .dispatch(subblocks * 256u, active_partitions);
          if (_fused_shaders->prefix_bytes.has_value()) {
            cmds << (*_fused_shaders->prefix_bytes)(
                        luisa::compute::ByteBufferView{_bucket_hist.view()},
                        total_buckets)
                        .dispatch(256u);
          } else {
            cmds << (*_fused_shaders->prefix_u32)(
                        _bucket_hist.view(), total_buckets)
                        .dispatch(256u);
          }
          cmds << _fused_shaders->scatter(
                      context.frame_buffer, _bucket_hist.view(), out_indices,
                      context.frame_capacity, context.source_queue_token,
                      scan_count, partition_eff, subblocks, sub_size, _range)
                      .dispatch(subblocks * 256u, active_partitions);
        };
        if (context.command_list != nullptr) {
          encode(*context.command_list);
        } else {
          auto cmds = luisa::compute::CommandList::create(3u);
          encode(cmds);
          context.stream << cmds.commit();
        }
        return out_indices;
      }
      if (context.frame_count <= 1u || _composite_range <= 1u) {
        return context.frame_indices;
      }
      _ensure_fused_buffers(context.frame_count, _composite_range);
      _ensure_fallback_shaders();
      const unsigned req_keys =
          std::max({_frame_capacity, context.frame_count, 1u});
      if (!_keys[0] || _keys_cap < req_keys) {
        if (_keys[0]) {
          _retired_fused_buffers.push_back(std::move(_keys[0]));
        }
        _keys[0] = _device->create_buffer<luisa::uint>(req_keys);
        _keys_cap = req_keys;
      }
      auto out_indices = _indices.view().subview(0u, context.frame_count);
      auto hist_view = _bucket_offsets.view().subview(0u, _composite_range);
      auto encode_fallback = [&](luisa::compute::CommandList &cmds) noexcept {
        // The LDS-privatized histogram path executes block-uniform
        // `sync_block()` barriers, so cover whole 256-thread blocks: every
        // dispatched thread reaches both barriers while out-of-range threads
        // skip payload work via `$if(slot < count)`.
        const auto hist_dispatch =
            ((context.frame_count + 255u) / 256u) * 256u;
        cmds << _bucket_clear_shader(hist_view, _composite_range)
                    .dispatch(_composite_range)
             << _bucket_hist_shader(context.frame_indices, context.frame_buffer,
                                    _keys[0].view(), hist_view,
                                    context.frame_count, context.frame_capacity,
                                    _range, _partition)
                    .dispatch(hist_dispatch);
        if (_fused_shaders->prefix_bytes.has_value()) {
          cmds << (*_fused_shaders->prefix_bytes)(
                      luisa::compute::ByteBufferView{hist_view}, _composite_range)
                      .dispatch(256u);
        } else {
          cmds << (*_fused_shaders->prefix_u32)(hist_view, _composite_range)
                      .dispatch(256u);
        }
        cmds << _bucket_scatter_shader(context.frame_indices, _keys[0].view(),
                                       out_indices, hist_view,
                                       context.frame_count)
                    .dispatch(context.frame_count);
      };
      if (context.command_list != nullptr) {
        encode_fallback(*context.command_list);
      } else {
        auto cmds = luisa::compute::CommandList::create(4u);
        encode_fallback(cmds);
        context.stream << cmds.commit();
      }
      return out_indices;
    }
    if (context.frame_count <= 1u || _composite_range <= 1u) {
      return context.frame_indices;
    }
    auto scratch = _radix_pool->acquire_scratch(
        context.stream.handle(), std::max(context.frame_count, 1u));
    const std::size_t out_slot =
        (scratch->indices[0u] &&
         context.frame_indices.handle() == scratch->indices[0u].handle())
            ? 1u
            : 0u;
    if (out_slot == 1u && !scratch->indices[1u]) {
      std::lock_guard lock{_radix_pool->mtx};
      if (!scratch->indices[1u]) {
        scratch->indices[1u] =
            _device->create_buffer<luisa::uint>(scratch->capacity);
      }
    }
    luisa::compute::BufferView<luisa::uint> keys[]{
        scratch->keys[0u].view(),
        scratch->keys[1u] ? scratch->keys[1u].view()
                          : scratch->keys[0u].view()};
    luisa::compute::BufferView<luisa::uint> indices[]{
        context.frame_indices,
        scratch->indices[out_slot].view().subview(0u, context.frame_count)};
    auto result = context.command_list != nullptr
                      ? scratch->sort.encode_sort_switch(
                            *context.command_list, keys, indices, context.frame_count,
                            context.frame_indices, context.frame_buffer,
                            context.frame_capacity, _range, _partition)
                      : scratch->sort.sort_switch(
                            context.stream, keys, indices, context.frame_count,
                            context.frame_indices, context.frame_buffer,
                            context.frame_capacity, _range, _partition);
    return indices[result];
  }
};

// Ray sorting consumes only the source queue's gathered frame indices. A
// skipped dispatch returns the same view and never requests a scene query.
class MainRaySortHandler final : public IndexedResumeSortHandler {
  using Prepare = luisa::compute::coro::WavefrontCoroExtensionPrepareContext;
  using Stage = luisa::compute::coro::WavefrontCoroExtensionStage;
  using Dispatch = luisa::compute::coro::WavefrontCoroExtensionDispatchContext;
  using Clock = std::chrono::steady_clock;
  std::size_t _boundary;
  luisa::compute::Buffer<luisa::uint2> _snapshot;
  luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>, luisa::compute::ByteBuffer,
                           luisa::compute::Buffer<luisa::uint2>, luisa::uint, luisa::uint> _read_keys;
  bool _checked{};
  std::uint64_t _sorts{}, _sorted_frames{}, _skips{}, _skipped_frames{};
  Clock::duration _host_encode{};

public:
  MainRaySortHandler(Prepare &context, const Stage &stage,
                     std::shared_ptr<SurfaceSortShaderCache> shader_cache = nullptr)
      : IndexedResumeSortHandler(context, stage, ray_spatial_key_count, 0u,
                                ray_spatial_key_count, 0u, std::move(shader_cache), main_ray_sort_domain),
        _boundary{stage.boundary->index} {
    using namespace luisa::compute;
    const auto *verify = std::getenv("PSYCLES_VERIFY_MAIN_RAY_ORDER");
    if (!verify || std::string_view{verify} != "1") { return; }
    _snapshot = context.device.create_buffer<luisa::uint2>(context.frame_capacity);
    Kernel1D read = [this](BufferUInt ids, ByteBufferVar frames, BufferVar<luisa::uint2> out,
                            UInt count, UInt capacity) {
      set_block_size(256u);
      const auto i = dispatch_x();
      $if(i < count) {
        const auto slot = ids.read(i);
        UInt key = ~0u;
        $if(slot < capacity) { key = frame_key()(i, ids, frames, capacity, ray_spatial_key_count, 0u); };
        out.write(i, make_uint2(slot, key));
      };
    };
    if (read.function()->name().empty()) {
      read.function()->set_name("main_spatial_ray_sort_verify");
    }
    _read_keys = context.device.compile(
        read, platform::with_cost_model_option(context.device, context.shader_option,
                                     "main_spatial_ray_sort_verify"));
    _read_keys.set_name("psycles_main_spatial_ray_sort_verify");
  }

  ~MainRaySortHandler() noexcept override {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(_host_encode).count();
    LUISA_INFO("PSYCLES_MAIN_RAY_SORT_JSON={{\"boundary\":{},\"min_frames\":{},"
               "\"sorted_queues\":{},\"sorted_frames\":{},\"skipped_queues\":{},"
               "\"skipped_frames\":{},\"host_encode_us\":{}}}",
               _boundary, main_ray_sort_min_frames, _sorts, _sorted_frames, _skips, _skipped_frames, us);
  }

private:
  [[nodiscard]] luisa::compute::BufferView<luisa::uint> verify_sort(
      const Dispatch &context, luisa::compute::CommandList &commands) noexcept {
    struct Samples { std::vector<luisa::uint2> before, after; };
    auto samples = std::make_shared<Samples>();
    const auto n = context.frame_count;
    samples->before.resize(n);
    samples->after.resize(n);
    const auto out = _snapshot.view(0u, n);
    const auto capture = [&](auto indices, auto &host) {
      commands << _read_keys(indices, context.frame_buffer, out, n, context.frame_capacity).dispatch(n)
               << out.copy_to(host.data());
    };
    capture(context.frame_indices, samples->before);
    auto queued = context;
    queued.command_list = &commands;
    const auto sorted = IndexedResumeSortHandler::dispatch_queue(queued);
    capture(sorted, samples->after);
    commands.add_callback([samples, capacity = context.frame_capacity, boundary = _boundary] {
      auto &before = samples->before;
      auto &after = samples->after;
      const auto key_less = [](auto a, auto b) { return a.y < b.y; };
      const auto id_less = [](auto a, auto b) { return a.x < b.x; };
      const bool ordered = std::is_sorted(after.begin(), after.end(), key_less);
      // The shared 20-bit key packs a 12-bit origin cell above its direction byte.
      std::array<bool, (ray_spatial_key_count >> 8u)> origins{};
      std::array<bool, 256u> directions{};
      std::size_t changed = 0u, key_before = 0u, key_after = 0u, cell_before = 0u, cell_after = 0u;
      for (std::size_t i = 0; i < before.size(); ++i) {
        const unsigned a = before[i].y, b = after[i].y;
        changed += before[i].x != after[i].x;
        if (a < ray_spatial_key_count) { origins[a >> 8u] = true; directions[a & 255u] = true; }
        if (i) {
          key_before += a == before[i - 1u].y;
          key_after += b == after[i - 1u].y;
          cell_before += (a >> 8u) == (before[i - 1u].y >> 8u);
          cell_after += (b >> 8u) == (after[i - 1u].y >> 8u);
        }
      }
      std::sort(before.begin(), before.end(), id_less);
      std::sort(after.begin(), after.end(), id_less);
      bool permutation = true;
      for (std::size_t i = 0; i < before.size(); ++i) {
        permutation &= before[i].x == after[i].x && before[i].y == after[i].y &&
                       before[i].x < capacity && before[i].y < ray_spatial_key_count &&
                       (i == 0 || before[i].x != before[i-1].x);
      }
      LUISA_INFO("PSYCLES_MAIN_RAY_VERIFY_JSON={{\"boundary\":{},\"frames\":{},"
                 "\"exact_permutation\":{},\"keys_nondecreasing\":{},\"changed_indices\":{},"
                 "\"adjacent_pairs\":{},\"same_key_before\":{},\"same_key_after\":{},"
                 "\"same_origin_before\":{},\"same_origin_after\":{},"
                 "\"distinct_origins\":{},\"distinct_directions\":{}}}",
                 boundary, before.size(), permutation, ordered, changed, before.size() - 1u,
                 key_before, key_after, cell_before, cell_after,
                 std::count(origins.begin(), origins.end(), true),
                 std::count(directions.begin(), directions.end(), true));
      LUISA_ASSERT(permutation && ordered, "Main ray sort returned invalid resume indices.");
    });
    return sorted;
  }

public:
  [[nodiscard]] bool gathers_selected_frames() const noexcept override { return false; }
  [[nodiscard]] bool gathers_selected_frames_for(unsigned, unsigned) const noexcept override { return false; }

  [[nodiscard]] luisa::compute::BufferView<luisa::uint> dispatch_queue(
      const Dispatch &context) noexcept override {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.queue.ray_sort");
    LUISA_ASSERT(!context.ungathered_scan, "Main ray sort needs gathered resume indices.");
    if (context.frame_count < main_ray_sort_min_frames) {
      ++_skips;
      _skipped_frames += context.frame_count;
      return context.frame_indices;
    }
    const auto begin = Clock::now();
    auto indices = context.frame_indices;
    if (_snapshot && !_checked) {
      _checked = true;
      if (context.command_list) {
        indices = verify_sort(context, *context.command_list);
      } else {
        auto commands = luisa::compute::CommandList::create(10u);
        indices = verify_sort(context, commands);
        context.stream << commands.commit();
      }
    } else {
      indices = IndexedResumeSortHandler::dispatch_queue(context);
    }
    _host_encode += Clock::now() - begin;
    ++_sorts;
    _sorted_frames += context.frame_count;
    return indices;
  }
};

class SurfaceQueueKeyStageImpl final : public SurfaceQueueKeyStage {

private:
  ScenePrimitiveStagePlan _plan;

public:
  explicit SurfaceQueueKeyStageImpl(ScenePrimitiveStagePlan plan) noexcept
      : _plan{plan} {}

  [[nodiscard]] UInt
  emit(const std::shared_ptr<SceneData> &scene,
       const Var<luisa::compute::CommittedHit> &hit) const noexcept override {
    const UInt instance_id = hit->inst;
    Var<InstanceGpu> instance = scene->instance_buffer->read(instance_id);

    // Cycles intersection_get_shader_from_isect_prim(): the native
    // interpreter's identity is the shader-table index, not the deduped
    // graph topology. Material overrides are already resolved in this
    // geometry image.
    LUISA_ASSERT(scene->shader_runtime && scene->shader_runtime->geometry,
                 "Native surface sorting requires finalized Cycles geometry.");
    const auto &native = *scene->shader_runtime->geometry;
    UInt shader = 0u;
    const auto triangle_shader = [&] noexcept {
      shader = indexed::shader(*scene,
          instance.source_primitive_offset + hit->prim);
    };
    const auto curve_shader = [&] noexcept {
      Var<GeometryGpu> geometry =
          scene->geometry_buffer->read(instance.geometry_index);
      const auto segment =
          scene->heap->buffer<CurveSegmentGpu>(geometry.bindless_base).read(hit->prim);
      shader = native.curve_buffer
                   .read(geometry.source_primitive_offset +
                         curve_segment_curve_index(segment))
                   .shader_id.cast<std::uint32_t>();
    };
    if (_plan.mixed()) {
      $if(hit->is_procedural()) { curve_shader(); }
      $else { triangle_shader(); };
    } else if (_plan.curves) {
      curve_shader();
    } else {
      triangle_shader();
    }
    return shader & shaders::identity::shader_mask;
  }
};

[[nodiscard]] luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>
make_surface_sort_handler_with_cache(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &context,
    const luisa::compute::coro::WavefrontCoroExtensionStage &stage,
    std::shared_ptr<SurfaceSortShaderCache> shader_cache) noexcept {
  using namespace luisa::compute;
  namespace sort = luisa::compute::coro::radix_sort;
  if (stage.extension->schema() != surface_sort_schema) {
    return nullptr;
  }
  LUISA_ASSERT(stage.extension->version() == 1u,
               "Unsupported Psycles surface-sort schema version.");
  std::uint64_t range = 0u;
  bool native = false, has_native = false;
  std::optional<unsigned> min_sort_frames;
  for (const auto &attribute : stage.extension->attributes()) {
    if (attribute.name == "shader_count") {
      range = luisa::get<std::uint64_t>(attribute.value);
    }
    if (attribute.name == "native_path") {
      native = luisa::get<bool>(attribute.value);
      has_native = true;
    }
    if (attribute.name == "min_sort_frames") {
      min_sort_frames = static_cast<unsigned>(
          luisa::get<std::uint64_t>(attribute.value));
    }
  }
  LUISA_ASSERT(range != 0u && range <= std::numeric_limits<unsigned>::max() &&
                   has_native &&
                   stage.binding("shader").type() == Type::of<luisa::uint>() &&
                   stage.binding("shader").readable(),
               "Invalid Psycles surface-sort typed binding or attributes.");
  auto shader_count = static_cast<unsigned>(range);
  auto partition =
      native ? surface_sort_partition_size(context.frame_capacity, shader_count)
             : 0u;
  auto partitions = partition == 0u
                        ? 1u
                        : context.frame_capacity / partition +
                              unsigned(context.frame_capacity % partition != 0u);
  auto composite = range * partitions;
  LUISA_ASSERT(composite <= std::numeric_limits<unsigned>::max(),
               "Surface-sort composite key overflows uint.");
  if (composite > sort::hist_block_size &&
      context.device.compute_warp_size() != sort::warp_size) {
    LUISA_WARNING(
        "Psycles surface-sort radix path needs {}-lane subgroups; annotation ignored.",
        sort::warp_size);
    return nullptr;
  }
  return luisa::make_unique<IndexedResumeSortHandler>(
      context, stage, shader_count, partition, static_cast<unsigned>(composite),
      min_sort_frames, std::move(shader_cache));
}

} // namespace

std::unique_ptr<SurfaceQueueKeyStage>
make_surface_queue_key_stage(ScenePrimitiveStagePlan plan) {
  return std::make_unique<SurfaceQueueKeyStageImpl>(plan);
}

std::uint32_t surface_queue_key_range(const SceneData &scene) noexcept {
  LUISA_ASSERT(scene.shader_runtime,
               "Native surface sorting requires a Cycles shader table.");
  const auto count = scene.shader_runtime->compilation.kernel_shaders.size();
  LUISA_ASSERT(count <= std::numeric_limits<std::uint32_t>::max(),
               "Surface queue key range {} exceeds the uint32 scheduler ABI.", count);
  return static_cast<std::uint32_t>(count);
}

bool supports_main_ray_sort(const luisa::compute::Device &device) noexcept {
  namespace radix = luisa::compute::coro::radix_sort;
  return ray_spatial_key_count <= radix::hist_block_size || device.compute_warp_size() == radix::warp_size;
}

luisa::compute::CoroSuspendExtensionPtr make_main_ray_sort_annotation(UInt spatial_key) noexcept {
  auto annotation = luisa::compute::coro_annotation(main_ray_sort_schema, 1u);
  annotation.read("spatial_key", spatial_key);
  return std::move(annotation).build();
}

[[nodiscard]] luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>
make_main_ray_sort_handler_with_cache(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &context,
    const luisa::compute::coro::WavefrontCoroExtensionStage &stage,
    std::shared_ptr<SurfaceSortShaderCache> shader_cache) noexcept {
  if (stage.extension->schema() != main_ray_sort_schema) { return nullptr; }
  if (!supports_main_ray_sort(context.device)) {
    LUISA_WARNING("Ignoring main spatial ray sort on an unsupported subgroup.");
    return nullptr;
  }
  const auto &binding = stage.binding("spatial_key");
  LUISA_ASSERT(stage.extension->version() == 1u &&
                   binding.type() == luisa::compute::Type::of<luisa::uint>() && binding.readable(),
               "Invalid main spatial ray sort extension binding.");
  return luisa::make_unique<MainRaySortHandler>(
      context, stage, std::move(shader_cache));
}

luisa::unique_ptr<luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>
make_main_ray_sort_handler(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &context,
    const luisa::compute::coro::WavefrontCoroExtensionStage &stage) noexcept {
  return make_main_ray_sort_handler_with_cache(context, stage, nullptr);
}

std::function<luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
    const luisa::compute::coro::WavefrontCoroExtensionStage &)>
make_main_ray_sort_handler_factory() noexcept {
  auto shader_cache = std::make_shared<SurfaceSortShaderCache>();
  return [shader_cache = std::move(shader_cache)](
             luisa::compute::coro::WavefrontCoroExtensionPrepareContext &context,
             const luisa::compute::coro::WavefrontCoroExtensionStage &stage) noexcept {
    return make_main_ray_sort_handler_with_cache(context, stage, shader_cache);
  };
}

luisa::compute::CoroSuspendExtensionPtr
make_surface_sort_annotation(
    UInt shader, std::uint32_t shader_count, bool native_path,
    std::optional<std::uint32_t> min_sort_frames) noexcept {
  auto annotation = luisa::compute::coro_annotation(surface_sort_schema, 1u);
  annotation.read("shader", shader)
      .attribute("shader_count", shader_count)
      .attribute("native_path", native_path);
  if (min_sort_frames.has_value()) {
    annotation.attribute("min_sort_frames",
                         static_cast<std::uint64_t>(*min_sort_frames));
  }
  return std::move(annotation).build();
}

luisa::unique_ptr<luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>
make_surface_sort_handler(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &context,
    const luisa::compute::coro::WavefrontCoroExtensionStage &stage) noexcept {
  return make_surface_sort_handler_with_cache(context, stage, nullptr);
}

std::function<luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
    const luisa::compute::coro::WavefrontCoroExtensionStage &)>
make_surface_sort_handler_factory() noexcept {
  auto shader_cache = std::make_shared<SurfaceSortShaderCache>();
  return [shader_cache = std::move(shader_cache)](
             luisa::compute::coro::WavefrontCoroExtensionPrepareContext &context,
             const luisa::compute::coro::WavefrontCoroExtensionStage &stage) noexcept {
    return make_surface_sort_handler_with_cache(context, stage, shader_cache);
  };
}

} // namespace psycles::render::detail
