#include <psycles/luisa/device_execution.h>
#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/device_features.h>
#include "path_kernel_direct_light_queue.h"

#include "cycles_wavefront_policy.h"
#include "path_kernel_film.h"
#include "path_kernel_film_accumulator.h"
#include "path_kernel_shadow_storage.h"
#include "path_kernel_shadow_spatial_sort.h"
#include "path_kernel_surface_buckets.h"
#include "path_kernel_transitions.h"
#include "ooc_accel_cache.h"
#include "ooc_instance_partition_cache.h"
#include "virtual_texture_cache.h"
#include "warp_append_task_queue.h"

#include <psycles/core/parallel.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/core/logging.h>
#include <luisa/coro/coro_scheduler.h>
#include <luisa/dsl/soa.h>

namespace psycles::luisa_backend::detail {
namespace {

using DirectLightConsumerShader = luisa::compute::Shader1D<
    luisa::compute::Buffer<luisa::float4>, luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>, RenderKernelParameters, std::uint32_t,
    std::uint32_t>;
using DirectLightConsumerKernel = luisa::compute::Kernel1D<
    luisa::compute::Buffer<luisa::float4>, luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>, RenderKernelParameters, std::uint32_t,
    std::uint32_t>;

class DirectLightTaskQueue final : public DirectLightQueueWork,
                                   public DirectLightTaskSink {

private:
  luisa::compute::ByteBuffer _task_buffer;
  std::shared_ptr<const ShadowIntersectionBatchStorage> _shadow_storage;
  // Per task: first unresolved geometry, retained hit count, total transparent
  // hits, completed query flags. Hit records themselves live in _shadow_storage.
  luisa::compute::Buffer<luisa::uint4> _shadow_progress;
  luisa::compute::Buffer<luisa::uint2> _previous_shadow_triangle;
  static constexpr luisa::uint regular_shadow_complete = 1u;
  static constexpr luisa::uint partition_shadow_complete = 2u;
  luisa::compute::Buffer<luisa::uint> _tokens;
  luisa::compute::Buffer<luisa::uint> _indices;
  std::array<luisa::compute::Buffer<luisa::uint>, 2u> _chained_indices;
  luisa::compute::Buffer<luisa::uint> _scratch_count;
  luisa::compute::Buffer<luisa::uint> _relocation_counts;
  // Counts 0..2 are live stages; count 3 is the append allocation extent;
  // count 4 signals pending virtual texture cache misses from stage 0 or 2;
  // count 5 signals pending OOC accel proxy misses from stage 1.
  luisa::compute::Buffer<luisa::uint> _count;
  std::array<DirectLightConsumerShader, 3u> _consumers;
  luisa::compute::Shader1D<luisa::uint> _initialize;
  luisa::compute::Shader1D<luisa::uint> _clear_count_slot;
  luisa::compute::Shader1D<luisa::uint, luisa::uint, luisa::uint, luisa::uint> _gather;
  luisa::compute::Shader1D<luisa::uint, luisa::uint, luisa::uint>
      _set_extent_and_clear_reloc;
  luisa::compute::Shader1D<luisa::uint, luisa::uint> _collect_relocations;
  luisa::compute::Shader1D<luisa::uint, luisa::uint> _compact;
  luisa::vector<luisa::compute::coro::WavefrontCoroAuxiliaryProducer> _producers;
  std::shared_ptr<VirtualTextureCache> _vt_cache;
  std::shared_ptr<OocAccelCache> _ooc_accel_cache;
  std::shared_ptr<OocInstancePartitionCache> _ooc_instance_partition_cache;
  DeviceFeatureSet _device_features{};
  std::uint32_t _capacity{};
  std::uint32_t _execution_block_size{};
  std::uint32_t _warp_size{};
  std::uint32_t _scratch_slot{0u};
  std::uint32_t _chain_count_slot{0u};
  std::uint32_t _chain_buf_slot{0u};
  std::uint32_t _consecutive_stage1_dispatches{0u};
  bool _fuse_unoccluded_shadow{false};
  bool _may_have_shade_shadow{true};
  bool _may_continue_shadow{true};
  bool _has_fallback_light_shader{false};
  bool _defer_mis{false};
  std::optional<std::uint32_t> _shadow_chain_max_rounds;
  std::shared_ptr<const SpectrumInstance> _spectrum;
  struct Readback {
    DirectLightQueueCounts counts{};
    ShadowSpatialSort::Counters spatial{};
  } _readback;
  static_assert(offsetof(Readback, spatial) == sizeof(DirectLightQueueCounts));
  std::unique_ptr<ShadowSpatialSort> _spatial_sort;
  DirectLightQueueCounts &_host_counts{_readback.counts};
  static constexpr unsigned spatial_chain_flag = 1u << 16u;
  [[nodiscard]] UInt source_count(unsigned stage, UInt kind, UInt upper) const noexcept {
    UInt live = upper;
    if (stage != 0u && _fuse_unoccluded_shadow) {
      if (_may_have_shade_shadow) {
        $if((kind >= 1u) & (kind <= 3u)) {
          live = _scratch_count->read(kind + 1u);
        }
        $elif((kind >= 4u) & (kind <= 6u)) {
          live = _scratch_count->read(kind - 2u);
        }
        $elif(kind >= 7u) {
          live = _scratch_count->read(kind - 7u);
        };
      } else {
        $if((kind >= 1u) & (kind <= 3u)) {
          live = _scratch_count->read(kind + 1u);
        }
        $elif(kind >= 7u) {
          live = _scratch_count->read(kind - 7u);
        };
      }
    }
    return live;
  }
  [[nodiscard]] UInt source_slot(unsigned stage, UInt kind, UInt x) const noexcept {
    if (stage == 0u || !_fuse_unoccluded_shadow) { return _indices->read(x); }
    UInt slot = 0u;
    $if((kind >= 1u) & (kind <= 3u)) {
      slot = _chained_indices[0u]->read(x);
    } $else {
      if (_may_have_shade_shadow) {
        $if((kind >= 4u) & (kind <= 6u)) { slot = _chained_indices[1u]->read(x); }
        $else { slot = _indices->read(x); };
      } else { slot = _indices->read(x); }
    };
    return slot;
  }
  // Called from a divergent event branch. Count its participating lanes once
  // per warp on backends that support warp votes.
  void record_trace_event(DirectLightQueueTraceCounter counter) const noexcept {
    if (_warp_size > 1u) {
      const auto n = luisa::compute::warp_active_count_bits(true);
      $if(luisa::compute::warp_is_first_active_lane()) {
        _count->atomic(static_cast<luisa::uint>(counter)).fetch_add(n);
      };
    } else {
      _count->atomic(static_cast<luisa::uint>(counter)).fetch_add(1u);
    }
  }
  // Called from a divergent cache-miss branch. Slots 4..6 are host-observed
  // boolean pending-miss flags (!= 0), so elect one lane per warp to signal
  // instead of racing a non-atomic read against per-lane global atomics.
  void record_miss_flag(luisa::uint slot) const noexcept {
    if (_warp_size > 1u) {
      $if(luisa::compute::warp_is_first_active_lane()) {
        _count->atomic(slot).fetch_add(1u);
      };
    } else {
      _count->atomic(slot).fetch_add(1u);
    }
  }
  void clear_count_slot(luisa::compute::CommandList &commands, luisa::uint slot) noexcept {
    if (!try_append_cuda_write_u32_slot(commands, _device_features,
                                        _count.handle(),
                                        slot * sizeof(luisa::uint), 0u)) {
      commands << _clear_count_slot(slot).dispatch(1u);
    }
  }
  [[nodiscard]] bool is_spectral() const noexcept {
    return _spectrum && _spectrum->is_spectral();
  }
  [[nodiscard]] std::uint32_t extra_spectral_bytes() const noexcept {
    return is_spectral() ? _spectrum->extra_direct_light_queue_bytes() : 0u;
  }
  static constexpr std::uint32_t k_stride_ray_origin_tmin = 0u;
  static constexpr std::uint32_t k_stride_ray_dir_tmax = 16u;
  static constexpr std::uint32_t k_stride_ray_ids = 32u;
  static constexpr std::uint32_t k_stride_throughput_and_term = 48u;
  static constexpr std::uint32_t k_stride_diffuse_glossy_0 = 64u;
  static constexpr std::uint32_t k_stride_film_meta = 80u;
  static constexpr std::uint32_t k_stride_diff_time_flags = 96u;
  static constexpr std::uint32_t k_stride_rng_and_depths = 112u;
  static constexpr std::uint32_t k_stride_nee_throughput = 128u;
  static constexpr std::uint32_t k_stride_fallback_light = 144u;

  [[nodiscard]] std::uint32_t stride_after_16() const noexcept {
    return _has_fallback_light_shader ? 160u : 144u;
  }
  [[nodiscard]] std::uint32_t stride_glossy_yz() const noexcept {
    return stride_after_16();
  }
  [[nodiscard]] std::uint32_t stride_transp_and_vol() const noexcept {
    return stride_after_16() + 8u;
  }
  [[nodiscard]] std::uint32_t stride_transm_and_portal() const noexcept {
    return stride_after_16() + 12u;
  }
  [[nodiscard]] std::uint32_t stride_spectral() const noexcept {
    return stride_after_16() + 16u;
  }
  [[nodiscard]] std::uint32_t stride_part_tested_lo() const noexcept {
    return stride_spectral() + ((extra_spectral_bytes() + 15u) & ~15u);
  }
  [[nodiscard]] std::uint32_t stride_part_tested_hi() const noexcept {
    return stride_part_tested_lo() + 16u;
  }
  [[nodiscard]] std::uint32_t stride_shadow_mis() const noexcept {
    if (_ooc_instance_partition_cache != nullptr) {
      return stride_part_tested_hi() + 16u;
    }
    return stride_after_16() + 16u + extra_spectral_bytes();
  }
  [[nodiscard]] std::uint32_t total_slot_stride() const noexcept {
    return stride_shadow_mis() + (_defer_mis ? 4u : 0u);
  }

  [[nodiscard]] static constexpr std::uint32_t
  pack_chain_mode(std::uint32_t in_kind, std::uint32_t out_kind) noexcept {
    return in_kind | (out_kind << 8u);
  }

  template <typename T>
  [[nodiscard]] static UInt slot_byte_offset(Expr<luisa::uint> capacity,
                                             std::uint32_t prefix_stride,
                                             Expr<luisa::uint> slot) noexcept {
    return capacity * prefix_stride + slot * static_cast<luisa::uint>(sizeof(T));
  }

public:
  [[nodiscard]] std::size_t task_storage_bytes() const noexcept {
    return static_cast<std::size_t>(total_slot_stride()) *
               static_cast<std::size_t>(_capacity) +
           (_shadow_progress ? _shadow_progress.size_bytes() : 0u) +
           (_previous_shadow_triangle ? _previous_shadow_triangle.size_bytes() : 0u);
  }

  [[nodiscard]] std::size_t shadow_storage_bytes() const noexcept {
    return _shadow_storage ? _shadow_storage->size_bytes() : 0u;
  }

  DirectLightTaskQueue(
      luisa::compute::Device &device, DirectLightTaskEvaluator evaluator,
      std::uint32_t capacity, std::uint32_t execution_block_size,
      const luisa::compute::ShaderOption &shader_option,
      bool fuse_unoccluded_shadow = false,
      std::shared_ptr<const ShadowIntersectionBatchStorage> shadow_storage = {},
      bool may_have_shade_shadow = true,
      bool may_continue_shadow = true,
      std::span<const std::string_view> producer_continuations = {},
      std::shared_ptr<VirtualTextureCache> vt_cache = {},
      std::optional<std::uint32_t> shadow_chain_max_rounds = std::nullopt,
      std::shared_ptr<OocAccelCache> ooc_accel_cache = {},
      std::shared_ptr<OocInstancePartitionCache> ooc_instance_partition_cache = {},
      const DeviceFeatureSet &device_features = {}) noexcept
      : _shadow_storage{shadow_storage
                            ? std::move(shadow_storage)
                            : std::make_shared<ShadowIntersectionBatchStorage>(
                                  device, (may_have_shade_shadow || ooc_accel_cache)
                                              ? capacity : 1u)},
        _shadow_progress{(ooc_accel_cache || ooc_instance_partition_cache)
                             ? device.create_buffer<luisa::uint4>(capacity)
                             : luisa::compute::Buffer<luisa::uint4>{}},
        _previous_shadow_triangle{(may_have_shade_shadow && may_continue_shadow)
                                      ? device.create_buffer<luisa::uint2>(capacity)
                                      : luisa::compute::Buffer<luisa::uint2>{}},
        _tokens{device.create_buffer<luisa::uint>(capacity)},
        _indices{device.create_buffer<luisa::uint>(capacity)},
        _chained_indices{
            fuse_unoccluded_shadow
                ? device.create_buffer<luisa::uint>(capacity)
                : luisa::compute::Buffer<luisa::uint>{},
            (fuse_unoccluded_shadow && may_have_shade_shadow)
                ? device.create_buffer<luisa::uint>(capacity)
                : luisa::compute::Buffer<luisa::uint>{}},
        _scratch_count{device.create_buffer<luisa::uint>(5u)},
        _relocation_counts{device.create_buffer<luisa::uint>(2u)},
        _count{device.create_buffer<luisa::uint>(
            static_cast<unsigned>(direct_light_queue_count_words) +
            ((ooc_instance_partition_cache && ray_spatial_order_from_env().shadow &&
              device.compute_warp_size() == 32u)
                 ? static_cast<unsigned>(ShadowSpatialSort::counter_count) : 0u))},
        _producers{},
        _vt_cache{std::move(vt_cache)},
        _ooc_accel_cache{std::move(ooc_accel_cache)},
        _ooc_instance_partition_cache{std::move(ooc_instance_partition_cache)},
        _device_features{device_features},
        _capacity{capacity}, _execution_block_size{execution_block_size},
        _warp_size{static_cast<std::uint32_t>(device.compute_warp_size())},
        _fuse_unoccluded_shadow{fuse_unoccluded_shadow},
        _may_have_shade_shadow{may_have_shade_shadow},
        _may_continue_shadow{may_continue_shadow},
        _has_fallback_light_shader{evaluator.light_emission == nullptr},
        _defer_mis{evaluator.defer_mis},
        _shadow_chain_max_rounds{shadow_chain_max_rounds},
        _spectrum{evaluator.spectrum} {
    // Derive allocation and offsets from one layout, including optional
    // spectral, partition and delayed MIS fields.
    const auto bytes = static_cast<std::size_t>(capacity) * total_slot_stride();
    LUISA_ASSERT(bytes <= 0xffffffffull, "Shadow queue exceeds 32-bit byte offsets.");
    _task_buffer = device.create_byte_buffer(bytes);
    if (producer_continuations.empty()) {
      _producers.push_back(
          {.continuation = path_transition::shade_surface,
           .max_emitted_per_invocation = 1u});
    } else {
      _producers.reserve(producer_continuations.size());
      for (const auto name : producer_continuations) {
        _producers.push_back(
            {.continuation = luisa::string{name},
             .max_emitted_per_invocation = 1u});
      }
    }
    LUISA_ASSERT(execution_block_size != 0u,
                 "Direct-light consumer block size must be positive.");
    if (_ooc_instance_partition_cache && ray_spatial_order_from_env().shadow && _warp_size != 32u) {
      LUISA_WARNING("Skipping shadow spatial ray ordering on subgroup width {}. "
                    "The native radix requires 32 lanes.", _warp_size);
    }
    if (_count.size() > direct_light_queue_count_words) {
      const auto grid = _ooc_instance_partition_cache->ray_spatial_grid();
      _spatial_sort = std::make_unique<ShadowSpatialSort>(
          device, capacity, shader_option, _count, direct_light_queue_count_words,
          [this](UInt kind, UInt upper) { return source_count(1u, kind, upper); },
          [this](UInt kind, UInt x) { return source_slot(1u, kind, x); },
          [this, grid](UInt slot) {
            const auto buf = Expr<luisa::compute::ByteBuffer>{_task_buffer};
            const auto origin = buf.read<luisa::float4>(
                slot_byte_offset<luisa::float4>(_capacity, k_stride_ray_origin_tmin, slot));
            const auto direction = buf.read<luisa::float4>(
                slot_byte_offset<luisa::float4>(_capacity, k_stride_ray_dir_tmax, slot));
            return spatial_ray_key(grid, origin.xyz(), direction.xyz());
          });
    }
    const auto *trace_env = std::getenv("PSYCLES_OOC_QUEUE_TRACE");
    const bool trace_shadow = trace_env && std::string_view{trace_env} == "1";
    luisa::compute::Kernel1D<luisa::uint> initialize = [this](UInt capacity) {
      luisa::compute::set_block_size(256u);
      const auto x = dispatch_x();
      $if(x < capacity) { _tokens->write(x, 0u); };
      $if(x < 5u) { _scratch_count->write(x, 0u); };
      if (_spatial_sort) { _spatial_sort->initialize_verification(x, capacity); }
      $if(x < static_cast<luisa::uint>(_count.size())) {
        _count->write(x, 0u);
      };
      $if(x < 2u) {
        _relocation_counts->write(x, 0u);
      };
    };
    luisa::compute::Kernel1D<luisa::uint> clear_count_slot =
        [this](UInt slot) {
          luisa::compute::set_block_size(32u);
          _count->write(slot, 0u);
        };
    if (clear_count_slot.function()->name().empty()) {
      clear_count_slot.function()->set_name("shadow_queue_clear_count");
    }
    _clear_count_slot = device.compile(
        clear_count_slot, with_cost_model_option(
                              device, shader_option, "shadow_queue_clear_count"));
    luisa::compute::Kernel1D<luisa::uint, luisa::uint, luisa::uint>
        set_extent_and_clear_reloc =
            [this](UInt new_extent, UInt write_extent, UInt clear_reloc) {
              luisa::compute::set_block_size(32u);
              const auto x = dispatch_x();
              $if((x == 0u) & (write_extent != 0u)) {
                _count->write(3u, new_extent);
              };
              $if((x < 2u) & (clear_reloc != 0u)) {
                _relocation_counts->write(x, 0u);
              };
            };
    // Enumerate exactly the selected stage. Consumers dispatch the queue
    // count, not the whole pool.
    std::optional<luisa::compute::Kernel1D<luisa::uint, luisa::uint, luisa::uint,
                                           luisa::uint>>
        gather_kernel;
    const auto ws = device.compute_warp_size();
    if (ws >= 16u && ws <= 64u && (256u % ws) == 0u) {
      const std::uint32_t warp_shift =
          static_cast<std::uint32_t>(std::countr_zero(ws));
      const std::uint32_t warp_mask = ws - 1u;
      const std::uint32_t num_warps = 256u / ws;
      gather_kernel.emplace([this, ws, warp_shift, warp_mask, num_warps](
                                UInt token, UInt extent, UInt scratch_slot,
                                UInt clear_stage_count) {
        luisa::compute::set_block_size(256u);
        luisa::compute::Shared<luisa::uint> warp_totals{num_warps};
        luisa::compute::Shared<luisa::uint> block_base{1u};
        const auto slot = dispatch_x();
        $if(slot == 0u) {
          _scratch_count->write(scratch_slot ^ 1u, 0u);
          $if(clear_stage_count != 0u) {
            _count->write(token - 1u, 0u);
          };
        };
        const auto tid = luisa::compute::thread_x();
        const auto warp_id = tid >> warp_shift;
        const auto lane_id = tid & warp_mask;
        Bool active = false;
        $if(slot < extent) {
          active = _tokens->read(slot) == token;
        };
        const auto lane_prefix = luisa::compute::warp_prefix_count_bits(active);
        $if(lane_id == ws - 1u) {
          warp_totals[warp_id] =
              lane_prefix + luisa::compute::select(0u, 1u, active);
        };
        luisa::compute::sync_block();
        $if(warp_id == 0u) {
          UInt c = 0u;
          $if(lane_id < num_warps) { c = warp_totals[lane_id]; };
          const auto wp = luisa::compute::warp_prefix_sum(c);
          $if(lane_id < num_warps) { warp_totals[lane_id] = wp; };
          $if(lane_id == num_warps - 1u) {
            const auto total = wp + c;
            $if(total != 0u) {
              block_base[0u] =
                  _scratch_count->atomic(scratch_slot).fetch_add(total);
            };
          };
        };
        luisa::compute::sync_block();
        $if(active) {
          const auto index = block_base[0u] + warp_totals[warp_id] + lane_prefix;
          _indices->write(index, slot);
        };
      });
    } else {
      gather_kernel.emplace([this](UInt token, UInt extent, UInt scratch_slot,
                                   UInt clear_stage_count) {
        const auto slot = dispatch_x();
        $if(slot == 0u) {
          _scratch_count->write(scratch_slot ^ 1u, 0u);
          $if(clear_stage_count != 0u) {
            _count->write(token - 1u, 0u);
          };
        };
        $if(slot < extent) {
          $if(_tokens->read(slot) == token) {
            UInt index = def(0u);
            if (_warp_size > 1u) {
              const auto n = luisa::compute::warp_active_count_bits(true);
              const auto prefix = luisa::compute::warp_prefix_count_bits(true);
              UInt base = def(0u);
              $if(luisa::compute::warp_is_first_active_lane()) {
                base = _scratch_count->atomic(scratch_slot).fetch_add(n);
              };
              index = luisa::compute::warp_read_first_active_lane(base) + prefix;
            } else {
              index = _scratch_count->atomic(scratch_slot).fetch_add(1u);
            }
            _indices->write(index, slot);
          };
        };
      });
    }
    // Cycles' compact_paths stores source indices at 0 and hole indices at
    // live. If H slots below live are empty, exactly H live sources remain
    // above it. Thus H <= min(live, extent-live), and live+H <= extent:
    // both lists fit in the existing index allocation without overlapping.
    std::optional<luisa::compute::Kernel1D<luisa::uint, luisa::uint>>
        collect_kernel;
    if (ws >= 16u && ws <= 64u && (256u % ws) == 0u) {
      const std::uint32_t warp_shift =
          static_cast<std::uint32_t>(std::countr_zero(ws));
      const std::uint32_t warp_mask = ws - 1u;
      const std::uint32_t num_warps = 256u / ws;
      collect_kernel.emplace([this, ws, warp_shift, warp_mask, num_warps](
                                 UInt live, UInt extent) {
        luisa::compute::set_block_size(256u);
        luisa::compute::Shared<luisa::uint> warp_holes{num_warps};
        luisa::compute::Shared<luisa::uint> warp_srcs{num_warps};
        luisa::compute::Shared<luisa::uint> block_bases{2u};
        const auto slot = dispatch_x();
        const auto tid = luisa::compute::thread_x();
        const auto warp_id = tid >> warp_shift;
        const auto lane_id = tid & warp_mask;
        Bool is_hole = false;
        Bool is_src = false;
        $if(slot < extent) {
          const auto token = _tokens->read(slot);
          is_hole = (slot < live) & (token == 0u);
          is_src = (slot >= live) & (token != 0u);
        };
        const auto hole_prefix =
            luisa::compute::warp_prefix_count_bits(is_hole);
        const auto hole_total = luisa::compute::warp_read_lane(
            hole_prefix + luisa::compute::select(0u, 1u, is_hole), ws - 1u);
        const auto src_prefix = luisa::compute::warp_prefix_count_bits(is_src);
        const auto src_total = luisa::compute::warp_read_lane(
            src_prefix + luisa::compute::select(0u, 1u, is_src), ws - 1u);
        $if(lane_id == ws - 1u) {
          warp_holes[warp_id] = hole_total;
          warp_srcs[warp_id] = src_total;
        };
        luisa::compute::sync_block();
        $if(warp_id == 0u) {
          UInt my_holes = 0u;
          UInt my_srcs = 0u;
          $if(lane_id < num_warps) {
            my_holes = warp_holes[lane_id];
            my_srcs = warp_srcs[lane_id];
          };
          const auto holes_w_prefix =
              luisa::compute::warp_prefix_sum(my_holes);
          const auto srcs_w_prefix =
              luisa::compute::warp_prefix_sum(my_srcs);
          $if(lane_id < num_warps) {
            warp_holes[lane_id] = holes_w_prefix;
            warp_srcs[lane_id] = srcs_w_prefix;
          };
          $if(lane_id == num_warps - 1u) {
            const auto block_holes = holes_w_prefix + my_holes;
            $if(block_holes != 0u) {
              block_bases[0u] =
                  _relocation_counts->atomic(0u).fetch_add(block_holes);
            };
            const auto block_srcs = srcs_w_prefix + my_srcs;
            $if(block_srcs != 0u) {
              block_bases[1u] =
                  _relocation_counts->atomic(1u).fetch_add(block_srcs);
            };
          };
        };
        luisa::compute::sync_block();
        $if(is_hole) {
          _indices->write(
              live + block_bases[0u] + warp_holes[warp_id] + hole_prefix,
              slot);
        };
        $if(is_src) {
          _indices->write(
              block_bases[1u] + warp_srcs[warp_id] + src_prefix, slot);
        };
      });
    } else {
      collect_kernel.emplace([this](UInt live, UInt extent) {
        const auto slot = dispatch_x();
        $if(slot < extent) {
          const auto token = _tokens->read(slot);
          $if(slot < live) {
            $if(token == 0u) {
              const auto index = _relocation_counts->atomic(0u).fetch_add(1u);
              _indices->write(live + index, slot);
            };
          }
          $elif(token != 0u) {
            const auto index = _relocation_counts->atomic(1u).fetch_add(1u);
            _indices->write(index, slot);
          };
        };
      });
    }
    LUISA_INFO("Psycles shadow relocation: name='collect' kernel_{:016x}.",
               (*collect_kernel).function()->function().hash());
    // Only the dense relocation list reaches the payload-copy kernel. The
    // sources [live, extent) and holes [0, live) are disjoint, so the move is
    // in-place without a second payload allocation or inter-thread barriers.
    luisa::compute::Kernel1D<luisa::uint, luisa::uint> compact =
        [this, trace_shadow](UInt capacity, UInt live) {
          luisa::compute::set_block_size(128u);
          const auto index = dispatch_x();
          $if(index < _relocation_counts->read(1u)) {
            const auto source = _indices->read(index);
            const auto destination = _indices->read(live + index);
            const auto token = _tokens->read(source);
            const auto buf = Expr<luisa::compute::ByteBuffer>{_task_buffer};
            const auto read_chunk = [&]<typename T>(std::uint32_t prefix_stride) {
              return buf.read<T>(
                  slot_byte_offset<T>(capacity, prefix_stride, source));
            };
            const auto write_chunk = [&]<typename T>(std::uint32_t prefix_stride,
                                                     const Var<T> &value) {
              buf.write(
                  slot_byte_offset<T>(capacity, prefix_stride, destination),
                  value);
            };
            // Read each batch before writing it back: interleaving scalar
            // read/write pairs through the same ByteBuffer hides their
            // independence behind conservative alias barriers.
            const auto ray_origin_tmin =
                read_chunk.operator()<luisa::float4>(k_stride_ray_origin_tmin);
            const auto ray_dir_tmax =
                read_chunk.operator()<luisa::float4>(k_stride_ray_dir_tmax);
            const auto ray_ids =
                read_chunk.operator()<luisa::uint4>(k_stride_ray_ids);
            const auto throughput_and_term =
                read_chunk.operator()<luisa::float4>(
                    k_stride_throughput_and_term);
            const auto diffuse_glossy_0 =
                read_chunk.operator()<luisa::float4>(
                    k_stride_diffuse_glossy_0);
            const auto film_meta =
                read_chunk.operator()<luisa::uint4>(k_stride_film_meta);
            const auto glossy_yz =
                read_chunk.operator()<luisa::float2>(stride_glossy_yz());
            const auto transp_and_vol =
                read_chunk.operator()<luisa::uint>(stride_transp_and_vol());
            std::optional<Float> shadow_mis;
            if (_defer_mis) {
              shadow_mis = read_chunk.operator()<float>(stride_shadow_mis());
            }
            write_chunk.operator()<luisa::float4>(k_stride_ray_origin_tmin,
                                                  ray_origin_tmin);
            write_chunk.operator()<luisa::float4>(k_stride_ray_dir_tmax,
                                                  ray_dir_tmax);
            write_chunk.operator()<luisa::uint4>(k_stride_ray_ids, ray_ids);
            write_chunk.operator()<luisa::float4>(k_stride_throughput_and_term,
                                                  throughput_and_term);
            write_chunk.operator()<luisa::float4>(k_stride_diffuse_glossy_0,
                                                  diffuse_glossy_0);
            write_chunk.operator()<luisa::uint4>(k_stride_film_meta, film_meta);
            write_chunk.operator()<luisa::float2>(stride_glossy_yz(), glossy_yz);
            write_chunk.operator()<luisa::uint>(stride_transp_and_vol(),
                                                transp_and_vol);
            if (shadow_mis) {
              write_chunk.operator()<float>(stride_shadow_mis(), *shadow_mis);
            }
            const auto copy_shader_context = [&] {
              const auto diff_time_flags =
                  read_chunk.operator()<luisa::float4>(
                      k_stride_diff_time_flags);
              const auto rng_and_depths =
                  read_chunk.operator()<luisa::uint4>(
                      k_stride_rng_and_depths);
              const auto transm_and_portal =
                  read_chunk.operator()<luisa::uint>(
                      stride_transm_and_portal());
              write_chunk.operator()<luisa::float4>(k_stride_diff_time_flags,
                                                    diff_time_flags);
              write_chunk.operator()<luisa::uint4>(k_stride_rng_and_depths,
                                                   rng_and_depths);
              write_chunk.operator()<luisa::uint>(stride_transm_and_portal(),
                                                  transm_and_portal);
            };
            if (_may_have_shade_shadow) {
              copy_shader_context();
            }
            else if (_ooc_instance_partition_cache &&
                     _ooc_instance_partition_cache->sample_milestones_enabled()) {
              const auto rng_and_depths =
                  read_chunk.operator()<luisa::uint4>(
                      k_stride_rng_and_depths);
              write_chunk.operator()<luisa::uint4>(k_stride_rng_and_depths,
                                                   rng_and_depths);
            }
            $if(token == 1u) {
              if (_may_have_shade_shadow) {
                const auto nee_throughput =
                    read_chunk.operator()<luisa::float4>(
                        k_stride_nee_throughput);
                if (_has_fallback_light_shader) {
                  const auto fallback_light =
                      read_chunk.operator()<luisa::float4>(
                          k_stride_fallback_light);
                  write_chunk.operator()<luisa::float4>(k_stride_nee_throughput,
                                                        nee_throughput);
                  write_chunk.operator()<luisa::float4>(k_stride_fallback_light,
                                                        fallback_light);
                } else {
                  write_chunk.operator()<luisa::float4>(k_stride_nee_throughput,
                                                        nee_throughput);
                }
              } else {
                const auto diff_time_flags =
                    read_chunk.operator()<luisa::float4>(
                        k_stride_diff_time_flags);
                const auto rng_and_depths =
                    read_chunk.operator()<luisa::uint4>(
                        k_stride_rng_and_depths);
                const auto transm_and_portal =
                    read_chunk.operator()<luisa::uint>(
                        stride_transm_and_portal());
                const auto nee_throughput =
                    read_chunk.operator()<luisa::float4>(
                        k_stride_nee_throughput);
                if (_has_fallback_light_shader) {
                  const auto fallback_light =
                      read_chunk.operator()<luisa::float4>(
                          k_stride_fallback_light);
                  write_chunk.operator()<luisa::float4>(
                      k_stride_diff_time_flags, diff_time_flags);
                  write_chunk.operator()<luisa::uint4>(
                      k_stride_rng_and_depths, rng_and_depths);
                  write_chunk.operator()<luisa::uint>(
                      stride_transm_and_portal(), transm_and_portal);
                  write_chunk.operator()<luisa::float4>(
                      k_stride_nee_throughput, nee_throughput);
                  write_chunk.operator()<luisa::float4>(
                      k_stride_fallback_light, fallback_light);
                } else {
                  write_chunk.operator()<luisa::float4>(
                      k_stride_diff_time_flags, diff_time_flags);
                  write_chunk.operator()<luisa::uint4>(
                      k_stride_rng_and_depths, rng_and_depths);
                  write_chunk.operator()<luisa::uint>(
                      stride_transm_and_portal(), transm_and_portal);
                  write_chunk.operator()<luisa::float4>(
                      k_stride_nee_throughput, nee_throughput);
                }
              }
            };
            const auto extra_bytes = extra_spectral_bytes();
            const auto spectral_base = stride_spectral();
            std::uint32_t spectral_off = 0u;
            for (; spectral_off + 64u <= extra_bytes; spectral_off += 64u) {
              const auto v0 = read_chunk.operator()<luisa::float4>(
                  spectral_base + spectral_off);
              const auto v1 = read_chunk.operator()<luisa::float4>(
                  spectral_base + spectral_off + 16u);
              const auto v2 = read_chunk.operator()<luisa::float4>(
                  spectral_base + spectral_off + 32u);
              const auto v3 = read_chunk.operator()<luisa::float4>(
                  spectral_base + spectral_off + 48u);
              write_chunk.operator()<luisa::float4>(
                  spectral_base + spectral_off, v0);
              write_chunk.operator()<luisa::float4>(
                  spectral_base + spectral_off + 16u, v1);
              write_chunk.operator()<luisa::float4>(
                  spectral_base + spectral_off + 32u, v2);
              write_chunk.operator()<luisa::float4>(
                  spectral_base + spectral_off + 48u, v3);
            }
            const auto tail_float4_offset = spectral_off;
            luisa::vector<luisa::compute::Float4> tail_float4;
            for (; spectral_off + 16u <= extra_bytes; spectral_off += 16u) {
              tail_float4.emplace_back(
                  read_chunk.operator()<luisa::float4>(
                      spectral_base + spectral_off));
            }
            for (std::size_t i = 0u; i < tail_float4.size(); ++i) {
              write_chunk.operator()<luisa::float4>(
                  spectral_base + tail_float4_offset +
                      static_cast<std::uint32_t>(i) * 16u,
                  tail_float4[i]);
            }
            const auto tail_uint_offset = spectral_off;
            luisa::vector<luisa::compute::UInt> tail_uint;
            for (std::uint32_t off = tail_uint_offset; off < extra_bytes;
                 off += 4u) {
              tail_uint.emplace_back(
                  read_chunk.operator()<luisa::uint>(spectral_base + off));
            }
            for (std::size_t i = 0u; i < tail_uint.size(); ++i) {
              write_chunk.operator()<luisa::uint>(
                  spectral_base + tail_uint_offset +
                      static_cast<std::uint32_t>(i) * 4u,
                  tail_uint[i]);
            }
            if (_ooc_instance_partition_cache != nullptr) {
              const auto part_tested_lo =
                  read_chunk.operator()<luisa::uint4>(stride_part_tested_lo());
              const auto part_tested_hi =
                  read_chunk.operator()<luisa::uint4>(stride_part_tested_hi());
              write_chunk.operator()<luisa::uint4>(stride_part_tested_lo(),
                                                   part_tested_lo);
              write_chunk.operator()<luisa::uint4>(stride_part_tested_hi(),
                                                   part_tested_hi);
            }
            if (_shadow_progress) {
              const auto progress = _shadow_progress->read(source);
              _shadow_progress->write(destination, progress);
              // A suspended intersection can own a partial batch, or a
              // complete regular batch awaiting a partition cell.
              if (_may_have_shade_shadow || _ooc_accel_cache) {
                $if((token == 3u) | ((token == 2u) & (progress.y != 0u))) {
                  _shadow_storage->relocate(source, destination, capacity);
                  if (trace_shadow) {
                    $if(token == 2u) {
                      record_trace_event(shadow_retained_batch_relocations);
                    };
                  }
                };
              }
            } else if (_may_have_shade_shadow) {
              $if(token == 3u) {
                _shadow_storage->relocate(source, destination, capacity);
              };
            }
            if (_previous_shadow_triangle) {
              _previous_shadow_triangle->write(
                  destination, _previous_shadow_triangle->read(source));
            }
            _tokens->write(destination, token);
            _tokens->write(source, 0u);
          };
        };
    LUISA_INFO("Psycles shadow relocation: name='copy' kernel_{:016x}.",
               compact.function()->function().hash());
    const auto active_stages = _may_have_shade_shadow ? 3u : 2u;
    const bool vt_enabled = _vt_cache != nullptr;
    const bool ooc_enabled = _ooc_accel_cache != nullptr;
    const bool part_enabled = _ooc_instance_partition_cache != nullptr;
    std::array<std::optional<DirectLightConsumerKernel>, 3u> consumer_kernels;
    std::array<luisa::compute::ShaderOption, 3u> consumer_options;
    for (auto stage = 0u; stage < active_stages; ++stage) {
      const bool stage_may_have_shade_shadow = _may_have_shade_shadow;
      const bool stage_may_continue_shadow = _may_continue_shadow;
      const bool can_chain_out =
          fuse_unoccluded_shadow &&
          ((stage == 0u) ||
           (stage == 1u && stage_may_have_shade_shadow) ||
           (stage == 2u && stage_may_continue_shadow && !vt_enabled &&
            !ooc_enabled && !part_enabled));
      consumer_kernels[stage].emplace([this, evaluator, execution_block_size,
                                       stage, fuse_unoccluded_shadow,
                                       may_have_shade_shadow = stage_may_have_shade_shadow,
                                       can_chain_out,
                                       vt_enabled, ooc_enabled, part_enabled, trace_shadow](
                                          BufferFloat4 combined,
                                          BufferFloat4 light_passes,
                                          BufferFloat4 volume_guiding_raw,
                                          Var<RenderKernelParameters> parameters,
                                          UInt count,
                                          UInt chain_mode) noexcept {
        set_block_size(execution_block_size);
        if (_warp_size == 32u) {
          luisa::compute::set_warp_size(32u);
        }
        const auto x = dispatch_x();
        const auto in_kind = chain_mode & 0xffu;
        const auto out_kind = stage == 1u && _spatial_sort
                                  ? ((chain_mode >> 8u) & 0xffu) : chain_mode >> 8u;
        const UInt active_count = source_count(stage, in_kind, count);
        UInt slot = 0u;
        UInt next = 0u;
        const auto accumulate_visible =
            [&](const Var<DirectLightTaskCall> &task,
                const DirectLightSpectrumExtension *spec_ext) noexcept {
              const auto value = evaluator.contribution(
                  task, task.shadow_throughput, parameters, spec_ext);
              if (evaluator.nee_ris_table.enabled()) {
                $if(parameters.nee_ris_probe_active != 0u) {
                  evaluator.nee_ris_table.record_shadow_survived_pixel(
                      task.pixel, task.path_depth, value, parameters);
                };
              }
              const DirectLightTaskFilm film{
                  .combined = combined,
                  .light_passes = light_passes,
                  .volume_guiding_raw = volume_guiding_raw};
              const AtomicBufferFilmAccumulator film_acc{
                  film, evaluator.volume_guiding};
              accumulate_direct_light_to_film(film_acc, task, value);
            };
        // Warp-aggregate stage-counter updates, recording ballots only for
        // transitions reachable in this stage (stage/vt/ooc/part are constants).
        const auto accumulate_stage_counts = [&](UInt next) noexcept {
          if (_warp_size > 1u) {
            const bool may_1 = (stage == 0u && vt_enabled);
            const bool may_2 = (stage == 0u) ||
                               (stage == 1u && (ooc_enabled || part_enabled)) ||
                               (stage == 2u && _may_continue_shadow);
            const bool may_3 = (stage == 1u) || (stage == 2u && vt_enabled);
            if (may_1 || may_2 || may_3) {
              UInt c0 = 0u;
              UInt c1 = 0u;
              UInt c2 = 0u;
              if (may_1) { c0 = luisa::compute::warp_active_count_bits(next == 1u); }
              if (may_2) { c1 = luisa::compute::warp_active_count_bits(next == 2u); }
              if (may_3) { c2 = luisa::compute::warp_active_count_bits(next == 3u); }
              $if(luisa::compute::warp_is_first_active_lane()) {
                if (may_1) { $if(c0 != 0u) { _count->atomic(0u).fetch_add(c0); }; };
                if (may_2) { $if(c1 != 0u) { _count->atomic(1u).fetch_add(c1); }; };
                if (may_3) { $if(c2 != 0u) { _count->atomic(2u).fetch_add(c2); }; };
              };
            }
          } else {
            $if(next != 0u) { _count->atomic(next - 1u).fetch_add(1u); };
          }
        };
        $if(x < active_count) {
          if (stage == 1u && _spatial_sort) {
            $if((chain_mode & spatial_chain_flag) != 0u) {
              slot = _spatial_sort->sorted_slot(x);
            } $else { slot = source_slot(stage, in_kind, x); };
          } else { slot = source_slot(stage, in_kind, x); }
          const auto cap = parameters.wavefront_frame_capacity;
          const auto buf = Expr<luisa::compute::ByteBuffer>{_task_buffer};
          const auto read_chunk = [&]<typename T>(std::uint32_t prefix_stride) {
            return buf.read<T>(slot_byte_offset<T>(cap, prefix_stride, slot));
          };
          const auto write_chunk = [&]<typename T>(std::uint32_t prefix_stride,
                                                   const Var<T> &val) {
            buf.write(slot_byte_offset<T>(cap, prefix_stride, slot), val);
          };
          // Film-pass weights are untouched by shade_shadow; load them lazily
          // at accumulation so they stay out of the traversal/shading live range.
          const auto load_film_pass_weights = [&](Var<DirectLightTaskCall> &task, bool after_shade = false) noexcept {
            if (_defer_mis && !after_shade) {
              task.shadow_mis_weight = read_chunk.operator()<float>(stride_shadow_mis());
            }
            const auto dg0 = read_chunk.operator()<luisa::float4>(k_stride_diffuse_glossy_0);
            const auto gyz = read_chunk.operator()<luisa::float2>(stride_glossy_yz());
            const auto film = read_chunk.operator()<luisa::uint4>(k_stride_film_meta);
            task.diffuse_weight = dg0.xyz();
            task.glossy_weight = luisa::compute::make_float3(dg0.w, gyz.x, gyz.y);
            task.pixel = film.x;
            task.path_depth = film.y;
            task.path_flags = film.z;
            task.path_visibility = film.w;
          };
          if (stage == 0u) {
            Var<DirectLightTaskCall> task;
            const auto orig_tmin =
                read_chunk.operator()<luisa::float4>(k_stride_ray_origin_tmin);
            const auto dir_tmax =
                read_chunk.operator()<luisa::float4>(k_stride_ray_dir_tmax);
            const auto ids =
                read_chunk.operator()<luisa::uint4>(k_stride_ray_ids);
            const auto tv =
                read_chunk.operator()<luisa::uint>(stride_transp_and_vol());
            const auto tt = read_chunk.operator()<luisa::float4>(
                k_stride_throughput_and_term);
            const auto film =
                read_chunk.operator()<luisa::uint4>(k_stride_film_meta);
            const auto dtf =
                read_chunk.operator()<luisa::float4>(k_stride_diff_time_flags);
            const auto rng_d =
                read_chunk.operator()<luisa::uint4>(k_stride_rng_and_depths);
            const auto tp =
                read_chunk.operator()<luisa::uint>(stride_transm_and_portal());
            task.ray_origin = orig_tmin.xyz();
            task.ray_minimum = orig_tmin.w;
            task.ray_direction = dir_tmax.xyz();
            task.ray_maximum = dir_tmax.w;
            task.source_object = ids.x;
            task.source_primitive = ids.y;
            task.light_object = ids.z;
            task.light_primitive = ids.w;
            task.transparent_depth = (tv & 0xffffu).cast<std::uint16_t>();
            task.volume_bounds_bounce = tv >> 16u;
            task.unshadowed_contribution = tt.xyz();
            task.light_terminate_sample = tt.w;
            task.path_depth = film.y;
            task.path_flags = film.z;
            task.ray_dP = dtf.x;
            task.ray_dD = dtf.y;
            task.ray_time = dtf.z;
            task.shader_flags = dtf.w.bitcast<luisa::uint>();
            task.sample_index = rng_d.x;
            task.rng_hash = rng_d.y;
            task.rng_offset = rng_d.z;
            task.diffuse_depth = (rng_d.w & 0xffffu).cast<std::uint16_t>();
            task.glossy_depth = (rng_d.w >> 16u).cast<std::uint16_t>();
            task.transmission_depth = tp & 0xffffu;
            task.portal_depth = (tp >> 16u).cast<std::uint16_t>();
            const auto nee_chunk =
                read_chunk.operator()<luisa::float4>(k_stride_nee_throughput);
            task.nee_path_throughput = nee_chunk.xyz();
            Float fallback_light_w = 0.0f;
            if (_has_fallback_light_shader) {
              const auto fallback_chunk =
                  read_chunk.operator()<luisa::float4>(k_stride_fallback_light);
              task.light_shader = fallback_chunk.xyz();
              fallback_light_w = fallback_chunk.w;
            }
            std::optional<DirectLightSpectrumExtension> spec;
            if (is_spectral()) {
              spec.emplace(DirectLightSpectrumExtension{
                  .unshadowed_contribution = _spectrum->zero(),
                  .nee_path_throughput = _spectrum->zero(),
                  .light_shader = _spectrum->zero(),
                  .shadow_throughput = _spectrum->zero(),
                  .u_lambda = 0.0f});
              _spectrum->unpack_direct_light_ext(
                  buf, parameters.wavefront_frame_capacity, slot,
                  stride_spectral(), task.unshadowed_contribution,
                  task.nee_path_throughput, nee_chunk.w, task.light_shader,
                  fallback_light_w, spec->unshadowed_contribution,
                  &spec->nee_path_throughput,
                  _has_fallback_light_shader ? &spec->light_shader : nullptr,
                  spec->u_lambda);
              spec->shadow_throughput = spec->unshadowed_contribution;
            }
            UInt vt_miss = vt_invalid_page;
            $if(evaluator.shade_light_nee(
                    task, parameters, vt_enabled ? &vt_miss : nullptr,
                    spec ? &*spec : nullptr)) {
              if (evaluator.nee_ris_table.enabled()) {
                $if(parameters.nee_ris_probe_active != 0u) {
                  task.pixel = film.x;
                  if (_defer_mis) {
                    task.shadow_mis_weight =
                        read_chunk.operator()<float>(stride_shadow_mis());
                  }
                  const auto prop_rgb = evaluator.contribution(
                      task, task.shadow_throughput, parameters,
                      spec ? &*spec : nullptr);
                  $if(any(prop_rgb != 0.0f)) {
                    evaluator.nee_ris_table.record_shadow_proposed_pixel(
                        task.pixel, task.path_depth, prop_rgb, parameters);
                  };
                };
              }
              write_chunk.operator()<luisa::float4>(
                  k_stride_throughput_and_term,
                  def(luisa::compute::make_float4(task.shadow_throughput, 0.0f)));
              if (is_spectral()) {
                _spectrum->pack_direct_light_ext(
                    buf, parameters.wavefront_frame_capacity, slot,
                    stride_spectral(), spec->shadow_throughput, nullptr,
                    nullptr, spec->u_lambda);
              }
              next = 2u;
            };
            if (vt_enabled) {
              $if(vt_miss != vt_invalid_page) {
                next = 1u;
                _vt_cache->record_aux_miss(vt_miss);
                record_miss_flag(4u);
              };
            }
          } else if (stage == 1u) {
            Var<DirectLightTaskCall> task;
            const auto orig_tmin =
                read_chunk.operator()<luisa::float4>(k_stride_ray_origin_tmin);
            const auto dir_tmax =
                read_chunk.operator()<luisa::float4>(k_stride_ray_dir_tmax);
            const auto ids =
                read_chunk.operator()<luisa::uint4>(k_stride_ray_ids);
            const auto tv =
                read_chunk.operator()<luisa::uint>(stride_transp_and_vol());
            task.ray_origin = orig_tmin.xyz();
            task.ray_minimum = orig_tmin.w;
            task.ray_direction = dir_tmax.xyz();
            task.ray_maximum = dir_tmax.w;
            task.source_object = ids.x;
            task.source_primitive = ids.y;
            task.light_object = ids.z;
            task.light_primitive = ids.w;
            task.transparent_depth = (tv & 0xffffu).cast<std::uint16_t>();
            task.volume_bounds_bounce = tv >> 16u;
            const auto use_summary =
                evaluator.intersect_shadow != nullptr &&
                evaluator.intersect_shadow->has_summary_callable();
            UInt batch_blocked = 0u;
            luisa::compute::UInt2 previous_triangle = luisa::compute::make_uint2(~0u);
            if (_previous_shadow_triangle) {
              previous_triangle = _previous_shadow_triangle->read(slot);
            }
            UInt batch_count = 0u;
            UInt batch_total = 0u;
            luisa::compute::UInt4 progress = luisa::compute::make_uint4(0u);
            UInt regular_miss = ooc_invalid_geometry;
            UInt cell_miss = ooc_part_invalid_id;
            const auto ray = luisa::compute::make_ray(
                task.ray_origin, task.ray_direction, task.ray_minimum,
                task.ray_maximum);
            const auto trace_regular = [&] {
              if (use_summary || ooc_enabled) {
                const auto remaining =
                    parameters.transparent_max_bounces -
                    luisa::compute::min(task.transparent_depth.cast<unsigned>(),
                                        parameters.transparent_max_bounces);
                if (ooc_enabled) {
                  const auto summary =
                      evaluator.intersect_shadow->resume_summary_callable()(
                          ray, task.source_object, task.source_primitive,
                          task.light_object, task.light_primitive, previous_triangle, remaining,
                          slot, parameters.wavefront_frame_capacity,
                          progress.x, progress.y, progress.z);
                  batch_count = summary.x;
                  batch_total = summary.y;
                  batch_blocked = summary.z;
                  regular_miss = summary.w;
                  if (trace_shadow) {
                    $if((batch_blocked == shadow_result_ooc_miss) &
                        (regular_miss > progress.x)) {
                      record_trace_event(shadow_cursor_advances);
                    };
                  }
                  progress.x = regular_miss;
                } else {
                  const auto summary =
                      evaluator.intersect_shadow->summary_callable()(
                          ray, task.source_object, task.source_primitive,
                          task.light_object, task.light_primitive, previous_triangle, remaining,
                          slot, parameters.wavefront_frame_capacity);
                  batch_blocked = summary.blocked;
                  batch_count = summary.count;
                  batch_total = summary.total;
                }
              } else {
                const auto batch = evaluator.intersect(task, parameters, previous_triangle);
                batch_blocked = batch.blocked;
                batch_count = batch.count;
                batch_total = batch.total;
                $if(batch_blocked == 0u) {
                  if (fuse_unoccluded_shadow) {
                    $if(batch_count != 0u) {
                      _shadow_storage->write_batch(
                          slot, batch, parameters.wavefront_frame_capacity);
                    };
                  } else {
                    _shadow_storage->write_batch(
                        slot, batch, parameters.wavefront_frame_capacity);
                  }
                };
              }
            };
            if (ooc_enabled || part_enabled) {
              progress = _shadow_progress->read(slot);
              batch_count = progress.y;
              batch_total = progress.z;
              if (trace_shadow) {
                $if((progress.w & regular_shadow_complete) != 0u) {
                  record_trace_event(shadow_regular_reuses);
                };
              }
              $if((progress.w & regular_shadow_complete) == 0u) {
                trace_regular();
                progress.y = batch_count;
                progress.z = batch_total;
                $if(batch_blocked == 0u) { progress.w |= regular_shadow_complete; };
              };
            } else {
              trace_regular();
            }
            if (part_enabled) {
              $if((batch_blocked != 1u) &
                  ((progress.w & partition_shadow_complete) == 0u)) {
                auto tested_lo =
                    read_chunk.operator()<luisa::uint4>(stride_part_tested_lo());
                auto tested_hi =
                    read_chunk.operator()<luisa::uint4>(stride_part_tested_hi());
                const auto pstep =
                    _ooc_instance_partition_cache->emit_trace_shadow_any_step(
                        ray, shadow_visibility,
                        task.source_object, task.source_primitive, tested_lo,
                        tested_hi, task.light_object);
                write_chunk.operator()<luisa::uint4>(stride_part_tested_lo(),
                                                     tested_lo);
                write_chunk.operator()<luisa::uint4>(stride_part_tested_hi(),
                                                     tested_hi);
                $if(pstep.occluded) {
                  if (trace_shadow && ooc_enabled) {
                    $if(batch_blocked == shadow_result_ooc_miss) {
                      record_trace_event(shadow_partition_blocks_on_regular_miss);
                    };
                  }
                  batch_blocked = 1u;
                } $elif(pstep.miss_cell == ooc_part_invalid_id) {
                  progress.w |= partition_shadow_complete;
                } $else {
                  cell_miss = pstep.miss_cell;
                };
              };
            }
            if (ooc_enabled || part_enabled) {
              $if(batch_blocked != 1u) {
                _shadow_progress->write(slot, progress);
                if (ooc_enabled) {
                  $if(batch_blocked == shadow_result_ooc_miss) {
                    if (trace_shadow) {
                      record_trace_event(shadow_regular_miss_requests);
                    }
                    _ooc_accel_cache->record_aux_miss(regular_miss);
                    record_miss_flag(5u);
                    next = 2u;
                  };
                }
                if (part_enabled) {
                  $if(cell_miss != ooc_part_invalid_id) {
                    _ooc_instance_partition_cache->record_aux_miss(cell_miss);
                    record_miss_flag(6u);
                    batch_blocked = shadow_result_ooc_miss;
                    next = 2u;
                  };
                }
              };
            }
            $if(batch_blocked == 0u) {
              if (fuse_unoccluded_shadow) {
                $if(batch_count == 0u) {
                  $if(task.volume_bounds_bounce <= shadow_volume_bounds_max) {
                    task.shadow_throughput =
                        read_chunk.operator()<luisa::float4>(
                            k_stride_throughput_and_term)
                            .xyz();
                    load_film_pass_weights(task);
                    std::optional<DirectLightSpectrumExtension> spec;
                    if (is_spectral()) {
                      spec.emplace(DirectLightSpectrumExtension{
                          .unshadowed_contribution = _spectrum->zero(),
                          .nee_path_throughput = _spectrum->zero(),
                          .light_shader = _spectrum->zero(),
                          .shadow_throughput = _spectrum->zero(),
                          .u_lambda = 0.0f});
                      _spectrum->unpack_direct_light_ext(
                          buf, parameters.wavefront_frame_capacity, slot,
                          stride_spectral(), task.shadow_throughput,
                          make_float3(0.0f), 0.0f, make_float3(0.0f), 0.0f,
                          spec->shadow_throughput, nullptr, nullptr,
                          spec->u_lambda);
                    }
                    accumulate_visible(task, spec ? &*spec : nullptr);
                  };
                }
                $else {
                  if (use_summary) {
                    _shadow_storage->write_summary(
                        slot, batch_count, batch_total, 0u,
                        parameters.wavefront_frame_capacity);
                  }
                  next = 3u;
                };
              } else {
                if (use_summary) {
                  _shadow_storage->write_summary(
                      slot, batch_count, batch_total, 0u,
                      parameters.wavefront_frame_capacity);
                }
                next = 3u;
              }
            };
          } else {
            const auto saved_summary = _shadow_storage->read_summary(
                slot, parameters.wavefront_frame_capacity);
            const auto batch_blocked = saved_summary->blocked;
            const auto batch_count = saved_summary->count;
            $if(batch_blocked == 0u) {
              $if(batch_count == 0u) {
                Var<DirectLightTaskCall> task;
                const auto tv = read_chunk.operator()<luisa::uint>(stride_transp_and_vol());
                task.volume_bounds_bounce = tv >> 16u;
                $if(task.volume_bounds_bounce <= shadow_volume_bounds_max) {
                  task.shadow_throughput =
                      read_chunk.operator()<luisa::float4>(k_stride_throughput_and_term).xyz();
                  load_film_pass_weights(task);
                  std::optional<DirectLightSpectrumExtension> spec;
                  if (is_spectral()) {
                    spec.emplace(DirectLightSpectrumExtension{
                        .unshadowed_contribution = _spectrum->zero(),
                        .nee_path_throughput = _spectrum->zero(),
                        .light_shader = _spectrum->zero(),
                        .shadow_throughput = _spectrum->zero(),
                        .u_lambda = 0.0f});
                    _spectrum->unpack_direct_light_ext(
                        buf, parameters.wavefront_frame_capacity, slot,
                        stride_spectral(), task.shadow_throughput,
                        make_float3(0.0f), 0.0f, make_float3(0.0f), 0.0f,
                        spec->shadow_throughput, nullptr, nullptr,
                        spec->u_lambda);
                  }
                  accumulate_visible(task, spec ? &*spec : nullptr);
                };
              }
              $else {
                Var<DirectLightTaskCall> task;
                const auto orig_tmin = read_chunk.operator()<luisa::float4>(k_stride_ray_origin_tmin);
                const auto dir_tmax = read_chunk.operator()<luisa::float4>(k_stride_ray_dir_tmax);
                const auto tv = read_chunk.operator()<luisa::uint>(stride_transp_and_vol());
                const auto film = read_chunk.operator()<luisa::uint4>(k_stride_film_meta);
                const auto dtf = read_chunk.operator()<luisa::float4>(k_stride_diff_time_flags);
                const auto rng_d = read_chunk.operator()<luisa::uint4>(k_stride_rng_and_depths);
                const auto tp = read_chunk.operator()<luisa::uint>(stride_transm_and_portal());
                task.ray_origin = orig_tmin.xyz();
                task.ray_minimum = orig_tmin.w;
                task.ray_direction = dir_tmax.xyz();
                task.ray_maximum = dir_tmax.w;
                task.transparent_depth = (tv & 0xffffu).cast<std::uint16_t>();
                task.volume_bounds_bounce = tv >> 16u;
                task.shadow_throughput =
                    read_chunk.operator()<luisa::float4>(k_stride_throughput_and_term).xyz();
                task.path_depth = film.y;
                task.path_flags = film.z;
                task.ray_dP = dtf.x;
                task.ray_dD = dtf.y;
                task.ray_time = dtf.z;
                task.sample_index = rng_d.x;
                task.rng_hash = rng_d.y;
                task.rng_offset = rng_d.z;
                task.diffuse_depth = (rng_d.w & 0xffffu).cast<std::uint16_t>();
                task.glossy_depth = (rng_d.w >> 16u).cast<std::uint16_t>();
                task.transmission_depth = tp & 0xffffu;
                task.portal_depth = (tp >> 16u).cast<std::uint16_t>();
                Var<ShadowIntersectionBatchCall> batch;
                if (evaluator.intersect_shadow != nullptr &&
                    evaluator.intersect_shadow->has_summary_callable()) {
                  batch = _shadow_storage->materialize(
                      slot, saved_summary, task.ray_maximum,
                      parameters.wavefront_frame_capacity);
                } else {
                  batch = _shadow_storage->read_batch(
                      slot, parameters.wavefront_frame_capacity);
                }
                UInt vt_miss = vt_invalid_page;
                std::optional<DirectLightSpectrumExtension> spec;
                if (is_spectral()) {
                  spec.emplace(DirectLightSpectrumExtension{
                      .unshadowed_contribution = _spectrum->zero(),
                      .nee_path_throughput = _spectrum->zero(),
                      .light_shader = _spectrum->zero(),
                      .shadow_throughput = _spectrum->zero(),
                      .u_lambda = 0.0f});
                  _spectrum->unpack_direct_light_ext(
                      buf, parameters.wavefront_frame_capacity, slot,
                      stride_spectral(), task.shadow_throughput,
                      make_float3(0.0f), 0.0f, make_float3(0.0f), 0.0f,
                      spec->shadow_throughput, nullptr, nullptr,
                      spec->u_lambda);
                }
                luisa::compute::UInt2 last_triangle = luisa::compute::make_uint2(~0u);
                if (_defer_mis) {
                  task.shadow_mis_weight = read_chunk.operator()<float>(stride_shadow_mis());
                  if (evaluator.photon_scene && evaluator.photon_scene->has_receiver_links) {
                    task.light_object = read_chunk.operator()<luisa::uint4>(k_stride_ray_ids).z;
                  }
                }
                const auto step = evaluator.shade_shadow(
                    task, batch, parameters, vt_enabled ? &vt_miss : nullptr,
                    spec ? &*spec : nullptr,
                    _previous_shadow_triangle ? &last_triangle : nullptr);
                Bool row_vt_missed = false;
                if (vt_enabled) {
                  row_vt_missed = (vt_miss != vt_invalid_page);
                  $if(row_vt_missed) {
                    next = 3u;
                    _vt_cache->record_aux_miss(vt_miss);
                    record_miss_flag(4u);
                  };
                }
                $if(!row_vt_missed) {
                  if (_may_continue_shadow) {
                    $if(step.continue_shadow) {
                      if (_defer_mis) {
                        write_chunk.operator()<float>(stride_shadow_mis(), task.shadow_mis_weight);
                      }
                      if (_previous_shadow_triangle) {
                        _previous_shadow_triangle->write(slot, last_triangle);
                      }
                      if (ooc_enabled || part_enabled) {
                        // The new t_min and remaining transparent budget start
                        // another regular batch. The new segment is a subset
                        // of the one just proved clear of partition blockers.
                        _shadow_progress->write(slot, luisa::compute::make_uint4(
                            0u, 0u, 0u,
                            part_enabled ? partition_shadow_complete : 0u));
                      }
                      write_chunk.operator()<luisa::float4>(
                          k_stride_ray_origin_tmin,
                          def(luisa::compute::make_float4(task.ray_origin,
                                                          task.ray_minimum)));
                      write_chunk.operator()<luisa::float4>(
                          k_stride_throughput_and_term,
                          def(luisa::compute::make_float4(task.shadow_throughput,
                                                          0.0f)));
                      if (is_spectral()) {
                        _spectrum->pack_direct_light_ext(
                            buf, parameters.wavefront_frame_capacity, slot,
                            stride_spectral(), spec->shadow_throughput, nullptr,
                            nullptr, spec->u_lambda);
                      }
                      write_chunk.operator()<luisa::uint>(
                          stride_transp_and_vol(),
                          def((task.transparent_depth.cast<luisa::uint>() &
                               0xffffu) |
                              (luisa::compute::min(task.volume_bounds_bounce,
                                                   0xffffu)
                               << 16u)));
                      write_chunk.operator()<luisa::uint4>(
                          k_stride_rng_and_depths,
                          def(luisa::compute::make_uint4(
                              task.sample_index, task.rng_hash, task.rng_offset,
                              task.diffuse_depth.cast<unsigned>() |
                                  (task.glossy_depth.cast<unsigned>() << 16u))));
                      next = 2u;
                    }
                    $elif(step.visible) {
                      load_film_pass_weights(task, true);
                      accumulate_visible(task, spec ? &*spec : nullptr);
                    };
                  } else {
                    $if(step.visible) {
                      load_film_pass_weights(task, true);
                      accumulate_visible(task, spec ? &*spec : nullptr);
                    };
                  }
                };
              };
            };
          }
          if (_ooc_instance_partition_cache && _ooc_instance_partition_cache->sample_milestones_enabled()) {
            $if(next == 0u) {
              const auto sample_id = read_chunk.operator()<luisa::uint4>(k_stride_rng_and_depths).x;
              const auto pixel = read_chunk.operator()<luisa::uint4>(k_stride_film_meta).x;
              _ooc_instance_partition_cache->change_sample_credit(sample_id, pixel, false);
            };
          }
        };
        if (can_chain_out) {
          const auto target_next =
              static_cast<luisa::uint>(stage == 1u ? 3u : 2u);
          $if(out_kind != 0u) {
            UInt out_count_slot = out_kind + 1u;
            if (stage != 0u && may_have_shade_shadow) {
              out_count_slot =
                  select(out_kind - 2u, out_kind + 1u, out_kind <= 3u);
            }
            const auto clear_count_slot =
                2u + (((out_count_slot - 2u) + 1u) % 3u);
            $if(x == 0u) {
              if (stage == 0u) {
                _count->atomic(0u).fetch_sub(active_count);
              } else {
                $if(in_kind == 0u) {
                  _count->atomic(stage).fetch_sub(active_count);
                };
              }
              _scratch_count->write(clear_count_slot, 0u);
            };
            const auto survived = (x < active_count) & (next == target_next);
            $if((x < active_count) & (next == 0u)) {
              _tokens->write(slot, 0u);
            };
            if ((vt_enabled && stage != 1u) ||
                ((ooc_enabled || part_enabled) && stage == 1u)) {
              const auto retry_tok = static_cast<luisa::uint>(stage + 1u);
              const auto vt_retry = (x < active_count) & (next == retry_tok);
              $if(vt_retry) {
                _tokens->write(slot, retry_tok);
              };
              if (_warp_size > 1u) {
                const auto miss_lanes =
                    luisa::compute::warp_active_count_bits(vt_retry);
                $if(luisa::compute::warp_is_first_active_lane()) {
                  $if(miss_lanes != 0u) {
                    _count->atomic(stage).fetch_add(miss_lanes);
                  };
                };
              } else {
                $if(vt_retry) {
                  _count->atomic(stage).fetch_add(1u);
                };
              }
            }
            const auto append_chained =
                [&](const luisa::compute::Buffer<luisa::uint> &dst_indices) noexcept {
                  $if(survived) {
                    const auto out_idx = warp_append_slot(
                        _scratch_count, out_count_slot, _warp_size);
                    dst_indices->write(out_idx, slot);
                  };
                };
            if (stage == 0u || !may_have_shade_shadow) {
              append_chained(_chained_indices[0u]);
            } else {
              $if(out_kind <= 3u) {
                append_chained(_chained_indices[0u]);
              }
              $else {
                append_chained(_chained_indices[1u]);
              };
            }
          }
          $else {
            $if(x < active_count) {
              _tokens->write(slot, next);
              if (stage == 0u) {
                $if(x == 0u) { _count->atomic(0u).fetch_sub(active_count); };
              } else {
                $if((x == 0u) & (in_kind == 0u)) {
                  _count->atomic(stage).fetch_sub(active_count);
                };
              }
              accumulate_stage_counts(next);
            };
          };
        } else {
          $if(x < active_count) {
            _tokens->write(slot, next);
            $if((x == 0u) & (in_kind == 0u)) {
              _count->atomic(stage).fetch_sub(active_count);
            };
            if (!(stage == 2u && !_may_continue_shadow && !vt_enabled)) {
              accumulate_stage_counts(next);
            }
          };
        }
      });
      if ((*consumer_kernels[stage]).function()->name().empty()) {
        (*consumer_kernels[stage]).function()->set_name(
            luisa::string{"shadow_queue_stage_"} +
            luisa::string{stage_name(stage)});
      }
      LUISA_INFO("Psycles shadow stage: name='{}' kernel_{:016x} block_size={}.",
                 stage_name(stage),
                 (*consumer_kernels[stage]).function()->function().hash(),
                 execution_block_size);
      consumer_options[stage] = with_cost_model_option(
          device, shader_option,
          luisa::string{"shadow_queue_stage_"} + luisa::string{stage_name(stage)});
    }
    if (initialize.function()->name().empty()) {
      initialize.function()->set_name("shadow_queue_init");
    }
    if (set_extent_and_clear_reloc.function()->name().empty()) {
      set_extent_and_clear_reloc.function()->set_name("shadow_queue_set_extent");
    }
    if ((*gather_kernel).function()->name().empty()) {
      (*gather_kernel).function()->set_name("shadow_queue_gather");
    }
    if ((*collect_kernel).function()->name().empty()) {
      (*collect_kernel).function()->set_name("shadow_queue_collect_reloc");
    }
    if (compact.function()->name().empty()) {
      compact.function()->set_name("shadow_queue_compact");
    }
    psycles::parallel_for(5u + active_stages, [&](std::size_t idx) {
      switch (idx) {
        case 0u:
          _initialize = device.compile(
              initialize, with_cost_model_option(device, shader_option,
                                                 "shadow_queue_init"));
          break;
        case 1u:
          _set_extent_and_clear_reloc = device.compile(
              set_extent_and_clear_reloc,
              with_cost_model_option(device, shader_option,
                                     "shadow_queue_set_extent"));
          break;
        case 2u:
          _gather = device.compile(
              *gather_kernel, with_cost_model_option(device, shader_option,
                                                     "shadow_queue_gather"));
          break;
        case 3u:
          _collect_relocations = device.compile(
              *collect_kernel,
              with_cost_model_option(device, shader_option,
                                     "shadow_queue_collect_reloc"));
          break;
        case 4u:
          _compact = device.compile(
              compact, with_cost_model_option(device, shader_option,
                                              "shadow_queue_compact"));
          break;
        default: {
          const auto stage = idx - 5u;
          _consumers[stage] = device.compile(
              *consumer_kernels[stage], consumer_options[stage]);
          break;
        }
      }
    });
    _clear_count_slot.set_name("aux_shadow_clear_count");
    _initialize.set_name("aux_shadow_init");
    _set_extent_and_clear_reloc.set_name("aux_shadow_set_extent");
    _gather.set_name("aux_shadow_gather");
    _collect_relocations.set_name("aux_shadow_collect_reloc");
    _compact.set_name("aux_shadow_compact");
    for (auto stage = 0u; stage < active_stages; ++stage) {
      _consumers[stage].set_name(
          luisa::string{"aux_shadow_stage_"} + luisa::string{stage_name(stage)});
    }
    if (execution_policy(device).properties.timeline_active) {
      auto lbl = [&](const char *name, std::uint64_t handle) noexcept {
        if (handle == 0ull || handle == luisa::compute::invalid_resource_handle) {
          return;
        }
        char qbuf[192];
        std::snprintf(qbuf, sizeof(qbuf), "timeline_label:shader:%llu:%s",
                      static_cast<unsigned long long>(handle), name);
        static_cast<void>(device.impl()->query(qbuf));
      };
      lbl("aux_shadow_clear_count", _clear_count_slot.handle());
      lbl("aux_shadow_init", _initialize.handle());
      lbl("aux_shadow_set_extent", _set_extent_and_clear_reloc.handle());
      lbl("aux_shadow_gather", _gather.handle());
      lbl("aux_shadow_collect_reloc", _collect_relocations.handle());
      lbl("aux_shadow_compact", _compact.handle());
      for (auto stage = 0u; stage < active_stages; ++stage) {
        char cname[64];
        std::snprintf(cname, sizeof(cname), "aux_shadow_consumer_%u", stage);
        lbl(cname, _consumers[stage].handle());
      }
    }
  }

  [[nodiscard]] luisa::string_view name() const noexcept override {
    return "direct_light_shadow";
  }

  [[nodiscard]] std::uint32_t capacity() const noexcept override { return _capacity; }

  [[nodiscard]] luisa::span<const luisa::compute::coro::WavefrontCoroAuxiliaryProducer>
  producers() const noexcept override {
    return _producers;
  }

  void emit(Var<DirectLightTaskCall> task,
            Expr<std::uint32_t> runtime_capacity,
            const DirectLightSpectrumExtension *spectral = nullptr)
      const noexcept override {
    if (is_spectral()) {
      LUISA_ASSERT(spectral != nullptr,
                   "Spectral direct-light queue requires spectral extension.");
    }
    const auto buf = Expr<luisa::compute::ByteBuffer>{_task_buffer};
    const auto tokens =
        Expr<luisa::compute::Buffer<luisa::uint>>{_tokens};
    const auto queue_count = Expr<luisa::compute::Buffer<luisa::uint>>{_count};

    const auto slot = warp_append_slot(queue_count, 3u, _warp_size);

    const auto valid_slot = slot < runtime_capacity;
    const auto is_const_light = task.constant_light_shader != 0u;
    const auto token = select(1u, 2u, is_const_light);
    // Admission control proves slot < capacity. Keep the guard as a local
    // memory-safety invariant: if a producer ever violates its declared
    // bound, the scheduler observes count > capacity and diagnoses it
    // without permitting an out-of-bounds payload write.
    $if(valid_slot) {
      buf.write(slot_byte_offset<luisa::float4>(runtime_capacity,
                                                k_stride_ray_origin_tmin, slot),
                luisa::compute::make_float4(task.ray_origin, task.ray_minimum));
      buf.write(slot_byte_offset<luisa::float4>(runtime_capacity,
                                                k_stride_ray_dir_tmax, slot),
                luisa::compute::make_float4(task.ray_direction, task.ray_maximum));
      buf.write(slot_byte_offset<luisa::uint4>(runtime_capacity,
                                               k_stride_ray_ids, slot),
                luisa::compute::make_uint4(task.source_object,
                                           task.source_primitive,
                                           task.light_object,
                                           task.light_primitive));
      buf.write(
          slot_byte_offset<luisa::uint>(runtime_capacity,
                                        stride_transp_and_vol(), slot),
          (task.transparent_depth.cast<luisa::uint>() & 0xffffu) |
              (luisa::compute::min(task.volume_bounds_bounce, 0xffffu) << 16u));
      if (_defer_mis) {
        buf.write(slot_byte_offset<float>(runtime_capacity, stride_shadow_mis(), slot),
                  task.shadow_mis_weight);
      }
      const auto initial_throughput = select(
          task.unshadowed_contribution, task.shadow_throughput, is_const_light);
      buf.write(slot_byte_offset<luisa::float4>(
                    runtime_capacity, k_stride_throughput_and_term, slot),
                luisa::compute::make_float4(initial_throughput,
                                            task.light_terminate_sample));
      buf.write(slot_byte_offset<luisa::float4>(
                    runtime_capacity, k_stride_diffuse_glossy_0, slot),
                luisa::compute::make_float4(task.diffuse_weight,
                                            task.glossy_weight.x));
      buf.write(slot_byte_offset<luisa::float2>(runtime_capacity,
                                                stride_glossy_yz(), slot),
                luisa::compute::make_float2(task.glossy_weight.y,
                                            task.glossy_weight.z));
      buf.write(slot_byte_offset<luisa::uint4>(runtime_capacity,
                                               k_stride_film_meta, slot),
                luisa::compute::make_uint4(task.pixel, task.path_depth,
                                           task.path_flags,
                                           task.path_visibility));
      const auto write_shader_context = [&] {
        buf.write(slot_byte_offset<luisa::float4>(
                      runtime_capacity, k_stride_diff_time_flags, slot),
                  luisa::compute::make_float4(
                      task.ray_dP, task.ray_dD, task.ray_time,
                      task.shader_flags.bitcast<float>()));
        buf.write(
            slot_byte_offset<luisa::uint4>(runtime_capacity,
                                           k_stride_rng_and_depths, slot),
            luisa::compute::make_uint4(
                task.sample_index, task.rng_hash, task.rng_offset,
                task.diffuse_depth.cast<unsigned>() |
                    (task.glossy_depth.cast<unsigned>() << 16u)));
        buf.write(
            slot_byte_offset<luisa::uint>(runtime_capacity,
                                          stride_transm_and_portal(), slot),
            luisa::compute::min(task.transmission_depth, 0xffffu) |
                (task.portal_depth.cast<luisa::uint>() << 16u));
      };
      if (_may_have_shade_shadow) {
        write_shader_context();
      }
      else if (_ooc_instance_partition_cache &&
               _ooc_instance_partition_cache->sample_milestones_enabled()) {
        // Constant lights also need the sample ID in the opaque-only layout.
        buf.write(slot_byte_offset<luisa::uint4>(runtime_capacity, k_stride_rng_and_depths, slot),
                  luisa::compute::make_uint4(task.sample_index, 0u, 0u, 0u));
      }
      $if(!is_const_light) {
        if (!_may_have_shade_shadow) {
          write_shader_context();
        }
        buf.write(slot_byte_offset<luisa::float4>(
                      runtime_capacity, k_stride_nee_throughput, slot),
                  luisa::compute::make_float4(
                      task.nee_path_throughput,
                      (spectral != nullptr && is_spectral() &&
                       _spectrum->dimension() >= 4u)
                          ? spectral->nee_path_throughput.lane(3u)
                          : Float{0.0f}));
        if (_has_fallback_light_shader) {
          buf.write(slot_byte_offset<luisa::float4>(
                        runtime_capacity, k_stride_fallback_light, slot),
                    luisa::compute::make_float4(
                        task.light_shader,
                        (spectral != nullptr && is_spectral() &&
                         _spectrum->dimension() >= 4u)
                            ? spectral->light_shader.lane(3u)
                            : Float{0.0f}));
        }
      };
      if (is_spectral()) {
        const auto initial_spec =
            spec_select(spectral->unshadowed_contribution,
                        spectral->shadow_throughput, is_const_light);
        _spectrum->pack_direct_light_ext(
            buf, runtime_capacity, slot, stride_spectral(), initial_spec,
            &spectral->nee_path_throughput,
            _has_fallback_light_shader ? &spectral->light_shader : nullptr,
            spectral->u_lambda);
      }
      if (_previous_shadow_triangle) {
        _previous_shadow_triangle->write(slot, luisa::compute::make_uint2(~0u));
      }
      if (_shadow_progress) {
        _shadow_progress->write(slot, luisa::compute::make_uint4(0u));
      }
      if (_ooc_instance_partition_cache != nullptr) {
        buf.write(slot_byte_offset<luisa::uint4>(
                      runtime_capacity, stride_part_tested_lo(), slot),
                  luisa::compute::make_uint4(0u));
        buf.write(slot_byte_offset<luisa::uint4>(
                      runtime_capacity, stride_part_tested_hi(), slot),
                  luisa::compute::make_uint4(0u));
      }
      if (_ooc_instance_partition_cache && _ooc_instance_partition_cache->sample_milestones_enabled()) {
        _ooc_instance_partition_cache->change_sample_credit(task.sample_index, task.pixel, true);
      }
      tokens.write(slot, token);
      if (_warp_size > 1u) {
        const auto c_nonconst =
            luisa::compute::warp_active_count_bits(!is_const_light);
        const auto c_const =
            luisa::compute::warp_active_count_bits(is_const_light);
        $if(luisa::compute::warp_is_first_active_lane()) {
          $if(c_nonconst != 0u) { queue_count.atomic(0u).fetch_add(c_nonconst); };
          $if(c_const != 0u) { queue_count.atomic(1u).fetch_add(c_const); };
        };
      } else {
        queue_count.atomic(token - 1u).fetch_add(1u);
      }
    };
  }

  ~DirectLightTaskQueue() noexcept override {
    if (_spatial_sort) { _spatial_sort->report_and_reset(_readback.spatial); }
  }

  void reset(Stream &stream) noexcept override {
    if (_spatial_sort) { _spatial_sort->report_and_reset(_readback.spatial); }
    _readback = {};
    _scratch_slot = 0u;
    _chain_count_slot = 0u;
    _chain_buf_slot = 0u;
    _consecutive_stage1_dispatches = 0u;
    stream << _initialize(_capacity).dispatch(
        std::max(_capacity, static_cast<std::uint32_t>(_count.size())));
  }

  void encode_reset(Stream &, luisa::compute::CommandList &commands) noexcept override {
    if (_spatial_sort) { _spatial_sort->report_and_reset(_readback.spatial); }
    _readback = {};
    _scratch_slot = 0u;
    _chain_count_slot = 0u;
    _chain_buf_slot = 0u;
    _consecutive_stage1_dispatches = 0u;
    commands << _initialize(_capacity).dispatch(
        std::max(_capacity, static_cast<std::uint32_t>(_count.size())));
  }

  void enqueue_count_readback(Stream &stream) noexcept override {
    stream << _count.copy_to(static_cast<void *>(&_readback));
  }

  void encode_count_readback(Stream &,
                             luisa::compute::CommandList &commands) noexcept override {
    commands << _count.copy_to(static_cast<void *>(&_readback));
  }

  [[nodiscard]] std::uint32_t host_count() const noexcept override {
    if (observe_counts) { observe_counts(_host_counts); }
    LUISA_ASSERT(_host_counts[3] <= _capacity,
                 "Shadow append extent {} exceeds capacity {}.", _host_counts[3],
                 _capacity);
    const auto live = uint64_t{_host_counts[0]} + _host_counts[1] + _host_counts[2];
    LUISA_ASSERT(live <= _host_counts[3],
                 "Shadow live count exceeds its allocated extent.");
    return static_cast<unsigned>(live);
  }

  [[nodiscard]] unsigned stage_count() const noexcept override { return 3u; }
  [[nodiscard]] luisa::string_view stage_name(unsigned stage) const noexcept override {
    constexpr luisa::string_view names[]{path_transition::shade_light_nee,
                                         path_transition::intersect_shadow,
                                         path_transition::shade_shadow};
    LUISA_ASSERT(stage < 3u, "Invalid shadow stage {}.", stage);
    return names[stage];
  }
  [[nodiscard]] unsigned stage_host_count(unsigned stage) const noexcept override {
    LUISA_ASSERT(stage < 3u, "Invalid shadow stage {}.", stage);
    return _host_counts[stage];
  }

  void prepare_for_admission(Stream &stream) noexcept override {
    auto commands = luisa::compute::CommandList::create(4u);
    encode_prepare_for_admission(stream, commands);
    if (!commands.empty()) {
      stream << commands.commit();
    }
  }

  void encode_prepare_for_admission(
      Stream &, luisa::compute::CommandList &commands) noexcept override {
    const auto live = host_count();
    const auto extent = _host_counts[3];
    const auto plan = cycles_shadow_compaction(extent, live);
    // Cycles decides whether relocation is worthwhile before testing append
    // admission. Unreclaimed holes are not available producer slots; when
    // the tail is insufficient, the generic scheduler drains this side pool.
    if (plan.compact) {
      // Use the proven host bound instead of reading H back or using HIP
      // indirect dispatch, both of which require an extra host synchronization.
      const auto bound = std::min(live, extent - live);
      // The collect kernel aggregates warp totals in shared memory and uses
      // sync_block(), so every launched block must contain 256 live threads.
      // Round the dispatch up to the 256-thread block size.
      const auto collect_threads = ((extent + 255u) / 256u) * 256u;
      _host_counts[3] = plan.extent;
      commands << _set_extent_and_clear_reloc(
                      plan.extent, plan.upload_extent ? 1u : 0u, 1u)
                      .dispatch(2u)
               << _collect_relocations(live, extent).dispatch(collect_threads)
               << _compact(_capacity, live).dispatch(bound);
    } else if (plan.upload_extent) {
      _host_counts[3] = plan.extent;
      commands << _set_extent_and_clear_reloc(plan.extent, 1u, 0u).dispatch(1u);
    }
  }

  [[nodiscard]] unsigned host_available_slots() const noexcept override {
    return _capacity - _host_counts[3];
  }

  [[nodiscard]] bool try_predict_stage_transition(unsigned stage) noexcept override {
    if (_vt_cache != nullptr && (stage == 0u || stage == 2u)) {
      return false;
    }
    if (_ooc_accel_cache != nullptr && (stage == 0u || stage == 1u)) {
      return false;
    }
    if (_ooc_instance_partition_cache != nullptr &&
        (stage == 0u || stage == 1u)) {
      return false;
    }
    if (_fuse_unoccluded_shadow && !_may_have_shade_shadow) {
      if (stage == 0u) {
        _host_counts[0u] = 0u;
        _host_counts[1u] = 0u;
        return true;
      }
      if (stage == 1u) {
        _host_counts[1u] = 0u;
        return true;
      }
    }
    if (stage == 2u && !_may_continue_shadow) {
      _host_counts[2u] = 0u;
      return true;
    }
    return false;
  }

  [[nodiscard]] bool stage_blocks_async_domain(
      unsigned stage, luisa::string_view domain) const noexcept override {
    return _vt_cache != nullptr && _host_counts[4u] != 0u &&
           (stage == 0u || stage == 2u) && domain == vt_extension_schema;
  }

  void prepare_for_producer(Stream &, unsigned required) noexcept override {
    LUISA_ASSERT(required <= host_available_slots(),
                 "Shadow producer exceeds its admitted append storage.");
  }

  void encode_prepare_for_producer(Stream &, luisa::compute::CommandList &,
                                   unsigned required) noexcept override {
    LUISA_ASSERT(required <= host_available_slots(),
                 "Shadow producer exceeds its admitted append storage.");
  }

  void encode_dispatch_stage(unsigned stage, Stream &stream,
                             luisa::compute::CommandList &commands,
                             luisa::compute::BufferView<luisa::float4> combined,
                             luisa::compute::BufferView<luisa::float4>,
                             luisa::compute::BufferView<luisa::float4>,
                             luisa::compute::BufferView<luisa::float4> light_passes,
                             luisa::compute::BufferView<luisa::uint>,
                             luisa::compute::BufferView<luisa::float4> volume_guiding_raw,
                             luisa::compute::BufferView<luisa::uint>,
                             luisa::compute::BufferView<luisa::float4>,
                             luisa::compute::BufferView<luisa::float4>,
                             const std::uint32_t &, const std::uint32_t &,
                             luisa::compute::BufferView<float>,
                             const RenderKernelParameters &parameters) noexcept override {
    if (_vt_cache && _host_counts[4u] != 0u &&
        (stage == 0u || stage == 2u)) {
      if (!commands.empty()) {
        stream << commands.commit();
      }
      _vt_cache->service_aux_misses(stream);
      _host_counts[4u] = 0u;
      clear_count_slot(commands, 4u);
    }
    if (_ooc_accel_cache && _host_counts[5u] != 0u &&
        (stage == 0u || stage == 1u)) {
      if (!commands.empty()) {
        stream << commands.commit();
      }
      _ooc_accel_cache->service_aux_misses(stream);
      _host_counts[5u] = 0u;
      clear_count_slot(commands, 5u);
    }
    if (_ooc_instance_partition_cache && _host_counts[6u] != 0u &&
        (stage == 0u || stage == 1u)) {
      if (!commands.empty()) {
        stream << commands.commit();
      }
      _ooc_instance_partition_cache->service_aux_misses(stream);
      _host_counts[6u] = 0u;
      clear_count_slot(commands, 6u);
    }
    const auto count = stage_host_count(stage);
    LUISA_ASSERT(parameters.wavefront_frame_capacity == _capacity,
                 "Direct-light queue runtime capacity {} does not match its "
                 "allocation capacity {}.",
                 parameters.wavefront_frame_capacity, _capacity);
    LUISA_ASSERT(count != 0u && count <= _capacity,
                 "Invalid direct-light auxiliary dispatch count {} "
                 "for capacity {}.",
                 count, _capacity);
    auto consumer_parameters = parameters;
    consumer_parameters.shadow_storage_block_size = _execution_block_size;
    // The warp-cooperative _gather specialization (warp sizes 16/32/64) uses
    // a 256-thread workgroup with LDS warp-total reduction and sync_block().
    // Dispatch whole 256-thread blocks so Luisa's entry bounds guard never
    // exits trailing warps before they initialize warp_totals[warp_id] and
    // reach the workgroup barriers.
    const auto gather_threads =
        (_warp_size >= 16u && _warp_size <= 64u &&
         (256u % _warp_size) == 0u)
            ? ((std::max(_host_counts[3], 1u) + 255u) / 256u) * 256u
            : std::max(_host_counts[3], 1u);
    // Every partition-enabled intersection pass consumes the complete prior
    // stage-1 cohort. Fused NEE explicitly gathers old and new shadows together.
    if (_ooc_instance_partition_cache && (stage == 1u || (stage == 0u && _fuse_unoccluded_shadow))) {
      _ooc_instance_partition_cache->begin_aux_intersections(commands);
    }
    const auto alloc_chain_slot = [&](bool use_buf1) noexcept {
      const auto slot = _chain_count_slot;
      _chain_count_slot = (_chain_count_slot + 1u) % 3u;
      return (use_buf1 ? 4u : 1u) + slot;
    };
    if (stage == 0u) {
      _consecutive_stage1_dispatches = 0u;
    }
    const auto intersect = [&](std::uint32_t in_kind, std::uint32_t out_kind,
                               std::uint32_t upper) {
      auto mode = pack_chain_mode(in_kind, out_kind);
      if (_spatial_sort && _spatial_sort->encode(commands, upper, in_kind)) {
        mode |= spatial_chain_flag;
      }
      commands << _consumers[1u](combined, light_passes, volume_guiding_raw,
                                 consumer_parameters, upper, mode).dispatch(upper);
    };
    auto encode_chained_shade_and_intersect = [&](std::uint32_t in_kind,
                                                  std::uint32_t threads) {
      const std::uint32_t chain_rounds =
          (_may_continue_shadow && _vt_cache == nullptr &&
           _ooc_accel_cache == nullptr &&
           _ooc_instance_partition_cache == nullptr)
              ? (threads <= 262144u ? 4u : 2u)
              : 1u;
      std::uint32_t cur_in = in_kind;
      for (std::uint32_t r = 0u; r < chain_rounds; ++r) {
        const auto mid_kind = alloc_chain_slot(true);
        const auto next_in =
            (r + 1u < chain_rounds) ? alloc_chain_slot(false) : 0u;
        intersect(cur_in, mid_kind, threads);
        commands << _consumers[2u](combined, light_passes, volume_guiding_raw,
                                   consumer_parameters, threads,
                                   pack_chain_mode(mid_kind, next_in))
                        .dispatch(threads);
        cur_in = next_in;
      }
    };
    if (stage == 0u && _fuse_unoccluded_shadow) {
      const auto prior_stage1 = _host_counts[1u];
      const auto scratch_slot = _scratch_slot;
      _scratch_slot ^= 1u;
      if (prior_stage1 == 0u) {
        const auto chain01 = alloc_chain_slot(false);
        commands << _gather(1u, _host_counts[3], scratch_slot, 0u)
                        .dispatch(gather_threads)
                 << _consumers[0u](combined, light_passes, volume_guiding_raw,
                                   consumer_parameters, count,
                                   pack_chain_mode(0u, chain01))
                        .dispatch(count);
        if (_may_have_shade_shadow && _host_counts[2u] == 0u) {
          encode_chained_shade_and_intersect(chain01, count);
        } else {
          intersect(chain01, 0u, count);
        }
      } else {
        const auto stage1_scratch = _scratch_slot;
        _scratch_slot ^= 1u;
        const auto upper_bound = count + prior_stage1;
        commands << _gather(1u, _host_counts[3], scratch_slot, 0u)
                        .dispatch(gather_threads)
                 << _consumers[0u](combined, light_passes, volume_guiding_raw,
                                   consumer_parameters, count,
                                   pack_chain_mode(0u, 0u))
                        .dispatch(count)
                 << _gather(2u, _host_counts[3], stage1_scratch, 1u)
                        .dispatch(gather_threads);
        if (_may_have_shade_shadow && _host_counts[2u] == 0u) {
          encode_chained_shade_and_intersect(7u + stage1_scratch, upper_bound);
        } else {
          intersect(7u + stage1_scratch, 0u, upper_bound);
        }
      }
      return;
    }
    if (stage == 1u && _fuse_unoccluded_shadow && _may_have_shade_shadow &&
        _host_counts[2u] == 0u) {
      std::uint32_t rounds = 1u;
      if (_may_continue_shadow && _vt_cache == nullptr &&
          _ooc_accel_cache == nullptr &&
          _ooc_instance_partition_cache == nullptr) {
        if (count <= 256u) {
          rounds = 4u;
        } else if (count <= 4096u) {
          rounds = (_consecutive_stage1_dispatches == 0u) ? 2u : 3u;
        } else {
          rounds = (_consecutive_stage1_dispatches == 0u) ? 1u : 2u;
        }
        if (_shadow_chain_max_rounds.has_value() &&
            *_shadow_chain_max_rounds >= 1u &&
            *_shadow_chain_max_rounds <= 16u) {
          rounds = *_shadow_chain_max_rounds;
        }
      }
      ++_consecutive_stage1_dispatches;
      const auto scratch_slot = _scratch_slot;
      _scratch_slot ^= 1u;
      commands << _gather(2u, _host_counts[3], scratch_slot, 0u)
                      .dispatch(gather_threads);
      std::uint32_t cur_in = 0u;
      bool use_buf1 = false;
      for (std::uint32_t r = 0u; r < rounds; ++r) {
        const auto chain12 = alloc_chain_slot(use_buf1);
        use_buf1 = !use_buf1;
        intersect(cur_in, chain12, count);
        if (r + 1u < rounds) {
          const auto chain21 = alloc_chain_slot(use_buf1);
          use_buf1 = !use_buf1;
          commands << _consumers[2u](combined, light_passes, volume_guiding_raw,
                                     consumer_parameters, count,
                                     pack_chain_mode(chain12, chain21))
                          .dispatch(count);
          cur_in = chain21;
        } else {
          commands << _consumers[2u](combined, light_passes, volume_guiding_raw,
                                     consumer_parameters, count,
                                     pack_chain_mode(chain12, 0u))
                          .dispatch(count);
        }
      }
      return;
    }
    if (stage == 1u) {
      ++_consecutive_stage1_dispatches;
    }
    const auto scratch_slot = _scratch_slot;
    _scratch_slot ^= 1u;
    commands << _gather(stage + 1u, _host_counts[3], scratch_slot, 0u)
                    .dispatch(gather_threads);
    if (stage == 1u) {
      intersect(0u, 0u, count);
    } else {
      commands << _consumers[stage](combined, light_passes, volume_guiding_raw,
                                    consumer_parameters, count,
                                    pack_chain_mode(0u, 0u)).dispatch(count);
    }
  }

  void dispatch_stage(unsigned stage, Stream &stream,
                      luisa::compute::BufferView<luisa::float4> combined,
                      luisa::compute::BufferView<luisa::float4> normal,
                      luisa::compute::BufferView<luisa::float4> albedo,
                      luisa::compute::BufferView<luisa::float4> light_passes,
                      luisa::compute::BufferView<luisa::uint> sample_count,
                      luisa::compute::BufferView<luisa::float4> volume_guiding_raw,
                      luisa::compute::BufferView<luisa::uint> volume_guiding_count,
                      luisa::compute::BufferView<luisa::float4> path_trace,
                      luisa::compute::BufferView<luisa::float4> diagnostic_aovs,
                      const std::uint32_t &sample_first,
                      const std::uint32_t &samples,
                      luisa::compute::BufferView<float> filter_table,
                      const RenderKernelParameters &parameters) noexcept override {
    auto commands = luisa::compute::CommandList::create(3u);
    encode_dispatch_stage(stage, stream, commands, combined, normal, albedo,
                          light_passes, sample_count, volume_guiding_raw,
                          volume_guiding_count, path_trace, diagnostic_aovs,
                          sample_first, samples, filter_table, parameters);
    stream << commands.commit();
  }

  void dispatch(Stream &, luisa::compute::BufferView<luisa::float4>,
                luisa::compute::BufferView<luisa::float4>,
                luisa::compute::BufferView<luisa::float4>,
                luisa::compute::BufferView<luisa::float4>,
                luisa::compute::BufferView<luisa::uint>,
                luisa::compute::BufferView<luisa::float4>,
                luisa::compute::BufferView<luisa::uint>,
                luisa::compute::BufferView<luisa::float4>,
                luisa::compute::BufferView<luisa::float4>, const std::uint32_t &,
                const std::uint32_t &,
                luisa::compute::BufferView<float>,
                const RenderKernelParameters &) noexcept override {
    LUISA_ERROR("A multi-stage shadow pool requires stage-aware wavefront scheduling.");
  }
};

} // namespace

DirectLightTaskQueueBinding
make_direct_light_task_queue_impl(
    luisa::compute::Device &device, DirectLightTaskEvaluator evaluator,
    std::uint32_t capacity, std::uint32_t execution_block_size,
    const luisa::compute::ShaderOption &shader_option,
    bool fuse_unoccluded_shadow,
    std::shared_ptr<const ShadowIntersectionBatchStorage> shadow_storage = {},
    bool may_have_shade_shadow = true,
    bool may_continue_shadow = true,
    std::span<const std::string_view> producer_continuations = {},
    std::shared_ptr<VirtualTextureCache> vt_cache = {},
    std::optional<std::uint32_t> shadow_chain_max_rounds = std::nullopt,
    std::shared_ptr<OocAccelCache> ooc_accel_cache = {},
    std::shared_ptr<OocInstancePartitionCache> ooc_instance_partition_cache = {},
    const DeviceFeatureSet &device_features = {}) noexcept {
  LUISA_ASSERT(capacity != 0u, "Direct-light task queue capacity must be positive.");
  auto queue = std::make_shared<DirectLightTaskQueue>(
      device, std::move(evaluator), capacity, execution_block_size,
      shader_option, fuse_unoccluded_shadow, std::move(shadow_storage),
      may_have_shade_shadow, may_continue_shadow, producer_continuations,
      std::move(vt_cache), shadow_chain_max_rounds,
      std::move(ooc_accel_cache), std::move(ooc_instance_partition_cache),
      device_features);
  LUISA_INFO("Psycles direct-light shadow queue: capacity={} "
             "payload_fields={} payload_aos_bytes={} task_soa_bytes={} "
             "traversal_soa_bytes={} queue_bytes={} stages={} fused_unoccluded={}.",
             capacity, luisa::compute::Type::of<DirectLightTaskCall>()->members().size(),
             luisa::compute::Type::of<DirectLightTaskCall>()->size(),
             queue->task_storage_bytes(), queue->shadow_storage_bytes(),
             (2ull * capacity + direct_light_queue_count_words) * sizeof(luisa::uint),
             may_have_shade_shadow ? 3u : 2u, fuse_unoccluded_shadow);
  return {.sink = queue, .work = std::move(queue)};
}

DirectLightTaskQueueBinding
make_direct_light_task_queue(luisa::compute::Device &device,
                             DirectLightTaskEvaluator evaluator, std::uint32_t capacity,
                             std::uint32_t execution_block_size,
                             const luisa::compute::ShaderOption &shader_option) noexcept {
  return make_direct_light_task_queue_impl(
      device, std::move(evaluator), capacity, execution_block_size,
      shader_option, false);
}

DirectLightTaskQueueBinding
make_direct_light_task_queue(luisa::compute::Device &device,
                             const PathKernelConfig &config, std::uint32_t capacity,
                             std::uint32_t execution_block_size,
                             const luisa::compute::ShaderOption &shader_option) noexcept {
  LUISA_ASSERT(capacity != 0u, "Direct-light task queue capacity must be positive.");
  const bool fast_triangle_shadow_domain =
      !config.scene->geometries.empty() &&
      config.scene->curve_geometries.empty() &&
      config.scene->traversal_object_instance_buffer.has_value() &&
      config.scene->traversal_shadow_opacity_buffer.has_value();
  const bool fast_opaque_triangle_shadow =
      fast_triangle_shadow_domain &&
      !config.scene->has_transparent_shadow_materials;
  const bool may_have_shade_shadow = !fast_opaque_triangle_shadow;
  const bool may_continue_shadow =
      !fast_triangle_shadow_domain ||
      config.transparent_max_bounces >= shadow_intersection_batch_capacity;
  auto ooc_accel_cache =
      (config.enable_ooc_accel_cache && config.scene &&
       config.scene->ooc_accel_cache &&
       config.scene->ooc_accel_cache->has_ooc_geometries())
          ? config.scene->ooc_accel_cache
          : std::shared_ptr<OocAccelCache>{};
  auto shadow_storage = std::make_shared<ShadowIntersectionBatchStorage>(
      device, (may_have_shade_shadow || ooc_accel_cache) ? capacity : 1u);
  auto evaluator = make_direct_light_task_evaluator(config);
  evaluator.intersect_shadow = make_shadow_intersection_component(
      config.scene, shadow_storage, config.transparent_max_bounces,
      ooc_accel_cache != nullptr);
  const auto bucket_plan = make_path_surface_bucket_plan(config);
  const auto producers = bucket_plan.producer_continuations();
  auto vt_cache =
      (config.enable_virtual_texture_cache && config.scene &&
       config.scene->virtual_texture_cache &&
       config.scene->virtual_texture_cache->has_virtual_images())
          ? config.scene->virtual_texture_cache
          : std::shared_ptr<VirtualTextureCache>{};
  auto ooc_instance_partition_cache =
      (config.scene && config.scene->ooc_instance_partition_cache)
          ? config.scene->ooc_instance_partition_cache
          : std::shared_ptr<OocInstancePartitionCache>{};
  return make_direct_light_task_queue_impl(
      device, std::move(evaluator), capacity, execution_block_size,
      shader_option, true, std::move(shadow_storage), may_have_shade_shadow,
      may_continue_shadow, producers, std::move(vt_cache),
      config.tuning.shadow_chain_max_rounds, std::move(ooc_accel_cache),
      std::move(ooc_instance_partition_cache), config.device_features);
}

} // namespace psycles::luisa_backend::detail
