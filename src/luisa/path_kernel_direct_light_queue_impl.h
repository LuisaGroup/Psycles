#pragma once

#include <psycles/luisa/device_execution.h>
#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/device_features.h>
#include "path_kernel_direct_light_queue.h"

#include "../render/schedule/wavefront_policy.h"
#include "../render/film/film.h"
#include "../render/film/film_accumulator.h"
#include "path_kernel_shadow_storage.h"
#include "path_kernel_shadow_spatial_sort.h"
#include "path_kernel_surface_buckets.h"
#include "path_kernel_transitions.h"
#include "../render/schedule/memory/ooc/accel_cache.h"
#include "../render/schedule/memory/ooc/instance_partition_cache.h"
#include "../render/schedule/memory/vt/cache.h"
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
namespace direct_light_queue {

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
      const DeviceFeatureSet &device_features = {}) noexcept;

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

} // namespace direct_light_queue

} // namespace psycles::luisa_backend::detail
