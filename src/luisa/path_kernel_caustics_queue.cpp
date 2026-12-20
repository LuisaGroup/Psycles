#include "path_kernel_caustics_queue.h"

#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/device_features.h>

#include "ooc_accel_cache.h"
#include "ooc_instance_partition_cache.h"
#include "path_kernel_builder.h"
#include "path_kernel_surface_buckets.h"
#include "virtual_texture_cache.h"
#include "warp_append_task_queue.h"

#include <luisa/core/logging.h>
#include <luisa/coro/schedulers/wavefront.h>

#include <algorithm>
#include <cstdint>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

using luisa::compute::Buffer;
using luisa::compute::BufferFloat4;
using luisa::compute::BufferUInt;
using luisa::compute::BufferView;
using luisa::compute::Callable;
using luisa::compute::CommandList;
using luisa::compute::Device;
using luisa::compute::Kernel1D;
using luisa::compute::Shader1D;
using luisa::compute::ShaderOption;
using luisa::compute::Stream;
using luisa::compute::UInt;
using luisa::compute::Var;
using luisa::compute::def;
using luisa::compute::dispatch_x;
using luisa::compute::set_block_size;

class CausticsTaskQueue final : public RenderAuxiliaryWork,
                                public CausticsTaskSink {
private:
  CausticsTaskEvaluator _evaluator;
  std::shared_ptr<VirtualTextureCache> _vt_cache;
  std::shared_ptr<OocAccelCache> _ooc_cache;
  std::shared_ptr<OocInstancePartitionCache> _partition_cache;
  DeviceFeatureSet _device_features{};
  std::uint32_t _capacity{};
  luisa::uint _warp_size{};
  std::uint32_t _task_stride_bytes{};
  luisa::compute::ByteBuffer _tasks;
  // _count[0]: total emitted tasks; _count[1]: overflow diagnostic counter;
  // _count[2]: pending strict-VT replay count.
  Buffer<luisa::uint> _count;
  Buffer<luisa::uint> _retry_idx_a;
  Buffer<luisa::uint> _retry_idx_b;
  std::uint32_t _host_count{};
  std::uint64_t _replay_rounds{0ull};
  std::uint64_t _replayed_tasks{0ull};
  luisa::vector<luisa::compute::coro::WavefrontCoroAuxiliaryProducer> _producers;
  Shader1D<> _clear_count;
  Shader1D<luisa::uint> _clear_count_slot;
  Shader1D<luisa::compute::Buffer<luisa::float4>,
           luisa::compute::Buffer<luisa::float4>,
           luisa::compute::Buffer<luisa::float4>,
           RenderKernelParameters,
           luisa::uint,
           luisa::compute::Buffer<luisa::uint>,
           luisa::compute::Buffer<luisa::uint>,
           luisa::uint>
      _consumer;

  [[nodiscard]] static std::uint32_t compute_task_stride(
      const CausticsTaskEvaluator &evaluator) noexcept {
    const std::uint32_t extra =
        evaluator.is_spectral() ? evaluator.spectrum->extra_caustics_queue_bytes()
                                : 0u;
    const auto stride =
        static_cast<std::uint32_t>(sizeof(CausticTaskCall)) + extra;
    LUISA_ASSERT(stride % 16u == 0u,
                 "CausticTaskCall ByteBuffer stride {} must be 16-byte aligned.",
                 stride);
    return stride;
  }

public:
  CausticsTaskQueue(Device &device, CausticsTaskEvaluator evaluator,
                    std::shared_ptr<VirtualTextureCache> vt_cache,
                    std::shared_ptr<OocAccelCache> ooc_cache,
                    std::shared_ptr<OocInstancePartitionCache> partition_cache,
                    std::uint32_t capacity, std::uint32_t execution_block_size,
                    const ShaderOption &shader_option,
                    std::span<const std::string_view> producer_continuations,
                    const DeviceFeatureSet &device_features) noexcept
      : _evaluator{std::move(evaluator)},
        _vt_cache{std::move(vt_cache)},
        _ooc_cache{std::move(ooc_cache)},
        _partition_cache{std::move(partition_cache)},
        _device_features{device_features},
        _capacity{capacity},
        _warp_size{device.compute_warp_size()},
        _task_stride_bytes{compute_task_stride(_evaluator)},
        _tasks{device.create_byte_buffer(
            static_cast<std::size_t>(_task_stride_bytes) *
            static_cast<std::size_t>(capacity))},
        _count{device.create_buffer<luisa::uint>(3u)},
        _retry_idx_a{device.create_buffer<luisa::uint>(
            (_vt_cache || _ooc_cache) ? capacity : 1u)},
        _retry_idx_b{device.create_buffer<luisa::uint>(
            (_vt_cache || _ooc_cache) ? capacity : 1u)} {
    _producers.reserve(producer_continuations.size());
    for (const auto continuation : producer_continuations) {
      _producers.push_back(
          {.continuation = luisa::string{continuation},
           .max_emitted_per_invocation = 1u});
    }
    Kernel1D clear_kernel{[&]() noexcept {
      set_block_size(32u);
      _count->write(0u, 0u);
      _count->write(1u, 0u);
      _count->write(2u, 0u);
    }};
    if (clear_kernel.function()->name().empty()) {
      clear_kernel.function()->set_name("caustics_queue_clear_count");
    }
    _clear_count = device.compile(
        clear_kernel, with_cost_model_option(device, shader_option,
                                             "caustics_queue_clear_count"));

    Kernel1D clear_slot_kernel{[&](UInt slot) noexcept {
      set_block_size(32u);
      _count->write(slot, 0u);
    }};
    if (clear_slot_kernel.function()->name().empty()) {
      clear_slot_kernel.function()->set_name("caustics_queue_clear_count_slot");
    }
    _clear_count_slot = device.compile(
        clear_slot_kernel,
        with_cost_model_option(device, shader_option, "caustics_queue_clear_count_slot"));

    Kernel1D consumer_kernel{
        [&](BufferFloat4 combined, BufferFloat4 light_passes,
            BufferFloat4 volume_guiding_raw,
            Var<RenderKernelParameters> parameters,
            UInt active_count,
            BufferUInt idx_in,
            BufferUInt idx_out,
            UInt indirect) noexcept {
          set_block_size(execution_block_size);
          const auto x = dispatch_x();
          $if(x < active_count) {
            UInt slot = def(x);
            if (_vt_cache || _ooc_cache) {
              $if(indirect != 0u) {
                slot = idx_in.read(x);
              };
            }
            const auto buf = luisa::compute::Expr<luisa::compute::ByteBuffer>{_tasks};
            const UInt base = slot * _task_stride_bytes;
            const auto task = buf.read<CausticTaskCall>(base);
            const DirectLightTaskFilm film{
                .combined = combined,
                .light_passes = light_passes,
                .volume_guiding_raw = volume_guiding_raw};
            UInt vt_miss = vt_invalid_page;
            UInt *const vt_miss_ptr = _vt_cache ? &vt_miss : nullptr;
            UInt ooc_miss = ooc_invalid_geometry;
            UInt *const ooc_miss_ptr = _ooc_cache ? &ooc_miss : nullptr;
            if (_evaluator.is_spectral()) {
              auto path_tp = _evaluator.spectrum->zero();
              auto light_sh = _evaluator.spectrum->zero();
              _evaluator.spectrum->unpack_caustics_ext(
                  buf, base, static_cast<std::uint32_t>(sizeof(CausticTaskCall)),
                  task.path_throughput, task.light_shader, path_tp, light_sh);
              _evaluator.evaluate_and_accumulate_atomic(
                  task, film, parameters, &path_tp, &light_sh, vt_miss_ptr,
                  ooc_miss_ptr);
            } else {
              _evaluator.evaluate_and_accumulate_atomic(
                  task, film, parameters, nullptr, nullptr, vt_miss_ptr,
                  ooc_miss_ptr);
            }
            luisa::compute::Bool need_retry = false;
            if (_vt_cache || _ooc_cache) {
              if (_vt_cache) {
                $if(vt_miss != vt_invalid_page) {
                  _vt_cache->record_aux_miss(vt_miss);
                  need_retry = true;
                };
              }
              if (_ooc_cache) {
                $if(ooc_miss != ooc_invalid_geometry) {
                  _ooc_cache->record_aux_miss(ooc_miss);
                  need_retry = true;
                };
              }
              $if(need_retry) {
                // All active lanes in this branch append to _count[2].
                UInt out_idx = def(0u);
                if (_warp_size > 1u) {
                  const UInt active =
                      luisa::compute::warp_active_count_bits(need_retry);
                  const UInt prefix =
                      luisa::compute::warp_prefix_count_bits(need_retry);
                  UInt base = def(0u);
                  $if(luisa::compute::warp_is_first_active_lane()) {
                    base = _count->atomic(2u).fetch_add(active);
                  };
                  base = luisa::compute::warp_read_first_active_lane(base);
                  out_idx = base + prefix;
                } else {
                  out_idx = _count->atomic(2u).fetch_add(1u);
                }
                idx_out.write(out_idx, slot);
              };
            }
            if (_partition_cache && _partition_cache->sample_milestones_enabled()) {
              $if(!need_retry) { _partition_cache->change_sample_credit(task.sample_index, task.pixel, false); };
            }
          };
        }};
    if (consumer_kernel.function()->name().empty()) {
      consumer_kernel.function()->set_name("caustics_queue_consumer");
    }
    const auto consumer_option = with_cost_model_option(
        device, shader_option, "caustics_queue_consumer");
    _consumer = device.compile(consumer_kernel, consumer_option);
  }

  ~CausticsTaskQueue() noexcept override {
    LUISA_INFO("Psycles caustics manifold queue summary: "
               "replay_rounds={} replayed_tasks={}.",
               _replay_rounds, _replayed_tasks);
  }

  void emit(Var<CausticTaskCall> task,
            Expr<std::uint32_t> runtime_capacity,
            const SampledSpectrum *ext_path_throughput = nullptr,
            const SampledSpectrum *ext_light_shader = nullptr)
      const noexcept override {
    const auto slot = warp_append_slot(
        luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{_count}, 0u,
        _warp_size);
    $if(slot < runtime_capacity) {
      const auto buf = luisa::compute::Expr<luisa::compute::ByteBuffer>{_tasks};
      const UInt base = slot * _task_stride_bytes;
      if (_partition_cache && _partition_cache->sample_milestones_enabled()) {
        _partition_cache->change_sample_credit(task.sample_index, task.pixel, true);
      }
      buf.write(base, task);
      if (_evaluator.is_spectral() &&
          _evaluator.spectrum->extra_caustics_queue_bytes() > 0u) {
        LUISA_ASSERT(ext_path_throughput != nullptr &&
                         ext_light_shader != nullptr,
                     "Caustics queue with extra spectral lanes requires "
                     "ext_path_throughput and ext_light_shader.");
        _evaluator.spectrum->pack_caustics_ext(
            buf, base, static_cast<std::uint32_t>(sizeof(CausticTaskCall)),
            *ext_path_throughput, *ext_light_shader);
      }
    }
    $else {
      if (_warp_size > 1u) {
        const auto overflowing = luisa::compute::warp_active_count_bits(true);
        $if(luisa::compute::warp_is_first_active_lane()) {
          _count->atomic(1u).fetch_add(overflowing);
        };
      } else {
        _count->atomic(1u).fetch_add(1u);
      }
    };
  }

  [[nodiscard]] luisa::string_view name() const noexcept override {
    return "caustics_manifold";
  }

  [[nodiscard]] std::uint32_t capacity() const noexcept override {
    return _capacity;
  }

  [[nodiscard]] luisa::span<const luisa::compute::coro::WavefrontCoroAuxiliaryProducer>
  producers() const noexcept override {
    return _producers;
  }

  void reset(Stream &stream) noexcept override {
    auto commands = CommandList::create(1u);
    encode_reset(stream, commands);
    stream << commands.commit();
  }

  void encode_reset(Stream &, CommandList &commands) noexcept override {
    _host_count = 0u;
    const CounterWriteSlot slots[3]{{_count.handle(), 0u, 0u},
                                    {_count.handle(), sizeof(luisa::uint), 0u},
                                    {_count.handle(), 2u * sizeof(luisa::uint), 0u}};
    if (!try_append_cuda_write_u32_slots(commands, _device_features,
                                         luisa::span{slots, 3u})) {
      commands << _clear_count().dispatch(1u);
    }
  }

  void enqueue_count_readback(Stream &stream) noexcept override {
    auto commands = CommandList::create(1u);
    encode_count_readback(stream, commands);
    stream << commands.commit();
  }

  void encode_count_readback(Stream &, CommandList &commands) noexcept override {
    commands << _count.view(0u, 1u).copy_to(&_host_count);
  }

  [[nodiscard]] std::uint32_t host_count() const noexcept override {
    return std::min(_host_count, _capacity);
  }

  [[nodiscard]] unsigned stage_count() const noexcept override {
    return 1u;
  }

  [[nodiscard]] luisa::string_view
  stage_name(unsigned) const noexcept override {
    return "caustics_manifold";
  }

  [[nodiscard]] unsigned stage_host_count(unsigned) const noexcept override {
    return host_count();
  }

  [[nodiscard]] unsigned host_available_slots() const noexcept override {
    const auto active = host_count();
    return _capacity > active ? (_capacity - active) : 0u;
  }

  void encode_prepare_for_admission(Stream &,
                                    CommandList &) noexcept override {}

  void encode_prepare_for_producer(Stream &, CommandList &,
                                   unsigned) noexcept override {}

  void encode_dispatch_stage(
      unsigned, Stream &stream, CommandList &commands,
      BufferView<luisa::float4> combined,
      BufferView<luisa::float4> normal,
      BufferView<luisa::float4> albedo,
      BufferView<luisa::float4> light_passes,
      BufferView<luisa::uint> sample_count,
      BufferView<luisa::float4> volume_guiding_raw,
      BufferView<luisa::uint> volume_guiding_count,
      BufferView<luisa::float4> path_trace,
      BufferView<luisa::float4> diagnostic_aovs,
      const std::uint32_t &sample_first,
      const std::uint32_t &samples,
      BufferView<float> filter_table,
      const RenderKernelParameters &parameters) noexcept override {
    static_cast<void>(normal);
    static_cast<void>(albedo);
    static_cast<void>(sample_count);
    static_cast<void>(volume_guiding_count);
    static_cast<void>(path_trace);
    static_cast<void>(diagnostic_aovs);
    static_cast<void>(sample_first);
    static_cast<void>(samples);
    static_cast<void>(filter_table);
    const auto active_count = host_count();
    _host_count = 0u;
    if (active_count != 0u) {
      if (!_vt_cache && !_ooc_cache) {
        commands << _consumer(combined, light_passes, volume_guiding_raw,
                              parameters, active_count, _retry_idx_a,
                              _retry_idx_b, 0u)
                        .dispatch(active_count);
      } else {
        auto *idx_in = &_retry_idx_a;
        auto *idx_out = &_retry_idx_b;
        std::uint32_t retry_count = 0u;
        if (!try_append_cuda_write_u32_slot(commands, _device_features,
                                            _count.handle(),
                                            2u * sizeof(luisa::uint), 0u)) {
          commands << _clear_count_slot(2u).dispatch(1u);
        }
        commands << _consumer(combined, light_passes, volume_guiding_raw,
                              parameters, active_count, *idx_in, *idx_out, 0u)
                        .dispatch(active_count)
                 << _count.view(2u, 1u).copy_to(&retry_count);
        stream << commands.commit() << luisa::compute::synchronize();

        constexpr std::uint32_t kMaxReplayRounds = 256u;
        std::uint32_t round = 0u;
        while (retry_count != 0u) {
          if (round >= kMaxReplayRounds) {
            LUISA_ERROR_WITH_LOCATION(
                "strict offline VT/OOC: caustics tasks still missing resources "
                "(remaining_tasks={} after replay_rounds={}).",
                retry_count, round);
          }
          ++round;
          ++_replay_rounds;
          _replayed_tasks += retry_count;
          if (_vt_cache) {
            _vt_cache->service_aux_misses(stream);
          }
          if (_ooc_cache) {
            _ooc_cache->service_aux_misses(stream);
          }
          std::swap(idx_in, idx_out);
          const auto dispatch_count = retry_count;
          retry_count = 0u;
          if (!try_append_cuda_write_u32_slot(commands, _device_features,
                                              _count.handle(),
                                              2u * sizeof(luisa::uint), 0u)) {
            commands << _clear_count_slot(2u).dispatch(1u);
          }
          commands << _consumer(combined, light_passes, volume_guiding_raw,
                                parameters, dispatch_count, *idx_in, *idx_out,
                                1u)
                          .dispatch(dispatch_count)
                   << _count.view(2u, 1u).copy_to(&retry_count);
          stream << commands.commit() << luisa::compute::synchronize();
        }
      }
    }
    const CounterWriteSlot clear_slots[3]{
        {_count.handle(), 0u, 0u},
        {_count.handle(), sizeof(luisa::uint), 0u},
        {_count.handle(), 2u * sizeof(luisa::uint), 0u}};
    if (!try_append_cuda_write_u32_slots(commands, _device_features,
                                         luisa::span{clear_slots, 3u})) {
      commands << _clear_count().dispatch(1u);
    }
  }

  void dispatch_stage(
      unsigned stage, Stream &stream,
      BufferView<luisa::float4> combined,
      BufferView<luisa::float4> normal,
      BufferView<luisa::float4> albedo,
      BufferView<luisa::float4> light_passes,
      BufferView<luisa::uint> sample_count,
      BufferView<luisa::float4> volume_guiding_raw,
      BufferView<luisa::uint> volume_guiding_count,
      BufferView<luisa::float4> path_trace,
      BufferView<luisa::float4> diagnostic_aovs,
      const std::uint32_t &sample_first,
      const std::uint32_t &samples,
      BufferView<float> filter_table,
      const RenderKernelParameters &parameters) noexcept override {
    auto commands = CommandList::create(2u);
    encode_dispatch_stage(stage, stream, commands, combined, normal, albedo,
                          light_passes, sample_count, volume_guiding_raw,
                          volume_guiding_count, path_trace, diagnostic_aovs,
                          sample_first, samples, filter_table, parameters);
    stream << commands.commit();
  }

  void dispatch(
      Stream &stream,
      BufferView<luisa::float4> combined,
      BufferView<luisa::float4> normal,
      BufferView<luisa::float4> albedo,
      BufferView<luisa::float4> light_passes,
      BufferView<luisa::uint> sample_count,
      BufferView<luisa::float4> volume_guiding_raw,
      BufferView<luisa::uint> volume_guiding_count,
      BufferView<luisa::float4> path_trace,
      BufferView<luisa::float4> diagnostic_aovs,
      const std::uint32_t &sample_first,
      const std::uint32_t &samples,
      BufferView<float> filter_table,
      const RenderKernelParameters &parameters) noexcept override {
    dispatch_stage(0u, stream, combined, normal, albedo, light_passes,
                   sample_count, volume_guiding_raw, volume_guiding_count,
                   path_trace, diagnostic_aovs, sample_first, samples,
                   filter_table, parameters);
  }
};

} // namespace

CausticsTaskQueueBinding make_caustics_task_queue(
    Device &device, const PathKernelConfig &config, std::uint32_t capacity,
    std::uint32_t execution_block_size,
    const ShaderOption &shader_option) noexcept {
  LUISA_ASSERT(capacity != 0u,
               "Caustics task queue capacity must be positive.");
  auto evaluator = make_caustics_task_evaluator(config);
  const auto bucket_plan = make_path_surface_bucket_plan(config);
  const auto producers = bucket_plan.producer_continuations();
  auto vt_cache =
      (config.enable_virtual_texture_cache && config.scene &&
       config.scene->virtual_texture_cache &&
       config.scene->virtual_texture_cache->has_virtual_images())
          ? config.scene->virtual_texture_cache
          : std::shared_ptr<VirtualTextureCache>{};
  auto ooc_cache =
      (config.enable_ooc_accel_cache && config.scene &&
       config.scene->ooc_accel_cache &&
       config.scene->ooc_accel_cache->has_ooc_geometries())
          ? config.scene->ooc_accel_cache
          : std::shared_ptr<OocAccelCache>{};
  const bool vt_replay = vt_cache != nullptr;
  const bool ooc_replay = ooc_cache != nullptr;
  auto queue = std::make_shared<CausticsTaskQueue>(
      device, std::move(evaluator), std::move(vt_cache), std::move(ooc_cache),
      config.scene ? config.scene->ooc_instance_partition_cache : nullptr,
      capacity, execution_block_size, shader_option, producers,
      config.device_features);
  LUISA_INFO("Psycles caustics manifold queue: method={} unbiased={} "
             "max_trials={} capacity={} payload_fields={} "
             "payload_aos_bytes={} stages=1 vt_replay={} ooc_replay={} "
             "replay_rounds=0 replayed_tasks=0 spectrum={}.",
             config.caustics_is_sms() ? "sms" : "mnee",
             config.sms_unbiased,
             config.sms_max_trials,
             capacity,
             luisa::compute::Type::of<CausticTaskCall>()->members().size(),
             luisa::compute::Type::of<CausticTaskCall>()->size(),
             vt_replay,
             ooc_replay,
             config.spectrum ? config.spectrum->name() : "srgb");
  return {.sink = queue, .work = std::move(queue)};
}

} // namespace psycles::luisa_backend::detail
