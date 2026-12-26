#include <psycles/platform/host_profiler.h>
#include "caustics_queue.h"

#include <psycles/platform/cost_model.h>
#include <psycles/platform/device_features.h>

#include "../memory/ooc/accel_cache.h"
#include "../memory/ooc/instance_partition_cache.h"
#include "../builder.h"
#include "surface_buckets.h"
#include "../memory/vt/cache.h"
#include "warp_append_task_queue.h"

#include <luisa/core/logging.h>
#include <luisa/coro/schedulers/wavefront.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

namespace psycles::render::detail {
namespace {

using luisa::compute::as;
using luisa::compute::Buffer;
using luisa::compute::BufferFloat4;
using luisa::compute::BufferUInt;
using luisa::compute::BufferView;
using luisa::compute::Callable;
using luisa::compute::CommandList;
using luisa::compute::Device;
using luisa::compute::Expr;
using luisa::compute::Kernel1D;
using luisa::compute::make_float4;
using luisa::compute::make_uint4;
using luisa::compute::Shader1D;
using luisa::compute::ShaderOption;
using luisa::compute::Stream;
using luisa::compute::UInt;
using luisa::compute::Var;
using luisa::compute::def;
using luisa::compute::dispatch_x;
using luisa::compute::set_block_size;

// ---------------------------------------------------------------------------
// CausticTaskCall 16-byte SoA layout.
//
// Column c of slot s lives at flat uint4 index c * capacity + s. Adjacent
// lanes access contiguous 16-byte vectors instead of AoS-strided cache lines,
// and the typed Buffer<luisa::uint4> binding produces native 128-bit loads and
// stores on DX, VK (no byte-splitting), and CUDA.
// ---------------------------------------------------------------------------
inline constexpr std::uint32_t k_caustic_col_path_throughput = 0u;
inline constexpr std::uint32_t k_caustic_col_light_shader = 1u;
inline constexpr std::uint32_t k_caustic_col_receiver_p_time = 2u;
inline constexpr std::uint32_t k_caustic_col_receiver_wi_dp = 3u;
inline constexpr std::uint32_t k_caustic_col_receiver_ng_dd = 4u;
inline constexpr std::uint32_t k_caustic_col_light_p_selection = 5u;
inline constexpr std::uint32_t k_caustic_col_light_dir_area = 6u;
inline constexpr std::uint32_t k_caustic_col_light_normal_distance = 7u;
inline constexpr std::uint32_t k_caustic_col_path_diffuse_pad = 8u;
inline constexpr std::uint32_t k_caustic_col_path_glossy_pad = 9u;
inline constexpr std::uint32_t k_caustic_col_bary_uv = 10u;
inline constexpr std::uint32_t k_caustic_col_receiver_ids = 11u;
inline constexpr std::uint32_t k_caustic_col_light_ids = 12u;
inline constexpr std::uint32_t k_caustic_col_path_meta = 13u;
inline constexpr std::uint32_t k_caustic_col_depths = 14u;
inline constexpr std::uint32_t k_caustic_col_portal_rng = 15u;
inline constexpr std::uint32_t k_caustic_col_u_lambda_pads = 16u;
inline constexpr std::uint32_t k_caustic_base_columns = 17u;
// Spectral sidecar columns (hero_8: extra_caustics_queue_bytes == 32): the
// second Float4 chunk of path_throughput and light_shader.
inline constexpr std::uint32_t k_caustic_col_spectral_path_throughput_hi =
    k_caustic_base_columns;
inline constexpr std::uint32_t k_caustic_col_spectral_light_shader_hi =
    k_caustic_base_columns + 1u;
inline constexpr std::uint32_t k_caustic_spectral_columns = 2u;

[[nodiscard]] UInt caustic_soa_index(Expr<luisa::uint> slot,
                                     std::uint32_t capacity,
                                     std::uint32_t column) noexcept {
  return slot + static_cast<luisa::uint>(
                    static_cast<std::uint64_t>(capacity) * column);
}

// Second Float4 chunk (chunk 1) of a spectral payload, matching the hero_8
// sidecar convention of SpectrumInstance::pack_caustics_ext().
[[nodiscard]] const Var<luisa::float4> &
caustic_spectral_chunk1(const SampledSpectrum &spectrum) noexcept {
  if (spectrum.is_vec8()) {
    return spectrum.vec8()[1u];
  }
  if (spectrum.is_chunked() && spectrum.chunks().size() > 1u) {
    return spectrum.chunks()[1u];
  }
  LUISA_ERROR_WITH_LOCATION(
      "Caustics spectral sidecar requires a second spectrum chunk (dim={}).",
      spectrum.dim());
}

// Mirrors SpectrumInstance::unpack_caustics_ext() for every in-tree spectral
// representation: chunk 0 comes from the base task columns, chunk 1 (hero_8)
// from the SoA sidecar columns.
void assign_caustic_spectrum_base(SampledSpectrum &spectrum,
                                  const Var<luisa::float4> &chunk) noexcept {
  if (spectrum.is_scalar()) {
    spectrum.scalar() = chunk.x;
  } else if (spectrum.is_vec3()) {
    spectrum.vec3() = chunk.xyz();
  } else if (spectrum.is_vec4()) {
    spectrum.vec4() = chunk;
  } else if (spectrum.is_vec8()) {
    spectrum.vec8()[0u] = chunk;
  } else if (spectrum.is_chunked() && !spectrum.chunks().empty()) {
    spectrum.chunks()[0u] = chunk;
  } else {
    LUISA_ERROR_WITH_LOCATION(
        "Unsupported caustics spectrum representation (dim={}).",
        spectrum.dim());
  }
}

void assign_caustic_spectrum_chunk1(SampledSpectrum &spectrum,
                                    const Var<luisa::float4> &chunk) noexcept {
  if (spectrum.is_vec8()) {
    spectrum.vec8()[1u] = chunk;
  } else if (spectrum.is_chunked() && spectrum.chunks().size() > 1u) {
    spectrum.chunks()[1u] = chunk;
  } else {
    LUISA_ERROR_WITH_LOCATION(
        "Caustics spectral sidecar requires an 8-lane or chunked spectrum "
        "(dim={}).",
        spectrum.dim());
  }
}

class CausticsTaskQueue final : public RenderAuxiliaryWork,
                                public CausticsTaskSink {
private:
  CausticsTaskEvaluator _evaluator;
  std::shared_ptr<VirtualTextureCache> _vt_cache;
  std::shared_ptr<OocAccelCache> _ooc_cache;
  std::shared_ptr<OocInstancePartitionCache> _partition_cache;
  core::device::FeatureSet _device_features{};
  std::uint32_t _capacity{};
  luisa::uint _warp_size{};
  std::uint32_t _spectral_columns{};
  std::uint32_t _column_count{};
  Buffer<luisa::uint4> _tasks;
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

  [[nodiscard]] static std::uint32_t compute_spectral_columns(
      const CausticsTaskEvaluator &evaluator) noexcept {
    if (!evaluator.is_spectral()) { return 0u; }
    const auto extra = evaluator.spectrum->extra_caustics_queue_bytes();
    if (extra == 0u) { return 0u; }
    LUISA_ASSERT(extra == k_caustic_spectral_columns * 16u,
                 "Unsupported caustics spectral sidecar size {} bytes "
                 "(expected {}).",
                 extra, k_caustic_spectral_columns * 16u);
    return k_caustic_spectral_columns;
  }

public:
  CausticsTaskQueue(Device &device, CausticsTaskEvaluator evaluator,
                    std::shared_ptr<VirtualTextureCache> vt_cache,
                    std::shared_ptr<OocAccelCache> ooc_cache,
                    std::shared_ptr<OocInstancePartitionCache> partition_cache,
                    std::uint32_t capacity, std::uint32_t execution_block_size,
                    const ShaderOption &shader_option,
                    std::span<const std::string_view> producer_continuations,
                    const core::device::FeatureSet &device_features) noexcept
      : _evaluator{std::move(evaluator)},
        _vt_cache{std::move(vt_cache)},
        _ooc_cache{std::move(ooc_cache)},
        _partition_cache{std::move(partition_cache)},
        _device_features{device_features},
        _capacity{capacity},
        _warp_size{device.compute_warp_size()},
        _spectral_columns{compute_spectral_columns(_evaluator)},
        _column_count{k_caustic_base_columns + _spectral_columns},
        _tasks{device.create_buffer<luisa::uint4>(
            static_cast<std::size_t>(_column_count) *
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
        clear_kernel, platform::with_cost_model_option(device, shader_option,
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
        platform::with_cost_model_option(device, shader_option, "caustics_queue_clear_count_slot"));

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
            const auto tasks = Expr<Buffer<luisa::uint4>>{_tasks};
            const auto read_column = [&](std::uint32_t column) noexcept {
              return tasks.read(caustic_soa_index(slot, _capacity, column));
            };
            // Read every 16-byte SoA column before unpacking (MLP): the
            // independent LDG.128 requests have no intervening store or alias
            // barrier and are issued back to back.
            const auto c_path_throughput =
                read_column(k_caustic_col_path_throughput);
            const auto c_light_shader =
                read_column(k_caustic_col_light_shader);
            const auto c_receiver_p_time =
                read_column(k_caustic_col_receiver_p_time);
            const auto c_receiver_wi_dp =
                read_column(k_caustic_col_receiver_wi_dp);
            const auto c_receiver_ng_dd =
                read_column(k_caustic_col_receiver_ng_dd);
            const auto c_light_p_selection =
                read_column(k_caustic_col_light_p_selection);
            const auto c_light_dir_area =
                read_column(k_caustic_col_light_dir_area);
            const auto c_light_normal_distance =
                read_column(k_caustic_col_light_normal_distance);
            const auto c_path_diffuse_pad =
                read_column(k_caustic_col_path_diffuse_pad);
            const auto c_path_glossy_pad =
                read_column(k_caustic_col_path_glossy_pad);
            const auto c_bary_uv = read_column(k_caustic_col_bary_uv);
            const auto c_receiver_ids =
                read_column(k_caustic_col_receiver_ids);
            const auto c_light_ids = read_column(k_caustic_col_light_ids);
            const auto c_path_meta = read_column(k_caustic_col_path_meta);
            const auto c_depths = read_column(k_caustic_col_depths);
            const auto c_portal_rng = read_column(k_caustic_col_portal_rng);
            const auto c_u_lambda_pads =
                read_column(k_caustic_col_u_lambda_pads);
            // Spectral payloads are rebuilt from chunk 0 (base columns) and
            // chunk 1 (hero_8 sidecar columns), mirroring unpack_caustics_ext.
            std::optional<SampledSpectrum> spectral_path_throughput;
            std::optional<SampledSpectrum> spectral_light_shader;
            if (_evaluator.is_spectral()) {
              spectral_path_throughput.emplace(_evaluator.spectrum->zero());
              spectral_light_shader.emplace(_evaluator.spectrum->zero());
              assign_caustic_spectrum_base(
                  *spectral_path_throughput,
                  as<luisa::float4>(c_path_throughput));
              assign_caustic_spectrum_base(
                  *spectral_light_shader,
                  as<luisa::float4>(c_light_shader));
              if (_spectral_columns != 0u) {
                const auto tp_hi = as<luisa::float4>(read_column(
                    k_caustic_col_spectral_path_throughput_hi));
                const auto ls_hi = as<luisa::float4>(read_column(
                    k_caustic_col_spectral_light_shader_hi));
                assign_caustic_spectrum_chunk1(*spectral_path_throughput,
                                               tp_hi);
                assign_caustic_spectrum_chunk1(*spectral_light_shader,
                                               ls_hi);
              }
            }
            // Unpack the 16-byte SoA columns into a fresh CausticTaskCall.
            Var<CausticTaskCall> task;
            task.path_throughput = as<luisa::float4>(c_path_throughput);
            task.light_shader = as<luisa::float4>(c_light_shader);
            const auto receiver_p_time = as<luisa::float4>(c_receiver_p_time);
            task.receiver_p = receiver_p_time.xyz();
            task.ray_time = receiver_p_time.w;
            const auto receiver_wi_dp = as<luisa::float4>(c_receiver_wi_dp);
            task.receiver_wi = receiver_wi_dp.xyz();
            task.ray_dP = receiver_wi_dp.w;
            const auto receiver_ng_dd = as<luisa::float4>(c_receiver_ng_dd);
            task.receiver_ng = receiver_ng_dd.xyz();
            task.ray_dD = receiver_ng_dd.w;
            const auto light_p_selection =
                as<luisa::float4>(c_light_p_selection);
            task.light_p = light_p_selection.xyz();
            task.light_selection_pdf = light_p_selection.w;
            const auto light_dir_area = as<luisa::float4>(c_light_dir_area);
            task.light_dir = light_dir_area.xyz();
            task.light_area_pdf = light_dir_area.w;
            const auto light_normal_distance =
                as<luisa::float4>(c_light_normal_distance);
            task.light_normal = light_normal_distance.xyz();
            task.light_distance = light_normal_distance.w;
            const auto path_diffuse_pad =
                as<luisa::float4>(c_path_diffuse_pad);
            task.path_diffuse_weight = path_diffuse_pad.xyz();
            task.pad_d = path_diffuse_pad.w;
            const auto path_glossy_pad =
                as<luisa::float4>(c_path_glossy_pad);
            task.path_glossy_weight = path_glossy_pad.xyz();
            task.pad_g = path_glossy_pad.w;
            const auto bary_uv = as<luisa::float4>(c_bary_uv);
            task.receiver_bary = bary_uv.xy();
            task.light_uv = bary_uv.zw();
            task.receiver_inst = c_receiver_ids.x;
            task.receiver_prim = c_receiver_ids.y;
            task.receiver_object_index = c_receiver_ids.z;
            task.receiver_shader_id = c_receiver_ids.w;
            task.light_index = c_light_ids.x;
            task.light_object_index = c_light_ids.y;
            task.light_shader_flags = c_light_ids.z;
            task.light_constant_shader = c_light_ids.w;
            task.pixel = c_path_meta.x;
            task.path_depth = c_path_meta.y;
            task.path_flags = c_path_meta.z;
            task.path_visibility = c_path_meta.w;
            task.diffuse_depth = c_depths.x;
            task.glossy_depth = c_depths.y;
            task.transmission_depth = c_depths.z;
            task.transparent_depth = c_depths.w;
            task.portal_depth = c_portal_rng.x;
            task.sample_index = c_portal_rng.y;
            task.rng_hash = c_portal_rng.z;
            task.rng_offset = c_portal_rng.w;
            const auto u_lambda_pads = as<luisa::float4>(c_u_lambda_pads);
            task.u_lambda = u_lambda_pads.x;
            task.pad0 = u_lambda_pads.y;
            task.pad1 = c_u_lambda_pads.z;
            task.pad2 = c_u_lambda_pads.w;
            const DirectLightTaskFilm film{
                .combined = combined,
                .light_passes = light_passes,
                .volume_guiding_raw = volume_guiding_raw};
            UInt vt_miss = vt_invalid_page;
            UInt *const vt_miss_ptr = _vt_cache ? &vt_miss : nullptr;
            UInt ooc_miss = ooc_invalid_geometry;
            UInt *const ooc_miss_ptr = _ooc_cache ? &ooc_miss : nullptr;
            if (spectral_path_throughput.has_value()) {
              _evaluator.evaluate_and_accumulate_atomic(
                  task, film, parameters, &*spectral_path_throughput,
                  &*spectral_light_shader, vt_miss_ptr, ooc_miss_ptr);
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
    const auto consumer_option = platform::with_cost_model_option(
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
      if (_partition_cache && _partition_cache->sample_milestones_enabled()) {
        _partition_cache->change_sample_credit(task.sample_index, task.pixel, true);
      }
      // Pack every 16-byte SoA column into SSA locals before the store burst
      // (MLP): the STG.128 writes are independent with no alias barrier.
      const auto c_path_throughput = as<luisa::uint4>(task.path_throughput);
      const auto c_light_shader = as<luisa::uint4>(task.light_shader);
      const auto c_receiver_p_time =
          as<luisa::uint4>(make_float4(task.receiver_p, task.ray_time));
      const auto c_receiver_wi_dp =
          as<luisa::uint4>(make_float4(task.receiver_wi, task.ray_dP));
      const auto c_receiver_ng_dd =
          as<luisa::uint4>(make_float4(task.receiver_ng, task.ray_dD));
      const auto c_light_p_selection = as<luisa::uint4>(
          make_float4(task.light_p, task.light_selection_pdf));
      const auto c_light_dir_area = as<luisa::uint4>(
          make_float4(task.light_dir, task.light_area_pdf));
      const auto c_light_normal_distance = as<luisa::uint4>(
          make_float4(task.light_normal, task.light_distance));
      const auto c_path_diffuse_pad = as<luisa::uint4>(
          make_float4(task.path_diffuse_weight, task.pad_d));
      const auto c_path_glossy_pad = as<luisa::uint4>(
          make_float4(task.path_glossy_weight, task.pad_g));
      const auto c_bary_uv =
          as<luisa::uint4>(make_float4(task.receiver_bary, task.light_uv));
      const auto c_receiver_ids = make_uint4(
          task.receiver_inst, task.receiver_prim,
          task.receiver_object_index, task.receiver_shader_id);
      const auto c_light_ids = make_uint4(
          task.light_index, task.light_object_index,
          task.light_shader_flags, task.light_constant_shader);
      const auto c_path_meta = make_uint4(
          task.pixel, task.path_depth, task.path_flags, task.path_visibility);
      const auto c_depths = make_uint4(
          task.diffuse_depth, task.glossy_depth,
          task.transmission_depth, task.transparent_depth);
      const auto c_portal_rng = make_uint4(
          task.portal_depth, task.sample_index, task.rng_hash,
          task.rng_offset);
      const auto c_u_lambda_pads = make_uint4(
          as<luisa::uint>(task.u_lambda), as<luisa::uint>(task.pad0),
          task.pad1, task.pad2);
      std::optional<Var<luisa::uint4>> c_spectral_tp_hi;
      std::optional<Var<luisa::uint4>> c_spectral_ls_hi;
      if (_spectral_columns != 0u) {
        LUISA_ASSERT(ext_path_throughput != nullptr &&
                         ext_light_shader != nullptr,
                     "Caustics queue with extra spectral lanes requires "
                     "ext_path_throughput and ext_light_shader.");
        c_spectral_tp_hi.emplace(
            as<luisa::uint4>(caustic_spectral_chunk1(*ext_path_throughput)));
        c_spectral_ls_hi.emplace(
            as<luisa::uint4>(caustic_spectral_chunk1(*ext_light_shader)));
      }
      const auto tasks = Expr<Buffer<luisa::uint4>>{_tasks};
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_path_throughput),
                  c_path_throughput);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_light_shader),
                  c_light_shader);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_receiver_p_time),
                  c_receiver_p_time);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_receiver_wi_dp),
                  c_receiver_wi_dp);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_receiver_ng_dd),
                  c_receiver_ng_dd);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_light_p_selection),
                  c_light_p_selection);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_light_dir_area),
                  c_light_dir_area);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_light_normal_distance),
                  c_light_normal_distance);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_path_diffuse_pad),
                  c_path_diffuse_pad);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_path_glossy_pad),
                  c_path_glossy_pad);
      tasks.write(caustic_soa_index(slot, _capacity, k_caustic_col_bary_uv),
                  c_bary_uv);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_receiver_ids),
                  c_receiver_ids);
      tasks.write(caustic_soa_index(slot, _capacity, k_caustic_col_light_ids),
                  c_light_ids);
      tasks.write(caustic_soa_index(slot, _capacity, k_caustic_col_path_meta),
                  c_path_meta);
      tasks.write(caustic_soa_index(slot, _capacity, k_caustic_col_depths),
                  c_depths);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_portal_rng),
                  c_portal_rng);
      tasks.write(caustic_soa_index(slot, _capacity,
                                    k_caustic_col_u_lambda_pads),
                  c_u_lambda_pads);
      if (c_spectral_tp_hi.has_value()) {
        tasks.write(caustic_soa_index(
                        slot, _capacity,
                        k_caustic_col_spectral_path_throughput_hi),
                    *c_spectral_tp_hi);
        tasks.write(caustic_soa_index(
                        slot, _capacity,
                        k_caustic_col_spectral_light_shader_hi),
                    *c_spectral_ls_hi);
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

  [[nodiscard]] std::uint32_t task_soa_columns() const noexcept {
    return _column_count;
  }

  [[nodiscard]] std::size_t task_storage_bytes() const noexcept {
    return static_cast<std::size_t>(_column_count) *
           static_cast<std::size_t>(_capacity) * sizeof(luisa::uint4);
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
    const platform::CounterWriteSlot slots[3]{{_count.handle(), 0u, 0u},
                                    {_count.handle(), sizeof(luisa::uint), 0u},
                                    {_count.handle(), 2u * sizeof(luisa::uint), 0u}};
    if (!platform::try_append_cuda_write_u32_slots(commands, _device_features,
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
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.queue.caustics");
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
        if (!platform::try_append_cuda_write_u32_slot(commands, _device_features,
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
          if (!platform::try_append_cuda_write_u32_slot(commands, _device_features,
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
    const platform::CounterWriteSlot clear_slots[3]{
        {_count.handle(), 0u, 0u},
        {_count.handle(), sizeof(luisa::uint), 0u},
        {_count.handle(), 2u * sizeof(luisa::uint), 0u}};
    if (!platform::try_append_cuda_write_u32_slots(commands, _device_features,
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
             "payload_aos_bytes={} task_soa_columns={} task_soa_bytes={} "
             "stages=1 vt_replay={} ooc_replay={} "
             "replay_rounds=0 replayed_tasks=0 spectrum={}.",
             config.caustics ? config.caustics->name() : "none",
             config.sms_unbiased,
             config.sms_max_trials,
             capacity,
             luisa::compute::Type::of<CausticTaskCall>()->members().size(),
             luisa::compute::Type::of<CausticTaskCall>()->size(),
             queue->task_soa_columns(),
             queue->task_storage_bytes(),
             vt_replay,
             ooc_replay,
             config.spectrum ? config.spectrum->name() : "srgb");
  return {.sink = queue, .work = std::move(queue)};
}

} // namespace psycles::render::detail
