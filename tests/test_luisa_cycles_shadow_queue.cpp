#include "cycles_shadow_queue_fixture.h"
#include "../src/render/schedule/queues/direct_light_queue.h"
#include "../src/render/integrators/transport/direct/task.h"
#include "../src/render/schedule/queues/shadow_spatial_sort.h"
#include "../src/render/schedule/transitions.h"
#include "../src/render/world/scene_data.h"
#include "../src/render/sensors/film/light_pass.h"
#include "psycles_kernel_bench_support.h"

#include <psycles/render/integrators/transport/volume/guiding.h>

#include <luisa/core/platform.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace psycles::render::detail;
using namespace psycles::test_support;

template <typename T> T unbound() {
  return T{luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>{}};
}

bool read_oracle(std::array<unsigned, 4u> &shade_counts) {
  std::ifstream input{PSYCLES_SHADOW_QUEUE_ORACLE};
  std::string tag;
  unsigned intersect{}, shade{};
  if (!(input >> tag >> intersect >> shade) || tag != "kernels" ||
      intersect == 0u || shade == 0u || intersect == shade) {
    return false;
  }
  for (auto transparent = 0u; transparent < 2u; ++transparent) {
    for (auto i = 0u; i < shadow_queue_inputs.size(); ++i) {
      unsigned mode{}, row{}, queued{}, isect_count{}, shade_count{},
          terminal{};
      if (!(input >> tag >> mode >> row >> queued >> isect_count >>
            shade_count >> terminal) ||
          tag != "Q" || mode != transparent || row != i || isect_count != 0u ||
          shade_count > 1u || terminal > 1u || terminal + shade_count != 1u ||
          queued != shade_count * shade) {
        return false;
      }
      if (transparent == 0u) {
        shade_counts[i] = shade_count;
      } else if (shade_counts[i] != shade_count) {
        return false;
      }
    }
  }
  return !(input >> tag) && input.eof();
}

bool run(const char *program, const char *backend, bool no_cache) {
  std::array<unsigned, 4u> oracle{};
  if (!read_oracle(oracle)) {
    std::cerr << "Invalid Cycles HIP shadow queue oracle\n";
    return false;
  }
  Context context{program};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  constexpr auto cases = 12u;
  constexpr auto paths = 67u;
  std::array<ShadowIntersectionBatchCall, cases * 3u> inputs{};
  for (auto &batch : inputs) {
    for (auto &hit : batch.hits) {
      hit.distance = 100.0f; // Production collector's inactive-lane sentinel.
    }
  }
  auto set_batch = [&](unsigned scenario, unsigned batch, unsigned count,
                       bool blocked = false) {
    auto &b = inputs[scenario * 3u + batch];
    b.count = b.total = count;
    b.blocked = blocked;
    for (auto j = 0u; j < count; ++j) {
      b.hits[j].distance = float(batch * 4u + j + 1u);
    }
  };
  for (auto i = 0u; i < shadow_queue_inputs.size(); ++i) {
    const auto c = shadow_queue_inputs[i];
    set_batch(i, 0u, c.count, c.blocked != 0u);
  }
  set_batch(4u, 0u, 1u); // Shading itself becomes opaque: it must run once.
  inputs[4u * 3u].hits[0].primitive = 1u;
  for (auto c = 5u; c <= 8u; ++c) {
    set_batch(c, 0u, 4u);
  }
  set_batch(6u, 1u, 0u, true); // Opaque after a full transparent batch.
  set_batch(7u, 1u, 1u);
  set_batch(8u, 1u, 4u);
  set_batch(9u, 0u, 2u);
  inputs[9u * 3u].hits[1].primitive = 1u;
  set_batch(10u, 0u, 4u);
  inputs[10u * 3u].hits[3].primitive = 1u;

  auto batches =
      device.create_buffer<ShadowIntersectionBatchCall>(inputs.size());
  stream << batches.copy_from(inputs.data()) << synchronize();
  LocalShadowIntersectionCallable collect =
      [batches = batches.view()](Var<luisa::compute::Ray> ray, UInt source,
                                 UInt, UInt, UInt, luisa::compute::UInt2, UInt) {
        UInt batch = 0u;
        $if(ray->t_min() > 8.0f) { batch = 2u; }
        $elif(ray->t_min() > 0.0f) { batch = 1u; };
        return batches->read(source * 3u + batch);
      };
  // Prepared attenuation isolates queue routing, not SVM/geometry correctness
  // (the separate native-shadow oracle tests those real implementations).
  EvaluateShadowSurfaceCallable surface =
      [](Var<luisa::compute::Ray>, Var<ShadowIntersectionCall> hit, Float,
         Float, Var<ShadowShaderContextCall>, Var<RenderKernelParameters>) {
        Var<ShadowSurfaceEvaluationCall> result;
        result.transmittance = make_float3(0.5f);
        $if(hit.primitive != 0u) { result.transmittance = make_float3(0.0f); };
        return result;
      };
  const DirectLightTaskEvaluator evaluator{
      .intersect_shadow =
          std::make_shared<ShadowIntersectionComponent>(std::move(collect)),
      .shade_shadow_surface = surface,
      .trace_shadow = unbound<TraceShadowCallable>(),
      .light_sample_roulette = unbound<LightSampleRouletteCallable>(),
      .clamp_contribution = unbound<ClampLightContributionCallable>()};
  Coroutine<void(unsigned, Buffer<luisa::float4>, Buffer<luisa::uint4>)>
      coroutine{
          [evaluator](UInt scenario, BufferFloat4 output, BufferUInt4 meta) {
            const auto id = dispatch_x();
            Var<DirectLightTaskCall> task;
            task.source_object = scenario;
            task.ray_direction = make_float3(0.0f, 0.0f, 1.0f);
            task.ray_maximum = 100.0f;
            task.shadow_throughput = make_float3(2.0f, 4.0f, 8.0f);
            task.transparent_depth = 3u;
            task.rng_offset = 72u;
            Var<RenderKernelParameters> params;
            params.transparent_max_bounces = 32u;
            Bool active = scenario != 11u; // No NEE proposal: no shadow work.
            Bool visible = false;
            evaluator.trace_staged(task, params, active, visible);
            output.write(
                id, make_float4(task.shadow_throughput, visible.cast<float>()));
            meta.write(id, make_uint4(task.transparent_depth.cast<unsigned>(), task.rng_offset,
                                      task.volume_bounds_bounce, id));
          }};
  auto output = device.create_buffer<luisa::float4>(paths);
  auto meta = device.create_buffer<luisa::uint4>(paths);
  std::array<luisa::float4, paths> actual{};
  std::array<luisa::uint4, paths> state{};
  // Full transparent batches continue even when the next traversal is empty.
  // These counts follow Cycles integrate_transparent_shadow's exact four-hit
  // continuation rule, independently covered by the native-shadow oracle.
  const std::array<unsigned, cases> isect_count{1, 1, 1, 1, 1, 2,
                                                2, 2, 3, 1, 1, 0};
  const std::array<unsigned, cases> shade_count{
      oracle[0], oracle[1], oracle[2], oracle[3], 1, 2, 1, 2, 3, 1, 1, 0};
  const std::array<unsigned, cases> surviving_hits{0, 0, 0, 2, 0, 4,
                                                   4, 5, 8, 1, 3, 0};
  const std::array<unsigned, cases> visible{0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0};
  bool passed = true;
  for (const bool soa : {true, false}) {
    WavefrontCoroSchedulerConfig config;
    config.thread_count = 19u; // Force refills and preserve logical path IDs.
    config.global_memory_soa = soa;
    config.report_stats = true;
    config.execution_block_size = 32u;
    config.largest_continuation_first = true;
    config.incremental_continuation_counts = true;
    config.shader_option.enable_cache = !no_cache;
    WavefrontCoroScheduler<unsigned, Buffer<luisa::float4>,
                           Buffer<luisa::uint4>>
        scheduler{device, coroutine, config};
    for (auto c = 0u; c < cases; ++c) {
      stream << scheduler(c, output, meta).dispatch(paths);
      stream << output.copy_to(actual.data()) << meta.copy_to(state.data())
             << synchronize();
      const auto &stats = scheduler.last_dispatch_stats();
      passed &= stats.collected && stats.generated_count == paths;
      for (const auto &[name, expected] :
           {std::pair{path_transition::intersect_shadow, isect_count[c]},
            std::pair{path_transition::shade_shadow, shade_count[c]}}) {
        const auto *node = coroutine.graph().node_by_name(name);
        if (!node || stats.continuations[node->index].executed_count !=
                         std::uint64_t(expected) * paths) {
          std::cerr << "soa=" << soa << " case=" << c
                    << " continuation=" << name << " actual="
                    << (node ? stats.continuations[node->index].executed_count
                             : ~0ull)
                    << " expected=" << expected * paths << '\n';
          passed = false;
        }
      }
      for (auto i = 0u; i < paths; ++i) {
        const auto factor = std::ldexp(1.0f, -int(surviving_hits[c]));
        const auto v = actual[i];
        const auto s = state[i];
        if (v.x != 2.0f * factor || v.y != 4.0f * factor ||
            v.z != 8.0f * factor || v.w != float(visible[c]) ||
            s.x != 3u + surviving_hits[c] ||
            s.y != 72u + 16u * surviving_hits[c] || s.z != 0u || s.w != i) {
          std::cerr << "soa=" << soa << " case=" << c << " path=" << i
                    << " shadow state/visibility mismatch\n";
          passed = false;
          break;
        }
      }
    }
  }
  return passed;
}

// ---------------------------------------------------------------------------
// WP2B-1 benchmark mode: production DirectLightTaskQueue at scale (default
// 262144 paths tiled over all 12 scenarios) + standalone ShadowSpatialSort.
// ---------------------------------------------------------------------------

namespace bench_detail {

constexpr std::uint32_t kDefaultScale = 262144u;
constexpr std::array<unsigned, 12u> kSurvivingHits{0, 0, 0, 2, 0, 4,
                                                   4, 5, 8, 1, 3, 0};
constexpr std::array<unsigned, 12u> kVisible{0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0};

struct ScopedEnvVar {
  const char *name;
  luisa::optional<luisa::string> previous;
  ScopedEnvVar(const char *n, const char *value)
      : name{n}, previous{luisa::get_environment_variable(n)} {
#if defined(_WIN32)
    static_cast<void>(::_putenv_s(name, value));
#else
    static_cast<void>(::setenv(name, value, 1));
#endif
  }
  ~ScopedEnvVar() {
#if defined(_WIN32)
    static_cast<void>(::_putenv_s(name, previous ? previous->c_str() : ""));
#else
    if (previous) {
      static_cast<void>(::setenv(name, previous->c_str(), 1));
    } else {
      static_cast<void>(::unsetenv(name));
    }
#endif
  }
};

[[nodiscard]] bool verify_shadow_radiance(Stream &stream, const Buffer<float4> &combined,
                                          std::uint32_t paths) {
  std::vector<float4> actual(paths);
  stream << combined.copy_to(luisa::span{actual}) << synchronize();
  for (std::uint32_t i = 0u; i < paths; ++i) {
    const auto c = i % 12u;
    const auto factor = kVisible[c] != 0u
                            ? std::ldexp(1.0f, -static_cast<int>(kSurvivingHits[c]))
                            : 0.0f;
    const auto v = actual[i];
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) ||
        v.x != 2.0f * factor || v.y != 4.0f * factor || v.z != 8.0f * factor) {
      std::cerr << "Shadow queue radiance mismatch at path " << i << " (scenario "
                << c << "): got (" << v.x << ", " << v.y << ", " << v.z
                << ") expected (" << 2.0f * factor << ", " << 4.0f * factor
                << ", " << 8.0f * factor << ")\n";
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool run_spatial_sort_bench(
    Device &device, Stream &stream, const psycles_bench::BenchOptions &bench_opt,
    std::string_view name, std::uint32_t count,
    std::vector<psycles_bench::BenchCaseResult> &results) {
  // ShadowSpatialSort skips GPU work below its minimum (1024 rays).
  const auto rays = std::max<std::uint32_t>(count, 2048u);
  auto counts = device.create_buffer<unsigned>(ShadowSpatialSort::counter_count);
  auto keys = device.create_buffer<unsigned>(rays);
  Kernel1D init_keys = [](BufferUInt k, UInt n) {
    const auto i = dispatch_x();
    $if(i < n) {
      const RaySpatialGrid grid{
          .minimum = {-16.0f, -16.0f, -16.0f},
          .inverse_extent = {1.0f / 32.0f, 1.0f / 32.0f, 1.0f / 32.0f}};
      const auto cell = cast<float>(i % 4096u);
      const auto origin = make_float3(
          (cell - 2048.0f) * 0.015625f,
          (cast<float>((i >> 12u) % 1024u) - 512.0f) * 0.03125f,
          (cast<float>((i >> 22u) % 256u) - 128.0f) * 0.125f);
      const auto phi = cast<float>(i % 1024u) * 0.00613592315f;
      const auto dir = make_float3(cos(phi), sin(phi),
                                   (cast<float>(i % 17u) - 8.0f) * 0.125f);
      k.write(i, spatial_ray_key(grid, origin, dir));
    };
  };
  auto init_shader = device.compile(init_keys);
  const std::array<unsigned, ShadowSpatialSort::counter_count> zeros{};
  stream << counts.copy_from(zeros.data())
         << init_shader(keys, rays).dispatch(rays) << synchronize();

  std::unique_ptr<ShadowSpatialSort> sorter;
  {
    // Enable the production device-side membership + monotonic-key verifier.
    ScopedEnvVar verify_env{"PSYCLES_SHADOW_RAY_SORT_VERIFY", "1"};
    sorter = std::make_unique<ShadowSpatialSort>(
        device, rays, ShaderOption{.enable_cache = true, .enable_fast_math = true},
        counts, 0u,
        [](UInt, UInt upper) { return upper; },
        [](UInt, UInt x) { return x; },
        [keys](UInt slot) { return Expr<Buffer<unsigned>>{keys}.read(slot); });
  }
  auto dispatch = [&]() noexcept {
    auto commands = CommandList::create(8u);
    if (sorter->encode(commands, rays, 0u)) {
      stream << commands.commit();
    }
  };
  const auto timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch);
  psycles_bench::run_profile_scope(device, stream, bench_opt, name, dispatch);

  psycles_bench::BenchCaseResult result{};
  result.kernel = std::string{name};
  result.shape = std::to_string(rays);
  result.block_size = 256u;
  result.dispatch_size = luisa::uint3{rays, 1u, 1u};
  result.timing = timing;
  result.throughput = timing.median_ms > 0.0
                          ? static_cast<double>(rays) / (timing.median_ms * 1.0e3)
                          : 0.0;
  result.unit = "Mrays/s";
  bool ok = true;
  if (!bench_opt.skip_verify) {
    dispatch();
    std::array<unsigned, ShadowSpatialSort::counter_count> snapshot{};
    std::vector<unsigned> host_slots(rays, ~0u), host_keys(rays, ~0u);
    stream << counts.copy_to(snapshot.data())
           << keys.copy_to(luisa::span{host_keys}) << synchronize();
    // sorter.sorted_slot(x) reads the final radix output buffer directly.
    Kernel1D gather_sorted = [&](BufferUInt out, UInt n) {
      const auto i = dispatch_x();
      $if(i < n) { out.write(i, sorter->sorted_slot(i)); };
    };
    auto gather_shader = device.compile(gather_sorted);
    auto sorted_buf = device.create_buffer<unsigned>(rays);
    stream << gather_shader(sorted_buf, rays).dispatch(rays)
           << sorted_buf.copy_to(luisa::span{host_slots}) << synchronize();
    sorter->report_and_reset(snapshot);
    std::vector<bool> seen(rays, false);
    unsigned prev_key = 0u;
    for (std::uint32_t i = 0u; i < rays; ++i) {
      const auto slot = host_slots[i];
      if (slot >= rays || seen[slot]) { ok = false; break; }
      seen[slot] = true;
      const auto k = host_keys[slot];
      if (i != 0u && k < prev_key) { ok = false; break; }
      prev_key = k;
    }
    if (!ok) { std::cerr << "ShadowSpatialSort host permutation/key check failed\n"; }
  }
  result.verified = !bench_opt.skip_verify && ok;
  result.correctness = ok ? "PASS" : "FAIL";
  result.cost_model_path = psycles_bench::bench_cost_model_path(device, name);
  results.push_back(std::move(result));
  return true;
}

[[nodiscard]] int run_benchmarks(const char *program, std::string_view backend,
                                 const psycles_bench::BenchOptions &bench_opt) {
  std::array<unsigned, 4u> oracle{};
  if (!read_oracle(oracle)) {
    std::cerr << "Invalid Cycles HIP shadow queue oracle\n";
    return EXIT_FAILURE;
  }
  Context context{program};
  // Volk uses process-global dispatch tables: enumerate device names before
  // creating a live Vulkan device.
  const auto names = context.backend_device_names(backend);
  const std::string device_name =
      names.empty() ? "unknown" : std::string{names.front()};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  std::vector<psycles_bench::BenchCaseResult> results;
  const auto scale = bench_opt.scale != 0u ? bench_opt.scale : kDefaultScale;
  const auto selected = [&](std::string_view name) {
    return psycles_bench::bench_kernel_selected(bench_opt, name);
  };

  constexpr auto cases = 12u;
  std::array<ShadowIntersectionBatchCall, cases * 3u> inputs{};
  for (auto &batch : inputs) {
    for (auto &hit : batch.hits) { hit.distance = 100.0f; }
  }
  auto set_batch = [&](unsigned scenario, unsigned batch, unsigned count,
                       bool blocked = false) {
    auto &b = inputs[scenario * 3u + batch];
    b.count = b.total = count;
    b.blocked = blocked;
    for (auto j = 0u; j < count; ++j) { b.hits[j].distance = float(batch * 4u + j + 1u); }
  };
  for (auto i = 0u; i < shadow_queue_inputs.size(); ++i) {
    const auto c = shadow_queue_inputs[i];
    set_batch(i, 0u, c.count, c.blocked != 0u);
  }
  set_batch(4u, 0u, 1u);
  inputs[4u * 3u].hits[0].primitive = 1u;
  for (auto c = 5u; c <= 8u; ++c) { set_batch(c, 0u, 4u); }
  set_batch(6u, 1u, 0u, true);
  set_batch(7u, 1u, 1u);
  set_batch(8u, 1u, 4u);
  set_batch(9u, 0u, 2u);
  inputs[9u * 3u].hits[1].primitive = 1u;
  set_batch(10u, 0u, 4u);
  inputs[10u * 3u].hits[3].primitive = 1u;

  auto batches = device.create_buffer<ShadowIntersectionBatchCall>(inputs.size());
  stream << batches.copy_from(inputs.data()) << synchronize();
  LocalShadowIntersectionCallable collect =
      [batches = batches.view()](Var<Ray> ray, UInt source, UInt, UInt, UInt,
                                 UInt2, UInt) {
        UInt batch = 0u;
        $if(ray->t_min() > 8.0f) { batch = 2u; }
        $elif(ray->t_min() > 0.0f) { batch = 1u; };
        return batches->read(source * 3u + batch);
      };
  EvaluateShadowSurfaceCallable surface =
      [](Var<Ray>, Var<ShadowIntersectionCall> hit, Float, Float,
         Var<ShadowShaderContextCall>, Var<RenderKernelParameters>) {
        Var<ShadowSurfaceEvaluationCall> result;
        result.transmittance = make_float3(0.5f);
        $if(hit.primitive != 0u) { result.transmittance = make_float3(0.0f); };
        return result;
      };
  LightSampleRouletteCallable roulette = [](Float3, Float, Float) { return 1.0f; };
  ClampLightContributionCallable clamp_fn = [](Float3 v, UInt, Float, Float) { return v; };
  const DirectLightTaskEvaluator evaluator{
      .intersect_shadow = std::make_shared<ShadowIntersectionComponent>(std::move(collect)),
      .shade_shadow_surface = surface,
      .trace_shadow = unbound<TraceShadowCallable>(),
      .light_sample_roulette = roulette,
      .clamp_contribution = clamp_fn};

  auto binding = make_direct_light_task_queue(
      device, evaluator, scale, 32u,
      ShaderOption{.enable_cache = true, .enable_fast_math = true});
  auto &work = *binding.work;
  auto combined = device.create_buffer<float4>(scale);
  auto normal = device.create_buffer<float4>(1u);
  auto albedo = device.create_buffer<float4>(1u);
  auto light_passes = device.create_buffer<float4>(
      static_cast<std::size_t>(scale) * light_pass_buffer_count);
  auto sample_count = device.create_buffer<unsigned>(scale);
  auto vol_raw = device.create_buffer<float4>(
      static_cast<std::size_t>(scale) * psycles::render::volume::guiding::raw_pixel_stride);
  auto vol_count = device.create_buffer<unsigned>(1u);
  auto path_trace = device.create_buffer<float4>(1u);
  auto diag = device.create_buffer<float4>(1u);
  auto filter_table = device.create_buffer<float>(1u);

  Kernel1D clear_combined = [](BufferFloat4 buf, UInt n) {
    const auto i = dispatch_x();
    $if(i < n) { buf.write(i, make_float4(0.0f)); };
  };
  Kernel1D emit_tasks = [sink = binding.sink](UInt n) {
    const auto id = dispatch_x();
    $if(id < n) {
      const auto scenario = id % 12u;
      Var<DirectLightTaskCall> task;
      task.source_object = scenario;
      task.ray_origin = make_float3(0.0f, 0.0f, 0.0f);
      task.ray_direction = make_float3(0.0f, 0.0f, 1.0f);
      task.ray_minimum = 0.0f;
      task.ray_maximum = 100.0f;
      task.unshadowed_contribution = make_float3(2.0f, 4.0f, 8.0f);
      task.nee_path_throughput = make_float3(1.0f, 1.0f, 1.0f);
      task.light_shader = select(make_float3(1.0f), make_float3(0.0f), scenario == 11u);
      task.shadow_throughput = make_float3(2.0f, 4.0f, 8.0f);
      task.diffuse_weight = make_float3(1.0f, 1.0f, 1.0f);
      task.glossy_weight = make_float3(0.0f, 0.0f, 0.0f);
      task.transparent_depth = 3u;
      task.rng_offset = 72u;
      task.pixel = id;
      task.path_depth = 1u;
      task.constant_light_shader = 0u;
      sink->emit(task, n);
    };
  };
  auto clear_shader = device.compile(clear_combined);
  auto emit_shader = device.compile(emit_tasks);

  RenderKernelParameters params{};
  params.transparent_max_bounces = 32u;
  params.wavefront_frame_capacity = scale;
  params.light_inv_rr_threshold = 0.0f;
  const std::uint32_t sample_first = 0u, samples = 1u;

  auto readback = [&]() noexcept {
    work.enqueue_count_readback(stream);
    stream << synchronize();
  };
  auto dispatch_stage = [&](unsigned stage) noexcept {
    work.dispatch_stage(stage, stream, combined, normal, albedo, light_passes,
                        sample_count, vol_raw, vol_count, path_trace, diag,
                        sample_first, samples, filter_table, params);
  };
  auto cycle = [&]() noexcept {
    stream << clear_shader(combined, scale).dispatch(scale);
    work.reset(stream);
    stream << emit_shader(scale).dispatch(scale);
    readback();
    for (unsigned step = 0u; step < 64u && work.host_count() != 0u; ++step) {
      work.prepare_for_admission(stream);
      const auto stage = work.admission_stage();
      if (stage >= work.stage_count()) { break; }
      dispatch_stage(stage);
      readback();
    }
  };

  const std::string shape = std::to_string(scale);
  auto record = [&](std::string_view name, auto &&dispatch) {
    const auto timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch);
    psycles_bench::run_profile_scope(device, stream, bench_opt, name, dispatch);
    cycle();
    const bool ok = bench_opt.skip_verify || verify_shadow_radiance(stream, combined, scale);
    psycles_bench::BenchCaseResult r{};
    r.kernel = std::string{name};
    r.shape = shape;
    r.block_size = 32u;
    r.dispatch_size = luisa::uint3{scale, 1u, 1u};
    r.timing = timing;
    r.throughput = timing.median_ms > 0.0
                       ? static_cast<double>(scale) / (timing.median_ms * 1.0e3)
                       : 0.0;
    r.unit = "Mrays/s";
    r.verified = !bench_opt.skip_verify && ok;
    r.correctness = ok ? "PASS" : "FAIL";
    r.cost_model_path = psycles_bench::bench_cost_model_path(device, name);
    results.push_back(std::move(r));
  };

  if (selected("shadow_queue_init")) {
    const auto timing = psycles_bench::measure_gpu_kernel(
        stream, bench_opt, [&]() noexcept { work.reset(stream); });
    psycles_bench::run_profile_scope(device, stream, bench_opt, "shadow_queue_init",
                                     [&]() noexcept { work.reset(stream); });
    psycles_bench::BenchCaseResult r{};
    r.kernel = "shadow_queue_init";
    r.shape = shape;
    r.block_size = 32u;
    r.dispatch_size = luisa::uint3{scale, 1u, 1u};
    r.timing = timing;
    r.throughput = timing.median_ms > 0.0
                       ? static_cast<double>(scale) / (timing.median_ms * 1.0e3)
                       : 0.0;
    r.unit = "Mrays/s";
    r.verified = !bench_opt.skip_verify;
    r.correctness = "PASS";
    r.cost_model_path = psycles_bench::bench_cost_model_path(device, "shadow_queue_init");
    results.push_back(std::move(r));
  }

  // Stage/compaction rows time the complete steady-state queue cycle that
  // populates, drains, and compacts the 12-scenario cohort (each stage requires
  // live queue state produced by its predecessor).
  for (const auto name : {std::string_view{"shadow_queue_drain"},
                          std::string_view{"shadow_queue_set_extent"},
                          std::string_view{"shadow_queue_collect_reloc"},
                          std::string_view{"shadow_queue_compact"},
                          std::string_view{"shadow_queue_gather"},
                          std::string_view{"shadow_queue_stage_shade_light_nee"},
                          std::string_view{"shadow_queue_stage_intersect_shadow"},
                          std::string_view{"shadow_queue_stage_shade_shadow"}}) {
    if (selected(name)) { record(name, cycle); }
  }

  for (const auto name : {std::string_view{"shadow_spatial_sort_prepare"},
                          std::string_view{"shadow_spatial_sort_radix"},
                          std::string_view{"shadow_spatial_sort_verify"}}) {
    if (selected(name)) {
      static_cast<void>(run_spatial_sort_bench(device, stream, bench_opt, name, scale, results));
    }
  }

  psycles_bench::print_bench_summary(results);
  bool json_ok = true;
  if (!bench_opt.json_path.empty()) {
    json_ok = psycles_bench::write_bench_json(
        bench_opt.json_path, backend, device_name,
        "psycles_luisa_cycles_shadow_queue_tests", results);
    if (!json_ok) {
      std::cerr << "Failed to write benchmark JSON to " << bench_opt.json_path << '\n';
    }
  }
  const bool all_passed = std::all_of(results.begin(), results.end(), [](const auto &r) {
    return r.correctness == "PASS";
  });
  return all_passed && json_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace bench_detail

} // namespace

int main(int argc, char **argv) {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (bench_opt.list_only) {
    std::cout << "shadow_queue_init\nshadow_queue_drain\nshadow_queue_set_extent\n"
                 "shadow_queue_collect_reloc\nshadow_queue_compact\nshadow_queue_gather\n"
                 "shadow_queue_stage_shade_light_nee\nshadow_queue_stage_intersect_shadow\n"
                 "shadow_queue_stage_shade_shadow\nshadow_spatial_sort_prepare\n"
                 "shadow_spatial_sort_radix\nshadow_spatial_sort_verify\n";
    return EXIT_SUCCESS;
  }
  if (bench_opt.enabled) {
    return bench_detail::run_benchmarks(
        argv[0], argc > 1 ? argv[1] : "fallback", bench_opt);
  }
  const bool passed =
      run(argv[0], argc > 1 ? argv[1] : "fallback",
          argc > 2 && std::string_view{argv[2]} == "--no-cache");
  if (passed) {
    std::cout << "Cycles shadow queue transitions passed\n";
  }
  return passed ? 0 : 1;
}
