#include "cycles_shadow_queue_fixture.h"
#include "../src/render/integrators/transport/direct/task.h"
#include "../src/render/schedule/coro/scheduler_factory.h"
#include "../src/render/schedule/transitions.h"
#include "psycles_kernel_bench_support.h"
#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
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

bool run(const char *program, const char *backend, bool no_cache,
         const psycles_bench::BenchOptions &options) {
  std::array<unsigned, 4u> oracle{};
  if (!read_oracle(oracle)) {
    std::cerr << "Invalid Cycles HIP shadow queue oracle\n";
    return false;
  }
  Context context{program};
  const auto names = context.backend_device_names(backend);
  const std::string device_name = names.empty() ? "unknown" : std::string{names.front()};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  constexpr auto bench_cases = 12u;
  constexpr auto cases = bench_cases + 2u;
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
  auto queries = device.create_buffer<unsigned>(paths);
  auto evaluations = device.create_buffer<unsigned>(paths);
  LocalShadowIntersectionCallable collect =
      [batches = batches.view(), counts = queries.view(), audit = !options.enabled](
          Var<luisa::compute::Ray> ray, UInt source, UInt id, UInt, UInt,
          luisa::compute::UInt2, UInt) {
        if (audit) { counts->atomic(id).fetch_add(1u); }
        UInt batch = 0u;
        $if(ray->t_min() > 8.0f) { batch = 2u; }
        $elif(ray->t_min() > 0.0f) { batch = 1u; };
        return batches->read(source * 3u + batch);
      };
  // Independently count actual material hits, including the one that turns
  // opaque. An empty final query has no material to evaluate.
  EvaluateShadowSurfaceCallable surface =
      [counts = evaluations.view(), audit = !options.enabled](
          Var<luisa::compute::Ray>, Var<ShadowIntersectionCall> hit, Float,
          Float, Var<ShadowShaderContextCall> shader, Var<RenderKernelParameters>) {
        if (audit) { counts->atomic(shader.sample_index).fetch_add(1u); }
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
          [evaluator, bench_cases, audit = !options.enabled](UInt scenario, BufferFloat4 output, BufferUInt4 meta) {
            const auto id = dispatch_x();
            $if(scenario == ~0u) { scenario = id % bench_cases; };
            Var<DirectLightTaskCall> task;
            if (audit) {
              task.sample_index = id;
              // Empty queries still obey the volume-boundary limit.
              $if(scenario >= bench_cases) {
                task.volume_bounds_bounce = shadow_volume_bounds_max + scenario - bench_cases;
              };
            }
            task.source_object = scenario;
            task.source_primitive = id;
            task.ray_direction = make_float3(0.0f, 0.0f, 1.0f);
            task.ray_maximum = 100.0f;
            task.shadow_throughput = make_float3(2.0f, 4.0f, 8.0f);
            task.transparent_depth = 3u;
            task.rng_offset = 72u;
            Var<RenderKernelParameters> params;
            params.transparent_max_bounces = 32u;
            Bool active = scenario != 11u; // No NEE proposal: no shadow work.
            Bool visible = false;
            evaluator.trace_shadow_loop(task, params, active, visible,
                                        ShadowQueryCuts::followups);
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
  const std::array<unsigned, cases> isect_count{1, 1, 1, 1, 1, 2, 2, 2, 3, 1, 1, 0, 1, 1};
  // The Cycles oracle includes the terminal clear resolution. In the
  // coroutine that action runs in the query itself when no hit is present.
  const std::array<unsigned, cases> resolve_count{
      oracle[0], oracle[1], oracle[2], oracle[3], 1, 2, 1, 2, 3, 1, 1, 0, 1, 1};
  const std::array<unsigned, cases> evaluated_hits{0, 0, 0, 2, 1, 4, 4, 5, 8, 2, 4, 0, 0, 0};
  const std::array<unsigned, cases> surviving_hits{0, 0, 0, 2, 0, 4, 4, 5, 8, 1, 3, 0, 0, 0};
  const std::array<unsigned, cases> visible{0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0};
  using Runner = WavefrontCoroScheduler<unsigned, Buffer<luisa::float4>, Buffer<luisa::uint4>>;
  bool passed = true;
  auto matches = [&](unsigned i, unsigned c, luisa::float4 v, luisa::uint4 s) {
    const auto factor = std::ldexp(1.0f, -int(surviving_hits[c]));
    const auto bounds = c < bench_cases ? 0u : shadow_volume_bounds_max + c - bench_cases;
    return v.x == 2.0f * factor && v.y == 4.0f * factor &&
           v.z == 8.0f * factor && v.w == float(visible[c]) &&
           s.x == 3u + surviving_hits[c] &&
           s.y == 72u + 16u * surviving_hits[c] && s.z == bounds && s.w == i;
  };
  if (options.enabled) {
    constexpr std::string_view name{"shadow_trace_staged"};
    if (!psycles_bench::bench_kernel_selected(options, name)) {
      std::cerr << "No matching shadow benchmark\n";
      return false;
    }
    const auto scale = options.scale ? options.scale : (1u << 18u);
    auto radiance = device.create_buffer<luisa::float4>(scale);
    auto metadata = device.create_buffer<luisa::uint4>(scale);
    WavefrontCoroSchedulerConfig config;
    config.thread_count = std::min(65536u, scale);
    config.execution_block_size = 32u;
    config.shader_option.enable_cache = !no_cache;
    auto runner = scheduler::make_coro_scheduler<Runner>(device, coroutine, config);
    runner->finalize();
    // One real traversal of the mixed cohort, with all transitions and refills.
    auto dispatch = [&] { stream << (*runner)(~0u, radiance, metadata).dispatch(scale); };
    const auto timing = psycles_bench::measure_gpu_kernel(stream, options, dispatch);
    psycles_bench::run_profile_scope(device, stream, options, name, dispatch);
    if (!options.skip_verify) {
      std::vector<luisa::float4> values(scale);
      std::vector<luisa::uint4> tags(scale);
      stream << radiance.copy_to(values.data()) << metadata.copy_to(tags.data())
             << synchronize();
      for (unsigned i = 0; i < scale; ++i) {
        if (!matches(i, i % bench_cases, values[i], tags[i])) {
          std::cerr << "Shadow benchmark mismatch at " << i << '\n';
          passed = false;
          break;
        }
      }
    }
    psycles_bench::BenchCaseResult result{};
    result.kernel = std::string{name};
    result.shape = std::to_string(scale);
    result.block_size = 32u;
    result.dispatch_size = luisa::uint3{scale, 1u, 1u};
    result.timing = timing;
    result.throughput = timing.median_ms > 0.0
                            ? static_cast<double>(scale) / (timing.median_ms * 1.0e3)
                            : 0.0;
    result.unit = "Mpaths/s";
    result.verified = passed && !options.skip_verify;
    result.correctness = !passed ? "FAIL" : options.skip_verify ? "UNVERIFIED" : "PASS";
    result.cost_model_path = psycles_bench::bench_cost_model_path(device, name);
    std::vector<psycles_bench::BenchCaseResult> results{std::move(result)};
    psycles_bench::print_bench_summary(results);
    if (!options.json_path.empty() &&
        !psycles_bench::write_bench_json(options.json_path, backend, device_name,
                                         "psycles_luisa_cycles_shadow_queue_tests", results)) {
      return false;
    }
    return passed;
  }
  for (const bool soa : {true, false}) {
    WavefrontCoroSchedulerConfig config;
    config.thread_count = 19u; // Force refills and preserve logical path IDs.
    config.global_memory_soa = soa;
    config.report_stats = true;
    config.execution_block_size = 32u;
    config.largest_continuation_first = true;
    config.incremental_continuation_counts = true;
    config.shader_option.enable_cache = !no_cache;
    auto runner = scheduler::make_coro_scheduler<Runner>(device, coroutine, config);
    auto &scheduler = *runner;
    for (auto c = 0u; c < cases; ++c) {
      std::array<unsigned, paths> initial{}, observed{}, shaded{};
      stream << queries.copy_from(initial.data()) << evaluations.copy_from(initial.data());
      stream << scheduler(c, output, meta).dispatch(paths);
      stream << output.copy_to(actual.data()) << meta.copy_to(state.data())
             << queries.copy_to(observed.data()) << evaluations.copy_to(shaded.data())
             << synchronize();
      const auto &stats = scheduler.last_dispatch_stats();
      passed &= stats.collected && stats.generated_count == paths;
      unsigned shade_count = 0u, clear_count = 0u;
      for (auto j = 0u; j < isect_count[c]; ++j) {
        const auto &batch = inputs[c * 3u + j];
        if (!batch.blocked) {
          if (batch.count == 0u) { ++clear_count; }
          else { ++shade_count; }
        }
      }
      if (shade_count + clear_count != resolve_count[c]) {
        std::cerr << "case=" << c << " shadow resolution count disagrees with oracle\n";
        passed = false;
      }
      for (const auto &[name, expected] :
           {std::pair{path_transition::intersect_shadow, isect_count[c] > 0u ? isect_count[c] - 1u : 0u},
            std::pair{path_transition::shade_shadow, shade_count}}) {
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
        if (shaded[i] != evaluated_hits[c]) {
          std::cerr << "case=" << c << " path=" << i << " materials=" << shaded[i]
                    << " expected=" << evaluated_hits[c] << '\n';
          passed = false;
        }
        if (observed[i] != isect_count[c]) {
          std::cerr << "case=" << c << " path=" << i << " queries=" << observed[i]
                    << " expected=" << isect_count[c] << '\n';
          passed = false;
        }
        if (!matches(i, c, actual[i], state[i])) {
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

} // namespace

int main(int argc, char **argv) {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (bench_opt.list_only) {
    std::cout << "shadow_trace_staged\n";
    return EXIT_SUCCESS;
  }
  const bool passed =
      run(argv[0], argc > 1 ? argv[1] : "fallback",
          argc > 2 && std::string_view{argv[2]} == "--no-cache", bench_opt);
  if (passed) {
    std::cout << "Cycles shadow queue transitions passed\n";
  }
  return passed ? 0 : 1;
}
