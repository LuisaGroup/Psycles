#include <psycles/render/path_flags.h>
#include "cycles_shadow_queue_fixture.h"
#include "../src/render/schedule/coro/scheduler_factory.h"
#include "../src/render/integrators/transport/surface/tasks.h"
#include "../src/render/integrators/transport/direct/task.h"
#include "../src/render/sensors/film/light_pass.h"
#include "../src/render/schedule/transitions.h"

#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/luisa-compute.h>

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace psycles::render::detail;
using namespace psycles::test_support;

constexpr auto cases = 10u;

Var<DirectLightTaskCall> fixture_task(UInt id) {
  auto scenario = id % cases;
  auto task = def<DirectLightTaskCall>();
  task.ray_direction = make_float3(0.0f, 0.0f, 1.0f);
  task.ray_maximum = 100.0f;
  task.source_object = scenario;
  task.source_primitive = id;
  task.pixel = id;
  task.path_flags = psycles::render::path_flag::surface_pass;
  task.diffuse_weight = make_float3(1.0f);
  task.sample_index = id;
  task.transparent_depth = 3u;
  task.volume_bounds_bounce = select(
      0u, shadow_volume_bounds_max + (scenario == 9u).cast<unsigned>(), scenario >= 8u);
  task.rng_offset = 72u;
  task.unshadowed_contribution = make_float3(2.0f, 4.0f, 8.0f);
  task.shadow_throughput = task.unshadowed_contribution;
  task.nee_path_throughput = make_float3(2.0f);
  task.light_shader = make_float3(0.25f);
  task.constant_light_shader = ((scenario != 5u) & (scenario != 6u)).cast<unsigned>();
  task.light_terminate_sample = select(0.0f, 1.0f, scenario == 5u);
  return task;
}

bool run(const char *program, const char *backend, bool no_cache, bool shared_visibility) {
  // This is the independently produced Cycles HIP queue oracle used by the
  // shadow regression. An unblocked result must still reach resolution.
  // Only non-empty batches need to invoke the shadow surface shader.
  std::array<unsigned, 4u> oracle_shade{};
  std::ifstream oracle{PSYCLES_SHADOW_QUEUE_ORACLE};
  std::string tag;
  unsigned isect_kernel{}, shade_kernel{};
  if (!(oracle >> tag >> isect_kernel >> shade_kernel) || tag != "kernels") {
    return false;
  }
  for (auto mode = 0u; mode < 2u; ++mode) {
    for (auto row = 0u; row < 4u; ++row) {
      unsigned m{}, r{}, queued{}, isect{}, shade{}, terminal{};
      if (!(oracle >> tag >> m >> r >> queued >> isect >> shade >> terminal) ||
          tag != "Q" || m != mode || r != row || isect != 0u || shade > 1u ||
          queued != shade * shade_kernel || terminal + shade != 1u) {
        return false;
      }
      if (mode == 0u) {
        oracle_shade[row] = shade;
      } else if (oracle_shade[row] != shade) {
        return false;
      }
    }
  }
  if (oracle >> tag) {
    return false;
  }

  Context context{program};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  constexpr auto paths = 67u;
  std::array<ShadowIntersectionBatchCall, cases * 2u> inputs{};
  for (auto &b : inputs) {
    for (auto &hit : b.hits) {
      hit.distance = 100.0f;
    }
  }
  auto set = [&](unsigned c, unsigned count, unsigned blocked) {
    auto &b = inputs[c * 2u];
    b.count = b.total = count;
    b.blocked = blocked;
    for (auto i = 0u; i < count; ++i) {
      b.hits[i].distance = float(i + 1u);
    }
  };
  for (auto c = 0u; c < 4u; ++c) {
    set(c, shadow_queue_inputs[c].count, shadow_queue_inputs[c].blocked);
  }
  set(4u, 4u, 0u);
  set(6u, 4u, 0u);
  set(7u, 1u, 0u);
  inputs[14u].hits[0].primitive = 1u;
  auto batches = device.create_buffer<ShadowIntersectionBatchCall>(inputs.size());
  stream << batches.copy_from(inputs.data()) << synchronize();
  // Count real queries by logical path, including those that do not suspend.
  auto queries = device.create_buffer<unsigned>(paths);
  LocalShadowIntersectionCallable collect =
      [batches = batches.view(), counts = queries.view()](
          Var<luisa::compute::Ray> ray, UInt source, UInt id, UInt, UInt,
          luisa::compute::UInt2, UInt) {
        counts->atomic(id).fetch_add(1u);
        return batches->read(source * 2u + (ray->t_min() > 0.0f).cast<unsigned>());
      };
  EvaluateShadowSurfaceCallable surface =
      [](Var<luisa::compute::Ray>, Var<ShadowIntersectionCall> hit, Float, Float,
         Var<ShadowShaderContextCall>, Var<RenderKernelParameters>) {
        Var<ShadowSurfaceEvaluationCall> result;
        result.transmittance = make_float3(select(0.5f, 0.0f, hit.primitive != 0u));
        return result;
      };
  auto intersection = std::make_shared<ShadowIntersectionComponent>(std::move(collect));
  DirectLightTaskEvaluator evaluator{
      .intersect_shadow = intersection,
      .shade_shadow_surface = surface,
      .trace_shadow = make_fused_shadow_trace_callable(intersection, surface),
      .light_sample_roulette = [](Float3, Float sample,
                                  Float) { return select(1.0f, 0.0f, sample == 1.0f); },
      .clamp_contribution = [](Float3 value, UInt, Float, Float) { return value; }};
  // Vary the number of ready and terminated parents while the two child
  // pools wrap and refill. No physical slot may survive as a path identity.
  using Runner = WavefrontCoroScheduler<Buffer<luisa::float4>, Buffer<luisa::float4>,
                                       Buffer<unsigned>, unsigned, unsigned>;
  Coroutine<void(Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<unsigned>,
                 unsigned, unsigned)>
      program_body = [evaluator, shared_visibility](BufferFloat4 combined, BufferFloat4 passes,
                                 BufferUInt main_visits, UInt holes, UInt rounds) {
        const UInt id = dispatch_x();
        UInt visits = 0u;
        UInt iteration = 0u;
        Var<RenderKernelParameters> parameters;
        parameters.transparent_max_bounces = 32u;
        $while(iteration < rounds) {
          $suspend(path_transition::shade_surface);
          $if((id % 32u) >= holes) {
            auto task = fixture_task(id);
            await_surface_tasks(
                PathCoroutineCutPolicy::staged, {},
                "material_commit",
                [&]() noexcept {
                  $suspend("commit_sample");
                  visits += 1u;
                },
                [&]() noexcept {
                  Bool active = true;
                  Bool visible = false;
                  $if(task.constant_light_shader == 0u) {
                    $suspend(path_transition::shade_light_nee);
                    active = evaluator.shade_light_nee(task, parameters);
                  };
                  const auto cuts = shared_visibility ? ShadowQueryCuts::all :
                                                        ShadowQueryCuts::followups;
                  evaluator.trace_shadow_loop(task, parameters, active, visible, cuts);
                  $if(visible) {
                    const Float3 rgb = evaluator.contribution(
                        task, task.shadow_throughput, parameters);
                    combined.atomic(id).x.fetch_add(rgb.x);
                    combined.atomic(id).y.fetch_add(rgb.y);
                    combined.atomic(id).z.fetch_add(rgb.z);
                    evaluator.accumulate_passes_atomic(
                        passes, id * light_pass_buffer_count, task, rgb);
                  };
                });
          };
          iteration += 1u;
        };
        main_visits.write(id, visits);
      };
  auto combined = device.create_buffer<luisa::float4>(paths);
  auto passes = device.create_buffer<luisa::float4>(paths * light_pass_buffer_count);
  auto main_visits = device.create_buffer<unsigned>(paths);
  const std::array<unsigned, cases> isects{1, 1, 1, 1, 2, 0, 2, 1, 1, 1};
  // Cases 4 and 6 complete a full transparent batch with a second, empty
  // intersection. Cases 8 and 9 finish at and beyond the volume limit.
  std::array<unsigned, cases> shades{0, 0, 0, 0, 1, 0, 1, 1, 0, 0};
  for (auto row = 0u; row < oracle_shade.size(); ++row) {
    if (oracle_shade[row] != unsigned(!shadow_queue_inputs[row].blocked)) {
      return false;
    }
    shades[row] = oracle_shade[row] * unsigned(shadow_queue_inputs[row].count != 0u);
  }
  const std::array<float, cases> factors{0, 1, 0, .25f, .0625f, 0, .03125f, 0, 1, 0};
  bool passed = true;
  for (auto capacity : {19u, 32u}) {
    WavefrontCoroSchedulerConfig config;
    config.thread_count = capacity;
    config.child_frame_capacity = 7u;
    config.execution_block_size = 32u;
    config.report_stats = true;
    config.shader_option.enable_cache = !no_cache;
    auto quote = scheduler::quote_coro_scheduler_memory<Runner>(
        device, program_body, config);
    auto runner = scheduler::make_coro_scheduler<Runner>(device, program_body, config);
    runner->finalize();
    if (quote != runner->device_memory_usage()) {
      std::cerr << "Shadow task memory mismatch\n";
      return false;
    }
    for (auto holes : {0u, 3u, 8u, 16u, 24u, 31u, 32u, 0u}) {
      constexpr auto rounds = 2u;
      std::vector<luisa::float4> colors(paths), light_passes(paths * light_pass_buffer_count);
      std::vector<unsigned> visits(paths, ~0u), queries_by_path(paths, 0u);
      stream << queries.copy_from(queries_by_path.data())
             << combined.copy_from(colors.data()) << passes.copy_from(light_passes.data())
             << main_visits.copy_from(visits.data()) << synchronize();
      stream << (*runner)(combined, passes, main_visits, holes, rounds).dispatch(paths)
             << combined.copy_to(colors.data()) << passes.copy_to(light_passes.data())
             << main_visits.copy_to(visits.data()) << queries.copy_to(queries_by_path.data())
             << synchronize();
      uint64_t emitted = 0, staged_queries = 0, shaded = 0;
      for (unsigned id = 0u; id < paths; ++id) {
        auto c = id % cases;
        const auto expected_visits = (id % 32u) < holes ? 0u : rounds;
        emitted += expected_visits * unsigned(c == 5u || c == 6u);
        if (queries_by_path[id] != expected_visits * isects[c]) {
          std::cerr << "Wrong query count on path " << id << '\n';
          passed = false;
        }
        // Grouped sources enter the common intersection stage even for
        // the first query. A rejected emitter never launches one.
        const auto local = unsigned(!shared_visibility && isects[c] != 0u);
        staged_queries += expected_visits * (isects[c] - local);
        shaded += expected_visits * shades[c];
        if (visits[id] != expected_visits) { passed = false; }
        const auto expected = luisa::make_float3(2.0f, 4.0f, 8.0f) *
                              (float(expected_visits) * factors[c]);
        auto pass = light_passes[id * light_pass_buffer_count +
                                 light_pass_index(LightPassBuffer::diffuse_direct)];
        for (auto lane = 0u; lane < 3u; ++lane) {
          if (colors[id][lane] != expected[lane] || pass[lane] != expected[lane]) {
            std::cerr << "Shadow group capacity=" << capacity << " holes=" << holes
                      << " pixel=" << id << " lane=" << lane << " combined=" << colors[id][lane]
                      << " pass=" << pass[lane] << " expected=" << expected[lane] << '\n';
            return false;
          }
        }
      }
      const auto &stats = runner->last_dispatch_stats();
      auto check = [&](const char *name, uint64_t expected) {
        const auto *node = program_body.graph().node_by_name(name);
        if (!node || stats.continuations.at(node->index).executed_count != expected) {
          std::cerr << "Shadow continuation " << name << " capacity=" << capacity
                    << " holes=" << holes << " expected=" << expected
                    << " actual=" << (node ? stats.continuations.at(node->index).executed_count : ~0ull)
                    << '\n';
          passed = false;
        }
      };
      check(path_transition::shade_light_nee, emitted);
      check(path_transition::intersect_shadow, staged_queries);
      check(path_transition::shade_shadow, shaded);
    }
  }
  return passed;
}
} // namespace

int main(int argc, char **argv) {
  const char *backend = argc > 1 ? argv[1] : "fallback";
  const bool no_cache = argc > 2 && std::string_view{argv[2]} == "--no-cache";
  auto passed = run(argv[0], backend, no_cache, false) &&
                run(argv[0], backend, no_cache, true);
  std::cout << "Joined Cycles shadow pipeline " << (passed ? "passed" : "FAILED")
            << '\n';
  return passed ? 0 : 1;
}
