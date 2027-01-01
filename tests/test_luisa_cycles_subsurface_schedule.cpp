#include "../src/render/schedule/coro/coro_transitions.h"

#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/luisa-compute.h>

#include <array>
#include <iostream>

namespace {
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace psycles::render::detail;

bool run(const char *program, const char *backend) {
  Context context{program};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  constexpr auto paths = 43u;
  auto output = device.create_buffer<unsigned>(paths);
  bool passed = true;
  for (const bool has_subsurface : {false, true}) {
    Coroutine<void(unsigned, Buffer<unsigned>)> coroutine{
        [has_subsurface](UInt scenario, BufferUInt out) {
          Bool pending_exit = false;
          UInt shaded = 0u;
          $for(step, 3u) {
            // This is the production pipeline's cut policy, not a copied
            // test-only suspend graph. Actual queue executions are counted.
            suspend_before_closest_intersection(
                PathCoroutineCutPolicy::staged, has_subsurface, pending_exit);
            pending_exit = false;
            $suspend(path_transition::shade_surface);
            shaded += 1u;
            if (has_subsurface) {
              $if((step < 2u) & ((scenario == 1u) | ((step == 0u) & (scenario >= 2u)))) {
                $suspend(path_transition::intersect_subsurface);
                $if(scenario == 3u) { $break; };
                pending_exit = true;
              };
            }
          };
          out.write(dispatch_x(), shaded);
        }};
    for (const bool soa : {true, false}) {
      WavefrontCoroSchedulerConfig config;
      config.thread_count = 19u; // Force capacity refills and frame reuse.
      config.global_memory_soa = soa;
      config.report_stats = true;
      config.execution_block_size = 32u;
      config.largest_continuation_first = true;
      config.incremental_continuation_counts = true;
      config.shader_option.enable_cache = false;
      config.shader_option.enable_fast_math = true;
      WavefrontCoroScheduler<unsigned, Buffer<unsigned>> scheduler{device, coroutine, config};
      for (auto scenario = 0u; scenario < 4u; ++scenario) {
        // Original Cycles integrator/subsurface.h: successful scatter queues
        // SHADE_SURFACE directly (excluding MNEE/raytrace, not admitted here).
        // Failed scatter terminates in INTERSECT_SUBSURFACE. No second ray is
        // traced and no INTERSECT_CLOSEST queue is visited for a stored exit.
        const auto surfaces = has_subsurface && scenario == 3u ? 1u : 3u;
        const auto subsurface = !has_subsurface || scenario == 0u ? 0u : (scenario == 1u ? 2u : 1u);
        const auto closest = surfaces - (scenario == 3u ? 0u : subsurface);
        for (auto repeat = 0u; repeat < 2u; ++repeat) {
          stream << scheduler(scenario, output).dispatch(paths);
          std::array<unsigned, paths> actual{};
          stream << output.copy_to(actual.data()) << synchronize();
          const auto &stats = scheduler.last_dispatch_stats();
          passed &= stats.collected && stats.generated_count == paths;
          for (const auto &[name, expected] :
               {std::pair{path_transition::intersect_closest, closest},
                std::pair{path_transition::shade_surface, surfaces},
                std::pair{path_transition::intersect_subsurface, subsurface}}) {
            const auto *node = coroutine.graph().node_by_name(name);
            const auto visits = node ? stats.continuations[node->index].executed_count : 0ull;
            if (visits != std::uint64_t(expected) * paths ||
                (!has_subsurface && name == path_transition::intersect_subsurface && node)) {
              std::cerr << "SSS=" << has_subsurface << " soa=" << soa << " scenario=" << scenario
                        << " queue=" << name << " got=" << visits << " expected=" << expected * paths << '\n';
              passed = false;
            }
          }
          for (const auto value : actual) { passed &= value == surfaces; }
        }
      }
    }
  }
  // Regression test: emitting `emit_closest_intersection_cut` inside the
  // non-subsurface `$else` branch strictly dominates `accel->trace_closest`,
  // preventing ray-tracing (OptiX) requirements from leaking into `entry` or
  // `shade_surface` when `has_subsurface` is true.
  {
    auto accel = device.create_accel();
    Coroutine<void(Buffer<unsigned>)> rt_coro{
        [&accel](BufferUInt out) {
          Bool pending_exit = false;
          UInt hits = 0u;
          $for(step, 2u) {
            $if(pending_exit) {
              pending_exit = false;
            }
            $else {
              emit_closest_intersection_cut(PathCoroutineCutPolicy::staged);
              const auto ray = make_ray(
                  make_float3(0.f, 0.f, -1.f), make_float3(0.f, 0.f, 1.f), 0.f, 10.f);
              const auto h = accel->intersect(ray, {});
              hits += ite(h->miss(), 0u, 1u);
            };
            $suspend(path_transition::shade_surface);
            $if(step == 0u) {
              $suspend(path_transition::intersect_subsurface);
              pending_exit = true;
            };
          };
          out.write(dispatch_x(), hits);
        }};
    const auto *closest_node = rt_coro.graph().node_by_name(path_transition::intersect_closest);
    const auto *shade_node = rt_coro.graph().node_by_name(path_transition::shade_surface);
    if (!closest_node || !shade_node) {
      std::cerr << "Missing expected coroutine nodes in raytracing isolation check\n";
      passed = false;
    } else {
      const bool entry_rt = rt_coro[0u].function().requires_raytracing();
      const bool shade_rt = rt_coro[shade_node->index].function().requires_raytracing();
      const bool closest_rt = rt_coro[closest_node->index].function().requires_raytracing();
      if (entry_rt || shade_rt || !closest_rt) {
        std::cerr << "Subsurface closest cut leaked raytracing: entry_rt=" << entry_rt
                  << " shade_rt=" << shade_rt << " closest_rt=" << closest_rt << '\n';
        passed = false;
      }
    }
  }
  // Regression test: hoisting volume-only boundary traversal before
  // `shade_surface` (in the non-analytic-light branch) and suspending before
  // shadow traversal (`ShadowQueryCuts::all`) keeps `shade_light_forward`,
  // `shade_surface`, and `shade_surface_post` free of raytracing requirements.
  {
    auto accel = device.create_accel();
    Coroutine<void(Buffer<unsigned>)> rt_coro{
        [&accel](BufferUInt out) {
          const auto ray = make_ray(
              make_float3(0.f, 0.f, -1.f), make_float3(0.f, 0.f, 1.f), 0.f, 10.f);
          UInt hits = 0u;
          $for(step, 2u) {
            Bool search = true;
            Bool vol_skip = false;
            $while(search) {
              emit_closest_intersection_cut(PathCoroutineCutPolicy::staged);
              const auto h = accel->intersect(ray, {});
              $if(h->inst == 1u) {
                $suspend(path_transition::shade_light_forward);
                hits += 1u;
                search = false;
              } $else {
                search = false;
                $if(h->inst == 2u) {
                  // Coincident volume-boundary traversal stays in intersect_closest.
                  const auto vh = accel->intersect(ray, {});
                  vol_skip = !vh->miss();
                };
              };
            };
            $if(vol_skip) { $continue; };
            $suspend(path_transition::shade_surface);
            hits += 2u;
            $suspend(path_transition::shade_surface_post);
            hits += 3u;
            $if(hits > 0u) {
              $suspend(path_transition::intersect_shadow);
              const auto sh = accel->intersect(ray, {});
              hits += ite(sh->miss(), 1u, 0u);
            };
          };
          out.write(dispatch_x(), hits);
        }};
    const auto check_rt = [&](const char *name, bool expected) {
      const auto *n = rt_coro.graph().node_by_name(name);
      if (!n) {
        std::cerr << "Missing coroutine node " << name << '\n';
        passed = false;
        return;
      }
      const bool actual = rt_coro[n->index].function().requires_raytracing();
      if (actual != expected) {
        std::cerr << "Coroutine node " << name << " requires_raytracing=" << actual
                  << " expected=" << expected << '\n';
        passed = false;
      }
    };
    if (rt_coro[0u].function().requires_raytracing()) {
      std::cerr << "Entry leaked requires_raytracing\n";
      passed = false;
    }
    check_rt(path_transition::intersect_closest, true);
    check_rt(path_transition::shade_light_forward, false);
    check_rt(path_transition::shade_surface, false);
    check_rt(path_transition::shade_surface_post, false);
    check_rt(path_transition::intersect_shadow, true);
  }
  // Regression test: deferring surface volume shadow transmittance into the
  // single `intersect_shadow` stage (without `shade_surface_post`) keeps
  // `shade_surface` free of raytracing requirements even when both volume
  // boundary transmittance and shadow visibility trace rays.
  {
    auto accel = device.create_accel();
    Coroutine<void(Buffer<unsigned>)> rt_coro{
        [&accel](BufferUInt out) {
          const auto ray = make_ray(
              make_float3(0.f, 0.f, -1.f), make_float3(0.f, 0.f, 1.f), 0.f, 10.f);
          UInt hits = 0u;
          $for(step, 2u) {
            emit_closest_intersection_cut(PathCoroutineCutPolicy::staged);
            const auto h = accel->intersect(ray, {});
            $if(h->miss()) { $break; };
            $suspend(path_transition::shade_surface);
            Bool has_shadow = (h->inst > 0u);
            Bool has_volume_shadow = (h->inst > 1u);
            $if(has_shadow) {
              $suspend(path_transition::intersect_shadow);
              $if(has_volume_shadow) {
                const auto vh = accel->intersect(ray, {});
                hits += ite(vh->miss(), 0u, 1u);
              };
              const auto sh = accel->intersect(ray, {});
              hits += ite(sh->miss(), 1u, 0u);
            };
          };
          out.write(dispatch_x(), hits);
        }};
    const auto *shade_node = rt_coro.graph().node_by_name(path_transition::shade_surface);
    const auto *shadow_node = rt_coro.graph().node_by_name(path_transition::intersect_shadow);
    if (!shade_node || !shadow_node ||
        rt_coro[0u].function().requires_raytracing() ||
        rt_coro[shade_node->index].function().requires_raytracing() ||
        !rt_coro[shadow_node->index].function().requires_raytracing()) {
      std::cerr << "Deferred volume shadow leaked raytracing into shade_surface\n";
      passed = false;
    }
  }
  return passed;
}
} // namespace
int main(int argc, char **argv) {
  return run(argv[0], argc > 1 ? argv[1] : "fallback") ? 0 : 1;
}
