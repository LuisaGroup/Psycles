#include "cornell_scene.h"
#include "independent_samples.h"
#include "integrator_fixture.h"
#include "subpath_output.h"
#include "../src/render/integrators/transport/ris/types.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/renderer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
using namespace luisa::compute;
using psycles::test_support::cornell::make_cornell_box;
using psycles::test_support::mean_lum;
using psycles::test_support::rel_err;
using psycles::test_support::render_with;

constexpr auto kTestScheduler = b::PathScheduler::wavefront_staged;

[[nodiscard]] double mean_lum_region(const std::vector<float> &rgba, std::uint32_t w, std::uint32_t h,
                                     std::uint32_t y0, std::uint32_t y1) {
  double s = 0.0;
  std::size_t cnt = 0u;
  for (std::uint32_t y = y0; y < std::min(y1, h); ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * w + x;
      s += 0.2126 * rgba[i * 4u + 0u] + 0.7152 * rgba[i * 4u + 1u] + 0.0722 * rgba[i * 4u + 2u];
      ++cnt;
    }
  }
  return cnt > 0u ? s / static_cast<double>(cnt) : 0.0;
}

// No sample can determine whether a later one will encounter an eligible
// glossy or smooth event. Exercise a small crop where a queue may be empty.
bool check_sample_isolation(Device &device) {
  const auto source = make_cornell_box(true, true);
  bool ok = true;
  for (const auto rounds : {0u, 2u}) {
    const c::IntegratorConfig config{.plugin_name = "restir_pt",
                                     .restir_spatial_rounds = rounds,
                                     .restir_temporal_reuse = false};
    ok &= psycles::test_support::check_seeded_samples(device, source, config, rounds == 0u);
  }
  return ok;
}

// The crop is wider than the frame pool and has an odd number of lanes.
// The queued implementation stays independent of both recorder modes.
// These full-raster addresses distinguish a separately rounded R2 offset
// from a contracted multiply-add on both the film and light sample.
bool check_r2(Device &device) {
  namespace ris = psycles::render::detail::ris;
  Kernel1D sample = [](BufferUInt4 out, Float2 offset) noexcept {
    const UInt i = dispatch_x();
    const UInt seed = select(42u, 523u, i != 0u);
    const UInt raster = select(625u, 914u, i != 0u);
    const Float2 film = ris::restir_r2_2d(seed, raster, offset, 0x13579bdfu);
    const Float2 light = ris::restir_r2_2d(seed, raster, offset, 0x2468ace0u);
    out.write(i, as<luisa::uint4>(make_float4(film, light)));
  };
  auto shader = device.compile(sample);
  auto stream = device.create_stream();
  auto result = device.create_buffer<luisa::uint4>(2u);
  std::array<luisa::uint4, 2u> actual{};
  stream << shader(result, ris::r2_offset(2u)).dispatch(2u)
         << result.copy_to(actual.data()) << synchronize();
  constexpr std::array<luisa::uint4, 2u> expected{
      luisa::uint4{0x3f282814u, 0x3e6fd2d0u, 0x3f737954u, 0x3f5719b8u},
      luisa::uint4{0x3e19ce40u, 0x3f026548u, 0x3f6e222cu, 0x3eff4d08u}};
  for (std::size_t i = 0u; i < actual.size(); ++i) {
    for (std::size_t c = 0u; c < 4u; ++c) {
      if (actual[i][c] != expected[i][c]) {
        std::cerr << "R2 sample changed at address " << i << " component " << c << '\n';
        return false;
      }
    }
  }
  return true;
}

bool check_subpaths(Device &device) {
  using Scheduler = b::PathScheduler;
  constexpr unsigned spp = 3u, capacity = 64u;
  b::Engine compiler{Device{device.impl_shared()}, {.next_event_estimation = true}};
  const auto compiled = compiler.compile_scene(make_cornell_box(true, true));
  if (!compiled.ok()) { return false; }
  for (const bool reuse : {false, true}) {
    c::RenderSettings settings{.full_extent = {27u, 21u}, .window = {4u, 3u, 19u, 15u},
                               .seed = reuse ? 113u : 42u, .pixel_filter = c::PixelFilter::box,
                               .filter_width = 1.0f};
    settings.passes = {{.kind = c::PassKind::combined, .channels = 4u},
                       {.kind = c::PassKind::sample_count, .channels = 1u}};
    auto &integrator = settings.integrator;
    integrator.caustics_solver.clear();
    integrator.max_bounces = integrator.diffuse_bounces = 6u;
    integrator.glossy_bounces = integrator.transmission_bounces = 6u;
    integrator.direct_light_sampling = c::DirectLightSampling::multiple_importance_sampling;
    integrator.integrator_config = {.plugin_name = "restir_pt",
                                    .restir_spatial_rounds = reuse ? 2u : 0u,
                                    .restir_temporal_reuse = reuse};
    std::vector<float> reference;
    for (auto schedule : {Scheduler::wavefront, Scheduler::megakernel, Scheduler::wavefront_staged}) {
      b::EngineConfig execution{.next_event_estimation = true, .scheduler = schedule,
                                .wavefront_frame_capacity = capacity,
                                .wavefront_tail_megakernel_threshold = 0u};
      execution.tuning.dump_coroutine_frame = true;
      b::Engine renderer{Device{device.impl_shared()}, execution};
      auto session = renderer.create_session(*compiled.scene, settings);
      if (!session) { return false; }
      psycles::io::MemoryOutputSink output;
      if (!session->render_samples({.first = 5u, .count = spp, .offset = 0u, .total = 8u}, output) ||
          output.cancelled() ||
          !psycles::test_support::compare_subpath_output(
              output, settings, spp, reuse ? "ReSTIR PT reuse" : "ReSTIR PT candidates",
              schedule, capacity, false, reference)) {
        return false;
      }
    }
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  Context context{argv[0]};
  const char *backend_env = std::getenv("PSYCLES_TEST_BACKEND");
  const std::string backend = (argc > 1 && argv[1][0] != '\0')
                                  ? std::string{argv[1]}
                                  : (backend_env ? std::string{backend_env} : std::string{"cuda"});
  std::cout << "Running ReSTIR PT tests on backend: " << backend << "\n";
  Device device = context.create_device(backend);
  if (!device) {
    std::cerr << "Failed to create device for backend " << backend << "\n";
    return 1;
  }

  if (argc > 2 && std::string{argv[2]} == "--independent-samples") {
    return check_sample_isolation(device) ? 0 : 13;
  }

  if (argc > 2 && std::string{argv[2]} == "--r2") {
    return check_r2(device) ? 0 : 15;
  }
  if (argc > 2 && std::string{argv[2]} == "--subpaths") {
    return check_subpaths(device) ? 0 : 14;
  }

  // Test 1: Registry includes restir_pt
  const auto names = b::IntegratorRegistry::instance().registered_names();
  if (std::find(names.begin(), names.end(), "restir_pt") == names.end()) {
    std::cerr << "Missing registered integrator: restir_pt\n";
    return 2;
  }
  std::cout << "[PASS] Test 1: restir_pt registered\n";

  const bool is_cpu = (backend == "fallback");
  const std::uint32_t W = is_cpu ? 32u : 64u;
  const std::uint32_t H = is_cpu ? 32u : 64u;
  const std::uint32_t ref_spp = is_cpu ? 64u : 256u;
  const std::uint32_t test_spp = is_cpu ? 16u : 32u;

  b::Engine compiler_backend{
      Device{device.impl_shared()},
      {.next_event_estimation = true, .scheduler = b::PathScheduler::wavefront_staged}};

  // Test 2: Cornell diffuse + rough glossy floor (exercises both Lambertian fast-path & non-Lambertian x2 SVM!)
  {
    const auto scene = make_cornell_box(false, true);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) return 3;

    std::vector<float> ref_px, sp_px, st_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 6u, ref_px)) return 4;
    if (!render_with(kTestScheduler, device, *compiled.scene,
                     {.plugin_name = "restir_pt", .restir_spatial_rounds = 2u, .restir_temporal_reuse = false},
                     W, H, test_spp, 6u, sp_px)) return 5;
    if (!render_with(kTestScheduler, device, *compiled.scene,
                     {.plugin_name = "restir_pt", .restir_spatial_rounds = 2u, .restir_temporal_reuse = true},
                     W, H, test_spp, 6u, st_px)) return 6;

    const double ref_l = mean_lum(ref_px);
    const double ref_low = mean_lum_region(ref_px, W, H, H / 2u, H);
    const double sp_l = mean_lum(sp_px);
    const double sp_low = mean_lum_region(sp_px, W, H, H / 2u, H);
    const double st_l = mean_lum(st_px);
    const double st_low = mean_lum_region(st_px, W, H, H / 2u, H);

    std::cout << "  diffuse+glossy ref=" << ref_l << " (low=" << ref_low << ")\n"
              << "    restir spatial-only=" << sp_l << " (err=" << rel_err(sp_l, ref_l) * 100.0
              << "%, low=" << sp_low << ", err=" << rel_err(sp_low, ref_low) * 100.0 << "%)\n"
              << "    restir spatiotemporal=" << st_l << " (err=" << rel_err(st_l, ref_l) * 100.0
              << "%, low=" << st_low << ", err=" << rel_err(st_low, ref_low) * 100.0 << "%)\n";
    const double tol = is_cpu ? 0.08 : 0.05;
    if (rel_err(sp_l, ref_l) > tol || rel_err(sp_low, ref_low) > tol) return 7;
    if (rel_err(st_l, ref_l) > tol || rel_err(st_low, ref_low) > tol) return 8;
    std::cout << "[PASS] Test 2: Cornell diffuse+glossy unbiasedness\n";
  }

  // Test 3: Cornell glass caustic sphere (exercises hybrid shift replay + delayed reconnection!)
  {
    const auto scene = make_cornell_box(true, false);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) return 9;

    std::vector<float> ref_px, restir_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 6u, ref_px)) return 10;
    if (!render_with(kTestScheduler, device, *compiled.scene,
                     {.plugin_name = "restir_pt", .restir_spatial_rounds = 2u, .restir_temporal_reuse = true},
                     W, H, test_spp, 6u, restir_px)) return 11;

    const double ref_l = mean_lum(ref_px);
    const double ref_low = mean_lum_region(ref_px, W, H, H / 2u, H);
    const double r_l = mean_lum(restir_px);
    const double r_low = mean_lum_region(restir_px, W, H, H / 2u, H);
    std::cout << "  caustic ref=" << ref_l << " (low=" << ref_low << ") restir=" << r_l
              << " (err=" << rel_err(r_l, ref_l) * 100.0 << "%, low=" << r_low
              << ", err=" << rel_err(r_low, ref_low) * 100.0 << "%)\n";
    const double tol = is_cpu ? 0.12 : 0.07;
    if (rel_err(r_l, ref_l) > tol || rel_err(r_low, ref_low) > tol) return 12;
    std::cout << "[PASS] Test 3: Cornell glass caustic unbiasedness\n";
  }

  return 0;
}
