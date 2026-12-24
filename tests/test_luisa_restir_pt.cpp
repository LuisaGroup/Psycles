#include "cornell_scene.h"
#include "independent_samples.h"
#include "integrator_fixture.h"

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
