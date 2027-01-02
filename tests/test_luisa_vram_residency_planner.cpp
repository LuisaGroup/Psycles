/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/renderer.h>

#include "../src/render/integrators/transport/photon/memory.h"
#include "../src/render/schedule/memory/geometry_residency_plan.h"
#include "../src/render/sensors/film/optional_light_passes.h"
#include "../src/render/sensors/film/sampling.h"
#include "../src/render/schedule/memory/vt/cache_mipmap.h"
#include "../src/render/schedule/tiled_frame_session.h"
#include "../src/render/schedule/memory/vram_residency_planner.h"
#include "../src/render/schedule/memory/vt/residency.h"
#include "../src/render/schedule/memory/ooc/accel_cache.h"
#include "../src/render/schedule/memory/geometry_replay.h"
#include "../src/render/world/compiled_scene.h"

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace b = psycles::render;
namespace bd = psycles::render::detail;
namespace c = psycles::scene;
using namespace luisa::compute;

void require(bool cond, std::string_view msg) {
  if (!cond) {
    throw std::runtime_error{std::string{msg}};
  }
}

[[nodiscard]] c::MaterialDesc make_diffuse_material(
    std::string name, psycles::Vec3f rgb, std::uint32_t shader_index) {
  c::ShaderGraph graph;
  const auto node =
      graph.add_node(psycles::compiler::node_type::diffuse_bsdf, "diff");
  require(graph.set_input(node, "Color", c::SocketValue::color(rgb)) &&
              graph.set_input(node, "Roughness", c::SocketValue::floating(0.2f)),
          "failed to configure diffuse material");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{node, "Closure"});
  return c::MaterialDesc{
      .name = std::move(name),
      .shader = std::move(graph),
      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_index}};
}

[[nodiscard]] c::TriangleMeshDesc make_quad_patch(
    float cx, float cy, float cz, float half_w, float half_h,
    std::uint32_t nx, std::uint32_t ny, c::MaterialId mat_id) {
  c::TriangleMeshDesc mesh;
  mesh.positions.reserve(static_cast<std::size_t>(nx + 1u) * (ny + 1u));
  for (std::uint32_t j = 0u; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny);
    const float y = cy + (v * 2.0f - 1.0f) * half_h;
    for (std::uint32_t i = 0u; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx);
      const float x = cx + (u * 2.0f - 1.0f) * half_w;
      mesh.positions.push_back({x, y, cz});
    }
  }
  mesh.triangles.reserve(static_cast<std::size_t>(nx) * ny * 2u);
  for (std::uint32_t j = 0u; j < ny; ++j) {
    for (std::uint32_t i = 0u; i < nx; ++i) {
      const std::uint32_t v00 = j * (nx + 1u) + i;
      const std::uint32_t v10 = v00 + 1u;
      const std::uint32_t v01 = v00 + (nx + 1u);
      const std::uint32_t v11 = v01 + 1u;
      mesh.triangles.push_back({v00, v10, v11});
      mesh.triangles.push_back({v00, v11, v01});
    }
  }
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots.assign(mesh.triangles.size(), 0u);
  return mesh;
}

[[nodiscard]] c::SceneSnapshot make_multi_mesh_test_scene(
    std::string prefix) {
  c::SceneSnapshot scene;
  const std::array<psycles::Vec3f, 4u> colors{{
      {0.85f, 0.25f, 0.20f},
      {0.25f, 0.80f, 0.30f},
      {0.25f, 0.35f, 0.85f},
      {0.85f, 0.75f, 0.25f},
  }};
  const std::array<std::array<float, 2u>, 4u> centers{{
      {-0.9f, -0.9f},
      {0.9f, -0.9f},
      {-0.9f, 0.9f},
      {0.9f, 0.9f},
  }};
  for (std::uint32_t i = 0u; i < 4u; ++i) {
    const auto mat_id = c::MaterialId{i + 1u};
    const auto geom_id = c::GeometryId{i + 1u};
    const auto inst_id = c::InstanceId{i + 1u};
    scene.materials.emplace(
        mat_id, make_diffuse_material(prefix + "_mat_" + std::to_string(i),
                                      colors[i], i));
    scene.geometries.emplace(
        geom_id, make_quad_patch(centers[i][0], centers[i][1], 0.0f, 0.75f,
                                 0.75f, 24u, 24u, mat_id));
    scene.instances.emplace(
        inst_id,
        c::InstanceDesc{
            .geometry = geom_id,
            .source_metadata = c::InstanceSourceMetadata{.object_index = i}});
  }
  scene.lights.emplace(
      c::LightId{1u},
      c::LightDesc{
          .name = prefix + "_sun",
          .type = c::LightType::distant,
          .color = {1.0f, 0.98f, 0.95f},
          .power = 3.0f,
          .source_metadata =
              c::LightSourceMetadata{.shader_index = 4u, .object_index = 4u}});
  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 4.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{
          .name = prefix + "_cam",
          .projection = c::CameraProjection::orthographic,
          .transform = cam_tfm,
          .orthographic_scale = 4.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

// Exercise the actual batch adapter, including absolute crop coordinates,
// halo removal on odd edges, one-shot timing and failure propagation.
void test_tiled_frame_session() {
  struct TestSession final : c::RenderSession {
    c::RenderSettings settings;
    unsigned renders{}, resets{};
    bool malformed{}, cancelled{};
    void reset(const c::RenderSettings &s) override {
      settings = s;
      ++resets;
      cancelled = false;
    }
    void cancel() noexcept override { cancelled = true; }
    std::uint64_t executor_build_count() const noexcept override { return 1; }
    std::optional<c::RenderSampleTimings> last_render_timings() const noexcept override {
      return c::RenderSampleTimings{3., 2., 5.};
    }
    bool render_samples(const c::SampleRange &samples, c::OutputSink &sink) override {
      require(!cancelled && samples.first == 0 && samples.count == 32u &&
              samples.total == 32u && settings.seed == 93u, "stable sample identifiers");
      ++renders;
      const auto w = settings.window;
      sink.begin(settings);
      for (const auto &pass : settings.passes) {
        std::vector<float> values;
        for (unsigned y = w.y; y < w.y + w.height; ++y)
          for (unsigned x = w.x; x < w.x + w.width; ++x)
            for (unsigned k = 0; k < pass.channels; ++k)
              values.push_back(static_cast<float>(y * 1000 + x * 10 + k));
        if (malformed) values.pop_back();
        sink.write({pass, w, settings.full_extent, values});
      }
      sink.end(false);
      return true;
    }
  };
  struct TestOutput final : c::OutputSink {
    unsigned begins{}, ends{}, writes{};
    bool stopped{};
    std::vector<unsigned> seen;
    void begin(const c::RenderSettings &s) override {
      require(s.window.x == 7u && s.window.y == 9u && s.window.width == 31u &&
              s.window.height == 23u, "one original output extent");
      ++begins;
      seen.assign(31 * 23, 0u);
    }
    void write(const c::PassTile &p) override {
      require(p.full_extent.width == 45u && p.full_extent.height == 32u, "full raster extent");
      ++writes;
      std::size_t i = 0;
      const auto w = p.window;
      for (unsigned y = w.y; y < w.y + w.height; ++y) {
        for (unsigned x = w.x; x < w.x + w.width; ++x) {
          seen.at((y - 9u) * 31u + x - 7u) += p.pass.channels;
          for (unsigned k = 0; k < p.pass.channels; ++k)
            require(p.pixels[i++] == static_cast<float>(y * 1000 + x * 10 + k),
                    "halo cropped with correct stride");
        }
      }
      require(p.pixels.size() == i, "packed output size");
    }
    void end(bool failed) override { ++ends; stopped = failed; }
  } out;
  c::RenderSettings settings;
  settings.window = {7u, 9u, 31u, 23u};
  settings.full_extent = {45u, 32u};
  settings.seed = 93u;
  settings.passes = {{.channels = 4u}, {.channels = 1u}};
  const bd::FilmGrid grid{settings.window, 3u, 2u, 5u};
  auto owner = std::make_unique<TestSession>();
  auto &raw = *owner;
  raw.settings = settings;
  raw.settings.window = grid.tile(0).work;
  bd::TiledFrameSession adapter{grid, 32u, settings, std::move(owner)};
  const c::SampleRange all{0u, 32u, 0u, 32u};
  require(!adapter.render_samples({0u, 4u, 0u, 32u}, out) && !out.begins, "progressive rejected");
  require(adapter.render_samples(all, out) && out.begins == 1 && out.ends == 1 && !out.stopped &&
          raw.renders == 6 && raw.resets == 5 && out.writes == 12 &&
          adapter.executor_build_count() == 1u, "single batch lifecycle");
  require(std::all_of(out.seen.begin(), out.seen.end(), [](unsigned n) { return n == 5; }),
          "one copy of each pass");
  const auto timing = adapter.last_render_timings();
  require(timing && timing->integration_seconds == 18. && timing->pass_output_seconds == 12.,
          "accumulate per-window timings");
  require(!adapter.render_samples(all, out), "duplicate batch rejected");
  adapter.reset(settings);
  adapter.cancel();
  require(raw.cancelled && !adapter.render_samples(all, out), "cancel before first tile");
  auto other = settings;
  other.full_extent.height += 1;
  adapter.reset(other);
  require(!adapter.render_samples(all, out), "incompatible reset rejected");
  adapter.reset(settings);
  raw.malformed = true;
  require(!adapter.render_samples(all, out) && out.begins == 2 && out.ends == 2 && out.stopped &&
          raw.renders == 7 && !adapter.last_render_timings(), "invalid underlying pass aborts the batch");
  raw.malformed = false;
  adapter.reset(settings);
  require(adapter.render_samples(all, out) && !out.stopped && out.ends == 3, "fresh batch after failure");
}

void test_film_sampling_support() {
  c::PathIntegratorSettings p;
  p.nee_ris_candidates = 1u;
  p.nee_ris_adaptive = false;
  const auto evaluate = [&](unsigned n, bool volumes = true, bool nee = true) {
    return bd::film_sampling_support(p, n, volumes, nee);
  };
  require(!evaluate(1024).spectral && evaluate(1024).halo == 50u &&
          evaluate(1).halo == 0u && evaluate(2).halo == 5u && evaluate(3).halo == 10u &&
          evaluate(1024, false).halo == 0u, "RGB guiding milestones");
  p.spectrum.plugin_name = "xyz3";
  require(evaluate(1024).spectral && evaluate(1024).halo == 0u, "XYZ3 spectrum config");
  p.spectrum.plugin_name = "hero_4";
  require(evaluate(1024).spectral && evaluate(1024).halo == 0u, "hero spectrum config");
  p.spectrum = {};
  p.spectrum.plugin_name = "xyz3";
  require(evaluate(64).spectral && evaluate(64).halo == 0u, "legacy xyz mode");
  p.spectrum.plugin_name = "hero_4";
  require(evaluate(64).spectral && evaluate(64).halo == 0u, "legacy spectral flag");
  p.spectrum.plugin_name = "srgb";
  p.nee_ris_adaptive = true;
  p.nee_ris_candidates = 0u;
  require(evaluate(7, false).halo == 0u && evaluate(8, false).halo == 15u &&
          evaluate(1024).halo == 65u && evaluate(1024, true, false).halo == 50u,
          "adaptive light probe support");
  p.spectrum.plugin_name = "custom";
  require(evaluate(1024).spectral && evaluate(1024).halo == 65u, "unknown plugin support");
}

void test_frame_residency() {
  using namespace bd;
  constexpr std::uint64_t mib = 1ull << 20u;
  constexpr auto film = [](std::uint64_t px) { return px * 356u; };
  const FilmGrid image{{13u, 7u, 4096u, 3072u}, 1u, 1u, 50u};
  const auto trial = [&](std::uint64_t space, std::uint32_t pages_mib, std::uint32_t frames,
                         bool automatic = true, bool can_tile = true) {
    const std::vector<VtPoolDemand> pools{{pages_mib * 64u, 16384u, 0u, 128u, 0u}};
    const auto d = vt_residency_demand(pools, 2u, 32u * mib);
    FrameResidency f{image, can_tile, frames, 1024u, film};
    StageLifetimeLedger ledger{};
    ledger.stage_d_film_bytes = film(image.pixels());
    ledger.stage_d_wavefront_steady_bytes = std::uint64_t{frames} * f.frame_bytes;
    ledger.stage_d_transient_scratch_bytes = 256u * mib;
    const VtResidencyPlan live{
        .headroom = (space + 32u + 256u + 128u) * mib,
        .remaining_peak = ledger.stage_d_steady_bytes() + ledger.stage_d_transient_scratch_bytes,
        .guard = 128u * mib, .automatic = automatic};
    plan_frame_residency(f, ledger, d, live, pools, 2u, 2u);
    require(ledger.stage_d_film_bytes == film(f.grid.pixels()), "film reservation");
    require(ledger.stage_d_wavefront_steady_bytes ==
                std::uint64_t{f.adaptive_frames} * f.frame_bytes, "queue reservation");
    return f;
  };
  require(!trial(11000u, 2602u, 1u << 20u).grid.tiled(), "ample full film");
  require(!trial(4600u, 80u, 0u).grid.tiled(), "small all-resident VT");
  const auto gap = trial(8420u, 4332u, 0u);
  require(!gap.grid.tiled(), "small shortfall should not force more windows");
  const auto pressure = trial(5500u, 2602u, 1u << 18u);
  require(pressure.grid.tiled() && pressure.grid.pixels() < image.pixels() &&
          pressure.adaptive_frames == (1u << 18u), "keep a productive queue while tiling");
  require(!trial(5200u, 2602u, 1u << 20u, false).grid.tiled(), "fixed VT");
  require(!trial(5200u, 2602u, 1u << 20u, true, false).grid.tiled(), "progressive film");
  for (const auto [space, shift] : std::array<std::pair<unsigned, unsigned>, 3>{
           {{6870u, 18u}, {9090u, 19u}, {13800u, 20u}}}) {
    const auto f = trial(space, 16000u, 1u << 20u, true, false);
    require(f.adaptive_frames == (1u << shift), "paired queue and atlas growth");
  }
  require(trial(4900u, 12000u, 65536u).adaptive_frames == 65536u, "preserve small queue cap");
  require(trial(4900u, 12000u, 0u).adaptive_frames == 0u, "fixed queue unchanged");

  for (auto window : {c::PixelWindow{3,9,97,61}, c::PixelWindow{0,0,1,41},
                      c::PixelWindow{12,7,71,1}, c::PixelWindow{1,4,1,1}}) {
    const auto grid = FilmGrid{window, 1u, 1u, 5u}.bounded({23u, 17u});
    std::vector<unsigned> seen(window.width * window.height);
    for (std::uint64_t i = 0; i < grid.count(); ++i) {
      const auto [w, r] = grid.tile(i);
      require(w.width == grid.tile(0).work.width && w.height == grid.tile(0).work.height,
              "fixed work extent");
      require(r.width && r.height && r.width <= 23u && r.height <= 17u &&
              w.x >= window.x && w.y >= window.y &&
              w.x + w.width <= window.x + window.width &&
              w.y + w.height <= window.y + window.height, "legal window");
      require(w.x <= std::max(window.x + grid.halo, r.x) - grid.halo &&
              w.y <= std::max(window.y + grid.halo, r.y) - grid.halo &&
              w.x + w.width >= std::min(r.x + r.width + grid.halo, window.x + window.width) &&
              w.y + w.height >= std::min(r.y + r.height + grid.halo, window.y + window.height),
              "support of neighboring samples");
      for (auto y = r.y; y < r.y + r.height; ++y)
        for (auto x = r.x; x < r.x + r.width; ++x)
          ++seen.at((y - window.y) * window.width + x - window.x);
    }
    require(std::all_of(seen.begin(), seen.end(), [](unsigned n) { return n == 1; }),
            "each cropped pixel must be emitted exactly once");
  }
}

void test_host_vt_budget() {
  using namespace bd;
  constexpr std::uint64_t GiB = 1ull << 30u;
  constexpr auto automatic = b::VirtualTextureCacheOptions::automatic_host_budget;
  require(b::VirtualTextureCacheOptions{}.host_decoded_cache_budget_bytes == automatic,
          "Host VT budget defaults to automatic");
  const auto demand = vt_decoded_level_bytes(16384, 16384, false, 0, 1) * 6u +
                      vt_decoded_level_bytes(8192, 4096, true, 0, 1);
  require(demand == 13 * GiB / 2, "Decoded storage must use RGBA type and dimensions");
  require(vt_decoded_level_bytes(7, 5, false, 0, 3) == (35 + 6 + 1) * 4 &&
          vt_decoded_level_bytes(7, 5, true, 1, 3) == (6 + 1) * 16,
          "Odd mip and retained suffix footprint");
  require(vt_decoded_level_bytes(UINT32_MAX, UINT32_MAX, true, 0, 1) == UINT64_MAX,
          "Oversized decoded sources must saturate");
  require(plan_vt_host_cache(automatic, demand, 32 * GiB, 6 * GiB) == demand,
          "Fit all regular sources instead of cycling at the legacy boundary");
  require(plan_vt_host_cache(automatic, demand, 32 * GiB, 7 * GiB) == 6 * GiB &&
          plan_vt_host_cache(automatic, 200 * GiB, 64 * GiB, GiB) == 6 * GiB,
          "Do not expand beyond the complete-set threshold or for sparse scenes");
  require(plan_vt_host_cache(automatic, demand, 10 * GiB, 2 * GiB) == 2 * GiB &&
          plan_vt_host_cache(automatic, demand, 0u, GiB) == 1u &&
          plan_vt_host_cache(automatic, demand, std::nullopt, GiB) == 6 * GiB,
          "Tight, exhausted and unknown host budgets have distinct behavior");
  for (const std::uint64_t fixed : {0ull, 1ull, 6ull << 30u, 9ull << 30u}) {
    require(plan_vt_host_cache(fixed, demand, 40 * GiB, GiB) == fixed,
            "Explicit eager and fixed host modes take precedence");
  }
}

void test_global_vt_budget() {
  using namespace bd;
  constexpr std::uint64_t MiB = 1ull << 20u;
  // RGBA8, float4, BC with per-slot native transforms. Odd page counts
  // intentionally require padding in the last physical row.
  const std::array pools{VtPoolDemand{100001, 16384, 0, 128, 0},
                         VtPoolDemand{12031, 65536, 0, 128, 0, 4096},
                         VtPoolDemand{100003, 4096, 32, 128, 0}};
  const auto d = vt_residency_demand(pools, 2, 12 * MiB);
  require(d.full > 100001ull * 16384 + 12031ull * 65536 + 100003ull * 4128,
          "Physical atlas rows were not counted");
  require(d.minimum == 2 * (16384 + 65536 + 4128), "Missing concurrent mip slots");
  const auto all = vt_plan_pools({pools.begin(), pools.end()}, d.full, 2);
  require(all.resident_bytes == d.full &&
              all.slots == std::vector<std::uint32_t>{100001, 12031, 100003},
          "Whole-pool admission disagrees with the allocator");
  auto t = PlannerBudgetTelemetry{
      .device_local_total_bytes = 16 * 1024 * MiB,
      .local_budget_bytes = 15 * 1024 * MiB,
      .local_usage_bytes = 3500 * MiB,
      .runtime_free_bytes = 11000 * MiB};
  StageDLedgerInputs future{};
  future.film_bytes = 320 * MiB;
  future.wavefront.steady_bytes = 520 * MiB;
  future.wavefront.transient_scratch_bytes = 160 * MiB;
  future.sppm_bytes = 80 * MiB;
  const auto ledger = build_stage_lifetime_ledger(0, 0, 0, {}, future);
  const auto normal = plan_vt_residency(d, 0, t, ledger);
  require(normal.automatic && normal.fits && normal.budget == d.full,
          "Auto did not fully fit the demand");
  require(normal.remaining_peak == ledger.stage_d_steady_bytes() + 160 * MiB,
          "Future peak excludes scratch or includes already charged geometry");
  auto shared = t;
  shared.adapter_luid = 123;
  require(!vt_needs_adapter_survey(d, shared, normal), "Unexpected counter on small demand");
  shared.adapter_usage_bytes = 13 * 1024 * MiB;
  const auto pressure = plan_vt_residency(d, 0, shared, ledger);
  const auto os = compute_steady_local_ceiling(shared);
  require(pressure.headroom == 3 * 1024 * MiB - os.safety_margin_bytes &&
              pressure.budget < normal.budget && pressure.budget > d.minimum &&
              vt_needs_adapter_survey(d, shared, pressure),
          "External use or the process was counted twice");
  shared.adapter_usage_bytes = shared.device_local_total_bytes;
  require(!plan_vt_residency(d, 0, shared, ledger).fits, "Busy adapter ignored");
  const auto kept = plan_vt_residency(d, 700 * MiB, shared, ledger);
  require(kept.budget == 700 * MiB && !vt_needs_adapter_survey(d, shared, kept),
          "Fixed VT budget must not sample or depend on external use");
  shared.adapter_usage_bytes = 0u;
  require(plan_vt_residency(d, 0, shared, ledger).budget == normal.budget,
          "Empty adapter may not invalidate the live process limits");
  shared.is_cpu = true;
  require(plan_vt_residency(d, 0, shared, ledger).headroom == *t.runtime_free_bytes / 4u &&
              !vt_needs_adapter_survey(d, shared, normal), "CPU buffer cap lost");
  // Both full-resolution sky bindings coexist, independently of physical
  // page counts. The accelerator already owns its share of the same heap.
  auto sky = d;
  sky.world_images = 8ull * 1024 * MiB;
  sky.world_upload = 64 * MiB;
  auto bake = ledger;
  bake.stage_d_environment_scratch_bytes = 32 * MiB;
  bake.stage_d_session_misc_bytes = 64 * MiB;
  bake.stage_d_pass_bytes = 16 * MiB;
  const auto fixed_bake = sky.world_images + sky.world_upload + 32 * MiB + 64 * MiB +
                          16 * MiB + bake.stage_d_film_bytes + planner_hysteresis_band_bytes +
                          compute_steady_local_ceiling(t).safety_margin_bytes;
  const auto window = *t.runtime_free_bytes - fixed_bake;
  const auto sky_storage = plan_vt_storage({pools.begin(), pools.end()}, 2, 2, sky, 0, t, bake);
  require(sky_storage.residency.fits && sky_storage.residency.bake_limit(bake.stage_d_film_bytes) == window &&
              sky_storage.allocation.resident_bytes < d.full &&
              sky_storage.allocation.resident_bytes + sky_storage.overhead <= window &&
              sky_storage.allocation.resident_bytes > window - 64 * MiB,
          "The bake peak must cover physical slots, tables, film and temporary images");
  auto later = bake;
  later.stage_d_wavefront_steady_bytes += 256 * MiB;
  later.stage_d_sppm_bytes += 512 * MiB;
  require(plan_vt_residency(sky, 0, t, later).budget == window - d.overhead,
          "The world bake cannot reserve future executor memory twice");
  auto pressure_at_bake = t;
  pressure_at_bake.adapter_luid = 123;
  pressure_at_bake.adapter_usage_bytes = *t.device_local_total_bytes - *t.runtime_free_bytes + 128 * MiB;
  require(vt_needs_adapter_survey(sky, pressure_at_bake, plan_vt_residency(sky, 0, t, bake)) &&
              plan_vt_residency(sky, 0, pressure_at_bake, bake).budget == window - d.overhead - 128 * MiB,
          "The environment bake missed external allocations");
  // Even if raw free memory covers the upload and atlas, retain the OS
  // safety margin in addition to the allocation band for the transfer.
  auto tight = pressure_at_bake;
  tight.adapter_usage_bytes = *t.device_local_total_bytes - fixed_bake - d.overhead;
  require(!plan_vt_residency(sky, 0, tight, bake).fits,
          "World bake spent the driver safety margin on texture pages");
  pressure_at_bake.local_budget_bytes = *t.local_usage_bytes + fixed_bake;
  require(!plan_vt_residency(sky, 0, pressure_at_bake, bake).fits &&
              plan_vt_residency(sky, 256 * MiB, pressure_at_bake, bake).budget == 256 * MiB,
          "World bake exceeded OS headroom or overrode a fixed budget");
  sky.world_images = UINT64_MAX;
  require(!plan_vt_residency(sky, 0, t, bake).fits, "Environment peak overflowed");
  const auto reserve = vt_admission_reserve(d, 8192 * MiB);
  future.pending_vt_bytes = reserve;
  const auto before = build_stage_lifetime_ledger(0, 0, 0, {}, future);
  require(before.post_blas_steady_bytes() == ledger.post_blas_steady_bytes() + reserve &&
              reserve <= d.full + d.overhead && reserve >= d.world + d.overhead,
          "VT not protected while admitting geometry");
  t.runtime_free_bytes = 3072 * MiB;
  const auto partial = plan_vt_residency(d, 0, t, ledger);
  require(partial.headroom <= *t.runtime_free_bytes && partial.budget > d.minimum &&
              partial.budget < d.full && partial.budget + d.overhead + partial.guard +
              partial.remaining_peak == partial.headroom, "Excessive partial residency");
  const auto limited = vt_plan_pools({pools.begin(), pools.end()}, partial.budget, 2);
  require(limited.resident_bytes <= partial.budget, "Pool split exceeded global budget");
  // Virtual addresses can vastly outnumber slots in the live cache.
  const std::vector<VtPoolDemand> sparse{{30000000u, 2048, 32, 128, 0u}};
  const auto large = vt_residency_demand(sparse, 2, 400 * MiB);
  const auto storage = plan_vt_storage(sparse, 2, 2, large, 0, t, ledger);
  require(storage.residency.fits && storage.allocation.slots[0] > 100000u &&
              storage.overhead < 500 * MiB &&
              storage.allocation.resident_bytes + storage.overhead + partial.guard +
              partial.remaining_peak <= partial.headroom, "Virtual pages charged as physical slots");
  const auto exact = plan_vt_storage(sparse, 2, 2, large, 256 * MiB, t, ledger);
  require(exact.residency.budget == 256 * MiB &&
              exact.allocation.slots == vt_plan_pools(sparse, 256 * MiB, 2).slots,
          "User override must preserve the fixed allocator");
  auto more = ledger;
  more.stage_d_transient_scratch_bytes += 100 * MiB;
  require(plan_vt_residency(d, 0, t, more).budget == partial.budget - 100 * MiB,
          "Future scratch was silently borrowed");
  t.runtime_free_bytes.reset();
  t.local_usage_bytes = *t.local_budget_bytes;
  require(!plan_vt_residency(d, 0, t, ledger).fits, "Exhausted OS budget ignored");
  t.local_usage_bytes = 0;
  t.runtime_free_bytes = 0;
  require(!plan_vt_residency(d, 0, t, ledger).fits, "Reported zero free treated as unknown");
  const auto fixed = plan_vt_residency(d, 256 * MiB, t, ledger);
  require(!fixed.automatic && fixed.budget == 256 * MiB, "Explicit cap was renegotiated");
  require(plan_vt_residency(d, 0, {}, ledger).budget == 256 * MiB,
          "Missing telemetry must not imply unbounded memory");
  require(plan_vt_residency({}, 0, {}, {}).budget == 0u, "No pages require no atlas");

  // Per-pool simultaneous page floor must cover multi-tap shaders in one pool
  // without inflating a separate 1-tap pool, even under an infeasible budget.
  {
    const std::array multi_tap_pools{
        VtPoolDemand{64u, 16384u, 0u, 128u, 0u, 0u, 8u},
        VtPoolDemand{64u, 65536u, 0u, 128u, 0u, 0u, 0u}};
    const auto md = vt_residency_demand(multi_tap_pools, 1u, 0ull);
    require(md.minimum == 8ull * 16384u + 65536u,
            "Per-pool simultaneous_pages failed to raise minimum working set selectively");
    const auto mp = vt_plan_pools({multi_tap_pools.begin(), multi_tap_pools.end()}, 16384u, 1u);
    require(mp.slots == std::vector<std::uint32_t>{8u, 1u} && mp.resident_bytes == md.minimum,
            "vt_plan_pools failed to protect per-pool simultaneous_pages under sampling floor");

    const auto custom_wf = estimate_wavefront_bytes(WavefrontMemoryEstimateInput{
        .enabled = true,
        .frame_capacity = 1024u,
        .known_coro_frame_bytes = 448ull,
        .surface_sort_scratch = false});
    require(custom_wf.frame_bytes == 512ull &&
                custom_wf.steady_bytes == 1024ull * 512ull &&
                custom_wf.transient_scratch_bytes == 0ull,
            "Unexpected per-lane memory or sort scratch for a custom integrator");
  }
}

void test_vt_budget_overrides() {
  // Do not inherit the invoking user's test budget, or leave an override in
  // effect for the runtime trim parity test below.
  struct SavedVariable {
    const char *key;
    std::optional<std::string> saved;
    explicit SavedVariable(const char *name) : key{name} {
      if (auto *s = std::getenv(name)) saved.emplace(s);
      set(nullptr);
    }
    void set(const char *s) const {
#ifdef _WIN32
      _putenv_s(key, s ? s : "");
#else
      if (s) setenv(key, s, 1);
      else unsetenv(key);
#endif
    }
    ~SavedVariable() { set(saved ? saved->c_str() : nullptr); }
  };
  {
    SavedVariable full{"PSYCLES_CLOSURE_POOL_SSA_MAX_SLOTS"};
    SavedVariable compact{"PSYCLES_CLOSURE_POOL_SSA_MAX_COMPACT_SLOTS"};
    SavedVariable volume{"PSYCLES_VOLUME_STACK_SSA_MAX_ENTRIES"};
    SavedVariable storage{"PSYCLES_OPTIONAL_LIGHT_PASSES"};
    SavedVariable warp{"PSYCLES_FILM_ATOMIC_WARP_AGG"};
    SavedVariable lights{"PSYCLES_INTERSECTABLE_LIGHT_BVH_THRESHOLD"};
    lights.set("0");
    full.set("0");
    compact.set("99999999999999999999999");
    volume.set("3");
    storage.set("1");
    warp.set("2");
    b::EngineConfig first{};
    b::apply_psycles_env_overrides(first);
    const auto &one = first.tuning.recording;
    require(one.closure_ssa_slots == 0u && one.compact_closure_ssa_slots == 4u &&
                one.volume_stack_ssa_entries == 3u && one.optional_light_passes &&
                one.film_warp_aggregation == 2u && one.intersectable_light_bvh_threshold == 0u,
            "Recording overrides lost");
    lights.set("4294967296");
    full.set("-1");
    compact.set("3x");
    volume.set("5");
    storage.set("0");
    warp.set("02");
    b::RecordingOptions second{};
    b::apply_recording_env_overrides(second);
    require(second.closure_ssa_slots == 1u && second.compact_closure_ssa_slots == 2u &&
                second.volume_stack_ssa_entries == 4u && !second.optional_light_passes &&
                !second.film_warp_aggregation && one.optional_light_passes &&
                one.film_warp_aggregation == 2u && one.intersectable_light_bvh_threshold == 0u &&
                second.intersectable_light_bvh_threshold == 16u,
            "Invalid or cross-session recording overrides");
  }
  SavedVariable mb{"PSYCLES_VT_CACHE_MB"};
  SavedVariable bytes{"PSYCLES_VT_CACHE_BYTES"};
  SavedVariable ooc_mb{"PSYCLES_OOC_ACCEL_BUDGET_MB"};
  SavedVariable ooc_bytes{"PSYCLES_OOC_ACCEL_BUDGET_BYTES"};
  SavedVariable host{"PSYCLES_VT_HOST_CACHE_MB"};
  SavedVariable prepack{"PSYCLES_VT_PREPACK_MB"};
  SavedVariable archives{"PSYCLES_OOC_ACCEL_HOST_MB"};
  SavedVariable removed_mb{"PSYCLES_VIRTUAL_TEXTURE_CACHE_MB"};
  SavedVariable removed_bytes{"PSYCLES_VIRTUAL_TEXTURE_CACHE_BYTES"};
  constexpr std::uint64_t MiB = 1ull << 20u;
  const auto resolve = [](std::uint64_t preset) {
    b::EngineConfig config{};
    config.virtual_texture_cache.gpu_cache_budget_bytes = preset;
    config.ooc_accel_cache.gpu_budget_bytes = preset;
    config.virtual_texture_cache.host_decoded_cache_budget_bytes = preset;
    config.virtual_texture_cache.host_prepacked_cache_budget_bytes = preset;
    config.ooc_accel_cache.host_archive_budget_bytes = preset;
    b::apply_psycles_env_overrides(config);
    return config;
  };
  removed_mb.set("29");
  removed_bytes.set("31");
  const auto check_caps = [&](std::uint64_t preset, std::uint64_t expected) {
    const auto config = resolve(preset);
    require(config.virtual_texture_cache.gpu_cache_budget_bytes == expected &&
                config.ooc_accel_cache.gpu_budget_bytes == expected,
            "VT and OOC must resolve device budgets in bytes, then MiB, then the API preset");
  };
  check_caps(0, 0);
  check_caps(512 * MiB, 512 * MiB);
  mb.set("91");
  ooc_mb.set("91");
  check_caps(512 * MiB, 91 * MiB);
  bytes.set("1048577");
  ooc_bytes.set("1048577");
  check_caps(512 * MiB, MiB + 1);
  bytes.set("0");
  ooc_bytes.set("0");
  check_caps(512 * MiB, 91 * MiB);
  for (const auto *key : {&mb, &ooc_mb, &host, &prepack, &archives}) {
    key->set("17592186044416");
  }
  check_caps(512 * MiB, 512 * MiB);
  const auto overflow = resolve(1234u);
  require(overflow.virtual_texture_cache.host_decoded_cache_budget_bytes == 1234u &&
              overflow.virtual_texture_cache.host_prepacked_cache_budget_bytes == 1234u &&
              overflow.ooc_accel_cache.host_archive_budget_bytes == 1234u,
          "Overflowing host budgets must preserve the API preset");

  SavedVariable driver{"PSYCLES_ENABLE_DRIVER_OPTIMIZATION"};
  SavedVariable removed_driver{"PSYCLES_VULKAN_ENABLE_DRIVER_OPTIMIZATION"};
  SavedVariable svm{"PSYCLES_SVM_BACKEND"};
  SavedVariable mip{"PSYCLES_TEXTURE_MIP_MODE"};
  SavedVariable vt_mip{"PSYCLES_VT_MIP_MODE"};
  SavedVariable direct_mip{"PSYCLES_DIRECT_MIP_MODE"};
  removed_driver.set("1");
  svm.set("vm");
  const auto clean = resolve(0);
  require(!clean.tuning.enable_driver_optimization.has_value() &&
              clean.tuning.svm_backend == b::SvmBackendMode::auto_select,
          "A removed environment spelling changed the render policy");
  driver.set("0");
  svm.set("bytecode_vm");
  mip.set("anisotropic");
  vt_mip.set("isotropic");
  const auto requested = resolve(0);
  require(requested.tuning.enable_driver_optimization == false &&
              requested.tuning.svm_backend == b::SvmBackendMode::bytecode_vm &&
              requested.virtual_texture_cache.mip_mode == b::TextureMipMode::isotropic &&
              requested.direct_texture_mip_mode == b::TextureMipMode::anisotropic,
          "A store-specific override must not affect the other store");
  svm.set("direct_jit");
  require(resolve(0).tuning.svm_backend == b::SvmBackendMode::direct_jit,
          "Direct JIT selection was not applied");
}

void test_pass_budget() {
  using Scheduler = b::PathScheduler;
  constexpr b::IntegratorCapabilities resident{.uses_path_stage_partition = false};
  static_assert(bd::supports_geometry_replay(Scheduler::wavefront, {}));
  static_assert(bd::supports_geometry_replay(Scheduler::wavefront_staged, {}));
  static_assert(!bd::supports_geometry_replay(Scheduler::wavefront_graph, {}));
  static_assert(!bd::supports_geometry_replay(Scheduler::megakernel, {}));
  static_assert(!bd::supports_geometry_replay(Scheduler::wavefront, resident));
  static_assert(!bd::supports_geometry_replay(Scheduler::wavefront_staged, resident));
  static_assert(bd::supports_geometry_replay(
      Scheduler::wavefront_staged,
      {.uses_path_stage_partition = false, .supports_geometry_replay = true}));
  constexpr std::uint64_t bytes = 27ull << 20u;
  const auto base = bd::build_stage_lifetime_ledger(0, 0, 0, {}, {});
  const auto calibrated = bd::build_stage_lifetime_ledger(
      0, 0, 0, {}, bd::StageDLedgerInputs{.calibration_bytes = bytes});
  require(calibrated.stage_d_steady_bytes() == base.stage_d_steady_bytes() + bytes &&
              calibrated.post_blas_peak_reserve_bytes() == base.post_blas_peak_reserve_bytes() + bytes,
          "Reserve a calibration table once for both the render and VT preflight");
  const auto with_pass = bd::build_stage_lifetime_ledger(
      0, 0, 0, {}, bd::StageDLedgerInputs{.pass_memory = {.additional = bytes, .retained = bytes}});
  require(with_pass.stage_d_pass_bytes == bytes &&
              with_pass.stage_d_steady_bytes() == base.stage_d_steady_bytes() + bytes &&
              with_pass.post_blas_steady_bytes() == base.post_blas_steady_bytes() + bytes &&
              with_pass.post_blas_peak_reserve_bytes() == base.post_blas_peak_reserve_bytes() + bytes,
          "A retained pass must be reserved once throughout stage D");
  const auto growth = bd::build_stage_lifetime_ledger(
      0, 0, 0, {}, bd::StageDLedgerInputs{
          .pass_memory = {.current = 8u, .additional = bytes, .retained = bytes}});
  require(growth.stage_d_transient_scratch_bytes == 8u &&
              growth.stage_d_steady_bytes() == with_pass.stage_d_steady_bytes(),
          "Replaced pass storage must retire after growth");
  const auto huge = bd::build_stage_lifetime_ledger(
      0, 0, 0, {}, bd::StageDLedgerInputs{.film_bytes = 128u, .pass_memory = {.additional = UINT64_MAX, .retained = UINT64_MAX}});
  require(huge.stage_d_steady_bytes() == UINT64_MAX, "Pass storage overflowed the ledger");
}

void test_environment_budget() {
  constexpr auto full = bd::equal_area_cdf_memory(4096u);
  static_assert(full.resident == 8ull * 4097 * 4097 && full.temporary == 4ull * 4096 * 4096);
  static_assert(bd::fit_equal_area_cdf(4096u, full.peak()) == 4096u);
  static_assert(bd::fit_equal_area_cdf(4096u, full.peak() - 1) == 2048u);
  static_assert(bd::fit_equal_area_cdf(4097u, full.peak()) == 2049u);
  static_assert(bd::fit_equal_area_cdf(65535u, 0ull) == 1u);
  static_assert(bd::fit_equal_area_cdf(65536u, UINT64_MAX) == 0u);
  const auto base = bd::build_stage_lifetime_ledger(0, 0, 0, {}, {});
  const auto map = bd::build_stage_lifetime_ledger(
      0, 0, 0, {}, bd::StageDLedgerInputs{.environment_cdf = full});
  require(map.stage_d_steady_bytes() - base.stage_d_steady_bytes() == full.resident,
          "CDF must be charged once to the persistent working set");
  require(map.stage_d_transient_scratch_bytes == full.temporary,
          "CDF temporary buffer was omitted");
}

void test_historical_telemetry_replay() {
  constexpr std::uint64_t mib = 1024ull * 1024ull;

  // Replay 1: High-detail static asset scene matching 4096x2731 optional-light
  // telemetry (pre-clamp WDDM budget near physical total, 944 MiB attributes).
  {
    const auto wf = bd::estimate_wavefront_bytes(bd::WavefrontMemoryEstimateInput{
        .enabled = true,
        .frame_capacity = 786432u,
        .spectral_enabled = false,
        .volume_enabled = false,
        .ptex_enabled = false,
        .subsurface_enabled = true,
        .caustics_active = false,
    });
    const auto ledger = bd::build_stage_lifetime_ledger(
        5779ull * mib,
        2141ull * mib + 945ull * mib,
        1004ull * mib,
        bd::StageCLedgerInputs{
            .tlas_instance_count = 12000ull,
            .source_object_count = 12000ull,
            .light_count = 128ull,
            .emissive_tri_count = 4096ull,
            .light_tree_node_count = 256ull,
        },
        bd::StageDLedgerInputs{
            .film_bytes = 256ull * mib,
            .sppm_bytes = 0ull,
            .wavefront = wf,
            .resolved_staging_bytes = 171ull * mib,
            .session_misc_bytes = 16ull * mib,
        });
    const bd::PlannerBudgetTelemetry telemetry{
        .device_local_total_bytes = 16191ull * mib,
        .local_budget_bytes = 15419ull * mib,
        .local_usage_bytes = 5779ull * mib,
        .system_available_bytes = 60000ull * mib,
        .explicit_ooc_budget_bytes = 1536ull * mib,
    };
    const auto decision = bd::plan_vram_residency(telemetry, ledger, true);
    require(decision.budget.health == bd::BudgetHealth::pre_clamp_guarded,
            "Replay 1 expected pre_clamp_guarded health");
    require(decision.budget.steady_local_ceiling_bytes <=
                (16191ull * mib * 84ull) / 100ull + 1024ull,
            "Replay 1 pre-clamp ceiling exceeded 84% physical guard");
    require(decision.post_blas_reserve_bytes < 2500ull * mib,
            "Replay 1 post_blas_reserve should avoid 3.84 GiB phantom inflation");

    // Verify SVM planner keeps the 944.45 MiB attribute array local.
    const std::array<std::uint64_t, 14u> post_hit{{
        160ull * mib, 1400ull * mib, 400ull * mib, 945ull * mib,
        80ull * mib, 60ull * mib, 20ull * mib, 10ull * mib,
        10ull * mib, 10ull * mib, 10ull * mib, 10ull * mib,
        10ull * mib, 10ull * mib,
    }};
    constexpr std::uint64_t candidate_mask = 1ull << 3u;
    const auto svm_plan = bd::plan_scene_memory(
        post_hit, candidate_mask,
        bd::SceneMemoryBudget{
            .available = decision.budget.live_headroom_bytes,
            .host = decision.budget.host_svm_credit_bytes,
            .incoming_blas = 1004ull * mib,
            .cache_remaining = 1536ull * mib,
            .blas_deficit = 0ull,
            .local_limit = UINT64_MAX,
            .scene_reserve = decision.post_blas_reserve_bytes,
            .adaptive_frames = 786432u,
            .frame_bytes = wf.frame_bytes,
        },
        /*retain_local=*/true, /*prefer_keys=*/true);
    require(svm_plan.access.placement.mapped_bytes == 0ull,
            "Replay 1 spilled attributes to host despite sufficient steady VRAM");
    require(svm_plan.frames == 786432u,
            "Replay 1 unnecessarily shrank wavefront frame capacity");
    require(decision.admit_all_candidate_blas,
            "Replay 1 should admit all BLASes cleanly");

    // Pre-clamp WDDM blind-spot check: even when usage exceeds 50% (e.g. 52%)
    // before OS budget clamping triggers (~62-65%), remain in pre_clamp_guarded.
    const bd::PlannerBudgetTelemetry mid_usage_unclamped{
        .device_local_total_bytes = 16191ull * mib,
        .local_budget_bytes = 15419ull * mib,
        .local_usage_bytes = 8518ull * mib,
        .system_available_bytes = 60000ull * mib,
        .explicit_ooc_budget_bytes = 1536ull * mib,
    };
    const auto guarded = bd::compute_steady_local_ceiling(mid_usage_unclamped);
    require(guarded.health == bd::BudgetHealth::pre_clamp_guarded &&
                guarded.steady_local_ceiling_bytes <=
                    bd::saturating_sub_u64((16191ull * mib * 83ull) / 100ull,
                                       guarded.safety_margin_bytes) + 1024ull,
            "Mid-usage unclamped WDDM telemetry (>50% usage) escaped pre_clamp_guarded");
  }

  // Replay 2: Caustic-rich island telemetry (SPPM + guiding + 17.74M caster tris).
  {
    const auto sppm_bytes = bd::photon::plan({
        .config = {.volume = true, .guiding = true},
        .pixels = 4096ull * 1716ull,
        .surface_pass = false,
        .volume_pass = false,
        .lights = 2u,
        .caster_triangles = 17'744'000ull,
        .surface_receivers = true,
    }).retained;
    // Must include the caster triangle cache (135.4 MiB) + GuidingDomain + CSR photons.
    require(sppm_bytes >= 1500ull * mib,
            "Replay 2 SPPM estimate missed caster tri cache / CSR tables");

    const auto wf = bd::estimate_wavefront_bytes(bd::WavefrontMemoryEstimateInput{
        .enabled = true,
        .frame_capacity = 786432u,
        .spectral_enabled = false,
        .volume_enabled = true,
        .ptex_enabled = true,
        .subsurface_enabled = false,
        .caustics_active = true,
    });
    const auto ledger = bd::build_stage_lifetime_ledger(
        5720ull * mib,
        1400ull * mib,
        1599ull * mib,
        bd::StageCLedgerInputs{
            .tlas_instance_count = 120000ull,
            .source_object_count = 120000ull,
            .light_count = 2ull,
            .emissive_tri_count = 16ull,
            .light_tree_node_count = 32ull,
            .has_ambient_occlusion = true,
            .ooc_partition_enabled = true,
            .partition_slot_count = 12u,
            .partition_page_record_count = 2'000'000ull,
            .caustics_caster_enabled = true,
            .caustics_caster_tri_count = 17'744'000ull,
            .caustics_caster_obj_count = 400ull,
        },
        bd::StageDLedgerInputs{
            .film_bytes = 2065ull * mib, // full light-pass mode (opt_light=0)
            .sppm_bytes = sppm_bytes,
            .wavefront = wf,
            .resolved_staging_bytes = 108ull * mib,
            .session_misc_bytes = 16ull * mib,
        });
    require(ledger.stage_c_caustics_caster_bytes >= 270ull * mib,
            "Replay 2 Stage C missed CausticsCasterTriangleGpu allocation");
    require(ledger.post_blas_steady_bytes() >= 3400ull * mib,
            "Replay 2 full-AOV reserve underestimated Stage C+D steady heap");

    const bd::PlannerBudgetTelemetry post_clamp_tight{
        .device_local_total_bytes = 16191ull * mib,
        .local_budget_bytes = 12618ull * mib,
        .local_usage_bytes = 7200ull * mib,
        .peak_local_budget_bytes = 15419ull * mib,
        .system_available_bytes = 40000ull * mib,
        .explicit_ooc_budget_bytes = 1536ull * mib,
    };
    const auto pressure_decision =
        bd::plan_vram_residency(post_clamp_tight, ledger, true);
    require(pressure_decision.budget.health == bd::BudgetHealth::healthy_live,
            "Post-clamp telemetry should use live_clamped budget");
    require(!pressure_decision.admit_all_candidate_blas,
            "Replay 2 full-AOV tight pressure must reject blind admit_all");
    require(pressure_decision.effective_ooc_blas_budget_bytes < 1536ull * mib &&
                !pressure_decision.explicit_budget_honored,
            "Replay 2 over-subscribed explicit budget must clamp to safe headroom");

    // Replay 2b: Partial-OOC headroom expansion when safe VRAM exceeds explicit
    // floor (preventing 1.5 GiB thrash while >4 GiB VRAM sits empty), while
    // respecting explicit opt-out and < 128 MiB synthetic test budgets.
    const auto partial_ledger = bd::build_stage_lifetime_ledger(
        5720ull * mib, 0ull, 3900ull * mib,
        bd::StageCLedgerInputs{
            .tlas_instance_count = 4000ull,
            .source_object_count = 100000ull,
            .light_count = 20ull,
            .ooc_partition_enabled = true,
            .partition_slot_count = 6u,
            .caustics_caster_enabled = true,
            .caustics_caster_tri_count = 17'744'000ull,
            .caustics_caster_obj_count = 400ull,
        },
        bd::StageDLedgerInputs{
            .film_bytes = 1600ull * mib,
            .sppm_bytes = 800ull * mib,
            .wavefront = bd::WavefrontMemoryEstimate{.frame_bytes = 1376ull,
                                                    .steady_bytes = 172ull * mib},
            .resolved_staging_bytes = 8ull * mib,
            .session_misc_bytes = 64ull * mib,
        });
    const std::uint64_t expected_reserve = partial_ledger.post_blas_steady_bytes();
    const bd::PlannerBudgetTelemetry partial_room{
        .device_local_total_bytes = 16191ull * mib,
        .local_budget_bytes = 13900ull * mib,
        .local_usage_bytes = 13900ull * mib - 256ull * mib -
                             (2600ull * mib + expected_reserve),
        .peak_local_budget_bytes = 15419ull * mib,
        .explicit_ooc_budget_bytes = 1536ull * mib,
        .allow_headroom_expansion = true,
    };
    const auto expanded = bd::plan_vram_residency(partial_room, partial_ledger, true);
    require(!expanded.admit_all_candidate_blas,
            "Replay 2b expected partial OOC when 3900 MiB > 2600 MiB headroom");
    require(expanded.effective_ooc_blas_budget_bytes == 2600ull * mib &&
                expanded.explicit_budget_honored &&
                std::string_view{expanded.policy_reason} ==
                    "live_budget_partial_expanded_to_headroom",
            "Replay 2b failed to expand partial OOC budget to safe headroom");

    auto fixed_explicit = partial_room;
    fixed_explicit.allow_headroom_expansion = false;
    const auto locked = bd::plan_vram_residency(fixed_explicit, partial_ledger, true);
    require(locked.effective_ooc_blas_budget_bytes == 1536ull * mib &&
                locked.explicit_budget_honored &&
                std::string_view{locked.policy_reason} ==
                    "live_budget_partial_explicit_honored",
            "Replay 2b expanded explicit cap despite allow_headroom_expansion=false");

    // Reducing the active film can move the full archive below the live
    // headroom. A caller opting into paging still owns the same cap.
    auto ample = fixed_explicit;
    ample.local_usage_bytes = 128ull * mib;
    const auto capped = bd::plan_vram_residency(ample, partial_ledger, true);
    require(!capped.admit_all_candidate_blas &&
                capped.effective_ooc_blas_budget_bytes == 1536ull * mib &&
                capped.explicit_budget_honored,
            "Full fit must not expand a fixed OOC budget");
    ample.allow_headroom_expansion = true;
    const auto elastic = bd::plan_vram_residency(ample, partial_ledger, true);
    require(elastic.admit_all_candidate_blas &&
                elastic.effective_ooc_blas_budget_bytes == 3900ull * mib,
            "Full fit should still expand an elastic budget");
    ample.allow_headroom_expansion = false;
    ample.explicit_ooc_budget_bytes = 3900ull * mib;
    const auto exact = bd::plan_vram_residency(ample, partial_ledger, true);
    require(exact.admit_all_candidate_blas &&
                exact.effective_ooc_blas_budget_bytes == 3900ull * mib,
            "Full fit at a fixed cap should be admitted");

    auto synthetic_64 = partial_room;
    synthetic_64.explicit_ooc_budget_bytes = 64ull * mib;
    const auto synth = bd::plan_vram_residency(synthetic_64, partial_ledger, true);
    require(synth.effective_ooc_blas_budget_bytes == 64ull * mib &&
                synth.explicit_budget_honored &&
                std::string_view{synth.policy_reason} ==
                    "synthetic_small_explicit_budget",
            "Replay 2b failed to keep < 128 MiB synthetic budget exact");
  }
}

void test_rename_invariance_and_budget_edge_cases() {
  constexpr std::uint64_t mib = 1024ull * 1024ull;

  // Rename invariance: structural metrics come purely from snapshots, never names.
  const auto scene_a = make_multi_mesh_test_scene("alpha");
  const auto scene_b = make_multi_mesh_test_scene("omega_renamed_camera");
  require(scene_a.geometries.size() == scene_b.geometries.size() &&
              scene_a.instances.size() == scene_b.instances.size() &&
              scene_a.lights.size() == scene_b.lights.size(),
          "fixture mismatch");

  const auto wf = bd::estimate_wavefront_bytes(bd::WavefrontMemoryEstimateInput{
      .enabled = true,
      .frame_capacity = 65536u,
      .spectral_enabled = false,
      .volume_enabled = false,
      .ptex_enabled = false,
      .subsurface_enabled = false,
      .caustics_active = false,
  });
  const auto ledger = bd::build_stage_lifetime_ledger(
      128ull * mib, 64ull * mib, 128ull * mib,
      bd::StageCLedgerInputs{.tlas_instance_count = 4u, .source_object_count = 4u},
      bd::StageDLedgerInputs{.film_bytes = 32ull * mib, .wavefront = wf});
  const bd::PlannerBudgetTelemetry live{
      .device_local_total_bytes = 8192ull * mib,
      .local_budget_bytes = 7500ull * mib,
      .local_usage_bytes = 512ull * mib,
      .system_available_bytes = 16384ull * mib,
  };
  const auto dec_a = bd::plan_vram_residency(live, ledger, true);
  const auto dec_b = bd::plan_vram_residency(live, ledger, true);
  require(dec_a.post_blas_reserve_bytes == dec_b.post_blas_reserve_bytes &&
              dec_a.effective_ooc_blas_budget_bytes ==
                  dec_b.effective_ooc_blas_budget_bytes &&
              dec_a.admit_all_candidate_blas == dec_b.admit_all_candidate_blas,
          "Planner decision lost invariance across identical structural footprints");

  // Missing budget -> conservative fallback.
  {
    const bd::PlannerBudgetTelemetry missing{
        .device_local_total_bytes = 8192ull * mib,
        .local_budget_bytes = std::nullopt,
        .local_usage_bytes = 1024ull * mib,
    };
    const auto d = bd::plan_vram_residency(missing, ledger, true);
    require(d.budget.health == bd::BudgetHealth::conservative_fallback,
            "Missing local_budget must trigger conservative_fallback");
  }

  // Stale telemetry -> conservative fallback even when numeric budget exists.
  {
    const bd::PlannerBudgetTelemetry stale{
        .device_local_total_bytes = 16384ull * mib,
        .local_budget_bytes = 14000ull * mib,
        .local_usage_bytes = 2000ull * mib,
        .stale = true,
    };
    const auto d = bd::plan_vram_residency(stale, ledger, true);
    require(d.budget.health == bd::BudgetHealth::conservative_fallback,
            "Stale telemetry must trigger conservative_fallback");
  }

  // Zero local budget -> zero-budget emergency.
  {
    const bd::PlannerBudgetTelemetry zero{
        .device_local_total_bytes = 16384ull * mib,
        .local_budget_bytes = 0ull,
        .local_usage_bytes = 512ull * mib,
        .explicit_ooc_budget_bytes = 1024ull * mib,
    };
    const auto d = bd::plan_vram_residency(zero, ledger, true);
    require(d.budget.health == bd::BudgetHealth::zero_budget_emergency &&
                d.effective_ooc_blas_budget_bytes == 0ull &&
                !d.admit_all_candidate_blas,
            "Zero local budget must trigger zero_budget_emergency");
  }

  // Small synthetic test budgets (< 128 MiB) must be preserved verbatim.
  {
    const bd::PlannerBudgetTelemetry synthetic{
        .device_local_total_bytes = 16384ull * mib,
        .local_budget_bytes = 15000ull * mib,
        .local_usage_bytes = 512ull * mib,
        .explicit_ooc_budget_bytes = 350ull * 1024ull,
    };
    const auto d = bd::plan_vram_residency(synthetic, ledger, true);
    require(d.effective_ooc_blas_budget_bytes == 350ull * 1024ull &&
                d.explicit_budget_honored,
            "Small synthetic OOC budget (< 128 MiB) was altered");
  }

  // Hysteresis non-oscillation across fluctuating usage near ceiling.
  {
    const bd::SteadyBudgetEstimate budget{
        .steady_local_ceiling_bytes = 12000ull * mib,
        .live_headroom_bytes = 300ull * mib,
        .safety_margin_bytes = 256ull * mib,
        .reclaim_enter_margin_bytes = 0ull,
        .reclaim_exit_margin_bytes = 256ull * mib,
        .health = bd::BudgetHealth::healthy_live,
    };
    bool active = false;
    // Usage crosses ceiling - 0 MiB = 12000 MiB -> enter trim toward 11744 MiB!
    const auto h1 = bd::trim_hysteresis_decision(12050ull * mib, 0ull, budget, active);
    require(h1.should_trim && h1.target_reclaim_bytes == 306ull * mib,
            "Hysteresis failed to enter trim above enter threshold");
    active = true;

    // Usage fluctuates inside band [11744 MiB, 12000 MiB] -> no oscillation!
    for (std::uint64_t u : {11750ull, 11900ull, 11745ull, 11999ull}) {
      const auto h = bd::trim_hysteresis_decision(u * mib, 0ull, budget, active);
      require(!h.should_trim && h.in_hysteresis_band,
              "Hysteresis oscillated inside [exit, enter] band");
    }

    // Drop below exit threshold (11744 MiB) -> exit hysteresis band!
    const auto h_exit = bd::trim_hysteresis_decision(11700ull * mib, 0ull, budget, active);
    require(!h_exit.should_trim && !h_exit.in_hysteresis_band,
            "Hysteresis failed to clear below exit threshold");
  }
}

void test_runtime_trim_parity(Device &device, std::string_view backend_name) {
  const auto scene = make_multi_mesh_test_scene("trim_parity");
  const bool is_cpu = psycles::platform::execution_policy(device).is_cpu();

  auto make_opts = [&](std::optional<std::uint32_t> init_limit) {
    b::EngineConfig opts{};
    opts.next_event_estimation = true;
    opts.scheduler = b::PathScheduler::wavefront_staged;
    opts.wavefront_frame_capacity = 4096u;
    opts.ooc_accel_cache.enabled = true;
    opts.ooc_accel_cache.storage_mode = b::OocAccelStorageMode::memory;
    opts.ooc_accel_cache.gpu_budget_bytes = 64ull * 1024ull * 1024ull;
    opts.ooc_accel_cache.initial_resident_limit = init_limit;
    opts.ooc_accel_cache.max_imports_per_step = 2u;
    return opts;
  };

  auto render_pixels = [&](b::EngineConfig opts, bool invoke_trim) {
    b::Engine backend{Device{device.impl_shared()}, std::move(opts)};
    auto comp = backend.compile_scene(scene);
    require(comp.ok(), "compile_scene failed in trim parity test");
    auto *native = dynamic_cast<b::detail::DeviceScene *>(comp.scene.get());
    require(native != nullptr && native->data() != nullptr &&
                native->data()->ooc_accel_cache != nullptr,
            "OocAccelCache was not created");

    if (invoke_trim) {
      auto &ooc = *native->data()->ooc_accel_cache;
      const auto before_stats = ooc.stats();
      require(before_stats.resident_blas_bytes > 0ull,
              "Expected resident BLAS bytes before trim");
      if (!is_cpu) {
        require(before_stats.full_residency,
                "Expected full_residency=true before GPU pre-compile trim test");
      }
      auto stream = device.create_stream();
      const auto freed = ooc.trim_to_target_bytes(
          0ull, stream, /*allow_disable_full_residency=*/true);
      const auto after_stats = ooc.stats();
      require(freed > 0ull && after_stats.evictions > 0ull &&
                  after_stats.resident_blas_bytes < before_stats.resident_blas_bytes &&
                  !after_stats.full_residency,
              "trim_to_target_bytes failed to evict BLASes or clear full_residency");
    }

    c::RenderSettings settings{
        .full_extent = {32u, 32u},
        .seed = 7u,
        .pixel_filter = c::PixelFilter::box,
        .filter_width = 1.0f};
    settings.integrator.max_bounces = 2u;
    settings.integrator.diffuse_bounces = 1u;
    settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

    auto session = backend.create_session(*comp.scene, settings);
    require(session != nullptr, "create_session failed");
    psycles::io::MemoryOutputSink sink;
    require(session->render_samples(
                {.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, sink),
            "render_samples failed");
    const auto *img = sink.find(c::PassKind::combined);
    require(img != nullptr && img->pixels.size() == 32u * 32u * 4u,
            "missing combined output");
    for (float v : img->pixels) {
      require(std::isfinite(v), "non-finite output after trim");
    }
    return img->pixels;
  };

  // Reference untrimmed render (no initial_resident_limit on GPU so full_residency=true;
  // on CPU fallback warm 4 meshes so pre-trim starts resident too).
  const auto init_limit =
      is_cpu ? std::optional<std::uint32_t>{4u} : std::nullopt;
  const auto ref_px = render_pixels(make_opts(init_limit), /*invoke_trim=*/false);
  const auto trim_px = render_pixels(make_opts(init_limit), /*invoke_trim=*/true);

  double sq_sum = 0.0;
  double max_abs = 0.0;
  for (std::size_t i = 0u; i < ref_px.size(); i += 4u) {
    for (std::size_t ch = 0u; ch < 3u; ++ch) {
      const double d = static_cast<double>(ref_px[i + ch]) -
                       static_cast<double>(trim_px[i + ch]);
      max_abs = std::max(max_abs, std::abs(d));
      sq_sum += d * d;
    }
  }
  const double rmse =
      std::sqrt(sq_sum / (static_cast<double>(ref_px.size() / 4u) * 3.0));
  std::cout << "  [trim_to_target_bytes parity " << backend_name
            << "] rmse=" << rmse << " max_abs=" << max_abs << '\n';
  require(rmse <= 1e-5 && max_abs <= 1e-4,
          "Post-trim render diverged from untrimmed reference");
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string backend_name =
        argc > 1 && argv[1] && *argv[1] ? std::string{argv[1]} : "fallback";
    test_pass_budget();
    test_environment_budget();
    test_frame_residency();
    test_tiled_frame_session();
    test_film_sampling_support();
    test_host_vt_budget();
    test_global_vt_budget();
    test_vt_budget_overrides();
    test_historical_telemetry_replay();
    test_rename_invariance_and_budget_edge_cases();

    Context ctx{argv[0]};
    auto device = ctx.create_device(backend_name);
    test_runtime_trim_parity(device, backend_name);

    std::cout << "ALL VRAM RESIDENCY PLANNER TESTS PASSED on " << backend_name
              << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
