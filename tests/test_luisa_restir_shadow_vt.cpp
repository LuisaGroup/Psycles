#include "coro_replay_checks.h"
#include "custom_integrator_replay_fixture.h"

#include "../src/render/integrators/transport/bidir/residency.h"
#include "../src/render/schedule/executor.h"
#include "../src/render/schedule/memory/render_memory.h"
#include "../src/render/schedule/memory/vt/cache.h"
#include "../src/render/world/compiled_scene.h"
#include "../src/render/world/scene_data.h"

#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/renderer.h>

#include <luisa/dsl/sugar.h>
#include <luisa/runtime/device.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace psycles::test_support::custom_replay {
namespace {

namespace b = psycles::render;
using luisa::compute::Device;
using Tint = std::array<std::uint8_t, 4>;

c::ImageDesc make_filter_image(std::string name, const Tint &tint) {
  constexpr std::uint32_t size = 512u;
  std::vector<std::uint8_t> rgba(size * size * 4u);
  for (auto p = rgba.begin(); p != rgba.end(); p += 4) {
    std::copy(tint.begin(), tint.end(), p);
  }
  return {.name = std::move(name),
          .source_format = "png",
          .color_space = c::ImageColorSpace::data,
          .alpha_type = c::ImageAlphaType::straight,
          .width = size,
          .height = size,
          .encoded_data = vt_fix::encode_png_rgba8(size, size, rgba)};
}

void add_filter(c::SceneSnapshot &scene, bool textured, std::uint32_t id,
                const char *name, float z, float extent, const Tint &tint) {
  c::ShaderGraph graph;
  const auto filter = graph.add_node(nc::transparent_bsdf, "Filter");
  if (textured) {
    const c::ImageId image{id - 1u};
    scene.images.emplace(image, make_filter_image(std::string{name} + ".png", tint));
    const auto tex = vt_fix::add_uv_image_node(graph, image);
    require(graph.connect({tex, "Color"}, filter, "Color"), "connect shadow texture");
  } else {
    require(graph.set_input(filter, "Color", c::SocketValue::color(
                {tint[0] / 255.0f, tint[1] / 255.0f, tint[2] / 255.0f})),
            "set constant shadow tint");
  }
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{filter, "Closure"});
  scene.materials.emplace(
      c::MaterialId{id},
      c::MaterialDesc{.name = name,
                      .shader = std::move(graph),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = id}});
  scene.geometries.emplace(
      c::GeometryId{id},
      make_uv_grid_mesh(0.0f, 0.0f, z, extent, extent, 2u, 2u, c::MaterialId{id}));
  scene.instances.emplace(
      c::InstanceId{id},
      c::InstanceDesc{.geometry = c::GeometryId{id},
                      .visibility_mask = c::visibility_bit(c::RayVisibility::shadow),
                      .source_metadata = c::InstanceSourceMetadata{.object_index = id - 1u}});
}

c::SceneSnapshot make_shadow_scene(bool textured) {
  auto scene = make_simple_resident_scene(true, false);
  scene.materials.at(c::MaterialId{10u}).shader =
      make_solid_background_shader({0.0f, 0.0f, 0.0f}, 0.0f);
  scene.world_sampling = c::WorldSampling::none;

  // Only shadow rays see the filters. A connection from the floor to the
  // light at z=3 uses the red/green map. A diffuse bounce off the ceiling
  // uses a distinct blue map, so the first stage cannot hide a later miss.
  add_filter(scene, textured, 2u, "direct", 1.0f, 3.0f, {32u, 200u, 0u, 255u});
  add_filter(scene, textured, 3u, "deep", 5.0f, 8.0f, {0u, 0u, 180u, 255u});
  scene.geometries.emplace(
      c::GeometryId{4u},
      make_uv_grid_mesh(0.0f, 0.0f, 6.0f, 8.0f, 8.0f, 2u, 2u, c::MaterialId{1u}, 0.0f, true));
  scene.instances.emplace(
      c::InstanceId{4u},
      c::InstanceDesc{.geometry = c::GeometryId{4u},
                      .visibility_mask = c::visibility_bit(c::RayVisibility::diffuse),
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 3u}});
  c::LightDesc point;
  point.name = "Point";
  point.type = c::LightType::point;
  point.transform.elements[14] = 3.0f;
  point.color = {1.0f, 1.0f, 1.0f};
  point.power = 100.0f;
  point.size = 0.0f;
  point.use_mis = true;
  c::ensure_source_metadata(point).shader_index = 4u;
  c::ensure_source_metadata(point).object_index = 4u;
  scene.lights.emplace(c::LightId{1u}, point);
  return scene;
}

struct ShadowResult {
  RenderedPixels pixels;
  bool replay_ok{true};
};

c::RenderSettings shadow_settings() {
  auto settings = make_render_settings("restir_pt", 2u, false, false);
  settings.integrator.integrator_config.restir_temporal_reuse = false;
  settings.integrator.integrator_config.restir_spatial_rounds = 0u;
  return settings;
}

b::EngineConfig shadow_options(std::uint64_t budget) {
  return {.next_event_estimation = true,
          .scheduler = b::PathScheduler::wavefront_staged,
          .wavefront_frame_capacity = 1024u,
          .virtual_texture_cache = {.enabled = budget != 0u,
                                    .gpu_cache_budget_bytes = budget,
                                    .physical_tile_size = 64u,
                                    .enable_preflight = false}};
}

ShadowResult render_shadow(Device &device, const c::SceneSnapshot &scene,
                           std::uint64_t budget, std::string_view label,
                           const c::RenderSettings &settings = shadow_settings()) {
  constexpr std::uint32_t spp = 4u;
  b::Engine engine{Device{device.impl_shared()}, shadow_options(budget)};
  const auto compiled = engine.compile_scene(scene, settings);
  require(compiled.ok(), "compile shadow scene");
  auto session = engine.create_session(*compiled.scene, settings);
  require(session != nullptr, "create shadow session");
  psycles::io::MemoryOutputSink sink;
  require(session->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
          "render shadow samples");
  ShadowResult result{audit_sink_and_extract(sink, spp, label)};
  const auto *world = dynamic_cast<const b::detail::DeviceScene *>(compiled.scene.get());
  require(world && world->data()->has_transparent_shadow_materials,
          "fixture must trace transparent shadows");
  if (budget != 0u) {
    const auto &cache = world->data()->virtual_texture_cache;
    require(cache && cache->has_virtual_images(), "shadow image must be virtual");
    const auto stats = cache->stats();
    std::cout << label << " eager=" << cache->eager_fallback_active()
              << " pages=" << stats.unique_pages_loaded << " faults=" << stats.fault_frames_total
              << '\n';
    if (!psycles::platform::execution_policy(device).is_scalar_cpu()) {
      result.replay_ok = !cache->eager_fallback_active() && stats.unique_pages_loaded > 0u &&
                         stats.fault_frames_total > 0u;
    }
  }
  return result;
}

// Camera rays see a neutral receiver. Only shadow rays can hit the sheet.
// Moving the same transmission into both lights gives an independent oracle
// for the direct segment, including when a reservoir changes source pixel.
constexpr Tint kFilterTint{51u, 170u, 85u, 255u};

c::SceneSnapshot make_reuse_scene(bool lambert, bool sheet, bool textured) {
  auto scene = make_simple_resident_scene(lambert, false);
  scene.materials.at(c::MaterialId{10u}).shader =
      make_solid_background_shader({0.0f, 0.0f, 0.0f}, 0.0f);
  scene.world_sampling = c::WorldSampling::none;
  add_filter(scene, textured, 2u, "shadow sheet", sheet ? 1.0f : 5.0f, 4.0f, kFilterTint);
  for (std::uint32_t i = 0u; i < 2u; ++i) {
    c::LightDesc point;
    point.name = i == 0u ? "left" : "right";
    point.type = c::LightType::point;
    point.transform.elements[12] = i == 0u ? -1.1f : 1.4f;
    point.transform.elements[13] = i == 0u ? -0.6f : 0.7f;
    point.transform.elements[14] = i == 0u ? 2.2f : 2.7f;
    point.color = {1.0f, 1.0f, 1.0f};
    if (!sheet) {
      point.color = {kFilterTint[0] / 255.0f, kFilterTint[1] / 255.0f,
                     kFilterTint[2] / 255.0f};
    }
    point.power = i == 0u ? 70.0f : 95.0f;
    point.size = 0.0f;
    point.use_mis = true;
    c::ensure_source_metadata(point).shader_index = 3u + i;
    c::ensure_source_metadata(point).object_index = 2u + i;
    scene.lights.emplace(c::LightId{i + 1u}, point);
  }
  return scene;
}

void check_reuse_filters(Device &device) {
  for (bool lambert : {true, false}) {
    std::array<RenderedPixels, 4u> references;
    for (std::uint32_t mask = 0u; mask < 4u; ++mask) {
      auto settings = shadow_settings();
      settings.integrator.max_bounces = 1u;
      settings.integrator.maximum_bounces_include_direct = true;
      auto &integrator = settings.integrator.integrator_config;
      integrator.restir_temporal_reuse = (mask & 1u) != 0u;
      integrator.restir_spatial_rounds = (mask & 2u) != 0u ? 1u : 0u;
      integrator.restir_roughness_threshold = 0.05f;
      const std::string name = std::string{lambert ? "lambert" : "glossy"} +
                               "_reuse_" + std::to_string(mask);
      const auto control = render_shadow(
          device, make_reuse_scene(lambert, false, false), 0u, name + "_source", settings);
      const auto fixture = make_reuse_scene(lambert, true, true);
      const auto eager = render_shadow(device, fixture, 0u, name + "_eager", settings);
      const auto cold = render_shadow(device, fixture, 256u << 10u, name + "_cold", settings);
      const auto diff = compare_rendered_pixels(control.pixels, eager.pixels, name);
      const auto vt = compare_rendered_pixels(eager.pixels, cold.pixels, name);
      std::cout << "FILTER " << name << " max=" << diff.max_rgb_abs_diff
                << " mixed=" << diff.mixed_tol_outliers << " vt=" << vt.max_rgb_abs_diff
                << " vt_mixed=" << vt.mixed_tol_outliers << " replay=" << cold.replay_ok
                << " alpha=" << diff.max_alpha_abs_diff << " ref=" << diff.ref_val
                << " got=" << diff.test_val << '\n';
      require(control.pixels.opaque_alpha_pixels == 32u * 32u &&
                  diff.max_alpha_abs_diff == 0.0f && diff.mixed_tol_outliers == 0u,
              name + " reconnected light must see the destination filter exactly once");
      require(cold.replay_ok && vt.mixed_tol_outliers == 0u && vt.max_alpha_abs_diff == 0.0f,
              name + " cold transparent reconnection differs from resident evaluation");
      // A disabled reuse pass would also match the independent filtered lights.
      // Require every enabled pass to affect this deterministic two-light scene.
      for (const auto bit : {1u, 2u}) {
        if ((mask & bit) != 0u) {
          const auto changed = compare_rendered_pixels(references[mask ^ bit], control.pixels, name);
          require(changed.mixed_tol_outliers > 0u,
                  name + (bit == 1u ? " temporal reuse inactive" : " spatial reuse inactive"));
        }
      }
      references[mask] = control.pixels;
    }
  }
}

// Use a separate cache so this probe cannot warm the image comparison above.
// All even lanes fault on the same filter page, with one lane in the last block.
void check_shadow_page_replay(Device &device, const c::SceneSnapshot &scene) {
  using namespace luisa::compute;
  namespace bd = psycles::render::detail;
  const auto options = shadow_options(64u << 20u);
  b::Engine engine{Device{device.impl_shared()}, options};
  const auto compiled = engine.compile_scene(scene, shadow_settings());
  require(compiled.ok(), "compile cold filter page");
  const auto *world = dynamic_cast<const bd::DeviceScene *>(compiled.scene.get());
  require(world != nullptr, "missing shadow world");
  const auto cache = world->data()->virtual_texture_cache;
  require(cache && cache->has_virtual_images(), "missing virtual filter image");
  constexpr luisa::uint lanes = 65u;
  const bd::PathKernelExecutorConfig execution{
      .scheduler = options.scheduler, .render_pixel_count = lanes,
      .wavefront_frame_capacity = options.wavefront_frame_capacity};
  bd::bidir::ResidencyProgram1D<Buffer<luisa::uint>, luisa::uint> program;
  program.compile(world->data(), execution, bd::bidir::ResidencyDomain::shading_only,
                  "shadow_page_replay", 64u, [cache](bd::scheduler::ReplayStages replay) {
    return [cache, replay](BufferUInt dst, UInt page) noexcept {
      const UInt lane = dispatch_x();
      UInt value = 9u + lane * 7u;
      if (replay.textures) {
        $if ((lane & 1u) == 0u) {
          $if (!cache->is_resident(page)) { bd::scheduler::wait_texture(page); };
          $if (!cache->is_resident(page)) { value = 0u; };
        };
      }
      dst.write(lane, value);
    };
  }, options.wavefront_frame_capacity);
  const bool scalar = psycles::platform::execution_policy(device).is_scalar_cpu();
  const auto usage = program.device_memory_usage();
  require(program.uses_cut_runtime() == !scalar &&
              (scalar ? usage.peak_bytes() == 0u
                      : usage.frame_bytes > 0u && usage.other_resident_bytes > 0u),
          "wrong residency program memory for filter page");
  auto stream = device.create_stream();
  auto output = device.create_buffer<luisa::uint>(lanes);
  for (bool warm : {false, true}) {
    std::array<luisa::uint, lanes> values{};
    stream << output.copy_from(values.data()) << synchronize();
    program.dispatch(stream, lanes, output, 0u);
    stream << output.copy_to(values.data()) << synchronize();
    for (luisa::uint lane = 0u; lane < lanes; ++lane) {
      require(values[lane] == 9u + lane * 7u, "missing page or lost payload on resume");
    }
    require(usage == program.device_memory_usage(), "VT loads changed scheduler memory");
    if (!scalar) {
      const auto stats = program.last_dispatch_stats();
      const auto vt = cache->stats();
      constexpr auto misses = (lanes + 1u) / 2u;
      const auto expected = warm ? 0u : misses;
      std::cout << "shadow page warm=" << warm << " spills=" << stats.cut_spills
                << " resumes=" << stats.resumed_count << " pages=" << vt.unique_pages_loaded
                << " faults=" << vt.fault_frames_total << '\n';
      require(stats.entry_dispatched == lanes && stats.cut_spills == expected &&
                  stats.extension_count == expected && stats.resumed_count == expected &&
                  vt.unique_pages_loaded == 1u && vt.fault_frames_total == misses,
              "only cold filter lanes should spill and resume once");
    }
  }
}

bool matches(const RenderedPixels &reference, const ShadowResult &result, std::string_view label) {
  const auto diff = compare_rendered_pixels(reference, result.pixels, label);
  std::cout << label << " max RGB error=" << diff.max_rgb_abs_diff << " at (" << diff.max_rgb_x
            << ", " << diff.max_rgb_y << ") expected=" << diff.ref_val << " got=" << diff.test_val
            << " max alpha error=" << diff.max_alpha_abs_diff << '\n';
  return result.replay_ok && diff.max_rgb_abs_diff <= 1.0e-6f && diff.max_alpha_abs_diff == 0.0f;
}

void check_shadow_plan(Device &device) {
  constexpr std::uint32_t capacity = 1024u;
  constexpr std::uint64_t frame_bytes = 1024u;
  const c::IntegratorConfig config{.plugin_name = "restir_pt", .restir_temporal_reuse = false};
  const b::RenderMemoryRequest memory{
      device, config, capacity, b::PathScheduler::wavefront_staged, 4u, 2u, false};
  auto planned = [&](bool transparent, bool geometry) {
    return b::detail::planned_auxiliary_coro_frame_bytes({
        .memory = memory,
        .primary_frame_capacity = capacity,
        .frame_bytes = frame_bytes,
        .replay = {.textures = true, .geometry = geometry},
        .has_non_lambertian = false,
        .has_transparent_surfaces = transparent});
  };
  // Two candidate and two reuse visibility passes may hit a transparent
  // texture. Geometry replay already accounts for all four frame pools.
  const auto pool = psycles::platform::execution_policy(device).is_scalar_cpu()
                        ? 0ull : capacity * frame_bytes;
  const auto opaque = planned(false, false);
  const auto filter = planned(true, false);
  std::cout << "VT auxiliary bytes opaque=" << opaque << " transparent=" << filter << '\n';
  require(opaque == pool && filter == 5u * pool,
          "VT-only planning must include transparent candidate and reuse visibility");
  require(planned(false, true) == 6u * pool && planned(true, true) == 6u * pool,
          "geometry and VT must not double count shadow pools");
}

} // namespace

void test_restir_reuse_vt(Device &device) {
  check_reuse_filters(device);
}

void test_restir_shadow_vt(Device &device) {
  // Comparing two cache budgets alone would accept the same missing-page color twice.
  const auto reference = render_shadow(device, make_shadow_scene(false), 0u, "constant");
  require(reference.pixels.opaque_alpha_pixels == 32u * 32u, "shadow sheet changed camera alpha");
  const auto &rgba = reference.pixels.rgba;
  std::size_t indirect_pixels = 0u;
  for (std::size_t i = 0; i < rgba.size(); i += 4u) {
    require(rgba[i + 1u] > rgba[i] && rgba[i] > 0.0f, "direct shadow tint missing");
    indirect_pixels += rgba[i + 2u] > 1.0e-6f;
  }
  std::cout << "Pixels with a deep shadow contribution=" << indirect_pixels << '\n';
  require(indirect_pixels > reference.pixels.counts.size() / 2u,
          "expected blue light from the diffuse bounce");
  const auto scene = make_shadow_scene(true);
  const auto eager = render_shadow(device, scene, 0u, "eager");
  bool ok = matches(reference.pixels, eager, "eager");
  ok &= matches(eager.pixels, render_shadow(device, scene, 64u << 20u, "64 MiB"), "64 MiB");
  ok &= matches(eager.pixels, render_shadow(device, scene, 256u << 10u, "256 KiB"), "256 KiB");
  check_shadow_plan(device);
  require(ok, "ReSTIR shadow VT must load and replay the filter and match eager transmission");
  check_shadow_page_replay(device, scene);
}

} // namespace psycles::test_support::custom_replay
