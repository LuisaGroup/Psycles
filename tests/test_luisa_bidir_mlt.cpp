#include "../src/render/integrators/bdpt/buffers.h"
#include "../src/render/integrators/mmlt/state.h"
#include "../src/render/integrators/pssmlt/state.h"
#include "../src/render/integrators/veach_mlt/buffers.h"
#include "../src/render/schedule/memory/render_memory.h"
#include <psycles/platform/device_execution.h>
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
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::luisa_backend;
namespace c = psycles::contract;
using namespace luisa::compute;

[[nodiscard]] c::ShaderGraph diffuse_graph(psycles::Vec3f color) {
  c::ShaderGraph graph;
  const auto bsdf =
      graph.add_node(psycles::compiler::node_type::diffuse_bsdf, "diff");
  static_cast<void>(graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bsdf, "Roughness", c::SocketValue::floating(0.0f)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph glass_graph(psycles::Vec3f color, float ior, float roughness) {
  c::ShaderGraph graph;
  const auto bsdf =
      graph.add_node(psycles::compiler::node_type::glass_bsdf, "glass");
  static_cast<void>(graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bsdf, "IOR", c::SocketValue::floating(ior)));
  static_cast<void>(graph.set_input(bsdf, "Roughness", c::SocketValue::floating(roughness)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph emission_graph(psycles::Vec3f color, float strength) {
  c::ShaderGraph graph;
  const auto em =
      graph.add_node(psycles::compiler::node_type::emission, "em");
  static_cast<void>(graph.set_input(em, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(em, "Strength", c::SocketValue::floating(strength)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{em, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph background_graph(psycles::Vec3f color, float strength) {
  c::ShaderGraph graph;
  const auto bg =
      graph.add_node(psycles::compiler::node_type::background, "bg");
  static_cast<void>(graph.set_input(bg, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bg, "Strength", c::SocketValue::floating(strength)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bg, "Closure"});
  return graph;
}

[[nodiscard]] c::TriangleMeshDesc make_quad(
    std::array<psycles::Vec3f, 4> verts, c::MaterialId mat_id) {
  c::TriangleMeshDesc mesh;
  mesh.positions.assign(verts.begin(), verts.end());
  mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots = {0u, 0u};
  return mesh;
}

[[nodiscard]] c::TriangleMeshDesc make_uv_sphere(
    psycles::Vec3f center, float radius, std::uint32_t rings,
    std::uint32_t sectors, c::MaterialId mat_id) {
  constexpr float kPi = 3.14159265358979323846f;
  c::TriangleMeshDesc mesh;
  mesh.material_slots = {mat_id};
  for (std::uint32_t r = 0u; r <= rings; ++r) {
    const float v = static_cast<float>(r) / static_cast<float>(rings);
    const float theta = v * kPi;
    const float st = std::sin(theta);
    const float ct = std::cos(theta);
    for (std::uint32_t s = 0u; s <= sectors; ++s) {
      const float u = static_cast<float>(s) / static_cast<float>(sectors);
      const float phi = u * 2.0f * kPi;
      const float nx = st * std::cos(phi);
      const float ny = st * std::sin(phi);
      const float nz = ct;
      mesh.positions.push_back({center.x + radius * nx,
                                center.y + radius * ny,
                                center.z + radius * nz});
      mesh.normals.domain = c::MeshAttributeDomain::point;
      mesh.normals.values.push_back({nx, ny, nz});
    }
  }
  const std::uint32_t stride = sectors + 1u;
  for (std::uint32_t r = 0u; r < rings; ++r) {
    for (std::uint32_t s = 0u; s < sectors; ++s) {
      const std::uint32_t i0 = r * stride + s;
      const std::uint32_t i1 = i0 + 1u;
      const std::uint32_t i2 = i0 + stride;
      const std::uint32_t i3 = i2 + 1u;
      if (r != 0u) {
        mesh.triangles.push_back({i0, i2, i1});
        mesh.triangle_material_slots.push_back(0u);
        mesh.triangle_smooth.push_back(1u);
      }
      if (r + 1u != rings) {
        mesh.triangles.push_back({i1, i2, i3});
        mesh.triangle_material_slots.push_back(0u);
        mesh.triangle_smooth.push_back(1u);
      }
    }
  }
  return mesh;
}

[[nodiscard]] c::SceneSnapshot make_cornell_box(bool with_glass_sphere) {
  c::SceneSnapshot scene;

  scene.materials.emplace(c::MaterialId{10u},
                          c::MaterialDesc{.name = "World",
                                          .shader = background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  scene.materials.emplace(c::MaterialId{1u},
                          c::MaterialDesc{.name = "White",
                                          .shader = diffuse_graph({0.73f, 0.73f, 0.73f}),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 1u}});
  scene.materials.emplace(c::MaterialId{2u},
                          c::MaterialDesc{.name = "Red",
                                          .shader = diffuse_graph({0.65f, 0.05f, 0.05f}),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 2u}});
  scene.materials.emplace(c::MaterialId{3u},
                          c::MaterialDesc{.name = "Green",
                                          .shader = diffuse_graph({0.12f, 0.45f, 0.15f}),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 3u}});
  scene.materials.emplace(c::MaterialId{4u},
                          c::MaterialDesc{.name = "Light",
                                          .shader = emission_graph({1.0f, 0.92f, 0.80f},
                                                                   with_glass_sphere ? 28.0f : 14.0f),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 4u}});
  scene.materials.emplace(c::MaterialId{5u},
                          c::MaterialDesc{.name = "Glass",
                                          .shader = glass_graph({0.98f, 0.99f, 1.0f}, 1.5f, 0.0f),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 5u}});

  std::uint32_t gid = 1u;
  auto add_quad = [&](std::array<psycles::Vec3f, 4> pts, c::MaterialId mat) {
    scene.geometries.emplace(c::GeometryId{gid}, make_quad(pts, mat));
    scene.instances.emplace(c::InstanceId{gid},
                            c::InstanceDesc{.geometry = c::GeometryId{gid},
                                            .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = gid - 1u}});
    ++gid;
  };

  // Floor (y = 0)
  add_quad({{{-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 1.0f}}}, c::MaterialId{1u});
  // Ceiling (y = 2)
  add_quad({{{-1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}}}, c::MaterialId{1u});
  // Back wall (z = -1)
  add_quad({{{-1.0f, 0.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 0.0f, -1.0f}}}, c::MaterialId{1u});
  // Left wall (x = -1, Red)
  add_quad({{{-1.0f, 0.0f, 1.0f}, {-1.0f, 2.0f, 1.0f}, {-1.0f, 2.0f, -1.0f}, {-1.0f, 0.0f, -1.0f}}}, c::MaterialId{2u});
  // Right wall (x = +1, Green)
  add_quad({{{1.0f, 0.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 0.0f, 1.0f}}}, c::MaterialId{3u});
  // Ceiling emissive quad (y = 1.99)
  const float ls = with_glass_sphere ? 0.30f : 0.45f;
  add_quad({{{-ls, 1.99f, -ls}, {ls, 1.99f, -ls}, {ls, 1.99f, ls}, {-ls, 1.99f, ls}}}, c::MaterialId{4u});

  if (with_glass_sphere) {
    scene.geometries.emplace(
        c::GeometryId{gid},
        make_uv_sphere({0.0f, 0.50f, -0.1f}, 0.46f, 20u, 32u, c::MaterialId{5u}));
    scene.instances.emplace(
        c::InstanceId{gid},
        c::InstanceDesc{.geometry = c::GeometryId{gid},
                        .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = gid - 1u}});
    ++gid;
  } else {
    // Simple diffuse block in center
    add_quad({{{-0.35f, 0.0f, 0.25f}, {0.35f, 0.0f, 0.25f}, {0.35f, 0.7f, 0.25f}, {-0.35f, 0.7f, 0.25f}}}, c::MaterialId{1u});
    add_quad({{{-0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, -0.35f}, {-0.35f, 0.7f, -0.35f}}}, c::MaterialId{1u});
    add_quad({{{-0.35f, 0.0f, -0.35f}, {-0.35f, 0.7f, -0.35f}, {-0.35f, 0.7f, 0.25f}, {-0.35f, 0.0f, 0.25f}}}, c::MaterialId{1u});
    add_quad({{{0.35f, 0.0f, 0.25f}, {0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, -0.35f}, {0.35f, 0.0f, -0.35f}}}, c::MaterialId{1u});
  }

  // Camera at (0, 1, 3.6) looking toward (0, 1, 0) (Blender/Cycles looks along local -Z)
  psycles::Mat4f cam_tfm;
  cam_tfm.elements[12] = 0.0f;
  cam_tfm.elements[13] = 1.0f;
  cam_tfm.elements[14] = 3.6f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = cam_tfm,
                    .field_of_view = 0.68f,
                    .horizontal_field_of_view = 0.68f,
                    .near_clip = 0.01f,
                    .far_clip = 100.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

void write_ppm(const std::string &path,
               const std::vector<float> &rgba,
               std::uint32_t width,
               std::uint32_t height) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    return;
  }
  out << "P6\n" << width << " " << height << "\n255\n";
  for (std::size_t i = 0u; i < static_cast<std::size_t>(width) * height; ++i) {
    unsigned char rgb[3];
    for (int ch = 0; ch < 3; ++ch) {
      float v = std::max(0.0f, rgba[i * 4u + ch]);
      v = v / (1.0f + v); // Reinhard
      v = std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / 2.2f);
      rgb[ch] = static_cast<unsigned char>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
    }
    out.write(reinterpret_cast<const char *>(rgb), 3);
  }
}

[[nodiscard]] bool render_with(
    Device &device,
    const c::CompiledScene &compiled,
    const c::IntegratorConfig &int_cfg,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t spp,
    std::uint32_t max_bounces,
    std::vector<float> &out_pixels) {
  b::LuisaPathTracerBackend renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::LuisaPathScheduler::megakernel,
       .wavefront_frame_capacity = 4096u}};
  c::RenderSettings settings{.full_extent = {width, height},
                             .seed = 42u,
                             .pixel_filter = c::PixelFilter::box,
                             .filter_width = 1.0f};
  settings.integrator.integrator_config = int_cfg;
  settings.integrator.caustics_method = c::CausticsMethod::none;
  settings.integrator.max_bounces = max_bounces;
  settings.integrator.diffuse_bounces = max_bounces;
  settings.integrator.glossy_bounces = max_bounces;
  settings.integrator.transmission_bounces = max_bounces;
  settings.integrator.direct_light_sampling =
      c::DirectLightSampling::multiple_importance_sampling;
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

  auto session = renderer.create_session(compiled, settings);
  if (!session) {
    return false;
  }
  psycles::io::MemoryOutputSink output;
  if (!session->render_samples(
          {.first = 0u, .count = spp, .offset = 0u, .total = spp}, output)) {
    return false;
  }
  const auto tile = output.find(c::PassKind::combined);
  if (!tile || tile->pixels.size() != static_cast<std::size_t>(width) * height * 4u) {
    return false;
  }
  for (float v : tile->pixels) {
    if (!std::isfinite(v)) {
      return false;
    }
  }
  out_pixels = tile->pixels;
  return true;
}

[[nodiscard]] std::array<double, 3> mean_rgb_region(
    const std::vector<float> &rgba,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t y0,
    std::uint32_t y1,
    std::uint32_t x0,
    std::uint32_t x1) {
  std::array<double, 3> sum{0.0, 0.0, 0.0};
  std::size_t count = 0u;
  const std::uint32_t ey = std::min(y1, height);
  const std::uint32_t ex = std::min(x1, width);
  for (std::uint32_t y = y0; y < ey; ++y) {
    for (std::uint32_t x = x0; x < ex; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * width + x;
      sum[0] += rgba[i * 4u + 0u];
      sum[1] += rgba[i * 4u + 1u];
      sum[2] += rgba[i * 4u + 2u];
      ++count;
    }
  }
  const double inv = count > 0u ? 1.0 / static_cast<double>(count) : 0.0;
  return {sum[0] * inv, sum[1] * inv, sum[2] * inv};
}

[[nodiscard]] std::array<double, 3> mean_rgb(const std::vector<float> &rgba) {
  std::array<double, 3> sum{0.0, 0.0, 0.0};
  const std::size_t n = rgba.size() / 4u;
  for (std::size_t i = 0u; i < n; ++i) {
    sum[0] += rgba[i * 4u + 0u];
    sum[1] += rgba[i * 4u + 1u];
    sum[2] += rgba[i * 4u + 2u];
  }
  const double inv = n > 0u ? 1.0 / static_cast<double>(n) : 0.0;
  return {sum[0] * inv, sum[1] * inv, sum[2] * inv};
}

[[nodiscard]] double lum(const std::array<double, 3> &rgb) {
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}

[[nodiscard]] double rel_err(double a, double ref) {
  return std::abs(a - ref) / std::max(std::abs(ref), 1.0e-6);
}

bool check_veach_storage(Device &device) {
  namespace impl = b::detail;
  namespace veach = impl::veach_mlt;
  using Scheduler = b::LuisaPathScheduler;
  c::IntegratorConfig cfg{.kind = c::IntegratorKind::veach_mlt};
  const b::RenderMemoryRequest defaults{device, cfg, 5000u, Scheduler::wavefront_staged};
  const auto max_batch = veach::Shape::for_render(defaults);
  if (max_batch.batch.bootstrap != 131072u ||
      max_batch.batch.chains != (max_batch.scalar ? 4096u : 5000u)) { return false; }

  cfg.mlt_bootstrap_samples = 19u;
  cfg.mlt_num_chains = 17u;
  const b::RenderMemoryRequest direct{device, cfg, 13u, Scheduler::wavefront_staged, 1u, 1u};
  const b::RenderMemoryRequest indirect{device, cfg, 13u, Scheduler::wavefront_staged, 2u, 4u};
  const auto small = veach::Shape::for_render(direct);
  const auto large = veach::Shape::for_render(indirect);
  const auto film_bytes = 13u * 3u * sizeof(float);
  veach::Buffers storage;
  if (impl::plan_integrator_memory(direct).peak() != film_bytes ||
      impl::uses_wavefront_frames(direct) == small.scalar ||
      impl::uses_wavefront_frames(indirect) == large.scalar ||
      impl::uses_wavefront_frames({device, cfg, 13u, Scheduler::wavefront, 2u, 4u})) {
    return false;
  }
  storage.reserve(device, small, true);
  if (storage.boot_verts || storage.chain_verts || storage.mut_counts) { return false; }
  const auto grow = storage.plan(large);
  if (!grow.additional || grow.current != film_bytes ||
      grow.peak() != impl::plan_integrator_memory(indirect).peak()) { return false; }
  storage.reserve(device, large, true);
  const auto shrink = storage.plan(small);
  if (shrink.current != grow.retained || shrink.additional || shrink.retained != grow.retained ||
      bool(storage.mut_counts) == large.scalar || storage.bidir_cam.size() != 17u * 6u ||
      storage.chain_verts.size() != 2u * 17u * impl::bidir::kVeachMaxVerts) { return false; }
  return true;
}

template<typename Storage>
bool check_mlt_storage(Device &device, c::IntegratorKind kind) {
  namespace impl = b::detail;
  using Scheduler = b::LuisaPathScheduler;
  const c::IntegratorConfig cfg{.kind = kind, .mlt_bootstrap_samples = 19u, .mlt_num_chains = 37u};
  const auto make_batch = [&](unsigned samples, unsigned bounces = 4u) {
    return impl::mlt::Batch::for_render(cfg, impl::execution_policy(device).is_scalar_cpu(),
                                        13u, samples, bounces);
  };
  const auto first = make_batch(1u);
  const auto progressive = make_batch(0u);
  const auto deeper = make_batch(3u, 7u);
  constexpr auto explicit_per_lane = 2u * sizeof(luisa::uint) +
      sizeof(impl::bidir::WfTraceRayGpu) + sizeof(impl::bidir::WfTraceHitGpu);
  const auto queue_bytes = 19u * explicit_per_lane +
      (Storage::paired ? 0u : 4u * sizeof(luisa::uint) + 19u * sizeof(impl::bidir::WfShadowItemGpu));
  const auto explicit_plan = Storage{}.plan(first, true);
  const auto local_plan = Storage{}.plan(first, false);
  if (!local_plan.additional || explicit_plan.additional != local_plan.additional + queue_bytes ||
      first.chains != 13u || progressive.chains != 37u) { return false; }
  const auto planned = impl::plan_integrator_memory({device, cfg, 13u, Scheduler::wavefront, 0u, 4u});
  if (planned.peak() != Storage{}.plan(progressive, true).peak()) { return false; }
  const bool scalar = impl::execution_policy(device).is_scalar_cpu();
  for (auto schedule : {Scheduler::wavefront, Scheduler::megakernel, Scheduler::wavefront_staged}) {
    const b::RenderMemoryRequest request{device, cfg, 13u, schedule, 1u, 4u};
    const auto expected = schedule == Scheduler::wavefront ? explicit_plan : local_plan;
    if (impl::plan_integrator_memory(request).peak() != expected.peak() ||
        impl::uses_wavefront_frames(request) != (!scalar && schedule == Scheduler::wavefront_staged)) {
      return false;
    }
  }
  for (const bool queues : {true, false}) {
    Storage storage;
    const auto cold = storage.plan(first, queues);
    storage.reserve(device, first, queues, true);
    const auto larger = storage.plan(deeper, queues);
    if (larger.current != cold.retained || !larger.additional ||
        larger.peak() != cold.retained + larger.additional ||
        bool(storage.closest.trace_rays) != queues ||
        bool(storage.shadow_items) != (queues || Storage::paired)) { return false; }
    storage.reserve(device, deeper, queues, true);
    const auto smaller = storage.plan(first, queues);
    if (smaller.current != larger.retained || smaller.additional ||
        smaller.retained != larger.retained) { return false; }
  }
  return true;
}

bool check_bdpt_storage(Device &device) {
  namespace impl = b::detail;
  using namespace impl::bdpt;
  using Scheduler = b::LuisaPathScheduler;
  const c::IntegratorConfig cfg{.kind = c::IntegratorKind::bdpt};
  const bool scalar = impl::execution_policy(device).is_scalar_cpu();
  constexpr auto lane_bytes = 2u * sizeof(luisa::uint) +
      sizeof(impl::bidir::WfTraceRayGpu) + sizeof(impl::bidir::WfTraceHitGpu);
  const auto layout = [](Execution mode) {
    return Shape::for_render(mode, 13u, 3u, 4u);
  };
  Buffers queued, staged, cpu;
  const auto q = queued.plan(layout(Execution::queued));
  const auto s = staged.plan(layout(Execution::staged));
  const auto host = cpu.plan(layout(Execution::scalar));
  if (q.additional != s.additional + 39u * lane_bytes ||
      host.additional != 13u * 3u * sizeof(float) ||
      impl::uses_wavefront_frames({device, cfg, 0u, Scheduler::wavefront_staged}) == scalar ||
      impl::uses_wavefront_frames({device, cfg, 0u, Scheduler::wavefront})) {
    return false;
  }
  for (auto schedule : {Scheduler::wavefront, Scheduler::wavefront_staged}) {
    const auto expected = scalar ? host : schedule == Scheduler::wavefront ? q : s;
    const auto cold = impl::plan_integrator_memory({device, cfg, 13u, schedule, 3u, 4u});
    if (cold.peak() != expected.peak()) { return false; }
  }
  for (auto mode : {Execution::scalar, Execution::queued, Execution::staged}) {
    Buffers storage;
    const auto initial = layout(mode);
    const auto cold = storage.plan(initial);
    storage.reserve(device, initial);
    const auto smaller = storage.plan(Shape::for_render(mode, 12u, 1u, 2u));
    if (smaller.current != cold.retained || smaller.additional != 0u ||
        bool(storage.closest.trace_rays) != (mode == Execution::queued)) {
      return false;
    }
    const auto deep = Shape::for_render(mode, 13u, 3u, 7u);
    const auto grow = storage.plan(deep);
    const auto replacement = mode == Execution::scalar ? 0u :
        2u * 39u * deep.max_vertices() * sizeof(impl::bidir::BidirVertexGpu);
    if (grow.additional != replacement || grow.peak() != cold.retained + replacement) {
      return false;
    }
    storage.reserve(device, deep);
    const auto after = storage.plan(deep);
    if (after.current != grow.retained || after.additional) { return false; }
  }
  std::cout << "[PASS] BDPT storage and growth, explicit queue bytes per lane=" << lane_bytes << '\n';
  return true;
}

bool check_subpaths(Device &device, const c::CompiledScene &scene, unsigned seed,
                    c::PixelWindow window, c::IntegratorKind kind, std::string_view label, unsigned bounces = 4u) {
  using Scheduler = b::LuisaPathScheduler;
  constexpr unsigned width = 27u, height = 21u, spp = 3u;
  c::RenderSettings settings{.full_extent = {width, height}, .window = window, .seed = seed};
  auto &cfg = settings.integrator.integrator_config;
  cfg.kind = kind;
  // Deliberately use different bootstrap, chain and frame counts. Every
  // chain must replay the chosen primary samples at its own logical ID.
  cfg.mlt_bootstrap_samples = 521u;
  cfg.mlt_num_chains = 257u;
  settings.integrator.caustics_method = c::CausticsMethod::none;
  settings.integrator.max_bounces = bounces;
  settings.integrator.direct_light_sampling = c::DirectLightSampling::multiple_importance_sampling;
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u},
                     {.kind = c::PassKind::sample_count, .channels = 1u}};
  std::vector<float> reference;
  std::vector<Scheduler> modes{Scheduler::wavefront, Scheduler::wavefront_staged};
  if ((kind == c::IntegratorKind::mmlt || kind == c::IntegratorKind::pssmlt) &&
      !b::detail::execution_policy(device).is_scalar_cpu()) {
    modes.push_back(Scheduler::megakernel);
  }
  for (auto schedule : modes) {
    const auto mode = b::luisa_path_scheduler_name(schedule);
    // Force refills and an incomplete final block. Keep the sample and
    // logical lane indices identical across the two schedule choices.
    b::LuisaPathTracerBackend renderer{
        Device{device.impl_shared()},
        {.next_event_estimation = true, .scheduler = schedule,
         .wavefront_frame_capacity = 128u, .wavefront_tail_megakernel_threshold = 0u}};
    auto session = renderer.create_session(scene, settings);
    psycles::io::MemoryOutputSink output;
    if (!session || !session->render_samples(
            {.first = 5u, .count = spp, .offset = 0u, .total = 8u}, output) || output.cancelled()) {
      return false;
    }
    const auto *image = output.find(c::PassKind::combined);
    const auto *counts = output.find(c::PassKind::sample_count);
    if (!image || !counts || image->pixels.size() != width * height * 4u ||
        counts->pixels.size() != width * height) {
      return false;
    }
    float maximum = 0.f;
    unsigned signal = 0u;
    double signed_sum = 0.;
    for (unsigned i = 0u; i < width * height; ++i) {
      const auto x = i % width, y = i / width;
      const bool inside = x >= window.x && y >= window.y &&
                          x < window.x + window.width && y < window.y + window.height;
      if (counts->pixels[i] != (inside ? float(spp) : 0.f)) { return false; }
      for (unsigned ch = 0u; ch < 4u; ++ch) {
        const auto k = 4u * i + ch;
        const auto sample = image->pixels[k];
        if (!std::isfinite(sample) || (!inside && sample != 0.f)) { return false; }
        if (ch < 3u && sample > 0.f) { ++signal; }
        if (reference.empty()) { continue; }
        const float delta = std::abs(sample - reference[k]);
        const float scale = std::max(std::abs(sample), std::abs(reference[k]));
        // The RGB splat reduction uses atomics. Alpha and sample counts
        // must be exact even when the order of additions changes.
        const float bound = ch == 3u ? 0.f : 1.e-5f + 2.e-5f * scale;
        if (delta > bound) {
          std::cerr << label << " mismatch seed=" << seed << " pixel=(" << x << ',' << y
                    << ") channel=" << ch << " queued=" << reference[k]
                    << " " << mode << "=" << sample << " delta=" << delta << " bound=" << bound << '\n';
          return false;
        }
        signed_sum += sample - reference[k];
        maximum = std::max(maximum, delta);
      }
    }
    if (!signal) { return false; }
    if (reference.empty()) {
      reference = image->pixels;
    } else {
      std::cout << "[PASS] " << label << " subpaths " << mode << " seed=" << seed << " origin=(" << window.x << ','
                << window.y << ") max_abs=" << maximum << " signed_sum=" << signed_sum << '\n';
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
  std::cout << "Running bidir/MLT tests on backend: " << backend << "\n";
  Device device = context.create_device(backend);
  if (!device) {
    std::cerr << "Failed to create device for backend " << backend << "\n";
    return 1;
  }

  // Test 1: Registry contains all 9 integrators
  const auto names = b::IntegratorRegistry::instance().registered_names();
  for (const std::string_view expected :
       {"cycles_path", "direct_lighting", "debug_albedo", "debug_normal", "debug_ao",
        "bdpt", "pssmlt", "mmlt", "veach_mlt"}) {
    if (std::find(names.begin(), names.end(), expected) == names.end()) {
      std::cerr << "Missing registered integrator: " << expected << "\n";
      return 2;
    }
  }
  std::cout << "[PASS] Test 1: Registry has all 9 integrators\n";

  const bool is_cpu = (backend == "fallback");
  const std::uint32_t W = is_cpu ? 24u : 48u;
  const std::uint32_t H = is_cpu ? 24u : 48u;
  const std::uint32_t ref_spp = is_cpu ? 64u : 256u;
  const std::uint32_t test_spp = is_cpu ? 24u : 64u;
  const std::uint32_t boot_n = is_cpu ? 2048u : 16384u;

  b::LuisaPathTracerBackend compiler_backend{
      Device{device.impl_shared()},
      {.next_event_estimation = true, .scheduler = b::LuisaPathScheduler::megakernel}};

  const std::string_view test = argc > 2 ? argv[2] : "";
  if (test == "subpaths" || test == "pssmlt_subpaths" ||
      test == "mmlt_subpaths" || test == "veach_mlt_subpaths") {
    const auto kind = test == "subpaths" ? c::IntegratorKind::bdpt :
                      test == "pssmlt_subpaths" ? c::IntegratorKind::pssmlt :
                      test == "mmlt_subpaths" ? c::IntegratorKind::mmlt : c::IntegratorKind::veach_mlt;
    const auto label = test == "subpaths" ? "BDPT" :
                       test == "pssmlt_subpaths" ? "PSSMLT" :
                       test == "mmlt_subpaths" ? "MMLT" : "Veach MLT";
    if (!check_veach_storage(device) ||
        !check_mlt_storage<b::detail::pssmlt::Storage>(device, c::IntegratorKind::pssmlt) ||
        !check_mlt_storage<b::detail::mmlt::Storage>(device, c::IntegratorKind::mmlt)) {
      std::cerr << "MLT storage plan differs from actual allocations\n";
      return 33;
    }
    std::cout << "[PASS] MLT chain growth, bootstrap and queue storage\n";
    if (!check_bdpt_storage(device)) {
      std::cerr << "BDPT storage plan differs from actual allocations\n";
      return 31;
    }
    for (bool glass : {false, true}) {
      const auto compiled = compiler_backend.compile_scene(make_cornell_box(glass));
      if (!compiled.ok() || !check_subpaths(
              device, *compiled.scene, glass ? 113u : 42u,
              glass ? c::PixelWindow{4u, 3u, 19u, 13u} : c::PixelWindow{0u, 0u, 27u, 21u}, kind, label)) {
        return 32;
      }
      if (!glass && kind == c::IntegratorKind::veach_mlt &&
          !check_subpaths(device, *compiled.scene, 93u, {1u, 2u, 23u, 15u}, kind,
                          "Veach direct only", 0u)) {
        return 34;
      }
    }
    return 0;
  }

  // Test 2: Cornell box unbiasedness
  {
    const auto scene = make_cornell_box(false);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) {
      for (const auto &d : compiled.diagnostics) {
        std::cerr << d.message << '\n';
      }
      std::cerr << "Failed to compile Cornell box scene\n";
      return 3;
    }

    std::vector<float> ref_px, bdpt_px, pss_px, mmlt_px, veach_px;
    if (!render_with(device, *compiled.scene, {.kind = c::IntegratorKind::cycles_path}, W, H, ref_spp, 5u, ref_px)) {
      std::cerr << "cycles_path failed\n";
      return 4;
    }
    const double ref_l = lum(mean_rgb(ref_px));
    const double ref_low = lum(mean_rgb_region(ref_px, W, H, H / 3u, H, 0u, W));
    std::cout << "  cycles_path mean lum = " << ref_l << " (lower = " << ref_low << ")\n";

    auto check = [&](const char *label, const c::IntegratorConfig &cfg, std::vector<float> &out, double tol) -> bool {
      if (!render_with(device, *compiled.scene, cfg, W, H, test_spp, 5u, out)) {
        std::cerr << label << " render failed\n";
        return false;
      }
      const auto mr = mean_rgb(out);
      const double ml = lum(mr);
      const double mlow = lum(mean_rgb_region(out, W, H, H / 3u, H, 0u, W));
      const double err = rel_err(ml, ref_l);
      const double err_low = rel_err(mlow, ref_low);
      std::cout << "  " << label << " mean lum = " << ml << " (rel err = " << (err * 100.0)
                << "%), lower = " << mlow << " (rel err = " << (err_low * 100.0) << "%)\n";
      if (err > tol || err_low > tol) {
        std::cerr << label << " exceeded tolerance " << (tol * 100.0) << "%\n";
        return false;
      }
      return true;
    };

    const double tol = is_cpu ? 0.20 : 0.12;
    bool all_ok = true;
    all_ok &= check("bdpt", {.kind = c::IntegratorKind::bdpt}, bdpt_px, tol);
    all_ok &= check("pssmlt", {.kind = c::IntegratorKind::pssmlt, .mlt_bootstrap_samples = boot_n}, pss_px, tol);
    all_ok &= check("mmlt", {.kind = c::IntegratorKind::mmlt, .mlt_bootstrap_samples = boot_n}, mmlt_px, tol);
    all_ok &= check("veach_mlt", {.kind = c::IntegratorKind::veach_mlt, .mlt_bootstrap_samples = boot_n}, veach_px, tol);
    if (!all_ok) return 5;
    std::cout << "[PASS] Test 2: Cornell box unbiasedness\n";
  }

  // Test 3: Optional visual comparison render on caustic glass sphere Cornell box
  const char *dump_dir = std::getenv("PSYCLES_BIDIR_DUMP_DIR");
  const bool do_dump = dump_dir && dump_dir[0] != '\0';
  const std::uint32_t cW = do_dump ? 256u : W;
  const std::uint32_t cH = do_dump ? 256u : H;
  const std::uint32_t c_ref_spp = do_dump ? 128u : ref_spp;
  const std::uint32_t c_test_spp = do_dump ? 64u : test_spp;
  const std::uint32_t c_boot = do_dump ? 32768u : boot_n;
  {
    const auto caustic_scene = make_cornell_box(true);
    const auto compiled = compiler_backend.compile_scene(caustic_scene);
    if (!compiled.ok()) {
      for (const auto &d : compiled.diagnostics) {
        std::cerr << d.message << '\n';
      }
      std::cerr << "Failed to compile caustic scene\n";
      return 9;
    }

    std::vector<float> ref_px, bdpt_px, pss_px, mmlt_px, veach_px;
    if (!render_with(device, *compiled.scene, {.kind = c::IntegratorKind::cycles_path}, cW, cH, c_ref_spp, 6u, ref_px)) return 10;
    if (!render_with(device, *compiled.scene, {.kind = c::IntegratorKind::bdpt}, cW, cH, c_test_spp, 6u, bdpt_px)) return 11;
    if (!render_with(device, *compiled.scene, {.kind = c::IntegratorKind::pssmlt, .mlt_bootstrap_samples = c_boot}, cW, cH, c_test_spp, 6u, pss_px)) return 12;
    if (!render_with(device, *compiled.scene, {.kind = c::IntegratorKind::mmlt, .mlt_bootstrap_samples = c_boot}, cW, cH, c_test_spp, 6u, mmlt_px)) return 13;
    if (!render_with(device, *compiled.scene, {.kind = c::IntegratorKind::veach_mlt, .mlt_bootstrap_samples = c_boot, .veach_manifold_prob = 0.25f}, cW, cH, c_test_spp, 6u, veach_px)) return 14;

    const double ref_l = lum(mean_rgb(ref_px));
    const double ref_low = lum(mean_rgb_region(ref_px, cW, cH, cH / 3u, cH, 0u, cW));
    std::cout << "  caustic cycles_path = " << ref_l
              << " bdpt = " << lum(mean_rgb(bdpt_px))
              << " pssmlt = " << lum(mean_rgb(pss_px))
              << " mmlt = " << lum(mean_rgb(mmlt_px))
              << " veach_mlt = " << lum(mean_rgb(veach_px)) << "\n";
    std::cout << "  caustic lower cycles_path = " << ref_low
              << " bdpt = " << lum(mean_rgb_region(bdpt_px, cW, cH, cH / 3u, cH, 0u, cW))
              << " pssmlt = " << lum(mean_rgb_region(pss_px, cW, cH, cH / 3u, cH, 0u, cW))
              << " mmlt = " << lum(mean_rgb_region(mmlt_px, cW, cH, cH / 3u, cH, 0u, cW))
              << " veach_mlt = " << lum(mean_rgb_region(veach_px, cW, cH, cH / 3u, cH, 0u, cW)) << "\n";

    if (do_dump) {
      const std::string dir{dump_dir};
      write_ppm(dir + "/cmp_cycles_path.ppm", ref_px, cW, cH);
      write_ppm(dir + "/cmp_bdpt.ppm", bdpt_px, cW, cH);
      write_ppm(dir + "/cmp_pssmlt.ppm", pss_px, cW, cH);
      write_ppm(dir + "/cmp_mmlt.ppm", mmlt_px, cW, cH);
      write_ppm(dir + "/cmp_veach_mlt.ppm", veach_px, cW, cH);
      std::cout << "  Wrote comparison PPMs to " << dir << "\n";
    }
    const double tol = is_cpu ? 0.35 : 0.20;
    if (rel_err(lum(mean_rgb(bdpt_px)), ref_l) > tol) return 15;
    if (rel_err(lum(mean_rgb(mmlt_px)), ref_l) > tol) return 16;
    if (rel_err(lum(mean_rgb(veach_px)), ref_l) > tol) return 17;
    if (rel_err(lum(mean_rgb_region(bdpt_px, cW, cH, cH / 3u, cH, 0u, cW)), ref_low) > tol) return 18;
    if (rel_err(lum(mean_rgb_region(mmlt_px, cW, cH, cH / 3u, cH, 0u, cW)), ref_low) > tol) return 19;
    if (rel_err(lum(mean_rgb_region(veach_px, cW, cH, cH / 3u, cH, 0u, cW)), ref_low) > tol) return 20;
    std::cout << "[PASS] Test 3: Glass caustic sphere + Veach manifold exploration\n";
  }

  return 0;
}
