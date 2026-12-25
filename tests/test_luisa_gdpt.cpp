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
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
using namespace luisa::compute;
using psycles::test_support::cornell::background_graph;
using psycles::test_support::cornell::diffuse_graph;
using psycles::test_support::cornell::emission_graph;
using psycles::test_support::cornell::glass_graph;
using psycles::test_support::cornell::glossy_graph;
using psycles::test_support::cornell::make_quad;
using psycles::test_support::cornell::make_smooth_sphere;
using psycles::test_support::lum;
using psycles::test_support::mean_rgb;
using psycles::test_support::mean_rgb_region;
using psycles::test_support::rel_err;
using psycles::test_support::render_with;

constexpr auto kTestScheduler = b::PathScheduler::megakernel;

[[nodiscard]] c::ShaderGraph principled_coat_graph(psycles::Vec3f base_color,
                                                   float base_rough,
                                                   float coat_weight,
                                                   float coat_rough) {
  c::ShaderGraph graph;
  const auto bsdf =
      graph.add_node(psycles::compiler::node_type::principled_bsdf, "pbr");
  static_cast<void>(graph.set_input(bsdf, "BaseColor", c::SocketValue::color(base_color)));
  static_cast<void>(graph.set_input(bsdf, "Roughness", c::SocketValue::floating(base_rough)));
  static_cast<void>(graph.set_input(bsdf, "CoatWeight", c::SocketValue::floating(coat_weight)));
  static_cast<void>(graph.set_input(bsdf, "CoatRoughness", c::SocketValue::floating(coat_rough)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph principled_sss_graph(psycles::Vec3f base_color,
                                                  float sss_weight,
                                                  float sss_scale,
                                                  psycles::Vec3f sss_radius,
                                                  float coat_weight,
                                                  float coat_rough) {
  c::ShaderGraph graph;
  const auto bsdf =
      graph.add_node(psycles::compiler::node_type::principled_bsdf, "sss");
  static_cast<void>(graph.set_input(bsdf, "BaseColor", c::SocketValue::color(base_color)));
  static_cast<void>(graph.set_input(bsdf, "SubsurfaceWeight", c::SocketValue::floating(sss_weight)));
  static_cast<void>(graph.set_input(bsdf, "SubsurfaceScale", c::SocketValue::floating(sss_scale)));
  static_cast<void>(graph.set_input(bsdf, "SubsurfaceRadius", c::SocketValue::vector(sss_radius)));
  static_cast<void>(graph.set_input(bsdf, "CoatWeight", c::SocketValue::floating(coat_weight)));
  static_cast<void>(graph.set_input(bsdf, "CoatRoughness", c::SocketValue::floating(coat_rough)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::SceneSnapshot make_empty_cornell_box() {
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
                                          .shader = emission_graph({1.0f, 0.92f, 0.80f}, 16.0f),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 4u}});
  std::uint32_t gid = 1u;
  auto add_quad = [&](std::array<psycles::Vec3f, 4> pts, c::MaterialId mat) {
    scene.geometries.emplace(c::GeometryId{gid}, make_quad(pts, mat));
    scene.instances.emplace(c::InstanceId{gid},
                            c::InstanceDesc{.geometry = c::GeometryId{gid},
                                            .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = gid - 1u}});
    ++gid;
  };
  add_quad({{{-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 1.0f}}}, c::MaterialId{1u});
  add_quad({{{-1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}}}, c::MaterialId{1u});
  add_quad({{{-1.0f, 0.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 0.0f, -1.0f}}}, c::MaterialId{1u});
  add_quad({{{-1.0f, 0.0f, 1.0f}, {-1.0f, 2.0f, 1.0f}, {-1.0f, 2.0f, -1.0f}, {-1.0f, 0.0f, -1.0f}}}, c::MaterialId{2u});
  add_quad({{{1.0f, 0.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 0.0f, 1.0f}}}, c::MaterialId{3u});
  const float ls = 0.45f;
  add_quad({{{-ls, 1.99f, -ls}, {ls, 1.99f, -ls}, {ls, 1.99f, ls}, {-ls, 1.99f, ls}}}, c::MaterialId{4u});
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

[[nodiscard]] c::SceneSnapshot make_cornell_box(bool hybrid_materials) {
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
                                                                   hybrid_materials ? 22.0f : 14.0f),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 4u}});
  scene.materials.emplace(c::MaterialId{5u},
                          c::MaterialDesc{.name = "Glass",
                                          .shader = glass_graph({0.98f, 0.99f, 1.0f}, 1.5f, 0.0f),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 5u}});
  scene.materials.emplace(c::MaterialId{6u},
                          c::MaterialDesc{.name = "GlossyFloor",
                                          .shader = glossy_graph({0.78f, 0.78f, 0.82f}, 0.08f),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 6u}});
  scene.materials.emplace(c::MaterialId{7u},
                          c::MaterialDesc{.name = "CoatedWall",
                                          .shader = principled_coat_graph({0.60f, 0.65f, 0.75f}, 0.8f, 1.0f, 0.05f),
                                          .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 7u}});

  std::uint32_t gid = 1u;
  auto add_quad = [&](std::array<psycles::Vec3f, 4> pts, c::MaterialId mat) {
    scene.geometries.emplace(c::GeometryId{gid}, make_quad(pts, mat));
    scene.instances.emplace(c::InstanceId{gid},
                            c::InstanceDesc{.geometry = c::GeometryId{gid},
                                            .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = gid - 1u}});
    ++gid;
  };

  // Floor (y = 0)
  add_quad({{{-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 1.0f}}},
           hybrid_materials ? c::MaterialId{6u} : c::MaterialId{1u});
  // Ceiling (y = 2)
  add_quad({{{-1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}}}, c::MaterialId{1u});
  // Back wall (z = -1)
  add_quad({{{-1.0f, 0.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 0.0f, -1.0f}}},
           hybrid_materials ? c::MaterialId{7u} : c::MaterialId{1u});
  // Left wall (x = -1, Red)
  add_quad({{{-1.0f, 0.0f, 1.0f}, {-1.0f, 2.0f, 1.0f}, {-1.0f, 2.0f, -1.0f}, {-1.0f, 0.0f, -1.0f}}}, c::MaterialId{2u});
  // Right wall (x = +1, Green)
  add_quad({{{1.0f, 0.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 0.0f, 1.0f}}}, c::MaterialId{3u});
  // Ceiling emissive quad (y = 1.99)
  const float ls = hybrid_materials ? 0.35f : 0.45f;
  add_quad({{{-ls, 1.99f, -ls}, {ls, 1.99f, -ls}, {ls, 1.99f, ls}, {-ls, 1.99f, ls}}}, c::MaterialId{4u});

  if (hybrid_materials) {
    scene.geometries.emplace(
        c::GeometryId{gid},
        make_smooth_sphere({0.0f, 0.50f, -0.1f}, 0.46f, 20u, 32u, c::MaterialId{5u}));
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
      v = v / (1.0f + v);
      v = std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / 2.2f);
      rgb[ch] = static_cast<unsigned char>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
    }
    out.write(reinterpret_cast<const char *>(rgb), 3);
  }
}

void write_signed_grad_ppm(const std::string &path,
                           const std::vector<float> &rgba,
                           std::uint32_t width,
                           std::uint32_t height,
                           float scale = 4.0f) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    return;
  }
  out << "P6\n" << width << " " << height << "\n255\n";
  for (std::size_t i = 0u; i < static_cast<std::size_t>(width) * height; ++i) {
    unsigned char rgb[3];
    for (int ch = 0; ch < 3; ++ch) {
      const float v = std::clamp(rgba[i * 4u + ch] * scale, -1.0f, 1.0f);
      const float m = 0.5f + 0.5f * v;
      rgb[ch] = static_cast<unsigned char>(std::clamp(m * 255.0f + 0.5f, 0.0f, 255.0f));
    }
    out.write(reinterpret_cast<const char *>(rgb), 3);
  }
}

[[nodiscard]] std::vector<float> finite_diff_gx(const std::vector<float> &rgba,
                                                std::uint32_t width,
                                                std::uint32_t height) {
  std::vector<float> out(rgba.size(), 0.0f);
  for (std::uint32_t y = 0u; y < height; ++y) {
    for (std::uint32_t x = 0u; x + 1u < width; ++x) {
      const std::size_t i0 = (static_cast<std::size_t>(y) * width + x) * 4u;
      const std::size_t i1 = i0 + 4u;
      for (int ch = 0; ch < 3; ++ch) {
        out[i0 + ch] = rgba[i1 + ch] - rgba[i0 + ch];
      }
      out[i0 + 3u] = 1.0f;
    }
  }
  return out;
}

[[nodiscard]] std::vector<float> finite_diff_gy(const std::vector<float> &rgba,
                                                std::uint32_t width,
                                                std::uint32_t height) {
  std::vector<float> out(rgba.size(), 0.0f);
  for (std::uint32_t y = 0u; y + 1u < height; ++y) {
    for (std::uint32_t x = 0u; x < width; ++x) {
      const std::size_t i0 = (static_cast<std::size_t>(y) * width + x) * 4u;
      const std::size_t i1 = i0 + static_cast<std::size_t>(width) * 4u;
      for (int ch = 0; ch < 3; ++ch) {
        out[i0 + ch] = rgba[i1 + ch] - rgba[i0 + ch];
      }
      out[i0 + 3u] = 1.0f;
    }
  }
  return out;
}

[[nodiscard]] double compute_signed_mean_err_region(
    const std::vector<float> &a,
    const std::vector<float> &ref,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t y0,
    std::uint32_t y1,
    std::uint32_t x0,
    std::uint32_t x1) {
  const std::uint32_t ey = std::min(y1, height);
  const std::uint32_t ex = std::min(x1, width);
  double sum = 0.0;
  std::size_t count = 0u;
  for (std::uint32_t y = y0; y < ey; ++y) {
    for (std::uint32_t x = x0; x < ex; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * width + x;
      for (int ch = 0; ch < 3; ++ch) {
        sum += static_cast<double>(a[i * 4u + ch]) - static_cast<double>(ref[i * 4u + ch]);
      }
      ++count;
    }
  }
  return count > 0u ? sum / static_cast<double>(count * 3u) : 0.0;
}

[[nodiscard]] double compute_rmse(const std::vector<float> &a,
                                  const std::vector<float> &ref) {
  const std::size_t n = a.size() / 4u;
  double sum_sq = 0.0;
  for (std::size_t i = 0u; i < n; ++i) {
    for (int ch = 0; ch < 3; ++ch) {
      const double d = static_cast<double>(a[i * 4u + ch]) -
                       static_cast<double>(ref[i * 4u + ch]);
      sum_sq += d * d;
    }
  }
  return n > 0u ? std::sqrt(sum_sq / static_cast<double>(n * 3u)) : 0.0;
}

[[nodiscard]] double compute_rmse_region(const std::vector<float> &a,
                                         const std::vector<float> &ref,
                                         std::uint32_t width,
                                         std::uint32_t height,
                                         std::uint32_t y0,
                                         std::uint32_t y1,
                                         std::uint32_t x0,
                                         std::uint32_t x1) {
  const std::uint32_t ey = std::min(y1, height);
  const std::uint32_t ex = std::min(x1, width);
  double sum_sq = 0.0;
  std::size_t count = 0u;
  for (std::uint32_t y = y0; y < ey; ++y) {
    for (std::uint32_t x = x0; x < ex; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * width + x;
      for (int ch = 0; ch < 3; ++ch) {
        const double d = static_cast<double>(a[i * 4u + ch]) -
                         static_cast<double>(ref[i * 4u + ch]);
        sum_sq += d * d;
      }
      ++count;
    }
  }
  return count > 0u ? std::sqrt(sum_sq / static_cast<double>(count * 3u)) : 0.0;
}

[[nodiscard]] c::SceneSnapshot make_subsurface_box() {
  auto scene = make_empty_cornell_box();
  scene.materials.emplace(
      c::MaterialId{11u},
      c::MaterialDesc{.name = "JadeSSS",
                      .shader = principled_sss_graph(
                          {0.25f, 0.75f, 0.50f}, 1.0f, 0.15f, {0.35f, 1.0f, 0.55f}, 0.6f, 0.05f),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 5u}});
  const std::uint32_t gid = 30u;
  scene.geometries.emplace(
      c::GeometryId{gid},
      make_smooth_sphere({0.0f, 0.50f, -0.1f}, 0.45f, 18u, 28u, c::MaterialId{11u}));
  scene.instances.emplace(
      c::InstanceId{gid},
      c::InstanceDesc{.geometry = c::GeometryId{gid},
                      .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = 6u}});
  return scene;
}

// Use the original explicit wavefront on device and the scalar walk on
// CPU. A result with the right average but the wrong neighbor still fails.
[[nodiscard]] bool check_subpaths(Device &device, b::Engine &compiler) {
  constexpr std::uint32_t w = 17u, h = 11u, spp = 9u;
  for (const bool subsurface : {false, true}) {
    const auto scene = subsurface ? make_subsurface_box() : make_cornell_box(true);
    const auto compiled = compiler.compile_scene(scene);
    if (!compiled.ok()) { return false; }
    // Primal, both signed gradients and both reconstruction modes.
    for (const auto mode : {2u, 3u, 4u, 0u, 1u}) {
      const c::IntegratorConfig cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = mode,
                                    .gdpt_reconstruct_iters = 24u};
      std::vector<float> reference, staged;
      if (!render_with(kTestScheduler, device, *compiled.scene, cfg, w, h, spp, 5u, reference) ||
          !render_with(b::PathScheduler::wavefront_staged, device, *compiled.scene,
                       cfg, w, h, spp, 5u, staged, 4u, 64u)) {
        return false;
      }
      float maximum = 0.0f;
      double energy = 0.0;
      for (std::size_t i = 0; i < reference.size(); ++i) {
        if (i % 4u != 3u) { energy += std::abs(reference[i]); }
        const float error = std::abs(reference[i] - staged[i]);
        maximum = std::max(maximum, error);
        if (error > 2.e-5f * std::max(1.0f, std::abs(reference[i]))) {
          std::cerr << "GDPT mode=" << mode << " sss=" << subsurface << " component=" << i
                    << " expected=" << reference[i] << " staged=" << staged[i] << '\n';
          return false;
        }
      }
      if (!(energy > 0.0)) { return false; }
      std::cout << "GDPT mode=" << mode << " sss=" << subsurface
                << " maximum absolute difference=" << maximum << '\n';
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
  std::cout << "Running GDPT (ReSTIR PT hybrid shift) tests on backend: " << backend << "\n";
  Device device = context.create_device(backend);
  if (!device) {
    std::cerr << "Failed to create device for backend " << backend << "\n";
    return 1;
  }

  if (argc > 2 && std::string{argv[2]} == "--independent-samples") {
    // Compare primal radiance before neighbor gradients and reconstruction.
    return psycles::test_support::check_seeded_samples(
        device, make_cornell_box(false), {.plugin_name = "gdpt", .gdpt_reconstruct_mode = 2u}) ? 0 : 40;
  }

  // Test 1: Registry and named config lookup
  const auto names = b::IntegratorRegistry::instance().registered_names();
  if (std::find(names.begin(), names.end(), "gdpt") == names.end()) {
    std::cerr << "Missing registered integrator: gdpt\n";
    return 2;
  }
  if (!b::IntegratorRegistry::instance().find(c::IntegratorConfig{.plugin_name = "gdpt"})) {
    std::cerr << "named GDPT lookup failed\n";
    return 2;
  }
  std::cout << "[PASS] Test 1: GDPT registered in IntegratorRegistry\n";

  const bool is_cpu = (backend == "fallback");
  const char *dump_dir = std::getenv("PSYCLES_GDPT_DUMP_DIR");
  const bool do_dump = dump_dir && dump_dir[0] != '\0';
  const std::uint32_t W = do_dump ? 128u : (is_cpu ? 32u : 48u);
  const std::uint32_t H = do_dump ? 128u : (is_cpu ? 32u : 48u);
  const std::uint32_t ref_spp = is_cpu ? 128u : 512u;
  const std::uint32_t test_spp = is_cpu ? 24u : 32u;

  b::Engine compiler_backend{
      Device{device.impl_shared()},
      {.next_event_estimation = true, .scheduler = b::PathScheduler::megakernel}};

  if (argc > 2 && std::string{argv[2]} == "--subpaths") {
    return check_subpaths(device, compiler_backend) ? 0 : 50;
  }

  // Test 2: Diffuse Cornell box unbiasedness + variance reduction (L2 & L1 vs primal-only)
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

    std::vector<float> ref_px, primal_px, l2_px, l1_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 5u, ref_px)) {
      std::cerr << "path failed\n";
      return 4;
    }
    c::IntegratorConfig primal_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 2u};
    c::IntegratorConfig l2_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 0u, .gdpt_reconstruct_iters = 120u};
    c::IntegratorConfig l1_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 1u, .gdpt_reconstruct_iters = 100u};
    if (!render_with(kTestScheduler, device, *compiled.scene, primal_cfg, W, H, test_spp, 5u, primal_px)) return 5;
    if (!render_with(kTestScheduler, device, *compiled.scene, l2_cfg, W, H, test_spp, 5u, l2_px)) return 6;
    if (!render_with(kTestScheduler, device, *compiled.scene, l1_cfg, W, H, test_spp, 5u, l1_px)) return 7;

    if (do_dump) {
      const std::string dir{dump_dir};
      write_ppm(dir + "/cmp_ref.ppm", ref_px, W, H);
      write_ppm(dir + "/cmp_primal.ppm", primal_px, W, H);
      write_ppm(dir + "/cmp_gdpt_l2.ppm", l2_px, W, H);
      write_ppm(dir + "/cmp_gdpt_l1.ppm", l1_px, W, H);
    }

    const double ref_l = lum(mean_rgb(ref_px));
    const double ref_low = lum(mean_rgb_region(ref_px, W, H, H / 3u, H, 0u, W));
    const double primal_l = lum(mean_rgb(primal_px));
    const double l2_l = lum(mean_rgb(l2_px));
    const double l2_low = lum(mean_rgb_region(l2_px, W, H, H / 3u, H, 0u, W));
    const double l1_l = lum(mean_rgb(l1_px));
    const double rmse_primal = compute_rmse(primal_px, ref_px);
    const double rmse_l2 = compute_rmse(l2_px, ref_px);
    const double rmse_l1 = compute_rmse(l1_px, ref_px);
    const double rmse_primal_low = compute_rmse_region(primal_px, ref_px, W, H, H / 3u, H, 0u, W);
    const double rmse_l2_low = compute_rmse_region(l2_px, ref_px, W, H, H / 3u, H, 0u, W);
    const double rmse_l1_low = compute_rmse_region(l1_px, ref_px, W, H, H / 3u, H, 0u, W);

    std::cout << "  path ref lum = " << ref_l << " (lower = " << ref_low << ")\n";
    std::cout << "  gdpt primal     lum = " << primal_l << " (rel err = " << rel_err(primal_l, ref_l) * 100.0
              << "%), RMSE = " << rmse_primal << " (lower = " << rmse_primal_low << ")\n";
    std::cout << "  gdpt L2         lum = " << l2_l << " (rel err = " << rel_err(l2_l, ref_l) * 100.0
              << "%), lower = " << l2_low << " (rel err = " << rel_err(l2_low, ref_low) * 100.0
              << "%), RMSE = " << rmse_l2 << " (lower = " << rmse_l2_low << ")\n";
    std::cout << "  gdpt L1         lum = " << l1_l << " (rel err = " << rel_err(l1_l, ref_l) * 100.0
              << "%), RMSE = " << rmse_l1 << " (lower = " << rmse_l1_low << ")\n";

    const double bias_tol = is_cpu ? 0.15 : 0.06;
    if (rel_err(l2_l, ref_l) > bias_tol || rel_err(l2_low, ref_low) > bias_tol) {
      std::cerr << "GDPT L2 bias exceeded tolerance " << (bias_tol * 100.0) << "%\n";
      return 8;
    }
    const double var_ratio_max = is_cpu ? 0.90 : 0.75;
    if (!(rmse_l2 < var_ratio_max * rmse_primal)) {
      std::cerr << "GDPT L2 RMSE did not beat primal * " << var_ratio_max << "\n";
      return 9;
    }
    if (!(rmse_l2_low < 0.75 * rmse_primal_low)) {
      std::cerr << "GDPT L2 lower-region RMSE did not beat primal * 0.75\n";
      return 9;
    }
    if (!(rmse_l1 < rmse_primal)) {
      std::cerr << "GDPT L1 RMSE did not beat primal RMSE\n";
      return 10;
    }
    if (rel_err(l1_l, ref_l) > (is_cpu ? 0.20 : 0.10)) {
      std::cerr << "GDPT L1 luminance diverged from reference\n";
      return 11;
    }
    std::cout << "[PASS] Test 2: Cornell box unbiasedness & variance reduction (L2/primal RMSE = "
              << (rmse_l2 / std::max(rmse_primal, 1.0e-12)) << ")\n";

    // Test 5: Direct Gradient (Gx, Gy) accuracy & variance reduction
    std::vector<float> gdpt_gx_px, gdpt_gy_px;
    c::IntegratorConfig gx_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 3u};
    c::IntegratorConfig gy_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 4u};
    if (!render_with(kTestScheduler, device, *compiled.scene, gx_cfg, W, H, test_spp, 5u, gdpt_gx_px)) return 21;
    if (!render_with(kTestScheduler, device, *compiled.scene, gy_cfg, W, H, test_spp, 5u, gdpt_gy_px)) return 22;

    const auto ref_gx = finite_diff_gx(ref_px, W, H);
    const auto ref_gy = finite_diff_gy(ref_px, W, H);
    const auto primal_gx = finite_diff_gx(primal_px, W, H);
    const auto primal_gy = finite_diff_gy(primal_px, W, H);

    if (do_dump) {
      const std::string dir{dump_dir};
      write_signed_grad_ppm(dir + "/cmp_ref_gx.ppm", ref_gx, W, H, 4.0f);
      write_signed_grad_ppm(dir + "/cmp_primal_gx.ppm", primal_gx, W, H, 4.0f);
      write_signed_grad_ppm(dir + "/cmp_gdpt_gx.ppm", gdpt_gx_px, W, H, 4.0f);
      write_signed_grad_ppm(dir + "/cmp_gdpt_gy.ppm", gdpt_gy_px, W, H, 4.0f);
    }

    const std::uint32_t y_lo = H / 3u;
    const double mean_err_gx_low = compute_signed_mean_err_region(gdpt_gx_px, ref_gx, W, H, y_lo, H - 1u, 0u, W - 1u);
    const double mean_err_gy_low = compute_signed_mean_err_region(gdpt_gy_px, ref_gy, W, H, y_lo, H - 1u, 0u, W - 1u);
    const double mean_err_gx_full = compute_signed_mean_err_region(gdpt_gx_px, ref_gx, W, H, 0u, H - 1u, 0u, W - 1u);
    const double mean_err_gy_full = compute_signed_mean_err_region(gdpt_gy_px, ref_gy, W, H, 0u, H - 1u, 0u, W - 1u);

    const double rmse_gx_primal_low = compute_rmse_region(primal_gx, ref_gx, W, H, y_lo, H - 1u, 0u, W - 1u);
    const double rmse_gx_gdpt_low = compute_rmse_region(gdpt_gx_px, ref_gx, W, H, y_lo, H - 1u, 0u, W - 1u);
    const double rmse_gy_primal_low = compute_rmse_region(primal_gy, ref_gy, W, H, y_lo, H - 1u, 0u, W - 1u);
    const double rmse_gy_gdpt_low = compute_rmse_region(gdpt_gy_px, ref_gy, W, H, y_lo, H - 1u, 0u, W - 1u);

    // Find strongest vertical wall edge column in left half [0, W/2) across lower interior
    std::uint32_t edge_x = 0u;
    double best_edge_mag = -1.0;
    double ref_edge_r = 0.0, gdpt_edge_r = 0.0;
    for (std::uint32_t x = 0u; x < W / 2u; ++x) {
      double sr = 0.0, sg = 0.0;
      std::size_t cnt = 0u;
      for (std::uint32_t y = H / 3u; y < (2u * H) / 3u; ++y) {
        const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 4u;
        sr += ref_gx[idx];
        sg += gdpt_gx_px[idx];
        ++cnt;
      }
      const double mr = cnt > 0u ? sr / static_cast<double>(cnt) : 0.0;
      const double mg = cnt > 0u ? sg / static_cast<double>(cnt) : 0.0;
      if (std::abs(mr) > best_edge_mag) {
        best_edge_mag = std::abs(mr);
        edge_x = x;
        ref_edge_r = mr;
        gdpt_edge_r = mg;
      }
    }

    std::cout << "  Gx mean err: full=" << mean_err_gx_full << " lower=" << mean_err_gx_low
              << " | lower RMSE gdpt=" << rmse_gx_gdpt_low << " vs primal=" << rmse_gx_primal_low
              << " (" << (rmse_gx_gdpt_low / std::max(rmse_gx_primal_low, 1.0e-12)) << "x)\n";
    std::cout << "  Gy mean err: full=" << mean_err_gy_full << " lower=" << mean_err_gy_low
              << " | lower RMSE gdpt=" << rmse_gy_gdpt_low << " vs primal=" << rmse_gy_primal_low
              << " (" << (rmse_gy_gdpt_low / std::max(rmse_gy_primal_low, 1.0e-12)) << "x)\n";
    std::cout << "  Vertical seam (x=" << edge_x << ", R channel): ref_gx=" << ref_edge_r
              << " gdpt_gx=" << gdpt_edge_r << "\n";

    const double mean_tol = is_cpu ? 0.03 : 0.015;
    const double grad_ratio_max = is_cpu ? 0.70 : 0.50;
    if (std::abs(mean_err_gx_low) > mean_tol || std::abs(mean_err_gy_low) > mean_tol) {
      std::cerr << "GDPT gradient signed mean error exceeded " << mean_tol << "\n";
      return 23;
    }
    if (!(rmse_gx_gdpt_low < grad_ratio_max * rmse_gx_primal_low) ||
        !(rmse_gy_gdpt_low < grad_ratio_max * rmse_gy_primal_low)) {
      std::cerr << "GDPT gradient lower RMSE did not beat primal_diff * " << grad_ratio_max << "\n";
      return 24;
    }
    if (ref_edge_r * gdpt_edge_r <= 0.0) {
      std::cerr << "GDPT seam gradient sign mismatch\n";
      return 25;
    }
    std::cout << "[PASS] Test 5: Direct Gx/Gy gradient accuracy & variance reduction\n";
  }

  // Test 3: Hybrid shift (glass sphere + glossy floor r=0.08 + coated Principled BSDF)
  {
    const auto scene = make_cornell_box(true);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) {
      for (const auto &d : compiled.diagnostics) {
        std::cerr << d.message << '\n';
      }
      std::cerr << "Failed to compile hybrid scene\n";
      return 12;
    }

    std::vector<float> ref_px, primal_px, l2_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 6u, ref_px)) return 13;
    c::IntegratorConfig primal_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 2u};
    c::IntegratorConfig l2_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 0u, .gdpt_reconstruct_iters = 120u};
    if (!render_with(kTestScheduler, device, *compiled.scene, primal_cfg, W, H, test_spp, 6u, primal_px)) return 14;
    if (!render_with(kTestScheduler, device, *compiled.scene, l2_cfg, W, H, test_spp, 6u, l2_px)) return 15;

    const double ref_l = lum(mean_rgb(ref_px));
    const double ref_low = lum(mean_rgb_region(ref_px, W, H, H / 3u, H, 0u, W));
    const double l2_l = lum(mean_rgb(l2_px));
    const double l2_low = lum(mean_rgb_region(l2_px, W, H, H / 3u, H, 0u, W));
    const double rmse_primal = compute_rmse(primal_px, ref_px);
    const double rmse_l2 = compute_rmse(l2_px, ref_px);

    std::cout << "  hybrid path lum = " << ref_l << " (lower = " << ref_low << ")\n";
    std::cout << "  hybrid gdpt L2     lum = " << l2_l << " (rel err = " << rel_err(l2_l, ref_l) * 100.0
              << "%), lower = " << l2_low << " (rel err = " << rel_err(l2_low, ref_low) * 100.0
              << "%), RMSE L2=" << rmse_l2 << " vs primal=" << rmse_primal << "\n";

    const double tol = is_cpu ? 0.25 : 0.12;
    if (rel_err(l2_l, ref_l) > tol || rel_err(l2_low, ref_low) > tol) {
      std::cerr << "Hybrid GDPT L2 exceeded tolerance " << (tol * 100.0) << "%\n";
      return 16;
    }
    std::cout << "[PASS] Test 3: Hybrid shift (glass + glossy replay + Principled coat)\n";
  }

  // Test 4: Progressive multi-batch consistency (1x16 vs 4x4)
  {
    const auto scene = make_cornell_box(false);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) {
      return 17;
    }
    c::IntegratorConfig l2_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 0u, .gdpt_reconstruct_iters = 80u};
    std::vector<float> single_px, multi_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, l2_cfg, 16u, 16u, 16u, 4u, single_px, 0u)) return 18;
    if (!render_with(kTestScheduler, device, *compiled.scene, l2_cfg, 16u, 16u, 16u, 4u, multi_px, 4u)) return 19;

    float max_diff = 0.0f;
    for (std::size_t i = 0u; i < single_px.size(); ++i) {
      max_diff = std::max(max_diff, std::abs(single_px[i] - multi_px[i]));
    }
    std::cout << "  progressive 1x16 vs 4x4 max diff = " << max_diff << "\n";
    if (max_diff > 1.0e-3f) {
      std::cerr << "Progressive batch inconsistency: max_diff=" << max_diff << "\n";
      return 20;
    }
    std::cout << "[PASS] Test 4: Progressive multi-batch consistency\n";
  }

  // Test 6: Unit-IOR rough-parameterized transmission sheet (MistMat regression)
  {
    auto scene = make_cornell_box(false);
    scene.materials.emplace(c::MaterialId{8u},
                            c::MaterialDesc{.name = "MistSheet",
                                            .shader = glass_graph({0.95f, 0.95f, 0.95f}, 1.0f, 0.3f),
                                            .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 8u}});
    const std::uint32_t gid = 20u;
    scene.geometries.emplace(
        c::GeometryId{gid},
        make_quad({{{-1.5f, -0.5f, 0.85f}, {1.5f, -0.5f, 0.85f}, {1.5f, 2.5f, 0.85f}, {-1.5f, 2.5f, 0.85f}}},
                  c::MaterialId{8u}));
    scene.instances.emplace(
        c::InstanceId{gid},
        c::InstanceDesc{.geometry = c::GeometryId{gid},
                        .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = 19u}});

    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) {
      for (const auto &d : compiled.diagnostics) {
        std::cerr << d.message << '\n';
      }
      std::cerr << "Failed to compile MistMat regression scene\n";
      return 26;
    }

    std::vector<float> ref_px, primal_px, l2_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 7u, ref_px)) return 27;
    c::IntegratorConfig primal_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 2u};
    c::IntegratorConfig l2_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 0u, .gdpt_reconstruct_iters = 120u};
    if (!render_with(kTestScheduler, device, *compiled.scene, primal_cfg, W, H, test_spp, 7u, primal_px)) return 28;
    if (!render_with(kTestScheduler, device, *compiled.scene, l2_cfg, W, H, test_spp, 7u, l2_px)) return 29;

    const double ref_l = lum(mean_rgb(ref_px));
    const double l2_l = lum(mean_rgb(l2_px));
    const double rmse_primal_low = compute_rmse_region(primal_px, ref_px, W, H, H / 3u, H, 0u, W);
    const double rmse_l2_low = compute_rmse_region(l2_px, ref_px, W, H, H / 3u, H, 0u, W);

    std::cout << "  mist-sheet path lum = " << ref_l
              << " | gdpt L2 lum = " << l2_l << " (rel err = " << rel_err(l2_l, ref_l) * 100.0
              << "%), lower RMSE L2=" << rmse_l2_low << " vs primal=" << rmse_primal_low
              << " (" << (rmse_l2_low / std::max(rmse_primal_low, 1.0e-12)) << "x)\n";

    const double bias_tol = is_cpu ? 0.15 : 0.08;
    const double ratio_max = is_cpu ? 0.75 : 0.55;
    if (rel_err(l2_l, ref_l) > bias_tol) {
      std::cerr << "MistMat regression luminance bias exceeded " << (bias_tol * 100.0) << "%\n";
      return 30;
    }
    if (!(rmse_l2_low < ratio_max * rmse_primal_low)) {
      std::cerr << "MistMat regression lower RMSE did not beat primal * " << ratio_max << "\n";
      return 31;
    }
    std::cout << "[PASS] Test 6: Unit-IOR rough-parameterized transmission sheet (MistMat regression)\n";
  }

  // Test 7: BSSRDF random walk (JadeMat equivalent)
  {
    const auto scene = make_subsurface_box();
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) {
      for (const auto &d : compiled.diagnostics) {
        std::cerr << d.message << '\n';
      }
      std::cerr << "Failed to compile BSSRDF scene\n";
      return 32;
    }

    std::vector<float> ref_px, primal_px, l2_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 6u, ref_px)) return 33;
    c::IntegratorConfig primal_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 2u};
    c::IntegratorConfig l2_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 0u, .gdpt_reconstruct_iters = 120u};
    if (!render_with(kTestScheduler, device, *compiled.scene, primal_cfg, W, H, test_spp, 6u, primal_px)) return 34;
    if (!render_with(kTestScheduler, device, *compiled.scene, l2_cfg, W, H, test_spp, 6u, l2_px)) return 35;

    const double ref_l = lum(mean_rgb(ref_px));
    const double l2_l = lum(mean_rgb(l2_px));
    const double ref_sph = lum(mean_rgb_region(ref_px, W, H, (H * 55u) / 100u, (H * 80u) / 100u, (W * 40u) / 100u, (W * 60u) / 100u));
    const double l2_sph = lum(mean_rgb_region(l2_px, W, H, (H * 55u) / 100u, (H * 80u) / 100u, (W * 40u) / 100u, (W * 60u) / 100u));
    const double rmse_primal_low = compute_rmse_region(primal_px, ref_px, W, H, H / 3u, H, 0u, W);
    const double rmse_l2_low = compute_rmse_region(l2_px, ref_px, W, H, H / 3u, H, 0u, W);

    std::cout << "  bssrdf path lum=" << ref_l << " (sphere=" << ref_sph << ")"
              << " | gdpt L2 lum=" << l2_l << " (sphere=" << l2_sph
              << ", full err=" << rel_err(l2_l, ref_l) * 100.0
              << "%, sphere err=" << rel_err(l2_sph, ref_sph) * 100.0
              << "%), lower RMSE L2=" << rmse_l2_low << " vs primal=" << rmse_primal_low << "\n";

    const double bias_tol = is_cpu ? 0.15 : 0.06;
    if (rel_err(l2_l, ref_l) > bias_tol) {
      std::cerr << "BSSRDF GDPT luminance bias exceeded " << (bias_tol * 100.0) << "%\n";
      return 36;
    }
    if (l2_sph < 0.15 || rel_err(l2_sph, ref_sph) > (is_cpu ? 0.25 : 0.12)) {
      std::cerr << "BSSRDF sphere body luminance mismatch\n";
      return 37;
    }
    if (!(rmse_l2_low < rmse_primal_low)) {
      std::cerr << "BSSRDF GDPT L2 lower RMSE did not beat primal\n";
      return 38;
    }
    std::cout << "[PASS] Test 7: BSSRDF random walk (JadeMat equivalent)\n";
  }

  // Test 8: Curve geometry (reeds equivalent)
  {
    auto scene = make_empty_cornell_box();
    scene.materials.emplace(
        c::MaterialId{12u},
        c::MaterialDesc{.name = "Reed",
                        .shader = diffuse_graph({0.62f, 0.48f, 0.22f}),
                        .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 5u}});
    c::CurveGeometryDesc curves;
    curves.name = "TestReeds";
    curves.shape = c::CurveShape::thick;
    curves.basis = c::CurveBasis::catmull_rom;
    curves.subdivisions = 2u;
    curves.material_slots = {c::MaterialId{12u}};
    constexpr std::uint32_t kNumStrands = 40u;
    for (std::uint32_t i = 0u; i < kNumStrands; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(kNumStrands - 1u);
      const float x = -0.7f + 1.4f * t;
      const float z = -0.35f + 0.45f * std::sin(t * 9.0f);
      const float sway = 0.08f * std::cos(t * 7.0f);
      curves.curve_first_key.push_back(static_cast<std::uint32_t>(curves.keys.size()));
      curves.curve_material_slots.push_back(0u);
      curves.keys.push_back({x, 0.0f, z, 0.028f});
      curves.keys.push_back({x + sway * 0.3f, 0.4f, z, 0.024f});
      curves.keys.push_back({x + sway * 0.8f, 0.8f, z, 0.018f});
      curves.keys.push_back({x + sway, 1.2f, z, 0.012f});
    }
    const std::uint32_t cid = 40u;
    scene.curve_geometries.emplace(c::GeometryId{cid}, std::move(curves));
    scene.instances.emplace(
        c::InstanceId{cid},
        c::InstanceDesc{.geometry = c::GeometryId{cid},
                        .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = 6u}});

    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) {
      for (const auto &d : compiled.diagnostics) {
        std::cerr << d.message << '\n';
      }
      std::cerr << "Failed to compile curve scene\n";
      return 39;
    }

    std::vector<float> ref_px, primal_px, l2_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 5u, ref_px)) return 40;
    c::IntegratorConfig primal_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 2u};
    c::IntegratorConfig l2_cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = 0u, .gdpt_reconstruct_iters = 120u};
    if (!render_with(kTestScheduler, device, *compiled.scene, primal_cfg, W, H, test_spp, 5u, primal_px)) return 41;
    if (!render_with(kTestScheduler, device, *compiled.scene, l2_cfg, W, H, test_spp, 5u, l2_px)) return 42;

    const double ref_l = lum(mean_rgb(ref_px));
    const double l2_l = lum(mean_rgb(l2_px));
    const double rmse_primal_low = compute_rmse_region(primal_px, ref_px, W, H, H / 3u, H, 0u, W);
    const double rmse_l2_low = compute_rmse_region(l2_px, ref_px, W, H, H / 3u, H, 0u, W);

    std::cout << "  curves path lum=" << ref_l
              << " | gdpt L2 lum=" << l2_l << " (rel err=" << rel_err(l2_l, ref_l) * 100.0
              << "%), lower RMSE L2=" << rmse_l2_low << " vs primal=" << rmse_primal_low << "\n";

    const double bias_tol = is_cpu ? 0.15 : 0.06;
    if (rel_err(l2_l, ref_l) > bias_tol) {
      std::cerr << "Curves GDPT luminance bias exceeded " << (bias_tol * 100.0) << "%\n";
      return 43;
    }
    if (!(rmse_l2_low < rmse_primal_low)) {
      std::cerr << "Curves GDPT L2 lower RMSE did not beat primal\n";
      return 44;
    }
    std::cout << "[PASS] Test 8: Curve geometry (reeds equivalent)\n";
  }

  return 0;
}
