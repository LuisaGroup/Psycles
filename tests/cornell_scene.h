#pragma once

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/scene.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

namespace psycles::test_support::cornell {

namespace c = psycles::scene;

[[nodiscard]] inline c::ShaderGraph diffuse_graph(psycles::Vec3f color) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(psycles::compiler::node_type::diffuse_bsdf, "diff");
  static_cast<void>(graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bsdf, "Roughness", c::SocketValue::floating(0.0f)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] inline c::ShaderGraph glossy_graph(psycles::Vec3f color, float roughness) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(psycles::compiler::node_type::glossy_bsdf, "glossy");
  static_cast<void>(graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bsdf, "Roughness", c::SocketValue::floating(roughness)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] inline c::ShaderGraph glass_graph(psycles::Vec3f color, float ior, float roughness) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(psycles::compiler::node_type::glass_bsdf, "glass");
  static_cast<void>(graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bsdf, "IOR", c::SocketValue::floating(ior)));
  static_cast<void>(graph.set_input(bsdf, "Roughness", c::SocketValue::floating(roughness)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] inline c::ShaderGraph emission_graph(psycles::Vec3f color, float strength) {
  c::ShaderGraph graph;
  const auto em = graph.add_node(psycles::compiler::node_type::emission, "em");
  static_cast<void>(graph.set_input(em, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(em, "Strength", c::SocketValue::floating(strength)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{em, "Closure"});
  return graph;
}

[[nodiscard]] inline c::ShaderGraph background_graph(psycles::Vec3f color, float strength) {
  c::ShaderGraph graph;
  const auto bg = graph.add_node(psycles::compiler::node_type::background, "bg");
  static_cast<void>(graph.set_input(bg, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bg, "Strength", c::SocketValue::floating(strength)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bg, "Closure"});
  return graph;
}

[[nodiscard]] inline c::TriangleMeshDesc make_quad(
    std::array<psycles::Vec3f, 4> verts, c::MaterialId mat_id) {
  c::TriangleMeshDesc mesh;
  mesh.positions.assign(verts.begin(), verts.end());
  mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots = {0u, 0u};
  return mesh;
}

[[nodiscard]] inline c::TriangleMeshDesc make_uv_sphere(
    psycles::Vec3f center, float radius, std::uint32_t rings,
    std::uint32_t sectors, c::MaterialId mat_id) {
  constexpr float kPi = 3.14159265358979323846f;
  c::TriangleMeshDesc mesh;
  mesh.material_slots = {mat_id};
  mesh.normals.domain = c::MeshAttributeDomain::point;
  for (std::uint32_t r = 0u; r <= rings; ++r) {
    const float theta = (static_cast<float>(r) / static_cast<float>(rings)) * kPi;
    const float st = std::sin(theta);
    const float ct = std::cos(theta);
    for (std::uint32_t s = 0u; s <= sectors; ++s) {
      const float phi = (static_cast<float>(s) / static_cast<float>(sectors)) * 2.0f * kPi;
      const float nx = st * std::cos(phi);
      const float ny = st * std::sin(phi);
      const float nz = ct;
      mesh.positions.push_back({center.x + radius * nx, center.y + radius * ny, center.z + radius * nz});
      mesh.normals.values.push_back({nx, ny, nz});
    }
  }
  const std::uint32_t stride = sectors + 1u;
  for (std::uint32_t r = 0u; r < rings; ++r) {
    for (std::uint32_t s = 0u; s < sectors; ++s) {
      const std::uint32_t i0 = r * stride + s;
      const std::uint32_t i1 = i0 + 1u;
      const std::uint32_t i2 = (r + 1u) * stride + s;
      const std::uint32_t i3 = i2 + 1u;
      if (r > 0u) {
        mesh.triangles.push_back({i0, i2, i1});
        mesh.triangle_material_slots.push_back(0u);
      }
      if (r + 1u < rings) {
        mesh.triangles.push_back({i1, i2, i3});
        mesh.triangle_material_slots.push_back(0u);
      }
    }
  }
  return mesh;
}

// The bidirectional and gradient fixtures opt in to smooth interpolation.
// NRC and ReSTIR leave triangle smoothing flags absent.
[[nodiscard]] inline c::TriangleMeshDesc make_smooth_sphere(
    psycles::Vec3f center, float radius, std::uint32_t rings,
    std::uint32_t sectors, c::MaterialId mat_id) {
  auto mesh = make_uv_sphere(center, radius, rings, sectors, mat_id);
  mesh.triangle_smooth.assign(mesh.triangles.size(), 1u);
  return mesh;
}

[[nodiscard]] inline c::SceneSnapshot make_cornell_box(bool with_glass_sphere, bool rough_glossy_floor) {
  c::SceneSnapshot scene;

  scene.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{.name = "World",
                      .shader = background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "White",
                      .shader = diffuse_graph({0.73f, 0.73f, 0.73f}),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 1u}});
  scene.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "Red",
                      .shader = diffuse_graph({0.65f, 0.05f, 0.05f}),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 2u}});
  scene.materials.emplace(
      c::MaterialId{3u},
      c::MaterialDesc{.name = "Green",
                      .shader = diffuse_graph({0.12f, 0.45f, 0.15f}),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 3u}});
  scene.materials.emplace(
      c::MaterialId{4u},
      c::MaterialDesc{.name = "Light",
                      .shader = emission_graph({1.0f, 0.92f, 0.80f}, with_glass_sphere ? 28.0f : 14.0f),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 4u}});
  scene.materials.emplace(
      c::MaterialId{5u},
      c::MaterialDesc{.name = "Glass",
                      .shader = glass_graph({0.98f, 0.99f, 1.0f}, 1.5f, 0.0f),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 5u}});
  scene.materials.emplace(
      c::MaterialId{6u},
      c::MaterialDesc{.name = "Floor",
                      .shader = rough_glossy_floor ? glossy_graph({0.75f, 0.72f, 0.68f}, 0.45f)
                                                   : diffuse_graph({0.73f, 0.73f, 0.73f}),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 6u}});

  std::uint32_t gid = 1u;
  auto add_mesh = [&](c::TriangleMeshDesc m) {
    scene.geometries.emplace(c::GeometryId{gid}, std::move(m));
    scene.instances.emplace(
        c::InstanceId{gid},
        c::InstanceDesc{.geometry = c::GeometryId{gid},
                        .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = gid - 1u}});
    ++gid;
  };

  add_mesh(make_quad({{{-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 1.0f}}}, c::MaterialId{6u}));
  add_mesh(make_quad({{{-1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}}}, c::MaterialId{1u}));
  add_mesh(make_quad({{{-1.0f, 0.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 0.0f, -1.0f}}}, c::MaterialId{1u}));
  add_mesh(make_quad({{{-1.0f, 0.0f, 1.0f}, {-1.0f, 2.0f, 1.0f}, {-1.0f, 2.0f, -1.0f}, {-1.0f, 0.0f, -1.0f}}}, c::MaterialId{2u}));
  add_mesh(make_quad({{{1.0f, 0.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 0.0f, 1.0f}}}, c::MaterialId{3u}));
  const float ls = with_glass_sphere ? 0.30f : 0.45f;
  add_mesh(make_quad({{{-ls, 1.99f, -ls}, {ls, 1.99f, -ls}, {ls, 1.99f, ls}, {-ls, 1.99f, ls}}}, c::MaterialId{4u}));

  if (with_glass_sphere) {
    add_mesh(make_uv_sphere({0.0f, 0.50f, -0.1f}, 0.46f, 20u, 32u, c::MaterialId{5u}));
  } else {
    add_mesh(make_quad({{{-0.35f, 0.0f, 0.25f}, {0.35f, 0.0f, 0.25f}, {0.35f, 0.7f, 0.25f}, {-0.35f, 0.7f, 0.25f}}}, c::MaterialId{1u}));
    add_mesh(make_quad({{{-0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, -0.35f}, {-0.35f, 0.7f, -0.35f}}}, c::MaterialId{1u}));
    add_mesh(make_quad({{{-0.35f, 0.0f, -0.35f}, {-0.35f, 0.7f, -0.35f}, {-0.35f, 0.7f, 0.25f}, {-0.35f, 0.0f, 0.25f}}}, c::MaterialId{1u}));
    add_mesh(make_quad({{{0.35f, 0.0f, 0.25f}, {0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, -0.35f}, {0.35f, 0.0f, -0.35f}}}, c::MaterialId{1u}));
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

} // namespace psycles::test_support::cornell
