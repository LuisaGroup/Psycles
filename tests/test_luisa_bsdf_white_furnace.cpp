// SPDX-License-Identifier: Apache-2.0
// Full-BSDF end-to-end white furnace energy conservation test across
// RGB & Spectral (hero4), megakernel & wavefront_staged, and two incidence
// angles (15 deg near-normal and 60 deg oblique).

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
namespace b = psycles::luisa_backend;
namespace c = psycles::contract;
namespace nt = psycles::compiler::node_type;

struct TileSpec {
  const char *name;
  bool energy_preserving; // true => mean == 1 +- tol, false => 0.01 < mean <= 1 + tol
  float tol;
};

inline constexpr std::uint32_t kTiles = 26u;
inline constexpr std::array<TileSpec, kTiles> kTileSpecs{{
    // Group 1: Energy-preserving white materials
    {"Diffuse", true, 0.03f},
    {"OrenNayar_0.5", true, 0.04f},
    {"OrenNayar_1.0", true, 0.04f},
    {"Translucent", true, 0.03f},
    {"Glossy_MultiGGX_0.1", true, 0.04f},
    {"Glossy_MultiGGX_0.5", true, 0.05f},
    {"Glossy_MultiGGX_0.9", true, 0.05f},
    {"Glossy_MultiGGX_Aniso", true, 0.06f},
    {"Metallic_MultiGGX_F82", true, 0.05f},
    {"Glass_MultiGGX_0.0", true, 0.03f},
    {"Glass_MultiGGX_0.35", true, 0.05f},
    {"Glass_MultiGGX_0.75", true, 0.06f},
    {"Principled_Dielectric", true, 0.05f},
    {"Principled_Metallic_Aniso", true, 0.06f},
    {"Principled_Coat_Dielectric", true, 0.06f},
    {"Principled_Sheen_Diffuse", true, 0.06f},
    {"Principled_Transmission", true, 0.05f},
    {"Principled_ThinWall", true, 0.05f},
    {"Principled_FullStack", true, 0.07f},
    {"Mix_Diffuse_MultiGGX", true, 0.05f},
    // Group 2: Single-scatter / non-compensated materials (must not gain energy)
    {"Glossy_SingleGGX_0.6", false, 0.03f},
    {"Glossy_Beckmann_0.6", false, 0.03f},
    {"Glossy_AshikhminShirley", false, 0.03f},
    {"Sheen_Microfiber", false, 0.03f},
    {"Toon_Diffuse", false, 0.03f},
    {"Toon_Glossy", false, 0.03f},
}};

[[nodiscard]] c::MaterialDesc make_constant_bg(psycles::Vec3f color,
                                               float strength) {
  c::ShaderGraph g;
  const auto bg = g.add_node(nt::background, "bg");
  static_cast<void>(g.set_input(bg, "Color", c::SocketValue::color(color)));
  static_cast<void>(
      g.set_input(bg, "Strength", c::SocketValue::floating(strength)));
  g.set_root(c::ShaderDomain::surface, c::OutputRef{bg, "Closure"});
  return c::MaterialDesc{
      .name = "World",
      .shader = std::move(g),
      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 0u}};
}

[[nodiscard]] c::MaterialDesc make_tile_material(std::uint32_t kind,
                                                 std::uint32_t shader_idx) {
  c::ShaderGraph g;
  const std::string name = kTileSpecs[kind].name;
  c::NodeId root{};
  const auto white = c::SocketValue::color({1.0f, 1.0f, 1.0f});

  switch (kind) {
    case 0u: { // Diffuse
      root = g.add_node(nt::diffuse_bsdf, name);
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.0f)));
      break;
    }
    case 1u: { // OrenNayar_0.5
      root = g.add_node(nt::diffuse_bsdf, name);
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.5f)));
      break;
    }
    case 2u: { // OrenNayar_1.0
      root = g.add_node(nt::diffuse_bsdf, name);
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(1.0f)));
      break;
    }
    case 3u: { // Translucent
      root = g.add_node(nt::translucent_bsdf, name);
      static_cast<void>(g.set_input(root, "Color", white));
      break;
    }
    case 4u: { // Glossy_MultiGGX_0.1
      root = g.add_node(nt::glossy_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("MULTI_GGX")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.1f)));
      break;
    }
    case 5u: { // Glossy_MultiGGX_0.5
      root = g.add_node(nt::glossy_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("MULTI_GGX")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.5f)));
      break;
    }
    case 6u: { // Glossy_MultiGGX_0.9
      root = g.add_node(nt::glossy_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("MULTI_GGX")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.9f)));
      break;
    }
    case 7u: { // Glossy_MultiGGX_Aniso
      root = g.add_node(nt::glossy_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("MULTI_GGX")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.5f)));
      static_cast<void>(g.set_input(root, "Anisotropy", c::SocketValue::floating(0.7f)));
      break;
    }
    case 8u: { // Metallic_MultiGGX_F82
      root = g.add_node(nt::metallic_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("MULTI_GGX")));
      static_cast<void>(g.set_property(root, "FresnelType", c::SocketValue::string("F82")));
      static_cast<void>(g.set_input(root, "BaseColor", white));
      static_cast<void>(g.set_input(root, "EdgeTint", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.4f)));
      break;
    }
    case 9u: { // Glass_MultiGGX_0.0
      root = g.add_node(nt::glass_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("MULTI_GGX")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.0f)));
      static_cast<void>(g.set_input(root, "IOR", c::SocketValue::floating(1.5f)));
      break;
    }
    case 10u: { // Glass_MultiGGX_0.35
      root = g.add_node(nt::glass_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("MULTI_GGX")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.35f)));
      static_cast<void>(g.set_input(root, "IOR", c::SocketValue::floating(1.5f)));
      break;
    }
    case 11u: { // Glass_MultiGGX_0.75
      root = g.add_node(nt::glass_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("MULTI_GGX")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.75f)));
      static_cast<void>(g.set_input(root, "IOR", c::SocketValue::floating(1.5f)));
      break;
    }
    case 12u: { // Principled_Dielectric
      root = g.add_node(nt::principled_bsdf, name);
      static_cast<void>(g.set_input(root, "BaseColor", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.4f)));
      static_cast<void>(g.set_input(root, "SpecularIORLevel", c::SocketValue::floating(0.5f)));
      break;
    }
    case 13u: { // Principled_Metallic_Aniso
      root = g.add_node(nt::principled_bsdf, name);
      static_cast<void>(g.set_input(root, "BaseColor", white));
      static_cast<void>(g.set_input(root, "Metallic", c::SocketValue::floating(1.0f)));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.5f)));
      static_cast<void>(g.set_input(root, "Anisotropic", c::SocketValue::floating(0.6f)));
      break;
    }
    case 14u: { // Principled_Coat_Dielectric
      root = g.add_node(nt::principled_bsdf, name);
      static_cast<void>(g.set_input(root, "BaseColor", white));
      static_cast<void>(g.set_input(root, "CoatWeight", c::SocketValue::floating(1.0f)));
      static_cast<void>(g.set_input(root, "CoatRoughness", c::SocketValue::floating(0.25f)));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.5f)));
      break;
    }
    case 15u: { // Principled_Sheen_Diffuse
      root = g.add_node(nt::principled_bsdf, name);
      static_cast<void>(g.set_input(root, "BaseColor", white));
      static_cast<void>(g.set_input(root, "SheenWeight", c::SocketValue::floating(1.0f)));
      static_cast<void>(g.set_input(root, "SheenRoughness", c::SocketValue::floating(0.5f)));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.5f)));
      break;
    }
    case 16u: { // Principled_Transmission
      root = g.add_node(nt::principled_bsdf, name);
      static_cast<void>(g.set_input(root, "BaseColor", white));
      static_cast<void>(g.set_input(root, "TransmissionWeight", c::SocketValue::floating(1.0f)));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.3f)));
      static_cast<void>(g.set_input(root, "IOR", c::SocketValue::floating(1.5f)));
      break;
    }
    case 17u: { // Principled_ThinWall
      root = g.add_node(nt::principled_bsdf, name);
      static_cast<void>(g.set_input(root, "BaseColor", white));
      static_cast<void>(g.set_input(root, "TransmissionWeight", c::SocketValue::floating(1.0f)));
      static_cast<void>(g.set_input(root, "ThinWall", c::SocketValue::boolean(true)));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.25f)));
      static_cast<void>(g.set_input(root, "IOR", c::SocketValue::floating(1.5f)));
      break;
    }
    case 18u: { // Principled_FullStack
      root = g.add_node(nt::principled_bsdf, name);
      static_cast<void>(g.set_input(root, "BaseColor", white));
      static_cast<void>(g.set_input(root, "CoatWeight", c::SocketValue::floating(0.8f)));
      static_cast<void>(g.set_input(root, "CoatRoughness", c::SocketValue::floating(0.2f)));
      static_cast<void>(g.set_input(root, "SheenWeight", c::SocketValue::floating(0.7f)));
      static_cast<void>(g.set_input(root, "SheenRoughness", c::SocketValue::floating(0.5f)));
      static_cast<void>(g.set_input(root, "Metallic", c::SocketValue::floating(0.3f)));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.45f)));
      static_cast<void>(g.set_input(root, "DiffuseRoughness", c::SocketValue::floating(0.6f)));
      break;
    }
    case 19u: { // Mix_Diffuse_MultiGGX
      const auto d = g.add_node(nt::diffuse_bsdf, name + "_d");
      static_cast<void>(g.set_input(d, "Color", white));
      const auto gl = g.add_node(nt::glossy_bsdf, name + "_g");
      static_cast<void>(g.set_property(gl, "Distribution", c::SocketValue::string("MULTI_GGX")));
      static_cast<void>(g.set_input(gl, "Color", white));
      static_cast<void>(g.set_input(gl, "Roughness", c::SocketValue::floating(0.4f)));
      root = g.add_node(nt::mix_closure, name);
      static_cast<void>(g.set_input(root, "Factor", c::SocketValue::floating(0.5f)));
      static_cast<void>(g.connect(c::OutputRef{d, "Closure"}, root, "A"));
      static_cast<void>(g.connect(c::OutputRef{gl, "Closure"}, root, "B"));
      break;
    }
    case 20u: { // Glossy_SingleGGX_0.6
      root = g.add_node(nt::glossy_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("GGX")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.6f)));
      break;
    }
    case 21u: { // Glossy_Beckmann_0.6
      root = g.add_node(nt::glossy_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("BECKMANN")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.6f)));
      break;
    }
    case 22u: { // Glossy_AshikhminShirley
      root = g.add_node(nt::glossy_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("ASHIKHMIN_SHIRLEY")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.5f)));
      static_cast<void>(g.set_input(root, "Anisotropy", c::SocketValue::floating(0.6f)));
      break;
    }
    case 23u: { // Sheen_Microfiber
      root = g.add_node(nt::sheen_bsdf, name);
      static_cast<void>(g.set_property(root, "Distribution", c::SocketValue::string("MICROFIBER")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Roughness", c::SocketValue::floating(0.5f)));
      break;
    }
    case 24u: { // Toon_Diffuse
      root = g.add_node(nt::toon_bsdf, name);
      static_cast<void>(g.set_property(root, "Component", c::SocketValue::string("DIFFUSE")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Size", c::SocketValue::floating(0.6f)));
      static_cast<void>(g.set_input(root, "Smooth", c::SocketValue::floating(0.2f)));
      break;
    }
    default: { // Toon_Glossy
      root = g.add_node(nt::toon_bsdf, name);
      static_cast<void>(g.set_property(root, "Component", c::SocketValue::string("GLOSSY")));
      static_cast<void>(g.set_input(root, "Color", white));
      static_cast<void>(g.set_input(root, "Size", c::SocketValue::floating(0.5f)));
      static_cast<void>(g.set_input(root, "Smooth", c::SocketValue::floating(0.2f)));
      break;
    }
  }
  g.set_root(c::ShaderDomain::surface, c::OutputRef{root, "Closure"});
  c::MaterialDesc mat{.name = name, .shader = std::move(g)};
  c::ensure_cycles_compat(mat).shader_index = shader_idx;
  return mat;
}

[[nodiscard]] bool run(std::string_view backend, char **argv) {
  constexpr std::uint32_t kTilePx = 8u;
  constexpr std::uint32_t kRows = 2u;
  constexpr std::uint32_t kWidth = kTiles * kTilePx;
  constexpr std::uint32_t kHeight = kRows * kTilePx;
  constexpr std::uint32_t kSpp = 64u;
  constexpr std::array<float, kRows> kSlopes{{
      0.26794919f, // tan(15 deg), bottom row (near-normal)
      1.73205081f, // tan(60 deg), top row (oblique/grazing)
  }};
  constexpr std::array<const char *, kRows> kRowNames{{"15deg", "60deg"}};

  c::SceneSnapshot scene;
  scene.materials.emplace(c::MaterialId{100u},
                          make_constant_bg({1.0f, 1.0f, 1.0f}, 1.0f));
  scene.world_shader = c::MaterialId{100u};
  scene.world_sampling = c::WorldSampling::automatic;

  c::TriangleMeshDesc mesh;
  mesh.name = "FurnaceGrid";
  const float half_w = 0.5f * static_cast<float>(kTiles);
  for (std::uint32_t k = 0u; k < kTiles; ++k) {
    scene.materials.emplace(
        c::MaterialId{static_cast<std::uint64_t>(k + 1u)},
        make_tile_material(k, k + 1u));
    mesh.material_slots.push_back(
        c::MaterialId{static_cast<std::uint64_t>(k + 1u)});

    const float x0 = -half_w + static_cast<float>(k) + 0.02f;
    const float x1 = -half_w + static_cast<float>(k + 1u) - 0.02f;
    // Ortho camera has scale = kTiles, aspect = kWidth / kHeight = 13:1, so
    // visible y spans [-1, 1] when centered at y = 0. Place row 0 in [-1, 0]
    // and row 1 in [0, 1] with a small gap to avoid cross-row self-hits.
    for (std::uint32_t r = 0u; r < kRows; ++r) {
      const float yc = (r == 0u) ? -0.5f : 0.5f;
      const float y0 = yc - 0.48f;
      const float y1 = yc + 0.48f;
      const float z0 = (y0 - yc) * kSlopes[r];
      const float z1 = (y1 - yc) * kSlopes[r];
      const auto base = static_cast<std::uint32_t>(mesh.positions.size());
      mesh.positions.push_back({x0, y0, z0});
      mesh.positions.push_back({x1, y0, z0});
      mesh.positions.push_back({x1, y1, z1});
      mesh.positions.push_back({x0, y1, z1});
      mesh.triangles.push_back({base + 0u, base + 1u, base + 2u});
      mesh.triangles.push_back({base + 0u, base + 2u, base + 3u});
      mesh.triangle_material_slots.push_back(k);
      mesh.triangle_material_slots.push_back(k);
    }
  }
  scene.geometries.emplace(c::GeometryId{1u}, std::move(mesh));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{
          .geometry = c::GeometryId{1u},
          .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = 0u}});

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 5.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = cam_tfm,
                    .orthographic_scale = static_cast<float>(kTiles)});
  scene.active_camera = c::CameraId{1u};

  Context context{argv[0]};
  auto device = context.create_device(backend);

  bool all_ok = true;
  using TileMeans = std::array<std::array<std::array<float, 3u>, kTiles>, kRows>;

  for (const auto mode : {c::SpectralMode::none, c::SpectralMode::hero4}) {
    const char *mode_name = mode == c::SpectralMode::none ? "rgb" : "hero4";
    std::array<TileMeans, 2u> sched_means{};

    for (std::size_t si = 0u; si < 2u; ++si) {
      const auto scheduler = si == 0u ? b::LuisaPathScheduler::megakernel
                                      : b::LuisaPathScheduler::wavefront_staged;
      const char *sched_name =
          si == 0u ? "megakernel" : "wavefront_staged";

      b::LuisaPathTracerBackend renderer{
          Device{device.impl_shared()},
          {.next_event_estimation = true,
           .scheduler = scheduler,
           .wavefront_frame_capacity = 4096u}};
      auto compiled = renderer.compile_scene(scene);
      if (!compiled.ok()) {
        for (const auto &d : compiled.diagnostics) {
          std::cerr << "Compile diagnostic: " << d.message << '\n';
        }
        return false;
      }

      c::RenderSettings settings{.full_extent = {kWidth, kHeight},
                                 .pixel_filter = c::PixelFilter::box,
                                 .filter_width = 1.0f};
      settings.integrator.spectral_rendering = (mode != c::SpectralMode::none);
      settings.integrator.spectral_mode = mode;
      settings.integrator.max_bounces = 16;
      settings.integrator.diffuse_bounces = 16;
      settings.integrator.glossy_bounces = 16;
      settings.integrator.transmission_bounces = 16;
      settings.integrator.transparent_max_bounces = 16;
      settings.integrator.sample_clamp_direct = 0.0f;
      settings.integrator.sample_clamp_indirect = 0.0f;
      settings.integrator.direct_light_sampling =
          c::DirectLightSampling::multiple_importance_sampling;
      settings.passes = {{.kind = c::PassKind::combined, .channels = 4}};

      auto session = renderer.create_session(*compiled.scene, settings);
      if (!session) {
        std::cerr << "Failed creating white furnace session\n";
        return false;
      }
      psycles::io::MemoryOutputSink output;
      if (!session->render_samples(
              {.first = 0u, .count = kSpp, .offset = 0u, .total = kSpp},
              output)) {
        std::cerr << "render_samples failed\n";
        return false;
      }
      const auto image = output.find(c::PassKind::combined);
      if (!image) {
        std::cerr << "Missing combined output pass\n";
        return false;
      }
      for (const float v : image->pixels) {
        if (!std::isfinite(v)) {
          std::cerr << "FAIL non-finite pixel in BSDF white furnace ("
                    << mode_name << ", " << sched_name << ") on " << backend
                    << '\n';
          return false;
        }
      }

      std::cout << "BSDF White Furnace (" << mode_name << ", " << sched_name
                << ") on " << backend << '\n';
      for (std::uint32_t k = 0u; k < kTiles; ++k) {
        const auto &spec = kTileSpecs[k];
        for (std::uint32_t r = 0u; r < kRows; ++r) {
          // Image y=0 is top (row 1 = 60deg), y=kTilePx..kHeight-1 is bottom (row 0 = 15deg).
          const std::uint32_t img_row = (kRows - 1u - r);
          double sr = 0.0, sg = 0.0, sb = 0.0;
          std::uint32_t cnt = 0u;
          for (std::uint32_t py = img_row * kTilePx + 2u;
               py + 2u < (img_row + 1u) * kTilePx; ++py) {
            for (std::uint32_t px = k * kTilePx + 2u;
                 px + 2u < (k + 1u) * kTilePx; ++px) {
              const auto idx = (py * kWidth + px) * image->channels;
              sr += image->pixels[idx + 0u];
              sg += image->pixels[idx + 1u];
              sb += image->pixels[idx + 2u];
              ++cnt;
            }
          }
          const float mr = static_cast<float>(sr / cnt);
          const float mg = static_cast<float>(sg / cnt);
          const float mb = static_cast<float>(sb / cnt);
          sched_means[si][r][k] = {mr, mg, mb};

          bool pass = true;
          for (const float ch : {mr, mg, mb}) {
            if (spec.energy_preserving) {
              if (std::abs(ch - 1.0f) > spec.tol) {
                pass = false;
              }
            } else {
              if (ch <= 0.01f || ch > 1.0f + spec.tol) {
                pass = false;
              }
            }
          }
          if (!pass) {
            all_ok = false;
            std::cout << "  [FAIL] " << std::left << std::setw(28) << spec.name
                      << " " << kRowNames[r] << " rgb=(" << std::fixed
                      << std::setprecision(4) << mr << ", " << mg << ", " << mb
                      << ") tol=" << spec.tol
                      << (spec.energy_preserving ? " [==1]" : " [<=1]") << '\n';
          }
        }
      }
    }

    // Check megakernel vs wavefront_staged parity.
    for (std::uint32_t k = 0u; k < kTiles; ++k) {
      for (std::uint32_t r = 0u; r < kRows; ++r) {
        for (std::size_t ch = 0u; ch < 3u; ++ch) {
          const float diff =
              std::abs(sched_means[0][r][k][ch] - sched_means[1][r][k][ch]);
          if (diff > 0.04f) {
            all_ok = false;
            std::cout << "  [FAIL] mega/wf mismatch (" << mode_name << ") "
                      << kTileSpecs[k].name << " " << kRowNames[r]
                      << " ch=" << ch << " mega=" << sched_means[0][r][k][ch]
                      << " wf=" << sched_means[1][r][k][ch] << '\n';
          }
        }
      }
    }
  }
  return all_ok;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
    return run(backend, argv) ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::exception &e) {
    std::cerr << "Exception in test_luisa_bsdf_white_furnace: " << e.what()
              << '\n';
    return EXIT_FAILURE;
  }
}
