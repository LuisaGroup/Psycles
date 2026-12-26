#include "cornell_scene.h"
#include "../src/render/integrators/transport/ris/types.h"
#include "../src/render/sensors/bidirectional.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/io/image.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
namespace nc = psycles::compiler::node_type;
using namespace luisa::compute;
using psycles::test_support::cornell::background_graph;
using psycles::test_support::cornell::diffuse_graph;
using psycles::test_support::cornell::emission_graph;
using psycles::test_support::cornell::glass_graph;
using psycles::test_support::cornell::glossy_graph;
using psycles::test_support::cornell::make_quad;

[[nodiscard]] c::ShaderGraph transparent_graph(psycles::Vec3f color) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(nc::transparent_bsdf, "trans");
  static_cast<void>(graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph mixed_diffuse_transparent_graph(psycles::Vec3f diff_color,
                                                             float factor) {
  c::ShaderGraph graph;
  const auto diff = graph.add_node(nc::diffuse_bsdf, "diff");
  static_cast<void>(graph.set_input(diff, "Color", c::SocketValue::color(diff_color)));
  static_cast<void>(graph.set_input(diff, "Roughness", c::SocketValue::floating(0.0f)));
  const auto trans = graph.add_node(nc::transparent_bsdf, "trans");
  static_cast<void>(graph.set_input(trans, "Color", c::SocketValue::color({1.0f, 1.0f, 1.0f})));
  const auto mix = graph.add_node(nc::mix_closure, "mix");
  static_cast<void>(graph.set_input(mix, "Factor", c::SocketValue::floating(factor)));
  static_cast<void>(graph.connect(c::OutputRef{diff, "Closure"}, mix, "A"));
  static_cast<void>(graph.connect(c::OutputRef{trans, "Closure"}, mix, "B"));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{mix, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph emissive_transparent_graph(psycles::Vec3f emit_rgb) {
  c::ShaderGraph graph;
  const auto trans = graph.add_node(nc::transparent_bsdf, "trans");
  static_cast<void>(
      graph.set_input(trans, "Color", c::SocketValue::color({1.0f, 1.0f, 1.0f})));
  const auto em = graph.add_node(nc::emission, "em");
  static_cast<void>(graph.set_input(em, "Color", c::SocketValue::color(emit_rgb)));
  static_cast<void>(graph.set_input(em, "Strength", c::SocketValue::floating(1.0f)));
  const auto add = graph.add_node(nc::add_closure, "add");
  static_cast<void>(graph.connect(c::OutputRef{trans, "Closure"}, add, "A"));
  static_cast<void>(graph.connect(c::OutputRef{em, "Closure"}, add, "B"));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{add, "Closure"});
  return graph;
}

enum class RightHalfKind { empty_sky, transparent_05, mixed_50 };

[[nodiscard]] c::SceneSnapshot make_alpha_scene(RightHalfKind right_kind) {
  c::SceneSnapshot scene;
  scene.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{
          .name = "Sky",
          .shader = background_graph({0.8f, 0.4f, 0.2f}, 2.0f),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{
          .name = "LeftOpaque",
          .shader = diffuse_graph({0.70f, 0.72f, 0.75f}),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  scene.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{
          .name = "OverheadLight",
          .shader = emission_graph({1.0f, 0.95f, 0.90f}, 24.0f),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 2u}});

  std::uint32_t gid = 1u;
  auto add_quad = [&](std::array<psycles::Vec3f, 4> pts, c::MaterialId mat) {
    scene.geometries.emplace(c::GeometryId{gid}, make_quad(pts, mat));
    scene.instances.emplace(
        c::InstanceId{gid},
        c::InstanceDesc{
            .geometry = c::GeometryId{gid},
            .source_metadata = c::InstanceSourceMetadata{.object_index = gid - 1u}});
    ++gid;
  };

  // Left opaque quad covering x <= -0.08 (columns px <= 4 at 16x12), facing +Z.
  add_quad({{{-4.0f, -3.0f, 0.0f}, {-0.08f, -3.0f, 0.0f},
             {-0.08f, 3.0f, 0.0f}, {-4.0f, 3.0f, 0.0f}}},
           c::MaterialId{1u});

  // Overhead emitter outside camera frustum facing -Y, -Z to illuminate z=0 front faces.
  add_quad({{{-1.5f, 1.8f, 1.4f}, {-1.5f, 2.2f, 0.6f},
             {1.5f, 2.2f, 0.6f}, {1.5f, 1.8f, 1.4f}}},
           c::MaterialId{2u});

  if (right_kind != RightHalfKind::empty_sky) {
    const auto shader =
        right_kind == RightHalfKind::transparent_05
            ? transparent_graph({0.5f, 0.5f, 0.5f})
            : mixed_diffuse_transparent_graph({0.70f, 0.72f, 0.75f}, 0.5f);
    scene.materials.emplace(
        c::MaterialId{3u},
        c::MaterialDesc{
            .name = right_kind == RightHalfKind::transparent_05 ? "Trans05" : "Mix50",
            .shader = shader,
            .source_metadata = c::MaterialSourceMetadata{.shader_index = 3u}});
    // Right quad covering x >= +0.08 (columns px >= 11 at 16x12), facing +Z.
    add_quad({{{0.08f, -3.0f, 0.0f}, {4.0f, -3.0f, 0.0f},
               {4.0f, 3.0f, 0.0f}, {0.08f, 3.0f, 0.0f}}},
             c::MaterialId{3u});
  }

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[12] = 0.0f;
  cam_tfm.elements[13] = 0.0f;
  cam_tfm.elements[14] = 3.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{
          .projection = c::CameraProjection::perspective,
          .transform = cam_tfm,
          .field_of_view = 0.68f,
          .horizontal_field_of_view = 0.68f,
          .near_clip = 0.01f,
          .far_clip = 100.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

struct RenderedFrame {
  std::vector<float> rgba;
  std::vector<float> samples;
};

[[nodiscard]] bool run_render(b::Engine &engine,
                              const c::CompiledScene &compiled,
                              c::RenderSettings settings,
                              std::uint32_t spp,
                              std::uint32_t batch_size,
                              RenderedFrame &out) {
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u},
                     {.kind = c::PassKind::sample_count, .channels = 1u}};
  auto session = engine.create_session(compiled, settings);
  if (!session) {
    return false;
  }
  psycles::io::MemoryOutputSink sink;
  const std::uint32_t step = batch_size > 0u ? batch_size : spp;
  for (std::uint32_t s = 0u; s < spp; s += step) {
    const std::uint32_t cnt = std::min(step, spp - s);
    if (!session->render_samples({.first = s, .count = cnt, .offset = 0u, .total = spp}, sink) ||
        sink.cancelled()) {
      return false;
    }
  }
  const auto *combined = sink.find(c::PassKind::combined);
  const auto *counts = sink.find(c::PassKind::sample_count);
  const std::size_t npix =
      static_cast<std::size_t>(settings.full_extent.width) * settings.full_extent.height;
  if (!combined || !counts || combined->pixels.size() != npix * 4u ||
      counts->pixels.size() != npix) {
    return false;
  }
  for (float v : combined->pixels) {
    if (!std::isfinite(v)) {
      return false;
    }
  }
  for (float v : counts->pixels) {
    if (!std::isfinite(v)) {
      return false;
    }
  }
  out.rgba = combined->pixels;
  out.samples = counts->pixels;
  return true;
}

[[nodiscard]] bool inside_win(std::uint32_t x, std::uint32_t y, c::PixelWindow w) {
  return x >= w.x && x < w.x + w.width && y >= w.y && y < w.y + w.height;
}

[[nodiscard]] bool check_camera_ray_out_of_coverage(Device &device, Stream &stream) {
  b::detail::bidir::BidirCameraParams cam{};
  cam.cam_to_world = luisa::make_float4x4(1.0f);
  cam.world_to_cam = luisa::make_float4x4(1.0f);
  cam.raster_to_cam = luisa::make_float4x4(1.0f);
  cam.cam_to_raster = luisa::make_float4x4(1.0f);
  cam.cam_pos = luisa::make_float3(0.0f);
  cam.cam_right = luisa::make_float3(1.0f, 0.0f, 0.0f);
  cam.cam_up = luisa::make_float3(0.0f, 1.0f, 0.0f);
  cam.cam_forward = luisa::make_float3(0.0f, 0.0f, -1.0f);
  cam.near_clip = 0.01f;
  cam.far_clip = 100.0f;
  cam.is_ortho = 0u;
  cam.full_width = 16u;
  cam.full_height = 12u;
  cam.window_x = 12u;
  cam.window_y = 9u;
  cam.window_w = 8u;
  cam.window_h = 6u;
  cam.image_area = 1.0f;

  auto valid_out = device.create_buffer<luisa::uint>(48u);
  Kernel1D k = [](Var<b::detail::bidir::BidirCameraParams> c_params,
                  BufferUInt out) noexcept {
    const UInt idx = dispatch_x();
    const UInt px = idx % 8u;
    const UInt py = idx / 8u;
    const auto cr = b::detail::bidir::bidir_camera_generate_ray(
        c_params, px, py, make_float2(0.5f, 0.5f));
    out.write(idx, select(0u, 1u, cr.valid));
  };
  auto shader = device.compile(k);
  std::array<luisa::uint, 48u> host{};
  stream << shader(cam, valid_out).dispatch(48u) << valid_out.copy_to(host.data())
         << synchronize();
  for (std::uint32_t py = 0u; py < 6u; ++py) {
    for (std::uint32_t px = 0u; px < 8u; ++px) {
      const bool expected = (cam.window_x + px < cam.full_width) &&
                            (cam.window_y + py < cam.full_height);
      const std::uint32_t got = host[py * 8u + px];
      if (got != (expected ? 1u : 0u)) {
        std::cerr << "FAIL bidir_camera_generate_ray coverage mismatch at (" << px << ','
                  << py << ") expected=" << expected << " got=" << got << '\n';
        return false;
      }
    }
  }
  std::cout << "[PASS] check_camera_ray_out_of_coverage\n";
  return true;
}

[[nodiscard]] bool check_restir_vis_src_mode_30bit_roundtrip(Device &device, Stream &stream) {
  static constexpr std::array<std::uint32_t, 10u> kSrcPixCases{{
      0u,
      1u,
      0x00fffffeu,
      0x00ffffffu,
      0x01000000u,
      0x01000001u,
      0x15555555u,
      0x2aaaaaaau,
      0x3ffffffeu,
      b::detail::ris::kRestirVisMaxSrcPix,
  }};
  static constexpr std::uint32_t kNumCases =
      static_cast<std::uint32_t>(kSrcPixCases.size()) * 4u;
  auto in_src = device.create_buffer<luisa::uint>(kNumCases);
  auto in_mode = device.create_buffer<luisa::uint>(kNumCases);
  auto out_packed = device.create_buffer<luisa::uint>(kNumCases);
  auto out_src = device.create_buffer<luisa::uint>(kNumCases);
  auto out_mode = device.create_buffer<luisa::uint>(kNumCases);

  std::vector<luisa::uint> host_in_src(kNumCases);
  std::vector<luisa::uint> host_in_mode(kNumCases);
  for (std::uint32_t m = 0u; m < 4u; ++m) {
    for (std::size_t i = 0u; i < kSrcPixCases.size(); ++i) {
      const std::size_t idx = static_cast<std::size_t>(m) * kSrcPixCases.size() + i;
      host_in_src[idx] = kSrcPixCases[i];
      host_in_mode[idx] = m;
    }
  }

  Kernel1D k = [](BufferUInt src_buf, BufferUInt mode_buf, BufferUInt packed_buf,
                  BufferUInt decoded_src_buf, BufferUInt decoded_mode_buf) noexcept {
    const UInt idx = dispatch_x();
    const UInt s = src_buf.read(idx);
    const UInt m = mode_buf.read(idx);
    const UInt packed = b::detail::ris::restir_vis_pack_src_mode(s, m);
    packed_buf.write(idx, packed);
    decoded_src_buf.write(idx, b::detail::ris::restir_vis_src_pix(packed));
    decoded_mode_buf.write(idx, b::detail::ris::restir_vis_mode(packed));
  };
  auto shader = device.compile(k);
  std::vector<luisa::uint> host_packed(kNumCases);
  std::vector<luisa::uint> host_out_src(kNumCases);
  std::vector<luisa::uint> host_out_mode(kNumCases);
  stream << in_src.copy_from(host_in_src.data())
         << in_mode.copy_from(host_in_mode.data())
         << shader(in_src, in_mode, out_packed, out_src, out_mode).dispatch(kNumCases)
         << out_packed.copy_to(host_packed.data())
         << out_src.copy_to(host_out_src.data())
         << out_mode.copy_to(host_out_mode.data())
         << synchronize();

  for (std::size_t idx = 0u; idx < kNumCases; ++idx) {
    if (host_out_src[idx] != host_in_src[idx] || host_out_mode[idx] != host_in_mode[idx]) {
      std::cerr << "FAIL restir_vis 30-bit roundtrip idx=" << idx
                << " in_src=0x" << std::hex << host_in_src[idx]
                << " in_mode=" << std::dec << host_in_mode[idx]
                << " packed=0x" << std::hex << host_packed[idx]
                << " out_src=0x" << host_out_src[idx]
                << " out_mode=" << std::dec << host_out_mode[idx] << '\n';
      return false;
    }
  }
  std::cout << "[PASS] check_restir_vis_src_mode_30bit_roundtrip (" << kNumCases << " cases)\n";
  return true;
}

[[nodiscard]] std::vector<c::IntegratorConfig> make_integrator_configs() {
  std::vector<c::IntegratorConfig> cfgs;
  cfgs.push_back({.plugin_name = "path"});
  cfgs.push_back({.plugin_name = "direct_lighting"});
  cfgs.push_back({.plugin_name = "bdpt"});
  cfgs.push_back({.plugin_name = "pssmlt",
                  .mlt_bootstrap_samples = 256u,
                  .mlt_num_chains = 64u,
                  .veach_manifold_prob = 0.0f});
  cfgs.push_back({.plugin_name = "mmlt",
                  .mlt_bootstrap_samples = 256u,
                  .mlt_num_chains = 64u,
                  .veach_manifold_prob = 0.0f});
  cfgs.push_back({.plugin_name = "veach_mlt",
                  .mlt_bootstrap_samples = 256u,
                  .mlt_num_chains = 64u,
                  .veach_manifold_prob = 0.0f});
  cfgs.push_back({.plugin_name = "gdpt", .gdpt_reconstruct_mode = 2u});
  cfgs.push_back({.plugin_name = "restir_pt",
                  .restir_spatial_rounds = 1u,
                  .restir_temporal_reuse = false});
  cfgs.push_back({.plugin_name = "nrc",
                  .nrc_train_batch_size = 512u,
                  .nrc_train_steps_per_pass = 1u,
                  .nrc_warmup_steps = 2u,
                  .nrc_hash_table_log2 = 10u,
                  .nrc_mode = 0u});
  return cfgs;
}

[[nodiscard]] c::RenderSettings make_settings(const c::IntegratorConfig &icfg,
                                              std::uint32_t width,
                                              std::uint32_t height,
                                              c::PixelWindow win,
                                              bool transparent_bg,
                                              std::uint32_t seed = 42u) {
  c::RenderSettings s{.full_extent = {width, height},
                      .window = win,
                      .seed = seed,
                      .transparent_background = transparent_bg,
                      .pixel_filter = c::PixelFilter::box,
                      .filter_width = 1.0f};
  s.integrator.integrator_config = icfg;
  s.integrator.caustics_solver.clear();
  s.integrator.max_bounces = 4u;
  s.integrator.diffuse_bounces = 4u;
  s.integrator.glossy_bounces = 4u;
  s.integrator.transmission_bounces = 4u;
  s.integrator.transparent_max_bounces = 4u;
  s.integrator.direct_light_sampling =
      c::DirectLightSampling::multiple_importance_sampling;
  return s;
}

[[nodiscard]] bool verify_integrator_film_alpha(
    b::Engine &engine,
    const c::CompiledScene &c_empty,
    const c::CompiledScene &c_trans,
    const c::CompiledScene &c_mix,
    const c::IntegratorConfig &icfg) {
  constexpr std::uint32_t W = 16u;
  constexpr std::uint32_t H = 12u;
  constexpr c::PixelWindow kFull{0u, 0u, W, H};
  constexpr c::PixelWindow kCrop{2u, 2u, 12u, 8u};
  const std::string &name = icfg.plugin_name;
  bool ok = true;

  // Case (a): Opaque background (A == 1 everywhere, lit left RGB > 0, sky right RGB > 0).
  {
    RenderedFrame f;
    constexpr std::uint32_t spp = 4u;
    if (!run_render(engine, c_empty, make_settings(icfg, W, H, kFull, false),
                    spp, 0u, f)) {
      std::cerr << "FAIL [" << name << "] opaque render failed\n";
      ok = false;
    } else {
      double left_rgb_sum = 0.0;
      double right_rgb_sum = 0.0;
      bool sub_ok = true;
      for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
        for (std::uint32_t x = 0u; x < W; ++x) {
          const std::size_t idx = static_cast<std::size_t>(y) * W + x;
          if (f.samples[idx] != static_cast<float>(spp)) {
            std::cerr << "FAIL [" << name << "] opaque sample_count=" << f.samples[idx] << '\n';
            sub_ok = false;
            break;
          }
          const float a = f.rgba[idx * 4u + 3u];
          if (std::abs(a - 1.0f) > 1.0e-4f) {
            std::cerr << "FAIL [" << name << "] opaque alpha=" << a << " at (" << x << ',' << y << ")\n";
            sub_ok = false;
            break;
          }
          const double lum = f.rgba[idx * 4u + 0u] + f.rgba[idx * 4u + 1u] + f.rgba[idx * 4u + 2u];
          if (x <= 4u) left_rgb_sum += lum;
          if (x >= 11u) right_rgb_sum += lum;
        }
      }
      if (sub_ok && (left_rgb_sum <= 1.0e-2 || right_rgb_sum <= 1.0e-2)) {
        std::cerr << "FAIL [" << name << "] opaque RGB zero: left=" << left_rgb_sum
                  << " right=" << right_rgb_sum << '\n';
        sub_ok = false;
      }
      ok = sub_ok && ok;
    }
  }

  // Case (b): Transparent background + half opaque quad (left A == 1 & RGB > 0, right A == 0 & RGB == 0).
  {
    RenderedFrame half_ref;
    constexpr std::uint32_t spp = 4u;
    if (!run_render(engine, c_empty, make_settings(icfg, W, H, kFull, true),
                    spp, 0u, half_ref)) {
      std::cerr << "FAIL [" << name << "] transparent half render failed\n";
      ok = false;
    } else {
      double left_rgb_sum = 0.0;
      bool sub_ok = true;
      for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
        for (std::uint32_t x = 0u; x < W; ++x) {
          const std::size_t idx = static_cast<std::size_t>(y) * W + x;
          const float a = half_ref.rgba[idx * 4u + 3u];
          const float r = half_ref.rgba[idx * 4u + 0u];
          const float g = half_ref.rgba[idx * 4u + 1u];
          const float bch = half_ref.rgba[idx * 4u + 2u];
          if (x <= 4u) {
            if (std::abs(a - 1.0f) > 1.0e-4f) {
              std::cerr << "FAIL [" << name << "] half quad left alpha=" << a << '\n';
              sub_ok = false;
              break;
            }
            left_rgb_sum += r + g + bch;
          } else if (x >= 11u) {
            if (std::abs(a) > 1.0e-4f || std::abs(r) > 1.0e-4f ||
                std::abs(g) > 1.0e-4f || std::abs(bch) > 1.0e-4f) {
              std::cerr << "FAIL [" << name << "] half quad sky rgba=(" << r << ',' << g << ','
                        << bch << ',' << a << ") expected (0,0,0,0)\n";
              sub_ok = false;
              break;
            }
          }
        }
      }
      if (sub_ok && left_rgb_sum <= 1.0e-2) {
        std::cerr << "FAIL [" << name << "] transparent left quad RGB unexpectedly 0\n";
        sub_ok = false;
      }
      ok = sub_ok && ok;
    }
  }

  // Case (e part 1): Multi-batch 2+2 spp on transparent half scene matches single-batch 4 spp.
  {
    RenderedFrame f_split;
    constexpr std::uint32_t spp = 4u;
    if (!run_render(engine, c_empty, make_settings(icfg, W, H, kFull, true),
                    spp, 2u, f_split)) {
      std::cerr << "FAIL [" << name << "] 2+2 spp split render failed\n";
      ok = false;
    } else {
      bool sub_ok = true;
      for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
        for (std::uint32_t x = 0u; x < W; ++x) {
          const std::size_t idx = static_cast<std::size_t>(y) * W + x;
          if (f_split.samples[idx] != 4.0f) {
            std::cerr << "FAIL [" << name << "] 2+2 sample_count=" << f_split.samples[idx] << '\n';
            sub_ok = false;
            break;
          }
          if (x <= 4u || x >= 11u) {
            const float expected_a = (x <= 4u) ? 1.0f : 0.0f;
            if (std::abs(f_split.rgba[idx * 4u + 3u] - expected_a) > 1.0e-4f) {
              std::cerr << "FAIL [" << name << "] 2+2 alpha=" << f_split.rgba[idx * 4u + 3u]
                        << " expected=" << expected_a << '\n';
              sub_ok = false;
              break;
            }
          }
        }
      }
      ok = sub_ok && ok;
    }
  }

  // Case (d): Crop window active interior alpha + zero exterior alpha & sample_count.
  {
    RenderedFrame f_crop;
    constexpr std::uint32_t spp = 4u;
    if (!run_render(engine, c_empty, make_settings(icfg, W, H, kCrop, true),
                    spp, 0u, f_crop)) {
      std::cerr << "FAIL [" << name << "] crop window render failed\n";
      ok = false;
    } else {
      bool sub_ok = true;
      for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
        for (std::uint32_t x = 0u; x < W; ++x) {
          const std::size_t idx = static_cast<std::size_t>(y) * W + x;
          const bool in_c = inside_win(x, y, kCrop);
          if (f_crop.samples[idx] != (in_c ? static_cast<float>(spp) : 0.0f)) {
            std::cerr << "FAIL [" << name << "] crop sample_count mismatch\n";
            sub_ok = false;
            break;
          }
          const float a = f_crop.rgba[idx * 4u + 3u];
          if (!in_c) {
            if (a != 0.0f) {
              std::cerr << "FAIL [" << name << "] crop exterior alpha=" << a << '\n';
              sub_ok = false;
              break;
            }
          } else if (x <= 4u) {
            if (std::abs(a - 1.0f) > 1.0e-4f) {
              std::cerr << "FAIL [" << name << "] crop left alpha=" << a << '\n';
              sub_ok = false;
              break;
            }
          } else if (x >= 11u) {
            if (std::abs(a) > 1.0e-4f) {
              std::cerr << "FAIL [" << name << "] crop right alpha=" << a << '\n';
              sub_ok = false;
              break;
            }
          }
        }
      }
      ok = sub_ok && ok;
    }
  }

  // Case (c & e part 2): Deterministic 0.5-transparent surface (4 spp single & 2+2 spp).
  for (std::uint32_t bsz : {0u, 2u}) {
    RenderedFrame f_half;
    constexpr std::uint32_t spp = 4u;
    if (!run_render(engine, c_trans, make_settings(icfg, W, H, kFull, true),
                    spp, bsz, f_half)) {
      std::cerr << "FAIL [" << name << "] 0.5-transparent batch=" << bsz << " failed\n";
      ok = false;
      continue;
    }
    bool sub_ok = true;
    for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
      for (std::uint32_t x = 0u; x < W; ++x) {
        const std::size_t idx = static_cast<std::size_t>(y) * W + x;
        if (f_half.samples[idx] != 4.0f) {
          std::cerr << "FAIL [" << name << "] 0.5-transparent sample_count="
                    << f_half.samples[idx] << '\n';
          sub_ok = false;
          break;
        }
        const float a = f_half.rgba[idx * 4u + 3u];
        if (x <= 4u && std::abs(a - 1.0f) > 1.0e-4f) {
          std::cerr << "FAIL [" << name << "] 0.5-transparent left alpha=" << a << '\n';
          sub_ok = false;
          break;
        }
        if (x >= 11u && std::abs(a - 0.5f) > 5.0e-3f) {
          std::cerr << "FAIL [" << name << "] 0.5-transparent right alpha=" << a
                    << " batch=" << bsz << " expected=0.5\n";
          sub_ok = false;
          break;
        }
      }
    }
    ok = sub_ok && ok;
  }

  // Case (c2): Stochastic Mix(Diffuse, Transparent, 0.5) checks fractional alpha ~0.5.
  {
    RenderedFrame f_mix;
    constexpr std::uint32_t spp = 16u;
    if (!run_render(engine, c_mix, make_settings(icfg, W, H, kFull, true, 123u),
                    spp, 0u, f_mix)) {
      std::cerr << "FAIL [" << name << "] Mix(Diffuse,Transparent) render failed\n";
      ok = false;
    } else {
      double sum_a = 0.0;
      std::size_t cnt_a = 0u;
      for (std::uint32_t y = 0u; y < H; ++y) {
        for (std::uint32_t x = 11u; x < W; ++x) {
          const std::size_t idx = static_cast<std::size_t>(y) * W + x;
          sum_a += f_mix.rgba[idx * 4u + 3u];
          ++cnt_a;
        }
      }
      const double mean_a = sum_a / static_cast<double>(cnt_a);
      if (std::abs(mean_a - 0.5) > 0.15) {
        std::cerr << "FAIL [" << name << "] Mix(Diffuse,Transparent) mean_a=" << mean_a
                  << " expected ~0.5\n";
        ok = false;
      }
    }
  }

  if (ok) {
    std::cout << "[PASS] Film alpha integrator suite: " << name << '\n';
  } else {
    std::cerr << "[FAIL] Film alpha integrator suite: " << name << '\n';
  }
  return ok;
}

[[nodiscard]] c::SceneSnapshot make_camera_hidden_portal_scene() {
  auto scene = make_alpha_scene(RightHalfKind::empty_sky);
  scene.materials.emplace(
      c::MaterialId{4u},
      c::MaterialDesc{
          .name = "PortalEmit",
          .shader = emission_graph({0.9f, 0.9f, 1.0f}, 24.0f),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 4u}});
  scene.materials.emplace(
      c::MaterialId{5u},
      c::MaterialDesc{
          .name = "SecondaryOnlyDark",
          .shader = diffuse_graph({0.0f, 0.0f, 0.0f}),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 5u}});

  const std::uint32_t secondary_no_shadow =
      c::visibility_bit(c::RayVisibility::diffuse) |
      c::visibility_bit(c::RayVisibility::glossy) |
      c::visibility_bit(c::RayVisibility::transmission);

  // Camera=false, shadow=false emissive portal in front of the right sky half, angled toward -X,+Z.
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_quad({{{0.08f, -3.0f, 0.0f}, {3.0f, -3.0f, 1.8f},
                  {3.0f, 3.0f, 1.8f}, {0.08f, 3.0f, 0.0f}}},
                c::MaterialId{4u}));
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .visibility_mask = secondary_no_shadow,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 9u}});

  // Camera=false, shadow=false blocker placed strictly between the overhead light (y~2) and left quad (z=0).
  scene.geometries.emplace(
      c::GeometryId{11u},
      make_quad({{{-3.0f, 1.0f, 1.6f}, {-3.0f, 1.0f, -0.2f},
                  {3.0f, 1.0f, -0.2f}, {3.0f, 1.0f, 1.6f}}},
                c::MaterialId{5u}));
  scene.instances.emplace(
      c::InstanceId{11u},
      c::InstanceDesc{
          .geometry = c::GeometryId{11u},
          .visibility_mask = secondary_no_shadow,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 10u}});
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_glass_right_half_scene() {
  auto scene = make_alpha_scene(RightHalfKind::empty_sky);
  scene.materials.emplace(
      c::MaterialId{4u},
      c::MaterialDesc{
          .name = "Glass",
          .shader = glass_graph({0.95f, 0.95f, 0.95f}, 1.5f, 0.0f),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 4u}});
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_quad({{{0.08f, -3.0f, 0.0f}, {4.0f, -3.0f, 0.0f},
                  {4.0f, 3.0f, 0.0f}, {0.08f, 3.0f, 0.0f}}},
                c::MaterialId{4u}));
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .source_metadata = c::InstanceSourceMetadata{.object_index = 9u}});
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_holdout_right_half_scene() {
  auto scene = make_alpha_scene(RightHalfKind::empty_sky);
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_quad({{{0.08f, -3.0f, 0.0f}, {4.0f, -3.0f, 0.0f},
                  {4.0f, 3.0f, 0.0f}, {0.08f, 3.0f, 0.0f}}},
                c::MaterialId{1u}));
  // Case (d): DarkSky holdout right quad bounces indirect light to LeftOpaque,
  // while right pixels stay completely transparent/black (A==0, RGB==0).
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .use_holdout = true,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 9u}});
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_holdout_indirect_scene() {
  c::SceneSnapshot scene;
  scene.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{
          .name = "DarkSky",
          .shader = background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;
  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{
          .name = "WhiteDiffuse",
          .shader = diffuse_graph({0.85f, 0.85f, 0.85f}),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  scene.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{
          .name = "BackEmitter",
          .shader = emission_graph({1.0f, 0.95f, 0.90f}, 48.0f),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 2u}});

  // LeftOpaque at z=0 facing +Z (covering full left half of camera frustum up to x=-1.06).
  scene.geometries.emplace(
      c::GeometryId{1u},
      make_quad({{{-1.12f, -3.0f, 0.0f}, {-0.08f, -3.0f, 0.0f},
                  {-0.08f, 3.0f, 0.0f}, {-1.12f, 3.0f, 0.0f}}},
                c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{
          .geometry = c::GeometryId{1u},
          .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  // Emitter strictly behind z=0 (z < 0, outside left camera frustum) facing +X, +Z
  // past LeftOpaque's left edge toward the holdout quad so LeftOpaque gets zero direct light.
  scene.geometries.emplace(
      c::GeometryId{2u},
      make_quad({{{-2.8f, -2.5f, -0.10f}, {-1.8f, -2.5f, -0.60f},
                  {-1.8f, 2.5f, -0.60f}, {-2.8f, 2.5f, -0.10f}}},
                c::MaterialId{2u}));
  scene.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{
          .geometry = c::GeometryId{2u},
          .source_metadata = c::InstanceSourceMetadata{.object_index = 1u}});

  // Angled Holdout right quad covering x >= +0.08, facing -X, +Z (toward camera, emitter & LeftOpaque).
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_quad({{{0.08f, -3.0f, 0.0f}, {1.2f, -3.0f, 2.4f},
                  {1.2f, 3.0f, 2.4f}, {0.08f, 3.0f, 0.0f}}},
                c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .use_holdout = true,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 9u}});

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[12] = 0.0f;
  cam_tfm.elements[13] = 0.0f;
  cam_tfm.elements[14] = 3.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{
          .projection = c::CameraProjection::perspective,
          .transform = cam_tfm,
          .field_of_view = 0.68f,
          .horizontal_field_of_view = 0.68f,
          .near_clip = 0.01f,
          .far_clip = 100.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_camera_hidden_diffuse_scene() {
  auto scene = make_alpha_scene(RightHalfKind::empty_sky);
  const std::uint32_t secondary_no_shadow =
      c::visibility_bit(c::RayVisibility::diffuse) |
      c::visibility_bit(c::RayVisibility::glossy) |
      c::visibility_bit(c::RayVisibility::transmission);
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_quad({{{0.08f, -3.0f, 0.0f}, {4.0f, -3.0f, 0.0f},
                  {4.0f, 3.0f, 0.0f}, {0.08f, 3.0f, 0.0f}}},
                c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .visibility_mask = secondary_no_shadow,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 9u}});
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_camera_segment_shield_scene() {
  auto scene = make_alpha_scene(RightHalfKind::empty_sky);
  scene.materials.emplace(
      c::MaterialId{5u},
      c::MaterialDesc{
          .name = "ShieldBlack",
          .shader = diffuse_graph({0.0f, 0.0f, 0.0f}),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 5u}});
  // Back wall on right half visible to camera and shadows, illuminated by OverheadLight.
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_quad({{{0.08f, -3.0f, -0.3f}, {4.0f, -3.0f, -0.3f},
                  {4.0f, 3.0f, -0.3f}, {0.08f, 3.0f, -0.3f}}},
                c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .source_metadata = c::InstanceSourceMetadata{.object_index = 9u}});
  // Opaque black shield in front of the back wall: camera=true, shadow=false!
  // Light paths reaching the back wall must NOT leak through this shield to the camera via t=1.
  const std::uint32_t cam_secondary_no_shadow =
      c::visibility_bit(c::RayVisibility::camera) |
      c::visibility_bit(c::RayVisibility::diffuse) |
      c::visibility_bit(c::RayVisibility::glossy) |
      c::visibility_bit(c::RayVisibility::transmission);
  scene.geometries.emplace(
      c::GeometryId{11u},
      make_quad({{{0.08f, -3.0f, 0.2f}, {4.0f, -3.0f, 0.2f},
                  {4.0f, 3.0f, 0.2f}, {0.08f, 3.0f, 0.2f}}},
                c::MaterialId{5u}));
  scene.instances.emplace(
      c::InstanceId{11u},
      c::InstanceDesc{
          .geometry = c::GeometryId{11u},
          .visibility_mask = cam_secondary_no_shadow,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 10u}});
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_secondary_portal_only_scene() {
  c::SceneSnapshot scene;
  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{
          .name = "LeftOpaque",
          .shader = diffuse_graph({0.70f, 0.72f, 0.75f}),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  scene.materials.emplace(
      c::MaterialId{4u},
      c::MaterialDesc{
          .name = "PortalEmit",
          .shader = emission_graph({0.9f, 0.9f, 1.0f}, 24.0f),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 4u}});
  // Dark background so only indirect bounce from the camera=false portal illuminates LeftOpaque.
  scene.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{
          .name = "DarkSky",
          .shader = background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  scene.geometries.emplace(
      c::GeometryId{1u},
      make_quad({{{-4.0f, -3.0f, 0.0f}, {-0.08f, -3.0f, 0.0f},
                  {-0.08f, 3.0f, 0.0f}, {-4.0f, 3.0f, 0.0f}}},
                c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{
          .geometry = c::GeometryId{1u},
          .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  const std::uint32_t secondary_no_shadow =
      c::visibility_bit(c::RayVisibility::diffuse) |
      c::visibility_bit(c::RayVisibility::glossy) |
      c::visibility_bit(c::RayVisibility::transmission);
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_quad({{{0.08f, -3.0f, 0.0f}, {3.0f, -3.0f, 1.8f},
                  {3.0f, 3.0f, 1.8f}, {0.08f, 3.0f, 0.0f}}},
                c::MaterialId{4u}));
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .visibility_mask = secondary_no_shadow,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 9u}});

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[12] = 0.0f;
  cam_tfm.elements[13] = 0.0f;
  cam_tfm.elements[14] = 3.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{
          .projection = c::CameraProjection::perspective,
          .transform = cam_tfm,
          .field_of_view = 0.68f,
          .horizontal_field_of_view = 0.68f,
          .near_clip = 0.01f,
          .far_clip = 100.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

[[nodiscard]] bool verify_visibility_glass_and_holdout_for_suite(
    b::Engine &engine,
    const c::CompiledScene &c_portal,
    const c::CompiledScene &c_sec_only,
    const c::CompiledScene &c_glass,
    const c::CompiledScene &c_holdout,
    const c::CompiledScene &c_holdout_indirect,
    const c::CompiledScene &c_cam_hidden_diff,
    const c::CompiledScene &c_cam_shield,
    const std::vector<c::IntegratorConfig> &configs,
    std::string_view suite_label) {
  constexpr std::uint32_t W = 16u;
  constexpr std::uint32_t H = 12u;
  constexpr c::PixelWindow kFull{0u, 0u, W, H};
  bool ok = true;

  for (const auto &icfg : configs) {
    const std::string tag = icfg.plugin_name + " (" + std::string(suite_label) + ")";
    // 1. Camera-hidden, shadow-hidden portal: right sky has A==0, RGB==0; left stays illuminated.
    {
      RenderedFrame f;
      constexpr std::uint32_t spp = 8u;
      if (!run_render(engine, c_portal, make_settings(icfg, W, H, kFull, true), spp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] camera-hidden portal render failed\n";
        ok = false;
      } else {
        double left_rgb = 0.0;
        bool sub_ok = true;
        for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
          for (std::uint32_t x = 0u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float a = f.rgba[idx * 4u + 3u];
            const float r = f.rgba[idx * 4u + 0u];
            const float g = f.rgba[idx * 4u + 1u];
            const float bch = f.rgba[idx * 4u + 2u];
            if (x <= 4u) {
              if (std::abs(a - 1.0f) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] portal left alpha=" << a << '\n';
                sub_ok = false;
                break;
              }
              left_rgb += r + g + bch;
            } else if (x >= 11u) {
              if (std::abs(a) > 1.0e-4f || std::abs(r) > 1.0e-4f ||
                  std::abs(g) > 1.0e-4f || std::abs(bch) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] portal leaked to camera at (" << x << ',' << y
                          << ") rgba=(" << r << ',' << g << ',' << bch << ',' << a << ")\n";
                sub_ok = false;
                break;
              }
            }
          }
        }
        if (sub_ok && left_rgb <= 1.0e-2) {
          std::cerr << "FAIL [" << tag << "] shadow-hidden occluder blocked light: left_rgb="
                    << left_rgb << '\n';
          sub_ok = false;
        }
        ok = sub_ok && ok;
      }
    }

    // 2. Transmissive glass on transparent background: glass stays opaque (A == 1).
    {
      RenderedFrame f;
      constexpr std::uint32_t spp = 4u;
      if (!run_render(engine, c_glass, make_settings(icfg, W, H, kFull, true), spp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] glass render failed\n";
        ok = false;
      } else {
        for (std::uint32_t y = 0u; y < H; ++y) {
          bool brk = false;
          for (std::uint32_t x = 11u; x < W; ++x) {
            const float a = f.rgba[(static_cast<std::size_t>(y) * W + x) * 4u + 3u];
            if (std::abs(a - 1.0f) > 1.0e-3f) {
              std::cerr << "FAIL [" << tag << "] glass alpha=" << a << " expected 1.0\n";
              ok = false;
              brk = true;
              break;
            }
          }
          if (brk) break;
        }
      }
    }

    // 3. Holdout object even when transparent_background == false: right A == 0 and RGB == 0.
    {
      RenderedFrame f;
      constexpr std::uint32_t spp = 4u;
      if (!run_render(engine, c_holdout, make_settings(icfg, W, H, kFull, false), spp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] holdout render failed\n";
        ok = false;
      } else {
        double left_rgb = 0.0;
        bool sub_ok = true;
        for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
          for (std::uint32_t x = 0u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float a = f.rgba[idx * 4u + 3u];
            const float r = f.rgba[idx * 4u + 0u];
            const float g = f.rgba[idx * 4u + 1u];
            const float bch = f.rgba[idx * 4u + 2u];
            if (x <= 4u) {
              if (std::abs(a - 1.0f) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] holdout left alpha=" << a << '\n';
                sub_ok = false;
                break;
              }
              left_rgb += r + g + bch;
            } else if (x >= 11u) {
              if (std::abs(a) > 1.0e-4f || std::abs(r) > 1.0e-4f ||
                  std::abs(g) > 1.0e-4f || std::abs(bch) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] holdout right rgba=(" << r << ',' << g << ','
                          << bch << ',' << a << ") expected (0,0,0,0)\n";
                sub_ok = false;
                break;
              }
            }
          }
        }
        if (sub_ok && left_rgb <= 1.0e-2) {
          std::cerr << "FAIL [" << tag << "] holdout left_rgb=" << left_rgb << '\n';
          sub_ok = false;
        }
        ok = sub_ok && ok;
      }
    }

    // 4. Secondary bounces still see camera=false, shadow=false, diffuse=true emissive portal.
    if (icfg.plugin_name != "direct_lighting") {
      RenderedFrame f;
      constexpr std::uint32_t spp = 16u;
      if (!run_render(engine, c_sec_only, make_settings(icfg, W, H, kFull, true), spp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] secondary portal render failed\n";
        ok = false;
      } else {
        double left_rgb = 0.0;
        bool sub_ok = true;
        for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
          for (std::uint32_t x = 0u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float a = f.rgba[idx * 4u + 3u];
            const float r = f.rgba[idx * 4u + 0u];
            const float g = f.rgba[idx * 4u + 1u];
            const float bch = f.rgba[idx * 4u + 2u];
            if (x <= 4u) {
              left_rgb += r + g + bch;
            } else if (x >= 11u) {
              if (std::abs(a) > 1.0e-4f || std::abs(r) > 1.0e-4f ||
                  std::abs(g) > 1.0e-4f || std::abs(bch) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] sec-only portal leaked at (" << x << ',' << y
                          << ") rgba=(" << r << ',' << g << ',' << bch << ',' << a << ")\n";
                sub_ok = false;
                break;
              }
            }
          }
        }
        if (sub_ok && left_rgb <= 1.0e-2) {
          std::cerr << "FAIL [" << tag << "] secondary bounce missed camera-hidden portal: left_rgb="
                    << left_rgb << '\n';
          sub_ok = false;
        }
        ok = sub_ok && ok;
      }
    }

    // 5. Holdout object preserves indirect bounce onto LeftOpaque while staying (0,0,0,0) on right.
    if (icfg.plugin_name != "direct_lighting") {
      RenderedFrame f;
      constexpr std::uint32_t spp = 16u;
      if (!run_render(engine, c_holdout_indirect, make_settings(icfg, W, H, kFull, false), spp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] holdout_indirect render failed\n";
        ok = false;
      } else {
        double left_rgb = 0.0;
        bool sub_ok = true;
        for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
          for (std::uint32_t x = 0u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float a = f.rgba[idx * 4u + 3u];
            const float r = f.rgba[idx * 4u + 0u];
            const float g = f.rgba[idx * 4u + 1u];
            const float bch = f.rgba[idx * 4u + 2u];
            if (x <= 4u) {
              if (std::abs(a - 1.0f) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] holdout_indirect left alpha=" << a << '\n';
                sub_ok = false;
                break;
              }
              left_rgb += r + g + bch;
            } else if (x >= 11u) {
              if (std::abs(a) > 1.0e-4f || std::abs(r) > 1.0e-4f ||
                  std::abs(g) > 1.0e-4f || std::abs(bch) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] holdout_indirect right rgba=(" << r << ',' << g
                          << ',' << bch << ',' << a << ") expected (0,0,0,0)\n";
                sub_ok = false;
                break;
              }
            }
          }
        }
        if (sub_ok && left_rgb <= 1.0e-2) {
          std::cerr << "FAIL [" << tag << "] holdout indirect bounce lost: left_rgb="
                    << left_rgb << '\n';
          sub_ok = false;
        }
        ok = sub_ok && ok;
      }
    }

    // 6. Camera-hidden diffuse surface (camera=false, diffuse=true): must NOT leak via t=1 camera splat!
    {
      RenderedFrame f;
      constexpr std::uint32_t spp = 8u;
      if (!run_render(engine, c_cam_hidden_diff, make_settings(icfg, W, H, kFull, true), spp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] cam_hidden_diff render failed\n";
        ok = false;
      } else {
        double left_rgb = 0.0;
        bool sub_ok = true;
        for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
          for (std::uint32_t x = 0u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float a = f.rgba[idx * 4u + 3u];
            const float r = f.rgba[idx * 4u + 0u];
            const float g = f.rgba[idx * 4u + 1u];
            const float bch = f.rgba[idx * 4u + 2u];
            if (x <= 4u) {
              if (std::abs(a - 1.0f) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] cam_hidden_diff left alpha=" << a << '\n';
                sub_ok = false;
                break;
              }
              left_rgb += r + g + bch;
            } else if (x >= 11u) {
              if (std::abs(a) > 1.0e-4f || std::abs(r) > 1.0e-4f ||
                  std::abs(g) > 1.0e-4f || std::abs(bch) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] cam_hidden_diff right leaked rgba=("
                          << r << ',' << g << ',' << bch << ',' << a << ") expected (0,0,0,0)\n";
                sub_ok = false;
                break;
              }
            }
          }
        }
        if (sub_ok && left_rgb <= 1.0e-2) {
          std::cerr << "FAIL [" << tag << "] cam_hidden_diff left_rgb=" << left_rgb << '\n';
          sub_ok = false;
        }
        ok = sub_ok && ok;
      }
    }

    // 7. Camera-segment shield (camera=true, shadow=false black quad in front of lit back wall):
    // right half must remain (0,0,0,1), proving t=1 camera segment uses RayVisibility::camera.
    {
      RenderedFrame f;
      constexpr std::uint32_t spp = 8u;
      if (!run_render(engine, c_cam_shield, make_settings(icfg, W, H, kFull, false), spp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] cam_shield render failed\n";
        ok = false;
      } else {
        double left_rgb = 0.0;
        bool sub_ok = true;
        for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
          for (std::uint32_t x = 0u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float a = f.rgba[idx * 4u + 3u];
            const float r = f.rgba[idx * 4u + 0u];
            const float g = f.rgba[idx * 4u + 1u];
            const float bch = f.rgba[idx * 4u + 2u];
            if (x <= 4u) {
              left_rgb += r + g + bch;
            } else if (x >= 11u) {
              if (std::abs(a - 1.0f) > 1.0e-4f || std::abs(r) > 1.0e-4f ||
                  std::abs(g) > 1.0e-4f || std::abs(bch) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] cam_shield right leaked rgba=("
                          << r << ',' << g << ',' << bch << ',' << a << ") expected (0,0,0,1)\n";
                sub_ok = false;
                break;
              }
            }
          }
        }
        if (sub_ok && left_rgb <= 1.0e-2) {
          std::cerr << "FAIL [" << tag << "] cam_shield left_rgb=" << left_rgb << '\n';
          sub_ok = false;
        }
        ok = sub_ok && ok;
      }
    }
  }

  if (ok) {
    std::cout << "[PASS] Visibility, glass, and holdout suite: " << suite_label << '\n';
  }
  return ok;
}

[[nodiscard]] c::SceneSnapshot make_non_nee_reconnection_lobe_scene(
    bool rough_glossy, std::uint32_t right_occluder_vis_mask) {
  c::SceneSnapshot scene;
  scene.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{
          .name = "DarkSky",
          .shader = background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{
          .name = rough_glossy ? "ReceiverRoughGlossy" : "ReceiverLambert",
          .shader = rough_glossy ? glossy_graph({0.85f, 0.85f, 0.85f}, 0.45f)
                                 : diffuse_graph({0.80f, 0.80f, 0.80f}),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  scene.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{
          .name = "NonNeeFrontLight",
          .shader = emission_graph({1.0f, 0.96f, 0.92f}, 8.0f),
          .emission_sampling = c::EmissionSampling::none,
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 2u}});
  scene.materials.emplace(
      c::MaterialId{3u},
      c::MaterialDesc{
          .name = "BlackOccluder",
          .shader = diffuse_graph({0.0f, 0.0f, 0.0f}),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 3u}});

  const std::uint32_t secondary_all =
      c::visibility_bit(c::RayVisibility::diffuse) |
      c::visibility_bit(c::RayVisibility::glossy) |
      c::visibility_bit(c::RayVisibility::transmission) |
      c::visibility_bit(c::RayVisibility::shadow);

  // Full-frame receiver quad at z=0 facing +Z.
  scene.geometries.emplace(
      c::GeometryId{1u},
      make_quad({{{-4.0f, -3.0f, 0.0f}, {4.0f, -3.0f, 0.0f},
                  {4.0f, 3.0f, 0.0f}, {-4.0f, 3.0f, 0.0f}}},
                c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{
          .geometry = c::GeometryId{1u},
          .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  // Symmetric front emitters at z=+1.5 facing -Z (invisible to camera, NEE disabled -> BSDF non-NEE RC).
  scene.geometries.emplace(
      c::GeometryId{2u},
      make_quad({{{-1.8f, -1.8f, 1.5f}, {-1.8f, 1.8f, 1.5f},
                  {-0.10f, 1.8f, 1.5f}, {-0.10f, -1.8f, 1.5f}}},
                c::MaterialId{2u}));
  scene.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{
          .geometry = c::GeometryId{2u},
          .visibility_mask = secondary_all,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 1u}});
  scene.geometries.emplace(
      c::GeometryId{3u},
      make_quad({{{0.10f, -1.8f, 1.5f}, {0.10f, 1.8f, 1.5f},
                  {1.8f, 1.8f, 1.5f}, {1.8f, -1.8f, 1.5f}}},
                c::MaterialId{2u}));
  scene.instances.emplace(
      c::InstanceId{3u},
      c::InstanceDesc{
          .geometry = c::GeometryId{3u},
          .visibility_mask = secondary_all,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 2u}});

  // Symmetric central light-tight baffle at x=0 (camera=false) separating left and right rooms.
  scene.geometries.emplace(
      c::GeometryId{4u},
      make_quad({{{0.0f, -3.0f, 0.0f}, {0.0f, 3.0f, 0.0f},
                  {0.0f, 3.0f, 1.5f}, {0.0f, -3.0f, 1.5f}}},
                c::MaterialId{3u}));
  scene.instances.emplace(
      c::InstanceId{4u},
      c::InstanceDesc{
          .geometry = c::GeometryId{4u},
          .visibility_mask = secondary_all,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 3u}});

  // Right-half opaque black occluder at z=+0.6 (camera=false), gated by right_occluder_vis_mask.
  scene.geometries.emplace(
      c::GeometryId{5u},
      make_quad({{{0.01f, -3.0f, 0.6f}, {4.0f, -3.0f, 0.6f},
                  {4.0f, 3.0f, 0.6f}, {0.01f, 3.0f, 0.6f}}},
                c::MaterialId{3u}));
  scene.instances.emplace(
      c::InstanceId{5u},
      c::InstanceDesc{
          .geometry = c::GeometryId{5u},
          .visibility_mask = right_occluder_vis_mask,
          .source_metadata = c::InstanceSourceMetadata{.object_index = 4u}});

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[12] = 0.0f;
  cam_tfm.elements[13] = 0.0f;
  cam_tfm.elements[14] = 3.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{
          .projection = c::CameraProjection::perspective,
          .transform = cam_tfm,
          .field_of_view = 0.68f,
          .horizontal_field_of_view = 0.68f,
          .near_clip = 0.01f,
          .far_clip = 100.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

[[nodiscard]] bool verify_non_nee_reconnection_lobe_visibility(
    b::Engine &engine,
    const std::vector<c::IntegratorConfig> &cfgs,
    std::string_view suite_label) {
  constexpr std::uint32_t W = 16u;
  constexpr std::uint32_t H = 12u;
  constexpr c::PixelWindow kFull{0u, 0u, W, H};
  constexpr std::uint32_t kSpp = 32u;

  const std::uint32_t vis_diff = c::visibility_bit(c::RayVisibility::diffuse);
  const std::uint32_t vis_glos = c::visibility_bit(c::RayVisibility::glossy);
  const std::uint32_t vis_trns = c::visibility_bit(c::RayVisibility::transmission);

  struct LobeCase {
    const char *label;
    bool rough_glossy;
    std::uint32_t occluder_vis;
    bool expect_right_blocked;
  };
  const std::array<LobeCase, 4u> cases{{
      {"lambert_ignore_trans_glossy", false, vis_trns | vis_glos, false},
      {"lambert_block_diffuse", false, vis_diff, true},
      {"rough_glossy_ignore_trans_diffuse", true, vis_trns | vis_diff, false},
      {"rough_glossy_block_glossy", true, vis_glos, true},
  }};

  bool ok = true;
  for (const auto &lc : cases) {
    const auto cs = engine.compile_scene(
        make_non_nee_reconnection_lobe_scene(lc.rough_glossy, lc.occluder_vis));
    if (!cs.ok()) {
      std::cerr << "FAIL non-NEE lobe scene compile failed for " << lc.label << '\n';
      return false;
    }
    for (const auto &icfg : cfgs) {
      const std::string tag = icfg.plugin_name + "/" + lc.label + " (" + std::string(suite_label) + ")";
      auto settings = make_settings(icfg, W, H, kFull, false);
      settings.integrator.direct_light_sampling =
          c::DirectLightSampling::forward_path_tracing;
      RenderedFrame f;
      if (!run_render(engine, *cs.scene, settings, kSpp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] render failed\n";
        ok = false;
        continue;
      }
      double left_sum = 0.0;
      double right_sum = 0.0;
      std::size_t left_n = 0u;
      std::size_t right_n = 0u;
      for (std::uint32_t y = 0u; y < H; ++y) {
        for (std::uint32_t x = 0u; x < W; ++x) {
          const std::size_t idx = static_cast<std::size_t>(y) * W + x;
          const double rgb = static_cast<double>(f.rgba[idx * 4u + 0u]) +
                             f.rgba[idx * 4u + 1u] +
                             f.rgba[idx * 4u + 2u];
          if (x <= 4u) {
            left_sum += rgb;
            ++left_n;
          } else if (x >= 11u) {
            right_sum += rgb;
            ++right_n;
          }
        }
      }
      const double left_mean = left_sum / static_cast<double>(left_n);
      const double right_mean = right_sum / static_cast<double>(right_n);
      if (!(left_mean > 0.05)) {
        std::cerr << "FAIL [" << tag << "] left_mean too dim: " << left_mean << '\n';
        ok = false;
      } else if (lc.expect_right_blocked) {
        const double max_allowed =
            icfg.plugin_name == "gdpt" ? (0.05 * left_mean) : 1.0e-4;
        if (right_mean > max_allowed) {
          std::cerr << "FAIL [" << tag << "] expected right blocked: left_mean=" << left_mean
                    << " right_mean=" << right_mean << " max=" << max_allowed << '\n';
          ok = false;
        }
      } else {
        const double ratio = right_mean / left_mean;
        if (!(right_mean > 0.05) || ratio < 0.65 || ratio > 1.45) {
          std::cerr << "FAIL [" << tag << "] expected symmetric unoccluded right: left_mean="
                    << left_mean << " right_mean=" << right_mean << " ratio=" << ratio << '\n';
          ok = false;
        }
      }
    }
  }
  if (ok) {
    std::cout << "[PASS] Non-NEE reconnection lobe visibility suite: " << suite_label << '\n';
  }
  return ok;
}

[[nodiscard]] c::SceneSnapshot make_emissive_transparent_right_half_scene() {
  auto scene = make_alpha_scene(RightHalfKind::empty_sky);
  scene.materials.emplace(
      c::MaterialId{3u},
      c::MaterialDesc{
          .name = "EmissiveTransparent",
          .shader = emissive_transparent_graph({0.42f, 0.24f, 0.12f}),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 3u}});
  // Right quad covering x >= +0.30 (columns px >= 11, separated from LeftOpaque by an empty sky gap at x=8..9):
  // Alpha == 0.0 via transparent_bsdf(1,1,1), with real additive emission (0.42, 0.24, 0.12).
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_quad({{{0.30f, -3.0f, 0.0f}, {4.0f, -3.0f, 0.0f},
                  {4.0f, 3.0f, 0.0f}, {0.30f, 3.0f, 0.0f}}},
                c::MaterialId{3u}));
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .source_metadata = c::InstanceSourceMetadata{.object_index = 9u}});
  return scene;
}

[[nodiscard]] bool verify_gdpt_poisson_transparent_boundary(
    b::Engine &engine,
    const c::CompiledScene &c_empty,
    const c::CompiledScene &c_holdout,
    const c::CompiledScene &c_mix,
    const c::CompiledScene &c_emissive_trans,
    std::string_view suite_label) {
  constexpr std::uint32_t W = 16u;
  constexpr std::uint32_t H = 12u;
  constexpr c::PixelWindow kFull{0u, 0u, W, H};
  constexpr std::uint32_t kSpp = 16u;

  struct ReconMode {
    const char *name;
    std::uint32_t mode;
  };
  const std::array<ReconMode, 2u> modes{{
      {"L2", 0u},
      {"L1", 1u},
  }};

  const c::IntegratorConfig path_cfg{.plugin_name = "path"};
  RenderedFrame path_mix;
  RenderedFrame path_et;
  if (!run_render(engine, c_mix, make_settings(path_cfg, W, H, kFull, true), kSpp, 0u, path_mix) ||
      !run_render(engine, c_emissive_trans, make_settings(path_cfg, W, H, kFull, true),
                  kSpp, 0u, path_et)) {
    std::cerr << "FAIL [gdpt_poisson/" << suite_label << "] path reference render failed\n";
    return false;
  }

  double path_mix_right_rgb = 0.0;
  for (std::uint32_t y = 0u; y < H; ++y) {
    for (std::uint32_t x = 11u; x < W; ++x) {
      const std::size_t idx = static_cast<std::size_t>(y) * W + x;
      path_mix_right_rgb += static_cast<double>(path_mix.rgba[idx * 4u + 0u]) +
                            path_mix.rgba[idx * 4u + 1u] +
                            path_mix.rgba[idx * 4u + 2u];
    }
  }
  path_mix_right_rgb /= static_cast<double>(H * (W - 11u));

  bool ok = true;
  for (const auto &rm : modes) {
    const c::IntegratorConfig gdpt_cfg{.plugin_name = "gdpt",
                                       .gdpt_reconstruct_mode = rm.mode,
                                       .gdpt_reconstruct_iters = 120u};
    const std::string tag =
        std::string("gdpt_") + rm.name + " (" + std::string(suite_label) + ")";

    // 1. Empty sky (transparent_background=true): right half x >= 8 must stay (0,0,0,0).
    {
      RenderedFrame f;
      if (!run_render(engine, c_empty, make_settings(gdpt_cfg, W, H, kFull, true), kSpp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] c_empty render failed\n";
        ok = false;
      } else {
        double left_rgb = 0.0;
        bool sub_ok = true;
        for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
          for (std::uint32_t x = 0u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float r = f.rgba[idx * 4u + 0u];
            const float g = f.rgba[idx * 4u + 1u];
            const float bch = f.rgba[idx * 4u + 2u];
            const float a = f.rgba[idx * 4u + 3u];
            if (x <= 4u) {
              if (std::abs(a - 1.0f) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] empty left alpha=" << a << '\n';
                sub_ok = false;
                break;
              }
              left_rgb += r + g + bch;
            } else if (x >= 8u) {
              if (std::abs(a) > 1.0e-5f || std::abs(r) > 1.0e-6f ||
                  std::abs(g) > 1.0e-6f || std::abs(bch) > 1.0e-6f) {
                std::cerr << "FAIL [" << tag << "] empty right bleed at (" << x << ',' << y
                          << ") rgba=(" << r << ',' << g << ',' << bch << ',' << a
                          << ") expected (0,0,0,0)\n";
                sub_ok = false;
                break;
              }
            }
          }
        }
        if (sub_ok && left_rgb <= 1.0e-2) {
          std::cerr << "FAIL [" << tag << "] empty left_rgb=" << left_rgb << '\n';
          sub_ok = false;
        }
        ok = sub_ok && ok;
      }
    }

    // 2. Holdout right half (transparent_background=false): right x >= 9 must stay (0,0,0,0).
    {
      RenderedFrame f;
      if (!run_render(engine, c_holdout, make_settings(gdpt_cfg, W, H, kFull, false),
                      kSpp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] c_holdout render failed\n";
        ok = false;
      } else {
        double left_rgb = 0.0;
        bool sub_ok = true;
        for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
          for (std::uint32_t x = 0u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float r = f.rgba[idx * 4u + 0u];
            const float g = f.rgba[idx * 4u + 1u];
            const float bch = f.rgba[idx * 4u + 2u];
            const float a = f.rgba[idx * 4u + 3u];
            if (x <= 4u) {
              if (std::abs(a - 1.0f) > 1.0e-4f) {
                std::cerr << "FAIL [" << tag << "] holdout left alpha=" << a << '\n';
                sub_ok = false;
                break;
              }
              left_rgb += r + g + bch;
            } else if (x >= 9u) {
              if (std::abs(a) > 1.0e-5f || std::abs(r) > 1.0e-6f ||
                  std::abs(g) > 1.0e-6f || std::abs(bch) > 1.0e-6f) {
                std::cerr << "FAIL [" << tag << "] holdout right bleed at (" << x << ',' << y
                          << ") rgba=(" << r << ',' << g << ',' << bch << ',' << a
                          << ") expected (0,0,0,0)\n";
                sub_ok = false;
                break;
              }
            }
          }
        }
        if (sub_ok && left_rgb <= 1.0e-2) {
          std::cerr << "FAIL [" << tag << "] holdout left_rgb=" << left_rgb << '\n';
          sub_ok = false;
        }
        ok = sub_ok && ok;
      }
    }

    // 3. Partial alpha Mix(Diffuse, Transparent) (0 < A < 1): must keep pre-weighted RGB vs path.
    {
      RenderedFrame f;
      if (!run_render(engine, c_mix, make_settings(gdpt_cfg, W, H, kFull, true), kSpp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] c_mix render failed\n";
        ok = false;
      } else {
        double sum_a = 0.0;
        double sum_rgb = 0.0;
        std::size_t cnt = 0u;
        for (std::uint32_t y = 0u; y < H; ++y) {
          for (std::uint32_t x = 11u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            sum_rgb += static_cast<double>(f.rgba[idx * 4u + 0u]) +
                       f.rgba[idx * 4u + 1u] +
                       f.rgba[idx * 4u + 2u];
            sum_a += f.rgba[idx * 4u + 3u];
            ++cnt;
          }
        }
        const double mean_a = sum_a / static_cast<double>(cnt);
        const double mean_rgb = sum_rgb / static_cast<double>(cnt);
        const double rel_diff =
            std::abs(mean_rgb - path_mix_right_rgb) / std::max(path_mix_right_rgb, 1.0e-6);
        if (std::abs(mean_a - 0.5) > 0.15 || !(path_mix_right_rgb > 0.05) || rel_diff > 0.15) {
          std::cerr << "FAIL [" << tag << "] mix right mean_a=" << mean_a
                    << " mean_rgb=" << mean_rgb << " path_rgb=" << path_mix_right_rgb
                    << " rel_diff=" << rel_diff << '\n';
          ok = false;
        }
      }
    }

    // 4. Emissive+Transparent (Alpha == 0 with real additive RGB): must preserve RGB != 0!
    {
      RenderedFrame f;
      if (!run_render(engine, c_emissive_trans, make_settings(gdpt_cfg, W, H, kFull, true),
                      kSpp, 0u, f)) {
        std::cerr << "FAIL [" << tag << "] c_emissive_trans render failed\n";
        ok = false;
      } else {
        bool sub_ok = true;
        for (std::uint32_t y = 0u; y < H && sub_ok; ++y) {
          for (std::uint32_t x = 11u; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float a = f.rgba[idx * 4u + 3u];
            const float r = f.rgba[idx * 4u + 0u];
            const float g = f.rgba[idx * 4u + 1u];
            const float bch = f.rgba[idx * 4u + 2u];
            const float pr = path_et.rgba[idx * 4u + 0u];
            const float pg = path_et.rgba[idx * 4u + 1u];
            const float pb = path_et.rgba[idx * 4u + 2u];
            if (std::abs(a) > 1.0e-4f || std::abs(r - 0.42f) > 2.0e-2f ||
                std::abs(g - 0.24f) > 2.0e-2f || std::abs(bch - 0.12f) > 2.0e-2f ||
                std::abs(r - pr) > 2.0e-2f || std::abs(g - pg) > 2.0e-2f ||
                std::abs(bch - pb) > 2.0e-2f) {
              std::cerr << "FAIL [" << tag << "] emissive_trans right (" << x << ',' << y
                        << ") rgba=(" << r << ',' << g << ',' << bch << ',' << a
                        << ") path_rgb=(" << pr << ',' << pg << ',' << pb << ")\n";
              sub_ok = false;
              break;
            }
          }
        }
        ok = sub_ok && ok;
      }
    }
  }
  if (ok) {
    std::cout << "[PASS] GDPT Poisson transparent boundary suite: " << suite_label << '\n';
  }
  return ok;
}

} // namespace

int main(int argc, char **argv) {
  Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  auto stream = device.create_stream();

  if (!check_camera_ray_out_of_coverage(device, stream) ||
      !check_restir_vis_src_mode_30bit_roundtrip(device, stream)) {
    return 1;
  }

  b::Engine engine{
      luisa::compute::Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::PathScheduler::wavefront_staged,
       .wavefront_frame_capacity = 256u,
       .wavefront_tail_megakernel_threshold = 0u}};

  const auto c_empty = engine.compile_scene(make_alpha_scene(RightHalfKind::empty_sky));
  const auto c_trans = engine.compile_scene(make_alpha_scene(RightHalfKind::transparent_05));
  const auto c_mix = engine.compile_scene(make_alpha_scene(RightHalfKind::mixed_50));
  const auto c_portal = engine.compile_scene(make_camera_hidden_portal_scene());
  const auto c_sec_only = engine.compile_scene(make_secondary_portal_only_scene());
  const auto c_glass = engine.compile_scene(make_glass_right_half_scene());
  const auto c_holdout = engine.compile_scene(make_holdout_right_half_scene());
  const auto c_holdout_indirect = engine.compile_scene(make_holdout_indirect_scene());
  const auto c_cam_hidden_diff = engine.compile_scene(make_camera_hidden_diffuse_scene());
  const auto c_cam_shield = engine.compile_scene(make_camera_segment_shield_scene());
  const auto c_emissive_trans =
      engine.compile_scene(make_emissive_transparent_right_half_scene());
  if (!c_empty.ok() || !c_trans.ok() || !c_mix.ok() ||
      !c_portal.ok() || !c_sec_only.ok() || !c_glass.ok() || !c_holdout.ok() ||
      !c_holdout_indirect.ok() || !c_cam_hidden_diff.ok() || !c_cam_shield.ok() ||
      !c_emissive_trans.ok()) {
    std::cerr << "FAIL scene compilation failed\n";
    return 2;
  }

  auto cfgs = make_integrator_configs();
  bool all_ok = true;
  for (const auto &icfg : cfgs) {
    all_ok = verify_integrator_film_alpha(
                 engine, *c_empty.scene, *c_trans.scene, *c_mix.scene, icfg) &&
             all_ok;
  }

  cfgs.push_back({.plugin_name = "nrc",
                  .nrc_train_batch_size = 512u,
                  .nrc_train_steps_per_pass = 1u,
                  .nrc_warmup_steps = 2u,
                  .nrc_hash_table_log2 = 10u,
                  .nrc_mode = 2u});
  all_ok = verify_visibility_glass_and_holdout_for_suite(
               engine, *c_portal.scene, *c_sec_only.scene, *c_glass.scene, *c_holdout.scene,
               *c_holdout_indirect.scene, *c_cam_hidden_diff.scene, *c_cam_shield.scene,
               cfgs, "wavefront_staged") &&
           all_ok;

  b::Engine queued_engine{
      luisa::compute::Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::PathScheduler::wavefront,
       .wavefront_frame_capacity = 256u,
       .wavefront_tail_megakernel_threshold = 0u}};
  std::vector<c::IntegratorConfig> queued_cfgs;
  queued_cfgs.push_back({.plugin_name = "gdpt", .gdpt_reconstruct_mode = 2u});
  queued_cfgs.push_back({.plugin_name = "restir_pt",
                         .restir_spatial_rounds = 1u,
                         .restir_temporal_reuse = false});
  all_ok = verify_visibility_glass_and_holdout_for_suite(
               queued_engine, *c_portal.scene, *c_sec_only.scene, *c_glass.scene, *c_holdout.scene,
               *c_holdout_indirect.scene, *c_cam_hidden_diff.scene, *c_cam_shield.scene,
               queued_cfgs, "wavefront_queued") &&
           all_ok;

  std::vector<c::IntegratorConfig> staged_lobe_cfgs;
  staged_lobe_cfgs.push_back({.plugin_name = "path"});
  staged_lobe_cfgs.push_back({.plugin_name = "gdpt",
                              .gdpt_reconstruct_mode = 0u,
                              .gdpt_reconstruct_iters = 120u});
  staged_lobe_cfgs.push_back({.plugin_name = "restir_pt",
                              .restir_spatial_rounds = 2u,
                              .restir_temporal_reuse = true});
  all_ok = verify_non_nee_reconnection_lobe_visibility(
               engine, staged_lobe_cfgs, "wavefront_staged") &&
           all_ok;

  std::vector<c::IntegratorConfig> queued_lobe_cfgs;
  queued_lobe_cfgs.push_back({.plugin_name = "gdpt",
                              .gdpt_reconstruct_mode = 0u,
                              .gdpt_reconstruct_iters = 120u});
  queued_lobe_cfgs.push_back({.plugin_name = "restir_pt",
                              .restir_spatial_rounds = 2u,
                              .restir_temporal_reuse = true});
  all_ok = verify_non_nee_reconnection_lobe_visibility(
               queued_engine, queued_lobe_cfgs, "wavefront_queued") &&
           all_ok;

  all_ok = verify_gdpt_poisson_transparent_boundary(
               engine, *c_empty.scene, *c_holdout.scene, *c_mix.scene, *c_emissive_trans.scene,
               "wavefront_staged") &&
           all_ok;
  all_ok = verify_gdpt_poisson_transparent_boundary(
               queued_engine, *c_empty.scene, *c_holdout.scene, *c_mix.scene,
               *c_emissive_trans.scene, "wavefront_queued") &&
           all_ok;

  if (!all_ok) {
    return EXIT_FAILURE;
  }
  std::cout << "All 9 Film Combined.A integrator tests passed\n";
  return EXIT_SUCCESS;
}
