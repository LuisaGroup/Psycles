#include "cornell_scene.h"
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

} // namespace

int main(int argc, char **argv) {
  Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  auto stream = device.create_stream();

  if (!check_camera_ray_out_of_coverage(device, stream)) {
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
  if (!c_empty.ok() || !c_trans.ok() || !c_mix.ok()) {
    std::cerr << "FAIL scene compilation failed\n";
    return 2;
  }

  bool all_ok = true;
  for (const auto &icfg : make_integrator_configs()) {
    all_ok = verify_integrator_film_alpha(
                 engine, *c_empty.scene, *c_trans.scene, *c_mix.scene, icfg) &&
             all_ok;
  }

  if (!all_ok) {
    return EXIT_FAILURE;
  }
  std::cout << "All 9 Film Combined.A integrator tests passed\n";
  return EXIT_SUCCESS;
}
