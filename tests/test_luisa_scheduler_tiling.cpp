#include "../src/render/schedule/scheduler_tiling.h"
#include "../src/render/schedule/sorting/resume.h"
#include "../src/render/schedule/sorting/ray_key.h"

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
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
using namespace luisa::compute;

void require(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}

void verify_spatial_ray_keys(Device &device) {
  using b::detail::parse_main_ray_order;
  static_assert(parse_main_ray_order("off") == false);
  static_assert(parse_main_ray_order("main") == true);
  static_assert(!parse_main_ray_order("shadow").has_value());
  static_assert(!parse_main_ray_order("both").has_value());
  using luisa::make_float3;
  const std::array origins{
      make_float3(-20.f), make_float3(-20.f), make_float3(-20.f), make_float3(-20.f),
      make_float3(-6.5f, -7.5f, -7.5f), make_float3(-7.5f, -6.5f, -7.5f),
      make_float3(-7.5f, -7.5f, -6.5f), make_float3(0.5f, -7.5f, -7.5f),
      make_float3(20.f), make_float3(20.f)};
  const std::array directions{
      make_float3(0, 0, 1), make_float3(0, 0, -1), make_float3(1, 0, 0), make_float3(-1, 0, 0),
      make_float3(0, 1, 0), make_float3(0, -1, 0), make_float3(0, 0, 1), make_float3(0, 0, 1),
      make_float3(-1, 1, -1), make_float3(-2, 2, -2)};
  const std::array expected{0x88u, 0xffu, 0x8fu, 0x80u, 0x1f8u, 0x208u, 0x488u, 0x20088u,
                            0xfffd2u, 0xfffd2u};
  const b::detail::RaySpatialGrid grid{make_float3(-8.f), make_float3(1.f / 16.f)};
  const auto count = static_cast<unsigned>(origins.size());
  auto origin_buffer = device.create_buffer<luisa::float3>(count);
  auto direction_buffer = device.create_buffer<luisa::float3>(count);
  auto key_buffer = device.create_buffer<luisa::uint>(count);
  Kernel1D kernel = [&] {
    const auto i = dispatch_x();
    key_buffer->write(i, b::detail::spatial_ray_key(grid, origin_buffer->read(i), direction_buffer->read(i)));
  };
  auto shader = device.compile(kernel);
  auto stream = device.create_stream();
  std::array<unsigned, expected.size()> keys{};
  stream << origin_buffer.copy_from(origins.data()) << direction_buffer.copy_from(directions.data())
         << shader().dispatch(count) << key_buffer.copy_to(keys.data()) << synchronize();
  require(keys == expected, "Incorrect Morton origin or octahedral direction keys");
}

void verify_tiling_math() {
  using b::detail::SchedulerTilePlan;
  using b::detail::VspgSampleMilestonePlan;

  // Wide row fallback: 8192x4 @ 32 spp with 131072 watchdog bound (1 row = 262144 > 131072):
  // slice_spp = 16 -> 1 row/tile * 8192 px * 16 spp = 131072 <= bound -> 4 rows * 2 slices = 8 tiles.
  const auto wide =
      SchedulerTilePlan::make_megakernel(8192u, 4u, 5u, 32u, 131072u);
  require(wide.size() == 8u, "8192x4 @ 32 spp under 131072 should yield 8 tiles");
  std::uint64_t wide_work = 0u;
  for (const auto &t : wide) {
    require(t.row_count == 1u && t.pixel_count == 8192u &&
                t.sample_count == 16u &&
                static_cast<std::uint64_t>(t.pixel_count) * t.sample_count <=
                    131072ull,
            "unexpected wide-row slice shape");
    wide_work += static_cast<std::uint64_t>(t.pixel_count) * t.sample_count;
  }
  require(wide_work == 8192ull * 4ull * 32ull,
          "wide-row tiles did not cover full pixel-sample domain");

  // Wavefront overflow split: 4096x4096 @ 256 spp > UINT32_MAX (~4.29e9) splits cleanly.
  const auto overflow =
      SchedulerTilePlan::make_wavefront(4096u, 4096u, 0u, 256u);
  require(overflow.size() >= 2u,
          "4096x4096 @ 256 spp must split on uint32 work-count overflow");
  std::uint64_t total_work = 0u;
  for (const auto &t : overflow) {
    const auto w = static_cast<std::uint64_t>(t.pixel_count) * t.sample_count;
    require(w > 0u &&
                w <= static_cast<std::uint64_t>(
                         std::numeric_limits<std::uint32_t>::max()),
            "wavefront overflow tile still exceeded uint32 work count");
    total_work += w;
  }
  require(total_work == 4096ull * 4096ull * 256ull,
          "wavefront overflow split did not preserve total pixel-sample work");

  // Wavefront non-overflow: single tile regardless of megakernel watchdog.
  const auto single = SchedulerTilePlan::make_wavefront(1920u, 1080u, 0u, 256u);
  require(single.size() == 1u && single.front().row_count == 1080u &&
              single.front().sample_count == 256u,
          "wavefront split work that fits in uint32");

  // VSPG milestones: 1 + 1 + 2 + 4 = 8.
  const auto vspg = VspgSampleMilestonePlan::make(0u, 8u, 0u, 8u);
  require(vspg.size() == 4u && vspg[0].count == 1u && vspg[1].count == 1u &&
              vspg[2].count == 2u && vspg[3].count == 4u,
          "unexpected VSPG milestone batch counts");
}

[[nodiscard]] c::SceneSnapshot make_tiling_scene() {
  c::SceneSnapshot scene;

  c::ShaderGraph bg;
  const auto bg_n = bg.add_node(psycles::compiler::node_type::background, "bg");
  static_cast<void>(
      bg.set_input(bg_n, "Color", c::SocketValue::color({0.3f, 0.4f, 0.6f})));
  static_cast<void>(
      bg.set_input(bg_n, "Strength", c::SocketValue::floating(1.0f)));
  bg.set_root(c::ShaderDomain::surface, c::OutputRef{bg_n, "Closure"});
  scene.materials.emplace(c::MaterialId{10u},
                          c::MaterialDesc{.name = "World",
                                          .shader = std::move(bg),
                                          .source_metadata = ::psycles::scene::MaterialSourceMetadata{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  c::ShaderGraph diff;
  const auto d_n =
      diff.add_node(psycles::compiler::node_type::diffuse_bsdf, "diff");
  static_cast<void>(diff.set_input(
      d_n, "Color", c::SocketValue::color({0.75f, 0.35f, 0.25f})));
  static_cast<void>(
      diff.set_input(d_n, "Roughness", c::SocketValue::floating(0.0f)));
  diff.set_root(c::ShaderDomain::surface, c::OutputRef{d_n, "Closure"});
  scene.materials.emplace(c::MaterialId{1u},
                          c::MaterialDesc{.name = "Diff",
                                          .shader = std::move(diff),
                                          .source_metadata = ::psycles::scene::MaterialSourceMetadata{.shader_index = 1u}});

  c::TriangleMeshDesc mesh;
  mesh.positions = {{-0.8f, -0.8f, 0.0f},
                    {0.8f, -0.8f, 0.0f},
                    {0.0f, 0.9f, 0.2f}};
  mesh.triangles = {{0u, 1u, 2u}};
  mesh.material_slots = {c::MaterialId{1u}};
  mesh.triangle_material_slots = {0u};
  scene.geometries.emplace(c::GeometryId{1u}, std::move(mesh));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u}, .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 0u}});

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 2.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = cam_tfm,
                    .orthographic_scale = 2.2f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

[[nodiscard]] std::vector<float> render_chunks(
    Device &device, const c::CompiledScene &compiled,
    b::PathScheduler scheduler, std::uint32_t width, std::uint32_t height,
    c::PixelWindow window, std::uint32_t total_spp, std::uint32_t chunk_size,
    bool extra_passes = false) {
  b::Engine renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = scheduler,
       .wavefront_frame_capacity = 2048u}};
  c::RenderSettings settings{.full_extent = {width, height},
                             .window = window,
                             .seed = 19u,
                             .pixel_filter = c::PixelFilter::box,
                             .filter_width = 1.0f};
  settings.integrator.max_bounces = 3u;
  settings.integrator.diffuse_bounces = 3u;
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};
  if (extra_passes) {
    settings.passes.push_back({.kind = c::PassKind::normal, .channels = 3u});
    settings.passes.push_back({.kind = c::PassKind::sample_count, .channels = 1u});
  }

  auto session = renderer.create_session(compiled, settings);
  require(session != nullptr, "failed to create session for tiling test");
  psycles::io::MemoryOutputSink output;
  psycles::io::MemoryOutputSink partial;
  for (std::uint32_t offset = 0u; offset < total_spp;) {
    const auto step = std::min(chunk_size, total_spp - offset);
    const bool is_last = (offset + step) >= total_spp;
    require(session->render_samples({.first = offset,
                                     .count = step,
                                     .offset = 0u,
                                     .total = total_spp},
                                    is_last ? output : partial),
            "render_samples failed during chunked render");
    offset += step;
  }
  const auto tile = output.find(c::PassKind::combined);
  require(tile != nullptr, "missing combined pass");
  if (extra_passes) {
    auto packed = tile->pixels;
    for (const auto pass : {c::PassKind::normal, c::PassKind::sample_count}) {
      const auto *image = output.find(pass);
      require(image != nullptr, "missing film readback pass");
      packed.insert(packed.end(), image->pixels.begin(), image->pixels.end());
    }
    return packed;
  }
  return tile->pixels;
}

} // namespace

int main(int argc, char **argv) {
  try {
    verify_tiling_math();
    const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
    Context context{argv[0]};
    auto device = context.create_device(backend);
    verify_spatial_ray_keys(device);
    b::Engine compiler{Device{device.impl_shared()}, {}};
    auto compiled = compiler.compile_scene(make_tiling_scene());
    require(compiled.ok(), "scene compile failed");

    // Cross both default screen tile boundaries, including the reversed band.
    constexpr std::uint32_t kW = 139u;
    constexpr std::uint32_t kH = 137u;
    constexpr std::uint32_t kSpp = 8u;
    const c::PixelWindow region{.x = 119u, .y = 120u, .width = 18u, .height = 16u};

    for (const auto sched : {b::PathScheduler::megakernel,
                             b::PathScheduler::wavefront_staged}) {
      const auto one_shot =
          render_chunks(device, *compiled.scene, sched, kW, kH, {}, kSpp, kSpp);
      const auto chunked_2x4 =
          render_chunks(device, *compiled.scene, sched, kW, kH, {}, kSpp, 4u);
      const auto chunked_4x2 =
          render_chunks(device, *compiled.scene, sched, kW, kH, {}, kSpp, 2u);
      require(one_shot.size() == kW * kH * 4u &&
                  chunked_2x4.size() == one_shot.size() &&
                  chunked_4x2.size() == one_shot.size(),
              "unexpected buffer size");
      for (std::size_t i = 0u; i < one_shot.size(); ++i) {
        require(std::isfinite(one_shot[i]) &&
                    std::abs(one_shot[i] - chunked_2x4[i]) <= 1.0e-4f &&
                    std::abs(one_shot[i] - chunked_4x2[i]) <= 1.0e-4f,
                "chunked progressive render diverged from single-call render");
      }

      const auto cropped = render_chunks(
          device, *compiled.scene, sched, kW, kH, region, kSpp, kSpp);
      require(cropped.size() == one_shot.size(), "unexpected crop buffer size");
      for (std::uint32_t y = 0u; y < kH; ++y) {
        for (std::uint32_t x = 0u; x < kW; ++x) {
          const bool in_region =
              x >= region.x && x < (region.x + region.width) &&
              y >= region.y && y < (region.y + region.height);
          const auto idx =
              (static_cast<std::size_t>(y) * kW + x) * 4u;
          for (std::size_t c_idx = 0u; c_idx < 4u; ++c_idx) {
            if (in_region) {
              require(std::abs(one_shot[idx + c_idx] - cropped[idx + c_idx]) <=
                          1.0e-4f,
                      "PixelWindow region render diverged from full-frame render");
            } else {
              require(cropped[idx + c_idx] == 0.0f,
                      "PixelWindow leaked outside requested window");
            }
          }
        }
      }
      std::cout << "  [PASS] Scheduler tiling & PixelWindow parity verified for "
                << b::path_scheduler_name(sched) << " on " << backend
                << '\n';
    }
    // Both RGBA and RGB cross 8 MiB partway through a row. Two disjoint
    // windows each fit a single readback. The sink expands them to full size.
    if (backend == "vk") {
      constexpr std::uint32_t w = 937, h = 819, split = 411;
      const auto draw = [&](c::PixelWindow window) {
        return render_chunks(device, *compiled.scene, b::PathScheduler::megakernel,
                             w, h, window, 1u, 1u, true);
      };
      const auto full = draw({});
      const auto top = draw({.x = 0, .y = 0, .width = w, .height = split});
      const auto bottom = draw({.x = 0, .y = split, .width = w, .height = h - split});
      require(full.size() == w * h * 8u && full.size() == top.size() &&
                  full.size() == bottom.size(), "missing film tile data");
      for (std::size_t i = 0; i < full.size(); ++i) {
        require(std::isfinite(full[i]) && std::abs(full[i] - (top[i] + bottom[i])) <= 1e-5f,
                "chunked film readback differs from disjoint windows");
      }
      std::cout << "  [PASS] multi-chunk film RGBA/RGB/sample-count floats=" << full.size() << '\n';
    }
    std::cout << "test_luisa_scheduler_tiling PASSED on " << backend << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "Exception in test_luisa_scheduler_tiling: " << e.what()
              << '\n';
    return EXIT_FAILURE;
  }
}
