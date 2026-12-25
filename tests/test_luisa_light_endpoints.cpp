#include "cycles_light_endpoint_fixture.h"
#include "../src/render/integrators/transport/lighting/visibility.h"
#include "../src/render/schedule/builder.h"
#include "../src/render/world/upload.h"

#include <psycles/render/path_flags.h>
#include <psycles/render/samplers/sampler.h>

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>

namespace {
using namespace luisa::compute;
using namespace psycles::render::detail;
namespace f = psycles::test_support::light_endpoint;
namespace path = psycles::render::integrators::transport::state;

template <typename Function> Function unbound() {
  return Function{
      luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>{}};
}

PathKernelConfig make_config(
    std::shared_ptr<SceneData> scene,
    std::shared_ptr<const psycles::render::SamplerInstance> sampler) {
  return {.scene = std::move(scene),
          .sampler = std::move(sampler),
          .light_transport = {unbound<ForwardLightWeightCallable>(),
                              unbound<NeeLightWeightCallable>(),
                              unbound<ClampLightContributionCallable>(),
                              unbound<LightSampleRouletteCallable>(),
                              unbound<LightComponentRatioCallable>()},
          .light_distribution_sample =
              unbound<LightDistributionSampleCallable>(),
          .light_tree = {unbound<LightTreeSampleCallable>(),
                         unbound<LightTreeSampleCallable>(),
                         unbound<LightTreePdfCallable>(),
                         unbound<LightTreePdfCallable>(),
                         unbound<LightTreeForwardPdfCallable>(),
                         unbound<LightTreeTriangleEmitterCallable>()},
          .surfaces = {},
          .shade_shadow_surface = unbound<EvaluateShadowSurfaceCallable>(),
          .trace_shadow = unbound<TraceShadowCallable>()};
}

bool run(const char *program, const char *backend) {
  std::array<luisa::float4, f::count> expected{};
  std::array<unsigned, 64u> expected_visibility{};
  std::ifstream oracle{PSYCLES_LIGHT_ENDPOINT_ORACLE};
  for (unsigned i = 0u; i < f::count; ++i) {
    unsigned index{};
    auto &v = expected[i];
    if (!(oracle >> index >> v.x >> v.y >> v.z >> v.w) || index != i) {
      std::cerr << "Incomplete Cycles GPU oracle at row " << i << '\n';
      return false;
    }
  }
  for (unsigned i = 0u; i < expected_visibility.size(); ++i) {
    char kind{};
    unsigned index{};
    if (!(oracle >> kind >> index >> expected_visibility[i]) || kind != 'V' ||
        index != i) {
      std::cerr << "Incomplete Cycles GPU visibility oracle at row " << i
                << '\n';
      return false;
    }
  }
  std::string extra;
  if (oracle >> extra) {
    return false;
  }
  Context context{program};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  auto scene = std::make_shared<SceneData>();
  scene->light_count = 1u;
  scene->intersectable_light_count = 1u;
  scene->intersectable_light_type_mask =
      (1u << static_cast<unsigned>(LightType::area)) |
      (1u << static_cast<unsigned>(LightType::point)) |
      (1u << static_cast<unsigned>(LightType::spot));
  scene->any_intersectable_light_camera_visible = true;
  scene->any_intersectable_light_indirect_mis = true;
  scene->light_buffer = device.create_buffer<LightGpu>(1u);
  scene->intersectable_light_bounds = device.create_buffer<luisa::float4>(1u);
  scene->intersectable_light_indices = device.create_buffer<unsigned>(1u);
  auto config = make_config(
      scene, psycles::render::SamplerRegistry::instance().create(
                 device, stream, {}));
  const auto closest = make_closest_event_stage(true, {}, false);
  auto records = device.create_buffer<luisa::float4>(f::count);
  auto unused_float = device.create_buffer<float>(1u);
  auto unused_uint = device.create_buffer<unsigned>(1u);
  Kernel1D kernel = [&](BufferFloat4 output, BufferFloat dummy,
                        BufferUInt counts, Float3 origin, Float3 direction,
                        Float minimum, UInt visibility, UInt index) {
    UInt first = 0u;
    Var<RenderKernelParameters> parameters;
    PathKernelInvocation invocation{.config = config,
                                    .film_accumulation =
                                        PathFilmAccumulation::serial,
                                    .combined = output,
                                    .normal = output,
                                    .albedo = output,
                                    .light_passes = output,
                                    .sample_count = counts,
                                    .volume_guiding_raw = output,
                                    .volume_guiding_denoised = counts,
                                    .path_trace = output,
                                    .diagnostic_aovs = output,
                                    .sample_first = first,
                                    .filter_table = dummy,
                                    .parameters = parameters};
    PathSampleContext sample{.invocation = invocation};
    sample.ray = make_ray(origin, direction, minimum, f::maximum);
    sample.path_visibility = visibility;
    sample.previous_mis_origin_normal = make_float3(0, 0, 1);
    UInt step = 0u;
    Var<CommittedHit> hit;
    hit->hit_type = static_cast<unsigned>(HitType::Miss);
    hit->committed_ray_t = f::maximum;
    PathBounceContext bounce{.sample = sample,
                             .path_step = step,
                             .random_state = nullptr,
                             .hit = hit,
                             .subsurface_exit = false};
    // Exercise the actual endpoint stage, including its runtime visibility
    // predicate, not a copy of the intended branch in the regression.
    const auto event = closest->emit(bounce, ~0u);
    output.write(index,
                 make_float4(select(0.0f, 1.0f, event.analytic_light),
                             event.distance, event.light_evaluation_factor,
                             event.light_pdf));
  };
  auto shader = device.compile(
      kernel, ShaderOption{.enable_cache = false, .enable_fast_math = true});
  auto visibility_output = device.create_buffer<unsigned>(64u);
  Kernel1D visibility_kernel = [](BufferUInt output) {
    namespace s = psycles::render::shaders::identity;
    const auto i = dispatch_x();
    const auto shader_flags = select(0u, s::exclude_diffuse, (i & 1u) != 0u) |
                              select(0u, s::exclude_glossy, (i & 2u) != 0u) |
                              select(0u, s::exclude_transmit, (i & 4u) != 0u) |
                              select(0u, s::exclude_camera, (i & 8u) != 0u) |
                              select(0u, s::exclude_scatter, (i & 16u) != 0u);
    UInt mask = 0u;
    $for(visibility, 32u) {
      const auto flag = select(0u, psycles::render::path_flag::reflect, i >= 32u);
      $if(light_shader_visible(shader_flags, visibility, flag)) {
        mask |= 1u << visibility;
      };
    };
    output.write(i, mask);
  };
  auto visibility_shader =
      device.compile(visibility_kernel, ShaderOption{.enable_cache = false,
                                                     .enable_fast_math = true});
  const unsigned compact_light_index = 0u;
  stream << scene->intersectable_light_indices.copy_from(&compact_light_index);
  for (unsigned row = 0u; row < f::inputs.size(); ++row) {
    const auto &input = f::inputs[row];
    for (unsigned mode = 0u; mode < f::modes; ++mode) {
      LightGpu light{};
      light.type = unsigned(input.type == 0u   ? LightType::point
                            : input.type == 1u ? LightType::spot
                                               : LightType::area);
      light.axis_x_size_u = luisa::make_float4(1, 0, 0, f::length);
      light.axis_y_size_v = luisa::make_float4(0, 1, 0, f::length);
      light.axis_z_radius = luisa::make_float4(0, 0, 1, input.radius);
      light.spot = psycles::render::make_spot_light_parameters(
          f::spot_angle, f::spot_smooth, input.radius, {1,0,0}, {0,1,0}, {0,0,1});
      light.area = psycles::render::make_area_light_parameters(f::spread);
      light.flags = light_flag_normalize |
                    (input.sphere ? light_flag_sphere : 0u) |
                    (input.ellipse ? light_flag_ellipse : 0u) |
                    (mode != 4u ? light_flag_use_mis : 0u);
      light.visibility_mask = psycles::scene::all_ray_visibility;
      if (mode == 2u) {
        light.visibility_mask &= ~diffuse_visibility;
      }
      if (mode == 3u) {
        light.visibility_mask &= ~camera_visibility;
      }
      const auto visibility = mode == 0u || mode == 3u
                                  ? path::visibility_camera
                                  : path::visibility_diffuse;
      const float size_u = light.axis_x_size_u.w;
      const float size_v = light.axis_y_size_v.w;
      const float r =
          light.type == static_cast<unsigned>(LightType::area)
              ? std::sqrt(0.25f * (size_u * size_u + size_v * size_v))
              : std::max(light.axis_z_radius.w, 0.0f);
      const float r_pad = r * 1.01f + 1.0e-2f;
      const auto bound = luisa::make_float4(
          light.position_power.x, light.position_power.y,
          light.position_power.z, r_pad * r_pad);
      stream << scene->light_buffer.copy_from(&light)
             << scene->intersectable_light_bounds.copy_from(&bound)
             << shader(records, unused_float, unused_uint,
                       luisa::make_float3(input.origin[0], input.origin[1],
                                          input.origin[2]),
                       luisa::make_float3(input.direction[0],
                                          input.direction[1],
                                          input.direction[2]),
                       input.minimum, visibility, row * f::modes + mode)
                    .dispatch(1u)
             << synchronize();
    }
  }
  std::array<luisa::float4, f::count> actual{};
  std::array<unsigned, 64u> actual_visibility{};
  stream << records.copy_to(actual.data())
         << visibility_shader(visibility_output).dispatch(64u)
         << visibility_output.copy_to(actual_visibility.data())
         << synchronize();
  unsigned failures = 0u;
  for (unsigned i = 0u; i < f::count; ++i) {
    for (unsigned lane = 0u; lane < 4u; ++lane) {
      const auto a = actual[i][lane], e = expected[i][lane];
      const auto tolerance =
          lane == 0u ? 0.0f : 1.0e-4f * std::max(1.0f, std::abs(e));
      if (!std::isfinite(a) || std::abs(a - e) > tolerance) {
        std::cerr << "case=" << i << " lane=" << lane << " expected=" << e
                  << " actual=" << a << '\n';
        ++failures;
      }
    }
  }
  for (unsigned i = 0u; i < expected_visibility.size(); ++i) {
    if (actual_visibility[i] != expected_visibility[i]) {
      std::cerr << "visibility row=" << i
                << " expected=" << expected_visibility[i]
                << " actual=" << actual_visibility[i] << '\n';
      ++failures;
    }
  }
  std::cout
      << f::count * 4u
      << " Cycles GPU endpoint checks, 2048 visibility predicates; failures="
      << failures << '\n';
  if (failures != 0u) {
    return false;
  }

  // OPT-12 parity check: 64 mixed analytic lights traversed via Light BVH vs
  // the linear bounding-sphere loop over 512 rays (including axis-aligned
  // zero-component directions, overlapping multi-hit rays, and misses).
  constexpr unsigned bvh_light_count = 64u;
  constexpr unsigned bvh_ray_count = 512u;
  luisa::vector<LightGpu> bvh_lights;
  bvh_lights.reserve(bvh_light_count);
  for (unsigned i = 0u; i < bvh_light_count; ++i) {
    LightGpu light{};
    const unsigned gx = i & 3u;
    const unsigned gy = (i >> 2u) & 3u;
    const unsigned gz = i >> 4u;
    const float radius = 0.45f + 0.05f * static_cast<float>(i & 3u);
    light.position_power = luisa::make_float4(
        -4.5f + 3.0f * static_cast<float>(gx),
        -4.5f + 3.0f * static_cast<float>(gy),
        2.0f + 2.5f * static_cast<float>(gz), 0.0f);
    light.type = static_cast<unsigned>(
        (i % 3u == 0u) ? LightType::area
                       : ((i % 3u == 1u) ? LightType::point : LightType::spot));
    light.axis_x_size_u = luisa::make_float4(1.0f, 0.0f, 0.0f, 1.1f);
    light.axis_y_size_v = luisa::make_float4(0.0f, 1.0f, 0.0f, 0.9f);
    light.axis_z_radius = luisa::make_float4(0.0f, 0.0f, -1.0f, radius);
    light.spot = psycles::render::make_spot_light_parameters(
        f::spot_angle, f::spot_smooth, radius, {1, 0, 0}, {0, 1, 0},
        {0, 0, -1});
    light.area = psycles::render::make_area_light_parameters(f::spread);
    light.flags = light_flag_normalize | light_flag_use_mis |
                  ((i & 1u) != 0u ? light_flag_sphere : 0u) |
                  ((i & 2u) != 0u ? light_flag_ellipse : 0u);
    light.visibility_mask = psycles::scene::all_ray_visibility;
    bvh_lights.push_back(light);
  }
  const auto build_guide = [&](std::uint32_t threshold) {
    return build_intersectable_lights_and_guide(
        bvh_light_count, 0u, std::span<const LightGpu>{bvh_lights}, {}, threshold);
  };
  const auto linear = build_guide(bvh_light_count);
  if (linear.intersectable_light_count != bvh_light_count ||
      linear.intersectable_light_bvh_node_count || linear.intersectable_light_bvh_max_depth) {
    std::cerr << "The light count must strictly exceed the BVH threshold\n";
    return false;
  }
  const auto guide = build_guide(bvh_light_count - 1u);
  if (guide.intersectable_light_count != bvh_light_count ||
      guide.intersectable_light_bvh_node_count == 0u) {
    std::cerr << "OPT-12 Light BVH failed to build for " << bvh_light_count
              << " lights (nodes=" << guide.intersectable_light_bvh_node_count
              << ")\n";
    return false;
  }

  auto make_bvh_scene = [&](bool enable_bvh) {
    auto s = std::make_shared<SceneData>();
    s->light_count = bvh_light_count;
    s->intersectable_light_count = guide.intersectable_light_count;
    s->intersectable_light_type_mask = guide.intersectable_light_type_mask;
    s->any_intersectable_light_camera_visible =
        guide.any_intersectable_light_camera_visible;
    s->any_intersectable_light_indirect_mis =
        guide.any_intersectable_light_indirect_mis;
    s->light_buffer = device.create_buffer<LightGpu>(bvh_lights.size());
    s->intersectable_light_bounds =
        device.create_buffer<luisa::float4>(guide.intersectable_light_bounds.size());
    s->intersectable_light_indices =
        device.create_buffer<unsigned>(guide.intersectable_light_indices.size());
    s->intersectable_light_bvh_nodes =
        device.create_buffer<luisa::uint4>(guide.intersectable_light_bvh_nodes.size());
    s->intersectable_light_bvh_node_count =
        enable_bvh ? guide.intersectable_light_bvh_node_count : 0u;
    s->intersectable_light_bvh_max_depth =
        enable_bvh ? guide.intersectable_light_bvh_max_depth : 0u;
    stream << s->light_buffer.copy_from(luisa::span{bvh_lights})
           << s->intersectable_light_bounds.copy_from(
                  luisa::span{guide.intersectable_light_bounds})
           << s->intersectable_light_indices.copy_from(
                  luisa::span{guide.intersectable_light_indices})
           << s->intersectable_light_bvh_nodes.copy_from(
                  luisa::span{guide.intersectable_light_bvh_nodes});
    return s;
  };
  auto linear_scene = make_bvh_scene(false);
  auto bvh_scene = make_bvh_scene(true);
  auto bvh_sampler =
      psycles::render::SamplerRegistry::instance().create(device, stream, {});
  auto linear_cfg = make_config(linear_scene, bvh_sampler);
  auto bvh_cfg = make_config(bvh_scene, bvh_sampler);

  luisa::vector<luisa::float4> ray_origins(bvh_ray_count);
  luisa::vector<luisa::float4> ray_dirs(bvh_ray_count);
  for (unsigned r = 0u; r < bvh_ray_count; ++r) {
    if (r < bvh_light_count * 2u) {
      const unsigned li = r % bvh_light_count;
      const auto &p = light_gpu_position(bvh_lights[li]);
      if (r < bvh_light_count) {
        // Pure +Z axis-aligned ray (dx == 0, dy == 0) hitting a column of 4 lights.
        ray_origins[r] = luisa::make_float4(p.x, p.y, -2.0f, 1.0e-4f);
        ray_dirs[r] = luisa::make_float4(0.0f, 0.0f, 1.0f, 0.0f);
      } else {
        // Diagonal ray aimed at light center with slight offset.
        const auto orig = luisa::make_float3(
            -6.0f + 0.2f * static_cast<float>(r & 31u),
            -6.0f + 0.3f * static_cast<float>((r >> 3u) & 15u), -3.0f);
        const auto d = luisa::normalize(
            p + luisa::make_float3(0.15f, -0.1f, 0.0f) - orig);
        ray_origins[r] = luisa::make_float4(orig.x, orig.y, orig.z, 1.0e-4f);
        ray_dirs[r] = luisa::make_float4(d.x, d.y, d.z, 0.0f);
      }
    } else {
      const float a = static_cast<float>(r) * 0.61803398875f * 6.2831853f;
      const float z = -0.3f + 1.3f * static_cast<float>((r * 37u) % 101u) / 100.0f;
      const auto d = luisa::normalize(luisa::make_float3(
          std::cos(a), std::sin(a), z));
      ray_origins[r] = luisa::make_float4(0.0f, 0.0f, -1.5f, 1.0e-4f);
      ray_dirs[r] = luisa::make_float4(d.x, d.y, d.z, 0.0f);
    }
  }
  auto origins_buf = device.create_buffer<luisa::float4>(bvh_ray_count);
  auto dirs_buf = device.create_buffer<luisa::float4>(bvh_ray_count);
  auto linear_out = device.create_buffer<luisa::float4>(bvh_ray_count);
  auto bvh_out = device.create_buffer<luisa::float4>(bvh_ray_count);
  auto compile_batch = [&](const PathKernelConfig &cfg) {
    Kernel1D k = [&](BufferFloat4 origins, BufferFloat4 dirs,
                     BufferFloat4 out, BufferFloat dummy, BufferUInt counts) {
      const auto tid = dispatch_x();
      const auto o = origins.read(tid);
      const auto d = dirs.read(tid);
      UInt first = 0u;
      Var<RenderKernelParameters> parameters;
      PathKernelInvocation invocation{.config = cfg,
                                      .film_accumulation =
                                          PathFilmAccumulation::serial,
                                      .combined = out,
                                      .normal = out,
                                      .albedo = out,
                                      .light_passes = out,
                                      .sample_count = counts,
                                      .volume_guiding_raw = out,
                                      .volume_guiding_denoised = counts,
                                      .path_trace = out,
                                      .diagnostic_aovs = out,
                                      .sample_first = first,
                                      .filter_table = dummy,
                                      .parameters = parameters};
      PathSampleContext sample{.invocation = invocation};
      sample.ray = make_ray(o.xyz(), d.xyz(), o.w, f::maximum);
      sample.path_visibility = path::visibility_camera;
      sample.previous_mis_origin_normal = make_float3(0.0f, 0.0f, 1.0f);
      UInt step = 0u;
      Var<CommittedHit> hit;
      hit->hit_type = static_cast<unsigned>(HitType::Miss);
      hit->committed_ray_t = f::maximum;
      PathBounceContext bounce{.sample = sample,
                               .path_step = step,
                               .random_state = nullptr,
                               .hit = hit,
                               .subsurface_exit = false};
      const auto event = closest->emit(bounce, ~0u);
      out.write(tid, make_float4(
                         select(-1.0f, cast<float>(event.light_index),
                                event.analytic_light),
                         event.distance, event.light_evaluation_factor,
                         event.light_pdf));
    };
    return device.compile(
        k, ShaderOption{.enable_cache = false, .enable_fast_math = true});
  };
  auto linear_shader = compile_batch(linear_cfg);
  auto bvh_shader = compile_batch(bvh_cfg);
  luisa::vector<luisa::float4> linear_res(bvh_ray_count);
  luisa::vector<luisa::float4> bvh_res(bvh_ray_count);
  stream << origins_buf.copy_from(luisa::span{ray_origins})
         << dirs_buf.copy_from(luisa::span{ray_dirs})
         << linear_shader(origins_buf, dirs_buf, linear_out, unused_float,
                          unused_uint)
                .dispatch(bvh_ray_count)
         << bvh_shader(origins_buf, dirs_buf, bvh_out, unused_float,
                       unused_uint)
                .dispatch(bvh_ray_count)
         << linear_out.copy_to(luisa::span{linear_res})
         << bvh_out.copy_to(luisa::span{bvh_res})
         << synchronize();
  unsigned bvh_hits = 0u;
  unsigned bvh_failures = 0u;
  for (unsigned r = 0u; r < bvh_ray_count; ++r) {
    if (linear_res[r].x >= 0.0f) {
      ++bvh_hits;
    }
    for (unsigned lane = 0u; lane < 4u; ++lane) {
      const float a = bvh_res[r][lane];
      const float e = linear_res[r][lane];
      const float tol = lane == 0u ? 0.0f : 1.0e-4f * std::max(1.0f, std::abs(e));
      if (!std::isfinite(a) || std::abs(a - e) > tol) {
        if (bvh_failures < 8u) {
          std::cerr << "OPT-12 BVH parity mismatch ray=" << r << " lane=" << lane
                    << " linear=" << e << " bvh=" << a << '\n';
        }
        ++bvh_failures;
      }
    }
  }
  std::cout << "OPT-12 Light BVH parity (" << bvh_light_count << " lights, "
            << guide.intersectable_light_bvh_node_count << " nodes, depth="
            << guide.intersectable_light_bvh_max_depth << ", " << bvh_ray_count
            << " rays, hits=" << bvh_hits << "): failures=" << bvh_failures
            << '\n';
  return bvh_hits > 0u && bvh_failures == 0u;
}
} // namespace

int main(int argc, char **argv) {
  return run(argv[0], argc > 1 ? argv[1] : "hip") ? 0 : 1;
}
