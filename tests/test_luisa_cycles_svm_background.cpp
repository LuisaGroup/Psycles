#include "cycles_svm_background_fixture.h"
#include "../src/render/shaders/context/background.h"
#include "../src/render/shaders/context/environment.h"
#include "../src/render/shaders/context/kernel_globals.h"
#include "../src/render/integrators/transport/direct/emission.h"
#include "../src/render/world/lights/environment.h"
#include "psycles_kernel_bench_support.h"

#include <psycles/render/path_flags.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/render/world/lights/background_distribution.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace luisa::compute;
using namespace psycles::render::detail;
using namespace psycles::test_support;
namespace shaders = psycles::render::shaders;
namespace svm_abi = psycles::compiler::svm;
constexpr unsigned count = background_inputs.size();

template <typename T> auto upload(Device &device, Stream &stream, const T &values) {
  auto buffer = device.create_buffer<typename T::value_type>(values.size());
  stream << buffer.copy_from(values.data()) << synchronize();
  return buffer;
}

bool run(const char *program, const char *backend) {
  Context context{program};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  auto scene = std::make_shared<SceneData>();
  scene->device = Device{device.impl_shared()};
  scene->shader_runtime = std::make_unique<ShaderRuntime>();
  auto &r = *scene->shader_runtime;
  r.geometry = std::make_unique<GeometryRuntime>();
  r.objects = std::make_unique<ObjectRuntime>();
  const auto dummy_raw = [&]<typename T>(Buffer<T> &buffer) {
    buffer = upload(device, stream, std::array<T, 1u>{});
  };
  const auto dummy = [&]<typename T>(BankedSvmBuffer<T> &buffer) {
    buffer.additional.clear();
    dummy_raw(buffer.primary);
  };
  dummy_raw(r.objects->object_buffer); dummy_raw(r.objects->object_flag_buffer);
  auto &g = *r.geometry;
  dummy(g.attribute_map_buffer); dummy(g.attribute_float_buffer);
  dummy(g.attribute_float2_buffer); dummy(g.attribute_float3_buffer);
  dummy(g.attribute_float4_buffer); dummy(g.attribute_uchar4_buffer);
  dummy(g.attribute_normal_buffer); dummy(g.triangle_vertex_buffer);
  dummy(g.triangle_index_buffer); dummy(g.triangle_shader_buffer);
  dummy(g.curve_key_buffer); dummy(g.curve_buffer); dummy(g.point_buffer);
  r.compilation.table.words = background_words();
  r.compilation.table.peak_stack_usage = 4u;
  for (auto tag : {svm_abi::NODE_SHADER_JUMP, svm_abi::NODE_GEOMETRY, svm_abi::NODE_LIGHT_PATH,
                   svm_abi::NODE_EMISSION_WEIGHT, svm_abi::NODE_CLOSURE_BACKGROUND, svm_abi::NODE_END}) {
    r.compilation.table.node_types_used[tag] = true;
  }
  r.word_buffer = upload(device, stream, r.compilation.table.words);
  std::array<svm_abi::KernelShader, 3u> records{};
  records[0].flags = background_shader_flags;
  records[1].flags = records[2].flags = svm_abi::SD_HAS_CONSTANT_EMISSION;
  records[2].constant_emission = {0.25f, -0.5f, 2.0f};
  r.kernel_shader_buffer = upload(device, stream, records);
  scene->background_shader_id = background_shader;
  scene->source_background_object_index = 13u;
  scene->background_map_weight = 1.0f;
  scene->background_map_width = background_width;
  scene->background_map_height = background_height;
  scene->background_guided_sun_weight = 4.0f;
  // Deliberately present metadata must not override or add to the native
  // graph. There is no texture, legacy MaterialLibrary or parameter buffer.
  scene->environment_suns.push_back({{0, 0, 1}, {100, 100, 100}, 0.5f});
  std::vector<luisa::float4> rays;
  std::vector<luisa::uint2> states;
  for (const auto &c : background_inputs) {
    rays.push_back(luisa::make_float4(c.origin[0], c.origin[1], c.origin[2], c.time));
    rays.push_back(luisa::make_float4(c.direction[0], c.direction[1], c.direction[2], c.differential));
    rays.push_back(luisa::make_float4(c.u, c.v, 0.0f, 0.0f));
    states.push_back(luisa::make_uint2(c.visibility, c.flag));
  }
  auto input = upload(device, stream, rays);
  auto state_input = upload(device, stream, states);
  auto output = device.create_buffer<luisa::float4>(count * 11u);
  auto metadata = device.create_buffer<luisa::uint4>(count * 3u);
  std::ifstream oracle{PSYCLES_BACKGROUND_ORACLE};
  bool passed = true;
  const auto close = [&](float actual, float expected, unsigned mode, unsigned row, unsigned field) {
    if (!std::isfinite(actual) ||
        std::abs(actual - expected) > 1.0e-6f + 8.0e-5f * std::abs(expected)) {
      std::cerr << "Background " << mode << ':' << row << " field " << field
                << ": " << actual << " expected " << expected << '\n';
      passed = false;
    }
  };
  std::array<luisa::float4, count> baked{};
  for (auto mode = 0u; mode < 3u; ++mode) {
    const auto evaluation = static_cast<BackgroundEvaluation>(mode);
    Kernel1D kernel = [scene, mode, evaluation](BufferFloat4 rays, BufferUInt2 states,
                                                BufferFloat4 out, BufferUInt4 meta) {
      const auto i = dispatch_x();
      const auto p = rays.read(3u * i), d = rays.read(3u * i + 1u), uv = rays.read(3u * i + 2u);
      const auto s = states.read(i);
      Float3 origin = p.xyz(), direction = d.xyz();
      Float differential = d.w, time = p.w;
      const shaders::PathState state{
          mode == 0u ? s.x : UInt{0u},
          (mode == 0u ? s.y : UInt{0u}) | psycles::render::path_flag::emission |
              (mode == 2u ? psycles::render::path_flag::importance_bake : 0u),
          3u, 5u, 2u, 1u, 4u, 0u};
      Var<RenderKernelParameters> params;
      params.camera_transform = params.camera_inverse_transform = make_float4x4(1.0f);
      const SceneKernelGlobals kg{scene, params, scene->camera.projection, true, true};
      if (mode == 2u) {
        const auto ray = background_bake_ray(uv.x, uv.y, background_width, background_height);
        origin = make_float3(0.0f); direction = ray.direction;
        differential = ray.differential; time = 0.5f;
      }
      auto sd = setup_background_shader_data(
          *scene, origin, direction, differential, time, state.visibility, evaluation);
      if (mode == 1u) {
        Var<DirectLightTaskCall> task;
        task.light_object = scene->source_background_object_index;
        task.ray_origin = origin; task.ray_direction = direction;
        task.ray_dD = differential; task.ray_time = time;
        sd = setup_light_shader_data(scene, kg, task, params).shader_data;
      }
      out.write(i * 11u, make_float4(sd.P, sd.time));
      out.write(i * 11u + 1u, make_float4(sd.ray_P, sd.ray_length));
      out.write(i * 11u + 2u, make_float4(sd.N, sd.dP));
      out.write(i * 11u + 3u, make_float4(sd.Ng, sd.dI));
      out.write(i * 11u + 4u, make_float4(sd.wi, sd.u));
      out.write(i * 11u + 5u, make_float4(sd.dPdu, sd.v));
      out.write(i * 11u + 6u, make_float4(sd.dPdv, 0.0f));
      out.write(i * 11u + 7u, make_float4(sd.du.dx, sd.du.dy, sd.dv.dx, sd.dv.dy));
      meta.write(i * 3u, make_uint4(sd.shader, sd.flag, sd.object_flag, sd.type));
      meta.write(i * 3u + 1u, make_uint4(sd.object, sd.prim, state.visibility, state.flag));
      const auto identity = make_float4x4(1.0f);
      const shaders::TransformState transforms{identity, identity, identity, identity};
      shaders::EvaluationResult result;
      shaders::eval_nodes(kg, *scene->shader_runtime->word_buffer, svm_abi::SHADER_TYPE_SURFACE,
          0u, background_feature_mask(evaluation),
          scene->shader_runtime->compilation.table.node_types_used,
          transforms, sd, state, result, 4u);
      out.write(i * 11u + 8u, make_float4(sd.closure_emission_background, sd.flag.cast<float>()));
      out.write(i * 11u + 9u, make_float4(evaluate_environment_emission(
          scene, params, origin, direction, differential, time, state, 0u, evaluation), 0.0f));
      if (mode == 2u) {
        out.write(i * 11u + 10u, make_float4(evaluate_background_importance(scene, params, uv.x, uv.y), 0.0f));
      }
      meta.write(i * 3u + 2u, make_uint4(result.status, result.final_offset,
          kg.background_use_sun_guiding().cast<unsigned>(), 0u));
    };
    auto shader = device.compile(kernel, ShaderOption{.enable_cache = false, .enable_fast_math = true});
    std::array<luisa::float4, count * 11u> actual{};
    std::array<luisa::uint4, count * 3u> meta{};
    stream << shader(input, state_input, output, metadata).dispatch(count)
           << output.copy_to(actual.data()) << metadata.copy_to(meta.data()) << synchronize();
    for (auto i = 0u; i < count; ++i) {
      char kind{}; unsigned oracle_mode{}, row{};
      if (!(oracle >> kind >> oracle_mode >> row) || kind != 'B' || oracle_mode != mode || row != i) { return false; }
      std::array<float, 36u> expected{};
      for (auto &v : expected) { if (!(oracle >> v)) { return false; } }
      for (auto j = 0u; j < 36u; ++j) {
        close(actual[i * 11u + j / 4u][j % 4u], expected[j], mode, i, j);
      }
      for (auto j = 0u; j < 8u; ++j) {
        unsigned expected_meta{};
        if (!(oracle >> expected_meta) || meta[i * 3u + j / 4u][j % 4u] != expected_meta) {
          std::cerr << "Background integer state mismatch " << mode << ':' << i << ':' << j << '\n';
          passed = false;
        }
      }
      for (auto j = 0u; j < 3u; ++j) { close(actual[i * 11u + 9u][j], expected[32u + j], mode, i, 36u + j); }
      if (meta[i * 3u + 2u].x != unsigned(shaders::EvaluationStatus::ended) ||
          meta[i * 3u + 2u].y != r.compilation.table.words.size() ||
          meta[i * 3u + 2u].z != 1u) {
        const auto m = meta[i * 3u + 2u];
        std::cerr << "Background PC/status/sun-guiding mismatch " << mode << ':' << i
                  << " status=" << m.x << " PC=" << m.y << " guiding=" << m.z << '\n';
        passed = false;
      }
      if (mode == 2u) { baked[i] = actual[i * 11u + 10u]; }
    }
  }
  for (auto i = 0u; i < count; ++i) {
    char kind{}; unsigned row{};
    if (!(oracle >> kind >> row) || kind != 'I' || row != i) { return false; }
    for (auto j = 0u; j < 3u; ++j) {
      float expected{}; if (!(oracle >> expected)) { return false; }
      close(baked[i][j], expected, 3u, i, j);
    }
  }
  // Camera-dependent Window output is baked only after render parameters
  // exist. Keep both sessions' CDFs alive and verify the second bake cannot
  // mutate the first. The reference radiance is Cycles' GPU bake above;
  // the separately tested distribution builder is not a shader evaluator.
  scene->camera.projection = psycles::scene::CameraProjection::orthographic;
  scene->background_map_width = 4u; scene->background_map_height = 2u;
  r.compilation.table.words = background_words(true);
  r.word_buffer = upload(device, stream, r.compilation.table.words);
  r.compilation.table.node_types_used[svm_abi::NODE_GEOMETRY] = false;
  r.compilation.table.node_types_used[svm_abi::NODE_TEX_COORD] = true;
  std::array<std::shared_ptr<const BackgroundSamplingDistribution>, 2u> distributions;
  std::array<psycles::render::lights::BackgroundDistribution, 2u> expected_distributions;
  for (auto variant = 0u; variant < 2u; ++variant) {
    std::array<psycles::Vec3f, 8u> colors{};
    for (auto i = 0u; i < 8u; ++i) {
      char kind{}; unsigned v{}, row{};
      if (!(oracle >> kind >> v >> row >> colors[i].x >> colors[i].y >> colors[i].z) ||
          kind != 'W' || v != variant || row != i) { return false; }
    }
    expected_distributions[variant] =
        psycles::render::lights::build_background_distribution(colors, 4u, 2u);
    RenderKernelParameters params{};
    params.camera_transform = params.camera_inverse_transform = luisa::make_float4x4(1.0f);
    params.full_width = variant == 0u ? 1920u : 960u;
    params.full_height = 1080u;
    params.camera_world_to_ndc = luisa::make_float4x4(
        luisa::make_float4(variant == 0u ? 0.25f : 0.5f, 0, 0, 0),
        luisa::make_float4(0, variant == 0u ? 0.5f : 0.25f, 0, 0),
        luisa::make_float4(0, 0, 1, 0), luisa::make_float4(0.5f, 0.5f, 0, 1));
    distributions[variant] = build_background_sampling_distribution(scene, stream, params);
  }
  if (distributions[0]->conditional.handle() == distributions[1]->conditional.handle()) {
    std::cerr << "Render sessions share a camera-dependent background CDF\n";
    passed = false;
  }
  for (auto variant = 0u; variant < 2u; ++variant) {
    std::array<luisa::float2, 10u> conditional{};
    std::array<luisa::float2, 3u> marginal{};
    stream << distributions[variant]->conditional.copy_to(conditional.data())
           << distributions[variant]->marginal.copy_to(marginal.data()) << synchronize();
    const auto &expected = expected_distributions[variant];
    for (auto i = 0u; i < conditional.size(); ++i) {
      close(conditional[i].x, expected.conditional[i].function, 5u, variant, i * 2u);
      close(conditional[i].y, expected.conditional[i].cumulative, 5u, variant, i * 2u + 1u);
    }
    for (auto i = 0u; i < marginal.size(); ++i) {
      close(marginal[i].x, expected.marginal[i].function, 6u, variant, i * 2u);
      close(marginal[i].y, expected.marginal[i].cumulative, 6u, variant, i * 2u + 1u);
    }
  }
  // These shader IDs have no jump entries. Even constant black must take the
  // KernelShader fast path, not execute an out-of-range SVM stream.
  for (unsigned constant = 1u; constant <= 2u; ++constant) {
    scene->background_shader_id = constant | background_shader;
    scene->background_guided_sun_weight = 0.0f;
    Kernel1D kernel = [scene](BufferFloat4 out) {
      Var<RenderKernelParameters> params;
      params.camera_transform = params.camera_inverse_transform = make_float4x4(1.0f);
      const shaders::PathState state{1u, psycles::render::path_flag::emission};
      const SceneKernelGlobals kg{scene, params, scene->camera.projection, true, true};
      out.write(0u, make_float4(evaluate_environment_emission(scene, params,
          make_float3(1.0f), make_float3(0.0f, 0.0f, 1.0f), 0.5f, 0.5f,
          state, 0u, BackgroundEvaluation::forward), kg.background_use_sun_guiding().cast<float>()));
    };
    auto shader = device.compile(kernel);
    luisa::float4 actual{};
    stream << shader(output).dispatch(1u) << output.view(0u, 1u).copy_to(&actual) << synchronize();
    const auto expected = constant == 1u ? luisa::make_float3(0.0f) : luisa::make_float3(0.25f, -0.5f, 2.0f);
    for (auto j = 0u; j < 3u; ++j) { close(actual[j], expected[j], 4u, constant, j); }
    close(actual.w, 0.0f, 4u, constant, 3u);
  }
  return passed;
}

// Strictly positive spatially varying world environment:
// radiance(direction) = abs(direction) + (0.25, 0.5, 1.0).
[[nodiscard]] psycles::scene::ShaderGraph make_bench_environment_graph() {
  using namespace psycles::compiler;
  using namespace psycles::scene;
  ShaderGraph graph;
  const auto geometry =
      graph.add_node(node_type::geometry, "Environment direction");
  const auto to_vector =
      graph.add_node(node_type::point_to_vector, "Direction vector");
  const auto absolute =
      graph.add_node(node_type::vector_math, "Positive direction magnitude");
  const auto add =
      graph.add_node(node_type::vector_math, "Positive environment floor");
  // Contract validation requires exact socket types on links: VectorMath
  // outputs a VECTOR, whereas Background.Color is a COLOR. Cycles' ConvertNode
  // lowers VECTOR -> COLOR as NODE_CONVERT_NONE (a zero-cost stack alias).
  const auto to_color =
      graph.add_node(node_type::vector_to_color, "Environment color");
  const auto background =
      graph.add_node(node_type::background, "Environment background");
  static_cast<void>(
      graph.set_property(absolute, "Operation", SocketValue::string("ABSOLUTE")));
  static_cast<void>(
      graph.set_property(add, "Operation", SocketValue::string("ADD")));
  static_cast<void>(graph.set_input(
      add, "B", SocketValue::vector({0.25f, 0.5f, 1.0f})));
  static_cast<void>(
      graph.set_input(background, "Strength", SocketValue::floating(1.0f)));
  static_cast<void>(graph.connect({.node = geometry, .socket = "Position"},
                                  to_vector, "Point"));
  static_cast<void>(graph.connect(
      {.node = to_vector, .socket = "Vector"}, absolute, "A"));
  static_cast<void>(
      graph.connect({.node = absolute, .socket = "Vector"}, add, "A"));
  static_cast<void>(
      graph.connect({.node = add, .socket = "Vector"}, to_color, "Vector"));
  static_cast<void>(
      graph.connect({.node = to_color, .socket = "Color"}, background, "Color"));
  graph.set_root(ShaderDomain::surface,
                 OutputRef{.node = background, .socket = "Closure"});
  return graph;
}

// Matches the production importance-bake kernel in
// src/render/shaders/context/environment.cpp.
[[nodiscard]] auto make_bench_importance_eval(
    const std::shared_ptr<SceneData> &scene, std::uint32_t width,
    std::uint32_t height) {
  return Kernel2D{
      [scene, width, height](BufferFloat4 output,
                             Var<RenderKernelParameters> parameters) noexcept {
        set_block_size(8u, 8u, 1u);
        const auto coordinate = dispatch_id().xy();
        const auto u =
            (cast<float>(coordinate.x) + 0.5f) / cast<float>(width);
        const auto v =
            (cast<float>(coordinate.y) + 0.5f) / cast<float>(height);
        const auto value = evaluate_background_importance(scene, parameters, u, v);
        output.write(coordinate.y * width + coordinate.x,
                     make_float4(value, 1.0f));
      }};
}

[[nodiscard]] luisa::float3 environment_oracle(float u, float v) noexcept {
  constexpr float pi = 3.14159265358979323846f;
  constexpr float two_pi = 6.28318530717958647692f;
  const float phi = pi - two_pi * u;
  const float theta = pi * (1.0f - v);
  const float sine_theta = std::sin(theta);
  return {std::abs(sine_theta * std::cos(phi)) + 0.25f,
          std::abs(sine_theta * std::sin(phi)) + 0.5f,
          std::abs(std::cos(theta)) + 1.0f};
}

[[nodiscard]] bool run_background_benchmark(
    Device &device, Stream &stream, std::string_view backend,
    std::string_view device_name,
    const psycles_bench::BenchOptions &bench_opt) {
  const auto target_pixels =
      bench_opt.scale == 0u ? 1024u * 512u : bench_opt.scale;
  // 2:1 equirectangular aspect with 8x8 block multiples.
  const auto width =
      bench_opt.scale == 0u
          ? 1024u
          : std::max(8u, (static_cast<std::uint32_t>(
                             std::sqrt(static_cast<double>(target_pixels) * 2.0)) +
                          7u) &
                             ~7u);
  const auto height =
      bench_opt.scale == 0u
          ? 512u
          : std::max(8u, ((target_pixels + width - 1u) / width + 7u) & ~7u);
  const auto pixel_count = static_cast<std::size_t>(width) * height;

  psycles::compiler::ShaderCompiler compiler{
      psycles::compiler::make_core_node_registry()};
  const auto program = compiler.compile(make_bench_environment_graph());
  if (!program.ok()) {
    std::cerr << "Failed to compile benchmark environment graph on " << backend
              << '\n';
    for (const auto &diagnostic : program.diagnostics) {
      std::cerr << "  " << diagnostic.message << '\n';
    }
    return false;
  }
  const std::array<svm_abi::ShaderTableCompileUnit, 1u> units{
      svm_abi::ShaderTableCompileUnit{
          .shader_index = 0u,
          .shader = program.program.get(),
          .context = {.background = true}}};
  auto table = svm_abi::compile_shader_table(units);
  if (!table.table.valid) {
    std::cerr << "Failed to compile benchmark environment SVM table on "
              << backend << ": " << table.table.diagnostic << '\n';
    return false;
  }

  auto scene = std::make_shared<SceneData>();
  scene->device = Device{device.impl_shared()};
  scene->shader_runtime = std::make_unique<ShaderRuntime>();
  auto &r = *scene->shader_runtime;
  r.geometry = std::make_unique<GeometryRuntime>();
  r.objects = std::make_unique<ObjectRuntime>();
  const auto dummy_raw = [&]<typename T>(Buffer<T> &buffer) {
    buffer = upload(device, stream, std::array<T, 16u>{});
  };
  const auto dummy = [&]<typename T>(BankedSvmBuffer<T> &buffer) {
    buffer.additional.clear();
    dummy_raw(buffer.primary);
  };
  dummy_raw(r.objects->object_buffer);
  dummy_raw(r.objects->object_flag_buffer);
  auto &g = *r.geometry;
  dummy(g.attribute_map_buffer);
  dummy(g.attribute_float_buffer);
  dummy(g.attribute_float2_buffer);
  dummy(g.attribute_float3_buffer);
  dummy(g.attribute_float4_buffer);
  dummy(g.attribute_uchar4_buffer);
  dummy(g.attribute_normal_buffer);
  dummy(g.triangle_vertex_buffer);
  dummy(g.triangle_index_buffer);
  dummy(g.triangle_shader_buffer);
  dummy(g.curve_key_buffer);
  dummy(g.curve_buffer);
  dummy(g.point_buffer);
  r.kernel_features = table.kernel_features | svm_abi::kernel_feature_path_tracing;
  r.word_buffer = upload(device, stream, table.table.words);
  r.kernel_shader_buffer = upload(device, stream, table.kernel_shaders);
  r.compilation = std::move(table);
  scene->background_shader_id = background_shader;
  scene->source_background_object_index = 13u;
  scene->background_map_weight = 1.0f;
  scene->background_map_width = width;
  scene->background_map_height = height;

  RenderKernelParameters params{};
  params.camera_transform = params.camera_inverse_transform = make_float4x4(1.0f);

  // Production distribution builder emits environment_importance_eval cost
  // model and constructs the full conditional/marginal CDFs.
  const auto distribution =
      build_background_sampling_distribution(scene, stream, params);
  if (!distribution) {
    std::cerr << "Production background distribution build failed on "
              << backend << '\n';
    return false;
  }
  std::vector<luisa::float2> marginal(height + 1u);
  stream << distribution->marginal.copy_to(luisa::span{marginal})
         << synchronize();
  bool cdf_valid = marginal[0u].y == 0.0f &&
                   marginal[height].y == 1.0f &&
                   marginal[height].x > 0.0f;
  for (std::size_t i = 0u; i < marginal.size(); ++i) {
    cdf_valid = cdf_valid && std::isfinite(marginal[i].x) &&
                std::isfinite(marginal[i].y) &&
                marginal[i].x >= 0.0f &&
                (i == 0u || marginal[i].y >= marginal[i - 1u].y);
  }
  if (!cdf_valid) {
    std::cerr << "Production background marginal CDF invalid on " << backend
              << '\n';
    return false;
  }

  auto radiance_buffer = device.create_buffer<luisa::float4>(pixel_count);
  auto bench_kernel = make_bench_importance_eval(scene, width, height);
#if defined(PSYCLES_COST_MODEL_ENABLE)
  bench_kernel.function()->set_name("environment_importance_eval");
#endif
  auto shader = psycles_bench::compile_bench_kernel(
      device, "environment_importance_eval", std::move(bench_kernel));
  auto dispatch_once = [&]() noexcept {
    stream << shader(radiance_buffer, params).dispatch(width, height);
  };

  psycles_bench::BenchCaseResult result;
  result.kernel = "environment_importance_eval";
  result.shape = std::to_string(width) + "x" + std::to_string(height);
  result.block_size = 64u;
  result.dispatch_size = luisa::make_uint3(width, height, 1u);
  result.timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch_once);
  psycles_bench::run_profile_scope(device, stream, bench_opt,
                                   "environment_importance_eval", dispatch_once);

  auto ok = true;
  if (!bench_opt.skip_verify) {
    std::vector<luisa::float4> pixels(pixel_count);
    stream << radiance_buffer.copy_to(luisa::span{pixels}) << synchronize();
    for (std::size_t i = 0u; i < pixels.size(); ++i) {
      const auto &p = pixels[i];
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
          p.x < 0.25f - 1.0e-5f || p.y < 0.5f - 1.0e-5f ||
          p.z < 1.0f - 1.0e-5f || p.x > 1.25f + 1.0e-4f ||
          p.y > 1.5f + 1.0e-4f || p.z > 2.0f + 1.0e-4f || p.w != 1.0f) {
        std::cerr << "environment_importance_eval non-positive/non-finite pixel "
                  << i << " on " << backend << '\n';
        ok = false;
        break;
      }
    }
    for (std::uint32_t y = 0u; ok && y < height; y += std::max(1u, height / 16u)) {
      for (std::uint32_t x = 0u; x < width; x += std::max(1u, width / 16u)) {
        const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        const auto expected = environment_oracle(u, v);
        const auto &actual = pixels[static_cast<std::size_t>(y) * width + x];
        if (std::abs(actual.x - expected.x) > 2.0e-4f ||
            std::abs(actual.y - expected.y) > 2.0e-4f ||
            std::abs(actual.z - expected.z) > 2.0e-4f) {
          std::cerr << "environment_importance_eval oracle mismatch on "
                    << backend << " at (" << x << ", " << y << "): {"
                    << actual.x << ", " << actual.y << ", " << actual.z
                    << "} expected {" << expected.x << ", " << expected.y
                    << ", " << expected.z << "}\n";
          ok = false;
          break;
        }
      }
    }
  }
  result.verified = !bench_opt.skip_verify && ok;
  result.correctness = ok ? "PASS" : "FAIL";
  const double ms = std::max(result.timing.median_ms, 1.0e-9);
  result.throughput = static_cast<double>(pixel_count) / (ms * 1.0e-3) / 1.0e6;
  result.unit = "Mpx/s";
  result.cost_model_path =
      psycles_bench::bench_cost_model_path(device, "environment_importance_eval");

  const std::vector<psycles_bench::BenchCaseResult> results{result};
  psycles_bench::print_bench_summary(results);
  bool json_ok = true;
  if (!bench_opt.json_path.empty()) {
    json_ok = psycles_bench::write_bench_json(
        bench_opt.json_path, backend, device_name,
        "psycles_luisa_cycles_svm_background_tests", results);
    if (!json_ok) {
      std::cerr << "Failed to write benchmark JSON to " << bench_opt.json_path << '\n';
    }
  }
  return ok && json_ok;
}
} // namespace

int main(int argc, char **argv) {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (bench_opt.list_only) {
    std::cout << "environment_importance_eval\n";
    return 0;
  }
  if (bench_opt.enabled) {
    const auto backend = std::string_view{argc > 1 ? argv[1] : "hip"};
    Context context{argv[0]};
    const auto names = context.backend_device_names(backend);
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    const auto device_name =
        names.empty() ? std::string_view{"unknown"}
                      : std::string_view{names.front().c_str(), names.front().size()};
    return run_background_benchmark(device, stream, backend, device_name, bench_opt) ? 0 : 1;
  }
  return run(argv[0], argc > 1 ? argv[1] : "hip") ? 0 : 1;
}
