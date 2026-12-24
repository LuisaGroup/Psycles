#include "path_trace_comparison_test_support.h"
#include "psycles_kernel_bench_support.h"

#include "../src/render/sensors/film/layout.h"
#include "../src/render/sensors/film/pass_accessor.h"
#include "../src/render/sensors/film/light_pass.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/integrators/transport/trace_schema.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/volumes/volume_guiding.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/runtime/context.h>

namespace {

using namespace psycles;
using namespace psycles::compiler;
using namespace psycles::contract;
namespace trace_schema = psycles::luisa_backend::path_trace_schema;

constexpr auto width = 3u;
constexpr auto height = 2u;
constexpr auto sample_count = 8u;
constexpr auto traced_sample = 5u;

constexpr std::array pass_kinds{PassKind::combined,
                                PassKind::normal,
                                PassKind::albedo,
                                PassKind::glossy_color,
                                PassKind::transmission_color,
                                PassKind::emission,
                                PassKind::environment,
                                PassKind::diffuse_direct,
                                PassKind::diffuse_indirect,
                                PassKind::glossy_direct,
                                PassKind::glossy_indirect,
                                PassKind::transmission_direct,
                                PassKind::transmission_indirect,
                                PassKind::volume_direct,
                                PassKind::volume_indirect,
                                PassKind::sample_count};

[[nodiscard]] Mat4f translated(float x, float y, float z) noexcept {
  Mat4f result;
  result.elements[12u] = x;
  result.elements[13u] = y;
  result.elements[14u] = z;
  return result;
}

[[nodiscard]] ShaderGraph surface_shader() {
  ShaderGraph graph;
  const auto geometry =
      graph.add_node(node_type::geometry, "Per-sample dispatch geometry");
  const auto normal_vector = graph.add_node(
      node_type::normal_to_vector, "Per-sample dispatch normal vector");
  const auto normal_projection = graph.add_node(
      node_type::vector_math, "Per-sample dispatch normal projection");
  const auto shared_color = graph.add_node(node_type::constant_color,
                                           "Per-sample dispatch shared color");
  const auto parameter_mix =
      graph.add_node(node_type::mix_color, "Per-sample dispatch parameter mix");
  const auto local_mix =
      graph.add_node(node_type::mix_color, "Per-sample dispatch local mix");
  const auto principled =
      graph.add_node(node_type::principled_bsdf, "Per-sample dispatch surface");
  const auto configured =
      graph.set_property(normal_projection, "Operation",
                         SocketValue::string("DOT_PRODUCT")) &&
      graph.set_input(normal_projection, "B",
                      SocketValue::vector({0.0f, 0.0f, 0.31f})) &&
      graph.set_input(shared_color, "Color",
                      SocketValue::color({0.23f, 0.51f, 0.71f})) &&
      graph.set_input(parameter_mix, "Factor", SocketValue::floating(0.25f)) &&
      graph.set_input(local_mix, "Factor", SocketValue::floating(0.5f)) &&
      graph.connect({.node = geometry, .socket = "Normal"}, normal_vector,
                    "Normal") &&
      graph.connect({.node = normal_vector, .socket = "Vector"},
                    normal_projection, "A") &&
      graph.connect({.node = normal_projection, .socket = "Value"}, principled,
                    "Roughness") &&
      graph.connect({.node = shared_color, .socket = "Color"}, parameter_mix,
                    "A") &&
      graph.connect({.node = shared_color, .socket = "Color"}, parameter_mix,
                    "B") &&
      graph.connect({.node = parameter_mix, .socket = "Color"}, local_mix,
                    "A") &&
      graph.connect({.node = shared_color, .socket = "Color"}, local_mix,
                    "B") &&
      graph.connect({.node = local_mix, .socket = "Color"}, principled,
                    "BaseColor") &&
      graph.set_input(principled, "Metallic", SocketValue::floating(0.17f)) &&
      graph.set_input(principled, "EmissionColor",
                      SocketValue::color({0.04f, 0.015f, 0.007f})) &&
      graph.set_input(principled, "EmissionStrength",
                      SocketValue::floating(0.25f)) &&
      graph.connect({.node = geometry, .socket = "Normal"}, principled,
                    "Normal");
  if (!configured) {
    std::abort();
  }
  graph.set_root(ShaderDomain::surface,
                 OutputRef{.node = principled, .socket = "Closure"});
  return graph;
}

[[nodiscard]] ShaderGraph world_shader() {
  ShaderGraph graph;
  const auto emission =
      graph.add_node(node_type::emission, "Per-sample dispatch world");
  const auto configured =
      graph.set_input(emission, "Color",
                      SocketValue::color({0.12f, 0.18f, 0.27f})) &&
      graph.set_input(emission, "Strength", SocketValue::floating(0.35f));
  if (!configured) {
    std::abort();
  }
  graph.set_root(ShaderDomain::surface,
                 OutputRef{.node = emission, .socket = "Closure"});
  return graph;
}

[[nodiscard]] SceneSnapshot make_scene() {
  constexpr MaterialId surface_material{1u};
  constexpr MaterialId world_material{2u};
  constexpr GeometryId geometry{3u};
  constexpr InstanceId instance{4u};
  constexpr CameraId camera{5u};
  constexpr LightId light{6u};

  SceneSnapshot scene;
  scene.revision = 1u;
  scene.materials.emplace(surface_material,
                          MaterialDesc{.name = "Per-sample dispatch surface",
                                       .shader = surface_shader(),
                                       .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{.shader_index = 0u}});
  scene.materials.emplace(world_material,
                          MaterialDesc{.name = "Per-sample dispatch world",
                                       .shader = world_shader(),
                                       .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{.shader_index = 1u}});

  TriangleMeshDesc mesh;
  mesh.name = "Per-sample dispatch receiver";
  mesh.positions = {
      {-4.0f, -4.0f, 0.0f}, {4.0f, -4.0f, 0.0f}, {0.0f, 4.0f, 0.0f}};
  mesh.normals.values.assign(mesh.positions.size(), Vec3f{0.0f, 0.0f, 1.0f});
  mesh.triangles = {{0u, 1u, 2u}};
  mesh.material_slots = {surface_material};
  mesh.triangle_material_slots = {0u};
  mesh.triangle_smooth = {1u};
  mesh.triangle_random_per_island = {0.0f};
  scene.geometries.emplace(geometry, std::move(mesh));
  scene.instances.emplace(instance,
                          InstanceDesc{.name = "Per-sample dispatch receiver",
                                       .geometry = geometry,
                                       .transform = {},
                                       .cycles_compat = ::psycles::contract::CyclesInstanceCompatMeta{.object_index = 0u}});

  scene.cameras.emplace(camera,
                        CameraDesc{.name = "Per-sample dispatch camera",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 2.0f,
                                   .near_clip = 0.1f,
                                   .far_clip = 100.0f});
  scene.active_camera = camera;

  scene.lights.emplace(light,
                       LightDesc{.name = "Per-sample dispatch point light",
                                 .type = LightType::point,
                                 .transform = translated(0.4f, -0.25f, 2.0f),
                                 .color = {1.0f, 0.73f, 0.41f},
                                 .power = 35.0f,
                                 .size = 0.1f,
                                 .normalize = true,
                                 .is_sphere = true,
                                 .use_mis = true,
                                 .cast_shadow = true,
                                 .visibility_mask = all_ray_visibility,
                                 .cycles_compat = ::psycles::contract::CyclesLightCompatMeta{.shader_index = 2u, .object_index = 1u}});
  scene.world_shader = world_material;
  scene.world_sampling = WorldSampling::automatic;
  ::psycles::contract::ensure_cycles_compat(scene).background_object_index = 2u;
  return scene;
}

[[nodiscard]] RenderSettings make_settings() {
  RenderSettings settings{
      .full_extent = {.width = width, .height = height},
      .window = {},
      .seed = 11939u,
      .transparent_background = false,
      .pixel_filter = PixelFilter::box,
      .filter_width = 1.0f,
      .pass_alpha_threshold = 0.5f,
      .integrator = {.max_bounces = 2u,
                     .min_bounces = 0u,
                     .diffuse_bounces = 1u,
                     .glossy_bounces = 1u,
                     .transmission_bounces = 1u,
                     .volume_bounces = 0u,
                     .transparent_min_bounces = 0u,
                     .transparent_max_bounces = 2u,
                     .sample_clamp_direct = 0.0f,
                     .sample_clamp_indirect = 0.0f,
                     .filter_glossy = 0.0f,
                     .film_exposure = 1.0f,
                     .light_sampling_threshold = 0.01f,
                     .reflective_caustics = true,
                     .refractive_caustics = true,
                     .use_light_tree = false,
                     .direct_light_sampling =
                         DirectLightSampling::multiple_importance_sampling}};
  settings.passes.reserve(pass_kinds.size());
  for (const auto kind : pass_kinds) {
    settings.passes.emplace_back(
        PassRequest{.kind = kind,
                    .name = "dispatch-regression",
                    .channels = kind == PassKind::combined       ? 4u
                                : kind == PassKind::sample_count ? 1u
                                                                 : 3u});
  }
  return settings;
}

class TraceSink final : public psycles::luisa_backend::LuisaPathTraceSink {

public:
  std::optional<psycles::luisa_backend::LuisaPathTrace> trace;

  void write(const psycles::luisa_backend::LuisaPathTrace &value) override {
    trace = value;
  }
};

class ClosureHistogramSink final
    : public psycles::luisa_backend::LuisaSurfaceClosureCountHistogramSink {

public:
  std::optional<psycles::luisa_backend::LuisaSurfaceClosureCountHistogram>
      histogram;

  void write(const psycles::luisa_backend::LuisaSurfaceClosureCountHistogram
                 &value) override {
    histogram = value;
  }
};


struct RenderResult {
  psycles::io::MemoryOutputSink output;
  std::optional<psycles::luisa_backend::LuisaPathTrace> trace;
  std::optional<psycles::luisa_backend::LuisaSurfaceClosureCountHistogram>
      closure_histogram;
};

[[nodiscard]] std::optional<RenderResult>
render(luisa::compute::Context &context, std::string_view backend,
       psycles::luisa_backend::LuisaPathScheduler scheduler,
       std::uint32_t samples_per_dispatch, bool split_request,
       bool staged_surface_sorting = true, bool path_trace_enabled = true,
       bool staged_direct_light_queue = false,
       std::uint32_t wavefront_tail_megakernel_threshold =
           psycles::luisa_backend::luisa_wavefront_auto_tail_threshold,
       std::uint32_t wavefront_counter_readback_batch_size = 4u,
       std::uint32_t wavefront_counter_readback_pipeline_depth = 2u,
       std::uint32_t wavefront_frame_capacity = 128u,
       bool diagnostic_histograms_enabled = false,
       bool zero_nee_fixture = false) {
  auto device = context.create_device(backend);
  auto trace_sink = path_trace_enabled ? std::make_shared<TraceSink>()
                                       : std::shared_ptr<TraceSink>{};
  auto closure_histogram_sink = diagnostic_histograms_enabled
                                    ? std::make_shared<ClosureHistogramSink>()
                                    : std::shared_ptr<ClosureHistogramSink>{};
  const auto trace_request =
      trace_sink
          ? std::optional{psycles::luisa_backend::LuisaPathTraceRequest{
                .pixel_x = 1u,
                .pixel_y = 1u,
                .sample = traced_sample,
                .sink = trace_sink}}
          : std::optional<psycles::luisa_backend::LuisaPathTraceRequest>{};
  std::optional<
      psycles::luisa_backend::LuisaSurfaceClosureCountHistogramRequest>
      closure_histogram_request;
  if (closure_histogram_sink) {
    closure_histogram_request =
        psycles::luisa_backend::LuisaSurfaceClosureCountHistogramRequest{
            .sink = closure_histogram_sink};
  }
  psycles::luisa_backend::LuisaPathTracerBackend renderer{
      std::move(device),
      {.next_event_estimation = true,
       .scheduler = scheduler,
       .wavefront_frame_capacity = wavefront_frame_capacity,
       .wavefront_graph_worker_count = 5u,
       .wavefront_graph_selective_scheduling =
           scheduler ==
           psycles::luisa_backend::LuisaPathScheduler::wavefront_graph,
       .wavefront_counter_readback_batch_size =
           wavefront_counter_readback_batch_size,
       .wavefront_counter_readback_pipeline_depth =
           wavefront_counter_readback_pipeline_depth,
       .wavefront_tail_megakernel_threshold =
           wavefront_tail_megakernel_threshold,
       .staged_surface_sorting = staged_surface_sorting,
       .staged_direct_light_queue = staged_direct_light_queue,
       .persistent_worker_count = 128u,
       .persistent_block_size = 64u,
       .persistent_fetch_size = 4u,
       .path_trace = trace_request,
       .surface_closure_count_histogram = closure_histogram_request}};
  auto scene = make_scene();
  if (zero_nee_fixture) {
    // An emission-only surface has no BSDF that can receive the sampled
    // light.  The NEE state machine therefore exits before constructing a
    // shadow task, while its mathematically final contribution is still the
    // additive identity and must be present in the differential trace.
    scene.materials.at(MaterialId{1u}).shader = world_shader();
  }
  auto compilation = renderer.compile_scene(scene);
  if (!compilation.ok()) {
    for (const auto &diagnostic : compilation.diagnostics) {
      std::cerr << diagnostic.message << '\n';
    }
    return std::nullopt;
  }
  auto session = renderer.create_session(*compilation.scene, make_settings());
  if (!session) {
    return std::nullopt;
  }

  psycles::io::MemoryOutputSink output;
  if (split_request) {
    psycles::io::MemoryOutputSink partial;
    if (!session->render_samples(
            {.first = 0u, .count = 3u, .offset = 0u, .total = sample_count},
            partial) ||
        !session->render_samples({.first = 3u,
                                  .count = sample_count - 3u,
                                  .offset = 0u,
                                  .total = sample_count},
                                 output)) {
      return std::nullopt;
    }
  } else if (samples_per_dispatch > 0u && samples_per_dispatch < sample_count) {
    psycles::io::MemoryOutputSink partial;
    for (std::uint32_t offset = 0u; offset < sample_count;) {
      const auto chunk = std::min(samples_per_dispatch, sample_count - offset);
      const bool is_last = (offset + chunk) >= sample_count;
      if (!session->render_samples({.first = offset,
                                    .count = chunk,
                                    .offset = 0u,
                                    .total = sample_count},
                                   is_last ? output : partial)) {
        return std::nullopt;
      }
      offset += chunk;
    }
  } else if (!session->render_samples({.first = 0u,
                                       .count = sample_count,
                                       .offset = 0u,
                                       .total = sample_count},
                                      output)) {
    return std::nullopt;
  }
  if (trace_sink && !trace_sink->trace) {
    return std::nullopt;
  }
  if (closure_histogram_sink && !closure_histogram_sink->histogram) {
    return std::nullopt;
  }
  // Opt-in, lossless evidence for scheduler/fast-math triage. This observes
  // the already-rendered trace; it never changes a device path or tolerance.
  if (trace_sink && std::getenv("PSYCLES_SAMPLE_DISPATCH_TRACE_AUDIT")) {
    std::cerr << "dispatch_trace_begin " << static_cast<unsigned>(scheduler)
              << ' ' << samples_per_dispatch << ' ' << split_request
              << ' ' << staged_surface_sorting << ' '
              << wavefront_tail_megakernel_threshold << ' '
              << zero_nee_fixture << '\n';
    for (auto slot = std::size_t{}; slot < trace_sink->trace->slots.size(); ++slot) {
      std::cerr << "dispatch_trace_slot " << slot;
      for (const auto value : trace_sink->trace->slots[slot]) {
        std::cerr << ' ' << std::hex << std::bit_cast<std::uint32_t>(value)
                  << std::dec;
      }
      std::cerr << '\n';
    }
    std::cerr << "dispatch_trace_end\n";
  }
  return RenderResult{
      .output = std::move(output),
      .trace = trace_sink ? std::move(trace_sink->trace) : std::nullopt,
      .closure_histogram = closure_histogram_sink
                               ? std::move(closure_histogram_sink->histogram)
                               : std::nullopt};
}

[[nodiscard]] bool same_bits(float lhs, float rhs) noexcept {
  return std::bit_cast<std::uint32_t>(lhs) == std::bit_cast<std::uint32_t>(rhs);
}

[[nodiscard]] bool close(float lhs, float rhs,
                         float tolerance = 2.0e-5f) noexcept {
  return std::isfinite(lhs) && std::isfinite(rhs) &&
         std::abs(lhs - rhs) <=
             tolerance * std::max({1.0f, std::abs(lhs), std::abs(rhs)});
}

[[nodiscard]] bool compare_outputs(const RenderResult &reference,
                                   const RenderResult &candidate, bool exact,
                                   std::string_view label) {
  for (const auto kind : pass_kinds) {
    const auto *expected = reference.output.find(kind);
    const auto *actual = candidate.output.find(kind);
    if (expected == nullptr || actual == nullptr ||
        expected->channels != actual->channels ||
        expected->extent.width != actual->extent.width ||
        expected->extent.height != actual->extent.height ||
        expected->pixels.size() != actual->pixels.size()) {
      std::cerr << label << " changed pass shape "
                << static_cast<std::uint32_t>(kind) << '\n';
      return false;
    }
    for (auto i = std::size_t{0u}; i < expected->pixels.size(); ++i) {
      const auto matches =
          exact ? same_bits(expected->pixels[i], actual->pixels[i])
                : close(expected->pixels[i], actual->pixels[i]);
      if (!matches) {
        std::cerr << label << " changed pass "
                  << static_cast<std::uint32_t>(kind) << " value " << i
                  << ": expected " << expected->pixels[i] << ", got "
                  << actual->pixels[i] << '\n';
        return false;
      }
    }
  }
  if (reference.trace.has_value() != candidate.trace.has_value()) {
    std::cerr << label << " changed path-trace availability\n";
    return false;
  }
  if (reference.trace) {
    for (auto slot = std::size_t{0u}; slot < reference.trace->slots.size();
         ++slot) {
      for (auto component = std::size_t{0u};
           component < reference.trace->slots[slot].size(); ++component) {
        const auto expected = reference.trace->slots[slot][component];
        const auto actual = candidate.trace->slots[slot][component];
        const auto matches = psycles::test::trace_component_matches(
            slot, component, expected, actual, exact);
        if (!matches) {
          std::cerr << label << " changed path trace at slot " << slot
                    << ", component " << component << ": expected " << expected
                    << " (0x" << std::hex
                    << std::bit_cast<std::uint32_t>(expected) << "), got "
                    << std::dec << actual << " (0x" << std::hex
                    << std::bit_cast<std::uint32_t>(actual) << ")\n"
                    << std::dec;
          return false;
        }
      }
    }
  }
  return true;
}

// A resolve is observational. A partial read must not feed recovered
// highlights back into the bounded sum, reset moments, or change other AOVs.
[[nodiscard]] bool test_progressive_response(luisa::compute::Context &context,
                                             std::string_view backend) {
  psycles::luisa_backend::LuisaPathTracerBackend renderer{
      context.create_device(backend), {.next_event_estimation = true}};
  auto settings = make_settings();
  settings.sample_limit = FilmSampleLimit{.max_component = .025f};
  settings.integrator.film_exposure = 1.5f;
  const auto scene = make_scene();
  auto compilation = renderer.compile_scene(scene, settings);
  if (!compilation.ok()) { return false; }
  const auto run = [&](FilmSampleLimit::Mode mode, std::uint32_t chunk,
                       RenderResult &out) {
    settings.sample_limit->mode = mode;
    auto session = renderer.create_session(*compilation.scene, settings);
    if (!session) { return false; }
    for (auto first = 0u; first < sample_count;) {
      const auto count = std::min(chunk, sample_count - first);
      psycles::io::MemoryOutputSink partial;
      auto &sink = first + count == sample_count ? out.output : partial;
      if (!session->render_samples({.first = first, .count = count,
                                    .offset = 0u, .total = sample_count}, sink)) {
        return false;
      }
      const auto *samples = sink.find(PassKind::sample_count);
      first += count;
      if (!samples || !std::all_of(samples->pixels.begin(), samples->pixels.end(),
                                   [=](float v) { return v == float(first); })) {
        return false;
      }
    }
    return true;
  };
  using Mode = FilmSampleLimit::Mode;
  RenderResult bounded;
  if (!run(Mode::sensor, sample_count, bounded)) { return false; }
  const auto *base = bounded.output.find(PassKind::combined);
  if (!base) { return false; }
  bool recovered = false;
  for (const auto mode : {Mode::consistent, Mode::hue}) {
    RenderResult whole, split;
    if (!run(mode, sample_count, whole) || !run(mode, 3u, split) ||
        !compare_outputs(whole, split, true, "progressive sensor response")) {
      return false;
    }
    for (const auto kind : pass_kinds) {
      const auto *a = bounded.output.find(kind);
      const auto *b = whole.output.find(kind);
      if (!a || !b || a->pixels.size() != b->pixels.size()) { return false; }
      for (auto i = std::size_t{0}; i < a->pixels.size(); ++i) {
        const float v = b->pixels[i];
        if (!std::isfinite(v)) { return false; }
        if (kind == PassKind::combined && (i & 3u) != 3u) {
          recovered |= mode == Mode::consistent && v > a->pixels[i] + 1.e-5f;
        } else if (!same_bits(a->pixels[i], v)) {
          std::cerr << "Film response changed auxiliary or alpha value " << i << '\n';
          return false;
        }
      }
    }
  }
  if (!recovered) { std::cerr << "No supported residual recovered\n"; }
  return recovered;
}

[[nodiscard]] bool validate_reference(const RenderResult &result) {
  const auto *samples = result.output.find(PassKind::sample_count);
  const auto *combined = result.output.find(PassKind::combined);
  const auto *normal = result.output.find(PassKind::normal);
  const auto *albedo = result.output.find(PassKind::albedo);
  if (samples == nullptr || combined == nullptr || normal == nullptr ||
      albedo == nullptr || samples->pixels.size() != width * height) {
    return false;
  }
  if (!std::all_of(samples->pixels.begin(), samples->pixels.end(),
                   [](float value) noexcept {
                     return value == static_cast<float>(sample_count);
                   })) {
    std::cerr << "sample-count pass did not record every (pixel, sample)\n";
    return false;
  }
  const auto has_energy = [](const auto &image) noexcept {
    return std::any_of(
        image.pixels.begin(), image.pixels.end(), [](float value) noexcept {
          return std::isfinite(value) && std::abs(value) > 1.0e-6f;
        });
  };
  if (!has_energy(*combined) || !has_energy(*normal) || !has_energy(*albedo)) {
    std::cerr << "dispatch fixture did not exercise primary film passes\n";
    return false;
  }
  if (!result.trace) {
    std::cerr << "reference path trace is missing\n";
    return false;
  }
  const auto &rng =
      result.trace->slots[trace_schema::index(trace_schema::GlobalSlot::rng)];
  if (result.trace->sample != traced_sample ||
      rng[0u] != static_cast<float>(traced_sample)) {
    std::cerr << "dispatch.z did not preserve the absolute sample index\n";
    return false;
  }
  return true;
}

[[nodiscard]] bool validate_zero_nee_trace(const RenderResult &result) {
  if (!result.trace) {
    std::cerr << "zero-NEE fixture path trace is missing\n";
    return false;
  }
  const auto &contribution = result.trace->slots[trace_schema::index(
      0u, trace_schema::EventSlot::nee_contribution)];
  if (contribution[0u] != 0.0f || contribution[1u] != 0.0f ||
      contribution[2u] != 0.0f || contribution[3u] != 1.0f) {
    std::cerr << "rejected NEE event is not a written zero contribution: {"
              << contribution[0u] << ", " << contribution[1u] << ", "
              << contribution[2u] << ", " << contribution[3u] << "}\n";
    return false;
  }
  return true;
}

[[nodiscard]] bool
validate_closure_histograms(const RenderResult &single_request,
                            const RenderResult &split_request) {
  if (!single_request.closure_histogram || !split_request.closure_histogram) {
    std::cerr << "surface closure histogram is missing\n";
    return false;
  }
  const auto &expected = *single_request.closure_histogram;
  const auto &actual = *split_request.closure_histogram;
  if (!expected.exact || !actual.exact || expected.counts != actual.counts) {
    std::cerr << "surface closure histogram changed across sample "
                 "chunking\n";
    return false;
  }
  auto total = std::uint64_t{0u};
  for (const auto count : expected.counts) {
    total += count;
  }
  constexpr auto expected_surface_events =
      static_cast<std::uint64_t>(width) * height * sample_count;
  if (total != expected_surface_events ||
      expected.counts[3u] != expected_surface_events) {
    std::cerr << "surface closure histogram did not record exactly one "
                 "three-closure event per (pixel, sample): total "
              << total << ", count-3 " << expected.counts[3u] << '\n';
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// WP2B-1 benchmark mode: production film accessor kernels at 1920x1080 and
// multi-pass path renders at 512x512 x 16 spp.
// ---------------------------------------------------------------------------

namespace bench_detail {

using namespace luisa::compute;
namespace d = psycles::luisa_backend::detail;

constexpr std::uint32_t kBenchSpp = 16u;
constexpr std::uint32_t kDefaultFilmPixels = 1920u * 1080u;

[[nodiscard]] constexpr std::string_view pass_name(PassKind kind) noexcept {
  switch (kind) {
  case PassKind::combined: return "combined";
  case PassKind::normal: return "normal";
  case PassKind::albedo: return "albedo";
  case PassKind::glossy_color: return "glossy_color";
  case PassKind::transmission_color: return "transmission_color";
  case PassKind::emission: return "emission";
  case PassKind::environment: return "environment";
  case PassKind::diffuse_direct: return "diffuse_direct";
  case PassKind::diffuse_indirect: return "diffuse_indirect";
  case PassKind::glossy_direct: return "glossy_direct";
  case PassKind::glossy_indirect: return "glossy_indirect";
  case PassKind::transmission_direct: return "transmission_direct";
  case PassKind::transmission_indirect: return "transmission_indirect";
  case PassKind::volume_direct: return "volume_direct";
  case PassKind::volume_indirect: return "volume_indirect";
  case PassKind::sample_count: return "sample_count";
  default: return "unknown";
  }
}

[[nodiscard]] constexpr std::uint32_t pass_channels(PassKind kind) noexcept {
  return kind == PassKind::combined ? 4u : (kind == PassKind::sample_count ? 1u : 3u);
}

[[nodiscard]] constexpr double resolve_bytes_per_pixel(PassKind kind) noexcept {
  const double out_bytes = static_cast<double>(pass_channels(kind)) * 4.0;
  switch (kind) {
  case PassKind::diffuse_direct:
  case PassKind::diffuse_indirect:
  case PassKind::glossy_direct:
  case PassKind::glossy_indirect:
  case PassKind::transmission_direct:
  case PassKind::transmission_indirect:
    return 4.0 + 32.0 + out_bytes;
  case PassKind::sample_count:
    return 4.0 + out_bytes;
  default:
    return 4.0 + 16.0 + out_bytes;
  }
}

[[nodiscard]] std::array<float, 4u> expected_resolved(
    PassKind kind, float jitter, std::uint32_t spp) noexcept {
  const auto lp = [](std::uint32_t k) noexcept {
    return std::array<float, 3u>{static_cast<float>(k + 1u),
                                 static_cast<float>(k + 2u),
                                 static_cast<float>(k + 3u)};
  };
  const auto lp4 = [](std::uint32_t k) noexcept {
    return luisa::make_float4(static_cast<float>(k + 1u),
                              static_cast<float>(k + 2u),
                              static_cast<float>(k + 3u), 1.0f);
  };
  const float inv = 1.0f / static_cast<float>(spp);
  const auto scaled = [](std::array<float, 3u> v, float s) noexcept {
    return std::array<float, 4u>{v[0] * s, v[1] * s, v[2] * s, 0.0f};
  };
  // Direct/indirect light passes are not divided by spp in resolve_pass;
  // diffuse passes divide by albedo (0.5), while glossy/transmission passes
  // divide by their corresponding color pass (glossy_color lp(10),
  // transmission_color lp(11)) and multiply by exposure (1.0).
  const auto divided = [&](std::uint32_t num, std::uint32_t den) noexcept {
    const auto v = d::safe_divide_even_color(lp4(num), lp4(den));
    return std::array<float, 4u>{v.x, v.y, v.z, 0.0f};
  };
  switch (kind) {
  case PassKind::combined:
    return {(1.0f + jitter) * inv, (2.0f + jitter) * inv,
            (3.0f + jitter) * inv,
            std::clamp(1.0f - 4.0f * inv, 0.0f, 1.0f)};
  case PassKind::normal:
    return scaled({0.25f, 0.5f, 0.75f}, inv);
  case PassKind::albedo:
    return scaled({0.5f, 0.5f, 0.5f}, inv);
  case PassKind::glossy_color:
    return scaled(lp(10u), inv);
  case PassKind::transmission_color:
    return scaled(lp(11u), inv);
  case PassKind::emission:
    return scaled(lp(8u), inv);
  case PassKind::environment:
    return scaled(lp(9u), inv);
  case PassKind::volume_direct:
    return scaled(lp(6u), inv);
  case PassKind::volume_indirect:
    return scaled(lp(7u), inv);
  case PassKind::diffuse_direct:
    return scaled(lp(0u), 2.0f);
  case PassKind::diffuse_indirect:
    return scaled(lp(1u), 2.0f);
  case PassKind::glossy_direct:
    return divided(2u, 10u);
  case PassKind::glossy_indirect:
    return divided(3u, 10u);
  case PassKind::transmission_direct:
    return divided(4u, 11u);
  case PassKind::transmission_indirect:
    return divided(5u, 11u);
  case PassKind::sample_count:
    return {static_cast<float>(spp), 0.0f, 0.0f, 0.0f};
  default:
    return {0.0f, 0.0f, 0.0f, 0.0f};
  }
}

struct FilmBuffers {
  luisa::compute::Buffer<luisa::float4> combined, normal, albedo, light_passes, vol_raw, path_trace, diag;
  luisa::compute::Buffer<luisa::uint> sample_count, vol_denoised, vol_inter, mismatch;
  luisa::compute::Buffer<float> resolved;
};

void init_film_buffers(Device &device, Stream &stream,
                       FilmBuffers &buf, std::uint32_t pixels,
                       std::uint32_t spp) {
  Kernel1D init = [](BufferFloat4 combined, BufferFloat4 normal,
                     BufferFloat4 albedo, BufferFloat4 light_passes,
                     BufferUInt sample_count, UInt count, UInt samples) {
    const auto i = dispatch_x();
    $if(i < count) {
      const auto jitter = cast<float>(i % 7u) * 0.001f;
      combined.write(i, make_float4(1.0f + jitter, 2.0f + jitter,
                                    3.0f + jitter, 4.0f));
      normal.write(i, make_float4(0.25f, 0.5f, 0.75f, 1.0f));
      albedo.write(i, make_float4(0.5f, 0.5f, 0.5f, 1.0f));
      for (std::uint32_t k = 0u; k < d::light_pass_buffer_count; ++k) {
        light_passes.write(i * d::light_pass_buffer_count + k,
                           make_float4(static_cast<float>(k + 1u),
                                       static_cast<float>(k + 2u),
                                       static_cast<float>(k + 3u), 1.0f));
      }
      sample_count.write(i, samples);
    };
  };
  auto shader = device.compile(init);
  const luisa::uint zero = 0u;
  stream << shader(buf.combined, buf.normal, buf.albedo, buf.light_passes,
                   buf.sample_count, pixels, spp)
                .dispatch(pixels)
         << buf.mismatch.copy_from(luisa::span{&zero, 1u}) << synchronize();
}

[[nodiscard]] bool verify_resolved_pass(Stream &stream, FilmBuffers &buf,
                                        PassKind kind, std::uint32_t pixels,
                                        std::uint32_t spp) {
  const auto channels = pass_channels(kind);
  std::vector<float> host(static_cast<std::size_t>(pixels) * channels);
  stream << buf.resolved.view(0u, host.size()).copy_to(luisa::span{host}) << synchronize();
  const auto channels4 = static_cast<std::uint32_t>(channels);
  for (std::uint32_t i = 0u; i < pixels; ++i) {
    const auto jitter = static_cast<float>(i % 7u) * 0.001f;
    const auto expected = expected_resolved(kind, jitter, spp);
    for (std::uint32_t c = 0u; c < channels4; ++c) {
      const float actual = host[static_cast<std::size_t>(i) * channels4 + c];
      if (!std::isfinite(actual) ||
          std::abs(actual - expected[c]) > 2.0e-5f * std::max(1.0f, std::abs(expected[c]))) {
        std::cerr << "film_resolve_pass " << pass_name(kind) << " pixel " << i
                  << " channel " << c << " expected " << expected[c]
                  << " got " << actual << '\n';
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool verify_cleared_film(Stream &stream, FilmBuffers &buf,
                                       std::uint32_t pixels) {
  std::vector<luisa::float4> combined(pixels), normal(pixels), albedo(pixels);
  std::vector<luisa::uint> counts(pixels);
  stream << buf.combined.copy_to(luisa::span{combined})
         << buf.normal.copy_to(luisa::span{normal})
         << buf.albedo.copy_to(luisa::span{albedo})
         << buf.sample_count.copy_to(luisa::span{counts}) << synchronize();
  const auto is_zero = [](const luisa::float4 &v) noexcept {
    return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f && v.w == 0.0f;
  };
  for (std::uint32_t i = 0u; i < pixels; ++i) {
    if (!is_zero(combined[i]) || !is_zero(normal[i]) || !is_zero(albedo[i]) ||
        counts[i] != 0u) {
      std::cerr << "film_clear left non-zero data at pixel " << i << '\n';
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> extent_for_pixels(
    std::uint32_t pixels, std::uint32_t default_w, std::uint32_t default_h) noexcept {
  if (pixels == default_w * default_h) { return {default_w, default_h}; }
  const auto w = static_cast<std::uint32_t>(
      std::max(1.0, std::floor(std::sqrt(static_cast<double>(pixels) * default_w / default_h))));
  const auto h = std::max(1u, (pixels + w - 1u) / w);
  return {w, h};
}

[[nodiscard]] bool run_path_render_bench(
    Context &context, std::string_view backend,
    psycles::luisa_backend::LuisaPathScheduler scheduler,
    std::string_view name, std::uint32_t width, std::uint32_t height,
    const psycles_bench::BenchOptions &bench_opt,
    std::vector<psycles_bench::BenchCaseResult> &results) {
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  psycles::luisa_backend::LuisaPathTracerOptions options{
      .next_event_estimation = true,
      .scheduler = scheduler,
      .wavefront_frame_capacity = 1u << 20u};
  psycles::luisa_backend::apply_psycles_env_overrides(options);
  auto device_copy = luisa::compute::Device{device};
  psycles::luisa_backend::LuisaPathTracerBackend renderer{std::move(device), options};
  auto compilation = renderer.compile_scene(make_scene());
  if (!compilation.ok()) {
    for (const auto &diag : compilation.diagnostics) { std::cerr << diag.message << '\n'; }
    return false;
  }
  auto settings = make_settings();
  settings.full_extent = {.width = width, .height = height};
  auto session = renderer.create_session(*compilation.scene, settings);
  if (!session) { return false; }

  psycles::io::MemoryOutputSink sink;
  std::optional<double> reference_sum;
  bool render_ok = true;
  bool consistent = true;
  auto render_once = [&]() noexcept {
    session->reset(settings);
    sink = psycles::io::MemoryOutputSink{};
    render_ok = session->render_samples(
        {.first = 0u, .count = kBenchSpp, .offset = 0u, .total = kBenchSpp}, sink);
    if (!render_ok || bench_opt.skip_verify) { return; }
    const auto *counts = sink.find(PassKind::sample_count);
    const auto *combined = sink.find(PassKind::combined);
    if (counts == nullptr || combined == nullptr ||
        counts->pixels.size() != static_cast<std::size_t>(width) * height) {
      consistent = false;
      return;
    }
    double sum = 0.0;
    for (const auto v : counts->pixels) {
      if (v != static_cast<float>(kBenchSpp)) { consistent = false; return; }
    }
    for (const auto kind : pass_kinds) {
      const auto *img = sink.find(kind);
      if (img == nullptr ||
          img->pixels.size() != static_cast<std::size_t>(width) * height * img->channels) {
        consistent = false;
        return;
      }
      for (const auto v : img->pixels) {
        if (!std::isfinite(v)) { consistent = false; return; }
      }
    }
    for (std::size_t p = 0u; p < combined->pixels.size(); p += combined->channels) {
      sum += static_cast<double>(combined->pixels[p]) + combined->pixels[p + 1u] +
             combined->pixels[p + 2u];
    }
    if (!(sum > 1.0e-6)) { consistent = false; return; }
    if (!reference_sum.has_value()) {
      reference_sum = sum;
    } else if (std::abs(sum - *reference_sum) > 1.0e-4 * std::max(1.0, std::abs(*reference_sum))) {
      consistent = false;
    }
  };

  const auto timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, render_once);
  if (!render_ok) { return false; }
  psycles_bench::run_profile_scope(device, stream, bench_opt, name, render_once);
  if (!render_ok) { return false; }

  psycles_bench::BenchCaseResult result{};
  result.kernel = std::string{name};
  result.shape = std::to_string(width) + "x" + std::to_string(height) + "x" +
                 std::to_string(kBenchSpp);
  const bool per_sample =
      scheduler == psycles::luisa_backend::LuisaPathScheduler::megakernel_per_sample;
  result.block_size = per_sample ? 64u : options.wavefront_execution_block_size;
  result.dispatch_size = per_sample
                             ? luisa::uint3{(width + 7u) / 8u, (height + 7u) / 8u, kBenchSpp}
                             : luisa::uint3{std::min<std::uint32_t>(width * height * kBenchSpp,
                                                                    options.wavefront_frame_capacity),
                                            1u, 1u};
  result.timing = timing;
  result.throughput = timing.median_ms > 0.0
                          ? (static_cast<double>(width) * height * kBenchSpp) /
                                (timing.median_ms * 1.0e3)
                          : 0.0;
  result.unit = "Msamples/s";
  result.verified = !bench_opt.skip_verify && consistent;
  result.correctness = (bench_opt.skip_verify || consistent) ? "PASS" : "FAIL";
  result.cost_model_path = psycles_bench::bench_cost_model_path(device_copy, name);
  results.push_back(std::move(result));
  return true;
}

[[nodiscard]] int run_benchmarks(Context &context, std::string_view backend,
                                 const psycles_bench::BenchOptions &bench_opt) {
  constexpr std::array<const char *, 21u> kCaseNames{{
      "film_clear", "film_verify_sample_count", "film_resolve_pass",
      "film_resolve_pass_combined", "film_resolve_pass_normal", "film_resolve_pass_albedo",
      "film_resolve_pass_glossy_color", "film_resolve_pass_transmission_color",
      "film_resolve_pass_emission", "film_resolve_pass_environment",
      "film_resolve_pass_diffuse_direct", "film_resolve_pass_diffuse_indirect",
      "film_resolve_pass_glossy_direct", "film_resolve_pass_glossy_indirect",
      "film_resolve_pass_transmission_direct", "film_resolve_pass_transmission_indirect",
      "film_resolve_pass_volume_direct", "film_resolve_pass_volume_indirect",
      "film_resolve_pass_sample_count",
      "path_megakernel_per_sample", "path_wavefront_staged"}};
  const auto selected = [&](std::string_view name) {
    return psycles_bench::bench_kernel_selected(bench_opt, name);
  };
  std::vector<psycles_bench::BenchCaseResult> results;
  const auto finish = [&](bool setup_ok) -> int {
    psycles_bench::print_bench_summary(results);
    bool json_ok = true;
    if (!bench_opt.json_path.empty()) {
      const auto names = context.backend_device_names(backend);
      json_ok = psycles_bench::write_bench_json(
          bench_opt.json_path, backend,
          names.empty() ? "unknown" : std::string{names.front()},
          "psycles_luisa_sample_dispatch_film_tests", results);
      if (!json_ok) {
        std::cerr << "Failed to write benchmark JSON to " << bench_opt.json_path << '\n';
      }
    }
    const bool all_passed = std::all_of(results.begin(), results.end(), [](const auto &r) {
      return r.correctness == "PASS";
    });
    return setup_ok && all_passed && json_ok ? EXIT_SUCCESS : EXIT_FAILURE;
  };

  const bool any_film = std::any_of(kCaseNames.begin(), kCaseNames.begin() + 19,
                                    [&](const char *n) { return selected(n); });
  if (any_film) {
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    const auto [film_w, film_h] = extent_for_pixels(
        bench_opt.scale != 0u ? bench_opt.scale : kDefaultFilmPixels, 1920u, 1080u);
    const std::uint32_t pixels = film_w * film_h;
    std::shared_ptr<const d::FilmPassAccessorGpu> film_cache;
    const auto accessor = d::get_or_compile_film_pass_accessor(device, film_cache);
    FilmBuffers buf{
        .combined = device.create_buffer<luisa::float4>(pixels),
        .normal = device.create_buffer<luisa::float4>(pixels),
        .albedo = device.create_buffer<luisa::float4>(pixels),
        .light_passes = device.create_buffer<luisa::float4>(pixels * d::light_pass_buffer_count),
        .vol_raw = device.create_buffer<luisa::float4>(pixels * psycles::luisa_backend::volume_guiding::raw_pixel_stride),
        .path_trace = device.create_buffer<luisa::float4>(1u),
        .diag = device.create_buffer<luisa::float4>(1u),
        .sample_count = device.create_buffer<luisa::uint>(pixels),
        .vol_denoised = device.create_buffer<luisa::uint>(pixels * psycles::luisa_backend::volume_guiding::denoised_pixel_stride),
        .vol_inter = device.create_buffer<luisa::uint>(pixels * psycles::luisa_backend::volume_guiding::denoised_pixel_stride),
        .mismatch = device.create_buffer<luisa::uint>(1u),
        .resolved = device.create_buffer<float>(static_cast<std::size_t>(pixels) * 4u)};

    auto record_film = [&](std::string_view name, std::string shape, double bytes,
                           auto &&dispatch, auto &&verify) {
      const auto timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch);
      psycles_bench::run_profile_scope(device, stream, bench_opt, name, dispatch);
      const bool ok = bench_opt.skip_verify || std::invoke(verify);
      psycles_bench::BenchCaseResult r{};
      r.kernel = std::string{name};
      r.shape = std::move(shape);
      r.block_size = 256u;
      r.dispatch_size = luisa::uint3{pixels, 1u, 1u};
      r.timing = timing;
      r.throughput = timing.median_ms > 0.0 ? bytes / (timing.median_ms * 1.0e6) : 0.0;
      r.unit = "GB/s";
      r.verified = !bench_opt.skip_verify && ok;
      r.correctness = ok ? "PASS" : "FAIL";
      r.cost_model_path = psycles_bench::bench_cost_model_path(device, name);
      results.push_back(std::move(r));
    };

    const std::string film_shape = std::to_string(film_w) + "x" + std::to_string(film_h);
    if (selected("film_clear")) {
      record_film(
          "film_clear", film_shape, static_cast<double>(pixels) * 308.0 + 16.0,
          [&] {
            stream << accessor->clear_film(
                           buf.combined, buf.normal, buf.albedo, buf.light_passes,
                           buf.sample_count, buf.vol_raw, buf.vol_denoised, buf.vol_inter,
                           buf.path_trace, buf.diag, pixels, 1u, 0u)
                          .dispatch(pixels);
          },
          [&] { return verify_cleared_film(stream, buf, pixels); });
    }
    if (selected("film_verify_sample_count")) {
      init_film_buffers(device, stream, buf, pixels, kBenchSpp);
      record_film(
          "film_verify_sample_count", film_shape, static_cast<double>(pixels) * 4.0,
          [&] {
            stream << accessor->verify_sample_count(buf.sample_count, buf.mismatch,
                                                    pixels, kBenchSpp)
                          .dispatch(pixels);
          },
          [&] {
            luisa::uint mismatch = ~0u;
            stream << buf.mismatch.copy_to(luisa::span{&mismatch, 1u}) << synchronize();
            return mismatch == 0u;
          });
    }
    if (selected("film_resolve_pass")) {
      init_film_buffers(device, stream, buf, pixels, kBenchSpp);
      double total_bytes = 0.0;
      for (const auto kind : pass_kinds) {
        total_bytes += static_cast<double>(pixels) * resolve_bytes_per_pixel(kind);
      }
      record_film(
          "film_resolve_pass", film_shape + "x16", total_bytes,
          [&] {
            for (const auto kind : pass_kinds) {
              stream << accessor->resolve_pass(
                             buf.combined, buf.normal, buf.albedo, buf.light_passes,
                             buf.diag, buf.sample_count, buf.resolved, 0u, pixels,
                             static_cast<std::uint32_t>(kind), pass_channels(kind), 1.0f)
                            .dispatch(accessor->resolve_dispatch_size(pixels));
            }
          },
          [&] {
            for (const auto kind : pass_kinds) {
              stream << accessor->resolve_pass(
                             buf.combined, buf.normal, buf.albedo, buf.light_passes,
                             buf.diag, buf.sample_count, buf.resolved, 0u, pixels,
                             static_cast<std::uint32_t>(kind), pass_channels(kind), 1.0f)
                            .dispatch(accessor->resolve_dispatch_size(pixels));
              if (!verify_resolved_pass(stream, buf, kind, pixels, kBenchSpp)) { return false; }
            }
            return true;
          });
    }
    for (const auto kind : pass_kinds) {
      const std::string case_name = "film_resolve_pass_" + std::string{pass_name(kind)};
      if (!selected(case_name)) { continue; }
      init_film_buffers(device, stream, buf, pixels, kBenchSpp);
      record_film(
          case_name, film_shape,
          static_cast<double>(pixels) * resolve_bytes_per_pixel(kind),
          [&] {
            stream << accessor->resolve_pass(
                           buf.combined, buf.normal, buf.albedo, buf.light_passes,
                           buf.diag, buf.sample_count, buf.resolved, 0u, pixels,
                           static_cast<std::uint32_t>(kind), pass_channels(kind), 1.0f)
                          .dispatch(accessor->resolve_dispatch_size(pixels));
          },
          [&] { return verify_resolved_pass(stream, buf, kind, pixels, kBenchSpp); });
      results.back().cost_model_path =
          psycles_bench::bench_cost_model_path(device, "film_resolve_pass");
    }
  }

  const auto [path_w, path_h] = extent_for_pixels(
      bench_opt.scale != 0u ? bench_opt.scale : 512u * 512u, 512u, 512u);
  bool path_ok = true;
  if (selected("path_megakernel_per_sample")) {
    path_ok = run_path_render_bench(
                  context, backend, psycles::luisa_backend::LuisaPathScheduler::megakernel_per_sample,
                  "path_megakernel_per_sample", path_w, path_h, bench_opt, results) && path_ok;
  }
  if (selected("path_wavefront_staged")) {
    path_ok = run_path_render_bench(
                  context, backend, psycles::luisa_backend::LuisaPathScheduler::wavefront_staged,
                  "path_wavefront_staged", path_w, path_h, bench_opt, results) && path_ok;
  }
  return finish(path_ok);
}

} // namespace bench_detail

} // namespace

int main(int argc, char **argv) {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (bench_opt.list_only) {
    std::cout << "film_clear\nfilm_verify_sample_count\nfilm_resolve_pass\n";
    for (const auto kind : pass_kinds) {
      std::cout << "film_resolve_pass_" << bench_detail::pass_name(kind) << '\n';
    }
    std::cout << "path_megakernel_per_sample\npath_wavefront_staged\n";
    return EXIT_SUCCESS;
  }
  const auto backend = std::string_view{argc > 1 ? argv[1] : "fallback"};
  luisa::compute::Context context{argv[0]};
  if (bench_opt.enabled) {
    return bench_detail::run_benchmarks(context, backend, bench_opt);
  }

  if (!test_progressive_response(context, backend)) {
    std::cerr << "Progressive sensor response failed\n";
    return EXIT_FAILURE;
  }
  const auto reference = render(
      context, backend, psycles::luisa_backend::LuisaPathScheduler::megakernel,
      sample_count, false);
  // The serial film path is the deterministic diagnostic oracle. Splitting
  // the same ordered sample range across host dispatches must remain
  // bit-exact for every pass; this catches accidental changes to exact-hash
  // validation without imposing bit identity on floating-point atomics.
  const auto deterministic = render(
      context, backend, psycles::luisa_backend::LuisaPathScheduler::megakernel,
      sample_count, true);
  const auto single_plane =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::megakernel_per_sample,
             1u, false);
  const auto per_sample =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::megakernel_per_sample,
             sample_count, false, true, true, false,
             psycles::luisa_backend::luisa_wavefront_auto_tail_threshold, 4u,
             2u, 128u, true);
  // Same atomic per-(pixel,sample) film topology as the deferred shadow
  // coroutine below, but without coroutine cuts. This isolates the semantic
  // effect of moving BSDF continuation construction before the shadow state
  // machine from host chunking and serial-vs-atomic accumulation order.
  const auto per_sample_no_trace =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::megakernel_per_sample,
             sample_count, false, true, false);
  const auto chunked =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::megakernel_per_sample,
             sample_count, true, true, true, false,
             psycles::luisa_backend::luisa_wavefront_auto_tail_threshold, 4u,
             2u, 128u, true);
  const auto wavefront = render(
      context, backend, psycles::luisa_backend::LuisaPathScheduler::wavefront,
      sample_count, false);
  const auto graph_wavefront =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::wavefront_graph,
             sample_count, false, true, true, false, 0u);
  // Exercise the CoroGraph-derived state-machine tail on the same graph and
  // all-pass film contract. The threshold exceeds this fixture's 48 logical
  // invocations, so any residual work after admission is eligible.
  const auto graph_wavefront_tail =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::wavefront_graph,
             sample_count, false, true, true, false, 128u, 1u, 1u);
  const auto staged_wavefront =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::wavefront_staged,
             sample_count, false);
  const auto staged_wavefront_unsorted =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::wavefront_staged,
             sample_count, false, false);
  // Same staged per-(pixel,sample) topology, with only the host/JIT
  // direct-light execution policy changed. No diagnostic trace is requested
  // because it intentionally keeps shadow evaluation inline and ordered.
  const auto staged_direct_inline =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::wavefront_staged,
             sample_count, false, true, false, false);
  const auto staged_direct_queued =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::wavefront_staged,
             sample_count, false, true, false, true);
  const auto staged_direct_queued_chunked =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::wavefront_staged, 3u,
             true, true, false, true);
  // A capacity below the six simultaneously resident pixel frames forces
  // refill and direct-light queue back-pressure across the 48 logical
  // (pixel, sample) instances. Runtime SoA offsets must preserve the same film
  // while the shader structure remains capacity-independent.
  const auto staged_direct_queued_small_capacity =
      render(context, backend,
             psycles::luisa_backend::LuisaPathScheduler::wavefront_staged,
             sample_count, false, true, false, true, 4096u, 4u, 2u, 3u);
  const auto persistent = render(
      context, backend, psycles::luisa_backend::LuisaPathScheduler::persistent,
      sample_count, false);
  const auto zero_nee = render(
      context, backend, psycles::luisa_backend::LuisaPathScheduler::megakernel,
      1u, false, true, true, false,
      psycles::luisa_backend::luisa_wavefront_auto_tail_threshold, 4u, 2u,
      128u, false, true);
  if (!reference || !deterministic || !single_plane || !per_sample ||
      !per_sample_no_trace || !chunked || !wavefront || !graph_wavefront ||
      !graph_wavefront_tail || !staged_wavefront ||
      !staged_wavefront_unsorted || !staged_direct_inline ||
      !staged_direct_queued || !staged_direct_queued_chunked ||
      !staged_direct_queued_small_capacity || !persistent || !zero_nee ||
      !validate_reference(*reference) ||
      !validate_zero_nee_trace(*zero_nee) ||
      !compare_outputs(*reference, *deterministic, true,
                       "deterministic serial chunking") ||
      !compare_outputs(*reference, *single_plane, false,
                       "single-plane atomic dispatch") ||
      !compare_outputs(*reference, *per_sample, false,
                       "batched per-sample dispatch") ||
      !compare_outputs(*reference, *chunked, false,
                       "chunked per-sample dispatch") ||
      !validate_closure_histograms(*per_sample, *chunked) ||
      !compare_outputs(*per_sample_no_trace, *staged_direct_inline, false,
                       "deferred shadow after surface continuation") ||
      !compare_outputs(*reference, *wavefront, false, "wavefront dispatch") ||
      !compare_outputs(*reference, *graph_wavefront, false,
                       "graph wavefront dispatch") ||
      !compare_outputs(*reference, *graph_wavefront_tail, false,
                       "graph wavefront tail dispatch") ||
      !compare_outputs(*reference, *staged_wavefront, false,
                       "staged wavefront dispatch") ||
      !compare_outputs(*reference, *staged_wavefront_unsorted, false,
                       "staged wavefront dispatch without surface sorting") ||
      !compare_outputs(*staged_direct_inline, *staged_direct_queued, false,
                       "queued direct-light visibility") ||
      !compare_outputs(*staged_direct_inline, *staged_direct_queued_chunked,
                       false, "chunked queued direct-light visibility") ||
      !compare_outputs(*staged_direct_inline,
                       *staged_direct_queued_small_capacity, false,
                       "small-capacity queued direct-light visibility") ||
      !compare_outputs(*reference, *persistent, false, "persistent dispatch")) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
