#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/samplers/sample_dimensions.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/samplers/sampler.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::luisa_backend;
namespace c = psycles::contract;
using namespace luisa::compute;

class OffsetCustomSamplerInstance final : public b::SamplerInstance {
private:
  c::SamplerConfig _config;
  std::shared_ptr<b::SamplerInstance> _inner;

public:
  OffsetCustomSamplerInstance(c::SamplerConfig config,
                              std::shared_ptr<b::SamplerInstance> inner)
      : _config{std::move(config)}, _inner{std::move(inner)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "test_custom_sampler";
  }
  [[nodiscard]] c::SamplerConfig config() const noexcept override {
    return _config;
  }
  [[nodiscard]] bool prepare_for_total_samples(
      Device &device, Stream &stream, std::uint32_t total_samples) override {
    return _inner->prepare_for_total_samples(device, stream, total_samples);
  }
  [[nodiscard]] UInt pixel_hash(Expr<std::uint32_t> x, Expr<std::uint32_t> y,
                                Expr<std::uint32_t> seed)
      const noexcept override {
    return _inner->pixel_hash(x, y, seed ^ 0x9e3779b9u);
  }
  [[nodiscard]] Float sample_1d(Expr<std::uint32_t> sample,
                                Expr<std::uint32_t> rng_hash,
                                Expr<std::uint32_t> dimension)
      const noexcept override {
    return _inner->sample_1d(sample, rng_hash, dimension + 17u);
  }
  [[nodiscard]] Float2 sample_2d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return _inner->sample_2d(sample, rng_hash, dimension + 17u);
  }
  [[nodiscard]] Float3 sample_3d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return _inner->sample_3d(sample, rng_hash, dimension + 17u);
  }
  [[nodiscard]] Float4 sample_4d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return _inner->sample_4d(sample, rng_hash, dimension + 17u);
  }
  [[nodiscard]] Float2 sample_branched_2d(
      Expr<std::uint32_t> sample, Expr<std::uint32_t> rng_hash,
      Expr<std::uint32_t> rng_offset, Expr<std::uint32_t> branch,
      Expr<std::uint32_t> branch_count,
      std::uint32_t dimension) const noexcept override {
    return _inner->sample_branched_2d(sample, rng_hash, rng_offset, branch,
                                      branch_count, dimension);
  }
  [[nodiscard]] Float sample_volume_expansion_order(
      Expr<std::uint32_t> sample,
      Expr<std::uint32_t> rng_offset) const noexcept override {
    return _inner->sample_volume_expansion_order(sample, rng_offset);
  }
};

class OffsetCustomSamplerPlugin final : public b::SamplerPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "test_custom_sampler";
  }
  [[nodiscard]] c::SamplerKind kind() const noexcept override {
    return c::SamplerKind::custom;
  }
  [[nodiscard]] std::shared_ptr<b::SamplerInstance> create(
      Device &device, Stream &stream,
      const c::SamplerConfig &config) const override {
    auto ind = b::SamplerRegistry::instance().find("independent");
    auto inner = ind->create(
        device, stream,
        c::SamplerConfig{.kind = c::SamplerKind::independent});
    return std::make_shared<OffsetCustomSamplerInstance>(
        config, std::move(inner));
  }
};

[[nodiscard]] bool test_pmj_seed(Device &device, Stream &stream,
                                 const b::SamplerInstance &pmj) {
  constexpr auto n = 4096u;
  auto buf = device.create_buffer<luisa::uint4>(n);
  auto shader = device.compile<1u>([&](BufferVar<luisa::uint4> out, UInt seed) noexcept {
    const UInt i = dispatch_id().x;
    const UInt x = i & 63u;
    const UInt y = i >> 6u;
    const UInt h = pmj.pixel_hash(x, y, seed);
    const UInt old = x | (y << 6u) | (b::cycles_sampler::pixel_hash(x, y, 0u) << 12u);
    const Float2 v = pmj.sample_2d(i & 255u, h, 5u);
    out.write(i, make_uint4(h, old, v.x.as<luisa::uint>(), v.y.as<luisa::uint>()));
  });
  const auto draw = [&](std::uint32_t seed) {
    std::vector<luisa::uint4> result(n);
    stream << shader(buf, seed).dispatch(n) << buf.copy_to(result.data())
           << synchronize();
    return result;
  };
  const auto zero = draw(0u);
  const auto a = draw(17u);
  const auto other = draw(81u);
  const auto repeat = draw(17u);
  std::uint32_t changed = 0u;
  for (auto i = 0u; i < n; ++i) {
    const auto dx = ((a[i].x & 63u) - (i & 63u)) & 63u;
    const auto dy = (((a[i].x >> 6u) & 63u) - (i >> 6u)) & 63u;
    if (zero[i].x != zero[i].y || a[i].x != repeat[i].x ||
        a[i].z != repeat[i].z || a[i].w != repeat[i].w ||
        (dx | (dy << 6u)) != (a[0].x & 4095u)) {
      std::cerr << "PMJ seed-zero mapping, determinism or tile rotation failed\n";
      return false;
    }
    changed += (a[i].z != other[i].z || a[i].w != other[i].w) ? 1u : 0u;
  }
  if (changed < n * 9u / 10u) {
    std::cerr << "PMJ first cycle ignored the render seed\n";
    return false;
  }
  std::cout << "  [PASS] PMJ first cycle seed changed " << changed << "/" << n
            << " sample pairs with the blue-noise tile preserved\n";
  return true;
}

[[nodiscard]] bool test_registry_and_ranges(Device &device, Stream &stream,
                                            std::string_view backend) {
  auto &reg = b::SamplerRegistry::instance();
  for (const std::string_view expected :
       {"tabulated_sobol", "sobol_burley", "pmj02bn", "independent"}) {
    if (!reg.find(expected)) {
      std::cerr << "Missing built-in SamplerPlugin '" << expected << "'\n";
      return false;
    }
  }
  reg.register_plugin(std::make_shared<OffsetCustomSamplerPlugin>());
  const c::SamplerConfig custom_cfg{
      .kind = c::SamplerKind::custom,
      .plugin_name = "test_custom_sampler"};
  if (!reg.find("test_custom_sampler") || !reg.find(custom_cfg)) {
    std::cerr << "Custom SamplerPlugin lookup failed\n";
    return false;
  }

  const std::vector<c::SamplerConfig> configs{
      {.kind = c::SamplerKind::tabulated_sobol},
      {.kind = c::SamplerKind::sobol_burley},
      {.kind = c::SamplerKind::pmj02bn},
      {.kind = c::SamplerKind::independent},
      custom_cfg,
  };

  constexpr std::uint32_t kN = 256u;
  constexpr std::uint32_t kFloatsPerThread = 12u;
  auto out_buf = device.create_buffer<float>(kN * kFloatsPerThread);
  std::vector<float> host(kN * kFloatsPerThread, -1.0f);

  for (const auto &cfg : configs) {
    auto sampler = reg.create(device, stream, cfg);
    if (cfg.kind == c::SamplerKind::pmj02bn && !test_pmj_seed(device, stream, *sampler)) {
      return false;
    }
    static_cast<void>(sampler->prepare_for_total_samples(device, stream, 64u));
    auto shader = device.compile<1u>([&](BufferVar<float> out) noexcept {
      const UInt i = dispatch_id().x;
      const UInt x = i & 15u;
      const UInt y = i >> 4u;
      const UInt sample = i & 63u;
      const UInt h = sampler->pixel_hash(x, y, 2026u);
      const Float s1 = sampler->sample_1d(sample, h, 3u);
      const Float2 s2 = sampler->sample_2d(sample, h, 5u);
      const Float3 s3 = sampler->sample_3d(sample, h, 9u);
      const Float4 s4 = sampler->sample_4d(sample, h, 14u);
      const Float2 sb = sampler->sample_branched_2d(sample, h, 4u, 1u, 4u, 0u);
      const UInt base = i * kFloatsPerThread;
      out.write(base + 0u, s1);
      out.write(base + 1u, s2.x);
      out.write(base + 2u, s2.y);
      out.write(base + 3u, s3.x);
      out.write(base + 4u, s3.y);
      out.write(base + 5u, s3.z);
      out.write(base + 6u, s4.x);
      out.write(base + 7u, s4.y);
      out.write(base + 8u, s4.z);
      out.write(base + 9u, s4.w);
      out.write(base + 10u, sb.x);
      out.write(base + 11u, sb.y);
    });
    stream << shader(out_buf).dispatch(kN) << out_buf.copy_to(host.data())
           << synchronize();

    for (std::size_t idx = 0u; idx < host.size(); ++idx) {
      const float v = host[idx];
      if (!std::isfinite(v) || v < 0.0f || v >= 1.0f) {
        std::cerr << "Sample out of [0, 1) for sampler '" << sampler->name()
                  << "' on " << backend << ": val=" << v << '\n';
        return false;
      }
    }
    std::cout << "  [PASS] Unit sample range [0, 1) verified for '"
              << sampler->name() << "' on " << backend << '\n';
  }
  return true;
}

[[nodiscard]] c::SceneSnapshot make_furnace_scene() {
  c::SceneSnapshot scene;

  c::ShaderGraph bg;
  const auto bg_node = bg.add_node(psycles::compiler::node_type::background, "bg");
  static_cast<void>(bg.set_input(bg_node, "Color", c::SocketValue::color({1.0f, 1.0f, 1.0f})));
  static_cast<void>(bg.set_input(bg_node, "Strength", c::SocketValue::floating(1.0f)));
  bg.set_root(c::ShaderDomain::surface, c::OutputRef{bg_node, "Closure"});
  scene.materials.emplace(c::MaterialId{10u},
                          c::MaterialDesc{.name = "World",
                                          .shader = std::move(bg),
                                          .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  c::ShaderGraph diff;
  const auto diff_node =
      diff.add_node(psycles::compiler::node_type::diffuse_bsdf, "diff");
  static_cast<void>(diff.set_input(diff_node, "Color", c::SocketValue::color({0.8f, 0.8f, 0.8f})));
  static_cast<void>(diff.set_input(diff_node, "Roughness", c::SocketValue::floating(0.0f)));
  diff.set_root(c::ShaderDomain::surface, c::OutputRef{diff_node, "Closure"});
  scene.materials.emplace(c::MaterialId{1u},
                          c::MaterialDesc{.name = "GrayDiff",
                                          .shader = std::move(diff),
                                          .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{.shader_index = 1u}});

  c::TriangleMeshDesc quad;
  quad.positions = {
      {-2.0f, -2.0f, 0.0f},
      {2.0f, -2.0f, 0.0f},
      {2.0f, 2.0f, 0.0f},
      {-2.0f, 2.0f, 0.0f},
  };
  quad.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  quad.material_slots = {c::MaterialId{1u}};
  quad.triangle_material_slots = {0u, 0u};
  scene.geometries.emplace(c::GeometryId{1u}, std::move(quad));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u}, .cycles_compat = ::psycles::contract::CyclesInstanceCompatMeta{.object_index = 0u}});

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 2.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = cam_tfm,
                    .orthographic_scale = 2.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

[[nodiscard]] bool test_furnace_across_samplers(Device &device,
                                                std::string_view backend) {
  const auto scene = make_furnace_scene();
  b::LuisaPathTracerBackend renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::LuisaPathScheduler::wavefront_staged,
       .wavefront_frame_capacity = 4096u}};
  auto compiled = renderer.compile_scene(scene);
  if (!compiled.ok()) {
    for (const auto &d : compiled.diagnostics) {
      std::cerr << d.message << '\n';
    }
    return false;
  }

  const std::vector<std::pair<const char *, c::SamplerConfig>> cases{
      {"tabulated_sobol", {.kind = c::SamplerKind::tabulated_sobol}},
      {"sobol_burley", {.kind = c::SamplerKind::sobol_burley}},
      {"pmj02bn", {.kind = c::SamplerKind::pmj02bn}},
      {"independent", {.kind = c::SamplerKind::independent}},
      {"test_custom_sampler",
       {.kind = c::SamplerKind::custom,
        .plugin_name = "test_custom_sampler"}},
  };

  constexpr std::uint32_t kSize = 16u;
  constexpr std::uint32_t kSpp = 32u;
  std::vector<float> sobol_first;
  for (const auto &[label, cfg] : cases) {
    c::RenderSettings settings{.full_extent = {kSize, kSize},
                               .seed = 42u,
                               .pixel_filter = c::PixelFilter::box,
                               .filter_width = 1.0f};
    settings.integrator.sampler = cfg;
    settings.integrator.caustics_method = c::CausticsMethod::none;
    settings.integrator.max_bounces = 4u;
    settings.integrator.diffuse_bounces = 4u;
    settings.integrator.direct_light_sampling =
        c::DirectLightSampling::multiple_importance_sampling;
    settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

    auto session = renderer.create_session(*compiled.scene, settings);
    if (!session) {
      std::cerr << "Failed create_session for sampler " << label << '\n';
      return false;
    }
    psycles::io::MemoryOutputSink output;
    if (!session->render_samples(
            {.first = 0u, .count = kSpp, .offset = 0u, .total = kSpp},
            output)) {
      std::cerr << "Failed render_samples for sampler " << label << '\n';
      return false;
    }
    const auto image = output.find(c::PassKind::combined);
    if (!image || image->pixels.size() != kSize * kSize * 4u) {
      std::cerr << "Invalid combined buffer for sampler " << label << '\n';
      return false;
    }
    double sum = 0.0;
    for (std::size_t i = 0u; i < kSize * kSize; ++i) {
      for (std::size_t c_idx = 0u; c_idx < 3u; ++c_idx) {
        const float v = image->pixels[i * 4u + c_idx];
        if (!std::isfinite(v)) {
          std::cerr << "Non-finite pixel for sampler " << label << '\n';
          return false;
        }
        sum += v;
      }
    }
    const double mean = sum / static_cast<double>(kSize * kSize * 3u);
    if (std::abs(mean - 0.8) > 0.05) {
      std::cerr << "Unexpected furnace mean for sampler " << label << " on "
                << backend << ": mean=" << mean << " (expected 0.8)\n";
      return false;
    }
    if (std::string_view{label} == "sobol_burley") {
      sobol_first = image->pixels;
    }
    std::cout << "  [PASS] Furnace render sampler='" << label
              << "' mean=" << mean << " on " << backend << '\n';
  }

  // Verify deterministic repeatability for sobol_burley.
  {
    c::RenderSettings settings{.full_extent = {kSize, kSize},
                               .seed = 42u,
                               .pixel_filter = c::PixelFilter::box,
                               .filter_width = 1.0f};
    settings.integrator.sampler = {.kind = c::SamplerKind::sobol_burley};
    settings.integrator.caustics_method = c::CausticsMethod::none;
    settings.integrator.max_bounces = 4u;
    settings.integrator.diffuse_bounces = 4u;
    settings.integrator.direct_light_sampling =
        c::DirectLightSampling::multiple_importance_sampling;
    settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

    auto session = renderer.create_session(*compiled.scene, settings);
    psycles::io::MemoryOutputSink output;
    if (!session ||
        !session->render_samples(
            {.first = 0u, .count = kSpp, .offset = 0u, .total = kSpp},
            output)) {
      std::cerr << "Repeat render failed for sobol_burley\n";
      return false;
    }
    const auto image = output.find(c::PassKind::combined);
    if (!image || image->pixels.size() != sobol_first.size()) {
      std::cerr << "Repeat buffer size mismatch for sobol_burley\n";
      return false;
    }
    for (std::size_t i = 0u; i < sobol_first.size(); ++i) {
      if (std::abs(image->pixels[i] - sobol_first[i]) > 1.0e-5f) {
        std::cerr << "Non-deterministic sobol_burley output on " << backend
                  << '\n';
        return false;
      }
    }
    std::cout << "  [PASS] Determinism verified for sobol_burley on " << backend
              << '\n';
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
    Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    std::cout << "Running test_luisa_sampler_plugins on " << backend << "...\n";
    if (!test_registry_and_ranges(device, stream, backend) ||
        !test_furnace_across_samplers(device, backend)) {
      return EXIT_FAILURE;
    }
    std::cout << "test_luisa_sampler_plugins PASSED on " << backend << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "Exception in test_luisa_sampler_plugins: " << e.what()
              << '\n';
    return EXIT_FAILURE;
  }
}
