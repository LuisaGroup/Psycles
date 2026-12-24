#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/spectra/spectrum.h>

#include "../src/render/transport/direct/task.h"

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

static_assert(sizeof(b::detail::DirectLightTaskCall) == 224u,
              "DirectLightTaskCall base ABI must stay 224 bytes.");

class ForwardingCustomSpectrumInstance final : public b::SpectrumInstance {
private:
  c::SpectrumConfig _config;
  std::shared_ptr<b::SpectrumInstance> _inner;

public:
  ForwardingCustomSpectrumInstance(c::SpectrumConfig config,
                                   std::shared_ptr<b::SpectrumInstance> inner)
      : _config{std::move(config)}, _inner{std::move(inner)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "test_custom_spectrum";
  }
  [[nodiscard]] c::SpectrumConfig config() const noexcept override {
    return _config;
  }
  [[nodiscard]] std::uint32_t dimension() const noexcept override {
    return _inner->dimension();
  }
  [[nodiscard]] bool is_fixed() const noexcept override {
    return _inner->is_fixed();
  }
  [[nodiscard]] bool supports_dispersion() const noexcept override {
    return _inner->supports_dispersion();
  }
  [[nodiscard]] bool has_wavelength_state() const noexcept override {
    return _inner->has_wavelength_state();
  }
  [[nodiscard]] bool is_xyz3() const noexcept override {
    return _inner->is_xyz3();
  }
  [[nodiscard]] bool allows_negative_rgb() const noexcept override {
    return _inner->allows_negative_rgb();
  }
  [[nodiscard]] bool needs_wavefront_pdf_ratio(
      bool scene_has_dispersive) const noexcept override {
    return _inner->needs_wavefront_pdf_ratio(scene_has_dispersive);
  }
  [[nodiscard]] bool needs_rough_dispersion_lane_pdf(
      bool scene_has_dispersive) const noexcept override {
    return _inner->needs_rough_dispersion_lane_pdf(scene_has_dispersive);
  }
  [[nodiscard]] const b::cycles_spectrum::SpectralTablesGpu *
  tables() const noexcept override {
    return _inner->tables();
  }
  [[nodiscard]] b::SampledWavelengths sample_wavelengths(
      Expr<float> u) const noexcept override {
    return _inner->sample_wavelengths(u);
  }
  void init_wavefront_state(bool scene_has_dispersive, bool force_collapse,
                            Expr<float> u_lambda,
                            b::SampledSpectrum &throughput,
                            b::WavefrontSpectrumState &state,
                            UInt &path_flags) const noexcept override {
    _inner->init_wavefront_state(scene_has_dispersive, force_collapse, u_lambda,
                                 throughput, state, path_flags);
  }
  [[nodiscard]] b::SampledWavelengths reconstruct_wavelengths(
      const b::WavefrontSpectrumState &state,
      Expr<std::uint32_t> path_flags) const noexcept override {
    return _inner->reconstruct_wavelengths(state, path_flags);
  }
  [[nodiscard]] b::SampledWavelengths reconstruct_wavelengths_from_u(
      Expr<float> u_lambda, Expr<std::uint32_t> path_flags)
      const noexcept override {
    return _inner->reconstruct_wavelengths_from_u(u_lambda, path_flags);
  }
  [[nodiscard]] b::SampledSpectrum to_eval_order(
      const b::SampledSpectrum &s,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->to_eval_order(s, swl);
  }
  [[nodiscard]] b::SampledSpectrum from_eval_order(
      const b::SampledSpectrum &s,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->from_eval_order(s, swl);
  }
  void collapse_to_hero(b::SampledSpectrum &throughput,
                        b::WavefrontSpectrumState &state,
                        const b::SampledWavelengths &swl, UInt &path_flags,
                        Expr<float> hero_bsdf_weight) const noexcept override {
    _inner->collapse_to_hero(throughput, state, swl, path_flags,
                             hero_bsdf_weight);
  }
  [[nodiscard]] Float update_rough_dispersion_mis(
      b::SampledSpectrum &throughput, b::WavefrontSpectrumState &state,
      const b::SampledWavelengths &swl, const b::SampledSpectrum &f_eval,
      Expr<float> scalar_pdf,
      const std::optional<b::SampledSpectrum> &lane_pdf,
      UInt &path_flags) const noexcept override {
    return _inner->update_rough_dispersion_mis(throughput, state, swl, f_eval,
                                               scalar_pdf, lane_pdf, path_flags);
  }
  [[nodiscard]] Float mis_pdf(
      const b::WavefrontSpectrumState &state, const b::SampledWavelengths &swl,
      Expr<float> scalar_pdf,
      const std::optional<b::SampledSpectrum> &lane_pdf)
      const noexcept override {
    return _inner->mis_pdf(state, swl, scalar_pdf, lane_pdf);
  }
  [[nodiscard]] Float hero_caustic_factor(
      const b::WavefrontSpectrumState &state,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->hero_caustic_factor(state, swl);
  }
  [[nodiscard]] b::SampledSpectrum decode_reflectance(
      Expr<luisa::float3> rgb, const b::SampledWavelengths &swl)
      const noexcept override {
    return _inner->decode_reflectance(rgb, swl);
  }
  [[nodiscard]] b::SampledSpectrum decode_illuminant(
      Expr<luisa::float3> rgb, const b::SampledWavelengths &swl)
      const noexcept override {
    return _inner->decode_illuminant(rgb, swl);
  }
  [[nodiscard]] b::SampledSpectrum decode_scale_invariant(
      Expr<luisa::float3> rgb, const b::SampledWavelengths &swl)
      const noexcept override {
    return _inner->decode_scale_invariant(rgb, swl);
  }
  [[nodiscard]] b::SampledSpectrum decode_reflectance_eval(
      Expr<luisa::float3> rgb, const b::SampledWavelengths &swl)
      const noexcept override {
    return _inner->decode_reflectance_eval(rgb, swl);
  }
  [[nodiscard]] b::SampledSpectrum decode_illuminant_eval(
      Expr<luisa::float3> rgb, const b::SampledWavelengths &swl)
      const noexcept override {
    return _inner->decode_illuminant_eval(rgb, swl);
  }
  [[nodiscard]] b::SampledSpectrum decode_scale_invariant_eval(
      Expr<luisa::float3> rgb, const b::SampledWavelengths &swl)
      const noexcept override {
    return _inner->decode_scale_invariant_eval(rgb, swl);
  }
  [[nodiscard]] b::SampledSpectrum illuminant_spd_eval(
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->illuminant_spd_eval(swl);
  }
  [[nodiscard]] b::SampledSpectrum blackbody_eval(
      Expr<float> temperature_kelvin,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->blackbody_eval(temperature_kelvin, swl);
  }
  [[nodiscard]] b::SampledSpectrum wavelength_spd_eval(
      Expr<float> center_nm, const b::SampledWavelengths &swl)
      const noexcept override {
    return _inner->wavelength_spd_eval(center_nm, swl);
  }
  [[nodiscard]] Float3 evaluate_caustic_rgb(
      const b::SampledSpectrum &path_throughput, Expr<float> hero_cf,
      const b::SampledSpectrum &chain_product_eval, Expr<bool> chain_dispersive,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->evaluate_caustic_rgb(
        path_throughput, hero_cf, chain_product_eval, chain_dispersive, swl);
  }
  [[nodiscard]] Float3 caustic_bsdf_to_rgb(
      const b::SampledSpectrum &bsdf_eval, Expr<bool> chain_dispersive,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->caustic_bsdf_to_rgb(bsdf_eval, chain_dispersive, swl);
  }
  [[nodiscard]] Float3 to_rgb(
      const b::SampledSpectrum &radiance,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->to_rgb(radiance, swl);
  }
  [[nodiscard]] Float3 reflectance_to_rgb(
      const b::SampledSpectrum &reflectance,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->reflectance_to_rgb(reflectance, swl);
  }
  [[nodiscard]] Float luminance(
      const b::SampledSpectrum &reflectance,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->luminance(reflectance, swl);
  }
  [[nodiscard]] Float roulette_weight(
      const b::SampledSpectrum &throughput,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->roulette_weight(throughput, swl);
  }
  [[nodiscard]] Float channel_mis_pdf(
      const b::SampledSpectrum &pdf_channels, const b::SampledSpectrum &weights,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->channel_mis_pdf(pdf_channels, weights, swl);
  }
  [[nodiscard]] b::SampledSpectrum blackbody(
      Expr<float> temperature_kelvin,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->blackbody(temperature_kelvin, swl);
  }
  [[nodiscard]] b::SampledSpectrum wavelength_spd(
      Expr<float> center_nm, const b::SampledWavelengths &swl)
      const noexcept override {
    return _inner->wavelength_spd(center_nm, swl);
  }
  [[nodiscard]] Float hero_ior(
      Expr<float> ior_d, Expr<float> abbe_v,
      const b::SampledWavelengths &swl) const noexcept override {
    return _inner->hero_ior(ior_d, abbe_v, swl);
  }
  [[nodiscard]] b::SampledSpectrum lane_iors(
      Expr<float> ior_d, Expr<float> abbe_v,
      const b::SampledSpectrum &lambdas) const noexcept override {
    return _inner->lane_iors(ior_d, abbe_v, lambdas);
  }
  [[nodiscard]] b::ThinFilmDielectricSpectrumFresnel thin_film_dielectric_fresnel(
      const b::CyclesBsdfTableReader &services, Expr<float> thickness,
      Expr<float> film_ior, const b::SampledSpectrum &substrate_ior,
      const b::SampledSpectrum &f0, Expr<float> cosine_incoming,
      const b::SampledSpectrum &lambdas) const noexcept override {
    return _inner->thin_film_dielectric_fresnel(
        services, thickness, film_ior, substrate_ior, f0, cosine_incoming,
        lambdas);
  }
  [[nodiscard]] b::SampledSpectrum thin_film_f82_fresnel(
      const b::CyclesBsdfTableReader &services, Expr<float> thickness,
      Expr<float> film_ior, const b::SampledSpectrum &f0,
      const b::SampledSpectrum &b, Expr<float> cosine_incoming,
      const b::SampledSpectrum &lambdas) const noexcept override {
    return _inner->thin_film_f82_fresnel(services, thickness, film_ior, f0, b,
                                         cosine_incoming, lambdas);
  }
  [[nodiscard]] b::SampledSpectrum thin_film_conductor_fresnel(
      const b::CyclesBsdfTableReader &services, Expr<float> thickness,
      Expr<float> film_ior, const b::SampledSpectrum &substrate_ior,
      const b::SampledSpectrum &substrate_extinction,
      Expr<float> cosine_incoming,
      const b::SampledSpectrum &lambdas) const noexcept override {
    return _inner->thin_film_conductor_fresnel(
        services, thickness, film_ior, substrate_ior, substrate_extinction,
        cosine_incoming, lambdas);
  }
  [[nodiscard]] std::uint32_t extra_direct_light_queue_bytes()
      const noexcept override {
    return _inner->extra_direct_light_queue_bytes();
  }
  [[nodiscard]] std::uint32_t extra_caustics_queue_bytes()
      const noexcept override {
    return _inner->extra_caustics_queue_bytes();
  }
  void pack_direct_light_ext(
      Expr<ByteBuffer> buf, Expr<std::uint32_t> runtime_capacity,
      Expr<std::uint32_t> slot, std::uint32_t spectral_stripe_base,
      const b::SampledSpectrum &shadow_or_unshadowed,
      const b::SampledSpectrum *nee_path_throughput,
      const b::SampledSpectrum *light_shader,
      Expr<float> u_lambda) const noexcept override {
    _inner->pack_direct_light_ext(buf, runtime_capacity, slot,
                                  spectral_stripe_base, shadow_or_unshadowed,
                                  nee_path_throughput, light_shader, u_lambda);
  }
  void unpack_direct_light_ext(
      Expr<ByteBuffer> buf, Expr<std::uint32_t> runtime_capacity,
      Expr<std::uint32_t> slot, std::uint32_t spectral_stripe_base,
      Expr<luisa::float3> base_shadow_xyz, Expr<luisa::float3> base_nee_xyz,
      Expr<float> base_nee_w, Expr<luisa::float3> base_light_xyz,
      Expr<float> base_light_w, b::SampledSpectrum &out_shadow,
      b::SampledSpectrum *out_nee_path, b::SampledSpectrum *out_light_shader,
      Float &out_u_lambda) const noexcept override {
    _inner->unpack_direct_light_ext(
        buf, runtime_capacity, slot, spectral_stripe_base, base_shadow_xyz,
        base_nee_xyz, base_nee_w, base_light_xyz, base_light_w, out_shadow,
        out_nee_path, out_light_shader, out_u_lambda);
  }
  void pack_caustics_ext(
      Expr<ByteBuffer> buf, Expr<std::uint32_t> task_byte_base,
      std::uint32_t base_struct_bytes, const b::SampledSpectrum &path_throughput,
      const b::SampledSpectrum &light_shader) const noexcept override {
    _inner->pack_caustics_ext(buf, task_byte_base, base_struct_bytes,
                                path_throughput, light_shader);
  }
  void unpack_caustics_ext(
      Expr<ByteBuffer> buf, Expr<std::uint32_t> task_byte_base,
      std::uint32_t base_struct_bytes, Expr<luisa::float4> base_throughput,
      Expr<luisa::float4> base_light_shader,
      b::SampledSpectrum &out_throughput,
      b::SampledSpectrum &out_light_shader) const noexcept override {
    _inner->unpack_caustics_ext(buf, task_byte_base, base_struct_bytes,
                                  base_throughput, base_light_shader,
                                  out_throughput, out_light_shader);
  }
};

class ForwardingCustomSpectrumPlugin final : public b::SpectrumPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "test_custom_spectrum";
  }
  [[nodiscard]] c::SpectrumKind kind() const noexcept override {
    return c::SpectrumKind::custom;
  }
  [[nodiscard]] std::shared_ptr<b::SpectrumInstance> create(
      b::SpectrumTableCache &table_cache,
      const c::SpectrumConfig &config) const override {
    auto hero_plugin = b::SpectrumRegistry::instance().find("hero_4");
    auto inner = hero_plugin->create(
        table_cache, c::SpectrumConfig{.kind = c::SpectrumKind::hero_4});
    return std::make_shared<ForwardingCustomSpectrumInstance>(
        config, std::move(inner));
  }
};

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
  static_cast<void>(diff.set_input(diff_node, "Color", c::SocketValue::color({1.0f, 1.0f, 1.0f})));
  static_cast<void>(diff.set_input(diff_node, "Roughness", c::SocketValue::floating(0.0f)));
  diff.set_root(c::ShaderDomain::surface, c::OutputRef{diff_node, "Closure"});
  scene.materials.emplace(c::MaterialId{1u},
                          c::MaterialDesc{.name = "WhiteDiff",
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

[[nodiscard]] bool test_registry_and_invariants(Device &device,
                                                Stream &stream,
                                                std::string_view backend) {
  auto &reg = b::SpectrumRegistry::instance();
  for (const std::string_view expected :
       {"srgb", "xyz3", "hero_4", "hero_8", "one"}) {
    if (!reg.find(expected)) {
      std::cerr << "Missing built-in SpectrumPlugin '" << expected << "'\n";
      return false;
    }
  }

  reg.register_plugin(std::make_shared<ForwardingCustomSpectrumPlugin>());
  const c::SpectrumConfig custom_cfg{
      .kind = c::SpectrumKind::custom,
      .plugin_name = "test_custom_spectrum"};
  if (!reg.find("test_custom_spectrum") || !reg.find(custom_cfg)) {
    std::cerr << "Custom SpectrumPlugin lookup failed\n";
    return false;
  }

  // Test srgb lazy zero-table invariant first on its own clean cache.
  {
    b::SpectrumTableCache srgb_cache{device, stream};
    const auto srgb =
        srgb_cache.get_or_create({.kind = c::SpectrumKind::srgb}, &stream);
    if (srgb->dimension() != 3u || !srgb->is_fixed() || srgb->is_spectral() ||
        srgb->supports_dispersion() || srgb->has_wavelength_state() ||
        srgb->is_xyz3() || srgb->allows_negative_rgb() ||
        srgb->extra_direct_light_queue_bytes() != 0u ||
        srgb->extra_caustics_queue_bytes() != 0u ||
        srgb_cache.has_gpu_tables() || srgb_cache.has_xyz3_gpu_tables()) {
      std::cerr << "srgb invariant violation on " << backend << '\n';
      return false;
    }
  }

  b::SpectrumTableCache cache{device, stream};
  const auto xyz3 =
      cache.get_or_create({.kind = c::SpectrumKind::xyz3}, &stream);
  if (xyz3->dimension() != 3u || !xyz3->is_spectral() || !xyz3->is_xyz3() ||
      !xyz3->allows_negative_rgb() || !xyz3->supports_dispersion() ||
      !xyz3->has_wavelength_state() ||
      xyz3->needs_wavefront_pdf_ratio(false) ||
      !xyz3->needs_wavefront_pdf_ratio(true) ||
      xyz3->needs_rough_dispersion_lane_pdf(false) ||
      !xyz3->needs_rough_dispersion_lane_pdf(true) ||
      xyz3->extra_direct_light_queue_bytes() != 4u ||
      xyz3->extra_caustics_queue_bytes() != 0u ||
      !cache.has_xyz3_gpu_tables()) {
    std::cerr << "xyz3 invariant violation on " << backend << '\n';
    return false;
  }

  const auto hero4 =
      cache.get_or_create({.kind = c::SpectrumKind::hero_4}, &stream);
  const auto hero8 =
      cache.get_or_create({.kind = c::SpectrumKind::hero_8}, &stream);
  const auto one =
      cache.get_or_create({.kind = c::SpectrumKind::one_wavelength}, &stream);
  const auto custom = cache.get_or_create(custom_cfg, &stream);
  if (hero4->dimension() != 4u ||
      hero4->extra_direct_light_queue_bytes() != 16u ||
      hero4->extra_caustics_queue_bytes() != 0u ||
      hero8->dimension() != 8u || hero8->allows_negative_rgb() ||
      hero8->extra_direct_light_queue_bytes() != 64u ||
      hero8->extra_caustics_queue_bytes() != 32u ||
      one->dimension() != 1u || !one->is_spectral() ||
      one->extra_direct_light_queue_bytes() != 4u ||
      one->extra_caustics_queue_bytes() != 0u ||
      custom->name() != "test_custom_spectrum" || custom->dimension() != 4u) {
    std::cerr << "hero4/hero8/one/custom invariant violation on " << backend
              << '\n';
    return false;
  }

  std::cout << "  [PASS] SpectrumRegistry + zero-table srgb + ABI checks on "
            << backend << '\n';
  return true;
}

[[nodiscard]] bool test_furnace_across_plugins(Device &device,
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

  struct Case {
    const char *label;
    c::SpectrumConfig config;
    c::SpectralMode mode;
    double tolerance;
  };
  const std::vector<Case> cases{
      {"srgb", {.kind = c::SpectrumKind::srgb}, c::SpectralMode::none, 0.05},
      {"xyz3", {.kind = c::SpectrumKind::xyz3}, c::SpectralMode::xyz3, 0.08},
      {"hero_4", {.kind = c::SpectrumKind::hero_4}, c::SpectralMode::hero4, 0.08},
      {"hero_8", {.kind = c::SpectrumKind::hero_8}, c::SpectralMode::hero4, 0.08},
      {"one",
       {.kind = c::SpectrumKind::one_wavelength},
       c::SpectralMode::hero4,
       0.12},
      {"custom",
       {.kind = c::SpectrumKind::custom,
        .plugin_name = "test_custom_spectrum"},
       c::SpectralMode::hero4,
       0.08},
  };

  constexpr std::uint32_t kSize = 16u;
  constexpr std::uint32_t kSpp = 48u;
  for (const auto &tc : cases) {
    c::RenderSettings settings{.full_extent = {kSize, kSize},
                               .seed = 1234u,
                               .pixel_filter = c::PixelFilter::box,
                               .filter_width = 1.0f};
    settings.integrator.spectrum = tc.config;
    settings.integrator.spectral_rendering =
        (tc.config.kind != c::SpectrumKind::srgb);
    settings.integrator.spectral_mode = tc.mode;
    settings.integrator.caustics_method = c::CausticsMethod::none;
    settings.integrator.max_bounces = 8u;
    settings.integrator.diffuse_bounces = 8u;
    settings.integrator.direct_light_sampling =
        c::DirectLightSampling::multiple_importance_sampling;
    settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

    auto session = renderer.create_session(*compiled.scene, settings);
    if (!session) {
      std::cerr << "Failed create_session for spectrum plugin " << tc.label
                << '\n';
      return false;
    }
    psycles::io::MemoryOutputSink output;
    if (!session->render_samples(
            {.first = 0u, .count = kSpp, .offset = 0u, .total = kSpp},
            output)) {
      std::cerr << "Failed render_samples for spectrum plugin " << tc.label
                << '\n';
      return false;
    }
    const auto image = output.find(c::PassKind::combined);
    if (!image || image->pixels.size() != kSize * kSize * 4u) {
      std::cerr << "Invalid combined pass for spectrum plugin " << tc.label
                << '\n';
      return false;
    }
    std::array<double, 3u> mean{0.0, 0.0, 0.0};
    for (std::size_t i = 0u; i < kSize * kSize; ++i) {
      for (std::size_t c_idx = 0u; c_idx < 3u; ++c_idx) {
        const float v = image->pixels[i * 4u + c_idx];
        if (!std::isfinite(v)) {
          std::cerr << "Non-finite pixel in " << tc.label << " on " << backend
                    << '\n';
          return false;
        }
        mean[c_idx] += v;
      }
    }
    for (std::size_t c_idx = 0u; c_idx < 3u; ++c_idx) {
      mean[c_idx] /= static_cast<double>(kSize * kSize);
      if (std::abs(mean[c_idx] - 1.0) > tc.tolerance) {
        std::cerr << "Mean RGB out of furnace tolerance for " << tc.label
                  << " on " << backend << ": (" << mean[0u] << ", " << mean[1u]
                  << ", " << mean[2u] << ")\n";
        return false;
      }
    }
    std::cout << "  [PASS] Furnace render spectrum='" << tc.label << "' mean=("
              << mean[0u] << ", " << mean[1u] << ", " << mean[2u] << ") on "
              << backend << '\n';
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
    std::cout << "Running test_luisa_spectrum_plugins on " << backend << "...\n";
    if (!test_registry_and_invariants(device, stream, backend) ||
        !test_furnace_across_plugins(device, backend)) {
      return EXIT_FAILURE;
    }
    std::cout << "test_luisa_spectrum_plugins PASSED on " << backend << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "Exception in test_luisa_spectrum_plugins: " << e.what()
              << '\n';
    return EXIT_FAILURE;
  }
}
