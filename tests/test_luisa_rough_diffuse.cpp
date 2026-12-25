// SPDX-License-Identifier: Apache-2.0
// Test the weighted closure, including the caller's albedo and the mixture PDF.
// A white furnace alone cannot distinguish two from three albedo factors.
#include "eon_reference.h"
#include "luisa_cycles_svm_test_kernel_globals.h"
#include "../src/render/shaders/closures/basic.h"
#include "../src/render/shaders/closures/bssrdf.h"
#include "../src/render/surfaces/mixture.h"

#include <psycles/render/spectra/cache.h>
#include <psycles/scene/scene.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using namespace luisa::compute;
namespace render = psycles::render;
namespace shaders = render::shaders;
namespace closure = shaders::closure;
namespace surfaces = render::surfaces;
namespace eon = psycles::test_support::eon;
using Usage = psycles::compiler::svm::ClosureUsage;

struct Globals final : psycles::test_support::DefaultKernelGlobals {
  const render::SpectrumInstance *spec;
  explicit Globals(const render::SpectrumInstance *s) noexcept : spec{s} {}
  [[nodiscard]] const render::SpectrumInstance *spectrum() const noexcept override {
    return spec;
  }
};

struct Probe {
  const char *name;
  luisa::float3 color;
  float roughness;
  float layer{1.0f};
  bool thin{};
};

constexpr std::array probes{
    Probe{"Lambert", luisa::float3{0.5f}, 0.0f},
    Probe{"white", luisa::float3{1.0f}, 1.0f},
    Probe{"gray", luisa::float3{0.5f}, 1.0f},
    Probe{"gray-half", luisa::float3{0.5f}, 0.5f},
    Probe{"colored", {0.72f, 0.31f, 0.08f}, 0.63f},
    Probe{"layered", {0.72f, 0.31f, 0.08f}, 0.63f, 0.37f},
    Probe{"thin", {0.43f, 0.21f, 0.76f}, 0.4f, 0.65f, true}};

constexpr unsigned steps = 128u;
constexpr unsigned stride = 5u;
constexpr float anisotropy = 0.25f;

[[nodiscard]] auto kernel(const render::SpectrumInstance *spectrum) {
  constexpr auto mask = Usage::bit(closure::type_diffuse) |
                        Usage::bit(closure::type_oren_nayar) |
                        Usage::bit(closure::type_rough_translucent);
  return Kernel1D<Buffer<luisa::float4>, luisa::float4, float, unsigned>{
      [spectrum](BufferFloat4 out, Float4 input, Float layer, UInt thin) noexcept {
        const Globals kg{spectrum};
        const UInt id = dispatch_x();
        const UInt base = id * stride;
        const Float mu = ((id % steps).cast<float>() + 0.5f) / float(steps);
        const Bool transmit = id >= steps;
        const Float3 normal = make_float3(0.0f, 0.0f, 1.0f);
        const auto identity = make_float4x4(1.0f);
        shaders::ClosurePool pool{2u, {.spectral_dim = spectrum ? 4u : 0u}};
        shaders::ShaderData sd{
            make_float3(0.0f), normal, normal, normal,
            shaders::primitive_triangle, 0u, 0u, 0u,
            shaders::primitive_none, 0.0f, 0.0f, 0u, 0.0f, 1.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            make_float3(1.0f, 0.0f, 0.0f), make_float3(0.0f, 1.0f, 0.0f),
            identity, identity, 0u, &pool};
        if (spectrum) {
          sd.spectrum = spectrum;
          sd.wavelengths.emplace(spectrum->sample_wavelengths(Float{0.375f}));
        }
        const Float3 color = input.xyz();
        const Float3 weight = color * layer;
        $if(thin != 0u) {
          shaders::detail::thin_subsurface_setup(
              sd, normal, weight, anisotropy, input.w, color);
        }
        $elif(input.w == 0.0f) { shaders::detail::diffuse_setup(sd, normal, weight); }
        $else {
          shaders::detail::oren_nayar_setup(sd, normal, weight, input.w, color);
        };
        const Float3 wo = make_float3(sqrt(1.0f - mu * mu), 0.0f,
                                      select(mu, -mu, transmit));
        const auto direct = surfaces::evaluate_mixture(kg, sd, wo, shaders::shader_use_mis, mask);
        const Float3 u = make_float3(0.1f + 0.8f * mu, 0.31f, select(0.125f, 0.875f, transmit));
        const auto pick = surfaces::pick_closure(sd, u);
        const auto sampled = surfaces::sample_selected_closure(kg, sd, pick, mask);
        const auto replay = surfaces::evaluate_mixture(
            kg, sd, sampled.wo, shaders::shader_use_mis, mask);
        const auto write_value = [&](unsigned offset, const surfaces::MixtureEvaluation &e) {
          if (spectrum) {
            out.write(base + offset, e.spectral_sum->vec4());
          } else {
            out.write(base + offset, make_float4(e.sum, 0.0f));
          }
        };
        write_value(0u, direct);
        write_value(1u, sampled.evaluation);
        write_value(2u, replay);
        out.write(base + 3u, make_float4(direct.pdf, sampled.evaluation.pdf, replay.pdf, sampled.wo.z));
        out.write(base + 4u, make_float4(pool.count().cast<float>(), pick.index.cast<float>(),
                                         sampled.label.cast<float>(), sampled.eta));
      }};
}

[[nodiscard]] bool check(const Probe &probe, const std::vector<luisa::float4> &rows,
                         bool spectral) {
  const eon::Model model{probe.roughness};
  bool ok = true;
  const unsigned lanes = spectral ? 4u : 3u;
  const auto check_value = [&](std::string_view what, double value, double target,
                        unsigned row, unsigned lane) {
    if (std::isfinite(value) && std::abs(value - target) <= 8.0e-5) { return; }
    if (ok) {
      std::cerr << probe.name << " " << what << " row " << row << " lane " << lane
                << " got " << value << " expected " << target << '\n';
    }
    ok = false;
  };

  std::array<double, 4> flux{};
  for (unsigned i = 0u; i < steps * (probe.thin ? 2u : 1u); ++i) {
    const bool transmit = i >= steps;
    const double mu = (double(i % steps) + 0.5) / steps;
    const double fraction = probe.thin ? 0.5 * (1.0 + (transmit ? anisotropy : -anisotropy)) : 1.0;
    const auto *v = rows.data() + i * stride;
    const double sample_mu = transmit ? -v[3].w : v[3].w;
    check_value("hemisphere", sample_mu > 0.0 && sample_mu <= 1.0 ? 1.0 : 0.0, 1.0, i, 0u);
    check_value("eval PDF", v[3].x, fraction * mu / eon::pi, i, 0u);
    check_value("sample PDF", v[3].y, fraction * sample_mu / eon::pi, i, 0u);
    check_value("replay PDF", v[3].z, v[3].y, i, 0u);
    check_value("closure count", v[4].x, probe.thin ? 2u : 1u, i, 0u);
    check_value("picked closure", v[4].y, transmit ? 1u : 0u, i, 0u);
    check_value("label", v[4].z, closure::label_diffuse |
         (transmit ? closure::label_transmit : closure::label_reflect), i, 0u);
    for (unsigned lane = 0u; lane < lanes; ++lane) {
      const double rho = probe.color[spectral ? 0u : lane];
      const auto expected = [&](double cosine) {
        return probe.layer * fraction * model.projected(rho, 1.0, cosine, cosine);
      };
      check_value("eval", v[0][lane], expected(mu), i, lane);
      check_value("sample", v[1][lane], expected(sample_mu), i, lane);
      check_value("replay", v[2][lane], v[1][lane], i, lane);
      flux[lane] += v[0][lane] * (2.0 * eon::pi / steps);
    }
  }
  std::cout << (spectral ? "hero4 " : "RGB ") << probe.name << " reflectance";
  for (unsigned lane = 0u; lane < lanes; ++lane) {
    const double rho = probe.color[spectral ? 0u : lane];
    const double target = probe.layer * model.reflectance(rho, 1.0);
    check_value("hemisphere integral", flux[lane], target, steps, lane);
    std::cout << ' ' << flux[lane] << '/' << target;
  }
  std::cout << '\n';
  return ok;
}

[[nodiscard]] bool run(Device &device, Stream &stream,
                       const render::SpectrumInstance *spectrum) {
  const auto shader = device.compile(
      kernel(spectrum), ShaderOption{.enable_cache = false, .enable_fast_math = true});
  std::vector<luisa::float4> rows(2u * steps * stride);
  auto output = device.create_buffer<luisa::float4>(rows.size());
  bool ok = true;
  for (const auto &probe : probes) {
    // Achromatic reflectance gives an independent exact value at every wavelength.
    if (spectrum && (probe.color.x != probe.color.y || probe.color.x != probe.color.z)) {
      continue;
    }
    const luisa::float4 data{probe.color.x, probe.color.y, probe.color.z, probe.roughness};
    stream << shader(output, data, probe.layer, unsigned(probe.thin))
                  .dispatch(steps * (probe.thin ? 2u : 1u))
           << output.copy_to(rows.data()) << synchronize();
    ok &= check(probe, rows, spectrum != nullptr);
  }
  return ok;
}

} // namespace

int main(int argc, char **argv) {
  Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  auto stream = device.create_stream();
  bool ok = run(device, stream, nullptr);
  const psycles::scene::ShaderColorSpace color_space{};
  render::SpectrumCache cache{device, stream, color_space};
  const auto hero = render::SpectrumRegistry::instance().create(cache, {.plugin_name = "hero_4"});
  if (!hero || hero->dimension() != 4u) { return EXIT_FAILURE; }
  ok &= run(device, stream, hero.get());
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
