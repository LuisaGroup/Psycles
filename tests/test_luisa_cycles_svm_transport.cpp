// SPDX-License-Identifier: Apache-2.0
// Analytic dielectric checks against the shared JIT sampler and evaluator.
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/shaders/context/shader.h>

#include "../src/render/shaders/closures/surface_shader.h"
#include "../src/render/surfaces/simple_closure.h"
#include "luisa_cycles_svm_test_kernel_globals.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <string_view>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
namespace closure = psycles::luisa_backend::cycles_closure;
namespace detail = psycles::luisa_backend::cycles_svm::detail;
namespace device_svm = psycles::luisa_backend::cycles_svm;
namespace lb = psycles::luisa_backend;
using Usage = psycles::compiler::cycles_svm::ClosureUsage;
constexpr auto mask = Usage::bit(closure::type_microfacet_ggx_glass);
struct Globals final : psycles::test_support::DefaultCyclesSvmKernelGlobals {
  [[nodiscard]] Usage closure_usage() const noexcept override {
    auto u = Usage{};
    u.surface_closure_mask = mask;
    u.microfacet_fresnel_mask = Usage::fresnel_anisotropic | Usage::fresnel_dielectric;
    return u;
  }
};

[[nodiscard]] device_svm::ShaderData
make_shader_data(device_svm::ClosurePool *pool) noexcept {
  const auto identity = make_float4x4(1.0f);
  return {make_float3(0.0f),
          make_float3(0.0f, 0.0f, 1.0f),
          make_float3(0.0f, 0.0f, 1.0f),
          make_float3(0.0f, 0.0f, 1.0f),
          0u,
          0u,
          0u,
          0u,
          0u,
          0.0f,
          0.0f,
          0u,
          0.0f,
          1.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          make_float3(1.0f, 0.0f, 0.0f),
          make_float3(0.0f, 1.0f, 0.0f),
          identity,
          identity,
          0x12345678u,
          pool};
}

constexpr unsigned stride = 7u;
constexpr unsigned cases = 12u;
constexpr unsigned count = cases * 64u;

auto transport_kernel() {
  return Kernel1D<Buffer<luisa::float4>>{[](BufferFloat4 out) noexcept {
    const UInt id = dispatch_x();
    const UInt test = id / 64u;
    const auto delta = test < 6u;
    const auto mixture = (test == 4u) | (test == 5u) | (test >= 10u);
    const auto reflect = (test == 1u) | (test == 8u);
    const auto exiting = (test == 3u) | (test == 9u);
    const Float eta = select(1.5f, 1.0f / 1.5f, exiting);
    const Float slope = select(0.0f, 0.16f, (test == 2u) | (test == 7u));
    const auto ns = normalize(make_float3(slope, 0.0f, 1.0f));
    const auto wi = normalize(make_float3(select(0.4f, 2.0f, test == 3u),
                                          0.0f, 1.0f));
    const auto normal = make_float3(0.0f, 0.0f, 1.0f);
    const auto ax = select(0.12f, 0.0f, delta);
    const auto ay = select(0.39f, 0.0f, delta);
    const auto populate = [&](device_svm::ClosurePool &pool, Expr<luisa::float3> n,
                              Expr<bool> reverse) {
      const auto glass = [&](Expr<float> ior, Expr<float> weight, Expr<float> probability) {
        const auto slot = pool.allocate(closure::type_microfacet_ggx_glass, make_float3(weight));
        pool.set_normal(slot.index, n);
        pool.set_sample_weight(slot.index, select(probability, 1.0f - probability,
                                                 delta & mixture & reverse));
        pool.set_microfacet_param(slot.index,
            {.alpha_x = ax, .alpha_y = ay, .ior = select(ior, 1.0f / ior, reverse),
             .energy_scale = 1.0f,
             .fresnel_type = static_cast<unsigned>(device_svm::MicrofacetFresnel::dielectric),
             .T = make_float3(1.0f, 0.0f, 0.0f)});
      };
      glass(eta, select(1.0f, 0.4f, mixture), select(1.0f, 0.25f, mixture));
      $if(mixture) {
        glass(1.32f, 0.6f, 0.75f);
        // A non-interface must not enter either the pick or its denominator.
        const auto d = pool.allocate(closure::type_diffuse, make_float3(0.4f));
        pool.set_normal(d.index, n);
        pool.set_sample_weight(d.index, 9.0f);
      };
    };
    device_svm::ClosurePool pool{3u}, back{3u};
    Globals kg;
    populate(pool, ns, false);
    auto sd = make_shader_data(&pool);
    sd.wi = wi;
    const Float z = select(select(0.85f, 0.22f, (test == 4u) | (test == 10u)),
                           0.0f, reflect);
    const Float3 rnd = make_float3((cast<float>(id % 8u) + 0.31f) / 8.0f,
                                   (cast<float>((id / 8u) % 8u) + 0.49f) / 8.0f, z);
    const auto domain = lb::ClosureDomain::SpecularInterfaces;
    const auto pick = detail::surface_shader_bsdf_bssrdf_pick(sd, rnd, domain);
    auto rad = lb::physical_radiance;
    rad.domain = domain;
    auto reduced = lb::cycles_radiance;
    reduced.domain = domain;
    const auto l = detail::surface_shader_bsdf_sample_closure(kg, sd, pick, mask, rad);
    const auto a = detail::surface_shader_bsdf_sample_closure(kg, sd, pick, mask, lb::photon_importance);
    const auto c = detail::surface_shader_bsdf_sample_closure(kg, sd, pick, mask, reduced);
    const auto wo = l.wo;
    const auto through = dot(wo, normal) < 0.0f;
    const auto flip = select(1.0f, -1.0f, through);
    populate(back, ns * flip, through);
    auto rev = make_shader_data(&back);
    rev.wi = wo;
    rev.N = rev.Ng = normal * flip;
    const auto f = detail::surface_shader_bsdf_eval(kg, sd, wo, device_svm::shader_use_mis, mask, rad);
    const auto b = detail::surface_shader_bsdf_eval(kg, rev, wi, device_svm::shader_use_mis, mask, lb::photon_importance);
    const auto p = detail::surface_shader_bsdf_pdf_pair(kg, sd, rev, mask, domain);
    const auto masses = detail::surface_shader_bsdf_atom_pair(
        kg, sd, rev, pick.index, pick.index, mask, domain);
    const UInt base = id * stride;
    out.write(base + 6u, make_float4(masses.forward, masses.reverse, 0.f, 0.f));
    out.write(base, make_float4(wo, l.eta));
    out.write(base + 1u, make_float4(l.evaluation.sum.x, l.evaluation.pdf,
                                     a.evaluation.sum.x, a.evaluation.pdf));
    out.write(base + 2u, make_float4(f.sum.x, p.forward, b.sum.x, p.reverse));
    out.write(base + 3u, make_float4(dot(wi, ns), dot(wo, ns), wi.z, wo.z));
    out.write(base + 4u, make_float4(c.evaluation.sum.x, c.evaluation.pdf,
                                     length(wo - a.wo), cast<float>(pick.index)));
    out.write(base + 5u, make_float4(wi, slope));
  }};
}

double reflectance(double c, double e) {
  const double s2 = (1.0 - c * c) / (e * e);
  if (s2 >= 1.0) { return 1.0; }
  const auto ct = std::sqrt(1.0 - s2);
  double rp = (e*c - ct)/(e*c + ct), rs = (c - e*ct)/(c + e*ct);
  return 0.5 * (rp*rp + rs*rs);
}

bool run(std::string_view backend, char **argv) {
  Context context{argv[0]};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  auto buf = device.create_buffer<luisa::float4>(stride * count);
  const auto shader = device.compile(transport_kernel(), ShaderOption{.enable_cache = false,
                                                                     .enable_fast_math = true});
  std::array<luisa::float4, stride * count> data{};
  stream << shader(buf).dispatch(count) << buf.copy_to(data.data()) << synchronize();
  unsigned errors = 0, valid[cases]{};
  double worst = 0.0;
  for (unsigned id = 0; id < count; ++id) {
    const unsigned t = id / 64;
    const auto check = [&](const char *name, double x, double y, double tol = 7e-4) {
      double err = std::abs(x-y) / std::max(1e-4, std::abs(y));
      if (!(err <= tol) && errors++ < 12)
        std::cerr << "case " << t << " row " << id << ' ' << name << " got " << x << " expected " << y << '\n';
      worst = std::max(err, worst);
    };
    const auto *row = &data[id * stride];
    const auto [o,s,v,n,c,w] = std::array{row[0],row[1],row[2],row[3],row[4],row[5]};
    const bool mixed = t == 4 || t == 5 || t >= 10;
    const bool second = t == 5 || t == 11;
    check("pick", c.w, double(second));
    if (s.y == 0.0f) { check("reject", s.w, 0.0); continue; }
    ++valid[t];
    const double e = second ? 1.32 : ((t == 3 || t == 9) ? 1.0/1.5 : 1.5);
    const bool tx = o.z < 0;
    const double adj = std::abs(double(n.x)*n.w/(double(n.y)*n.z));
    check("direction", c.z, 0);
    check("pdf mode", s.y, s.w);
    check("eta", o.w, tx ? e : 1.0);
    if (!mixed || t < 6)
      check("adjoint", s.z, s.x * adj * (tx ? e*e : 1));
    if (!mixed)
      check("camera", c.x/c.y, (s.x/s.y) * (tx ? e*e : 1));
    if (t < 6) {
      check("branch", double(tx), double(t != 1 && t != 3));
      const double f = reflectance(n.x, e);
      const double branch = tx ? 1-f : f;
      const double weight = mixed ? (second ? 0.6 : 0.4) : 1.0;
      const double pick = mixed ? (second ? 0.75 : 0.25) : 1.0;
      check("atom", s.y, pick * branch);
      check("forward mass", row[6].x, pick * branch);
      const double q = mixed && tx ? 1.0 - pick : pick;
      check("reverse mass", row[6].y, q * branch);
      check("energy", s.z, weight * branch * adj);
      check("delta fwd pdf", v.y, 0);
      check("delta rev pdf", v.w, 0);
      if (tx) check("Snell", 1.0-n.y*n.y, (1.0-n.x*n.x)/(e*e));
    } else {
      check("continuous fwd mass", row[6].x, 0);
      check("continuous rev mass", row[6].y, 0);
      check("sample/eval", s.x, v.x, 2e-3);
      check("sample/pdf", s.y, v.y, 2e-3);
      check("reciprocity", v.z, v.x * std::abs(double(n.z)/n.w), 2e-3);
      // Independent anisotropic GGX visible normal and refraction Jacobian.
      if (!mixed && tx) {
        const double x = w.x + e*o.x, y = w.y + e*o.y, z = w.z + e*o.z;
        const double l2 = x*x+y*y+z*z, slope = w.w, k = std::sqrt(1+slope*slope);
        const double hx = (x-slope*z)/k, hz = (slope*x+z)/k;
        const double m = (hx*hx/(.12*.12) + y*y/(.39*.39) + hz*hz) / l2;
        const double D = 1.0 / (std::numbers::pi*.12*.39*m*m);
        const double ci = std::abs(w.x*x + w.z*z)/std::sqrt(l2);
        const double co = std::abs(o.x*x + o.y*y + o.z*z)/std::sqrt(l2);
        auto G1 = [&](double dx, double dy, double dz) {
          const auto a = .12*(dx-slope*dz)/k, b = .39*dy, nz = (slope*dx+dz)/k;
          return 2.0/(1.0+std::sqrt(1.0+(a*a+b*b)/(nz*nz)));
        };
        const auto common = (1.0-reflectance(ci,e))*ci*co*D/l2;
        check("forward Jacobian", v.y, common * e*e * G1(w.x,0,w.z)/n.x, 3e-3);
        check("reverse Jacobian", v.w, common * G1(o.x,o.y,o.z)/std::abs(n.y), 3e-3);
      }
    }
  }
  for (auto v : valid) { if (v < 35) { ++errors; } }
  std::cout << "Transport " << backend << " rows " << count << " failures " << errors
            << " maximum relative error " << worst << " accepted";
  for (auto v : valid) { std::cout << ' ' << v; }
  std::cout << '\n';
  return errors == 0;
}

} // namespace

int main(int argc, char **argv) {
  const auto backend = std::string_view{argc > 1 ? argv[1] : "fallback"};
  return run(backend, argv) ? EXIT_SUCCESS : EXIT_FAILURE;
}
