#include "cycles_camera_projection_test_support.h"
#include "../src/render/sensors/camera.h"
#include "../src/render/shaders/context/kernel_globals.h"

#include <psycles/render/sensors/projection.h>
#include <psycles/core/transform.h>
#include <psycles/render/sensors/pixel_filter.h>
#include <luisa/xir/translators/ast2xir.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace luisa::compute;
using namespace psycles::luisa_backend::detail;
using namespace psycles::test_support;

namespace backend = psycles::luisa_backend;

class TestSensor final : public backend::SensorPlugin {
public:
  std::string_view name() const noexcept override { return "test_gate"; }

  CameraDimensionSample sample(const backend::SensorAddress &address,
                               const backend::SamplerInstance *) const noexcept override {
    return {address.full_height - 1u - address.full_y, address.seed + address.full_x,
            make_float2(.125f, .25f), make_float3(.5f, .625f, .75f)};
  }

  backend::SensorJitter filter(const BufferFloat &, const Float2 &sample,
                               bool piecewise) const noexcept override {
    return {sample.x, piecewise ? Float{sample.y * 2.f} : Float{sample.y}};
  }
};

class TestLens final : public backend::LensPlugin {
public:
  std::string_view name() const noexcept override { return "test_coating"; }

  backend::LensSupport support(const psycles::contract::CameraDesc &camera) const override {
    return {.spectral_transmission = true,
            .top_left_raster = camera.projection == psycles::contract::CameraProjection::panorama,
            .specialization = 17u};
  }

  CameraRaySample project(const backend::LensSample &sample) const noexcept override {
    // The absolute sample index and the pixel key must reach optics even
    // when the logical sample did not originate at dispatch index zero.
    auto origin = make_float3(cast<float>(sample.rng_hash), cast<float>(sample.sample_index),
                              sample.raster.y);
    auto ray = make_ray(origin, make_float3(0.f, 0.f, 1.f), 0.f, 1.f);
    if (!sample.wavelengths_nm) return {std::move(ray), sample.raster.x, sample.raster.y};
    return {std::move(ray), sample.raster.x, sample.raster.y,
            *sample.wavelengths_nm * (1.f / 1024.f)};
  }
};

bool check_camera_plugins(Device &device, Stream &stream, const SafeNormalizeCallable &safe,
                          const Buffer<float> &table) {
  using backend::SampledSpectrum;
  auto &lenses = backend::LensRegistry::instance();
  auto &sensors = backend::SensorRegistry::instance();
  psycles::contract::CameraDesc desc;
  desc.sensor_plugin = "test_gate";
  desc.lens_plugin = "test_coating";
  try {
    static_cast<void>(bind_camera(desc, true));
    return false;
  } catch (const std::invalid_argument &) {}
  sensors.register_plugin(std::make_shared<TestSensor>());
  try {
    static_cast<void>(bind_camera(desc, true));
    return false;
  } catch (const std::invalid_argument &) {}
  lenses.register_plugin(std::make_shared<TestLens>());
  const auto camera = bind_camera(desc, true);
  if (camera.optics.geometric_dispersion || !camera.optics.spectral_transmission ||
      camera.optics.specialization != 17u || !(camera == bind_camera(desc, true))) return false;
  lenses.register_plugin(std::make_shared<TestLens>());
  if (camera == bind_camera(desc, true)) return false;
  desc.projection = psycles::contract::CameraProjection::panorama;
  const auto panorama = bind_camera(desc, false);
  if (camera.optics.top_left_raster || !panorama.optics.top_left_raster) return false;

  Kernel1D<RenderKernelParameters, Buffer<float>, Buffer<luisa::float4>> kernel =
      [camera, panorama, safe](Var<RenderKernelParameters> p, BufferFloat data, BufferFloat4 dst) {
    const UInt index = 117u + dispatch_id().x;
    const UInt x = p.window_x + dispatch_id().x;
    const UInt y = p.window_y;
    const auto draw = sample_camera_dimensions(camera, nullptr, p, x, y, index);
    const auto nm = SampledSpectrum::from_vec4(make_float4(400.f, 500.f, 600.f, 700.f));
    auto coated = construct_camera_ray(camera, data, p, x, y, draw, index, safe, &nm);
    auto reference = construct_camera_ray(panorama, data, p, x, y, draw, index, safe);
    auto beta = SampledSpectrum::constant(4u, 2.f);
    apply_camera_transmission(beta, reference.transmission);
    apply_camera_transmission(beta, coated.transmission);
    dst.write(3u * dispatch_id().x, make_float4(coated.ray->origin(), coated.differential_position));
    dst.write(3u * dispatch_id().x + 1u, beta.vec4());
    apply_camera_transmission(beta, backend::CameraTransmission{Float{0.5f}});
    dst.write(3u * dispatch_id().x + 2u,
              make_float4(beta.vec4().xyz(), reference.differential_direction));
  };
  RenderKernelParameters p{};
  p.window_x = 4u;
  p.window_y = 3u;
  p.full_height = 21u;
  p.seed = 53u;
  auto shader = device.compile(kernel);
  auto buffer = device.create_buffer<luisa::float4>(6u);
  std::array<luisa::float4, 6u> out{};
  stream << shader(p, table, buffer).dispatch(2u) << buffer.copy_to(out.data()) << synchronize();
  for (unsigned i = 0u; i < 2u; ++i) {
    const auto &a = out[3u*i];
    if (a.x != 57.f + i || a.y != 117.f + i || a.z != 17.5f || a.w != 4.125f + i) return false;
    for (unsigned lane = 0u; lane < 4u; ++lane) {
      const auto v = (400.f + 100.f * lane) / 1024.f;
      if (out[3u*i+1u][lane] != 2.f * v ||
          out[3u*i+2u][lane] != (lane == 3u ? 3.75f : v)) return false;
    }
  }
  std::cout << "Sensor and lens registration, absolute addresses and transmission passed\n";
  return true;
}

bool run(const char *program, const char *backend_name) {
  Context context{program};
  auto device = context.create_device(backend_name);
  auto stream = device.create_stream();
  auto output = device.create_buffer<luisa::float4>(5u);
  auto scene = std::make_shared<LuisaSceneData>();
  scene->cycles_svm = std::make_unique<CyclesSvmRuntime>();
  scene->cycles_svm->geometry = std::make_unique<CyclesSvmGeometryRuntime>();
  scene->cycles_svm->objects = std::make_unique<CyclesSvmObjectRuntime>();
  // Deliberately simple input lookup table. The expected rays are sampled by
  // original Cycles at the resulting raster positions, not a CPU evaluator.
  psycles::sensors::PixelFilterTable filter{};
  for (unsigned i = 0u; i < filter.size(); ++i) {
    filter[i] = float(i) / float(filter.size() - 1u);
  }
  auto filter_buffer = device.create_buffer<float>(filter.size());
  stream << filter_buffer.copy_from(filter.data()) << synchronize();
  const SafeNormalizeCallable safe = [](Float3 v, Float3 fallback) {
    Float3 result = fallback;
    $if(dot(v, v) > 1.0e-20f) { result = normalize(v); };
    return result;
  };
  if (!check_camera_plugins(device, stream, safe, filter_buffer)) return false;
  std::ifstream oracle{PSYCLES_CAMERA_RAY_ORACLE};
  if (!oracle) { return false; }
  bool passed = true;
  for (unsigned i = 0u; i < camera_projection_inputs.size(); ++i) {
    const auto &c = camera_projection_inputs[i];
    RenderKernelParameters p{};
    p.full_width = c.width; p.full_height = c.height;
    const auto setup = psycles::sensors::make_projection(
        camera_projection_description(c), c.width, c.height);
    p.camera_raster_to_camera = to_luisa(setup.raster_to_camera);
    p.camera_world_to_ndc = to_luisa(setup.world_to_ndc);
    p.camera_dx = to_luisa(setup.dx); p.camera_dy = to_luisa(setup.dy);
    p.camera_inv_aperture_ratio = 1.0f / c.aperture_ratio;
    p.camera_near = c.near_clip; p.camera_far = c.far_clip;
    p.camera_aperture_radius = c.aperture; p.camera_focal_distance = c.focus;
    p.camera_aperture_ratio = c.aperture_ratio;
    p.camera_transform = to_luisa(c.transform);
    p.camera_inverse_transform = to_luisa(
        psycles::core::inverse_affine_transform(c.transform));
    Kernel1D<RenderKernelParameters, luisa::float2, Buffer<float>, Buffer<luisa::float4>>
        kernel = [c, safe, scene](Var<RenderKernelParameters> parameters, Float2 raster,
                            BufferFloat filter_table, BufferFloat4 out) {
      const UInt x = cast<unsigned>(floor(raster.x));
      const UInt y = cast<unsigned>(floor(raster.y));
      CameraDimensionSample sample{
          y, UInt{0u}, raster - floor(raster),
          make_float3(0.5f, camera_lens_sample.x, camera_lens_sample.y)};
      CameraProgram camera{};
      camera.projection = c.orthographic ? CameraProjection::orthographic : CameraProjection::perspective;
      camera.depth_of_field = c.aperture > 0.0f;
      camera.aperture_blades = c.blades;
      camera.aperture_rotation = c.rotation;
      const auto ray = construct_camera_ray(
          camera, filter_table, parameters, x, parameters.full_height - 1u - y,
          sample, UInt{0u}, safe);
      out.write(0u, make_float4(ray.ray->origin(), ray.differential_position));
      out.write(1u, make_float4(ray.ray->direction(), ray.differential_direction));
      out.write(2u, make_float4(ray.ray->t_min(), ray.ray->t_max(), 0.5f, 0.0f));
      const PathCyclesSvmKernelGlobals kg{scene, parameters,
          c.orthographic ? CameraProjection::orthographic : CameraProjection::perspective,
          true, true};
      const auto normal = make_float3(0.0f, 0.0f, 1.0f);
      const auto zero = make_float3(0.0f);
      const auto identity = make_float4x4(1.0f);
      psycles::luisa_backend::cycles_svm::ShaderData sd{
          ray.ray->origin(), normal, normal, -ray.ray->direction(),
          1u, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u,
          0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
          zero, zero, identity, identity};
      sd.object = 0u;
      out.write(3u, make_float4(kg.camera_world_to_ndc(
          sd, ray.ray->origin() + 2.0f * ray.ray->direction()), 0.0f));
      sd.object = psycles::luisa_backend::cycles_svm::object_none;
      out.write(4u, make_float4(kg.camera_world_to_ndc(sd, ray.ray->direction()), 0.0f));
    };
    auto module = xir::ast_to_xir_translate(kernel.function()->function(), {});
    for (const auto *function : module->function_list()) {
      if (const auto *definition = function->definition()) {
        definition->traverse_instructions([&](const xir::Instruction *instruction) {
          if (instruction->isa<xir::ArithmeticInst>() &&
              static_cast<const xir::ArithmeticInst *>(instruction)->op() ==
                  xir::ArithmeticOp::MATRIX_INVERSE) {
            std::cerr << "Camera/Window service emitted a device matrix inverse\n";
            passed = false;
          }
        });
      }
    }
    auto shader = device.compile(kernel, {.enable_cache = false, .enable_fast_math = true});
    for (unsigned j = 0u; j < camera_raster_fractions.size(); ++j) {
      unsigned scenario{}, sample{};
      luisa::float2 raster{};
      std::array<luisa::float4, 5u> expected{}, actual{};
      oracle >> scenario >> sample >> raster.x >> raster.y;
      for (auto &v : expected) { oracle >> v.x >> v.y >> v.z >> v.w; }
      if (!oracle || scenario != i || sample != j) { return false; }
      stream << shader(p, raster, filter_buffer, output).dispatch(1u)
             << output.copy_to(actual.data()) << synchronize();
      for (unsigned k = 0u; k < 20u; ++k) {
        const auto a = actual[k / 4u][k % 4u], e = expected[k / 4u][k % 4u];
        // Numerical tolerance, not a bit-exact gate. Compact differentials
        // involve cancellation in the original host precomputation.
        if (!std::isfinite(a) || std::abs(a - e) > 5.0e-6f * std::max(std::abs(e), 1.0f)) {
          std::cerr << "camera=" << i << " sample=" << j << " lane=" << k
                    << " actual=" << a << " Cycles=" << e << '\n';
          passed = false;
        }
      }
    }
  }
  std::string trailing;
  if (oracle >> trailing) { return false; }

  // Analytic film-plane control, independent of the Cycles camera oracle.
  // Every adjacent ray must use the identical lens/time sample.
  using psycles::contract::CameraModelKind;
  CameraProjectionInput c{};
  c.width = 96u;
  c.height = 64u;
  c.lens = 24.0f;
  c.shift = {};
  c.transform = {};
  c.near_clip = 0.1f;
  const auto setup = psycles::sensors::make_projection(
      camera_projection_description(c), c.width, c.height);
  RenderKernelParameters p{};
  p.full_width = c.width;
  p.full_height = c.height;
  p.camera_raster_to_camera = to_luisa(setup.raster_to_camera);
  p.camera_transform = to_luisa(c.transform);
  p.camera_near = c.near_clip;
  p.camera_far = 100.0f;
  p.camera_focal_distance = 3.0f;
  p.camera_inv_aperture_ratio = 0.8f;
  p.camera_distortion = luisa::make_float4(0.047f, 0.019f, -0.01f, 0.02f);
  const double radius = std::hypot(18., 12.);
  p.camera_film = luisa::make_float2(static_cast<float>(24. / radius), 1.25f);
  const auto grid = device.create_buffer<luisa::float4>(6u);
  for (const auto dof : {false, true}) {
    p.camera_aperture_radius = dof ? 0.05f : 0.f;
    Kernel1D<RenderKernelParameters, luisa::float2, Buffer<float>, Buffer<luisa::float4>>
        kernel = [dof, safe](Var<RenderKernelParameters> parameters, Float2 raster,
                            BufferFloat table, BufferFloat4 out) {
      const UInt i = dispatch_id().x;
      const UInt x = cast<unsigned>(floor(raster.x)) + select(0u, 1u, i == 1u);
      const UInt y = cast<unsigned>(floor(raster.y)) + select(0u, 1u, i == 2u);
      CameraDimensionSample draw{y, UInt{0u}, raster - floor(raster),
                                 make_float3(0.31f, 0.84f, 0.41f)};
      psycles::contract::CameraDesc desc{};
      desc.model.kind = CameraModelKind::classic_3de;
      desc.model.classic_3de.distortion = 0.047f;
      desc.aperture_radius = dof ? .05f : 0.f;
      desc.focal_distance = 3.f;
      desc.aperture_blades = 6u;
      desc.aperture_rotation = .12f;
      const auto ray = construct_camera_ray(
          bind_camera(desc, false), table, parameters, x, parameters.full_height - 1u - y,
          draw, UInt{0u}, safe);
      out.write(2u * i, make_float4(ray.ray->origin(), ray.differential_position));
      out.write(2u * i + 1u, make_float4(ray.ray->direction(), ray.differential_direction));
    };
    auto shader = device.compile(kernel);
    for (auto u : {0.5f, 23.25f, 48.f, 75.5f, 95.5f}) {
      for (auto v : {0.5f, 32.f, 63.5f}) {
        const double x = (u - 48.) * .375 / radius, y = (v - 32.) * .375 / radius;
        const double r2 = x * x + y * y;
        const double x1 = x * (1. + (.047 * x*x + .037 * y*y + .019 * r2*r2) / .8);
        const double y1 = y * (1. + .067 * x*x + .047 * y*y + .019 * r2*r2);
        std::array<luisa::float4, 6u> reference{};
        for (float scale : {1.f, .0625f}) {
          p.camera_differential_scale = scale;
          std::array<luisa::float4, 6u> a{};
          stream << shader(p, luisa::make_float2(u, v), filter_buffer, grid).dispatch(3u)
                 << grid.copy_to(a.data()) << synchronize();
          const auto t = (-3.0 - a[0].z) / a[1].z;
          const auto px = (a[0].x + t * a[1].x) * 8. / radius;
          const auto py = (a[0].y + t * a[1].y) * 8. / radius;
          if (!(std::hypot(px - x1, py - y1) < 3.e-6)) {
            std::cerr << "Classic 3DE ray missed the expected focal-plane point at "
                      << u << ", " << v << " by " << std::hypot(px - x1, py - y1) << '\n';
            return false;
          }
          for (unsigned k = 0u; k < 2u; ++k) {
            const auto distance = [&](unsigned n) {
              return std::hypot(a[k].x - a[k+n].x, a[k].y - a[k+n].y, a[k].z - a[k+n].z);
            };
            if (!(std::abs(a[k].w - .5 * (distance(2u) + distance(4u))) < 1.e-6)) {
              std::cerr << "Classic 3DE differential disagrees with adjacent rays\n";
              return false;
            }
          }
          if (scale == 1.f) reference = a;
          for (unsigned k = 0u; k < 24u; ++k) {
            if (reference[k / 4][k % 4] != a[k / 4][k % 4]) return false;
          }
        }
      }
    }
  }
  return passed;
}
} // namespace

int main(int argc, char **argv) {
  return run(argv[0], argc > 1 ? argv[1] : "fallback") ? EXIT_SUCCESS : EXIT_FAILURE;
}
