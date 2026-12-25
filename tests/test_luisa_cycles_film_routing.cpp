#include "cycles_film_routing_test_support.h"
#include "film_atomic_order_diagnostic.h"
#include "../src/render/sensors/film/optional_light_passes.h"
#include "../src/render/sensors/film/pass_accessor.h"
#include "../src/render/sensors/film/light_pass.h"

#include <psycles/render/schedule/engine_config.h>
#include <psycles/render/integrators/transport/volume/guiding.h>

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <utility>

namespace {
using namespace luisa::compute;
namespace d = psycles::test_support::film_routing;
namespace f = psycles::test_support::film_routing_fixture;
struct Oracle {
  std::array<unsigned, 3> state{};
  std::array<float, 6> weights{};
  std::array<float, f::film_lanes> film{};
  std::array<unsigned, f::film_lanes> writes{};
};
bool is_near(float a, float b) { return std::isfinite(a) && std::abs(a - b) <= 2e-6f; }

bool check_pixel_pass_storage(Device &device, Stream &stream) {
  using psycles::scene::PassKind;
  using psycles::scene::PassRequest;
  constexpr unsigned pixels = 3u;
  const std::array combined_pass{PassRequest{.kind = PassKind::combined}};
  if (d::normal_albedo_slots(pixels, true, combined_pass) != 1u ||
      d::normal_albedo_slots(pixels, false, combined_pass) != pixels ||
      d::normal_albedo_slots(pixels, true, {}) != pixels) {
    return false;
  }
  for (const auto kind : {PassKind::normal, PassKind::albedo,
                          PassKind::denoising_normal, PassKind::denoising_albedo,
                          PassKind::diffuse_direct, PassKind::diffuse_indirect}) {
    const std::array passes{combined_pass.front(), PassRequest{.kind = kind}};
    if (d::normal_albedo_slots(pixels, true, passes) != pixels) { return false; }
  }
  for (const auto kind : {PassKind::geometric_normal, PassKind::object_id,
                          PassKind::depth, PassKind::sample_count}) {
    const std::array passes{combined_pass.front(), PassRequest{.kind = kind}};
    if (d::normal_albedo_slots(pixels, true, passes) != 1u ||
        d::normal_albedo_slots(pixels, false, passes) != pixels) { return false; }
  }
  const std::array z{combined_pass.front(), PassRequest{.kind = PassKind::depth}};
  const auto scalar = d::diagnostic_pass_storage(true, z);
  const auto legacy = d::diagnostic_pass_storage(false, z);
  if (scalar.vectors || !scalar.depth || !legacy.vectors || !legacy.depth ||
      d::diagnostic_pass_storage(true, combined_pass).slots(33) != 1) return false;
  for (const auto count : {1u, 3u, 4u, 5u, 17u, 4096u * 2160u}) {
    if (scalar.slots(count) != (count + 3) / 4 || legacy.slots(count) != 2u * count)
      return false;
    const std::array with_position{PassRequest{.kind = PassKind::position},
                                   PassRequest{.kind = PassKind::object_id},
                                   PassRequest{.kind = PassKind::geometric_normal}, z.back()};
    for (const bool optional : {false, true}) {
      const auto p = d::diagnostic_pass_storage(optional, with_position);
      if (!p.vectors || !p.position || !p.depth || p.slots(count) != 3u * count)
        return false;
    }
    for (const auto kind : {PassKind::geometric_normal, PassKind::object_id}) {
      const std::array extra{PassRequest{.kind = kind}, z.back()};
      const auto packed = d::diagnostic_pass_storage(true, extra);
      if (!packed.vectors || !packed.depth || packed.slots(count) != 2u * count)
        return false;
    }
  }
  // Device reservations and session allocations must agree for a full
  // image, the final partial vector and a one-pixel window.
  for (const std::uint64_t n : {1ull, 33ull, 4096ull * 2160ull}) {
    const auto check = [n](const auto &passes, bool optional, bool volumes) {
      return d::plan_film_storage(n, passes, optional, volumes,
                                  d::light_pass_buffer_count).bytes();
    };
    const std::array counts{z[0], PassRequest{.kind = PassKind::sample_count}};
    const auto tail = ((n + 3u) / 4u) * 16u;
    if (check(z, false, false) != 340u * n ||
        check(z, true, false) != 20u * n + tail + 72u ||
        check(z, true, true) != 84u * n + tail + 48u ||
        check(counts, true, false) != 20u * n + 88u) return false;
  }
  // Use the production clear, accumulation and resolve paths. A one-element
  // view into a larger allocation lets us check both the sentinel and its tail.
  const auto options = psycles::render::recording_options();
  d::FilmPassCache cache{device, true, options};
  // Lazy compilation must follow the cache owner's layout even inside a
  // different session's recording. Then return to the original layout.
  const auto accessor = [&] {
    auto other = options;
    other.optional_light_passes = !options.optional_light_passes;
    const psycles::core::device::FeatureSet features{};
    const psycles::core::device::RecordingScope nested{features, true, other};
    return cache.get();
  }();
  if (!accessor || cache.get() != accessor) { return false; }
  // Resolve a window starting at a non-zero offset. Cover both the
  // transposed RGB path and the direct stores, including a partial block.
  {
    constexpr unsigned size = d::FilmPassAccessorGpu::resolve_block_size + 1u;
    std::array<luisa::float4, size + 1u> source;
    std::array<unsigned, size + 1u> ones;
    for (unsigned i = 0; i <= size; ++i) {
      const float base = static_cast<float>(4u * i);
      source[i] = luisa::make_float4(base, base + 1.f, base + 2.f, base + 3.f);
    }
    ones.fill(1u);
    auto values = device.create_buffer<luisa::float4>(size + 1u);
    auto samples = device.create_buffer<unsigned>(size + 1u);
    std::array<float, 4u * size + 8u> result;
    auto destination = device.create_buffer<float>(result.size());
    stream << values.copy_from(source.data()) << samples.copy_from(ones.data());
    for (unsigned count : {1u, size - 1u, size}) {
      for (unsigned channels : {1u, 3u, 4u}) {
        result.fill(-1.f);
        stream << destination.copy_from(result.data())
               << accessor->resolve_pass(values, values, values, values, values,
                                         samples, destination, 1u, count,
                                         static_cast<unsigned>(PassKind::normal),
                                         channels, 1.f)
                      .dispatch(accessor->resolve_dispatch_size(count))
               << destination.copy_to(result.data()) << synchronize();
        for (unsigned i = 0; i < result.size(); ++i) {
          const float expected = i < count * channels
              ? static_cast<float>(4u * (1u + i / channels) + i % channels)
              : -1.f;
          if (result[i] != expected) {
            std::cerr << "Resolve count=" << count << " channels=" << channels
                      << " slot=" << i << " got=" << result[i] << " expected=" << expected << '\n';
            return false;
          }
        }
      }
    }
  }
  if (!d::optional_light_passes()) { return true; }

  auto config = psycles::test_support::surface_emission::config(false, false);
  config.diagnostics.vectors = true;
  Kernel1D accumulate = [&](BufferFloat4 combined, BufferFloat4 normal,
                            BufferFloat4 albedo, BufferFloat4 diagnostic,
                            BufferUInt counts, BufferFloat unused) {
    UInt first = 0u;
    Var<d::RenderKernelParameters> parameters;
    d::PathKernelInvocation invocation{
        .config = config, .film_accumulation = d::PathFilmAccumulation::atomic,
        .combined = combined, .normal = normal, .albedo = albedo,
        .light_passes = combined, .sample_count = counts,
        .volume_guiding_raw = combined, .volume_guiding_denoised = counts,
        .path_trace = combined, .diagnostic_aovs = diagnostic,
        .sample_first = first, .filter_table = unused, .parameters = parameters};
    invocation.pixel = dispatch_x();
    d::PathSampleContext sample{.invocation = invocation};
    sample.accumulate_normal_pass(make_float3(2.f));
    sample.accumulate_albedo_pass(make_float3(3.f));
    sample.accumulate_diagnostic_aovs(make_float3(4.f), make_float4(5.f));
    combined.write(dispatch_x(), make_float4(1.f));
    counts.write(dispatch_x(), 1u);
  };
  auto shader = device.compile(accumulate);
  auto combined = device.create_buffer<luisa::float4>(pixels);
  auto normal = device.create_buffer<luisa::float4>(pixels);
  auto albedo = device.create_buffer<luisa::float4>(pixels);
  auto diagnostic = device.create_buffer<luisa::float4>(pixels * 2u);
  auto counts = device.create_buffer<unsigned>(pixels);
  auto light = device.create_buffer<luisa::float4>(1u);
  auto trace = device.create_buffer<luisa::float4>(1u);
  auto raw = device.create_buffer<luisa::float4>(pixels * d::volume::guiding::raw_pixel_stride);
  const auto denoised_slots = pixels * d::volume::guiding::denoised_pixel_stride;
  auto denoised = device.create_buffer<unsigned>(denoised_slots);
  auto intermediate = device.create_buffer<unsigned>(denoised_slots);
  auto resolved = device.create_buffer<float>(4u);
  // Guard both the sentinel and its backing allocation. Include one-pixel
  // windows: full guiding storage always has several slots even then.
  for (const auto count : {1u, pixels}) {
    for (const auto present : {false, true}) {
      const auto active_raw = count * d::volume::guiding::raw_pixel_stride;
      const auto active_filtered = count * d::volume::guiding::denoised_pixel_stride;
      std::array<luisa::float4, pixels * d::volume::guiding::raw_pixel_stride> seed_raw;
      std::array<unsigned, denoised_slots> seed, tmp{}, out{};
      seed_raw.fill(luisa::make_float4(17.f));
      seed.fill(17u);
      const auto nr = present ? active_raw : 1u;
      const auto nf = present ? active_filtered : 1u;
      stream << raw.copy_from(seed_raw.data()) << denoised.copy_from(seed.data())
             << intermediate.copy_from(seed.data())
             << accessor->clear_film(combined, normal, albedo, light, counts, raw.view(0u, nr),
                                     denoised.view(0u, nf), intermediate.view(0u, nf),
                                     trace, diagnostic, count, 1u, 2u * count).dispatch(2u * count)
             << raw.copy_to(seed_raw.data()) << denoised.copy_to(out.data())
             << intermediate.copy_to(tmp.data()) << synchronize();
      for (auto i = 0u; i < seed_raw.size(); ++i) {
        if (seed_raw[i].x != (present && i < active_raw ? 0.f : 17.f)) { return false; }
      }
      for (auto i = 0u; i < out.size(); ++i) {
        if (out[i] != (present && i < active_filtered ? 0u : 17u) || tmp[i] != out[i]) {
          return false;
        }
      }
    }
  }
  std::array<luisa::float4, pixels> guard;
  guard.fill(luisa::make_float4(-1.f));
  for (const auto &[count, slots] : {std::pair{pixels, 1u}, std::pair{pixels, pixels},
                                     std::pair{1u, 1u}}) {
    const auto image = combined.view(0u, count);
    const auto n = normal.view(0u, slots);
    const auto a = albedo.view(0u, slots);
    // clear_film clears one diagnostic slot per thread. Both slots per
    // pixel must be cleared before each new window reuses the allocation.
    const auto diagnostic_slots = 2u * count;
    std::array<luisa::float4, pixels> normals{}, albedos{};
    stream << normal.copy_from(guard.data()) << albedo.copy_from(guard.data())
           << accessor->clear_film(image, n, a, light, counts, raw, denoised,
                                   intermediate, trace, diagnostic, count, 1u, diagnostic_slots)
                  .dispatch(diagnostic_slots)
           << shader(image, n, a, diagnostic, counts, resolved).dispatch(count)
           << normal.copy_to(normals.data()) << albedo.copy_to(albedos.data())
           << synchronize();
    for (unsigned i = 0; i < pixels; ++i) {
      const bool written = count == slots && i < count;
      if (normals[i].x != (written ? 2.f : -1.f) ||
          albedos[i].x != (written ? 3.f : -1.f)) {
        std::cerr << "Film storage pixels=" << count << " slots=" << slots
                  << " pixel=" << i << " normal=" << normals[i].x
                  << " albedo=" << albedos[i].x << " expected_write=" << written << '\n';
        return false;
      }
    }
    const auto check = [&](PassKind kind, float expected) {
      std::array<float, 4> result{};
      stream << accessor->resolve_pass(image, n, a, light, diagnostic, counts, resolved,
                                       count - 1u, 1u, static_cast<unsigned>(kind), 4u, 1.f)
                    .dispatch(accessor->resolve_dispatch_size(1u))
             << resolved.copy_to(result.data()) << synchronize();
      if (result.front() == expected) { return true; }
      std::cerr << "Film resolve pixels=" << count << " slots=" << slots
                << " pass=" << static_cast<unsigned>(kind)
                << " actual=" << result.front() << " expected=" << expected << '\n';
      return false;
    };
    if (!check(PassKind::combined, 1.f) ||
        !check(PassKind::geometric_normal, 4.f) || !check(PassKind::object_id, 5.f) ||
        (count == slots && (!check(PassKind::normal, 2.f) || !check(PassKind::albedo, 3.f)))) {
      return false;
    }
  }
  return true;
}

bool run(Device &device, const char *backend, psycles::render::RecordingOptions options) {
  const psycles::core::device::FeatureSet features{};
  const psycles::core::device::RecordingScope recording{features, true, options};
  if (d::optional_light_passes() != options.optional_light_passes) { return false; }
  std::array<Oracle, f::cases> oracle{};
  std::ifstream input{PSYCLES_FILM_ROUTING_ORACLE};
  for (unsigned i = 0; i < f::cases; ++i) {
    char tag{};
    unsigned index{};
    input >> tag >> index;
    for (auto &v : oracle[i].state) { input >> v; }
    for (auto &v : oracle[i].weights) { input >> v; }
    for (auto &v : oracle[i].film) { input >> v; }
    for (auto &v : oracle[i].writes) { input >> v; }
    if (!input || tag != 'F' || index != i) { return false; }
  }
  std::string extra;
  if (input >> extra) { return false; }
  auto stream = device.create_stream();
  if (!check_pixel_pass_storage(device, stream)) {
    std::cerr << "Incorrect normal or albedo storage on " << backend << '\n';
    return false;
  }
  auto film = device.create_buffer<luisa::float4>(f::film_lanes / 4);
  if (d::optional_light_passes()) {
    // Query the logical view, not the allocation or the backend's padding.
    // The sentinel must stay untouched. The same kernel must write real AOVs.
    Kernel1D check = [](BufferFloat4 lanes) {
      d::with_light_storage(lanes, [&] { lanes.write(0u, make_float4(1.f)); });
    };
    auto shader = device.compile(check);
    const auto zero = luisa::make_float4(0.f);
    luisa::float4 sentinel{}, present{};
    auto first = film.view(0u, 1u);
    stream << first.copy_from(&zero)
           << shader(first).dispatch(1u) << first.copy_to(&sentinel)
           << shader(film).dispatch(1u) << first.copy_to(&present)
           << synchronize();
    if (sentinel.x != 0.f || present.x != 1.f) {
      std::cerr << "Incorrect light pass storage detection on " << backend << '\n';
      return false;
    }
    std::cout << "[PASS] Optional light pass sentinel and full storage on " << backend << '\n';
  }
  auto weights = device.create_buffer<luisa::float4>(2);
  auto state = device.create_buffer<unsigned>(3);
  auto unused = device.create_buffer<float>(1);
  auto config = psycles::test_support::surface_emission::config(false, false);
  auto evaluator = d::make_direct_light_task_evaluator(config);
  unsigned passed = 0, total = 0, state_passed = 0, state_total = 0;
  for (unsigned op = 0; op < f::operations; ++op) {
    for (unsigned sink = 0; sink < (op == f::surface_nee ? 3u : 2u); ++sink) {
      const auto mode = sink == 0 ? d::PathFilmAccumulation::serial
                                  : d::PathFilmAccumulation::atomic;
      Kernel1D kernel = [&](BufferFloat4 combined, BufferFloat4 film,
                            BufferFloat4 weights, BufferUInt state, BufferFloat unused,
                            UInt flags, UInt depth, Float3 contribution,
                            Float3 diffuse, Float3 glossy, Float3 bd, Float3 bg, Float3 bs) {
        d::record(config, evaluator, op, mode, sink == 2, combined, film, weights,
                   state, unused, flags, depth, contribution, diffuse, glossy, bd, bg, bs);
      };
      auto shader = device.compile(kernel, ShaderOption{.enable_cache = false,
                                                       .enable_fast_math = true});
      for (unsigned i = 0; i < f::cases; ++i) {
        const auto &in = f::inputs[i];
        if (in.operation != op) { continue; }
        std::array<luisa::float4, f::film_lanes / 4> actual{};
        std::array<luisa::float4, 2> actual_weights{};
        std::array<unsigned, 3> actual_state{};
        stream << film.copy_from(actual.data())
               << shader(film, film, weights, state, unused, d::path_flags(in.route),
                         in.bounce, d::rgb(in.contribution), d::rgb(in.diffuse_weight),
                         d::rgb(in.glossy_weight), d::rgb(in.bsdf_diffuse),
                         d::rgb(in.bsdf_glossy), d::rgb(in.bsdf_sum)).dispatch(1u)
               << film.copy_to(actual.data()) << weights.copy_to(actual_weights.data())
               << state.copy_to(actual_state.data()) << synchronize();
        bool good = true;
        for (unsigned lane = 0; lane < f::film_lanes; ++lane) {
          good &= is_near(actual[lane / 4][lane % 4], oracle[i].film[lane]);
        }
        if (!good) {
          std::cerr << "film op=" << op << " sink=" << sink << " case=" << i;
          for (unsigned lane = 0; lane < f::film_lanes; ++lane) {
            const auto v = actual[lane / 4][lane % 4];
            if (!is_near(v, oracle[i].film[lane])) {
              std::cerr << " lane=" << lane << " actual=" << v
                        << " native=" << oracle[i].film[lane];
            }
          }
          std::cerr << '\n';
        }
        passed += good;
        ++total;
        if (op == f::surface_nee) {
          bool matches = actual_state == oracle[i].state;
          for (unsigned lane = 0; lane < 6; ++lane) {
            matches &= is_near(actual_weights[lane / 3][lane % 3], oracle[i].weights[lane]);
          }
          if (!matches) {
            std::cerr << "shadow state sink=" << sink << " case=" << i
                      << " actual flag=" << actual_state[0]
                      << " native=" << oracle[i].state[0] << '\n';
          }
          state_passed += matches;
          ++state_total;
        }
      }
    }
  }
  std::cout << "Native film routes: " << passed << '/' << total
            << "; native surface shadow state: " << state_passed << '/' << state_total << '\n';
  return passed == total && state_passed == state_total;
}
} // namespace
int main(int argc, char **argv) {
  psycles::render::EngineConfig config;
  psycles::render::apply_psycles_env_overrides(config);
  luisa::compute::Context context{argv[0]};
  auto &options = config.tuning.recording;
  if (argc > 2 && std::string_view{argv[2]} == "--atomic-order") {
    const psycles::core::device::FeatureSet features{};
    const psycles::core::device::RecordingScope recording{features, true, options};
    return psycles::test_support::run_film_atomic_order(context, argv[1], argc, argv);
  }
  const auto *backend = argc > 1 ? argv[1] : "hip";
  auto device = context.create_device(backend);
  for (bool optional : {false, true}) {
    options.optional_light_passes = optional;
    if (!run(device, backend, options)) { return 1; }
  }
  return 0;
}
