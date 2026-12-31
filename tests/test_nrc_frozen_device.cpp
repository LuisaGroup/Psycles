// SPDX-License-Identifier: Apache-2.0
// Record a synthetic transport prefix, then run the production inference and
// film and training-target kernels against immutable parameters. No scene or optimizer is involved.
#include "../src/render/integrators/transport/nrc/buffers.h"
#include "../src/render/integrators/transport/nrc/pass.h"
#include "../src/render/integrators/transport/nrc/stream.h"
#include "../src/render/schedule/memory/render_memory.h"
#include <psycles/platform/device_execution.h>
#include "../src/render/integrators/transport/nrc/prefix.h"
#include "../src/render/schedule/coro/coro_transitions.h"

#include "../src/render/schedule/coro/subpath_program.h"

#include <luisa/luisa-compute.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace luisa::compute;
namespace transport = psycles::render::detail;
using transport::PathCoroutineCutPolicy;
using namespace psycles::render::detail::nrc;
using psycles::render::detail::bidir::BidirCameraParams;
using psycles::render::detail::bidir::BidirLightMeta;

constexpr unsigned kSeed = 31u;
constexpr unsigned kPassSeed = 0x9315u;
constexpr unsigned kFullWidth = 17u, kFullHeight = 9u;

// All quantities are dyadic. Only red changes when the forward matrix and
// bias are packed into binary16, rounding 4 + 2^-10 to exactly 4.
constexpr float kRed32 = 4.0009765625f;

auto record_prefix(PathCoroutineCutPolicy cuts) {
  return [cuts](BufferVar<NrcQueryRecordGpu> queries,
                BufferVar<luisa::float4> prefix,
                BufferVar<luisa::float4> normals,
                BufferVar<luisa::float4> albedo,
                BufferVar<luisa::uint4> events,
                Var<BidirCameraParams> cam) noexcept {
    if (cuts == PathCoroutineCutPolicy::none) { set_block_size(kNrcBlockSize); }
    const UInt i = dispatch_id().x;
    $if(i >= cam.window_w * cam.window_h) { $return(); };
    const UInt x = i % cam.window_w;
    const UInt y = i / cam.window_w;
    const auto key = nrc_raster_key(cam, x, y);
    // Carry the logical address across a real queue cut and compaction.
    transport::suspend_before_closest_intersection(cuts, false, Bool{false});
    const UInt kind = key.pixel % 7u;
    CachedPrefix destination;
    UInt visits = 0u;
    Float rad = 0.25f;
    Float alpha = 0.0f;
    const auto shade = [&](Bool delta, UInt mode, UInt bounce, Bool prev_delta) {
      Var<NrcSurfaceFeatures> feat{};
      feat.is_delta_only = delta;
      feat.has_bsdf = true;
      feat.roughness = 0.5f;
      feat.diffuse_albedo = make_float3(0.25f, 0.5f, 0.125f);
      feat.specular_albedo = make_float3(0.25f, 0.25f, 0.125f);
      const Float3 n = make_float3(0.0f, 0.0f, 1.0f);
      destination.surface(feat,
          [&] { visits += 16u; rad += 2.0f; },
          [&] { visits += 256u; rad += 1.0f; },
          mode, 1u, 1.0f, bounce, 1.0f, prev_delta, 1.0f,
          make_float3(0.25f), n, n, make_float3(0.25f, 0.5f, 0.125f));
      $if(nrc_query_is_valid(destination.query)) { visits += 1u; };
    };

    $if(kind == 0u) { alpha = 1.0f; }                            // miss
    $elif(kind == 1u) { rad = 2.0f; }                            // emitter
    $elif(kind == 2u) { rad = 0.75f; shade(false, 1u, 0u, true); } // emissive rough
    $elif(kind == 3u) { shade(true, 1u, 0u, true); }              // delta only
    $elif(kind == 4u) { shade(false, 0u, 0u, true); }             // no spread yet
    $elif(kind == 5u) {                                          // delta then cache
      shade(true, 1u, 0u, true);
      shade(false, 1u, 1u, true);
    }
    $else {                                                      // secondary spread
      shade(false, 0u, 0u, true);
      shade(false, 0u, 1u, false);
    };

    transport::maybe_suspend(cuts, "nrc_store_prefix");
    destination.finish(queries, prefix, normals, albedo, i, make_float4(rad, rad, rad, alpha),
                       make_float4(0.0f), make_float4(0.0f), 0u);
    events.write(i, make_uint4(key.pixel, key.path_input(UInt{kPassSeed}),
                               key.filter_input(UInt{kSeed}), visits));
  };
}

void require(bool value, const char *stage, unsigned lane) {
  if (!value) {
    throw std::runtime_error(std::string{stage} + " at lane " + std::to_string(lane));
  }
}

template<typename Vector>
bool same(Vector a, Vector b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

struct Window {
  unsigned x, y, width, height;
};

struct Observation {
  luisa::uint4 events;
  NrcQueryRecordGpu query;
  luisa::float4 film;
};

template<typename Producer, typename Evaluate, typename Weights>
std::vector<Observation> check_window(Device &device, Stream &stream, Producer &produce, Evaluate &evaluate,
                  const NrcGridParamsGpu &grid, Buffer<luisa::half2> &hash,
                  Weights &weights, float red, Window w) {
  BidirCameraParams camera{};
  camera.full_width = kFullWidth;
  camera.full_height = kFullHeight;
  camera.window_x = w.x;
  camera.window_y = w.y;
  camera.window_w = w.width;
  camera.window_h = w.height;
  const unsigned n = w.width * w.height;
  const unsigned lanes = ((n + kNrcBlockSize - 1u) / kNrcBlockSize) * kNrcBlockSize;
  auto queries = device.create_buffer<NrcQueryRecordGpu>(lanes);
  auto prefix = device.create_buffer<luisa::float4>(lanes);
  auto events = device.create_buffer<luisa::uint4>(lanes);
  auto film = device.create_buffer<luisa::float4>(lanes);
  auto counts = device.create_buffer<luisa::uint>(lanes);
  auto normals = device.create_buffer<luisa::float4>(lanes);
  auto albedo = device.create_buffer<luisa::float4>(lanes);
  auto film_normals = device.create_buffer<luisa::float4>(lanes);
  auto film_albedo = device.create_buffer<luisa::float4>(lanes);
  const auto initial = luisa::make_float4(2.0f, 3.0f, 5.0f, 7.0f);
  const std::vector<luisa::float4> previous(lanes, initial);
  const std::vector<luisa::uint> previous_counts(lanes, 11u);
  std::vector<luisa::float4> pixels(lanes);
  std::vector<luisa::uint> samples(lanes);
  std::vector<luisa::uint4> keys(lanes);
  std::vector<NrcQueryRecordGpu> records(lanes);

  stream << film.copy_from(previous.data()) << counts.copy_from(previous_counts.data());
  if constexpr (requires { produce.dispatch(stream, lanes, queries, prefix, normals, albedo, events, camera); }) {
    produce.dispatch(stream, lanes, queries, prefix, normals, albedo, events, camera);
  } else {
    stream << produce(queries, prefix, normals, albedo, events, camera).dispatch(lanes);
  }
  stream << events.copy_to(keys.data()) << queries.copy_to(records.data())
         << film.copy_to(pixels.data()) << counts.copy_to(samples.data()) << synchronize();

  constexpr std::array<unsigned, 7> expected_visits{0u, 0u, 1u, 256u, 272u, 257u, 273u};
  constexpr std::array<float, 7> expected_prefix{0.25f, 2.0f, 0.75f, 1.25f, 3.25f, 1.25f, 3.25f};
  for (unsigned i = 0u; i < lanes; ++i) {
    require(same(pixels[i], initial) && samples[i] == 11u, "premature commit", i);
    if (i >= n) { continue; }
    const unsigned global = (w.y + i / w.width) * kFullWidth + w.x + i % w.width;
    const unsigned kind = global % 7u;
    require(keys[i].x == global && keys[i].y == (global ^ kPassSeed ^ 0xbb67ae85u) &&
                keys[i].z == (global ^ (kSeed * 0x9e3779b9u) ^ 0x13579bdfu),
            "full-raster event key", i);
    require(keys[i].w == expected_visits[kind], "query, NEE or scatter count", i);
    require((records[i].mat.w != 0u) == (kind == 2u || kind == 5u || kind == 6u), "packed query", i);
  }

  const NrcInference inference{
      .queries = queries.view(),
      .prefix = prefix.view(),
      .normals = normals.view(),
      .albedo = albedo.view(),
      .hash_ema = hash.view(),
      .combined = film.view(),
      .film_normals = film_normals.view(),
      .film_albedo = film_albedo.view(),
      .sample_count = counts.view(),
      .grid = grid,
      .pixel_count = n,
      .write_aux = 0u};
  inference.enqueue(stream, evaluate, weights.view());
  stream << film.copy_to(pixels.data()) << counts.copy_to(samples.data()) << synchronize();
  std::vector<Observation> observed(n);
  for (unsigned i = 0u; i < lanes; ++i) {
    if (i >= n) {
      require(same(pixels[i], initial) && samples[i] == 11u, "padded lane modified", i);
      continue;
    }
    const unsigned kind = keys[i].x % 7u;
    const float p = expected_prefix[kind];
    const bool hit = kind == 2u || kind == 5u || kind == 6u;
    // beta * (rho_d + rho_s) = (1/8, 3/8, 1/32). No term is applied twice.
    const auto expected = luisa::make_float4(
        2.0f + p + (hit ? red / 8.0f : 0.0f),
        3.0f + p + (hit ? 0.75f : 0.0f),
        5.0f + p + (hit ? 0.25f : 0.0f),
        7.0f + (kind == 0u ? 1.0f : 0.0f));
    require(same(pixels[i], expected), "prefix plus weighted frozen suffix", i);
    require(samples[i] == 12u, "delayed sample count", i);
    observed[i] = {keys[i], records[i], pixels[i]};
  }
  return observed;
}

void check_storage(Device &device) {
  namespace c = psycles::scene;
  c::IntegratorConfig cfg{};
  cfg.plugin_name = "nrc";
  cfg.nrc_hash_table_log2 = 10u;
  cfg.nrc_train_batch_size = 127u;
  cfg.nrc_mode = 0x200u; // Portable layout regardless of native support.
  const auto estimate = [&](unsigned n) {
    return transport::plan_integrator_memory({device, cfg, n});
  };
  using Scheduler = psycles::render::PathScheduler;
  // NRC uses a staged prefix only on non-scalar devices. Check the
  // requested capacity directly, including the explicit serial modes.
  const bool scalar = psycles::platform::execution_policy(device).is_scalar_cpu();
  const auto check_prefix_frames = [&] {
    for (const auto scheduler : {Scheduler::megakernel, Scheduler::megakernel_per_sample,
                                 Scheduler::wavefront, Scheduler::wavefront_graph,
                                 Scheduler::wavefront_staged, Scheduler::persistent}) {
      const bool staged = scheduler == Scheduler::wavefront_staged && !scalar;
      const psycles::render::RenderMemoryRequest request{device, cfg, 100u, scheduler};
      require(transport::uses_wavefront_frames(request) == staged &&
                  transport::planned_wavefront_frames(request, 73u) == (staged ? 73u : 0u),
              "NRC prefix frame allocation", cfg.nrc_mode);
    }
  };
  for (const auto mode : {0x200u, 0x201u}) {
    cfg.nrc_mode = mode;
    check_prefix_frames();
  }
  cfg.nrc_mode = 0x200u;
  const auto cold = estimate(100u);
  require(cold.current == 0u && cold.retained > 0u && cold.peak() == cold.retained,
          "cold pass plan", 0u);
  require(estimate(0u).peak() == 0u, "empty request", 0u);
  cfg.plugin_name = "path";
  require(estimate(100u).peak() == 0u, "explicit plugin override", 0u);
  require(transport::uses_wavefront_frames({device, cfg, 0u, Scheduler::wavefront_staged}),
          "default staged frames lost", 0u);
  cfg.plugin_name = "nrc";
  require(estimate(100u).peak() == cold.peak(), "named plugin planning", 0u);
  cfg.nrc_mode = 0x302u;
  require(estimate(100u).peak() == 0u, "disabled pass plan", 0u);
  check_prefix_frames();

  // Allocate the real typed buffers without compiling a model. Stay below
  // the minimum training-ray count so only the four per-pixel buffers grow.
  struct Storage : NrcBuffers {
    using NrcBuffers::NrcBuffers;
    using NrcBuffers::visit_storage;
  };
  const auto shape = nrc_training_shape(100u, 127u, scalar);
  for (const bool cooperative : {false, true}) {
    Storage storage{10u, cooperative};
    const auto initial = storage.plan(100u, shape.rays, shape.batch_size);
    if (!cooperative) {
      require(initial.peak() == cold.peak(), "registry vs payload layout", 0u);
    }
    // Measuring the alternate layout does not execute a cooperative kernel.
    storage.visit_storage(100u, shape.rays, shape.batch_size, transport::scheduler::ReserveBuffers{device});
    const auto reuse = storage.plan(75u, shape.rays, shape.batch_size);
    require(reuse.current == initial.retained && reuse.additional == 0u &&
                reuse.retained == initial.retained, "live storage reuse", 0u);
    constexpr auto stride = sizeof(NrcQueryRecordGpu) + 3u * sizeof(luisa::float4);
    const auto growth = storage.plan(129u, shape.rays, shape.batch_size);
    require(growth.additional == 129u * stride &&
                growth.peak() == initial.retained + 129u * stride &&
                growth.retained == initial.retained + 29u * stride, "replacement storage", 0u);
    storage.visit_storage(129u, shape.rays, shape.batch_size, transport::scheduler::ReserveBuffers{device});
    const auto after = storage.plan(129u, shape.rays, shape.batch_size);
    require(after.current == growth.retained && after.additional == 0u, "storage after growth", 0u);
  }
  std::cout << "[PASS] registered cold plan and live buffer growth" << std::endl;
}

// Finalization walks the chain backwards. Local emission is already weighted,
// and the network tail contains reflectance but no camera throughput.
template<typename Shader, typename Model>
void check_targets(Device &device, Stream &stream, Shader &finalize, Model &model,
                   Buffer<luisa::half2> &hash, const NrcGridParamsGpu &grid,
                   const NrcQueryRecordGpu &query, float red) {
  std::array<NrcTrainVertexGpu, kMaxChainVerts> vertices{};
  for (unsigned i = 0u; i < 2u; ++i) {
    auto &v = vertices[i];
    v.valid = 1u;
    v.pos = luisa::make_float3(static_cast<float>(i));
    v.direct_rad = luisa::make_float3(i ? 1.0f : 2.0f);
    v.edge_emit = luisa::make_float3(i ? 0.25f : 0.5f);
    v.edge_beta = i ? luisa::make_float3(0.5f, 0.25f, 0.125f)
                    : luisa::make_float3(0.25f, 0.5f, 1.0f);
  }
  auto chains = device.create_buffer<NrcTrainVertexGpu>(vertices.size());
  auto meta = device.create_buffer<NrcTrainChainMetaGpu>(1u);
  auto tails = device.create_buffer<NrcQueryRecordGpu>(1u);
  auto samples = device.create_buffer<NrcTrainSampleGpu>(2u);
  auto counter = device.create_buffer<luisa::uint>(1u);
  stream << chains.copy_from(vertices.data()) << synchronize();
  const auto run = [&](bool enable, bool has_tail, bool valid, unsigned capacity) {
    const NrcTrainChainMetaGpu description{2u, has_tail ? 1u : 0u};
    const auto tail = valid ? query : NrcQueryRecordGpu{};
    unsigned count = 0u;
    std::array<NrcTrainSampleGpu, 2> out{};
    out[1].target_rad = luisa::make_float3(-1.0f);
    stream << meta.copy_from(&description) << tails.copy_from(&tail)
           << counter.copy_from(&count) << samples.copy_from(out.data())
           << finalize(chains, meta, tails, samples, counter, hash, model,
                       grid, 1u, capacity, enable ? 1u : 0u).dispatch(kNrcBlockSize)
           << counter.copy_to(&count) << samples.copy_to(out.data()) << synchronize();
    require(count == 2u, "number of valid rough vertices", count);
    const bool predict = enable && has_tail && valid;
    const auto last = predict ? luisa::make_float3(1.25f + red * 0.25f, 1.625f, 1.5f)
                              : luisa::make_float3(1.25f);
    const auto first = luisa::make_float3(2.5f + last.x * 0.25f, 2.5f + last.y * 0.5f, 2.5f + last.z);
    const auto check = [&](unsigned i, luisa::float3 target) {
      const auto actual = out[i].target_rad;
      require(actual.x == target.x && actual.y == target.y && actual.z == target.z,
              "direct light plus weighted edge and tail", i);
    };
    require(out[0].pos.x == 1.f && out[1].pos.x == 0.f, "reverse training order", 0u);
    check(0u, last);
    check(1u, capacity == 2u ? first : luisa::make_float3(-1.0f));
  };
  run(false, true, true, 2u);
  run(true, false, true, 2u);
  run(true, true, false, 2u);
  run(true, true, true, 2u);
  run(true, true, true, 1u);
  std::cout << "[PASS] frozen NRC training targets and bounded writes" << std::endl;
}

// Low 24 bits of nine successive reference PCG draws. Record the pair used
// for a training ray, then a light, a scatter and roulette. The last word
// checks that preserving the component assignment did not move the cursor.
void check_stream(Device &device, Stream &stream) {
  constexpr std::array<unsigned, 20u> expected{
      0xb19f14u, 0x31965fu, 0xb4b836u, 0x9cf0d9u, 0xfe75ceu,
      0x4ed6bbu, 0x5202ceu, 0x1b8202u, 0xe34ee3u, 0x69e34ee3u,
      0x932a2du, 0x91135au, 0x0261f7u, 0x89fc84u, 0x935a0du,
      0xf95588u, 0x3e762fu, 0xc938e1u, 0x242639u, 0x27242639u};
  Kernel1D draw = [](BufferVar<luisa::uint> result) {
    const UInt lane = dispatch_x();
    NrcStream rng{0u - lane};
    const auto jitter = rng.pair();
    const auto light = rng.light();
    const auto bsdf = rng.triple();
    const auto rr = rng();
    const auto record = [&](unsigned i, Float value) {
      result.write(10u * lane + i, cast<luisa::uint>(value * 0x1.0p+24f));
    };
    record(0u, jitter.x);
    record(1u, jitter.y);
    record(2u, light.choice);
    record(3u, light.uv.x);
    record(4u, light.uv.y);
    record(5u, bsdf.x);
    record(6u, bsdf.y);
    record(7u, bsdf.z);
    record(8u, rr);
    result.write(10u * lane + 9u, rng.state);
  };
  auto shader = device.compile(draw, ShaderOption{.enable_cache = false, .enable_fast_math = true});
  auto buffer = device.create_buffer<luisa::uint>(expected.size());
  std::array<unsigned, expected.size()> values{};
  stream << shader(buffer).dispatch(2u) << buffer.copy_to(values.data()) << synchronize();
  for (unsigned i = 0u; i < expected.size(); ++i) {
    require(values[i] == expected[i], "NRC primary sample component", i);
  }
  std::cout << "[PASS] NRC filter, NEE, BSDF and roulette dimensions" << std::endl;
}

void run(Device &device) {
  check_storage(device);
  auto stream = device.create_stream();
  check_stream(device, stream);
  using Program = transport::scheduler::SubpathProgram<
      Buffer<NrcQueryRecordGpu>, Buffer<luisa::float4>, Buffer<luisa::float4>,
      Buffer<luisa::float4>, Buffer<luisa::uint4>, BidirCameraParams>;
  Program producer, staged;
  transport::PathKernelExecutorConfig config;
  producer.compile(device, record_prefix, "nrc_frozen_records", config);
  config.scheduler = psycles::render::PathScheduler::wavefront_staged;
  config.wavefront_frame_capacity = 64u;
  config.wavefront_execution_block_size = 64u;
  config.tuning.wavefront_frame_compaction = true;
  staged.compile(device, record_prefix, "nrc_frozen_staged", config);
  using Reference = transport::scheduler::SchedulerTypes<void(
      Buffer<NrcQueryRecordGpu>, Buffer<luisa::float4>, Buffer<luisa::float4>,
      Buffer<luisa::float4>, Buffer<luisa::uint4>, BidirCameraParams)>::Wavefront;
  std::unique_ptr<Reference> forced;
  auto cuts = staged.subroutine_count();
  auto capacity = staged.capacity();
  auto bytes = staged.frame_bytes();
  if (psycles::platform::execution_policy(device).is_scalar_cpu()) {
    // The selected production program is serial here. Also execute a real
    // compacting wavefront to retain device-level coverage of both cuts.
    require(cuts == 0u && capacity == 0u && bytes == 0u, "scalar prefix storage", 0u);
    const Reference::Coro graph{record_prefix(PathCoroutineCutPolicy::staged)};
    Reference::Config wave;
    transport::scheduler::configure_wavefront(wave, config, config.wavefront_execution_block_size);
    transport::scheduler::configure_staged_frames(wave, config);
    wave.refill_continuations.emplace_back(transport::path_transition::intersect_closest);
    forced = transport::scheduler::make_coro_scheduler<Reference>(device, graph, wave);
    cuts = static_cast<std::uint32_t>(graph.subroutine_count());
    capacity = wave.thread_count;
    bytes = static_cast<std::uint32_t>(graph.frame().frame_type()->size());
  }
  require(cuts >= 3u, "missing staged prefix cuts", 0u);
  require(capacity == 64u && bytes > 0u, "staged frame layout", 0u);
  require(producer.capacity() == 0u && producer.frame_bytes() == 0u, "serial storage", 0u);
  std::cout << "Frozen prefix subroutines=" << cuts << " capacity=" << capacity
            << " explicit_reference=" << static_cast<bool>(forced) << std::endl;
  const auto grid = make_grid_params(BidirLightMeta{}, 10u);
  const std::vector<luisa::half2> zeros(kHashLevels * grid.hash_table_size,
      luisa::make_half2(static_cast<luisa::half>(0.0f), static_cast<luisa::half>(0.0f)));
  auto hash = device.create_buffer<luisa::half2>(zeros.size());
  std::vector<float> parameters(kMlpParamCount, 0.0f);
  parameters[kOffB3] = kRed32;
  parameters[kOffB3 + 1u] = 2.0f;
  parameters[kOffB3 + 2u] = 8.0f;
  auto weights = device.create_buffer<float>(parameters.size());
  stream << hash.copy_from(zeros.data()) << weights.copy_from(parameters.data()) << synchronize();

  // Full frame spans two blocks. The nonzero-origin crop is repeated as
  // three uneven tiles, all compared to the same global per-pixel oracle.
  const auto check = [&](auto &shader, auto &finalize, auto &model, float red) {
    std::vector<Observation> reference;
    for (Window w : {Window{0u, 0u, kFullWidth, kFullHeight}, Window{2u, 1u, 13u, 7u},
                     Window{2u, 1u, 6u, 6u}, Window{8u, 1u, 7u, 6u}, Window{2u, 7u, 13u, 1u}}) {
      const auto direct = check_window(device, stream, producer, shader, grid, hash, model, red, w);
      if (reference.empty()) { reference = direct; }
      const auto compare = [&](const auto &lanes) {
        require(lanes.size() == direct.size(), "prefix lane count", 0u);
        for (unsigned i = 0u; i < lanes.size(); ++i) {
          const auto &gold = reference.at(direct[i].events.x);
          const auto &lane = lanes[i];
          require(same(lane.events, gold.events) && same(lane.film, gold.film) &&
                      same(lane.query.p_wo, gold.query.p_wo) &&
                      same(lane.query.thp_n, gold.query.thp_n) &&
                      same(lane.query.mat, gold.query.mat),
                  "serial vs resumed query, event or film", i);
        }
      };
      compare(direct);
      compare(check_window(device, stream, staged, shader, grid, hash, model, red, w));
      if (forced) {
        compare(check_window(device, stream, *forced, shader, grid, hash, model, red, w));
      }
    }
    check_targets(device, stream, finalize, model, hash, grid, reference.at(2u).query, red);
  };
  NrcNetworkKernels portable;
  compile_nrc_network_kernels(device, false, portable);
  check(*portable.eval_queries_k, *portable.finalize_train_k, weights, kRed32);
  std::cout << "[PASS] FP32 frozen NRC" << std::endl;

  if (use_cooperative_model(device, 0u)) {
    std::vector<std::uint8_t> packed, transposed;
    pack_mlp_weights_coop_host(parameters, packed, transposed);
    auto weights16 = device.create_byte_buffer(packed.size());
    stream << weights16.copy_from(packed.data()) << synchronize();
    NrcCoopNetworkKernels cooperative;
    compile_nrc_coop_network_kernels(device, false, cooperative);
    check(*cooperative.eval_queries_k, *cooperative.finalize_train_k, weights16, 4.0f);
    std::cout << "[PASS] native cooperative-vector FP16 frozen NRC" << std::endl;
  } else {
    std::cout << "Native cooperative-vector FP16 unavailable on this device" << std::endl;
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    Context context{argv[0]};
    const std::string backend = argc > 1 ? argv[1] : "fallback";
    auto device = context.create_device(backend);
    if (!device) { throw std::runtime_error("Could not create " + backend + " device"); }
    std::cout << "Frozen NRC on " << backend << std::endl;
    run(device);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
