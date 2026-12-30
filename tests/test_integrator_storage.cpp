#include "../src/render/integrators/gdpt/reduction.h"
#include "../src/render/integrators/restir_pt/buffers.h"
#include "../src/render/integrators/transport/photon/buffers.h"
#include "../src/render/integrators/transport/ris/candidate.h"
#include "../src/render/schedule/executor.h"
#include "../src/render/schedule/memory/render_memory.h"
#include "../src/render/schedule/queues/buffer_clear.h"
#include "../src/render/schedule/queues/direct_light_storage.h"

#include <luisa/runtime/context.h>

#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
namespace render = psycles::render;
namespace impl = render::detail;
namespace gdpt = impl::gdpt;
using luisa::compute::Device;
using psycles::scene::IntegratorConfig;
using render::PathScheduler;
using render::RenderMemoryRequest;

void require(bool ok, const char *what) {
  if (!ok) { throw std::runtime_error{what}; }
}

template<typename T>
void check_buffer_clear(Device &device) {
  auto stream = device.create_stream();
  impl::scheduler::BufferClear<T> clear;
  clear.compile(device, true);
  // Overrun both block sizes by one and retain guards on either side.
  std::array<T, 141u> values;
  values.fill(T{17});
  auto buffer = device.create_buffer<T>(values.size());
  stream << buffer.copy_from(values.data());
  clear(stream, buffer.view(), 0u);
  clear(stream, buffer.view(3u, 135u), 129u);
  stream << buffer.copy_to(values.data()) << luisa::compute::synchronize();
  for (std::size_t i = 0u; i < values.size(); ++i) {
    const T expected = i >= 3u && i < 132u ? T{} : T{17};
    require(values[i] == expected, "Queue clear changed the wrong range");
  }
}

void check_dispatch_bindings(Device &device) {
  // A single-slot binding means "omitted" only for a larger film. A lens can
  // append calibration after the filter without disabling reconstruction.
  constexpr auto size = render::sensors::pixel_filter_table_size;
  auto table = device.create_buffer<float>(size + 8u);
  auto normal = device.create_buffer<luisa::float4>(2u);
  auto albedo = device.create_buffer<luisa::float4>(2u);
  impl::PathKernelDispatch dispatch{};
  dispatch.normal = normal.view(0u, 1u);
  dispatch.albedo = albedo.view(0u, 1u);
  dispatch.filter_table = table.view(0u, size - 1u);
  dispatch.pixel_count = 2u;
  require(!dispatch.has_normal_albedo() && !dispatch.has_pixel_filter(),
          "Dispatch enabled missing pass storage or a truncated filter");
  dispatch.pixel_count = 1u;
  dispatch.filter_table = table.view(0u, size);
  require(dispatch.has_normal_albedo() && dispatch.has_pixel_filter(),
          "Dispatch disabled a one-pixel window or a complete filter");
  dispatch.pixel_count = 2u;
  dispatch.normal = normal.view();
  dispatch.filter_table = table.view();
  require(!dispatch.has_normal_albedo() && dispatch.has_pixel_filter(),
          "Dispatch accepted only one attribute or rejected lens data");
  dispatch.albedo = albedo.view();
  require(dispatch.has_normal_albedo(), "Dispatch disabled full attribute buffers");
}

void check_gdpt_edges(Device &device) {
  // Include cuts inside a row, shorter than a row, and a final odd plane.
  constexpr auto width = 5u, pixels = 15u, samples = 5u;
  using Rgb = std::array<float, pixels * 3u>;
  using Alpha = std::array<float, pixels>;
  const auto term = [](unsigned sample, unsigned pixel, unsigned channel) {
    // Regrouping the first three terms changes the low bits.
    constexpr std::array<float, samples> values{0x1p26f, 1.0f, -0x1p26f, 2.0f, 0.5f};
    return values[sample] * static_cast<float>(1u + pixel * 3u + channel);
  };
  Rgb expected_p{}, expected_x{}, expected_y{};
  for (auto s = 0u; s < samples; ++s) {
    for (auto p = 0u; p < pixels; ++p) {
      for (auto c = 0u; c < 3u; ++c) {
        const auto j = 3u * p + c;
        expected_p[j] += term(s, p, c);
        if (p % width + 1u < width) {
          expected_x[j] += term(s, p, c);
          expected_x[j] -= term(s, p + 1u, c + 3u);
        }
        if (p + width < pixels) {
          expected_y[j] += term(s, p, c + 6u);
          expected_y[j] -= term(s, p + width, c + 9u);
        }
      }
    }
  }

  auto stream = device.create_stream();
  gdpt::SampleReduction reduction;
  reduction.compile(device, true);
  for (auto cap : {3u, 7u, pixels, 2u * pixels}) {
    const impl::scheduler::SampleWaves waves{pixels, samples, cap};
    gdpt::Buffers b;
    require(b.reserve(device, {waves, 0u, true, false, false}), "GDPT synthetic film allocation");
    Rgb primal{}, dx{}, dy{};
    Alpha alpha{};
    stream << b.primal.copy_from(primal.data()) << b.gx.copy_from(dx.data())
           << b.gy.copy_from(dy.data()) << b.transparency.copy_from(alpha.data());
    waves.record(0u, [&](auto wave) {
      std::vector<float> rgb(3u * cap), edges(12u * cap), coverage(cap, 0.5f);
      for (auto lane = 0u; lane < wave.lanes; ++lane) {
        const auto p = wave.first_pixel + lane % wave.pixel_count;
        const auto s = wave.first_sample + lane / wave.pixel_count;
        for (auto c = 0u; c < 3u; ++c) {
          const float v = term(s, p, c);
          rgb[lane * 3u + c] = v;
          if (p % width + 1u < width) { edges[lane * 12u + c] = v; }
          if (p % width != 0u) { edges[lane * 12u + 3u + c] = term(s, p, c + 3u); }
          if (p + width < pixels) { edges[lane * 12u + 6u + c] = term(s, p, c + 6u); }
          if (p >= width) { edges[lane * 12u + 9u + c] = term(s, p, c + 9u); }
        }
      }
      stream << b.radiance.copy_from(rgb.data()) << b.gradients.copy_from(edges.data())
             << b.sample_transparency.copy_from(coverage.data());
      reduction.dispatch(stream, b, wave, width);
      stream << luisa::compute::synchronize();
    });
    stream << b.primal.copy_to(primal.data()) << b.gx.copy_to(dx.data())
           << b.gy.copy_to(dy.data()) << b.transparency.copy_to(alpha.data())
           << luisa::compute::synchronize();
    require(primal == expected_p && dx == expected_x && dy == expected_y,
            "GDPT regrouped a sample or lost a cross-span edge");
    for (auto value : alpha) { require(value == samples * 0.5f, "GDPT transparency count"); }
  }
}

void check_gdpt(Device &device) {
  constexpr auto staged = PathScheduler::wavefront_staged;
  IntegratorConfig cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = gdpt::kGdptReconL2};
  const RenderMemoryRequest a{device, cfg, 13u, staged, 2u, 4u, false};
  const auto first = gdpt::Shape::for_render(a);
  const auto cold = impl::plan_integrator_memory(a);
  constexpr std::uint64_t rgb_bytes = 13u * 3u * sizeof(float);
  require(impl::uses_wavefront_frames(a) == first.staged,
          "Only staged GDPT owns shared frames");
  require(impl::planned_wavefront_frames(a, 1u << 20u) ==
              (first.staged ? gdpt::Shape::lane_limit : 0u) &&
              impl::planned_wavefront_frames(a, 37u) == (first.staged ? 37u : 0u),
          "GDPT exceeded either physical capacity or its largest logical launch");
  auto queued_request = a;
  queued_request.scheduler = PathScheduler::wavefront;
  require(!impl::uses_wavefront_frames(queued_request), "GDPT charged serial traversal for Coro frames");
  require(first.base() == (first.staged ? 26u : 13u) && first.stride() == 5u,
          "GDPT replay prefix count");
  require(!cold.current && cold.peak() == cold.retained && cold.additional >= 7u * rgb_bytes,
          "GDPT cold allocation");
  gdpt::Buffers storage;
  require(storage.reserve(device, first), "GDPT first allocation");
  const auto warm = storage.plan(first);
  require(warm.current == cold.retained && !warm.additional && !storage.reconstruction.wp,
          "GDPT live bytes or unexpected L1 weights");
  const auto prefix_bytes = [](std::size_t lanes, std::size_t stride, bool sss) {
    return lanes * (sizeof(gdpt::GdptReconnectRecGpu) + (6u + 16u) * sizeof(float) + sizeof(luisa::uint)) +
           lanes * stride * (sizeof(gdpt::GdptBaseBounceRecGpu) + 3u * sizeof(float)) +
           (sss ? lanes * stride : 1u) * 3u * sizeof(float);
  };
  const auto film = 7u * rgb_bytes + 13u * sizeof(float);
  require(storage.base_recs.size() == first.base() * first.stride() &&
              storage.base_sss_nee_rgb.size() == 3u &&
              warm.current == film + prefix_bytes(first.base(), first.stride(), false),
          "GDPT replay prefixes and ordered per-lane results");
  gdpt::Buffers serial;
  const auto shape = gdpt::Shape::for_render(queued_request);
  const auto budget = impl::plan_integrator_memory(queued_request);
  require(!shape.staged && shape.base() == 13u &&
              budget.peak() == film + prefix_bytes(13u, shape.stride(), false) &&
              serial.reserve(device, shape) && serial.plan(shape).current == budget.peak(),
          "GDPT serial walk must retain just one sample plane");

  cfg.gdpt_reconstruct_mode = gdpt::kGdptReconL1;
  const auto l1 = gdpt::Shape::for_render(a);
  require(storage.plan(l1).additional == rgb_bytes, "GDPT L1 weight delta");
  require(!storage.reserve(device, l1), "enabling L1 discarded the film");
  const RenderMemoryRequest b{device, cfg, 17u, staged, 4u, 6u, true};
  const auto large = gdpt::Shape::for_render(b);
  const auto grow = storage.plan(large);
  require(large.base() == (large.staged ? 68u : 17u) &&
              grow.current == cold.retained + rgb_bytes && grow.additional &&
              grow.retained == impl::plan_integrator_memory(b).peak(), "GDPT growth budget");
  require(storage.reserve(device, large), "GDPT growth");
  require(storage.reconstruction.wp.size() == 17u &&
              storage.base_sss_nee_rgb.size() == large.base() * 7u * 3u &&
              grow.retained == 17u * 25u * sizeof(float) + prefix_bytes(large.base(), 7u, true),
          "GDPT L1 and subsurface storage");
  const auto shrink = storage.plan(first);
  require(shrink.current == grow.retained && !shrink.additional &&
              shrink.current == shrink.retained && !storage.reserve(device, first),
          "GDPT shrink must keep existing capacity");
  const auto progressive = gdpt::Shape::for_render({device, cfg, 7u, staged});
  require(progressive.base() == (progressive.staged ? gdpt::Shape::lane_limit : 7u) && progressive.depth == gdpt::kGdptMaxDepth,
          "unknown sample count or depth must cover a complete wave");
  std::cout << "GDPT cold=" << cold.peak() << " growth peak=" << grow.peak()
            << " retained=" << shrink.retained << '\n';
}

void check_restir_ray(Device &device) {
  using namespace luisa::compute;
  using Walk = impl::ris::RestirInitWalkGpu;
  using Ray = impl::bidir::WfTraceRayGpu;
  // Small IDs look like subnormal floats. The invalid ID looks like a NaN.
  // Cross an actual buffer boundary to catch numeric conversion or flushing.
  constexpr std::array ids{luisa::uint2{0u, 1u}, luisa::uint2{37u, 19u},
                           luisa::uint2{0x01020304u, 0xffffffffu}};
  Kernel1D pack = [](BufferUInt2 input, BufferVar<Walk> walks) noexcept {
    const auto lane = dispatch_x();
    const auto id = input.read(lane);
    Var<impl::bidir::WfTraceHitGpu> hit{};
    hit.inst = id.x;
    hit.prim = id.y;
    Var<impl::partitioned_bsdf::Sample> bs{};
    bs.wo = make_float3(0.0f, -1.0f, 0.0f);
    bs.pdf_w = 0.25f;
    Var<Walk> walk{};
    $if(lane == 1u) {
      impl::ris::store_continuation(walk, make_float3(1.0f, 2.0f, 3.0f), bs,
                                    make_float3(0.5f, 0.25f, 0.125f), hit, 4.5f);
    }
    $else {
      impl::ris::store_continuation(walk, make_float3(1.0f, 2.0f, 3.0f), bs,
                                    make_float3(0.5f, 0.25f, 0.125f), hit);
    };
    walks.write(lane, walk);
  };
  Kernel1D unpack = [](BufferVar<Walk> walks, BufferVar<Ray> rays) noexcept {
    const auto lane = dispatch_x();
    rays.write(lane, impl::ris::continuation_ray(walks.read(lane)));
  };
  auto input = device.create_buffer<luisa::uint2>(ids.size());
  auto walks = device.create_buffer<Walk>(ids.size());
  auto rays = device.create_buffer<Ray>(ids.size());
  const auto encode = device.compile(pack);
  const auto decode = device.compile(unpack);
  auto stream = device.create_stream();
  std::array<Ray, ids.size()> result{};
  std::array<Walk, ids.size()> packed{};
  stream << input.copy_from(ids.data())
         << encode(input, walks).dispatch(ids.size())
         << decode(walks, rays).dispatch(ids.size())
         << walks.copy_to(packed.data()) << rays.copy_to(result.data()) << synchronize();
  for (std::size_t i = 0u; i < ids.size(); ++i) {
    const auto &ray = result[i];
    const auto &beta = packed[i].beta_skip_prim;
    const float expected_tmax = (i == 1u) ? 4.5f : impl::bidir::kInfDist;
    require(ray.skip_inst == ids[i].x && ray.skip_prim == ids[i].y &&
                ray.origin.x == 1.0f && ray.origin.y == 2.0f && ray.origin.z == 3.0f &&
                ray.dir.x == 0.0f && ray.dir.y == -1.0f && ray.dir.z == 0.0f &&
                ray.t_max == expected_tmax && packed[i].ray_o_pdf.w == 0.25f &&
                beta.x == 0.5f && beta.y == 0.25f && beta.z == 0.125f,
            "ReSTIR PT continuation changed the ray, skip IDs, PDF or throughput");
  }
}

void check_restir(Device &device) {
  namespace pt = impl::restir_pt;
  IntegratorConfig cfg{.plugin_name = "restir_pt"};
  cfg.restir_spatial_neighbors = 1u;
  cfg.restir_temporal_reuse = false;
  constexpr auto staged = PathScheduler::wavefront_staged;
  const RenderMemoryRequest a{device, cfg, 13u, staged, 1u, 2u, false, 3u};
  const auto first = pt::Shape::for_render(a);
  const bool scalar = psycles::platform::execution_policy(device).is_scalar_cpu();
  require(impl::uses_wavefront_frames(a) == !scalar, "ReSTIR PT staged frame reservation");
  auto reference = a;
  reference.scheduler = PathScheduler::wavefront;
  auto serial = a;
  serial.scheduler = PathScheduler::megakernel;
  require(!impl::uses_wavefront_frames(reference) && !impl::uses_wavefront_frames(serial),
          "ReSTIR PT reserved staged frames for a non-staged path");
  const auto cold = impl::plan_integrator_memory(a);
  require(!cold.current && cold.additional && cold.additional == cold.retained &&
              first.shifts() == 13u,
          "ReSTIR PT spatial result count");
  pt::Buffers storage;
  auto &sample = storage.sample;
  const auto initial = storage.reserve(device, first);
  const auto warm = storage.plan(first);
  auto more_shaders = a;
  more_shaders.kernel_shader_count = 4096u;
  require(impl::plan_integrator_memory(more_shaders).peak() == cold.peak(),
          "ReSTIR PT must not allocate one baked radiance per shader");
  require(initial.film && !initial.history &&
              warm.current == cold.peak() && !warm.additional &&
              !storage.previous.ng_depth && !storage.history.di_fw &&
              sample.primary.prefix.size() == a.pixels && sample.gi_init_rng.size() == a.pixels &&
              storage.shift_di.size() == first.shifts() && storage.shift_gi.size() == first.shifts(),
          "ReSTIR PT cold plan disagrees with allocations");
  auto deep = a;
  deep.max_bounces = UINT32_MAX;
  deep.has_subsurface = true;
  for (const auto &request : {reference, serial, deep}) {
    const auto layout = pt::Shape::for_render(request);
    const auto plan = impl::plan_integrator_memory(request);
    const auto retained = storage.plan(layout);
    require(plan.peak() == cold.peak() && !retained.additional &&
                retained.current == plan.peak() && retained.retained == plan.peak(),
            "ReSTIR PT candidate continuations must not allocate per-bounce storage");
  }

  cfg.restir_temporal_reuse = true;
  const auto temporal = pt::Shape::for_render(a);
  constexpr auto primary = 4u * sizeof(luisa::float4) + sizeof(impl::ris::RestirPrefixGpu) +
                           sizeof(luisa::uint4) + sizeof(luisa::uint);
  constexpr auto reservoirs = 2u * sizeof(luisa::float4) + sizeof(impl::ris::RestirDiGeomGpu) +
                              sizeof(impl::ris::RestirGiGeomGpu) + sizeof(impl::ris::RestirX2NeeGpu) +
                              sizeof(luisa::float2);
  const auto with_history = storage.plan(temporal);
  // Both directions replace their single-neighbor result buffers while
  // the previous spatial pass can still be in flight.
  constexpr auto shift_pair = 2u * sizeof(luisa::float4);
  require(temporal.shifts() == 26u && with_history.current == warm.current &&
              with_history.additional == 13u * (primary + reservoirs) + 26u * shift_pair &&
              with_history.retained == impl::plan_integrator_memory(a).peak() &&
              with_history.peak() - with_history.retained == 13u * shift_pair,
          "ReSTIR PT temporal replacement and retained bytes");
  const auto history = storage.reserve(device, temporal);
  require(!history.film && history.history && storage.shift_di.size() == 26u &&
              storage.shift_gi.size() == 26u && storage.plan(temporal).current == with_history.retained,
          "ReSTIR PT history growth");
  std::swap(sample.current, storage.next);
  std::swap(sample.current, storage.history);
  std::swap(sample.primary, storage.previous);
  require(!storage.plan(temporal).additional && !storage.plan(first).additional &&
              storage.plan(first).current == with_history.retained, "ReSTIR PT history swaps");

  cfg.restir_spatial_neighbors = 99u;
  const RenderMemoryRequest b{device, cfg, 29u, staged, 64u, 32u, true, 7u};
  const auto large = pt::Shape::for_render(b);
  const auto grow = storage.plan(large);
  require(large.neighbors == impl::ris::kRestirMaxNeighbors &&
              grow.retained == impl::plan_integrator_memory(b).peak() &&
              grow.peak() > grow.retained, "ReSTIR PT growing budget");
  const auto replacement = storage.reserve(device, large);
  require(replacement.film && replacement.history &&
              storage.shift_di.size() == large.shifts() && storage.shift_gi.size() == large.shifts() &&
              storage.history.x2_nee.size() == 29u,
          "ReSTIR PT growing allocations");
  const auto shrink = storage.plan(first);
  require(shrink.current == grow.retained && !shrink.additional &&
              shrink.current == shrink.retained, "ReSTIR PT retained bytes on shrink");
  cfg.restir_temporal_reuse = false;
  cfg.restir_spatial_rounds = 0u;
  pt::Buffers local;
  const auto solo = pt::Shape::for_render(a);
  require(!solo.shifts() && local.reserve(device, solo).film &&
              !local.shift_di && !local.shift_gi && !local.next.di_fw &&
              local.plan(solo).current + 13u * (reservoirs + 2u * sizeof(luisa::float4)) == cold.peak(),
          "Disabled ReSTIR reuse retained a reconnection destination");
  const auto limit = UINT32_MAX / 3u;
  require(pt::Shape::for_render(cfg, limit).addressable() &&
              !pt::Shape::for_render(cfg, limit + 1u).addressable(),
          "ReSTIR film must fit a 32-bit RGB index");
  cfg.restir_spatial_rounds = 1u;
  const auto huge = pt::Shape::for_render(cfg, UINT32_MAX);
  require(!huge.addressable() && huge.shifts() > UINT32_MAX &&
              storage.plan(huge).peak() > UINT32_MAX, "ReSTIR PT shift index overflow");
  try {
    static_cast<void>(storage.reserve(device, huge));
    require(false, "ReSTIR PT accepted a wrapped shift index");
  } catch (const std::overflow_error &) {}
  std::cout << "ReSTIR PT cold=" << cold.peak() << " growth peak=" << grow.peak()
            << " retained=" << shrink.retained << '\n';
}

void check_direct_light(Device &device) {
  namespace direct = impl::direct_light_queue;
  direct::Storage buffers;
  direct::StorageRequest request{.capacity = 13u, .slot_bytes = 160u};
  const auto empty = buffers.plan({}).total();
  require(empty.peak() == 0u && empty.retained == 0u, "Inactive shadow queue allocated storage");
  const auto verify = [&] {
    const auto plan = buffers.plan(request);
    buffers.reserve(device, request);
    const auto live = buffers.plan(request);
    require(plan.tasks.retained == live.tasks.current &&
                plan.queue.retained == live.queue.current && !live.total().additional,
            "Shadow storage differs from the plan");
    return live;
  };
  const auto basic = verify();
  const auto words = static_cast<std::size_t>(impl::direct_light_queue_count_words);
  require(basic.tasks.current == 13u * 160u &&
              basic.queue.current == (13u * 2u + 5u + 2u + words) * sizeof(luisa::uint) &&
              !buffers.chained_indices[0] && !buffers.shadow_progress &&
              !buffers.previous_shadow_triangle,
          "Plain shadow queue included optional lanes or missed bookkeeping");
  request.fused = true;
  const auto fused = verify();
  require(fused.queue.current == basic.queue.current + 13u * sizeof(luisa::uint) &&
              !buffers.chained_indices[1],
          "Unoccluded shadow fusion requires exactly one chain");
  request.track_misses = true;
  request.continue_shadow = true;
  request.shade_shadow = true;
  request.sort_counters = 9u;
  request.slot_bytes = 260u;
  const auto grow = buffers.plan(request);
  const auto full = verify();
  require(full.tasks.current == 13u * (260u + sizeof(luisa::uint4) + sizeof(luisa::uint2)) &&
              full.queue.current == fused.queue.current + (13u + 9u) * sizeof(luisa::uint),
          "Miss, transparent shadow, sort or chain storage missing");
  require(grow.total().peak() == full.total().current + 13u * 160u + words * sizeof(luisa::uint),
          "Peak must include both replaced buffers");
  request = {.capacity = 5u, .slot_bytes = 160u};
  const auto shrink = verify();
  require(shrink.total().current == full.total().current &&
              buffers.plan({}).total().current == full.total().current,
          "Smaller shadow queue lost its retained capacity");
}

void check_sppm(Device &device) {
  namespace photon = impl::photon;
  photon::BufferRequest request{
      .config = {.ris_candidates = 1u, .guiding = true},
      .pixels = 13u, .surface_pass = false, .volume_pass = false,
      .lights = 0u, .caster_triangles = 64u, .surface_receivers = true};
  const auto check = [&](std::uint64_t expected) {
    const auto cold = photon::plan(request);
    require(!cold.current && cold.additional == expected && cold.retained == expected,
            "SPPM first allocation");
    photon::Buffers buffers{request};
    buffers.reserve(device);
    const auto live = buffers.plan();
    require(live.current == expected && !live.additional && live.retained == expected,
            "SPPM buffer sizes disagree with the cold reservation");
    return buffers;
  };
  photon::Buffers unused;
  require(!unused.plan().additional && !unused.plan().retained, "Inactive photon reservation");
  unused.reserve(device);
  require(!unused.plan().current && !unused.progress, "Inactive SPPM allocated device state");
  // Independent accounting for 13 default photons and a 16-cell CSR.
  // Includes the last offset, one scan sum, 18 counters and an emitter sentinel.
  constexpr auto core_bytes = [](std::uint64_t photons, std::uint64_t cells,
                                 std::uint64_t scan, std::uint64_t emitters) {
    return 13u * 12u + photons * (84u + 28u) +
           (2u * cells + 1u + scan + 18u) * 4u + emitters * 12u;
  };
  const auto simple = core_bytes(13u, 16u, 1u, 1u);
  auto minimal = check(simple);
  require(!minimal.radiance && !minimal.volume_records && !minimal.guiding[0] &&
              !minimal.caster_tri_cache && minimal.cell_offsets.size() == 17u &&
              minimal.lights.size() == 1u && minimal.counters.size() == 18u,
          "SPPM single-block layout");
  // The staged map reuses one Coro arena across both domains. Retry IDs
  // stay in frames, so neither of the two legacy queues should be live.
  auto staged = request;
  staged.staged_frames = 8u;
  photon::Buffers photons{staged};
  photons.reserve(device);
  const auto plan = photons.frames;
  require(plan.capacity == 8u && plan.admit(32u) == 8u && plan.admit(1024u) < 8u &&
              plan.admit(1024u) && plan.live_bytes(plan.admit(1024u), 1024u) <= plan.budget,
          "SPPM recorded frame width did not constrain admission");
  require(!photons.retry_a && !photons.retry_b &&
              photons.plan().current == simple - 2u * 13u * sizeof(std::uint32_t) &&
              photon::plan(staged).retained == photons.plan().current + plan.budget,
          "SPPM charged both retry queues and staged frames");
  staged.staged_frames = 16384u;
  require(photon::Buffers{staged}.frames.capacity == 13u,
          "SPPM capacity exceeds logical photon count");
  const auto first = minimal.progress.handle();
  minimal.reserve(device);
  require(minimal.progress.handle() == first, "SPPM unnecessarily replaced a live allocation");
  request.config.ris_candidates = 0u;
  require(check(simple + 64u * 8u).caster_tri_cache->size() == 64u,
          "Automatic RIS must allow a caster cache");
  request.config.ris_candidates = 1u;
  request.config.photons_per_iteration = 257u;
  request.caster_triangles = 64u * 256u + 1u;
  request.lights = 7u;
  request.config.volume = true;
  request.surface_pass = request.volume_pass = true;

  // 257 caster blocks span two superblocks. Each domain owns six block
  // arrays, two superblock arrays, a photon list, two counts and two totals.
  constexpr auto block_bytes = 257u * 4u;
  constexpr auto super_bytes = 2u * 4u;
  constexpr auto domain = 257u * 4u + 6u * block_bytes + 2u * super_bytes + 8u + 32u;
  constexpr auto volume = 257u * 68u + (512u + 1u) * 4u;
  const auto unguided = core_bytes(257u, 512u, 2u, 7u) + volume + 2u * 13u * 16u;
  const auto guided = unguided + request.caster_triangles * 8u + block_bytes + super_bytes;
  const auto both = check(guided + 2u * domain);
  require(photon::replacement_growth(request, 0u) == both.plan().current &&
              photon::replacement_growth(request, minimal.plan().current) ==
                  both.plan().current - minimal.plan().current &&
              !photon::replacement_growth(request, both.plan().current),
          "SPPM reset must charge the new domain relative to live storage");
  require(both.guiding[0] && both.guiding[1] && both.block_count == 257u &&
              both.super_count == 2u && both.volume_records->size() == 257u &&
              both.scan_block_sums.size() == 2u && both.volume_radiance->size() == 13u &&
              both.radiance->size() == 13u && both.light_meta.size() == 7u,
          "SPPM volume, surface and dual-domain storage");
  request.surface_receivers = false;
  const auto volume_only = check(guided + domain);
  require(!photon::replacement_growth(request, both.plan().current),
          "SPPM smaller replacement was charged twice");
  require(!volume_only.guiding[0] && volume_only.guiding[1], "SPPM volume-only guiding");
  request.config.guiding = false;
  const auto no_guide = check(unguided);
  require(!no_guide.caster_tri_cache && !no_guide.guiding[1], "SPPM unwanted caster storage");
  // Fixed photon count keeps the hash grids and scan scratch unchanged.
  // Only progress, match counts and both radiance passes scale with this window.
  constexpr auto window_delta = (13u - 5u) * (12u + 2u * 16u);
  request.pixels = 5u;
  const auto smaller = check(unguided - window_delta);
  require(smaller.progress.size() == 5u && smaller.matches.size() == 5u &&
              smaller.radiance->size() == 5u && smaller.volume_radiance->size() == 5u &&
              !photon::replacement_growth(request, no_guide.plan().current),
          "SPPM shrinking a film window reserved additional memory");
  request.pixels = 13u;
  require(photon::replacement_growth(request, smaller.plan().current) == window_delta,
          "SPPM restoring the film window charged unchanged photon storage");
  request.pixels = UINT64_MAX;
  require(photon::plan(request).additional == UINT64_MAX, "SPPM planning narrowed the pixel count");
  std::cout << "SPPM minimal=" << simple << " volume_guiding=" << guided + domain
            << " both=" << guided + 2u * domain << '\n';
}

} // namespace

int main(int argc, char **argv) try {
  luisa::compute::Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  check_buffer_clear<luisa::uint>(device);
  check_buffer_clear<float>(device);
  check_dispatch_bindings(device);
  check_gdpt(device);
  check_gdpt_edges(device);
  check_restir(device);
  check_restir_ray(device);
  check_direct_light(device);
  check_sppm(device);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
