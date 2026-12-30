#include "cornell_scene.h"
#include "independent_samples.h"
#include "integrator_fixture.h"
#include "subpath_output.h"

#include "../src/render/integrators/bdpt/buffers.h"
#include "../src/render/integrators/transport/bidir/connections.h"
#include "../src/render/integrators/mmlt/state.h"
#include "../src/render/integrators/transport/mlt/metropolis.h"
#include "../src/render/integrators/pssmlt/state.h"
#include "../src/render/integrators/veach_mlt/buffers.h"
#include "../src/render/integrators/veach_mlt/selection.h"
#include "../src/render/samplers/dimensions.h"
#include "../src/render/samplers/pcg.h"
#include "../src/render/schedule/memory/render_memory.h"
#include "../src/render/world/compiled_scene.h"
#include <psycles/platform/device_execution.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/renderer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
using namespace luisa::compute;
using psycles::test_support::cornell::background_graph;
using psycles::test_support::cornell::diffuse_graph;
using psycles::test_support::cornell::emission_graph;
using psycles::test_support::cornell::glass_graph;
using psycles::test_support::cornell::make_quad;
using psycles::test_support::cornell::make_smooth_sphere;
using psycles::test_support::lum;
using psycles::test_support::mean_rgb;
using psycles::test_support::mean_rgb_region;
using psycles::test_support::rel_err;
using psycles::test_support::render_with;

constexpr auto kTestScheduler = b::PathScheduler::megakernel;

// Reference values for the 32-bit stream used by the original bidirectional
// walks. Check host seeding, integer overflow and the high 24 sample bits
// independently of the implementation shared by the two schedulers.
[[nodiscard]] bool check_visibility_rays(Device &device) {
  using namespace b::detail::bidir;
  Kernel1D probe = [](BufferUInt output) {
    const UInt tid = dispatch_x();
    const Bool camera = tid != 0u;
    const Bool verified = tid == 2u;
    Var<BidirVertexGpu> source{};
    source.p = make_float3(0.f, 0.f, 2.f);
    source.ng = make_float3(0.f, 0.f, 1.f);
    source.inst_id = 31u;
    source.prim_id = 47u;
    source.incident_history = make_uint2(13u, 17u);
    const Float3 tint = make_float3(0.25f, 0.75f, 0.5f);
    const ConnectionSegment segment{source, make_float3(0.f), 5u, 7u, Bool{false},
                                    3u, camera, verified, tint};
    UInt count = 0u;
    Bool passed = false;
    record_visibility(segment, Contribution{tint, 3u, tint}, false,
                      [&](const auto &ray, Float3 value, UInt depth) {
      count += 1u;
      passed = (camera == ray.camera) & (depth == 3u) & all(value == tint);
      $if(verified) {
        passed &= ray.t_max == 0.f;
      }
      $else {
        passed &= abs(ray.t_max - (2.f - 2.f * kRayEps)) < 1.e-6f;
        $if(camera) {
          passed &= (abs(ray.origin.z - kRayEps) < 1.e-7f) & (ray.dir.z == 1.f) &
                    (ray.skip_inst0 == kInvalidId) & (ray.skip_prim0 == kInvalidId) &
                    (ray.skip_inst1 == 31u) & (ray.skip_prim1 == 47u) &
                    all(ray.history == SurfaceHistory::camera().bits);
        }
        $else {
          passed &= (abs(ray.origin.z - (2.f - kRayEps)) < 1.e-6f) & (ray.dir.z == -1.f) &
                    (ray.skip_inst0 == 31u) & (ray.skip_prim0 == 47u) &
                    (ray.skip_inst1 == 5u) & (ray.skip_prim1 == 7u) &
                    all(ray.history == source.incident_history);
        };
      };
    });
    output.write(tid, select(0u, 1u, passed & (count == 1u)));
  };
  auto shader = device.compile(probe);
  std::array<unsigned, 3> result{};
  auto output = device.create_buffer<luisa::uint>(result.size());
  auto stream = device.create_stream();
  stream << shader(output).dispatch(3u) << output.copy_to(result.data()) << synchronize();
  std::cout << "surface, camera and preverified connections " << result[0] << ' '
            << result[1] << ' ' << result[2] << '\n';
  return result == std::array{1u, 1u, 1u};
}

[[nodiscard]] bool check_chain_ranges() {
  using namespace b::detail::mlt;
  const Batch batch = Batch::make(UINT32_MAX, 1u, 1u, UINT32_MAX - 1u, 65536u, 65537u, 6u);
  std::vector<Range> work;
  batch.record_bootstrap([&](Range range) { work.push_back(range); });
  batch.record_chains(65537u, .5f, [&](Range range) { work.push_back(range); });
  return work.size() == 5u &&
         work[0].phase == Range::bootstrap && work[0].offset == 0u && work[0].lanes == UINT32_MAX - 1u &&
         work[1].phase == Range::bootstrap && work[1].offset == UINT32_MAX - 1u && work[1].lanes == 1u &&
         work[2].phase == Range::replay && work[2].offset == 0u && work[2].steps == 1u &&
         work[3].phase == Range::mutate && work[3].offset == 1u && work[3].steps == UINT32_MAX &&
         work[4].phase == Range::mutate && work[4].offset == 0u && work[4].steps == 65537u &&
         work[3].normalization == .5f && work[4].normalization == .5f;
}

[[nodiscard]] bool check_chain_commit(Device &device) {
  using namespace b::detail::bidir;
  using Chain = b::detail::pssmlt::PssmltChainStateGpu;
  using Range = b::detail::mlt::Range;
  if (!check_chain_ranges()) { return false; }

  // One forced accept, one forced reject and one replay. Interleaved
  // primary dimensions distinguish the touched slot from its neighbour.
  constexpr luisa::uint count = 3u;
  Kernel1D probe = [](BufferFloat splat, BufferVar<PrimarySampleGpu> primary,
                      BufferVar<Chain> chains) noexcept {
    const UInt lane = dispatch_x();
    Var<BidirCameraParams> camera{};
    camera.window_w = 3u;
    camera.window_h = 1u;
    const UInt phase = select(Range::mutate, Range::replay, lane == 2u);
    const Float3 value = make_float3(select(2.f, 0.f, lane == 1u));
    finish_proposal(splat, primary, chains, camera, lane, 3u, phase, 1.f, value, .01f, false,
                    [](const auto &, const Float3 &raw) { return raw; });
  };
  auto shader = device.compile(probe);
  auto stream = device.create_stream();
  auto primary = device.create_buffer<PrimarySampleGpu>(count * 2u);
  auto states = device.create_buffer<Chain>(count);
  auto film = device.create_buffer<float>(3u * count);
  std::array<PrimarySampleGpu, count * 2u> samples{};
  std::array<Chain, count> chains{};
  std::array<float, count * 3u> pixels{};
  for (unsigned i = 0u; i < count; ++i) {
    auto &c = chains[i];
    c.cur_L = luisa::make_float3(1.f);
    c.cur_I = 1.f;
    c.prop_px = i;
    c.cur_px = 1u;
    c.current_iter = 7u;
    c.last_large_iter = 3u;
    c.max_used_dim = 2u;
    c.large_step = 1u;
    c.rng_state = 42u;
    samples[i].value = .75f;
    samples[i].backup_value = .25f;
    samples[i].last_mod_iter = 7u;
    samples[i].backup_iter = 6u;
    samples[count + i].value = .5f;
    samples[count + i].last_mod_iter = 6u;
  }
  stream << film.copy_from(pixels.data()) << states.copy_from(chains.data())
         << primary.copy_from(samples.data()) << shader(film, primary, states).dispatch(count)
         << states.copy_to(chains.data()) << primary.copy_to(samples.data())
         << film.copy_to(pixels.data()) << synchronize();
  const auto &[accept, reject, replay] = chains;
  if (accept.cur_px != 0u || accept.cur_L.x != 2.f || accept.current_iter != 7u ||
      accept.last_large_iter != 7u || samples[0].value != .75f ||
      reject.cur_px != 1u || reject.cur_L.x != 1.f || reject.current_iter != 6u ||
      reject.last_large_iter != 3u || samples[1].value != .25f || samples[1].last_mod_iter != 6u ||
      replay.cur_px != 2u || replay.cur_L.x != 2.f || replay.rng_state != 42u) {
    return false;
  }
  for (unsigned i = 0u; i < count; ++i) {
    if (samples[count + i].value != .5f || samples[count + i].last_mod_iter != 6u ||
        std::abs(pixels[i] - 1.f) > 1.e-6f || pixels[3u + i] != 1.f || pixels[6u + i] != 0.f) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool check_stream_values(Device &device) {
  using namespace b::detail::bidir;
  constexpr std::array seeds{0u, 42u, 113u, 0xffffffffu};
  constexpr std::array expected{
      // Hash, first two stream values, indexed sample bits, bootstrap seed.
      0x07bb2fe2u, 0xae8fa8c3u, 0x7fe388eau, 0x0089749cu, 0x0a1a3b31u,
      0x48f432ffu, 0x4602977bu, 0xc5d10401u, 0x000b5c2au, 0x25df0721u,
      0xcb674147u, 0xcdf1cfceu, 0x4552304du, 0x00b8cf66u, 0xd6dbd930u,
      0xe62a4902u, 0xab07593bu, 0x43b30396u, 0x00bb4710u, 0xe79ea89eu};
  static_assert(expected.size() == seeds.size() * 5u);
  for (unsigned i = 0u; i < seeds.size(); ++i) {
    if (b::samplers::pcg::hash(seeds[i]) != expected[5u * i] ||
        b::samplers::pcg::sample(seeds[i], i) != static_cast<float>(expected[5u * i + 3u]) * 0x1.0p-24f ||
        mlt_boot_seed(seeds[i], i) != expected[5u * i + 4u]) {
      std::cerr << "[FAIL] Host stream values at lane " << i << '\n';
      return false;
    }
  }
  Kernel1D sample = [](BufferUInt inputs, BufferUInt outputs) {
    const UInt lane = dispatch_x();
    const UInt seed = inputs.read(lane);
    b::samplers::pcg::Stream rng{seed, lane};
    const UInt first = rng.next_uint();
    const UInt second = rng.next_uint();
    outputs.write(5u * lane, b::samplers::pcg::hash(seed));
    outputs.write(5u * lane + 1u, first);
    outputs.write(5u * lane + 2u, second);
    outputs.write(5u * lane + 3u, cast<luisa::uint>(b::samplers::pcg::sample(seed, lane) * 0x1.0p+24f));
    outputs.write(5u * lane + 4u, mlt_boot_seed(seed, lane));
  };
  auto shader = device.compile(sample, ShaderOption{.enable_cache = false, .enable_fast_math = true});
  auto input = device.create_buffer<luisa::uint>(seeds.size());
  auto output = device.create_buffer<luisa::uint>(expected.size());
  std::array<unsigned, expected.size()> actual{};
  auto stream = device.create_stream();
  stream << input.copy_from(seeds.data()) << shader(input, output).dispatch(4u)
         << output.copy_to(actual.data()) << synchronize();
  for (unsigned i = 0u; i < actual.size(); ++i) {
    if (actual[i] != expected[i]) {
      std::cerr << "[FAIL] Device stream value " << i << " expected " << expected[i]
                << " got " << actual[i] << '\n';
      return false;
    }
  }
  std::cout << "[PASS] Host and device stream values, dimensions and bootstrap seeds\n";
  return true;
}

// Check the exact primary-sample address independently of image noise and of
// how many physical frames a scheduler has available for the active chains.
[[nodiscard]] bool check_stream_dimensions(Device &device) {
  if (!check_stream_values(device)) { return false; }
  using namespace b::detail::bidir;
  constexpr auto lanes = 4u;
  constexpr auto first = 3u;
  constexpr auto draws = 5u;
  constexpr auto stride = 2u * draws + 2u;
  auto stream = device.create_stream();
  for (const auto [id, count] : {std::pair{1u, kPSSMLTStreams},
                                std::pair{1u, kMMLTStreams},
                                std::pair{2u, kMMLTStreams}}) {
    Kernel1D sample = [=](BufferVar<PrimarySampleGpu> state, BufferFloat result) {
      const UInt lane = dispatch_x();
      const Bool store = (lane & 1u) != 0u;
      const UInt seed = 42u + (lane / 2u) * 71u;
      b::samplers::pcg::Stream rng{};
      PssSamplerDsl sampler{state, lane, lanes, 7u, 1u, 0u, false, true, seed, &rng};
      UInt cursor = first;
      const MltWalkStream next{sampler, store, cursor, id, count};
      const auto xy = b::samplers::draw_2d(next);
      const auto xyz = b::samplers::draw_3d(next);
      const UInt base = lane * stride;
      result.write(base, xy.x);
      result.write(base + 1u, xy.y);
      result.write(base + 2u, xyz.x);
      result.write(base + 3u, xyz.y);
      result.write(base + 4u, xyz.z);
      result.write(base + 5u, cast<float>(cursor));
      result.write(base + 6u, cast<float>(sampler.max_used_dim));

      // Scatter and PSSMLT light samples assign a different component
      // order to these same primary dimensions. Replay without overwriting
      // the slots checked on the host.
      const Bool write = false;
      UInt replay_cursor = first;
      const MltWalkStream replay{sampler, write, replay_cursor, id, count};
      const auto yx = b::samplers::draw_yx(replay);
      const auto zyx = b::samplers::draw_zyx(replay);
      result.write(base + 7u, yx.x);
      result.write(base + 8u, yx.y);
      result.write(base + 9u, zyx.x);
      result.write(base + 10u, zyx.y);
      result.write(base + 11u, zyx.z);
    };
    auto shader = device.compile(sample, ShaderOption{.enable_cache = false, .enable_fast_math = true});
    std::array<PrimarySampleGpu, lanes * kMaxPSSDims> state{};
    std::array<float, lanes * stride> result{};
    auto primary = device.create_buffer<PrimarySampleGpu>(state.size());
    auto output = device.create_buffer<float>(result.size());
    stream << primary.copy_from(state.data()) << shader(primary, output).dispatch(lanes)
           << output.copy_to(result.data()) << primary.copy_to(state.data()) << synchronize();
    for (unsigned lane = 0u; lane < lanes; ++lane) {
      const auto seed = lane < 2u ? 42u : 113u;
      const auto store = (lane & 1u) != 0u;
      const auto offset = lane * stride;
      const auto last = id + (first + draws - 1u) * count;
      if (result[offset + 5u] != first + draws ||
          result[offset + 6u] != (store ? last + 1u : 0u)) { return false; }
      for (unsigned dim = 0u; dim < kMaxPSSDims; ++dim) {
        const auto &slot = state[dim * lanes + lane];
        const bool read = dim % count == id && dim / count >= first && dim <= last;
        const auto expected = b::samplers::pcg::sample(seed, dim);
        if (read) {
          constexpr std::array<unsigned, draws> component{1u, 0u, 4u, 3u, 2u};
          const auto draw = dim / count - first;
          if (result[offset + draw] != expected ||
              result[offset + 7u + component[draw]] != expected) { return false; }
        }
        const auto value = read && store ? expected : 0.f;
        const auto iter = read && store ? 7u : 0u;
        if (slot.value != value || slot.backup_value != value ||
            slot.last_mod_iter != iter || slot.backup_iter != iter) { return false; }
      }
    }
  }
  std::cout << "[PASS] MLT stream dimensions, replay and primary-sample writes\n";
  return true;
}

[[nodiscard]] c::SceneSnapshot make_cornell_box(bool with_glass_sphere) {
  c::SceneSnapshot scene;

  scene.materials.emplace(c::MaterialId{10u},
                          c::MaterialDesc{.name = "World",
                                          .shader = background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
                                          .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  scene.materials.emplace(c::MaterialId{1u},
                          c::MaterialDesc{.name = "White",
                                          .shader = diffuse_graph({0.73f, 0.73f, 0.73f}),
                                          .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  scene.materials.emplace(c::MaterialId{2u},
                          c::MaterialDesc{.name = "Red",
                                          .shader = diffuse_graph({0.65f, 0.05f, 0.05f}),
                                          .source_metadata = c::MaterialSourceMetadata{.shader_index = 2u}});
  scene.materials.emplace(c::MaterialId{3u},
                          c::MaterialDesc{.name = "Green",
                                          .shader = diffuse_graph({0.12f, 0.45f, 0.15f}),
                                          .source_metadata = c::MaterialSourceMetadata{.shader_index = 3u}});
  scene.materials.emplace(c::MaterialId{4u},
                          c::MaterialDesc{.name = "Light",
                                          .shader = emission_graph({1.0f, 0.92f, 0.80f},
                                                                   with_glass_sphere ? 28.0f : 14.0f),
                                          .source_metadata = c::MaterialSourceMetadata{.shader_index = 4u}});
  scene.materials.emplace(c::MaterialId{5u},
                          c::MaterialDesc{.name = "Glass",
                                          .shader = glass_graph({0.98f, 0.99f, 1.0f}, 1.5f, 0.0f),
                                          .source_metadata = c::MaterialSourceMetadata{.shader_index = 5u}});

  std::uint32_t gid = 1u;
  auto add_quad = [&](std::array<psycles::Vec3f, 4> pts, c::MaterialId mat) {
    scene.geometries.emplace(c::GeometryId{gid}, make_quad(pts, mat));
    scene.instances.emplace(c::InstanceId{gid},
                            c::InstanceDesc{.geometry = c::GeometryId{gid},
                                            .source_metadata = c::InstanceSourceMetadata{.object_index = gid - 1u}});
    ++gid;
  };

  // Floor (y = 0)
  add_quad({{{-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 1.0f}}}, c::MaterialId{1u});
  // Ceiling (y = 2)
  add_quad({{{-1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}}}, c::MaterialId{1u});
  // Back wall (z = -1)
  add_quad({{{-1.0f, 0.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 0.0f, -1.0f}}}, c::MaterialId{1u});
  // Left wall (x = -1, Red)
  add_quad({{{-1.0f, 0.0f, 1.0f}, {-1.0f, 2.0f, 1.0f}, {-1.0f, 2.0f, -1.0f}, {-1.0f, 0.0f, -1.0f}}}, c::MaterialId{2u});
  // Right wall (x = +1, Green)
  add_quad({{{1.0f, 0.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 0.0f, 1.0f}}}, c::MaterialId{3u});
  // Ceiling emissive quad (y = 1.99)
  const float ls = with_glass_sphere ? 0.30f : 0.45f;
  add_quad({{{-ls, 1.99f, -ls}, {ls, 1.99f, -ls}, {ls, 1.99f, ls}, {-ls, 1.99f, ls}}}, c::MaterialId{4u});

  if (with_glass_sphere) {
    scene.geometries.emplace(
        c::GeometryId{gid},
        make_smooth_sphere({0.0f, 0.50f, -0.1f}, 0.46f, 20u, 32u, c::MaterialId{5u}));
    scene.instances.emplace(
        c::InstanceId{gid},
        c::InstanceDesc{.geometry = c::GeometryId{gid},
                        .source_metadata = c::InstanceSourceMetadata{.object_index = gid - 1u}});
    ++gid;
  } else {
    // Simple diffuse block in center
    add_quad({{{-0.35f, 0.0f, 0.25f}, {0.35f, 0.0f, 0.25f}, {0.35f, 0.7f, 0.25f}, {-0.35f, 0.7f, 0.25f}}}, c::MaterialId{1u});
    add_quad({{{-0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, -0.35f}, {-0.35f, 0.7f, -0.35f}}}, c::MaterialId{1u});
    add_quad({{{-0.35f, 0.0f, -0.35f}, {-0.35f, 0.7f, -0.35f}, {-0.35f, 0.7f, 0.25f}, {-0.35f, 0.0f, 0.25f}}}, c::MaterialId{1u});
    add_quad({{{0.35f, 0.0f, 0.25f}, {0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, -0.35f}, {0.35f, 0.0f, -0.35f}}}, c::MaterialId{1u});
  }

  // Camera at (0, 1, 3.6) looking toward (0, 1, 0) (Blender/Cycles looks along local -Z)
  psycles::Mat4f cam_tfm;
  cam_tfm.elements[12] = 0.0f;
  cam_tfm.elements[13] = 1.0f;
  cam_tfm.elements[14] = 3.6f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = cam_tfm,
                    .field_of_view = 0.68f,
                    .horizontal_field_of_view = 0.68f,
                    .near_clip = 0.01f,
                    .far_clip = 100.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

// RGB encodes (camera, glossy, depth). A first hit must be red. The same
// shader behind the camera, seen via a perfect mirror, must be cyan.
[[nodiscard]] bool check_light_path(Device &device, b::Engine &engine, b::PathScheduler scheduler) {
  namespace node = psycles::compiler::node_type;
  struct Case { bool reflected; bool masked; };
  for (const auto [reflected, masked] : {Case{false, false}, Case{true, false},
                                         Case{false, true}, Case{true, true}}) {
    auto scene = make_cornell_box(false);
    scene.geometries.clear();
    scene.instances.clear();
    c::ShaderGraph graph;
    const auto path = graph.add_node(node::light_path, "Incident ray");
    const auto pack = graph.add_node(node::combine_xyz, "Pack");
    const auto color = graph.add_node(node::vector_to_color, "RGB");
    const auto emit = graph.add_node(node::emission, "Emission");
    if (!graph.connect({path, "IsCameraRay"}, pack, "X") ||
        !graph.connect({path, "IsGlossyRay"}, pack, "Y") ||
        !graph.connect({path, "RayDepth"}, pack, "Z") ||
        !graph.connect({pack, "Vector"}, color, "Vector") ||
        !graph.connect({color, "Color"}, emit, "Color") ||
        !graph.set_input(emit, "Strength", c::SocketValue::floating(1.0f))) {
      return false;
    }
    graph.set_root(c::ShaderDomain::surface, c::OutputRef{emit, "Closure"});
    scene.materials.at(c::MaterialId{4u}).shader = std::move(graph);
    const auto plate = [&](unsigned id, unsigned material, float z, float side) {
      scene.geometries.emplace(c::GeometryId{id}, make_quad(
          {{{-8.f * side, -8.f, z}, {8.f * side, -8.f, z},
            {8.f * side, 8.f, z}, {-8.f * side, 8.f, z}}}, c::MaterialId{material}));
      scene.instances.emplace(c::InstanceId{id},
          c::InstanceDesc{.geometry = c::GeometryId{id},
                          .source_metadata = c::InstanceSourceMetadata{.object_index = id - 1u}});
    };
    if (reflected) {
      scene.materials.at(c::MaterialId{1u}).shader =
          psycles::test_support::cornell::glossy_graph({1.f, 1.f, 1.f}, 0.f);
      plate(1u, 1u, 0.f, 1.f);
      plate(2u, 4u, 5.f, -1.f);
    } else {
      plate(1u, 4u, 0.f, 1.f);
    }
    if (masked) {
      // A diffuse-only plate lies between the eye and the emitter. In
      // the mirror case only the reflected ray reaches the camera-only
      // plate behind the eye. Neither should change the measured RGB.
      const auto id = reflected ? 3u : 2u;
      plate(id, 2u, reflected ? 4.2f : 2.f, reflected ? -1.f : 1.f);
      scene.instances.at(c::InstanceId{id}).visibility_mask = c::visibility_bit(
          reflected ? c::RayVisibility::camera : c::RayVisibility::diffuse);
    }
    const auto compiled = engine.compile_scene(scene);
    if (!compiled.ok()) { return false; }
    for (const auto *plugin : {"path", "bdpt", "pssmlt", "mmlt"}) {
      const c::IntegratorConfig cfg{.plugin_name = plugin, .mlt_bootstrap_samples = 4096u,
                                    .mlt_num_chains = 128u};
      std::vector<float> rgba;
      if (!render_with(scheduler, device, *compiled.scene, cfg, 16u, 12u, 64u, 2u, rgba)) {
        return false;
      }
      const auto rgb = mean_rgb(rgba);
      std::cout << plugin << " reflected=" << reflected << " masked=" << masked << " mean="
                << rgb[0] << "," << rgb[1] << "," << rgb[2] << '\n';
      // One strategy contributes to the specular case, selected randomly
      // by MMLT. The two emitting channels must still be equal per pixel.
      const double tolerance = reflected && std::string_view{plugin} == "mmlt" ? .06 : 2.e-4;
      if (std::abs(rgb[0] - double(!reflected)) > tolerance ||
          std::abs(rgb[1] - double(reflected)) > tolerance ||
          std::abs(rgb[2] - double(reflected)) > tolerance ||
          std::abs(rgb[1] - rgb[2]) > 1.e-6) { return false; }
    }
  }
  return true;
}

// The only contributing path hits (2, 4, 6) after zero, one or two perfect
// reflections. Its absolute RGB sum is twelve. A per-channel limit of one
// leaves (.5, 1, 1.5), and .25 scales the same chromaticity by another 1/4.
[[nodiscard]] bool check_sample_limits(Device &device, b::Engine &engine,
                                       b::PathScheduler scheduler) {
  constexpr psycles::test_support::SampleLimits limits{.direct = 1.f, .indirect = .25f};
  for (unsigned reflections = 0; reflections != 3u; ++reflections) {
    auto scene = make_cornell_box(false);
    scene.geometries.clear();
    scene.instances.clear();
    auto &camera = scene.cameras.at(c::CameraId{1u});
    camera.field_of_view = camera.horizontal_field_of_view = .05f;
    scene.materials.at(c::MaterialId{1u}).shader =
        psycles::test_support::cornell::glossy_graph({1.f, 1.f, 1.f}, 0.f);
    scene.materials.at(c::MaterialId{4u}).shader = emission_graph({.25f, .5f, .75f}, 8.f);
    const auto add = [&](unsigned material, std::array<psycles::Vec3f, 4> points) {
      const auto index = static_cast<std::uint32_t>(scene.instances.size());
      const c::GeometryId geometry{index + 1u};
      scene.geometries.emplace(geometry, make_quad(points, c::MaterialId{material}));
      scene.instances.emplace(c::InstanceId{index + 1u}, c::InstanceDesc{
          .geometry = geometry, .source_metadata = c::InstanceSourceMetadata{.object_index = index}});
    };
    if (reflections == 2u) {
      // Turn the central ray from -Z to +X at the origin, then to +Z at x=4.
      add(1u, {{{-1,-1,1}, {1,-1,-1}, {1,3,-1}, {-1,3,1}}});
      add(1u, {{{3,-1,-1}, {5,-1,1}, {5,3,1}, {3,3,-1}}});
      add(4u, {{{5,-1,5}, {3,-1,5}, {3,3,5}, {5,3,5}}});
    } else {
      add(reflections ? 1u : 4u, {{{-1,-1,0}, {1,-1,0}, {1,3,0}, {-1,3,0}}});
      if (reflections) { add(4u, {{{1,-1,5}, {-1,-1,5}, {-1,3,5}, {1,3,5}}}); }
    }
    const auto compiled = engine.compile_scene(scene);
    if (!compiled.ok()) { return false; }
    const double scale = reflections > 1u ? limits.indirect : limits.direct;
    for (const auto *plugin : {"path", "bdpt", "pssmlt", "mmlt"}) {
      const c::IntegratorConfig cfg{.plugin_name = plugin, .mlt_bootstrap_samples = 16384u,
                                    .mlt_num_chains = 128u};
      std::vector<float> rgba;
      if (!render_with(scheduler, device, *compiled.scene, cfg, 16u, 12u, 64u, 3u, rgba,
                       0u, 256u, limits)) { return false; }
      const auto rgb = mean_rgb(rgba);
      std::cout << plugin << " reflections=" << reflections << " limited="
                << rgb[0] << "," << rgb[1] << "," << rgb[2] << '\n';
      // MMLT bootstraps one split per depth. Its normalization is stochastic.
      const auto tolerance = std::string_view{plugin} == "mmlt" ? .06 : 2.e-4;
      if (std::abs(rgb[1] / scale - 1.) > tolerance ||
          std::abs(2. * rgb[0] - rgb[1]) > 1.e-5 ||
          std::abs(3. * rgb[0] - rgb[2]) > 1.e-5) { return false; }
    }
  }
  return true;
}

void write_ppm(const std::string &path,
               const std::vector<float> &rgba,
               std::uint32_t width,
               std::uint32_t height) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    return;
  }
  out << "P6\n" << width << " " << height << "\n255\n";
  for (std::size_t i = 0u; i < static_cast<std::size_t>(width) * height; ++i) {
    unsigned char rgb[3];
    for (int ch = 0; ch < 3; ++ch) {
      float v = std::max(0.0f, rgba[i * 4u + ch]);
      v = v / (1.0f + v); // Reinhard
      v = std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / 2.2f);
      rgb[ch] = static_cast<unsigned char>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
    }
    out.write(reinterpret_cast<const char *>(rgb), 3);
  }
}

bool check_veach_selection(Device &device) {
  using namespace b::detail::bidir;
  constexpr unsigned moves = 5u;
  constexpr unsigned stride = 5u;
  std::array<VeachVertexGpu, stride * moves> paths{};
  for (unsigned move = 0u; move < moves; ++move) {
    // An interior specular vertex enables caustic and manifold proposals.
    // A second specular segment next to the camera enables a multi-chain.
    auto *v = paths.data() + stride * move;
    v[0].packed_type_flags = kVertLight;
    v[1].packed_type_flags = kVertSurface | ((move >= 2u ? kFlagDelta : 0u) << 8u);
    v[1].inst_id = 0u;
    v[2].packed_type_flags = kVertSurface;
    v[3].packed_type_flags = move == 3u ? kVertSurface | (kFlagDelta << 8u) : kVertCamera;
    v[3].inst_id = 1u;
    v[4].packed_type_flags = kVertCamera;
  }
  Kernel1D select_move = [](BufferVar<VeachVertexGpu> vertices, BufferUInt results) {
    const UInt lane = dispatch_x();
    b::samplers::pcg::Stream rng{42u, 1u};
    b::samplers::pcg::Stream expected{42u, 1u};
    (void)expected.next_float();
    for (unsigned move = 0u; move < moves; ++move) {
      $if(lane == move) {
        c::IntegratorConfig config{};
        config.veach_bidir_prob = move == 0u ? 1.f : 0.f;
        config.veach_lens_prob = move == 1u ? 1.f : 0.f;
        config.veach_caustic_prob = move == 2u ? 1.f : 0.f;
        config.veach_multichain_prob = move == 3u ? 1.f : 0.f;
        config.veach_manifold_prob = move == 4u ? 1.f : 0.f;
        const auto selection = b::detail::veach_mlt::choose_mutation(
            vertices, move * stride, move == 3u ? 5u : 4u, config, rng);
        const int anchor = move == 0u ? -1 : move == 1u ? 2 : 0;
        const auto wanted = make_int3(static_cast<int>(move), anchor, move == 4u ? 2 : -1);
        const Bool valid = all(selection == wanted) & (rng.state == expected.state);
        results.write(lane, select(0u, 1u, valid));
      };
    }
  };
  auto shader = device.compile(select_move);
  auto stream = device.create_stream();
  auto vertices = device.create_buffer<VeachVertexGpu>(paths.size());
  auto results = device.create_buffer<luisa::uint>(moves);
  std::array<unsigned, moves> selected{};
  stream << vertices.copy_from(paths.data()) << shader(vertices, results).dispatch(moves)
         << results.copy_to(selected.data()) << synchronize();
  return std::all_of(selected.begin(), selected.end(), [](unsigned ok) { return ok == 1u; });
}

bool check_veach_storage(Device &device) {
  namespace impl = b::detail;
  namespace veach = impl::veach_mlt;
  using Scheduler = b::PathScheduler;
  c::IntegratorConfig cfg{.plugin_name = "veach_mlt"};
  const b::RenderMemoryRequest defaults{device, cfg, 5000u, Scheduler::wavefront_staged};
  const bool scalar = psycles::platform::execution_policy(device).is_scalar_cpu();
  const auto max_batch = veach::Shape::for_render(defaults);
  if (max_batch.batch.bootstrap != 131072u ||
      max_batch.batch.chains != (scalar ? 4096u : 5000u)) { return false; }

  cfg.mlt_bootstrap_samples = 19u;
  cfg.mlt_num_chains = 17u;
  const b::RenderMemoryRequest direct{device, cfg, 13u, Scheduler::wavefront_staged, 1u, 1u};
  const b::RenderMemoryRequest indirect{device, cfg, 13u, Scheduler::wavefront_staged, 2u, 4u};
  const auto small = veach::Shape::for_render(direct);
  const auto large = veach::Shape::for_render(indirect);
  const auto film_bytes = 13u * 3u * sizeof(float);
  veach::Buffers storage;
  if (impl::plan_integrator_memory(direct).peak() != film_bytes ||
      impl::planned_wavefront_frames(direct, 4096u) != (scalar ? 0u : 4096u) ||
      impl::planned_wavefront_frames(indirect, 4096u) != (scalar ? 0u : 4096u) ||
      impl::uses_wavefront_frames({device, cfg, 13u, Scheduler::wavefront, 2u, 4u})) {
    return false;
  }
  storage.reserve(device, small);
  if (storage.boot_verts || storage.chain_verts) { return false; }
  const auto grow = storage.plan(large);
  if (!grow.additional || grow.current != film_bytes ||
      grow.peak() != impl::plan_integrator_memory(indirect).peak()) { return false; }
  storage.reserve(device, large);
  const auto shrink = storage.plan(small);
  if (shrink.current != grow.retained || shrink.additional || shrink.retained != grow.retained ||
      storage.chain_rng_state.size() != 17u || storage.chain_norm_sum.size() != 17u ||
      storage.chain_norm_cnt.size() != 17u || storage.bidir_light.size() != 17u * 6u ||
      storage.bidir_cam.size() != 17u * 6u ||
      storage.chain_verts.size() != 2u * 17u * impl::bidir::kVeachMaxVerts) { return false; }

  // A scheduler change cannot allocate mutation queues or proposal buffers.
  const b::RenderMemoryRequest alternate{device, cfg, 13u, Scheduler::wavefront, 2u, 4u};
  const auto shape = veach::Shape::for_render(alternate);
  const auto delta = storage.plan(shape);
  if (delta.additional || delta.retained != grow.retained ||
      delta.peak() != impl::plan_integrator_memory(alternate).peak()) { return false; }
  storage.reserve(device, shape);
  const auto reuse = storage.plan(large);
  return !reuse.additional && reuse.current == delta.retained && reuse.retained == delta.retained;
}

template<typename Storage>
bool check_mlt_storage(Device &device, std::string_view plugin) {
  namespace impl = b::detail;
  using Scheduler = b::PathScheduler;
  const c::IntegratorConfig cfg{.plugin_name = std::string{plugin}, .mlt_bootstrap_samples = 19u, .mlt_num_chains = 37u};
  const auto make_batch = [&](unsigned samples, unsigned bounces = 4u) {
    return impl::mlt::Batch::for_render(cfg, psycles::platform::execution_policy(device).is_scalar_cpu(),
                                        13u, samples, bounces);
  };
  const auto first = make_batch(1u);
  const auto progressive = make_batch(0u);
  const auto deeper = make_batch(3u, 7u);
  const auto local_plan = Storage{}.plan(first);
  const auto chains = static_cast<std::uint64_t>(first.chains);
  const auto expected_bytes =
      impl::bidir::BidirSplatFilm::value_count(first.pixels) * sizeof(float) +
      first.bootstrap * (Storage::paired ? first.depth + 1u : 1u) * sizeof(float) +
      chains * (impl::bidir::kMaxPSSDims * sizeof(impl::bidir::PrimarySampleGpu) +
                sizeof(typename Storage::ChainState) + sizeof(luisa::uint)) +
      (Storage::paired ? (chains * sizeof(luisa::uint) + 2ull * first.lanes() *
                          (first.depth + 2u) * sizeof(impl::bidir::BidirVertexGpu)) : 0ull);
  if (local_plan.additional != expected_bytes || first.chains != 13u || progressive.chains != 37u) {
    return false;
  }
  const auto planned = impl::plan_integrator_memory({device, cfg, 13u, Scheduler::wavefront, 0u, 4u});
  if (planned.peak() != Storage{}.plan(progressive).peak()) { return false; }
  const bool scalar = psycles::platform::execution_policy(device).is_scalar_cpu();
  for (auto schedule : {Scheduler::wavefront, Scheduler::megakernel, Scheduler::wavefront_staged}) {
    const b::RenderMemoryRequest request{device, cfg, 13u, schedule, 1u, 4u};
    const bool staged = !scalar && schedule == Scheduler::wavefront_staged;
    const b::RenderMemoryRequest cold{device, cfg, 0u, schedule};
    if (impl::plan_integrator_memory(request).peak() != local_plan.peak() ||
        impl::planned_wavefront_frames(request, 0u) != 0u ||
        impl::planned_wavefront_frames(request, 7u) != (staged ? 7u : 0u) ||
        impl::planned_wavefront_frames(request, 4096u) != (staged ? 37u : 0u) ||
        impl::planned_wavefront_frames(cold, 4096u) != (staged ? 37u : 0u)) {
      return false;
    }
  }
  Storage storage;
  storage.reserve(device, first);
  const auto larger = storage.plan(deeper);
  if (larger.current != local_plan.retained || !larger.additional ||
      larger.peak() != local_plan.retained + larger.additional) { return false; }
  storage.reserve(device, deeper);
  const auto smaller = storage.plan(first);
  return smaller.current == larger.retained && !smaller.additional &&
         smaller.retained == larger.retained;
}

bool check_bdpt_storage(Device &device) {
  namespace impl = b::detail;
  using namespace impl::bdpt;
  using Scheduler = b::PathScheduler;
  const c::IntegratorConfig cfg{.plugin_name = "bdpt"};
  const bool scalar = psycles::platform::execution_policy(device).is_scalar_cpu();
  if (impl::planned_wavefront_frames({device, cfg, 0u, Scheduler::wavefront_staged}, 1u << 20u) !=
          (scalar ? 0u : Shape::lane_limit) ||
      impl::planned_wavefront_frames({device, cfg, 13u, Scheduler::wavefront_staged}, 127u) !=
          (scalar ? 0u : 127u) ||
      impl::uses_wavefront_frames({device, cfg, 0u, Scheduler::wavefront})) {
    return false;
  }
  for (auto schedule : {Scheduler::megakernel, Scheduler::wavefront, Scheduler::wavefront_staged}) {
    const bool staged = !scalar && schedule == Scheduler::wavefront_staged;
    const auto lanes = staged ? 39u : 13u;
    Buffers storage;
    const auto initial = Shape::for_render(13u, 3u, 4u, staged);
    const auto cold = storage.plan(initial);
    const auto film = 7ull * 13u * sizeof(float);
    const auto paths = 2ull * lanes * initial.max_vertices() * sizeof(impl::bidir::BidirVertexGpu);
    const auto quoted = impl::plan_integrator_memory({device, cfg, 13u, schedule, 3u, 4u});
    if (initial.waves.capacity() != lanes || cold.retained != film + paths ||
        cold.additional != cold.retained || quoted.peak() != cold.peak()) {
      return false;
    }
    storage.reserve(device, initial);
    const auto smaller = storage.plan(Shape::for_render(12u, 1u, 2u, staged));
    if (smaller.current != cold.retained || smaller.additional != 0u) { return false; }
    const auto deep = Shape::for_render(13u, 3u, 7u, staged);
    const auto grow = storage.plan(deep);
    const auto replacement = 2ull * lanes * deep.max_vertices() * sizeof(impl::bidir::BidirVertexGpu);
    if (grow.additional != replacement || grow.peak() != cold.retained + replacement) {
      return false;
    }
    storage.reserve(device, deep);
    const auto after = storage.plan(deep);
    if (after.current != grow.retained || after.additional) { return false; }
  }
  std::cout << "[PASS] BDPT semantic storage, growth and scheduler-owned transient state\n";
  return true;
}

bool check_frame_reservation(Device &device) {
  b::EngineConfig opts{};
  opts.scheduler = b::PathScheduler::wavefront_staged;
  opts.wavefront_frame_capacity = 4096u;
  opts.adaptive_wavefront_capacity = true;
  opts.ooc_accel_cache.enabled = true;
  opts.ooc_accel_cache.storage_mode = b::OocAccelStorageMode::memory;
  opts.ooc_accel_cache.gpu_budget_bytes = 64ull << 20u;
  b::Engine renderer{Device{device.impl_shared()}, opts};
  c::RenderSettings settings{.full_extent = {27u, 21u}, .window = {4u, 3u, 19u, 13u}};
  auto &config = settings.integrator.integrator_config;
  config.plugin_name = "pssmlt";
  config.mlt_bootstrap_samples = 521u;
  config.mlt_num_chains = 257u;
  const auto compiled = renderer.compile_scene(make_cornell_box(false), settings);
  const auto *scene = dynamic_cast<const b::detail::DeviceScene *>(compiled.scene.get());
  if (!compiled.ok() || !scene || !scene->data()) { return false; }
  const auto &data = *scene->data();
  const auto &plan = data.vram_plan;
  const auto frames = psycles::platform::execution_policy(device).is_scalar_cpu() ? 0u : 521u;
  const auto &estimate = plan.stage_d_inputs.wavefront;
  if (plan.requested_wavefront_frames != frames ||
      estimate.steady_bytes != frames * data.ooc_wavefront_frame_bytes) { return false; }
  // There was no residency trim. Another integrator can use the full queue.
  config.plugin_name = "path";
  const auto budget = data.ooc_wavefront_capacity
      ? data.ooc_wavefront_capacity : opts.wavefront_frame_capacity;
  return b::detail::planned_wavefront_frames({device, config, 247u, opts.scheduler},
                                              budget) == opts.wavefront_frame_capacity;
}

bool check_subpaths(Device &device, const c::CompiledScene &scene, unsigned seed,
                    c::PixelWindow window, std::string_view plugin, std::string_view label,
                    unsigned bounces = 4u, bool proposals_only = false) {
  using Scheduler = b::PathScheduler;
  constexpr unsigned width = 27u, height = 21u, spp = 3u;
  c::RenderSettings settings{.full_extent = {width, height}, .window = window, .seed = seed};
  auto &cfg = settings.integrator.integrator_config;
  cfg.plugin_name = plugin;
  // Deliberately use different bootstrap, chain and frame counts. Every
  // chain must replay the chosen primary samples at its own logical ID.
  cfg.mlt_bootstrap_samples = 521u;
  cfg.mlt_num_chains = 257u;
  if (proposals_only) {
    // Give every chain a full-path proposal. The last chain
    // must survive refill and update its own RNG and normalization.
    cfg.veach_bidir_prob = 1.0f;
    cfg.veach_lens_prob = 0.0f;
    cfg.veach_caustic_prob = 0.0f;
    cfg.veach_multichain_prob = 0.0f;
    cfg.veach_manifold_prob = 0.0f;
  }
  settings.integrator.caustics_solver.clear();
  settings.integrator.max_bounces = bounces;
  settings.integrator.direct_light_sampling = c::DirectLightSampling::multiple_importance_sampling;
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u},
                     {.kind = c::PassKind::sample_count, .channels = 1u}};
  std::vector<float> reference;
  struct Run {
    Scheduler scheduler;
    std::uint32_t capacity;
    bool change_depth{};
  };
  std::vector<Run> modes{{Scheduler::wavefront, 128u}, {Scheduler::wavefront_staged, 128u}};
  if ((plugin == "mmlt" || plugin == "pssmlt") &&
      !psycles::platform::execution_policy(device).is_scalar_cpu()) {
    // Compare the refill case with an overprovisioned request that must
    // shrink to the odd bootstrap tile width without dropping any lanes.
    modes.push_back({Scheduler::wavefront_staged, 4096u});
    modes.push_back({Scheduler::megakernel, 128u});
  }
  if (!window.x && !window.y && bounces > 1u && !proposals_only) {
    modes.push_back({Scheduler::wavefront_staged, 128u, true});
  }
  for (auto [schedule, capacity, change_depth] : modes) {
    b::Engine renderer{
        Device{device.impl_shared()},
        {.next_event_estimation = true, .scheduler = schedule,
         .wavefront_frame_capacity = capacity, .wavefront_tail_megakernel_threshold = 0u}};
    auto session = renderer.create_session(scene, settings);
    if (!session) { return false; }
    if (change_depth) {
      // Exercise both settings reuse paths. Veach switches to the direct-only
      // program and back. Compare the restored result to the unsplit path.
      const auto builds = session->executor_build_count();
      const auto *compiled = dynamic_cast<const b::detail::DeviceScene *>(&scene);
      if (!compiled || !compiled->data()) { return false; }
      auto shallow = settings;
      shallow.integrator.max_bounces = 0u;
      session->reset(shallow);
      psycles::io::MemoryOutputSink direct;
      if (!session->render_samples({.first = 0u, .count = 1u, .total = 1u}, direct) ||
          direct.cancelled()) { return false; }
      const auto *count = direct.find(c::PassKind::sample_count);
      if (!count || count->pixels.size() != width * height ||
          !std::all_of(count->pixels.begin(), count->pixels.end(),
                       [](float v) { return v == 1.0f; })) { return false; }
      if (!session->update_camera(compiled->data()->camera, settings) ||
          session->executor_build_count() != builds) {
        std::cerr << label << " rebuilt its executor for a depth-only update\n";
        return false;
      }
    }
    psycles::io::MemoryOutputSink output;
    if (!session->render_samples(
            {.first = 5u, .count = spp, .offset = 0u, .total = 8u}, output) || output.cancelled()) {
      return false;
    }
    if (!psycles::test_support::compare_subpath_output(
            output, settings, spp, label, schedule, capacity, change_depth, reference)) {
      return false;
    }
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  Context context{argv[0]};
  const char *backend_env = std::getenv("PSYCLES_TEST_BACKEND");
  const std::string backend = (argc > 1 && argv[1][0] != '\0')
                                  ? std::string{argv[1]}
                                  : (backend_env ? std::string{backend_env} : std::string{"cuda"});
  std::cout << "Running bidir/MLT tests on backend: " << backend << "\n";
  Device device = context.create_device(backend);
  if (!device) {
    std::cerr << "Failed to create device for backend " << backend << "\n";
    return 1;
  }

  if (argc > 2 && std::string_view{argv[2]} == "--visibility-rays") {
    return check_visibility_rays(device) ? 0 : 42;
  }
  if (argc > 2 && std::string_view{argv[2]} == "--chain-commit") {
    return check_chain_commit(device) ? 0 : 43;
  }
  if (argc > 2 && std::string_view{argv[2]} == "--veach-selection") {
    return check_veach_selection(device) ? 0 : 44;
  }
  if (argc > 2 && std::string_view{argv[2]} == "--stream-dimensions") {
    return check_stream_dimensions(device) ? 0 : 41;
  }

  if (argc > 2 && std::string{argv[2]} == "--independent-samples") {
    // Exclude splats, which couple the window to emitters outside it.
    return psycles::test_support::check_seeded_samples(
        device, make_cornell_box(false), {.plugin_name = "bdpt", .bdpt_debug_s = 1, .bdpt_debug_t = 2}) ? 0 : 40;
  }

  // Shared registry coverage, including the photon integrator.
  const auto names = b::IntegratorRegistry::instance().registered_names();
  for (const std::string_view expected :
       {"path", "direct_lighting", "debug_albedo", "debug_normal", "debug_ao", "sppm",
        "bdpt", "pssmlt", "mmlt", "veach_mlt"}) {
    if (std::find(names.begin(), names.end(), expected) == names.end()) {
      std::cerr << "Missing registered integrator: " << expected << "\n";
      return 2;
    }
  }
  std::cout << "[PASS] Test 1: Expected camera and bidirectional integrators registered\n";

  const bool is_cpu = (backend == "fallback");
  const std::uint32_t W = is_cpu ? 24u : 48u;
  const std::uint32_t H = is_cpu ? 24u : 48u;
  const std::uint32_t ref_spp = is_cpu ? 64u : 256u;
  const std::uint32_t test_spp = is_cpu ? 24u : 64u;
  const std::uint32_t boot_n = is_cpu ? 2048u : 16384u;

  b::Engine compiler_backend{
      Device{device.impl_shared()},
      {.next_event_estimation = true, .scheduler = b::PathScheduler::megakernel}};

  const std::string_view test = argc > 2 ? argv[2] : "";
  if (test == "sample_limits") {
    return check_sample_limits(device, compiler_backend,
        is_cpu ? b::PathScheduler::megakernel : b::PathScheduler::wavefront_staged) ? 0 : 43;
  }
  if (test == "light_path") {
    return check_light_path(device, compiler_backend,
        is_cpu ? b::PathScheduler::megakernel : b::PathScheduler::wavefront_staged) ? 0 : 42;
  }
  if (test == "veach_proposals") {
    for (bool glass : {false, true}) {
      const auto compiled = compiler_backend.compile_scene(make_cornell_box(glass));
      if (!compiled.ok() || !check_subpaths(
              device, *compiled.scene, glass ? 113u : 42u, {3u, 2u, 21u, 17u},
              "veach_mlt", "Veach full-path proposals", 6u, true)) {
        return 35;
      }
    }
    return 0;
  }
  if (test == "subpaths" || test == "pssmlt_subpaths" ||
      test == "mmlt_subpaths" || test == "veach_mlt_subpaths") {
    const std::string_view plugin = test == "subpaths" ? "bdpt" :
                      test == "pssmlt_subpaths" ? "pssmlt" :
                      test == "mmlt_subpaths" ? "mmlt" : "veach_mlt";
    const auto label = test == "subpaths" ? "BDPT" :
                       test == "pssmlt_subpaths" ? "PSSMLT" :
                       test == "mmlt_subpaths" ? "MMLT" : "Veach MLT";
    if (test == "pssmlt_subpaths" && !check_frame_reservation(device)) {
      std::cerr << "Initial Coro reservation disagrees with session capacity\n";
      return 34;
    }
    if (!check_veach_storage(device) ||
        !check_mlt_storage<b::detail::pssmlt::Storage>(device, "pssmlt") ||
        !check_mlt_storage<b::detail::mmlt::Storage>(device, "mmlt")) {
      std::cerr << "MLT storage plan differs from actual allocations\n";
      return 33;
    }
    std::cout << "[PASS] MLT chain growth, bootstrap and vertex storage\n";
    if (!check_bdpt_storage(device)) {
      std::cerr << "BDPT storage plan differs from actual allocations\n";
      return 31;
    }
    for (bool glass : {false, true}) {
      const auto compiled = compiler_backend.compile_scene(make_cornell_box(glass));
      if (!compiled.ok() || !check_subpaths(
              device, *compiled.scene, glass ? 113u : 42u,
              glass ? c::PixelWindow{4u, 3u, 19u, 13u} : c::PixelWindow{0u, 0u, 27u, 21u}, plugin, label)) {
        return 32;
      }
      if (!glass && plugin == "veach_mlt" &&
          !check_subpaths(device, *compiled.scene, 93u, {1u, 2u, 23u, 15u}, plugin,
                          "Veach direct only", 0u)) {
        return 34;
      }
    }
    return 0;
  }

  // Test 2: Cornell box unbiasedness
  {
    const auto scene = make_cornell_box(false);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) {
      for (const auto &d : compiled.diagnostics) {
        std::cerr << d.message << '\n';
      }
      std::cerr << "Failed to compile Cornell box scene\n";
      return 3;
    }

    std::vector<float> ref_px, bdpt_px, pss_px, mmlt_px, veach_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 5u, ref_px)) {
      std::cerr << "path failed\n";
      return 4;
    }
    const double ref_l = lum(mean_rgb(ref_px));
    const double ref_low = lum(mean_rgb_region(ref_px, W, H, H / 3u, H, 0u, W));
    std::cout << "  path mean lum = " << ref_l << " (lower = " << ref_low << ")\n";

    auto check = [&](const char *label, const c::IntegratorConfig &cfg, std::vector<float> &out, double tol) -> bool {
      if (!render_with(kTestScheduler, device, *compiled.scene, cfg, W, H, test_spp, 5u, out)) {
        std::cerr << label << " render failed\n";
        return false;
      }
      const auto mr = mean_rgb(out);
      const double ml = lum(mr);
      const double mlow = lum(mean_rgb_region(out, W, H, H / 3u, H, 0u, W));
      const double err = rel_err(ml, ref_l);
      const double err_low = rel_err(mlow, ref_low);
      std::cout << "  " << label << " mean lum = " << ml << " (rel err = " << (err * 100.0)
                << "%), lower = " << mlow << " (rel err = " << (err_low * 100.0) << "%)\n";
      if (err > tol || err_low > tol) {
        std::cerr << label << " exceeded tolerance " << (tol * 100.0) << "%\n";
        return false;
      }
      return true;
    };

    const double tol = is_cpu ? 0.20 : 0.12;
    bool all_ok = true;
    all_ok &= check("bdpt", {.plugin_name = "bdpt"}, bdpt_px, tol);
    all_ok &= check("pssmlt", {.plugin_name = "pssmlt", .mlt_bootstrap_samples = boot_n}, pss_px, tol);
    all_ok &= check("mmlt", {.plugin_name = "mmlt", .mlt_bootstrap_samples = boot_n}, mmlt_px, tol);
    all_ok &= check("veach_mlt", {.plugin_name = "veach_mlt", .mlt_bootstrap_samples = boot_n}, veach_px, tol);
    if (!all_ok) return 5;
    std::cout << "[PASS] Test 2: Cornell box unbiasedness\n";
  }

  // Test 3: Optional visual comparison render on caustic glass sphere Cornell box
  const char *dump_dir = std::getenv("PSYCLES_BIDIR_DUMP_DIR");
  const bool do_dump = dump_dir && dump_dir[0] != '\0';
  const std::uint32_t cW = do_dump ? 256u : W;
  const std::uint32_t cH = do_dump ? 256u : H;
  const std::uint32_t c_ref_spp = do_dump ? 128u : ref_spp;
  const std::uint32_t c_test_spp = do_dump ? 64u : test_spp;
  const std::uint32_t c_boot = do_dump ? 32768u : boot_n;
  {
    const auto caustic_scene = make_cornell_box(true);
    const auto compiled = compiler_backend.compile_scene(caustic_scene);
    if (!compiled.ok()) {
      for (const auto &d : compiled.diagnostics) {
        std::cerr << d.message << '\n';
      }
      std::cerr << "Failed to compile caustic scene\n";
      return 9;
    }

    std::vector<float> ref_px, bdpt_px, pss_px, mmlt_px, veach_px;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "path"}, cW, cH, c_ref_spp, 6u, ref_px)) return 10;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "bdpt"}, cW, cH, c_test_spp, 6u, bdpt_px)) return 11;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "pssmlt", .mlt_bootstrap_samples = c_boot}, cW, cH, c_test_spp, 6u, pss_px)) return 12;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "mmlt", .mlt_bootstrap_samples = c_boot}, cW, cH, c_test_spp, 6u, mmlt_px)) return 13;
    if (!render_with(kTestScheduler, device, *compiled.scene, {.plugin_name = "veach_mlt", .mlt_bootstrap_samples = c_boot, .veach_manifold_prob = 0.25f}, cW, cH, c_test_spp, 6u, veach_px)) return 14;

    const double ref_l = lum(mean_rgb(ref_px));
    const double ref_low = lum(mean_rgb_region(ref_px, cW, cH, cH / 3u, cH, 0u, cW));
    std::cout << "  caustic path = " << ref_l
              << " bdpt = " << lum(mean_rgb(bdpt_px))
              << " pssmlt = " << lum(mean_rgb(pss_px))
              << " mmlt = " << lum(mean_rgb(mmlt_px))
              << " veach_mlt = " << lum(mean_rgb(veach_px)) << "\n";
    std::cout << "  caustic lower path = " << ref_low
              << " bdpt = " << lum(mean_rgb_region(bdpt_px, cW, cH, cH / 3u, cH, 0u, cW))
              << " pssmlt = " << lum(mean_rgb_region(pss_px, cW, cH, cH / 3u, cH, 0u, cW))
              << " mmlt = " << lum(mean_rgb_region(mmlt_px, cW, cH, cH / 3u, cH, 0u, cW))
              << " veach_mlt = " << lum(mean_rgb_region(veach_px, cW, cH, cH / 3u, cH, 0u, cW)) << "\n";

    if (do_dump) {
      const std::string dir{dump_dir};
      write_ppm(dir + "/cmp_path.ppm", ref_px, cW, cH);
      write_ppm(dir + "/cmp_bdpt.ppm", bdpt_px, cW, cH);
      write_ppm(dir + "/cmp_pssmlt.ppm", pss_px, cW, cH);
      write_ppm(dir + "/cmp_mmlt.ppm", mmlt_px, cW, cH);
      write_ppm(dir + "/cmp_veach_mlt.ppm", veach_px, cW, cH);
      std::cout << "  Wrote comparison PPMs to " << dir << "\n";
    }
    const double tol = is_cpu ? 0.35 : 0.20;
    if (rel_err(lum(mean_rgb(bdpt_px)), ref_l) > tol) return 15;
    if (rel_err(lum(mean_rgb(mmlt_px)), ref_l) > tol) return 16;
    if (rel_err(lum(mean_rgb(veach_px)), ref_l) > tol) return 17;
    if (rel_err(lum(mean_rgb_region(bdpt_px, cW, cH, cH / 3u, cH, 0u, cW)), ref_low) > tol) return 18;
    if (rel_err(lum(mean_rgb_region(mmlt_px, cW, cH, cH / 3u, cH, 0u, cW)), ref_low) > tol) return 19;
    if (rel_err(lum(mean_rgb_region(veach_px, cW, cH, cH / 3u, cH, 0u, cW)), ref_low) > tol) return 20;
    std::cout << "[PASS] Test 3: Glass caustic sphere + Veach manifold exploration\n";
  }

  return 0;
}
