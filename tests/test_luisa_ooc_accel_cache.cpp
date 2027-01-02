/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <luisa/runtime/rhi/device_memory_info.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/platform/device_execution.h>
#include <psycles/core/device/lookup3.h>
#include <psycles/render/schedule/renderer.h>

#include "../src/render/schedule/memory/ooc/partition_heat.h"
#include "../src/render/schedule/memory/ooc/partition_page_budget.h"
#include "../src/render/schedule/memory/ooc/accel_cache.h"
#include "../src/render/schedule/memory/ooc/instance_partition_cache.h"
#include "../src/render/schedule/memory/ooc/partition_proxy_bvh.h"
#include "../src/render/world/compiled_scene.h"
#include "psycles_kernel_bench_support.h"

#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
using namespace luisa::compute;

void require(bool cond, std::string_view msg) {
  if (!cond) {
    throw std::runtime_error{std::string{msg}};
  }
}

void test_partition_candidate(Device &device) {
  using namespace luisa::compute::coro;
  using namespace psycles::render::detail;
  constexpr unsigned count = 39u;
  Coroutine<void(Buffer<luisa::uint>)> paths = [](BufferUInt result) {
    const UInt id = dispatch_x();
    UInt step = 0u;
    $while(step < 2u) {
      $suspend("intersect_partitions");
      Var<CommittedHit> full;
      Var<CommittedHit> compact;
      full->inst = 41u;
      full->prim = 42u;
      full->bary = make_float2(0.0f);
      full->hit_type = static_cast<unsigned>(luisa::compute::HitType::Surface);
      full->committed_ray_t = 10.0f;
      compact = full;
      PartitionHitPayload winner{};
      PartitionCandidate candidate{.distance = 2.5f};
      const Bool use_part = ((id + step) & 1u) != 0u;
      candidate.found = use_part;
      candidate.template_instance = 15u;
      candidate.placement = 0x01000002u + id;
      candidate.primitive = 7u;
      candidate.bary = make_float2(0.25f, 0.5f);
      candidate.payload.global_part_id = 70u + id;
      candidate.payload.o2w_r1 = make_float4(0.0f, 1.0f, 0.0f, -2.0f);
      candidate.commit_template(full, winner);
      candidate.commit_placement(compact);
      $suspend("read_partition_hit");
      Bool ok = (full->prim == compact->prim) &
                (full->committed_ray_t == compact->committed_ray_t);
      $if(use_part) {
        ok = ok & (full->inst == 15u) & (full->prim == 7u) &
             (compact->inst == (ooc_part_source_object_bit | (0x01000002u + id))) &
             (full->committed_ray_t == 2.5f) &
             (full->bary.x == 0.25f) & (compact->bary.y == 0.5f) &
             (winner.global_part_id == 70u + id) & (winner.o2w_r1.w == -2.0f);
      }
      $else {
        ok = ok & (full->inst == 41u) & (compact->inst == 41u) &
             (full->prim == 42u) & (full->committed_ray_t == 10.0f) &
             !winner.is_partitioned() & (winner.o2w_r0.x == 1.0f) &
             (winner.o2w_r1.y == 1.0f) & (winner.o2w_r1.w == 0.0f) &
             (winner.o2w_r2.z == 1.0f);
      };
      result.write(id * 2u + step, select(0u, id * 2u + step + 1u, ok));
      step += 1u;
    };
  };
  WavefrontCoroScheduler scheduler{
      device, paths, WavefrontCoroSchedulerConfig{.thread_count = 16u, .execution_block_size = 32u}};
  auto stream = device.create_stream();
  std::array<unsigned, 2u * count> values{};
  auto buffer = device.create_buffer<unsigned>(values.size());
  stream << buffer.copy_from(luisa::span{values}) << synchronize();
  stream << scheduler(buffer).dispatch(count)
         << buffer.copy_to(luisa::span{values}) << synchronize();
  for (unsigned i = 0u; i < values.size(); ++i) {
    require(values[i] == i + 1u, "Partition query lost a hit or reused the previous placement");
  }
}

void test_partition_random(Device &device) {
  // The placement id seeds word c instead of a. ID 0 alone would hide a
  // regression. Pin the old mapping independently of the shared implementation.
  constexpr std::array ids{0u, 1u, 17u, 0xfffffffeu};
  constexpr std::array expected{0x9519dc65u, 0xff7ae191u, 0x39d4a56eu, 0x41862be0u};
  Kernel1D probe = [](BufferUInt out, UInt index, UInt id) noexcept {
    out.write(index, as<unsigned>(b::detail::partition_object_random(id)));
    $if(index == 1u) {
      out.write(4u, psycles::core::device::lookup3::hash(id));
      out.write(5u, psycles::core::device::lookup3::hash(id, 0x80000001u));
      out.write(6u, psycles::core::device::lookup3::hash(id, 0x80000001u, 17u));
      out.write(7u, psycles::core::device::lookup3::hash(id, 0x80000001u, 17u, 0xfffffffeu));
    };
  };
  auto shader = device.compile(probe);
  std::array<unsigned, 8u> result{};
  auto buffer = device.create_buffer<unsigned>(result.size());
  auto stream = device.create_stream();
  for (unsigned i = 0u; i < ids.size(); ++i) {
    stream << shader(buffer, i, ids[i]).dispatch(1u);
  }
  stream << buffer.copy_to(luisa::span{result}) << synchronize();
  for (unsigned i = 0u; i < ids.size(); ++i) {
    const auto value = static_cast<float>(expected[i]) * 0x1p-32f;
    require(result[i] == std::bit_cast<unsigned>(value),
            "Object Random changed for a partitioned placement");
  }
  require(result[4] == 0x4ad7c6a0u && result[5] == 0x4dba657fu &&
              result[6] == 0x4536fa51u && result[7] == 0x01beb77eu,
          "Device noise or path seed mapping changed");
}

void test_device_queries() {
  using Execution = luisa::compute::DeviceExecutionInfo;
  using Model = Execution::Model;
  using Memory = luisa::compute::DeviceMemoryInfo;
  constexpr Execution properties{.model = Model::GPU,
                                 .independent_procedural_bounds = true,
                                 .instance_update_stride = 64u,
                                 .driver_pipeline_optimization = true,
                                 .timeline_active = true,
                                 .batch_copy_cmd = true};
  const auto decoded = Execution::decode(properties.encode());
  require(decoded && decoded->encode() == properties.encode(), "Execution properties must round-trip");
  const auto forward = Execution::decode("future=18446744073709551615 model=2");
  require(forward && forward->model == Model::VECTOR_CPU && !forward->independent_procedural_bounds &&
              !forward->timeline_active && !forward->batch_copy_cmd && !forward->instance_update_stride,
          "Absent capabilities must default to unsupported");
  for (auto invalid : {"", "instance_update_stride=1", "model=2 model=1", "model=4", "model=-1",
                       "model=3 timeline_active=0 timeline_active=1", "model=3 independent_procedural_bounds=2",
                       "model=0 instance_update_stride=4294967296", "model=3 batch_copy_cmd="}) {
    require(!Execution::decode(invalid), "Invalid execution reply accepted");
  }
  constexpr psycles::platform::ExecutionPolicy scalar{{.model = Model::SCALAR_CPU}, 1u};
  constexpr psycles::platform::ExecutionPolicy narrow{{.model = Model::VECTOR_CPU}, 1u};
  constexpr psycles::platform::ExecutionPolicy wide{{.model = Model::VECTOR_CPU}, 8u};
  constexpr psycles::platform::ExecutionPolicy gpu{properties, 32u};
  static_assert(scalar.is_cpu() && !scalar.is_wide_cpu() && !narrow.is_wide_cpu() && wide.is_wide_cpu());
  static_assert(!gpu.is_cpu() && gpu.is_gpu() && gpu.can_release_procedural_bounds());
  static_assert(!psycles::platform::ExecutionPolicy{}.can_release_procedural_bounds());
  const auto memory = Memory::decode("total_bytes=4294967296 free_bytes=0 future=1");
  const auto roundtrip = memory ? Memory::decode(memory->encode()) : std::nullopt;
  require(roundtrip && roundtrip->free_bytes == 0u && !roundtrip->local_budget_bytes &&
              roundtrip->total_bytes == 4294967296ull,
          "Memory protocol must preserve missing fields, zero and 64-bit byte counts");
  for (auto invalid : {"", "free_bytes=0 free_bytes=1", "total_bytes=18446744073709551616",
                       "free_bytes=1 total_bytes=0", "blas_allocation_alignment_bytes=3"}) {
    require(!Memory::decode(invalid), "Invalid memory reply accepted");
  }
}

void test_partition_proxy_bvh() {
  using b::detail::build_partition_proxy_bvh;
  constexpr auto invalid = std::numeric_limits<std::uint32_t>::max();
  require(build_partition_proxy_bvh({}).empty(), "empty proxy");
  std::vector<AABB> boxes{{{-1, -2, 0}, {1, 2, 0}}};
  require(build_partition_proxy_bvh(boxes).size() == 2u, "singleton proxy");
  boxes.push_back(boxes.front());
  for (auto k = 0; k < 36; ++k) {
    const float x = std::ldexp(1.f, k);
    boxes.push_back({{x, -1, -1}, {x + 1, 1, 1}});
  }
  const auto rows = build_partition_proxy_bvh(boxes);
  require(rows.size() == 4u * boxes.size() - 2u, "incomplete proxy");
  const auto read = [](luisa::uint4 a) {
    return std::array{std::bit_cast<float>(a.x), std::bit_cast<float>(a.y),
                      std::bit_cast<float>(a.z)};
  };
  for (const auto y : {0.f, 1.f, -2.f, 2.00001f}) {
    // A ray from (-2,y,0) parallel to and tangent to multiple box faces.
    std::vector<unsigned> hits(boxes.size());
    for (auto i = 0u; i < rows.size() / 2u;) {
      const auto lo = read(rows[i * 2u]), hi = read(rows[i * 2u + 1u]);
      const auto escape = rows[i * 2u].w, page = rows[i * 2u + 1u].w;
      require(i < escape && escape <= rows.size() / 2u, "bad proxy escape");
      if (y < lo[1] || y > hi[1]) {
        i = escape;
        continue;
      }
      if (page != invalid) {
        require(escape == i + 1u && page < boxes.size() && lo == boxes[page].packed_min &&
                    hi == boxes[page].packed_max, "invalid proxy leaf");
        ++hits[page];
      }
      ++i;
    }
    for (std::size_t p = 0; p < boxes.size(); ++p) {
      require(hits[p] == (boxes[p].packed_min[1] <= y && y <= boxes[p].packed_max[1]),
              "proxy changed page coverage");
    }
  }
  boxes.front().packed_min[0] = 3.f;
  require(build_partition_proxy_bvh(boxes).empty(), "inverted bounds must fall back");
}

void test_partition_heat() {
  using b::detail::plan_partition_heat;
  using Indices = std::vector<std::uint32_t>;
  // Directory IDs deliberately differ from spatial order. Pages 1 and 3
  // have identical heat per record, and page 6 has no observed queries.
  c::InstancedPartitionSet set;
  set.cells = {{.first_record = 9, .record_count = 4},
               {.first_record = 2, .record_count = 3},
               {.first_record = 14, .record_count = 2},
               {.first_record = 0, .record_count = 2},
               {.first_record = 5, .record_count = 4},
               {.first_record = 13, .record_count = 1},
               {.first_record = 16, .record_count = 3}};
  set.records.resize(19);
  constexpr std::array<std::uint64_t, 7> heat{40, 300, 8, 200, 500, 8, 0};
  Indices order, starts;
  require(plan_partition_heat(set, 3, 7, heat, order, starts) &&
              order == Indices{4, 3, 5, 1, 0, 2, 6} && starts == Indices{0, 7, 14, 19},
          "heat ranking, spatial tie, whole-page fit or balanced cold split failed");
  require(plan_partition_heat(set, 1, 19, heat, order, starts) &&
              order == Indices{3, 1, 4, 0, 5, 2, 6} && starts == Indices{0, 19},
          "single bank changed the original spatial ordering");
  auto large = heat;
  large[2] = 1ull << 63u;
  large[3] = large[2] - 1u;
  require(plan_partition_heat(set, 2, 2, large, order, starts) &&
              !order.empty() && order.front() == 2u,
          "64-bit heat comparison overflowed or rounded distinct densities to a tie");

  for (std::uint32_t banks = 2; banks <= set.cells.size(); ++banks) {
    for (std::uint32_t target = 1; target <= set.records.size() + 1; ++target) {
      require(plan_partition_heat(set, banks, target, heat, order, starts) &&
                  starts.size() == banks + 1 && starts.front() == 0 && starts[1] <= target &&
                  starts.back() == set.records.size() && order.size() == set.cells.size(),
              "feasible heat layout failed or exceeded its budget");
      std::vector<bool> seen(set.cells.size());
      std::size_t cursor = 0;
      std::uint32_t offset = 0, previous_end = 0;
      for (std::uint32_t bank = 0; bank < banks; ++bank) {
        require(starts[bank] < starts[bank + 1] &&
                    starts[bank + 1] - starts[bank] <= (1u << 22u),
                "empty or oversized bank");
        while (offset < starts[bank + 1]) {
          require(cursor < order.size(), "page order ended before the bank boundary");
          const auto page = order[cursor++];
          require(page < seen.size() && !seen[page], "invalid or repeated page");
          seen[page] = true;
          const auto &cell = set.cells[page];
          if (bank) {
            require(cell.first_record >= previous_end, "cold pages lost spatial order");
            previous_end = cell.first_record + cell.record_count;
          }
          offset += cell.record_count;
        }
        require(offset == starts[bank + 1], "bank boundary split a page");
      }
      require(cursor == set.cells.size(), "heat layout omitted a page");
    }
  }

  const auto saved_order = order, saved_starts = starts;
  const auto reject = [&](const c::InstancedPartitionSet &input, std::uint32_t banks,
                          std::uint64_t target, std::span<const std::uint64_t> counts) {
    require(!plan_partition_heat(input, banks, target, counts, order, starts) &&
                order == saved_order && starts == saved_starts,
            "invalid heat plan accepted or prior layout overwritten");
  };
  reject(set, 0, 7, heat);
  reject(set, 8, 7, heat);
  reject(set, 1, 18, heat);
  reject(set, 3, 0, heat);
  reject(set, 3, 7, {});
  reject(set, 3, 7, std::span{heat}.first(6));
  auto sparse = heat;
  sparse.fill(0);
  reject(set, 3, 7, sparse);
  sparse[4] = 1;
  reject(set, 3, 3, sparse); // The only hot page needs four records.
  require(!plan_partition_heat(set, 3, 7, heat, order, order) && order == saved_order,
          "aliased output buffers corrupted the existing plan");
  auto bad = set;
  bad.cells[1].first_record = 1; // overlap
  reject(bad, 3, 7, heat);
  bad.cells[1].first_record = 3; // gap
  reject(bad, 3, 7, heat);
  bad.cells[1] = set.cells[1];
  bad.cells[6].record_count = 0;
  reject(bad, 3, 7, heat);
  bad.cells[6].record_count = std::numeric_limits<std::uint32_t>::max();
  reject(bad, 3, 7, heat);
  bad.cells[6] = set.cells[6];
  bad.records.pop_back();
  reject(bad, 3, 7, heat);
  bad.records.resize(20);
  reject(bad, 3, 7, heat);
}

struct ScopedTempDir {
  std::filesystem::path path;
  explicit ScopedTempDir(std::filesystem::path p) : path{std::move(p)} {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path, ec);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

[[nodiscard]] c::MaterialDesc make_diffuse_material(
    std::string name, psycles::Vec3f rgb, std::uint32_t shader_index) {
  c::ShaderGraph graph;
  const auto node =
      graph.add_node(psycles::compiler::node_type::diffuse_bsdf, "diff");
  require(graph.set_input(node, "Color", c::SocketValue::color(rgb)) &&
              graph.set_input(node, "Roughness", c::SocketValue::floating(0.0f)),
          "failed to configure diffuse node");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{node, "Closure"});
  return c::MaterialDesc{
      .name = std::move(name),
      .shader = std::move(graph),
      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_index}};
}

[[nodiscard]] c::MaterialDesc make_emission_material(
    std::string name, psycles::Vec3f rgb, float strength,
    std::uint32_t shader_index) {
  c::ShaderGraph graph;
  const auto node =
      graph.add_node(psycles::compiler::node_type::emission, "em");
  require(graph.set_input(node, "Color", c::SocketValue::color(rgb)) &&
              graph.set_input(node, "Strength",
                              c::SocketValue::floating(strength)),
          "failed to configure emission node");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{node, "Closure"});
  return c::MaterialDesc{
      .name = std::move(name),
      .shader = std::move(graph),
      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_index}};
}

[[nodiscard]] c::TriangleMeshDesc make_grid_mesh(
    float cx, float cy, float cz, float half_w, float half_h,
    std::uint32_t nx, std::uint32_t ny, c::MaterialId mat_id,
    float z_wave = 0.0f) {
  c::TriangleMeshDesc mesh;
  mesh.positions.reserve(static_cast<std::size_t>(nx + 1u) * (ny + 1u));
  for (std::uint32_t j = 0u; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny);
    const float y = cy + (v * 2.0f - 1.0f) * half_h;
    for (std::uint32_t i = 0u; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx);
      const float x = cx + (u * 2.0f - 1.0f) * half_w;
      const float z = cz + z_wave * std::sin(u * 6.28318f) * std::cos(v * 6.28318f);
      mesh.positions.push_back({x, y, z});
    }
  }
  mesh.triangles.reserve(static_cast<std::size_t>(nx) * ny * 2u);
  for (std::uint32_t j = 0u; j < ny; ++j) {
    for (std::uint32_t i = 0u; i < nx; ++i) {
      const std::uint32_t v00 = j * (nx + 1u) + i;
      const std::uint32_t v10 = v00 + 1u;
      const std::uint32_t v01 = v00 + (nx + 1u);
      const std::uint32_t v11 = v01 + 1u;
      mesh.triangles.push_back({v00, v10, v11});
      mesh.triangles.push_back({v00, v11, v01});
    }
  }
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots.assign(mesh.triangles.size(), 0u);
  return mesh;
}

void attach_orthographic_camera(c::SceneSnapshot &scene, float z, float scale) {
  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = z;
  scene.cameras.emplace(c::CameraId{1u},
                        c::CameraDesc{.projection = c::CameraProjection::orthographic,
                                      .transform = cam_tfm,
                                      .orthographic_scale = scale});
  scene.active_camera = c::CameraId{1u};
}

[[nodiscard]] c::SceneSnapshot make_tiled_multi_mesh_scene() {
  c::SceneSnapshot scene;
  std::uint32_t shader_idx = 0u;
  scene.materials.emplace(
      c::MaterialId{100u},
      make_emission_material("AreaEmissive", {1.0f, 0.96f, 0.9f}, 18.0f,
                             shader_idx++));

  // Emissive quad above the 3x3 patch grid (slightly tilted away from screen center).
  auto light_mesh = make_grid_mesh(0.0f, 0.0f, 3.0f, 1.5f, 1.5f, 8u, 8u,
                                   c::MaterialId{100u});
  scene.geometries.emplace(c::GeometryId{100u}, std::move(light_mesh));
  scene.instances.emplace(
      c::InstanceId{100u},
      c::InstanceDesc{
          .geometry = c::GeometryId{100u},
          .visibility_mask = c::all_ray_visibility &
                             ~c::visibility_bit(c::RayVisibility::camera),
          .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  const std::array<psycles::Vec3f, 9u> colors{{
      {0.85f, 0.25f, 0.20f},
      {0.20f, 0.80f, 0.25f},
      {0.25f, 0.30f, 0.90f},
      {0.90f, 0.80f, 0.20f},
      {0.85f, 0.25f, 0.80f},
      {0.20f, 0.85f, 0.85f},
      {0.90f, 0.50f, 0.20f},
      {0.55f, 0.85f, 0.35f},
      {0.75f, 0.75f, 0.80f},
  }};
  std::uint32_t obj_idx = 1u;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      const std::uint32_t id = static_cast<std::uint32_t>(row * 3 + col + 1);
      scene.materials.emplace(
          c::MaterialId{id},
          make_diffuse_material("TileMat_" + std::to_string(id),
                                colors[id - 1u], shader_idx++));
      const float cx = (static_cast<float>(col) - 1.0f) * 1.25f;
      const float cy = (static_cast<float>(row) - 1.0f) * 1.25f;
      scene.geometries.emplace(
          c::GeometryId{id},
          make_grid_mesh(cx, cy, 0.0f, 0.58f, 0.58f, 40u, 40u,
                         c::MaterialId{id}, 0.04f));
      scene.instances.emplace(
          c::InstanceId{id},
          c::InstanceDesc{
              .geometry = c::GeometryId{id},
              .source_metadata =
                  c::InstanceSourceMetadata{.object_index = obj_idx++}});
    }
  }
  attach_orthographic_camera(scene, 5.0f, 4.0f);
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_offscreen_shadow_blocker_scene() {
  c::SceneSnapshot scene;
  std::uint32_t shader_idx = 0u;
  scene.materials.emplace(
      c::MaterialId{1u},
      make_diffuse_material("FloorMat", {0.85f, 0.85f, 0.85f}, shader_idx++));
  scene.materials.emplace(
      c::MaterialId{2u},
      make_diffuse_material("BlockerMat", {0.1f, 0.1f, 0.1f}, shader_idx++));
  scene.materials.emplace(
      c::MaterialId{3u},
      make_emission_material("SideLightMat", {1.0f, 1.0f, 1.0f}, 36.0f,
                             shader_idx++));

  // Floor fills the camera viewport [-2, 2] x [-2, 2] at z = 0.
  scene.geometries.emplace(
      c::GeometryId{1u},
      make_grid_mesh(0.0f, 0.0f, 0.0f, 2.0f, 2.0f, 24u, 24u,
                     c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{
          .geometry = c::GeometryId{1u},
          .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  // Off-screen blocker outside camera frustum [-2, 2], spanning X in [2.85, 3.55],
  // Y in [-0.55, 0.55], Z in [0.05, 1.45], casting a partial crisp shadow
  // across the center of the floor while leaving |Y| > 1 lit by the side light.
  c::TriangleMeshDesc wall = make_grid_mesh(3.2f, 0.0f, 0.75f, 0.35f, 0.55f,
                                            40u, 40u, c::MaterialId{2u});
  for (auto &p : wall.positions) {
    // Rotate wall vertical along YZ plane at X ~ 3.2 so shadow rays to light at X=6 hit it.
    const float local_x = p.x - 3.2f;
    const float local_z = p.z - 0.75f;
    p.x = 3.2f + local_z;
    p.z = 0.75f + local_x * 2.0f;
  }
  scene.geometries.emplace(c::GeometryId{2u}, std::move(wall));
  scene.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{
          .geometry = c::GeometryId{2u},
          .source_metadata = c::InstanceSourceMetadata{.object_index = 1u}});

  // Off-screen emissive panel at X = 6.0, Z = 1.4 (facing towards -X).
  c::TriangleMeshDesc side_light =
      make_grid_mesh(6.0f, 0.0f, 1.4f, 0.4f, 1.2f, 4u, 4u, c::MaterialId{3u});
  for (auto &p : side_light.positions) {
    const float local_x = p.x - 6.0f;
    const float local_z = p.z - 1.4f;
    p.x = 6.0f + local_z;
    p.z = 1.4f + local_x;
  }
  scene.geometries.emplace(c::GeometryId{3u}, std::move(side_light));
  scene.instances.emplace(
      c::InstanceId{3u},
      c::InstanceDesc{
          .geometry = c::GeometryId{3u},
          .visibility_mask = c::all_ray_visibility &
                             ~c::visibility_bit(c::RayVisibility::camera),
          .source_metadata = c::InstanceSourceMetadata{.object_index = 2u}});

  attach_orthographic_camera(scene, 5.0f, 4.0f);
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_overlapping_aabb_scene() {
  c::SceneSnapshot scene;
  std::uint32_t shader_idx = 0u;
  scene.materials.emplace(
      c::MaterialId{10u},
      make_emission_material("EnvLight", {1.0f, 1.0f, 1.0f}, 14.0f,
                             shader_idx++));
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_grid_mesh(0.0f, 0.0f, 3.0f, 2.0f, 2.0f, 6u, 6u,
                     c::MaterialId{10u}));
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .visibility_mask = c::all_ray_visibility &
                             ~c::visibility_bit(c::RayVisibility::camera),
          .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  // Three overlapping meshes occupying the exact same screen footprint [-1.5, 1.5]^2
  // so rays traversing through the topmost perforated/slotted heights hit multiple AABBs.
  const std::array<psycles::Vec3f, 3u> colors{{
      {0.9f, 0.2f, 0.2f},
      {0.2f, 0.9f, 0.2f},
      {0.2f, 0.2f, 0.9f},
  }};
  for (std::uint32_t i = 0u; i < 3u; ++i) {
    scene.materials.emplace(
        c::MaterialId{i + 1u},
        make_diffuse_material("OverlapMat_" + std::to_string(i), colors[i],
                              shader_idx++));
    scene.geometries.emplace(
        c::GeometryId{i + 1u},
        make_grid_mesh(0.0f, 0.0f, 0.15f * static_cast<float>(i), 1.5f, 1.5f,
                       48u, 48u, c::MaterialId{i + 1u}, 0.22f));
    scene.instances.emplace(
        c::InstanceId{i + 1u},
        c::InstanceDesc{
            .geometry = c::GeometryId{i + 1u},
            .source_metadata =
                c::InstanceSourceMetadata{.object_index = i + 1u}});
  }
  attach_orthographic_camera(scene, 5.0f, 3.5f);
  return scene;
}

// Orthographic rays see only the floor. Its shadow rays to the +Z distant
// light cross six tinted sheets, three sheets, or six real holes. All sheet
// BLASes have overlapping bounds because each includes an off-screen triangle.
[[nodiscard]] c::SceneSnapshot make_layered_shadow_scene() {
  c::SceneSnapshot scene;
  const c::MaterialId white{1u};
  const c::MaterialId tint{2u};
  scene.materials.emplace(white, make_diffuse_material("White receiver", {1, 1, 1}, 0u));
  c::ShaderGraph graph;
  const auto transparent = graph.add_node(psycles::compiler::node_type::transparent_bsdf, "Tint");
  require(graph.set_input(transparent, "Color", c::SocketValue::color({0.9f, 0.8f, 0.7f})),
          "failed to set transparent shadow tint");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{transparent, "Closure"});
  scene.materials.emplace(tint, c::MaterialDesc{.name = "Tinted shadow sheet", .shader = std::move(graph),
      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  const auto add = [&](std::uint32_t id, c::TriangleMeshDesc mesh, std::uint32_t visibility) {
    scene.geometries.emplace(c::GeometryId{id}, std::move(mesh));
    scene.instances.emplace(c::InstanceId{id}, c::InstanceDesc{.geometry = c::GeometryId{id},
        .visibility_mask = visibility, .source_metadata = c::InstanceSourceMetadata{.object_index = id - 1u}});
  };
  add(1u, make_grid_mesh(0, 0, 0, 2.1f, 2.1f, 2u, 2u, white), c::all_ray_visibility);
  const auto shadow = c::visibility_bit(c::RayVisibility::shadow);
  for (std::uint32_t layer = 0u; layer < 6u; ++layer) {
    const float z = 0.35f + 0.20f * layer;
    const std::uint32_t subdivisions = layer < 4u ? 32u : 8u;
    auto mesh = make_grid_mesh(0, 0, z, 2.0f, 2.0f, subdivisions, subdivisions, tint);
    std::erase_if(mesh.triangles, [&](const auto &tri) {
      const auto &corner = mesh.positions[tri[0]];
      return corner.x >= 1.0f || ((layer & 1u) && corner.y >= 0.5f);
    });
    const auto end = static_cast<std::uint32_t>(mesh.positions.size());
    // All bounds overlap initially. After shading four hits, advancing the
    // exact ray interval past the fourth sheet also clears its proxy bounds.
    mesh.positions.insert(mesh.positions.end(), {{3, 3, 0.1f}, {3.5f, 3, z}, {3, 3.5f, z}});
    mesh.triangles.push_back({end, end + 1u, end + 2u});
    mesh.triangle_material_slots.assign(mesh.triangles.size(), 0u);
    add(layer + 2u, std::move(mesh), shadow);
  }
  add(8u, make_grid_mesh(-0.875f, 0, 1.7f, 1.125f, 2.0f, 2u, 2u, white), shadow);
  scene.lights.emplace(c::LightId{1u}, c::LightDesc{.name = "Distant white", .type = c::LightType::distant,
      .color = {1, 1, 1}, .power = 3.0f, .source_metadata = c::LightSourceMetadata{.shader_index = 2u, .object_index = 8u}});
  attach_orthographic_camera(scene, 5.0f, 4.0f);
  return scene;
}

struct RenderOutcome {
  std::vector<float> pixels;
  b::detail::OocAccelCacheStats stats{};
  bool has_ooc{false};
};

[[nodiscard]] RenderOutcome run_render(
    Device &device, const c::SceneSnapshot &scene,
    b::PathScheduler scheduler,
    const b::OocAccelCacheOptions &ooc_opts, std::uint32_t size = 32u,
    std::uint32_t spp = 8u, std::uint32_t max_bounces = 2u,
    std::uint32_t diffuse_bounces = 1u, std::uint32_t frame_capacity = 4096u) {
  b::EngineConfig opts{
      .next_event_estimation = true,
      .scheduler = scheduler,
      .wavefront_frame_capacity = frame_capacity,
      .ooc_accel_cache = ooc_opts};
  b::Engine backend{Device{device.impl_shared()}, std::move(opts)};
  auto compilation = backend.compile_scene(scene);
  if (!compilation.ok()) {
    std::string msg = "compile_scene failed:";
    for (const auto &d : compilation.diagnostics) {
      msg += " " + d.message;
    }
    throw std::runtime_error{msg};
  }

  c::RenderSettings settings{
      .full_extent = {size, size},
      .seed = 42u,
      .pixel_filter = c::PixelFilter::box,
      .filter_width = 1.0f};
  settings.integrator.spectrum.plugin_name = "srgb";
  settings.integrator.spectrum = {.plugin_name = "srgb"};
  settings.integrator.caustics_solver.clear();
  settings.integrator.max_bounces = max_bounces;
  settings.integrator.diffuse_bounces = diffuse_bounces;
  settings.integrator.direct_light_sampling =
      c::DirectLightSampling::multiple_importance_sampling;
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

  auto session = backend.create_session(*compilation.scene, settings);
  require(session != nullptr, "create_session failed");

  psycles::io::MemoryOutputSink sink;
  require(session->render_samples(
              {.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
          "render_samples failed");

  const auto *img = sink.find(c::PassKind::combined);
  require(img != nullptr && img->pixels.size() == size * size * 4u,
          "combined image mismatch");

  RenderOutcome out;
  out.pixels = img->pixels;
  const auto *native =
      dynamic_cast<const b::detail::DeviceScene *>(compilation.scene.get());
  if (native != nullptr && native->data()->ooc_accel_cache != nullptr) {
    out.has_ooc = true;
    out.stats = native->data()->ooc_accel_cache->stats();
  }
  return out;
}

[[nodiscard]] double compute_rgb_rmse(const std::vector<float> &a,
                                      const std::vector<float> &b_px,
                                      double &out_max_abs,
                                      double &out_mean_lum) {
  require(a.size() == b_px.size() && (a.size() % 4u) == 0u,
          "pixel buffer size mismatch");
  double sq_sum = 0.0;
  double lum_sum = 0.0;
  out_max_abs = 0.0;
  const std::size_t n = a.size() / 4u;
  for (std::size_t i = 0u; i < n; ++i) {
    for (std::size_t c_idx = 0u; c_idx < 3u; ++c_idx) {
      const double va = a[i * 4u + c_idx];
      const double vb = b_px[i * 4u + c_idx];
      require(std::isfinite(va) && std::isfinite(vb),
              "non-finite rendered pixel");
      const double d = std::abs(va - vb);
      out_max_abs = std::max(out_max_abs, d);
      sq_sum += d * d;
      lum_sum += va;
    }
  }
  out_mean_lum = lum_sum / static_cast<double>(n * 3u);
  return std::sqrt(sq_sum / static_cast<double>(n * 3u));
}

void verify_parity(std::string_view label, const RenderOutcome &ref,
                   const RenderOutcome &got, bool is_cpu_embree) {
  double max_abs = 0.0;
  double mean_lum = 0.0;
  const double rmse = compute_rgb_rmse(ref.pixels, got.pixels, max_abs, mean_lum);
  std::size_t diff_pixels = 0u;
  const std::size_t n = ref.pixels.size() / 4u;
  for (std::size_t i = 0u; i < n; ++i) {
    bool differs = false;
    for (std::size_t c_idx = 0u; c_idx < 3u; ++c_idx) {
      if (std::abs(ref.pixels[i * 4u + c_idx] - got.pixels[i * 4u + c_idx]) >
          1e-3f) {
        differs = true;
      }
    }
    if (differs) {
      ++diff_pixels;
    }
  }
  const double max_abs_limit = is_cpu_embree ? 5e-2 : 5e-3;
  std::cout << "  [" << label << "] mean_lum=" << mean_lum
            << " rmse=" << rmse << " max_abs=" << max_abs
            << " diff_px(>1e-3)=" << diff_pixels << std::endl;
  require(mean_lum > 1e-3, std::string{label} + ": rendered image is near black");
  require(rmse < 1e-3 && max_abs < max_abs_limit,
          std::string{label} + ": parity failure (rmse=" +
              std::to_string(rmse) + ", max_abs=" + std::to_string(max_abs) +
              ")");
}

// --- WP2C OOC cache benchmark cases (no exceptions) ---

struct OocBenchFrames {
  // User fields follow the 7 reserved CoroFrameDesc scheduler slots, matching
  // the single-field item/cell bindings in production OOC collect shaders.
  static constexpr size_t item_field = luisa::compute::CoroFrameDesc::reserved_field_count;
  uint32_t n{0u};
  uint32_t total_items{0u};
  std::vector<luisa::uint> host_ids;
  std::vector<luisa::uint> host_indices;
  luisa::compute::coro::CoroFrameStorageLayout layout{};
  Buffer<luisa::uint> frame_u32;
  ByteBuffer frame_bytes;
  Buffer<luisa::uint> indices;
  Buffer<luisa::uint> demand_counts;
  Buffer<luisa::uint> ready_flags;

  OocBenchFrames(Device &device, Stream &stream, uint32_t count, uint32_t items)
      : n{count},
        total_items{items},
        host_ids(count),
        host_indices(count),
        frame_u32{},
        frame_bytes{},
        indices{device.create_buffer<luisa::uint>(count)},
        demand_counts{device.create_buffer<luisa::uint>(items)},
        ready_flags{device.create_buffer<luisa::uint>(count)} {
    luisa::compute::CoroFrameDesc desc;
    desc.add_field("item_id", luisa::compute::Type::of<luisa::uint>());
    layout = luisa::compute::coro::CoroFrameStorageLayout::make_runtime_soa(desc, n);
    std::vector<luisa::uint> host_frames(layout.size_bytes / sizeof(luisa::uint), 0u);
    const size_t base = layout.field_offsets[item_field] +
                        (layout.has_runtime_capacity()
                             ? static_cast<size_t>(n) *
                                   layout.field_capacity_strides[item_field]
                             : 0u);
    for (uint32_t i = 0u; i < n; ++i) {
      const uint32_t idx = ((i & 1u) == 0u) ? (i >> 1u) : (n - 1u - (i >> 1u));
      const uint32_t id = idx % (total_items + 4u);
      host_indices[i] = idx;
      host_ids[idx] = id;
      host_frames[(base + static_cast<size_t>(idx) *
                                    layout.field_strides[item_field]) /
                  sizeof(luisa::uint)] = id;
    }
    frame_u32 = device.create_buffer<luisa::uint>(host_frames.size());
    frame_bytes = device.create_byte_buffer(layout.size_bytes);
    stream << frame_u32.copy_from(luisa::span{host_frames})
           << frame_bytes.copy_from(frame_u32)
           << indices.copy_from(luisa::span{host_indices}) << synchronize();
  }
};

[[nodiscard]] auto make_ooc_collect_shader(
    Device &device, std::string_view name, uint32_t total,
    const luisa::compute::coro::CoroFrameStorageLayout &layout) noexcept {
  // Exact production collect kernel (ooc_accel_cache.cpp / ooc_instance_partition_cache.cpp).
  return psycles_bench::compile_bench_kernel(
      device, name,
      Kernel1D{[total, layout](ByteBufferVar storage, BufferUInt indices,
                               BufferUInt demand_counts, UInt capacity,
                               UInt n) noexcept {
        const auto x = dispatch_x();
        $if(x >= n) { $return(); };
        const auto idx = indices.read(x);
        const auto id = luisa::compute::coro::coro_frame_read_field<luisa::uint>(
            storage, idx, capacity, layout, true, OocBenchFrames::item_field);
        $if(id < total) {
          static_cast<void>(demand_counts.atomic(id).fetch_add(1u));
        };
      }});
}

[[nodiscard]] auto make_ooc_filter_shader(
    Device &device, std::string_view name, uint32_t total,
    const luisa::compute::coro::CoroFrameStorageLayout &layout) noexcept {
  // Exact production filter_ready kernel.
  return psycles_bench::compile_bench_kernel(
      device, name,
      Kernel1D{[total, layout](ByteBufferVar storage, BufferUInt indices,
                               BufferUInt resident_flags, BufferUInt ready_flags,
                               UInt capacity, UInt n) noexcept {
        const auto x = dispatch_x();
        $if(x >= n) { $return(); };
        const auto idx = indices.read(x);
        const auto id = luisa::compute::coro::coro_frame_read_field<luisa::uint>(
            storage, idx, capacity, layout, true, OocBenchFrames::item_field);
        luisa::compute::UInt ready = luisa::compute::def(1u);
        $if(id < total) {
          ready = luisa::compute::select(0u, 1u, resident_flags.read(id) != 0u);
        };
        ready_flags.write(x, ready);
      }});
}

[[nodiscard]] c::SceneSnapshot make_ooc_bench_scene() {
  c::SceneSnapshot scene;
  scene.materials.emplace(
      c::MaterialId{100u},
      make_emission_material("Env", {1.0f, 1.0f, 1.0f}, 10.0f, 0u));
  scene.geometries.emplace(
      c::GeometryId{100u},
      make_grid_mesh(0.0f, 0.0f, 3.0f, 2.0f, 2.0f, 4u, 4u, c::MaterialId{100u}));
  c::InstanceDesc light_inst{};
  light_inst.geometry = c::GeometryId{100u};
  light_inst.visibility_mask =
      c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera);
  light_inst.source_metadata = c::InstanceSourceMetadata{};
  light_inst.source_metadata->object_index = 0u;
  scene.instances.emplace(c::InstanceId{100u}, std::move(light_inst));
  for (uint32_t i = 0u; i < 16u; ++i) {
    const c::MaterialId mat{i + 1u};
    const c::GeometryId geom{i + 1u};
    scene.materials.emplace(
        mat, make_diffuse_material("Overlap_" + std::to_string(i),
                                   {0.5f, 0.6f, 0.7f}, i + 1u));
    scene.geometries.emplace(
        geom, make_grid_mesh(0.0f, 0.0f, 0.05f * static_cast<float>(i),
                             1.5f, 1.5f, 12u, 12u, mat, 0.15f));
    c::InstanceDesc inst{};
    inst.geometry = geom;
    inst.source_metadata = c::InstanceSourceMetadata{};
    inst.source_metadata->object_index = i + 1u;
    scene.instances.emplace(c::InstanceId{i + 1u}, std::move(inst));
  }
  attach_orthographic_camera(scene, 5.0f, 3.5f);

  // Reach 8 placements of instance 1 exclusively through 8 partition cells.
  auto &tpl_inst = scene.instances.at(c::InstanceId{1u});
  tpl_inst.hidden_in_primary_tlas = true;
  auto part = std::make_shared<c::InstancedPartitionSet>();
  part->templates.push_back(
      {.template_instance_id = c::InstanceId{1u}, .geometry = tpl_inst.geometry});
  for (uint32_t cell = 0u; cell < 8u; ++cell) {
    const float x0 = -1.5f + static_cast<float>(cell) * 0.375f;
    part->cells.push_back(
        {.bounds_min = {x0, -1.5f, -0.1f},
         .bounds_max = {x0 + 0.35f, 1.5f, 0.9f},
         .first_record = cell,
         .record_count = 1u});
    c::PartitionedInstanceRecord rec{};
    rec.transform_3x4 = {1, 0, 0, x0, 0, 1, 0, 0, 0, 0, 1, 0};
    rec.template_index = 0u;
    rec.global_id = cell + 1u;
    part->records.push_back(rec);
  }
  scene.partitioned_instances = std::move(part);
  return scene;
}

template<typename CollectShader, typename FilterShader>
void run_ooc_frame_cases(
    Device &device, Stream &stream, const psycles_bench::BenchOptions &opt,
    std::string_view collect_name, std::string_view filter_name,
    OocBenchFrames &fx, const Buffer<luisa::uint> &table,
    const std::vector<luisa::uint> &expected_table,
    CollectShader &collect_shader, FilterShader &filter_shader,
    std::vector<psycles_bench::BenchCaseResult> &results, bool &all_ok) noexcept {
  const uint32_t n = fx.n;
  const uint32_t total = fx.total_items;
  for (const bool is_filter : {false, true}) {
    const std::string_view name = is_filter ? filter_name : collect_name;
    if (!psycles_bench::bench_kernel_selected(opt, name)) { continue; }
    auto dispatch_once = [&]() noexcept {
      if (is_filter) {
        stream << filter_shader(fx.frame_bytes, fx.indices, table, fx.ready_flags, n, n)
                      .dispatch(n);
      } else {
        stream << collect_shader(fx.frame_bytes, fx.indices, fx.demand_counts, n, n)
                      .dispatch(n);
      }
    };
    psycles_bench::BenchCaseResult r;
    r.kernel = std::string{name};
    r.shape = std::to_string(n);
    r.block_size = is_filter ? (filter_shader.block_size().x * filter_shader.block_size().y *
                                filter_shader.block_size().z)
                             : (collect_shader.block_size().x * collect_shader.block_size().y *
                                collect_shader.block_size().z);
    r.dispatch_size = luisa::make_uint3(n, 1u, 1u);
    r.timing = psycles_bench::measure_gpu_kernel(stream, opt, dispatch_once);
    psycles_bench::run_profile_scope(device, stream, opt, name, dispatch_once);
    r.throughput = r.timing.median_ms > 0.0
                       ? static_cast<double>(n) / (r.timing.median_ms * 1.0e3)
                       : 0.0;
    r.unit = "Mitems/s";
    r.cost_model_path = psycles_bench::bench_cost_model_path(device, name);
    if (opt.skip_verify) {
      r.verified = false;
      r.correctness = "PASS";
    } else if (!is_filter) {
      std::vector<luisa::uint> expected(total, 0u);
      for (uint32_t i = 0u; i < n; ++i) {
        const auto id = fx.host_ids[fx.host_indices[i]];
        if (id < total) { ++expected[id]; }
      }
      std::vector<luisa::uint> zero(total, 0u), got(total, 0u);
      stream << fx.demand_counts.copy_from(luisa::span{zero})
             << collect_shader(fx.frame_bytes, fx.indices, fx.demand_counts, n, n)
                    .dispatch(n)
             << fx.demand_counts.copy_to(luisa::span{got}) << synchronize();
      r.verified = (got == expected);
      r.correctness = r.verified ? "PASS" : "FAIL";
    } else {
      std::vector<luisa::uint> expected(n, 0u), got(n, 0u);
      for (uint32_t i = 0u; i < n; ++i) {
        const auto id = fx.host_ids[fx.host_indices[i]];
        expected[i] = (id < total && expected_table[id] == 0u) ? 0u : 1u;
      }
      stream << fx.ready_flags.copy_to(luisa::span{got}) << synchronize();
      r.verified = (got == expected);
      r.correctness = r.verified ? "PASS" : "FAIL";
    }
    if (!r.verified && !opt.skip_verify) {
      all_ok = false;
      LUISA_WARNING("Benchmark verification failed for {}", name);
    }
    results.push_back(std::move(r));
  }
}

[[nodiscard]] psycles_bench::BenchCaseResult run_ooc_clear_case(
    Device &device, Stream &stream, const psycles_bench::BenchOptions &opt,
    bool &all_ok) noexcept {
  constexpr std::string_view name = "ooc_accel_clear_u32";
  const uint32_t count =
      std::clamp(opt.scale != 0u ? opt.scale : 1048576u, 1u, 1u << 26u);
  auto shader = psycles_bench::compile_bench_kernel(
      device, name,
      Kernel1D{[](BufferUInt buf, UInt n) noexcept {
        const auto x = dispatch_x();
        $if(x < n) { buf.write(x, 0u); };
      }});
  constexpr luisa::uint sentinel = 0xffffffffu;
  auto buffer = device.create_buffer<luisa::uint>(static_cast<size_t>(count) + 1027u);
  std::vector<luisa::uint> init(static_cast<size_t>(count) + 1027u, sentinel);
  stream << buffer.copy_from(luisa::span{init}) << synchronize();

  auto dispatch_once = [&]() noexcept {
    stream << shader(buffer, count).dispatch(count);
  };
  psycles_bench::BenchCaseResult r;
  r.kernel = std::string{name};
  r.shape = std::to_string(count);
  r.block_size = shader.block_size().x * shader.block_size().y * shader.block_size().z;
  r.dispatch_size = luisa::make_uint3(count, 1u, 1u);
  r.timing = psycles_bench::measure_gpu_kernel(stream, opt, dispatch_once);
  psycles_bench::run_profile_scope(device, stream, opt, name, dispatch_once);
  r.throughput = r.timing.median_ms > 0.0
                     ? static_cast<double>(count) * sizeof(luisa::uint) / (r.timing.median_ms * 1.0e6)
                     : 0.0;
  r.unit = "GB/s";
  r.cost_model_path = psycles_bench::bench_cost_model_path(device, name);
  if (opt.skip_verify) {
    r.verified = false;
    r.correctness = "PASS";
  } else {
    std::vector<luisa::uint> got(init.size(), 0u);
    stream << buffer.copy_to(luisa::span{got}) << synchronize();
    bool ok = true;
    for (size_t i = 0u; i < got.size(); ++i) {
      if (got[i] != (i < count ? 0u : sentinel)) { ok = false; break; }
    }
    r.verified = ok;
    r.correctness = ok ? "PASS" : "FAIL";
    if (!ok) { all_ok = false; }
  }
  return r;
}

[[nodiscard]] int run_ooc_accel_benchmarks(
    int argc, char **argv, const psycles_bench::BenchOptions &opt) noexcept {
  const std::string_view backend_name{argc > 1 ? argv[1] : "fallback"};
  Context context{argv[0]};
  // Volk uses process-global dispatch tables: enumerate device names before
  // creating a live Vulkan device.
  const auto names = context.backend_device_names(backend_name);
  const std::string device_name =
      names.empty() ? "unknown" : std::string{names.front()};
  Device device = context.create_device(backend_name);
  auto stream = device.create_stream();

  std::vector<psycles_bench::BenchCaseResult> results;
  bool all_ok = true;
  if (psycles_bench::bench_kernel_selected(opt, "ooc_accel_clear_u32")) {
    results.push_back(run_ooc_clear_case(device, stream, opt, all_ok));
  }

  const uint32_t n = std::clamp(opt.scale != 0u ? opt.scale : 262144u, 1u, 1u << 24u);
  const auto scene = make_ooc_bench_scene();
  b::OocAccelCacheOptions ooc_opts{};
  ooc_opts.enabled = true;
  ooc_opts.gpu_budget_bytes = 256ull * 1024ull;
  ooc_opts.storage_mode = b::OocAccelStorageMode::memory;
  ooc_opts.initial_resident_limit = 4u;
  ooc_opts.max_imports_per_step = 2u;
  b::OocInstancePartitionOptions part_opts{};
  part_opts.enabled = true;
  part_opts.max_resident_slots = 4u;

  b::EngineConfig tracer_opts{};
  tracer_opts.scheduler = b::PathScheduler::wavefront_staged;
  tracer_opts.ooc_accel_cache = ooc_opts;
  tracer_opts.ooc_instance_partition = part_opts;
  b::Engine backend{Device{device.impl_shared()}, std::move(tracer_opts)};
  const auto comp = backend.compile_scene(scene);
  const auto *native =
      dynamic_cast<const b::detail::DeviceScene *>(comp.scene.get());
  if (!comp.ok() || native == nullptr || !native->data() ||
      !native->data()->ooc_accel_cache || !native->data()->ooc_instance_partition_cache) {
    std::cerr << "OOC benchmark scene compilation failed\n";
    return 1;
  }
  auto &ooc = *native->data()->ooc_accel_cache;
  auto &part = *native->data()->ooc_instance_partition_cache;
  const uint32_t total_geoms = static_cast<uint32_t>(ooc.stats().total_geometries);
  const uint32_t total_cells = part.cell_count();
  if (total_geoms == 0u || total_cells < 5u) {
    std::cerr << "OOC benchmark unexpected cache sizes\n";
    return 1;
  }

  // Read the real OocAccelCache device residency flags via is_resident().
  std::vector<luisa::uint> geom_resident(total_geoms, 0u);
  {
    auto dump = device.compile<1>([&ooc](BufferVar<luisa::uint> out, UInt count) noexcept {
      const auto g = dispatch_x();
      $if(g >= count) { $return(); };
      out.write(g, select(0u, 1u, ooc.is_resident(g)));
    });
    auto buf = device.create_buffer<luisa::uint>(total_geoms);
    stream << dump(buf, total_geoms).dispatch(total_geoms)
           << buf.copy_to(luisa::span{geom_resident}) << synchronize();
  }

  // OocInstancePartitionCache::preload_initial loads cells [0, active_slots)
  // into slots [0, active_slots); max_resident_slots = 4 leaves [4, 8) cold.
  const uint32_t active_slots = part.stats().active_slots;
  std::vector<luisa::uint> cell_resident(total_cells, 0u);
  for (uint32_t c = 0u; c < std::min(active_slots, total_cells); ++c) {
    cell_resident[c] = 1u;
  }
  auto geom_table = device.create_buffer<luisa::uint>(total_geoms);
  auto cell_table = device.create_buffer<luisa::uint>(total_cells);
  stream << geom_table.copy_from(luisa::span{geom_resident})
         << cell_table.copy_from(luisa::span{cell_resident}) << synchronize();

  OocBenchFrames accel_frames{device, stream, n, total_geoms};
  auto accel_collect = make_ooc_collect_shader(device, "ooc_accel_collect", total_geoms, accel_frames.layout);
  auto accel_filter = make_ooc_filter_shader(device, "ooc_accel_filter_ready", total_geoms, accel_frames.layout);
  run_ooc_frame_cases(device, stream, opt, "ooc_accel_collect", "ooc_accel_filter_ready",
                      accel_frames, geom_table, geom_resident, accel_collect, accel_filter,
                      results, all_ok);

  OocBenchFrames part_frames{device, stream, n, total_cells};
  auto part_collect = make_ooc_collect_shader(device, "ooc_partition_collect", total_cells, part_frames.layout);
  auto part_filter = make_ooc_filter_shader(device, "ooc_partition_filter_ready", total_cells, part_frames.layout);
  run_ooc_frame_cases(device, stream, opt, "ooc_partition_collect", "ooc_partition_filter_ready",
                      part_frames, cell_table, cell_resident, part_collect, part_filter,
                      results, all_ok);

  psycles_bench::print_bench_summary(results);
  if (!opt.json_path.empty() &&
      !psycles_bench::write_bench_json(
          opt.json_path, device.backend_name(), device_name,
          "psycles_luisa_ooc_accel_cache_tests", results)) {
    std::cerr << "Failed to write benchmark JSON: " << opt.json_path << '\n';
    all_ok = false;
  }
  return all_ok ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (bench_opt.list_only) {
    std::cout << "ooc_accel_clear_u32\nooc_accel_collect\nooc_accel_filter_ready\n"
                 "ooc_partition_collect\nooc_partition_filter_ready\n";
    return EXIT_SUCCESS;
  }
  if (bench_opt.enabled) {
    return run_ooc_accel_benchmarks(argc, argv, bench_opt);
  }
  try {
    using b::detail::first_fitting_host_plan;
    using b::detail::PartitionPageBudget;
    // Ten banks meet the per-bank limit. Twelve would exceed the total budget.
    constexpr auto fit = [](std::uint32_t n) {
      return 100u <= 10u * n && n <= 11u ? PartitionPageBudget{.banks = n} : PartitionPageBudget{};
    };
    static_assert(first_fitting_host_plan(6u, 32u, fit).banks == 10u);
    static_assert(first_fitting_host_plan(11u, 32u, fit).banks == 11u);
    static_assert(!first_fitting_host_plan(6u, 9u, fit).banks);
    static_assert(first_fitting_host_plan(6u, 32u, [](std::uint32_t n) {
      return n >= 16u ? PartitionPageBudget{.banks = n} : PartitionPageBudget{};
    }).banks == 16u);
    using b::detail::ooc_blas_charge;
    constexpr std::uint64_t placement = 64ull << 10u;
    static_assert(ooc_blas_charge(1, placement) == placement &&
                  ooc_blas_charge(placement, placement) == placement &&
                  ooc_blas_charge(placement + 1, placement) == 2 * placement &&
                  ooc_blas_charge(UINT64_MAX, 1) == UINT64_MAX &&
                  !ooc_blas_charge(UINT64_MAX, placement) &&
                  !ooc_blas_charge(1, 0) && !ooc_blas_charge(1, 3));
    using b::detail::partition_local_headroom;
    constexpr PartitionPageBudget plan{.coarse_bytes = 100u, .reserved_bytes = 20u};
    constexpr auto available = b::detail::partition_memory_margin + 65u;
    static_assert(partition_local_headroom(plan, available, 10u, 15u) == 20u);
    static_assert(partition_local_headroom(plan, available + 100u, 10u, 15u) == 70u);
    static_assert(partition_local_headroom(plan, available - 20u, 10u, 15u) == 0u);
    static_assert(!partition_local_headroom(plan, available - 21u, 10u, 15u));
    static_assert(!partition_local_headroom(plan, UINT64_MAX, 81u, 0u));
    test_device_queries();
    test_partition_heat();
    test_partition_proxy_bvh();
    if (argc == 2 && std::string_view{argv[1]} == "--partition-heat-only") {
      std::cout << "Partition heat CPU tests passed\n";
      return EXIT_SUCCESS;
    }
    {
      constexpr std::uint64_t mib = 1ull << 20u;
      const auto observed = b::detail::ooc_import_capacity(
          15419u * mib, 12070u * mib, 10435u * mib, 1024u * mib);
      require(observed.os_hard_cap == 11558u * mib &&
                  observed.step_import_cap == 128u * mib,
              "reduced WDDM budget starved import batches");
      const auto near_peak = b::detail::ooc_import_capacity(
          15419u * mib, 15419u * mib, 13307u * mib, 1024u * mib);
      require(near_peak.os_hard_cap == 13371u * mib &&
                  near_peak.step_import_cap == 32u * mib,
              "WDDM peak reserve or transient allowance exceeded");
      const auto low = b::detail::ooc_import_capacity(
          15419u * mib, 384u * mib, 375u * mib, 1024u * mib);
      require(low.os_hard_cap == 0ull && low.step_import_cap == 0ull,
              "low WDDM budget wrapped its available capacity");
      for (const auto peak : {0u, 8192u}) {
        const auto zero = b::detail::ooc_import_capacity(
            peak * mib, 0u, 1024u * mib, 64u * mib);
        require(zero.os_hard_cap == 0ull && zero.step_import_cap == 0ull,
                "explicit zero WDDM budget treated as missing");
      }
      const auto unknown = b::detail::ooc_import_capacity(0u, std::nullopt, 0u, 64u * mib);
      require(!unknown.os_hard_cap && unknown.step_import_cap == 64u * mib,
              "unknown WDDM budget ignored the configured cache budget");
    }
    const std::string_view backend_name{argc > 1 ? argv[1] : "fallback"};
    const bool is_cpu_embree =
        (backend_name == "fallback" || backend_name == "simd");
    Context context{argv[0]};
    Device device = context.create_device(backend_name);
    test_partition_random(device);
    test_partition_candidate(device);
    const auto execution = psycles::platform::execution_policy(device);
    require(execution.is_gpu() || execution.is_cpu(), "Device execution model not reported");
    require(execution.width == device.compute_warp_size(), "Execution width mismatch");
    require(!Accel::query_static_sizes(device, 1u << 24u).host_bytes,
            "Storage query must reject counts outside the static build range");

    const auto cache_root =
        std::filesystem::temp_directory_path() /
        ("psycles_ooc_accel_test_" + std::string{backend_name});
    ScopedTempDir temp_dir{cache_root};
    const auto disk_dir = (cache_root / "archives").string();

    std::cout << "Running Psycles OOC Accel tests on backend: " << backend_name
              << '\n';

    const auto multi_scene = make_tiled_multi_mesh_scene();
    const auto ref_multi = run_render(
        device, multi_scene, b::PathScheduler::wavefront_staged, {});

    const auto alignment = backend_name == "dx" ? placement : 1ull;
    if (backend_name == "dx" || backend_name == "hip" || backend_name == "vk") {
      const auto memory = device.query<luisa::compute::DeviceMemoryInfo>();
      if (memory) { std::cout << "  [Device memory] " << memory->encode().c_str() << '\n'; }
      if (backend_name == "dx") {
        require(memory && memory->blas_allocation_alignment_bytes == placement,
                "DX archive allocation alignment query must match resource placement");
      } else if (backend_name == "hip") {
        require(memory && memory->total_bytes && memory->free_bytes &&
                    *memory->total_bytes > 0u && *memory->free_bytes <= *memory->total_bytes,
                "HIP memory query must return valid runtime byte counts");
      }
    }
    std::uint64_t cold_unpacked{}, cold_charged{};
    // Test 1: Bounded-VRAM disk streaming parity on wavefront-staged.
    {
      b::OocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 350ull * 1024ull;
      opts.storage_mode = b::OocAccelStorageMode::disk;
      opts.disk_dir = disk_dir;
      opts.build_batch_size = 3u;
      opts.max_imports_per_step = 2u;
      opts.initial_resident_limit = 1u;
      opts.lru_pin_steps = 1u;
      opts.prefer_direct_storage = true;
      opts.report_stats = true;

      const auto ooc = run_render(
          device, multi_scene, b::PathScheduler::wavefront_staged, opts);
      require(ooc.has_ooc && ooc.stats.supported,
              "Test 1: AccelArchiveExt not active");
      std::cout << "  [Test 1 Disk Cold Stats] " << ooc.stats.stats_json()
                << '\n';
      require(ooc.stats.archive_exports == 10ull &&
                  ooc.stats.archive_cache_builds == 10ull &&
                  ooc.stats.archive_cache_hits == 0ull,
              "Test 1: expected cold builds + exports == 10");
      require(ooc.stats.blas_imports > 0ull && ooc.stats.evictions > 0ull,
              "Test 1: expected dynamic imports and evictions under tiny budget");
      require(ooc.stats.paging_proxies_built == 10u &&
                  ooc.stats.paging_proxy_build_batches == 4u &&
                  ooc.stats.peak_paging_proxy_batch == opts.build_batch_size,
              "Test 1: bound paging proxies to three builds per batch, including the tail");
      cold_unpacked = ooc.stats.total_unpacked_blas_bytes;
      cold_charged = ooc.stats.total_charged_blas_bytes;
      require(ooc.stats.blas_allocation_alignment == alignment && cold_unpacked > 0u &&
                  cold_charged >= cold_unpacked &&
                  cold_charged - cold_unpacked <= ooc.stats.total_geometries * (alignment - 1u) &&
                  cold_charged % alignment == 0u &&
                  ooc.stats.resident_blas_bytes % alignment == 0u &&
                  ooc.stats.peak_resident_blas_bytes % alignment == 0u &&
                  ooc.stats.peak_resident_blas_bytes <= cold_charged,
              "Test 1: BLAS charge inconsistent with per-resource alignment");
      verify_parity("Test 1 Disk Cold", ref_multi, ooc, is_cpu_embree);
    }

    // Test 2: Warm-start disk cache hits (0 BLAS builds, 10 cache hits).
    {
      b::OocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 350ull * 1024ull;
      opts.storage_mode = b::OocAccelStorageMode::disk;
      opts.disk_dir = disk_dir;
      opts.max_imports_per_step = 2u;
      opts.initial_resident_limit = 0u;
      opts.lru_pin_steps = 1u;
      opts.prefer_direct_storage = true;
      opts.report_stats = true;

      const auto warm = run_render(
          device, multi_scene, b::PathScheduler::wavefront_staged, opts);
      std::cout << "  [Test 2 Disk Warm Stats] " << warm.stats.stats_json()
                << '\n';
      require(warm.stats.archive_cache_hits == 10ull &&
                  warm.stats.archive_cache_builds == 0ull,
              "Test 2: expected 10 disk archive cache hits with 0 builds");
      require(warm.stats.blas_imports > 0ull && warm.stats.evictions > 0ull,
              "Test 2: expected imports and evictions on warm start");
      require(warm.stats.total_unpacked_blas_bytes == cold_unpacked &&
                  warm.stats.total_charged_blas_bytes == cold_charged,
              "Test 2: BLAS raw size or residency charge changed on archive reload");
      verify_parity("Test 2 Disk Warm", ref_multi, warm, is_cpu_embree);

      // The same warm archives must continue paging when only part of the
      // set fits. At the exact charge, admission additionally needs OS room.
      opts.gpu_budget_bytes = cold_charged;
      const auto batch_size = opts.build_batch_size;
      opts.build_batch_size = 0u;
      const auto lazy = run_render(
          device, multi_scene, b::PathScheduler::wavefront_staged, opts);
      require(!lazy.stats.full_residency && lazy.stats.initial_resident_geometries == 0ull &&
                  lazy.stats.paging_proxies_built == 10ull &&
                  lazy.stats.demand_service_passes > 0ull,
              "Test 2: an explicit zero must keep paging even when every BLAS fits");
      require(lazy.stats.paging_proxy_build_batches == lazy.stats.paging_proxies_built &&
                  lazy.stats.peak_paging_proxy_batch == 1u,
              "Test 2: zero batch limit must still build one proxy at a time");
      verify_parity("Test 2 Explicit Demand Paging", ref_multi, lazy, is_cpu_embree);
      opts.build_batch_size = batch_size;
      opts.initial_resident_limit.reset();
      const auto full = run_render(
          device, multi_scene, b::PathScheduler::wavefront_staged, opts);
      std::cout << "  [Test 2 Automatic Residency] " << full.stats.stats_json() << '\n';
      require(full.stats.archive_cache_hits == 10ull &&
                  full.stats.blas_imports <= 10ull && full.stats.evictions == 0ull &&
                  !full.stats.host_geometry_full_residency,
              "Test 2: automatic cache admission used spurious host credit");
      if (full.stats.full_residency) {
        require(full.stats.initial_resident_geometries == 10ull &&
                    full.stats.paging_proxies_built == 0ull &&
                    full.stats.paging_proxy_build_batches == 0ull &&
                    full.stats.peak_paging_proxy_batch == 0ull &&
                    full.stats.resident_blas_bytes == cold_charged &&
                    full.stats.demand_service_passes == 0ull &&
                    full.stats.tlas_rebuilds == 0ull,
                "Test 2: admitted BLAS set still paged");
      } else {
        require(full.stats.initial_resident_geometries == 0ull &&
                    full.stats.paging_proxies_built == 10ull,
                "Test 2: insufficient headroom must preserve ordinary warm-up");
      }
      verify_parity("Test 2 Automatic Residency", ref_multi, full, is_cpu_embree);
    }

    // Test 3: Memory archive backing + pinned staging + non-staged wavefront.
    {
      b::OocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 350ull * 1024ull;
      opts.storage_mode = b::OocAccelStorageMode::memory;
      opts.use_pinned_staging = true;
      opts.prefer_direct_storage = false;
      opts.max_imports_per_step = 3u;
      opts.initial_resident_limit = 0u;
      opts.lru_pin_steps = 1u;

      const auto mem = run_render(
          device, multi_scene, b::PathScheduler::wavefront, opts);
      std::cout << "  [Test 3 Memory Wavefront Stats] "
                << mem.stats.stats_json() << '\n';
      require(mem.stats.blas_imports > 0ull && mem.stats.evictions > 0ull,
              "Test 3: expected imports and evictions on non-staged wavefront");
      verify_parity("Test 3 Memory Wavefront", ref_multi, mem, is_cpu_embree);
    }

    // Test 4: Off-screen shadow blocker on a joined NEE ray.
    {
      const auto shadow_scene = make_offscreen_shadow_blocker_scene();
      const auto ref_shadow = run_render(
          device, shadow_scene, b::PathScheduler::wavefront_staged, {},
          32u, 8u, 1u, 0u);
      b::OocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 64ull * 1024ull * 1024ull;
      opts.storage_mode = b::OocAccelStorageMode::disk;
      opts.disk_dir = (cache_root / "shadow_archives").string();
      opts.initial_resident_limit = 0u;
      opts.max_imports_per_step = 1u;

      const auto ooc_shadow = run_render(
          device, shadow_scene, b::PathScheduler::wavefront_staged, opts,
          32u, 8u, 1u, 0u);
      std::cout << "  [Test 4 Offscreen Shadow Stats] "
                << ooc_shadow.stats.stats_json() << '\n';
      // At most one import per pass. The camera can see only the floor.
      // Completing all three imports requires a shadow ray to page the wall.
      require(ooc_shadow.stats.initial_resident_geometries == 0u &&
                  ooc_shadow.stats.blas_imports == 3u &&
                  ooc_shadow.stats.demand_service_passes >= 3u &&
                  ooc_shadow.stats.evictions == 0u,
              "Test 4: joined shadow must import the off-screen blocker");
      verify_parity("Test 4 Offscreen Shadow", ref_shadow, ooc_shadow,
                    is_cpu_embree);
    }

    // Test 5: Overlapping-AABB ping-pong thrash guard (no livelock, exact parity).
    {
      const auto overlap_scene = make_overlapping_aabb_scene();
      const auto ref_overlap = run_render(
          device, overlap_scene, b::PathScheduler::wavefront_staged, {});
      b::OocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 250ull * 1024ull;
      opts.storage_mode = b::OocAccelStorageMode::memory;
      opts.max_imports_per_step = 1u;
      opts.initial_resident_limit = 0u;
      opts.lru_pin_steps = 2u;

      const auto thrash = run_render(
          device, overlap_scene, b::PathScheduler::wavefront_staged, opts);
      std::cout << "  [Test 5 Overlapping Thrash Guard Stats] "
                << thrash.stats.stats_json() << '\n';
      require(thrash.stats.blas_imports > 0ull && thrash.stats.evictions > 0ull,
              "Test 5: overlapping AABBs did not exercise import and eviction");
      verify_parity("Test 5 Overlapping Thrash Guard", ref_overlap, thrash,
                    is_cpu_embree);
    }

    // One primary-ray wave, three intersecting sheets. Every BLAS has the same
    // bounds and wins a different stripe of the image. Emission isolates closest
    // traversal from shadow paging. A second red placement uses the same BLAS.
    {
      c::SceneSnapshot scene;
      const std::array<psycles::Vec3f, 3u> colors{{
          {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}}};
      for (std::uint32_t i = 0u; i < 3u; ++i) {
        const c::MaterialId mat{i + 1u};
        const c::GeometryId geom{i + 1u};
        scene.materials.emplace(mat, make_emission_material("sheet", colors[i], 1.0f, i));
        auto mesh = make_grid_mesh(0.0f, 0.0f, 0.0f, 1.5f, 1.5f, 48u, 48u, mat);
        for (auto &p : mesh.positions) {
          p.z = 0.45f * std::cos((p.x + static_cast<float>(i)) * 2.0943951f);
        }
        scene.geometries.emplace(geom, std::move(mesh));
        scene.instances.emplace(c::InstanceId{i + 1u}, c::InstanceDesc{
            .geometry = geom, .source_metadata = c::InstanceSourceMetadata{.object_index = i}});
      }
      auto second_red = scene.instances.at(c::InstanceId{1u});
      second_red.transform.elements[12] = 0.35f;
      second_red.source_metadata->object_index = 3u;
      scene.instances.emplace(c::InstanceId{4u}, std::move(second_red));
      attach_orthographic_camera(scene, 5.0f, 3.5f);
      const auto ref = run_render(device, scene, b::PathScheduler::wavefront_staged,
                                  {}, 32u, 1u, 1u, 0u);
      b::OocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 64ull * 1024ull;
      opts.storage_mode = b::OocAccelStorageMode::memory;
      opts.max_imports_per_step = 1u;
      opts.lru_pin_steps = 0u;
      const auto paged = run_render(device, scene, b::PathScheduler::wavefront_staged,
                                    opts, 32u, 1u, 1u, 0u);
      std::array<std::size_t, 3u> visible{};
      for (std::size_t px = 0u; px < ref.pixels.size(); px += 4u) {
        for (std::size_t channel = 0u; channel < 3u; ++channel) {
          if (ref.pixels[px + channel] > 0.5f) ++visible[channel];
        }
      }
      std::cout << "  [Primary overlap paging] " << paged.stats.stats_json()
                << " visible_rgb=" << visible[0] << "," << visible[1] << "," << visible[2] << '\n';
      require(*std::min_element(visible.begin(), visible.end()) > 20u,
              "Primary overlap reference must see all three sheets");
      require(paged.stats.initial_resident_geometries == 0ull && paged.stats.blas_imports == 3ull &&
                  paged.stats.evictions >= 2ull,
              "Primary overlap wave must test all three BLASes without reimport");
      verify_parity("Primary overlap paging", ref, paged, is_cpu_embree);
    }

    // Test 6: Megakernel eager warm-start from disk archives.
    {
      b::OocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 350ull * 1024ull;
      opts.storage_mode = b::OocAccelStorageMode::disk;
      opts.disk_dir = disk_dir;
      opts.initial_resident_limit = 0u;

      const auto mega = run_render(
          device, multi_scene, b::PathScheduler::megakernel, opts);
      std::cout << "  [Test 6 Megakernel Warm Stats] "
                << mega.stats.stats_json() << '\n';
      require(mega.stats.archive_cache_hits == 10ull &&
                  mega.stats.archive_cache_builds == 0ull &&
                  mega.stats.blas_imports == 10ull,
              "Test 6: expected megakernel eager restore from warm disk cache");
      verify_parity("Test 6 Megakernel Warm", ref_multi, mega, is_cpu_embree);
    }

    const bool test_partition_traversal =
        backend_name == "vk" || backend_name == "dx" || backend_name == "hip";
    if (test_partition_traversal) {
      // The center tile lives only in a partition Sub-TLAS. Its raw BLAS handle
      // must remain valid even with auxiliary pins disabled and cache eviction.
      auto scene = multi_scene;
      auto &tile = scene.instances.at(c::InstanceId{5u});
      tile.hidden_in_primary_tlas = true;
      auto part = std::make_shared<c::InstancedPartitionSet>();
      part->templates.push_back({.template_instance_id = c::InstanceId{5u}, .geometry = tile.geometry});
      part->cells.push_back({.bounds_min = {-0.6f, -0.6f, -0.1f},
                             .bounds_max = {0.6f, 0.6f, 0.1f}, .record_count = 1u});
      part->records.push_back({.transform_3x4 = {1,0,0,0, 0,1,0,0, 0,0,1,0}});
      scene.partitioned_instances = std::move(part);
      b::OocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.pin_auxiliary_geometries = false;
      opts.gpu_budget_bytes = 350ull * 1024ull;
      opts.max_imports_per_step = 2u;
      opts.storage_mode = b::OocAccelStorageMode::memory;
      const auto result = run_render(device, scene, b::PathScheduler::wavefront_staged, opts);
      require(result.stats.required_resident_geometries == 1u &&
                  result.stats.initial_resident_geometries == 1u && result.stats.evictions > 0u,
              "Test 7: expected a permanently resident partition template under eviction");
      verify_parity("Test 7 Required Partition Template", ref_multi, result, false);
    }

    for (const bool partitioned : {false, true}) {
      if (partitioned && !test_partition_traversal) continue;
      // A single wave tests a working set larger than the cache. This keeps
      // repeat requests from separate admissions out of the footprint proof.
      constexpr auto scheduler = b::PathScheduler::wavefront_staged;
      auto scene = make_layered_shadow_scene();
      if (!partitioned) {
        // The unshifted pixel centers hit the shared diagonal of two triangles
        // in every sheet. Move the local replay control a quarter pixel in X
        // so the three/six-hit counts do not depend on edge ownership.
        scene.cameras.at(c::CameraId{1u}).transform.elements[12] = 0.03125f;
      }
      auto clear = scene;
      std::erase_if(clear.instances, [](const auto &entry) { return entry.first != c::InstanceId{1u}; });
      const auto lit = run_render(device, clear, scheduler, {}, 32u, 1u, 1u, 0u, 1024u);
      const auto eager = run_render(device, scene, scheduler, {}, 32u, 1u, 1u, 0u, 1024u);
      // With centered first samples, the 32x32 orthographic grid has
      // 18 blocked columns, 8 clear columns and a 6-column tinted strip.
      // Its top 12 rows cross three sheets and its remaining 20 cross six.
      const auto check_regions = [&](const RenderOutcome &image, const char *label) {
        std::array<std::size_t, 4u> regions{};
        for (std::size_t p = 0u; p < image.pixels.size(); p += 4u) {
          require(lit.pixels[p + 1u] > 1e-3f, "Test 8: unlit control pixel");
          const float ratio = image.pixels[p + 1u] / lit.pixels[p + 1u];
          if (ratio < 0.001f) ++regions[0];
          if (std::abs(ratio - 1.0f) < 0.01f) ++regions[1];
          if (std::abs(ratio - std::pow(0.8f, 3)) < 0.01f) ++regions[2];
          if (std::abs(ratio - std::pow(0.8f, 6)) < 0.01f) ++regions[3];
        }
        std::cout << "  [Test 8 shadow regions] " << label << " blocked=" << regions[0]
                  << " holes=" << regions[1] << " three=" << regions[2] << " six=" << regions[3] << std::endl;
        require(regions == std::array<std::size_t, 4u>{576u, 256u, 72u, 120u},
                "Test 8: expected exact opaque, clear, three- and six-hit regions");
      };
      check_regions(eager, "eager");

      b::OocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.storage_mode = b::OocAccelStorageMode::memory;
      opts.initial_resident_limit = 0u;
      opts.pin_auxiliary_geometries = false;
      opts.gpu_budget_bytes = 24ull * 1024ull;
      opts.max_imports_per_step = 1u;
      opts.lru_pin_steps = 0u;
      if (!partitioned) {
        // A cold local TLAS tests both an empty prefix and a later miss
        // after a partial batch. Tentative transparent hits from the same
        // traversal must never be committed across either boundary.
        const auto local = run_render(device, scene, scheduler, opts, 32u, 1u, 1u, 0u, 1024u);
        require(local.stats.initial_resident_geometries == 0u &&
                    local.stats.demand_service_passes >= 6u && local.stats.evictions > 0u,
                "Test 8: expected local shadow eviction and replay");
        check_regions(local, "local");
        verify_parity("Test 8 local transparent shadow", eager, local, is_cpu_embree);
        continue;
      }

      // The opaque slab is now reachable only through the partition Sub-TLAS.
      auto &blocker = scene.instances.at(c::InstanceId{8u});
      blocker.hidden_in_primary_tlas = true;
      auto part = std::make_shared<c::InstancedPartitionSet>();
      part->templates.push_back({.template_instance_id = c::InstanceId{8u}, .geometry = blocker.geometry,
                                 .ray_visibility = blocker.visibility_mask});
      part->cells.push_back({.bounds_min = {-2, -2, 1.69f}, .bounds_max = {0.25f, 2, 1.71f},
                             .record_count = 1u});
      part->records.push_back({.transform_3x4 = {1,0,0,0, 0,1,0,0, 0,0,1,0}});
      scene.partitioned_instances = std::move(part);
      const auto paged = run_render(device, scene, scheduler, opts, 32u, 1u, 1u, 0u, 1024u);
      std::cout << "  [Test 8 joined shadow paging] " << paged.stats.stats_json() << std::endl;
      require(paged.stats.required_resident_geometries == 1u && paged.stats.initial_resident_geometries == 1u &&
                  paged.stats.demand_service_passes >= 6u && paged.stats.evictions > 0u &&
                  paged.stats.peak_resident_blas_bytes * 2u < paged.stats.total_charged_blas_bytes,
              "Test 8: joined shadow failed to page and evict the sheets under a bounded working set");
      check_regions(paged, "paged");
      verify_parity("Test 8 joined transparent shadow", eager, paged, false);
    }

    std::cout << "ALL OOC ACCEL TESTS PASSED on " << backend_name << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
