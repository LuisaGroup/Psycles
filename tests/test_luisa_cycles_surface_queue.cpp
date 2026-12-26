#include "../src/render/shaders/context/shader_identity.h"
#include "../src/render/schedule/queues/surface_sort.h"
#include "../src/render/schedule/queues/surface_buckets.h"
#include "../src/render/schedule/queues/surface_queue.h"
#include "../src/render/schedule/transitions.h"
#include "psycles_kernel_bench_support.h"

#include <psycles/compiler/translator.h>
#include <psycles/platform/device_execution.h>

#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace luisa::compute;
using namespace psycles::render::detail;
namespace abi = psycles::compiler::svm;

struct Oracle {
  unsigned shaders{};
  unsigned partition_size{};
  std::array<luisa::uint4, 6u> rows{};
};

bool read_oracle(Oracle &oracle) {
  std::ifstream input{PSYCLES_SURFACE_QUEUE_ORACLE};
  std::string kind;
  if (!(input >> kind >> oracle.shaders >> oracle.partition_size) ||
      kind != "configuration") {
    return false;
  }
  for (auto i = 0u; i < oracle.rows.size(); ++i) {
    auto &row = oracle.rows[i];
    if (!(input >> kind >> row.x >> row.y >> row.z >> row.w) || kind != "key") {
      return false;
    }
    if (row.x != i || row.z >= oracle.shaders || row.y >= 1048576u ||
        oracle.partition_size !=
            surface_sort_partition_size(1048576u, oracle.shaders) ||
        row.w != row.z + oracle.shaders * (row.y / oracle.partition_size)) {
      return false;
    }
  }
  return !(input >> kind) && input.eof();
}

bool check_partition_policy() {
  // Boundary values from DeviceQueue::num_sort_partitions and the following
  // divide_up in PathTraceWorkGPU::alloc_integrator_sorting (Cycles 5.2.1).
  // In particular, capacity / 65536 is floor, not ceiling, and 300 disables
  // partitioning. Nonmultiples must not silently round the divisor down.
  constexpr std::array cases{luisa::uint3{1u, 39u, 1u},
                             luisa::uint3{65535u, 39u, 65535u},
                             luisa::uint3{65536u, 39u, 65536u},
                             luisa::uint3{131071u, 39u, 131071u},
                             luisa::uint3{131072u, 39u, 65536u},
                             luisa::uint3{131073u, 39u, 65537u},
                             luisa::uint3{1000000u, 39u, 66667u},
                             luisa::uint3{1048576u, 299u, 65536u},
                             luisa::uint3{1048576u, 300u, 1048576u},
                             luisa::uint3{1048576u, 301u, 1048576u}};
  for (const auto c : cases) {
    if (surface_sort_partition_size(c.x, c.y) != c.z) {
      std::cerr << "Cycles surface partition divisor mismatch\n";
      return false;
    }
  }
  return true;
}

bool check_scheduler(Device &device, Stream &stream, const Oracle &oracle,
                     unsigned capacity, bool annotations) {
  using namespace luisa::compute::coro;
  const auto divisor = surface_sort_partition_size(capacity, oracle.shaders);
  auto records = device.create_buffer<luisa::uint4>(oracle.rows.size());
  auto order = device.create_buffer<unsigned>(capacity);
  std::vector<unsigned> actual(capacity, ~0u);
  stream << records.copy_from(oracle.rows.data()) << order.copy_from(actual.data())
         << synchronize();
  Coroutine<void(Buffer<luisa::uint4>, Buffer<unsigned>)> coroutine{
      [annotations, shaders = oracle.shaders](BufferUInt4 rows,
                                              BufferUInt physical_order) {
        const auto id = dispatch_x();
        const auto hint = rows.read(id % 6u).z;
        if (annotations) {
          $suspend("shade_surface", make_surface_sort_annotation(hint, shaders, true));
        } else {
          $suspend("shade_surface", coro_frame_export("coro_hint", hint));
        }
        // dispatch_x is restored from the frame; block/thread IDs are the
        // physical launch position after the scheduler applies its indices.
        physical_order.write(block_x() * 128u + thread_x(), id);
      }};
  WavefrontCoroSchedulerConfig config;
  config.thread_count = capacity;
  if (!annotations) {
    config.hint_range = oracle.shaders;
    config.hint_fields = {"shade_surface"};
    config.hint_partition_size = divisor;
  }
  config.execution_block_size = 128u;
  config.largest_continuation_first = true;
  config.incremental_continuation_counts = true;
  WavefrontCoroScheduler<Buffer<luisa::uint4>, Buffer<unsigned>> scheduler{
      device, coroutine, config};
  auto handlers = 0u;
  const auto partitions = capacity / divisor + unsigned(capacity % divisor != 0u);
  const auto can_sort = oracle.shaders * partitions <= radix_sort::hist_block_size ||
                        device.compute_warp_size() == radix_sort::warp_size;
  if (annotations) {
    if (coroutine.frame().field("coro_hint") != nullptr ||
        !scheduler.config().hint_fields.empty()) {
      std::cerr << "Typed surface-sort annotation must not rely on the legacy hint ABI\n";
      return false;
    }
    scheduler.register_extension_handler(stream, [&](auto &context, auto &stage) {
      auto handler = make_surface_sort_handler(context, stage);
      handlers += unsigned(handler != nullptr);
      return handler;
    });
    if ((handlers != 0u) != can_sort) {
      std::cerr << "Surface-sort handler must honor the radix subgroup precondition\n";
      return false;
    }
  }
  stream << scheduler(records, order).dispatch(capacity);
  stream << order.copy_to(actual.data()) << synchronize();
  std::vector<bool> seen(capacity);
  unsigned previous_key = 0u;
  for (const auto id : actual) {
    if (id >= capacity || seen[id]) {
      std::cerr << "Sorted continuation must preserve the full frame permutation\n";
      return false;
    }
    seen[id] = true;
    const auto key = oracle.rows[id % 6u].z + oracle.shaders * (id / divisor);
    if (can_sort && key < previous_key) {
      std::cerr << "Continuation is not ordered by Cycles locality/shader key\n";
      return false;
    }
    previous_key = key;
  }
  return true;
}

bool check_joint_surface_queue(Device &device, Stream &stream, const Oracle &oracle) {
  using namespace luisa::compute::coro;
  constexpr unsigned capacity = 15u, surface_count = 8u;
  auto records = device.create_buffer<luisa::uint4>(oracle.rows.size());
  auto routes = device.create_buffer<unsigned>(capacity);
  auto order = device.create_buffer<unsigned>(surface_count);
  auto completion = device.create_buffer<unsigned>(capacity + 1u);
  std::array<unsigned, capacity> inputs{};
  std::array<unsigned, surface_count> actual{};
  std::array<unsigned, capacity + 1u> ranks{};
  for (auto i = 0u; i < capacity; ++i) { inputs[i] = capacity - 1u - i; }
  actual.fill(~0u);
  ranks.fill(~0u);
  ranks[capacity] = 0u;
  stream << records.copy_from(oracle.rows.data()) << routes.copy_from(inputs.data())
         << order.copy_from(actual.data()) << completion.copy_from(ranks.data());
  Coroutine<void(Buffer<luisa::uint4>, Buffer<unsigned>, Buffer<unsigned>, Buffer<unsigned>)>
      coroutine{[shaders = oracle.shaders, capacity](BufferUInt4 rows, BufferUInt input,
                                                   BufferUInt physical_order, BufferUInt done) {
        const auto route = input.read(dispatch_x());
        // Initial queues: surface 4, producer 8, rival 3. Producer then adds
        // surface 4 and rival 4: the complete surface queue must beat rival 7.
        $if((route >= 4u) & (route < 12u)) { $suspend("producer"); };
        $if(route < 8u) {
          const auto shader = rows.read(route % 6u).z;
          $suspend("shade_surface", make_surface_sort_annotation(shader, shaders, true));
          physical_order.write(block_x() * 32u + thread_x(), route);
        }
        $else { $suspend("rival"); };
        done.write(route, done.atomic(capacity).fetch_add(1u));
      }};
  const auto *surface = coroutine.graph().node_by_name("shade_surface");
  if (surface == nullptr) { return false; }
  WavefrontCoroSchedulerConfig config;
  config.thread_count = capacity; // Admit every runtime route before any resume.
  config.execution_block_size = 32u;
  config.largest_continuation_first = true;
  config.incremental_continuation_counts = true;
  config.fused_continuation_counts = true;
  config.frame_buffer_compaction = false;
  config.report_stats = true;
  WavefrontCoroScheduler<Buffer<luisa::uint4>, Buffer<unsigned>, Buffer<unsigned>,
                        Buffer<unsigned>> scheduler{device, coroutine, config};
  auto handlers = 0u;
  scheduler.register_extension_handler(stream, [&](auto &context, auto &stage) {
    auto handler = make_surface_sort_handler(context, stage);
    handlers += unsigned(handler != nullptr);
    return handler;
  });
  stream << scheduler(records, routes, order, completion).dispatch(capacity);
  stream << order.copy_to(actual.data()) << completion.copy_to(ranks.data()) << synchronize();
  const auto &stats = scheduler.last_dispatch_stats();
  std::uint64_t sort_dispatches = 0u;
  for (const auto &stage : stats.extensions) { sort_dispatches += stage.dispatch_count; }
  const auto &target = stats.continuations[surface->index];
  if (handlers != 2u || sort_dispatches != 1u || target.dispatch_count != 1u ||
      target.executed_count != surface_count || target.peak_queued_count != surface_count ||
      ranks[capacity] != capacity) {
    std::cerr << "Both surface entries must share one real sort Handler and one resume\n";
    return false;
  }
  std::array<bool, surface_count> seen{};
  auto previous_key = 0u;
  for (const auto route : actual) {
    if (route >= surface_count || seen[route]) { return false; }
    seen[route] = true;
    const auto key = oracle.rows[route % oracle.rows.size()].z;
    if (key < previous_key) {
      std::cerr << "Joint surface queue is not ordered by the original Cycles shader IDs\n";
      return false;
    }
    previous_key = key;
  }
  for (auto route = 0u; route < capacity; ++route) {
    if (ranks[route] >= capacity || (ranks[route] < surface_count) != (route < surface_count)) {
      std::cerr << "Logical surface population 4+4 must be scheduled before rival 7\n";
      return false;
    }
  }
  return true;
}
bool check_multi_bucket_surface_routing(Device &device, Stream &stream) {
  using namespace luisa::compute::coro;
  constexpr unsigned shader_count = 78u;
  auto scene = std::make_shared<SceneData>();
  scene->device = device;
  scene->shader_runtime = std::make_unique<ShaderRuntime>();
  auto &comp = scene->shader_runtime->compilation;
  comp.table.valid = true;
  comp.table.shader_count = shader_count;
  comp.table.words.resize(shader_count * 4u, 0u);
  comp.table.ir.valid = true;
  comp.table.ir.shaders.resize(shader_count);
  comp.shader_metadata.resize(shader_count);
  comp.shader_surface_entry_usage.resize(shader_count);
  comp.kernel_shaders.resize(shader_count);

  for (unsigned i = 0u; i < shader_count; ++i) {
    comp.table.words[i * 4u] = i + 1u;
    abi::SvmOpIr op{};
    op.instruction.opcode = abi::NODE_CLOSURE_BSDF;
    op.instruction.payload_offset = i * 4u;
    op.instruction.payload_word_count = 4u;
    comp.table.ir.shaders[i].routines[0u].push_back(op);
    comp.shader_metadata[i].surface_num_closures = (i < 38u) ? 1u : 4u;
    comp.shader_metadata[i].has_surface_bssrdf = (i >= 70u);
    if (i == 60u) {
      comp.kernel_shaders[i].flags = static_cast<int>(abi::SD_HAS_EMISSION);
      comp.shader_surface_entry_usage[i]
          .node_types_used[abi::NODE_CLOSURE_EMISSION] = true;
    }
  }
  scene->shader_runtime->kernel_features =
      psycles::render::shaders::kernel_feature_subsurface;

  // This fixture uses default tuning. All GPU execution models can keep
  // this small shader set together unless subsurface paths need a split.
  {
    const auto backend = std::string_view{device.backend_name()};
    const auto auto_plan_no_sss =
        make_path_surface_bucket_plan(*scene, true, true, false, false);
    const std::size_t expected_no_sss_buckets =
        psycles::platform::execution_policy(device).is_gpu() ? 1u : 2u;
    if (auto_plan_no_sss.buckets.size() != expected_no_sss_buckets) {
      std::cerr << "Unexpected non-subsurface auto surface bucket count "
                << auto_plan_no_sss.buckets.size() << " for backend " << backend
                << " (expected " << expected_no_sss_buckets << ")\n";
      return false;
    }
    const auto auto_plan_sss =
        make_path_surface_bucket_plan(*scene, true, true, false, true);
    if (auto_plan_sss.buckets.size() != 2u) {
      std::cerr << "Unexpected subsurface auto surface bucket count "
                << auto_plan_sss.buckets.size() << " for backend " << backend
                << " (expected 2)\n";
      return false;
    }
  }

  const auto plan =
      make_path_surface_bucket_plan(*scene, true, true, false, true, true);
  if (plan.buckets.size() != 2u || plan.buckets[0u].max_surface_closures != 1u ||
      plan.buckets[0u].may_have_emission || plan.buckets[0u].may_have_bssrdf ||
      plan.buckets[1u].max_surface_closures != 4u ||
      !plan.buckets[1u].may_have_emission || !plan.buckets[1u].may_have_bssrdf) {
    std::cerr << "Unexpected 78-shader surface bucket specialization\n";
    return false;
  }

  auto out_bucket = device.create_buffer<unsigned>(shader_count);
  auto out_key = device.create_buffer<unsigned>(shader_count);
  Kernel1D check_map = [&](BufferUInt buckets_out, BufferUInt keys_out) {
    const auto sid = dispatch_x();
    const auto b = plan.emit_bucket_index(sid);
    UInt k = 0u;
    $if(b == 0u) { k = plan.emit_dense_sort_key(0u, sid); }
    $else { k = plan.emit_dense_sort_key(1u, sid); };
    buckets_out.write(sid, b);
    keys_out.write(sid, k);
  };
  auto map_shader = device.compile(check_map);
  std::vector<unsigned> host_b(shader_count, ~0u), host_k(shader_count, ~0u);
  stream << map_shader(out_bucket, out_key).dispatch(shader_count)
         << out_bucket.copy_to(host_b.data()) << out_key.copy_to(host_k.data())
         << synchronize();

  std::array<std::vector<bool>, 2u> seen{
      std::vector<bool>(plan.buckets[0u].key_count, false),
      std::vector<bool>(plan.buckets[1u].key_count, false)};
  for (unsigned i = 0u; i < shader_count; ++i) {
    const unsigned expected_b = (i < 38u) ? 0u : 1u;
    if (host_b[i] != expected_b || host_k[i] >= plan.buckets[expected_b].key_count ||
        seen[expected_b][host_k[i]]) {
      std::cerr << "Dense sort key bijection failed at shader " << i << '\n';
      return false;
    }
    seen[expected_b][host_k[i]] = true;
  }

  // Also verify 4-bucket + background fused continuation count conservation.
  constexpr unsigned n_threads = 256u;
  auto visited = device.create_buffer<unsigned>(n_threads);
  std::vector<unsigned> host_visited(n_threads, 0u);
  stream << visited.copy_from(host_visited.data()) << synchronize();
  Coroutine<void(Buffer<unsigned>)> coro4{[](BufferUInt out) {
    const auto id = dispatch_x();
    $suspend(path_transition::intersect_closest);
    const auto mode = (id * 7u + (id >> 4u)) % 5u;
    $if(mode == 4u) {
      $suspend(path_transition::shade_background);
      out.write(id, 100u);
    }
    $elif(mode == 0u) {
      $suspend(path_transition::shade_surface,
               make_surface_sort_annotation(id % 7u, 7u, true));
      out.write(id, 1u);
    }
    $elif(mode == 1u) {
      $suspend(path_transition::shade_surface_1,
               make_surface_sort_annotation(id % 5u, 5u, true));
      out.write(id, 2u);
    }
    $elif(mode == 2u) {
      $suspend(path_transition::shade_surface_2,
               make_surface_sort_annotation(id % 6u, 6u, true));
      out.write(id, 3u);
    }
    $else {
      $suspend(path_transition::shade_surface_3,
               make_surface_sort_annotation(id % 4u, 4u, true));
      out.write(id, 4u);
    };
  }};
  WavefrontCoroSchedulerConfig cfg4;
  cfg4.thread_count = n_threads;
  cfg4.execution_block_size = 32u;
  cfg4.largest_continuation_first = true;
  cfg4.incremental_continuation_counts = true;
  cfg4.fused_continuation_counts = true;
  cfg4.frame_buffer_compaction = true;
  WavefrontCoroScheduler<Buffer<unsigned>> sched4{device, coro4, cfg4};
  sched4.register_extension_handler(stream, make_surface_sort_handler);
  stream << synchronize() << sched4(visited).dispatch(n_threads)
         << visited.copy_to(host_visited.data()) << synchronize();
  for (unsigned i = 0u; i < n_threads; ++i) {
    const unsigned m = (i * 7u + (i >> 4u)) % 5u;
    const unsigned expected = (m == 4u) ? 100u : (m + 1u);
    if (host_visited[i] != expected) {
      std::cerr << "4-bucket fused continuation count mismatch at lane " << i
                << ": got " << host_visited[i] << " expected " << expected << '\n';
      return false;
    }
  }
  return true;
}

bool check_single_block_small_batch_sort(Device &device, Stream &stream) {
  using namespace luisa::compute::coro;
  constexpr unsigned capacity = 2048u;
  constexpr unsigned shader_count = 17u;
  auto surface_order = device.create_buffer<unsigned>(capacity);
  auto shader_keys = device.create_buffer<unsigned>(capacity);
  auto bg_done = device.create_buffer<unsigned>(capacity);
  std::vector<unsigned> host_order(capacity, ~0u);
  std::vector<unsigned> host_keys(capacity, ~0u);
  std::vector<unsigned> host_bg(capacity, 0u);
  stream << surface_order.copy_from(host_order.data())
         << shader_keys.copy_from(host_keys.data())
         << bg_done.copy_from(host_bg.data()) << synchronize();

  Coroutine<void(Buffer<unsigned>, Buffer<unsigned>, Buffer<unsigned>)> coro{
      [shader_count](BufferUInt out_order, BufferUInt out_key,
                     BufferUInt out_bg) {
        const auto id = dispatch_x();
        $suspend(path_transition::intersect_closest);
        $if((id % 5u) == 0u) {
          $suspend(path_transition::shade_background);
          out_bg.write(id, 1u);
        }
        $else {
          const auto shader = (id * 11u + (id >> 3u)) % shader_count;
          $suspend(path_transition::shade_surface,
                   make_surface_sort_annotation(shader, shader_count, true));
          const auto slot = block_x() * 32u + thread_x();
          out_order.write(slot, id);
          out_key.write(slot, shader);
        };
      }};
  WavefrontCoroSchedulerConfig config;
  config.thread_count = capacity;
  config.execution_block_size = 32u;
  config.largest_continuation_first = true;
  config.incremental_continuation_counts = true;
  config.fused_continuation_counts = true;
  config.frame_buffer_compaction = true;
  WavefrontCoroScheduler<Buffer<unsigned>, Buffer<unsigned>, Buffer<unsigned>>
      scheduler{device, coro, config};
  scheduler.register_extension_handler(stream, make_surface_sort_handler);
  stream << scheduler(surface_order, shader_keys, bg_done).dispatch(capacity)
         << surface_order.copy_to(host_order.data())
         << shader_keys.copy_to(host_keys.data())
         << bg_done.copy_to(host_bg.data()) << synchronize();

  std::vector<bool> seen(capacity, false);
  unsigned surface_count = 0u;
  for (unsigned i = 0u; i < capacity; ++i) {
    if ((i % 5u) == 0u) {
      if (host_bg[i] != 1u) {
        std::cerr << "Background lane did not complete at " << i << '\n';
        return false;
      }
      seen[i] = true;
    } else {
      if (host_bg[i] != 0u) {
        std::cerr << "Non-background lane executed background at " << i << '\n';
        return false;
      }
      ++surface_count;
    }
  }
  unsigned previous_key = 0u;
  for (unsigned slot = 0u; slot < surface_count; ++slot) {
    const auto id = host_order[slot];
    const auto k = host_keys[slot];
    const auto expected_k = (id * 11u + (id >> 3u)) % shader_count;
    if (id >= capacity || (id % 5u) == 0u || seen[id] || k != expected_k) {
      std::cerr << "Single-block small-batch sort permutation invalid at slot "
                << slot << " (id=" << id << ", key=" << k << ")\n";
      return false;
    }
    if (k < previous_key) {
      std::cerr << "Single-block small-batch sort is not non-decreasing at slot "
                << slot << ": " << k << " < " << previous_key << '\n';
      return false;
    }
    seen[id] = true;
    previous_key = k;
  }
  return true;
}

bool check_heavy_tail_barbershop_bucketing(Device &device) {
  auto scene = std::make_shared<SceneData>();
  scene->device = device;
  scene->shader_runtime = std::make_unique<ShaderRuntime>();
  auto &comp = scene->shader_runtime->compilation;
  constexpr unsigned shader_count = 278u;
  comp.table.valid = true;
  comp.table.shader_count = shader_count;
  comp.table.words.resize(shader_count * 4u, 0u);
  comp.table.ir.valid = true;
  comp.table.ir.shaders.resize(shader_count);
  comp.shader_metadata.resize(shader_count);
  comp.shader_surface_entry_usage.resize(shader_count);
  comp.kernel_shaders.resize(shader_count);

  for (unsigned i = 0u; i < shader_count; ++i) {
    comp.table.words[i * 4u] = i + 1u;
    auto &ops = comp.table.ir.shaders[i].routines[0u];
    const auto make_op = [i](abi::ShaderNodeType opcode,
                             std::uint32_t slot) noexcept {
      abi::SvmOpIr op{};
      op.instruction.opcode = opcode;
      op.instruction.payload_offset = (i * 4u) % (shader_count * 4u);
      op.instruction.payload_word_count = 1u + (slot & 3u);
      return op;
    };
    if (i < 140u) {
      // Light single-closure shaders: 4 light ops (1 each) + 1 BSDF (14) = weight 18.
      for (unsigned k = 0u; k < 4u; ++k) {
        ops.push_back(make_op(abi::NODE_MIX, k));
      }
      ops.push_back(make_op(abi::NODE_CLOSURE_BSDF, 4u));
      comp.shader_metadata[i].surface_num_closures = 1u;
    } else {
      // Heavy multi-closure shaders: 6 noise ops (72) + 3 BSDF ops (42) + 11 light ops (11) = weight 125.
      for (unsigned k = 0u; k < 6u; ++k) {
        ops.push_back(make_op(abi::NODE_TEX_NOISE, k));
      }
      for (unsigned k = 0u; k < 3u; ++k) {
        ops.push_back(make_op(abi::NODE_CLOSURE_BSDF, k));
      }
      for (unsigned k = 0u; k < 11u; ++k) {
        ops.push_back(make_op(abi::NODE_MATH, k));
      }
      comp.shader_metadata[i].surface_num_closures = (i < 232u) ? 2u : 4u;
    }
  }

  const auto plan =
      make_path_surface_bucket_plan(*scene, true, true, false, false, true);
  const auto max_shaders = psycles::compiler::direct_jit_max_shaders();
  const auto max_weight = psycles::compiler::direct_jit_max_weight();
  if (plan.buckets.size() < 2u ||
      plan.buckets.size() > path_transition::max_surface_buckets) {
    std::cerr << "Unexpected bucket count for heavy-tail 278-shader scene: "
              << plan.buckets.size() << '\n';
    return false;
  }
  if (plan.buckets[0u].max_surface_closures != 1u) {
    std::cerr << "Expected Bucket 0 to snap to max_surface_closures == 1, got "
              << plan.buckets[0u].max_surface_closures << '\n';
    return false;
  }
  std::vector<unsigned> assigned(shader_count, 0u);
  const auto host_words = std::span<const std::uint32_t>{comp.table.words};
  for (std::size_t b = 0u; b < plan.buckets.size(); ++b) {
    const auto &spec = plan.buckets[b];
    if (spec.active_nonempty_shaders > max_shaders) {
      std::cerr << "Bucket " << b << " exceeded DirectJit shader cap: "
                << spec.active_nonempty_shaders << " > " << max_shaders << '\n';
      return false;
    }
    std::vector<const abi::SvmBlockIr *> unique_routines;
    std::size_t bucket_weight = 0u;
    for (unsigned s = 0u; s < shader_count; ++s) {
      if (s < spec.active_shader_mask.size() && spec.active_shader_mask[s] != 0u) {
        ++assigned[s];
        const auto &routine =
            comp.table.ir.shaders[s].routine_for(abi::SHADER_TYPE_SURFACE);
        bool merged = false;
        for (const auto *existing : unique_routines) {
          if (abi::same_linked_svm_block(host_words, *existing, routine)) {
            merged = true;
            break;
          }
        }
        if (!merged) {
          unique_routines.push_back(&routine);
          bucket_weight +=
              psycles::compiler::svm_block_jit_weight(routine);
        }
      }
    }
    if (bucket_weight > max_weight) {
      std::cerr << "Bucket " << b << " exceeded DirectJit weight cap: "
                << bucket_weight << " > " << max_weight << '\n';
      return false;
    }
  }
  for (unsigned s = 0u; s < shader_count; ++s) {
    if (assigned[s] != 1u) {
      std::cerr << "Shader " << s << " assigned " << assigned[s]
                << " times across heavy-tail buckets\n";
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// WP2B-1 benchmark mode: synthetic wavefront frames through the production
// surface-sort extension handler at scale (default 262144) + 2048-item
// single-block batch + 4-bucket/background wavefront dispatch.
// ---------------------------------------------------------------------------

namespace bench_detail {

using namespace luisa::compute::coro;

constexpr std::uint32_t kDefaultScale = 262144u;
constexpr std::uint32_t kSmallBatch = 2048u;
constexpr unsigned kShadersPerBucket = 16u;

[[nodiscard]] bool verify_sorted_permutation(
    Stream &stream, const BufferView<unsigned> &sorted, unsigned count,
    unsigned shader_count, unsigned partition, bool expect_sorted) {
  std::vector<unsigned> order(count, ~0u);
  stream << sorted.copy_to(luisa::span{order}) << synchronize();
  std::vector<bool> seen(count, false);
  unsigned previous_key = 0u;
  for (unsigned slot = 0u; slot < count; ++slot) {
    const auto id = order[slot];
    if (id >= count || seen[id]) {
      std::cerr << "Surface sort permutation bijection failed at slot " << slot
                << " (id=" << id << ")\n";
      return false;
    }
    seen[id] = true;
    const auto shader = (id * 11u + (id >> 3u)) % shader_count;
    const auto key = shader + (id / partition) * shader_count;
    if (expect_sorted && slot != 0u && key < previous_key) {
      std::cerr << "Surface sort keys not monotonic at slot " << slot
                << ": " << key << " < " << previous_key << '\n';
      return false;
    }
    previous_key = key;
  }
  return true;
}

struct SortHandlerFixture {
  std::unique_ptr<Coroutine<void(Buffer<unsigned>)>> coro;
  std::unique_ptr<WavefrontCoroScheduler<Buffer<unsigned>>> scheduler;
  WavefrontCoroSchedulerExtensionHandler *handler{nullptr};
  WavefrontCoroExtensionStage stage{};
  CoroFrameStorageLayout layout{};
  const CoroFrameDesc *desc{nullptr};
  bool soa{true};

  [[nodiscard]] bool init(Device &device, Stream &stream, unsigned shader_count,
                          unsigned thread_count) {
    coro = std::make_unique<Coroutine<void(Buffer<unsigned>)>>(
        [shader_count](BufferUInt out) {
          const auto id = dispatch_x();
          const auto shader = (id * 11u + (id >> 3u)) % shader_count;
          $suspend(path_transition::shade_surface,
                   make_surface_sort_annotation(shader, shader_count, true));
          out.write(id, shader);
        });
    WavefrontCoroSchedulerConfig config;
    config.thread_count = thread_count;
    config.execution_block_size = 32u;
    config.largest_continuation_first = true;
    config.incremental_continuation_counts = true;
    config.fused_continuation_counts = true;
    scheduler = std::make_unique<WavefrontCoroScheduler<Buffer<unsigned>>>(
        device, *coro, config);
    scheduler->register_extension_handler(stream, [&](auto &ctx, auto &s) {
      auto h = make_surface_sort_handler(ctx, s);
      handler = h.get();
      stage = s;
      layout = ctx.frame_layout;
      desc = &ctx.frame_desc;
      soa = ctx.global_memory_soa;
      return h;
    });
    return handler != nullptr;
  }
};

[[nodiscard]] bool run_handler_sort_case(
    Device &device, Stream &stream, const psycles_bench::BenchOptions &bench_opt,
    std::string_view name, unsigned count, unsigned scan_count,
    unsigned shader_count, bool ungathered_scan,
    std::vector<psycles_bench::BenchCaseResult> &results) {
  SortHandlerFixture fixture;
  if (!fixture.init(device, stream, shader_count, std::max(count, scan_count))) {
    std::cerr << "Failed to create surface-sort handler for " << name << '\n';
    return false;
  }
  const auto capacity = std::max(count, scan_count);
  const auto partition = surface_sort_partition_size(capacity, shader_count);
  auto frames = device.create_byte_buffer(fixture.layout.size_bytes);
  auto indices = device.create_buffer<unsigned>(capacity);
  const auto layout = fixture.layout;
  const auto *desc = fixture.desc;
  const auto stage = fixture.stage;
  const bool soa = fixture.soa;
  const auto token = static_cast<unsigned>(stage.queue_index);
  // The surface-sort annotation declares "shader" as a read-only binding, so
  // CoroSlotAccess::write rejects it. Initialize the projected physical frame
  // field directly, along with the reserved frame identity fields.
  const auto &shader_binding = stage.binding("shader");
  const auto fields = shader_binding.reconstruct_slots();
  const auto &pieces = shader_binding.pieces();
  if (pieces.size() != 1u ||
      pieces.front().field_index < CoroFrameDesc::reserved_field_count ||
      pieces.front().bit_offset.has_value() ||
      pieces.front().logical_type != Type::of<luisa::uint>()) {
    std::cerr << "Unexpected surface-sort shader binding projection\n";
    return false;
  }
  const auto shader_field =
      pieces.front().field_index - CoroFrameDesc::reserved_field_count;
  Kernel1D populate = [layout, desc, soa, shader_field, fields](
                          ByteBufferVar buf, BufferUInt idx, UInt n, UInt cap,
                          UInt tok, UInt shaders) {
    const auto id = dispatch_x();
    $if(id < n) {
      auto frame = CoroFrame::create(desc);
      frame.coro_id = make_uint3(id, 0u, 0u);
      frame.dispatch_size_x = n;
      frame.dispatch_size_y = 1u;
      frame.dispatch_size_z = 1u;
      frame.target_token = tok;
      const auto shader = (id * 11u + (id >> 3u)) % shaders;
      auto shader_slot = frame.get<luisa::uint>(shader_field);
      shader_slot = shader;
      coro_frame_store(buf, id, cap, frame, layout, soa, fields, false, true);
      idx.write(id, id);
    };
  };
  auto populate_shader = device.compile(populate);
  stream << populate_shader(frames, indices, count, capacity, token, shader_count)
                .dispatch(count)
         << synchronize();

  auto *handler = fixture.handler;
  const WavefrontCoroExtensionDispatchContext dctx{
      .stream = stream,
      .frame_buffer = frames.view(),
      .frame_indices = indices.view(0u, count),
      .frame_count = count,
      .frame_capacity = capacity,
      .logical_dispatch_size = luisa::uint3{count, 1u, 1u},
      .stage = stage,
      .command_list = nullptr,
      .source_queue_token = token,
      .scan_count = scan_count,
      .ungathered_scan = ungathered_scan};
  auto dispatch = [&]() noexcept { static_cast<void>(handler->dispatch_queue(dctx)); };
  const auto timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch);
  psycles_bench::run_profile_scope(device, stream, bench_opt, name, dispatch);

  psycles_bench::BenchCaseResult result{};
  result.kernel = std::string{name};
  result.shape = std::to_string(count);
  result.block_size = 256u;
  result.dispatch_size = luisa::uint3{count, 1u, 1u};
  result.timing = timing;
  result.throughput = timing.median_ms > 0.0
                          ? static_cast<double>(count) / (timing.median_ms * 1.0e3)
                          : 0.0;
  result.unit = "Mitems/s";
  bool ok = true;
  if (!bench_opt.skip_verify) {
    const auto sorted = handler->dispatch_queue(dctx);
    ok = verify_sorted_permutation(stream, sorted, count, shader_count, partition,
                                   /*expect_sorted=*/true);
  }
  result.verified = !bench_opt.skip_verify && ok;
  result.correctness = ok ? "PASS" : "FAIL";
  result.cost_model_path = psycles_bench::bench_cost_model_path(device, name);
  results.push_back(std::move(result));
  return true;
}

[[nodiscard]] bool run_multi_bucket_wavefront_case(
    Device &device, Stream &stream, const psycles_bench::BenchOptions &bench_opt,
    unsigned count, std::vector<psycles_bench::BenchCaseResult> &results) {
  Coroutine<void(Buffer<unsigned>)> coro{[](BufferUInt out) {
    const auto id = dispatch_x();
    const auto mode = (id * 7u + (id >> 4u)) % 5u;
    $if(mode == 4u) {
      $suspend(path_transition::shade_background);
      out.write(id, 100u);
    }
    $elif(mode == 0u) {
      $suspend(path_transition::shade_surface,
               make_surface_sort_annotation(id % kShadersPerBucket, kShadersPerBucket, true));
      out.write(id, 1u);
    }
    $elif(mode == 1u) {
      $suspend(path_transition::shade_surface_1,
               make_surface_sort_annotation(id % kShadersPerBucket, kShadersPerBucket, true));
      out.write(id, 2u);
    }
    $elif(mode == 2u) {
      $suspend(path_transition::shade_surface_2,
               make_surface_sort_annotation(id % kShadersPerBucket, kShadersPerBucket, true));
      out.write(id, 3u);
    }
    $else {
      $suspend(path_transition::shade_surface_3,
               make_surface_sort_annotation(id % kShadersPerBucket, kShadersPerBucket, true));
      out.write(id, 4u);
    };
  }};
  WavefrontCoroSchedulerConfig config;
  config.thread_count = count;
  config.execution_block_size = 32u;
  config.largest_continuation_first = true;
  config.incremental_continuation_counts = true;
  config.fused_continuation_counts = true;
  config.frame_buffer_compaction = true;
  WavefrontCoroScheduler<Buffer<unsigned>> scheduler{device, coro, config};
  scheduler.register_extension_handler(stream, make_surface_sort_handler_factory());
  auto visited = device.create_buffer<unsigned>(count);
  auto dispatch = [&]() noexcept {
    stream << scheduler(visited).dispatch(count);
  };
  const auto timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch);
  psycles_bench::run_profile_scope(device, stream, bench_opt,
                                   "surface_sort_multi_bucket_wavefront", dispatch);

  psycles_bench::BenchCaseResult result{};
  result.kernel = "surface_sort_multi_bucket_wavefront";
  result.shape = std::to_string(count);
  result.block_size = 32u;
  result.dispatch_size = luisa::uint3{count, 1u, 1u};
  result.timing = timing;
  result.throughput = timing.median_ms > 0.0
                          ? static_cast<double>(count) / (timing.median_ms * 1.0e3)
                          : 0.0;
  result.unit = "Mitems/s";
  bool ok = true;
  if (!bench_opt.skip_verify) {
    std::vector<unsigned> host(count, 0u);
    stream << visited.copy_to(luisa::span{host}) << synchronize();
    for (unsigned i = 0u; i < count; ++i) {
      const auto m = (i * 7u + (i >> 4u)) % 5u;
      const auto expected = m == 4u ? 100u : (m + 1u);
      if (host[i] != expected) {
        std::cerr << "Multi-bucket wavefront mismatch at " << i << '\n';
        ok = false;
        break;
      }
    }
  }
  result.verified = !bench_opt.skip_verify && ok;
  result.correctness = ok ? "PASS" : "FAIL";
  result.cost_model_path =
      psycles_bench::bench_cost_model_path(device, "surface_sort_fused_bucket");
  results.push_back(std::move(result));
  return true;
}

[[nodiscard]] int run_benchmarks(Context &context, std::string_view backend,
                                 const psycles_bench::BenchOptions &bench_opt) {
  const auto selected = [&](std::string_view name) {
    return psycles_bench::bench_kernel_selected(bench_opt, name);
  };
  const auto names = context.backend_device_names(backend);
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  std::vector<psycles_bench::BenchCaseResult> results;
  const auto scale = bench_opt.scale != 0u ? bench_opt.scale : kDefaultScale;
  const auto small = std::min(kSmallBatch, scale);
  bool setup_ok = true;

  // 64 shaders over 262144 frames -> 4 Cycles partitions (256 composite keys),
  // exercising the multi-partition fused bucket/prefix/scatter path.
  constexpr unsigned kShaders = 64u;
  for (const auto name : {std::string_view{"surface_sort_fused_bucket"},
                          std::string_view{"surface_sort_fused_prefix"},
                          std::string_view{"surface_sort_fused_scatter"}}) {
    if (selected(name)) {
      setup_ok = run_handler_sort_case(device, stream, bench_opt, name, scale, scale,
                                       kShaders, true, results) && setup_ok;
    }
  }
  if (selected("surface_sort_fused_single_block")) {
    setup_ok = run_handler_sort_case(device, stream, bench_opt,
                                     "surface_sort_fused_single_block", small, small,
                                     kShaders, true, results) && setup_ok;
  }
  // Gathered selected-queue path (ungathered_scan=false) runs the production
  // bucket clear/hist + prefix + scatter fallback sequence on the same frames.
  for (const auto name : {std::string_view{"surface_sort_bucket_clear"},
                          std::string_view{"surface_sort_bucket_hist"},
                          std::string_view{"surface_sort_bucket_scatter"}}) {
    if (selected(name)) {
      setup_ok = run_handler_sort_case(device, stream, bench_opt, name, scale, scale,
                                       kShaders, false, results) && setup_ok;
    }
  }
  // >256 shaders disables the shared-memory fused handler and selects the
  // native radix sort pipeline (surface_sort_radix_*).
  constexpr unsigned kRadixShaders = 300u;
  for (const auto name : {std::string_view{"surface_sort_radix"},
                          std::string_view{"surface_sort_radix_psycles_surface_sort_histogram"},
                          std::string_view{"surface_sort_radix_psycles_surface_sort_histogram_accumulate"},
                          std::string_view{"surface_sort_radix_psycles_surface_sort_bucket_scatter"}}) {
    if (selected(name)) {
      setup_ok = run_handler_sort_case(device, stream, bench_opt, name, scale, scale,
                                       kRadixShaders, false, results) && setup_ok;
    }
  }
  if (selected("surface_sort_multi_bucket_wavefront")) {
    setup_ok = run_multi_bucket_wavefront_case(device, stream, bench_opt, scale, results) && setup_ok;
  }

  psycles_bench::print_bench_summary(results);
  bool json_ok = true;
  if (!bench_opt.json_path.empty()) {
 json_ok = psycles_bench::write_bench_json(
        bench_opt.json_path, backend,
        names.empty() ? "unknown" : std::string{names.front()},
        "psycles_luisa_cycles_surface_queue_tests", results);
    if (!json_ok) {
      std::cerr << "Failed to write benchmark JSON to " << bench_opt.json_path << '\n';
    }
  }
  const bool all_passed = std::all_of(results.begin(), results.end(), [](const auto &r) {
    return r.correctness == "PASS";
  });
  return setup_ok && all_passed && json_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace bench_detail

} // namespace

int main(int argc, char **argv) {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (bench_opt.list_only) {
    std::cout << "surface_sort_fused_bucket\nsurface_sort_fused_prefix\n"
                 "surface_sort_fused_scatter\nsurface_sort_fused_single_block\n"
                 "surface_sort_bucket_clear\nsurface_sort_bucket_hist\n"
                 "surface_sort_bucket_scatter\nsurface_sort_radix\n"
                 "surface_sort_radix_psycles_surface_sort_histogram\n"
                 "surface_sort_radix_psycles_surface_sort_histogram_accumulate\n"
                 "surface_sort_radix_psycles_surface_sort_bucket_scatter\n"
                 "surface_sort_multi_bucket_wavefront\n";
    return EXIT_SUCCESS;
  }
  if (bench_opt.enabled) {
    Context context{argv[0]};
    return bench_detail::run_benchmarks(
        context, argc > 1 ? argv[1] : "fallback", bench_opt);
  }
  Oracle oracle;
  if (!read_oracle(oracle)) {
    std::cerr << "Invalid Cycles HIP surface-queue oracle\n";
    return 1;
  }
  Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  auto stream = device.create_stream();
  auto scene = std::make_shared<SceneData>();

  // Two materials share a topology tag, but not Cycles shader identity.
  // The second instance uses a geometry image with material overrides baked
  // into its canonical Cycles primitive range, as the scene uploader does.
  const std::array geometries{GeometryGpu{.bindless_base = 0u, .material_count = 2u},
                              GeometryGpu{.bindless_base = 0u,
                                          .material_count = 2u,
                                          .source_primitive_offset = 2u},
                              GeometryGpu{.bindless_base = geometry_bindless_stride,
                                          .material_count = 2u,
                                          .primitive_kind = geometry_kind_curve}};
  const std::array instances{InstanceGpu{.geometry_index = 0u},
                             InstanceGpu{.geometry_index = 1u,
                                         .override_count = 2u,
                                         .source_primitive_offset = 2u},
                             InstanceGpu{.geometry_index = 2u}};
  const std::array materials{
      MaterialBindingGpu{.surface_tag = 1u, .source_shader_index = 12u},
      MaterialBindingGpu{.surface_tag = 1u, .source_shader_index = 19u}};
  const std::array overrides{
      MaterialBindingGpu{.surface_tag = 7u, .source_shader_index = 12u},
      MaterialBindingGpu{.surface_tag = 9u, .source_shader_index = 38u}};
  const std::array material_slots{0u, 1u};
  const std::array segments{
      CurveSegmentGpu{.key_begin = 0u, .curve_index_and_flags = 1u},
      CurveSegmentGpu{.key_begin = 0u, .curve_index_and_flags = 0u}};
  const std::array<unsigned, 4u> triangles{
      12u | psycles::render::shaders::identity::smooth_normal | psycles::render::shaders::identity::cast_shadow,
      19u | psycles::render::shaders::identity::cast_shadow,
      12u | psycles::render::shaders::identity::cast_shadow, 38u | psycles::render::shaders::identity::use_mis};
  const std::array curves{abi::KernelCurve{.shader_id = static_cast<int>(
                                               3u | psycles::render::shaders::identity::cast_shadow)},
                          abi::KernelCurve{.shader_id = static_cast<int>(
                                               6u | psycles::render::shaders::identity::use_mis)}};
  const std::array hits{CommittedHit{.inst = 0u, .prim = 0u, .hit_type = 1u},
                        CommittedHit{.inst = 0u, .prim = 1u, .hit_type = 1u},
                        CommittedHit{.inst = 1u, .prim = 0u, .hit_type = 1u},
                        CommittedHit{.inst = 1u, .prim = 1u, .hit_type = 1u},
                        CommittedHit{.inst = 2u, .prim = 1u, .hit_type = 2u},
                        CommittedHit{.inst = 2u, .prim = 0u, .hit_type = 2u}};

  scene->geometry_buffer = device.create_buffer<GeometryGpu>(geometries.size());
  scene->instance_buffer = device.create_buffer<InstanceGpu>(instances.size());
  scene->geometry_material_buffer =
      device.create_buffer<MaterialBindingGpu>(materials.size());
  scene->override_material_buffer =
      device.create_buffer<MaterialBindingGpu>(overrides.size());
  auto slot_buffer = device.create_buffer<unsigned>(material_slots.size());
  auto segment_buffer = device.create_buffer<CurveSegmentGpu>(segments.size());
  auto hit_buffer = device.create_buffer<CommittedHit>(hits.size());
  scene->heap = device.create_bindless_array(2u * geometry_bindless_stride);
  scene->heap.emplace_on_update(4u, slot_buffer);
  scene->heap.emplace_on_update(geometry_bindless_stride + 4u, slot_buffer);
  scene->heap.emplace_on_update(geometry_bindless_stride, segment_buffer);
  scene->shader_runtime = std::make_unique<ShaderRuntime>();
  scene->shader_runtime->compilation.kernel_shaders.resize(oracle.shaders);
  scene->shader_runtime->geometry = std::make_unique<GeometryRuntime>();
  auto &geometry = *scene->shader_runtime->geometry;
  geometry.triangle_shader_buffer = device.create_buffer<unsigned>(triangles.size());
  geometry.curve_buffer = device.create_buffer<abi::KernelCurve>(curves.size());
  stream << scene->geometry_buffer.copy_from(geometries.data())
         << scene->instance_buffer.copy_from(instances.data())
         << scene->geometry_material_buffer.copy_from(materials.data())
         << scene->override_material_buffer.copy_from(overrides.data())
         << slot_buffer.copy_from(material_slots.data())
         << segment_buffer.copy_from(segments.data()) << hit_buffer.copy_from(hits.data())
         << geometry.triangle_shader_buffer.primary.copy_from(triangles.data())
         << geometry.curve_buffer.primary.copy_from(curves.data()) << scene->heap.update()
         << synchronize();

  auto output = device.create_buffer<unsigned>(hits.size());
  std::array<unsigned, hits.size()> actual{};
  bool ok = check_partition_policy();
  if (surface_queue_key_range(*scene) != oracle.shaders) {
    std::cerr << "Native key range must preserve sparse shader-table identity\n";
    ok = false;
  }
  for (const auto plan :
       {ScenePrimitiveStagePlan{true, false}, ScenePrimitiveStagePlan{false, true},
        ScenePrimitiveStagePlan{true, true}}) {
    const auto stage = make_surface_queue_key_stage(plan);
    Kernel1D kernel = [&](Var<Buffer<CommittedHit>> input, BufferUInt out, UInt first) {
      const auto row = first + dispatch_x();
      const Var<CommittedHit> hit = input.read(row);
      out.write(row, stage->emit(scene, hit));
    };
    auto shader = device.compile(kernel);
    const auto first = plan.triangles ? 0u : 4u;
    const auto count = plan.mixed() ? 6u : (plan.triangles ? 4u : 2u);
    stream << shader(hit_buffer, output, first).dispatch(count)
           << output.copy_to(actual.data()) << synchronize();
    for (auto row = first; row < first + count; ++row) {
      const auto expected = oracle.rows[row].z;
      if (actual[row] != expected) {
        std::cerr << "row=" << row << " key=" << actual[row]
                  << " expected=" << expected << '\n';
        ok = false;
      }
    }
  }
  ok = check_scheduler(device, stream, oracle, 131073u, false) && ok;
  for (auto capacity : {65u, 131073u, 1048576u}) {
    ok = check_scheduler(device, stream, oracle, capacity, true) && ok;
  }
  ok = check_joint_surface_queue(device, stream, oracle) && ok;
  ok = check_multi_bucket_surface_routing(device, stream) && ok;
  ok = check_single_block_small_batch_sort(device, stream) && ok;
  ok = check_heavy_tail_barbershop_bucketing(device) && ok;
  if (ok) {
    std::cout << "Cycles surface queue shader identity passed\n";
  }
  return ok ? 0 : 1;
}
