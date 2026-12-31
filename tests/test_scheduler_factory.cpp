// SPDX-License-Identifier: Apache-2.0
#include "../src/render/schedule/coro/frame_io.h"
#include "../src/render/schedule/coro/scheduler_factory.h"
#include "../src/render/schedule/coro/subpath_program.h"
#include "../src/render/schedule/coro/residency_request.h"

#include <luisa/dsl/sugar.h>
#include <luisa/luisa-compute.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace luisa::compute;
namespace sched = psycles::render::detail::scheduler;

struct FactoryExtHandler final : luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler {
  Shader1D<ByteBuffer, Buffer<uint>, uint, uint> shader;
  uint &visits;

  FactoryExtHandler(luisa::compute::coro::WavefrontCoroExtensionPrepareContext &ctx,
                    const luisa::compute::coro::WavefrontCoroExtensionStage &stage,
                    uint &frames) : visits{frames} {
    auto *desc = &ctx.frame_desc;
    auto *val = &stage.binding("val");
    const sched::ResidencyRequest request{ctx, *val};
    auto key = request.shader_key();
    if (!std::holds_alternative<sched::RequestShaderKey::Column>(key.address) ||
        key != request.shader_key()) {
      throw std::runtime_error{"A direct uint key failed structural reuse"};
    }
    ++std::get<sched::RequestShaderKey::Column>(key.address).stride;
    if (key == request.shader_key()) {
      throw std::runtime_error{"Residency request ignored its physical addressing"};
    }
    auto fields = stage.dataflow->reconstruct_slots;
    auto writes = stage.dataflow->required_def.slots;
    Kernel1D k = [desc, val, request, fields, writes, layout = ctx.frame_layout,
                  soa = ctx.global_memory_soa](
                     ByteBufferVar storage, BufferUInt indices,
                     UInt capacity, UInt count) noexcept {
      auto x = dispatch_x();
      $if(x >= count) { $return(); };
      auto slot = indices.read(x);
      auto frame = CoroFrame::create(desc);
      coro_frame_load_into(frame, storage, slot, capacity, layout, soa,
                           luisa::span{fields}, false, false);
      const auto id = request(storage, slot, capacity);
      val->write<uint>(frame, ite(id == val->read<uint>(frame), id + 50u, 0xdeadbeefu));
      coro_frame_store(storage, slot, capacity, frame, layout, soa,
                       luisa::span{writes}, false, false);
    };
    shader = ctx.device.compile(k);
  }
  [[nodiscard]] luisa::string_view name() const noexcept override { return "factory-ext-add"; }
  [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
  void dispatch(const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
    visits += ctx.frame_count;
    if (ctx.command_list != nullptr) {
      *ctx.command_list << shader(ctx.frame_buffer, ctx.frame_indices,
                                  ctx.frame_capacity, ctx.frame_count)
                               .dispatch(ctx.frame_count);
    } else {
      ctx.stream << shader(ctx.frame_buffer, ctx.frame_indices,
                           ctx.frame_capacity, ctx.frame_count)
                        .dispatch(ctx.frame_count);
    }
  }
};

// Keep the cache I/O out of this check. Each cache can claim only its own
// synthetic read/write stage, through the same binder used for replay.
struct CacheProbe {
  luisa::string_view schema;
  uint registrations{};
  uint visits{};

  [[nodiscard]] coro::CoroExtensionMemoryBinding extension_memory_binding() const noexcept {
    return {.schema = schema};
  }

  auto make_wavefront_extension_handler() {
    ++registrations;
    return [this](coro::WavefrontCoroExtensionPrepareContext &ctx,
                  const coro::WavefrontCoroExtensionStage &stage)
               -> luisa::unique_ptr<coro::WavefrontCoroSchedulerExtensionHandler> {
      if (stage.extension && stage.extension->schema() == schema) {
        return luisa::make_unique<FactoryExtHandler>(ctx, stage, visits);
      }
      return nullptr;
    };
  }
};

struct ProbeScene {
  CacheProbe *virtual_texture_cache;
  CacheProbe *ooc_accel_cache;
  CacheProbe *ooc_instance_partition_cache;
};

// Inspect the factory's base type. These programs have no async batches,
// and the caller-owned output buffer must never enter the scheduler's total.
bool check_memory(const coro::CoroScheduler<Buffer<uint>> &scheduler,
                  sched::SchedulerKind kind, bool has_extensions,
                  const coro::CoroSchedulerDeviceMemoryUsage &before) {
  const auto usage = scheduler.device_memory_usage();
  const bool empty = kind == sched::SchedulerKind::state_machine ||
                     (kind == sched::SchedulerKind::fused && !has_extensions);
  std::cout << sched::scheduler_kind_name(kind) << " frames=" << usage.frame_bytes
            << " other=" << usage.other_resident_bytes << " peak=" << usage.peak_bytes() << '\n';
  if (usage != before || usage.dispatch_transient_peak_bytes != 0u ||
      usage.peak_bytes() != usage.resident_bytes() ||
      usage.resident_bytes() != usage.frame_bytes + usage.other_resident_bytes) {
    return false;
  }
  if (empty) {
    return usage.resident_bytes() == 0u;
  }
  return usage.frame_bytes != 0u && usage.other_resident_bytes != 0u;
}
} // namespace

int main(int argc, char **argv) {
  // The exact peak includes child frame tiles, queue metadata and the maximum
  // live batch of temporary work. A partially filled tile still costs a page.
  const auto quote = [](std::uint32_t count) {
    return coro::CoroSchedulerDeviceMemoryUsage{
        .frame_bytes = 16ull * count + 64ull * ((count + 7u) / 8u),
        .other_resident_bytes = 4ull * count,
        .dispatch_transient_peak_bytes = 48ull};
  };
  const auto limit = quote(17u).peak_bytes();
  for (const auto [requested, minimum, available, expected] :
       std::array<std::array<std::uint64_t, 4>, 5>{{
           {47u, 3u, limit, 17u}, {47u, 3u, limit - 1u, 16u},
           {47u, 3u, 1u, 3u}, {2u, 3u, 1u, 2u}, {47u, 3u, UINT64_MAX, 47u}}}) {
    const auto plan = sched::plan_wavefront_pool(
        static_cast<unsigned>(requested), static_cast<unsigned>(minimum),
        available, quote);
    if (plan.capacity != expected ||
        plan.memory != quote(static_cast<unsigned>(expected))) {
      std::cerr << "Wavefront pool admission mismatch at " << available << '\n';
      return 1;
    }
  }
  Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  auto stream = device.create_stream();

  constexpr std::uint32_t kLanes = 128u;
  auto out_buf = device.create_buffer<uint>(kLanes);

  // Every selected lane reaches exactly one cut and must resume once. With
  // all three stages enabled, 56 spills must pass through just 32 slots.
  auto check_frames = [](const coro::FusedCoroScheduler<Buffer<uint>> &scheduler, uint expected) {
    const auto &stats = scheduler.last_dispatch_stats();
    std::cout << "fused expected=" << expected << " entries=" << stats.entry_dispatched
              << " spills=" << stats.cut_spills << " extensions=" << stats.extension_count
              << " resumes=" << stats.resumed_count << '\n';
    return stats.collected && stats.used_zero_cut_kernel == (expected == 0u) &&
           stats.entry_dispatched == kLanes && stats.cut_spills == expected &&
           stats.extension_count == expected && stats.resumed_count == expected;
  };

  // Admission is still legal when specialization removes the only
  // secondary ray. Keep real refill points and fail unknown names.
  {
    Coroutine<void(Buffer<uint>)> program = [](BufferUInt out) noexcept {
      Bool advance = false;
      $while(advance) {
        $suspend("secondary");
        advance = false;
      };
      $suspend("reachable");
      out.write(dispatch_id().x, 1u);
    };
    coro::WavefrontCoroScheduler<Buffer<uint>>::Config config;
    if (program.graph().node_by_name("secondary", 0u) ||
        !sched::resolve_subpath_refill(program, config, "secondary") ||
        !config.refill_continuations.empty() ||
        sched::resolve_subpath_refill(program, config, "typo") ||
        !sched::resolve_subpath_refill(program, config, "reachable") ||
        config.refill_continuations.size() != 1u || config.refill_continuations.front() != "reachable") {
      std::cerr << "Invalid refill selection after specialization\n";
      return 1;
    }
  }

  // Child domains require a scheduler supporting spawn and join.
  Coroutine<void(Buffer<uint>)> spawn_coro = [](BufferUInt out) noexcept {
    UInt tid = dispatch_id().x;
    UInt shared = tid * 5u + 3u;
    $suspend("pre_spawn");
    UInt a = 0u;
    UInt b = 0u;
    $await {
      $async("branch_a") {
        $suspend("a_mid");
        a = shared + 11u;
      };
      $async("branch_b") {
        $suspend("b_mid");
        b = shared * 2u + 7u;
      };
    };
    out.write(tid, a + b);
  };
  if (sched::recorded_root_cut(spawn_coro.function(), "a_mid") ||
      !sched::recorded_root_cut(spawn_coro.function(), "pre_spawn")) {
    std::cerr << "Refill selection confused task and root cut names\n";
    return 1;
  }

  constexpr std::array<sched::SchedulerKind, 4u> kKinds{
      sched::SchedulerKind::state_machine,
      sched::SchedulerKind::persistent_threads,
      sched::SchedulerKind::fused,
      sched::SchedulerKind::wavefront,
  };
  for (const auto kind : kKinds) {
    sched::SchedulerFactoryConfig cfg{};
    cfg.kind = kind;
    cfg.frame_capacity = 32u;
    cfg.child_frame_capacity = 16u;
    cfg.block_size = 64u;
    cfg.report_stats = kind == sched::SchedulerKind::fused;
    CacheProbe vt{"psycles.test.factory_add"};
    ProbeScene scene{&vt, nullptr, nullptr};
    const sched::ReplayStages stages{.textures = kind == sched::SchedulerKind::fused};
    const auto static_quote = sched::quote_coro_scheduler_memory(
        device, spawn_coro, cfg, stages.memory_bindings(scene));
    auto scheduler = sched::make_coro_scheduler(device, spawn_coro, cfg, stream, stages, scene);
    if (kind == sched::SchedulerKind::wavefront) {
      const auto &wavefront = dynamic_cast<const coro::WavefrontCoroScheduler<Buffer<uint>> &>(*scheduler);
      sched::log_frame_io("factory_spawn", spawn_coro, wavefront);
    }
    if (kind == sched::SchedulerKind::fused) {
      // The scene has virtual textures, but this particular program has no
      // extension sites. Binding before its first dispatch must be a no-op.
      auto &fused = static_cast<luisa::compute::coro::FusedCoroScheduler<Buffer<uint>> &>(*scheduler);
      if (fused.uses_cut_runtime() || fused.compiled_shader_count() != 1u) {
        std::cerr << "FusedCoroScheduler zero-cut 1-shader invariant violated.\n";
        return 1;
      }
    }
    const auto planned = scheduler->planned_device_memory_usage();
    scheduler->finalize();
    const auto memory = scheduler->device_memory_usage();
    if (static_quote != planned || planned != memory) {
      std::cerr << "Pre-allocation memory quote mismatch for '" << sched::scheduler_kind_name(kind)
                << "' spawn program: quote=(" << static_quote.frame_bytes << ','
                << static_quote.other_resident_bytes << ','
                << static_quote.dispatch_transient_peak_bytes << ") planned=("
                << planned.frame_bytes << ',' << planned.other_resident_bytes << ','
                << planned.dispatch_transient_peak_bytes << ") live=(" << memory.frame_bytes << ','
                << memory.other_resident_bytes << ',' << memory.dispatch_transient_peak_bytes
                << ")\n";
      return 1;
    }
    std::vector<uint> got(kLanes, 0u);
    stream << out_buf.copy_from(got.data()) << synchronize();
    stream << (*scheduler)(out_buf).dispatch(kLanes)
           << out_buf.copy_to(got.data()) << synchronize();
    if (!check_memory(*scheduler, kind, false, memory)) {
      std::cerr << "Unexpected scheduler memory for the spawn program\n";
      return 1;
    }
    if (kind == sched::SchedulerKind::fused &&
        !check_frames(static_cast<const coro::FusedCoroScheduler<Buffer<uint>> &>(*scheduler), 0u)) {
      std::cerr << "Zero-cut Fused dispatch recorded unexpected frame activity\n";
      return 1;
    }
    for (std::uint32_t t = 0u; t < kLanes; ++t) {
      const uint s = t * 5u + 3u;
      const uint expected = (s + 11u) + (s * 2u + 7u);
      if (got[t] != expected) {
        std::cerr << "Scheduler '" << sched::scheduler_kind_name(kind) << "' mismatch at " << t
                  << ": got=" << got[t] << " expected=" << expected << '\n';
        return 1;
      }
    }
  }

  // Graph scheduling consumes a single continuation graph. Require a
  // non-divisible capacity and enough work to exercise queue refills.
  {
    Coroutine<void(Buffer<uint>)> graph_coro = [](BufferUInt out) noexcept {
      const UInt tid = dispatch_id().x;
      const UInt value = tid * 3u + 7u;
      $suspend("shade");
      out.write(tid, value + 1u);
    };
    sched::SchedulerFactoryConfig cfg{};
    cfg.kind = sched::SchedulerKind::graph_wavefront;
    cfg.frame_capacity = 47u;
    cfg.block_size = 32u;
    cfg.refill_continuations = {"shade"};
    const auto quote = sched::quote_coro_scheduler_memory(
        device, graph_coro, cfg);
    auto scheduler = sched::make_coro_scheduler(device, graph_coro, cfg);
    if (quote != scheduler->planned_device_memory_usage()) {
      std::cerr << "GraphWavefront planned allocation mismatch\n";
      return 1;
    }
    scheduler->finalize();
    std::vector<uint> got(kLanes, 0u);
    stream << out_buf.copy_from(got.data()) << synchronize();
    stream << (*scheduler)(out_buf).dispatch(kLanes)
           << out_buf.copy_to(got.data()) << synchronize();
    if (!check_memory(*scheduler, cfg.kind, false, quote)) {
      std::cerr << "GraphWavefront live allocation mismatch\n";
      return 1;
    }
    for (uint tid = 0u; tid < kLanes; ++tid) {
      if (got[tid] != tid * 3u + 8u) {
        std::cerr << "GraphWavefront value mismatch at " << tid << '\n';
        return 1;
      }
    }
  }

  // Different lane counts make misrouted or dropped bindings visible.
  using Stages = sched::ReplayStages;
  auto check_bindings = [&](sched::SchedulerKind kind, Stages enabled) {
    Coroutine<void(Buffer<uint>)> ext_coro = [enabled](BufferUInt out) noexcept {
      UInt tid = dispatch_id().x;
      UInt v = tid + 1u;
      if (enabled.textures) {
        $if((tid & 3u) == 0u) {
          $suspend("ext_cut", coro_stage("psycles.test.factory_add").read_write("val", v));
        };
      }
      if (enabled.geometry) {
        $if((tid & 7u) == 1u) {
          $suspend("geometry_cut", coro_stage("psycles.test.geometry").read_write("val", v));
        };
      }
      if (enabled.partitions) {
        $if((tid & 15u) == 2u) {
          $suspend("partition_cut", coro_stage("psycles.test.partition").read_write("val", v));
        };
      }
      out.write(tid, v);
    };
    sched::SchedulerFactoryConfig cfg{};
    cfg.kind = kind;
    cfg.frame_capacity = 32u;
    cfg.block_size = 64u;
    cfg.report_stats = kind == sched::SchedulerKind::fused;
    CacheProbe vt{"psycles.test.factory_add"};
    CacheProbe geometry{"psycles.test.geometry"};
    CacheProbe partitions{"psycles.test.partition"};
    ProbeScene scene{&vt, &geometry, &partitions};
    const auto static_quote = sched::quote_coro_scheduler_memory(
        device, ext_coro, cfg, enabled.memory_bindings(scene));
    auto scheduler = sched::make_coro_scheduler(device, ext_coro, cfg, stream, enabled, scene);
    if (vt.registrations != enabled.textures || geometry.registrations != enabled.geometry ||
        partitions.registrations != enabled.partitions) {
      std::cerr << "Unexpected cache registration counts " << vt.registrations << ", "
                << geometry.registrations << ", " << partitions.registrations << '\n';
      return false;
    }
    const auto planned = scheduler->planned_device_memory_usage();
    scheduler->finalize();
    const auto memory = scheduler->device_memory_usage();
    if (static_quote != planned || planned != memory) {
      std::cerr << "Pre-allocation memory quote mismatch for '" << sched::scheduler_kind_name(kind)
                << "' replay program: quote=(" << static_quote.frame_bytes << ','
                << static_quote.other_resident_bytes << ','
                << static_quote.dispatch_transient_peak_bytes << ") planned=("
                << planned.frame_bytes << ',' << planned.other_resident_bytes << ','
                << planned.dispatch_transient_peak_bytes << ") live=(" << memory.frame_bytes << ','
                << memory.other_resident_bytes << ',' << memory.dispatch_transient_peak_bytes
                << ")\n";
      return false;
    }
    std::vector<uint> got(kLanes, 0u);
    stream << out_buf.copy_from(got.data()) << synchronize();
    stream << (*scheduler)(out_buf).dispatch(kLanes)
           << out_buf.copy_to(got.data()) << synchronize();
    if (!check_memory(*scheduler, kind, true, memory)) {
      std::cerr << "Unexpected scheduler memory for the replay program\n";
      return false;
    }
    for (std::uint32_t t = 0u; t < kLanes; ++t) {
      const bool hit = (enabled.textures && (t & 3u) == 0u) ||
                       (enabled.geometry && (t & 7u) == 1u) ||
                       (enabled.partitions && (t & 15u) == 2u);
      const uint expected = (t + 1u) + (hit ? 50u : 0u);
      if (got[t] != expected) {
        std::cerr << "Cut scheduler '" << sched::scheduler_kind_name(kind) << "' mismatch at " << t
                  << ": got=" << got[t] << " expected=" << expected << '\n';
        return false;
      }
    }
    if (vt.visits != (enabled.textures ? kLanes / 4u : 0u) ||
        geometry.visits != (enabled.geometry ? kLanes / 8u : 0u) ||
        partitions.visits != (enabled.partitions ? kLanes / 16u : 0u)) {
      std::cerr << sched::scheduler_kind_name(kind) << " replay frame counts "
                << vt.visits << ", " << geometry.visits << ", " << partitions.visits << '\n';
      return false;
    }
    return kind != sched::SchedulerKind::fused ||
           check_frames(static_cast<const coro::FusedCoroScheduler<Buffer<uint>> &>(*scheduler),
                        vt.visits + geometry.visits + partitions.visits);
  };
  for (const auto kind : {sched::SchedulerKind::fused, sched::SchedulerKind::wavefront}) {
    for (uint mask = 1u; mask < 8u; ++mask) {
      const Stages enabled{.textures = (mask & 1u) != 0u, .geometry = (mask & 2u) != 0u,
                           .partitions = (mask & 4u) != 0u};
      if (!check_bindings(kind, enabled)) {
        std::cerr << sched::scheduler_kind_name(kind) << " replay mask " << mask << " failed\n";
        return 1;
      }
    }
    std::cout << sched::scheduler_kind_name(kind) << " replay masks 1..7 passed\n";
  }

  std::cout << "[PASS] scheduler_factory 5 schedulers, spawn, graph refill and replay masks\n";
  return 0;
}
