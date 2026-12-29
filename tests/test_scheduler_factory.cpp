// SPDX-License-Identifier: Apache-2.0
#include "../src/render/schedule/coro/scheduler_factory.h"

#include <luisa/dsl/sugar.h>
#include <luisa/luisa-compute.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using namespace luisa::compute;
namespace sched = psycles::render::detail::scheduler;

struct FactoryExtHandler final : luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler {
  Shader1D<ByteBuffer, Buffer<uint>, uint, uint> shader;
  uint visits{0u};

  FactoryExtHandler(luisa::compute::coro::WavefrontCoroExtensionPrepareContext &ctx,
                    const luisa::compute::coro::WavefrontCoroExtensionStage &stage) {
    auto *desc = &ctx.frame_desc;
    auto *val = &stage.binding("val");
    auto fields = stage.dataflow->reconstruct_slots;
    auto writes = stage.dataflow->required_def.slots;
    Kernel1D k = [desc, val, fields, writes, layout = ctx.frame_layout,
                  soa = ctx.global_memory_soa](
                     ByteBufferVar storage, BufferUInt indices,
                     UInt capacity, UInt count) noexcept {
      auto x = dispatch_x();
      $if(x >= count) { $return(); };
      auto slot = indices.read(x);
      auto frame = CoroFrame::create(desc);
      coro_frame_load_into(frame, storage, slot, capacity, layout, soa,
                           luisa::span{fields}, false, false);
      val->write<uint>(frame, val->read<uint>(frame) + 50u);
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
} // namespace

int main(int argc, char **argv) {
  Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  auto stream = device.create_stream();

  constexpr std::uint32_t kLanes = 128u;
  auto out_buf = device.create_buffer<uint>(kLanes);

  // 1. All 4 scheduler kinds via polymorphic make_coro_scheduler on a $spawn coroutine.
  Coroutine<void(Buffer<uint>)> spawn_coro = [](BufferUInt out) noexcept {
    UInt tid = dispatch_id().x;
    UInt shared = tid * 5u + 3u;
    $suspend("pre_spawn");
    UInt a = 0u;
    UInt b = 0u;
    $spawn {
      $job("branch_a") {
        $suspend("a_mid");
        a = shared + 11u;
      };
      $job("branch_b") {
        $suspend("b_mid");
        b = shared * 2u + 7u;
      };
    };
    out.write(tid, a + b);
  };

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
    auto scheduler = sched::make_coro_scheduler(device, spawn_coro, cfg);
    if (kind == sched::SchedulerKind::fused) {
      auto &fused = static_cast<luisa::compute::coro::FusedCoroScheduler<Buffer<uint>> &>(*scheduler);
      if (fused.uses_cut_runtime() || fused.compiled_shader_count() != 1u) {
        std::cerr << "FusedCoroScheduler zero-cut 1-shader invariant violated.\n";
        return 1;
      }
    }
    std::vector<uint> got(kLanes, 0u);
    stream << out_buf.copy_from(got.data()) << synchronize();
    stream << (*scheduler)(out_buf).dispatch(kLanes)
           << out_buf.copy_to(got.data()) << synchronize();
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

  // 2. Cut-capable schedulers (fused & wavefront) with an extension stage.
  Coroutine<void(Buffer<uint>)> ext_coro = [](BufferUInt out) noexcept {
    UInt tid = dispatch_id().x;
    UInt v = tid + 1u;
    $if((tid & 3u) == 0u) {
      $suspend("ext_cut", coro_stage("psycles.test.factory_add").read_write("val", v));
    };
    out.write(tid, v);
  };
  for (const auto kind : {sched::SchedulerKind::fused, sched::SchedulerKind::wavefront}) {
    sched::SchedulerFactoryConfig cfg{};
    cfg.kind = kind;
    cfg.frame_capacity = 32u;
    cfg.block_size = 64u;
    auto scheduler = sched::make_coro_scheduler(device, ext_coro, cfg);
    auto register_fn = [&](auto &typed) {
      typed.register_extension_handler(
          stream,
          [](luisa::compute::coro::WavefrontCoroExtensionPrepareContext &ctx,
             const luisa::compute::coro::WavefrontCoroExtensionStage &stage)
              -> luisa::unique_ptr<luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler> {
            if (stage.extension != nullptr &&
                stage.extension->schema() == "psycles.test.factory_add") {
              return luisa::make_unique<FactoryExtHandler>(ctx, stage);
            }
            return nullptr;
          });
    };
    if (kind == sched::SchedulerKind::fused) {
      register_fn(static_cast<luisa::compute::coro::FusedCoroScheduler<Buffer<uint>> &>(*scheduler));
    } else {
      register_fn(static_cast<luisa::compute::coro::WavefrontCoroScheduler<Buffer<uint>> &>(*scheduler));
    }
    std::vector<uint> got(kLanes, 0u);
    stream << out_buf.copy_from(got.data()) << synchronize();
    stream << (*scheduler)(out_buf).dispatch(kLanes)
           << out_buf.copy_to(got.data()) << synchronize();
    for (std::uint32_t t = 0u; t < kLanes; ++t) {
      const uint expected = (t + 1u) + ((t & 3u) == 0u ? 50u : 0u);
      if (got[t] != expected) {
        std::cerr << "Cut scheduler '" << sched::scheduler_kind_name(kind) << "' mismatch at " << t
                  << ": got=" << got[t] << " expected=" << expected << '\n';
        return 1;
      }
    }
  }

  std::cout << "[PASS] scheduler_factory 4-scheduler parity + fused zero-cut/ext checks\n";
  return 0;
}
