#include "coro_replay_checks.h"
#include "../src/render/integrators/transport/bidir/visibility.h"
#include "../src/render/schedule/coro/residency_contract.h"

#include <luisa/coro/schedulers/fused.h>
#include <luisa/coro/schedulers/persistent_threads.h>
#include <luisa/coro/schedulers/state_machine.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>
#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace psycles::test_support::custom_replay {
namespace {

using luisa::uint;
using namespace luisa::compute;
using namespace luisa::compute::coro;

bool check_connection_visibility(Device &device) {
  namespace detail = psycles::render::detail;
  constexpr uint count = 37u;
  auto record = [](detail::PathCoroutineCutPolicy cuts, BufferUInt &results) {
    const UInt lane = dispatch_id().x;
    Var<detail::RenderKernelParameters> params{};
    params.sample_clamp_direct = 1.0f;
    params.sample_clamp_indirect = 3.0f;
    const auto query = detail::bidir::record_visibility_query(
        params, false, cuts, [&](const auto &ray, Float3 &rgb, const UInt2 &key) {
          // A wait for a material must keep both the segment and its immutable
          // address. A lane which already checked visibility must never enter.
          detail::maybe_suspend(cuts, "connection_material");
          const Bool match = (key.y == key.x + 7u) & (ray.history.x == key.x) &
                             (ray.t_max == 2.0f);
          rgb *= select(0.0f, 0.5f, match);
        });
    Var<detail::bidir::VisibilityRay> ray{};
    ray.history = make_uint2(lane, 0u);
    ray.t_max = select(0.0f, 2.0f, (lane & 1u) != 0u);
    const auto rgb = query(ray, make_float3(4.0f, 0.0f, 0.0f), (lane >> 1u) & 1u,
                           make_uint2(lane, lane + 7u));
    results.write(lane, rgb.x.cast<uint>());
  };
  Coroutine<void(Buffer<uint>)> coro = [&](BufferUInt out) {
    record(detail::PathCoroutineCutPolicy::staged, out);
  };
  if (!coro.graph().spawn_edges().empty()) { return false; }
  Kernel1D serial = [&](BufferUInt out) {
    record(detail::PathCoroutineCutPolicy::none, out);
  };
  auto reference = device.compile(serial);
  WavefrontCoroScheduler wave{device, coro, WavefrontCoroSchedulerConfig{
      .thread_count = 16u, .report_stats = true, .execution_block_size = 32u}};
  auto stream = device.create_stream();
  auto output = device.create_buffer<uint>(count);
  std::array<uint, count> actual{}, expected{}, clear{};
  stream << reference(output).dispatch(count) << output.copy_to(expected.data())
         << output.copy_from(clear.data()) << synchronize();
  stream << wave(output).dispatch(count)
         << output.copy_to(actual.data()) << synchronize();
  for (uint i = 0u; i < count; ++i) {
    const uint wanted = (i & 2u) == 0u ? 1u : ((i & 1u) ? 2u : 3u);
    if (actual[i] != wanted || expected[i] != wanted) { return false; }
  }
  auto &stats = wave.last_dispatch_stats();
  std::uint64_t queries = 0u, material = 0u;
  for (const auto &node : stats.continuations) {
    if (node.name == detail::path_transition::intersect_shadow) { queries += node.executed_count; }
    if (node.name == "connection_material") { material += node.executed_count; }
  }
  std::cout << "[visibility] paths=" << stats.generated_count << " rays=" << queries
            << " material=" << material << '\n';
  return stats.generated_count == count && queries == count / 2u && material == queries;
}

bool check_residency_sites() {
  namespace schedule = psycles::render::detail::scheduler;
  for (auto contract : schedule::request_contracts) {
    for (bool child : {false, true}) {
      for (uint mode = 0u; mode != 5u; ++mode) {
        Coroutine<void(Buffer<uint>)> graph = [=](BufferUInt out) {
          UInt tid = dispatch_id().x;
          UInt key = tid + 1u;
          auto wait = [&](uint failure) {
            auto name = luisa::string{contract.continuation};
            auto schema = luisa::string{contract.schema};
            auto binding = luisa::string{contract.binding};
            if (failure == 1u) { schema = "test.unrelated"; }
            if (failure == 2u) { binding = "wrong_key"; }
            const auto version = failure == 3u ? 2u : 1u;
            if (failure == 4u) {
              Float wrong_type = cast<float>(key);
              $suspend(name.c_str(), coro_stage(schema, version).read(binding, wrong_type));
            } else {
              $suspend(name.c_str(), coro_stage(schema, version).read(binding, key));
            }
          };
          wait(0u);
          if (child) {
            $await {
              $async("first") { out.write(tid * 2u, key); };
              $async("second") {
                wait(mode);
                out.write(tid * 2u + 1u, key);
              };
            };
          } else {
            wait(mode);
            out.write(tid, key);
          }
        };
        const auto &g = graph.graph();
        const auto *error = schedule::invalid_request_site(g);
        if ((error == nullptr) != (mode == 0u)) { return false; }
        if (error && g.node(error->to_index).domain_id != static_cast<std::size_t>(child)) {
          return false;
        }
      }
    }
  }
  return true;
}

bool check_writeback(Device &device, bool spawn, bool suspend_inside) {
  // The two calls share a formal argument but write distinct parent captures.
  Callable<void(uint &)> bump = [=](UInt &value) {
    if (suspend_inside) {
      $suspend("bump");
    }
    value = value + 10u;
  };
  Coroutine<void(Buffer<uint>)> task = [&](BufferUInt output) {
    UInt lane = dispatch_id().x;
    UInt a = lane + 1u;
    UInt b = lane + 100u;
    auto update = [&] {
      $suspend("child");
      bump(a);
      bump(b);
    };
    if (spawn) {
      dsl::await_().async("update", update);
    } else {
      update();
    }
    output.write(2u * lane, a);
    output.write(2u * lane + 1u, b);
  };

  constexpr uint count = 31u;
  auto stream = device.create_stream();
  auto buffer = device.create_buffer<uint>(2u * count);
  auto check = [&](std::string_view name, auto &&scheduler) {
    std::array<uint, 2u * count> values{};
    stream << buffer.copy_from(values.data()) << synchronize();
    stream << scheduler(buffer).dispatch(count) << buffer.copy_to(values.data()) << synchronize();
    uint wrong = 0u;
    for (uint i = 0u; i < count; ++i) {
      if (values[2u * i] != i + 11u || values[2u * i + 1u] != i + 110u) {
        if (wrong++ == 0u) {
          std::cout << "lane " << i << " expected (" << i + 11u << ", " << i + 110u
                    << ") got (" << values[2u * i] << ", " << values[2u * i + 1u] << ")\n";
        }
      }
    }
    std::cout << name << " spawn=" << spawn << " suspend_inside=" << suspend_inside
              << " wrong=" << wrong << '/' << count << '\n';
    return wrong == 0u;
  };
  bool ok = check("wavefront", WavefrontCoroScheduler{device, task, WavefrontCoroSchedulerConfig{
      .thread_count = 16u, .execution_block_size = 32u, .child_frame_capacity = 7u}});
  if (!spawn) {
    return ok;
  }
  ok &= check("state_machine", StateMachineCoroScheduler{device, task});
  ok &= check("persistent", PersistentThreadsCoroScheduler{
      device, task, PersistentThreadsCoroSchedulerConfig{.thread_count = 32u, .block_size = 32u}});
  ok &= check("fused", FusedCoroScheduler{device, task, FusedCoroSchedulerConfig{
      .thread_count = 16u, .child_frame_capacity = 7u, .execution_block_size = 32u}});
  return ok;
}

using Ticket = WavefrontCoroAsyncBatchTicket;
enum class AsyncCase { stale, wrong_slot, fifo, shared_domain, independent_domains, limited_domains };
using SlotOwners = std::array<uint, 2>;

struct AsyncCounts {
  uint scheduler_slots{};
  uint invalid_snapshots{};
  uint reported_slots{};
  std::uint64_t live_indices{};
  std::uint64_t peak_indices{};
  uint frame_capacity{};
  uint submitted{};
  uint frames{};
  uint even_frames{};
  uint published{};
  uint invalid{};
  uint reused{};
  uint peak{};
  uint collisions{};
  uint premature{};
  uint mismatched{};
  std::array<SlotOwners, 2> caches{};
  bool injected_poll{};
  bool injected_wait{};
};

// No worker thread or timing dependency. One slot exercises unrelated poll
// and wait notifications on separate batches. With two slots, retire in FIFO
// order so the first slot becomes available while the second is still busy.
class TicketProbe final : public WavefrontCoroSchedulerExtensionHandler {
  AsyncCounts &_counts;
  AsyncCase _case;
  SlotOwners &_owners;
  std::vector<Ticket> _pending;
  Ticket _previous{};
  bool _ready{};

  bool inject_notifications() const noexcept {
    return _case == AsyncCase::stale || _case == AsyncCase::wrong_slot;
  }

  void unrelated_ticket(Ticket &ticket) const noexcept {
    ticket = _previous;
    if (_case == AsyncCase::wrong_slot) {
      ticket = _pending.front();
      ++ticket.slot_index;
    }
  }

public:
  TicketProbe(AsyncCounts &counts, AsyncCase scenario, SlotOwners &owners) noexcept
      : _counts{counts}, _case{scenario}, _owners{owners} {}

  luisa::string_view name() const noexcept override { return "ticket-probe"; }
  WavefrontCoroExtensionExecution execution() const noexcept override {
    return WavefrontCoroExtensionExecution::blocking_async;
  }
  bool supports_command_list() const noexcept override { return true; }
  luisa::string_view async_domain() const noexcept override {
    return _case == AsyncCase::shared_domain ? "test.shared_cache" : "";
  }
  uint max_async_in_flight_batches() const noexcept override {
    return _case == AsyncCase::fifo ? 2u : 1u;
  }

  bool submit_async(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
    if (_counts.scheduler_slots != 0u) {
      const auto &snapshot = ctx.scheduler_snapshot;
      if (!snapshot.valid || snapshot.max_async_batch_slots != _counts.scheduler_slots ||
          snapshot.in_flight_async_batches > snapshot.max_async_batch_slots) {
        ++_counts.invalid_snapshots;
        _counts.reported_slots = snapshot.max_async_batch_slots;
      }
    }
    ++_counts.submitted;
    _counts.frames += ctx.frame_count;
    _counts.live_indices += ctx.frame_count;
    _counts.peak_indices = std::max(_counts.peak_indices, _counts.live_indices);
    _counts.frame_capacity = std::max(_counts.frame_capacity, ctx.frame_capacity);
    if (ctx.stage.extension->schema() == "test.async.even") {
      _counts.even_frames += ctx.frame_count;
    }
    const auto ticket = ctx.async_ticket;
    if (!ticket.valid() || ticket.slot_index >= max_async_in_flight_batches()) {
      ++_counts.invalid;
    }
    if (_counts.published > 0u && ticket == _previous) {
      ++_counts.reused;
    }
    // The backing cache owns the slots, including when two handlers share it.
    if (ticket.slot_index < _owners.size() && _owners[ticket.slot_index]++ != 0u) {
      ++_counts.collisions;
    }
    _pending.push_back(ticket);
    _counts.peak = std::max(_counts.peak, _counts.submitted - _counts.published);
    return true;
  }

  bool poll_async_ready(Ticket &ticket) noexcept override {
    if (!inject_notifications() || _pending.empty() || _ready ||
        _counts.published == 0u || _counts.injected_poll) {
      return false;
    }
    _counts.injected_poll = true;
    unrelated_ticket(ticket);
    return true;
  }

  bool wait_async_any(Ticket &ticket) noexcept override {
    if (_pending.empty()) {
      return false;
    }
    if (inject_notifications() && _counts.published >= 2u && !_counts.injected_wait) {
      _counts.injected_wait = true;
      unrelated_ticket(ticket);
      return true;
    }
    _ready = true;
    ticket = _pending.front();
    return true;
  }

  void publish_async(const WavefrontCoroAsyncPublishContext &ctx) noexcept override {
    ++_counts.published;
    _counts.live_indices -= ctx.frame_count;
    if (_pending.empty() || !_ready) {
      ++_counts.premature;
    }
    if (_pending.empty() || !(ctx.async_ticket == _pending.front())) {
      ++_counts.mismatched;
    }
    if (!_pending.empty()) {
      const auto slot = _pending.front().slot_index;
      if (slot < _owners.size()) {
        --_owners[slot];
      }
      _pending.erase(_pending.begin());
    }
    _previous = ctx.async_ticket;
    _ready = false;
  }
};

template<typename Scheduler>
bool check_tickets(Device &device, std::string_view name, bool spawn, AsyncCase scenario) {
  const bool two_slots = scenario == AsyncCase::fifo;
  const bool limited = scenario == AsyncCase::limited_domains;
  const bool independent = limited || scenario == AsyncCase::independent_domains;
  const bool split = independent || scenario == AsyncCase::shared_domain;
  Coroutine<void(Buffer<uint>)> task = [=](BufferUInt output) {
    UInt lane = dispatch_id().x;
    UInt value = lane + 10u;
    auto child = [&] {
      UInt payload = value * 2u;
      auto cut = [&] {
        $suspend("async_cut", coro_stage("test.async").read("payload", payload).blocking_async());
      };
      if (split) {
        // Both sites need slot zero. Only separate caches can use it concurrently.
        $if ((lane & 1u) == 0u) {
          $suspend("even", coro_stage("test.async.even").read("payload", payload).blocking_async()
                               .async_domain(independent ? "test.even_cache" : "test.shared_cache"));
        } $else {
          $suspend("odd", coro_stage("test.async.odd").read("payload", payload).blocking_async()
                              .async_domain(independent ? "test.odd_cache" : "test.shared_cache"));
        };
      } else if (two_slots) {
        // Odd lanes free frames for the next batch before any completion.
        $if ((lane & 1u) == 0u) { cut(); };
      } else {
        cut();
      }
      value = payload + 3u;
    };
    if (spawn) {
      dsl::await_().async("delayed", child);
    } else {
      child();
    }
    output.write(lane, value);
  };
  auto stream = device.create_stream();
  AsyncCounts counts{};
  typename Scheduler::Config config;
  config.thread_count = two_slots ? 32u : 16u;
  config.execution_block_size = 32u;
  config.child_frame_capacity = two_slots ? 9u : 5u;
  // The scheduler's total budget and each cache's slot pool are independent.
  // With only one total slot the two caches must take turns, even in a child.
  config.max_async_in_flight_batches = (two_slots || (split && !limited)) ? 2u : 1u;
  if (independent) {
    counts.scheduler_slots = config.max_async_in_flight_batches;
  }
  Scheduler scheduler{device, task, config};
  scheduler.register_extension_handler(stream, [&](
      WavefrontCoroExtensionPrepareContext &, const WavefrontCoroExtensionStage &stage)
      -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
    if (!stage.extension || !stage.extension->schema().starts_with("test.async")) {
      return nullptr;
    }
    const bool second_cache = independent && stage.extension->schema() == "test.async.odd";
    return luisa::make_unique<TicketProbe>(counts, scenario, counts.caches[second_cache ? 1u : 0u]);
  });
  CoroScheduler<Buffer<uint>> &base = scheduler;
  base.finalize();
  const auto usage = base.device_memory_usage();

  const uint count = two_slots ? 111u : 73u;
  auto buffer = device.create_buffer<uint>(count);
  std::vector<uint> values(count);
  const bool prime = scenario == AsyncCase::stale;
  if (prime) {
    // A late completion may arrive in a subsequent dispatch on the same
    // scheduler. Its first ticket must not alias the previous dispatch's.
    stream << scheduler(buffer).dispatch(1u) << buffer.view(0u, 1u).copy_to(values.data())
           << synchronize();
    if (values.front() != 23u || counts.published != 1u) {
      throw std::runtime_error{"Expected one completed batch before replaying its ticket"};
    }
    std::fill(values.begin(), values.end(), 0u);
  }
  stream << buffer.copy_from(values.data()) << synchronize();
  stream << scheduler(buffer).dispatch(count) << buffer.copy_to(values.data()) << synchronize();
  uint wrong = 0u;
  for (uint i = 0u; i < count; ++i) {
    wrong += values[i] != 2u * (i + 10u) + 3u;
  }
  std::cout << name << " spawn=" << spawn;
  bool exercised = false;
  if (split) {
    const char *label = limited ? "limited_domains" : (independent ? "independent_domains" : "shared_domain");
    std::cout << ' ' << label << " even=" << counts.even_frames
              << " limit=" << config.max_async_in_flight_batches;
    if (counts.invalid_snapshots != 0u) {
      std::cout << " invalid_snapshots=" << counts.invalid_snapshots
                << " reported_slots=" << counts.reported_slots;
    }
    exercised = counts.even_frames == (count + 1u) / 2u;
  } else if (two_slots) {
    std::cout << " fifo";
    exercised = counts.submitted >= 3u;
  } else {
    std::cout << (prime ? " stale" : " wrong_slot")
              << " poll=" << counts.injected_poll << " wait=" << counts.injected_wait;
    exercised = counts.injected_poll && counts.injected_wait;
  }
  // Both stages use the same physical frame pool. Batch index buffers must
  // cover all pending frames, but two tickets cannot double that pool.
  // Wavefront's root reuses indices it already owns.
  const bool batch_indices = spawn || std::is_same_v<Scheduler, FusedCoroScheduler<Buffer<uint>>>;
  const auto transient = usage.dispatch_transient_peak_bytes;
  const bool indices_ok = batch_indices
      ? transient >= counts.peak_indices * sizeof(uint) &&
            transient <= counts.frame_capacity * sizeof(uint)
      : transient == 0u;
  const bool memory_ok = indices_ok && counts.live_indices == 0u &&
                         usage == base.device_memory_usage() &&
                         usage.peak_bytes() == usage.resident_bytes() + transient;
  std::cout << " peak=" << counts.peak << " collisions=" << counts.collisions
            << " frames=" << counts.frames << " submitted=" << counts.submitted
            << " published=" << counts.published << " invalid=" << counts.invalid
            << " reused=" << counts.reused
            << " premature=" << counts.premature << " mismatched=" << counts.mismatched
            << " peak_indices=" << counts.peak_indices << " transient_bytes=" << transient
            << " wrong=" << wrong << '/' << count << '\n';
  const uint expected_frames = two_slots ? (count + 1u) / 2u : count + static_cast<uint>(prime);
  const uint expected_peak = (two_slots || scenario == AsyncCase::independent_domains) ? 2u : 1u;
  return exercised && memory_ok && counts.peak == expected_peak && counts.invalid_snapshots == 0u &&
         counts.frames == expected_frames && counts.reused == 0u &&
         counts.collisions == 0u && counts.submitted == counts.published &&
         counts.invalid == 0u && counts.premature == 0u && counts.mismatched == 0u && wrong == 0u;
}

bool check_schedulers(Device &device, AsyncCase scenario) {
  bool ok = true;
  for (bool spawn : {false, true}) {
    // With an ordinary wavefront, one queue consumes the entire frame pool.
    // A smaller child pool allows the overlapping FIFO batches under test.
    if (spawn || scenario != AsyncCase::fifo) {
      ok &= check_tickets<WavefrontCoroScheduler<Buffer<uint>>>(
          device, "wavefront", spawn, scenario);
    }
    ok &= check_tickets<FusedCoroScheduler<Buffer<uint>>>(device, "fused", spawn, scenario);
  }
  return ok;
}

} // namespace

void test_coro_spawn_writeback(Device &device) {
  if (!check_connection_visibility(device)) {
    throw std::runtime_error{"Checked connections must resolve once without a shadow cut"};
  }
  if (!check_residency_sites()) {
    throw std::runtime_error{"Each residency suspension needs its own typed request"};
  }
  bool ok = check_writeback(device, false, true);
  ok &= check_writeback(device, true, false);
  ok &= check_writeback(device, true, true);
  if (!ok) {
    throw std::runtime_error{"Coro must write back both references after a child joins"};
  }
}

void test_coro_async_tickets(Device &device) {
  bool ok = check_schedulers(device, AsyncCase::stale);
  ok &= check_schedulers(device, AsyncCase::wrong_slot);
  if (!ok) {
    throw std::runtime_error{"Only a ready batch with matching slot and generation may publish"};
  }
}

void test_coro_async_slots(Device &device) {
  if (!check_schedulers(device, AsyncCase::fifo)) {
    throw std::runtime_error{"Two overlapping async batches must never own the same slot"};
  }
}

void test_coro_async_domain(Device &device) {
  bool ok = check_schedulers(device, AsyncCase::shared_domain);
  ok &= check_schedulers(device, AsyncCase::independent_domains);
  ok &= check_schedulers(device, AsyncCase::limited_domains);
  if (!ok) {
    throw std::runtime_error{"Async cache slots, total in-flight limit or scheduler snapshot mismatch"};
  }
}

} // namespace psycles::test_support::custom_replay
