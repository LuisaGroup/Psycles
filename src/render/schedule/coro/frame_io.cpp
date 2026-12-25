#include "frame_io.h"

#include <luisa/core/logging.h>
#include <luisa/coro/coro_frame_storage.h>

#include <cstddef>
#include <string>

namespace psycles::render::detail::scheduler {
namespace {

// Count logical slot bytes. Packing, cache-line transfers, token scans and
// extension handler traffic are distinct from the continuation dataflow.
struct Slots {
  std::size_t bytes{};
  std::string indices;

  Slots(const luisa::compute::CoroFrameDesc &frame, const auto &fields) {
    for (auto slot : fields) {
      bytes += frame.frame_field_type(slot)->size();
      if (!indices.empty()) { indices += ','; }
      indices += std::to_string(slot);
    }
  }
};

} // namespace

void log_frame_io(const char *label, const luisa::compute::CoroFrameDesc &frame,
                  const luisa::compute::coro::CoroGraph &graph,
                  const luisa::compute::coro::CoroFrameIOPlan &plan) {
  LUISA_INFO("Psycles Coro plan '{}' fields={} struct_bytes={} nodes={} edges={}.",
             label, frame.frame_field_count(), frame.frame_type()->size(),
             graph.node_count(), graph.edges().size());
  for (const auto &node : graph.nodes()) {
    const auto entry = node.index == graph.entry_index();
    const auto *name = entry ? "<entry>" : node.name.c_str();
    // The generator constructs a frame locally and never resumes one.
    const Slots read{frame, entry ? luisa::span<const std::size_t>{} : plan.input(node.index)};
    const Slots move{frame, plan.relocation(node.index)};
    const Slots done{frame, plan.output(node.index, graph.entry_index())};
    LUISA_INFO("Psycles Coro node '{}' index={} name='{}' read={} [{}] "
               "relocate={} [{}] return={} [{}].",
               label, node.index, name, read.bytes, read.indices,
               move.bytes, move.indices, done.bytes, done.indices);
  }
  for (const auto &edge : graph.edges()) {
    const Slots write{frame, plan.output(edge.from_index, edge.to_index)};
    LUISA_INFO("Psycles Coro edge '{}' from={} to={} write={} [{}].",
               label, edge.from_index, edge.to_index, write.bytes, write.indices);
  }
  // A routed suspension uses its own spill certificate, not the coalesced
  // normal edge above. Report it separately, before scheduler ABI bookkeeping.
  for (const auto &boundary : graph.boundaries()) {
    if (boundary.stages.empty()) { continue; }
    const Slots spill{frame, boundary.source_store.slots};
    LUISA_INFO("Psycles Coro route '{}' boundary={} from={} to={} spill={} [{}].",
               label, boundary.index, boundary.from_index, boundary.to_index,
               spill.bytes, spill.indices);
    for (const auto &stage : boundary.stages) {
      const Slots read{frame, stage.reconstruct_slot_span()};
      const Slots dirty{frame, stage.dirty_slot_span()};
      const Slots required{frame, stage.required_writeback_slot_span()};
      LUISA_INFO("Psycles Coro extension '{}' boundary={} stage={} "
                 "reconstruct={} [{}] dirty={} [{}] required={} [{}].",
                 label, boundary.index, stage.extension_index, read.bytes, read.indices,
                 dirty.bytes, dirty.indices, required.bytes, required.indices);
    }
  }
}

} // namespace psycles::render::detail::scheduler
