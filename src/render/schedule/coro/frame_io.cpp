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
      LUISA_ASSERT(slot < frame.frame_field_count(), "Unknown Coro field {}.", slot);
      bytes += frame.frame_field_type(slot)->size();
      if (!indices.empty()) { indices += ','; }
      indices += std::to_string(slot);
    }
  }
};

std::size_t mapping_bytes(const auto &mappings) {
  std::size_t result = 0u;
  for (const auto &mapping : mappings) {
    result += mapping.type->size();
  }
  return result;
}

} // namespace

void log_frame_domain(const char *label, const luisa::compute::CoroFrameDesc &frame,
                      const luisa::compute::coro::CoroGraph &graph,
                      const luisa::compute::coro::CoroFrameIOPlan &plan,
                      std::size_t domain, std::uint32_t capacity, std::uint64_t bytes) {
  LUISA_INFO("Psycles Coro plan '{}' domain={} fields={} struct_bytes={} "
             "capacity={} storage_bytes={} nodes={} edges={}.",
             label, domain, frame.frame_field_count(), frame.frame_type()->size(),
             capacity, bytes, graph.node_count(), graph.edges().size());
  const auto entry_index = domain ? graph.frame_domain(domain).entry_node_index : graph.entry_index();
  for (const auto &node : graph.nodes()) {
    if (node.domain_id != domain) { continue; }
    const auto *name = node.index == entry_index ? "<entry>" : node.name.c_str();
    // Only the root generator starts without an admitted frame.
    const auto generate = domain == 0u && node.index == entry_index;
    const Slots read{frame, generate ? luisa::span<const std::size_t>{} : plan.input(node.index)};
    const Slots move{frame, plan.relocation(node.index)};
    const Slots done{frame, plan.output(node.index, entry_index)};
    LUISA_INFO("Psycles Coro node '{}' domain={} index={} name='{}' read={} [{}] "
               "relocate={} [{}] return={} [{}].",
               label, domain, node.index, name, read.bytes, read.indices,
               move.bytes, move.indices, done.bytes, done.indices);
  }
  for (const auto &site : graph.spawn_edges()) {
    if (site.parent_domain_id != domain) { continue; }
    LUISA_INFO("Psycles Coro spawn '{}' site={} parent={} takeover={} jobs={}.",
               label, site.site_index, domain, site.has_stolen_job, site.jobs.size());
    for (const auto &job : site.jobs) {
      LUISA_INFO("Psycles Coro job '{}' site={} child={} name='{}' "
                 "seed_bytes={} shared_read_bytes={}.",
                 label, site.site_index, job.child_domain_id, job.name,
                 mapping_bytes(job.seed_mappings), mapping_bytes(job.shared_read_mappings));
    }
  }
  for (const auto &join : graph.join_edges()) {
    if (join.parent_domain_id != domain) { continue; }
    LUISA_INFO("Psycles Coro join '{}' site={} child={} writeback_bytes={}.",
               label, join.site_index, join.child_domain_id, mapping_bytes(join.writeback_mappings));
  }
  for (const auto &edge : graph.edges()) {
    if (graph.node(edge.from_index).domain_id != domain ||
        graph.node(edge.to_index).domain_id != domain) { continue; }
    const Slots write{frame, plan.output(edge.from_index, edge.to_index)};
    LUISA_INFO("Psycles Coro edge '{}' domain={} from={} to={} write={} [{}].",
               label, domain, edge.from_index, edge.to_index, write.bytes, write.indices);
  }
  // A routed suspension uses its own spill certificate, not the coalesced
  // normal edge above. Report it separately, before scheduler ABI bookkeeping.
  for (const auto &boundary : graph.boundaries()) {
    if (boundary.stages.empty() || graph.node(boundary.from_index).domain_id != domain) { continue; }
    const Slots spill{frame, boundary.source_store.slots};
    LUISA_INFO("Psycles Coro route '{}' domain={} boundary={} from={} to={} spill={} [{}].",
               label, domain, boundary.index, boundary.from_index, boundary.to_index,
               spill.bytes, spill.indices);
    for (const auto &stage : boundary.stages) {
      const Slots read{frame, stage.reconstruct_slot_span()};
      const Slots dirty{frame, stage.dirty_slot_span()};
      const Slots required{frame, stage.required_writeback_slot_span()};
      LUISA_INFO("Psycles Coro extension '{}' domain={} boundary={} stage={} "
                 "reconstruct={} [{}] dirty={} [{}] required={} [{}].",
                 label, domain, boundary.index, stage.extension_index, read.bytes, read.indices,
                 dirty.bytes, dirty.indices, required.bytes, required.indices);
    }
  }
}

} // namespace psycles::render::detail::scheduler
