#include "frame_io.h"

#include <luisa/core/logging.h>
#include <luisa/coro/coro_frame_storage.h>

#include <algorithm>
#include <cstddef>
#include <vector>
#include <string>

namespace psycles::render::detail::scheduler {
namespace {

// Count logical slot bytes. Packing, cache-line transfers, token scans and
// extension handler traffic are distinct from the continuation dataflow.
struct Slots {
  std::size_t bytes{};
  std::size_t scheduler_bytes{};
  std::string indices;

  Slots(const luisa::compute::CoroFrameDesc &frame, const auto &fields) {
    for (auto slot : fields) {
      LUISA_ASSERT(slot < frame.frame_field_count(), "Unknown Coro field {}.", slot);
      const auto size = frame.frame_field_type(slot)->size();
      bytes += size;
      if (slot < frame.reserved_field_count) { scheduler_bytes += size; }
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
  const auto in_domain = [domain](const auto &node) { return node.domain_id == domain; };
  const auto local_edge = [&](const auto &edge) {
    return in_domain(graph.node(edge.from_index)) && in_domain(graph.node(edge.to_index));
  };
  const auto nodes = graph.nodes();
  const auto edges = graph.edges();
  const auto node_count = std::count_if(nodes.begin(), nodes.end(), in_domain);
  const auto edge_count = std::count_if(edges.begin(), edges.end(), local_edge);
  if (domain == 0u) {
    LUISA_INFO("Psycles Coro graph '{}' graph_nodes={} graph_edges={} domains={}.",
               label, nodes.size(), edges.size(), std::max<std::size_t>(graph.frame_domain_count(), 1u));
  }
  LUISA_INFO("Psycles Coro plan '{}' domain={} fields={} struct_bytes={} "
             "capacity={} storage_bytes={} domain_nodes={} domain_edges={}.",
             label, domain, frame.frame_field_count(), frame.frame_type()->size(),
             capacity, bytes, node_count, edge_count);
  // These inputs are supplied across domain boundaries. They have no
  // producer on a normal edge of the receiving domain.
  std::vector<std::size_t> incoming;
  if (domain) {
    if (const auto slot = graph.frame_domain(domain).parent_slot_field) {
      incoming.push_back(*slot);
    }
  }
  for (const auto &site : graph.spawn_edges()) {
    for (const auto &job : site.jobs) {
      if (job.child_domain_id != domain) { continue; }
      for (const auto &mapping : job.seed_mappings) {
        incoming.push_back(mapping.child_field_index);
      }
      for (const auto &mapping : job.shared_read_mappings) {
        incoming.push_back(mapping.child_field_index);
      }
    }
  }
  for (const auto &join : graph.join_edges()) {
    if (join.parent_domain_id != domain) { continue; }
    for (const auto &mapping : join.writeback_mappings) {
      incoming.push_back(mapping.parent_field_index);
    }
  }
  std::sort(incoming.begin(), incoming.end());
  incoming.erase(std::unique(incoming.begin(), incoming.end()), incoming.end());
  const Slots supplied{frame, incoming};
  LUISA_INFO("Psycles Coro inputs '{}' domain={} supplied={} [{}].",
             label, domain, supplied.bytes, supplied.indices);
  const auto entry_index = domain ? graph.frame_domain(domain).entry_node_index : graph.entry_index();
  for (const auto &node : nodes) {
    if (!in_domain(node)) { continue; }
    const auto *name = node.index == entry_index ? "<entry>" : node.name.c_str();
    // Only the root generator starts without an admitted frame.
    const auto generate = domain == 0u && node.index == entry_index;
    const Slots read{frame, generate ? luisa::span<const std::size_t>{} : plan.input(node.index)};
    const Slots move{frame, plan.relocation(node.index)};
    const Slots done{frame, plan.output(node.index, entry_index)};
    LUISA_INFO("Psycles Coro node '{}' domain={} index={} name='{}' read={} [{}] "
               "relocate={} [{}] return={} [{}] scheduler_read={}.",
               label, domain, node.index, name, read.bytes, read.indices,
               move.bytes, move.indices, done.bytes, done.indices, read.scheduler_bytes);
  }
  for (const auto &site : graph.spawn_edges()) {
    if (site.parent_domain_id != domain) { continue; }
    LUISA_INFO("Psycles Coro spawn '{}' site={} parent={} takeover={} jobs={}.",
               label, site.site_index, domain, site.has_stolen_job, site.jobs.size());
    std::vector<bool> to_child(frame.frame_field_count());
    for (const auto &job : site.jobs) {
      // A borrowed input may feed multiple children. Count its physical
      // carrier in the parent once, including widened or packed scalars.
      const auto mark_inputs = [&](const auto &mappings) {
        for (const auto &mapping : mappings) {
          to_child.at(mapping.parent_field_index) = true;
        }
      };
      mark_inputs(job.shared_read_mappings);
      mark_inputs(job.seed_mappings);
      // Compare the two entry read sets in the parent's coordinate space.
      // A shared-read mapping alone says nothing about the parent's own use.
      std::vector<std::size_t> common;
      if (site.stolen_entry_node_index) {
        const auto resident = plan.input(*site.stolen_entry_node_index);
        const auto child = luisa::compute::coro::coro_frame_collect_input_fields(
            graph, job.child_entry_node_index);
        const auto collect = [&](const auto &mappings) {
          for (const auto &m : mappings) {
            if (std::find(resident.begin(), resident.end(), m.parent_field_index) != resident.end() &&
                std::find(child.begin(), child.end(), m.child_field_index) != child.end()) {
              common.push_back(m.parent_field_index);
            }
          }
        };
        collect(job.shared_read_mappings);
        collect(job.seed_mappings);
        std::sort(common.begin(), common.end());
        common.erase(std::unique(common.begin(), common.end()), common.end());
      }
      const Slots overlap{frame, common};
      LUISA_INFO("Psycles Coro job '{}' site={} child={} name='{}' "
                 "seed_bytes={} shared_read_bytes={} entry_overlap={} [{}].",
                 label, site.site_index, job.child_domain_id, job.name,
                 mapping_bytes(job.seed_mappings), mapping_bytes(job.shared_read_mappings),
                 overlap.bytes, overlap.indices);
    }
    // Multiple control paths may reach the same admission. Report each
    // source separately. Previously resident inputs need no new store.
    const auto admission = site.stolen_entry_node_index.value_or(site.after_spawn_node_index);
    for (const auto &edge : edges) {
      if (edge.to_index != admission || !local_edge(edge)) { continue; }
      const auto written = plan.output(edge.from_index, edge.to_index);
      const Slots all{frame, written};
      std::vector<std::size_t> transferred;
      for (auto slot : written) {
        if (to_child[slot]) { transferred.push_back(slot); }
      }
      const Slots inputs{frame, transferred};
      LUISA_INFO("Psycles Coro admission '{}' site={} from={} to={} write={} "
                 "child_inputs={} [{}] other={} scheduler={}.",
                 label, site.site_index, edge.from_index, edge.to_index, all.bytes,
                 inputs.bytes, inputs.indices, all.bytes - inputs.bytes, all.scheduler_bytes);
    }
  }
  for (const auto &join : graph.join_edges()) {
    if (join.parent_domain_id != domain) { continue; }
    LUISA_INFO("Psycles Coro join '{}' site={} child={} writeback_bytes={}.",
               label, join.site_index, join.child_domain_id, mapping_bytes(join.writeback_mappings));
  }
  for (const auto &edge : edges) {
    if (!local_edge(edge)) { continue; }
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
