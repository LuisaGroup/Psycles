// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../transitions.h"
#include "../memory/residency_keys.h"

#include <luisa/core/logging.h>
#include <luisa/coro/coro_graph.h>

#include <cstddef>
#include <string_view>

namespace psycles::render::detail::scheduler {

struct RequestContract {
  std::string_view continuation;
  std::string_view schema;
  std::string_view binding;
};

inline constexpr RequestContract request_contracts[]{
    {path_transition::texture_cache, vt_extension_schema, vt_extension_binding},
    {path_transition::accel_cache, ooc_accel_extension_schema, ooc_accel_extension_binding},
    {path_transition::accel_part_cache, ooc_part_extension_schema, ooc_part_extension_binding}};

// A continuation name can appear in several callables, domains and loop
// edges. Each static suspend site must supply its own readable key.
[[nodiscard]] inline const luisa::compute::coro::CoroGraph::Boundary *
invalid_request_site(const luisa::compute::coro::CoroGraph &graph) noexcept {
  using namespace luisa::compute;
  for (const auto &site : graph.boundaries()) {
    const auto &target = graph.node(site.to_index);
    for (const auto &contract : request_contracts) {
      bool found = false;
      for (const auto &ext : site.extensions) {
        if (!ext || ext->schema() != contract.schema) { continue; }
        if (found || ext->version() != 1u || ext->is_annotation() ||
            ext->bindings().size() != 1u) {
          return &site;
        }
        const auto &key = ext->bindings().front();
        if (key.name != contract.binding || key.access != CoroSuspendBindingAccess::read ||
            key.index >= site.bindings.size()) {
          return &site;
        }
        const auto &slot = site.bindings[key.index];
        if (!slot.materialized() || !slot.readable() || slot.type() != Type::of<luisa::uint>()) {
          return &site;
        }
        found = true;
      }
      if (!found && target.name == contract.continuation) { return &site; }
    }
  }
  return nullptr;
}

inline void validate_request_sites(const luisa::compute::coro::CoroGraph &graph) noexcept {
  if (const auto *site = invalid_request_site(graph)) {
    const auto &node = graph.node(site->to_index);
    LUISA_ERROR_WITH_LOCATION(
        "Invalid residency key for '{}' at domain {} node {} boundary {}. "
        "Expected one readable uint request in a version 1 stage.",
        node.name, node.domain_id, node.index, site->index);
  }
}

} // namespace psycles::render::detail::scheduler
