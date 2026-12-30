// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../stage_policy.h"
#include <luisa/dsl/stmt.h>

#include <utility>

namespace psycles::render::detail::scheduler {

enum class TaskPlacement { automatic, inline_parent };

// A single lexical task list records as ordinary calls for a serial kernel.
// All tasks join at the group boundary. Luisa handles writebacks and parent
// takeover. Publish all inputs before the group and consume outputs
// only after it. Job names are for diagnostics and do not imply dependencies.
template<typename Record>
inline void await_tasks(PathCoroutineCutPolicy cuts, Record &&record) noexcept {
  if (cuts == PathCoroutineCutPolicy::staged) {
    luisa::compute::dsl::await_() % [&] {
      record([](luisa::string_view name, auto &&body,
                TaskPlacement placement = TaskPlacement::automatic) noexcept {
        if (placement == TaskPlacement::inline_parent) {
          luisa::compute::dsl::async_inline_(name, std::forward<decltype(body)>(body));
        } else {
          luisa::compute::dsl::async_(name, std::forward<decltype(body)>(body));
        }
      });
    };
  } else {
    record([](luisa::string_view, auto &&body,
              TaskPlacement = TaskPlacement::automatic) noexcept { body(); });
  }
}

template<typename Body>
inline void await_task(PathCoroutineCutPolicy cuts, luisa::string_view name,
                      Body &&body) noexcept {
  await_tasks(cuts, [&](auto &&job) noexcept { job(name, std::forward<Body>(body)); });
}

} // namespace psycles::render::detail::scheduler
