#pragma once

#include <cstdint>

namespace psycles::render::detail {

// Host/JIT policy for placing coroutine transitions in the one authoritative
// path program. This is deliberately not a device enum: `none` records the
// megakernel, while the coroutine policy inserts `$suspend` statements around
// the same stage objects and closure implementations.
enum class PathCoroutineCutPolicy : std::uint8_t {
  none,
  // Emit only the continuation sites recorded by this transport program.
  // A subpath may need just one cut while the path also stages shading.
  staged,
};

} // namespace psycles::render::detail
