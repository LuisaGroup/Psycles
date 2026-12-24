#pragma once

#include "../surface/cache.h"
#include "types.h"

namespace psycles::luisa_backend::detail::nrc {

// Query storage is owned by the cache for the lifetime of this recording.
// A session that changes its window size rebuilds these captured bindings.
[[nodiscard]] std::shared_ptr<const SurfaceCache> make_surface_cache(
    BufferView<NrcQueryRecordGpu> queries, std::uint32_t mode,
    float spread_threshold, bool ready);

} // namespace psycles::luisa_backend::detail::nrc
