#pragma once

#include <luisa/core/logging.h>
#include <luisa/coro/schedulers/wavefront_extension.h>

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace psycles::luisa_backend::detail {

class CacheQueueTrace {
  std::uint64_t _batches{0u};

public:
  bool dispatch(std::string_view cache,
                const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx) {
    static const bool enabled = std::getenv("PSYCLES_OOC_QUEUE_TRACE") != nullptr;
    if (!enabled) { return false; }
    ++_batches;
    if (_batches > 8u && !std::has_single_bit(_batches)) { return false; }
    const auto &boundary = *ctx.stage.boundary;
    LUISA_INFO("Cache queue {} batch={} iteration={} q={} boundary={} edge={}->{} frames={} "
               "active={} deferred={} auxiliary={}", cache, _batches,
               ctx.scheduler_snapshot.iteration, ctx.stage.queue_index, boundary.index,
               boundary.from_index, boundary.to_index, ctx.frame_count,
               ctx.scheduler_snapshot.active_frames, ctx.scheduler_snapshot.deferred_frames,
               ctx.scheduler_snapshot.auxiliary_ready_frames);
    return true;
  }
};

} // namespace psycles::luisa_backend::detail
