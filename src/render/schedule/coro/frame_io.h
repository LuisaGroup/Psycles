#pragma once

namespace luisa::compute {
struct CoroFrameDesc;
namespace coro {
class CoroGraph;
struct CoroFrameIOPlan;
} // namespace coro
} // namespace luisa::compute

namespace psycles::render::detail::scheduler {

// Host diagnostics only. Use the scheduler's finalized plan, including the
// external queue token, rather than estimating traffic from sizeof(frame).
void log_frame_io(const char *label, const luisa::compute::CoroFrameDesc &frame,
                  const luisa::compute::coro::CoroGraph &graph,
                  const luisa::compute::coro::CoroFrameIOPlan &plan);

} // namespace psycles::render::detail::scheduler
