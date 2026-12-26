#pragma once

#include "poisson.h"
#include "../transport/bidir/wavefront.h"
#include "../../schedule/memory/buffer_plan.h"
#include "../../schedule/queues/subpath.h"
#include "../../schedule/sample_waves.h"
#include "../../schedule/subpath_policy.h"

#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/memory/render_memory.h>

#include <algorithm>

namespace psycles::render::detail::gdpt {

// Base and shifted paths reuse the same intersection queues in separate
// phases. A progressive caller may submit any number of sample planes.
struct Shape {
  static constexpr std::uint32_t lane_limit = 32768u;
  scheduler::SampleWaves waves;
  std::uint32_t depth;
  bool scalar;
  bool staged;
  bool subsurface;
  bool l1;

  [[nodiscard]] static Shape for_render(const RenderMemoryRequest &r) noexcept {
    const bool cpu = platform::execution_policy(r.device).is_scalar_cpu();
    return {{r.pixels, r.samples ? r.samples : lane_limit, lane_limit},
            std::clamp(r.max_bounces, 1u, kGdptMaxDepth),
            cpu, !cpu && scheduler::uses_staged_subpath(r.scheduler),
            r.has_subsurface, r.integrator.gdpt_reconstruct_mode == kGdptReconL1};
  }

  [[nodiscard]] std::uint32_t stride() const noexcept { return depth + 1u; }
  [[nodiscard]] std::uint32_t base() const noexcept { return waves.capacity(); }
  [[nodiscard]] std::uint32_t shifts() const noexcept { return base() * kGdptNeighborCount; }
  [[nodiscard]] static constexpr std::uint32_t base_slots(bool sss) noexcept {
    return sss ? 2u : 1u;
  }
  [[nodiscard]] static constexpr std::uint32_t shift_slots(bool sss) noexcept {
    return sss ? 3u : 2u;
  }
  [[nodiscard]] std::uint32_t base_shadows() const noexcept {
    return base() * base_slots(subsurface);
  }
  [[nodiscard]] std::uint32_t gradient_shadows() const noexcept {
    return shifts() * shift_slots(subsurface);
  }
};

struct Buffers {
  Buffer<float> primal, gx, gy, transparency;
  PoissonStorage reconstruction;
  Buffer<luisa::uint> counters;
  Buffer<GdptBaseWalkGpu> base_walks;
  Buffer<GdptBaseBounceRecGpu> base_recs;
  Buffer<float> base_nee_replay_rgb, base_sss_nee_rgb;
  Buffer<GdptReconnectRecGpu> rc_recs;
  Buffer<luisa::uint> base_rc_nee_vis;
  Buffer<float> rc_L_deeper, rc_base_C_deeper;
  Buffer<GdptShiftWalkGpu> shift_walks;
  scheduler::SubpathQueues<bidir::WfTraceRayGpu, bidir::WfTraceHitGpu> closest;
  Buffer<GdptBaseShadowItemGpu> base_shadows;
  Buffer<GdptGradShadowItemGpu> grad_shadows;
  Buffer<GdptRcVisItemGpu> rc_vis_items;
  Buffer<luisa::uint> rc_vis_passed;
  Buffer<GdptSssWalkItemGpu> base_sss_items, shift_sss_items;

  [[nodiscard]] static core::RenderMemoryPlan cold_plan(const RenderMemoryRequest &r) noexcept {
    return Buffers{}.plan(Shape::for_render(r));
  }

  [[nodiscard]] core::RenderMemoryPlan plan(const Shape &shape) const noexcept {
    core::RenderMemoryPlan result;
    visit(*this, shape, scheduler::MeasureBuffers{result});
    return result;
  }

  // The caller clears only when a new batch starts or the film has grown.
  [[nodiscard]] bool reserve(Device &device, const Shape &shape) {
    const bool grew = !primal || primal.size() < std::size_t{shape.waves.pixels} * 3u ||
                      !transparency || transparency.size() < shape.waves.pixels;
    visit(*this, shape, scheduler::ReserveBuffers{device});
    return grew;
  }

private:
  template<typename Self, typename Request>
  static void visit(Self &s, const Shape &shape, Request request) {
    const std::size_t pixels = shape.waves.pixels;
    if (!pixels) { return; }
    for (auto *film : {&s.primal, &s.gx, &s.gy}) { request(*film, pixels * 3u); }
    request(s.transparency, pixels);
    auto &p = s.reconstruction;
    for (auto *rgb : {&p.image, &p.primal, &p.gx, &p.gy}) { request(*rgb, pixels * 3u); }
    // Retain old weights on a smaller or L2 request without allocating them.
    for (auto *weight : {&p.wp, &p.wx, &p.wy}) { request(*weight, shape.l1 ? pixels : 0u); }
    if (shape.scalar) { return; }

    const std::size_t base = shape.base();
    const auto records = base * shape.stride();
    const auto shifts = shape.shifts();
    request(s.base_recs, records);
    request(s.base_nee_replay_rgb, records * 3u);
    request(s.base_sss_nee_rgb, shape.subsurface ? records * 3u : 3u);
    request(s.rc_recs, base);
    request(s.base_rc_nee_vis, base);
    request(s.rc_L_deeper, base * 3u);
    request(s.rc_base_C_deeper, base * 3u);
    request(s.base_shadows, shape.base_shadows());
    request(s.grad_shadows, shape.gradient_shadows());
    request(s.rc_vis_items, shifts);
    request(s.shift_sss_items, shape.subsurface ? shifts : 1u);
    // Base and shift launches never overlap. Staged walks share the
    // larger subsurface scratch and keep their successor in the frame.
    if (!shape.staged) {
      request(s.counters, 5u);
      request(s.base_walks, base);
      request(s.shift_walks, shifts);
      scheduler::visit_subpath_queues(s.closest, shifts, request);
      request(s.rc_vis_passed, shifts);
      request(s.base_sss_items, shape.subsurface ? base : 1u);
    }
  }
};

} // namespace psycles::render::detail::gdpt
