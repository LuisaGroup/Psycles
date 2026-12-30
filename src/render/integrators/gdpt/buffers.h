#pragma once

#include "poisson.h"
#include "../../schedule/memory/buffer_plan.h"
#include "../../schedule/sample_waves.h"
#include "../../schedule/coro/subpath_mode.h"

#include <psycles/render/schedule/memory/render_memory.h>

#include <algorithm>

namespace psycles::render::detail::gdpt {

// Each parent lane owns one sample and its replay prefix. Serial execution
// admits one plane at a time. Staged execution can pack complete planes.
struct Shape {
  static constexpr std::uint32_t lane_limit = 32768u;
  scheduler::SampleWaves waves;
  std::uint32_t depth;
  bool staged;
  bool subsurface;
  bool l1;

  [[nodiscard]] static Shape for_render(const RenderMemoryRequest &r) noexcept {
    const bool staged = scheduler::select_subpath_mode(r.device, r.scheduler) ==
                        scheduler::SubpathMode::staged;
    const auto waves = scheduler::SampleWaves::for_paths(
        r.pixels, r.samples ? r.samples : lane_limit, lane_limit, staged);
    return {waves, std::min(r.max_bounces, kGdptMaxDepth), staged,
            r.has_subsurface, r.integrator.gdpt_reconstruct_mode == kGdptReconL1};
  }

  [[nodiscard]] std::uint32_t stride() const noexcept { return depth + 1u; }
  [[nodiscard]] std::uint32_t base() const noexcept { return waves.capacity(); }
};

struct Buffers {
  Buffer<float> primal, gx, gy, transparency;
  Buffer<float> radiance, gradients, sample_transparency;
  PoissonStorage reconstruction;
  Buffer<GdptBaseBounceRecGpu> base_recs;
  Buffer<float> base_nee_replay_rgb, base_sss_nee_rgb;
  Buffer<GdptReconnectRecGpu> rc_recs;
  Buffer<luisa::uint> base_rc_nee_vis;
  Buffer<float> rc_L_deeper, rc_base_C_deeper;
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

    const std::size_t base = shape.base();
    request(s.radiance, base * 3u);
    request(s.gradients, base * kGdptNeighborCount * 3u);
    request(s.sample_transparency, base);
    const auto records = base * shape.stride();
    request(s.base_recs, records);
    request(s.base_nee_replay_rgb, records * 3u);
    request(s.base_sss_nee_rgb, shape.subsurface ? records * 3u : 3u);
    request(s.rc_recs, base);
    request(s.base_rc_nee_vis, base);
    request(s.rc_L_deeper, base * 3u);
    request(s.rc_base_C_deeper, base * 3u);
  }
};

} // namespace psycles::render::detail::gdpt
