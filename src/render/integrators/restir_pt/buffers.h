#pragma once

#include "../transport/ris/types.h"
#include "../transport/bidir/wavefront.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/memory/buffer_plan.h"
#include "../../schedule/queues/subpath.h"

#include <psycles/render/schedule/memory/render_memory.h>
#include <psycles/scene/render.h>

#include <algorithm>
#include <stdexcept>

namespace psycles::render::detail::restir_pt {

using luisa::compute::Buffer;
using luisa::compute::Device;

struct Shape {
  std::uint32_t pixels;
  std::uint32_t depth;
  std::uint32_t neighbors;
  bool temporal;
  scheduler::SubpathMode mode;
  bool subsurface{true};

  [[nodiscard]] static Shape for_render(const scene::IntegratorConfig &cfg,
                                        std::uint32_t pixels, std::uint32_t max_depth,
                                        scheduler::SubpathMode mode,
                                        bool subsurface = false) noexcept {
    return {pixels, std::clamp(max_depth, 1u, ris::kRestirMaxDepth),
            std::clamp(cfg.restir_spatial_neighbors, 1u, ris::kRestirMaxNeighbors),
            cfg.restir_temporal_reuse, mode, subsurface};
  }

  [[nodiscard]] static Shape for_render(const RenderMemoryRequest &r) noexcept {
    return for_render(r.integrator, r.pixels, r.max_bounces,
                      scheduler::select_subpath_mode(r.device, r.scheduler),
                      r.has_subsurface);
  }

  // Reuse always needs at least two candidate slots. A shift can issue two
  // visibility tests. Compute in 64 bits before binding 32-bit device counts.
  [[nodiscard]] std::uint64_t shifts() const noexcept {
    return std::uint64_t{pixels} * std::max(neighbors, 2u);
  }
  [[nodiscard]] std::uint64_t visibility() const noexcept { return 2u * shifts(); }
  [[nodiscard]] std::uint64_t direct() const noexcept {
    return (subsurface ? 3ull : 2ull) * pixels;
  }
  [[nodiscard]] std::uint64_t deep() const noexcept {
    return std::uint64_t{pixels} * std::max(depth, 4u);
  }
  [[nodiscard]] bool addressable() const noexcept {
    return visibility() <= UINT32_MAX && deep() <= UINT32_MAX;
  }
};

struct Primary {
  Buffer<luisa::float4> ng_depth, p_flags, ns_scale, alb, beta, wi_bu;
  Buffer<luisa::uint4> ip_bv;
  Buffer<luisa::uint> fb;
};

struct Reservoirs {
  Buffer<luisa::float4> di_fw;
  Buffer<ris::RestirDiGeomGpu> di_geom;
  Buffer<luisa::float4> gi_fw;
  Buffer<ris::RestirGiGeomGpu> gi_geom;
  Buffer<ris::RestirX2NeeGpu> x2_nee;
  Buffer<luisa::float2> m_pair;
};

// The candidate walk can mutate active rays and the current sample. It has
// no binding for history, the spatial destination or the accumulation film.
struct CandidateBuffers {
  Buffer<luisa::uint> counters;
  Buffer<float> direct_emit;
  Buffer<float> pass_transparency;
  Primary primary;
  Reservoirs current;
  Buffer<luisa::float4> di_em_fw;
  Buffer<ris::RestirDiGeomGpu> di_em_geom;
  Buffer<float> gi_init_wsum;
  Buffer<luisa::uint> gi_init_rng;
  Buffer<ris::RestirRcMetaGpu> rc_meta;
  Buffer<luisa::uint> rc_meta_valid;
  Buffer<float> rc_sum_F, rc_sum_Ltail;

  Buffer<ris::RestirInitWalkGpu> init_walks;
  Buffer<ris::RestirShadowRayGpu> init_di_rays, init_delayed_di_rays;
  Buffer<luisa::float4> init_di_fw_pl, init_delayed_di_fw_pl;
  Buffer<ris::RestirDiGeomGpu> init_di_geom_pl, init_delayed_di_geom_pl;
  Buffer<ris::RestirShadowRayGpu> init_deep_rays, init_smooth_rays;
  Buffer<ris::RestirDeepNeePayloadGpu> init_deep_payloads, init_smooth_payloads;

  scheduler::SubpathQueues<bidir::WfTraceRayGpu, bidir::WfTraceHitGpu> closest;
};

struct Buffers {
  CandidateBuffers sample;
  Buffer<float> accum_rgb;
  Buffer<float> accum_transparency;
  Primary previous;
  Reservoirs next, history;
  Buffer<luisa::float4> shift_di, shift_gi;
  Buffer<ris::RestirRcVisItemGpu> rc_vis_items;
  Buffer<luisa::uint> x2_svm_queue, nonlamb_queue;

  [[nodiscard]] static core::RenderMemoryPlan cold_plan(const RenderMemoryRequest &r) noexcept {
    return Buffers{}.plan(Shape::for_render(r));
  }

  [[nodiscard]] core::RenderMemoryPlan plan(const Shape &shape) const noexcept {
    core::RenderMemoryPlan result;
    visit(*this, shape, scheduler::MeasureBuffers{result});
    return result;
  }

  struct Growth {
    bool film;
    bool history;
  };

  [[nodiscard]] Growth reserve(Device &device, const Shape &shape) {
    if (!shape.addressable()) {
      throw std::overflow_error{"ReSTIR PT queue exceeds 32-bit indexing"};
    }
    const Growth growth{
        !accum_rgb || accum_rgb.size() < std::size_t{shape.pixels} * 3u ||
            !accum_transparency || accum_transparency.size() < shape.pixels,
        shape.temporal && (!previous.ng_depth || previous.ng_depth.size() < shape.pixels)};
    visit(*this, shape, scheduler::ReserveBuffers{device});
    return growth;
  }

private:
  template<typename Self, typename Request>
  static void visit(Self &s, const Shape &shape, Request request) {
    const std::size_t n = shape.pixels;
    if (!n) { return; }
    const auto primary_buffers = [&](auto &p, std::size_t count) {
      request(p.ng_depth, count);
      request(p.p_flags, count);
      request(p.ns_scale, count);
      request(p.alb, count);
      request(p.beta, count);
      request(p.wi_bu, count);
      request(p.ip_bv, count);
      request(p.fb, count);
    };
    const auto reservoirs = [&](auto &r, std::size_t count) {
      request(r.di_fw, count);
      request(r.di_geom, count);
      request(r.gi_fw, count);
      request(r.gi_geom, count);
      request(r.x2_nee, count);
      request(r.m_pair, count);
    };
    auto &sample = s.sample;
    // Two active queues, direct or smooth visibility, deep visibility, delayed direct.
    request(sample.counters, 5u);
    request(s.accum_rgb, n * 3u);
    request(s.accum_transparency, n);
    request(sample.direct_emit, n * 3u);
    request(sample.pass_transparency, n);
    primary_buffers(sample.primary, n);
    reservoirs(sample.current, n);
    reservoirs(s.next, n);
    primary_buffers(s.previous, shape.temporal ? n : 0u);
    reservoirs(s.history, shape.temporal ? n : 0u);
    request(sample.di_em_fw, n);
    request(sample.di_em_geom, n);
    request(sample.gi_init_wsum, n);
    request(sample.gi_init_rng, n);
    request(sample.rc_meta, n);
    request(sample.rc_meta_valid, n);
    request(sample.rc_sum_F, n * 3u);
    request(sample.rc_sum_Ltail, n * 3u);
    request(sample.init_walks, n);
    const auto direct = shape.direct();
    request(sample.init_di_rays, direct);
    request(sample.init_di_fw_pl, direct);
    request(sample.init_di_geom_pl, direct);
    request(sample.init_delayed_di_rays, direct);
    request(sample.init_delayed_di_fw_pl, direct);
    request(sample.init_delayed_di_geom_pl, direct);
    // Each scalar or staged path commits its own smooth visibility.
    const auto queued = shape.mode == scheduler::SubpathMode::queued ? n : 0u;
    request(sample.init_smooth_rays, queued);
    request(sample.init_smooth_payloads, queued);
    request(s.nonlamb_queue, n);
    scheduler::visit_subpath_queues(sample.closest, shape.pixels, request, queued != 0u);
    request(sample.init_deep_rays, shape.deep());
    request(sample.init_deep_payloads, shape.deep());
    request(s.shift_di, shape.shifts());
    request(s.shift_gi, shape.shifts());
    request(s.rc_vis_items, shape.visibility());
    request(s.x2_svm_queue, shape.visibility());
  }
};

} // namespace psycles::render::detail::restir_pt
