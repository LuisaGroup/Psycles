#pragma once

#include "../transport/ris/types.h"
#include "../../schedule/memory/buffer_plan.h"

#include <psycles/render/schedule/memory/render_memory.h>
#include <psycles/scene/render.h>

#include <algorithm>
#include <stdexcept>

namespace psycles::render::detail::restir_pt {

using luisa::compute::Buffer;
using luisa::compute::Device;

struct Shape {
  std::uint32_t pixels;
  std::uint32_t neighbors;
  bool temporal;

  [[nodiscard]] static Shape for_render(const scene::IntegratorConfig &cfg,
                                        std::uint32_t pixels) noexcept {
    return {pixels, std::clamp(cfg.restir_spatial_neighbors, 1u, ris::kRestirMaxNeighbors),
            cfg.restir_temporal_reuse};
  }

  [[nodiscard]] static Shape for_render(const RenderMemoryRequest &r) noexcept {
    return for_render(r.integrator, r.pixels);
  }

  // Reuse always needs at least two candidate slots. A shift can issue two
  // visibility tests. Compute in 64 bits before binding 32-bit device counts.
  [[nodiscard]] std::uint64_t shifts() const noexcept {
    return std::uint64_t{pixels} * std::max(neighbors, 2u);
  }
  [[nodiscard]] std::uint64_t visibility() const noexcept { return 2u * shifts(); }
  [[nodiscard]] bool addressable() const noexcept {
    return visibility() <= UINT32_MAX;
  }
};

struct Primary {
  Buffer<luisa::float4> ng_depth, ns_scale, alb, wi_bu;
  Buffer<ris::RestirPrefixGpu> prefix;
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

// The candidate walk writes only the current sample. It has
// no binding for history, the spatial destination or the accumulation film.
struct CandidateBuffers {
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
};

struct Buffers {
  CandidateBuffers sample;
  Buffer<luisa::uint> reuse_counts;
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
      request(p.prefix, count);
      request(p.ns_scale, count);
      request(p.alb, count);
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
    request(s.reuse_counts, 3u);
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
    request(s.nonlamb_queue, n);
    request(s.shift_di, shape.shifts());
    request(s.shift_gi, shape.shifts());
    request(s.rc_vis_items, shape.visibility());
    request(s.x2_svm_queue, shape.visibility());
  }
};

} // namespace psycles::render::detail::restir_pt
