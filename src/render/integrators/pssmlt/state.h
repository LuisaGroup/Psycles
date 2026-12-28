#pragma once

#include "../transport/mlt/buffers.h"

namespace psycles::render::detail::pssmlt {

struct PssmltWalkStateGpu {
  luisa::float3 ray_o{};
  float prev_bsdf_pdf{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{bidir::kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{bidir::kInvalidId};
  luisa::uint s1_cursor{};
  luisa::uint replay_seed{};
  luisa::uint spec_bounce{1u};
  luisa::uint2 history{};
  luisa::float3 mis_origin_p{};
  luisa::uint packed_mis_ns{};
  luisa::uint mis_receiver_obj{bidir::kInvalidId};
  luisa::uint prev_flags{};
  float ray_dP{0.0f};
  float ray_dD{0.0f};
  luisa::uint sample_iter{0u};
  luisa::uint full_pixel_idx{0u};
  float min_bsdf_pdf{3.402823466e+38f};
};

struct PssmltChainStateGpu {
  luisa::float3 cur_L{};
  float cur_I{};
  luisa::uint cur_px{};
  luisa::uint cur_py{};
  luisa::uint prop_px{};
  luisa::uint prop_py{};
  luisa::uint rng_state{};
  luisa::uint current_iter{};
  luisa::uint last_large_iter{};
  luisa::uint max_used_dim{};
  luisa::uint large_step{};
  luisa::uint replay_seed{};
};

struct PssmltSubsurfaceItemGpu {
  luisa::float3 entry_p{};
  float hit_t{};
  luisa::float3 entry_ng{};
  float ior{1.4f};
  luisa::float3 entry_ns{};
  float roughness{0.0f};
  luisa::float3 wi{};
  float anisotropy{0.0f};
  luisa::float3 entry_weight{};
  luisa::uint lane{0u};
  luisa::float3 albedo{};
  luisa::uint entry_inst{bidir::kInvalidId};
  luisa::float3 radius{};
  luisa::uint entry_prim{bidir::kInvalidId};
  luisa::float3 bssrdf_normal{};
  luisa::uint packed_meta{0u};
  luisa::float2 u_entry{};
  luisa::float2 u_nee_2d{};
  luisa::float2 u_exit_bsdf{};
  float u_res{0.0f};
  float u_nee_l{0.0f};
  luisa::uint replay_seed{0u};
  luisa::uint2 history_bits{};
  float min_bsdf_pdf{3.402823466e+38f};
};

struct PssmltSubsurfaceExitGpu {
  luisa::float3 thr{};
  luisa::uint inst{bidir::kInvalidId};
  luisa::float3 ray_o{};
  luisa::uint prim{bidir::kInvalidId};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  float ray_t{1.0f};
  luisa::float2 bary{};
};

struct SubsurfaceBuffers {
  luisa::compute::Buffer<PssmltSubsurfaceItemGpu> items;
  luisa::compute::Buffer<PssmltSubsurfaceExitGpu> exits;

  void plan(core::RenderMemoryPlan &result, std::size_t lanes) const noexcept {
    visit(*this, lanes, scheduler::MeasureBuffers{result});
  }

  void reserve(luisa::compute::Device &device, std::size_t lanes) {
    visit(*this, lanes, scheduler::ReserveBuffers{device});
  }

private:
  template<typename Self, typename Request>
  static void visit(Self &self, std::size_t lanes, Request request) {
    if (!lanes) { return; }
    request(self.items, lanes);
    request(self.exits, lanes);
  }
};

using Storage = mlt::Buffers<PssmltWalkStateGpu, PssmltChainStateGpu, mlt::CameraOnly>;

} // namespace psycles::render::detail::pssmlt

LUISA_STRUCT(psycles::render::detail::pssmlt::PssmltWalkStateGpu,
             ray_o, prev_bsdf_pdf, ray_d, skip_inst, beta, skip_prim,
             s1_cursor, replay_seed, spec_bounce, history,
             mis_origin_p, packed_mis_ns, mis_receiver_obj, prev_flags,
             ray_dP, ray_dD, sample_iter, full_pixel_idx, min_bsdf_pdf){};

LUISA_STRUCT(psycles::render::detail::pssmlt::PssmltChainStateGpu,
             cur_L, cur_I, cur_px, cur_py, prop_px, prop_py,
             rng_state, current_iter, last_large_iter, max_used_dim,
             large_step, replay_seed){};

LUISA_STRUCT(psycles::render::detail::pssmlt::PssmltSubsurfaceItemGpu,
             entry_p, hit_t, entry_ng, ior, entry_ns, roughness,
             wi, anisotropy, entry_weight, lane, albedo, entry_inst,
             radius, entry_prim, bssrdf_normal, packed_meta,
             u_entry, u_nee_2d, u_exit_bsdf, u_res, u_nee_l,
             replay_seed, history_bits, min_bsdf_pdf){};

LUISA_STRUCT(psycles::render::detail::pssmlt::PssmltSubsurfaceExitGpu,
             thr, inst, ray_o, prim, ray_d, ray_t, bary){};
