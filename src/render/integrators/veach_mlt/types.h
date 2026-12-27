#pragma once

#include "../transport/bidir/common.h"

namespace psycles::render::detail::bidir {

inline constexpr std::uint32_t kVeachMaxVerts = 12u;
inline constexpr std::uint32_t kMaxManifoldChain = 4u;

inline constexpr std::uint32_t kVeachFlagSpecTransmit = 1u << 6u;

struct VeachVertexGpu {
  luisa::float3 p{};
  float spec_eta{1.0f};
  luisa::float3 ng{};
  luisa::uint inst_id{kInvalidId};
  luisa::float3 ns{};
  luisa::uint prim_id{kInvalidId};
  luisa::float2 bary{};
  luisa::uint light_dist_idx{kInvalidId};
  luisa::uint packed_type_flags{};
  luisa::float3 sss_weight{1.0f};
  luisa::uint diffusion_table{0u};
  luisa::float3 sss_walk_dir{};
  luisa::float3 sss_exit_ns{};
};

struct VeachPathHeaderGpu {
  luisa::float3 radiance{};
  float lum{};
  luisa::float2 pixel{};
  luisa::uint len{};
  luisa::uint pad{};
};

struct VeachPerturbAnalysis {
  int lens_a{-1};
  int caustic_a{-1};
  int mc_b{-1};
  int mf_c{-1};
  int mf_b{-1};
};

struct VeachMutProbs {
  float p0{};
  float p1{};
  float p2{};
  float p3{};
  float p4{};
};

} // namespace psycles::render::detail::bidir

LUISA_STRUCT(psycles::render::detail::bidir::VeachVertexGpu,
             p, spec_eta, ng, inst_id, ns, prim_id, bary,
             light_dist_idx, packed_type_flags,
             sss_weight, diffusion_table, sss_walk_dir, sss_exit_ns){};

LUISA_STRUCT(psycles::render::detail::bidir::VeachPathHeaderGpu,
             radiance, lum, pixel, len, pad){};

LUISA_STRUCT(psycles::render::detail::bidir::VeachPerturbAnalysis,
             lens_a, caustic_a, mc_b, mf_c, mf_b){};

LUISA_STRUCT(psycles::render::detail::bidir::VeachMutProbs,
             p0, p1, p2, p3, p4){};
