#pragma once

#include "../../../world/scene_data.h"
#include "normalize.h"
#include "../../../sensors/bidirectional.h"
#include "../../../sensors/footprint.h"

#include <psycles/core/device/lookup3.h>
#include <psycles/core/device/transform.h>
#include <psycles/render/integrators/transport/ray_differential.h>

#include <cstdint>
#include <vector>

namespace psycles::render::detail::bidir {

using namespace luisa::compute;
// Explicit declarations keep the UCRT scalar templates out of DSL lookup.
using luisa::compute::isinf;
using luisa::compute::isnan;

// Vertex types for BDPT / MLT / Veach MLT.
inline constexpr std::uint32_t kVertCamera = 0u;
inline constexpr std::uint32_t kVertLight = 1u;
inline constexpr std::uint32_t kVertSurface = 2u;

// Vertex flags packed in BidirVertexGpu::flags.
inline constexpr std::uint32_t kFlagDelta = 1u << 0u;
inline constexpr std::uint32_t kFlagInfiniteLight = 1u << 1u;
inline constexpr std::uint32_t kFlagBackfacing = 1u << 2u;
inline constexpr std::uint32_t kFlagSmooth = 1u << 3u;
inline constexpr std::uint32_t kFlagEmissive = 1u << 4u;
inline constexpr std::uint32_t kFlagTwoSidedLight = 1u << 5u;
inline constexpr std::uint32_t kFlagSpecTransmit = 1u << 6u;
inline constexpr std::uint32_t kFlagCameraOnlyEmission = 1u << 7u;
inline constexpr std::uint32_t kFlagHasTransmission = 1u << 8u;
inline constexpr std::uint32_t kFlagTransparentPass = 1u << 9u;
inline constexpr std::uint32_t kFlagSubsurfaceExit = 1u << 10u;
inline constexpr std::uint32_t kFlagBssrdfEntryBsdfBranch = 1u << 11u;
inline constexpr std::uint32_t kFlagBumpMapCorrection = 1u << 12u;
inline constexpr std::uint32_t kFlagTerminal = 1u << 13u;
inline constexpr std::uint32_t kFlagPortalExit = 1u << 14u;
inline constexpr std::uint32_t kFlagFilterGlossyBlurred = 1u << 15u;
inline constexpr std::uint32_t kFlagHasGlossyOrTransmission = 1u << 16u;

// Invalid sentinel matching surface_ray::invalid_primitive.
inline constexpr std::uint32_t kInvalidId = 0xffffffffu;
// High-bit tag stored in prim_id to distinguish analytic lights from emissive mesh triangles.
inline constexpr std::uint32_t kAnalyticLightTag = 0x80000000u;

// Max vertices supported in flat per-worker subpath buffers.
inline constexpr std::uint32_t kMaxSubpathVerts = 14u;

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kInvPi = 0.31830988618379067154f;
inline constexpr float kInv4Pi = 0.07957747154594766788f;
inline constexpr float kRayEps = 1.0e-4f;
inline constexpr float kInfDist = 1.0e30f;
inline constexpr float kBidirDefaultRayTime = 0.5f;

// Group the aligned vectors so retaining the evaluated endpoint radiance
// costs less space than the old interleaved scalar/vector layout.
struct BidirVertexGpu {
  luisa::float3 p{};
  luisa::float3 ng{};
  luisa::float3 ns{};
  luisa::float3 wo{};
  luisa::float3 beta{};
  luisa::float3 emission{};
  luisa::float2 bary{};
  float pdf_fwd{};
  float pdf_rev{};
  float spec_eta{1.0f};
  luisa::uint inst_id{kInvalidId};
  luisa::uint prim_id{kInvalidId};
  luisa::uint light_dist_idx{kInvalidId};
  luisa::uint packed_type_flags{};
  luisa::uint2 incident_history{};
  luisa::uint2 scattered_history{};
  float incident_distance{};
  float incident_dP{};
  float incident_dI{};
  luisa::uint lcg_hash{};
  luisa::uint sample_idx{};
  float min_bsdf_pdf{3.402823466e+38f};
  luisa::float3 sss_weight{1.0f};
  luisa::uint diffusion_table{0u};
  luisa::float3 portal_seg_beta{1.0f};
  luisa::float3 pre_portal_dir{0.0f};
};

} // namespace psycles::render::detail::bidir

LUISA_STRUCT(psycles::render::detail::bidir::BidirVertexGpu,
             p, ng, ns, wo, beta, emission, bary, pdf_fwd, pdf_rev,
             spec_eta, inst_id, prim_id, light_dist_idx, packed_type_flags,
             incident_history, scattered_history, incident_distance,
             incident_dP, incident_dI, lcg_hash, sample_idx, min_bsdf_pdf,
             sss_weight, diffusion_table, portal_seg_beta, pre_portal_dir){};

namespace psycles::render::detail::bidir {

// Helper packing/unpacking type & flags in BidirVertexGpu::packed_type_flags.
[[nodiscard]] inline UInt pack_type_flags(Expr<std::uint32_t> type,
                                          Expr<std::uint32_t> flags) noexcept {
  return (type & 0xffu) | (flags << 8u);
}
[[nodiscard]] inline UInt unpack_type(Expr<std::uint32_t> packed) noexcept {
  return packed & 0xffu;
}
[[nodiscard]] inline UInt unpack_flags(Expr<std::uint32_t> packed) noexcept {
  return packed >> 8u;
}
[[nodiscard]] inline Bool has_flag(const Var<BidirVertexGpu> &v,
                                   std::uint32_t flag) noexcept {
  return (unpack_flags(v.packed_type_flags) & flag) != 0u;
}

// Math & sampling helpers in Luisa DSL.
[[nodiscard]] inline Float luminance(Float3 c) noexcept {
  return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

[[nodiscard]] inline Bool is_finite3(Float3 c) noexcept {
  return !isnan(c.x) & !isinf(c.x) & !isnan(c.y) & !isinf(c.y) &
         !isnan(c.z) & !isinf(c.z);
}

[[nodiscard]] inline Float3 sanitize_radiance(Float3 c, bool allow_signed = false) noexcept {
  const Float3 clamped = allow_signed ? c : max(c, make_float3(0.0f));
  return select(make_float3(0.0f), clamped, is_finite3(c));
}

[[nodiscard]] inline Float average_transparency(Float3 c) noexcept {
  const Float avg = (c.x + c.y + c.z) * (1.0f / 3.0f);
  return select(0.0f, max(avg, 0.0f), !isnan(avg) & !isinf(avg));
}

[[nodiscard]] inline Bool is_black(Float3 c) noexcept {
  return (c.x <= 0.0f) & (c.y <= 0.0f) & (c.z <= 0.0f);
}

[[nodiscard]] inline Bool is_zero_radiance(Float3 c, bool allow_signed = false) noexcept {
  return allow_signed ? all(c == 0.0f) : is_black(c);
}

[[nodiscard]] inline Float max_component(Float3 c) noexcept {
  return max(c.x, max(c.y, c.z));
}

inline void build_onb(Float3 n, Float3 &s, Float3 &t) noexcept {
  const Float sign = select(-1.0f, 1.0f, n.z >= 0.0f);
  const Float a = -1.0f / (sign + n.z);
  const Float b = n.x * n.y * a;
  s = make_float3(1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x);
  t = make_float3(b, sign + n.y * n.y * a, -n.y);
}

[[nodiscard]] inline Float3 offset_ray_origin_dir(Float3 p, Float3 ng, Float3 dir) noexcept {
  const Float3 n = select(-ng, ng, dot(dir, ng) >= 0.0f);
  return p + n * kRayEps;
}

[[nodiscard]] inline Float3 sample_uniform_sphere(Float2 u) noexcept {
  const Float z = 1.0f - 2.0f * u.x;
  const Float r = sqrt(max(0.0f, 1.0f - z * z));
  const Float phi = kTwoPi * u.y;
  return make_float3(r * cos(phi), r * sin(phi), z);
}

[[nodiscard]] inline Float3 sample_cosine_hemisphere(Float2 u) noexcept {
  const Float r = sqrt(max(0.0f, u.x));
  const Float phi = kTwoPi * u.y;
  const Float x = r * cos(phi);
  const Float y = r * sin(phi);
  const Float z = sqrt(max(0.0f, 1.0f - x * x - y * y));
  return make_float3(x, y, z);
}

[[nodiscard]] inline Float2 sample_uniform_disk_concentric(Float2 u) noexcept {
  const Float2 off = 2.0f * u - 1.0f;
  Float2 out = make_float2(0.0f);
  $if((abs(off.x) > 0.0f) | (abs(off.y) > 0.0f)) {
    Float r = 0.0f;
    Float theta = 0.0f;
    $if(abs(off.x) > abs(off.y)) {
      r = off.x;
      theta = (kPi * 0.25f) * (off.y / off.x);
    }
    $else {
      r = off.y;
      theta = (kPi * 0.5f) - (kPi * 0.25f) * (off.x / off.y);
    };
    out = r * make_float2(cos(theta), sin(theta));
  };
  return out;
}

[[nodiscard]] inline Float3 sample_uniform_triangle(Float2 u) noexcept {
  const Float su = sqrt(max(0.0f, u.x));
  const Float b1 = 1.0f - su;
  const Float b2 = u.y * su;
  return make_float3(1.0f - b1 - b2, b1, b2);
}

// Host Vose O(N) alias table with GPU upload support.
struct HostAliasTable {
  std::vector<float> prob;
  std::vector<std::uint32_t> alias;
  std::vector<float> pmf;
  double total_weight{0.0};

  void build(const std::vector<float> &weights);
  [[nodiscard]] std::uint32_t sample_host(float u, float *out_pmf = nullptr) const noexcept;
  [[nodiscard]] bool empty() const noexcept { return prob.empty(); }
};

// Atomic RGB splat film that resolves cleanly into Psycles' combined & sample_count buffers.
class BidirSplatFilm {
public:
  BidirSplatFilm() = default;
  [[nodiscard]] static constexpr std::size_t value_count(std::uint32_t pixels) noexcept {
    return std::size_t{pixels} * 3u;
  }
  void compile(Device &device, bool enable_shader_cache);
  void clear(Stream &stream, std::uint32_t pixel_count);
  void add_to_combined(Stream &stream,
                       BufferView<luisa::float4> combined,
                       BufferView<luisa::uint> sample_count,
                       std::uint32_t pixel_count,
                       std::uint32_t samples,
                       float splat_scale,
                       bool also_add_sample_count);

  [[nodiscard]] Buffer<float> &buffer() noexcept { return _splat_rgb; }
  [[nodiscard]] const Buffer<float> &buffer() const noexcept { return _splat_rgb; }

private:
  Buffer<float> _splat_rgb;
  Shader1D<Buffer<float>, std::uint32_t> _clear_shader;
  Shader1D<Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
           std::uint32_t, std::uint32_t, float, std::uint32_t> _resolve_shader;
};

inline void atomic_splat_rgb(const BufferVar<float> &splat_rgb,
                             UInt index, Float3 c, bool allow_signed = false) noexcept {
  $if(is_finite3(c)) {
    const Float3 sc = allow_signed ? c : max(c, make_float3(0.0f));
    const UInt base = index * 3u;
    if (allow_signed) {
      $if(sc.x != 0.0f) { static_cast<void>(splat_rgb.atomic(base + 0u).fetch_add(sc.x)); };
      $if(sc.y != 0.0f) { static_cast<void>(splat_rgb.atomic(base + 1u).fetch_add(sc.y)); };
      $if(sc.z != 0.0f) { static_cast<void>(splat_rgb.atomic(base + 2u).fetch_add(sc.z)); };
    } else {
      $if(sc.x > 0.0f) { static_cast<void>(splat_rgb.atomic(base + 0u).fetch_add(sc.x)); };
      $if(sc.y > 0.0f) { static_cast<void>(splat_rgb.atomic(base + 1u).fetch_add(sc.y)); };
      $if(sc.z > 0.0f) { static_cast<void>(splat_rgb.atomic(base + 2u).fetch_add(sc.z)); };
    }
  };
}

inline void atomic_splat_rgb(const BufferVar<float> &splat_rgb,
                             UInt px, UInt py, UInt width, UInt height,
                             Float3 c, bool allow_signed = false) noexcept {
  $if((px < width) & (py < height)) {
    atomic_splat_rgb(splat_rgb, py * width + px, c, allow_signed);
  };
}

[[nodiscard]] inline Float bidir_projected_footprint_dP(
    scene::CameraProjection projection,
    const Var<RenderKernelParameters> &params,
    Float3 world_p) noexcept {
  return projected_pixel_width(projection, params, world_p) *
         params.camera_differential_scale;
}

inline void advance_bidir_ray_cone(
    Float prev_dP, Float prev_dD, Float hit_t, Float roughness_sq,
    Bool is_transparent, Bool is_delta,
    Float &next_dP, Float &next_dD) noexcept {
  next_dP = prev_dP + max(hit_t, 0.0f) * prev_dD;
  next_dD = select(
      integrators::transport::differentials::widen_direction(prev_dD, roughness_sq),
      prev_dD,
      is_transparent | is_delta);
}

[[nodiscard]] inline UInt bidir_shader_lcg_state(
    UInt rng_hash, UInt rng_offset, UInt sample_index) noexcept {
  return core::device::lookup3::hash(rng_hash ^ 0xb4bc3953u, rng_offset, sample_index);
}

} // namespace psycles::render::detail::bidir
