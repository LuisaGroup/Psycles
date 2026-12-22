#pragma once

#include "../path_tracer_internal.h"

#include <psycles/luisa/cycles_transform.h>

#include <cstdint>
#include <vector>

namespace psycles::luisa_backend::detail::bidir {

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

struct BidirVertexGpu {
  luisa::float3 p{};
  float pdf_fwd{};
  luisa::float3 ng{};
  float pdf_rev{};
  luisa::float3 ns{};
  float spec_eta{1.0f};
  luisa::float3 wo{};
  luisa::uint inst_id{kInvalidId};
  luisa::float3 beta{};
  luisa::uint prim_id{kInvalidId};
  luisa::float2 bary{};
  luisa::uint light_dist_idx{kInvalidId};
  luisa::uint packed_type_flags{};
};

struct BidirCameraParams {
  luisa::float3 cam_pos{};
  float image_area{1.0f};
  luisa::float3 cam_right{1.0f, 0.0f, 0.0f};
  float near_clip{0.0f};
  luisa::float3 cam_up{0.0f, 1.0f, 0.0f};
  float far_clip{1.0e30f};
  luisa::float3 cam_forward{0.0f, 0.0f, -1.0f};
  luisa::uint is_ortho{0u};
  luisa::float4x4 cam_to_world{};
  luisa::float4x4 world_to_cam{};
  luisa::float4x4 raster_to_cam{};
  luisa::float4x4 cam_to_raster{};
  luisa::uint full_width{1u};
  luisa::uint full_height{1u};
  luisa::uint window_x{0u};
  luisa::uint window_y{0u};
  luisa::uint window_w{1u};
  luisa::uint window_h{1u};
  luisa::uint pad0{0u};
  luisa::uint pad1{0u};
};

struct BidirCameraRay {
  luisa::float3 origin{};
  luisa::float3 dir{};
  float pdf_we_dir{};
  bool valid{};
};

struct BidirCameraWiSample {
  luisa::float3 wi_from_cam{};
  float dist{};
  luisa::float3 cam_pos{};
  float we_splat{};
  luisa::float2 pixel{};
  luisa::uint px{};
  luisa::uint py{};
  bool valid{};
};

} // namespace psycles::luisa_backend::detail::bidir

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirVertexGpu,
             p, pdf_fwd, ng, pdf_rev, ns, spec_eta, wo, inst_id,
             beta, prim_id, bary, light_dist_idx, packed_type_flags){};

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirCameraParams,
             cam_pos, image_area, cam_right, near_clip, cam_up, far_clip,
             cam_forward, is_ortho, cam_to_world, world_to_cam,
             raster_to_cam, cam_to_raster, full_width, full_height,
             window_x, window_y, window_w, window_h, pad0, pad1){};

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirCameraRay,
             origin, dir, pdf_we_dir, valid){};

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirCameraWiSample,
             wi_from_cam, dist, cam_pos, we_splat, pixel, px, py, valid){};

namespace psycles::luisa_backend::detail::bidir {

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
[[nodiscard]] inline void set_flag(Var<BidirVertexGpu> &v,
                                   std::uint32_t flag,
                                   Expr<bool> enabled) noexcept {
  const auto f = unpack_flags(v.packed_type_flags);
  const auto t = unpack_type(v.packed_type_flags);
  const auto nf = select(f & ~flag, f | flag, enabled);
  v.packed_type_flags = pack_type_flags(t, nf);
}

// Pure 32-bit PCG hash RNG (zero shaderInt64 dependency across CUDA/VK/LLVM).
[[nodiscard]] inline UInt pcg_hash32(UInt v) noexcept {
  UInt state = v * 747796405u + 2891336453u;
  UInt word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

[[nodiscard]] inline std::uint32_t host_pcg_hash32(std::uint32_t v) noexcept {
  std::uint32_t state = v * 747796405u + 2891336453u;
  std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

[[nodiscard]] inline float host_hash_float(std::uint32_t seed,
                                           std::uint32_t dim) noexcept {
  const std::uint32_t h = host_pcg_hash32(seed ^ (dim * 0x9e3779b9u + 0x85ebca6bu));
  const float v = static_cast<float>(h >> 8u) * 0x1.0p-24f;
  return v < 0.99999994f ? v : 0.99999994f;
}

[[nodiscard]] inline UInt dsl_mix_seed(UInt a, UInt b) noexcept {
  return pcg_hash32(a ^ pcg_hash32(b + 0x9e3779b9u));
}

[[nodiscard]] inline Float dsl_hash_float(UInt seed, UInt dim) noexcept {
  const UInt h = pcg_hash32(seed ^ (dim * 0x9e3779b9u + 0x85ebca6bu));
  const Float v = cast<float>(h >> 8u) * 0x1.0p-24f;
  return min(v, 0.99999994f);
}

struct PcgRngDsl {
  UInt state{0u};
  UInt inc{0u};

  explicit PcgRngDsl(UInt seed = 1u, UInt stream_id = 0u) noexcept {
    inc = (stream_id << 1u) | 1u;
    state = pcg_hash32(seed + inc);
    state = pcg_hash32(state ^ 0x85ebca6bu);
  }

  [[nodiscard]] UInt next_uint() noexcept {
    state = state * 747796405u + inc;
    const UInt word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
  }

  [[nodiscard]] Float next_float() noexcept {
    const Float v = cast<float>(next_uint() >> 8u) * 0x1.0p-24f;
    return min(v, 0.99999994f);
  }

  [[nodiscard]] Float2 next_float2() noexcept {
    const Float x = next_float();
    const Float y = next_float();
    return make_float2(x, y);
  }

  [[nodiscard]] Float3 next_float3() noexcept {
    const Float x = next_float();
    const Float y = next_float();
    const Float z = next_float();
    return make_float3(x, y, z);
  }
};

// Math & sampling helpers in Luisa DSL.
[[nodiscard]] inline Float luminance(Float3 c) noexcept {
  return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

[[nodiscard]] inline Bool is_finite3(Float3 c) noexcept {
  return !isnan(c.x) & !isinf(c.x) & !isnan(c.y) & !isinf(c.y) &
         !isnan(c.z) & !isinf(c.z);
}

[[nodiscard]] inline Float3 sanitize_radiance(Float3 c) noexcept {
  return select(make_float3(0.0f), max(c, make_float3(0.0f)), is_finite3(c));
}

[[nodiscard]] inline Bool is_black(Float3 c) noexcept {
  return (c.x <= 0.0f) & (c.y <= 0.0f) & (c.z <= 0.0f);
}

[[nodiscard]] inline Float max_component(Float3 c) noexcept {
  return max(c.x, max(c.y, c.z));
}

[[nodiscard]] inline Float3 safe_normalize(Float3 v,
                                           Float3 fallback = make_float3(0.0f, 0.0f, 1.0f)) noexcept {
  const Float len2 = dot(v, v);
  return select(fallback, v * rsqrt(max(len2, 1.0e-30f)), len2 > 1.0e-20f);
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

// Camera parameter builder & DSL functions.
[[nodiscard]] BidirCameraParams build_bidir_camera_params(
    const RenderKernelParameters &params,
    CameraProjection projection,
    const PixelWindow &window) noexcept;

[[nodiscard]] Var<BidirCameraRay> bidir_camera_generate_ray(
    const Var<BidirCameraParams> &cam,
    UInt px, UInt py, Float2 sub_u) noexcept;

[[nodiscard]] Float bidir_camera_pdf_we_dir(
    const Var<BidirCameraParams> &cam,
    Float3 dir_world) noexcept;

[[nodiscard]] Var<BidirCameraWiSample> bidir_camera_sample_wi(
    const Var<BidirCameraParams> &cam,
    Float3 ref_p) noexcept;

// Atomic RGB splat film that resolves cleanly into Psycles' combined & sample_count buffers.
class BidirSplatFilm {
public:
  BidirSplatFilm() = default;
  void initialize(Device &device, std::uint32_t pixel_count, bool enable_shader_cache = true);
  void clear(Stream &stream);
  void add_to_combined(Stream &stream,
                       BufferView<luisa::float4> combined,
                       BufferView<luisa::uint> sample_count,
                       std::uint32_t pixel_count,
                       std::uint32_t samples,
                       float splat_scale,
                       bool also_add_sample_count);

  [[nodiscard]] Buffer<float> &buffer() noexcept { return _splat_rgb; }
  [[nodiscard]] const Buffer<float> &buffer() const noexcept { return _splat_rgb; }
  [[nodiscard]] std::uint32_t pixel_count() const noexcept { return _pixel_count; }

private:
  std::uint32_t _pixel_count{0u};
  Buffer<float> _splat_rgb;
  Shader1D<Buffer<float>, std::uint32_t> _clear_shader;
  Shader1D<Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
           std::uint32_t, std::uint32_t, float, std::uint32_t> _resolve_shader;
};

inline void atomic_splat_rgb(const BufferVar<float> &splat_rgb,
                             UInt px, UInt py, UInt width, UInt height,
                             Float3 c) noexcept {
  $if((px < width) & (py < height) & is_finite3(c)) {
    const Float3 sc = max(c, make_float3(0.0f));
    const UInt base = (py * width + px) * 3u;
    $if(sc.x > 0.0f) { static_cast<void>(splat_rgb.atomic(base + 0u).fetch_add(sc.x)); };
    $if(sc.y > 0.0f) { static_cast<void>(splat_rgb.atomic(base + 1u).fetch_add(sc.y)); };
    $if(sc.z > 0.0f) { static_cast<void>(splat_rgb.atomic(base + 2u).fetch_add(sc.z)); };
  };
}

} // namespace psycles::luisa_backend::detail::bidir
