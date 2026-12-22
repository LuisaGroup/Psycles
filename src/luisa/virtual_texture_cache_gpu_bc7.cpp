#include "virtual_texture_cache_gpu_bc.h"

#include <psycles/luisa/cost_model.h>

#include <array>
#include <cstdint>

#include <luisa/dsl/constant.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>

namespace psycles::luisa_backend::detail {
namespace {

using namespace luisa;
using namespace luisa::compute;

inline constexpr luisa::uint kBc7BlockSize = 128u;

void compute_block_origin_dsl(
    UInt P,
    UInt gid,
    UInt &tile_base,
    UInt &base_x,
    UInt &base_y) noexcept {
  // P is a power of two >= 4; exact shift/mask math replaces two udivs.
  const UInt bx_count = P >> 2u;
  const UInt bx_shift = ctz(bx_count);
  const UInt bpt_shift = bx_shift << 1u;
  const UInt tile_idx = gid >> bpt_shift;
  const UInt local_blk = gid & ((1u << bpt_shift) - 1u);
  const UInt blk_y = local_blk >> bx_shift;
  const UInt blk_x = local_blk & (bx_count - 1u);
  tile_base = (tile_idx * P) << ctz(P);
  base_x = blk_x << 2u;
  base_y = blk_y << 2u;
}

inline constexpr std::array<int, 4u> kWeight2{0, 21, 43, 64};
inline constexpr std::array<int, 8u> kWeight3{0, 9, 18, 27, 37, 46, 55, 64};
inline constexpr std::array<int, 16u> kWeight4{
    0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

// Exact closed forms for the BC7 2-/3-/4-bit interpolation weights:
//   weight2(k) = floor((k * 64 + 1) / 3)
//   weight3(k) = floor((k * 64 + 3) / 7)
//   weight4(k) = floor((k * 128 + 15) / 30)
// All three divisions lower to exact magic-multiply shifts, replacing dynamic
// Constant table lookups (UBO loads on VK, wide OpSelect chains on DX).
[[nodiscard]] UInt bc7_weight2_dsl(UInt k) noexcept { return ((k * 64u + 1u) * 43691u) >> 17u; }
[[nodiscard]] UInt bc7_weight3_dsl(UInt k) noexcept { return ((k * 64u + 3u) * 9363u) >> 16u; }
[[nodiscard]] UInt bc7_weight4_dsl(UInt k) noexcept { return ((k * 128u + 15u) * 2185u) >> 16u; }
[[nodiscard]] consteval bool bc7_weight_formulas_exact() noexcept {
  for (std::size_t k = 0u; k < 16u; ++k) {
    const auto kk = static_cast<std::uint32_t>(k);
    const auto w4 = static_cast<std::uint32_t>(kWeight4[k]);
    const auto w3 = k < 8u ? static_cast<std::uint32_t>(kWeight3[k]) : 0u;
    const auto w2 = k < 4u ? static_cast<std::uint32_t>(kWeight2[k]) : 0u;
    if (k < 4u && (w2 != (kk * 64u + 1u) / 3u || w2 != ((kk * 64u + 1u) * 43691u) >> 17u)) { return false; }
    if (k < 8u && (w3 != (kk * 64u + 3u) / 7u || w3 != ((kk * 64u + 3u) * 9363u) >> 16u)) { return false; }
    if (w4 != (kk * 128u + 15u) / 30u || w4 != ((kk * 128u + 15u) * 2185u) >> 16u) { return false; }
  }
  return true;
}
static_assert(bc7_weight_formulas_exact());

// Mask with `value` in every packed 3-bit field of an 8-pixel index half.
[[nodiscard]] consteval std::uint32_t bc7_rep3_field_mask(std::uint32_t value) noexcept {
  std::uint32_t m = 0u;
  for (std::uint32_t i = 0u; i < 8u; ++i) {
    m |= (value & 7u) << (i * 3u);
  }
  return m;
}
inline constexpr std::uint32_t kBc7Field3All7 = bc7_rep3_field_mask(7u);
inline constexpr std::uint32_t kBc7Field3All3 = bc7_rep3_field_mask(3u);

// Read the `i`-th packed 3-bit index (host-unrolled i keeps it constant).
[[nodiscard]] UInt bc7_read_field3_dsl(UInt lo, UInt hi, std::uint32_t i) noexcept {
  return (i < 8u) ? ((lo >> static_cast<std::uint32_t>(i * 3u)) & 7u)
                  : ((hi >> static_cast<std::uint32_t>((i - 8u) * 3u)) & 7u);
}

// Dynamic read at a runtime pixel index (2-subset anchors).
[[nodiscard]] UInt bc7_read_field3_at_dsl(
    UInt lo, UInt hi, UInt i) noexcept {
  const UInt sh = (i & 7u) * 3u;
  return ite(i < 8u, (lo >> sh) & 7u, (hi >> sh) & 7u);
}

// Expand a 16-bit subset mask into 3-bit-per-pixel XOR masks (pixels 0..7 in
// lo, 8..15 in hi) for subset 0 (`m0`, 7 per subset-0 pixel) and subset 1
// (`m1`, 7 per subset-1 pixel).
void bc7_expand_pmask3_dsl(
    UInt pmask, UInt &m0_lo, UInt &m0_hi, UInt &m1_lo, UInt &m1_hi) noexcept {
  UInt lo = 0u, hi = 0u;
  $for(i, 8u) {
    const UInt iu = cast<uint>(i);
    const UInt sh = iu * 3u;
    const UInt bit_lo = (pmask >> iu) & 1u;
    const UInt bit_hi = (pmask >> (iu + 8u)) & 1u;
    lo |= ite(bit_lo == 0u, 7u, 0u) << sh;
    hi |= ite(bit_hi == 0u, 7u, 0u) << sh;
  };
  m0_lo = lo;
  m0_hi = hi;
  m1_lo = kBc7Field3All7 ^ lo;
  m1_hi = kBc7Field3All7 ^ hi;
}

// Merge one subset's endpoints/P-bits into the 4-per-channel interleaved
// layout without dynamic indexing (keeps the arrays in registers).
template <std::size_t N>
void bc7_merge_subset_ep_dsl(
    ArrayUInt<N> &cur_ep,
    const ArrayUInt<N / 4u> &sub_c0,
    const ArrayUInt<N / 4u> &sub_c1,
    UInt sub_u) noexcept {
  for (std::uint32_t ch = 0u; ch < static_cast<std::uint32_t>(N / 4u); ++ch) {
    const UInt c0v = sub_c0[ch], c1v = sub_c1[ch];
    cur_ep[ch * 4u + 0u] = ite(sub_u == 0u, c0v, cur_ep[ch * 4u + 0u]); cur_ep[ch * 4u + 1u] = ite(sub_u == 0u, c1v, cur_ep[ch * 4u + 1u]);
    cur_ep[ch * 4u + 2u] = ite(sub_u == 0u, cur_ep[ch * 4u + 2u], c0v); cur_ep[ch * 4u + 3u] = ite(sub_u == 0u, cur_ep[ch * 4u + 3u], c1v);
  }
}
template <std::size_t NP>
void bc7_merge_subset_p_dsl(
    ArrayUInt<NP> &cur_p, UInt sub_u, UInt sub_p0, UInt sub_p1) noexcept {
  cur_p[0] = ite(sub_u == 0u, sub_p0, cur_p[0]);
  cur_p[1] = ite(sub_u == 0u, (NP == 2u) ? sub_p0 : sub_p1, cur_p[1]);
  if constexpr (NP == 4u) {
    cur_p[2] = ite(sub_u == 0u, cur_p[2], sub_p0);
    cur_p[3] = ite(sub_u == 0u, cur_p[3], sub_p1);
  }
}

// Full 64-entry BC7 2-subset partition masks & second anchor indices (identical
// to DirectXTex bc7_header). Pixel 0 is always subset 0 anchor.
inline constexpr std::array<std::uint32_t, 64u> kPart2Masks{
    0xccccu, 0x8888u, 0xeeeeu, 0xecc8u, 0xc880u, 0xfeecu, 0xfec8u, 0xec80u,
    0xc800u, 0xffecu, 0xfe80u, 0xe800u, 0xffe8u, 0xff00u, 0xfff0u, 0xf000u,
    0xf710u, 0x008eu, 0x7100u, 0x08ceu, 0x008cu, 0x7310u, 0x3100u, 0x8cceu,
    0x088cu, 0x3110u, 0x6666u, 0x366cu, 0x17e8u, 0x0ff0u, 0x718eu, 0x399cu,
    0xaaaau, 0xf0f0u, 0x5a5au, 0x33ccu, 0x3c3cu, 0x55aau, 0x9696u, 0xa55au,
    0x73ceu, 0x13c8u, 0x324cu, 0x3bdcu, 0x6996u, 0xc33cu, 0x9966u, 0x0660u,
    0x0272u, 0x04e4u, 0x4e40u, 0x2720u, 0xc936u, 0x936cu, 0x39c6u, 0x639cu,
    0x9336u, 0x9cc6u, 0x817eu, 0xe718u, 0xccf0u, 0x0fccu, 0x7744u, 0xee22u};

inline constexpr std::array<std::uint32_t, 64u> kPart2Anchor{
    15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u,
    15u, 15u, 15u, 15u, 2u,  8u,  2u,  2u,  8u,  8u,  15u, 2u,  8u,
    2u,  2u,  8u,  8u,  2u,  2u,  15u, 15u, 6u,  8u,  2u,  8u,  15u,
    15u, 2u,  8u,  2u,  2u,  2u,  15u, 15u, 6u,  6u,  2u,  6u,  8u,
    15u, 15u, 2u,  2u,  15u, 15u, 15u, 15u, 15u, 2u,  2u,  15u};

// Full 64-entry BC7 3-subset partition masks (2b per pixel) & anchors 1 and 2.
inline constexpr std::array<std::uint32_t, 64u> kPart3Masks{
    0xaa685050u, 0x6a5a5040u, 0x5a5a4200u, 0x5450a0a8u,
    0xa5a50000u, 0xa0a05050u, 0x5555a0a0u, 0x5a5a5050u,
    0xaa550000u, 0xaa555500u, 0xaaaa5500u, 0x90909090u,
    0x94949494u, 0xa4a4a4a4u, 0xa9a59450u, 0x2a0a4250u,
    0xa5945040u, 0x0a425054u, 0xa5a5a500u, 0x55a0a0a0u,
    0xa8a85454u, 0x6a6a4040u, 0xa4a45000u, 0x1a1a0500u,
    0x0050a4a4u, 0xaaa59090u, 0x14696914u, 0x69691400u,
    0xa08585a0u, 0xaa821414u, 0x50a4a450u, 0x6a5a0200u,
    0xa9a58000u, 0x5090a0a8u, 0xa8a09050u, 0x24242424u,
    0x00aa5500u, 0x24924924u, 0x24499224u, 0x50a50a50u,
    0x500aa550u, 0xaaaa4444u, 0x66660000u, 0xa5a0a5a0u,
    0x50a050a0u, 0x69286928u, 0x44aaaa44u, 0x66666600u,
    0xaa444444u, 0x54a854a8u, 0x95809580u, 0x96969600u,
    0xa85454a8u, 0x80959580u, 0xaa141414u, 0x96960000u,
    0xaaaa1414u, 0xa05050a0u, 0xa0a5a5a0u, 0x96000000u,
    0x40804080u, 0xa9a8a9a8u, 0xaaaaaa44u, 0x2a4a5254u};

inline constexpr std::array<std::uint32_t, 64u> kPart3Anchor1{
    3u,  3u,  15u, 15u, 8u,  3u,  15u, 15u, 8u,  8u,  6u,  6u,  6u,
    5u,  3u,  3u,  3u,  3u,  8u,  15u, 3u,  3u,  6u,  10u, 5u,  8u,
    8u,  6u,  8u,  5u,  15u, 15u, 8u,  15u, 3u,  5u,  6u,  10u, 8u,
    15u, 15u, 3u,  15u, 5u,  15u, 15u, 15u, 15u, 3u,  15u, 5u,  5u,
    5u,  8u,  5u,  10u, 5u,  10u, 8u,  13u, 15u, 12u, 3u,  3u};

inline constexpr std::array<std::uint32_t, 64u> kPart3Anchor2{
    15u, 8u,  8u,  3u,  15u, 15u, 3u,  8u,  15u, 15u, 15u, 15u, 15u,
    15u, 15u, 8u,  15u, 8u,  15u, 3u,  15u, 8u,  15u, 8u,  3u,  15u,
    6u,  10u, 15u, 15u, 10u, 8u,  15u, 3u,  15u, 10u, 10u, 8u,  9u,
    10u, 6u,  15u, 8u,  15u, 3u,  6u,  6u,  8u,  15u, 3u,  15u, 15u,
    15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 3u,  15u, 15u, 8u};

struct Bc7DslBit128 {
  UInt w0{0u};
  UInt w1{0u};
  UInt w2{0u};
  UInt w3{0u};
  UInt pos{0u};

  void write(UInt val, UInt bits) noexcept {
    const UInt mask = (1u << bits) - 1u;
    const UInt v = val & mask;
    const UInt word = pos >> 5u;
    const UInt sh = pos & 31u;
    const UInt lo_part = v << sh;
    $if(word == 0u) {
      w0 |= lo_part;
      $if(sh + bits > 32u) { w1 |= (v >> (32u - sh)); };
    } $elif(word == 1u) {
      w1 |= lo_part;
      $if(sh + bits > 32u) { w2 |= (v >> (32u - sh)); };
    } $elif(word == 2u) {
      w2 |= lo_part;
      $if(sh + bits > 32u) { w3 |= (v >> (32u - sh)); };
    } $else {
      w3 |= lo_part;
    };
    pos += bits;
  }
};

// Write 16 packed 3-bit indices with reduced anchor bit-widths.
void bc7_write_part2_indices_dsl(
    Bc7DslBit128 &cand, UInt lo, UInt hi, UInt anchor2,
    std::uint32_t anchor_bits, std::uint32_t other_bits) noexcept {
  for (std::uint32_t i = 0u; i < 16u; ++i) {
    const UInt v = bc7_read_field3_dsl(lo, hi, i);
    UInt b = ite(anchor2 == static_cast<std::uint32_t>(i),
                 anchor_bits, other_bits);
    if (i == 0u) { b = anchor_bits; }
    cand.write(v, b);
  }
}

[[nodiscard]] Int bc7_interp_dsl(Int e0, Int e1, Int w) noexcept {
  return ((64 - w) * e0 + w * e1 + 32) >> 6;
}
[[nodiscard]] Int bc7_interp_weight_dsl(Int e0, Int e1, UInt w) noexcept {
  return bc7_interp_dsl(e0, e1, cast<int>(w));
}

static_assert((kBc7BlockSize % 32u) == 0u);

// Thread-private, bank-conflict-free packed RGBA8 pixel accessors: pixel i for
// lane tid lives at sh_rgba[i * kBc7BlockSize + tid]. Every lane accesses only
// its own column, so no sync_block() is needed and 16-element pixel arrays stay
// out of registers and local memory.
[[nodiscard]] Int4 bc7_read_rgba_i(
    const Shared<uint> &sh_rgba, const UInt &tid, const UInt &i) noexcept {
  const UInt w = sh_rgba.read(i * kBc7BlockSize + tid);
  return make_int4(cast<int>(w & 0xffu), cast<int>((w >> 8u) & 0xffu),
                   cast<int>((w >> 16u) & 0xffu), cast<int>(w >> 24u));
}

[[nodiscard]] Float4 bc7_read_rgba_f(
    const Shared<uint> &sh_rgba, const UInt &tid, const UInt &i) noexcept {
  const UInt w = sh_rgba.read(i * kBc7BlockSize + tid);
  return make_float4(cast<float>(w & 0xffu), cast<float>((w >> 8u) & 0xffu),
                     cast<float>((w >> 16u) & 0xffu), cast<float>(w >> 24u));
}

[[nodiscard]] Int4 bc7_read_rot_i(
    const Shared<uint> &sh_rgba, const UInt &tid, const UInt &i,
    const UInt &rot) noexcept {
  const Int4 px = bc7_read_rgba_i(sh_rgba, tid, i);
  return make_int4(
      ite(rot == 1u, px.w, px.x),
      ite(rot == 2u, px.w, px.y),
      ite(rot == 3u, px.w, px.z),
      ite(rot == 1u, px.x, ite(rot == 2u, px.y, ite(rot == 3u, px.z, px.w))));
}

void pca_ls_rgb_subset(
    const Shared<uint> &sh_rgba,
    const UInt &tid,
    UInt mask,
    bool is_3sub,
    UInt target_sub,
    int max_idx,
    int pca_iters,
    int ls_iters,
    Float3 &out_e0,
    Float3 &out_e1) noexcept {
  Float3 s_mean = make_float3(0.0f);
  Float3 s_min = make_float3(255.0f);
  Float3 s_max = make_float3(0.0f);
  Int cnt = 0;
  $for(i, 16u) {
    const UInt sub =
        is_3sub ? ((mask >> (cast<uint>(i) * 2u)) & 3u)
                : ((mask >> cast<uint>(i)) & 1u);
    $if(sub == target_sub) {
      cnt += 1;
      const Float3 px = bc7_read_rgba_f(sh_rgba, tid, i).xyz();
      s_mean += px;
      s_min = min(s_min, px);
      s_max = max(s_max, px);
    };
  };
  $if(cnt <= 0) {
    out_e0 = make_float3(0.0f);
    out_e1 = make_float3(0.0f);
    return;
  };
  s_mean *= 1.0f / cast<float>(cnt);
  out_e0 = s_mean;
  out_e1 = s_mean;

  Float sc00 = 0.0f, sc01 = 0.0f, sc02 = 0.0f;
  Float sc11 = 0.0f, sc12 = 0.0f, sc22 = 0.0f;
  $for(i, 16u) {
    const UInt sub =
        is_3sub ? ((mask >> (cast<uint>(i) * 2u)) & 3u)
                : ((mask >> cast<uint>(i)) & 1u);
    $if(sub == target_sub) {
      const Float3 px = bc7_read_rgba_f(sh_rgba, tid, i).xyz();
      const Float d0 = px.x - s_mean.x;
      const Float d1 = px.y - s_mean.y;
      const Float d2 = px.z - s_mean.z;
      sc00 += d0 * d0;
      sc01 += d0 * d1;
      sc02 += d0 * d2;
      sc11 += d1 * d1;
      sc12 += d1 * d2;
      sc22 += d2 * d2;
    };
  };
  Float3 s_axis = s_max - s_min;
  const Float s_n2 = dot(s_axis, s_axis);
  $if(s_n2 > 1e-6f) {
    s_axis *= rsqrt(s_n2);
    for (int it = 0; it < pca_iters; ++it) {
      const Float3 nxt = make_float3(
          sc00 * s_axis.x + sc01 * s_axis.y + sc02 * s_axis.z,
          sc01 * s_axis.x + sc11 * s_axis.y + sc12 * s_axis.z,
          sc02 * s_axis.x + sc12 * s_axis.y + sc22 * s_axis.z);
      const Float n2 = dot(nxt, nxt);
      $if(n2 > 1e-8f) { s_axis = nxt * rsqrt(n2); };
    }
    Float stmin = 1e30f;
    Float stmax = -1e30f;
    $for(i, 16u) {
      const UInt sub =
          is_3sub ? ((mask >> (cast<uint>(i) * 2u)) & 3u)
                  : ((mask >> cast<uint>(i)) & 1u);
      $if(sub == target_sub) {
        const Float p = dot(bc7_read_rgba_f(sh_rgba, tid, i).xyz() - s_mean, s_axis);
        stmin = min(stmin, p);
        stmax = max(stmax, p);
      };
    };
    out_e0 = clamp(s_mean + stmin * s_axis, 0.0f, 255.0f);
    out_e1 = clamp(s_mean + stmax * s_axis, 0.0f, 255.0f);
  };

  const float max_f = static_cast<float>(max_idx);
  for (int it = 0; it < ls_iters; ++it) {
    const Float3 sdiff = out_e1 - out_e0;
    const Float slen2 = dot(sdiff, sdiff);
    $if(slen2 > 1e-6f) {
      const Float inv_l2 = 1.0f / slen2;
      Float a2 = 0.0f, ab = 0.0f, b2 = 0.0f;
      Float3 rhs0 = make_float3(0.0f);
      Float3 rhs1 = make_float3(0.0f);
      $for(i, 16u) {
        const UInt sub =
            is_3sub ? ((mask >> (cast<uint>(i) * 2u)) & 3u)
                    : ((mask >> cast<uint>(i)) & 1u);
        $if(sub == target_sub) {
          const Float3 px = bc7_read_rgba_f(sh_rgba, tid, i).xyz();
          const Float t = clamp(dot(px - out_e0, sdiff) * inv_l2, 0.0f, 1.0f);
          const UInt k = clamp(cast<uint>(round(t * max_f)), 0u,
                               static_cast<std::uint32_t>(max_idx));
          const UInt w = (max_idx == 15)
                             ? bc7_weight4_dsl(k)
                             : ((max_idx == 7) ? bc7_weight3_dsl(k)
                                               : bc7_weight2_dsl(k));
          const Float b = cast<float>(w) * (1.0f / 64.0f);
          const Float a = 1.0f - b;
          a2 += a * a;
          ab += a * b;
          b2 += b * b;
          rhs0 += a * px;
          rhs1 += b * px;
        };
      };
      const Float det = a2 * b2 - ab * ab;
      $if(det > 1e-6f) {
        const Float inv_d = 1.0f / det;
        out_e0 = clamp((b2 * rhs0 - ab * rhs1) * inv_d, 0.0f, 255.0f);
        out_e1 = clamp((-ab * rhs0 + a2 * rhs1) * inv_d, 0.0f, 255.0f);
      };
    };
  }
}

void pca_ls_rgba_subset(
    const Shared<uint> &sh_rgba,
    const UInt &tid,
    UInt pmask,
    UInt target_sub,
    int pca_iters,
    int ls_iters,
    Float4 &out_e0,
    Float4 &out_e1) noexcept {
  Float4 s_mean = make_float4(0.0f);
  Float4 s_min = make_float4(255.0f);
  Float4 s_max = make_float4(0.0f);
  Int cnt = 0;
  $for(i, 16u) {
    $if(((pmask >> cast<uint>(i)) & 1u) == target_sub) {
      cnt += 1;
      const Float4 px = bc7_read_rgba_f(sh_rgba, tid, i);
      s_mean += px;
      s_min = min(s_min, px);
      s_max = max(s_max, px);
    };
  };
  $if(cnt <= 0) {
    out_e0 = make_float4(0.0f);
    out_e1 = make_float4(0.0f);
    return;
  };
  s_mean *= 1.0f / cast<float>(cnt);
  out_e0 = s_mean;
  out_e1 = s_mean;

  Float sc00 = 0.0f, sc01 = 0.0f, sc02 = 0.0f, sc03 = 0.0f;
  Float sc11 = 0.0f, sc12 = 0.0f, sc13 = 0.0f;
  Float sc22 = 0.0f, sc23 = 0.0f, sc33 = 0.0f;
  $for(i, 16u) {
    $if(((pmask >> cast<uint>(i)) & 1u) == target_sub) {
      const Float4 px = bc7_read_rgba_f(sh_rgba, tid, i);
      const Float d0 = px.x - s_mean.x;
      const Float d1 = px.y - s_mean.y;
      const Float d2 = px.z - s_mean.z;
      const Float d3 = px.w - s_mean.w;
      sc00 += d0 * d0; sc01 += d0 * d1; sc02 += d0 * d2; sc03 += d0 * d3;
      sc11 += d1 * d1; sc12 += d1 * d2; sc13 += d1 * d3;
      sc22 += d2 * d2; sc23 += d2 * d3; sc33 += d3 * d3;
    };
  };
  Float4 s_axis = s_max - s_min;
  const Float s_n2 = dot(s_axis, s_axis);
  $if(s_n2 > 1e-6f) {
    s_axis *= rsqrt(s_n2);
    for (int it = 0; it < pca_iters; ++it) {
      const Float4 nxt = make_float4(
          sc00 * s_axis.x + sc01 * s_axis.y + sc02 * s_axis.z + sc03 * s_axis.w,
          sc01 * s_axis.x + sc11 * s_axis.y + sc12 * s_axis.z + sc13 * s_axis.w,
          sc02 * s_axis.x + sc12 * s_axis.y + sc22 * s_axis.z + sc23 * s_axis.w,
          sc03 * s_axis.x + sc13 * s_axis.y + sc23 * s_axis.z + sc33 * s_axis.w);
      const Float n2 = dot(nxt, nxt);
      $if(n2 > 1e-8f) { s_axis = nxt * rsqrt(n2); };
    }
    Float stmin = 1e30f;
    Float stmax = -1e30f;
    $for(i, 16u) {
      $if(((pmask >> cast<uint>(i)) & 1u) == target_sub) {
        const Float p = dot(bc7_read_rgba_f(sh_rgba, tid, i) - s_mean, s_axis);
        stmin = min(stmin, p);
        stmax = max(stmax, p);
      };
    };
    out_e0 = clamp(s_mean + stmin * s_axis, 0.0f, 255.0f);
    out_e1 = clamp(s_mean + stmax * s_axis, 0.0f, 255.0f);
  };

  for (int it = 0; it < ls_iters; ++it) {
    const Float4 sdiff = out_e1 - out_e0;
    const Float slen2 = dot(sdiff, sdiff);
    $if(slen2 > 1e-6f) {
      const Float inv_l2 = 1.0f / slen2;
      Float a2 = 0.0f, ab = 0.0f, b2 = 0.0f;
      Float4 rhs0 = make_float4(0.0f);
      Float4 rhs1 = make_float4(0.0f);
      $for(i, 16u) {
        $if(((pmask >> cast<uint>(i)) & 1u) == target_sub) {
          const Float4 px = bc7_read_rgba_f(sh_rgba, tid, i);
          const Float t = clamp(dot(px - out_e0, sdiff) * inv_l2, 0.0f, 1.0f);
          const Int k = clamp(cast<int>(round(t * 3.0f)), 0, 3);
          const Float b = cast<float>(bc7_weight2_dsl(cast<uint>(k))) * (1.0f / 64.0f);
          const Float a = 1.0f - b;
          a2 += a * a; ab += a * b; b2 += b * b;
          rhs0 += a * px; rhs1 += b * px;
        };
      };
      const Float det = a2 * b2 - ab * ab;
      $if(det > 1e-6f) {
        const Float inv_d = 1.0f / det;
        out_e0 = clamp((b2 * rhs0 - ab * rhs1) * inv_d, 0.0f, 255.0f);
        out_e1 = clamp((-ab * rhs0 + a2 * rhs1) * inv_d, 0.0f, 255.0f);
      };
    };
  }
}

void screen_top_part2_dsl(
    const Shared<uint> &sh_rgba,
    const UInt &tid,
    Bool include_alpha,
    const Expr<Buffer<luisa::uint>> &part_masks,
    UInt part_limit,
    UInt &tp0, UInt &tp1, UInt &tp2, UInt &tp3) noexcept {
  tp0 = 0u; tp1 = 0u; tp2 = 0u; tp3 = 0u;
  UInt ts0 = 0xffffffffu, ts1 = 0xffffffffu, ts2 = 0xffffffffu, ts3 = 0xffffffffu;
  $for(p, part_limit) {
    const UInt pmask = part_masks.read(p);
    Int mn0r = 255, mn0g = 255, mn0b = 255, mn0a = 255;
    Int mx0r = 0, mx0g = 0, mx0b = 0, mx0a = 0;
    Int mn1r = 255, mn1g = 255, mn1b = 255, mn1a = 255;
    Int mx1r = 0, mx1g = 0, mx1b = 0, mx1a = 0;
    // pmask and i are warp-uniform across the entire block, so branching on
    // bit == 0u has zero divergence and halves min/max ALU work vs select.
    const Int c1 = cast<int>(popcount(pmask));
    const Int c0 = 16 - c1;
    $for(i, 16u) {
      const UInt bit = (pmask >> cast<uint>(i)) & 1u;
      const Int4 px = bc7_read_rgba_i(sh_rgba, tid, i);
      $if(bit == 0u) {
        mn0r = min(mn0r, px.x); mx0r = max(mx0r, px.x);
        mn0g = min(mn0g, px.y); mx0g = max(mx0g, px.y);
        mn0b = min(mn0b, px.z); mx0b = max(mx0b, px.z);
        $if(include_alpha) {
          mn0a = min(mn0a, px.w); mx0a = max(mx0a, px.w);
        };
      } $else {
        mn1r = min(mn1r, px.x); mx1r = max(mx1r, px.x);
        mn1g = min(mn1g, px.y); mx1g = max(mx1g, px.y);
        mn1b = min(mn1b, px.z); mx1b = max(mx1b, px.z);
        $if(include_alpha) {
          mn1a = min(mn1a, px.w); mx1a = max(mx1a, px.w);
        };
      };
    };
    const Int dr0 = max(mx0r - mn0r, 0), dg0 = max(mx0g - mn0g, 0);
    const Int db0 = max(mx0b - mn0b, 0), da0 = ite(include_alpha, max(mx0a - mn0a, 0), 0);
    const Int dr1 = max(mx1r - mn1r, 0), dg1 = max(mx1g - mn1g, 0);
    const Int db1 = max(mx1b - mn1b, 0), da1 = ite(include_alpha, max(mx1a - mn1a, 0), 0);
    const UInt score =
        cast<uint>(c0 * (dr0 * dr0 + dg0 * dg0 + db0 * db0 + da0 * da0) +
                   c1 * (dr1 * dr1 + dg1 * dg1 + db1 * db1 + da1 * da1));
    UInt cp = cast<uint>(p), cs = score;
    auto insert_slot = [&](UInt &slot_s, UInt &slot_p) noexcept {
      const Bool better = cs < slot_s;
      const UInt ns = ite(better, cs, slot_s);
      const UInt np = ite(better, cp, slot_p);
      cs = ite(better, slot_s, cs);
      cp = ite(better, slot_p, cp);
      slot_s = ns;
      slot_p = np;
    };
    insert_slot(ts0, tp0);
    insert_slot(ts1, tp1);
    insert_slot(ts2, tp2);
    insert_slot(ts3, tp3);
  };
}

} // namespace

std::vector<luisa::uint> vt_gpu_bc7_partition_table_host() {
  std::vector<luisa::uint> table;
  table.reserve(320u);
  table.insert(table.end(), kPart2Masks.begin(), kPart2Masks.end());
  table.insert(table.end(), kPart2Anchor.begin(), kPart2Anchor.end());
  table.insert(table.end(), kPart3Masks.begin(), kPart3Masks.end());
  table.insert(table.end(), kPart3Anchor1.begin(), kPart3Anchor1.end());
  table.insert(table.end(), kPart3Anchor2.begin(), kPart3Anchor2.end());
  return table;
}

VtGpuBc7BlockShader compile_vt_gpu_bc7_shader(luisa::compute::Device &device) {
  return device.compile<1>(
      [](ByteBufferVar in_tiles, ByteBufferVar out_blocks,
         BufferVar<luisa::uint> bc_table,
         UInt P, UInt total_blocks, UInt quality) noexcept {
        set_block_size(kBc7BlockSize, 1u, 1u);
      const Expr<Buffer<luisa::uint>> part_table = bc_table;
        const UInt tid = thread_x();
        Shared<uint> sh_rgba{16u * kBc7BlockSize};
        const UInt gid = dispatch_x();
        $if(gid >= total_blocks) { $return(); };

        UInt tile_base = 0u, base_x = 0u, base_y = 0u;
        compute_block_origin_dsl(P, gid, tile_base, base_x, base_y);

        Int min_r = 255, max_r = 0;
        Int min_g = 255, max_g = 0;
        Int min_b = 255, max_b = 0;
        Int min_a = 255, max_a = 0;
        Float4 mean4 = make_float4(0.0f);
        auto consume_pixel = [&](const UInt &packed,
                                 std::uint32_t i) noexcept {
            sh_rgba.write(i * kBc7BlockSize + tid, packed);
            const Int r = cast<int>(packed & 0xffu);
            const Int g = cast<int>((packed >> 8u) & 0xffu);
            const Int b = cast<int>((packed >> 16u) & 0xffu);
            const Int a = cast<int>((packed >> 24u) & 0xffu);
            mean4 += make_float4(cast<float>(r), cast<float>(g),
                                 cast<float>(b), cast<float>(a));
            min_r = min(min_r, r);
            max_r = max(max_r, r);
            min_g = min(min_g, g);
            max_g = max(max_g, g);
            min_b = min(min_b, b);
            max_b = max(max_b, b);
            min_a = min(min_a, a);
            max_a = max(max_a, a);
        };
        for (std::uint32_t py = 0u; py < 4u; ++py) {
          // P and base_x are multiples of 4, so `row` is a multiple of 4
          // and `row * 4u` is a 16-byte-aligned byte offset.
          const UInt row = tile_base + (base_y + py) * P + base_x;
          const auto row_px = in_tiles.read<luisa::uint4>(row * 4u);
          consume_pixel(row_px.x, py * 4u + 0u);
          consume_pixel(row_px.y, py * 4u + 1u);
          consume_pixel(row_px.z, py * 4u + 2u);
          consume_pixel(row_px.w, py * 4u + 3u);
        }

        const Bool all_same = (min_r == max_r) & (min_g == max_g) &
                              (min_b == max_b) & (min_a == max_a);
        $if(all_same) {
          // Constant block. Mode 6 expands each endpoint as (c << 1) | p and
          // index 0 decodes exactly to endpoint 0; index 7 uses weight
          // kWeight4[7] = 30 (not 64), so it blends both endpoints.
          ArrayInt<4> target;
          target[0] = min_r; target[1] = min_g;
          target[2] = min_b; target[3] = min_a;
          const UInt lsb_or =
              cast<uint>(min_r | min_g | min_b | min_a) & 1u;
          const UInt lsb_and =
              cast<uint>(min_r & min_g & min_b & min_a) & 1u;
          $if(lsb_or == lsb_and) {
            // Same channel parity: c0 = c1 = color >> 1 with p0 = p1 = lsb
            // and index 0 (weight 0) reproduces the solid color exactly.
            Bc7DslBit128 bw;
            bw.write(0x40u, 7u);
            for (std::uint32_t ch = 0u; ch < 4u; ++ch) {
              const UInt q = cast<uint>(target[ch] >> 1);
              bw.write(q, 7u);
              bw.write(q, 7u);
            };
            bw.write(lsb_and, 1u);
            bw.write(lsb_and, 1u);
            // All 16 indices are 0; the remaining 63 bits of bw are already 0u.
            out_blocks.write(
                gid * 16u, make_uint4(bw.w0, bw.w1, bw.w2, bw.w3));
            $return();
          };

          // Mixed channel parity: search both (p0, p1) pairs, all 16 indices
          // are 7 (weight kWeight4[7] = 30).
          UInt best_p0 = 0u, best_p1 = 1u, best_sse_s = 0xffffffffu;
          ArrayUInt<4> best_c0, best_c1;
          for (std::uint32_t ch = 0u; ch < 4u; ++ch) {
            best_c0[ch] = 0u;
            best_c1[ch] = 0u;
          };
          for (std::uint32_t p0 = 0u; p0 <= 1u; ++p0) {
            const std::uint32_t p1 = 1u - p0;
            ArrayUInt<4> tc0, tc1;
            UInt sse1 = 0u;
            for (std::uint32_t ch = 0u; ch < 4u; ++ch) {
              const Int t = target[ch];
              const Int base0 =
                  clamp((t - static_cast<int>(p0)) >> 1, 0, 127);
              const Int base1 =
                  clamp((t - static_cast<int>(p1)) >> 1, 0, 127);
              Int ch_best = 0x7fffffff;
              UInt ch_c0 = cast<uint>(base0);
              UInt ch_c1 = cast<uint>(base1);
              for (int d0 = -1; d0 <= 1; ++d0) {
                for (int d1 = -1; d1 <= 1; ++d1) {
                  const Int c0v = clamp(base0 + d0, 0, 127);
                  const Int c1v = clamp(base1 + d1, 0, 127);
                  const Int e0v = (c0v << 1) | static_cast<int>(p0);
                  const Int e1v = (c1v << 1) | static_cast<int>(p1);
                  const Int dec = bc7_interp_dsl(e0v, e1v, kWeight4[7]);
                  const Int diff = dec - t;
                  const Int err = diff * diff;
                  const Bool closer = err < ch_best;
                  ch_best = ite(closer, err, ch_best);
                  ch_c0 = ite(closer, cast<uint>(c0v), ch_c0);
                  ch_c1 = ite(closer, cast<uint>(c1v), ch_c1);
                };
              };
              tc0[ch] = ch_c0;
              tc1[ch] = ch_c1;
              sse1 += cast<uint>(ch_best);
            };
            $if(sse1 < best_sse_s) {
              best_sse_s = sse1;
              best_p0 = p0;
              best_p1 = p1;
              for (std::uint32_t ch = 0u; ch < 4u; ++ch) {
                best_c0[ch] = tc0[ch];
                best_c1[ch] = tc1[ch];
              };
            };
          };
          Bc7DslBit128 bw;
          bw.write(0x40u, 7u);
          for (std::uint32_t ch = 0u; ch < 4u; ++ch) {
            bw.write(best_c0[ch], 7u);
            bw.write(best_c1[ch], 7u);
          }
          bw.write(best_p0, 1u);
          bw.write(best_p1, 1u);
          for (std::uint32_t i = 0u; i < 16u; ++i) {
            bw.write(7u, i == 0u ? 3u : 4u);
          }
          out_blocks.write(
              gid * 16u, make_uint4(bw.w0, bw.w1, bw.w2, bw.w3));
          $return();
        };

        // ---- Mode 6: 1 subset 7.7.7.7 + p0,p1 + 4-bit indices ----
        mean4 *= (1.0f / 16.0f);

        Float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
        Float c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
        Float c22 = 0.0f, c23 = 0.0f, c33 = 0.0f;
        $for(i, 16u) {
          const Float4 px = bc7_read_rgba_f(sh_rgba, tid, i);
          const Float d0 = px.x - mean4.x;
          const Float d1 = px.y - mean4.y;
          const Float d2 = px.z - mean4.z;
          const Float d3 = px.w - mean4.w;
          c00 += d0 * d0; c01 += d0 * d1; c02 += d0 * d2; c03 += d0 * d3;
          c11 += d1 * d1; c12 += d1 * d2; c13 += d1 * d3;
          c22 += d2 * d2; c23 += d2 * d3; c33 += d3 * d3;
        };
        Float4 axis = make_float4(cast<float>(max_r - min_r),
                                  cast<float>(max_g - min_g),
                                  cast<float>(max_b - min_b),
                                  cast<float>(max_a - min_a));
        const Float norm2 = dot(axis, axis);
        $if(norm2 > 1e-6f) {
          axis *= rsqrt(norm2);
          for (int it = 0; it < 4; ++it) {
            const Float4 nxt = make_float4(
                c00 * axis.x + c01 * axis.y + c02 * axis.z + c03 * axis.w,
                c01 * axis.x + c11 * axis.y + c12 * axis.z + c13 * axis.w,
                c02 * axis.x + c12 * axis.y + c22 * axis.z + c23 * axis.w,
                c03 * axis.x + c13 * axis.y + c23 * axis.z + c33 * axis.w);
            const Float n2 = dot(nxt, nxt);
            $if(n2 > 1e-8f) { axis = nxt * rsqrt(n2); };
          }
        } $else {
          axis = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        };

        Float t_min = 1e30f;
        Float t_max = -1e30f;
        $for(i, 16u) {
          const Float4 d = bc7_read_rgba_f(sh_rgba, tid, i) - mean4;
          const Float proj = dot(d, axis);
          t_min = min(t_min, proj);
          t_max = max(t_max, proj);
        };
        Float4 e0 = clamp(mean4 + t_min * axis, 0.0f, 255.0f);
        Float4 e1 = clamp(mean4 + t_max * axis, 0.0f, 255.0f);

        for (int it = 0; it < 2; ++it) {
          const Float4 diff = e1 - e0;
          const Float len2 = dot(diff, diff);
          $if(len2 > 1e-6f) {
            const Float inv_len2 = 1.0f / len2;
            Float a2 = 0.0f, ab = 0.0f, b2 = 0.0f;
            Float4 rhs0 = make_float4(0.0f);
            Float4 rhs1 = make_float4(0.0f);
            $for(i, 16u) {
              const Float4 px = bc7_read_rgba_f(sh_rgba, tid, i);
              const Float t = clamp(dot(px - e0, diff) * inv_len2, 0.0f, 1.0f);
              const Int k_est = clamp(cast<int>(round(t * 15.0f)), 0, 15);
              Int best_k = k_est;
              Float best_d = 1e30f;
              for (int off = -1; off <= 1; ++off) {
                const Int k = clamp(k_est + off, 0, 15);
                const Float wf =
                    cast<float>(bc7_weight4_dsl(cast<uint>(k))) * (1.0f / 64.0f);
                const Float4 dc = (e0 + wf * diff) - px;
                const Float d2 = dot(dc, dc);
                const Bool closer = d2 < best_d;
                best_d = ite(closer, d2, best_d);
                best_k = ite(closer, k, best_k);
              }
              const Float b = cast<float>(bc7_weight4_dsl(cast<uint>(best_k))) *
                              (1.0f / 64.0f);
              const Float a = 1.0f - b;
              a2 += a * a; ab += a * b; b2 += b * b;
              rhs0 += a * px; rhs1 += b * px;
            };
            const Float det = a2 * b2 - ab * ab;
            $if(det > 1e-6f) {
              const Float inv_det = 1.0f / det;
              e0 = clamp((b2 * rhs0 - ab * rhs1) * inv_det, 0.0f, 255.0f);
              e1 = clamp((-ab * rhs0 + a2 * rhs1) * inv_det, 0.0f, 255.0f);
            };
          };
        }

        UInt best_sse = 0xffffffffu;
        Bc7DslBit128 best_bits;
        Int4 m6_qe0 = make_int4(0);
        Int4 m6_qe1 = make_int4(0);
        UInt m6_lo = 0u, m6_hi = 0u;

        // Encode Mode 6 endpoints: 7-bit channel code + shared P-bit. Project
        // each pixel onto the decoded RGBA line and test only the 3 nearest
        // weights, eliminating the 16-entry palettes and brute-force search.
        auto quant7 = [](Float e, Float pf, Int p) noexcept -> Int {
          const Int c = clamp(cast<int>(round((e - pf) * 0.5f)), 0, 127);
          return (c << 1) | p;
        };
        $for(p0, 2u) {
          const Int ip0 = cast<int>(p0); const Float pf0 = cast<float>(p0);
          const Int4 qe0 = make_int4(
              quant7(e0.x, pf0, ip0), quant7(e0.y, pf0, ip0),
              quant7(e0.z, pf0, ip0), quant7(e0.w, pf0, ip0));
          $for(p1, 2u) {
            const Int ip1 = cast<int>(p1); const Float pf1 = cast<float>(p1);
            const Int4 qe1 = make_int4(
                quant7(e1.x, pf1, ip1), quant7(e1.y, pf1, ip1),
                quant7(e1.z, pf1, ip1), quant7(e1.w, pf1, ip1));
            const Int4 seg = qe1 - qe0;
            const Int seg2 = seg.x * seg.x + seg.y * seg.y +
                             seg.z * seg.z + seg.w * seg.w;
            const Float inv_seg2 = 1.0f / cast<float>(max(seg2, 1));
            UInt sse = 0u;
            UInt t_lo = 0u, t_hi = 0u;
            auto eval_pixel = [&](const UInt &i) noexcept -> UInt {
              const Int4 px = bc7_read_rgba_i(sh_rgba, tid, i);
              const Int r = px.x, g = px.y, b = px.z, a = px.w;
              const Int dr0 = r - qe0.x, dg0 = g - qe0.y;
              const Int db0 = b - qe0.z, da0 = a - qe0.w;
              const Float t = clamp(
                  cast<float>(dr0 * seg.x + dg0 * seg.y +
                              db0 * seg.z + da0 * seg.w) *
                      inv_seg2,
                  0.0f, 1.0f);
              const UInt k0 = clamp(cast<uint>(round(t * 15.0f)), 0u, 15u);
              const UInt k_lo = max(k0, 1u) - 1u;
              const UInt k_hi = min(k0 + 1u, 15u);
              auto eval_k = [&](UInt k) noexcept -> UInt {
                const Int w = cast<int>(bc7_weight4_dsl(k));
                const Int dr = bc7_interp_dsl(qe0.x, qe1.x, w) - r;
                const Int dg = bc7_interp_dsl(qe0.y, qe1.y, w) - g;
                const Int db = bc7_interp_dsl(qe0.z, qe1.z, w) - b;
                const Int da = bc7_interp_dsl(qe0.w, qe1.w, w) - a;
                return cast<uint>(dr * dr) + cast<uint>(dg * dg) +
                       cast<uint>(db * db) + cast<uint>(da * da);
              };
              UInt bk = k_lo;
              UInt be = eval_k(k_lo);
              const UInt e1v = eval_k(k0);
              const Bool c1 = e1v < be;
              be = ite(c1, e1v, be);
              bk = ite(c1, k0, bk);
              const UInt e2v = eval_k(k_hi);
              const Bool c2 = e2v < be;
              be = ite(c2, e2v, be);
              bk = ite(c2, k_hi, bk);
              sse += be;
              return bk;
            };
            $for(i, 16u) {
              const UInt bk = eval_pixel(i);
              const UInt ish = (i & 7u) * 4u;
              t_lo |= ite(i < 8u, bk << ish, 0u);
              t_hi |= ite(i >= 8u, bk << ish, 0u);
            };
            $if(sse < best_sse) {
              best_sse = sse;
              m6_qe0 = qe0;
              m6_qe1 = qe1;
              m6_lo = t_lo;
              m6_hi = t_hi;
            };
          };
        };
        // Anchor index (pixel 0) must stay < 8. 15 - k is the bitwise
        // complement of a 4-bit field, so all 16 indices flip with two XORs
        // and the decoded endpoints swap including their P-bits.
        $if((m6_lo & 8u) != 0u) {
          const Int4 tp = m6_qe0;
          m6_qe0 = m6_qe1;
          m6_qe1 = tp;
          m6_lo = m6_lo ^ 0xffffffffu;
          m6_hi = m6_hi ^ 0xffffffffu;
        };
        best_bits.write(0x40u, 7u);
        auto put7 = [&](Int v) { best_bits.write(cast<uint>(v >> 1), 7u); };
        put7(m6_qe0.x); put7(m6_qe1.x); put7(m6_qe0.y); put7(m6_qe1.y);
        put7(m6_qe0.z); put7(m6_qe1.z); put7(m6_qe0.w); put7(m6_qe1.w);
        best_bits.write(cast<uint>(m6_qe0.x & 1), 1u);
        best_bits.write(cast<uint>(m6_qe1.x & 1), 1u);
        best_bits.write(m6_lo & 15u, 3u);
        for (std::uint32_t i = 1u; i < 16u; ++i) {
          const UInt nib =
              (i < 8u)
                  ? ((m6_lo >> static_cast<std::uint32_t>(i * 4u)) & 15u)
                  : ((m6_hi >> static_cast<std::uint32_t>((i - 8u) * 4u)) & 15u);
          best_bits.write(nib, 4u);
        }

        const Bool all_opaque = (min_a == 255) & (max_a == 255);
        const Bool has_alpha_var = (min_a != max_a);

        // ---- Mode 5 & Mode 4 (1-subset decorrelated RGB + scalar A) ----
        // Reuse rotated channel decomposition cleanly across Mode 5 and Mode 4.
        {
          const Bool try_m4 = (quality >= 1u) & (best_sse > 64u);
          const UInt m5_rot_thresh = ite(quality >= 2u, 128u, 768u);
          const Bool eval_all_rot =
              has_alpha_var | (best_sse > m5_rot_thresh) | (try_m4 & (best_sse > 256u));
          const UInt rot_count = ite(eval_all_rot, 4u, 1u);

          $for(rot, rot_count) {
            Float3 c_mean = make_float3(0.0f);
            Float3 c_min = make_float3(255.0f);
            Float3 c_max = make_float3(0.0f);
            Int a_min_r = 255, a_max_r = 0;
            $for(i, 16u) {
              const Int4 rv = bc7_read_rot_i(sh_rgba, tid, i, rot);
              const Float3 cf = make_float3(
                  cast<float>(rv.x), cast<float>(rv.y), cast<float>(rv.z));
              c_mean += cf;
              c_min = min(c_min, cf); c_max = max(c_max, cf);
              a_min_r = min(a_min_r, rv.w); a_max_r = max(a_max_r, rv.w);
            };
            c_mean *= (1.0f / 16.0f);

            // PCA axis + min/max span on the 3 color channels
            Float rc00 = 0.0f, rc01 = 0.0f, rc02 = 0.0f;
            Float rc11 = 0.0f, rc12 = 0.0f, rc22 = 0.0f;
            $for(i, 16u) {
              const Int4 rv = bc7_read_rot_i(sh_rgba, tid, i, rot);
              const Float d0 = cast<float>(rv.x) - c_mean.x;
              const Float d1 = cast<float>(rv.y) - c_mean.y;
              const Float d2 = cast<float>(rv.z) - c_mean.z;
              rc00 += d0 * d0; rc01 += d0 * d1; rc02 += d0 * d2;
              rc11 += d1 * d1; rc12 += d1 * d2; rc22 += d2 * d2;
            };
            Float3 c_axis = c_max - c_min;
            Float3 base_ce0 = c_mean, base_ce1 = c_mean;
            const Float cn2 = dot(c_axis, c_axis);
            $if(cn2 > 1e-6f) {
              c_axis *= rsqrt(cn2);
              for (int it = 0; it < 3; ++it) {
                const Float3 nxt = make_float3(
                    rc00 * c_axis.x + rc01 * c_axis.y + rc02 * c_axis.z,
                    rc01 * c_axis.x + rc11 * c_axis.y + rc12 * c_axis.z,
                    rc02 * c_axis.x + rc12 * c_axis.y + rc22 * c_axis.z);
                const Float n2 = dot(nxt, nxt);
                $if(n2 > 1e-8f) { c_axis = nxt * rsqrt(n2); };
              }
              Float ctmin = 1e30f, ctmax = -1e30f;
              $for(i, 16u) {
                const Int4 rv = bc7_read_rot_i(sh_rgba, tid, i, rot);
                const Float p = dot(
                    make_float3(cast<float>(rv.x), cast<float>(rv.y),
                                cast<float>(rv.z)) -
                        c_mean,
                    c_axis);
                ctmin = min(ctmin, p); ctmax = max(ctmax, p);
              };
              base_ce0 = clamp(c_mean + ctmin * c_axis, 0.0f, 255.0f);
              base_ce1 = clamp(c_mean + ctmax * c_axis, 0.0f, 255.0f);
            };

            auto refine_3ch_ls = [&](Float3 &ce0, Float3 &ce1, int max_i) {
              const Float3 cdiff = ce1 - ce0;
              const Float clen2 = dot(cdiff, cdiff);
              $if(clen2 > 1e-6f) {
                const Float inv_cl2 = 1.0f / clen2;
                Float a2 = 0.0f, ab = 0.0f, b2 = 0.0f;
                Float3 rhs0 = make_float3(0.0f), rhs1 = make_float3(0.0f);
                $for(i, 16u) {
                  const Int4 rv = bc7_read_rot_i(sh_rgba, tid, i, rot);
                  const Float3 px = make_float3(
                      cast<float>(rv.x), cast<float>(rv.y), cast<float>(rv.z));
                  const Float t = clamp(dot(px - ce0, cdiff) * inv_cl2, 0.0f, 1.0f);
                  const UInt k = clamp(
                      cast<uint>(round(t * static_cast<float>(max_i))), 0u,
                      static_cast<std::uint32_t>(max_i));
                  const UInt w = (max_i == 7) ? bc7_weight3_dsl(k) : bc7_weight2_dsl(k);
                  const Float b = cast<float>(w) * (1.0f / 64.0f);
                  const Float a = 1.0f - b;
                  a2 += a * a; ab += a * b; b2 += b * b;
                  rhs0 += a * px; rhs1 += b * px;
                };
                const Float det = a2 * b2 - ab * ab;
                $if(det > 1e-6f) {
                  const Float inv_d = 1.0f / det;
                  ce0 = clamp((b2 * rhs0 - ab * rhs1) * inv_d, 0.0f, 255.0f);
                  ce1 = clamp((-ab * rhs0 + a2 * rhs1) * inv_d, 0.0f, 255.0f);
                };
              };
            };

            auto eval_scalar_2b = [&](Float &ae0, Float &ae1) {
              $if(a_max_r > a_min_r) {
                const Float inv_ds = 1.0f / cast<float>(a_max_r - a_min_r);
                Float a2 = 0.0f, ab = 0.0f, b2 = 0.0f, rhs0 = 0.0f, rhs1 = 0.0f;
                $for(i, 16u) {
                  const Float af = cast<float>(bc7_read_rot_i(sh_rgba, tid, i, rot).w);
                  const Int k = clamp(
                      cast<int>(round((af - cast<float>(a_min_r)) *
                                      inv_ds * 3.0f)),
                      0, 3);
                  const Float b = cast<float>(bc7_weight2_dsl(cast<uint>(k))) *
                                  (1.0f / 64.0f);
                  const Float a = 1.0f - b;
                  a2 += a * a; ab += a * b; b2 += b * b;
                  rhs0 += a * af; rhs1 += b * af;
                };
                const Float det = a2 * b2 - ab * ab;
                $if(det > 1e-6f) {
                  const Float inv_d = 1.0f / det;
                  ae0 = clamp((b2 * rhs0 - ab * rhs1) * inv_d, 0.0f, 255.0f);
                  ae1 = clamp((-ab * rhs0 + a2 * rhs1) * inv_d, 0.0f, 255.0f);
                };
              };
            };

            // ---- Mode 5 (7.7.7 + 8A, 2b color + 2b alpha) ----
            {
              Float ae0 = cast<float>(a_min_r), ae1 = cast<float>(a_max_r);
              eval_scalar_2b(ae0, ae1);
              Int qa0_i = clamp(cast<int>(round(ae0)), 0, 255);
              Int qa1_i = clamp(cast<int>(round(ae1)), 0, 255);
              ArrayInt<4> apal;
              for (std::uint32_t k = 0u; k < 4u; ++k) {
                apal[k] = bc7_interp_weight_dsl(qa0_i, qa1_i, bc7_weight2_dsl(k));
              }
              UInt a_sse = 0u;
              UInt a_packed = 0u;
              $for(i, 16u) {
                const Int av = bc7_read_rot_i(sh_rgba, tid, i, rot).w;
                UInt bk = 0u;
                Int be = 0x7fffffff;
                for (std::uint32_t k = 0u; k < 4u; ++k) {
                  const Int d = apal[k] - av;
                  const Int e = d * d;
                  const Bool closer = e < be;
                  be = ite(closer, e, be);
                  bk = ite(closer, static_cast<std::uint32_t>(k), bk);
                };
                a_packed |= bk << (cast<uint>(i) * 2u);
                a_sse += cast<uint>(be);
              };

              Float3 m5_e0 = base_ce0, m5_e1 = base_ce1;
              refine_3ch_ls(m5_e0, m5_e1, 3);
              ArrayUInt<3> q0_7, q1_7;
              ArrayInt<3> qe0, qe1;
              q0_7[0] = cast<uint>(clamp(cast<int>(round(m5_e0.x * (127.0f / 255.0f))), 0, 127));
              q0_7[1] = cast<uint>(clamp(cast<int>(round(m5_e0.y * (127.0f / 255.0f))), 0, 127));
              q0_7[2] = cast<uint>(clamp(cast<int>(round(m5_e0.z * (127.0f / 255.0f))), 0, 127));
              q1_7[0] = cast<uint>(clamp(cast<int>(round(m5_e1.x * (127.0f / 255.0f))), 0, 127));
              q1_7[1] = cast<uint>(clamp(cast<int>(round(m5_e1.y * (127.0f / 255.0f))), 0, 127));
              q1_7[2] = cast<uint>(clamp(cast<int>(round(m5_e1.z * (127.0f / 255.0f))), 0, 127));
              for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                const Int v0 = cast<int>(q0_7[ch]);
                const Int v1 = cast<int>(q1_7[ch]);
                qe0[ch] = (v0 << 1) | (v0 >> 6);
                qe1[ch] = (v1 << 1) | (v1 >> 6);
              };
              ArrayInt<4> cpal_r, cpal_g, cpal_b;
              for (std::uint32_t k = 0u; k < 4u; ++k) {
                const UInt w = bc7_weight2_dsl(k);
                cpal_r[k] = bc7_interp_weight_dsl(qe0[0], qe1[0], w);
                cpal_g[k] = bc7_interp_weight_dsl(qe0[1], qe1[1], w);
                cpal_b[k] = bc7_interp_weight_dsl(qe0[2], qe1[2], w);
              };
              UInt c_sse = 0u;
              UInt c_packed = 0u;
              $for(i, 16u) {
                const Int4 rv = bc7_read_rot_i(sh_rgba, tid, i, rot);
                const Int r = rv.x, g = rv.y, b = rv.z;
                UInt bk = 0u;
                Int be = 0x7fffffff;
                for (std::uint32_t k = 0u; k < 4u; ++k) {
                  const Int dr = cpal_r[k] - r;
                  const Int dg = cpal_g[k] - g;
                  const Int db = cpal_b[k] - b;
                  const Int e = dr * dr + dg * dg + db * db;
                  const Bool closer = e < be;
                  be = ite(closer, e, be);
                  bk = ite(closer, static_cast<std::uint32_t>(k), bk);
                };
                c_packed |= bk << (cast<uint>(i) * 2u);
                c_sse += cast<uint>(be);
              };
              const UInt m5_sse = c_sse + a_sse;
              $if(m5_sse < best_sse) {
                best_sse = m5_sse;
                // 3 - k == (~k) & 3 flips every packed 2-bit field at once.
                $if((c_packed & 2u) != 0u) {
                  for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                    const UInt t = q0_7[ch]; q0_7[ch] = q1_7[ch]; q1_7[ch] = t;
                  };
                  c_packed = c_packed ^ 0xffffffffu;
                };
                UInt qa0 = cast<uint>(qa0_i), qa1 = cast<uint>(qa1_i);
                $if((a_packed & 2u) != 0u) {
                  const UInt t = qa0; qa0 = qa1; qa1 = t;
                  a_packed = a_packed ^ 0xffffffffu;
                };
                Bc7DslBit128 m5_bits;
                m5_bits.write(0x20u, 6u);
                m5_bits.write(rot, 2u);
                for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                  m5_bits.write(q0_7[ch], 7u);
                  m5_bits.write(q1_7[ch], 7u);
                }
                m5_bits.write(qa0, 8u);
                m5_bits.write(qa1, 8u);
                m5_bits.write(c_packed & 3u, 1u);
                for (std::uint32_t i = 1u; i < 16u; ++i) {
                  m5_bits.write(
                      (c_packed >> static_cast<std::uint32_t>(i * 2u)) & 3u,
                      2u);
                }
                m5_bits.write(a_packed & 3u, 1u);
                for (std::uint32_t i = 1u; i < 16u; ++i) {
                  m5_bits.write(
                      (a_packed >> static_cast<std::uint32_t>(i * 2u)) & 3u,
                      2u);
                }
                best_bits = m5_bits;
              };
            }

            // ---- Mode 4: 1-subset 5.5.5 + 6A with idxMode 0 (2bC/3bA) & 1 (3bC/2bA) ----
            $if(try_m4 & ((rot == 0u) | has_alpha_var | (best_sse > 256u))) {
              for (std::uint32_t idx_mode = 0u; idx_mode < 2u; ++idx_mode) {
                Float3 ce0 = base_ce0, ce1 = base_ce1;
                refine_3ch_ls(ce0, ce1, idx_mode == 1u ? 7 : 3);
                ArrayUInt<3> q0_5, q1_5;
                ArrayInt<3> qe0, qe1;
                q0_5[0] = cast<uint>(clamp(cast<int>(round(ce0.x * (31.0f / 255.0f))), 0, 31));
                q0_5[1] = cast<uint>(clamp(cast<int>(round(ce0.y * (31.0f / 255.0f))), 0, 31));
                q0_5[2] = cast<uint>(clamp(cast<int>(round(ce0.z * (31.0f / 255.0f))), 0, 31));
                q1_5[0] = cast<uint>(clamp(cast<int>(round(ce1.x * (31.0f / 255.0f))), 0, 31));
                q1_5[1] = cast<uint>(clamp(cast<int>(round(ce1.y * (31.0f / 255.0f))), 0, 31));
                q1_5[2] = cast<uint>(clamp(cast<int>(round(ce1.z * (31.0f / 255.0f))), 0, 31));
                for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                  const Int v0 = cast<int>(q0_5[ch]);
                  const Int v1 = cast<int>(q1_5[ch]);
                  qe0[ch] = (v0 << 3) | (v0 >> 2);
                  qe1[ch] = (v1 << 3) | (v1 >> 2);
                };

                const std::uint32_t c_levels = (idx_mode == 1u) ? 8u : 4u;
                const std::uint32_t a_levels = (idx_mode == 0u) ? 8u : 4u;

                ArrayInt<8> cpal_r, cpal_g, cpal_b;
                for (std::uint32_t k = 0u; k < c_levels; ++k) {
                  const UInt w = (idx_mode == 1u) ? bc7_weight3_dsl(k) : bc7_weight2_dsl(k);
                  cpal_r[k] = bc7_interp_weight_dsl(qe0[0], qe1[0], w);
                  cpal_g[k] = bc7_interp_weight_dsl(qe0[1], qe1[1], w);
                  cpal_b[k] = bc7_interp_weight_dsl(qe0[2], qe1[2], w);
                };
                UInt c_sse = 0u;
                UInt c_lo = 0u, c_hi = 0u;
                $for(i, 16u) {
                  const Int4 rv = bc7_read_rot_i(sh_rgba, tid, i, rot);
                  const Int r = rv.x, g = rv.y, b = rv.z;
                  UInt bk = 0u;
                  Int be = 0x7fffffff;
                  for (std::uint32_t k = 0u; k < c_levels; ++k) {
                    const Int dr = cpal_r[k] - r;
                    const Int dg = cpal_g[k] - g;
                    const Int db = cpal_b[k] - b;
                    const Int e = dr * dr + dg * dg + db * db;
                    const Bool closer = e < be;
                    be = ite(closer, e, be);
                    bk = ite(closer, static_cast<std::uint32_t>(k), bk);
                  };
                  const UInt sh = (cast<uint>(i) & 7u) * 3u;
                  $if(cast<uint>(i) < 8u) {
                    c_lo |= bk << sh;
                  } $else {
                    c_hi |= bk << sh;
                  };
                  c_sse += cast<uint>(be);
                };

                Float ae0 = cast<float>(a_min_r), ae1 = cast<float>(a_max_r);
                $if(a_max_r > a_min_r) {
                  const Float inv_ds = 1.0f / cast<float>(a_max_r - a_min_r);
                  const float a_maxf = static_cast<float>(a_levels - 1u);
                  Float a2 = 0.0f, ab = 0.0f, b2 = 0.0f, rhs0 = 0.0f, rhs1 = 0.0f;
                  $for(i, 16u) {
                    const Float af = cast<float>(bc7_read_rot_i(sh_rgba, tid, i, rot).w);
                    const Int k = clamp(
                        cast<int>(round((af - cast<float>(a_min_r)) *
                                        inv_ds * a_maxf)),
                        0, static_cast<int>(a_levels - 1u));
                    const UInt w = (idx_mode == 0u)
                                       ? bc7_weight3_dsl(cast<uint>(k))
                                       : bc7_weight2_dsl(cast<uint>(k));
                    const Float b = cast<float>(w) * (1.0f / 64.0f);
                    const Float a = 1.0f - b;
                    a2 += a * a; ab += a * b; b2 += b * b;
                    rhs0 += a * af; rhs1 += b * af;
                  };
                  const Float det = a2 * b2 - ab * ab;
                  $if(det > 1e-6f) {
                    const Float inv_d = 1.0f / det;
                    ae0 = clamp((b2 * rhs0 - ab * rhs1) * inv_d, 0.0f, 255.0f);
                    ae1 = clamp((-ab * rhs0 + a2 * rhs1) * inv_d, 0.0f, 255.0f);
                  };
                };
                UInt qa0_6 = cast<uint>(clamp(cast<int>(round(ae0 * (63.0f / 255.0f))), 0, 63));
                UInt qa1_6 = cast<uint>(clamp(cast<int>(round(ae1 * (63.0f / 255.0f))), 0, 63));
                const Int qae0 = (cast<int>(qa0_6) << 2) | (cast<int>(qa0_6) >> 4);
                const Int qae1 = (cast<int>(qa1_6) << 2) | (cast<int>(qa1_6) >> 4);
                ArrayInt<8> apal;
                for (std::uint32_t k = 0u; k < a_levels; ++k) {
                  const UInt w = (idx_mode == 0u) ? bc7_weight3_dsl(k) : bc7_weight2_dsl(k);
                  apal[k] = bc7_interp_weight_dsl(qae0, qae1, w);
                };
                UInt a_sse = 0u;
                UInt a_lo = 0u, a_hi = 0u;
                $for(i, 16u) {
                  const Int av = bc7_read_rot_i(sh_rgba, tid, i, rot).w;
                  UInt bk = 0u;
                  Int be = 0x7fffffff;
                  for (std::uint32_t k = 0u; k < a_levels; ++k) {
                    const Int d = apal[k] - av;
                    const Int e = d * d;
                    const Bool closer = e < be;
                    be = ite(closer, e, be);
                    bk = ite(closer, static_cast<std::uint32_t>(k), bk);
                  };
                  const UInt sh = (cast<uint>(i) & 7u) * 3u;
                  $if(cast<uint>(i) < 8u) {
                    a_lo |= bk << sh;
                  } $else {
                    a_hi |= bk << sh;
                  };
                  a_sse += cast<uint>(be);
                };

                const UInt m4_sse = c_sse + a_sse;
                $if(m4_sse < best_sse) {
                  best_sse = m4_sse;
                  $if((c_lo & 7u) >= static_cast<std::uint32_t>(c_levels / 2u)) {
                    for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                      const UInt t = q0_5[ch]; q0_5[ch] = q1_5[ch]; q1_5[ch] = t;
                    };
                    const UInt fm = (c_levels == 8u) ? kBc7Field3All7 : kBc7Field3All3;
                    c_lo = c_lo ^ fm;
                    c_hi = c_hi ^ fm;
                  };
                  $if((a_lo & 7u) >= static_cast<std::uint32_t>(a_levels / 2u)) {
                    const UInt t = qa0_6; qa0_6 = qa1_6; qa1_6 = t;
                    const UInt fm = (a_levels == 8u) ? kBc7Field3All7 : kBc7Field3All3;
                    a_lo = a_lo ^ fm;
                    a_hi = a_hi ^ fm;
                  };
                  Bc7DslBit128 m4_bits;
                  m4_bits.write(0x10u, 5u);
                  m4_bits.write(rot, 2u);
                  m4_bits.write(idx_mode, 1u);
                  for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                    m4_bits.write(q0_5[ch], 5u);
                    m4_bits.write(q1_5[ch], 5u);
                  }
                  m4_bits.write(qa0_6, 6u);
                  m4_bits.write(qa1_6, 6u);
                  // 31 bits of 2-bit indices first, then 47 bits of 3-bit indices.
                  auto write_ch = [&](UInt lo, UInt hi, std::uint32_t ab, std::uint32_t ob) {
                    for (std::uint32_t i = 0u; i < 16u; ++i)
                      m4_bits.write(bc7_read_field3_dsl(lo, hi, i), i == 0u ? ab : ob);
                  };
                  if (idx_mode == 0u) {
                    write_ch(c_lo, c_hi, 1u, 2u);
                    write_ch(a_lo, a_hi, 2u, 3u);
                  } else {
                    write_ch(a_lo, a_hi, 1u, 2u);
                    write_ch(c_lo, c_hi, 2u, 3u);
                  }
                  best_bits = m4_bits;
                };
              }
            };
          };
        }

        // ---- 2-Subset Modes 1, 3, 7 with fast 16/64-partition screening ----
        const UInt gate_2sub =
            ite(quality >= 2u, 64u, ite(quality == 1u, 256u, 1024u));
        const UInt part2_limit = ite(quality >= 1u, 64u, 16u);
        const UInt topk_2sub =
            ite(quality >= 2u, 4u, ite(quality == 1u, 2u, 1u));

        $if(best_sse > gate_2sub) {
          UInt tp0 = 0u, tp1 = 0u, tp2 = 0u, tp3 = 0u;
          screen_top_part2_dsl(
              sh_rgba, tid, !all_opaque, part_table, part2_limit,
              tp0, tp1, tp2, tp3);

          $if(all_opaque) {
            // Mode 1 (6.6.6+P, 3b idx) and Mode 3 (7.7.7+4P, 2b idx) on top-K.
            $for(ti, topk_2sub) {
              const UInt part = ite(ti == 0u, tp0,
                                    ite(ti == 1u, tp1, ite(ti == 2u, tp2, tp3)));
              const UInt pmask = part_table.read(part);
              const UInt anchor2 = part_table.read(64u + part);

              ArrayFloat<3> s0e0, s0e1, s1e0, s1e1;
              Float3 f0a = make_float3(0.0f), f0b = make_float3(0.0f);
              Float3 f1a = make_float3(0.0f), f1b = make_float3(0.0f);
              pca_ls_rgb_subset(sh_rgba, tid, pmask, false, 0u, 7, 2, 1, f0a, f0b);
              pca_ls_rgb_subset(sh_rgba, tid, pmask, false, 1u, 7, 2, 1, f1a, f1b);
              s0e0[0] = f0a.x; s0e0[1] = f0a.y; s0e0[2] = f0a.z;
              s0e1[0] = f0b.x; s0e1[1] = f0b.y; s0e1[2] = f0b.z;
              s1e0[0] = f1a.x; s1e0[1] = f1a.y; s1e0[2] = f1a.z;
              s1e1[0] = f1b.x; s1e1[1] = f1b.y; s1e1[2] = f1b.z;

              UInt m0_lo = 0u, m0_hi = 0u, m1_lo = 0u, m1_hi = 0u;
              bc7_expand_pmask3_dsl(pmask, m0_lo, m0_hi, m1_lo, m1_hi);

              // Evaluate Mode 1: 6.6.6 + 1 shared P-bit per subset, 3-bit indices.
              {
                ArrayUInt<12> cur_ep;
                ArrayUInt<2> cur_p;
                UInt cur_lo = 0u, cur_hi = 0u;
                UInt m1_sse = 0u;
                for (std::uint32_t k = 0u; k < 12u; ++k) { cur_ep[k] = 0u; };
                cur_p[0] = 0u; cur_p[1] = 0u;

                $for(sub, 2u) {
                  const UInt sub_u = cast<uint>(sub);
                  const UInt anc = ite(sub_u == 0u, 0u, anchor2);
                  const UInt flip_lo = ite(sub_u == 0u, m0_lo, m1_lo);
                  const UInt flip_hi = ite(sub_u == 0u, m0_hi, m1_hi);
                  UInt sub_best = 0xffffffffu;
                  ArrayUInt<3> sub_c0, sub_c1;
                  UInt sub_p = 0u, sub_lo = 0u, sub_hi = 0u;
                  for (std::uint32_t ch = 0u; ch < 3u; ++ch) { sub_c0[ch] = 0u; sub_c1[ch] = 0u; };

                  $for(p, 2u) {
                    ArrayInt<3> tc0, tc1, qe0, qe1;
                    const Float pf = cast<float>(p); const Int ip = cast<int>(p);
                    for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                      const Float sv0 = ite(sub_u == 0u, s0e0[ch], s1e0[ch]);
                      const Float sv1 = ite(sub_u == 0u, s0e1[ch], s1e1[ch]);
                      tc0[ch] = clamp(cast<int>(round((sv0 * (127.0f / 255.0f) - pf) * 0.5f)), 0, 63);
                      tc1[ch] = clamp(cast<int>(round((sv1 * (127.0f / 255.0f) - pf) * 0.5f)), 0, 63);
                      const Int v0 = (tc0[ch] << 1) | ip;
                      const Int v1 = (tc1[ch] << 1) | ip;
                      qe0[ch] = (v0 << 1) | (v0 >> 6);
                      qe1[ch] = (v1 << 1) | (v1 >> 6);
                    };
                    ArrayInt<8> pal_r, pal_g, pal_b;
                    for (std::uint32_t k = 0u; k < 8u; ++k) {
                      const UInt w = bc7_weight3_dsl(k);
                      pal_r[k] = bc7_interp_weight_dsl(qe0[0], qe1[0], w);
                      pal_g[k] = bc7_interp_weight_dsl(qe0[1], qe1[1], w);
                      pal_b[k] = bc7_interp_weight_dsl(qe0[2], qe1[2], w);
                    };
                    UInt ss = 0u;
                    UInt t_lo = 0u, t_hi = 0u;
                    $for(i, 16u) {
                      $if(((pmask >> cast<uint>(i)) & 1u) == sub_u) {
                        const Int4 px = bc7_read_rgba_i(sh_rgba, tid, i);
                        const Int r = px.x, g = px.y, b = px.z;
                        UInt bk = 0u;
                        Int be = 0x7fffffff;
                        for (std::uint32_t k = 0u; k < 8u; ++k) {
                          const Int dr = pal_r[k] - r;
                          const Int dg = pal_g[k] - g;
                          const Int db = pal_b[k] - b;
                          const Int e = dr * dr + dg * dg + db * db;
                          const Bool closer = e < be;
                          be = ite(closer, e, be);
                          bk = ite(closer, static_cast<std::uint32_t>(k), bk);
                        };
                        const UInt sh = (cast<uint>(i) & 7u) * 3u;
                        const UInt bks = bk << sh;
                        $if(cast<uint>(i) < 8u) {
                          t_lo |= bks;
                        } $else {
                          t_hi |= bks;
                        };
                        ss += cast<uint>(be);
                      };
                    };
                    $if(ss < sub_best) {
                      sub_best = ss;
                      sub_p = cast<uint>(p);
                      for (std::uint32_t ch = 0u; ch < 3u; ++ch) { sub_c0[ch] = cast<uint>(tc0[ch]); sub_c1[ch] = cast<uint>(tc1[ch]); };
                      sub_lo = t_lo;
                      sub_hi = t_hi;
                    };
                  };
                  const UInt anc_idx = bc7_read_field3_at_dsl(sub_lo, sub_hi, anc);
                  $if(anc_idx >= 4u) {
                    for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                      const UInt t = sub_c0[ch];
                      sub_c0[ch] = sub_c1[ch];
                      sub_c1[ch] = t;
                    };
                    sub_lo = sub_lo ^ flip_lo;
                    sub_hi = sub_hi ^ flip_hi;
                  };
                  cur_lo |= sub_lo;
                  cur_hi |= sub_hi;
                  cur_p[0] = ite(sub_u == 0u, sub_p, cur_p[0]);
                  cur_p[1] = ite(sub_u == 0u, cur_p[1], sub_p);
                  bc7_merge_subset_ep_dsl<12u>(cur_ep, sub_c0, sub_c1, sub_u);
                  m1_sse += sub_best;
                };
                $if(m1_sse < best_sse) {
                  best_sse = m1_sse;
                  Bc7DslBit128 cand;
                  cand.write(0x02u, 2u);
                  cand.write(part, 6u);
                  for (std::uint32_t k = 0u; k < 12u; ++k) cand.write(cur_ep[k], 6u);
                  cand.write(cur_p[0], 1u); cand.write(cur_p[1], 1u);
                  bc7_write_part2_indices_dsl(cand, cur_lo, cur_hi, anchor2, 2u, 3u);
                  best_bits = cand;
                };
              }

              // Mode 3 (balanced & high): 2-subset 7.7.7 + 4 P-bits, 2b indices.
              $if(quality >= 1u) {
                ArrayUInt<12> cur_ep;
                ArrayUInt<4> cur_p;
                UInt cur_lo = 0u, cur_hi = 0u;
                UInt m3_sse = 0u;
                for (std::uint32_t k = 0u; k < 12u; ++k) { cur_ep[k] = 0u; };
                for (std::uint32_t k = 0u; k < 4u; ++k) { cur_p[k] = 0u; };
                const UInt m0_3_lo = m0_lo & kBc7Field3All3;
                const UInt m0_3_hi = m0_hi & kBc7Field3All3;
                const UInt m1_3_lo = m1_lo & kBc7Field3All3;
                const UInt m1_3_hi = m1_hi & kBc7Field3All3;

                $for(sub, 2u) {
                  const UInt sub_u = cast<uint>(sub);
                  const UInt anc = ite(sub_u == 0u, 0u, anchor2);
                  const UInt flip_lo = ite(sub_u == 0u, m0_3_lo, m1_3_lo);
                  const UInt flip_hi = ite(sub_u == 0u, m0_3_hi, m1_3_hi);
                  UInt sub_best = 0xffffffffu;
                  ArrayUInt<3> sub_c0, sub_c1;
                  UInt sub_p0 = 0u, sub_p1 = 0u, sub_lo = 0u, sub_hi = 0u;
                  for (std::uint32_t ch = 0u; ch < 3u; ++ch) { sub_c0[ch] = 0u; sub_c1[ch] = 0u; };

                  $for(p0, 2u) {
                    ArrayInt<3> tc0, qe0;
                    const Float pf0 = cast<float>(p0); const Int ip0 = cast<int>(p0);
                    for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                      const Float sv0 = ite(sub_u == 0u, s0e0[ch], s1e0[ch]);
                      tc0[ch] = clamp(cast<int>(round((sv0 - pf0) * 0.5f)), 0, 127);
                      qe0[ch] = (tc0[ch] << 1) | ip0;
                    };
                    $for(p1, 2u) {
                      ArrayInt<3> tc1, qe1;
                      const Float pf1 = cast<float>(p1); const Int ip1 = cast<int>(p1);
                      for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                        const Float sv1 = ite(sub_u == 0u, s0e1[ch], s1e1[ch]);
                        tc1[ch] = clamp(cast<int>(round((sv1 - pf1) * 0.5f)), 0, 127);
                        qe1[ch] = (tc1[ch] << 1) | ip1;
                      };
                      ArrayInt<4> pal_r, pal_g, pal_b;
                      for (std::uint32_t k = 0u; k < 4u; ++k) {
                        const UInt w = bc7_weight2_dsl(k);
                        pal_r[k] = bc7_interp_weight_dsl(qe0[0], qe1[0], w);
                        pal_g[k] = bc7_interp_weight_dsl(qe0[1], qe1[1], w);
                        pal_b[k] = bc7_interp_weight_dsl(qe0[2], qe1[2], w);
                      };
                      UInt ss = 0u;
                      UInt t_lo = 0u, t_hi = 0u;
                      $for(i, 16u) {
                        $if(((pmask >> cast<uint>(i)) & 1u) == sub_u) {
                          const Int4 px = bc7_read_rgba_i(sh_rgba, tid, i);
                          const Int r = px.x, g = px.y, b = px.z;
                          UInt bk = 0u;
                          Int be = 0x7fffffff;
                          for (std::uint32_t k = 0u; k < 4u; ++k) {
                            const Int dr = pal_r[k] - r;
                            const Int dg = pal_g[k] - g;
                            const Int db = pal_b[k] - b;
                            const Int e = dr * dr + dg * dg + db * db;
                            const Bool closer = e < be;
                            be = ite(closer, e, be);
                            bk = ite(closer, static_cast<std::uint32_t>(k), bk);
                          };
                          const UInt sh = (cast<uint>(i) & 7u) * 3u;
                          const UInt bks = bk << sh;
                          $if(cast<uint>(i) < 8u) {
                            t_lo |= bks;
                          } $else {
                            t_hi |= bks;
                          };
                          ss += cast<uint>(be);
                        };
                      };
                      $if(ss < sub_best) {
                        sub_best = ss;
                        sub_p0 = cast<uint>(p0);
                        sub_p1 = cast<uint>(p1);
                        for (std::uint32_t ch = 0u; ch < 3u; ++ch) { sub_c0[ch] = cast<uint>(tc0[ch]); sub_c1[ch] = cast<uint>(tc1[ch]); };
                        sub_lo = t_lo;
                        sub_hi = t_hi;
                      };
                    };
                  };
                  const UInt anc_idx = bc7_read_field3_at_dsl(sub_lo, sub_hi, anc);
                  $if(anc_idx >= 2u) {
                    for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                      const UInt t = sub_c0[ch];
                      sub_c0[ch] = sub_c1[ch];
                      sub_c1[ch] = t;
                    };
                    const UInt tp = sub_p0; sub_p0 = sub_p1; sub_p1 = tp;
                    sub_lo = sub_lo ^ flip_lo;
                    sub_hi = sub_hi ^ flip_hi;
                  };
                  cur_lo |= sub_lo;
                  cur_hi |= sub_hi;
                  bc7_merge_subset_p_dsl<4u>(cur_p, sub_u, sub_p0, sub_p1);
                  bc7_merge_subset_ep_dsl<12u>(cur_ep, sub_c0, sub_c1, sub_u);
                  m3_sse += sub_best;
                };
                $if(m3_sse < best_sse) {
                  best_sse = m3_sse;
                  Bc7DslBit128 cand;
                  cand.write(0x08u, 4u);
                  cand.write(part, 6u);
                  for (std::uint32_t k = 0u; k < 12u; ++k) cand.write(cur_ep[k], 7u);
                  for (std::uint32_t e = 0u; e < 4u; ++e) cand.write(cur_p[e], 1u);
                  bc7_write_part2_indices_dsl(cand, cur_lo, cur_hi, anchor2, 1u, 2u);
                  best_bits = cand;
                };
              };
            };
          } $else {
            // Mode 7: 2-subset RGBA 5.5.5.5 + 4 P-bits, 2b indices.
            $for(ti, topk_2sub) {
              const UInt part = ite(ti == 0u, tp0,
                                    ite(ti == 1u, tp1, ite(ti == 2u, tp2, tp3)));
              const UInt pmask = part_table.read(part);
              const UInt anchor2 = part_table.read(64u + part);
              UInt m0_lo = 0u, m0_hi = 0u, m1_lo = 0u, m1_hi = 0u;
              bc7_expand_pmask3_dsl(pmask, m0_lo, m0_hi, m1_lo, m1_hi);
              const UInt m0_3_lo = m0_lo & kBc7Field3All3;
              const UInt m0_3_hi = m0_hi & kBc7Field3All3;
              const UInt m1_3_lo = m1_lo & kBc7Field3All3;
              const UInt m1_3_hi = m1_hi & kBc7Field3All3;
              ArrayUInt<16> cur_ep;
              ArrayUInt<4> cur_p;
              UInt cur_lo = 0u, cur_hi = 0u;
              UInt part_sse = 0u;
              for (std::uint32_t k = 0u; k < 16u; ++k) { cur_ep[k] = 0u; };
              for (std::uint32_t k = 0u; k < 4u; ++k) { cur_p[k] = 0u; };

              $for(sub, 2u) {
                const UInt sub_u = cast<uint>(sub);
                const UInt anc = ite(sub_u == 0u, 0u, anchor2);
                const UInt flip_lo = ite(sub_u == 0u, m0_3_lo, m1_3_lo);
                const UInt flip_hi = ite(sub_u == 0u, m0_3_hi, m1_3_hi);
                Float4 se0 = make_float4(0.0f), se1 = make_float4(0.0f);
                pca_ls_rgba_subset(sh_rgba, tid, pmask, sub_u, 2, 1, se0, se1);

                UInt sub_best = 0xffffffffu;
                ArrayUInt<4> sub_c0, sub_c1;
                UInt sub_p0 = 0u, sub_p1 = 0u, sub_lo = 0u, sub_hi = 0u;
                for (std::uint32_t ch = 0u; ch < 4u; ++ch) { sub_c0[ch] = 0u; sub_c1[ch] = 0u; };

                ArrayFloat<4> se0_arr, se1_arr;
                se0_arr[0] = se0.x; se0_arr[1] = se0.y; se0_arr[2] = se0.z; se0_arr[3] = se0.w;
                se1_arr[0] = se1.x; se1_arr[1] = se1.y; se1_arr[2] = se1.z; se1_arr[3] = se1.w;

                $for(p0, 2u) {
                  ArrayInt<4> tc0, qe0;
                  const Float pf0 = cast<float>(p0); const Int ip0 = cast<int>(p0);
                  for (std::uint32_t ch = 0u; ch < 4u; ++ch) {
                    tc0[ch] = clamp(cast<int>(round((se0_arr[ch] * (63.0f / 255.0f) - pf0) * 0.5f)), 0, 31);
                    const Int v0 = (tc0[ch] << 1) | ip0;
                    qe0[ch] = (v0 << 2) | (v0 >> 4);
                  };
                  $for(p1, 2u) {
                    ArrayInt<4> tc1, qe1;
                    const Float pf1 = cast<float>(p1); const Int ip1 = cast<int>(p1);
                    for (std::uint32_t ch = 0u; ch < 4u; ++ch) {
                      tc1[ch] = clamp(cast<int>(round((se1_arr[ch] * (63.0f / 255.0f) - pf1) * 0.5f)), 0, 31);
                      const Int v1 = (tc1[ch] << 1) | ip1;
                      qe1[ch] = (v1 << 2) | (v1 >> 4);
                    };
                    ArrayInt<4> pal_r, pal_g, pal_b, pal_a;
                    for (std::uint32_t k = 0u; k < 4u; ++k) {
                      const UInt w = bc7_weight2_dsl(k);
                      pal_r[k] = bc7_interp_weight_dsl(qe0[0], qe1[0], w);
                      pal_g[k] = bc7_interp_weight_dsl(qe0[1], qe1[1], w);
                      pal_b[k] = bc7_interp_weight_dsl(qe0[2], qe1[2], w);
                      pal_a[k] = bc7_interp_weight_dsl(qe0[3], qe1[3], w);
                    };
                    UInt ss = 0u;
                    UInt t_lo = 0u, t_hi = 0u;
                    $for(i, 16u) {
                      $if(((pmask >> cast<uint>(i)) & 1u) == sub_u) {
                        const Int4 px = bc7_read_rgba_i(sh_rgba, tid, i);
                        const Int r = px.x, g = px.y, b = px.z, a = px.w;
                        UInt bk = 0u;
                        Int be = 0x7fffffff;
                        for (std::uint32_t k = 0u; k < 4u; ++k) {
                          const Int dr = pal_r[k] - r;
                          const Int dg = pal_g[k] - g;
                          const Int db = pal_b[k] - b;
                          const Int da = pal_a[k] - a;
                          const Int e = dr * dr + dg * dg + db * db + da * da;
                          const Bool closer = e < be;
                          be = ite(closer, e, be);
                          bk = ite(closer, static_cast<std::uint32_t>(k), bk);
                        };
                        const UInt sh = (cast<uint>(i) & 7u) * 3u;
                        const UInt bks = bk << sh;
                        $if(cast<uint>(i) < 8u) {
                          t_lo |= bks;
                        } $else {
                          t_hi |= bks;
                        };
                        ss += cast<uint>(be);
                      };
                    };
                    $if(ss < sub_best) {
                      sub_best = ss;
                      sub_p0 = cast<uint>(p0);
                      sub_p1 = cast<uint>(p1);
                      for (std::uint32_t ch = 0u; ch < 4u; ++ch) { sub_c0[ch] = cast<uint>(tc0[ch]); sub_c1[ch] = cast<uint>(tc1[ch]); };
                      sub_lo = t_lo;
                      sub_hi = t_hi;
                    };
                  };
                };
                const UInt anc_idx = bc7_read_field3_at_dsl(sub_lo, sub_hi, anc);
                $if(anc_idx >= 2u) {
                  for (std::uint32_t ch = 0u; ch < 4u; ++ch) {
                    const UInt t = sub_c0[ch];
                    sub_c0[ch] = sub_c1[ch];
                    sub_c1[ch] = t;
                  };
                  const UInt tp = sub_p0; sub_p0 = sub_p1; sub_p1 = tp;
                  sub_lo = sub_lo ^ flip_lo;
                  sub_hi = sub_hi ^ flip_hi;
                };
                cur_lo |= sub_lo;
                cur_hi |= sub_hi;
                bc7_merge_subset_p_dsl<4u>(cur_p, sub_u, sub_p0, sub_p1);
                bc7_merge_subset_ep_dsl<16u>(cur_ep, sub_c0, sub_c1, sub_u);
                part_sse += sub_best;
              };
              $if(part_sse < best_sse) {
                best_sse = part_sse;
                Bc7DslBit128 cand;
                cand.write(0x80u, 8u);
                cand.write(part, 6u);
                for (std::uint32_t k = 0u; k < 16u; ++k) cand.write(cur_ep[k], 5u);
                for (std::uint32_t e = 0u; e < 4u; ++e) cand.write(cur_p[e], 1u);
                bc7_write_part2_indices_dsl(cand, cur_lo, cur_hi, anchor2, 1u, 2u);
                best_bits = cand;
              };
            };
          };
        };

        // ---- 3-Subset Modes 0 & 2 (high quality only, opaque blocks) ----
        $if((quality >= 2u) & all_opaque & (best_sse > 256u)) {
          // Screen 64 3-subset partitions in pure SSA registers (zero local allocas).
          UInt top_m2_0 = 0u, top_m2_1 = 0u, top_m0_0 = 0u, top_m0_1 = 0u;
          UInt top_m2_s0 = 0xffffffffu, top_m2_s1 = 0xffffffffu;
          UInt top_m0_s0 = 0xffffffffu, top_m0_s1 = 0xffffffffu;
          $for(p, 64u) {
            const UInt pm3 = part_table.read(128u + p);
            Int3 mn0 = make_int3(255), mx0 = make_int3(0);
            Int3 mn1 = make_int3(255), mx1 = make_int3(0);
            Int3 mn2 = make_int3(255), mx2 = make_int3(0);
            Int cnt0 = 0, cnt1 = 0, cnt2 = 0;
            $for(i, 16u) {
              const UInt sub = (pm3 >> (cast<uint>(i) * 2u)) & 3u;
              const Int3 px = bc7_read_rgba_i(sh_rgba, tid, i).xyz();
              // pm3 and i are warp-uniform across the block: zero divergence.
              $if(sub == 0u) {
                cnt0 += 1; mn0 = min(mn0, px); mx0 = max(mx0, px);
              } $elif(sub == 1u) {
                cnt1 += 1; mn1 = min(mn1, px); mx1 = max(mx1, px);
              } $elif(sub == 2u) {
                cnt2 += 1; mn2 = min(mn2, px); mx2 = max(mx2, px);
              };
            };
            const Int3 d0 = max(mx0 - mn0, make_int3(0));
            const Int3 d1 = max(mx1 - mn1, make_int3(0));
            const Int3 d2 = max(mx2 - mn2, make_int3(0));
            const UInt sc = cast<uint>(
                cnt0 * (d0.x * d0.x + d0.y * d0.y + d0.z * d0.z) +
                cnt1 * (d1.x * d1.x + d1.y * d1.y + d1.z * d1.z) +
                cnt2 * (d2.x * d2.x + d2.y * d2.y + d2.z * d2.z));
            auto insert2 = [&](UInt &s0, UInt &p0, UInt &s1, UInt &p1) noexcept {
              const UInt pu = cast<uint>(p);
              const Bool b0 = sc < s0;
              const UInt cs = ite(b0, s0, sc);
              const UInt cp = ite(b0, p0, pu);
              s0 = ite(b0, sc, s0);
              p0 = ite(b0, pu, p0);
              const Bool b1 = cs < s1;
              s1 = ite(b1, cs, s1);
              p1 = ite(b1, cp, p1);
            };
            insert2(top_m2_s0, top_m2_0, top_m2_s1, top_m2_1);
            $if(p < 16u) {
              insert2(top_m0_s0, top_m0_0, top_m0_s1, top_m0_1);
            };
          };

          // Mode 2: 3-subset 5.5.5, 2b idx (top-2 of 64 partitions).
          $for(ti, 2u) {
            const UInt part = ite(ti == 0u, top_m2_0, top_m2_1);
            const UInt pm3 = part_table.read(128u + part);
            const UInt a1 = part_table.read(192u + part), a2 = part_table.read(256u + part);
            // 6 x 5-bit endpoints per channel packed into one UInt each (30b).
            UInt ep_r = 0u, ep_g = 0u, ep_b = 0u;
            UInt cur_packed = 0u;
            UInt m2_sse = 0u;

            $for(sub, 3u) {
              const UInt sub_u = cast<uint>(sub);
              const UInt anc = ite(sub_u == 0u, 0u, ite(sub_u == 1u, a1, a2));
              Float3 se0 = make_float3(0.0f), se1 = make_float3(0.0f);
              pca_ls_rgb_subset(sh_rgba, tid, pm3, true, sub_u, 3, 2, 1, se0, se1);
              ArrayUInt<3> c0, c1;
              ArrayInt<3> q0, q1;
              c0[0] = cast<uint>(clamp(cast<int>(round(se0.x * (31.0f / 255.0f))), 0, 31));
              c0[1] = cast<uint>(clamp(cast<int>(round(se0.y * (31.0f / 255.0f))), 0, 31));
              c0[2] = cast<uint>(clamp(cast<int>(round(se0.z * (31.0f / 255.0f))), 0, 31));
              c1[0] = cast<uint>(clamp(cast<int>(round(se1.x * (31.0f / 255.0f))), 0, 31));
              c1[1] = cast<uint>(clamp(cast<int>(round(se1.y * (31.0f / 255.0f))), 0, 31));
              c1[2] = cast<uint>(clamp(cast<int>(round(se1.z * (31.0f / 255.0f))), 0, 31));
              for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                const Int v0 = cast<int>(c0[ch]), v1 = cast<int>(c1[ch]);
                q0[ch] = (v0 << 3) | (v0 >> 2);
                q1[ch] = (v1 << 3) | (v1 >> 2);
              }
              ArrayInt<4> pal_r, pal_g, pal_b;
              for (std::uint32_t k = 0u; k < 4u; ++k) {
                const UInt w = bc7_weight2_dsl(k);
                pal_r[k] = bc7_interp_weight_dsl(q0[0], q1[0], w);
                pal_g[k] = bc7_interp_weight_dsl(q0[1], q1[1], w);
                pal_b[k] = bc7_interp_weight_dsl(q0[2], q1[2], w);
              }
              UInt sub_packed = 0u, sub_mask2 = 0u, ss = 0u;
              $for(i, 16u) {
                const UInt sh2 = cast<uint>(i) * 2u;
                $if(((pm3 >> sh2) & 3u) == sub_u) {
                  const Int4 px = bc7_read_rgba_i(sh_rgba, tid, i);
                  const Int r = px.x, g = px.y, b = px.z;
                  UInt bk = 0u; Int be = 0x7fffffff;
                  for (std::uint32_t k = 0u; k < 4u; ++k) {
                    const Int dr = pal_r[k] - r, dg = pal_g[k] - g, db = pal_b[k] - b;
                    const Int e = dr * dr + dg * dg + db * db;
                    const Bool closer = e < be;
                    be = ite(closer, e, be);
                    bk = ite(closer, static_cast<std::uint32_t>(k), bk);
                  }
                  sub_packed |= bk << sh2;
                  sub_mask2 |= 3u << sh2;
                  ss += cast<uint>(be);
                };
              };
              $if(((sub_packed >> (anc * 2u)) & 3u) >= 2u) {
                for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                  const UInt t = c0[ch]; c0[ch] = c1[ch]; c1[ch] = t;
                }
                sub_packed = sub_packed ^ sub_mask2;
              };
              const UInt ep_sh = sub_u * 10u;
              ep_r |= (c0[0] | (c1[0] << 5u)) << ep_sh;
              ep_g |= (c0[1] | (c1[1] << 5u)) << ep_sh;
              ep_b |= (c0[2] | (c1[2] << 5u)) << ep_sh;
              cur_packed |= sub_packed;
              m2_sse += ss;
            };
            $if(m2_sse < best_sse) {
              best_sse = m2_sse;
              Bc7DslBit128 cand;
              cand.write(0x04u, 3u);
              cand.write(part, 6u);
              for (std::uint32_t k = 0u; k < 6u; ++k) cand.write((ep_r >> (k * 5u)) & 31u, 5u);
              for (std::uint32_t k = 0u; k < 6u; ++k) cand.write((ep_g >> (k * 5u)) & 31u, 5u);
              for (std::uint32_t k = 0u; k < 6u; ++k) cand.write((ep_b >> (k * 5u)) & 31u, 5u);
              for (std::uint32_t i = 0u; i < 16u; ++i) {
                const UInt b = ite((i == 0u) | (a1 == i) | (a2 == i), 1u, 2u);
                cand.write((cur_packed >> (i * 2u)) & 3u, b);
              }
              best_bits = cand;
            };
          };

          // Mode 0: 3-subset 4.4.4 + 6 P-bits, 3b idx (top-2 of 0..15).
          $for(ti, 2u) {
            const UInt part = ite(ti == 0u, top_m0_0, top_m0_1);
            const UInt pm3 = part_table.read(128u + part);
            const UInt a1 = part_table.read(192u + part), a2 = part_table.read(256u + part);
            // 6 x 4-bit endpoints per channel packed into one UInt each (24b).
            UInt ep_r = 0u, ep_g = 0u, ep_b = 0u;
            UInt pb_mask = 0u;
            UInt cur_lo = 0u, cur_hi = 0u;
            UInt m0_sse = 0u;

            $for(sub, 3u) {
              const UInt sub_u = cast<uint>(sub);
              const UInt anc = ite(sub_u == 0u, 0u, ite(sub_u == 1u, a1, a2));
              UInt flip_lo = 0u, flip_hi = 0u;
              $for(i, 16u) {
                const UInt iu = cast<uint>(i);
                const Bool in_sub = ((pm3 >> (iu * 2u)) & 3u) == sub_u;
                const UInt mask3 = ite(in_sub, 7u, 0u) << ((iu & 7u) * 3u);
                $if(iu < 8u) { flip_lo |= mask3; } $else { flip_hi |= mask3; };
              };
              Float3 se0 = make_float3(0.0f), se1 = make_float3(0.0f);
              pca_ls_rgb_subset(sh_rgba, tid, pm3, true, sub_u, 7, 2, 1, se0, se1);

              UInt sub_best = 0xffffffffu;
              ArrayUInt<3> sub_c0, sub_c1;
              UInt sp0 = 0u, sp1 = 0u, sub_lo = 0u, sub_hi = 0u;
              for (std::uint32_t ch = 0u; ch < 3u; ++ch) { sub_c0[ch] = 0u; sub_c1[ch] = 0u; }
              ArrayFloat<3> s0a, s1a;
              s0a[0] = se0.x; s0a[1] = se0.y; s0a[2] = se0.z;
              s1a[0] = se1.x; s1a[1] = se1.y; s1a[2] = se1.z;

              $for(p0, 2u) {
                ArrayInt<3> tc0, qe0;
                const Float pf0 = cast<float>(p0); const Int ip0 = cast<int>(p0);
                for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                  tc0[ch] = clamp(cast<int>(round((s0a[ch] * (31.0f / 255.0f) - pf0) * 0.5f)), 0, 15);
                  const Int v0 = (tc0[ch] << 1) | ip0;
                  qe0[ch] = (v0 << 3) | (v0 >> 2);
                }
                $for(p1, 2u) {
                  ArrayInt<3> tc1, qe1;
                  const Float pf1 = cast<float>(p1); const Int ip1 = cast<int>(p1);
                  for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                    tc1[ch] = clamp(cast<int>(round((s1a[ch] * (31.0f / 255.0f) - pf1) * 0.5f)), 0, 15);
                    const Int v1 = (tc1[ch] << 1) | ip1;
                    qe1[ch] = (v1 << 3) | (v1 >> 2);
                  }
                  ArrayInt<8> pal_r, pal_g, pal_b;
                  for (std::uint32_t k = 0u; k < 8u; ++k) {
                    const UInt w = bc7_weight3_dsl(k);
                    pal_r[k] = bc7_interp_weight_dsl(qe0[0], qe1[0], w);
                    pal_g[k] = bc7_interp_weight_dsl(qe0[1], qe1[1], w);
                    pal_b[k] = bc7_interp_weight_dsl(qe0[2], qe1[2], w);
                  }
                  UInt ss = 0u, t_lo = 0u, t_hi = 0u;
                  $for(i, 16u) {
                    const UInt iu = cast<uint>(i);
                    $if(((pm3 >> (iu * 2u)) & 3u) == sub_u) {
                      const Int4 px = bc7_read_rgba_i(sh_rgba, tid, i);
                      const Int r = px.x, g = px.y, b = px.z;
                      UInt bk = 0u; Int be = 0x7fffffff;
                      for (std::uint32_t k = 0u; k < 8u; ++k) {
                        const Int dr = pal_r[k] - r, dg = pal_g[k] - g, db = pal_b[k] - b;
                        const Int e = dr * dr + dg * dg + db * db;
                        const Bool closer = e < be;
                        be = ite(closer, e, be);
                        bk = ite(closer, static_cast<std::uint32_t>(k), bk);
                      }
                      const UInt bks = bk << ((iu & 7u) * 3u);
                      $if(iu < 8u) { t_lo |= bks; } $else { t_hi |= bks; };
                      ss += cast<uint>(be);
                    };
                  };
                  $if(ss < sub_best) {
                    sub_best = ss; sp0 = cast<uint>(p0); sp1 = cast<uint>(p1);
                    for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                      sub_c0[ch] = cast<uint>(tc0[ch]); sub_c1[ch] = cast<uint>(tc1[ch]);
                    }
                    sub_lo = t_lo; sub_hi = t_hi;
                  };
                };
              };
              $if(bc7_read_field3_at_dsl(sub_lo, sub_hi, anc) >= 4u) {
                for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                  const UInt t = sub_c0[ch]; sub_c0[ch] = sub_c1[ch]; sub_c1[ch] = t;
                }
                const UInt tp = sp0; sp0 = sp1; sp1 = tp;
                sub_lo = sub_lo ^ flip_lo;
                sub_hi = sub_hi ^ flip_hi;
              };
              pb_mask |= (sp0 | (sp1 << 1u)) << (sub_u * 2u);
              const UInt ep_sh = sub_u * 8u;
              ep_r |= (sub_c0[0] | (sub_c1[0] << 4u)) << ep_sh;
              ep_g |= (sub_c0[1] | (sub_c1[1] << 4u)) << ep_sh;
              ep_b |= (sub_c0[2] | (sub_c1[2] << 4u)) << ep_sh;
              cur_lo |= sub_lo;
              cur_hi |= sub_hi;
              m0_sse += sub_best;
            };
            $if(m0_sse < best_sse) {
              best_sse = m0_sse;
              Bc7DslBit128 cand;
              cand.write(0x01u, 1u);
              cand.write(part, 4u);
              for (std::uint32_t k = 0u; k < 6u; ++k) cand.write((ep_r >> (k * 4u)) & 15u, 4u);
              for (std::uint32_t k = 0u; k < 6u; ++k) cand.write((ep_g >> (k * 4u)) & 15u, 4u);
              for (std::uint32_t k = 0u; k < 6u; ++k) cand.write((ep_b >> (k * 4u)) & 15u, 4u);
              for (std::uint32_t e = 0u; e < 6u; ++e) cand.write((pb_mask >> e) & 1u, 1u);
              for (std::uint32_t i = 0u; i < 16u; ++i) {
                const UInt b = ite((i == 0u) | (a1 == i) | (a2 == i), 2u, 3u);
                cand.write(bc7_read_field3_dsl(cur_lo, cur_hi, i), b);
              }
              best_bits = cand;
            };
          };
        };

        out_blocks.write(
            gid * 16u,
            make_uint4(best_bits.w0, best_bits.w1, best_bits.w2,
                       best_bits.w3));
      },
      make_cost_model_option(device, "vt_gpu_bc7"));
}

} // namespace psycles::luisa_backend::detail
