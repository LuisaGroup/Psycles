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

// 64-thread (2-warp) groups. Each thread's 16 pixels live in thread-private
// Shared memory indexed as [pixel * 64 + tid]: consecutive lanes hit
// consecutive banks (zero bank conflicts since 64 is a multiple of 32), and
// every lane only touches its own tid column so no sync_block() is needed.
inline constexpr luisa::uint kBc6hBlockSize = 64u;
static_assert((kBc6hBlockSize % 32u) == 0u);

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

inline constexpr std::array<int, 8u> kBc6hWeight3{
    0, 9, 18, 27, 37, 46, 55, 64};
inline constexpr std::array<int, 16u> kBc6hWeight4{
    0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

// Exact closed forms for the BC6H 3-/4-bit interpolation weights:
//   weight3(k) = floor((k * 64 + 3) / 7)
//   weight4(k) = floor((k * 128 + 15) / 30)
// Both divisions are lowered to exact magic-multiply shifts so no runtime
// integer division (or dynamic Constant table OpSelect chain) is emitted.
[[nodiscard]] UInt bc6h_weight3_dsl(UInt k) noexcept {
  return ((k * 64u + 3u) * 9363u) >> 16u;
}
[[nodiscard]] UInt bc6h_weight4_dsl(UInt k) noexcept {
  return ((k * 128u + 15u) * 2185u) >> 16u;
}
[[nodiscard]] consteval bool bc6h_weight_formulas_exact() noexcept {
  for (std::size_t k = 0u; k < 8u; ++k) {
    const auto kk = static_cast<std::uint32_t>(k);
    const auto expected = static_cast<std::uint32_t>(kBc6hWeight3[k]);
    if (expected != (kk * 64u + 3u) / 7u ||
        expected != ((kk * 64u + 3u) * 9363u) >> 16u) {
      return false;
    }
  }
  for (std::size_t k = 0u; k < 16u; ++k) {
    const auto kk = static_cast<std::uint32_t>(k);
    const auto expected = static_cast<std::uint32_t>(kBc6hWeight4[k]);
    if (expected != (kk * 128u + 15u) / 30u ||
        expected != ((kk * 128u + 15u) * 2185u) >> 16u) {
      return false;
    }
  }
  return true;
}
static_assert(bc6h_weight_formulas_exact());

// 32 BC6H 2-subset partitions and second anchor indices (identical to
// DirectXTex bc6_header). Pixel 0 is always subset 0; anchor2 is subset 1.
inline constexpr std::array<std::uint32_t, 32u> kBc6hPart2Masks{
    0xccccu, 0x8888u, 0xeeeeu, 0xecc8u, 0xc880u, 0xfeecu, 0xfec8u, 0xec80u,
    0xc800u, 0xffecu, 0xfe80u, 0xe800u, 0xffe8u, 0xff00u, 0xfff0u, 0xf000u,
    0xf710u, 0x008eu, 0x7100u, 0x08ceu, 0x008cu, 0x7310u, 0x3100u, 0x8cceu,
    0x088cu, 0x3110u, 0x6666u, 0x366cu, 0x17e8u, 0x0ff0u, 0x718eu, 0x399cu};

inline constexpr std::array<std::uint32_t, 32u> kBc6hPart2Anchor{
    15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u,
    15u, 15u, 15u, 15u, 15u, 15u, 2u,  8u,  2u,  2u,  8u,
    8u,  15u, 2u,  8u,  2u,  2u,  8u,  8u,  2u,  2u};

// Packed (anchor2 << 16) | pmask so the refinement loop does one 32-entry
// Constant lookup instead of two separate mask/anchor select chains on DXIL.
[[nodiscard]] consteval std::array<std::uint32_t, 32u> make_bc6h_part2_info() noexcept {
  std::array<std::uint32_t, 32u> info{};
  for (std::size_t p = 0u; p < 32u; ++p) {
    info[p] = kBc6hPart2Masks[p] | (kBc6hPart2Anchor[p] << 16u);
  }
  return info;
}
inline constexpr std::array<std::uint32_t, 32u> kBc6hPart2Info =
    make_bc6h_part2_info();

struct Bc6hDslBit128 {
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

  void write_at(UInt val, UInt bits, UInt bit_offset) noexcept {
    pos = bit_offset;
    write(val, bits);
  }
};

// Runtime-precision scalar quantization: prec is uniform within a mode
// iteration (10/11/12/16 for 1-subset, 6/7/10 for 2-subset), so all four
// 1-subset and all three 2-subset modes can share one evaluator body.
[[nodiscard]] Int bc6h_quantize_uf16_dsl(Int ph_val, const Int &prec) noexcept {
  const UInt max_q = (1u << prec) - 1u;
  const UInt uq = ((cast<uint>(ph_val) << prec) + 0x8000u) >> 16u;
  Int q = cast<int>(uq);
  q = ite(ph_val <= 0, 0, q);
  q = ite(ph_val >= 65535, cast<int>(max_q), q);
  q = clamp(q, 0, cast<int>(max_q));
  return ite(prec >= 15, clamp(ph_val, 0, 65535), q);
}

[[nodiscard]] Int bc6h_unquantize_uf16_dsl(Int q, const Int &prec) noexcept {
  const UInt max_q = (1u << prec) - 1u;
  const UInt u = ((cast<uint>(q) << 16u) + 32768u) >> prec;
  Int ui = cast<int>(u);
  ui = ite(q <= 0, 0, ui);
  ui = ite(cast<uint>(q) >= max_q, 65535, ui);
  return ite(prec >= 15, q, ui);
}

void bc6h_pca_ls_endpoints_dsl(
    const Shared<uint> &sh_rg,
    const Shared<uint> &sh_b,
    const UInt &tid,
    UInt pmask,
    UInt target_sub,
    bool use_mask,
    int max_k,
    int pca_iters,
    int ls_iters,
    Float3 &out_e0,
    Float3 &out_e1) noexcept {
  // Compact device $for(i, 16u) passes read the thread-private Shared pixels
  // at [i * kBc6hBlockSize + tid] (bank-conflict-free, no sync_block needed).
  const auto match_pixel = [&](const UInt &i) noexcept -> Bool {
    return use_mask ? (((pmask >> cast<uint>(i)) & 1u) == target_sub)
                    : Bool{true};
  };
  const auto read_px = [&](const UInt &i) noexcept -> Float3 {
    const UInt idx = i * kBc6hBlockSize + tid;
    const UInt rg = sh_rg.read(idx);
    return make_float3(cast<float>(rg & 0xffffu),
                       cast<float>(rg >> 16u),
                       cast<float>(sh_b.read(idx)));
  };
  Float3 mean = make_float3(0.0f);
  Float3 cmin = make_float3(31743.0f);
  Float3 cmax = make_float3(0.0f);
  Int count = 0;
  $for(i, 16u) {
    const Bool match = match_pixel(i);
    count += ite(match, 1, 0);
    const Float3 px = read_px(i);
    mean += ite(match, px, make_float3(0.0f));
    cmin = ite(match, min(cmin, px), cmin);
    cmax = ite(match, max(cmax, px), cmax);
  };
  $if(count <= 0) {
    out_e0 = make_float3(0.0f);
    out_e1 = make_float3(0.0f);
    return;
  };
  mean *= 1.0f / cast<float>(count);
  out_e0 = mean;
  out_e1 = mean;

  Float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f;
  Float c11 = 0.0f, c12 = 0.0f, c22 = 0.0f;
  $for(i, 16u) {
    const Bool match = match_pixel(i);
    const Float3 px = read_px(i);
    const Float d0 = ite(match, px.x - mean.x, 0.0f);
    const Float d1 = ite(match, px.y - mean.y, 0.0f);
    const Float d2 = ite(match, px.z - mean.z, 0.0f);
    c00 += d0 * d0;
    c01 += d0 * d1;
    c02 += d0 * d2;
    c11 += d1 * d1;
    c12 += d1 * d2;
    c22 += d2 * d2;
  };
  Float3 axis = cmax - cmin;
  const Float norm2 = dot(axis, axis);
  $if(norm2 > 1e-6f) {
    axis *= rsqrt(norm2);
    for (int it = 0; it < pca_iters; ++it) {
      const Float3 nxt = make_float3(
          c00 * axis.x + c01 * axis.y + c02 * axis.z,
          c01 * axis.x + c11 * axis.y + c12 * axis.z,
          c02 * axis.x + c12 * axis.y + c22 * axis.z);
      const Float n2 = dot(nxt, nxt);
      $if(n2 > 1e-8f) { axis = nxt * rsqrt(n2); };
    }
    Float tmin = 1e30f;
    Float tmax = -1e30f;
    $for(i, 16u) {
      const Bool match = match_pixel(i);
      const Float p = dot(read_px(i) - mean, axis);
      tmin = ite(match, min(tmin, p), tmin);
      tmax = ite(match, max(tmax, p), tmax);
    };
    out_e0 = clamp(mean + tmin * axis, 0.0f, 31743.0f);
    out_e1 = clamp(mean + tmax * axis, 0.0f, 31743.0f);
  };

  const float max_kf = static_cast<float>(max_k);
  for (int it = 0; it < ls_iters; ++it) {
    const Float3 diff = out_e1 - out_e0;
    const Float len2 = dot(diff, diff);
    $if(len2 > 1e-6f) {
      const Float inv_l2 = 1.0f / len2;
      Float a2 = 0.0f, ab = 0.0f, b2 = 0.0f;
      Float3 rhs0 = make_float3(0.0f);
      Float3 rhs1 = make_float3(0.0f);
      $for(i, 16u) {
        const Bool match = match_pixel(i);
        const Float3 px = read_px(i);
        const Float t = clamp(dot(px - out_e0, diff) * inv_l2, 0.0f, 1.0f);
        const UInt k = clamp(cast<uint>(round(t * max_kf)), 0u,
                             static_cast<std::uint32_t>(max_k));
        const UInt w =
            (max_k == 15) ? bc6h_weight4_dsl(k) : bc6h_weight3_dsl(k);
        const Float b = cast<float>(w) * (1.0f / 64.0f);
        const Float a = 1.0f - b;
        a2 += ite(match, a * a, 0.0f);
        ab += ite(match, a * b, 0.0f);
        b2 += ite(match, b * b, 0.0f);
        rhs0 += ite(match, a * px, make_float3(0.0f));
        rhs1 += ite(match, b * px, make_float3(0.0f));
      };
      const Float det = a2 * b2 - ab * ab;
      $if(det > 1e-6f) {
        const Float inv_d = 1.0f / det;
        out_e0 = clamp((b2 * rhs0 - ab * rhs1) * inv_d, 0.0f, 31743.0f);
        out_e1 = clamp((-ab * rhs0 + a2 * rhs1) * inv_d, 0.0f, 31743.0f);
      };
    };
  }
}

void bc6h_pack_1sub_header(
    Bc6hDslBit128 &bw,
    UInt mode_bits,
    int prec_base,
    int prec_delta,
    bool transformed,
    const ArrayUInt<3> &e0,
    const ArrayUInt<3> &e1) noexcept {
  bw.w0 = 0u;
  bw.w1 = 0u;
  bw.w2 = 0u;
  bw.w3 = 0u;
  bw.pos = 0u;
  bw.write(mode_bits, 5u);
  if (!transformed) {
    // Mode 11: direct 10.10.10 + 10.10.10
    for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
      bw.write(e0[ch] & 0x3ffu, 10u);
    }
    for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
      bw.write(e1[ch] & 0x3ffu, 10u);
    }
    return;
  }
  const UInt dmask = (1u << static_cast<std::uint32_t>(prec_delta)) - 1u;
  // Base low 10 bits first (R0, G0, B0) -> bits 5..34.
  for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
    bw.write(e0[ch] & 0x3ffu, 10u);
  }
  // For each channel: delta low bits + extra high bits of e0 in exact HLSL order.
  for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
    bw.write(e1[ch] & dmask, static_cast<std::uint32_t>(prec_delta));
    if (prec_base == 11) {
      bw.write((e0[ch] >> 10u) & 1u, 1u);
    } else if (prec_base == 12) {
      bw.write((e0[ch] >> 11u) & 1u, 1u);
      bw.write((e0[ch] >> 10u) & 1u, 1u);
    } else if (prec_base == 16) {
      for (int bit = 15; bit >= 10; --bit) {
        bw.write((e0[ch] >> static_cast<std::uint32_t>(bit)) & 1u, 1u);
      }
    }
  }
}

void bc6h_pack_2sub_header(
    Bc6hDslBit128 &bw,
    UInt mode_id, // 1, 2, or 10
    UInt part,
    const ArrayUInt<3> &e00,
    const ArrayUInt<3> &e01,
    const ArrayUInt<3> &e10,
    const ArrayUInt<3> &e11) noexcept {
  UInt bx = 0u, by = 0u, bz = 0u;
  $if(mode_id == 1u) {
    // Mode 1: 0x00 (2b), prec(10,5,5,5), e01/e10/e11 are 5-bit deltas
    bx |= ((e10[1] >> 4u) & 1u) << 2u;
    bx |= ((e10[2] >> 4u) & 1u) << 3u;
    bx |= ((e11[2] >> 4u) & 1u) << 4u;
    bx |= (e00[0] & 0x3ffu) << 5u;
    bx |= (e00[1] & 0x3ffu) << 15u;
    bx |= (e00[2] & 0x7fu) << 25u;

    by |= (e00[2] >> 7u) & 0x7u;
    by |= (e01[0] & 0x1fu) << 3u;
    by |= ((e11[1] >> 4u) & 1u) << 8u;
    by |= (e10[1] & 0xfu) << 9u;
    by |= (e01[1] & 0x1fu) << 13u;
    by |= (e11[2] & 1u) << 18u;
    by |= (e11[1] & 0xfu) << 19u;
    by |= (e01[2] & 0x1fu) << 23u;
    by |= ((e11[2] >> 1u) & 1u) << 28u;
    by |= (e10[2] & 0x7u) << 29u;

    bz |= (e10[2] >> 3u) & 1u;
    bz |= (e10[0] & 0x1fu) << 1u;
    bz |= ((e11[2] >> 2u) & 1u) << 6u;
    bz |= (e11[0] & 0x1fu) << 7u;
    bz |= ((e11[2] >> 3u) & 1u) << 12u;
    bz |= (part & 0x1fu) << 13u;
  } $elif(mode_id == 2u) {
    // Mode 2: 0x01 (2b), prec(7,6,6,6)
    bx |= 0x01u;
    bx |= ((e10[1] >> 5u) & 1u) << 2u;
    bx |= ((e11[1] >> 4u) & 1u) << 3u;
    bx |= ((e11[1] >> 5u) & 1u) << 4u;
    bx |= (e00[0] & 0x7fu) << 5u;
    bx |= (e11[2] & 0x3u) << 12u;
    bx |= ((e10[2] >> 4u) & 1u) << 14u;
    bx |= (e00[1] & 0x7fu) << 15u;
    bx |= ((e10[2] >> 5u) & 1u) << 22u;
    bx |= ((e11[2] >> 2u) & 1u) << 23u;
    bx |= ((e10[1] >> 4u) & 1u) << 24u;
    bx |= (e00[2] & 0x7fu) << 25u;

    by |= (e11[2] >> 3u) & 1u;
    by |= ((e11[2] >> 5u) & 1u) << 1u;
    by |= ((e11[2] >> 4u) & 1u) << 2u;
    by |= (e01[0] & 0x3fu) << 3u;
    by |= (e10[1] & 0xfu) << 9u;
    by |= (e01[1] & 0x3fu) << 13u;
    by |= (e11[1] & 0xfu) << 19u;
    by |= (e01[2] & 0x3fu) << 23u;
    by |= (e10[2] & 0x7u) << 29u;

    bz |= (e10[2] >> 3u) & 1u;
    bz |= (e10[0] & 0x3fu) << 1u;
    bz |= (e11[0] & 0x3fu) << 7u;
    bz |= (part & 0x1fu) << 13u;
  } $else {
    // Mode 10: 0x1E (5b), prec(6,6,6,6), untransformed
    bx |= 0x1eu;
    bx |= (e00[0] & 0x3fu) << 5u;
    bx |= ((e11[1] >> 4u) & 1u) << 11u;
    bx |= (e11[2] & 0x3u) << 12u;
    bx |= ((e10[2] >> 4u) & 1u) << 14u;
    bx |= (e00[1] & 0x3fu) << 15u;
    bx |= ((e10[1] >> 5u) & 1u) << 21u;
    bx |= ((e10[2] >> 5u) & 1u) << 22u;
    bx |= ((e11[2] >> 2u) & 1u) << 23u;
    bx |= ((e10[1] >> 4u) & 1u) << 24u;
    bx |= (e00[2] & 0x3fu) << 25u;
    bx |= ((e11[1] >> 5u) & 1u) << 31u;

    by |= (e11[2] >> 3u) & 1u;
    by |= ((e11[2] >> 5u) & 1u) << 1u;
    by |= ((e11[2] >> 4u) & 1u) << 2u;
    by |= (e01[0] & 0x3fu) << 3u;
    by |= (e10[1] & 0xfu) << 9u;
    by |= (e01[1] & 0x3fu) << 13u;
    by |= (e11[1] & 0xfu) << 19u;
    by |= (e01[2] & 0x3fu) << 23u;
    by |= (e10[2] & 0x7u) << 29u;

    bz |= (e10[2] >> 3u) & 1u;
    bz |= (e10[0] & 0x3fu) << 1u;
    bz |= (e11[0] & 0x3fu) << 7u;
    bz |= (part & 0x1fu) << 13u;
  };
  bw.w0 = bx;
  bw.w1 = by;
  bw.w2 = bz;
  bw.w3 = 0u;
  bw.pos = 82u;
}

} // namespace

std::vector<luisa::uint> vt_gpu_bc6h_partition_table_host() {
  return std::vector<luisa::uint>(kBc6hPart2Info.begin(), kBc6hPart2Info.end());
}

VtGpuBc6hBlockShader compile_vt_gpu_bc6h_shader(luisa::compute::Device &device) {
  return device.compile<1>(
      [](ByteBufferVar in_tiles, ByteBufferVar out_blocks,
         BufferVar<luisa::uint> bc6h_part_table,
         UInt P, UInt total_blocks, UInt quality) noexcept {
        set_block_size(kBc6hBlockSize, 1u, 1u);
        const Expr<Buffer<luisa::uint>> part_table = bc6h_part_table;
        const UInt tid = thread_x();
        // Thread-private, bank-conflict-free 16-pixel storage: pixel i for lane
        // tid lives at [i * kBc6hBlockSize + tid]. Every lane only reads and
        // writes its own column, so no sync_block() is required (the early
        // $return() paths below are therefore safe).
        Shared<uint> sh_rg{16u * kBc6hBlockSize};
        Shared<uint> sh_b{16u * kBc6hBlockSize};
        Shared<float> sh_lum{16u * kBc6hBlockSize};
        const UInt gid = dispatch_x();
        $if(gid >= total_blocks) { $return(); };

        UInt tile_base = 0u, base_x = 0u, base_y = 0u;
        compute_block_origin_dsl(P, gid, tile_base, base_x, base_y);

        UInt min_r = 0xffffffffu, max_r = 0u;
        UInt min_g = 0xffffffffu, max_g = 0u;
        UInt min_b = 0xffffffffu, max_b = 0u;
        auto consume_pixel = [&](const UInt &rg, const UInt &u2,
                                 std::uint32_t i) noexcept {
            const UInt u0 = rg & 0xffffu;
            const UInt u1 = rg >> 16u;
            const UInt sidx = i * kBc6hBlockSize + tid;
            sh_rg.write(sidx, rg);
            sh_b.write(sidx, u2);
            // Compute luminance from the already-loaded RGB values once so the
            // later 2-subset screening does not need to re-read sh_rg/sh_b.
            sh_lum.write(sidx, 0.2126f * cast<float>(u0) +
                               0.7152f * cast<float>(u1) +
                               0.0722f * cast<float>(u2));
            min_r = min(min_r, u0);
            max_r = max(max_r, u0);
            min_g = min(min_g, u1);
            max_g = max(max_g, u1);
            min_b = min(min_b, u2);
            max_b = max(max_b, u2);
        };
        for (std::uint32_t py = 0u; py < 4u; ++py) {
          // Each texel is 8 bytes (uint2); four texels per row form two
          // 128-bit loads at a 32-byte-aligned byte offset (row % 4 == 0).
          const UInt row = tile_base + (base_y + py) * P + base_x;
          const UInt row_byte = row * 8u;
          const auto p01 = in_tiles.read<luisa::uint4>(row_byte);
          const auto p23 = in_tiles.read<luisa::uint4>(row_byte + 16u);
          consume_pixel(p01.x, p01.y, py * 4u + 0u);
          consume_pixel(p01.z, p01.w, py * 4u + 1u);
          consume_pixel(p23.x, p23.y, py * 4u + 2u);
          consume_pixel(p23.z, p23.w, py * 4u + 3u);
        }

        // Constant-block fast path: emit an exact Mode 14 (1-subset, 16-bit base +
        // zero 4-bit delta, all indices 0) block. For every UF16 bit pattern h in
        // [0, 31743], q = ((h << 6) + 30) / 31 satisfies ((q * 31) >> 6) == h
        // exactly (0 ULP error across all non-negative finite FP16 values).
        $if((min_r == max_r) & (min_g == max_g) & (min_b == max_b)) {
          ArrayUInt<3> enc0, enc1;
          enc0[0] = ((min_r << 6u) + 30u) / 31u;
          enc0[1] = ((min_g << 6u) + 30u) / 31u;
          enc0[2] = ((min_b << 6u) + 30u) / 31u;
          enc1[0] = 0u;
          enc1[1] = 0u;
          enc1[2] = 0u;
          Bc6hDslBit128 bw;
          bc6h_pack_1sub_header(bw, 0x0fu, 16, 4, true, enc0, enc1);
          out_blocks.write(
              gid * 16u, make_uint4(bw.w0, bw.w1, bw.w2, bw.w3));
          $return();
        };

        // Per-pixel Shared accessors used by all remaining passes.
        auto read_px_u = [&](const UInt &i, UInt &u0, UInt &u1,
                             UInt &u2) noexcept {
          const UInt idx = i * kBc6hBlockSize + tid;
          const UInt rg = sh_rg.read(idx);
          u0 = rg & 0xffffu;
          u1 = rg >> 16u;
          u2 = sh_b.read(idx);
        };
        auto read_px_f = [&](const UInt &i) noexcept -> Float3 {
          const UInt idx = i * kBc6hBlockSize + tid;
          const UInt rg = sh_rg.read(idx);
          return make_float3(cast<float>(rg & 0xffffu),
                             cast<float>(rg >> 16u),
                             cast<float>(sh_b.read(idx)));
        };

        // ---- 1-Subset: Modes 11 (10b), 12 (11+9d), 13 (12+8d), 14 (16+4d) ----
        Float3 e0 = make_float3(0.0f);
        Float3 e1 = make_float3(0.0f);
        bc6h_pca_ls_endpoints_dsl(
            sh_rg, sh_b, tid, 0u, 0u, false, 15, 3, 2, e0, e1);

        // Anchor 0 fixup before delta quantization: orient e0 closer to px[0].
        const UInt rg0 = sh_rg.read(tid);
        const Float3 px0 = make_float3(cast<float>(rg0 & 0xffffu),
                                       cast<float>(rg0 >> 16u),
                                       cast<float>(sh_b.read(tid)));
        const Float3 d_p0 = px0 - e0;
        const Float3 d_p1 = px0 - e1;
        $if(dot(d_p0, d_p0) > dot(d_p1, d_p1)) {
          const Float3 t = e0;
          e0 = e1;
          e1 = t;
        };

        // Pre-scaled [0..65535] endpoint candidates matching start_quantize().
        ArrayInt<3> p0_ph, p1_ph;
        p0_ph[0] = clamp(cast<int>(round(e0.x * (65535.0f / 31743.0f))), 0, 65535);
        p0_ph[1] = clamp(cast<int>(round(e0.y * (65535.0f / 31743.0f))), 0, 65535);
        p0_ph[2] = clamp(cast<int>(round(e0.z * (65535.0f / 31743.0f))), 0, 65535);
        p1_ph[0] = clamp(cast<int>(round(e1.x * (65535.0f / 31743.0f))), 0, 65535);
        p1_ph[1] = clamp(cast<int>(round(e1.y * (65535.0f / 31743.0f))), 0, 65535);
        p1_ph[2] = clamp(cast<int>(round(e1.z * (65535.0f / 31743.0f))), 0, 65535);

        Float best_err = 1e30f;
        Bc6hDslBit128 best_bits;

        // Evaluate all four 1-subset modes in one device loop (Mode 11
        // guarantees fallback). The 16-pixel index search is emitted once as
        // a compact device $for loop reading the thread-private Shared pixels.
        $for(m, 4u) {
          const Bool transformed = (m != 0u);
          const Int prec_base =
              ite(m == 0u, 10, ite(m == 1u, 11, ite(m == 2u, 12, 16)));
          const Int prec_delta =
              ite(m == 0u, 10, ite(m == 1u, 9, ite(m == 2u, 8, 4)));
          ArrayInt<3> q0, q1, d1;
          for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
            q0[ch] = bc6h_quantize_uf16_dsl(p0_ph[ch], prec_base);
            q1[ch] = bc6h_quantize_uf16_dsl(p1_ph[ch], prec_base);
          }
          const Int d_pos_max = (1 << (prec_delta - 1)) - 1;
          const Int d_neg_min = -(1 << (prec_delta - 1));
          Bool bad = false;
          for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
            d1[ch] = ite(transformed, q1[ch] - q0[ch], q1[ch]);
            $if(transformed & ((d1[ch] < d_neg_min) | (d1[ch] > d_pos_max))) {
              bad = true;
            };
          }
          $if(!bad) {
            ArrayInt<3> u0, u1;
            for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
              u0[ch] = bc6h_unquantize_uf16_dsl(q0[ch], prec_base);
              u1[ch] = bc6h_unquantize_uf16_dsl(q1[ch], prec_base);
            }
            // Palette endpoints at weights 0 and 64 ((u * 31) >> 6) define
            // the decoded line. Project each pixel onto it and test only the
            // 3 nearest weights, eliminating the 48-register 16-entry
            // palettes, the 16-candidate brute force, and the local-memory
            // index array.
            const Float3 p_start = make_float3(
                cast<float>((u0[0] * 31) >> 6),
                cast<float>((u0[1] * 31) >> 6),
                cast<float>((u0[2] * 31) >> 6));
            const Float3 p_end = make_float3(
                cast<float>((u1[0] * 31) >> 6),
                cast<float>((u1[1] * 31) >> 6),
                cast<float>((u1[2] * 31) >> 6));
            const Float3 seg = p_end - p_start;
            const Float inv_seg2 = 1.0f / max(dot(seg, seg), 1e-6f);
            UInt idx_lo = 0u, idx_hi = 0u;
            Float err = 0.0f;
            auto eval_k = [&](UInt k, const Int &ir, const Int &ig,
                              const Int &ib) noexcept -> UInt {
              const Int wi = cast<int>(bc6h_weight4_dsl(k));
              const Int wr = 64 - wi;
              const Int pr = (((u0[0] * wr + u1[0] * wi + 32) >> 6) * 31) >> 6;
              const Int pg = (((u0[1] * wr + u1[1] * wi + 32) >> 6) * 31) >> 6;
              const Int pb = (((u0[2] * wr + u1[2] * wi + 32) >> 6) * 31) >> 6;
              const Int dr = pr - ir;
              const Int dg = pg - ig;
              const Int db = pb - ib;
              return cast<uint>(dr * dr) + cast<uint>(dg * dg) +
                     cast<uint>(db * db);
            };
            auto eval_pixel = [&](UInt i) noexcept -> UInt {
              const UInt idx = i * kBc6hBlockSize + tid;
              const UInt rg = sh_rg.read(idx);
              const UInt bv = sh_b.read(idx);
              const Int ir = cast<int>(rg & 0xffffu);
              const Int ig = cast<int>(rg >> 16u);
              const Int ib = cast<int>(bv);
              const Float3 dv =
                  make_float3(cast<float>(ir), cast<float>(ig),
                              cast<float>(ib)) -
                  p_start;
              const Float t = clamp(dot(dv, seg) * inv_seg2, 0.0f, 1.0f);
              const UInt k0 = clamp(cast<uint>(round(t * 15.0f)), 0u, 15u);
              const UInt k_lo = max(k0, 1u) - 1u;
              const UInt k_hi = min(k0 + 1u, 15u);
              UInt bk = k_lo;
              UInt be = eval_k(k_lo, ir, ig, ib);
              const UInt e1v = eval_k(k0, ir, ig, ib);
              const Bool c1 = e1v < be;
              be = ite(c1, e1v, be);
              bk = ite(c1, k0, bk);
              const UInt e2v = eval_k(k_hi, ir, ig, ib);
              const Bool c2 = e2v < be;
              be = ite(c2, e2v, be);
              bk = ite(c2, k_hi, bk);
              err += cast<float>(be);
              return bk;
            };
            // One $for(i, 16u) loop emits eval_pixel once; idx_lo holds
            // pixels 0..7 and idx_hi pixels 8..15 via branchless shifts.
            $for(i, 16u) {
              const UInt bk = eval_pixel(i);
              const UInt ish = (i & 7u) * 4u;
              idx_lo |= ite(i < 8u, bk << ish, 0u);
              idx_hi |= ite(i >= 8u, bk << ish, 0u);
            };
            // Ensure anchor bit idx[0] < 8; 15 - k == (~k) & 15 flips all 16
            // packed nibbles with two XORs (no loop, no local array).
            Bool valid_anchor = true;
            $if((idx_lo & 8u) != 0u) {
              $if(transformed) {
                Bool swap_ok = true;
                for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                  const Int nd = -d1[ch];
                  $if((nd < d_neg_min) | (nd > d_pos_max)) { swap_ok = false; };
                }
                $if(swap_ok) {
                  for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                    q0[ch] = q1[ch];
                    d1[ch] = -d1[ch];
                  }
                  idx_lo = idx_lo ^ 0xffffffffu;
                  idx_hi = idx_hi ^ 0xffffffffu;
                } $else {
                  valid_anchor = false;
                };
              } $else {
                for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                  const Int t = q0[ch];
                  q0[ch] = d1[ch];
                  d1[ch] = t;
                }
                idx_lo = idx_lo ^ 0xffffffffu;
                idx_hi = idx_hi ^ 0xffffffffu;
              };
            };
            $if(valid_anchor & (err < best_err)) {
              best_err = err;
              ArrayUInt<3> enc0, enc1;
              for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                enc0[ch] = cast<uint>(q0[ch]);
                enc1[ch] = cast<uint>(d1[ch]);
              }
              Bc6hDslBit128 cand;
              $if(m == 0u) {
                bc6h_pack_1sub_header(
                    cand, 0x03u, 10, 10, false, enc0, enc1);
              } $elif(m == 1u) {
                bc6h_pack_1sub_header(
                    cand, 0x07u, 11, 9, true, enc0, enc1);
              } $elif(m == 2u) {
                bc6h_pack_1sub_header(
                    cand, 0x0bu, 12, 8, true, enc0, enc1);
              } $else {
                bc6h_pack_1sub_header(
                    cand, 0x0fu, 16, 4, true, enc0, enc1);
              };
              cand.write(idx_lo & 15u, 3u);
              for (std::uint32_t i = 1u; i < 16u; ++i) {
                const UInt nib =
                    (i < 8u)
                        ? ((idx_lo >> static_cast<std::uint32_t>(i * 4u)) & 15u)
                        : ((idx_hi >> static_cast<std::uint32_t>((i - 8u) * 4u)) &
                           15u);
                cand.write(nib, 4u);
              };
              best_bits = cand;
            };
          };
        };

        // ---- 2-Subset Modes 1, 2, 10 (balanced & high, screened across 32 parts) ----
        const Float gate_2sub = ite(quality >= 2u, 4.0f, 16.0f);
        $if((quality >= 1u) & (best_err > gate_2sub)) {
          // Screen all 32 partitions using luminance-extremal endpoints (as in
          // bc6_trymode_le10cs), picking top K (K=2 balanced, K=4 high).
          const Int top_k = ite(quality >= 2u, 4, 2);
          UInt top_p0 = 0u, top_p1 = 0u, top_p2 = 0u, top_p3 = 0u;
          Float top_s0 = 1e30f, top_s1 = 1e30f;
          Float top_s2 = 1e30f, top_s3 = 1e30f;
          // Screen all 32 partitions in one device loop. Both 16-pixel passes
          // are compact device $for loops reading the thread-private Shared
          // pixels and luminance (no local-memory allocas).
          $for(p, 32u) {
            const UInt pmask = part_table.read(p) & 0xffffu;
            Float lum_lo0 = 1e30f, lum_hi0 = -1e30f;
            Float lum_lo1 = 1e30f, lum_hi1 = -1e30f;
            Float3 e00 = make_float3(0.0f), e01 = make_float3(0.0f);
            Float3 e10 = make_float3(0.0f), e11 = make_float3(0.0f);
            $for(i, 16u) {
              const UInt idx = i * kBc6hBlockSize + tid;
              const Bool s0 = ((pmask >> i) & 1u) == 0u;
              const Float lv = sh_lum.read(idx);
              const Float3 px = read_px_f(i);
              const Bool lo0 = s0 & (lv < lum_lo0);
              const Bool hi0 = s0 & (lv > lum_hi0);
              const Bool lo1 = (!s0) & (lv < lum_lo1);
              const Bool hi1 = (!s0) & (lv > lum_hi1);
              lum_lo0 = ite(lo0, lv, lum_lo0);
              e00 = ite(lo0, px, e00);
              lum_hi0 = ite(hi0, lv, lum_hi0);
              e01 = ite(hi0, px, e01);
              lum_lo1 = ite(lo1, lv, lum_lo1);
              e10 = ite(lo1, px, e10);
              lum_hi1 = ite(hi1, lv, lum_hi1);
              e11 = ite(hi1, px, e11);
            };
            const Float3 sp0 = e01 - e00;
            const Float3 sp1 = e11 - e10;
            const Float len0 = max(dot(sp0, sp0), 1e-6f);
            const Float len1 = max(dot(sp1, sp1), 1e-6f);
            // Hoisted reciprocals: 16 divisions per partition -> 2.
            const Float inv_len0 = 1.0f / len0;
            const Float inv_len1 = 1.0f / len1;
            const Float3 sp0_n = sp0 * inv_len0;
            const Float3 sp1_n = sp1 * inv_len1;
            Float proxy_err = 0.0f;
            $for(i, 16u) {
              const Bool s0 = ((pmask >> i) & 1u) == 0u;
              const Float3 px = read_px_f(i);
              const Float3 e0s = ite(s0, e00, e10);
              const Float3 sps = ite(s0, sp0, sp1);
              const Float3 sps_n = ite(s0, sp0_n, sp1_n);
              const Float t = clamp(dot(px - e0s, sps_n), 0.0f, 1.0f);
              const Float3 proj = e0s + t * sps - px;
              proxy_err += dot(proj, proj);
            };
            // Branchless sorted top-4 insertion into scalar slots.
            UInt cur_p = cast<uint>(p);
            Float cur_s = proxy_err;
            auto insert_top = [&](UInt &slot_p, Float &slot_s) noexcept {
              const Bool take = cur_s < slot_s;
              const Float old_s = slot_s;
              const UInt old_p = slot_p;
              slot_s = ite(take, cur_s, old_s);
              slot_p = ite(take, cur_p, old_p);
              cur_s = ite(take, old_s, cur_s);
              cur_p = ite(take, old_p, cur_p);
            };
            insert_top(top_p0, top_s0);
            insert_top(top_p1, top_s1);
            insert_top(top_p2, top_s2);
            insert_top(top_p3, top_s3);
          };

          const int ls_iters_2sub = 1;
          // Device loop over the selected top-K partitions keeps the PCA+LS
          // refinement emitted once instead of being host-unrolled 4x.
          // Read divergent per-block winning `part` from L1 Buffer<uint>
          // instead of Constant<uint> (avoids divergent constant-cache stalls).
          $for(ti, cast<uint>(top_k)) {
            const UInt part = ite(
                ti == 0u, top_p0,
                ite(ti == 1u, top_p1,
                    ite(ti == 2u, top_p2, top_p3)));
            const UInt info = part_table.read(part);
            const UInt pmask = info & 0xffffu;
            const UInt anchor2 = info >> 16u;
            // Expand pmask into 3-bit-per-pixel XOR masks once per
            // partition: 7 - k == k ^ 7 within each packed 3-bit field.
            UInt m0_lo = 0u, m0_hi = 0u;
            for (std::uint32_t i = 0u; i < 8u; ++i) {
              const UInt bit_lo = (pmask >> i) & 1u;
              const UInt bit_hi = (pmask >> (i + 8u)) & 1u;
              const std::uint32_t sh = i * 3u;
              m0_lo |= ite(bit_lo == 0u, 7u, 0u) << sh;
              m0_hi |= ite(bit_hi == 0u, 7u, 0u) << sh;
            };
            const UInt m1_lo = 0x00ffffffu ^ m0_lo;
            const UInt m1_hi = 0x00ffffffu ^ m0_hi;
            Float3 e00 = make_float3(0.0f), e01 = make_float3(0.0f);
            Float3 e10 = make_float3(0.0f), e11 = make_float3(0.0f);
            bc6h_pca_ls_endpoints_dsl(
                sh_rg, sh_b, tid, pmask, 0u, true, 7, 2, ls_iters_2sub, e00,
                e01);
            bc6h_pca_ls_endpoints_dsl(
                sh_rg, sh_b, tid, pmask, 1u, true, 7, 2, ls_iters_2sub, e10,
                e11);

            // Anchor fixup before quantization: orient subset 0 to px[0], subset 1 to px[anchor2].
            {
              const UInt rg_a0 = sh_rg.read(tid);
              const Float3 p_a0 = make_float3(
                  cast<float>(rg_a0 & 0xffffu),
                  cast<float>(rg_a0 >> 16u),
                  cast<float>(sh_b.read(tid)));
              const Float3 d0a = p_a0 - e00;
              const Float3 d0b = p_a0 - e01;
              $if(dot(d0a, d0a) > dot(d0b, d0b)) {
                const Float3 t = e00;
                e00 = e01;
                e01 = t;
              };
              const UInt aidx = anchor2 * kBc6hBlockSize + tid;
              const UInt rg_a2 = sh_rg.read(aidx);
              const Float3 p_a2 = make_float3(
                  cast<float>(rg_a2 & 0xffffu),
                  cast<float>(rg_a2 >> 16u),
                  cast<float>(sh_b.read(aidx)));
              const Float3 d1a = p_a2 - e10;
              const Float3 d1b = p_a2 - e11;
              $if(dot(d1a, d1a) > dot(d1b, d1b)) {
                const Float3 t = e10;
                e10 = e11;
                e11 = t;
              };
            }

            ArrayInt<3> p00, p01, p10, p11;
            p00[0] = clamp(cast<int>(round(e00.x * (65535.0f / 31743.0f))), 0, 65535);
            p00[1] = clamp(cast<int>(round(e00.y * (65535.0f / 31743.0f))), 0, 65535);
            p00[2] = clamp(cast<int>(round(e00.z * (65535.0f / 31743.0f))), 0, 65535);
            p01[0] = clamp(cast<int>(round(e01.x * (65535.0f / 31743.0f))), 0, 65535);
            p01[1] = clamp(cast<int>(round(e01.y * (65535.0f / 31743.0f))), 0, 65535);
            p01[2] = clamp(cast<int>(round(e01.z * (65535.0f / 31743.0f))), 0, 65535);
            p10[0] = clamp(cast<int>(round(e10.x * (65535.0f / 31743.0f))), 0, 65535);
            p10[1] = clamp(cast<int>(round(e10.y * (65535.0f / 31743.0f))), 0, 65535);
            p10[2] = clamp(cast<int>(round(e10.z * (65535.0f / 31743.0f))), 0, 65535);
            p11[0] = clamp(cast<int>(round(e11.x * (65535.0f / 31743.0f))), 0, 65535);
            p11[1] = clamp(cast<int>(round(e11.y * (65535.0f / 31743.0f))), 0, 65535);
            p11[2] = clamp(cast<int>(round(e11.z * (65535.0f / 31743.0f))), 0, 65535);
            // Unified 2-subset mode loop: Mode 1 (10/5 transformed),
            // Mode 2 (7/6 transformed), Mode 10 (6/6 untransformed).
            $for(m, 3u) {
              const UInt mode_id = ite(m == 0u, 1u, ite(m == 1u, 2u, 10u));
              const Bool transformed = (m != 2u);
              const Int prec_base = ite(m == 0u, 10, ite(m == 1u, 7, 6));
              const Int prec_delta = ite(m == 0u, 5, 6);
              ArrayInt<3> q00, q01, q10, q11, d01, d10, d11;
              for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                q00[ch] = bc6h_quantize_uf16_dsl(p00[ch], prec_base);
                q01[ch] = bc6h_quantize_uf16_dsl(p01[ch], prec_base);
                q10[ch] = bc6h_quantize_uf16_dsl(p10[ch], prec_base);
                q11[ch] = bc6h_quantize_uf16_dsl(p11[ch], prec_base);
              }
              const Int d_pos_max = (1 << (prec_delta - 1)) - 1;
              const Int d_neg_min = -(1 << (prec_delta - 1));
              auto check_deltas = [&]() noexcept -> Bool {
                Bool ok = true;
                for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                  d01[ch] = ite(transformed, q01[ch] - q00[ch], q01[ch]);
                  d10[ch] = ite(transformed, q10[ch] - q00[ch], q10[ch]);
                  d11[ch] = ite(transformed, q11[ch] - q00[ch], q11[ch]);
                  $if(transformed &
                      ((d01[ch] < d_neg_min) | (d01[ch] > d_pos_max) |
                       (d10[ch] < d_neg_min) | (d10[ch] > d_pos_max) |
                       (d11[ch] < d_neg_min) | (d11[ch] > d_pos_max))) {
                    ok = false;
                  };
                };
                return ok;
              };
              const Bool bad = !check_deltas();
              $if(!bad) {
                ArrayInt<3> u00, u01, u10, u11;
                for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                  u00[ch] = bc6h_unquantize_uf16_dsl(q00[ch], prec_base);
                  u01[ch] = bc6h_unquantize_uf16_dsl(q01[ch], prec_base);
                  u10[ch] = bc6h_unquantize_uf16_dsl(q10[ch], prec_base);
                  u11[ch] = bc6h_unquantize_uf16_dsl(q11[ch], prec_base);
                }
                const Float3 s0_start = make_float3(
                    cast<float>((u00[0] * 31) >> 6),
                    cast<float>((u00[1] * 31) >> 6),
                    cast<float>((u00[2] * 31) >> 6));
                const Float3 s0_end = make_float3(
                    cast<float>((u01[0] * 31) >> 6),
                    cast<float>((u01[1] * 31) >> 6),
                    cast<float>((u01[2] * 31) >> 6));
                const Float3 seg0 = s0_end - s0_start;
                const Float inv0 = 1.0f / max(dot(seg0, seg0), 1e-6f);
                const Float3 s1_start = make_float3(
                    cast<float>((u10[0] * 31) >> 6),
                    cast<float>((u10[1] * 31) >> 6),
                    cast<float>((u10[2] * 31) >> 6));
                const Float3 s1_end = make_float3(
                    cast<float>((u11[0] * 31) >> 6),
                    cast<float>((u11[1] * 31) >> 6),
                    cast<float>((u11[2] * 31) >> 6));
                const Float3 seg1 = s1_end - s1_start;
                const Float inv1 = 1.0f / max(dot(seg1, seg1), 1e-6f);
                UInt idx_lo = 0u, idx_hi = 0u;
                Float err = 0.0f;
                auto eval_pixel = [&](UInt i) noexcept -> UInt {
                  const Bool s0 = ((pmask >> i) & 1u) == 0u;
                  UInt u0 = 0u, u1 = 0u, u2 = 0u;
                  read_px_u(i, u0, u1, u2);
                  const Int ir = cast<int>(u0);
                  const Int ig = cast<int>(u1);
                  const Int ib = cast<int>(u2);
                  const Float3 px = make_float3(
                      cast<float>(ir), cast<float>(ig), cast<float>(ib));
                  const Float3 p_start = ite(s0, s0_start, s1_start);
                  const Float3 seg = ite(s0, seg0, seg1);
                  const Float invs = ite(s0, inv0, inv1);
                  const Float t =
                      clamp(dot(px - p_start, seg) * invs, 0.0f, 1.0f);
                  const UInt k0 = clamp(cast<uint>(round(t * 7.0f)), 0u, 7u);
                  const UInt k_lo = max(k0, 1u) - 1u;
                  const UInt k_hi = min(k0 + 1u, 7u);
                  const Int a0r = ite(s0, u00[0], u10[0]);
                  const Int a0g = ite(s0, u00[1], u10[1]);
                  const Int a0b = ite(s0, u00[2], u10[2]);
                  const Int a1r = ite(s0, u01[0], u11[0]);
                  const Int a1g = ite(s0, u01[1], u11[1]);
                  const Int a1b = ite(s0, u01[2], u11[2]);
                  auto eval_k = [&](UInt k) noexcept -> UInt {
                    const Int wi = cast<int>(bc6h_weight3_dsl(k));
                    const Int wr = 64 - wi;
                    const Int pr =
                        (((a0r * wr + a1r * wi + 32) >> 6) * 31) >> 6;
                    const Int pg =
                        (((a0g * wr + a1g * wi + 32) >> 6) * 31) >> 6;
                    const Int pb =
                        (((a0b * wr + a1b * wi + 32) >> 6) * 31) >> 6;
                    const Int dr = pr - ir;
                    const Int dg = pg - ig;
                    const Int db = pb - ib;
                    return cast<uint>(dr * dr) + cast<uint>(dg * dg) +
                           cast<uint>(db * db);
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
                  err += cast<float>(be);
                  return bk;
                };
                // One $for(i, 16u) loop emits eval_pixel once; idx_lo holds
                // pixels 0..7 and idx_hi pixels 8..15 via branchless shifts.
                $for(i, 16u) {
                  const UInt bk = eval_pixel(i);
                  const UInt ish = (i & 7u) * 3u;
                  idx_lo |= ite(i < 8u, bk << ish, 0u);
                  idx_hi |= ite(i >= 8u, bk << ish, 0u);
                };

                Bool anchor_ok = true;
                $if((idx_lo & 7u) >= 4u) {
                  for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                    const Int t = q00[ch];
                    q00[ch] = q01[ch];
                    q01[ch] = t;
                  }
                  idx_lo = idx_lo ^ m0_lo;
                  idx_hi = idx_hi ^ m0_hi;
                };
                const UInt anchor_idx = ite(
                    anchor2 == 2u, (idx_lo >> 6u) & 7u,
                    ite(anchor2 == 8u, idx_hi & 7u,
                        (idx_hi >> 21u) & 7u));
                $if(anchor_idx >= 4u) {
                  for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                    const Int t = q10[ch];
                    q10[ch] = q11[ch];
                    q11[ch] = t;
                  }
                  idx_lo = idx_lo ^ m1_lo;
                  idx_hi = idx_hi ^ m1_hi;
                };
                anchor_ok = check_deltas();
                $if(anchor_ok & (err < best_err)) {
                  best_err = err;
                  ArrayUInt<3> enc00, enc01, enc10, enc11;
                  for (std::uint32_t ch = 0u; ch < 3u; ++ch) {
                    enc00[ch] = cast<uint>(q00[ch]);
                    enc01[ch] = cast<uint>(d01[ch]);
                    enc10[ch] = cast<uint>(d10[ch]);
                    enc11[ch] = cast<uint>(d11[ch]);
                  }
                  Bc6hDslBit128 cand;
                  bc6h_pack_2sub_header(
                      cand, mode_id, part, enc00, enc01, enc10, enc11);
                  for (std::uint32_t i = 0u; i < 16u; ++i) {
                    const UInt v =
                        (i < 8u)
                            ? ((idx_lo >>
                                static_cast<std::uint32_t>(i * 3u)) &
                               7u)
                            : ((idx_hi >>
                                static_cast<std::uint32_t>((i - 8u) * 3u)) &
                               7u);
                    if (i == 0u) {
                      cand.write(v, 2u);
                    } else {
                      cand.write(
                          v,
                          ite(anchor2 == static_cast<std::uint32_t>(i), 2u,
                              3u));
                    }
                  };
                  best_bits = cand;
                };
              };
            };
          };
        };
        out_blocks.write(
            gid * 16u,
            make_uint4(best_bits.w0, best_bits.w1, best_bits.w2,
                       best_bits.w3));
      },
      make_cost_model_option(device, "vt_gpu_bc6h"));
}

} // namespace psycles::luisa_backend::detail
