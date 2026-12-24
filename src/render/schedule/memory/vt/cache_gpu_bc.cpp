#include "cache_gpu_bc.h"

#include "cache_prepack.h"

#include <psycles/core/parallel.h>
#include <psycles/platform/cost_model.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include <luisa/backends/ext/tex_compress_ext.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>

namespace psycles::render::detail {
namespace {

using namespace luisa;
using namespace luisa::compute;

inline constexpr std::uint32_t kMaxGpuBcBatchTiles = 256u;
inline constexpr std::uint32_t kMaxExtStripHeight = 16384u;
// Register-heavy BC1/3/5 kernels start at 128 threads/block (swept in Round 3).
inline constexpr luisa::uint kBcLdrHeavyBlockSize = 128u;
inline constexpr luisa::uint kBc4BlockSize = 128u;

[[nodiscard]] std::uint32_t next_pow2_u32(std::uint32_t v) noexcept {
  std::uint32_t p = 1u;
  while (p < v && p < kMaxGpuBcBatchTiles) {
    p <<= 1u;
  }
  return p;
}

[[nodiscard]] double elapsed_ms_since(
    std::chrono::steady_clock::time_point t0) noexcept {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

void compute_block_origin_dsl(
    UInt P,
    UInt gid,
    UInt &tile_base,
    UInt &base_x,
    UInt &base_y) noexcept {
  // P is a power of two >= 4, so bx_count = P / 4 is a power of two >= 1.
  // Exact shift/mask block-origin math replaces two 32-bit integer divisions.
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

// Exact unsigned reciprocal multiplies for bounded non-negative dividends in
// [0, 255] endpoint palettes; bit-identical to signed `/ 7`, `/ 5`, `/ 3`,
// `/ 255` over their full input domains without emitting integer division.
[[nodiscard]] UInt bc_div7_exact(UInt n) noexcept { return (n * 4682u) >> 15u; }
[[nodiscard]] UInt bc_div5_exact(UInt n) noexcept { return (n * 1639u) >> 13u; }
[[nodiscard]] UInt bc_div3_exact(UInt n) noexcept { return (n * 683u) >> 11u; }
[[nodiscard]] UInt bc_div255_exact(UInt n) noexcept {
  return (n * 32897u) >> 23u;
}
// Compile-time verification over every dividend reachable from the BC1/BC4
// encoders (palette interpolation and 5/6-bit quantization).
[[nodiscard]] consteval bool bc_div_formulas_exact() noexcept {
  for (std::uint32_t n = 0u; n <= 16192u; ++n) {
    if (n <= 1788u && ((n * 4682u) >> 15u) != n / 7u) { return false; }
    if (n <= 766u && ((n * 683u) >> 11u) != n / 3u) { return false; }
    if (n <= 1277u && ((n * 1639u) >> 13u) != n / 5u) { return false; }
    if (((n * 32897u) >> 23u) != n / 255u) { return false; }
  }
  return true;
}
static_assert(bc_div_formulas_exact());

// Encodes 16 single-channel texels in [0, 255] packed at bit offset `shift`
// inside thread-private shared storage `sh_rgba[i * stride + tid]` as an
// 8-byte BC4 block (UInt2). Device-side `$for` loops keep register pressure low
// for high occupancy while keeping local-memory allocas at 0 B.
[[nodiscard]] UInt2 encode_bc4_channel_dsl(
    const Shared<luisa::uint> &sh_rgba,
    const UInt &tid,
    luisa::uint stride,
    luisa::uint shift) noexcept {
  auto load_val = [&](const UInt &i) noexcept -> Int {
    const UInt packed = sh_rgba[i * stride + tid];
    return cast<int>(shift == 0u ? (packed & 0xffu) : ((packed >> shift) & 0xffu));
  };
  Int min_v = 255;
  Int max_v = 0;
  $for(i, 16u) {
    const Int v = load_val(i);
    min_v = min(min_v, v);
    max_v = max(max_v, v);
  };

  UInt2 result = make_uint2(0u, 0u);
  $if(min_v == max_v) {
    const UInt c = cast<uint>(min_v);
    result = make_uint2(c | (c << 8u), 0u);
  } $else {
    auto pack_idx = [](UInt &lo16, UInt &hi32, const UInt &i,
                       const UInt &k) noexcept {
      // `i` is warp-uniform across the 16-pixel loop, so these branches have
      // zero intra-warp divergence.
      $if(i < 5u) {
        lo16 |= k << (i * 3u);
      } $elif(i == 5u) {
        lo16 |= (k & 1u) << 15u;
        hi32 |= k >> 1u;
      } $else {
        hi32 |= k << (i * 3u - 16u);
      };
    };

    // Mode A: 8 interpolated values (a0 > a1).
    Int best_a0 = max_v;
    Int best_a1 = min_v;
    const UInt ua0 = cast<uint>(best_a0);
    const UInt ua1 = cast<uint>(best_a1);
    const Int pa0 = best_a0;
    const Int pa1 = best_a1;
    const Int pa2 = cast<int>(bc_div7_exact(6u * ua0 + 1u * ua1 + 3u));
    const Int pa3 = cast<int>(bc_div7_exact(5u * ua0 + 2u * ua1 + 3u));
    const Int pa4 = cast<int>(bc_div7_exact(4u * ua0 + 3u * ua1 + 3u));
    const Int pa5 = cast<int>(bc_div7_exact(3u * ua0 + 4u * ua1 + 3u));
    const Int pa6 = cast<int>(bc_div7_exact(2u * ua0 + 5u * ua1 + 3u));
    const Int pa7 = cast<int>(bc_div7_exact(1u * ua0 + 6u * ua1 + 3u));

    auto best_of_8 = [](const Int &v,
                        const Int &p0, const Int &p1, const Int &p2, const Int &p3,
                        const Int &p4, const Int &p5, const Int &p6, const Int &p7,
                        UInt &bk, Int &be) noexcept {
      auto test = [&](const Int &p, std::uint32_t k) noexcept {
        const Int d = p - v;
        const Int e = d * d;
        const Bool closer = e < be;
        be = ite(closer, e, be);
        bk = ite(closer, k, bk);
      };
      const Int d0 = p0 - v;
      be = d0 * d0;
      bk = 0u;
      test(p1, 1u);
      test(p2, 2u);
      test(p3, 3u);
      test(p4, 4u);
      test(p5, 5u);
      test(p6, 6u);
      test(p7, 7u);
    };

    UInt best_lo16 = 0u, best_hi32 = 0u;
    UInt best_sse = 0u;
    $for(i, 16u) {
      const Int v = load_val(i);
      UInt bk = 0u;
      Int be = 0;
      best_of_8(v, pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7, bk, be);
      pack_idx(best_lo16, best_hi32, i, bk);
      best_sse += cast<uint>(be);
    };

    // Mode B: 6 interpolated values + exact {0, 255} (b0 <= b1) for cutouts.
    $if((min_v == 0) | (max_v == 255)) {
      Int in_min = 255;
      Int in_max = 0;
      $for(i, 16u) {
        const Int v = load_val(i);
        const Bool inside = (v > 0) & (v < 255);
        in_min = ite(inside, min(in_min, v), in_min);
        in_max = ite(inside, max(in_max, v), in_max);
      };
      $if(in_min <= in_max) {
        const Int b0 = in_min;
        const Int b1 = in_max;
        const UInt ub0 = cast<uint>(b0);
        const UInt ub1 = cast<uint>(b1);
        const Int pb2 = cast<int>(bc_div5_exact(4u * ub0 + 1u * ub1 + 2u));
        const Int pb3 = cast<int>(bc_div5_exact(3u * ub0 + 2u * ub1 + 2u));
        const Int pb4 = cast<int>(bc_div5_exact(2u * ub0 + 3u * ub1 + 2u));
        const Int pb5 = cast<int>(bc_div5_exact(1u * ub0 + 4u * ub1 + 2u));
        UInt lo_b = 0u, hi_b = 0u;
        UInt sse_b = 0u;
        $for(i, 16u) {
          const Int v = load_val(i);
          UInt bk = 0u;
          Int be = 0;
          best_of_8(v, b0, b1, pb2, pb3, pb4, pb5, Int(0), Int(255), bk, be);
          pack_idx(lo_b, hi_b, i, bk);
          sse_b += cast<uint>(be);
        };
        $if(sse_b < best_sse) {
          best_sse = sse_b;
          best_a0 = b0;
          best_a1 = b1;
          best_lo16 = lo_b;
          best_hi32 = hi_b;
        };
      };
    };

    const UInt a0 = cast<uint>(best_a0);
    const UInt a1 = cast<uint>(best_a1);
    result = make_uint2(a0 | (a1 << 8u) | ((best_lo16 & 0xffffu) << 16u),
                        best_hi32);
  };
  return result;
}

// Encodes 16 RGB texels packed in `sh_rgba[i * stride + tid]` as an 8-byte
// opaque 4-color BC1 block. Thread-private shared pixel staging plus `$for`
// loops eliminates register pressure and keeps local-memory allocas at 0 B.
[[nodiscard]] UInt2 encode_bc1_rgb_dsl(
    const Shared<luisa::uint> &sh_rgba,
    const UInt &tid,
    luisa::uint stride) noexcept {
  auto load_rgb_f = [&](const UInt &i) noexcept -> Float3 {
    const UInt packed = sh_rgba[i * stride + tid];
    return make_float3(cast<float>(packed & 0xffu),
                       cast<float>((packed >> 8u) & 0xffu),
                       cast<float>((packed >> 16u) & 0xffu));
  };

  Int min_r = 255, max_r = 0;
  Int min_g = 255, max_g = 0;
  Int min_b = 255, max_b = 0;
  Float3 mean = make_float3(0.0f);
  $for(i, 16u) {
    const UInt packed = sh_rgba[i * stride + tid];
    const Int r = cast<int>(packed & 0xffu);
    const Int g = cast<int>((packed >> 8u) & 0xffu);
    const Int b = cast<int>((packed >> 16u) & 0xffu);
    min_r = min(min_r, r); max_r = max(max_r, r);
    min_g = min(min_g, g); max_g = max(max_g, g);
    min_b = min(min_b, b); max_b = max(max_b, b);
    mean += make_float3(cast<float>(r), cast<float>(g), cast<float>(b));
  };
  mean *= (1.0f / 16.0f);

  auto to_rgb565 = [](Int r, Int g, Int b) noexcept -> UInt {
    const UInt r5 = min(bc_div255_exact(cast<uint>(clamp(r, 0, 255)) * 31u + 127u), 31u);
    const UInt g6 = min(bc_div255_exact(cast<uint>(clamp(g, 0, 255)) * 63u + 127u), 63u);
    const UInt b5 = min(bc_div255_exact(cast<uint>(clamp(b, 0, 255)) * 31u + 127u), 31u);
    return (r5 << 11u) | (g6 << 5u) | b5;
  };
  auto unpack_rgb565_r = [](UInt c) noexcept -> Int {
    const Int v = cast<int>((c >> 11u) & 0x1fu);
    return (v << 3) | (v >> 2);
  };
  auto unpack_rgb565_g = [](UInt c) noexcept -> Int {
    const Int v = cast<int>((c >> 5u) & 0x3fu);
    return (v << 2) | (v >> 4);
  };
  auto unpack_rgb565_b = [](UInt c) noexcept -> Int {
    const Int v = cast<int>(c & 0x1fu);
    return (v << 3) | (v >> 2);
  };

  UInt2 out = make_uint2(0u, 0u);
  $if((min_r == max_r) & (min_g == max_g) & (min_b == max_b)) {
    const UInt c = to_rgb565(min_r, min_g, min_b);
    out = make_uint2(c | (c << 16u), 0u);
  } $else {
    Float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f;
    Float c11 = 0.0f, c12 = 0.0f, c22 = 0.0f;
    $for(i, 16u) {
      const Float3 d = load_rgb_f(i) - mean;
      c00 += d.x * d.x;
      c01 += d.x * d.y;
      c02 += d.x * d.z;
      c11 += d.y * d.y;
      c12 += d.y * d.z;
      c22 += d.z * d.z;
    };
    Float3 axis = make_float3(cast<float>(max_r - min_r),
                              cast<float>(max_g - min_g),
                              cast<float>(max_b - min_b));
    Float3 e0 = mean;
    Float3 e1 = mean;
    const Float norm2 = dot(axis, axis);
    $if(norm2 > 1e-6f) {
      axis *= rsqrt(norm2);
      $for(it, 4u) {
        const Float3 nxt = make_float3(
            c00 * axis.x + c01 * axis.y + c02 * axis.z,
            c01 * axis.x + c11 * axis.y + c12 * axis.z,
            c02 * axis.x + c12 * axis.y + c22 * axis.z);
        const Float n2 = dot(nxt, nxt);
        $if(n2 > 1e-8f) { axis = nxt * rsqrt(n2); };
      };
      Float tmin = 1e30f;
      Float tmax = -1e30f;
      $for(i, 16u) {
        const Float p = dot(load_rgb_f(i) - mean, axis);
        tmin = min(tmin, p);
        tmax = max(tmax, p);
      };
      e0 = clamp(mean + tmin * axis, 0.0f, 255.0f);
      e1 = clamp(mean + tmax * axis, 0.0f, 255.0f);
    };

    // 2x 2-bit least-squares refinement matching BC1 4-color weights {0, 1/3, 2/3, 1}.
    $for(it, 2u) {
      const Float3 diff = e1 - e0;
      const Float len2 = dot(diff, diff);
      $if(len2 > 1e-6f) {
        const Float inv_l2 = 1.0f / len2;
        Float a2 = 0.0f, ab = 0.0f, b2 = 0.0f;
        Float3 rhs0 = make_float3(0.0f);
        Float3 rhs1 = make_float3(0.0f);
        $for(i, 16u) {
          const Float3 px = load_rgb_f(i);
          const Float t = clamp(dot(px - e0, diff) * inv_l2, 0.0f, 1.0f);
          const Int k = clamp(cast<int>(round(t * 3.0f)), 0, 3);
          const Float b = cast<float>(k) * (1.0f / 3.0f);
          const Float a = 1.0f - b;
          a2 += a * a;
          ab += a * b;
          b2 += b * b;
          rhs0 += a * px;
          rhs1 += b * px;
        };
        const Float det = a2 * b2 - ab * ab;
        $if(det > 1e-6f) {
          const Float inv_d = 1.0f / det;
          e0 = clamp((b2 * rhs0 - ab * rhs1) * inv_d, 0.0f, 255.0f);
          e1 = clamp((-ab * rhs0 + a2 * rhs1) * inv_d, 0.0f, 255.0f);
        };
      };
    };

    UInt c0 = to_rgb565(cast<int>(round(e0.x)), cast<int>(round(e0.y)),
                        cast<int>(round(e0.z)));
    UInt c1 = to_rgb565(cast<int>(round(e1.x)), cast<int>(round(e1.y)),
                        cast<int>(round(e1.z)));
    $if(c0 < c1) {
      const UInt t = c0;
      c0 = c1;
      c1 = t;
    };
    $if(c0 == c1) {
      out = make_uint2(c0 | (c0 << 16u), 0u);
    } $else {
      const Int pr0 = unpack_rgb565_r(c0);
      const Int pg0 = unpack_rgb565_g(c0);
      const Int pb0 = unpack_rgb565_b(c0);
      const Int pr1 = unpack_rgb565_r(c1);
      const Int pg1 = unpack_rgb565_g(c1);
      const Int pb1 = unpack_rgb565_b(c1);
      const Int pr2 = cast<int>(bc_div3_exact(2u * cast<uint>(pr0) + cast<uint>(pr1) + 1u));
      const Int pg2 = cast<int>(bc_div3_exact(2u * cast<uint>(pg0) + cast<uint>(pg1) + 1u));
      const Int pb2 = cast<int>(bc_div3_exact(2u * cast<uint>(pb0) + cast<uint>(pb1) + 1u));
      const Int pr3 = cast<int>(bc_div3_exact(cast<uint>(pr0) + 2u * cast<uint>(pr1) + 1u));
      const Int pg3 = cast<int>(bc_div3_exact(cast<uint>(pg0) + 2u * cast<uint>(pg1) + 1u));
      const Int pb3 = cast<int>(bc_div3_exact(cast<uint>(pb0) + 2u * cast<uint>(pb1) + 1u));

      UInt indices = 0u;
      $for(i, 16u) {
        const UInt packed = sh_rgba[i * stride + tid];
        const Int r = cast<int>(packed & 0xffu);
        const Int g = cast<int>((packed >> 8u) & 0xffu);
        const Int b = cast<int>((packed >> 16u) & 0xffu);
        const Int dr0 = pr0 - r, dg0 = pg0 - g, db0 = pb0 - b;
        Int be = dr0 * dr0 + dg0 * dg0 + db0 * db0;
        UInt bk = 0u;
        auto test4 = [&](const Int &prk, const Int &pgk, const Int &pbk,
                         std::uint32_t k) noexcept {
          const Int dr = prk - r, dg = pgk - g, db = pbk - b;
          const Int e = dr * dr + dg * dg + db * db;
          const Bool closer = e < be;
          be = ite(closer, e, be);
          bk = ite(closer, k, bk);
        };
        test4(pr1, pg1, pb1, 1u);
        test4(pr2, pg2, pb2, 2u);
        test4(pr3, pg3, pb3, 3u);
        indices |= bk << (i * 2u);
      };
      out = make_uint2(c0 | (c1 << 16u), indices);
    };
  };
  return out;
}

void stage_block_rgba_dsl(
    const ByteBufferVar &in_tiles,
    Shared<luisa::uint> &sh_rgba,
    const UInt &tid,
    luisa::uint stride,
    const UInt &P,
    const UInt &tile_base,
    const UInt &base_x,
    const UInt &base_y) noexcept {
  $for(py, 4u) {
    // P and base_x are multiples of 4, so `row` is a multiple of 4 and
    // `row * 4u` is a 16-byte-aligned byte offset for one 128-bit load.
    const UInt row = tile_base + (base_y + py) * P + base_x;
    const auto row_px = in_tiles.read<luisa::uint4>(row * 4u);
    const UInt dst = (py << 2u) * stride + tid;
    sh_rgba[dst + 0u * stride] = row_px.x;
    sh_rgba[dst + 1u * stride] = row_px.y;
    sh_rgba[dst + 2u * stride] = row_px.z;
    sh_rgba[dst + 3u * stride] = row_px.w;
  };
}

} // namespace

VtGpuBcCompressor::VtGpuBcCompressor(Device &device) noexcept
    : _device{device},
      _mode{VtGpuBcMode::auto_select},
      _quality{VirtualTextureCompressionQuality::balanced} {
  init_backend();
}

VtGpuBcCompressor::VtGpuBcCompressor(
    Device &device,
    VirtualTextureCompressionQuality quality_override) noexcept
    : _device{device},
      _mode{VtGpuBcMode::auto_select},
      _quality{quality_override} {
  init_backend();
}

VtGpuBcCompressor::VtGpuBcCompressor(
    Device &device,
    VtGpuBcMode mode_override,
    VirtualTextureCompressionQuality quality_override) noexcept
    : _device{device}, _mode{mode_override}, _quality{quality_override} {
  init_backend();
}

void VtGpuBcCompressor::init_backend() noexcept {
  if (_mode == VtGpuBcMode::off) {
    _backend = Backend::none;
    _min_batch_tiles = UINT32_MAX;
    return;
  }
  if (_mode == VtGpuBcMode::force_ext) {
    _tex_compress_ext = _device.extension<TexCompressExt>();
    if (_tex_compress_ext != nullptr) {
      _backend = Backend::tex_compress_ext;
      _min_batch_tiles = 1u;
      return;
    }
    _backend = Backend::none;
    _min_batch_tiles = UINT32_MAX;
    return;
  }
  _backend = Backend::dsl;
  _min_batch_tiles = 1u;
}

const char *VtGpuBcCompressor::backend_name() const noexcept {
  switch (_backend) {
    case Backend::tex_compress_ext:
      return "tex_compress_ext";
    case Backend::dsl:
      return "dsl";
    case Backend::none:
    default:
      return "off";
  }
}

std::uint64_t VtGpuBcCompressor::tiles_encoded() const noexcept {
  std::lock_guard lock{_mutex};
  return _tiles_encoded;
}

double VtGpuBcCompressor::encode_ms() const noexcept {
  std::lock_guard lock{_mutex};
  return _encode_ms;
}

double VtGpuBcCompressor::gpu_kernel_ms() const noexcept {
  std::lock_guard lock{_mutex};
  return _gpu_kernel_ms;
}

double VtGpuBcCompressor::last_gpu_kernel_ms() const noexcept {
  std::lock_guard lock{_mutex};
  return _last_gpu_kernel_ms;
}

void VtGpuBcCompressor::reset_stats() noexcept {
  std::lock_guard lock{_mutex};
  _tiles_encoded = 0ull;
  _encode_ms = 0.0;
  _gpu_kernel_ms = 0.0;
  _last_gpu_kernel_ms = 0.0;
}

void VtGpuBcCompressor::warmup(std::span<const VtTileFormat> formats) noexcept {
  if (_backend == Backend::none || formats.empty()) {
    return;
  }
  std::lock_guard lock{_mutex};
  bool checked_ext = false;
  for (const VtTileFormat fmt : formats) {
    if (!supports_format(fmt)) {
      continue;
    }
    if (_backend == Backend::tex_compress_ext &&
        (fmt == VtTileFormat::bc7 || fmt == VtTileFormat::bc6h)) {
      if (!checked_ext && _tex_compress_ext != nullptr) {
        static_cast<void>(_tex_compress_ext->check_builtin_shader());
        checked_ext = true;
      }
      continue;
    }
    ensure_stream_locked();
    ensure_shader_locked(fmt);
  }
}

void VtGpuBcCompressor::warmup(bool need_bc7, bool need_bc6h) noexcept {
  std::array<VtTileFormat, 2u> fmts{};
  std::size_t count = 0u;
  if (need_bc7) {
    fmts[count++] = VtTileFormat::bc7;
  }
  if (need_bc6h) {
    fmts[count++] = VtTileFormat::bc6h;
  }
  warmup(std::span<const VtTileFormat>{fmts.data(), count});
}

void VtGpuBcCompressor::ensure_stream_locked() {
  if (!_compute_stream) {
    _compute_stream = _device.create_stream(StreamTag::COMPUTE);
  }
}

void VtGpuBcCompressor::ensure_shader_locked(VtTileFormat fmt) {
  switch (fmt) {
    case VtTileFormat::bc1:
      ensure_bc1_shader_locked();
      break;
    case VtTileFormat::bc3:
      ensure_bc3_shader_locked();
      break;
    case VtTileFormat::bc4:
      ensure_bc4_shader_locked();
      break;
    case VtTileFormat::bc5:
      ensure_bc5_shader_locked();
      break;
    case VtTileFormat::bc6h:
      ensure_bc6h_shader_locked();
      break;
    case VtTileFormat::bc7:
      ensure_bc7_shader_locked();
      break;
    default:
      break;
  }
}

void VtGpuBcCompressor::ensure_bc1_shader_locked() {
  if (_has_bc1_shader) {
    return;
  }
  _bc1_shader = _device.compile<1>(
      [](ByteBufferVar in_tiles, ByteBufferVar out_blocks,
         UInt P, UInt total_blocks, UInt /*quality*/) noexcept {
        set_block_size(kBcLdrHeavyBlockSize, 1u, 1u);
        Shared<luisa::uint> sh_rgba{16u * kBcLdrHeavyBlockSize};
        const UInt gid = dispatch_x();
        $if(gid >= total_blocks) { $return(); };
        const UInt tid = thread_x();
        UInt tile_base = 0u, base_x = 0u, base_y = 0u;
        compute_block_origin_dsl(P, gid, tile_base, base_x, base_y);
        stage_block_rgba_dsl(in_tiles, sh_rgba, tid, kBcLdrHeavyBlockSize, P,
                             tile_base, base_x, base_y);
        const UInt2 blk =
            encode_bc1_rgb_dsl(sh_rgba, tid, kBcLdrHeavyBlockSize);
        out_blocks.write(gid * 8u, make_uint2(blk.x, blk.y));
      },
      platform::make_cost_model_option(_device, "vt_gpu_bc1"));
  _has_bc1_shader = true;
}

void VtGpuBcCompressor::ensure_bc3_shader_locked() {
  if (_has_bc3_shader) {
    return;
  }
  _bc3_shader = _device.compile<1>(
      [](ByteBufferVar in_tiles, ByteBufferVar out_blocks,
         UInt P, UInt total_blocks, UInt /*quality*/) noexcept {
        set_block_size(kBcLdrHeavyBlockSize, 1u, 1u);
        Shared<luisa::uint> sh_rgba{16u * kBcLdrHeavyBlockSize};
        const UInt gid = dispatch_x();
        $if(gid >= total_blocks) { $return(); };
        const UInt tid = thread_x();
        UInt tile_base = 0u, base_x = 0u, base_y = 0u;
        compute_block_origin_dsl(P, gid, tile_base, base_x, base_y);
        stage_block_rgba_dsl(in_tiles, sh_rgba, tid, kBcLdrHeavyBlockSize, P,
                             tile_base, base_x, base_y);
        const UInt2 a_blk =
            encode_bc4_channel_dsl(sh_rgba, tid, kBcLdrHeavyBlockSize, 24u);
        const UInt2 rgb_blk =
            encode_bc1_rgb_dsl(sh_rgba, tid, kBcLdrHeavyBlockSize);
        out_blocks.write(
            gid * 16u,
            make_uint4(a_blk.x, a_blk.y, rgb_blk.x, rgb_blk.y));
      },
      platform::make_cost_model_option(_device, "vt_gpu_bc3"));
  _has_bc3_shader = true;
}

void VtGpuBcCompressor::ensure_bc4_shader_locked() {
  if (_has_bc4_shader) {
    return;
  }
  _bc4_shader = _device.compile<1>(
      [](ByteBufferVar in_tiles, ByteBufferVar out_blocks,
         UInt P, UInt total_blocks, UInt /*quality*/) noexcept {
        set_block_size(kBc4BlockSize, 1u, 1u);
        Shared<luisa::uint> sh_rgba{16u * kBc4BlockSize};
        const UInt gid = dispatch_x();
        $if(gid >= total_blocks) { $return(); };
        const UInt tid = thread_x();
        UInt tile_base = 0u, base_x = 0u, base_y = 0u;
        compute_block_origin_dsl(P, gid, tile_base, base_x, base_y);
        stage_block_rgba_dsl(in_tiles, sh_rgba, tid, kBc4BlockSize, P,
                             tile_base, base_x, base_y);
        const UInt2 blk =
            encode_bc4_channel_dsl(sh_rgba, tid, kBc4BlockSize, 0u);
        out_blocks.write(gid * 8u, make_uint2(blk.x, blk.y));
      },
      platform::make_cost_model_option(_device, "vt_gpu_bc4"));
  _has_bc4_shader = true;
}

void VtGpuBcCompressor::ensure_bc5_shader_locked() {
  if (_has_bc5_shader) {
    return;
  }
  _bc5_shader = _device.compile<1>(
      [](ByteBufferVar in_tiles, ByteBufferVar out_blocks,
         UInt P, UInt total_blocks, UInt /*quality*/) noexcept {
        set_block_size(kBcLdrHeavyBlockSize, 1u, 1u);
        Shared<luisa::uint> sh_rgba{16u * kBcLdrHeavyBlockSize};
        const UInt gid = dispatch_x();
        $if(gid >= total_blocks) { $return(); };
        const UInt tid = thread_x();
        UInt tile_base = 0u, base_x = 0u, base_y = 0u;
        compute_block_origin_dsl(P, gid, tile_base, base_x, base_y);
        // Normal maps are swizzled by Cycles / vt_encode_bc5_tile into R (ch0)
        // and A (ch3).
        stage_block_rgba_dsl(in_tiles, sh_rgba, tid, kBcLdrHeavyBlockSize, P,
                             tile_base, base_x, base_y);
        const UInt2 blk0 =
            encode_bc4_channel_dsl(sh_rgba, tid, kBcLdrHeavyBlockSize, 0u);
        const UInt2 blk1 =
            encode_bc4_channel_dsl(sh_rgba, tid, kBcLdrHeavyBlockSize, 24u);
        out_blocks.write(
            gid * 16u,
            make_uint4(blk0.x, blk0.y, blk1.x, blk1.y));
      },
      platform::make_cost_model_option(_device, "vt_gpu_bc5"));
  _has_bc5_shader = true;
}

void VtGpuBcCompressor::ensure_bc7_shader_locked() {
  if (_has_bc7_shader) {
    return;
  }
  if (!_bc7_partition_table) {
    ensure_stream_locked();
    const auto table = vt_gpu_bc7_partition_table_host();
    _bc7_partition_table = _device.create_buffer<luisa::uint>(table.size());
    _compute_stream << _bc7_partition_table.copy_from(luisa::span{table})
                    << synchronize();
  }
  _bc7_shader = compile_vt_gpu_bc7_shader(_device);
  _has_bc7_shader = true;
}

void VtGpuBcCompressor::ensure_bc6h_shader_locked() {
  if (_has_bc6h_shader) {
    return;
  }
  if (!_bc6h_partition_table) {
    ensure_stream_locked();
    const auto table = vt_gpu_bc6h_partition_table_host();
    _bc6h_partition_table = _device.create_buffer<luisa::uint>(table.size());
    _compute_stream << _bc6h_partition_table.copy_from(luisa::span{table})
                    << synchronize();
  }
  _bc6h_shader = compile_vt_gpu_bc6h_shader(_device);
  _has_bc6h_shader = true;
}

VtGpuBcCompressor::ExtBucket *VtGpuBcCompressor::acquire_ext_bucket_locked(
    std::uint32_t tile_size,
    std::uint32_t tile_count,
    bool is_bc6h) {
  const std::uint32_t max_tiles =
      std::max<std::uint32_t>(1u, kMaxExtStripHeight / tile_size);
  const std::uint32_t bucket = std::min(next_pow2_u32(tile_count), max_tiles);
  for (auto &b : _ext_buckets) {
    if (b.tile_size == tile_size && b.bucket_tiles == bucket &&
        b.is_bc6h == is_bc6h) {
      return &b;
    }
  }
  const std::uint32_t blocks_per_tile = (tile_size >> 2u) * (tile_size >> 2u);
  ExtBucket nb;
  nb.tile_size = tile_size;
  nb.bucket_tiles = bucket;
  nb.is_bc6h = is_bc6h;
  nb.src_image = _device.create_image<float>(
      is_bc6h ? PixelStorage::FLOAT4 : PixelStorage::BYTE4,
      tile_size, bucket * tile_size, 1u);
  nb.dst_buffer = _device.create_buffer<luisa::uint>(
      static_cast<std::size_t>(bucket) * blocks_per_tile * 4u);
  if (!nb.src_image || !nb.dst_buffer) {
    return nullptr;
  }
  _ext_buckets.push_back(std::move(nb));
  return &_ext_buckets.back();
}

void VtGpuBcCompressor::ensure_dsl_buffers_locked(
    std::uint32_t tile_size,
    std::uint32_t tile_count,
    bool need_bc6h) {
  const std::uint32_t cap = next_pow2_u32(tile_count);
  const std::uint32_t blocks_per_tile = (tile_size >> 2u) * (tile_size >> 2u);
  const std::size_t texels_total =
      static_cast<std::size_t>(cap) * tile_size * tile_size;
  const std::size_t blocks_u32_total =
      static_cast<std::size_t>(cap) * blocks_per_tile * 4u;

  if (_dsl_buffers.tile_size != tile_size) {
    _dsl_buffers.tile_size = tile_size;
    _dsl_buffers.capacity_tiles = 0u;
  }
  if (_dsl_buffers.capacity_tiles < cap) {
    _dsl_buffers.capacity_tiles = cap;
  }
  if (!_dsl_buffers.out_blocks_u32 ||
      _dsl_buffers.out_blocks_u32.size() < blocks_u32_total) {
    _dsl_buffers.out_blocks_u32 =
        _device.create_buffer<luisa::uint>(blocks_u32_total);
  }
  if (!need_bc6h &&
      (!_dsl_buffers.ldr_in_u32 ||
       _dsl_buffers.ldr_in_u32.size() < texels_total)) {
    _dsl_buffers.ldr_in_u32 = _device.create_buffer<luisa::uint>(texels_total);
  }
  if (need_bc6h &&
      (!_dsl_buffers.bc6h_in_u2 ||
       _dsl_buffers.bc6h_in_u2.size() < texels_total)) {
    _dsl_buffers.bc6h_in_u2 =
        _device.create_buffer<luisa::uint2>(texels_total);
  }
}

bool VtGpuBcCompressor::compress_group_ext_locked(
    std::span<const VtGpuBcTileJob *const> group_jobs,
    VtTileFormat fmt,
    std::uint32_t P) {
  if (_tex_compress_ext == nullptr) {
    return false;
  }
  const std::uint32_t N = static_cast<std::uint32_t>(group_jobs.size());
  const std::size_t texels = static_cast<std::size_t>(P) * P;
  const std::size_t blocks_per_tile =
      static_cast<std::size_t>(P >> 2u) * (P >> 2u);
  const std::size_t tile_u32s = blocks_per_tile * 4u;
  const std::size_t tile_bytes = blocks_per_tile * 16u;
  const bool is_bc6h = (fmt == VtTileFormat::bc6h);

  ExtBucket *bucket = acquire_ext_bucket_locked(P, N, is_bc6h);
  if (bucket == nullptr) {
    return false;
  }
  const std::size_t host_count =
      static_cast<std::size_t>(bucket->bucket_tiles) * texels;

  if (!is_bc6h) {
    _host_in_u32.resize(host_count);
    if (N < bucket->bucket_tiles) {
      std::memset(_host_in_u32.data() + N * texels, 0,
                  (bucket->bucket_tiles - N) * texels * sizeof(luisa::uint));
    }
    auto pack_tile_u32 = [&](std::size_t t) noexcept {
      const auto &job = *group_jobs[t];
      luisa::uint *dst_u32 = _host_in_u32.data() + t * texels;
      if (job.unorm8_pixels != nullptr) {
        vt_pack_byte4_tile(
            job.unorm8_pixels, job.width, job.height, job.tile_x, job.tile_y,
            job.extension, P, job.logical_tile_size, job.border,
            std::span<luisa::uint>{dst_u32, texels});
      } else {
        std::fill_n(dst_u32, texels, 0u);
      }
    };
    if (N >= 8u) {
      psycles::parallel_for(N, pack_tile_u32);
    } else {
      for (std::uint32_t t = 0u; t < N; ++t) {
        pack_tile_u32(t);
      }
    }
  } else {
    _host_in_f4.resize(host_count);
    if (N < bucket->bucket_tiles) {
      std::memset(_host_in_f4.data() + N * texels, 0,
                  (bucket->bucket_tiles - N) * texels * sizeof(luisa::float4));
    }
    auto pack_tile_f4 = [&](std::size_t t) noexcept {
      const auto &job = *group_jobs[t];
      luisa::float4 *dst_f4 = _host_in_f4.data() + t * texels;
      vt_pack_float4_tile(
          job.float_pixels, job.width, job.height, job.tile_x, job.tile_y,
          job.extension, P, job.logical_tile_size, job.border,
          std::span<luisa::float4>{dst_f4, texels});
    };
    if (N >= 8u) {
      psycles::parallel_for(N, pack_tile_f4);
    } else {
      for (std::uint32_t t = 0u; t < N; ++t) {
        pack_tile_f4(t);
      }
    }
  }

  ensure_stream_locked();
  _host_out_u32.resize(static_cast<std::size_t>(N) * tile_u32s);
  const auto gpu_t0 = std::chrono::steady_clock::now();
  _compute_stream << bucket->src_image.copy_from(
      is_bc6h ? static_cast<const void *>(_host_in_f4.data())
              : static_cast<const void *>(_host_in_u32.data()));
  const auto res =
      is_bc6h
          ? _tex_compress_ext->compress_bc6h(
                _compute_stream, bucket->src_image.view(0u),
                bucket->dst_buffer.view())
          : _tex_compress_ext->compress_bc7(
                _compute_stream, bucket->src_image.view(0u),
                bucket->dst_buffer.view(), 1.0f);
  if (res != TexCompressExt::Result::Success) {
    _compute_stream << synchronize();
    return false;
  }
  _compute_stream
      << bucket->dst_buffer.view(0u, static_cast<std::size_t>(N) * tile_u32s)
             .copy_to(_host_out_u32.data())
      << synchronize();
  const double gpu_ms = elapsed_ms_since(gpu_t0);
  _gpu_kernel_ms += gpu_ms;
  _last_gpu_kernel_ms += gpu_ms;

  for (std::uint32_t t = 0u; t < N; ++t) {
    std::memcpy(group_jobs[t]->dst,
                _host_out_u32.data() + static_cast<std::size_t>(t) * tile_u32s,
                tile_bytes);
  }
  return true;
}

bool VtGpuBcCompressor::compress_group_dsl_locked(
    std::span<const VtGpuBcTileJob *const> group_jobs,
    VtTileFormat fmt,
    std::uint32_t P) {
  const std::uint32_t N = static_cast<std::uint32_t>(group_jobs.size());
  const std::size_t texels = static_cast<std::size_t>(P) * P;
  const std::uint32_t bx_count = P >> 2u;
  const std::uint32_t blocks_per_tile = bx_count * bx_count;
  const std::uint32_t total_blocks = N * blocks_per_tile;
  const std::uint32_t u32s_per_block =
      (fmt == VtTileFormat::bc1 || fmt == VtTileFormat::bc4) ? 2u : 4u;
  const std::size_t tile_u32s =
      static_cast<std::size_t>(blocks_per_tile) * u32s_per_block;
  const std::size_t tile_bytes = tile_u32s * sizeof(luisa::uint);
  const bool is_bc6h = (fmt == VtTileFormat::bc6h);

  ensure_stream_locked();
  ensure_dsl_buffers_locked(P, N, is_bc6h);
  ensure_shader_locked(fmt);
  _host_out_u32.resize(static_cast<std::size_t>(N) * tile_u32s);

  if (!is_bc6h) {
    _host_in_u32.resize(static_cast<std::size_t>(N) * texels);
    auto pack_tile_u32 = [&](std::size_t t) noexcept {
      const auto &job = *group_jobs[t];
      luisa::uint *dst_u32 = _host_in_u32.data() + t * texels;
      if (job.unorm8_pixels != nullptr) {
        vt_pack_byte4_tile(
            job.unorm8_pixels, job.width, job.height, job.tile_x, job.tile_y,
            job.extension, P, job.logical_tile_size, job.border,
            std::span<luisa::uint>{dst_u32, texels});
      } else {
        std::fill_n(dst_u32, texels, 0u);
      }
    };
    if (N >= 8u) {
      psycles::parallel_for(N, pack_tile_u32);
    } else {
      for (std::uint32_t t = 0u; t < N; ++t) {
        pack_tile_u32(t);
      }
    }
      const std::size_t in_u32_count = static_cast<std::size_t>(N) * texels;
      const auto gpu_t0 = std::chrono::steady_clock::now();
      _compute_stream << _dsl_buffers.ldr_in_u32.view(0u, in_u32_count)
                             .copy_from(_host_in_u32.data());
      if (fmt == VtTileFormat::bc7) {
        _compute_stream
            << _bc7_shader(ByteBufferView{_dsl_buffers.ldr_in_u32},
                           ByteBufferView{_dsl_buffers.out_blocks_u32},
                           _bc7_partition_table, P, total_blocks,
                           static_cast<luisa::uint>(_quality))
                   .dispatch(total_blocks);
      } else {
        auto &shader = [&]() -> VtGpuBcBlockShader & {
          switch (fmt) {
            case VtTileFormat::bc1:
              return _bc1_shader;
            case VtTileFormat::bc3:
              return _bc3_shader;
            case VtTileFormat::bc4:
              return _bc4_shader;
            case VtTileFormat::bc5:
            default:
              return _bc5_shader;
          }
        }();
        _compute_stream
            << shader(ByteBufferView{_dsl_buffers.ldr_in_u32},
                      ByteBufferView{_dsl_buffers.out_blocks_u32}, P,
                      total_blocks, static_cast<luisa::uint>(_quality))
                   .dispatch(total_blocks);
      }
      _compute_stream
          << _dsl_buffers.out_blocks_u32
                 .view(0u, static_cast<std::size_t>(N) * tile_u32s)
                 .copy_to(_host_out_u32.data())
          << synchronize();
    const double gpu_ms = elapsed_ms_since(gpu_t0);
    _gpu_kernel_ms += gpu_ms;
    _last_gpu_kernel_ms += gpu_ms;
  } else {
    auto float_to_uf16_host = [](float v) noexcept -> std::uint32_t {
      if (!(v > 0.0f)) {
        return 0u;
      }
      if (v >= 65504.0f) {
        return 0x7bffu;
      }
      std::uint32_t f = 0u;
      std::memcpy(&f, &v, sizeof(f));
      const std::uint32_t exp = (f >> 23u) & 0xffu;
      const std::uint32_t frac = f & 0x7fffffu;
      const std::int32_t new_exp = static_cast<std::int32_t>(exp) - 127 + 15;
      if (new_exp >= 31) {
        return 0x7bffu;
      }
      if (new_exp <= 0) {
        if (new_exp < -10) {
          return 0u;
        }
        const std::uint32_t mant = frac | 0x800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - new_exp);
        std::uint32_t sub = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t half_way = 1u << (shift - 1u);
        if (rem > half_way || (rem == half_way && (sub & 1u) != 0u)) {
          sub += 1u;
        }
        return sub;
      }
      const std::uint32_t rounded_frac = frac + 0x1000u;
      if ((rounded_frac & 0x800000u) != 0u) {
        const std::int32_t e_inc = new_exp + 1;
        return e_inc >= 31 ? 0x7bffu
                           : (static_cast<std::uint32_t>(e_inc) << 10u);
      }
      return (static_cast<std::uint32_t>(new_exp) << 10u) |
             (rounded_frac >> 13u);
    };
    _host_in_u2.resize(static_cast<std::size_t>(N) * texels);
    auto pack_tile_u2 = [&](std::size_t t) noexcept {
      const auto &job = *group_jobs[t];
      luisa::uint2 *dst_u2 = _host_in_u2.data() + t * texels;
      const auto w = static_cast<std::int32_t>(job.width);
      const auto h = static_cast<std::int32_t>(job.height);
      const auto base_x =
          static_cast<std::int32_t>(job.tile_x * job.logical_tile_size) -
          static_cast<std::int32_t>(job.border);
      const auto base_y =
          static_cast<std::int32_t>(job.tile_y * job.logical_tile_size) -
          static_cast<std::int32_t>(job.border);
      const auto p_i = static_cast<std::int32_t>(P);
      if (job.float_pixels != nullptr && base_x >= 0 && base_y >= 0 &&
          base_x + p_i <= w && base_y + p_i <= h) {
        for (std::int32_t dy = 0; dy < p_i; ++dy) {
          const auto sy = static_cast<std::size_t>(base_y + dy);
          const auto sx = static_cast<std::size_t>(base_x);
          const float *src_row =
              job.float_pixels +
              (sy * static_cast<std::size_t>(job.width) + sx) * 4u;
          luisa::uint2 *dst_row = dst_u2 + static_cast<std::size_t>(dy) * P;
          for (std::int32_t dx = 0; dx < p_i; ++dx) {
            const float *p4 = src_row + static_cast<std::size_t>(dx) * 4u;
            const std::uint32_t u0 = float_to_uf16_host(p4[0]);
            const std::uint32_t u1 = float_to_uf16_host(p4[1]);
            const std::uint32_t u2 = float_to_uf16_host(p4[2]);
            dst_row[dx] = luisa::make_uint2(u0 | (u1 << 16u), u2);
          }
        }
        return;
      }
      thread_local std::array<luisa::float4, 128u * 128u> tmp_f4{};
      vt_pack_float4_tile(
          job.float_pixels, job.width, job.height, job.tile_x, job.tile_y,
          job.extension, P, job.logical_tile_size, job.border,
          std::span<luisa::float4>{tmp_f4.data(), texels});
      for (std::size_t i = 0u; i < texels; ++i) {
        const auto &px = tmp_f4[i];
        const std::uint32_t u0 = float_to_uf16_host(px.x);
        const std::uint32_t u1 = float_to_uf16_host(px.y);
        const std::uint32_t u2 = float_to_uf16_host(px.z);
        dst_u2[i] = luisa::make_uint2(u0 | (u1 << 16u), u2);
      }
    };
    if (N >= 8u) {
      psycles::parallel_for(N, pack_tile_u2);
    } else {
      for (std::uint32_t t = 0u; t < N; ++t) {
        pack_tile_u2(t);
      }
    }
    const std::size_t in_u2_count = static_cast<std::size_t>(N) * texels;
    const auto gpu_t0 = std::chrono::steady_clock::now();
    _compute_stream
        << _dsl_buffers.bc6h_in_u2.view(0u, in_u2_count)
               .copy_from(_host_in_u2.data())
        << _bc6h_shader(ByteBufferView{_dsl_buffers.bc6h_in_u2},
                        ByteBufferView{_dsl_buffers.out_blocks_u32},
                        _bc6h_partition_table, P,
                        total_blocks, static_cast<luisa::uint>(_quality))
               .dispatch(total_blocks)
        << _dsl_buffers.out_blocks_u32
               .view(0u, static_cast<std::size_t>(N) * tile_u32s)
               .copy_to(_host_out_u32.data())
        << synchronize();
    const double gpu_ms = elapsed_ms_since(gpu_t0);
    _gpu_kernel_ms += gpu_ms;
    _last_gpu_kernel_ms += gpu_ms;
  }

  for (std::uint32_t t = 0u; t < N; ++t) {
    std::memcpy(group_jobs[t]->dst,
                _host_out_u32.data() + static_cast<std::size_t>(t) * tile_u32s,
                tile_bytes);
  }
  return true;
}

bool VtGpuBcCompressor::compress_group_locked(
    std::span<const VtGpuBcTileJob *const> group_jobs,
    VtTileFormat fmt,
    std::uint32_t P) {
  if (_backend == Backend::tex_compress_ext &&
      (fmt == VtTileFormat::bc7 || fmt == VtTileFormat::bc6h)) {
    if (compress_group_ext_locked(group_jobs, fmt, P)) {
      return true;
    }
    if (_mode == VtGpuBcMode::auto_select) {
      return compress_group_dsl_locked(group_jobs, fmt, P);
    }
    return false;
  }
  if (_backend != Backend::none) {
    return compress_group_dsl_locked(group_jobs, fmt, P);
  }
  return false;
}

bool VtGpuBcCompressor::compress_batch(
    std::span<const VtGpuBcTileJob> jobs) noexcept {
  if (!available() || jobs.size() < _min_batch_tiles) {
    return false;
  }
  for (const auto &j : jobs) {
    if (!supports_format(j.format) || j.dst == nullptr ||
        j.physical_tile_size < 4u || j.physical_tile_size > 128u ||
        (j.physical_tile_size % 4u) != 0u ||
        // GPU block-origin math requires a power-of-two tile size (else CPU).
        (j.physical_tile_size & (j.physical_tile_size - 1u)) != 0u ||
        j.width == 0u || j.height == 0u ||
        j.dst_bytes < vt_tile_format_bytes(j.physical_tile_size, j.format)) {
      return false;
    }
    if (j.format == VtTileFormat::bc6h) {
      if (j.float_pixels == nullptr) {
        return false;
      }
    } else if (j.unorm8_pixels == nullptr) {
      return false;
    }
  }

  std::lock_guard lock{_mutex};
  _last_gpu_kernel_ms = 0.0;
  const auto t0 = std::chrono::steady_clock::now();

  constexpr std::array<VtTileFormat, 6u> kFormats{
      VtTileFormat::bc7, VtTileFormat::bc6h, VtTileFormat::bc1,
      VtTileFormat::bc3, VtTileFormat::bc4, VtTileFormat::bc5};
  std::array<std::vector<const VtGpuBcTileJob *>, 6u> by_fmt{};
  for (const auto &j : jobs) {
    for (std::size_t fi = 0u; fi < kFormats.size(); ++fi) {
      if (j.format == kFormats[fi]) {
        by_fmt[fi].push_back(&j);
        break;
      }
    }
  }

  auto dispatch_by_size = [&](std::span<const VtGpuBcTileJob *const> list,
                              VtTileFormat fmt) -> bool {
    if (list.empty()) {
      return true;
    }
    auto max_chunk_for = [&](std::uint32_t p_tile) noexcept -> std::size_t {
      if (_backend == Backend::tex_compress_ext &&
          (fmt == VtTileFormat::bc7 || fmt == VtTileFormat::bc6h)) {
        return std::min<std::size_t>(
            kMaxGpuBcBatchTiles,
            std::max<std::uint32_t>(1u, kMaxExtStripHeight / p_tile));
      }
      return kMaxGpuBcBatchTiles;
    };
    const std::uint32_t P0 = list.front()->physical_tile_size;
    bool uniform_p = true;
    for (const auto *j : list) {
      if (j->physical_tile_size != P0) {
        uniform_p = false;
        break;
      }
    }
    if (uniform_p) {
      const std::size_t chunk_cap = max_chunk_for(P0);
      for (std::size_t off = 0u; off < list.size(); off += chunk_cap) {
        const std::size_t n =
            std::min<std::size_t>(chunk_cap, list.size() - off);
        if (!compress_group_locked(list.subspan(off, n), fmt, P0)) {
          return false;
        }
      }
      return true;
    }
    std::vector<std::uint32_t> sizes;
    for (const auto *j : list) {
      if (std::find(sizes.begin(), sizes.end(), j->physical_tile_size) ==
          sizes.end()) {
        sizes.push_back(j->physical_tile_size);
      }
    }
    std::vector<const VtGpuBcTileJob *> sub;
    for (const std::uint32_t p : sizes) {
      sub.clear();
      for (const auto *j : list) {
        if (j->physical_tile_size == p) {
          sub.push_back(j);
        }
      }
      const std::size_t chunk_cap = max_chunk_for(p);
      for (std::size_t off = 0u; off < sub.size(); off += chunk_cap) {
        const std::size_t n =
            std::min<std::size_t>(chunk_cap, sub.size() - off);
        if (!compress_group_locked(
                std::span<const VtGpuBcTileJob *const>{sub}.subspan(off, n), fmt, p)) {
          return false;
        }
      }
    }
    return true;
  };

  for (std::size_t fi = 0u; fi < kFormats.size(); ++fi) {
    if (!dispatch_by_size(by_fmt[fi], kFormats[fi])) {
      return false;
    }
  }

  _tiles_encoded += jobs.size();
  _encode_ms += elapsed_ms_since(t0);
  return true;
}

} // namespace psycles::render::detail
