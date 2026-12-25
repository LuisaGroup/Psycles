#include "guiding_filter.h"

#include <psycles/platform/cost_model.h>
#include <psycles/render/integrators/transport/volume/guiding.h>

#include <array>
#include <cstdlib>
#include <string_view>
#include <type_traits>

namespace psycles::render::detail {

bool use_epoch_optical_depth_diagnostic() noexcept {
    const auto *mode = std::getenv("PSYCLES_VSPG_EPOCH_OPTICAL_DEPTH");
    return mode && std::string_view{mode} == "1";
}

namespace {

using namespace luisa::compute;
namespace guiding = ::psycles::render::volume::guiding;

inline constexpr std::array gaussian{
    0.0012273699895602f,
    0.0084674212370284f,
    0.0379843612914121f,
    0.1108921888487800f,
    0.2108379677336155f,
    0.2611813817992076f,
    0.2108379677336155f,
    0.1108921888487800f,
    0.0379843612914121f,
    0.0084674212370284f,
    0.0012273699895602f};

template<bool UseByteBuffer>
using FilterXKernel =
    Kernel2D<Buffer<luisa::float4>,
             Buffer<luisa::uint>,
             std::conditional_t<UseByteBuffer, ByteBuffer, Buffer<luisa::uint>>,
             std::uint32_t>;
template<bool UseByteBuffer>
using FilterYKernel =
    Kernel2D<std::conditional_t<UseByteBuffer, ByteBuffer, Buffer<luisa::uint>>,
             std::conditional_t<UseByteBuffer, ByteBuffer, Buffer<luisa::uint>>,
             std::uint32_t,
             std::uint32_t>;

// On DXIL/CUDA, denoised_pixel_stride == 2 with scatter/transmit in slots 0/1
// lets both passes pack the two RGBE words into one 64-bit uint2 access at
// byte offset pixel * 8. SPIR-V uses typed uint accesses at the same stride.
static_assert(guiding::denoised_pixel_stride == 2u &&
              guiding::denoised_scatter_slot == 0u &&
              guiding::denoised_transmit_slot == 1u);

inline constexpr std::uint32_t filter_block_x = 32u;
inline constexpr std::uint32_t filter_block_y = 4u;
inline constexpr std::uint32_t x_tile_width =
    filter_block_x + 2u * guiding::filter_radius;

// The Y pass uses 256-thread (32x8) groups over a 32x18 halo tile. Storing
// decoded RGB as six channel-planar Shared<float> arrays keeps the tile at
// exactly 6 * 576 * 4 B = 13.5 KiB on both DXIL and SPIR-V (a float3 tile is
// 16-byte strided, i.e. 18 KiB, and 4-way bank-conflicted). Each tap maps
// lane local_x 1:1 onto all 32 shared-memory banks with zero bank conflicts,
// and seven groups fit in Ada's 100 KiB SMEM carveout, reaching 48 warps/SM
// (100% occupancy).
  inline constexpr std::uint32_t y_block_x = 32u;
  inline constexpr std::uint32_t y_block_y = 8u;
  inline constexpr std::uint32_t y_block_output_rows = 2u * y_block_y;
  inline constexpr std::uint32_t y_tile_height =
      y_block_output_rows + 2u * guiding::filter_radius;
  inline constexpr std::uint32_t y_block_threads = y_block_x * y_block_y;
  inline constexpr std::uint32_t y_tile_texels = y_block_x * y_tile_height;
  static_assert((y_block_x & (y_block_x - 1u)) == 0u);
  // The flat staging path recovers the tile row with a shift by 5.
  static_assert(y_block_x == 32u);
  static_assert(y_tile_texels > 3u * y_block_threads);
  static_assert(y_tile_texels <= 4u * y_block_threads);

// Bit-exact branchless decode_rgbe: (rgbe >> 24) & 0x1f is in [0, 31], so the
// unbiased exponent (e - 23) is in [-23, 8] and always normal in IEEE fp32.
// Constructing 2^(e - 23) directly replaces the exp2 SFU op and rgbe != 0 branch.
[[nodiscard]] luisa::compute::Float3 decode_rgbe_fast(
    luisa::compute::Expr<luisa::uint> rgbe) noexcept {
    const auto scale = luisa::compute::as<luisa::compute::Float>(
        (((rgbe >> 24u) & 0x1fu) + 104u) << 23u);
    const auto mag = luisa::compute::make_float3(
        luisa::compute::cast<float>(rgbe & 0xffu),
        luisa::compute::cast<float>((rgbe >> 8u) & 0xffu),
        luisa::compute::cast<float>((rgbe >> 16u) & 0xffu)) *
        scale;
    auto bits = luisa::compute::as<luisa::compute::UInt3>(mag);
    bits.x |= (rgbe & 0x80000000u);
    bits.y |= (rgbe & 0x40000000u) << 1u;
    bits.z |= (rgbe & 0x20000000u) << 2u;
    return luisa::compute::as<luisa::compute::Float3>(bits);
}

template<bool UseByteBuffer>
[[nodiscard]] FilterXKernel<UseByteBuffer> make_filter_x() {
    using IntermediateVar = std::conditional_t<
        UseByteBuffer, ByteBufferVar, BufferUInt>;
    const bool snapshot_optical_depth = use_epoch_optical_depth_diagnostic();
    FilterXKernel<UseByteBuffer> kernel =
        [snapshot_optical_depth](BufferFloat4 raw,
           BufferUInt sample_count,
           IntermediateVar intermediate,
           UInt width) noexcept {
        set_block_size(filter_block_x, filter_block_y, 1u);
        // Channel-planar Shared<float> tiles: lane local_x reads
        // shared_row + local_x + tap with +1 float stride, so consecutive
        // lanes hit distinct banks (zero bank conflicts on every tap). A
        // float4 tile is 16-byte strided (4-way bank-conflicted) and larger:
        // 6 * 42 * 4 * 4 B = 3.94 KiB vs 5.25 KiB. The per-texel 1/count
        // normalization is pre-multiplied into the staged channels, removing
        // a seventh plane and its per-tap read/multiply.
        constexpr auto x_tile_texels = x_tile_width * filter_block_y;
        Shared<float> tile_sx{x_tile_texels};
        Shared<float> tile_sy{x_tile_texels};
        Shared<float> tile_sz{x_tile_texels};
        Shared<float> tile_tx{x_tile_texels};
        Shared<float> tile_ty{x_tile_texels};
        Shared<float> tile_tz{x_tile_texels};

        const auto total_pixels = sample_count.size();
        const auto local_x = thread_x();
        const auto local_y = thread_y();
        const auto base_x = cast<int>(block_x() * filter_block_x) -
                            static_cast<int>(guiding::filter_radius);
        const auto base_y = cast<int>(block_y() * filter_block_y) +
                            cast<int>(local_y);

        const auto stage_texel = [&](Int global_x,
                                     Int global_y,
                                     UInt shared_index) noexcept {
            const auto pixel =
                cast<uint>(luisa::compute::max(global_y, 0)) * width +
                cast<uint>(luisa::compute::max(global_x, 0));
            const Bool inside =
                (global_x >= 0) & (global_x < cast<int>(width)) &
                (global_y >= 0) & (pixel < total_pixels);
            $if(inside) {
                const auto count = sample_count.read(pixel);
                // Hoist 1/count to once per staged texel and pre-multiply the
                // staged channels. Keeping the raw reciprocal preserves the
                // original count==0 -> +inf/NaN result.
                const auto inv_count = 1.0f / cast<float>(count);
                const auto raw_base = pixel * guiding::raw_pixel_stride;
                const auto scatter_raw =
                    raw.read(raw_base + guiding::raw_scatter_slot);
                const auto scatter_norm = scatter_raw.xyz() * inv_count;
                tile_sx.write(shared_index, scatter_norm.x);
                tile_sy.write(shared_index, scatter_norm.y);
                tile_sz.write(shared_index, scatter_norm.z);
                const auto transmit_raw =
                    raw.read(raw_base + guiding::raw_transmit_slot);
                const auto transmit_norm = transmit_raw.xyz() * inv_count;
                tile_tx.write(shared_index, transmit_norm.x);
                tile_ty.write(shared_index, transmit_norm.y);
                tile_tz.write(shared_index, transmit_norm.z);
            } $else {
                // Zero-padding matches skipped out-of-bounds taps without
                // introducing 0 * inf NaNs when a neighbor has count == 0.
                tile_sx.write(shared_index, 0.0f);
                tile_sy.write(shared_index, 0.0f);
                tile_sz.write(shared_index, 0.0f);
                tile_tx.write(shared_index, 0.0f);
                tile_ty.write(shared_index, 0.0f);
                tile_tz.write(shared_index, 0.0f);
            };
        };

        // One warp per row: lanes 0..31 load columns [0, 32) and lanes 0..9
        // load the remaining 10 columns. No integer div/mod is needed.
        const auto shared_row = local_y * x_tile_width;
        stage_texel(base_x + cast<int>(local_x),
                    base_y,
                    shared_row + local_x);
        $if(local_x < 2u * guiding::filter_radius) {
            stage_texel(base_x + cast<int>(local_x + filter_block_x),
                        base_y,
                        shared_row + local_x + filter_block_x);
        };
        sync_block();

        const auto x = block_x() * filter_block_x + local_x;
        const auto y = block_y() * filter_block_y + local_y;
        const auto pixel = y * width + x;
        $if((x < width) & (pixel < total_pixels)) {
            if (snapshot_optical_depth) {
                const auto slot =
                    pixel * guiding::raw_pixel_stride + guiding::optical_depth_slot;
                const auto depth = raw.read(slot);
                // Only x,y accumulate terminal optical depth and count. The full
                // image is drained here and the Gaussian taps read only RGB slots.
                raw.write(slot, make_float4(depth.x, depth.y, depth.x, depth.y));
            }
            Float3 scatter = make_float3(0.0f);
            Float3 transmit = make_float3(0.0f);
            const auto shared_base = shared_row + local_x;
            for (auto tap = 0u;
                 tap < guiding::filter_width;
                 ++tap) {
                const auto index = shared_base + tap;
                const auto weight = gaussian[tap];
                scatter += make_float3(tile_sx.read(index),
                                       tile_sy.read(index),
                                       tile_sz.read(index)) *
                           weight;
                transmit += make_float3(tile_tx.read(index),
                                        tile_ty.read(index),
                                        tile_tz.read(index)) *
                            weight;
            }
            if constexpr (UseByteBuffer) {
                intermediate.write(
                    pixel * 8u,
                    make_uint2(guiding::encode_rgbe(scatter),
                               guiding::encode_rgbe(transmit)));
            } else {
                const auto output_base =
                    pixel * guiding::denoised_pixel_stride;
                intermediate.write(
                    output_base + guiding::denoised_scatter_slot,
                    guiding::encode_rgbe(scatter));
                intermediate.write(
                    output_base + guiding::denoised_transmit_slot,
                    guiding::encode_rgbe(transmit));
            };
        };
    };
#ifdef PSYCLES_COST_MODEL_ENABLE
    kernel.function()->set_name("volume_guiding_filter_x");
#endif
    return kernel;
}

template<bool UseByteBuffer>
[[nodiscard]] FilterYKernel<UseByteBuffer> make_filter_y() {
    using IntermediateVar = std::conditional_t<
        UseByteBuffer, ByteBufferVar, BufferUInt>;
    FilterYKernel<UseByteBuffer> kernel =
        [](IntermediateVar intermediate,
           IntermediateVar denoised,
           UInt width,
           UInt height) noexcept {
        set_block_size(y_block_x, y_block_y, 1u);
        // Decode each staged texel once instead of 22 RGBE decodes per pixel.
        // Six channel-planar Shared<float> arrays: 6 * 576 * 4 B = 13.5 KiB
        // guaranteed on DXIL and SPIR-V (a float3 tile is 16-byte strided,
        // i.e. 18 KiB, and 4-way bank-conflicted). Consecutive lanes touch
        // consecutive words, so every tap is bank-conflict-free.
        Shared<float> tile_sx{y_tile_texels};
        Shared<float> tile_sy{y_tile_texels};
        Shared<float> tile_sz{y_tile_texels};
        Shared<float> tile_tx{y_tile_texels};
        Shared<float> tile_ty{y_tile_texels};
        Shared<float> tile_tz{y_tile_texels};

        const auto local_x = thread_x();
        const auto local_y = thread_y();
        const auto x = block_x() * y_block_x + local_x;
          const auto base_y = cast<int>(block_y() * y_block_output_rows) -
                              static_cast<int>(guiding::filter_radius);

        // Flat 1D staging: 576 texels / 256 threads = two full batches plus a
        // 64-texel tail (rows 16..17) handled uniformly by warps 0 and 1.
        // Consecutive lanes always read consecutive pixels (one 8 B uint2 load
        // per lane on DXIL/CUDA, or two typed uint loads at the same stride on
        // SPIR-V).
        const auto stage_texel = [&](UInt shared_index) noexcept {
            const auto global_y =
                base_y + cast<int>(shared_index >> 5u);
            $if((x < width) & (global_y >= 0) &
                (global_y < cast<int>(height))) {
                UInt scatter_bits = 0u;
                UInt transmit_bits = 0u;
                if constexpr (UseByteBuffer) {
                    const auto packed = intermediate.template read<luisa::uint2>(
                        (cast<uint>(global_y) * width + x) * 8u);
                    scatter_bits = packed.x;
                    transmit_bits = packed.y;
                } else {
                    const auto input_base =
                        (cast<uint>(global_y) * width + x) *
                        guiding::denoised_pixel_stride;
                    scatter_bits = intermediate.read(
                        input_base + guiding::denoised_scatter_slot);
                    transmit_bits = intermediate.read(
                        input_base + guiding::denoised_transmit_slot);
                };
                const auto scatter = decode_rgbe_fast(scatter_bits);
                tile_sx.write(shared_index, scatter.x);
                tile_sy.write(shared_index, scatter.y);
                tile_sz.write(shared_index, scatter.z);
                const auto transmit = decode_rgbe_fast(transmit_bits);
                tile_tx.write(shared_index, transmit.x);
                tile_ty.write(shared_index, transmit.y);
                tile_tz.write(shared_index, transmit.z);
            } $else {
                tile_sx.write(shared_index, 0.0f);
                tile_sy.write(shared_index, 0.0f);
                tile_sz.write(shared_index, 0.0f);
                tile_tx.write(shared_index, 0.0f);
                tile_ty.write(shared_index, 0.0f);
                tile_tz.write(shared_index, 0.0f);
            };
        };

          const auto tid = local_y * y_block_x + local_x;
          stage_texel(tid);
          stage_texel(tid + y_block_threads);
          stage_texel(tid + 2u * y_block_threads);
          $if(tid < y_tile_texels - 3u * y_block_threads) {
              stage_texel(tid + 3u * y_block_threads);
          };
          sync_block();
          const auto y0 = block_y() * y_block_output_rows + 2u * local_y;
          const auto y1 = y0 + 1u;
          const auto shared_base = (2u * local_y) * y_block_x + local_x;
          Float3 scatter0 = make_float3(0.0f);
          Float3 transmit0 = make_float3(0.0f);
          Float3 scatter1 = make_float3(0.0f);
          Float3 transmit1 = make_float3(0.0f);
          for (auto tap = 0u; tap < guiding::filter_width + 1u; ++tap) {
              const auto index = shared_base + tap * y_block_x;
              const auto s = make_float3(tile_sx.read(index),
                                         tile_sy.read(index),
                                         tile_sz.read(index));
              const auto t = make_float3(tile_tx.read(index),
                                         tile_ty.read(index),
                                         tile_tz.read(index));
              if (tap < guiding::filter_width) {
                  const auto weight = gaussian[tap];
                  scatter0 += s * weight;
                  transmit0 += t * weight;
              }
              if (tap > 0u) {
                  const auto weight = gaussian[tap - 1u];
                  scatter1 += s * weight;
                  transmit1 += t * weight;
              }
          }
          $if((x < width) & (y0 < height)) {
              const auto pixel = y0 * width + x;
              if constexpr (UseByteBuffer) {
                  denoised.write(
                      pixel * 8u,
                      make_uint2(guiding::encode_rgbe(abs(scatter0)),
                                 guiding::encode_rgbe(abs(transmit0))));
              } else {
                  const auto output_base =
                      pixel * guiding::denoised_pixel_stride;
                  denoised.write(
                      output_base + guiding::denoised_scatter_slot,
                      guiding::encode_rgbe(abs(scatter0)));
                  denoised.write(
                      output_base + guiding::denoised_transmit_slot,
                      guiding::encode_rgbe(abs(transmit0)));
              };
          };
          $if((x < width) & (y1 < height)) {
              const auto pixel = y1 * width + x;
              if constexpr (UseByteBuffer) {
                  denoised.write(
                      pixel * 8u,
                      make_uint2(guiding::encode_rgbe(abs(scatter1)),
                                 guiding::encode_rgbe(abs(transmit1))));
              } else {
                  const auto output_base =
                      pixel * guiding::denoised_pixel_stride;
                  denoised.write(
                      output_base + guiding::denoised_scatter_slot,
                      guiding::encode_rgbe(abs(scatter1)));
                  denoised.write(
                      output_base + guiding::denoised_transmit_slot,
                      guiding::encode_rgbe(abs(transmit1)));
              };
          };
    };
#ifdef PSYCLES_COST_MODEL_ENABLE
    kernel.function()->set_name("volume_guiding_filter_y");
#endif
    return kernel;
}

}// namespace

VolumeGuidingFilter::VolumeGuidingFilter(
    Device &device) {
    const ShaderOption option{
        .enable_cache = true,
        // The guide is an approximate proposal distribution. Its
        // RGBE records have no bit-exact transport contract, so
        // serializing IEEE operation order here would spend GPU
        // throughput solely to preserve last-bit test fixtures.
        .enable_fast_math = true};
    if (device.backend_name() != "vk") {
        _filter_x = device.compile(
            make_filter_x<true>(),
            platform::with_cost_model_option(device, option,
                                   "volume_guiding_filter_x"));
        _filter_y = device.compile(
            make_filter_y<true>(),
            platform::with_cost_model_option(device, option,
                                   "volume_guiding_filter_y"));
    } else {
        _filter_x_typed = device.compile(
            make_filter_x<false>(),
            platform::with_cost_model_option(device, option,
                                   "volume_guiding_filter_x"));
        _filter_y_typed = device.compile(
            make_filter_y<false>(),
            platform::with_cost_model_option(device, option,
                                   "volume_guiding_filter_y"));
    }
}

void VolumeGuidingFilter::dispatch(
    Stream &stream,
    const Buffer<luisa::float4> &raw,
    const Buffer<luisa::uint> &sample_count,
    const Buffer<luisa::uint> &intermediate,
    const Buffer<luisa::uint> &denoised,
    std::uint32_t width,
    std::uint32_t height) const {
    if (width == 0u || height == 0u) {
        return;
    }
    // LuisaCompute's DXIL/SPIR-V prologue early-returns threads outside
    // dispatch_size. Round each launch up to whole 32x4 (X) / 32x8 (Y) tiles
    // so every lane participates in cooperative shared staging and
    // sync_block(); internal guards suppress writes past (width, height).
    const auto dispatch_width =
        (width + filter_block_x - 1u) / filter_block_x * filter_block_x;
    const auto dispatch_height_x =
        (height + filter_block_y - 1u) / filter_block_y * filter_block_y;
      const auto dispatch_height_y =
          (height + y_block_output_rows - 1u) / y_block_output_rows *
          y_block_y;
    if (_filter_x) {
        stream
            << _filter_x(raw,
                         sample_count,
                         luisa::compute::ByteBufferView{intermediate},
                         width)
                   .dispatch(dispatch_width, dispatch_height_x)
            << _filter_y(luisa::compute::ByteBufferView{intermediate},
                         luisa::compute::ByteBufferView{denoised},
                         width,
                         height)
                   .dispatch(dispatch_width, dispatch_height_y);
    } else {
        stream
            << _filter_x_typed(raw, sample_count, intermediate, width)
                   .dispatch(dispatch_width, dispatch_height_x)
            << _filter_y_typed(intermediate, denoised, width, height)
                   .dispatch(dispatch_width, dispatch_height_y);
    }
}

}// namespace psycles::render::detail
