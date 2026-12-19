#include "volume_guiding_filter.h"

#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/volume_guiding.h>

#include <array>
#include <cstdlib>
#include <string_view>

namespace psycles::luisa_backend::detail {

bool use_epoch_optical_depth_diagnostic() noexcept {
    const auto *mode = std::getenv("PSYCLES_VSPG_EPOCH_OPTICAL_DEPTH");
    return mode && std::string_view{mode} == "1";
}

namespace {

using namespace luisa::compute;
namespace guiding = ::psycles::luisa_backend::volume_guiding;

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

using FilterXKernel =
    Kernel2D<Buffer<luisa::float4>,
             Buffer<luisa::uint>,
             Buffer<luisa::uint>,
             std::uint32_t>;
using FilterYKernel =
    Kernel2D<Buffer<luisa::uint>,
             Buffer<luisa::uint>,
             std::uint32_t,
             std::uint32_t>;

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
inline constexpr std::uint32_t y_tile_height =
    y_block_y + 2u * guiding::filter_radius;
inline constexpr std::uint32_t y_block_threads = y_block_x * y_block_y;
inline constexpr std::uint32_t y_tile_texels = y_block_x * y_tile_height;
static_assert((y_block_x & (y_block_x - 1u)) == 0u);
// The flat staging path recovers the tile row with a shift by 5.
static_assert(y_block_x == 32u);
static_assert(y_tile_texels > 2u * y_block_threads);
static_assert(y_tile_texels <= 3u * y_block_threads);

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

[[nodiscard]] FilterXKernel make_filter_x() {
    const bool snapshot_optical_depth = use_epoch_optical_depth_diagnostic();
    FilterXKernel kernel =
        [snapshot_optical_depth](BufferFloat4 raw,
           BufferUInt sample_count,
           BufferUInt intermediate,
           UInt width) noexcept {
        set_block_size(filter_block_x, filter_block_y, 1u);
        // Channel-planar Shared<float> tiles: lane local_x reads
        // shared_row + local_x + tap with +1 float stride, so consecutive
        // lanes hit distinct banks (zero bank conflicts on every tap). A
        // float4 tile is 16-byte strided (4-way bank-conflicted) and larger:
        // 7 * 42 * 4 * 4 B = 4.59 KiB vs 5.25 KiB.
        constexpr auto x_tile_texels = x_tile_width * filter_block_y;
        Shared<float> tile_sx{x_tile_texels};
        Shared<float> tile_sy{x_tile_texels};
        Shared<float> tile_sz{x_tile_texels};
        Shared<float> tile_inv_c{x_tile_texels};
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
                // Hoist 1/count to once per staged texel. Keeping the raw
                // reciprocal preserves the original count==0 -> +inf result.
                const auto inv_count = 1.0f / cast<float>(count);
                const auto raw_base = pixel * guiding::raw_pixel_stride;
                const auto scatter_raw =
                    raw.read(raw_base + guiding::raw_scatter_slot);
                tile_sx.write(shared_index, scatter_raw.x);
                tile_sy.write(shared_index, scatter_raw.y);
                tile_sz.write(shared_index, scatter_raw.z);
                tile_inv_c.write(shared_index, inv_count);
                const auto transmit_raw =
                    raw.read(raw_base + guiding::raw_transmit_slot);
                tile_tx.write(shared_index, transmit_raw.x);
                tile_ty.write(shared_index, transmit_raw.y);
                tile_tz.write(shared_index, transmit_raw.z);
            } $else {
                // Zero-padding matches skipped out-of-bounds taps without
                // introducing 0 * inf NaNs when a neighbor has count == 0.
                tile_sx.write(shared_index, 0.0f);
                tile_sy.write(shared_index, 0.0f);
                tile_sz.write(shared_index, 0.0f);
                tile_inv_c.write(shared_index, 0.0f);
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
                const auto weight =
                    gaussian[tap] * tile_inv_c.read(index);
                scatter += make_float3(tile_sx.read(index),
                                       tile_sy.read(index),
                                       tile_sz.read(index)) *
                           weight;
                transmit += make_float3(tile_tx.read(index),
                                        tile_ty.read(index),
                                        tile_tz.read(index)) *
                            weight;
            }
            const auto output_base = pixel * guiding::denoised_pixel_stride;
            intermediate.write(
                output_base + guiding::denoised_scatter_slot,
                guiding::encode_rgbe(scatter));
            intermediate.write(
                output_base + guiding::denoised_transmit_slot,
                guiding::encode_rgbe(transmit));
        };
    };
#ifdef PSYCLES_COST_MODEL_ENABLE
    kernel.function()->set_name("volume_guiding_filter_x");
#endif
    return kernel;
}

[[nodiscard]] FilterYKernel make_filter_y() {
    FilterYKernel kernel =
        [](BufferUInt intermediate,
           BufferUInt denoised,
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
        const auto base_y = cast<int>(block_y() * y_block_y) -
                            static_cast<int>(guiding::filter_radius);

        // Flat 1D staging: 576 texels / 256 threads = two full batches plus a
        // 64-texel tail (rows 16..17) handled uniformly by warps 0 and 1.
        // Consecutive lanes always read consecutive pixels (128 B per warp).
        const auto stage_texel = [&](UInt shared_index) noexcept {
            const auto global_y =
                base_y + cast<int>(shared_index >> 5u);
            $if((x < width) & (global_y >= 0) &
                (global_y < cast<int>(height))) {
                const auto input_base =
                    (cast<uint>(global_y) * width + x) *
                    guiding::denoised_pixel_stride;
                const auto scatter = decode_rgbe_fast(intermediate.read(
                    input_base + guiding::denoised_scatter_slot));
                tile_sx.write(shared_index, scatter.x);
                tile_sy.write(shared_index, scatter.y);
                tile_sz.write(shared_index, scatter.z);
                const auto transmit = decode_rgbe_fast(intermediate.read(
                    input_base + guiding::denoised_transmit_slot));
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
        $if(tid < y_tile_texels - 2u * y_block_threads) {
            stage_texel(tid + 2u * y_block_threads);
        };
        sync_block();

        const auto y = block_y() * y_block_y + local_y;
        $if((x < width) & (y < height)) {
            Float3 scatter = make_float3(0.0f);
            Float3 transmit = make_float3(0.0f);
            const auto shared_base = local_y * y_block_x + local_x;
            for (auto tap = 0u;
                 tap < guiding::filter_width;
                 ++tap) {
                const auto index = shared_base + tap * y_block_x;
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
            const auto output_base =
                (y * width + x) * guiding::denoised_pixel_stride;
            denoised.write(
                output_base + guiding::denoised_scatter_slot,
                guiding::encode_rgbe(abs(scatter)));
            denoised.write(
                output_base + guiding::denoised_transmit_slot,
                guiding::encode_rgbe(abs(transmit)));
        };
    };
#ifdef PSYCLES_COST_MODEL_ENABLE
    kernel.function()->set_name("volume_guiding_filter_y");
#endif
    return kernel;
}

}// namespace

VolumeGuidingFilter::VolumeGuidingFilter(
    Device &device)
    : _filter_x{
          device.compile(
              make_filter_x(),
              with_cost_model_option(
                  device,
                  ShaderOption{
                      .enable_cache = true,
                      // The guide is an approximate proposal distribution. Its
                      // RGBE records have no bit-exact transport contract, so
                      // serializing IEEE operation order here would spend GPU
                      // throughput solely to preserve last-bit test fixtures.
                      .enable_fast_math = true},
                  "volume_guiding_filter_x"))},
      _filter_y{
          device.compile(
              make_filter_y(),
              with_cost_model_option(
                  device,
                  ShaderOption{
                      .enable_cache = true,
                      .enable_fast_math = true},
                  "volume_guiding_filter_y"))} {}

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
        (height + y_block_y - 1u) / y_block_y * y_block_y;
    stream
        << _filter_x(raw,
                     sample_count,
                     intermediate,
                     width)
               .dispatch(dispatch_width, dispatch_height_x)
        << _filter_y(intermediate,
                     denoised,
                     width,
                     height)
               .dispatch(dispatch_width, dispatch_height_y);
}

}// namespace psycles::luisa_backend::detail
