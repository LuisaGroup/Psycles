// SPDX-License-Identifier: Apache-2.0
#include "kernels.h"
#include "packed.h"
#include <psycles/platform/device_execution.h>

namespace psycles::render::detail::oidn3 {
using namespace luisa::compute;

namespace {
// Logits are exported in units of 1/32. Retain four mantissa bits,
// with a subnormal range below 1/2 and saturation at +/-62.
UInt encode(const Float4 &input) {
    const auto x = min(abs(input), 1984.f);
    const auto shift = (max(x, 16.f).as<luisa::uint4>() >> 23u) - 131u;
    const auto step = ((shift + 127u) << 23u).as<luisa::float4>();
    const auto magnitude = (shift << 4u) + cast<luisa::uint4>(rint(x / step));
    return pack(magnitude | ((input.as<luisa::uint4>() >> 24u) & 128u));
}

Int signed_dot(const UInt &a, const UInt &b, Int sum, bool packed_dot) {
    if (packed_dot) return dot4x8(a, b, sum);
    for (unsigned bit = 0; bit < 32; bit += 8) {
        const auto x = (a << (24u - bit)).as<int>() >> 24;
        const auto y = (b << (24u - bit)).as<int>() >> 24;
        sum += x * y;
    }
    return sum;
}

void accumulate_dot(Int4 &sum, const UInt &v, const UInt4 &w, bool packed_dot) {
    sum = make_int4(signed_dot(v, w.x, sum.x, packed_dot),
                    signed_dot(v, w.y, sum.y, packed_dot),
                    signed_dot(v, w.z, sum.z, packed_dot),
                    signed_dot(v, w.w, sum.w, packed_dot));
}
} // namespace

Conv compile_conv(Device &device, Operation operation, const ShaderOption &options) {
    // One invocation computes four output channels at four consecutive
    // pixels. Reuse each 16-byte input and weight load across the tile.
    const bool packed_dot = platform::execution_policy(device).is_gpu();
    Kernel2D<Quads, Words, Quads, Pixels, luisa::uint4, luisa::uint2, luisa::uint4> kernel =
        [=](BufferUInt4 src, BufferUInt dst, BufferUInt4 weights,
            BufferFloat4 params, UInt4 shape, UInt2 offsets, UInt4 rows) noexcept {
            set_block_size(8u, 16u);
            const auto channel = dispatch_x();
            const auto p = dispatch_y() * 4u;
            // rows = first global row, pixel count, input and output ring heights.
            const auto count = rows.y;
            const auto in_quads = shape.z;
            const auto out_words = shape.w;
            const auto param = offsets.y + 3u * channel;
            const auto correction = cast<luisa::int4>(params.read(param + 2u));
            Int4 sums[4];
            for (auto &sum : sums) sum = correction;

            const auto accumulate = [&](const UInt &tap) {
                UInt indices[4], masks[4];
                for (unsigned i = 0; i < 4; ++i) {
                    const auto pixel = p + i;
                    if (operation == Operation::spatial) {
                        const auto x = pixel % shape.x + tap % 3u - 1u;
                        const auto y = rows.x + pixel / shape.x + tap / 3u - 1u;
                        const auto inside = (x < shape.x) & (y < shape.y);
                        indices[i] = select(0u, (y % rows.z) * shape.x + x, inside);
                        masks[i] = select(0u, ~0u, inside);
                    } else {
                        indices[i] = min(pixel, count - 1u);
                    }
                }
                $for (q, in_quads) {
                    UInt4 values[4];
                    for (unsigned i = 0; i < 4; ++i) {
                        auto v = src.read(indices[i] * in_quads + q);
                        if (operation == Operation::spatial) v = v & masks[i];
                        values[i] = v ^ 0x80808080u;
                    }
                    const auto base = offsets.x + (tap * in_quads + q) * 4u * out_words + channel;
                    for (unsigned j = 0; j < 4; ++j) {
                        const auto w = weights.read(base + j * out_words);
                        for (unsigned i = 0; i < 4; ++i) {
                            const auto v = values[i][j];
                            accumulate_dot(sums[i], v, w, packed_dot);
                        }
                    }
                };
            };
            if (operation == Operation::spatial) {
                $for (tap, 9u) { accumulate(tap); };
            } else {
                accumulate(def(0u));
            }
            const auto scale = params.read(param);
            const auto bias = params.read(param + 1u);
            for (unsigned i = 0; i < 4; ++i) {
                $if (p + i < count) {
                    UInt pixel = p + i;
                    if (operation == Operation::spatial) {
                        $if (rows.w != 0u) { pixel = (pixel + rows.x * shape.x) % (rows.w * shape.x); };
                    }
                    const auto index = pixel * out_words + channel;
                    const auto z = cast<luisa::float4>(sums[i]) * scale + bias;
                    dst.write(index, operation == Operation::predict ? encode(z) : quantize(z));
                };
            }
        };
    return device.compile(kernel, options);
}

// One group produces a tile of 16 pixels. Keep the expanded UINT8
// activation in shared memory, including its original rounding and clamp.
// The last block feeds its prediction head directly, without a residual.
Kernels::Pointwise compile_pointwise(Device &device, bool head, const ShaderOption &options) {
    const bool packed_dot = platform::execution_policy(device).is_gpu();
    Kernel2D<Quads, Words, Quads, Pixels, luisa::uint4, luisa::uint4, float> kernel =
        [=](BufferUInt4 src, BufferUInt dst, BufferUInt4 weights, BufferFloat4 params,
            UInt4 shape, UInt4 offsets, Float ratio) noexcept {
            set_block_size(32u, 4u);
            Shared<unsigned> expanded{16u * 64u};
            const auto lane = thread_x();
            const auto p = dispatch_y() * 4u;
            const auto base = thread_y() * 4u * 64u;
            const auto half_words = shape.y / 2u;
            $if (lane < half_words) {
                const auto param = offsets.y + lane * 3u;
                Int4 sums[2][4];
                for (unsigned m = 0; m < 2; ++m) {
                    const auto bias = cast<luisa::int4>(params.read(param + m * half_words * 3u + 2u));
                    for (auto &v : sums[m]) v = bias;
                }
                $for (q, shape.x) {
                    UInt4 values[4];
                    for (unsigned i = 0; i < 4; ++i) {
                        values[i] = src.read(min(p + i, shape.w - 1u) * shape.x + q) ^ 0x80808080u;
                    }
                    for (unsigned j = 0; j < 4; ++j) {
                        const auto k = offsets.x + (q * 4u + j) * shape.y + lane;
                        for (unsigned m = 0; m < 2; ++m) {
                            const auto w = weights.read(k + m * half_words);
                            for (unsigned i = 0; i < 4; ++i)
                                accumulate_dot(sums[m][i], values[i][j], w, packed_dot);
                        }
                    }
                };
                for (unsigned m = 0; m < 2; ++m) {
                    const auto a = param + m * half_words * 3u;
                    const auto scale = params.read(a);
                    const auto bias = params.read(a + 1u);
                    for (unsigned i = 0; i < 4; ++i) {
                        const auto z = cast<luisa::float4>(sums[m][i]) * scale + bias;
                        expanded[base + i * 64u + lane + m * half_words] = quantize(z) ^ 0x80808080u;
                    }
                }
            };
            sync_block();
            $if (lane < shape.z) {
                const auto param = offsets.w + 3u * lane;
                const auto correction = cast<luisa::int4>(params.read(param + 2u));
                Int4 sums[4];
                for (auto &v : sums) v = correction;
                $for (j, shape.y) {
                    const auto w = weights.read(offsets.z + j * shape.z + lane);
                    for (unsigned i = 0; i < 4; ++i)
                        accumulate_dot(sums[i], expanded[base + i * 64u + j], w, packed_dot);
                };
                const auto scale = params.read(param);
                const auto bias = params.read(param + 1u);
                for (unsigned i = 0; i < 4; ++i) {
                    $if (p + i < shape.w) {
                        const auto index = (p + i) * shape.z + lane;
                        auto z = cast<luisa::float4>(sums[i]) * scale + bias;
                        if (!head) {
                            const auto skip = src.read(index / 4u)[index % 4u];
                            z += cast<luisa::float4>(unpack(skip)) * ratio;
                        }
                        dst.write(index, head ? encode(z) : quantize(z));
                    };
                }
            };
        };
    return device.compile(kernel, options);
}

} // namespace psycles::render::detail::oidn3
