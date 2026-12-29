// Spatial KPU-Net, adapted from RenderKit/oidn b5a6e467, training/{color,model,filtering}.py.
// Copyright 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "kernels.h"
#include "packed.h"
#include <cmath>

namespace psycles::render::detail::oidn3 {
using namespace luisa::compute;
namespace {

Float3 pu(const Float3 &x) {
    const auto low = 1412.83765f * x;
    const auto mid = 1.64593172f * pow(x, 0.431384981f) - 0.00294139609f;
    const auto high = 0.192653254f * log(x + 0.00626026094f) + 0.998620152f;
    const float norm = 0.192653254f * std::log(65504.f + 0.00626026094f) + 0.998620152f;
    return select(select(high, mid, x <= 0.0322087631f), low, x <= 1.57945760e-6f) * (1.f / norm);
}

void bin_luminance(BufferFloat4 film, BufferFloat2 bins, UInt2 size, Float scale) {
    set_block_size(8u, 8u);
    const auto pos = dispatch_id().xy();
    const auto grid = dispatch_size().xy();
    const auto first = pos * size / grid;
    const auto end = (pos + 1u) * size / grid;
    Float sum = 0.f;
    $for (y, first.y, end.y) {
        $for (x, first.x, end.x) {
            const auto rgb = max(film.read(y * size.x + x).xyz() * scale, 0.f);
            sum += dot(rgb, make_float3(0.212671f, 0.715160f, 0.072169f));
        };
    };
    const auto mean = sum / cast<float>((end.x - first.x) * (end.y - first.y));
    bins.write(pos.y * grid.x + pos.x,
               select(make_float2(0.f), make_float2(log2(max(mean, 1.e-8f)), 1.f), mean > 1.e-8f));
}

void reduce_exposure(BufferFloat2 bins, UInt count) {
    set_block_size(256u);
    Shared<luisa::float2> partial{256u};
    const auto lane = thread_x();
    Float2 pair = make_float2(0.f);
    $for (i, lane, count, 256u) { pair += bins.read(i); };
    partial[lane] = pair;
    for (unsigned stride = 128; stride; stride /= 2) {
        sync_block();
        $if (lane < stride) { partial[lane] = partial[lane] + partial[lane + stride]; };
    }
    $if (lane == 0u) {
        const auto total = partial[0u];
        const auto exposure = 0.18f * exp2(-total.x / max(total.y, 1.f));
        bins.write(0u, make_float2(select(1.f, exposure, total.y > 0.f), 0.f));
    };
}

// Threads cooperate in groups of four to unshuffle a 2x2 pixel footprint.
// All padded pixels have zero network inputs, including the encoded normal.
void input_embedding(BufferFloat4 film, BufferFloat4 albedo, BufferFloat4 normal,
                     BufferFloat4 params, BufferFloat2 bins, BufferUInt output,
                     UInt4 dims, Float2 scales) {
    set_block_size(64u, 1u);
    Shared<unsigned> tile{64u * 8u};
    const auto p = (dispatch_y() * dispatch_size_x() + dispatch_x()) >> 2u;
    const auto lane = thread_x();
    const auto width = dispatch_size_x() >> 2u;
    const auto x = (p % width) * 2u + (lane & 1u);
    const auto y = (p / width + dims.z) * 2u + ((lane >> 1u) & 1u);
    const auto slot = (p + dims.z * width) % dims.w;
    Float3 rgb, alb, nrm;
    $if ((x < dims.x) & (y < dims.y)) {
        const auto pixel = y * dims.x + x;
        rgb = pu(max(film.read(pixel).xyz() * scales.x, 0.f) * bins.read(0u).x);
        alb = clamp(albedo.read(pixel).xyz() * scales.y, 0.f, 1.f);
        nrm = clamp(normal.read(pixel).xyz() * scales.y, -1.f, 1.f) * 0.5f + 0.5f;
    };
    Float4 features[8];
    for (unsigned c = 0; c < 8; ++c) features[c] = params.read(192u + 64u * 8u + c);
    $for (i, 64u) {
        const auto wa = params.read(i * 3u);
        const auto wb = params.read(i * 3u + 1u);
        const auto wc = params.read(i * 3u + 2u);
        const auto v = max(0.f, dot(wa.xyz(), rgb) + dot(wb.xyz(), alb) + dot(wc.xyz(), nrm) + wa.w);
        for (unsigned c = 0; c < 8; ++c) {
            features[c] += v * params.read(192u + i * 8u + c);
        }
    };
    for (unsigned c = 0; c < 8; ++c) tile[64u * c + lane] = quantize(features[c]);
    sync_block();
    const auto shift = (lane & 3u) * 8u;
    for (unsigned c = 0; c < 8; ++c) {
        const auto base = 64u * c + (lane & ~3u);
        UInt word = 0u;
        for (unsigned j = 0; j < 4; ++j)
            word |= ((tile[base + j] >> shift) & 255u) << (j * 8u);
        output.write(slot * 32u + 4u * c + (lane & 3u), word);
    }
}

void max_pool(BufferUInt src, BufferUInt dst, UInt4 dim) {
    set_block_size(8u, 16u);
    const auto stride = dispatch_size_x();
    $for (pixel, dispatch_y(), dim.x * dim.y, dispatch_size_y()) {
        const auto first = ((pixel / dim.x) * 4u * dim.x + 2u * (pixel % dim.x)) * stride + dispatch_x();
        const auto last = first + 2u * dim.x * stride;
        const auto v = max(max(unpack(src.read(first)), unpack(src.read(first + stride))),
                           max(unpack(src.read(last)), unpack(src.read(last + stride))));
        const auto slot = (pixel + dim.z * dim.x) % (dim.w * dim.x);
        dst.write(slot * stride + dispatch_x(), pack(v));
    };
}

void upsample_add(BufferUInt src, BufferUInt skip, UInt4 dim) {
    set_block_size(8u, 16u);
    const auto stride = dispatch_size_x();
    $for (pixel, dispatch_y(), dim.x * dim.y, dispatch_size_y()) {
        const auto j = ((pixel / dim.x) >> 1u) * (dim.x >> 1u) + ((pixel % dim.x) >> 1u);
        const auto slot = (pixel + dim.z * dim.x) % (dim.w * dim.x);
        const auto i = slot * stride + dispatch_x();
        const auto sum = unpack(src.read(j * stride + dispatch_x())) + unpack(skip.read(i));
        skip.write(i, pack(min(sum, 255u)));
    };
}

void resolve_film(BufferFloat4 input, BufferFloat4 output, UInt3 size, Float2 scales) {
    set_block_size(16u, 8u);
    const auto pos = min(make_uint2(dispatch_x(), dispatch_y() + size.z), size.xy() - 1u);
    const auto sample = input.read(pos.y * size.x + pos.x);
    const auto rgb = clamp(sample.xyz() * scales.x, 0.f, 65504.f);
    const auto alpha = clamp(1.f - sample.w * scales.y, 0.f, 1.f);
    output.write(dispatch_y() * dispatch_size_x() + dispatch_x(), make_float4(rgb, alpha));
}

void average_pool(BufferFloat4 src, BufferFloat4 dst) {
    set_block_size(16u, 8u);
    const auto stride = 2u * dispatch_size_x();
    const auto first = (dispatch_y() * stride + dispatch_x()) * 2u;
    const auto sum = src.read(first) + src.read(first + 1u) +
                     src.read(first + stride) + src.read(first + stride + 1u);
    dst.write(dispatch_y() * dispatch_size_x() + dispatch_x(), 0.25f * sum);
}

Float decode(const UInt &code) {
    const auto bits = code & 127u;
    const auto magnitude = select(((bits + 125u * 16u) << 19u).as<float>(),
                                  cast<float>(bits) * (1.f / 32.f), bits < 16u);
    return select(magnitude, -magnitude, (code & 128u) != 0u);
}

void reconstruct_level(BufferFloat4 color, BufferUInt features, BufferFloat4 coarse,
                       BufferFloat4 dst, UInt2 padded, UInt channels, UInt4 rows) {
    set_block_size(16u, 8u);
    const auto x = dispatch_x();
    const auto y = dispatch_y() + rows.x;
    const auto source = (y - rows.y) * padded.x + x;
    const auto base = ((dispatch_y() >> 1u) * (padded.x >> 1u) + (x >> 1u)) * channels;
    const auto shift = ((y & 1u) * 2u + (x & 1u)) * 8u;
    const auto logit = [&](UInt k) { return decode((features.read(base + k) >> shift) & 255u); };
    // E3M4 bounds logits by 62. Even 25 HDR taps at exp(62) fit FP32.
    Float3 fine = make_float3(0.f);
    Float sum = 0.f;
    $for (k, 25u) {
        const auto i = min(max(x + k % 5u, 2u) - 2u, padded.x - 1u);
        const auto j = min(max(y + k / 5u, 2u) - 2u, padded.y - 1u);
        const auto w = exp(logit(k));
        fine += color.read((j - rows.y) * padded.x + i).xyz() * w;
        sum += w;
    };
    fine /= sum;
    $if (channels == 30u) {
        Float3 up = make_float3(0.f);
        sum = 0.f;
        for (unsigned k = 0; k < 4; ++k) {
            // floor((pixel - 1) / 2) + tap, with border replication.
            const auto i = min((max(x + 2u * (k % 2u), 1u) - 1u) >> 1u, (padded.x >> 1u) - 1u);
            const auto j = min((max(y + 2u * (k / 2u), 1u) - 1u) >> 1u, (padded.y >> 1u) - 1u);
            const auto w = exp(logit(25u + k));
            up += coarse.read((j % rows.z) * (padded.x >> 1u) + i).xyz() * w;
            sum += w;
        }
        fine += (up / sum - fine) / (1.f + exp(-logit(29u)));
    };
    const auto slot = select(dispatch_y(), y % max(rows.w, 1u), rows.w != 0u);
    dst.write(slot * dispatch_size_x() + x, make_float4(fine, color.read(source).w));
}
} // namespace

Kernels::Kernels(Device &device, bool enable_cache) {
    const ShaderOption options{.enable_cache = enable_cache};
    luminance = device.compile(Kernel2D{bin_luminance}, options);
    exposure = device.compile(Kernel1D{reduce_exposure}, options);
    embed = device.compile(Kernel2D{input_embedding}, options);
    pool = device.compile(Kernel2D{max_pool}, options);
    add = device.compile(Kernel2D{upsample_add}, options);
    resolve = device.compile(Kernel2D{resolve_film}, options);
    average = device.compile(Kernel2D{average_pool}, options);
    reconstruct = device.compile(Kernel2D{reconstruct_level}, options);
    spatial = compile_conv(device, Operation::spatial, options);
    residual = compile_pointwise(device, false, options);
    final_head = compile_pointwise(device, true, options);
    predict = compile_conv(device, Operation::predict, options);
}

} // namespace psycles::render::detail::oidn3
