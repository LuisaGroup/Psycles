// SPDX-License-Identifier: Apache-2.0
#include "filter.h"
#include "kernels.h"
#include "model.h"

#include <luisa/runtime/command_list.h>

#include <array>
#include <stdexcept>

namespace psycles::render::detail::oidn3 {
using namespace luisa::compute;
namespace {

struct Region {
    std::size_t offset{}, words{};
    [[nodiscard]] auto view(const Words &storage) const { return storage.view(offset, words); }
};

// A and B are the spatial and expansion tensors. Once all five heads
// are ready, the same regions hold the output and input color pyramids.
// The projection tensor dies before the finest head is produced.
struct Plan {
    luisa::uint2 size{}, padded{}, bins{};
    Region a, b;
    std::array<Region, 4> skip{};
    std::array<Region, 5> head{}, color{}, filtered{};
    std::size_t words{};

    Plan() = default;
    Plan(unsigned width, unsigned height) : size{width, height} {
        if (!width || !height || width > 65535u || height > 65535u)
            throw std::invalid_argument{"Invalid OIDN 3 spatial extent"};
        padded = {std::max(64u, (width + 31u) & ~31u), (height + 31u) & ~31u};
        bins = {(width + 15u) / 16u, (height + 15u) / 16u};
        const auto pixels = std::size_t{padded.x} * padded.y;
        // The largest convolution grid has one group per 64 half-resolution pixels.
        if (pixels > 65535ull * 64u * 4u)
            throw std::invalid_argument{"OIDN 3 spatial extent exceeds the single-window dispatch limit"};
        const auto reserve = [](std::size_t &offset, std::size_t count) {
            Region region{offset, count};
            offset += (count + 63u) & ~std::size_t{63u};
            return region;
        };
        a = reserve(words, pixels * 8);
        b = reserve(words, pixels * 120 / 16);
        auto input = b.offset + b.words;
        auto output = a.offset;
        for (unsigned level = 0; level < 5; ++level) {
            const auto n = pixels >> (2u * level);
            if (level < 4) skip[level] = reserve(words, n * blocks[level].input / 16);
            head[level] = level == 0 ? b : reserve(words, n * blocks[9 - level].head / 16);
            color[level] = reserve(output, n * 4);
            filtered[level] = reserve(input, n * 4);
        }
        if (input > skip[0].offset + skip[0].words || output > a.offset + a.words ||
            head[0].words < pixels * 6)
            throw std::logic_error{"Invalid OIDN 3 workspace layout"};
    }

    [[nodiscard]] unsigned bin_count() const { return bins.x * bins.y; }
    [[nodiscard]] std::uint64_t bytes() const {
        return words * sizeof(unsigned) + bin_count() * sizeof(luisa::float2) +
               model_size.weights * sizeof(luisa::uint4) + model_size.params * sizeof(luisa::float4);
    }
};
} // namespace

struct Filter::Impl {
    Device device;
    Kernels kernels;
    std::array<PackedBlock, 10> layers;
    Quads weights;
    Pixels params;
    Plan plan;
    Words arena;
    Bins bins;

    Impl(Device &dev, Stream &stream, const Model &model, bool enable_cache)
        : device{dev.impl_shared()}, kernels{device, enable_cache}, layers{model.layers},
          weights{device.create_buffer<luisa::uint4>(model_size.weights)},
          params{device.create_buffer<luisa::float4>(model_size.params)} {
        stream << weights.copy_from(model.weights.data()) << params.copy_from(model.params.data())
               << synchronize();
    }

    void network(CommandList &commands) const {
        const auto a = plan.a.view(arena);
        const auto b = plan.b.view(arena);
        const auto projection = b;
        auto input = plan.skip[0].view(arena);
        for (unsigned i = 0; i < layers.size(); ++i) {
            const unsigned level = i < 5 ? i : 9 - i;
            const auto size = plan.padded >> (level + 1u);
            const auto pixels = size.x * size.y;
            const auto &block = layers[i];
            if (i >= 6) {
                const auto skip = plan.skip[level].view(arena);
                commands << kernels.add(input, skip, size)
                                .dispatch(block.spatial.input / 4, std::min(pixels, 65535u * 16u));
                input = skip;
            }
            const auto conv = [&](const Conv &shader, const Layer &layer, auto src, auto dst) {
                const auto shape = luisa::make_uint4(size.x, size.y, layer.input / 16, layer.output / 4);
                const auto offsets = luisa::make_uint2(layer.weights, layer.params);
                const auto residual = layer.residual != 0.f ? a : src;
                commands << shader(src.template as<luisa::uint4>(), dst, residual, weights, params,
                                   shape, offsets, layer.residual)
                                .dispatch(shape.w, (pixels + 3u) / 4u);
            };
            const auto spatial = i == 4 ? projection : a;
            conv(kernels.spatial, block.spatial, input, spatial);
            input = spatial;
            if (block.expansion.output) {
                const auto &first = block.expansion;
                const auto &last = block.projection.output ? block.projection : block.head;
                const auto shape = luisa::make_uint4(first.input / 16, first.output / 4, last.output / 4, pixels);
                const auto offsets = luisa::make_uint4(first.weights, first.params, last.weights, last.params);
                const auto &shader = block.projection.output ? kernels.residual : kernels.final_head;
                commands << shader(a.as<luisa::uint4>(), b, weights, params, shape, offsets, last.residual)
                                .dispatch(32u, ((pixels + 15u) / 16u) * 4u);
                input = b;
            }
            if (block.head.output && i != 9) {
                conv(kernels.predict, block.head, input, plan.head[level].view(arena));
            }
            if (i < 4) {
                // The last encoder pool fits B, whose expansion has been projected.
                const auto pooled = i == 3 ? a : plan.skip[i + 1].view(arena);
                commands << kernels.pool(input, pooled, size >> 1u)
                                .dispatch(blocks[i].output / 4, std::min(pixels / 4, 65535u * 16u));
                input = pooled;
            }
        }
    }
};

Filter::Filter(Device &device, Stream &stream, const std::filesystem::path &path, bool enable_cache)
    : _impl{std::make_unique<Impl>(device, stream, load_model(path), enable_cache)} {}
Filter::~Filter() = default;

std::uint64_t Filter::storage_bytes(unsigned width, unsigned height) {
    return Plan{width, height}.bytes();
}

void Filter::resize(unsigned width, unsigned height) {
    auto &d = *_impl;
    const Plan plan{width, height};
    if (d.plan.size.x == width && d.plan.size.y == height) return;
    // Drop old allocations before replacement. No extra retained capacity.
    d.plan = {};
    d.arena = {};
    d.bins = {};
    auto arena = d.device.create_buffer<unsigned>(plan.words);
    auto bins = d.device.create_buffer<luisa::float2>(plan.bin_count());
    d.arena = std::move(arena);
    d.bins = std::move(bins);
    d.plan = plan;
}

Filter::Image Filter::execute(Stream &stream, Image combined, Image albedo, Image normal,
                              unsigned samples, float film_exposure) {
    const auto &d = *_impl;
    const auto &k = d.kernels;
    const auto &p = d.plan;
    const auto pixels = p.size.x * p.size.y;
    if (!pixels || !samples || combined.size() < pixels || albedo.size() < pixels || normal.size() < pixels)
        throw std::invalid_argument{"Missing OIDN 3 film data"};
    const auto inv = 1.f / static_cast<float>(samples);
    const auto scales = luisa::make_float2(inv * film_exposure, inv);
    const auto dims = luisa::make_uint4(p.size, p.padded);
    const auto color = [&](unsigned i) { return p.color[i].view(d.arena).as<luisa::float4>(); };
    const auto filtered = [&](unsigned i) { return p.filtered[i].view(d.arena).as<luisa::float4>(); };
    CommandList commands;
    commands << k.luminance(combined, d.bins, p.size, scales.x).dispatch(p.bins)
             << k.exposure(d.bins, p.bin_count()).dispatch(256u)
             << k.embed(combined, albedo, normal, d.params, d.bins,
                        p.skip[0].view(d.arena), dims, scales).dispatch(p.padded.x * 2u, p.padded.y / 2u);
    d.network(commands);
    commands << k.resolve(combined, color(0), p.size, scales).dispatch(p.padded);
    for (unsigned i = 1; i < 5; ++i)
        commands << k.average(color(i - 1), color(i)).dispatch(p.padded >> i);
    for (unsigned i = 5; i-- > 0;) {
        const auto size = p.padded >> i;
        const auto coarse = i == 4 ? color(i) : filtered(i + 1);
        commands << k.reconstruct(color(i), p.head[i].view(d.arena), coarse, filtered(i), size,
                                  blocks[9 - i].head / 4).dispatch(i == 0 ? p.size : size);
    }
    stream << commands.commit();
    return filtered(0).subview(0, pixels);
}

} // namespace psycles::render::detail::oidn3
