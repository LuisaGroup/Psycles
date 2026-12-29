// SPDX-License-Identifier: Apache-2.0
#include "filter.h"
#include "kernels.h"
#include "model.h"
#include "../../../schedule/memory/oidn3_stripes.h"

#include <luisa/runtime/command_list.h>

#include <array>
#include <stdexcept>

namespace psycles::render::detail::oidn3 {
using namespace luisa::compute;
namespace {
using scheduler::OidnStripe;
using scheduler::OidnStripes;
using Rows = OidnStripe::Rows;

struct Region {
    std::size_t offset{}, words{};
    [[nodiscard]] auto view(const Words &storage) const { return storage.view(offset, words); }
};

struct Plan {
    luisa::uint2 size{}, padded{}, bins{};
    OidnStripes stripes;
    Region spatial, projected;
    std::array<Region, 6> features{};
    std::array<Region, 5> head{}, color{}, filtered{};
    std::size_t words{};

    Plan() = default;
    Plan(unsigned width, unsigned height, unsigned rows) : size{width, height} {
        if (!width || !height || width > 65535u || height > 65535u)
            throw std::invalid_argument{"Invalid OIDN 3 spatial extent"};
        padded = {std::max(64u, (width + 31u) & ~31u), (height + 31u) & ~31u};
        bins = {(width + 15u) / 16u, (height + 15u) / 16u};
        stripes = OidnStripes{padded.y, rows};
        const auto pixels = std::size_t{padded.x} * padded.y;
        if (pixels > 65535ull * 64u * 4u)
            throw std::invalid_argument{"OIDN 3 spatial extent exceeds the single-window dispatch limit"};
        const auto reserve = [&](std::size_t count) {
            Region region{words, count};
            words += (count + 63u) & ~std::size_t{63u};
            return region;
        };

        // The original linear color pyramid starts after the last spatial
        // convolution. Both can use the same contiguous storage.
        const auto band = std::size_t{padded.x} * stripes.rows;
        for (unsigned i = 0; i < 5; ++i)
            color[i] = reserve((std::size_t{padded.x} * stripes.color_rows() >> (2 * i)) * 4);
        spatial = {0, band * 8};
        // The finest filter reads only color[0] and filtered[1]. Its
        // output can overwrite the other four levels of the color pyramid.
        filtered[0] = {color[1].offset, band * 4};
        words = std::max({words, spatial.words, filtered[0].offset + filtered[0].words});
        // The finest prediction follows the last use of projected features.
        projected = head[0] = reserve(band * blocks[9].head / 16);
        for (unsigned i = 0; i < 6; ++i) {
            const auto level = std::min(4u, i);
            const auto w = padded.x >> (level + 1);
            features[i] = reserve(std::size_t{w} * stripes.feature_rows(level) * blocks[i].input / 4);
        }
        for (unsigned i = 1; i < 5; ++i) {
            head[i] = reserve((band >> (2 * i)) * blocks[9 - i].head / 16);
            filtered[i] = reserve(std::size_t{padded.x >> i} * stripes.filtered_rows(i) * 4);
        }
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

    void network(CommandList &commands, const OidnStripe &stripe) const {
        const auto spatial = plan.spatial.view(arena);
        const auto projected = plan.projected.view(arena);
        for (unsigned i = 0; i < layers.size(); ++i) {
            const unsigned level = i < 5 ? i : 9 - i;
            const auto size = plan.padded >> (level + 1u);
            const auto &block = layers[i];
            const auto ring = plan.stripes.feature_rows(level);
            const auto input = plan.features[i == 5 ? 5 : level].view(arena);
            const auto write_features = [&](const auto &shader, auto src, auto dst, Rows rows,
                                            unsigned scale, unsigned channels) {
                const auto width = plan.padded.x >> (scale + 1);
                const auto capacity = plan.stripes.feature_rows(scale);
                const auto dims = luisa::make_uint4(width, rows.count(), rows.first, capacity);
                const auto work = std::min(width * rows.count(), 65535u * 16u);
                commands << shader(src, dst, dims).dispatch(channels / 4, work);
            };

            // Merge into a skip only after its last encoder read. The
            // decoder still needs the preceding two rows on the next step.
            if (i >= 6) {
                const auto added = stripe.decoder(level + 1).doubled();
                if (added.count()) {
                    write_features(kernels.add, i == 6 ? spatial : projected, input,
                                   added, level, block.spatial.input);
                }
            }
            const auto rows = i < 4 ? stripe.encoder(level + 1).doubled()
                            : i == 4 ? stripe.feature(4, 2) : stripe.decoder(level);
            if (!rows.count()) continue;
            const auto pixels = size.x * rows.count();
            const auto conv = [&](const Conv &shader, const Layer &layer, auto src, auto dst, unsigned dst_ring) {
                const auto shape = luisa::make_uint4(size.x, size.y, layer.input / 16, layer.output / 4);
                const auto offsets = luisa::make_uint2(layer.weights, layer.params);
                const auto region = luisa::make_uint4(rows.first, pixels, ring, dst_ring);
                commands << shader(src.template as<luisa::uint4>(), dst, weights, params,
                                   shape, offsets, region).dispatch(shape.w, (pixels + 3u) / 4u);
            };
            if (i == 4) {
                conv(kernels.spatial, block.spatial, input, plan.features[5].view(arena), ring);
                continue;
            }
            conv(kernels.spatial, block.spatial, input, spatial, 0u);
            if (block.expansion.output) {
                const auto &first = block.expansion;
                const auto &last = block.projection.output ? block.projection : block.head;
                const auto shape = luisa::make_uint4(first.input / 16, first.output / 4, last.output / 4, pixels);
                const auto offsets = luisa::make_uint4(first.weights, first.params, last.weights, last.params);
                const auto &shader = block.projection.output ? kernels.residual : kernels.final_head;
                commands << shader(spatial.as<luisa::uint4>(), projected, weights, params, shape, offsets, last.residual)
                                .dispatch(32u, ((pixels + 15u) / 16u) * 4u);
            }
            if (block.head.output && i != 9) {
                conv(kernels.predict, block.head, i == 5 ? spatial : projected, plan.head[level].view(arena), 0u);
            }
            if (i < 4) {
                write_features(kernels.pool, projected, plan.features[i + 1].view(arena),
                               stripe.encoder(i + 1), i + 1, blocks[i].output);
            }
        }
    }

    [[nodiscard]] auto filtered(unsigned i) const {
        return plan.filtered[i].view(arena).as<luisa::float4>();
    }

    void reconstruct(CommandList &commands, const OidnStripe &stripe, Image combined, luisa::float2 scales) const {
        if (!stripe.decoder(0).count()) return;
        const auto color = [&](unsigned i) { return plan.color[i].view(arena).as<luisa::float4>(); };
        const auto span = stripe.colors();
        const auto dims = luisa::make_uint3(plan.size, span.first);
        commands << kernels.resolve(combined, color(0), dims, scales).dispatch(plan.padded.x, span.count());
        for (unsigned i = 1; i < 5; ++i)
            commands << kernels.average(color(i - 1), color(i)).dispatch(plan.padded.x >> i, span.count() >> i);
        for (unsigned i = 5; i-- > 0;) {
            const auto rows = stripe.decoder(i).doubled();
            const auto size = plan.padded >> i;
            const auto output = i ? size : plan.size;
            const auto end = std::min(output.y, rows.end);
            if (end <= rows.first) continue;
            const auto coarse = i == 4 ? color(i) : filtered(i + 1);
            const auto ring = i == 4 ? 1u : plan.stripes.filtered_rows(i + 1);
            const auto region = luisa::make_uint4(rows.first, span.first >> i, ring,
                                                  i ? plan.stripes.filtered_rows(i) : 0u);
            commands << kernels.reconstruct(color(i), plan.head[i].view(arena), coarse, filtered(i),
                                             size, blocks[9 - i].head / 4, region)
                                 .dispatch(output.x, end - rows.first);
        }
    }
};

Filter::Filter(Device &device, Stream &stream, const std::filesystem::path &path, bool enable_cache)
    : _impl{std::make_unique<Impl>(device, stream, load_model(path), enable_cache)} {}
Filter::~Filter() = default;

std::uint64_t Filter::storage_bytes(unsigned width, unsigned height, unsigned stripe_rows) {
    return Plan{width, height, stripe_rows}.bytes();
}

void Filter::resize(unsigned width, unsigned height, unsigned stripe_rows) {
    auto &d = *_impl;
    const Plan plan{width, height, stripe_rows};
    if (d.plan.size.x == width && d.plan.size.y == height && d.plan.stripes.rows == plan.stripes.rows) return;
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

void Filter::execute(Stream &stream, Image combined, Image albedo, Image normal,
                     unsigned samples, float film_exposure, const Consume &consume) {
    const auto &d = *_impl;
    const auto &k = d.kernels;
    const auto &p = d.plan;
    const auto pixels = p.size.x * p.size.y;
    if (!pixels || !samples || combined.size() < pixels || albedo.size() < pixels || normal.size() < pixels)
        throw std::invalid_argument{"Missing OIDN 3 film data"};
    const auto inv = 1.f / static_cast<float>(samples);
    const auto scales = luisa::make_float2(inv * film_exposure, inv);
    p.stripes.visit([&](const OidnStripe &stripe) {
        const auto output = stripe.decoder(0).doubled();
        // A final flush may cover only padding. Never leave work queued
        // after the consumer has finished the last real output row.
        if (output.first >= p.size.y) return;
        auto commands = CommandList::create(48u);
        if (!stripe.begin) {
            commands << k.luminance(combined, d.bins, p.size, scales.x).dispatch(p.bins)
                     << k.exposure(d.bins, p.bin_count()).dispatch(256u);
        }
        const auto rows = stripe.encoder(0);
        if (rows.count()) {
            const auto slots = (p.padded.x / 2) * p.stripes.feature_rows(0);
            const auto dims = luisa::make_uint4(p.size, rows.first, slots);
            commands << k.embed(combined, albedo, normal, d.params, d.bins,
                                p.features[0].view(d.arena), dims, scales)
                             .dispatch(p.padded.x * 2u, rows.count());
        }
        d.network(commands, stripe);
        d.reconstruct(commands, stripe, combined, scales);
        if (!commands.empty()) stream << commands.commit();
        const auto end = std::min(output.end, p.size.y);
        if (end > output.first && consume) {
            consume(output.first * p.size.x, d.filtered(0).subview(0, (end - output.first) * p.size.x));
        }
    });
}

} // namespace psycles::render::detail::oidn3
