#pragma once

#include "memory.h"
#include "../../../schedule/memory/buffer_plan.h"
#include "../../../schedule/memory/subpath_frames.h"

#include <luisa/dsl/struct.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace psycles::render::detail {

// Incoming direction points from the receiver towards the caster. The flux
// includes the inverse light, direction and area densities, but not the
// receiver BSDF, the gathering area or the number of emitted photons.
// Position and object identity live in separate contiguous hot float4 arrays
// indexed by CSR cell order so failed distance/receiver checks never fetch
// cold payload words.
struct SurfacePhotonPayload {
    // The w component stores source_shader_flags bit pattern, with no float rounding.
    luisa::float4 incoming_flags{};
    luisa::float4 normal_pad{};
    luisa::float4 flux{};
    // Transmission, reflection, transparent depth and source light.
    luisa::uint4 path{};
};

static_assert(sizeof(SurfacePhotonPayload) == 64u);

// Track-length samples store the incident flux times the reciprocal
// distance PDF. The medium's scattering coefficient belongs to the eye path.
// Position and medium key word live in separate contiguous hot float4 arrays.
struct VolumePhotonPayload {
    luisa::float4 incoming_pad{};
    luisa::float4 flux{};
    // Transmission, reflection, transparent depth and high word of the medium key.
    luisa::uint4 path{};
};
static_assert(sizeof(VolumePhotonPayload) == 48u);

} // namespace psycles::render::detail

LUISA_STRUCT(psycles::render::detail::SurfacePhotonPayload, incoming_flags,
             normal_pad, flux, path){};

LUISA_STRUCT(psycles::render::detail::VolumePhotonPayload,
             incoming_pad, flux, path){};

namespace psycles::render::detail::photon {

using luisa::compute::Buffer;

inline constexpr std::uint32_t kGuidingBlockTris = 64u;
inline constexpr std::uint32_t kGuidingSuperBlocks = 256u;
inline constexpr std::uint32_t kCsrScanBlock = 256u;

// A map has one immutable layout for its lifetime. Disengaged optional
// handles remove the corresponding device resource and recording branch.
struct Buffers {
    enum Counter : unsigned {
        retry, refracted, found_receiver, deposited, reflected, multi, visible,
        gathers, merged, unsupported, volume_through, volume_points, volume_stored,
        volume_visible, volume_gathers, volume_merged, volume_attenuated, volume_multi, counter_count
    };
    struct GuidingDomainBuffers {
        Buffer<luisa::uint> photon_block;
        Buffer<luisa::uint> block_hits;
        Buffer<luisa::uint> block_emitted;
        Buffer<luisa::uint> domain_counts;
        Buffer<float> block_ema;
        Buffer<float> block_weight;
        Buffer<float> super_ema;
        Buffer<float> super_cdf;
        Buffer<float> block_cdf;
        Buffer<float> block_prob;
        Buffer<luisa::float4> totals;
    };
    std::uint32_t photons{};
    std::uint32_t hash_mask{};
    std::uint32_t scan_block_count{};
    std::uint32_t block_count{0u};
    std::uint32_t super_count{0u};
    std::optional<Buffer<luisa::float4>> radiance;
    std::optional<Buffer<luisa::float4>> volume_radiance;
    std::optional<Buffer<luisa::uint>> volume_cell_offsets;
    std::optional<Buffer<luisa::float4>> volume_sorted_hot;
    std::optional<Buffer<luisa::uint>> volume_sorted_id;
    std::optional<Buffer<VolumePhotonPayload>> volume_records;
    std::optional<Buffer<float>> prior_weights;
    std::optional<Buffer<float>> super_prior;
    std::optional<Buffer<luisa::uint2>> caster_tri_cache;
    std::array<std::optional<GuidingDomainBuffers>, 2u> guiding{};
    Buffer<luisa::float2> progress;
    Buffer<luisa::uint> matches;
    Buffer<luisa::uint> cell_offsets;
    Buffer<luisa::float4> sorted_hot;
    Buffer<luisa::uint> sorted_id;
    Buffer<SurfacePhotonPayload> records;
    Buffer<luisa::uint> unsorted_cell;
    Buffer<luisa::float4> unsorted_hot;
    Buffer<luisa::uint> cell_counts;
    Buffer<luisa::uint> scan_block_sums;
    Buffer<luisa::uint> counters;
    scheduler::SubpathFrames frames;
    Buffer<luisa::uint> retry_a;
    Buffer<luisa::uint> retry_b;
    Buffer<luisa::uint> lights;
    Buffer<luisa::float2> light_meta;
    std::uint32_t pixels{};
    std::uint32_t emitters{};
    std::uint32_t cached_triangles{};

    explicit Buffers(const BufferRequest &request) {
        if (!request.config.enabled) { return; }
        if (!request.valid()) {
            throw std::invalid_argument("Invalid SPPM storage domain");
        }
        const auto &config = request.config;
        pixels = static_cast<std::uint32_t>(request.pixels);
        emitters = std::max(1u, static_cast<std::uint32_t>(request.lights));
        photons = config.photons_per_iteration ? config.photons_per_iteration : pixels;
        frames = scheduler::SubpathFrames::plan(request.staged_frames, photons, config.volume);
        const auto cells = std::bit_ceil(photons);
        hash_mask = cells - 1u;
        scan_block_count = 1u + (cells - 1u) / kCsrScanBlock;

        if (request.surface_pass) { radiance.emplace(); }
        if (config.volume) {
            volume_cell_offsets.emplace();
            volume_sorted_hot.emplace();
            volume_sorted_id.emplace();
            volume_records.emplace();
            if (request.volume_pass) { volume_radiance.emplace(); }
        }

        const auto triangles = static_cast<std::uint32_t>(request.caster_triangles);
        if (config.guiding && triangles > kGuidingBlockTris) {
            block_count = 1u + (triangles - 1u) / kGuidingBlockTris;
            super_count = 1u + (block_count - 1u) / kGuidingSuperBlocks;
            prior_weights.emplace();
            super_prior.emplace();
            if (request.surface_receivers) { guiding[0].emplace(); }
            if (config.volume) { guiding[1].emplace(); }
        }
        // Zero candidates selects automatic RIS. Only one explicitly disables it.
        if (triangles && (config.ris_candidates != 1u || block_count)) {
            cached_triangles = triangles;
            caster_tri_cache.emplace();
        }
    }

    [[nodiscard]] core::RenderMemoryPlan plan() const noexcept {
        core::RenderMemoryPlan result;
        visit(*this, scheduler::MeasureBuffers{result});
        return result;
    }

    void reserve(luisa::compute::Device &device) {
        visit(*this, scheduler::ReserveBuffers{device});
    }

private:
    template<typename Storage, typename Visit>
    static void visit(Storage &b, Visit request) {
        if (!b.pixels) { return; }
        const auto cells = b.hash_mask + 1u;
        request(b.progress, b.pixels);
        request(b.matches, b.pixels);
        request(b.cell_offsets, cells + 1u);
        request(b.sorted_hot, b.photons);
        request(b.sorted_id, b.photons);
        request(b.records, b.photons);
        request(b.unsorted_cell, b.photons);
        request(b.unsorted_hot, b.photons);
        request(b.cell_counts, cells);
        request(b.scan_block_sums, b.scan_block_count);
        request(b.counters, counter_count);
        if (!b.frames.capacity) {
            request(b.retry_a, b.photons);
            request(b.retry_b, b.photons);
        }
        request(b.lights, b.emitters);
        request(b.light_meta, b.emitters);
        if (b.radiance) { request(*b.radiance, b.pixels); }
        if (b.volume_records) {
            request(*b.volume_cell_offsets, cells + 1u);
            request(*b.volume_sorted_hot, b.photons);
            request(*b.volume_sorted_id, b.photons);
            request(*b.volume_records, b.photons);
            if (b.volume_radiance) { request(*b.volume_radiance, b.pixels); }
        }
        if (b.block_count) {
            request(*b.prior_weights, b.block_count);
            request(*b.super_prior, b.super_count);
            for (auto &domain : b.guiding) {
                if (!domain) { continue; }
                request(domain->photon_block, b.photons);
                request(domain->block_hits, b.block_count);
                request(domain->block_emitted, b.block_count);
                request(domain->domain_counts, 2u);
                request(domain->block_ema, b.block_count);
                request(domain->block_weight, b.block_count);
                request(domain->super_ema, b.super_count);
                request(domain->super_cdf, b.super_count);
                request(domain->block_cdf, b.block_count);
                request(domain->block_prob, b.block_count);
                request(domain->totals, 2u);
            }
        }
        if (b.caster_tri_cache) { request(*b.caster_tri_cache, b.cached_triangles); }
    }
};

} // namespace psycles::render::detail::photon
