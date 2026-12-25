#pragma once

#include <psycles/io/progressive_pixel_probe.h>
#include <psycles/render/schedule/diagnostics.h>

#include <cstdint>
#include <filesystem>
#include <span>

namespace psycles::apps::blender {

[[nodiscard]] bool write_raw_path_trace(const render::PathTrace &trace,
                          const std::filesystem::path &path);

[[nodiscard]] bool write_surface_closure_count_histogram(
    const render::SurfaceClosureCountHistogram &histogram,
    const std::filesystem::path &path);

[[nodiscard]] bool write_sample_chunk_probe(
    const std::filesystem::path &path, std::uint32_t pixel_x,
    std::uint32_t pixel_y, std::uint32_t total_samples,
    std::span<const io::ProgressiveSampleChunk> records);

} // namespace psycles::apps::blender
