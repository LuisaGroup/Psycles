#pragma once

#include <psycles/render/volumes/volume_majorant_hierarchy.h>
#include <luisa/runtime/buffer.h>

#include <cstdint>

namespace psycles::luisa_backend::detail {

struct VolumeMajorantRuntime {
    bool all_extinction_bounds{false};
    luisa::compute::Buffer<VolumeMajorantNodeGpu> node_buffer;
    luisa::compute::Buffer<VolumeMajorantRootGpu> root_buffer;
    luisa::compute::Buffer<VolumeMajorantRootRangeGpu> range_buffer;
    std::uint32_t root_count{};
    std::uint32_t node_count{};
    std::uint32_t range_count{};
    std::uint32_t world_range{~0u};
};

}// namespace psycles::luisa_backend::detail
