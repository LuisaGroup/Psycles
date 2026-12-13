#pragma once

#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/procedural_primitive.h>

#include <cstdint>
#include <limits>

namespace psycles::luisa_backend::detail {

struct CurveBlasStats {
  std::uint64_t count{}, compacted{}, buffer_bytes{};
  std::uint64_t estimated{}, build_buffer_bytes{}, scratch_bytes{};

  // Observe after the existing completion fence, before releasing bounds.
  // A device may expose prebuild sizes without live allocation accounting.
  void observe(const luisa::compute::Device &device,
               const luisa::compute::ProceduralPrimitive &primitive) noexcept {
    const auto storage = primitive.storage_info();
    if (storage.storage_bytes) {
      ++count;
      compacted += storage.compacted;
      buffer_bytes += storage.storage_bytes;
    }
    const auto primitives = storage.primitive_count ?
        storage.primitive_count : primitive.aabb_count_per_motion_keyframe();
    if (!primitives || primitives > std::numeric_limits<std::uint32_t>::max()) { return; }
    const auto sizes = luisa::compute::Accel::query_dynamic_sizes(
        device, static_cast<std::uint32_t>(primitives), true, true, false);
    if (sizes.storage_bytes) {
      ++estimated;
      build_buffer_bytes += sizes.storage_bytes;
      scratch_bytes += sizes.build_scratch_bytes;
    }
  }
};

} // namespace psycles::luisa_backend::detail
