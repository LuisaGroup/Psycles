#pragma once

#include <cstdint>
#include <span>

namespace luisa::compute { class Device; }

namespace psycles::luisa_backend::detail {

struct CurveBlasStats {
  std::uint64_t count{}, compacted{}, buffer_bytes{};
  std::uint64_t build_buffer_bytes{}, scratch_bytes{};
};

// Read only after the batch's existing completion fence. Return zero counts
// when the backend cannot provide these measurements.
[[nodiscard]] CurveBlasStats curve_blas_stats(luisa::compute::Device &device,
                                              std::span<const std::uint64_t> handles);

} // namespace psycles::luisa_backend::detail
