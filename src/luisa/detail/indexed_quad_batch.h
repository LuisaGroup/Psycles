#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace psycles::luisa_backend::detail {

// Admit only independently evaluable jobs. Leave half the live
// host allowance for existing pages, heap growth and allocation transients.
// A missing estimate, one excessive mesh, or unknown memory stays serial.
template<class Estimate>
[[nodiscard]] constexpr std::size_t quad_batch_size(
    std::size_t count, std::size_t workers, std::uint64_t available, Estimate bytes) {
    if (count < 2u || workers < 2u || !available) { return std::min<std::size_t>(count, 1u); }
    auto budget = available / 2u;
    std::size_t n = 0u;
    while (n < std::min(count, workers)) {
        const auto cost = bytes(n);
        if (!cost || cost > budget) { break; }
        budget -= cost;
        ++n;
    }
    return std::max<std::size_t>(1u, n);
}

} // namespace psycles::luisa_backend::detail
