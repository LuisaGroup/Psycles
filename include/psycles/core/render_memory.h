// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace psycles::core {

// Payload bytes for disjoint allocations with overlapping lifetimes.
// A growing buffer needs a full replacement while the old buffer is in flight.
// Smaller requests reuse the existing capacity. Overflow saturates at UINT64_MAX.
struct RenderMemoryPlan {
    std::uint64_t current{};     // Already live before allocation.
    std::uint64_t additional{};  // New allocations, including replacements.
    std::uint64_t retained{};    // Live after replaced buffers retire.

    constexpr void request(std::uint64_t existing, std::uint64_t required) noexcept {
        const bool grow = existing < required;
        merge({existing, grow ? required : 0u, grow ? required : existing});
    }

    [[nodiscard]] constexpr std::uint64_t peak() const noexcept {
        return add(current, additional);
    }

    constexpr void merge(const RenderMemoryPlan &other) noexcept {
        current = add(current, other.current);
        additional = add(additional, other.additional);
        retained = add(retained, other.retained);
    }

private:
    static constexpr std::uint64_t add(std::uint64_t a, std::uint64_t b) noexcept {
        return b > UINT64_MAX - a ? UINT64_MAX : a + b;
    }
};

}// namespace psycles::core
