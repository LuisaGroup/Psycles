// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace psycles::luisa_backend::detail {

// A hard admission check for the simultaneous, persistent device-local
// triangle sources and post-hit tables. Excludes BLAS, shared curve data
// outside the SVM, allocation granularity, staging and build scratch. Those
// are separate ledger items. The normal residency planner still chooses
// placement. This optional check never silently discards a table or an object.
class PersistentMeshBudget {
    std::uint64_t _used = 0u;
    std::uint64_t _limit;

public:
    explicit PersistentMeshBudget(std::uint64_t limit) noexcept : _limit{limit} {}

    [[nodiscard]] static std::optional<PersistentMeshBudget> parse(const char *mib) {
        if (!mib) { return std::nullopt; }
        std::uint64_t n{};
        const auto end = mib + std::strlen(mib);
        const auto result = std::from_chars(mib, end, n);
        if (result.ec != std::errc{} || result.ptr != end ||
            n > (std::numeric_limits<std::uint64_t>::max() >> 20u)) {
            throw std::invalid_argument("Invalid PSYCLES_OOC_PERSISTENT_MESH_LIMIT_MIB");
        }
        return PersistentMeshBudget{n << 20u};
    }

    [[nodiscard]] static std::optional<PersistentMeshBudget> from_environment() {
        return parse(std::getenv("PSYCLES_OOC_PERSISTENT_MESH_LIMIT_MIB"));
    }

    [[nodiscard]] std::uint64_t used() const noexcept { return _used; }
    [[nodiscard]] std::uint64_t limit() const noexcept { return _limit; }

    void charge(std::uint64_t bytes) {
        if (bytes > _limit - _used) {
            throw std::runtime_error("Persistent local geometry limit exceeded before allocation: " +
                std::to_string(_used) + " + " + std::to_string(bytes) + " > " +
                std::to_string(_limit) + " bytes");
        }
        _used += bytes;
    }
};

} // namespace psycles::luisa_backend::detail
