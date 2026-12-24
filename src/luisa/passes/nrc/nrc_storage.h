#pragma once

#include <cstdint>

namespace psycles::luisa_backend::detail::nrc {

// Requested device payload only. Excludes heap alignment, kernel binaries,
// host staging and the caller's film. A stream may retain replaced buffers.
struct NrcStoragePlan {
  std::uint64_t current{};
  std::uint64_t additional{};
  std::uint64_t retained{};

  constexpr void request(std::uint64_t existing, std::uint64_t required) noexcept {
    current += existing;
    if (existing < required) {
      additional += required;
      retained += required;
    } else {
      retained += existing;
    }
  }

  [[nodiscard]] constexpr std::uint64_t peak() const noexcept {
    return current + additional;
  }
};

} // namespace psycles::luisa_backend::detail::nrc
