// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace psycles::render::detail::ris {

// The caller owns the payload, rejection rules and random stream. The
// selection test uses the inclusive weight and a half-open uniform draw.
// Keeping the multiplication on this side of the comparison also preserves
// rounded boundary decisions in recorded device code.
[[nodiscard]] inline auto replaces(const auto &sum, const auto &weight, const auto &u) noexcept {
  return u * sum < weight;
}

// Stream a candidate only where the estimator consumes a draw. In particular,
// ReSTIR skips invalid proposals while PT hashes the candidate index itself.
[[nodiscard]] inline auto update(auto &sum, const auto &weight, auto &&draw) noexcept {
  sum += weight;
  return replaces(sum, weight, draw());
}

// The selected target and the original proposal count must both be positive.
// Rejected candidates still count towards the proposal budget.
[[nodiscard]] inline auto normalization(
    const auto &sum, const auto &count, const auto &target) noexcept {
  return sum / (count * target);
}

} // namespace psycles::render::detail::ris
