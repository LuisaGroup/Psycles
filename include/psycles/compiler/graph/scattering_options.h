// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace psycles::compiler::cycles_svm::scattering_options {

// The sample-count word in the scattering SVM node and its auxiliary
// closure slot is limited to INT32_MAX. Its high bit is a model option,
// never part of the random walk sample count. Old streams have it clear.
inline constexpr std::uint32_t multi_ggx = 0x80000000u;
inline constexpr std::uint32_t sample_count = 0x7fffffffu;

} // namespace psycles::compiler::cycles_svm::scattering_options
