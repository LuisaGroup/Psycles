/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/platform/device_feature_dsl.h> through the Psycles::luisa target."
#endif

#include <cstdint>

#include <luisa/dsl/sugar.h>

#include <psycles/core/device/recording.h>
#include <psycles/platform/device_features.h>

namespace psycles::platform {

// Recording-time host branch for the CUDA-only L2 prefetch hint
// (`prefetch.global.L2`). Prefetch changes no state: when the active
// core::device::FeatureSet has `prefetch_l2` disabled (the default, and always on
// non-CUDA backends) nothing at all is recorded. The assertion in front of the
// Luisa call gives runtime protection in addition to Luisa's compile-time
// unsupported(...) stubs on other backends.

inline void
maybe_prefetch_l2(const luisa::compute::Expr<std::uint64_t> &device_address) noexcept {
  const auto &features = core::device::active_features();
  if (!features.prefetch_l2) {
    return;
  }
  assert_cuda_only_feature_allowed(features.probed_prefetch_l2,
                                   "prefetch_l2");
  luisa::compute::prefetch_l2(device_address);
}

template<typename T>
inline void maybe_prefetch_l2(
    const luisa::compute::Expr<luisa::compute::Buffer<T>> &buffer,
    const luisa::compute::Expr<std::uint32_t> &element_index) noexcept {
  if (!core::device::active_features().prefetch_l2) {
    return;
  }
  using namespace luisa::compute;
  maybe_prefetch_l2(buffer.device_address() +
                    cast<std::uint64_t>(element_index) *
                        static_cast<std::uint64_t>(sizeof(T)));
}

template<typename T>
inline void maybe_prefetch_l2(
    const luisa::compute::Buffer<T> &buffer,
    const luisa::compute::Expr<std::uint32_t> &element_index) noexcept {
  if (!core::device::active_features().prefetch_l2) {
    return;
  }
  maybe_prefetch_l2(luisa::compute::Expr<luisa::compute::Buffer<T>>{buffer},
                    element_index);
}

template<typename T>
inline void maybe_prefetch_l2(
    const luisa::compute::BufferView<T> &buffer,
    const luisa::compute::Expr<std::uint32_t> &element_index) noexcept {
  if (!core::device::active_features().prefetch_l2) {
    return;
  }
  maybe_prefetch_l2(luisa::compute::Expr<luisa::compute::Buffer<T>>{buffer},
                    element_index);
}

} // namespace psycles::platform
