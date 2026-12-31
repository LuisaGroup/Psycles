// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "medium.h"
#include "../../../schedule/coro/residency.h"

namespace psycles::render::detail::bidir {

struct BidirSurfaceContextOptions;

// A connection skips only its exact hardware endpoints. Shadow shaders
// receive the incident path's counters and the shared shadow visibility.
[[nodiscard]] Float3 connection_transmittance_with_visibility(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Var<luisa::compute::Ray> &ray, UInt source_instance, UInt source_primitive,
    UInt target_instance, UInt target_primitive, const SurfaceHistory &history,
    std::uint32_t visibility_mask,
    const BidirSurfaceContextOptions &options, EdgeAddress address) noexcept;

[[nodiscard]] Float3 connection_transmittance(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Var<luisa::compute::Ray> &ray, UInt source_instance, UInt source_primitive,
    UInt target_instance, UInt target_primitive, const SurfaceHistory &history,
    const BidirSurfaceContextOptions &options, EdgeAddress address) noexcept;

[[nodiscard]] Float3 connection_transmittance(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Float3 &start, const Float3 &normal, UInt source_instance, UInt source_primitive,
    const Float3 &end, UInt target_instance, UInt target_primitive, Bool infinite,
    const SurfaceHistory &history,
    const BidirSurfaceContextOptions &options, EdgeAddress address) noexcept;

} // namespace psycles::render::detail::bidir
