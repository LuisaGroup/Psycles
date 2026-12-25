/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "allocation.h"

#include <psycles/platform/vector_math.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::detail {

using namespace luisa::compute;
using namespace compiler::svm;
using platform::vector_math::average;

ClosurePool::Allocation
bsdf_allocate(ShaderData &shader_data,
              Expr<luisa::float3> input_weight) noexcept {
    // A missing array is the host/JIT representation of Cycles' closure-free
    // shader storage: count == left == 0, hence closure_alloc always fails.
    if (shader_data.closure == nullptr) {
        return {.index = 0u, .valid = false};
    }
    auto &pool = *shader_data.closure;
    const Float3 weight = max(input_weight, make_float3(0.0f));
    const Float sample_weight = abs(average(weight));
    const Bool survives_cutoff =
        (sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);
    ClosurePool::Allocation result{.index = 0u, .valid = false};
    $if (survives_cutoff & (sample_weight > 0.0f)) {
        const auto allocated =
            pool.allocate(static_cast<std::uint32_t>(CLOSURE_NONE_ID), weight);
        result.index = allocated.index;
        result.valid = allocated.valid;
        $if (allocated.valid) {
            pool.set_sample_weight(allocated.index, sample_weight);
        };
    };
    return result;
}

ClosurePool::Allocation bsdf_allocate_typed(
    ShaderData &shader_data, Expr<luisa::float3> input_weight,
    Expr<std::uint32_t> closure_type, Expr<luisa::float3> normal) noexcept {
    if (shader_data.closure == nullptr) {
        return {.index = 0u, .valid = false};
    }
    auto &pool = *shader_data.closure;
    const Float3 weight = max(input_weight, make_float3(0.0f));
    const Float sample_weight = abs(average(weight));
    const Bool survives_cutoff =
        (sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);
    ClosurePool::Allocation result{.index = 0u, .valid = false};
    $if (survives_cutoff & (sample_weight > 0.0f)) {
        const auto allocated = pool.allocate(closure_type, weight);
        result.index = allocated.index;
        result.valid = allocated.valid;
        $if (allocated.valid) {
            pool.set_sample_weight_and_normal(allocated.index, sample_weight,
                                              normal);
        };
    };
    return result;
}

} // namespace psycles::render::shaders::detail
