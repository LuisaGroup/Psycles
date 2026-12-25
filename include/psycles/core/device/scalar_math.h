// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <luisa/dsl/sugar.h>

namespace psycles::core::device {

// Scalar operations shared by device specializations of portable formulas.
struct ScalarMath {
    using Float = luisa::compute::Float;
    using Bool = luisa::compute::Bool;

    static Float max(Float a, Float b) { return luisa::compute::max(a, b); }
    static Float min(Float a, Float b) { return luisa::compute::min(a, b); }
    static Float sqrt(Float a) { return luisa::compute::sqrt(a); }
    static Float abs(Float a) { return luisa::compute::abs(a); }
    static Float exp(Float a) { return luisa::compute::exp(a); }
    static Float pick(Bool c, Float yes, Float no) { return luisa::compute::select(no, yes, c); }
};

} // namespace psycles::core::device
