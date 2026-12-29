// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <luisa/dsl/syntax.h>

namespace psycles::render::detail::oidn3 {
inline luisa::compute::UInt4 unpack(const luisa::compute::UInt &v) {
    return luisa::compute::make_uint4(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u, v >> 24u);
}

inline luisa::compute::UInt pack(const luisa::compute::UInt4 &v) {
    return v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u);
}

inline luisa::compute::UInt quantize(const luisa::compute::Float4 &v) {
    using namespace luisa::compute;
    return pack(cast<luisa::uint4>(rint(clamp(v, 0.f, 255.f))));
}
} // namespace psycles::render::detail::oidn3
