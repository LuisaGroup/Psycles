/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstdint>
#include <optional>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend {

// Host-side JIT queries. A missing literal must keep the dynamic DSL path.
[[nodiscard]] std::optional<std::uint32_t>
try_const_uint(luisa::compute::Expr<std::uint32_t> expr) noexcept;
[[nodiscard]] std::optional<std::int32_t>
try_const_int(luisa::compute::Expr<std::int32_t> expr) noexcept;
[[nodiscard]] std::optional<float>
try_const_float(luisa::compute::Expr<float> expr) noexcept;

} // namespace psycles::luisa_backend
