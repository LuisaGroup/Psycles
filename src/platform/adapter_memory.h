/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstdint>
#include <optional>

namespace psycles::platform {

[[nodiscard]] std::optional<std::uint64_t> query_adapter_dedicated_usage(
    std::uint64_t luid) noexcept;

} // namespace psycles::platform
