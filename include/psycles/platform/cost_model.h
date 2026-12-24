/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/platform/cost_model.h> through a Psycles Luisa target."
#endif

#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/resource.h>
#include <string_view>
#include <utility>

namespace psycles::luisa_backend {

// Optional runtime directory override (default: "cost_model").
// No-op when PSYCLES_COST_MODEL_ENABLE is not defined.
void set_cost_model_output_dir(std::string_view dir) noexcept;
[[nodiscard]] std::string_view cost_model_output_dir() noexcept;

// Returns a copy of `base` with `stats_file_path` populated to:
//   <output_dir>/<backend_name>/<sanitized_kernel_name>.json
// ONLY when PSYCLES_COST_MODEL_ENABLE is defined.
// When PSYCLES_COST_MODEL_ENABLE is NOT defined, returns `base` unchanged (zero overhead).
[[nodiscard]] luisa::compute::ShaderOption with_cost_model_option(
    const luisa::compute::Device &device,
    luisa::compute::ShaderOption base,
    std::string_view kernel_name) noexcept;

// Convenience overload starting from a default ShaderOption (enable_cache=true, enable_fast_math=true).
[[nodiscard]] inline luisa::compute::ShaderOption make_cost_model_option(
    const luisa::compute::Device &device,
    std::string_view kernel_name,
    bool enable_cache = true,
    bool enable_fast_math = true) noexcept {
  luisa::compute::ShaderOption opt{};
  opt.enable_cache = enable_cache;
  opt.enable_fast_math = enable_fast_math;
  return with_cost_model_option(device, std::move(opt), kernel_name);
}

} // namespace psycles::luisa_backend
