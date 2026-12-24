/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/platform/cost_model.h>

#ifdef PSYCLES_COST_MODEL_ENABLE
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#endif

namespace psycles::platform {

#ifdef PSYCLES_COST_MODEL_ENABLE
namespace {

thread_local const CostModelScope *active_output = nullptr;

[[nodiscard]] luisa::string sanitize_path_component(std::string_view name) noexcept {
  luisa::string out;
  out.reserve(name.size());
  for (const char c : name) {
    const auto uc = static_cast<unsigned char>(c);
    const bool ok = (uc >= 'A' && uc <= 'Z') ||
                    (uc >= 'a' && uc <= 'z') ||
                    (uc >= '0' && uc <= '9') ||
                    c == '_' || c == '-' || c == '.';
    out.push_back(ok ? c : '_');
  }
  if (out.empty()) {
    out = "unnamed_kernel";
  }
  return out;
}

} // namespace

CostModelScope::CostModelScope(std::string_view directory) noexcept
    : _previous{active_output}, _directory{directory} {
  active_output = this;
}

CostModelScope::~CostModelScope() noexcept {
  active_output = _previous;
}

std::string CostModelScope::capture() noexcept {
  if (!active_output || active_output->_directory.empty()) { return "cost_model"; }
  return active_output->_directory;
}
#endif

luisa::compute::ShaderOption with_cost_model_option(
    const luisa::compute::Device &device,
    luisa::compute::ShaderOption base,
    std::string_view kernel_name) noexcept {
#ifdef PSYCLES_COST_MODEL_ENABLE
  const auto dir = CostModelScope::capture();
  const auto backend = sanitize_path_component(device.backend_name());
  const auto name = sanitize_path_component(kernel_name);
  base.stats_file_path = luisa::format("{}/{}/{}.json", dir, backend, name);
#else
  (void)device;
  (void)kernel_name;
#endif
  return base;
}

} // namespace psycles::platform
