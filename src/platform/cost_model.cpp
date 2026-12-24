/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/platform/cost_model.h>

#ifdef PSYCLES_COST_MODEL_ENABLE
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#include <mutex>
#include <string>
#endif

namespace psycles::luisa_backend {

#ifdef PSYCLES_COST_MODEL_ENABLE
namespace {

std::mutex g_cost_model_dir_mutex;
luisa::string g_cost_model_dir{"cost_model"};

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
#endif

void set_cost_model_output_dir(std::string_view dir) noexcept {
#ifdef PSYCLES_COST_MODEL_ENABLE
  if (dir.empty()) {
    return;
  }
  const std::lock_guard lock{g_cost_model_dir_mutex};
  g_cost_model_dir = luisa::string{dir};
#else
  (void)dir;
#endif
}

std::string_view cost_model_output_dir() noexcept {
#ifdef PSYCLES_COST_MODEL_ENABLE
  const std::lock_guard lock{g_cost_model_dir_mutex};
  return g_cost_model_dir;
#else
  return "cost_model";
#endif
}

luisa::compute::ShaderOption with_cost_model_option(
    const luisa::compute::Device &device,
    luisa::compute::ShaderOption base,
    std::string_view kernel_name) noexcept {
#ifdef PSYCLES_COST_MODEL_ENABLE
  luisa::string dir;
  {
    const std::lock_guard lock{g_cost_model_dir_mutex};
    dir = g_cost_model_dir;
  }
  const auto backend = sanitize_path_component(device.backend_name());
  const auto name = sanitize_path_component(kernel_name);
  base.stats_file_path = luisa::format("{}/{}/{}.json", dir, backend, name);
#else
  (void)device;
  (void)kernel_name;
#endif
  return base;
}

} // namespace psycles::luisa_backend
