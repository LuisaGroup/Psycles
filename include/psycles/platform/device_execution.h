#pragma once

#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/device_execution_info.h>

namespace psycles::platform {

struct ExecutionPolicy {
  using Info = luisa::compute::DeviceExecutionInfo;
  using Model = Info::Model;
  Info properties{};
  unsigned width{1u};

  [[nodiscard]] constexpr bool is_scalar_cpu() const noexcept { return properties.model == Model::SCALAR_CPU; }
  [[nodiscard]] constexpr bool is_vector_cpu() const noexcept { return properties.model == Model::VECTOR_CPU; }
  [[nodiscard]] constexpr bool is_cpu() const noexcept { return is_scalar_cpu() || is_vector_cpu(); }
  [[nodiscard]] constexpr bool is_gpu() const noexcept { return properties.model == Model::GPU; }
  [[nodiscard]] constexpr bool is_wide_cpu() const noexcept { return is_vector_cpu() && width > 1u; }
  [[nodiscard]] constexpr bool can_release_procedural_bounds() const noexcept {
    return properties.independent_procedural_bounds;
  }
  [[nodiscard]] constexpr uint64_t instance_update_stride() const noexcept {
    return properties.instance_update_stride;
  }
};

[[nodiscard]] inline ExecutionPolicy execution_policy(const luisa::compute::Device &device) noexcept {
  if (!device) { return {}; }
  auto info = device.query<ExecutionPolicy::Info>();
  if (!info) { return {}; }
  return {*info, device.compute_warp_size()};
}

// The current Luisa capability record exposes extension negotiation and
// configuration count, not individual FP16 training shapes.
[[nodiscard]] bool has_nv_cooperative_vector_config(luisa::compute::Device &device) noexcept;

} // namespace psycles::platform
