// SPDX-License-Identifier: Apache-2.0
#include <psycles/platform/device_execution.h>

#include <luisa/backends/ext/vk_extension_ext.h>

namespace psycles::platform {

bool has_nv_cooperative_vector_config(luisa::compute::Device &device) noexcept {
  if (!device) { return false; }
  const auto *extension = device.extension<luisa::compute::VulkanExtensionStatusExt>();
  if (!extension) { return false; }
  const auto capabilities = extension->cooperative_status();
  return capabilities.vector_enabled && capabilities.vector_config_count > 0u;
}

} // namespace psycles::platform
