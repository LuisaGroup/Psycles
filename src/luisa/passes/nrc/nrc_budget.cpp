#include "nrc_budget.h"
#include "nrc_buffers.h"

#include <psycles/contract/render.h>
#include <psycles/luisa/device_execution.h>

namespace psycles::luisa_backend::detail::nrc {

core::RenderMemoryPlan cold_plan(const RenderMemoryRequest &request) noexcept {
  const auto &[device, config, pixels] = request;
  if ((config.nrc_mode & 0xffu) == 2u || pixels == 0u) {
    return {};
  }
  const auto shape = nrc_training_shape(pixels, config.nrc_train_batch_size,
                                        execution_policy(device).is_scalar_cpu());
  const bool coop = nrc_use_cooperative(config.nrc_mode, [&] {
    return nrc_device_supports_coop_vec_f16(device);
  });
  NrcBuffers buffers{config.nrc_hash_table_log2, coop};
  return buffers.plan(pixels, shape.rays, shape.batch_size);
}

} // namespace psycles::luisa_backend::detail::nrc
