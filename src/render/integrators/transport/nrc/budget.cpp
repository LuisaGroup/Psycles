#include "budget.h"
#include "buffers.h"
#include "types.h"
#include "../../../schedule/coro/subpath_mode.h"

#include <psycles/scene/render.h>
#include <psycles/platform/device_execution.h>

namespace psycles::render::detail::nrc {

core::RenderMemoryPlan cold_plan(const RenderMemoryRequest &request) noexcept {
  const auto &config = request.integrator;
  auto &device = request.device;
  const auto pixels = request.pixels;
  if ((config.nrc_mode & 0xffu) == 2u || pixels == 0u) {
    return {};
  }
  const auto shape = nrc_training_shape(pixels, config.nrc_train_batch_size,
                                        platform::execution_policy(device).is_scalar_cpu());
  const bool coop = use_cooperative_model(device, config.nrc_mode);
  NrcBuffers buffers{config.nrc_hash_table_log2, coop};
  return buffers.plan(pixels, shape.rays, shape.batch_size);
}

std::uint64_t auxiliary_wavefront_frames(
    const AuxiliaryWavefrontRequest &request) noexcept {
  return ((request.memory.integrator.nrc_mode & 0xffu) != 2u &&
          scheduler::select_subpath_mode(request.memory.device, request.memory.scheduler) ==
              scheduler::SubpathMode::staged)
             ? request.bounded_frames(kMaxTrainRays)
             : 0ull;
}

} // namespace psycles::render::detail::nrc
