// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "boundary.h"
#include "../../../schedule/coro/coro_transitions.h"
#include "../../../schedule/stages.h"
#include "../../../schedule/transitions.h"

#include <psycles/render/integrators/transport/volume/boundary.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail {

// The random state belongs to this one segment. A staged invocation can
// suspend for medium evaluation without shifting the following surface draw.
[[nodiscard]] inline VolumeSegmentEvent integrate_path_volume(
    ClosestPathEvent &event, const PathVolumeSegmentStage &stage,
    const PathBounceRandomStage &random, const Bool &path_terminated,
    bool is_coro) noexcept {
  auto &bounce = event.bounce;
  auto &sample = bounce.sample;
  VolumeSegmentEvent volume{.scattered = false, .terminated = false};
  $if(!path_terminated & !sample.volume.stack->empty()) {
    maybe_suspend(is_coro, path_transition::shade_volume);
    auto volume_random_state = random.emit(sample);
    bounce.random_state = &volume_random_state;
    // Keep the volume state in the continuation that owns it. Outlining
    // a suspended segment can leave the next closest-hit resume stalled.
    if (is_coro) {
      volume = stage.emit(event);
    } else {
      $outline_with_name("path_volume_segment") {
        volume = stage.emit(event);
      };
    }
    bounce.random_state = nullptr;
  };
  return volume;
}

// Only a volume-only shader bypasses shading. The caller decides how its
// own loop resumes and commits a valid boundary exactly once.
template<typename Consume>
inline void visit_volume_boundary(SurfaceGeometryContext &surface, Consume &&consume) noexcept {
  auto &bounce = surface.bounce;
  auto &sample = bounce.sample;
  const auto &config = sample.invocation.config;
  const auto &scene = config.scene;
  if (!config.volume_state) {
    return;
  }
  namespace abi = compiler::svm;
  const UInt shader_flags =
      surface.source_shader_flags
          ? *surface.source_shader_flags
          : (*scene->shader_runtime->kernel_shader_buffer)
                ->read(surface.packed_surface_shader &
                       shaders::shader_mask)
                .flags.cast<unsigned>();
  $if((shader_flags &
       static_cast<unsigned>(abi::SD_HAS_ONLY_VOLUME)) != 0u) {
    const auto next = volume::boundary::advance(
        sample.throughput, sample.volume_bounds_bounce,
        sample.path_rng_offset, sample.ray->t_min(),
        max(sample.ray->t_min(), bounce.hit->committed_ray_t),
        sample.continuation_probability, sample.path_flags);
    sample.throughput = next.throughput;
    sample.volume_bounds_bounce = next.bounds_bounce;
    sample.path_rng_offset = next.rng_offset;
    const auto commit_volume_continue = [&]() noexcept {
      cross_coincident_volume_boundaries(
          scene, *sample.volume.stack, sample.ray,
          sample.traversal_ray_visibility(),
          surface.volume_stack_entry.instance_id, bounce.hit->committed_ray_t);
      sample.ray = make_ray(sample.ray->origin(), sample.ray->direction(),
                            next.ray_tmin, sample.ray->t_max());
      sample.ray_source_object = surface.traversal_source_object();
      sample.ray_source_primitive = surface.source_primitive_index;
      if (scene->volume_metadata.outgoing_medium) {
        assign_outgoing_medium(*sample.volume.stack, surface, sample.ray->direction());
      } else {
        config.volume_state->cross_surface(
            sample.volume, surface.volume_stack_entry,
            surface.point.back_facing, surface.surface_has_volume,
            shaders::closure::label_transmit |
                shaders::closure::label_transparent);
      }
    };
    consume(next, commit_volume_continue);
  };
}

} // namespace psycles::render::detail
