#pragma once

#include "traversal.h"
#include "../../../schedule/coro/residency.h"
#include "../../../schedule/coro/subpath_mode.h"
#include "../../../schedule/coro/subpath_program.h"
#include "../../../schedule/queues/command_batch.h"
#include "../../../schedule/transitions.h"

#include <psycles/core/render_memory.h>
#include <psycles/platform/device_execution.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace psycles::render::detail::bidir {

enum class ResidencyDomain { rays_only, shading_only, rays_and_shading };

[[nodiscard]] inline scheduler::ReplayStages scene_replay_stages(
    const std::shared_ptr<SceneData> &scene,
    PathScheduler scheduler) noexcept {
  if (!scene ||
      platform::execution_policy(scene->device).is_scalar_cpu() ||
      !scheduler::uses_staged_subpath(scheduler)) {
    return {};
  }
  return {
      .textures = scene->virtual_texture_cache != nullptr &&
                  scene->virtual_texture_cache->has_virtual_images() &&
                  !scene->virtual_texture_cache->eager_fallback_active(),
      .geometry = scene->ooc_accel_cache != nullptr &&
                  scene->ooc_accel_cache->has_ooc_geometries(),
      .partitions = scene->ooc_instance_partition_cache != nullptr};
}

[[nodiscard]] inline scheduler::ReplayStages domain_replay_stages(
    const scheduler::ReplayStages &scene_stages,
    ResidencyDomain domain) noexcept {
  const bool uses_rays =
      domain == ResidencyDomain::rays_only ||
      domain == ResidencyDomain::rays_and_shading;
  const bool uses_shading =
      domain == ResidencyDomain::shading_only ||
      domain == ResidencyDomain::rays_and_shading;
  return {
      .textures = uses_shading && scene_stages.textures,
      .geometry = uses_rays && scene_stages.geometry,
      .partitions = uses_rays && scene_stages.partitions};
}

[[nodiscard]] constexpr scheduler::ReplayStages
intersect_domain_replay_stages(const scheduler::ReplayStages &current,
                               const scheduler::ReplayStages &bound,
                               ResidencyDomain domain) noexcept {
  return {
      .textures = (domain == ResidencyDomain::rays_only)
                      ? current.textures
                      : (current.textures && bound.textures),
      .geometry = (domain == ResidencyDomain::shading_only)
                      ? current.geometry
                      : (current.geometry && bound.geometry),
      .partitions = (domain == ResidencyDomain::shading_only)
                        ? current.partitions
                        : (current.partitions && bound.partitions)};
}

struct BidirCoroResidencyState {
  scheduler::ReplayStages stages{};
};

[[nodiscard]] inline BidirCoroResidencyState *&coro_residency_slot() noexcept {
  thread_local BidirCoroResidencyState *tls_coro_residency{nullptr};
  return tls_coro_residency;
}

[[nodiscard]] inline BidirCoroResidencyState *current_coro_residency() noexcept {
  return coro_residency_slot();
}

class BidirCoroResidencyScope {
  BidirCoroResidencyState _state;
  BidirCoroResidencyState *_prev{nullptr};

public:
  explicit BidirCoroResidencyScope(scheduler::ReplayStages stages) noexcept
      : _state{.stages = stages}, _prev{coro_residency_slot()} {
    coro_residency_slot() = stages.active() ? &_state : nullptr;
  }
  ~BidirCoroResidencyScope() noexcept {
    coro_residency_slot() = _prev;
  }
  BidirCoroResidencyScope(const BidirCoroResidencyScope &) = delete;
  BidirCoroResidencyScope &operator=(const BidirCoroResidencyScope &) = delete;
};

template<typename Program, typename Recorder>
void compile_staged_subpath(
    Program &program,
    const std::shared_ptr<SceneData> &scene,
    const PathKernelExecutorConfig &execution,
    const char *label,
    Recorder &&recorder,
    std::initializer_list<const char *> refill = {path_transition::intersect_closest},
    scheduler::SubpathFrames frames = {}) {
  const auto replay = scene_replay_stages(scene, execution.scheduler);
  auto exec = execution;
  if (scheduler::uses_staged_subpath(execution.scheduler)) {
    exec.shader_option.name = "";
  }
  const BidirCoroResidencyScope scope{replay};
  program.compile(scene->device, std::forward<Recorder>(recorder), label, exec,
                  refill, frames);
  if (replay.active()) {
    program.bind_residency(replay, *scene);
  }
}

template<typename... Args>
class ResidencyProgram1D {
  using Scalar = luisa::compute::Shader1D<Args...>;
  using Staged = scheduler::SubpathProgram<Args...>;
  std::unique_ptr<Scalar> _scalar;
  std::unique_ptr<Staged> _staged;

public:
  ResidencyProgram1D() = default;

  [[nodiscard]] explicit operator bool() const noexcept {
    return _scalar != nullptr || _staged != nullptr;
  }
  [[nodiscard]] bool uses_coro() const noexcept { return _staged != nullptr; }
  [[nodiscard]] scheduler::ReplayStages bound_residency() const noexcept {
    return _staged ? _staged->bound_residency() : scheduler::ReplayStages{};
  }
  [[nodiscard]] bool replays_geometry() const noexcept { return bound_residency().geometry; }
  [[nodiscard]] std::uint32_t capacity() const noexcept {
    return _staged ? _staged->capacity() : 0u;
  }
  [[nodiscard]] std::uint32_t frame_bytes() const noexcept {
    return _staged ? _staged->frame_bytes() : 0u;
  }
  [[nodiscard]] std::uint64_t live_frame_bytes() const noexcept {
    return _staged ? _staged->live_frame_bytes() : 0ull;
  }

  template<typename Recorder>
  void compile(const std::shared_ptr<SceneData> &scene,
               const PathKernelExecutorConfig &execution,
               ResidencyDomain domain,
               const char *label,
               std::uint32_t block_size,
               Recorder &&recorder,
               std::uint32_t max_frames = 65536u,
               std::optional<luisa::compute::ShaderOption> scalar_option = std::nullopt) {
    LUISA_ASSERT(!_scalar && !_staged,
                 "ResidencyProgram1D '{}' was already compiled.", label);
    const auto scene_stages = scene_replay_stages(scene, execution.scheduler);
    const auto stages = domain_replay_stages(scene_stages, domain);
    const auto make_fn = [&](PathCoroutineCutPolicy cuts) {
      if constexpr (std::is_invocable_v<Recorder, PathCoroutineCutPolicy>) {
        return recorder(cuts);
      } else {
        return recorder;
      }
    };
    if (!stages.active()) {
      auto fn = make_fn(PathCoroutineCutPolicy::none);
      luisa::compute::Kernel1D k =
          [fn = std::move(fn), block_size](luisa::compute::Var<Args>... args) mutable noexcept {
            luisa::compute::set_block_size(block_size);
            fn(std::move(args)...);
          };
      k.function()->set_name(label);
      auto opt = scalar_option.value_or(execution.shader_option);
      _scalar = std::make_unique<Scalar>(scene->device.compile(k, opt));
      return;
    }

    auto exec = execution;
    exec.shader_option.name = "";
    exec.wavefront_frame_capacity =
        std::min(std::max(1u, execution.wavefront_frame_capacity), max_frames);
    exec.tuning.wavefront_refill_threshold.reset();
    _staged = std::make_unique<Staged>();
    const BidirCoroResidencyScope scope{stages};
    _staged->compile(
        scene->device,
        [&](PathCoroutineCutPolicy cuts) {
          auto fn = make_fn(cuts);
          return [fn = std::move(fn)](luisa::compute::Var<Args>... args) mutable noexcept {
            $suspend(path_transition::residency_entry);
            fn(std::move(args)...);
          };
        },
        label, exec, {path_transition::residency_entry});
    _staged->bind_residency(stages, *scene);
  }

  template<typename... Bound>
  void dispatch(luisa::compute::Stream &stream, std::uint32_t lanes, Bound &&...args) {
    if (_staged) {
      _staged->dispatch(stream, lanes, std::forward<Bound>(args)...);
    } else if (_scalar) {
      stream << (*_scalar)(std::forward<Bound>(args)...).dispatch(lanes);
    }
  }

  template<typename Stream, typename List, typename... Bound>
  void dispatch(scheduler::CommandBatch<Stream, List> &batch,
                std::uint32_t lanes, Bound &&...args) {
    if (_staged) {
      batch.flush();
      _staged->dispatch(batch.stream(), lanes, std::forward<Bound>(args)...);
    } else if (_scalar) {
      batch.push((*_scalar)(std::forward<Bound>(args)...).dispatch(lanes));
    }
  }
};

inline void account_live_coro_program(core::RenderMemoryPlan &plan,
                                      std::uint64_t live_bytes,
                                      bool will_replace = false) noexcept {
  if (live_bytes == 0ull) {
    return;
  }
  if (will_replace) {
    plan.merge({live_bytes, live_bytes, live_bytes});
  } else {
    plan.request(live_bytes, live_bytes);
  }
}

} // namespace psycles::render::detail::bidir
