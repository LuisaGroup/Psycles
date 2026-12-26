#pragma once

#include "../builder.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

#include <luisa/coro/schedulers/wavefront_extension.h>

namespace psycles::render::detail {

// Resolves the Cycles shader identity (or the topology tag for the legacy
// diagnostic evaluator) at the traversal-to-surface boundary. This is
// scheduler metadata only; surface geometry, graph evaluation, closures, and
// sampling remain in their existing
// PathKernelPipeline stages.
class SurfaceQueueKeyStage {

public:
  virtual ~SurfaceQueueKeyStage() noexcept = default;

  [[nodiscard]] virtual UInt
  emit(const std::shared_ptr<SceneData> &scene,
       const Var<luisa::compute::CommittedHit> &hit) const noexcept = 0;
};

[[nodiscard]] std::unique_ptr<SurfaceQueueKeyStage>
make_surface_queue_key_stage(ScenePrimitiveStagePlan plan);

[[nodiscard]] std::uint32_t surface_queue_key_range(const SceneData &scene) noexcept;

[[nodiscard]] luisa::compute::CoroSuspendExtensionPtr
make_surface_sort_annotation(
    UInt shader, std::uint32_t shader_count, bool native_path,
    std::optional<std::uint32_t> min_sort_frames = std::nullopt) noexcept;

[[nodiscard]] bool supports_main_ray_sort(const luisa::compute::Device &device) noexcept;

[[nodiscard]] luisa::compute::CoroSuspendExtensionPtr
make_main_ray_sort_annotation(UInt spatial_key) noexcept;

[[nodiscard]] luisa::unique_ptr<luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>
make_main_ray_sort_handler(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &context,
    const luisa::compute::coro::WavefrontCoroExtensionStage &stage) noexcept;

[[nodiscard]] std::function<luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
    const luisa::compute::coro::WavefrontCoroExtensionStage &)>
make_main_ray_sort_handler_factory() noexcept;

// Cycles locality policy belongs to Psycles. The SDK sees only the generic
// typed binding and the exact pre-resume queue handoff.
[[nodiscard]] luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>
make_surface_sort_handler(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &context,
    const luisa::compute::coro::WavefrontCoroExtensionStage &stage) noexcept;

// Session-scoped factory that caches fused surface-sort shaders across
// compatible boundaries within one WavefrontCoroScheduler instance.
[[nodiscard]] std::function<luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
    luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
    const luisa::compute::coro::WavefrontCoroExtensionStage &)>
make_surface_sort_handler_factory() noexcept;

} // namespace psycles::render::detail
