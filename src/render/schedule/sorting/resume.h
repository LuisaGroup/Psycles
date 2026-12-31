#pragma once

#include "../builder.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

#include <luisa/coro/schedulers/wavefront_extension.h>

namespace psycles::render::detail {

// Cycles 5.2.1 DeviceQueue::num_sort_partitions(), followed by
// PathTraceWorkGPU::alloc_integrator_sorting(). HIP inherits this policy.
// The frame-index partition is the outer key; shader identity is the inner
// key. A single partition is still represented by its exact divisor.
[[nodiscard]] constexpr std::uint32_t
surface_sort_partition_size(std::uint32_t capacity,
                            std::uint32_t shader_count) noexcept {
  const auto partitions = shader_count < 300u ? std::max(capacity / 65536u, 1u) : 1u;
  return capacity / partitions + (capacity % partitions != 0u);
}

[[nodiscard]] luisa::compute::CoroSuspendExtensionPtr
make_surface_sort_annotation(
    UInt shader, std::uint32_t shader_count, bool native_path,
    std::optional<std::uint32_t> min_sort_frames = std::nullopt) noexcept;

[[nodiscard]] constexpr std::optional<bool> parse_main_ray_order(std::string_view mode) noexcept {
  if (mode == "off") { return false; }
  if (mode == "main") { return true; }
  return std::nullopt;
}

[[nodiscard]] bool main_ray_sort_enabled() noexcept;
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
