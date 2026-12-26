// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/core/render_memory.h>
#include <psycles/render/schedule/path_scheduler.h>

#include <cstdint>

namespace luisa::compute { class Device; }
namespace psycles::scene { struct IntegratorConfig; }

namespace psycles::render {

struct RenderMemoryRequest {
  luisa::compute::Device &device;
  const scene::IntegratorConfig &integrator;
  std::uint32_t pixels;
  PathScheduler scheduler{};
  // Zero samples describes a progressive session with unknown batches.
  // The kernel limit includes direct illumination, after scene conversion.
  std::uint32_t samples{};
  std::uint32_t max_bounces{UINT32_MAX};
  // Unknown scene capabilities must reserve room for the larger layout.
  bool has_subsurface{true};
  std::uint32_t kernel_shader_count{};
};

// Optional host interface. A factory describes cold allocations, a live
// runner describes growth. Providers own only their buffers. The scheduler
// accounts for shared frames, queues and sort scratch independently.
class RenderMemoryProvider {
public:
  virtual ~RenderMemoryProvider() noexcept = default;
  // The scheduler asks the factory before reserving any shared frames.
  [[nodiscard]] virtual bool uses_wavefront_frames(
      const RenderMemoryRequest &) const noexcept {
    return true;
  }
  [[nodiscard]] virtual core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept = 0;
};

// Optional extension for factories whose Coro phases have a finite width.
// Report a positive upper bound over all phases, film extents and future
// sample batches for the configuration. The scheduler may use fewer slots.
class BoundedWavefrontProvider : public RenderMemoryProvider {
public:
  [[nodiscard]] virtual std::uint32_t wavefront_lane_limit(
      const scene::IntegratorConfig &config) const noexcept = 0;
};

struct AuxiliaryWavefrontResidency {
  bool textures{false};
  bool geometry{false};
  bool partitions{false};

  [[nodiscard]] constexpr bool active() const noexcept {
    return textures || geometry || partitions;
  }
  [[nodiscard]] constexpr bool rays() const noexcept {
    return geometry || partitions;
  }
};

struct AuxiliaryWavefrontRequest {
  const RenderMemoryRequest &memory;
  std::uint32_t primary_frames{};
  AuxiliaryWavefrontResidency residency{};
  bool transparent_or_holdout{false};
  bool has_non_lambertian{true};
  bool has_transparent_surfaces{true};

  [[nodiscard]] constexpr std::uint64_t bounded_frames(
      std::uint32_t pool_limit) const noexcept {
    const std::uint32_t limit = pool_limit > 1u ? pool_limit : 1u;
    return primary_frames == 0u
               ? 0ull
               : static_cast<std::uint64_t>(
                     primary_frames < limit ? primary_frames : limit);
  }
};

// Optional host interface for factories that keep additional coexisting
// coroutine frame pools alive alongside the primary wavefront pool.
// Concrete plugins report auxiliary frame counts; the scheduler converts
// frames to bytes and aggregates into its Stage-0 and Stage-D budgets.
class AuxiliaryWavefrontProvider {
public:
  virtual ~AuxiliaryWavefrontProvider() noexcept = default;
  [[nodiscard]] virtual std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) const noexcept = 0;
};

} // namespace psycles::render
