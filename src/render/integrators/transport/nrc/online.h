#pragma once

#include "types.h"
#include "../bidir/surface.h"

#include <psycles/core/render_memory.h>
#include <psycles/scene/render.h>
#include "../../../schedule/executor.h"

#include <memory>

namespace psycles::render::detail::nrc {

struct TrainingInputs {
  BufferView<float> filter;
  bool has_filter;
  const RenderKernelParameters &parameters;
  const BidirCameraParams &camera;
  std::uint32_t max_bounces;
  float triangle_area_pdf;
  float light_selection_pdf;
};

struct TrainingProfile {
  std::uint32_t rays{};
  std::uint32_t batch_size{};
  std::uint32_t steps{};
  double trace_ms{};
  double finalize_ms{};
  double fwd_bwd_ms{};
  double mlp_ms{};
  double hash_ms{};
};

// Non-owning scratch for one logical sample per pixel. Consumers must
// complete resolve before starting the next sample on this stream.
struct PrefixBindings {
  BufferView<NrcQueryRecordGpu> queries;
  BufferView<luisa::float4> radiance;
  BufferView<luisa::float4> normal;
  BufferView<luisa::float4> albedo;
  std::uint64_t version{};
  std::uint64_t sequence{};
};

// A cache lives across batches of one renderer session. The estimator
// controls its prefix and decision to stop. The cache owns suffix tracing,
// target generation, model publication and delayed resolution. It never
// reads the final film as an input to training or inference.
class OnlineCache {
  struct Impl;
  std::unique_ptr<Impl> _impl;

public:
  OnlineCache(const std::shared_ptr<SceneData> &scene, CameraProjection projection,
              const BidirLightMeta &lights, const scene::IntegratorConfig &config,
              const PathKernelExecutorConfig &exec_cfg,
              bidir::BidirSurfaceContextOptions surf_opts = {});
  OnlineCache(const std::shared_ptr<SceneData> &scene, CameraProjection projection,
              const BidirLightMeta &lights, const scene::IntegratorConfig &config,
              bool enable_shader_cache);
  ~OnlineCache() noexcept;

  [[nodiscard]] core::RenderMemoryPlan plan(std::uint32_t pixels) const noexcept;
  [[nodiscard]] bool uses_cooperative_vectors() const noexcept;
  [[nodiscard]] scheduler::ReplayStages bound_residency() const noexcept;
  [[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  device_memory_usage() const noexcept;

  // Recorders that capture a query buffer at JIT time must bind it
  // before compilation. The handle remains stable across training rounds.
  [[nodiscard]] BufferView<NrcQueryRecordGpu> bind_queries(std::uint32_t capacity);
  void prepare(Stream &stream, std::uint32_t pixels, bool first_batch, std::uint32_t seed);
  void train(Stream &stream, const TrainingInputs &input, std::uint32_t pass_seed,
             TrainingProfile *profile = nullptr);
  [[nodiscard]] PrefixBindings prefix();
  void resolve(Stream &stream, const PrefixBindings &prefix, BufferView<luisa::float4> film,
               BufferView<luisa::float4> normal, BufferView<luisa::float4> albedo,
               BufferView<luisa::uint> counts, bool write_aux);
};

} // namespace psycles::render::detail::nrc
