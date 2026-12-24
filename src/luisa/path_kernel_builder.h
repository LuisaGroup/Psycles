#pragma once

#include "detail/path_kernel_stage_plan.h"
#include "detail/path_kernel_contexts.h"
#include "detail/path_kernel_stages.h"
#include "../render/schedule/scheduler_tiling.h"

namespace psycles::luisa_backend::detail {

class PathKernelPipeline {

  private:
    class Impl;
    std::unique_ptr<Impl> _impl;

  public:
  explicit PathKernelPipeline(const PathKernelConfig &config);
    ~PathKernelPipeline() noexcept;
    PathKernelPipeline(PathKernelPipeline &&) noexcept;
    PathKernelPipeline &operator=(PathKernelPipeline &&) noexcept;
    PathKernelPipeline(const PathKernelPipeline &) = delete;
    PathKernelPipeline &operator=(const PathKernelPipeline &) = delete;

    using SampleCompleteHandler =
        std::function<Bool(PathSampleContext &, UInt &)>;

    // `cut_policy` is a host-side AST-construction choice. It must never be a
    // device value: the megakernel contains neither dynamic scheduler branches
    // nor coroutine instructions, while coroutine variants annotate the same
    // semantic path program at the Cycles scheduling boundaries.
    void emit(PathSampleContext &sample,
              PathCoroutineCutPolicy cut_policy,
              const SampleCompleteHandler &on_sample_complete = {}) const noexcept;
};

[[nodiscard]] DirectLightTransportState emit_direct_light_nee(
    DirectLightingContext &lighting,
    const PathBounceRandomStage &bounce_random,
    std::span<const std::unique_ptr<DirectLightingComponent>> direct_lighting,
    const DirectLightTransportStage *direct_light_transport,
    const CausticsTaskEvaluator *caustics_evaluator,
    const DirectLightTraceRecorder *direct_light_trace,
    MegakernelStageProfileState *prof,
    bool allow_caustics) noexcept;

[[nodiscard]] RenderSerialKernel
build_path_serial_kernel(const PathKernelConfig &config) noexcept;
[[nodiscard]] RenderSampleKernel
build_path_sample_kernel(const PathKernelConfig &config) noexcept;
[[nodiscard]] RenderCoroutine
build_path_coroutine(const PathKernelConfig &config,
                     PathCoroutineCutPolicy cut_policy,
                     WavefrontPixelOrder order = {});

} // namespace psycles::luisa_backend::detail
