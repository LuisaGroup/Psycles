// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "plugin.h"
#include "../../schedule/builder.h"

namespace psycles::render::detail {

// Both path tracing and progressive photon estimates record the same
// camera transport. Only the iteration policy and attachments differ.
class CameraPathInstance : public ConfiguredIntegrator {
public:
  using ConfiguredIntegrator::ConfiguredIntegrator;

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return {};
  }

  void emit_sample(
      const PathKernelConfig &config, PathSampleContext &sample,
      PathCoroutineCutPolicy cut_policy,
      const SampleCompleteHandler &on_sample_complete) const noexcept override {
    PathKernelPipeline pipeline{config};
    pipeline.emit(sample, cut_policy, on_sample_complete);
  }
};

} // namespace psycles::render::detail
