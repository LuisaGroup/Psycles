#pragma once

#include "../../schedule/queues/buffer_clear.h"
#include "../../schedule/queues/command_batch.h"
#include "../../sensors/bidirectional.h"
#include "../../sensors/raster_layout.h"

#include <psycles/core/fast_div.h>

#include <luisa/runtime/command_list.h>

#include <cstdint>

namespace psycles::render::detail {

struct RenderKernelParameters;

namespace ris {
struct RestirInitAuxKernels;
} // namespace ris

namespace restir_pt {

struct CandidateBuffers;
struct CandidateKernels;
struct Shape;

// All phases of a sample use one command list. Profiling submits each
// command immediately and measures completed work at the same boundaries.
struct SampleCommands {
  luisa::compute::Stream &stream;
  bool profile;
  scheduler::CommandBatch<luisa::compute::Stream, luisa::compute::CommandList> batch{
      stream, luisa::compute::CommandList{}, !profile};

  [[nodiscard]] double stamp();
};

struct CandidateTimings {
  double total{}, camera{}, primary_trace{}, primary_shade{}, primary_visibility{};
  double indirect_trace{}, indirect_shade{}, indirect_visibility{}, walk{}, finalize{};
};

// Borrows one render batch. Only the current reservoirs and per-path
// scratch belong to this walk. History and film stay with the estimator.
struct CandidateWalk {
  CandidateKernels &shading;
  ris::RestirInitAuxKernels &aux;
  const scheduler::BufferClear<luisa::uint> &clear_counts;
  const RenderKernelParameters &parameters;
  luisa::compute::BufferView<float> filter_table;
  bool has_filter;
  const Shape &shape;
  const bidir::BidirCameraParams &cam_params;
  sensors::RasterLayout layout;
  float tau_r;
  float d_min;
  bool is_cpu;
  bool has_non_lambertian;
  std::uint32_t extra_steps{0u};
  core::FastDivU32 cam_wdiv{core::make_fast_div_u32(cam_params.window_w)};
  CandidateTimings timings{};

  void generate(SampleCommands &commands, CandidateBuffers &buffers, std::uint32_t pass_id);
};

} // namespace restir_pt
} // namespace psycles::render::detail
