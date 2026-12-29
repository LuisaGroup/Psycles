#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

#include <psycles/scene/render.h>
#include <psycles/render/schedule/diagnostics.h>
#include <psycles/render/schedule/memory/options.h>
#include <psycles/render/schedule/path_scheduler.h>
#include <psycles/render/schedule/tuning.h>

namespace psycles::render {

struct EngineConfig {
  bool next_event_estimation{true};
  // Cycles' HIP kernels are compiled with fast math and explicitly select
  // device fast transcendental functions. Keep that as the production
  // policy for every Psycles path-kernel scheduler; false is the strict
  // diagnostic baseline. This is a host/JIT choice, never a device branch.
  bool enable_fast_math{true};
  // All three modes record the same path program. The scheduler is a host-
  // side execution policy and is never inferred from the backend name, so a
  // GPU can use the megakernel baseline and fallback can exercise both
  // coroutine schedulers as well.
  PathScheduler scheduler{PathScheduler::megakernel};
  // Maximum number of live global frames in the wavefront scheduler. More
  // logical pixel/sample instances are admitted by backpressured refills.
  // Cycles' production wavefront benchmark admits at most 2^20 path states;
  // this is also a practical 848 MiB frame budget at the current 848-byte
  // Psycles frame. Callers can still request the GPU Coroutines paper's
  // 2^24 configuration explicitly when device memory permits it.
  std::uint32_t wavefront_frame_capacity{1u << 20u};
  // Host/JIT choice for Luisa's thread-local wavefront generate/resume
  // kernels. Unlike frame capacity, this is part of shader structure.
  std::uint32_t wavefront_execution_block_size{32u};
  // Runtime grid-stride lane ceiling for graph-wavefront consumers. Zero
  // launches one lane per active frame; nonzero values do not specialize
  // the shader and are intended for scheduler-policy sweeps.
  std::uint32_t wavefront_graph_worker_count{0u};
  // Exact one-continuation-at-a-time graph scheduling. This currently uses
  // one counter snapshot per action; delayed Markov prediction is a separate
  // policy so approximation can never enter correctness decisions.
  bool wavefront_graph_selective_scheduling{false};
  std::uint32_t wavefront_graph_refill_threshold{0u};
  // Graph-wavefront counter snapshots are accumulated on device and copied
  // to the host in contiguous batches. Batch size and pipeline depth are
  // runtime scheduling policy and do not specialize the path shaders.
  std::uint32_t wavefront_counter_readback_batch_size{4u};
  std::uint32_t wavefront_counter_readback_pipeline_depth{2u};
  // Once all logical samples have been generated, finish a residual set no
  // larger than this in one CoroGraph-derived state-machine kernel. The
  // automatic sentinel resolves from active dispatch capacity on the host;
  // zero disables and avoids compiling the optional tail kernel.
  std::uint32_t wavefront_tail_megakernel_threshold{
      wavefront_auto_tail_threshold};
  // Host/JIT policy for ordering the staged shade_surface queue by the
  // shader queue key. False preserves the same continuation cuts without
  // recording a key resolver, frame export, or sorting kernel, providing a
  // matched scheduler-only baseline.
  bool staged_surface_sorting{true};
  // Host/JIT policy that splits reduced direct-light visibility work from
  // shade_surface into an independent compact side-queue. Both modes use the
  // same PathKernelPipeline and evaluator.
  bool staged_direct_light_queue{true};
  // Persistent workers are independent of the logical image size. The
  // scheduler rounds this count up to a complete block.
  // The paper's persistent configuration is 2^15 workers, 128 threads per
  // block, and 16 block-sized batches fetched per acquisition.
  std::uint32_t persistent_worker_count{1u << 15u};
  // Kept backend-independent: fallback executes the same block scheduler
  // instead of being silently normalized to a scalar special case. The
  // single-wave default is an application tuning choice; callers retain
  // control because the best occupancy depends on the coroutine frame and
  // continuation resource footprint.
  std::uint32_t persistent_block_size{32u};
  // Runtime task-allocation granularity, measured in block-sized batches.
  // It does not enter shader AST/cache identity.
  std::uint32_t persistent_fetch_size{1u};
  bool persistent_shared_memory_soa{true};
  bool persistent_global_memory_extension{true};
  // Diagnostic-only, observational trace. The kernel writes this fixed
  // schema only for the requested full-film pixel and absolute sample.
  std::optional<PathTraceRequest> path_trace;
  // Diagnostic-only, hit-weighted count distribution. Presence is a
  // host/JIT specialization: production shaders contain neither the atomic
  // write nor a device-side enable branch. The sink receives cumulative
  // counts after each completed render_samples() call.
  std::optional<SurfaceClosureCountHistogramRequest>
      surface_closure_count_histogram;
  VirtualTextureCacheOptions virtual_texture_cache{};
  OocAccelCacheOptions ooc_accel_cache{};
  OocInstancePartitionOptions ooc_instance_partition{};
  TextureMipMode direct_texture_mip_mode{TextureMipMode::mip0};
  std::optional<TextureLodTelemetryRequest> texture_lod_telemetry{};
  bool build_light_tree{true};
  RenderTuningConfig tuning{};
  // Opt into a live memory limit for OOC wavefront rendering. The requested
  // capacity remains the ceiling. Fixed queues and non-OOC sessions keep
  // their configured capacity, as do devices without verified budgets.
  bool adaptive_wavefront_capacity{false};
  // A nonzero sample count opts a batch client into a single complete
  // render_samples({0, count, 0, count}) call. Progressive sessions leave
  // this at zero and always retain their complete accumulation buffers.
  // A zero extent negotiates with automatic VT. A positive extent limits
  // output windows explicitly (work windows may include a guiding halo).
  struct BatchFilm {
    std::uint32_t samples{};
    scene::ImageExtent tile_limit{};
  } batch_film{};
  // Loaded only by sessions requesting PassKind::denoised.
  std::filesystem::path oidn3_weights;
  // Full-width inference stripes, in input rows. Must be a positive
  // multiple of 32. The network keeps the required history between stripes.
  std::uint32_t oidn3_stripe_rows{192u};
};

// DCC and C API adapters expose only the recording controls historically
// honored by these entry points. The C++ engine never reads them implicitly.
void apply_recording_env_overrides(RecordingOptions &options) noexcept;

// Explicitly overlays PSYCLES_* / LUISA_SIMD_WARP_WIDTH process environment
// overrides onto `config`. CLI binaries call this during startup; library
// embedders and multi-session processes should configure `config` directly.
void apply_psycles_env_overrides(EngineConfig &config) noexcept;

} // namespace psycles::render
