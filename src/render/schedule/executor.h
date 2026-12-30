#pragma once

#include <psycles/render/schedule/engine_config.h>
#include <psycles/render/sensors/pixel_filter.h>

#include "coro/residency.h"
#include "../world/types.h"

#include <cstdint>
#include <functional>
#include <memory>

#include <luisa/coro/coro_scheduler.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace psycles::render::detail {

struct PathKernelConfig;
class PathKernelExecutorImpl;

// Optional, host-only specialization for runners whose kernels capture a
// path depth. Depth changes need not invalidate the whole scene executor.
class DepthSpecializedKernels {
public:
    virtual ~DepthSpecializedKernels() noexcept = default;
    virtual void prepare_depth(std::uint32_t max_bounces) = 0;
};

struct PathKernelExecutorConfig {
  PathScheduler scheduler{PathScheduler::megakernel};
    std::uint32_t render_pixel_count{0u};
    std::uint32_t wavefront_frame_capacity{1u << 20u};
    std::uint32_t wavefront_execution_block_size{32u};
    std::uint32_t wavefront_graph_worker_count{0u};
    bool wavefront_graph_selective_scheduling{false};
    std::uint32_t wavefront_graph_refill_threshold{0u};
    std::uint32_t wavefront_counter_readback_batch_size{4u};
    std::uint32_t wavefront_counter_readback_pipeline_depth{2u};
    std::uint32_t wavefront_tail_megakernel_threshold{
        wavefront_auto_tail_threshold};
    bool parallel_surface_tasks{true};
    std::uint32_t persistent_worker_count{1u << 15u};
    std::uint32_t persistent_block_size{32u};
    std::uint32_t persistent_fetch_size{1u};
    bool persistent_shared_memory_soa{true};
    bool persistent_global_memory_extension{true};
    luisa::compute::ShaderOption shader_option{};
    RenderTuningConfig tuning{};
    // A fixed pool keeps the requested capacity. Adaptive sessions supply
    // their measured headroom after the rest of the executor is prepared.
    std::uint64_t scheduler_budget{UINT64_MAX};
    std::function<void()> on_after_coroutine_build{};
    std::function<void()> on_before_register_extensions{};
};

// Complete binding packet for one logical path-program dispatch. Keeping this
// packet scheduler-neutral makes the session batching policy independent of
// whether the program is submitted as one shader or through Luisa's coroutine
// scheduler.
struct PathKernelDispatch {
    luisa::compute::BufferView<luisa::float4> combined;
    luisa::compute::BufferView<luisa::float4> normal;
    luisa::compute::BufferView<luisa::float4> albedo;
    luisa::compute::BufferView<luisa::float4> light_passes;
    luisa::compute::BufferView<luisa::uint> sample_count;
    luisa::compute::BufferView<luisa::float4> volume_guiding_raw;
    luisa::compute::BufferView<luisa::uint> volume_guiding_denoised;
    luisa::compute::BufferView<luisa::float4> path_trace;
    luisa::compute::BufferView<luisa::float4> diagnostic_aovs;
    std::uint32_t sample_first{};
    std::uint32_t samples{};
    luisa::compute::BufferView<float> filter_table;
    RenderKernelParameters parameters{};
    // Logical launch shape for a contiguous row band. Per-sample execution
    // uses (width, height, samples), with samples mapped exclusively through
    // dispatch.z; the serial megakernel uses the same 2D pixel topology and
    // loops its sample count inside each invocation.
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t pixel_count{};

    // The session supplies valid bindings even when an optional pass only
    // has a single slot. Tiling slices full-size views and keeps that slot.
    [[nodiscard]] bool has_normal_albedo() const noexcept {
        return pixel_count && normal.size() >= pixel_count && albedo.size() >= pixel_count;
    }

    [[nodiscard]] bool has_pixel_filter() const noexcept {
        return filter_table.size() >= sensors::pixel_filter_table_size;
    }
};

class PathKernelExecutor final {

private:
    std::unique_ptr<PathKernelExecutorImpl> _impl;

private:
    explicit PathKernelExecutor(
        std::unique_ptr<PathKernelExecutorImpl> impl) noexcept;

  friend PathKernelExecutor
  build_path_kernel_executor(luisa::compute::Device &device,
        const PathKernelConfig &path,
        const PathKernelExecutorConfig &config);

public:
    PathKernelExecutor() noexcept;
    ~PathKernelExecutor() noexcept;
    PathKernelExecutor(PathKernelExecutor &&) noexcept;
    PathKernelExecutor &operator=(PathKernelExecutor &&) noexcept;
    PathKernelExecutor(const PathKernelExecutor &) = delete;
    PathKernelExecutor &operator=(const PathKernelExecutor &) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] PathScheduler scheduler() const noexcept;
    [[nodiscard]] scheduler::ReplayStages bound_residency() const noexcept;
    [[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
    device_memory_usage() const noexcept;

  void dispatch(luisa::compute::Stream &stream,
        const PathKernelDispatch &dispatch) const noexcept;
};

[[nodiscard]] scheduler::ReplayStages custom_runner_replay_stages(
    const PathKernelConfig &path,
    const PathKernelExecutorConfig &config) noexcept;

// Before recording a traversal, validate non-replay memory budgets and prepare
// any eager bindings that are not covered by the requested replay stages.
void prepare_resident_subpath(const PathKernelConfig &path,
                              const PathKernelExecutorConfig &config,
                              scheduler::ReplayStages replay = {});

[[nodiscard]] PathKernelExecutor
build_path_kernel_executor(luisa::compute::Device &device,
    const PathKernelConfig &path,
    const PathKernelExecutorConfig &config);

}// namespace psycles::render::detail
