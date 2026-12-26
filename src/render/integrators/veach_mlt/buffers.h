#pragma once

#include "types.h"
#include "../transport/mlt/batch.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/memory/buffer_plan.h"

#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/memory/render_memory.h>

namespace psycles::render::detail::veach_mlt {

using namespace bidir;

inline constexpr std::uint32_t kVeachIndirectMinLen = 4u;
inline constexpr std::uint32_t mutation_classes = 5u;

struct Shape {
  mlt::Batch batch;
  scheduler::SubpathMode mode;

  [[nodiscard]] bool scalar() const noexcept {
    return mode == scheduler::SubpathMode::scalar;
  }
  [[nodiscard]] bool queued() const noexcept {
    return mode == scheduler::SubpathMode::queued;
  }

  [[nodiscard]] static Shape for_render(const RenderMemoryRequest &request) noexcept {
    const bool scalar = platform::execution_policy(request.device).is_scalar_cpu();
    const auto &cfg = request.integrator;
    // Preserve the original CPU occupancy threshold and normalization
    // sample count. A progressive query must cover the higher threshold.
    const auto mutations = std::uint64_t{request.pixels} * request.samples;
    const auto limit = !scalar ? 32768u :
                       (!request.samples || mutations >= 262144u) ? 4096u : 2048u;
    const auto bootstrap = cfg.mlt_bootstrap_samples == 65536u ? 131072u : cfg.mlt_bootstrap_samples;
    return {mlt::Batch::make(bootstrap, cfg.mlt_num_chains, limit, UINT32_MAX,
                             request.pixels, request.samples, request.max_bounces),
            scheduler::select_subpath_mode(request.device, request.scheduler)};
  }

  [[nodiscard]] std::uint32_t vertices() const noexcept {
    return std::min(batch.depth + 2u, kVeachMaxVerts);
  }
};

struct Buffers {
  // The full-film direct pass can be wider than either MLT phase.
  using MemoryProvider = RenderMemoryProvider;

  BidirSplatFilm splat;
  Buffer<float> boot_weights;
  Buffer<VeachPathHeaderGpu> boot_headers;
  Buffer<VeachVertexGpu> boot_verts;
  Buffer<VeachPathHeaderGpu> cur_headers;
  Buffer<VeachPathHeaderGpu> prop_headers;
  Buffer<float> prop_acc;
  Buffer<luisa::uint> chain_rng_state;
  Buffer<luisa::float2> chain_norm_sum;
  Buffer<luisa::uint> chain_norm_cnt;
  Buffer<luisa::int4> chain_mut_info;
  Buffer<luisa::uint> mut_queues;
  Buffer<luisa::uint> mut_counts;
  Buffer<VeachVertexGpu> chain_verts;
  Buffer<VeachVertexGpu> work_verts;
  Buffer<BidirVertexGpu> bidir_cam;
  Buffer<BidirVertexGpu> bidir_light;
  Buffer<luisa::uint> chain_boot_idx;

  [[nodiscard]] static core::RenderMemoryPlan
  cold_plan(const RenderMemoryRequest &request) noexcept {
    return Buffers{}.plan(Shape::for_render(request));
  }

  [[nodiscard]] core::RenderMemoryPlan plan(Shape shape) const noexcept {
    core::RenderMemoryPlan result;
    visit(*this, shape, scheduler::MeasureBuffers{result});
    return result;
  }

  void reserve(Device &device, Shape shape) {
    visit(*this, shape, scheduler::ReserveBuffers{device});
  }

private:
  template<typename Self, typename Request>
  static void visit(Self &self, Shape shape, Request request) {
    const auto &batch = shape.batch;
    if (!batch.pixels) { return; }
    request(self.splat.buffer(), bidir::BidirSplatFilm::value_count(batch.pixels));
    // A direct-only batch needs no new indirect storage. Still visit
    // previously allocated buffers so live memory remains visible.
    const bool indirect = shape.vertices() >= kVeachIndirectMinLen;
    const std::size_t bootstrap = indirect ? batch.bootstrap : 0u;
    const std::size_t chains = indirect ? batch.chains : 0u;
    request(self.boot_weights, bootstrap);
    request(self.boot_headers, bootstrap);
    request(self.boot_verts, bootstrap * kVeachMaxVerts);
    request(self.cur_headers, chains);
    request(self.chain_rng_state, chains);
    request(self.chain_norm_sum, chains);
    request(self.chain_norm_cnt, chains);
    request(self.chain_verts, chains * 2u * kVeachMaxVerts);
    request(self.work_verts, chains * (kMaxManifoldChain + 2u));
    request(self.chain_boot_idx, chains);
    request(self.bidir_cam, chains * shape.vertices());
    request(self.bidir_light, chains * shape.vertices());
    // Visit dormant buffers too. A smaller batch cannot release storage
    // that the stream may still be reading from the previous submission.
    const auto proposals = shape.scalar() ? 0u : chains;
    const auto queued = shape.scalar() ? 0u : chains;
    request(self.prop_headers, proposals);
    request(self.prop_acc, proposals);
    request(self.chain_mut_info, queued);
    request(self.mut_queues, queued * mutation_classes);
    request(self.mut_counts, queued ? mutation_classes : 0u);
  }
};

} // namespace psycles::render::detail::veach_mlt
