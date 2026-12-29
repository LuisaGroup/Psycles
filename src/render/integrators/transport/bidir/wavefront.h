#pragma once

#include "traversal.h"
#include "common.h"
#include "contribution.h"
#include "residency.h"

namespace psycles::render::detail::bidir {

inline constexpr std::uint32_t kWfSplatFlag = 0x80000000u;
inline constexpr std::uint32_t kWfCameraSegmentFlag = 0x40000000u;
inline constexpr std::uint32_t kWfTargetMask = 0x3fffffffu;

// Luisa float3 has 16-byte alignment. Keep all vectors together so
// the CPU layout, device record and queue memory plan have one stride.
struct WfTraceRayGpu {
  luisa::float3 origin{};
  luisa::float3 dir{0.0f, 0.0f, 1.0f};
  float t_max{kInfDist};
  luisa::uint skip_inst{kInvalidId};
  luisa::uint skip_prim{kInvalidId};
  luisa::uint2 history{};
};
static_assert(sizeof(WfTraceRayGpu) == 64u);

struct WfTraceHitGpu {
  luisa::float2 bary{};
  float t{kInfDist};
  luisa::uint inst{kInvalidId};
  luisa::uint prim{kInvalidId};
  luisa::uint hit{0u};
};

struct WfShadowItemGpu {
  luisa::float3 origin{};
  luisa::float3 dir{0.0f, 0.0f, 1.0f};
  luisa::float3 contrib{};
  float t_max{kInfDist};
  luisa::uint target_and_flag{0u};
  luisa::uint skip_inst0{kInvalidId};
  luisa::uint skip_prim0{kInvalidId};
  luisa::uint skip_inst1{kInvalidId};
  luisa::uint skip_prim1{kInvalidId};
  luisa::uint2 history{};
  luisa::uint depth{0u};
};
static_assert(sizeof(WfShadowItemGpu) == 96u);

} // namespace psycles::render::detail::bidir

LUISA_STRUCT(psycles::render::detail::bidir::WfTraceRayGpu,
             origin, dir, t_max, skip_inst, skip_prim, history){};

LUISA_STRUCT(psycles::render::detail::bidir::WfTraceHitGpu,
             bary, t, inst, prim, hit){};

LUISA_STRUCT(psycles::render::detail::bidir::WfShadowItemGpu,
             origin, dir, contrib, t_max, target_and_flag,
             skip_inst0, skip_prim0, skip_inst1, skip_prim1, history, depth){};

namespace psycles::render::detail::bidir {

// An explicit queue needs a ray record. A resumed walk reconstructs it
// directly from the live state, retaining the same self-intersection IDs.
template<typename State>
[[nodiscard]] inline Var<WfTraceRayGpu> walk_ray(
    const State &state, UInt2 history, Float t_max = Float{kInfDist}) noexcept {
  Var<WfTraceRayGpu> ray{};
  ray.origin = state.ray_o;
  ray.dir = state.ray_d;
  ray.t_max = t_max;
  ray.skip_inst = state.skip_inst;
  ray.skip_prim = state.skip_prim;
  ray.history = history;
  return ray;
}

template<typename State>
[[nodiscard]] inline Var<WfTraceRayGpu> walk_ray(const State &state) noexcept {
  return walk_ray(state, state.history);
}

template<typename State>
inline void enqueue_walk_ray(const State &state, const UInt &lane, const BufferUInt &active,
                             const BufferVar<WfTraceRayGpu> &rays, const BufferUInt &counters,
                             UInt offset, Float t_max = Float{kInfDist}) noexcept {
  const UInt slot = counters.atomic(offset).fetch_add(1u);
  active.write(slot, lane);
  rays.write(slot, walk_ray(state, state.history, t_max));
}

// Shared device recorders. Ray ownership (a frame or an explicit queue)
// does not affect skip IDs, curve traversal or the miss representation.
[[nodiscard]] Var<WfTraceHitGpu> intersect_closest_task(
    const std::shared_ptr<SceneData> &scene,
    const Var<WfTraceRayGpu> &ray,
    scheduler::ReplayStages residency = {}) noexcept;
[[nodiscard]] Bool resolve_shadow_task(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    Var<WfShadowItemGpu> &item,
    scheduler::ReplayStages residency = {}) noexcept;

// Atomically accumulate RGB into a flat float buffer of stride 3.
inline void wf_atomic_add_rgb3(const BufferVar<float> &buf,
                               UInt idx,
                               Float3 c,
                               bool allow_signed = false) noexcept {
  $if(is_finite3(c)) {
    const Float3 sc = allow_signed ? c : max(c, make_float3(0.0f));
    const UInt base = idx * 3u;
    if (allow_signed) {
      $if(sc.x != 0.0f) { static_cast<void>(buf.atomic(base + 0u).fetch_add(sc.x)); };
      $if(sc.y != 0.0f) { static_cast<void>(buf.atomic(base + 1u).fetch_add(sc.y)); };
      $if(sc.z != 0.0f) { static_cast<void>(buf.atomic(base + 2u).fetch_add(sc.z)); };
    } else {
      $if(sc.x > 0.0f) { static_cast<void>(buf.atomic(base + 0u).fetch_add(sc.x)); };
      $if(sc.y > 0.0f) { static_cast<void>(buf.atomic(base + 1u).fetch_add(sc.y)); };
      $if(sc.z > 0.0f) { static_cast<void>(buf.atomic(base + 2u).fetch_add(sc.z)); };
    }
  };
}

// Both local continuations and explicit queues use this representation.
// Preserve the two endpoint exclusions and the finite-light epsilon.
// The contribution and destination are estimator-specific. Visibility
// uses the same segment and skip IDs for all shadow payloads.
template<typename Item>
inline void set_shadow_ray(Item &item, const Float3 &p0, const Float3 &ng0,
                           UInt inst0, UInt prim0, const Float3 &dir, const Float &dist,
                           UInt inst1, UInt prim1, const Bool &is_infinite_p1) noexcept {
  item.origin = offset_ray_origin_dir(p0, ng0, dir);
  item.t_max = select(max(dist - 2.0f * kRayEps, 0.0f), kInfDist, is_infinite_p1);
  item.dir = dir;
  item.skip_inst0 = inst0;
  item.skip_prim0 = prim0;
  item.skip_inst1 = inst1;
  item.skip_prim1 = prim1;
}

[[nodiscard]] inline Var<WfShadowItemGpu> make_shadow_task(
    Float3 p0, Float3 ng0, UInt inst0, UInt prim0,
    Float3 dir, Float dist, UInt inst1, UInt prim1, Bool is_infinite_p1,
    UInt target_idx, Bool is_splat, const Contribution &contrib, UInt2 history,
    Bool camera_segment = false, Bool preverified = false,
    bool allow_signed = false) noexcept {
  Var<WfShadowItemGpu> item{};
  set_shadow_ray(item, p0, ng0, inst0, prim0, dir, dist, inst1, prim1, is_infinite_p1);
  $if(preverified) {
    item.t_max = 0.0f;
  };
  item.target_and_flag = (target_idx & kWfTargetMask) |
                         select(0u, kWfSplatFlag, is_splat) |
                         select(0u, kWfCameraSegmentFlag, camera_segment);
  item.contrib = allow_signed ? contrib.rgb : max(contrib.rgb, make_float3(0.0f));
  item.depth = contrib.depth;
  item.history = history;
  return item;
}

template<typename Emit>
inline void record_shadow_direction(
    Emit &&emit, Float3 p0, Float3 ng0, UInt inst0, UInt prim0,
    Float3 dir, Float dist, UInt inst1, UInt prim1, Bool is_infinite_p1,
    UInt target_idx, Bool is_splat, const Contribution &contrib, UInt2 history,
    bool allow_signed = false) noexcept {
  $if(((dist > 1.0e-6f) | is_infinite_p1) & is_finite3(contrib.rgb) &
      !is_zero_radiance(contrib.rgb, allow_signed)) {
    emit(make_shadow_task(p0, ng0, inst0, prim0, dir, dist, inst1, prim1,
                          is_infinite_p1, target_idx, is_splat, contrib, history,
                          Bool{false}, Bool{false}, allow_signed));
  };
}

inline void enqueue_shadow_task(
    const BufferVar<WfShadowItemGpu> &items, const BufferVar<luisa::uint> &counters,
    UInt offset, UInt capacity, const Var<WfShadowItemGpu> &item) noexcept {
  const UInt slot = counters.atomic(offset).fetch_add(1u);
  $if(slot < capacity) { items.write(slot, item); };
}

// Build a shadow work item matching bidir_test_visibility() ray offset & tmax semantics.
inline void wf_enqueue_shadow(
    const BufferVar<WfShadowItemGpu> &shadow_items,
    const BufferVar<luisa::uint> &shadow_count,
    UInt shadow_count_off,
    UInt shadow_cap,
    Float3 p0, Float3 ng0, UInt inst0, UInt prim0,
    Float3 p1, UInt inst1, UInt prim1, Bool is_infinite_p1,
    UInt target_idx, Bool is_splat, const Contribution &contrib, UInt2 history,
    Bool camera_segment = false, Bool preverified = false,
    bool allow_signed = false) noexcept {
  const Float3 d = p1 - p0;
  const Float d2 = dot(d, d);
  $if((preverified | (d2 > 1.0e-12f)) & is_finite3(contrib.rgb) &
      !is_zero_radiance(contrib.rgb, allow_signed)) {
    const Float dist = sqrt(max(d2, 1.0e-12f));
    const Float3 dir = d / dist;
    auto item = make_shadow_task(p0, ng0, inst0, prim0, dir, dist, inst1, prim1,
                                 is_infinite_p1, target_idx, is_splat, contrib, history,
                                 camera_segment, preverified, allow_signed);
    // Keep camera segments in exact cam_pos -> surface orientation to match
    // bidir_camera_segment_transmittance (backfacing and grazing epsilon).
    $if(camera_segment & !preverified) {
      const Float3 wi_from_cam = -dir;
      item.origin = p1 + wi_from_cam * kRayEps;
      item.dir = wi_from_cam;
      item.t_max = max(dist - 2.0f * kRayEps, 0.0f);
      item.skip_inst0 = kInvalidId;
      item.skip_prim0 = kInvalidId;
      item.skip_inst1 = inst0;
      item.skip_prim1 = prim0;
    };
    enqueue_shadow_task(shadow_items, shadow_count, shadow_count_off, shadow_cap, item);
  };
}

// Compile each traversal during runner construction only if that task
// is dispatched separately from the selected walk.
class BidirWavefrontTracer {
public:
  void compile_closest(const std::shared_ptr<SceneData> &scene, bool enable_cache);
  void compile_shadow(const std::shared_ptr<SceneData> &scene,
                      const PathKernelExecutorConfig &exec_cfg);
  void compile_shadow(const std::shared_ptr<SceneData> &scene, bool enable_cache);

  void trace_closest(Stream &stream,
                     const Buffer<WfTraceRayGpu> &rays,
                     Buffer<WfTraceHitGpu> &hits,
                     const Buffer<luisa::uint> &count_buf,
                     std::uint32_t count_offset,
                     std::uint32_t max_dispatch,
                     std::uint32_t clear_offset0 = kInvalidId,
                     std::uint32_t clear_offset1 = kInvalidId,
                     std::uint32_t clear_offset2 = kInvalidId);

  void trace_shadow(Stream &stream,
                    const Buffer<WfShadowItemGpu> &items,
                    const Buffer<luisa::uint> &count_buf,
                    std::uint32_t count_offset,
                    std::uint32_t max_dispatch,
                    Buffer<float> &cam_rgb,
                    Buffer<float> &splat_rgb, const RenderKernelParameters &params);

  void trace_shadow_single(Stream &stream,
                           const Buffer<WfShadowItemGpu> &items,
                           const Buffer<luisa::uint> &count_buf,
                           std::uint32_t count_offset,
                           std::uint32_t max_dispatch,
                           Buffer<float> &target_rgb, const RenderKernelParameters &params) {
    trace_shadow(stream, items, count_buf, count_offset, max_dispatch, target_rgb, target_rgb, params);
  }

  [[nodiscard]] scheduler::ReplayStages shadow_bound_residency() const noexcept {
    return _trace_shadow_kernel ? _trace_shadow_kernel->bound_residency()
                                 : scheduler::ReplayStages{};
  }
  [[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  shadow_device_memory_usage() const noexcept {
    return _trace_shadow_kernel ? _trace_shadow_kernel->device_memory_usage()
                                : luisa::compute::coro::CoroSchedulerDeviceMemoryUsage{};
  }

private:
  std::optional<Shader1D<
      Buffer<WfTraceRayGpu>, Buffer<WfTraceHitGpu>,
      Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      std::uint32_t, std::uint32_t, std::uint32_t>> _trace_closest_kernel;
  std::optional<ResidencyProgram1D<
      Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      Buffer<float>, Buffer<float>, RenderKernelParameters>> _trace_shadow_kernel;
};

} // namespace psycles::render::detail::bidir
