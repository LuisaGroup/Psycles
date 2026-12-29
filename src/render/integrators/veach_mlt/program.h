#pragma once

#include "bootstrap.h"
#include "direct.h"
#include "proposal.h"
#include "../transport/bidir/residency.h"
#include "../../schedule/coro/coro_transitions.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/sample_waves.h"

#include <array>
#include <optional>

namespace psycles::render::detail::veach_mlt {

using namespace bidir;

// Direct-only renders bind no indirect storage. Otherwise direct sampling,
// bootstrap and proposal are global phases. Mutually exclusive mutations
// share one continuation graph with one entry and one result per chain.
// All launches drain on the same stream before their outputs are consumed.
class Traversal {
  using Direct = scheduler::SubpathProgram<
      Buffer<float>, RenderKernelParameters, BidirCameraParams,
      luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint>;
  using Bootstrap = scheduler::SubpathProgram<
      Buffer<float>, Buffer<VeachPathHeaderGpu>, Buffer<VeachVertexGpu>,
      Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      RenderKernelParameters, BidirCameraParams,
      luisa::uint, luisa::uint, luisa::uint, luisa::uint>;
  using Proposal = scheduler::SubpathProgram<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      Buffer<luisa::uint>, Buffer<VeachVertexGpu>, Buffer<luisa::float2>,
      Buffer<luisa::uint>, RenderKernelParameters, BidirCameraParams, luisa::uint, luisa::uint>;

  std::shared_ptr<SceneData> _scene;
  CameraProjection _projection;
  BidirLightMeta _lights;
  PathKernelExecutorConfig _execution;
  scene::IntegratorConfig _config;
  BidirSurfaceContextOptions _surf_opts{};
  std::optional<Direct> _direct;
  std::optional<Bootstrap> _bootstrap;
  std::optional<Proposal> _proposal;
  mutable std::optional<luisa::compute::coro::CoroSchedulerDeviceMemoryUsage> _direct_quote;
  mutable std::optional<std::array<
      luisa::compute::coro::CoroSchedulerDeviceMemoryUsage, 2u>>
      _indirect_quotes;

  [[nodiscard]] PathKernelExecutorConfig indirect_execution() const noexcept {
    auto exec = _execution;
    exec.wavefront_frame_capacity =
        std::min(_execution.wavefront_frame_capacity, std::max(32768u, _config.mlt_num_chains));
    return exec;
  }

  auto make_direct_recorder() const noexcept {
    return [scene = _scene, proj = _projection, lights = _lights, surf_opts = _surf_opts](
               PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
      return [scene, proj, lights = lights.with_residency(residency),
              surf_opts = surf_opts.with_residency(residency), cuts](
                 BufferVar<float> splat_rgb, Var<RenderKernelParameters> params,
                 Var<BidirCameraParams> cam, UInt first_pixel, UInt pixel_count,
                 UInt first_sample, UInt num_lanes, UInt depth) noexcept {
        veach_direct_wave_lane(scene, proj, lights, params, cam, splat_rgb,
                               first_pixel, pixel_count, first_sample, num_lanes,
                               depth, cuts, surf_opts);
      };
    };
  }

  auto make_bootstrap_recorder() const noexcept {
    const auto indirect_surf_opts = _surf_opts.without_lod_telemetry();
    return [scene = _scene, proj = _projection, lights = _lights, indirect_surf_opts](
               PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
      return [scene, proj, lights = lights.with_residency(residency),
              indirect_surf_opts = indirect_surf_opts.with_residency(residency), cuts](
                 BufferFloat weights, BufferVar<VeachPathHeaderGpu> headers,
                 BufferVar<VeachVertexGpu> vertices,
                 BufferVar<BidirVertexGpu> camera_scratch,
                 BufferVar<BidirVertexGpu> light_scratch,
                 Var<RenderKernelParameters> params, Var<BidirCameraParams> cam,
                 UInt count, UInt depth, UInt offset, UInt seed) noexcept {
        const UInt lane = dispatch_x();
        $if(lane >= count) { $return(); };
        const UInt max_vertices = depth + 2u;
        const UInt base = lane * max_vertices;
        BufferedVertices camera{camera_scratch, base}, light{light_scratch, base};
        veach_bootstrap_sample(camera, light, scene, proj, lights, weights, headers, vertices,
                               params, cam, offset + lane, seed, depth, max_vertices, cuts,
                               indirect_surf_opts);
      };
    };
  }

  auto make_proposal_recorder() const noexcept {
    const auto indirect_surf_opts = _surf_opts.without_lod_telemetry();
    return [scene = _scene, proj = _projection, lights = _lights, cfg = _config,
            indirect_surf_opts](PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
      return [scene, proj, lights = lights.with_residency(residency), cfg,
              indirect_surf_opts = indirect_surf_opts.with_residency(residency), cuts](
                 BufferVar<VeachPathHeaderGpu> cur_hdrs,
                 BufferVar<VeachPathHeaderGpu> prop_hdrs,
                 BufferFloat prop_acc,
                 BufferVar<VeachVertexGpu> chain_verts,
                 BufferVar<BidirVertexGpu> bidir_cam,
                 BufferVar<BidirVertexGpu> bidir_light,
                 BufferUInt rng_state,
                 BufferVar<VeachVertexGpu> work_verts,
                 BufferFloat2 norm_sum_buf,
                 BufferUInt norm_cnt_buf,
                 Var<RenderKernelParameters> params,
                 Var<BidirCameraParams> cam,
                 UInt chains,
                 UInt max_verts) noexcept {
        Callable<void(luisa::uint)> propose = [&](UInt chain) noexcept {
          propose_chain(
              scene, proj, lights, cfg, cur_hdrs, prop_hdrs, prop_acc, chain_verts,
              bidir_cam, bidir_light, rng_state, work_verts, norm_sum_buf, norm_cnt_buf,
              params, cam, chains, max_verts, chain, cuts, indirect_surf_opts);
        };
        propose(dispatch_x());
      };
    };
  }

  // All five cuts are alternative destinations of the same entry.
  inline static constexpr std::initializer_list<const char *> proposal_refill{
      mutation_bidir, mutation_lens, mutation_caustic, mutation_multichain, mutation_manifold};

  void compile_direct() {
    auto &program = _direct.emplace();
    bidir::compile_staged_subpath(program, _scene, _execution, "veach_direct",
                                  make_direct_recorder());
  }

  void compile_indirect() {
    const auto exec = indirect_execution();

    {
      auto &program = _bootstrap.emplace();
      const auto record_boot = make_bootstrap_recorder();
      if (_lights.light_dist_count > 0u) {
        bidir::compile_staged_subpath(
            program, _scene, exec, "veach_bootstrap", record_boot,
            {path_transition::intersect_camera_subpath, path_transition::intersect_light_subpath});
      } else {
        bidir::compile_staged_subpath(
            program, _scene, exec, "veach_bootstrap", record_boot,
            {path_transition::intersect_camera_subpath});
      }
    }

    bidir::compile_staged_subpath(
        _proposal.emplace(), _scene, exec, "veach_proposal",
        make_proposal_recorder(), proposal_refill);
  }

public:
  Traversal(const std::shared_ptr<SceneData> &scene, CameraProjection projection,
            BidirLightMeta lights, const PathKernelExecutorConfig &execution,
            const scene::IntegratorConfig &config,
            BidirSurfaceContextOptions surf_opts = {})
      : _scene{scene}, _projection{projection}, _lights{lights}, _execution{execution},
        _config{config}, _surf_opts{surf_opts} {
    // Session construction callbacks may refer to stack-bound preflight
    // state. Residency has already been established by the runner.
    _execution.on_before_register_extensions = {};
    _execution.on_after_coroutine_build = {};
  }

  void prepare(bool indirect) {
    if (!_direct) { compile_direct(); }
    if (indirect && !_bootstrap) { compile_indirect(); }
  }

  [[nodiscard]] bool has_direct() const noexcept { return _direct.has_value(); }
  [[nodiscard]] bool has_indirect() const noexcept { return _bootstrap.has_value(); }
  void account_direct_memory(CoroSchedulerMemoryAccounting &acc) const noexcept {
    if (_direct) { acc.add_live(_direct->device_memory_usage()); }
  }
  void quote_direct_memory(CoroSchedulerMemoryAccounting &acc) const noexcept {
    if (!_direct_quote) {
      _direct_quote = bidir::quote_staged_subpath<Direct>(
          _scene, _execution, make_direct_recorder());
    }
    acc.add_cold(*_direct_quote);
  }
  void account_indirect_memory(CoroSchedulerMemoryAccounting &acc) const noexcept {
    if (_bootstrap) { acc.add_live(_bootstrap->device_memory_usage()); }
    if (_proposal) { acc.add_live(_proposal->device_memory_usage()); }
  }
  void quote_indirect_memory(CoroSchedulerMemoryAccounting &acc) const noexcept {
    if (!_indirect_quotes) {
      const auto exec = indirect_execution();
      auto &quotes = _indirect_quotes.emplace();
      const auto record_boot = make_bootstrap_recorder();
      quotes[0u] = _lights.light_dist_count > 0u
                       ? bidir::quote_staged_subpath<Bootstrap>(
                             _scene, exec, record_boot,
                             {path_transition::intersect_camera_subpath,
                              path_transition::intersect_light_subpath})
                       : bidir::quote_staged_subpath<Bootstrap>(
                             _scene, exec, record_boot,
                             {path_transition::intersect_camera_subpath});
      quotes[1u] = bidir::quote_staged_subpath<Proposal>(
          _scene, exec, make_proposal_recorder(), proposal_refill);
    }
    for (const auto &q : *_indirect_quotes) {
      acc.add_cold(q);
    }
  }
  [[nodiscard]] scheduler::ReplayStages bound_residency() const noexcept {
    if (!_direct) { return {}; }
    auto stages = _direct->bound_residency();
    auto combine = [&](const auto &prog) noexcept {
      const auto p = prog.bound_residency();
      stages = {.textures = stages.textures && p.textures,
                .geometry = stages.geometry && p.geometry,
                .partitions = stages.partitions && p.partitions};
    };
    if (_bootstrap) { combine(*_bootstrap); }
    if (_proposal) { combine(*_proposal); }
    return stages;
  }

  void direct(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
              Shape shape, Buffers &storage) {
    const auto pixels = shape.batch.pixels;
    const auto samples = std::max(dispatch.samples, 1u);
    const auto limit = _direct->capacity() ? _direct->capacity()
                                           : std::max(1u, _execution.wavefront_frame_capacity);
    const scheduler::SampleWaves waves{pixels, samples, limit};
    waves.record(dispatch.sample_first, [&](const scheduler::SampleWaves::Wave &wave) {
      _direct->dispatch(
          stream, wave.lanes, storage.splat.buffer(), dispatch.parameters, cam,
          wave.first_pixel, wave.pixel_count, wave.first_sample, wave.lanes,
          shape.batch.depth);
    });
  }

  void bootstrap(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
                 Shape shape, Buffers &storage, std::uint32_t seed) {
    const auto count = shape.batch.bootstrap;
    for (std::uint32_t offset = 0u; offset < count;) {
      const auto lanes = std::min(count - offset, shape.batch.chains);
      _bootstrap->dispatch(
          stream, lanes, storage.boot_weights, storage.boot_headers, storage.boot_verts,
          storage.bidir_cam, storage.bidir_light, dispatch.parameters, cam, lanes,
          shape.batch.depth, offset, seed);
      offset += lanes;
    }
  }

  void propose(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
               Shape shape, Buffers &storage) {
    const auto num_chains = shape.batch.chains;
    _proposal->dispatch(
        stream, num_chains,
        storage.cur_headers, storage.prop_headers, storage.prop_acc, storage.chain_verts,
        storage.bidir_cam, storage.bidir_light, storage.chain_rng_state, storage.work_verts,
        storage.chain_norm_sum, storage.chain_norm_cnt,
        dispatch.parameters, cam, num_chains, shape.vertices());
  }
};

} // namespace psycles::render::detail::veach_mlt
