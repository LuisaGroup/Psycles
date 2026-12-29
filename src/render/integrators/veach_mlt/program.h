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
// bootstrap and each proposal strategy keep separate coroutine programs.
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
  using ClearCountsKernelT = Shader1D<Buffer<luisa::uint>>;
  using PickKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<luisa::uint>, Buffer<luisa::int4>,
      Buffer<luisa::uint>, Buffer<luisa::uint>, std::uint32_t>;
  using StepBidir = scheduler::SubpathProgram<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      Buffer<luisa::uint>, Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<luisa::float2>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, luisa::uint, luisa::uint>;
  using StepPerturb = scheduler::SubpathProgram<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<VeachVertexGpu>,
      Buffer<luisa::uint>, Buffer<luisa::int4>,
      Buffer<luisa::uint>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, luisa::uint>;

  std::shared_ptr<SceneData> _scene;
  CameraProjection _projection;
  BidirLightMeta _lights;
  PathKernelExecutorConfig _execution;
  scene::IntegratorConfig _config;
  BidirSurfaceContextOptions _surf_opts{};
  std::optional<Direct> _direct;
  std::optional<Bootstrap> _bootstrap;
  std::optional<ClearCountsKernelT> _clear_counts_k;
  std::optional<PickKernelT> _pick_kernel;
  std::optional<StepBidir> _step_bidir;
  std::array<std::optional<StepPerturb>, mutation_classes - 1u> _perturb;
  mutable std::optional<luisa::compute::coro::CoroSchedulerDeviceMemoryUsage> _direct_quote;
  mutable std::optional<std::array<
      luisa::compute::coro::CoroSchedulerDeviceMemoryUsage, 1u + mutation_classes>>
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

  auto make_step_bidir_recorder() const noexcept {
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
                 BufferUInt mut_queues,
                 BufferUInt mut_counts,
                 BufferFloat2 norm_sum_buf,
                 BufferUInt norm_cnt_buf,
                 Var<RenderKernelParameters> params,
                 Var<BidirCameraParams> cam,
                 UInt chains,
                 UInt max_verts) noexcept {
        maybe_suspend(cuts, path_transition::residency_entry);
        propose_bidir(
            scene, proj, lights, cfg, cur_hdrs, prop_hdrs, prop_acc, chain_verts,
            bidir_cam, bidir_light, rng_state, mut_queues, mut_counts, norm_sum_buf,
            norm_cnt_buf, params, cam, chains, max_verts, dispatch_x(), cuts,
            indirect_surf_opts);
      };
    };
  }

  auto make_perturb_recorder(std::uint32_t kind) const noexcept {
    const auto indirect_surf_opts = _surf_opts.without_lod_telemetry();
    return [scene = _scene, proj = _projection, lights = _lights, cfg = _config,
            indirect_surf_opts, kind](PathCoroutineCutPolicy cuts,
                                      scheduler::ReplayStages residency) {
      return [scene, proj, lights = lights.with_residency(residency), cfg,
              indirect_surf_opts = indirect_surf_opts.with_residency(residency),
              kind, cuts](
                 BufferVar<VeachPathHeaderGpu> cur_hdrs,
                 BufferVar<VeachPathHeaderGpu> prop_hdrs,
                 BufferFloat prop_acc,
                 BufferVar<VeachVertexGpu> chain_verts,
                 BufferVar<VeachVertexGpu> work_verts,
                 BufferUInt rng_state,
                 BufferVar<luisa::int4> mut_info,
                 BufferUInt mut_queues,
                 BufferUInt mut_counts,
                 Var<RenderKernelParameters> params,
                 Var<BidirCameraParams> cam,
                 UInt chains) noexcept {
        maybe_suspend(cuts, path_transition::residency_entry);
        const UInt tid = dispatch_x();
        const UInt active_n = min(mut_counts.read(kind), chains);
        $if(tid < active_n) {
          const UInt c = mut_queues.read(chains * kind + tid);
          const auto info = mut_info.read(c);
          BidirSurfaceContext surf_ctx{scene, params, proj, indirect_surf_opts};
          samplers::pcg::Stream rng{};
          rng.state = rng_state.read(c);
          rng.inc = ((c + 1u) << 1u) | 1u;
          const UInt cur_base = c * kVeachMaxVerts;
          const UInt prop_base = (chains + c) * kVeachMaxVerts;
          const auto cur_hdr = cur_hdrs.read(c);
          Var<VeachPathHeaderGpu> prop_hdr = prop_hdrs.read(c);
          const auto apply = [&](auto mutate) {
            return mutate(scene, surf_ctx, lights, params, cam, cfg,
                          chain_verts, cur_base, cur_hdr, chain_verts, prop_base,
                          prop_hdr, info.y, rng, cuts);
          };
          const auto acc = [&]() -> Float {
            if (kind == 1u) { return apply(veach_mutate_lens); }
            if (kind == 2u) { return apply(veach_mutate_caustic); }
            if (kind == 3u) { return apply(veach_mutate_multichain); }
            return veach_mutate_manifold(
                scene, surf_ctx, lights, params, cam, cfg, chain_verts, cur_base,
                cur_hdr, chain_verts, prop_base, prop_hdr, work_verts,
                c * (kMaxManifoldChain + 2u), info.y, info.z, rng, cuts);
          }();
          prop_hdrs.write(c, prop_hdr);
          prop_acc.write(c, acc);
          rng_state.write(c, rng.state);
        };
      };
    };
  }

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

    const ShaderOption opt{.enable_cache = _execution.shader_option.enable_cache};
    {
      Kernel1D ck = [](BufferUInt counts) noexcept {
        set_block_size(32u);
        const UInt i = dispatch_x();
        $if(i < mutation_classes) {
          counts.write(i, 0u);
        };
      };
      ck.function()->set_name("veach_clear_mut_counts");
      _clear_counts_k = _scene->device.compile(ck, opt);
    }

    {
      Kernel1D pk = [cfg = _config](BufferVar<VeachPathHeaderGpu> cur_hdrs,
                                    BufferVar<VeachPathHeaderGpu> prop_hdrs,
                                    BufferFloat prop_acc,
                                    BufferVar<VeachVertexGpu> chain_verts,
                                    BufferUInt rng_state,
                                    BufferVar<luisa::int4> mut_info,
                                    BufferUInt mut_queues,
                                    BufferUInt mut_counts,
                                    UInt chains) noexcept {
        set_block_size(128u);
        const UInt c = dispatch_x();
        $if(c < chains) {
          Var<VeachPathHeaderGpu> ph{};
          ph.len = 0u;
          ph.lum = 0.0f;
          ph.radiance = make_float3(0.0f);
          prop_hdrs.write(c, ph);
          prop_acc.write(c, 0.0f);

          Int4 choice = make_int4(-1, -1, -1, 0);
          const auto cur_hdr = cur_hdrs.read(c);
          $if(cur_hdr.len >= kVeachIndirectMinLen) {
            samplers::pcg::Stream rng{};
            rng.state = rng_state.read(c);
            rng.inc = ((c + 1u) << 1u) | 1u;
            const UInt cur_base = c * kVeachMaxVerts;
            choice = choose_mutation(chain_verts, cur_base, cur_hdr.len, cfg, rng);
            rng_state.write(c, rng.state);
          };
          mut_info.write(c, choice);
          $if(choice.x >= 0) {
            const auto kind = cast<luisa::uint>(choice.x);
            const UInt slot = mut_counts.atomic(kind).fetch_add(1u);
            mut_queues.write(kind * chains + slot, c);
          };
        };
      };
      pk.function()->set_name("veach_step_pick");
      _pick_kernel = _scene->device.compile(pk, opt);
    }

    {
      auto &program = _step_bidir.emplace();
      bidir::compile_staged_subpath(
          program, _scene, exec, "veach_step_bidir",
          make_step_bidir_recorder(),
          {path_transition::residency_entry});
    }

    constexpr std::array names{"veach_step_lens", "veach_step_caustic",
                               "veach_step_multichain", "veach_step_manifold"};
    static_assert(names.size() == mutation_classes - 1u);
    for (std::uint32_t kind = 1u; kind < mutation_classes; ++kind) {
      auto &program = _perturb[kind - 1u].emplace();
      bidir::compile_staged_subpath(
          program, _scene, exec, names[kind - 1u],
          make_perturb_recorder(kind),
          {path_transition::residency_entry});
    }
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
    if (_step_bidir) { acc.add_live(_step_bidir->device_memory_usage()); }
    for (const auto &p : _perturb) {
      if (p) { acc.add_live(p->device_memory_usage()); }
    }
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
      quotes[1u] = bidir::quote_staged_subpath<StepBidir>(
          _scene, exec, make_step_bidir_recorder(), {path_transition::residency_entry});
      for (std::uint32_t kind = 1u; kind < mutation_classes; ++kind) {
        quotes[1u + kind] = bidir::quote_staged_subpath<StepPerturb>(
            _scene, exec, make_perturb_recorder(kind), {path_transition::residency_entry});
      }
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
    if (_step_bidir) { combine(*_step_bidir); }
    for (const auto &p : _perturb) {
      if (p) { combine(*p); }
    }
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
    stream << (*_clear_counts_k)(storage.mut_counts).dispatch(mutation_classes)
           << (*_pick_kernel)(storage.cur_headers, storage.prop_headers, storage.prop_acc,
                              storage.chain_verts, storage.chain_rng_state, storage.chain_mut_info,
                              storage.mut_queues, storage.mut_counts, num_chains)
                  .dispatch(num_chains);
    _step_bidir->dispatch(
        stream, num_chains,
        storage.cur_headers, storage.prop_headers, storage.prop_acc,
        storage.chain_verts, storage.bidir_cam, storage.bidir_light,
        storage.chain_rng_state, storage.mut_queues, storage.mut_counts,
        storage.chain_norm_sum, storage.chain_norm_cnt,
        dispatch.parameters, cam, num_chains, shape.vertices());
    for (auto &program : _perturb) {
      program->dispatch(
          stream, num_chains,
          storage.cur_headers, storage.prop_headers, storage.prop_acc,
          storage.chain_verts, storage.work_verts,
          storage.chain_rng_state, storage.chain_mut_info,
          storage.mut_queues, storage.mut_counts,
          dispatch.parameters, cam, num_chains);
    }
  }
};

} // namespace psycles::render::detail::veach_mlt
