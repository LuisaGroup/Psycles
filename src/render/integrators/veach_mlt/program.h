#pragma once

#include "bootstrap.h"
#include "direct.h"
#include "proposal.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/coro/subpath_program.h"

#include <variant>

namespace psycles::render::detail::veach_mlt {

using namespace bidir;

// Direct-only renders bind no indirect storage. Otherwise direct sampling,
// bootstrap and all five proposal strategies reuse one continuation arena.
// All three launches drain before their outputs are consumed.
class Traversal {
  using Direct = scheduler::SubpathProgram<
      Buffer<luisa::float4>, RenderKernelParameters, BidirCameraParams,
      luisa::uint, luisa::uint, luisa::uint, luisa::uint>;
  enum class Phase : luisa::uint { direct, bootstrap, proposal };
  using Indirect = scheduler::SubpathProgram<
      Buffer<luisa::float4>, Buffer<float>, Buffer<VeachPathHeaderGpu>,
      Buffer<VeachVertexGpu>, Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      Buffer<VeachPathHeaderGpu>, Buffer<luisa::uint>, Buffer<VeachVertexGpu>,
      Buffer<luisa::float2>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, luisa::uint, luisa::uint, luisa::uint,
      luisa::uint, luisa::uint, luisa::uint, luisa::uint>;

  std::shared_ptr<SceneData> _scene;
  CameraProjection _projection;
  BidirLightMeta _lights;
  PathKernelExecutorConfig _execution;
  scene::IntegratorConfig _config;
  std::variant<std::monostate, Direct, Indirect> _program;

  void compile_direct() {
    auto &program = _program.emplace<Direct>();
    program.compile(_scene->device, [this](PathCoroutineCutPolicy cuts) {
      return [scene = _scene, proj = _projection, lights = _lights, cuts](
                 BufferFloat4 combined, Var<RenderKernelParameters> params,
                 Var<BidirCameraParams> cam, UInt count, UInt first, UInt samples, UInt depth) noexcept {
        const UInt pixel = dispatch_x();
        $if(pixel < count) {
          veach_direct_pixel(scene, proj, lights, params, cam, combined, pixel,
                             first, samples, depth, cuts);
        };
      };
    }, "veach_direct", _execution);
  }

  void compile_indirect() {
    auto &program = _program.emplace<Indirect>();
    program.compile(_scene->device, [this](PathCoroutineCutPolicy cuts) {
      return [scene = _scene, proj = _projection, lights = _lights, cfg = _config, cuts](
                 BufferFloat4 combined, BufferFloat weights, BufferVar<VeachPathHeaderGpu> headers,
                 BufferVar<VeachVertexGpu> vertices,
                 BufferVar<BidirVertexGpu> camera_scratch, BufferVar<BidirVertexGpu> light_scratch,
                 BufferVar<VeachPathHeaderGpu> current, BufferUInt rng,
                 BufferVar<VeachVertexGpu> work, BufferFloat2 norm_sum, BufferUInt norm_count,
                 Var<RenderKernelParameters> params, Var<BidirCameraParams> cam, UInt count,
                 UInt first, UInt samples, UInt depth, UInt phase, UInt offset, UInt seed) noexcept {
        const UInt lane = dispatch_x();
        $if(lane >= count) { $return(); };
        $if(phase == static_cast<luisa::uint>(Phase::direct)) {
          veach_direct_pixel(scene, proj, lights, params, cam, combined, lane,
                             first, samples, depth, cuts);
        }
        $elif(phase == static_cast<luisa::uint>(Phase::bootstrap)) {
          const UInt max_vertices = depth + 2u;
          const UInt base = lane * max_vertices;
          BufferedVertices camera{camera_scratch, base}, light{light_scratch, base};
          veach_bootstrap_sample(camera, light, scene, proj, lights, weights, headers, vertices,
                                 params, cam, offset + lane, seed, depth, max_vertices, cuts);
        }
        $else {
          propose_chain(scene, proj, lights, cfg, current, headers, weights, vertices,
                        camera_scratch, light_scratch, rng, work, norm_sum,
                        norm_count, params, cam, count, depth + 2u, lane, cuts);
        };
      };
    }, "veach_subpaths", _execution,
       {path_transition::intersect_closest, path_transition::intersect_camera_subpath,
        path_transition::intersect_proposal_light, path_transition::intersect_proposal_camera,
        path_transition::veach_lens_ray, path_transition::veach_caustic_ray,
        path_transition::veach_multichain_ray, path_transition::veach_manifold_ray});
  }

  void launch(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
              Shape shape, Buffers &storage, std::uint32_t lanes, Phase phase,
              std::uint32_t offset = 0u, std::uint32_t seed = 0u) {
    // The bootstrap and proposal phases have disjoint outputs with identical
    // element types. Bind the destination at launch instead of copying paths.
    const bool proposal = phase == Phase::proposal;
    std::get<Indirect>(_program).dispatch(
        stream, lanes, dispatch.combined,
        proposal ? storage.prop_acc : storage.boot_weights,
        proposal ? storage.prop_headers : storage.boot_headers,
        proposal ? storage.chain_verts : storage.boot_verts,
        storage.bidir_cam, storage.bidir_light, storage.cur_headers,
        storage.chain_rng_state, storage.work_verts,
        storage.chain_norm_sum, storage.chain_norm_cnt, dispatch.parameters, cam,
        lanes, dispatch.sample_first, std::max(dispatch.samples, 1u), shape.batch.depth,
        static_cast<luisa::uint>(phase), offset, seed);
  }

public:
  Traversal(const std::shared_ptr<SceneData> &scene, CameraProjection projection,
            BidirLightMeta lights, const PathKernelExecutorConfig &execution,
            const scene::IntegratorConfig &config)
      : _scene{scene}, _projection{projection}, _lights{lights}, _execution{execution}, _config{config} {
    // Session construction callbacks may refer to stack-bound preflight
    // state. Residency has already been established by the runner.
    _execution.on_before_register_extensions = {};
    _execution.on_after_coroutine_build = {};
  }

  void prepare(bool indirect) {
    if (indirect) {
      if (!std::holds_alternative<Indirect>(_program)) { compile_indirect(); }
    } else if (!std::holds_alternative<Direct>(_program)) {
      compile_direct();
    }
  }

  void direct(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
              Shape shape, Buffers &storage) {
    const auto pixels = shape.batch.pixels;
    if (shape.vertices() < kVeachIndirectMinLen) {
      std::get<Direct>(_program).dispatch(
          stream, pixels, dispatch.combined, dispatch.parameters, cam, pixels,
          dispatch.sample_first, std::max(dispatch.samples, 1u), shape.batch.depth);
    } else {
      launch(stream, dispatch, cam, shape, storage, pixels, Phase::direct);
    }
  }

  void bootstrap(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
                 Shape shape, Buffers &storage, std::uint32_t seed) {
    const auto count = shape.batch.bootstrap;
    for (std::uint32_t offset = 0u; offset < count;) {
      const auto lanes = std::min(count - offset, shape.batch.chains);
      launch(stream, dispatch, cam, shape, storage, lanes, Phase::bootstrap, offset, seed);
      offset += lanes;
    }
  }

  void propose(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
               Shape shape, Buffers &storage) {
    launch(stream, dispatch, cam, shape, storage, shape.batch.chains, Phase::proposal);
  }
};

} // namespace psycles::render::detail::veach_mlt
