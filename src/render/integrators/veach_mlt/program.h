#pragma once

#include "bootstrap.h"
#include "direct.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/coro/subpath_program.h"

#include <variant>

namespace psycles::luisa_backend::detail::veach_mlt {

using namespace bidir;

// One scheduler per runner. Direct-only renders bind no bootstrap buffers.
// For indirect renders the two launches reuse the same continuation arena.
// Bootstrapping finishes before any chain uses its vertex scratch.
class Traversal {
  using Direct = scheduler::SubpathProgram<
      Buffer<luisa::float4>, RenderKernelParameters, BidirCameraParams,
      luisa::uint, luisa::uint, luisa::uint, luisa::uint>;
  using Both = scheduler::SubpathProgram<
      Buffer<luisa::float4>, Buffer<float>, Buffer<VeachPathHeaderGpu>,
      Buffer<VeachVertexGpu>, Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      RenderKernelParameters, BidirCameraParams, luisa::uint, luisa::uint, luisa::uint,
      luisa::uint, luisa::uint, luisa::uint, luisa::uint>;

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _projection;
  BidirLightMeta _lights;
  PathKernelExecutorConfig _execution;
  std::variant<std::monostate, Direct, Both> _program;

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

  void compile_both() {
    auto &program = _program.emplace<Both>();
    program.compile(_scene->device, [this](PathCoroutineCutPolicy cuts) {
      return [scene = _scene, proj = _projection, lights = _lights, cuts](
                 BufferFloat4 combined, BufferFloat weights, BufferVar<VeachPathHeaderGpu> headers,
                 BufferVar<VeachVertexGpu> boot_vertices,
                 BufferVar<BidirVertexGpu> camera_scratch, BufferVar<BidirVertexGpu> light_scratch,
                 Var<RenderKernelParameters> params, Var<BidirCameraParams> cam, UInt count,
                 UInt first, UInt samples, UInt depth, UInt bootstrap, UInt offset, UInt seed) noexcept {
        const UInt lane = dispatch_x();
        $if(lane >= count) { $return(); };
        $if(bootstrap == 0u) {
          veach_direct_pixel(scene, proj, lights, params, cam, combined, lane,
                             first, samples, depth, cuts);
        }
        $else {
          const UInt max_vertices = depth + 2u;
          const UInt base = lane * max_vertices;
          BufferedVertices camera{camera_scratch, base}, light{light_scratch, base};
          veach_bootstrap_sample(camera, light, scene, proj, lights, weights, headers, boot_vertices,
                                 params, cam, offset + lane, seed, depth, max_vertices, cuts);
        };
      };
    }, "veach_subpaths", _execution,
       {path_transition::intersect_closest, path_transition::intersect_camera_subpath});
  }

  void launch(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
              Shape shape, Buffers &storage, std::uint32_t lanes, std::uint32_t bootstrap,
              std::uint32_t offset, std::uint32_t seed) {
    std::get<Both>(_program).dispatch(
        stream, lanes, dispatch.combined, storage.boot_weights, storage.boot_headers,
        storage.boot_verts, storage.bidir_cam, storage.bidir_light, dispatch.parameters, cam,
        lanes, dispatch.sample_first, std::max(dispatch.samples, 1u), shape.batch.depth,
        bootstrap, offset, seed);
  }

public:
  Traversal(const std::shared_ptr<LuisaSceneData> &scene, CameraProjection projection,
            BidirLightMeta lights, const PathKernelExecutorConfig &execution)
      : _scene{scene}, _projection{projection}, _lights{lights}, _execution{execution} {
    // Session construction callbacks may refer to stack-bound preflight
    // state. Residency has already been established by the runner.
    _execution.on_before_register_extensions = {};
    _execution.on_after_coroutine_build = {};
  }

  void direct(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
              Shape shape, Buffers &storage) {
    const auto pixels = shape.batch.pixels;
    if (shape.vertices() < kVeachIndirectMinLen) {
      if (!std::holds_alternative<Direct>(_program)) { compile_direct(); }
      std::get<Direct>(_program).dispatch(
          stream, pixels, dispatch.combined, dispatch.parameters, cam, pixels,
          dispatch.sample_first, std::max(dispatch.samples, 1u), shape.batch.depth);
    } else {
      if (!std::holds_alternative<Both>(_program)) { compile_both(); }
      launch(stream, dispatch, cam, shape, storage, pixels, 0u, 0u, 0u);
    }
  }

  void bootstrap(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam,
                 Shape shape, Buffers &storage, std::uint32_t seed) {
    const auto count = shape.batch.bootstrap;
    for (std::uint32_t offset = 0u; offset < count;) {
      const auto lanes = std::min(count - offset, shape.batch.chains);
      launch(stream, dispatch, cam, shape, storage, lanes, 1u, offset, seed);
      offset += lanes;
    }
  }
};

} // namespace psycles::luisa_backend::detail::veach_mlt
