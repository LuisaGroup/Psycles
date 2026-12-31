#include "program.h"
#include "buffers.h"
#include "../registry/runner.h"
#include "../../schedule/builder.h"
#include "../../schedule/host_profiler_hook.h"
#include "../../schedule/memory/buffer_clear.h"

namespace psycles::render::detail {
namespace {

using namespace bidir;

[[nodiscard]] bdpt::Shape planned_shape(const RenderMemoryRequest &request) noexcept {
  const auto samples = request.samples ? request.samples : bdpt::Shape::lane_limit;
  const bool staged = scheduler::select_subpath_mode(request.device, request.scheduler) ==
                      scheduler::SubpathMode::staged;
  return bdpt::Shape::for_render(request.pixels, samples, request.max_bounces, staged);
}

class BdptRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                         public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"bdpt"};

  BdptRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &execution,
             const scene::IntegratorConfig &integrator)
      : _scene{config.scene}, _projection{config.camera.projection} {
    _clear.compile(_scene->device, execution.shader_option.enable_cache);
    const auto lights = build_bidir_light_meta(_scene, config.background_sampling, config.use_light_tree);
    const auto surface = make_bidir_surface_context_options(config);
    bidir::compile_staged_subpath(
        _program, _scene, execution, "bdpt_subpaths",
        bdpt::record_paths(_scene, _projection, lights, integrator, surface),
        {path_transition::intersect_camera_subpath});
    compile_combine(execution.shader_option.enable_cache);
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    return _program.bound_residency();
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _buffers.plan(planned_shape(request));
    CoroSchedulerMemoryAccounting memory{plan};
    memory.add_live(_program.device_memory_usage());
    memory.finish();
    return plan;
  }

  void render(Stream &stream, const PathKernelDispatch &dispatch, bool) override {
    [[maybe_unused]] auto zone = host_profile_zone("psycles.bdpt.render");
    const auto pixels = std::max(dispatch.pixel_count, 1u);
    const auto shape = bdpt::Shape::for_render(
        pixels, std::max(dispatch.samples, 1u), dispatch.parameters.max_bounces,
        _program.subroutine_count() > 0u);
    _buffers.reserve(_scene->device, shape);
    const auto cam = build_bidir_camera_params(
        dispatch.parameters, _projection, {dispatch.width, dispatch.height});
    _clear(stream, _buffers.cam_rgb, pixels * 3u);
    _clear(stream, _buffers.cam_transparency, pixels);
    _clear(stream, _buffers.splat_rgb, pixels * 3u);
    shape.waves.record(dispatch.sample_first, [&](scheduler::SampleWaves::Wave wave) {
      const auto [sample, offset, count, lanes] = wave;
      _program.dispatch(stream, lanes, _buffers.cam_verts, _buffers.light_verts,
                        _buffers.cam_transparency, _buffers.cam_rgb, _buffers.splat_rgb,
                        dispatch.parameters, cam, offset, count, sample, lanes, shape.max_vertices());
    });
    stream << _combine(_buffers.cam_rgb, _buffers.cam_transparency, _buffers.splat_rgb,
                       dispatch.combined, dispatch.sample_count, pixels, dispatch.samples)
                  .dispatch(pixels);
  }

private:
  void compile_combine(bool cache) {
    Kernel1D combine = [](BufferFloat camera, BufferFloat transparency, BufferFloat splat,
                          BufferFloat4 combined, BufferUInt counts, UInt pixels, UInt samples) noexcept {
      const UInt pix = dispatch_x();
      $if(pix < pixels) {
        const UInt base = pix * 3u;
        Float4 prev = combined.read(pix);
        prev.x += camera.read(base) + splat.read(base);
        prev.y += camera.read(base + 1u) + splat.read(base + 1u);
        prev.z += camera.read(base + 2u) + splat.read(base + 2u);
        const Float raw = transparency.read(pix);
        prev.w += select(0.0f, max(raw, 0.0f), !isnan(raw) & !isinf(raw));
        combined.write(pix, prev);
        counts.write(pix, counts.read(pix) + samples);
      };
    };
    combine.function()->set_name("bdpt_combine");
    _combine = _scene->device.compile(combine, ShaderOption{.enable_cache = cache});
  }

  std::shared_ptr<SceneData> _scene;
  CameraProjection _projection;
  bdpt::Buffers _buffers;
  scheduler::BufferClear<float> _clear;
  bdpt::WalkProgram _program;
  Shader1D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<luisa::float4>,
           Buffer<luisa::uint>, luisa::uint, luisa::uint> _combine;
};

class BdptIntegratorPlugin final : public RunnerPlugin<BdptRunner>,
                                   public BoundedWavefrontProvider {
public:
  [[nodiscard]] std::uint32_t wavefront_lane_limit(
      const scene::IntegratorConfig &) const noexcept override {
    return bdpt::Shape::lane_limit;
  }

  [[nodiscard]] bool uses_wavefront_frames(const RenderMemoryRequest &request) const noexcept override {
    return scheduler::select_subpath_mode(request.device, request.scheduler) ==
           scheduler::SubpathMode::staged;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return bdpt::Buffers{}.plan(planned_shape(request));
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_bdpt_integrator_plugin() noexcept {
  return std::make_shared<BdptIntegratorPlugin>();
}

} // namespace psycles::render::detail
