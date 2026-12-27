#include "cache.h"
#include "../../samplers/pcg.h"

#include "../../schedule/executor.h"
#include "../../schedule/memory/geometry_replay.h"
#include "../../schedule/stage_plan.h"
#include "../../schedule/memory/buffer_plan.h"
#include "../transport/bidir/residency.h"
#include "../transport/nrc/budget.h"
#include "../transport/nrc/online.h"
#include "../transport/nrc/surface.h"

#include <luisa/core/logging.h>

namespace psycles::render::detail {
namespace {

using namespace luisa::compute;

// The canonical path program writes one prefix into private film views.
// Always use the normal executor, including its scalar or coroutine sampler,
// closure population, transport stages, direct-light tasks and film layout.
class CachedPath final : public CustomIntegratorRunner, public RenderMemoryProvider,
                         public GeometryReplayRunner {
  std::shared_ptr<SceneData> _scene;
  CameraProjection _projection;
  nrc::OnlineCache _cache;
  Buffer<luisa::uint> _prefix_counts;
  Shader1D<Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>,
           Buffer<luisa::uint>> _clear;
  PathKernelExecutor _executor;
  std::uint32_t _frame{};
  bool _trained;

public:
  CachedPath(const PathKernelConfig &path, const PathKernelExecutorConfig &execution,
             const scene::IntegratorConfig &config)
      : _scene{path.scene}, _projection{path.camera.projection},
        _cache{path.scene, _projection,
               bidir::build_bidir_light_meta(
                   path.scene, path.background_sampling, path.use_light_tree),
               config, execution,
               bidir::BidirSurfaceContextOptions{
                   path.project_secondary_footprint, nullptr, nullptr}},
        _trained{config.nrc_warmup_steps != 0u || config.nrc_train_steps_per_pass != 0u} {
    auto &device = _scene->device;
    const auto pixels = execution.render_pixel_count;
    auto program = path;
    program.surface_cache = nrc::make_surface_cache(
        _cache.bind_queries(pixels), config.nrc_mode & 0xffu,
        std::max(0.f, config.nrc_area_spread_threshold), _trained);
    scheduler::ReserveBuffers{device}(_prefix_counts, pixels);
    Kernel1D clear = [](BufferFloat4 radiance, BufferFloat4 normal, BufferFloat4 albedo,
                        BufferUInt counts) noexcept {
      const auto i = dispatch_x();
      radiance.write(i, make_float4(0.f));
      normal.write(i, make_float4(0.f));
      albedo.write(i, make_float4(0.f));
      counts.write(i, 0u);
    };
    clear.function()->set_name("nrc_clear_prefix");
    _clear = device.compile(clear, ShaderOption{.enable_cache = execution.shader_option.enable_cache});
    _executor = build_path_kernel_executor(device, program, execution);
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    return intersect_replay_stages(_cache.bound_residency(), _executor.bound_residency());
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _cache.plan(request.pixels);
    scheduler::MeasureBuffers{plan}(_prefix_counts, request.pixels);
    bidir::account_live_coro_program(plan, _executor.live_frame_bytes());
    return plan;
  }

  void render(Stream &stream, const PathKernelDispatch &dispatch, bool first_batch) override {
    if (first_batch) { ++_frame; }
    const auto pixels = dispatch.pixel_count;
    _cache.prepare(stream, pixels, first_batch, dispatch.parameters.seed);
    const auto camera = bidir::build_bidir_camera_params(
        dispatch.parameters, _projection, {dispatch.width, dispatch.height});
    const nrc::TrainingInputs training{
        dispatch.filter_table, dispatch.has_pixel_filter(),
        dispatch.parameters, camera, std::clamp(dispatch.parameters.max_bounces, 1u, 32u),
        _scene->triangle_area_pdf, _scene->light_selection_pdf};
    const bool aux = dispatch.has_normal_albedo();
    for (std::uint32_t s = 0u; s < dispatch.samples; ++s) {
      auto launch = dispatch;
      launch.samples = 1u;
      launch.sample_first += s;
      const auto seed = samplers::pcg::hash(
          dispatch.parameters.seed ^ (_frame * 0x9e3779b9u) ^ (launch.sample_first * 0x85ebca6bu));
      _cache.train(stream, training, seed);
      const auto prefix = _cache.prefix();
      LUISA_ASSERT(_trained == (prefix.version != 0u), "NRC publication and query policy diverged.");
      launch.combined = prefix.radiance;
      launch.normal = prefix.normal;
      launch.albedo = prefix.albedo;
      launch.sample_count = _prefix_counts.view();
      stream << _clear(launch.combined, launch.normal, launch.albedo, launch.sample_count)
                    .dispatch(pixels);
      _executor.dispatch(stream, launch);
      // The prefix count is private. Only the delayed resolve commits to
      // the user's film, including on a miss or an all-delta walk.
      _cache.resolve(stream, prefix, dispatch.combined, dispatch.normal, dispatch.albedo,
                     dispatch.sample_count, aux);
    }
  }
};

} // namespace

std::shared_ptr<CustomIntegratorRunner> make_cached_path_runner(
    const PathKernelConfig &path, const PathKernelExecutorConfig &execution,
    const scene::IntegratorConfig &config) {
  if (!config.caches_path()) { return {}; }
  const auto replay = custom_runner_replay_stages(path, execution);
  prepare_resident_subpath(path, execution, replay);
  auto ready = execution;
  ready.on_before_register_extensions = {};
  return std::make_shared<CachedPath>(path, ready, config);
}

core::RenderMemoryPlan plan_cached_path(const RenderMemoryRequest &request) noexcept {
  if (!request.integrator.caches_path()) { return {}; }
  auto plan = nrc::cold_plan(request);
  plan.request(0u, std::uint64_t{request.pixels} * sizeof(luisa::uint));
  return plan;
}

std::uint64_t auxiliary_cached_path_frames(
    const AuxiliaryWavefrontRequest &request) noexcept {
  return request.memory.integrator.caches_path()
             ? nrc::auxiliary_wavefront_frames(request)
             : 0ull;
}

} // namespace psycles::render::detail
