#include "bidir_core_dsl.h"

#include "../path_kernel_builder.h"
#include "../path_kernel_executor.h"

#include <psycles/luisa/integrator.h>

#include <algorithm>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;

class BdptRunner final : public CustomIntegratorRunner {
public:
  BdptRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &exec_cfg,
             contract::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera_projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)} {}

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t max_depth = std::clamp(dispatch.parameters.max_bounces, 1u, 10u);
    const std::uint32_t max_verts = std::min(max_depth + 2u, kMaxSubpathVerts);
    const bool is_cpu = _scene->device.backend_name() == "fallback";
    const std::uint32_t tile_cap = std::min(pixel_count, is_cpu ? 4096u : 65536u);

    if (!_splat.buffer() || _splat.pixel_count() < pixel_count) {
      _splat.initialize(_scene->device, pixel_count, _enable_cache);
    }
    if (!_cam_verts || _cam_verts.size() < static_cast<std::size_t>(tile_cap) * max_verts) {
      _cam_verts = _scene->device.create_buffer<BidirVertexGpu>(
          static_cast<std::size_t>(tile_cap) * max_verts);
      _light_verts = _scene->device.create_buffer<BidirVertexGpu>(
          static_cast<std::size_t>(tile_cap) * max_verts);
    }

    if (!_kernel || _compiled_max_verts != max_verts) {
      _compiled_max_verts = max_verts;
      const auto scene = _scene;
      const auto proj = _camera_projection;
      const auto light_meta = _light_meta;
      const std::int32_t dbg_s = _int_cfg.bdpt_debug_s;
      const std::int32_t dbg_t = _int_cfg.bdpt_debug_t;
      const bool debug_mode = (dbg_s >= 0 || dbg_t >= 0);

      Kernel1D k = [scene, proj, light_meta, max_depth, max_verts,
                    dbg_s, dbg_t, debug_mode](
                       BufferFloat4 combined,
                       BufferUInt sample_count,
                       BufferFloat splat_rgb,
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferVar<BidirVertexGpu> light_verts,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt tile_offset,
                       UInt tile_count,
                       UInt sample_first,
                       UInt samples) noexcept {
        set_block_size(64u);
        const UInt tid = dispatch_x();
        $if(tid < tile_count) {
          const UInt pix = tile_offset + tid;
          const UInt px = pix % cam.window_w;
          const UInt py = pix / cam.window_w;
          const UInt vert_base = tid * max_verts;
          BidirSurfaceContext surf_ctx{scene, params, proj};

          Float3 L_accum = make_float3(0.0f);
          UInt s_idx = 0u;
          $while(s_idx < samples) {
            const UInt sample_id = sample_first + s_idx;
            const UInt seed = dsl_mix_seed(params.seed ^ (pix * 0x9e3779b9u + 1u), sample_id + 1u);
            PcgRngDsl rng{seed, tid + 1u};
            const Float2 sub_u = rng.next_float2();

            const UInt n_cam = bidir_generate_camera_subpath(
                scene, surf_ctx, light_meta, params, cam, px, py, sub_u,
                max_verts, cam_verts, vert_base, rng);
            const UInt n_light = bidir_generate_light_subpath(
                scene, surf_ctx, light_meta, params,
                max_verts, light_verts, vert_base, rng);

            UInt t = 1u;
            $while(t <= n_cam) {
              UInt s = 0u;
              $while(s <= n_light) {
                const Bool depth_ok = (s + t >= 2u) & (s + t <= max_depth + 2u) & !((s == 1u) & (t == 1u));
                Bool dbg_ok = true;
                if (dbg_s >= 0) {
                  dbg_ok &= (s == static_cast<std::uint32_t>(dbg_s));
                }
                if (dbg_t >= 0) {
                  dbg_ok &= (t == static_cast<std::uint32_t>(dbg_t));
                }
                $if(depth_ok & dbg_ok) {
                  const auto cr = bidir_connect(
                      scene, surf_ctx, light_meta, params, cam,
                      light_verts, vert_base, cam_verts, vert_base,
                      s, t, Bool{debug_mode}, rng);
                  $if(cr.is_splat) {
                    atomic_splat_rgb(splat_rgb, cr.splat_px, cr.splat_py,
                                     cam.window_w, cam.window_h, cr.splat_L);
                  }
                  $else {
                    L_accum += cr.L;
                  };
                };
                s += 1u;
              };
              t += 1u;
            };
            s_idx += 1u;
          };

          Float4 prev = combined.read(pix);
          prev.x += L_accum.x;
          prev.y += L_accum.y;
          prev.z += L_accum.z;
          combined.write(pix, prev);
          (void)sample_count;
        };
      };
      k.function()->set_name("bdpt_integrate");
      _kernel = _scene->device.compile(k, ShaderOption{.enable_cache = _enable_cache});
    }

    const PixelWindow win{.x = 0u, .y = 0u, .width = dispatch.width, .height = dispatch.height};
    const auto cam_params = build_bidir_camera_params(dispatch.parameters, _camera_projection, win);

    if (is_first_batch) {
      // Combined & sample_count are cleared by session before first batch.
    }
    _splat.clear(stream);
    for (std::uint32_t off = 0u; off < pixel_count; off += tile_cap) {
      const std::uint32_t n = std::min(tile_cap, pixel_count - off);
      stream << (*_kernel)(dispatch.combined,
                           dispatch.sample_count,
                           _splat.buffer(),
                           _cam_verts,
                           _light_verts,
                           dispatch.parameters,
                           cam_params,
                           off,
                           n,
                           dispatch.sample_first,
                           dispatch.samples)
                    .dispatch(n);
    }
    // Note: t=1 splats sum over all (pixel_count * samples) light traces.
    // Because we_splat = 1/(A_img * cos^3) already carries the factor of pixel_count
    // relative to a single pixel's solid angle, adding splat_rgb directly (scale = 1.0f)
    // and letting film_resolve_pass divide by sample_count (= total samples) is exact!
    _splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                           pixel_count, dispatch.samples, 1.0f, true);
  }

private:
  using KernelT = Shader1D<
      Buffer<luisa::float4>, Buffer<luisa::uint>, Buffer<float>,
      Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>;

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSplatFilm _splat;
  Buffer<BidirVertexGpu> _cam_verts;
  Buffer<BidirVertexGpu> _light_verts;
  std::optional<KernelT> _kernel;
  std::uint32_t _compiled_max_verts{0u};
};

class BdptIntegratorInstance final : public IntegratorInstance {
public:
  explicit BdptIntegratorInstance(contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override { return "bdpt"; }
  [[nodiscard]] const contract::IntegratorConfig &config() const noexcept override { return _config; }
  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return {.supports_direct_light_queue = false,
            .supports_caustics_queue = false,
            .supports_surface_sorting = false,
            .supports_volume_guiding = false,
            .uses_cycles_stage_partition = false};
  }
  void emit_sample(const PathKernelConfig &, PathSampleContext &,
                   PathCoroutineCutPolicy, const SampleCompleteHandler &) const noexcept override {}
  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &config,
                       const PathKernelExecutorConfig &executor_config) const override {
    return std::make_shared<BdptRunner>(config, executor_config, _config);
  }

private:
  contract::IntegratorConfig _config;
};

class BdptIntegratorPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override { return "bdpt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<BdptIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_bdpt_integrator_plugin() noexcept {
  return std::make_shared<BdptIntegratorPlugin>();
}

} // namespace psycles::luisa_backend::detail
