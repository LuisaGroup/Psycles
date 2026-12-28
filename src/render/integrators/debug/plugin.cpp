#include "../registry/plugin.h"
#include <psycles/render/integrators/transport/dimensions.h>

#include "../transport/traversal/scene.h"
#include "../transport/events/primary_closest.h"

#include <psycles/core/device/directions.h>
#include <psycles/render/samplers/address.h>

#include <luisa/dsl/func.h>

#include <algorithm>
#include <memory>
#include <type_traits>
#include <utility>

namespace psycles::render::detail {
namespace {

[[nodiscard]] luisa::compute::Float3 preview_normal(luisa::compute::Float3 normal) noexcept {
  using namespace luisa::compute;
  const auto len2 = dot(normal, normal);
  return select(make_float3(0.0f, 0.0f, 1.0f), normal / sqrt(max(len2, 1.0e-16f)), len2 > 1.0e-16f);
}

struct Albedo { static constexpr std::string_view name{"debug_albedo"}; };
struct Normal { static constexpr std::string_view name{"debug_normal"}; };
struct Occlusion { static constexpr std::string_view name{"debug_ao"}; };

template<typename Preview>
class DebugPreviewIntegratorInstance final : public ConfiguredIntegrator {
public:
  using ConfiguredIntegrator::ConfiguredIntegrator;
  static constexpr std::string_view key{Preview::name};

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    auto stages = independent_stages();
    stages.supports_geometry_replay = !std::is_same_v<Preview, Occlusion>;
    return stages;
  }

  void emit_sample(
      const PathKernelConfig &config, PathSampleContext &sample,
      PathCoroutineCutPolicy cut_policy,
      const SampleCompleteHandler &on_sample_complete) const noexcept override {
    using namespace luisa::compute;
    constexpr bool is_ao = std::is_same_v<Preview, Occlusion>;
    const PrimaryProgram primary{
        config, {.require_ao_traversal = is_ao, .may_have_emission = false, .may_have_holdout = false}};
    std::unique_ptr<Callable<bool(luisa::compute::Ray, luisa::uint, luisa::uint)>>
        ao_query_callable;
    if constexpr (is_ao) {
      if (primary.ao_traversal()) {
        ao_query_callable = std::make_unique<
            Callable<bool(luisa::compute::Ray, luisa::uint, luisa::uint)>>(
            [scene = config.scene, ao_traversal = primary.ao_traversal()](
                Var<luisa::compute::Ray> ao_ray, UInt obj_idx, UInt prim_idx) noexcept {
              return ao_traversal->ambient_occluded(
                  scene, ao_ray, {.object = obj_idx, .primitive = prim_idx},
                  Bool{false});
            });
      }
    }

    primary.emit(sample, cut_policy, on_sample_complete, [&](ClosestPathEvent &event) noexcept {
      if (primary.has_surface()) {
        $if(!event.terminated & event.surface) {
          primary.shade(event, cut_policy, [&](auto &surface, auto &shading) noexcept {
            if constexpr (std::is_same_v<Preview, Albedo>) {
              const auto prep = shading.populated_surface->preparation();
              sample.accumulate_radiance(prep.aov.albedo);
            } else if constexpr (std::is_same_v<Preview, Normal>) {
              const auto safe_n = preview_normal(shading.shading_normal);
              sample.accumulate_radiance(safe_n * 0.5f + 0.5f);
            } else if constexpr (is_ao) {
              LUISA_ASSERT(config.sampler != nullptr,
                           "debug_ao requires a SamplerInstance.");
              const auto safe_n = preview_normal(shading.shading_normal);
              const std::uint32_t ao_samples = std::max(1u, _config.ao_samples);
              const float ao_distance = std::max(1.0e-4f, _config.ao_distance);
              Float visible_sum = 0.0f;
              $for(k, ao_samples) {
                const auto dim =
                    samplers::path_state_dimension(
                        sample.path_rng_offset,
                        psycles::render::integrators::transport::surface_ao_dimension) +
                    k * 2u;
                const auto u2 = config.sampler->sample_2d(
                    sample.sample_index, sample.rng_hash, dim);
                const auto hemi =
                    core::sampling::sample_cosine_hemisphere(safe_n, u2);
                const auto ao_ray = make_ray(surface.hit_position,
                                             hemi.direction, 0.0f, ao_distance);
                const auto occluded = (*ao_query_callable)(
                    ao_ray, surface.source_object_index,
                    surface.source_primitive_index);
                visible_sum += select(1.0f, 0.0f, occluded);
              };
              sample.accumulate_radiance(make_float3(
                  visible_sum / static_cast<float>(ao_samples)));
            }
          });
        }
        $else {
          if constexpr (is_ao) {
            $if(event.background) {
              sample.accumulate_radiance(make_float3(1.0f));
            };
          }
        };
      } else if constexpr (is_ao) {
        $if(event.background) {
          sample.accumulate_radiance(make_float3(1.0f));
        };
      }
    });
  }
};

template<typename Preview>
class DebugPreviewIntegratorPlugin final : public BuiltinPlugin<DebugPreviewIntegratorInstance<Preview>> {
public:
  [[nodiscard]] IntegratorSupport support() const noexcept override {
    return {.spectral = true};
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_debug_albedo_integrator_plugin() noexcept {
  return std::make_shared<DebugPreviewIntegratorPlugin<Albedo>>();
}

std::shared_ptr<const IntegratorPlugin> make_debug_normal_integrator_plugin() noexcept {
  return std::make_shared<DebugPreviewIntegratorPlugin<Normal>>();
}

std::shared_ptr<const IntegratorPlugin> make_debug_ao_integrator_plugin() noexcept {
  return std::make_shared<DebugPreviewIntegratorPlugin<Occlusion>>();
}

} // namespace psycles::render::detail
