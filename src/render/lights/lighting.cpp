#include "lighting.h"

#include <psycles/platform/vector_math.h>
#include <psycles/render/sensors/film/light.h>

#include <utility>

namespace psycles::render::detail {

using namespace luisa::compute;

LightTransportCallables
make_light_transport_callables(scene::DirectLightSampling mode) noexcept {
  Callable<float(float, float)> power_heuristic =
      [](Float sampled_pdf, Float other_pdf) noexcept {
        const auto sampled_squared = sampled_pdf * sampled_pdf;
        const auto other_squared = other_pdf * other_pdf;
        return sampled_squared / max(sampled_squared + other_squared, 1.0e-20f);
      };
  ForwardLightWeightCallable forward_light_weight =
      [=](Float forward_pdf, Float nee_pdf, Bool competing,
          Bool nee_available) noexcept {
        if (mode == scene::DirectLightSampling::forward_path_tracing) {
          return Float{1.0f};
        }
        if (mode == scene::DirectLightSampling::next_event_estimation) {
          return select(1.0f, 0.0f, competing & nee_available);
        }
        return select(1.0f, power_heuristic(forward_pdf, nee_pdf),
                      competing & nee_available);
      };
  NeeLightWeightCallable nee_light_weight =
      [=](Float nee_pdf, Float forward_pdf) noexcept {
        if (mode == scene::DirectLightSampling::next_event_estimation) {
          return Float{1.0f};
        }
        if (mode == scene::DirectLightSampling::forward_path_tracing) {
          return select(0.0f, 1.0f, forward_pdf <= 0.0f);
        }
        return power_heuristic(nee_pdf, forward_pdf);
      };
  ClampLightContributionCallable clamp_light_contribution =
      [](Float3 contribution, UInt depth, Float direct_limit,
         Float indirect_limit) noexcept {
        return sensors::film::clamp(contribution, depth, direct_limit,
                                    indirect_limit);
      };
  LightSampleRouletteCallable light_sample_roulette_weight =
      [](Float3 unshadowed_contribution, Float random,
         Float inverse_threshold) noexcept {
        Float maximum = max(abs(unshadowed_contribution.x),
                            max(abs(unshadowed_contribution.y),
                                abs(unshadowed_contribution.z)));
        Float probability = maximum * inverse_threshold;
        Bool roulette = (inverse_threshold > 0.0f) & (probability < 1.0f);
        Bool survives = (!roulette) | (random < probability);
        Float inverse_probability =
            select(1.0f, 1.0f / max(probability, 1.0e-20f), roulette);
        return select(0.0f, inverse_probability, survives);
      };
  LightComponentRatioCallable light_component_ratio =
      [](Float3 numerator, Float3 denominator) noexcept {
        // A small but nonzero BSDF still owns its full lobe proportion.
        return platform::vector_math::safe_divide(numerator, denominator);
      };
  return {std::move(forward_light_weight),
          std::move(nee_light_weight),
          std::move(clamp_light_contribution),
          std::move(light_sample_roulette_weight),
          std::move(light_component_ratio)};
}

} // namespace psycles::render::detail
