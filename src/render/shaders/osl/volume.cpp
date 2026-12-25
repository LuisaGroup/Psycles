#include "entries.h"

#include "../closures/basic.h"
#include "../closures/medium.h"

#include <optional>

namespace psycles::render::shaders::detail {
namespace {

using namespace luisa::compute;
using compiler::osl::ClosureTag;
using compiler::osl::closure_tag_bit;
using Entry = Var<compiler::osl::ClosureEntry>;

void accumulate_volume_emission(ShaderData &sd, const Entry &entry,
                                Expr<float> scale, const PathState &path) noexcept {
  $if((path.visibility & path_ray_visibility_shadow) == 0u) {
    const auto rgb = max(entry.weight, make_float3(0.0f));
    const auto emitted = rgb * scale;
    $if(any(emitted > 0.0f)) {
      std::optional<SampledSpectrum> spectral;
      if (sd.spectral_active() && sd.spectral_emission_background) {
        spectral.emplace(clamp_nonnegative(
            sd.spectrum->decode_illuminant_eval(rgb, *sd.wavelengths)) * scale);
      }
      emission_setup(sd, emitted, spectral ? &*spectral : nullptr);
    };
  };
}

void accumulate_medium(ShaderData &sd, const Entry &entry,
                       Expr<float> scale, std::uint64_t tags) noexcept {
  // OSL absorption() carries sigma_a itself. Only the SVM artist-facing
  // Volume Absorption color represents its complement.
  Float3 coefficient = max(entry.weight, make_float3(0.0f));
  constexpr auto vdf = ClosureTag::anisotropic_vdf;
  if ((tags & closure_tag_bit(vdf)) != 0u) {
    $if(entry.tag == static_cast<unsigned>(vdf)) {
      coefficient *= max(entry.color_arg2, make_float3(0.0f));
    };
  }
  const auto extinction = coefficient * scale;
  std::optional<SampledSpectrum> spectral;
  if (sd.spectral_active() && (sd.spectral_extinction || sd.spectral_scatter)) {
    spectral.emplace(clamp_nonnegative(
        sd.spectrum->decode_reflectance_eval(coefficient, *sd.wavelengths)) * scale);
  }
  // A shadow query or an exhausted pool still needs the full extinction.
  extinction_setup(sd, extinction, spectral ? &*spectral : nullptr);
  if (sd.closure == nullptr) {
    return;
  }

  const auto scatter = [&](ClosureTag tag, auto make_phase) {
    if ((tags & closure_tag_bit(tag)) != 0u) {
      $if(entry.tag == static_cast<unsigned>(tag)) {
        phase_setup(sd, extinction, make_phase, spectral ? &*spectral : nullptr);
      };
    }
  };
  const auto hg = [&] { return phase::henyey_greenstein(entry.p0); };
  scatter(ClosureTag::henyey_greenstein, hg);
  scatter(ClosureTag::fournier_forand, [&] {
    return phase::fournier_forand(entry.p0, entry.p1);
  });
  scatter(ClosureTag::draine, [&] { return phase::draine(entry.p0, entry.p1); });
  scatter(ClosureTag::rayleigh, phase::rayleigh);

  if ((tags & closure_tag_bit(vdf)) != 0u) {
    $if(entry.tag == static_cast<unsigned>(vdf)) {
      const auto albedo = clamp(entry.color_arg, 0.0f, 1.0f);
      std::optional<SampledSpectrum> sigma_s;
      if (spectral && sd.spectral_scatter) {
        sigma_s.emplace(*spectral * clamp_nonnegative(
            sd.spectrum->decode_reflectance_eval(albedo, *sd.wavelengths)));
      }
      phase_setup(sd, extinction * albedo, hg, sigma_s ? &*sigma_s : nullptr);
    };
  }
}

} // namespace

void emit_osl_volume(const KernelGlobals &kg, ShaderData &sd, const PathState &path,
                     std::uint32_t node_feature_mask, luisa::compute::Expr<float> mix,
                     const luisa::compute::Var<compiler::osl::ClosureList> &closures,
                     const compiler::osl::CompiledScript &compiled,
                     const EvaluationTransition &transition) noexcept {
  constexpr auto emission = closure_tag_bit(ClosureTag::emission);
  constexpr auto media = closure_tag_bit(ClosureTag::absorption) |
                         closure_tag_bit(ClosureTag::henyey_greenstein) |
                         closure_tag_bit(ClosureTag::fournier_forand) |
                         closure_tag_bit(ClosureTag::draine) |
                         closure_tag_bit(ClosureTag::rayleigh) |
                         closure_tag_bit(ClosureTag::anisotropic_vdf);
  const auto tags = compiled.emitted_closure_mask;
  if ((tags & ~(media | emission)) != 0u) {
    transition.unsupported();
    return;
  }
  const bool emit = (node_feature_mask & kernel_feature_node_emission) && (tags & emission);
  const bool medium = (node_feature_mask & kernel_feature_node_volume) && (tags & media);
  if (!emit && !medium) {
    return;
  }
  with_object_density(kg, sd, transition, [&](Expr<float> density) {
    // OSL's mul/add are already reflected in entry.weight. Apply graph Mix
    // and the object-space density once, outside the closure expression.
    const auto scale = mix * density;
    for_each_osl_closure(closures, compiled, [&](const Entry &entry) {
      if (emit) {
        $if(entry.tag == static_cast<unsigned>(ClosureTag::emission)) {
          accumulate_volume_emission(sd, entry, scale, path);
        };
      }
      if (medium) {
        $if((entry.tag != static_cast<unsigned>(ClosureTag::emission)) &
            (entry.tag != static_cast<unsigned>(ClosureTag::none))) {
          accumulate_medium(sd, entry, scale, tags);
        };
      }
    });
  });
}

} // namespace psycles::render::shaders::detail
