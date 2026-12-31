/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "volume.h"
#include "closure_layout.h"
#include "basic.h"
#include "medium.h"
#include <psycles/core/device/scalar_math.h>

#include <psycles/compiler/svm/volume_emission.h>
#include <psycles/render/spectra/thermal.h>

#include <psycles/render/shaders/nodes/color_nodes.h>
#include <psycles/render/shaders/phases/parameters.h>

#include <cstddef>

namespace psycles::render::shaders {
using namespace luisa::compute;
using namespace compiler::svm;
namespace vl = detail::volume_closure_layout;
namespace cl = detail::closure_layout;

ShaderVolumeClosureCommon
ClosurePool::volume_common(Expr<std::uint32_t> index) const noexcept {
  return {.weight = load_float3(index, cl::ShaderClosure_weight),
          .type = load_word(index, cl::ShaderClosure_type),
          .sample_weight = load_float(index, cl::ShaderClosure_sample_weight)};
}

void ClosurePool::set_volume_henyey_greenstein(Expr<std::uint32_t> index,
                                               Expr<float> g) noexcept {
  store_float(index, vl::henyey_greenstein_g, g);
}
void ClosurePool::set_volume_draine(Expr<std::uint32_t> index, Expr<float> g,
                                    Expr<float> alpha) noexcept {
  store_float(index, vl::draine_g, g);
  store_float(index, vl::draine_alpha, alpha);
}
void ClosurePool::set_volume_fournier_forand(
    Expr<std::uint32_t> index, Expr<luisa::float3> coefficients) noexcept {
  store_float(index, vl::fournier_forand_c1, coefficients.x);
  store_float(index, vl::fournier_forand_c2, coefficients.y);
  store_float(index, vl::fournier_forand_c3, coefficients.z);
}
Float ClosurePool::volume_henyey_greenstein_g(
    Expr<std::uint32_t> index) const noexcept {
  return load_float(index, vl::henyey_greenstein_g);
}
Float2 ClosurePool::volume_draine_parameters(
    Expr<std::uint32_t> index) const noexcept {
  return make_float2(load_float(index, vl::draine_g),
                     load_float(index, vl::draine_alpha));
}
Float3 ClosurePool::volume_fournier_forand_coefficients(
    Expr<std::uint32_t> index) const noexcept {
  return make_float3(load_float(index, vl::fournier_forand_c1),
                     load_float(index, vl::fournier_forand_c2),
                     load_float(index, vl::fournier_forand_c3));
}

namespace detail {
namespace {

Bool is_attribute_found(const AttributeDescriptor &descriptor) noexcept {
  return descriptor.offset != static_cast<int>(ATTR_STD_NOT_FOUND);
}

// Byte offsets are taken from the retained Cycles typed payloads. Reads are
// lazy, like svm_node_get<T>'s reference, so an untaken phase/attribute branch
// does not evaluate another phase's inputs. The caller advances the PC once.
class VolumeNodeView {
  Cursor &_cursor;
  Stack &_stack;

public:
  VolumeNodeView(Cursor &cursor, Stack &stack) noexcept
      : _cursor{cursor}, _stack{stack} {}
  Expr<std::uint32_t> word(std::size_t offset) const noexcept {
    return _cursor.word_at(
        static_cast<unsigned>(offset / sizeof(std::uint32_t)));
  }
  Float scalar(std::size_t offset) const noexcept {
    return stack_load_input_float(_stack, word(offset));
  }
  Float3 vector(std::size_t offset) const noexcept {
    return stack_load_input_float3(_stack, word(offset), word(offset + 4u),
                                   word(offset + 8u));
  }
  Float mix(std::size_t offset) const noexcept {
    return stack_load_float_default(
        _stack, _cursor.byte(word(offset), static_cast<std::uint32_t>(offset % 4u)), 1.0f);
  }
};

[[nodiscard]] SampledSpectrum resolve_volume_spectral_reflectance(
    const ShaderData &sd, Expr<luisa::float3> rgb,
    const SpectralClosureWeight *spectral_weight) noexcept {
  const auto &spec = *sd.spectrum;
  const auto &swl = *sd.wavelengths;
  const auto fb = spec.decode_reflectance_eval(rgb, swl);
  if (spectral_weight == nullptr) {
    return fb;
  }
  const auto illum = spec_max(spec.illuminant_spd_eval(swl), 0.1f);
  const auto slot_refl = clamp_nonnegative(spectral_weight->spd / illum);
  return spec_select(fb, slot_refl, spectral_weight->valid != 0u);
}

void allocate_volume_scatter(ShaderData &sd, Stack &stack,
                             Expr<luisa::float3> weight,
                             Expr<std::uint32_t> type,
                             Expr<std::uint32_t> param1,
                             Expr<std::uint32_t> param_extra,
                             const SampledSpectrum *spec_weight = nullptr) noexcept {
  if (sd.closure == nullptr) {
    return;
  }
  const bool write_spec =
      spec_weight != nullptr && sd.spectral_scatter.has_value();
  $switch(type) {
    $case(static_cast<unsigned>(CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID)) {
      phase_setup(sd, weight, [&] {
        return phase::henyey_greenstein(stack_load_input_float(stack, param1));
      }, spec_weight);
    };
    $case(static_cast<unsigned>(CLOSURE_VOLUME_FOURNIER_FORAND_ID)) {
      phase_setup(sd, weight, [&] {
        const auto ior = stack_load_input_float(stack, param1);
        const auto backscatter = stack_load_input_float(stack, param_extra);
        return phase::fournier_forand(backscatter, ior);
      }, spec_weight);
    };
    $case(static_cast<unsigned>(CLOSURE_VOLUME_RAYLEIGH_ID)) {
      phase_setup(sd, weight, phase::rayleigh, spec_weight);
    };
    $case(static_cast<unsigned>(CLOSURE_VOLUME_DRAINE_ID)) {
      phase_setup(sd, weight, [&] {
        const auto g = stack_load_input_float(stack, param1);
        const auto alpha = stack_load_input_float(stack, param_extra);
        return phase::draine(g, alpha);
      }, spec_weight);
    };
    $case(static_cast<unsigned>(CLOSURE_VOLUME_MIE_ID)) {
      const auto p =
          phase::mie_parameters(stack_load_input_float(stack, param1));
      // Ordered independent allocations, not an atomic two-slot reservation:
      // capacity one retains HG while Draine fails, exactly as Cycles does.
      const auto hg = [&] { return phase::henyey_greenstein(p.henyey_greenstein_g); };
      const auto draine = [&] { return phase::draine(p.draine_g, p.draine_alpha); };
      if (write_spec) {
        const auto hg_spec = (*spec_weight) * (1.0f - p.draine_weight);
        const auto draine_spec = (*spec_weight) * p.draine_weight;
        phase_setup(sd, weight * (1.0f - p.draine_weight), hg, &hg_spec);
        phase_setup(sd, weight * p.draine_weight, draine, &draine_spec);
      } else {
        phase_setup(sd, weight * (1.0f - p.draine_weight), hg);
        phase_setup(sd, weight * p.draine_weight, draine);
      }
    };
  };
}
} // namespace

void node_closure_volume(const KernelGlobals &kg, Cursor &cursor, Stack &stack,
                         Expr<luisa::float3> closure_weight, ShaderData &sd,
                         const EvaluationTransition &transition,
                         const SpectralClosureWeight *spectral_weight) noexcept {
  using Node = SVMNodeClosureVolume;
  const VolumeNodeView node{cursor, stack};
  const auto mix_weight = node.mix(offsetof(Node, mix_weight_offset));
  const bool has_spectral =
      sd.spectral_active() && sd.spectral_extinction.has_value() &&
      sd.spectral_scatter.has_value();
  $if(mix_weight != 0.0f) {
    with_object_density(
        kg, sd, transition, [&](Expr<float> object_density) noexcept {
          const auto density = mix_weight *
                               max(node.scalar(offsetof(Node, density)), 0.0f) *
                               object_density;
          const auto type = node.word(offsetof(Node, closure_type));
          Float3 weight = closure_weight;
          $if(type == static_cast<unsigned>(CLOSURE_VOLUME_ABSORPTION_ID)) {
            weight = make_float3(1.0f) - weight;
          };
          weight *= density;
          if (has_spectral) {
            const auto &spec = *sd.spectrum;
            auto spec_w = clamp_nonnegative(
                resolve_volume_spectral_reflectance(sd, closure_weight,
                                                    spectral_weight));
            $if(type == static_cast<unsigned>(CLOSURE_VOLUME_ABSORPTION_ID)) {
              spec_w = clamp_nonnegative(spec.one() - spec_w);
            };
            spec_w *= density;
            $if(phase::is_scatter(type)) {
              allocate_volume_scatter(sd, stack, weight, type,
                                      node.word(offsetof(Node, param1)),
                                      node.word(offsetof(Node, param_extra)),
                                      &spec_w);
            };
            extinction_setup(sd, weight, &spec_w);
          } else {
            $if(phase::is_scatter(type)) {
              allocate_volume_scatter(sd, stack, weight, type,
                                      node.word(offsetof(Node, param1)),
                                      node.word(offsetof(Node, param_extra)));
            };
            extinction_setup(sd, weight);
          }
        });
  };
  cursor.advance(static_cast<unsigned>(sizeof(Node) / sizeof(std::uint32_t)));
}

void node_volume_coefficients(const KernelGlobals &kg, Cursor &cursor,
                              Stack &stack, Expr<luisa::float3> scatter_coeffs,
                              ShaderData &sd, const PathState &path,
                              const EvaluationTransition &transition,
                              const SpectralClosureWeight *spectral_weight) noexcept {
  using Node = SVMNodeVolumeCoefficients;
  const VolumeNodeView node{cursor, stack};
  const auto mix_weight = node.mix(offsetof(Node, mix_weight_offset));
  const bool has_spectral =
      sd.spectral_active() && sd.spectral_extinction.has_value() &&
      sd.spectral_scatter.has_value() && sd.spectral_emission_background.has_value();
  $if(mix_weight != 0.0f) {
    with_object_density(
        kg, sd, transition, [&](Expr<float> object_density) noexcept {
          const auto weight = mix_weight * object_density;
          const auto type = node.word(offsetof(Node, closure_type));
          const auto absorption =
              node.vector(offsetof(Node, absorption_coeffs));
          std::optional<SampledSpectrum> absorption_spec;
          if (has_spectral) {
            const auto &spec = *sd.spectrum;
            const auto &swl = *sd.wavelengths;
            const auto scatter_spec =
                clamp_nonnegative(resolve_volume_spectral_reflectance(
                    sd, scatter_coeffs, spectral_weight)) *
                weight;
            $if(any(scatter_coeffs != make_float3(0.0f)) &
                phase::is_scatter(type)) {
              allocate_volume_scatter(sd, stack, weight * scatter_coeffs, type,
                                      node.word(offsetof(Node, param1)),
                                      node.word(offsetof(Node, param_extra)),
                                      &scatter_spec);
            };
            absorption_spec.emplace(
                clamp_nonnegative(spec.decode_reflectance_eval(absorption, swl)) * weight);
            const auto ext_spec = scatter_spec + *absorption_spec;
            extinction_setup(sd, weight * (scatter_coeffs + absorption),
                             &ext_spec);
          } else {
            $if(any(scatter_coeffs != make_float3(0.0f)) &
                phase::is_scatter(type)) {
              allocate_volume_scatter(sd, stack, weight * scatter_coeffs, type,
                                      node.word(offsetof(Node, param1)),
                                      node.word(offsetof(Node, param_extra)));
            };
            extinction_setup(sd, weight * (scatter_coeffs + absorption));
          }
          $if((path.visibility & path_ray_visibility_shadow) == 0u) {
            const auto coefficients = [&] {
              const auto emission = node.vector(offsetof(Node, emission_coeffs));
              $if(any(emission != make_float3(0.0f))) {
                if (has_spectral) {
                  const auto &spec = *sd.spectrum;
                  const auto &swl = *sd.wavelengths;
                  auto em_spd = spec.decode_illuminant_eval(emission, swl);
                  if (stack.is_spectral()) {
                    const auto em_x = node.word(offsetof(Node, emission_coeffs));
                    const auto try_slot = [&](Expr<std::uint32_t> off) noexcept {
                      auto slot_spd = spec.zero();
                      const Bool found = stack.try_load_spectral_slot(off, slot_spd);
                      em_spd = spec_select(em_spd, slot_spd, found);
                    };
                    if (const auto ex = core::device::try_const_uint(em_x)) {
                      if ((*ex >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
                        try_slot(*ex & 0xffu);
                      }
                    } else {
                      $if((em_x >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
                        try_slot(em_x & 0xffu);
                      };
                    }
                  }
                  const auto em_spec = clamp_nonnegative(em_spd) * weight;
                  emission_setup(sd, weight * emission, &em_spec);
                } else {
                  emission_setup(sd, weight * emission);
                }
              };
            };
            const auto thermal = [&] {
              const Float temperature = node.scalar(volume_emission::temperature);
              const Float scale = node.scalar(volume_emission::scale);
              $if((scale > 0.f) & (temperature > 0.f) & any(absorption > make_float3(0.f))) {
                const auto radiance = [&](Float nm) {
                  return psycles::render::spectra::peak_normalized_planck<core::device::ScalarMath>(nm, temperature);
                };
                // A three-wavelength proxy is retained for the RGB field.
                // Spectral transport consumes the separate per-lane source.
                const auto proxy = max(absorption, make_float3(0.f)) * (weight * scale) *
                    make_float3(radiance(610.f), radiance(550.f), radiance(460.f));
                if (has_spectral) {
                  const auto &swl = *sd.wavelengths;
                  auto emitted = sd.spectrum->zero();
                  for (unsigned i = 0u; i < emitted.dim(); ++i) {
                    // The absorption coefficient already includes local
                    // density, object density and closure mixing exactly once.
                    emitted.set_lane(i, absorption_spec->lane(i) * scale *
                                           radiance(swl.lambdas.lane(i)));
                  }
                  emission_setup(sd, proxy, &emitted);
                } else {
                  emission_setup(sd, proxy);
                }
              };
            };
            const auto packed = node.word(volume_emission::tag_offset);
            if (const auto tag = core::device::try_const_uint(packed)) {
              if (((*tag >> volume_emission::tag_shift) & 0xffu) ==
                  volume_emission::peak_blackbody) {
                thermal();
              } else {
                coefficients();
              }
            } else {
              $if(cursor.byte(packed, volume_emission::tag_offset % 4u) ==
                  unsigned(volume_emission::peak_blackbody)) { thermal(); }
              $else { coefficients(); };
            }
          };
        });
  };
  cursor.advance(static_cast<unsigned>(sizeof(Node) / sizeof(std::uint32_t)));
}

void node_principled_volume(const KernelGlobals &kg, Cursor &cursor,
                            Stack &stack, Expr<luisa::float3> closure_weight,
                            ShaderData &sd, const PathState &path,
                            const EvaluationTransition &transition,
                            const SpectralClosureWeight *spectral_weight) noexcept {
  using Node = SVMNodePrincipledVolume;
  const VolumeNodeView node{cursor, stack};
  const auto mix_weight = node.mix(offsetof(Node, mix_weight_offset));
  const bool has_spectral =
      sd.spectral_active() && sd.spectral_extinction.has_value() &&
      sd.spectral_scatter.has_value() && sd.spectral_emission_background.has_value();
  $if(mix_weight != 0.0f) {
    with_object_density(
        kg, sd, transition, [&](Expr<float> object_density) noexcept {
          const auto weight = mix_weight * object_density;
          Float density =
              weight * max(node.scalar(offsetof(Node, density)), 0.0f);
          $if(density > 0.0f) {
            const auto attr =
                find_attribute(kg, sd,
                               node.word(offsetof(Node, attr_density))
                                   .bitcast<int>()
                                   .cast<luisa::ulong>());
            $if(is_attribute_found(attr)) {
              density = max(density * primitive_volume_attribute_float(
                                          kg, sd, attr, true),
                            0.0f);
            };
          };
          $if(density > 0.0f) {
            Float3 color = closure_weight;
            Float3 attr_color = make_float3(1.0f);
            Bool attr_color_found = false;
            const auto attr =
                find_attribute(kg, sd,
                               node.word(offsetof(Node, attr_color))
                                   .bitcast<int>()
                                   .cast<luisa::ulong>());
            $if(is_attribute_found(attr)) {
              attr_color = primitive_volume_attribute_float3(kg, sd, attr, true);
              attr_color_found = true;
              color *= attr_color;
            };
            const auto absorption_color =
                max(sqrt(node.vector(offsetof(Node, absorption_color))),
                    make_float3(0.0f));
            const auto absorption =
                max(make_float3(1.0f) - color, make_float3(0.0f)) *
                max(make_float3(1.0f) - absorption_color, make_float3(0.0f));
            if (has_spectral) {
              const auto &spec = *sd.spectrum;
              const auto &swl = *sd.wavelengths;
              auto color_spec = clamp_nonnegative(
                  resolve_volume_spectral_reflectance(sd, closure_weight,
                                                      spectral_weight));
              $if(attr_color_found) {
                color_spec *= clamp_nonnegative(
                    spec.decode_reflectance_eval(attr_color, swl));
              };
              const auto scatter_spec = color_spec * density;
              phase_setup(sd, color * density, [&] {
                return phase::henyey_greenstein(node.scalar(offsetof(Node, anisotropy)));
              }, &scatter_spec);
              const auto abs_color_spec = clamp_nonnegative(
                  spec.decode_reflectance_eval(absorption_color, swl));
              const auto abs_spec =
                  clamp_nonnegative(spec.one() - color_spec) *
                  clamp_nonnegative(spec.one() - abs_color_spec);
              const auto ext_spec = (color_spec + abs_spec) * density;
              extinction_setup(sd, (color + absorption) * density, &ext_spec);
            } else {
              phase_setup(sd, color * density, [&] {
                return phase::henyey_greenstein(node.scalar(offsetof(Node, anisotropy)));
              });
              extinction_setup(sd, (color + absorption) * density);
            }
          };
          $if((path.visibility & path_ray_visibility_shadow) == 0u) {
            const auto emission = node.scalar(offsetof(Node, emission));
            const auto blackbody = node.scalar(offsetof(Node, blackbody));
            $if(emission > 0.0f) {
              const auto emission_color =
                  node.vector(offsetof(Node, emission_color));
              if (has_spectral) {
                const auto &spec = *sd.spectrum;
                const auto &swl = *sd.wavelengths;
                auto em_spd = spec.decode_illuminant_eval(emission_color, swl);
                if (stack.is_spectral()) {
                  const auto em_x = node.word(offsetof(Node, emission_color));
                  const auto try_slot = [&](Expr<std::uint32_t> off) noexcept {
                    auto slot_spd = spec.zero();
                    const Bool found = stack.try_load_spectral_slot(off, slot_spd);
                    em_spd = spec_select(em_spd, slot_spd, found);
                  };
                  if (const auto ex = core::device::try_const_uint(em_x)) {
                    if ((*ex >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
                      try_slot(*ex & 0xffu);
                    }
                  } else {
                    $if((em_x >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
                      try_slot(em_x & 0xffu);
                    };
                  }
                }
                const auto em_spec =
                    clamp_nonnegative(em_spd) * (emission * weight);
                emission_setup(sd, emission * emission_color * weight,
                                      &em_spec);
              } else {
                emission_setup(sd, emission * emission_color * weight);
              }
            };
            $if(blackbody > 0.0f) {
              Float temperature = node.scalar(offsetof(Node, temperature));
              const auto attr =
                  find_attribute(kg, sd,
                                 node.word(offsetof(Node, attr_temperature))
                                     .bitcast<int>()
                                     .cast<luisa::ulong>());
              $if(is_attribute_found(attr)) {
                temperature *= max(
                    primitive_volume_attribute_float(kg, sd, attr, true), 0.0f);
              };
              temperature = max(temperature, 0.0f);
              const auto squared = temperature * temperature;
              const auto t4 = squared * squared;
              constexpr auto sigma = 5.670373e-8f * 1e-6f / phase::pi;
              const auto intensity = sigma * lerp(1.0f, t4, blackbody);
              $if(intensity > 0.0f) {
                const auto tint = node.vector(offsetof(Node, blackbody_tint));
                const auto bb =
                    tint * intensity *
                    rec709_to_rgb(
                        kg, blackbody_rec709_from_globals(kg, temperature));
                if (has_spectral) {
                  const auto &spec = *sd.spectrum;
                  const auto &swl = *sd.wavelengths;
                  const auto bb_spec =
                      clamp_nonnegative(
                          spec.decode_reflectance_eval(tint, swl)) *
                      intensity *
                      spec.blackbody_eval(temperature, swl) *
                      weight;
                  emission_setup(sd, bb * weight, &bb_spec);
                } else {
                  emission_setup(sd, bb * weight);
                }
              };
            };
          };
        });
  };
  cursor.advance(static_cast<unsigned>(sizeof(Node) / sizeof(std::uint32_t)));
}
} // namespace detail
} // namespace psycles::render::shaders
