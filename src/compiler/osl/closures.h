#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace psycles::compiler::osl {

inline constexpr std::uint32_t max_closures = 8u;

enum class ClosureTag : std::uint32_t {
  none = 0u,
  diffuse = 1u,
  oren_nayar = 2u,
  translucent = 3u,
  transparent = 4u,
  emission = 5u,
  background = 6u,
  holdout = 7u,
  microfacet_ggx = 8u,
  microfacet_beckmann = 9u,
  microfacet_ggx_refraction = 10u,
  microfacet_beckmann_refraction = 11u,
  microfacet_ggx_glass = 12u,
  microfacet_beckmann_glass = 13u,
  microfacet_multi_ggx = 14u,
  microfacet_multi_ggx_glass = 15u,
  ashikhmin_shirley = 16u,
  ashikhmin_velvet = 17u,
  sheen = 18u,
  diffuse_toon = 19u,
  glossy_toon = 20u,
  reflection = 21u,
  refraction = 22u,
  dielectric_bsdf = 23u,
  conductor_bsdf = 24u,
  generalized_schlick_bsdf = 25u,
  absorption = 26u,
  henyey_greenstein = 27u,
  fournier_forand = 28u,
  draine = 29u,
  rayleigh = 30u,
  anisotropic_vdf = 31u,
};

struct VolumeClosure {
  ClosureTag tag;
  std::size_t arity;
};

// Positional arguments in compiled OSL. Optional labels are named options.
// emission() is shared with surface shaders and has no volume-only tag.
[[nodiscard]] constexpr std::optional<VolumeClosure>
volume_closure(std::string_view name) noexcept {
  if (name == "absorption") { return VolumeClosure{ClosureTag::absorption, 0u}; }
  if (name == "henyey_greenstein") { return VolumeClosure{ClosureTag::henyey_greenstein, 1u}; }
  if (name == "fournier_forand") { return VolumeClosure{ClosureTag::fournier_forand, 2u}; }
  if (name == "draine") { return VolumeClosure{ClosureTag::draine, 2u}; }
  if (name == "rayleigh") { return VolumeClosure{ClosureTag::rayleigh, 0u}; }
  if (name == "anisotropic_vdf") { return VolumeClosure{ClosureTag::anisotropic_vdf, 3u}; }
  return std::nullopt;
}

} // namespace psycles::compiler::osl
