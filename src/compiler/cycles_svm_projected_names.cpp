/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_projected_names.h"
#include "cycles_svm_graph.h"
#include <psycles/compiler/core_nodes.h>

#include <algorithm>
#include <array>
#include <utility>

namespace psycles::compiler::cycles_svm {

[[nodiscard]] std::string_view
projected_node_type(std::string_view type) noexcept {
  // The contract distinguishes surface and volume closure socket types.
  // Cycles has one EmissionNode with both domain mix weights and one closure
  // output. Recover that node before graph cleanup and SVM domain traversal.
  if (type == node_type::volume_emission) {
    return node_type::emission;
  }
  if (type == node_type::volume_holdout) {
    return node_type::holdout;
  }
  // Psycles' canonical Multiply Color helper is exactly Cycles Mix Color in
  // MULTIPLY mode with clamped factor and unclamped result. Normalize it at
  // the graph boundary so the SVM graph, constant folding, and emitted node
  // stream remain Cycles' model rather than introducing another node family.
  if (type == node_type::multiply_color) {
    return node_type::mix_color;
  }
  // Blender Math::use_clamp is expanded by Cycles into a ClampNode after the
  // Math output. The contract normalizer already materializes that edge as a
  // unary clamp helper; project it back to the exact ClampNode shape instead
  // of inventing a second SVM operation.
  if (type == node_type::clamp_float) {
    return node_type::clamp_range;
  }
  if (type == node_type::add_float || type == node_type::subtract_float ||
      type == node_type::multiply_float || type == node_type::divide_float ||
      type == node_type::minimum_float || type == node_type::maximum_float ||
      type == node_type::power_float) {
    return node_type::math;
  }
  return type;
}

[[nodiscard]] std::string_view
projected_binary_math_operation(std::string_view type) noexcept {
  return type == node_type::add_float        ? "ADD"
         : type == node_type::subtract_float ? "SUBTRACT"
         : type == node_type::multiply_float ? "MULTIPLY"
         : type == node_type::divide_float   ? "DIVIDE"
         : type == node_type::minimum_float  ? "MINIMUM"
         : type == node_type::maximum_float  ? "MAXIMUM"
         : type == node_type::power_float    ? "POWER"
                                             : std::string_view{};
}

[[nodiscard]] std::string_view projected_input_name(
    std::string_view node, std::string_view input) noexcept {
  if (node == node_type::math) {
    return input == "A"   ? "Value1"
           : input == "B" ? "Value2"
           : input == "C" ? "Value3"
                          : input;
  }
  if (node == node_type::vector_math) {
    return input == "A"   ? "Vector1"
           : input == "B" ? "Vector2"
           : input == "C" ? "Vector3"
                          : input;
  }
  if (node == node_type::mix_closure || node == node_type::mix_volume) {
    return input == "Factor" ? "Fac"
           : input == "A"    ? "Closure1"
           : input == "B"    ? "Closure2"
                             : input;
  }
  if (node == node_type::add_closure || node == node_type::add_volume) {
    return input == "A"   ? "Closure1"
           : input == "B" ? "Closure2"
                          : input;
  }
  if ((node == node_type::invert_color ||
       node == node_type::hue_saturation) &&
      input == "Factor") {
    return "Fac";
  }
  if (node == node_type::legacy_mix_color) {
    return input == "Factor" ? "Fac"
           : input == "A"    ? "Color1"
           : input == "B"    ? "Color2"
                             : input;
  }
  if (node == node_type::combine_color) {
    return input == "R"   ? "Red"
           : input == "G" ? "Green"
           : input == "B" ? "Blue"
                          : input;
  }
  if (node == node_type::bump && input == "FilterWidth") {
    return "Filter Width";
  }
  if (node == node_type::map_range) {
    return input == "FromMin" ? "From Min" : input == "FromMax" ? "From Max"
         : input == "ToMin" ? "To Min" : input == "ToMax" ? "To Max" : input;
  }
  if (node == cycles_synthetic_vector_map_range) {
    return input == "FromMinVector" ? "From_Min_FLOAT3"
         : input == "FromMaxVector" ? "From_Max_FLOAT3"
         : input == "ToMinVector" ? "To_Min_FLOAT3"
         : input == "ToMaxVector" ? "To_Max_FLOAT3"
         : input == "StepsVector" ? "Steps_FLOAT3" : input;
  }
  return input;
}

[[nodiscard]] std::string_view projected_output_name(
    std::string_view node, std::string_view output) noexcept {
  if (node == node_type::mix_float && output == "Value") {
    return "Result";
  }
  if ((node == node_type::mix_vector ||
       node == node_type::mix_vector_nonuniform) &&
      output == "Vector") {
    return "Result";
  }
  if (node == node_type::mix_color && output == "Color") {
    return "Result";
  }
  if (node == node_type::clamp_range && output == "Value") {
    return "Result";
  }
  if ((node == node_type::diffuse_bsdf ||
       node == node_type::translucent_bsdf ||
       node == node_type::transparent_bsdf) &&
      output == "Closure") {
    return "BSDF";
  }
  if (node == node_type::emission &&
      (output == "Closure" || output == "Volume")) {
    return "Emission";
  }
  if (node == node_type::holdout &&
      (output == "Closure" || output == "Volume")) {
    return "Holdout";
  }
  if (node == node_type::geometry) {
    return output == "GeometricNormal"
               ? "True Normal"
           : output == "RandomPerIsland" ? "Random Per Island"
                                          : output;
  }
  if (node == node_type::object_info) {
    return output == "ObjectIndex"     ? "Object Index"
           : output == "MaterialIndex" ? "Material Index"
                                        : output;
  }
  if (node == node_type::particle_info &&
      output == "AngularVelocity") {
    return "Angular Velocity";
  }
  if (node == node_type::hair_info) {
    return output == "IsStrand"       ? "Is Strand"
           : output == "TangentNormal" ? "Tangent Normal"
                                        : output;
  }
  if (node == node_type::light_path) {
    static constexpr auto outputs = std::array{
        std::pair{std::string_view{"IsCameraRay"},
                  std::string_view{"Is Camera Ray"}},
        std::pair{std::string_view{"IsShadowRay"},
                  std::string_view{"Is Shadow Ray"}},
        std::pair{std::string_view{"IsDiffuseRay"},
                  std::string_view{"Is Diffuse Ray"}},
        std::pair{std::string_view{"IsGlossyRay"},
                  std::string_view{"Is Glossy Ray"}},
        std::pair{std::string_view{"IsSingularRay"},
                  std::string_view{"Is Singular Ray"}},
        std::pair{std::string_view{"IsReflectionRay"},
                  std::string_view{"Is Reflection Ray"}},
        std::pair{std::string_view{"IsTransmissionRay"},
                  std::string_view{"Is Transmission Ray"}},
        std::pair{std::string_view{"IsVolumeScatterRay"},
                  std::string_view{"Is Volume Scatter Ray"}},
        std::pair{std::string_view{"RayLength"},
                  std::string_view{"Ray Length"}},
        std::pair{std::string_view{"RayDepth"},
                  std::string_view{"Ray Depth"}},
        std::pair{std::string_view{"DiffuseDepth"},
                  std::string_view{"Diffuse Depth"}},
        std::pair{std::string_view{"GlossyDepth"},
                  std::string_view{"Glossy Depth"}},
        std::pair{std::string_view{"TransparentDepth"},
                  std::string_view{"Transparent Depth"}},
        std::pair{std::string_view{"TransmissionDepth"},
                  std::string_view{"Transmission Depth"}},
        std::pair{std::string_view{"PortalDepth"},
                  std::string_view{"Portal Depth"}}};
    if (const auto mapped = std::find_if(
            outputs.begin(), outputs.end(),
            [&](const auto &entry) noexcept { return entry.first == output; });
        mapped != outputs.end()) {
      return mapped->second;
    }
  }
  if (node == node_type::separate_color) {
    return output == "R"   ? "Red"
           : output == "G" ? "Green"
           : output == "B" ? "Blue"
                           : output;
  }
  return output;
}

} // namespace psycles::compiler::cycles_svm
