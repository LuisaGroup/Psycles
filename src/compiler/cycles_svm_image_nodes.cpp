/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_image_nodes.h"

#include "cycles_svm_compiler_internal.h"
#include "cycles_svm_mapping_nodes.h"

#include <psycles/compiler/core_nodes.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <string_view>
#include <variant>

namespace psycles::compiler::cycles_svm {
namespace {

[[nodiscard]] std::optional<std::string_view>
string_property(const GraphNode *node, std::string_view name) noexcept {
  const auto iter = node->properties.find(name);
  if (iter == node->properties.end() ||
      iter->second.type != contract::SocketType::string) {
    return std::nullopt;
  }
  if (const auto *value = std::get_if<std::string>(&iter->second.value)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<bool>
boolean_property(const GraphNode *node, std::string_view name) noexcept {
  const auto iter = node->properties.find(name);
  if (iter == node->properties.end() ||
      iter->second.type != contract::SocketType::boolean) {
    return std::nullopt;
  }
  if (const auto *value = std::get_if<bool>(&iter->second.value)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<float>
float_property(const GraphNode *node, std::string_view name) noexcept {
  const auto iter = node->properties.find(name);
  if (iter == node->properties.end() ||
      iter->second.type != contract::SocketType::floating) {
    return std::nullopt;
  }
  if (const auto *value = std::get_if<float>(&iter->second.value)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<std::uint64_t>
unsigned_property(const GraphNode *node, std::string_view name) noexcept {
  const auto iter = node->properties.find(name);
  if (iter == node->properties.end() ||
      iter->second.type != contract::SocketType::unsigned_integer) {
    return std::nullopt;
  }
  if (const auto *value = std::get_if<std::uint64_t>(&iter->second.value)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ImageInterpolation>
image_interpolation(std::string_view name) noexcept {
  if (name == "Linear" || name == "LINEAR" || name == "linear") {
    return ImageInterpolation::linear;
  }
  if (name == "Closest" || name == "CLOSEST" || name == "closest") {
    return ImageInterpolation::closest;
  }
  if (name == "Cubic" || name == "CUBIC" || name == "cubic") {
    return ImageInterpolation::cubic;
  }
  if (name == "Smart" || name == "SMART" || name == "smart") {
    return ImageInterpolation::smart;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ImageExtension>
image_extension(std::string_view name) noexcept {
  if (name == "REPEAT" || name == "periodic" || name == "repeat") {
    return ImageExtension::repeat;
  }
  if (name == "EXTEND" || name == "clamp" || name == "extend") {
    return ImageExtension::extend;
  }
  if (name == "CLIP" || name == "black" || name == "clip") {
    return ImageExtension::clip;
  }
  if (name == "MIRROR" || name == "mirror") {
    return ImageExtension::mirror;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<NodeImageProjection>
image_projection(std::string_view name) noexcept {
  if (name == "FLAT" || name == "flat" || name == "PTEX") {
    return NODE_IMAGE_PROJ_FLAT;
  }
  if (name == "BOX" || name == "box") {
    return NODE_IMAGE_PROJ_BOX;
  }
  if (name == "SPHERE" || name == "sphere") {
    return NODE_IMAGE_PROJ_SPHERE;
  }
  if (name == "TUBE" || name == "tube") {
    return NODE_IMAGE_PROJ_TUBE;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<NodeEnvironmentProjection>
environment_projection(std::string_view name) noexcept {
  if (name == "EQUIRECTANGULAR" || name == "equirectangular") {
    return NODE_ENVIRONMENT_EQUIRECTANGULAR;
  }
  if (name == "MIRROR_BALL" || name == "mirror_ball") {
    return NODE_ENVIRONMENT_MIRROR_BALL;
  }
  if (name == "EQUAL_AREA" || name == "equal_area") {
    return NODE_ENVIRONMENT_EQUAL_AREA;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<std::uint8_t>
image_flags(const GraphNode *node, bool include_alpha) noexcept {
  const auto color_space = string_property(node, "ColorSpace");
  const auto unassociate_alpha =
      boolean_property(node, "UnassociateAlpha");
  if (!color_space || (include_alpha && !unassociate_alpha)) {
    return std::nullopt;
  }
  auto flags = std::uint8_t{};
  if (*color_space == "sRGB") {
    flags |= NODE_IMAGE_COMPRESS_AS_SRGB;
  } else if (*color_space != "Non-Color" && *color_space != "Linear") {
    return std::nullopt;
  }
  if (include_alpha && *unassociate_alpha) {
    const auto *alpha = node->output("Alpha");
    if (alpha != nullptr && !alpha->links.empty()) {
      flags |= NODE_IMAGE_ALPHA_UNASSOCIATE;
    }
  }
  if (include_alpha && node->bump != SHADER_BUMP_NONE) {
    flags |= NODE_IMAGE_BUMP_SAMPLE;
  }
  return flags;
}

class ImageTextureNode final : public TextureNode {
public:
  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    const bool sobel = boolean_property(this, "HeightToNormal").value_or(false);
    return TextureNode::get_feature() | (sobel ? kernel_feature_image_sobel : 0u);
  }

  [[nodiscard]] bool has_attribute_dependency() const noexcept override {
    return true;
  }

  [[nodiscard]] ShaderNodeType shader_node_type() const noexcept override {
    const auto projection = string_property(this, "Projection");
    return projection && image_projection(*projection) == NODE_IMAGE_PROJ_BOX
               ? NODE_TEX_IMAGE_BOX
               : NODE_TEX_IMAGE;
  }

  void compile(SVMCompiler &compiler) override {
    const auto resource = unsigned_property(this, "Image");
    const auto interpolation_name = string_property(this, "Interpolation");
    const auto extension_name = string_property(this, "Extension");
    const auto projection_name = string_property(this, "Projection");
    const auto projection_blend = float_property(this, "ProjectionBlend");
    const auto flags = image_flags(this, true);
    const bool sobel = boolean_property(this, "HeightToNormal").value_or(false);
    if (sobel && projection_name != "FLAT") {
      compiler.fail("Height-to-normal filtering requires UV image coordinates");
      return;
    }
    const auto interpolation = interpolation_name
                                   ? image_interpolation(*interpolation_name)
                                   : std::nullopt;
    const auto extension = extension_name
                               ? image_extension(*extension_name)
                               : std::nullopt;
    const auto projection = projection_name
                                ? image_projection(*projection_name)
                                : std::nullopt;
    if (!resource || !interpolation || !extension || !projection ||
        !projection_blend || !flags) {
      compiler.fail("Cycles Image Texture properties are invalid");
      return;
    }
    const auto image_id =
        compiler.image(*resource, *interpolation, *extension);
    if (image_id == std::numeric_limits<std::int32_t>::max()) {
      compiler.fail("Cycles SVM image handle table overflow");
      return;
    }
    auto *vector_in = input("Vector");
    const auto vector_offset =
        tex_mapping.compile_begin(compiler, vector_in, this);
    if (*projection == NODE_IMAGE_PROJ_BOX) {
      compiler.add_node(
          this, NODE_TEX_IMAGE_BOX,
          SVMNodeTexImageBox{
              .id = image_id,
              .blend = *projection_blend,
              .flags = *flags,
              .co = vector_offset,
              .out_offset = compiler.output("Color"),
              .alpha_offset = compiler.output("Alpha")});
    } else {
      SVMNodeTexImage sample{
          .id = image_id,
          .projection = *projection,
          .flags = *flags,
          .co = vector_offset,
          .out_offset = compiler.output("Color"),
          .alpha_offset = compiler.output("Alpha")};
      if (sobel) {
        sample.flags |= NODE_IMAGE_HEIGHT_TO_NORMAL;
        sample.height_scale = std::max(
            1.0e-8f, float_property(this, "HeightScale").value_or(1.0f));
      }
      // UV-producing nodes offset ordinary texture samples. Ptex uses
      // implicit coordinates, so carry the probe on the image node itself.
      if (*projection_name == "PTEX" &&
          (bump == SHADER_BUMP_DX || bump == SHADER_BUMP_DY)) {
        sample.flags |= bump == SHADER_BUMP_DX ? NODE_IMAGE_PTEX_BUMP_DX
                                              : NODE_IMAGE_PTEX_BUMP_DY;
        sample.bump_filter_width = bump_filter_width;
      }
      compiler.add_node(this, NODE_TEX_IMAGE, sample);
    }
    tex_mapping.compile_end(compiler, vector_in, vector_offset);
  }
};

class EnvironmentTextureNode final : public TextureNode {
public:
  [[nodiscard]] bool has_attribute_dependency() const noexcept override {
    return true;
  }

  [[nodiscard]] ShaderNodeType shader_node_type() const noexcept override {
    return NODE_TEX_ENVIRONMENT;
  }

  void compile(SVMCompiler &compiler) override {
    const auto resource = unsigned_property(this, "Image");
    const auto interpolation_name = string_property(this, "Interpolation");
    const auto projection_name = string_property(this, "Projection");
    const auto flags = image_flags(this, false);
    const auto interpolation = interpolation_name
                                   ? image_interpolation(*interpolation_name)
                                   : std::nullopt;
    const auto projection = projection_name
                                ? environment_projection(*projection_name)
                                : std::nullopt;
    if (!resource || !interpolation || !projection || !flags) {
      compiler.fail("Cycles Environment Texture properties are invalid");
      return;
    }
    const auto image_id = compiler.image(
        *resource, *interpolation, *projection == NODE_ENVIRONMENT_EQUAL_AREA
            ? ImageExtension::extend : ImageExtension::repeat);
    if (image_id == std::numeric_limits<std::int32_t>::max()) {
      compiler.fail("Cycles SVM image handle table overflow");
      return;
    }
    auto *vector_in = input("Vector");
    const auto vector_offset =
        tex_mapping.compile_begin(compiler, vector_in, this);
    compiler.add_node(
        this, NODE_TEX_ENVIRONMENT,
        SVMNodeTexEnvironment{
            .id = image_id,
            .projection = *projection,
            .flags = *flags,
            .co = vector_offset,
            .out_offset = compiler.output("Color"),
            .alpha_offset = compiler.output("Alpha")});
    tex_mapping.compile_end(compiler, vector_in, vector_offset);
  }
};

} // namespace

std::unique_ptr<GraphNode> make_image_graph_node(std::string_view type) {
  if (type == node_type::image_texture) {
    return std::make_unique<ImageTextureNode>();
  }
  if (type == node_type::environment_texture) {
    return std::make_unique<EnvironmentTextureNode>();
  }
  return nullptr;
}

} // namespace psycles::compiler::cycles_svm
