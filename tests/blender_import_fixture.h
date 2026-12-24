#pragma once

#include <psycles/bridge/blender/import/scene.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/shader_program.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace psycles::test_support::blender_import {

using psycles::adapter::blender::load_blender_scene_bundle;
using psycles::scene::DirectLightSampling;
using psycles::scene::EmissionSampling;
using psycles::scene::PixelFilter;
using psycles::scene::WorldSampling;

inline void expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error{message};
  }
}

[[nodiscard]] inline bool transform_near(const psycles::Mat4f &actual,
                                  const std::array<float, 16u> &expected,
                                  float tolerance) noexcept {
  for (auto index = std::size_t{}; index < expected.size(); ++index) {
    if (std::abs(actual.elements[index] - expected[index]) > tolerance) {
      return false;
    }
  }
  return true;
}

inline void expect_texture_coordinate_import(
    const psycles::scene::MaterialDesc &material) {
  bool has_raw_reflection_coordinates = false;
  bool has_raw_projector_coordinates = false;
  bool rewrote_reflection_coordinates = false;
  static constexpr std::array raw_projector_transform{
      0.46153846f, 0.15384615f, -0.02884615f, 0.0f,
      -0.07692308f, 0.30769231f, 0.00480769f, 0.0f,
      0.0f, 0.0f, 0.25f, 0.0f,
      -0.61538462f, 0.46153846f, -0.08653846f, 1.0f};
  for (const auto &node : material.shader.nodes()) {
    if (node.type == psycles::compiler::node_type::texture_coordinate &&
        node.label == "Texture Coordinate") {
      const auto from_dupli = node.properties.find("FromDupli");
      has_raw_reflection_coordinates =
          from_dupli != node.properties.end() &&
          std::get<bool>(from_dupli->second.value);
    }
    if (node.type == psycles::compiler::node_type::texture_coordinate &&
        node.label == "Projector Coordinates") {
      const auto use_transform = node.properties.find("UseTransform");
      const auto object_transform = node.properties.find("ObjectTransform");
      has_raw_projector_coordinates =
          use_transform != node.properties.end() &&
          std::get<bool>(use_transform->second.value) &&
          object_transform != node.properties.end() &&
          transform_near(std::get<psycles::Mat4f>(object_transform->second.value),
                         raw_projector_transform, 1.0e-7f);
    }
    rewrote_reflection_coordinates |=
        node.type == psycles::compiler::node_type::vector_math &&
        node.label.find("/ Reflection") != std::string::npos;
  }
  expect(has_raw_reflection_coordinates && has_raw_projector_coordinates &&
             !rewrote_reflection_coordinates,
         "Texture Coordinate import did not preserve raw Cycles properties");
}

inline void expect_near(float actual, float expected, const std::string &message) {
  expect(std::abs(actual - expected) <= 1.0e-6f,
         message + ": got " + std::to_string(actual) + ", expected " +
             std::to_string(expected));
}

class TemporaryDirectory {

private:
  std::filesystem::path _path;

public:
  TemporaryDirectory() {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    _path = std::filesystem::temp_directory_path() /
            ("psycles-integrator-import-" + std::to_string(nonce));
    std::filesystem::create_directories(_path);
  }

  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(_path, error);
  }

  [[nodiscard]] const std::filesystem::path &path() const noexcept {
    return _path;
  }
};


void test_cycles_float_to_boolean_conversion();
void test_cycles_default_microfacet_tangent_import();
void test_cycles_boolean_and_closure_conversions();

} // namespace psycles::test_support::blender_import
