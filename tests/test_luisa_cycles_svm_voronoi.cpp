#include <psycles/compiler/svm/bytecode.h>
#include <psycles/render/shaders/context/shader.h>

#include "../src/render/shaders/context/evaluation.h"
#include "luisa_cycles_svm_test_kernel_globals.h"
#include "psycles_kernel_bench_support.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/translators/ast2xir.h>

namespace {

using namespace luisa::compute;
using namespace psycles::compiler::svm;
namespace shaders = psycles::render::shaders;
namespace shader_detail = psycles::render::shaders::detail;

constexpr auto vector_offset = std::uint32_t{0u};
constexpr auto w_input_offset = std::uint32_t{4u};
constexpr auto scale_input_offset = std::uint32_t{5u};
constexpr auto detail_input_offset = std::uint32_t{6u};
constexpr auto roughness_input_offset = std::uint32_t{7u};
constexpr auto lacunarity_input_offset = std::uint32_t{8u};
constexpr auto smoothness_input_offset = std::uint32_t{9u};
constexpr auto exponent_input_offset = std::uint32_t{10u};
constexpr auto randomness_input_offset = std::uint32_t{11u};
constexpr auto distance_offset = std::uint32_t{16u};
constexpr auto color_offset = std::uint32_t{20u};
constexpr auto position_offset = std::uint32_t{24u};
constexpr auto w_output_offset = std::uint32_t{28u};
constexpr auto radius_offset = std::uint32_t{29u};
constexpr auto voronoi_word_count = static_cast<std::uint32_t>(
    sizeof(SVMNodeTexVoronoi) / sizeof(std::uint32_t));
static_assert(voronoi_word_count == 13u);

constexpr auto distance_sentinel = -91.0f;
constexpr auto color_sentinel = luisa::float3{-92.0f, -93.0f, -94.0f};
constexpr auto position_sentinel = luisa::float3{-95.0f, -96.0f, -97.0f};
constexpr auto w_sentinel = -98.0f;
constexpr auto radius_sentinel = -99.0f;

enum class OutputKind : std::uint8_t {
  distance,
  color,
  position,
  w,
  radius,
};

struct OracleCase {
  std::uint32_t dimensions;
  NodeVoronoiFeature feature;
  NodeVoronoiDistanceMetric metric;
  bool normalize;
  OutputKind output;
  luisa::float3 expected;
};

[[nodiscard]] constexpr float f32(std::uint32_t bits) noexcept {
  return std::bit_cast<float>(bits);
}

[[nodiscard]] constexpr luisa::float3 color(std::uint32_t x,
                                             std::uint32_t y,
                                             std::uint32_t z) noexcept {
  return {f32(x), f32(y), f32(z)};
}

// Cycles 5.2.1 CPU Combined pixels from svm_voronoi_matrix. Every cell feeds
// Geometry Normal through vector/scalar nodes, so all twenty values execute
// NODE_TEX_VORONOI in the final external SVM stream; none is host-folded.
constexpr std::array oracle_cases{
    OracleCase{1u, NODE_VORONOI_F1, NODE_VORONOI_EUCLIDEAN, false,
               OutputKind::distance,
               color(0x3dba5e40u, 0x3dba5e40u, 0x3dba5e40u)},
    OracleCase{1u, NODE_VORONOI_F2, NODE_VORONOI_CHEBYCHEV, true,
               OutputKind::w,
               color(0x3e2d03cbu, 0x3e2d03cbu, 0x3e2d03cbu)},
    OracleCase{1u, NODE_VORONOI_SMOOTH_F1, NODE_VORONOI_MINKOWSKI, false,
               OutputKind::color,
               color(0x3eb1ea2eu, 0x3f2b29adu, 0x3ffbca3bu)},
    OracleCase{1u, NODE_VORONOI_DISTANCE_TO_EDGE, NODE_VORONOI_EUCLIDEAN,
               true, OutputKind::distance,
               color(0x3d1b850cu, 0x3d1b850cu, 0x3d1b850cu)},
    OracleCase{1u, NODE_VORONOI_N_SPHERE_RADIUS, NODE_VORONOI_EUCLIDEAN,
               false, OutputKind::radius,
               color(0x3f000000u, 0x3f000000u, 0x3f000000u)},
    OracleCase{2u, NODE_VORONOI_F1, NODE_VORONOI_MANHATTAN, false,
               OutputKind::color,
               color(0x3d362d7au, 0x3ec48871u, 0x3ddb3abdu)},
    OracleCase{2u, NODE_VORONOI_F2, NODE_VORONOI_MINKOWSKI, false,
               OutputKind::position,
               color(0x3d6efa31u, 0x3e796ae6u, 0x00000000u)},
    OracleCase{2u, NODE_VORONOI_SMOOTH_F1, NODE_VORONOI_CHEBYCHEV, true,
               OutputKind::distance,
               color(0x3e7bc25du, 0x3e7bc25du, 0x3e7bc25du)},
    OracleCase{2u, NODE_VORONOI_DISTANCE_TO_EDGE, NODE_VORONOI_EUCLIDEAN,
               true, OutputKind::distance,
               color(0x3f2425b0u, 0x3f2425b0u, 0x3f2425b0u)},
    OracleCase{2u, NODE_VORONOI_N_SPHERE_RADIUS, NODE_VORONOI_EUCLIDEAN,
               false, OutputKind::radius,
               color(0x3ede0ea0u, 0x3ede0ea0u, 0x3ede0ea0u)},
    OracleCase{3u, NODE_VORONOI_F1, NODE_VORONOI_EUCLIDEAN, false,
               OutputKind::position,
               color(0x3da36004u, 0xbee3d43eu, 0x3f18a67fu)},
    OracleCase{3u, NODE_VORONOI_F2, NODE_VORONOI_MANHATTAN, true,
               OutputKind::distance,
               color(0x3e246549u, 0x3e246549u, 0x3e246549u)},
    OracleCase{3u, NODE_VORONOI_SMOOTH_F1, NODE_VORONOI_MINKOWSKI, false,
               OutputKind::color,
               color(0x3ef87935u, 0x3ecc8ba6u, 0x3ee078e5u)},
    OracleCase{3u, NODE_VORONOI_DISTANCE_TO_EDGE, NODE_VORONOI_EUCLIDEAN,
               false, OutputKind::distance,
               color(0x3d96b1eeu, 0x3d96b1eeu, 0x3d96b1eeu)},
    OracleCase{3u, NODE_VORONOI_N_SPHERE_RADIUS, NODE_VORONOI_EUCLIDEAN,
               true, OutputKind::radius,
               color(0x3e92582cu, 0x3e92582cu, 0x3e92582cu)},
    OracleCase{4u, NODE_VORONOI_F1, NODE_VORONOI_CHEBYCHEV, false,
               OutputKind::w,
               color(0x3e6fb724u, 0x3e6fb724u, 0x3e6fb724u)},
    OracleCase{4u, NODE_VORONOI_F2, NODE_VORONOI_EUCLIDEAN, true,
               OutputKind::color,
               color(0x3d54ab14u, 0x3f1dc54eu, 0x3ddec760u)},
    OracleCase{4u, NODE_VORONOI_SMOOTH_F1, NODE_VORONOI_MANHATTAN, true,
               OutputKind::position,
               color(0x3fb8c09au, 0xbf8c81ffu, 0x3fb73fb8u)},
    OracleCase{4u, NODE_VORONOI_DISTANCE_TO_EDGE, NODE_VORONOI_EUCLIDEAN,
               false, OutputKind::distance,
               color(0x3db284c0u, 0x3db284c0u, 0x3db284c0u)},
    OracleCase{4u, NODE_VORONOI_N_SPHERE_RADIUS, NODE_VORONOI_EUCLIDEAN,
               true, OutputKind::radius,
               color(0x3e8c0958u, 0x3e8c0958u, 0x3e8c0958u)},
};

template<typename T>
void append_payload(std::vector<std::uint32_t> &words, const T &payload) {
  const auto encoded =
      std::bit_cast<std::array<std::uint32_t,
                               sizeof(T) / sizeof(std::uint32_t)>>(payload);
  words.insert(words.end(), encoded.begin(), encoded.end());
}

[[nodiscard]] SVMStackOffset output_offset(OutputKind selected,
                                           OutputKind candidate,
                                           std::uint32_t offset) noexcept {
  return selected == candidate ? static_cast<SVMStackOffset>(offset)
                               : SVM_STACK_INVALID;
}

[[nodiscard]] SVMNodeTexVoronoi payload(const OracleCase &test) noexcept {
  return {
      .dimensions = test.dimensions,
      .feature = test.feature,
      .metric = test.metric,
      .w = input_float(static_cast<SVMStackOffset>(w_input_offset)),
      .scale = input_float(static_cast<SVMStackOffset>(scale_input_offset)),
      .detail = input_float(static_cast<SVMStackOffset>(detail_input_offset)),
      .roughness =
          input_float(static_cast<SVMStackOffset>(roughness_input_offset)),
      .lacunarity =
          input_float(static_cast<SVMStackOffset>(lacunarity_input_offset)),
      .smoothness =
          input_float(static_cast<SVMStackOffset>(smoothness_input_offset)),
      .exponent =
          input_float(static_cast<SVMStackOffset>(exponent_input_offset)),
      .randomness =
          input_float(static_cast<SVMStackOffset>(randomness_input_offset)),
      .normalize = static_cast<std::uint8_t>(test.normalize),
      .coord = static_cast<SVMStackOffset>(vector_offset),
      .distance_offset =
          output_offset(test.output, OutputKind::distance, distance_offset),
      .color_offset =
          output_offset(test.output, OutputKind::color, color_offset),
      .position_offset =
          output_offset(test.output, OutputKind::position, position_offset),
      .w_out_offset =
          output_offset(test.output, OutputKind::w, w_output_offset),
      .radius_offset =
          output_offset(test.output, OutputKind::radius, radius_offset),
      ._pad = {0u}};
}

[[nodiscard]] constexpr float select_parameter(
    std::size_t index, std::array<float, 4u> values) noexcept {
  return values[index % values.size()];
}

[[nodiscard]] std::array<luisa::float4, oracle_cases.size() * 3u>
oracle_inputs() noexcept {
  std::array<luisa::float4, oracle_cases.size() * 3u> result{};
  for (auto index = std::size_t{}; index < oracle_cases.size(); ++index) {
    // The external graph computes Vector = Geometry.Normal + this offset and
    // W = Geometry.Normal.z * authored_w. The matrix normal is exactly +Z.
    result[index * 3u + 0u] = {
        -0.73f + 0.097f * static_cast<float>(index),
        0.41f - 0.061f * static_cast<float>(index),
        -0.17f + 0.083f * static_cast<float>(index),
        -0.83f + 0.071f * static_cast<float>(index)};
    result[index * 3u + 1u] = {
        select_parameter(index, {-2.3f, 0.75f, 1.9f, 4.1f}),
        select_parameter(index, {0.0f, 0.375f, 2.625f, 5.25f}),
        select_parameter(index, {0.0f, 0.37f, 0.68f, 1.0f}),
        select_parameter(index, {2.0f, -1.25f, 0.73f, 2.4f})};
    result[index * 3u + 2u] = {
        select_parameter(index, {0.0f, 0.2f, 0.83f, 3.0f}),
        select_parameter(index, {0.5f, 1.3f, 2.0f, 3.7f}),
        select_parameter(index, {0.0f, 0.29f, 0.71f, 1.0f}),
        0.0f};
  }
  return result;
}

[[nodiscard]] auto voronoi_kernel(bool voronoi_extra_enabled) {
  return Kernel1D<Buffer<std::uint32_t>, Buffer<luisa::float4>,
                  Buffer<luisa::float4>, Buffer<luisa::float4>,
                  Buffer<luisa::float4>, Buffer<std::uint32_t>>{
      [voronoi_extra_enabled](
          BufferUInt words, BufferFloat4 inputs, BufferFloat4 color_distance,
          BufferFloat4 position_w, BufferFloat4 radius_sentinel_output,
          BufferUInt cursors) noexcept {
        const UInt index = dispatch_x();
        const auto first = inputs.read(index * 3u);
        const auto second = inputs.read(index * 3u + 1u);
        const auto third = inputs.read(index * 3u + 2u);
        shader_detail::Stack stack{SVM_STACK_SIZE};
        shader_detail::stack_store_float3(stack, vector_offset, first.xyz());
        shader_detail::stack_store_float(stack, w_input_offset, first.w);
        shader_detail::stack_store_float(stack, scale_input_offset, second.x);
        shader_detail::stack_store_float(stack, detail_input_offset, second.y);
        shader_detail::stack_store_float(stack, roughness_input_offset, second.z);
        shader_detail::stack_store_float(stack, lacunarity_input_offset, second.w);
        shader_detail::stack_store_float(stack, smoothness_input_offset, third.x);
        shader_detail::stack_store_float(stack, exponent_input_offset, third.y);
        shader_detail::stack_store_float(stack, randomness_input_offset, third.z);
        shader_detail::stack_store_float(stack, distance_offset, distance_sentinel);
        shader_detail::stack_store_float3(stack, color_offset, color_sentinel);
        shader_detail::stack_store_float3(stack, position_offset,
                                       position_sentinel);
        shader_detail::stack_store_float(stack, w_output_offset, w_sentinel);
        shader_detail::stack_store_float(stack, radius_offset, radius_sentinel);

        UInt cursor_offset = index * voronoi_word_count;
        shader_detail::Cursor cursor{words, cursor_offset};
        shader_detail::node_tex_voronoi(cursor, stack, voronoi_extra_enabled);
        color_distance.write(
            index,
            make_float4(shader_detail::stack_load_float3(stack, color_offset),
                        shader_detail::stack_load_float(stack, distance_offset)));
        position_w.write(
            index,
            make_float4(shader_detail::stack_load_float3(stack, position_offset),
                        shader_detail::stack_load_float(stack, w_output_offset)));
        radius_sentinel_output.write(
            index,
            make_float4(shader_detail::stack_load_float(stack, radius_offset),
                        0.0f, 0.0f, 0.0f));
        cursors.write(index, cursor_offset - index * voronoi_word_count);
      }};
}

struct ModuleShape {
  std::size_t instructions{};
  std::size_t callable_definitions{};
  std::size_t loops{};
};

template<typename... Args>
[[nodiscard]] ModuleShape module_shape(const Kernel1D<Args...> &kernel) {
  auto module = luisa::compute::xir::ast_to_xir_translate(
      kernel.function()->function(), {});
  ModuleShape result;
  for (auto *function : module->function_list()) {
    result.callable_definitions +=
        function->derived_function_tag() ==
                luisa::compute::xir::DerivedFunctionTag::CALLABLE
            ? 1u
            : 0u;
    if (auto *definition = function->definition()) {
      definition->traverse_instructions(
          [&](const luisa::compute::xir::Instruction *instruction) noexcept {
            ++result.instructions;
            result.loops +=
                instruction->isa<luisa::compute::xir::LoopInst>() ||
                        instruction->isa<luisa::compute::xir::SimpleLoopInst>()
                    ? 1u
                    : 0u;
          });
    }
  }
  return result;
}

[[nodiscard]] bool is_near(float actual, float expected,
                        float tolerance = 2.0e-4f) noexcept {
  return std::isfinite(actual) &&
         std::abs(actual - expected) <=
             tolerance * std::max(1.0f, std::abs(expected));
}

[[nodiscard]] bool is_near(luisa::float3 actual, luisa::float3 expected,
                        float tolerance = 2.0e-4f) noexcept {
  return is_near(actual.x, expected.x, tolerance) &&
         is_near(actual.y, expected.y, tolerance) &&
         is_near(actual.z, expected.z, tolerance);
}

[[nodiscard]] bool equal(luisa::float3 actual,
                         luisa::float3 expected) noexcept {
  return actual.x == expected.x && actual.y == expected.y &&
         actual.z == expected.z;
}

[[nodiscard]] bool test_direct_oracle(Device &device, Stream &stream,
                                      std::string_view backend) {
  std::vector<std::uint32_t> words;
  words.reserve(oracle_cases.size() * voronoi_word_count);
  for (const auto &test : oracle_cases) {
    append_payload(words, payload(test));
  }
  const auto inputs = oracle_inputs();
  auto word_buffer = device.create_buffer<std::uint32_t>(words.size());
  auto input_buffer = device.create_buffer<luisa::float4>(inputs.size());
  auto color_distance_buffer =
      device.create_buffer<luisa::float4>(oracle_cases.size());
  auto position_w_buffer =
      device.create_buffer<luisa::float4>(oracle_cases.size());
  auto radius_buffer =
      device.create_buffer<luisa::float4>(oracle_cases.size());
  auto cursor_buffer =
      device.create_buffer<std::uint32_t>(oracle_cases.size());
  auto shader = device.compile(
      voronoi_kernel(true),
      ShaderOption{.enable_cache = false, .enable_fast_math = false});
  std::array<luisa::float4, oracle_cases.size()> color_distance{};
  std::array<luisa::float4, oracle_cases.size()> position_w{};
  std::array<luisa::float4, oracle_cases.size()> radius{};
  std::array<std::uint32_t, oracle_cases.size()> cursors{};
  stream << word_buffer.copy_from(luisa::span{words})
         << input_buffer.copy_from(luisa::span{inputs})
         << shader(word_buffer, input_buffer, color_distance_buffer,
                   position_w_buffer, radius_buffer, cursor_buffer)
                .dispatch(oracle_cases.size())
         << color_distance_buffer.copy_to(luisa::span{color_distance})
         << position_w_buffer.copy_to(luisa::span{position_w})
         << radius_buffer.copy_to(luisa::span{radius})
         << cursor_buffer.copy_to(luisa::span{cursors}) << synchronize();

  for (auto index = std::size_t{}; index < oracle_cases.size(); ++index) {
    const auto &test = oracle_cases[index];
    auto actual = luisa::float3{};
    switch (test.output) {
      case OutputKind::distance:
        actual = luisa::float3{color_distance[index].w};
        break;
      case OutputKind::color:
        actual = color_distance[index].xyz();
        break;
      case OutputKind::position:
        actual = position_w[index].xyz();
        break;
      case OutputKind::w:
        actual = luisa::float3{position_w[index].w};
        break;
      case OutputKind::radius:
        actual = luisa::float3{radius[index].x};
        break;
    }
    const auto untouched =
        (test.output == OutputKind::distance ||
         color_distance[index].w == distance_sentinel) &&
        (test.output == OutputKind::color ||
         equal(color_distance[index].xyz(), color_sentinel)) &&
        (test.output == OutputKind::position ||
         equal(position_w[index].xyz(), position_sentinel)) &&
        (test.output == OutputKind::w ||
         position_w[index].w == w_sentinel) &&
        (test.output == OutputKind::radius ||
         radius[index].x == radius_sentinel);
    if (!is_near(actual, test.expected) || !untouched ||
        cursors[index] != voronoi_word_count) {
      std::cerr << "Cycles Voronoi oracle mismatch on " << backend
                << ", case=" << index << ": got {" << actual.x << ", "
                << actual.y << ", " << actual.z << "}, expected {"
                << test.expected.x << ", " << test.expected.y << ", "
                << test.expected.z << "}, cursor=" << cursors[index]
                << ", untouched=" << untouched << '\n';
      return false;
    }
  }
  return true;
}

[[nodiscard]] auto interpreter_kernel(
    std::array<bool, NODE_NUM> node_types_used) {
  return Kernel1D<Buffer<std::uint32_t>, Buffer<luisa::float4>,
                  Buffer<std::uint32_t>>{
      [node_types_used](BufferUInt words, BufferFloat4 output,
                        BufferUInt status) noexcept {
        const auto identity = make_float4x4(1.0f);
        const shaders::TransformState transforms{
            identity, identity, identity, identity};
        const psycles::test_support::DefaultCyclesSvmKernelGlobals
            kernel_globals;
        shaders::ShaderData shader_data{
            make_float3(0.0f),
            make_float3(0.0f, 0.0f, 1.0f),
            make_float3(0.0f, 0.0f, 1.0f),
            make_float3(0.0f, 0.0f, -1.0f),
            shaders::primitive_triangle,
            0u,
            0u,
            0u,
            0u,
            0.2f,
            0.3f,
            0u,
            0.0f,
            4.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            make_float3(1.0f, 0.0f, 0.0f),
            make_float3(0.0f, 1.0f, 0.0f),
            identity,
            identity};
        const shaders::PathState path_state{
            shaders::path_ray_visibility_camera, 0u};
        shaders::EvaluationResult result;
        shaders::eval_nodes(
            kernel_globals, words, SHADER_TYPE_SURFACE, 0u,
            shaders::kernel_feature_node_emission, node_types_used,
            transforms, shader_data, path_state, result);
        output.write(0u, make_float4(shader_data.closure_emission_background,
                                     result.final_offset.cast<float>()));
        status.write(0u, result.status);
      }};
}

[[nodiscard]] bool test_interpreter_dispatch(Device &device, Stream &stream,
                                             std::string_view backend) {
  // Complete Cycles 5.2.1 surface stream for `SVM Voronoi 00 1D F1`, with
  // only its leading global shader jump rebased to shader zero. Geometry
  // Normal supplies the runtime W path, proving real PC/opcode dispatch.
  static constexpr std::array words{
      0x00000001u, 0x00000004u, 0x00000038u, 0x00000038u,
      0x0000000bu, 0x00000001u, 0x00000000u, 0x00000054u,
      0x7fc00000u, 0x00000000u, 0x00000000u, 0x0000ff00u,
      0x00000054u, 0x7fc00000u, 0x00000000u, 0x00000000u,
      0x0000ff01u, 0x00000054u, 0x7fc00000u, 0x00000000u,
      0x00000000u, 0x00000302u, 0x0000002cu, 0x00000002u,
      0x7fc00003u, 0xbf547ae1u, 0x00000000u, 0x00000000u,
      0x00000015u, 0x0000000bu, 0x00000001u, 0x00000000u,
      0x00000041u, 0x00000001u, 0x00000000u, 0x00000000u,
      0x7fc00000u, 0xc0133333u, 0x00000000u, 0x00000000u,
      0x40000000u, 0x40a00000u, 0x3f000000u, 0x00000000u,
      0xff040100u, 0x00ffffffu, 0x0000000du, 0x00000000u,
      0x00000004u, 0x00000007u, 0x7fc00000u, 0x00000000u,
      0x00000000u, 0x3f800000u, 0x00000003u, 0x000000ffu,
      0x00000000u, 0x00000000u, 0x00000000u};
  // The captured global SVM allocation retains three words of tail padding.
  // Cycles consumes NODE_END at word 56, so the semantic PC is 57 rather than
  // the allocation size (60).
  static constexpr auto cycles_stream_end_offset = 57u;
  std::array<bool, NODE_NUM> node_types{};
  node_types[NODE_END] = true;
  node_types[NODE_SHADER_JUMP] = true;
  node_types[NODE_GEOMETRY] = true;
  node_types[NODE_SEPARATE_VECTOR] = true;
  node_types[NODE_MATH] = true;
  node_types[NODE_ATTR] = true;
  node_types[NODE_TEX_VORONOI] = true;
  node_types[NODE_CONVERT] = true;
  node_types[NODE_EMISSION_WEIGHT] = true;
  node_types[NODE_CLOSURE_EMISSION] = true;
  auto word_buffer = device.create_buffer<std::uint32_t>(words.size());
  auto output_buffer = device.create_buffer<luisa::float4>(1u);
  auto status_buffer = device.create_buffer<std::uint32_t>(1u);
  auto shader = device.compile(
      interpreter_kernel(node_types),
      ShaderOption{.enable_cache = false, .enable_fast_math = false});
  luisa::float4 actual{};
  std::uint32_t status{};
  stream << word_buffer.copy_from(words.data())
         << shader(word_buffer, output_buffer, status_buffer).dispatch(1u)
         << output_buffer.copy_to(&actual) << status_buffer.copy_to(&status)
         << synchronize();
  const auto expected = f32(0x3dba5e40u);
  if (!is_near(actual.x, expected) || !is_near(actual.y, expected) ||
      !is_near(actual.z, expected) ||
      actual.w != static_cast<float>(cycles_stream_end_offset) ||
      status != static_cast<std::uint32_t>(
                    shaders::EvaluationStatus::ended)) {
    std::cerr << "Cycles Voronoi interpreter mismatch on " << backend
              << ": got {" << actual.x << ", " << actual.y << ", "
              << actual.z << "}, status=" << status
              << ", final_offset=" << actual.w << '\n';
    return false;
  }
  return true;
}

inline constexpr std::uint32_t bench_block_size = 128u;
inline constexpr std::uint32_t bench_default_scale = 1048576u;
inline constexpr std::size_t bench_f1_case_index = 10u;
inline constexpr std::size_t bench_smooth_case_index = 12u;

[[nodiscard]] SVMNodeTexVoronoi
bench_voronoi_payload(const OracleCase &test) noexcept {
  auto result = payload(test);
  result.distance_offset = static_cast<SVMStackOffset>(distance_offset);
  result.color_offset = static_cast<SVMStackOffset>(color_offset);
  result.position_offset = static_cast<SVMStackOffset>(position_offset);
  result.w_out_offset = SVM_STACK_INVALID;
  result.radius_offset = SVM_STACK_INVALID;
  return result;
}

[[nodiscard]] auto voronoi_bench_kernel() {
  const auto f1_words =
      std::bit_cast<std::array<std::uint32_t, voronoi_word_count>>(
          bench_voronoi_payload(oracle_cases[bench_f1_case_index]));
  const auto smooth_words =
      std::bit_cast<std::array<std::uint32_t, voronoi_word_count>>(
          bench_voronoi_payload(oracle_cases[bench_smooth_case_index]));
  const auto inputs = oracle_inputs();
  const std::array<luisa::float4, 3u> f1_ref{
      inputs[bench_f1_case_index * 3u + 0u],
      inputs[bench_f1_case_index * 3u + 1u],
      inputs[bench_f1_case_index * 3u + 2u]};
  const std::array<luisa::float4, 3u> smooth_ref{
      inputs[bench_smooth_case_index * 3u + 0u],
      inputs[bench_smooth_case_index * 3u + 1u],
      inputs[bench_smooth_case_index * 3u + 2u]};
  const shaders::VoronoiStaticOptions options{
      .dimension_mask = 1u << 3u,
      .feature_mask =
          (1u << NODE_VORONOI_F1) | (1u << NODE_VORONOI_SMOOTH_F1),
      .metric_mask =
          (1u << NODE_VORONOI_EUCLIDEAN) | (1u << NODE_VORONOI_MINKOWSKI),
      .may_have_detail = true,
      .may_normalize = false,
      .may_need_color = true,
      .may_need_position = true,
      .may_need_radius = false};

  return Kernel1D<Buffer<std::uint32_t>, Buffer<luisa::float4>, std::uint32_t>{
      [f1_words, smooth_words, f1_ref, smooth_ref,
       options](BufferUInt words, BufferFloat4 output, UInt count) noexcept {
        set_block_size(bench_block_size);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          const Bool is_f1_reference = lane == 0u;
          const Bool is_smooth_reference = lane == 1u;
          const Bool is_reference = is_f1_reference | is_smooth_reference;
          const auto ref0 = select(f1_ref[0u], smooth_ref[0u],
                                   is_smooth_reference);
          const auto ref1 = select(f1_ref[1u], smooth_ref[1u],
                                   is_smooth_reference);
          const auto ref2 = select(f1_ref[2u], smooth_ref[2u],
                                   is_smooth_reference);
          const Float fi = Float(lane);
          const Float u = Float(lane % 256u) * (1.0f / 255.0f);
          const Float v = Float((lane / 256u) % 256u) * (1.0f / 255.0f);

          auto stack = shader_detail::Stack::direct_jit(SVM_STACK_SIZE);
          const Float3 coord = select(
              ref0.xyz(),
              make_float3(-0.73f + 0.0137f * fi, 0.41f - 0.0091f * fi,
                          -0.17f + 0.0113f * fi),
              !is_reference);
          shader_detail::stack_store_float3(stack, vector_offset, coord);
          shader_detail::stack_store_float(
              stack, w_input_offset,
              select(ref0.w, 0.25f * u, !is_reference));
          shader_detail::stack_store_float(
              stack, scale_input_offset,
              select(ref1.x, 1.5f + 2.5f * u, !is_reference));
          shader_detail::stack_store_float(
              stack, detail_input_offset,
              select(ref1.y, 2.0f + 3.0f * v, !is_reference));
          shader_detail::stack_store_float(
              stack, roughness_input_offset,
              select(ref1.z, 0.5f, !is_reference));
          shader_detail::stack_store_float(
              stack, lacunarity_input_offset,
              select(ref1.w, 2.0f, !is_reference));
          shader_detail::stack_store_float(
              stack, smoothness_input_offset,
              select(ref2.x, 0.05f + 0.90f * v, !is_reference));
          shader_detail::stack_store_float(
              stack, exponent_input_offset,
              select(ref2.y, 1.2f + 2.8f * u, !is_reference));
          shader_detail::stack_store_float(
              stack, randomness_input_offset,
              select(ref2.z, 0.5f + 0.5f * v, !is_reference));

          $if((lane & 1u) == 0u) {
            shader_detail::Cursor cursor{words, f1_words, 0u};
            shader_detail::node_tex_voronoi(cursor, stack, true, options);
          } $else {
            shader_detail::Cursor cursor{words, smooth_words, 0u};
            shader_detail::node_tex_voronoi(cursor, stack, true, options);
          };

          const auto color = shader_detail::stack_load_float3(stack, color_offset);
          const auto distance =
              shader_detail::stack_load_float(stack, distance_offset);
          const auto position =
              shader_detail::stack_load_float3(stack, position_offset);
          output.write(lane * 2u, make_float4(color, distance));
          output.write(lane * 2u + 1u, make_float4(position, 0.0f));
        };
      }};
}

[[nodiscard]] bool verify_voronoi_bench(
    std::string_view backend, std::uint32_t scale,
    const std::vector<luisa::float4> &actual) noexcept {
  // Lanes 0 and 1 replay the 3D F1 Euclidean (position) and 3D Smooth F1
  // Minkowski (color) Cycles 5.2.1 oracle cases from this test.
  const auto &f1_case = oracle_cases[bench_f1_case_index];
  const auto &smooth_case = oracle_cases[bench_smooth_case_index];
  if (!is_near(actual[1u].xyz(), f1_case.expected) ||
      !is_near(actual[2u].xyz(), smooth_case.expected)) {
    std::cerr << "Cycles Voronoi benchmark reference lane mismatch on "
              << backend << ": f1_pos={" << actual[1u].x << ", " << actual[1u].y
              << ", " << actual[1u].z << "}, smooth_color={" << actual[2u].x
              << ", " << actual[2u].y << ", " << actual[2u].z << "}\n";
    return false;
  }
  for (std::uint32_t lane = 0u; lane < scale; ++lane) {
    const auto &cd = actual[static_cast<std::size_t>(lane) * 2u];
    const auto &pw = actual[static_cast<std::size_t>(lane) * 2u + 1u];
    // Unnormalized fractal Voronoi (normalize=false, detail>0) sums octave
    // colors without dividing by maximum_amplitude (<= ~3.0 for our sweep).
    if (!std::isfinite(cd.x) || !std::isfinite(cd.y) ||
        !std::isfinite(cd.z) || !std::isfinite(cd.w) ||
        !std::isfinite(pw.x) || !std::isfinite(pw.y) ||
        !std::isfinite(pw.z) || cd.w < 0.0f || cd.x < 0.0f || cd.y < 0.0f ||
        cd.z < 0.0f || cd.x > 4.0f || cd.y > 4.0f || cd.z > 4.0f) {
      std::cerr << "Cycles Voronoi benchmark bounds violation at lane "
                << lane << " on " << backend << ": color_dist={" << cd.x
                << ", " << cd.y << ", " << cd.z << ", " << cd.w << "}\n";
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool run_benchmark(
    std::string_view backend, char **argv,
    const psycles_bench::BenchOptions &bench_opt) {
  constexpr std::string_view name = "svm_voronoi_f1_smooth";
  if (!psycles_bench::bench_kernel_selected(bench_opt, name)) {
    const std::vector<psycles_bench::BenchCaseResult> results{};
    psycles_bench::print_bench_summary(results);
    return bench_opt.json_path.empty() ||
           psycles_bench::write_bench_json(
               bench_opt.json_path, backend, "unknown",
               "psycles_luisa_cycles_svm_voronoi_tests", results);
  }
  const std::uint32_t scale =
      bench_opt.scale != 0u ? bench_opt.scale : bench_default_scale;
  Context context{argv[0]};
  const auto names = context.backend_device_names(backend);
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  auto words = device.create_buffer<std::uint32_t>(voronoi_word_count);
  auto output =
      device.create_buffer<luisa::float4>(static_cast<std::size_t>(scale) * 2u);
  auto kernel = voronoi_bench_kernel();
#if defined(PSYCLES_COST_MODEL_ENABLE)
  kernel.function()->set_name(name);
#endif
  auto shader = psycles_bench::compile_bench_kernel(device, name, kernel);
  if (!shader.compile_ok()) {
    std::cerr << "Failed to compile " << name << " on " << backend << '\n';
    return false;
  }

  const auto dispatch = [&]() noexcept {
    stream << shader(words, output, scale).dispatch(scale);
  };
  const auto timing =
      psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch);
  psycles_bench::run_profile_scope(device, stream, bench_opt, name, dispatch);

  std::vector<luisa::float4> actual(static_cast<std::size_t>(scale) * 2u);
  stream << output.copy_to(luisa::span{actual}) << synchronize();
  const bool ok = verify_voronoi_bench(backend, scale, actual);
  const bool pass = bench_opt.skip_verify || ok;

  psycles_bench::BenchCaseResult result{};
  result.kernel = std::string{name};
  result.shape = std::to_string(scale);
  result.block_size = bench_block_size;
  result.dispatch_size = luisa::uint3{scale, 1u, 1u};
  result.timing = timing;
  result.throughput = timing.median_ms > 0.0
                          ? static_cast<double>(scale) /
                                (timing.median_ms * 1.0e3)
                          : 0.0;
  result.unit = "Mevals/s";
  result.verified = !bench_opt.skip_verify && ok;
  result.correctness = pass ? "PASS" : "FAIL";
  result.cost_model_path = psycles_bench::bench_cost_model_path(device, name);

  std::vector<psycles_bench::BenchCaseResult> results{std::move(result)};
  psycles_bench::print_bench_summary(results);
  bool json_ok = true;
  if (!bench_opt.json_path.empty()) {
    json_ok = psycles_bench::write_bench_json(
        bench_opt.json_path, backend,
        names.empty() ? "unknown" : std::string{names.front()},
        "psycles_luisa_cycles_svm_voronoi_tests", results);
    if (!json_ok) {
      std::cerr << "Failed to write benchmark JSON to "
                << bench_opt.json_path << '\n';
    }
  }
  return pass && json_ok;
}

} // namespace

int main(int argc, char **argv) {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (bench_opt.list_only) {
    std::cout << "svm_voronoi_f1_smooth\n";
    return EXIT_SUCCESS;
  }
  const auto backend = std::string_view{argc > 1 ? argv[1] : "hip"};
  if (bench_opt.enabled) {
    return run_benchmark(backend, argv, bench_opt) ? EXIT_SUCCESS
                                                   : EXIT_FAILURE;
  }
  const auto full_shape = module_shape(voronoi_kernel(true));
  const auto base_shape = module_shape(voronoi_kernel(false));
  if (std::getenv("PSYCLES_REPORT_SHADER_SHAPES") != nullptr) {
    std::cout << "Cycles SVM Voronoi full XIR: instructions="
              << full_shape.instructions
              << ", callables=" << full_shape.callable_definitions
              << ", loops=" << full_shape.loops << '\n'
              << "Cycles SVM Voronoi base XIR: instructions="
              << base_shape.instructions
              << ", callables=" << base_shape.callable_definitions
              << ", loops=" << base_shape.loops << '\n';
  }
  // Four coordinate-domain callables preserve Cycles' runtime payload without
  // multiplying the AST by feature/metric/Normalize combinations. Dynamic
  // Detail must remain represented by loops, and removing VORONOI_EXTRA must
  // strictly shrink the module by deleting multidimensional X-FX.
  if (full_shape.callable_definitions != 4u ||
      base_shape.callable_definitions != 4u || full_shape.loops == 0u ||
      base_shape.loops == 0u ||
      base_shape.instructions >= full_shape.instructions) {
    std::cerr << "Cycles SVM Voronoi shape regression: full={callables="
              << full_shape.callable_definitions
              << ", loops=" << full_shape.loops
              << ", instructions=" << full_shape.instructions
              << "}, base={callables=" << base_shape.callable_definitions
              << ", loops=" << base_shape.loops
              << ", instructions=" << base_shape.instructions << "}\n";
    return EXIT_FAILURE;
  }

  Context context{argv[0]};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  return test_direct_oracle(device, stream, backend) &&
                 test_interpreter_dispatch(device, stream, backend)
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
