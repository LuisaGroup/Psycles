#include <psycles/render/shaders/context/shader.h>
#include <psycles/compiler/svm/bytecode.h>

#include "../src/render/shaders/context/evaluation.h"
#include "luisa_cycles_svm_test_kernel_globals.h"
#include "psycles_kernel_bench_support.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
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
constexpr auto value_offset = std::uint32_t{16u};
constexpr auto color_offset = std::uint32_t{20u};
constexpr auto noise_word_count = static_cast<std::uint32_t>(
    sizeof(SVMNodeTexNoise) / sizeof(std::uint32_t));
constexpr auto noise_type_count = std::uint32_t{5u};
constexpr auto dimension_count = std::uint32_t{4u};
constexpr auto normalize_count = std::uint32_t{2u};
constexpr auto oracle_case_count =
    noise_type_count * dimension_count * normalize_count;

template<typename T>
void append_payload(std::vector<std::uint32_t> &words,
                    const T &payload) {
  const auto encoded =
      std::bit_cast<std::array<std::uint32_t,
                               sizeof(T) / sizeof(std::uint32_t)>>(payload);
  words.insert(words.end(), encoded.begin(), encoded.end());
}

[[nodiscard]] constexpr float f32(std::uint32_t bits) noexcept {
  return std::bit_cast<float>(bits);
}

[[nodiscard]] bool is_near(float actual, float expected,
                        float tolerance = 1.0e-4f) noexcept {
  return std::abs(actual - expected) <=
         tolerance * std::max(1.0f, std::abs(expected));
}

[[nodiscard]] bool is_near(luisa::float4 actual, luisa::float4 expected,
                        float tolerance = 1.0e-4f) noexcept {
  return is_near(actual.x, expected.x, tolerance) &&
         is_near(actual.y, expected.y, tolerance) &&
         is_near(actual.z, expected.z, tolerance) &&
         is_near(actual.w, expected.w, tolerance);
}

[[nodiscard]] auto noise_kernel(NoiseUsage usage = {}) {
  return Kernel1D<Buffer<std::uint32_t>, Buffer<luisa::float4>,
                  Buffer<std::uint32_t>>{
      [usage](BufferUInt words, BufferFloat4 output,
              BufferUInt cursors) noexcept {
        const UInt index = dispatch_x();
        shader_detail::Stack stack{SVM_STACK_SIZE};
        shader_detail::stack_store_float3(
            stack, vector_offset,
            make_float3(0.173f, 0.0f, 1.375f));
        UInt cursor_offset = index * noise_word_count;
        shader_detail::Cursor cursor{words, cursor_offset};
        shader_detail::node_tex_noise(cursor, stack, usage);
        const auto value =
            shader_detail::stack_load_float(stack, value_offset);
        const auto color =
            shader_detail::stack_load_float3(stack, color_offset);
        output.write(index, make_float4(color, value));
        cursors.write(index,
                      cursor_offset - index * noise_word_count);
      }};
}

struct NoiseShapeCase {
  std::uint32_t dimensions{};
  std::uint32_t type{};
  NoiseUsage usage{};
  bool normalize{};
};

[[nodiscard]] constexpr NoiseUsage singleton_noise_usage(
    std::uint32_t dimensions, std::uint32_t type) noexcept {
  auto usage = NoiseUsage::none();
  usage.add(dimensions, type);
  return usage;
}

constexpr auto singleton_noise_shapes = [] {
  std::array<NoiseShapeCase, noise_type_count * dimension_count * 2u> cases{};
  auto index = std::size_t{};
  for (auto type = std::uint32_t{}; type < noise_type_count; ++type) {
    for (auto dimensions = std::uint32_t{1u}; dimensions <= dimension_count;
         ++dimensions) {
      for (auto normalize = std::uint32_t{}; normalize < 2u; ++normalize) {
        cases[index++] = {dimensions, type,
                          singleton_noise_usage(dimensions, type),
                          normalize != 0u};
      }
    }
  }
  return cases;
}();

constexpr auto mixed_noise_usage = [] {
  auto usage = NoiseUsage::none();
  usage.add(1u, static_cast<std::uint32_t>(NODE_NOISE_MULTIFRACTAL));
  usage.add(2u, static_cast<std::uint32_t>(NODE_NOISE_FBM));
  usage.add(3u,
            static_cast<std::uint32_t>(NODE_NOISE_HYBRID_MULTIFRACTAL));
  usage.add(4u,
            static_cast<std::uint32_t>(NODE_NOISE_RIDGED_MULTIFRACTAL));
  return usage;
}();

constexpr auto mixed_noise_shapes = std::array{
    NoiseShapeCase{1u, static_cast<std::uint32_t>(NODE_NOISE_MULTIFRACTAL),
                   mixed_noise_usage, false},
    NoiseShapeCase{1u, static_cast<std::uint32_t>(NODE_NOISE_MULTIFRACTAL),
                   mixed_noise_usage, true},
    NoiseShapeCase{2u, static_cast<std::uint32_t>(NODE_NOISE_FBM),
                   mixed_noise_usage, false},
    NoiseShapeCase{2u, static_cast<std::uint32_t>(NODE_NOISE_FBM),
                   mixed_noise_usage, true},
    NoiseShapeCase{3u,
                   static_cast<std::uint32_t>(
                       NODE_NOISE_HYBRID_MULTIFRACTAL),
                   mixed_noise_usage, false},
    NoiseShapeCase{3u,
                   static_cast<std::uint32_t>(
                       NODE_NOISE_HYBRID_MULTIFRACTAL),
                   mixed_noise_usage, true},
    NoiseShapeCase{4u,
                   static_cast<std::uint32_t>(
                       NODE_NOISE_RIDGED_MULTIFRACTAL),
                   mixed_noise_usage, false},
    NoiseShapeCase{4u,
                   static_cast<std::uint32_t>(
                       NODE_NOISE_RIDGED_MULTIFRACTAL),
                   mixed_noise_usage, true}};

constexpr auto specialized_noise_cases = [] {
  std::array<NoiseShapeCase,
             singleton_noise_shapes.size() + mixed_noise_shapes.size()>
      cases{};
  auto index = std::size_t{};
  for (const auto &noise_case : singleton_noise_shapes) {
    cases[index++] = noise_case;
  }
  for (const auto &noise_case : mixed_noise_shapes) {
    cases[index++] = noise_case;
  }
  return cases;
}();

[[nodiscard]] auto specialized_noise_kernel() {
  return Kernel1D<Buffer<std::uint32_t>, Buffer<luisa::float4>,
                  Buffer<std::uint32_t>>{
      [](BufferUInt words, BufferFloat4 output,
         BufferUInt cursors) noexcept {
        const UInt index = dispatch_x();
        shader_detail::Stack stack{SVM_STACK_SIZE};
        shader_detail::stack_store_float3(
            stack, vector_offset,
            make_float3(0.173f, 0.0f, 1.375f));
        UInt cursor_offset = index * noise_word_count;
        shader_detail::Cursor cursor{words, cursor_offset};
        // Each branch records one host-specialized shape. At runtime exactly
        // one branch is selected, so all singleton shapes share one dispatch
        // and are checked against the same Cycles oracle below.
        for (auto case_index = std::size_t{};
             case_index < specialized_noise_cases.size(); case_index += 2u) {
          const auto usage = specialized_noise_cases[case_index].usage;
          $if ((index / 2u) == static_cast<std::uint32_t>(case_index / 2u)) {
            shader_detail::node_tex_noise(cursor, stack, usage);
          };
        }
        const auto value =
            shader_detail::stack_load_float(stack, value_offset);
        const auto color =
            shader_detail::stack_load_float3(stack, color_offset);
        output.write(index, make_float4(color, value));
        cursors.write(index,
                      cursor_offset - index * noise_word_count);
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

[[nodiscard]] SVMNodeTexNoise payload(std::uint32_t dimensions,
                                      NodeNoiseType type,
                                      bool normalize,
                                      SVMStackOffset value_out,
                                      SVMStackOffset color_out,
                                      float detail = 2.375f,
                                      float roughness = 0.63f) noexcept {
  return {.dimensions = dimensions,
          .noise_type = type,
          .normalize = static_cast<std::uint32_t>(normalize),
          .w = input_float(-0.437f),
          .scale = input_float(2.35f),
          .detail = input_float(detail),
          .roughness = input_float(roughness),
          .lacunarity = input_float(2.17f),
          .offset = input_float(0.37f),
          .gain = input_float(1.11f),
          .distortion = input_float(0.42f),
          .vector = static_cast<SVMStackOffset>(vector_offset),
          .value_offset = value_out,
          .color_offset = color_out,
          ._pad = {0u}};
}

[[nodiscard]] constexpr luisa::float3 color(std::uint32_t x,
                                             std::uint32_t y,
                                             std::uint32_t z) noexcept {
  return {f32(x), f32(y), f32(z)};
}

// Cycles 5.2.1 CPU Combined pixels sampled at the centers of the five
// 4x4 Noise matrix probes. The scenes use one emission material per cell,
// so these are direct node values rather than a Psycles reference model.
constexpr std::array raw_oracle{
    std::array{color(0x3f924518u, 0x3f93496cu, 0x3f8383feu),
               color(0x3f6af9afu, 0x3fab031bu, 0x3f0278f0u),
               color(0x3f81c9abu, 0x3f84e287u, 0x3f6a8baau),
               color(0x3f420f11u, 0x3f5ad0a1u, 0x3fa8fd02u)},
    std::array{color(0x3e0cf9e3u, 0x3e1b708bu, 0x3d5fd271u),
               color(0xbcd279e3u, 0x3ea3b7b0u, 0xbe96003fu),
               color(0x3d2a8132u, 0x3d5e20d8u, 0xbd8e7b7cu),
               color(0xbe7df81au, 0xbe15b8a3u, 0x3ea2e51au)},
    std::array{color(0x3f0725dau, 0x3f3000c0u, 0x3f05deafu),
               color(0x3e99681bu, 0x3f4a9e25u, 0xbe80f072u),
               color(0x3f2b5a43u, 0x3ed66d3cu, 0x3ec801e1u),
               color(0x3e4f08cfu, 0x3ea01ca2u, 0x3f634c24u)},
    std::array{color(0x3e0fb33au, 0x3d49cf5cu, 0x3d9b6275u),
               color(0x3d180fc0u, 0x3ccee1c6u, 0x3d82086au),
               color(0x3cd645e8u, 0x3da231ffu, 0x3d9fff71u),
               color(0x3cdd5225u, 0x3d7cf556u, 0x3cc67ba5u)},
    std::array{color(0x3f1cb264u, 0x3f44acc8u, 0x3f2699e5u),
               color(0x3e9db352u, 0x3f6e0138u, 0xbef27c4du),
               color(0x3f3be35cu, 0x3eea0004u, 0x3ed02b9bu),
               color(0x3e643da8u, 0x3eb0404cu, 0x3f690610u)}};

constexpr std::array normalized_fbm_oracle{
    color(0x3f0855e4u, 0x3f093b7au, 0x3f0379d0u),
    color(0x3efca349u, 0x3f13878du, 0x3edc7536u),
    color(0x3f0283c9u, 0x3f033585u, 0x3ef77e96u),
    color(0x3ee1bd8fu, 0x3eee2f79u, 0x3f135d58u)};

[[nodiscard]] bool test_oracle(Device &device, Stream &stream,
                               std::string_view backend) {
  std::vector<std::uint32_t> words;
  words.reserve(oracle_case_count * noise_word_count);
  for (auto type = std::uint32_t{}; type < noise_type_count; ++type) {
    for (auto normalize = std::uint32_t{}; normalize < normalize_count;
         ++normalize) {
      for (auto dimension = std::uint32_t{1u};
           dimension <= dimension_count; ++dimension) {
        append_payload(
            words,
            payload(dimension, static_cast<NodeNoiseType>(type),
                    normalize != 0u,
                    static_cast<SVMStackOffset>(value_offset),
                    static_cast<SVMStackOffset>(color_offset)));
      }
    }
  }

  auto word_buffer = device.create_buffer<std::uint32_t>(words.size());
  auto output_buffer =
      device.create_buffer<luisa::float4>(oracle_case_count);
  auto cursor_buffer =
      device.create_buffer<std::uint32_t>(oracle_case_count);
  auto shader = device.compile(
      noise_kernel(),
      ShaderOption{.enable_cache = false, .enable_fast_math = false});
  std::array<luisa::float4, oracle_case_count> actual{};
  std::array<std::uint32_t, oracle_case_count> cursors{};
  stream << word_buffer.copy_from(luisa::span{words})
         << shader(word_buffer, output_buffer, cursor_buffer)
                .dispatch(oracle_case_count)
         << output_buffer.copy_to(luisa::span{actual})
         << cursor_buffer.copy_to(luisa::span{cursors}) << synchronize();

  auto index = std::size_t{};
  auto maximum_absolute_error = 0.0f;
  for (auto type = std::uint32_t{}; type < noise_type_count; ++type) {
    for (auto normalize = std::uint32_t{}; normalize < normalize_count;
         ++normalize) {
      for (auto dimension = std::uint32_t{};
           dimension < dimension_count; ++dimension, ++index) {
        const auto expected_color =
            type == static_cast<std::uint32_t>(NODE_NOISE_FBM) &&
                    normalize != 0u
                ? normalized_fbm_oracle[dimension]
                : raw_oracle[type][dimension];
        const auto expected = luisa::float4{
            expected_color.x, expected_color.y, expected_color.z,
            expected_color.x};
        maximum_absolute_error = std::max(
            maximum_absolute_error,
            std::max({std::abs(actual[index].x - expected.x),
                      std::abs(actual[index].y - expected.y),
                      std::abs(actual[index].z - expected.z),
                      std::abs(actual[index].w - expected.w)}));
        if (!is_near(actual[index], expected) ||
            cursors[index] != noise_word_count) {
          std::cerr << "Cycles Noise oracle mismatch on " << backend
                    << ", type=" << type
                    << ", dimensions=" << dimension + 1u
                    << ", normalize=" << normalize << ": got {"
                    << actual[index].x << ", " << actual[index].y << ", "
                    << actual[index].z << ", " << actual[index].w
                    << "}, expected {" << expected.x << ", " << expected.y
                    << ", " << expected.z << ", " << expected.w
                    << "}, cursor=" << cursors[index] << '\n';
          return false;
        }
      }
    }
  }
  if (std::getenv("PSYCLES_REPORT_SHADER_SHAPES") != nullptr) {
    std::cout << "Cycles SVM Noise " << backend
              << " maximum Cycles-CPU absolute error: "
              << maximum_absolute_error << '\n';
  }
  if (const auto *capture_path =
          std::getenv("PSYCLES_CAPTURE_CYCLES_SVM_NOISE");
      capture_path != nullptr && capture_path[0] != '\0') {
    std::ofstream capture{capture_path};
    if (!capture) {
      std::cerr << "Could not open Cycles SVM Noise capture path "
                << capture_path << '\n';
      return false;
    }
    capture << "type\tnormalize\tdimensions\tr\tg\tb\tvalue"
               "\texpected_r\texpected_g\texpected_b\texpected_value\n"
            << std::setprecision(9);
    index = 0u;
    for (auto type = std::uint32_t{}; type < noise_type_count; ++type) {
      for (auto normalize = std::uint32_t{}; normalize < normalize_count;
           ++normalize) {
        for (auto dimension = std::uint32_t{1u};
             dimension <= dimension_count; ++dimension, ++index) {
          const auto value = actual[index];
          const auto expected_color =
              type == static_cast<std::uint32_t>(NODE_NOISE_FBM) &&
                      normalize != 0u
                  ? normalized_fbm_oracle[dimension - 1u]
                  : raw_oracle[type][dimension - 1u];
          capture << type << '\t' << normalize << '\t' << dimension << '\t'
                  << value.x << '\t' << value.y << '\t' << value.z << '\t'
                  << value.w << '\t' << expected_color.x << '\t'
                  << expected_color.y << '\t' << expected_color.z << '\t'
                  << expected_color.x << '\n';
        }
      }
    }
    if (!capture) {
      std::cerr << "Could not write Cycles SVM Noise capture path "
                << capture_path << '\n';
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool test_specialized_shapes(
    Device &device, Stream &stream, std::string_view backend,
    ModuleShape generic_shape) {
  // Every one of the 20 (dimension, noise type) singleton masks is recorded
  // below, with both normalize values. The mixed mask checks that independent
  // shapes can coexist without restoring the generic all-shapes body.
  for (auto type = std::uint32_t{}; type < noise_type_count; ++type) {
    for (auto dimensions = std::uint32_t{1u}; dimensions <= dimension_count;
         ++dimensions) {
      const auto shape = module_shape(noise_kernel(
          singleton_noise_usage(dimensions, type)));
      if (shape.instructions >= generic_shape.instructions ||
          shape.callable_definitions >= generic_shape.callable_definitions ||
          shape.loops >= generic_shape.loops) {
        std::cerr << "Cycles Noise singleton specialization did not shrink on "
                  << backend << ", type=" << type
                  << ", dimensions=" << dimensions << ": generic="
                  << generic_shape.instructions << "/"
                  << generic_shape.callable_definitions << "/"
                  << generic_shape.loops << ", specialized="
                  << shape.instructions << "/"
                  << shape.callable_definitions << "/" << shape.loops << '\n';
        return false;
      }
    }
  }
  const auto mixed_shape = module_shape(noise_kernel(mixed_noise_usage));
  if (mixed_shape.instructions >= generic_shape.instructions ||
      mixed_shape.loops >= generic_shape.loops) {
    std::cerr << "Cycles Noise mixed specialization did not shrink on "
              << backend << ": generic=" << generic_shape.instructions << "/"
              << generic_shape.callable_definitions << "/" << generic_shape.loops
              << ", specialized=" << mixed_shape.instructions << "/"
                << mixed_shape.callable_definitions << "/"
                << mixed_shape.loops << '\n';
    return false;
  }

  std::vector<std::uint32_t> words;
  words.reserve(specialized_noise_cases.size() * noise_word_count);
  for (const auto &noise_case : specialized_noise_cases) {
    append_payload(
        words,
        payload(noise_case.dimensions,
                static_cast<NodeNoiseType>(noise_case.type),
                noise_case.normalize,
                static_cast<SVMStackOffset>(value_offset),
                static_cast<SVMStackOffset>(color_offset)));
  }

  auto word_buffer = device.create_buffer<std::uint32_t>(words.size());
  auto output_buffer =
      device.create_buffer<luisa::float4>(specialized_noise_cases.size());
  auto cursor_buffer =
      device.create_buffer<std::uint32_t>(specialized_noise_cases.size());
  // Fast math is intentional here: these added checks validate specialization
  // against the existing oracle tolerance under the production setting.
  auto shader = device.compile(
      specialized_noise_kernel(),
      ShaderOption{.enable_cache = false, .enable_fast_math = true});
  std::array<luisa::float4, specialized_noise_cases.size()> actual{};
  std::array<std::uint32_t, specialized_noise_cases.size()> cursors{};
  stream << word_buffer.copy_from(luisa::span{words})
         << shader(word_buffer, output_buffer, cursor_buffer)
                .dispatch(specialized_noise_cases.size())
         << output_buffer.copy_to(luisa::span{actual})
         << cursor_buffer.copy_to(luisa::span{cursors}) << synchronize();

  for (auto index = std::size_t{}; index < specialized_noise_cases.size();
       ++index) {
    const auto &noise_case = specialized_noise_cases[index];
    const auto expected_color =
        noise_case.type == static_cast<std::uint32_t>(NODE_NOISE_FBM) &&
                noise_case.normalize
            ? normalized_fbm_oracle[noise_case.dimensions - 1u]
            : raw_oracle[noise_case.type][noise_case.dimensions - 1u];
    const auto expected =
        luisa::float4{expected_color.x, expected_color.y, expected_color.z,
                      expected_color.x};
    if (!is_near(actual[index], expected) ||
        cursors[index] != noise_word_count) {
      std::cerr << "Cycles Noise specialized oracle mismatch on " << backend
                << ", case=" << index << ", type=" << noise_case.type
                << ", dimensions=" << noise_case.dimensions
                << ", normalize=" << noise_case.normalize << ": got {"
                << actual[index].x << ", " << actual[index].y << ", "
                << actual[index].z << ", " << actual[index].w
                << "}, expected {" << expected.x << ", " << expected.y
                << ", " << expected.z << ", " << expected.w
                << "}, cursor=" << cursors[index] << '\n';
      return false;
    }
  }
  if (std::getenv("PSYCLES_REPORT_SHADER_SHAPES") != nullptr) {
    std::cout << "Cycles SVM Noise specialized " << backend
              << " XIR: singleton_3d_fbm_instructions="
              << module_shape(noise_kernel(singleton_noise_usage(
                     3u, static_cast<std::uint32_t>(NODE_NOISE_FBM))))
                     .instructions
              << ", mixed_instructions=" << mixed_shape.instructions
              << ", generic_instructions=" << generic_shape.instructions
              << '\n';
  }
  return true;
}

[[nodiscard]] bool test_clamp_and_output_validity(
    Device &device, Stream &stream, std::string_view backend) {
  constexpr auto case_count = std::uint32_t{8u};
  std::vector<std::uint32_t> words;
  words.reserve(case_count * noise_word_count);
  // Clamp equivalence pairs are a direct consequence of Cycles'
  // svm_node_tex_noise preconditions and avoid inventing a host evaluator.
  append_payload(words, payload(3u, NODE_NOISE_FBM, true,
                                static_cast<SVMStackOffset>(value_offset),
                                static_cast<SVMStackOffset>(color_offset),
                                20.0f, -0.3f));
  append_payload(words, payload(3u, NODE_NOISE_FBM, true,
                                static_cast<SVMStackOffset>(value_offset),
                                static_cast<SVMStackOffset>(color_offset),
                                15.0f, 0.0f));
  append_payload(words, payload(3u, NODE_NOISE_FBM, true,
                                static_cast<SVMStackOffset>(value_offset),
                                static_cast<SVMStackOffset>(color_offset),
                                -2.0f, 0.63f));
  append_payload(words, payload(3u, NODE_NOISE_FBM, true,
                                static_cast<SVMStackOffset>(value_offset),
                                static_cast<SVMStackOffset>(color_offset),
                                0.0f, 0.63f));
  append_payload(words, payload(3u, NODE_NOISE_FBM, true,
                                static_cast<SVMStackOffset>(value_offset),
                                SVM_STACK_INVALID));
  append_payload(words, payload(3u, NODE_NOISE_FBM, true,
                                SVM_STACK_INVALID,
                                static_cast<SVMStackOffset>(color_offset)));
  append_payload(words, payload(3u, NODE_NOISE_FBM, true,
                                SVM_STACK_INVALID, SVM_STACK_INVALID));
  append_payload(words, payload(3u, NODE_NOISE_FBM, true,
                                static_cast<SVMStackOffset>(value_offset),
                                static_cast<SVMStackOffset>(color_offset)));

  auto run = [&](NoiseUsage usage, bool fast_math,
                 std::array<luisa::float4, case_count> &actual) {
    Kernel1D kernel = [usage](BufferUInt payloads,
                              BufferFloat4 output) noexcept {
    const UInt index = dispatch_x();
    shader_detail::Stack stack{SVM_STACK_SIZE};
    shader_detail::stack_store_float3(
        stack, vector_offset, make_float3(0.173f, 0.0f, 1.375f));
    shader_detail::stack_store_float(stack, value_offset, -91.0f);
    shader_detail::stack_store_float3(
        stack, color_offset, make_float3(-92.0f, -93.0f, -94.0f));
    UInt cursor_offset = index * noise_word_count;
    shader_detail::Cursor cursor{payloads, cursor_offset};
    shader_detail::node_tex_noise(cursor, stack, usage);
    output.write(
        index,
        make_float4(
            shader_detail::stack_load_float3(stack, color_offset),
            shader_detail::stack_load_float(stack, value_offset)));
    };
    auto word_buffer = device.create_buffer<std::uint32_t>(words.size());
    auto output_buffer = device.create_buffer<luisa::float4>(case_count);
    auto shader = device.compile(
        kernel,
        ShaderOption{.enable_cache = false, .enable_fast_math = fast_math});
    stream << word_buffer.copy_from(luisa::span{words})
           << shader(word_buffer, output_buffer).dispatch(case_count)
           << output_buffer.copy_to(luisa::span{actual}) << synchronize();
  };
  std::array<luisa::float4, case_count> actual{};
  run({}, false, actual);
  if (!is_near(actual[0u], actual[1u]) || !is_near(actual[2u], actual[3u]) ||
      !is_near(actual[4u].w, actual[7u].w) || actual[4u].x != -92.0f ||
      actual[4u].y != -93.0f || actual[4u].z != -94.0f ||
      !is_near(actual[5u].x, actual[7u].x) ||
      !is_near(actual[5u].y, actual[7u].y) ||
      !is_near(actual[5u].z, actual[7u].z) || actual[5u].w != -91.0f ||
      actual[6u].x != -92.0f || actual[6u].y != -93.0f ||
      actual[6u].z != -94.0f || actual[6u].w != -91.0f) {
    std::cerr << "Cycles Noise clamp/output-validity mismatch on "
              << backend << '\n';
    return false;
  }
  std::array<luisa::float4, case_count> specialized_actual{};
  run(singleton_noise_usage(3u,
                            static_cast<std::uint32_t>(NODE_NOISE_FBM)),
      true, specialized_actual);
  if (!is_near(specialized_actual[0u], specialized_actual[1u]) ||
      !is_near(specialized_actual[2u], specialized_actual[3u]) ||
      !is_near(specialized_actual[4u].w, specialized_actual[7u].w) ||
      specialized_actual[4u].x != -92.0f ||
      specialized_actual[4u].y != -93.0f ||
      specialized_actual[4u].z != -94.0f ||
      !is_near(specialized_actual[5u].x, specialized_actual[7u].x) ||
      !is_near(specialized_actual[5u].y, specialized_actual[7u].y) ||
      !is_near(specialized_actual[5u].z, specialized_actual[7u].z) ||
      specialized_actual[5u].w != -91.0f ||
      specialized_actual[6u].x != -92.0f ||
      specialized_actual[6u].y != -93.0f ||
      specialized_actual[6u].z != -94.0f ||
      specialized_actual[6u].w != -91.0f) {
    std::cerr << "Cycles Noise specialized clamp/output-validity mismatch on "
              << backend << '\n';
    return false;
  }
  return true;
}

[[nodiscard]] auto interpreter_kernel(
    std::array<bool, NODE_NUM> node_types_used,
    NoiseUsage noise_usage = {}) {
  return Kernel1D<Buffer<std::uint32_t>, Buffer<luisa::float4>,
                  Buffer<std::uint32_t>>{
      [node_types_used, noise_usage](BufferUInt words, BufferFloat4 output,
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
            transforms, shader_data, path_state, result, SVM_STACK_SIZE,
            noise_usage);
        output.write(0u,
                     make_float4(shader_data.closure_emission_background,
                                 result.closure_weight.x));
        status.write(0u, result.status);
      }};
}

[[nodiscard]] bool test_interpreter_dispatch(
    Device &device, Stream &stream, std::string_view backend) {
  // Cycles 5.2.1 matrix shader `Noise FBM 3D Normalized Color`, rebased to
  // shader zero. This proves NODE_TEX_NOISE is reachable through the real
  // PC loop and opcode switch, not only through the isolated handler.
  static constexpr std::array words{
      0x00000001u, 0x00000004u, 0x0000001eu, 0x0000001fu,
      0x00000013u, 0x00000000u, 0x3e3126e9u, 0x00000000u,
      0x3fb00000u, 0x00000020u, 0x00000003u, 0x00000001u,
      0x00000001u, 0x00000000u, 0x40166666u, 0x40180000u,
      0x3f2147aeu, 0x400ae148u, 0x00000000u, 0x3f800000u,
      0x3ed70a3du, 0x0003ff00u, 0x00000007u, 0x7fc00003u,
      0x00000000u, 0x00000000u, 0x3f800000u, 0x00000003u,
      0x000000ffu, 0x00000000u, 0x00000000u, 0x00000000u};
  std::array<bool, NODE_NUM> node_types{};
  node_types[NODE_END] = true;
  node_types[NODE_SHADER_JUMP] = true;
  node_types[NODE_VALUE_V] = true;
  node_types[NODE_TEX_NOISE] = true;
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
         << output_buffer.copy_to(&actual)
         << status_buffer.copy_to(&status) << synchronize();
  const auto expected_color = normalized_fbm_oracle[2u];
  if (!is_near(actual.x, expected_color.x) ||
      !is_near(actual.y, expected_color.y) ||
      !is_near(actual.z, expected_color.z) ||
      status != static_cast<std::uint32_t>(
                    shaders::EvaluationStatus::ended)) {
    std::cerr << "Cycles Noise interpreter dispatch mismatch on " << backend
              << ": got {" << actual.x << ", " << actual.y << ", "
              << actual.z << "}, status=" << status << '\n';
    return false;
  }
  auto specialized_shader = device.compile(
      interpreter_kernel(
          node_types,
          singleton_noise_usage(
              3u, static_cast<std::uint32_t>(NODE_NOISE_FBM))),
      ShaderOption{.enable_cache = false, .enable_fast_math = true});
  actual = {};
  status = 0u;
  stream << specialized_shader(word_buffer, output_buffer, status_buffer)
                .dispatch(1u)
         << output_buffer.copy_to(&actual)
         << status_buffer.copy_to(&status) << synchronize();
  if (!is_near(actual.x, expected_color.x) ||
      !is_near(actual.y, expected_color.y) ||
      !is_near(actual.z, expected_color.z) ||
      status != static_cast<std::uint32_t>(
                    shaders::EvaluationStatus::ended)) {
    std::cerr << "Cycles Noise specialized interpreter dispatch mismatch on "
              << backend << ": got {" << actual.x << ", " << actual.y
              << ", " << actual.z << "}, status=" << status << '\n';
    return false;
  }
    return true;
  }

inline constexpr std::uint32_t bench_block_size = 256u;
inline constexpr std::uint32_t bench_default_scale = 1048576u;

[[nodiscard]] auto noise_bench_kernel() {
  const auto oracle_words =
      std::bit_cast<std::array<std::uint32_t, noise_word_count>>(
          payload(3u, NODE_NOISE_FBM, true,
                  static_cast<SVMStackOffset>(value_offset),
                  static_cast<SVMStackOffset>(color_offset)));
  // Cycles spells FBM's loop bound as `i <= int(detail)`: detail = 7.0f
  // executes exactly 8 octaves.
  const auto fbm8_words =
      std::bit_cast<std::array<std::uint32_t, noise_word_count>>(
          payload(3u, NODE_NOISE_FBM, true,
                  static_cast<SVMStackOffset>(value_offset),
                  static_cast<SVMStackOffset>(color_offset), 7.0f, 0.55f));
  const auto usage =
      singleton_noise_usage(3u, static_cast<std::uint32_t>(NODE_NOISE_FBM));
  return Kernel1D<Buffer<std::uint32_t>, Buffer<luisa::float4>, std::uint32_t>{
      [oracle_words, fbm8_words, usage](BufferUInt words, BufferFloat4 output,
                                        UInt count) noexcept {
        set_block_size(bench_block_size);
        const UInt index = dispatch_x();
        $if(index < count) {
          const Bool is_reference = index == 0u;
          const Float fi = Float(index);
          const Float3 probe_position = select(
              make_float3(0.173f, 0.0f, 1.375f),
              make_float3(0.173f + 0.037f * fi, 0.113f * sin(fi * 0.017f),
                          1.375f + 0.029f * cos(fi * 0.013f)),
              !is_reference);

          auto stack = shader_detail::Stack::direct_jit(SVM_STACK_SIZE);
          shader_detail::stack_store_float3(stack, vector_offset,
                                         probe_position);
          shader_detail::Cursor oracle_cursor{words, oracle_words, 0u};
          shader_detail::node_tex_noise(oracle_cursor, stack, usage);
          const auto oracle_value =
              shader_detail::stack_load_float(stack, value_offset);
          const auto oracle_color =
              shader_detail::stack_load_float3(stack, color_offset);

          shader_detail::stack_store_float3(
              stack, vector_offset,
              probe_position + make_float3(3.17f, -1.91f, 0.73f));
          shader_detail::Cursor fbm8_cursor{words, fbm8_words, 0u};
          shader_detail::node_tex_noise(fbm8_cursor, stack, usage);
          const auto fbm8_value =
              shader_detail::stack_load_float(stack, value_offset);
          const auto fbm8_color =
              shader_detail::stack_load_float3(stack, color_offset);

          output.write(index * 2u, make_float4(oracle_color, oracle_value));
          output.write(index * 2u + 1u, make_float4(fbm8_color, fbm8_value));
        };
      }};
}

[[nodiscard]] bool verify_noise_bench(std::string_view backend,
                                      std::uint32_t scale,
                                      const std::vector<luisa::float4> &actual) {
  // Lane 0 replays the Cycles 5.2.1 `Noise FBM 3D Normalized Color` probe.
  const auto expected_color = normalized_fbm_oracle[2u];
  const auto expected = luisa::float4{expected_color.x, expected_color.y,
                                      expected_color.z, expected_color.x};
  if (!is_near(actual[0u], expected)) {
    std::cerr << "Cycles Noise benchmark reference lane mismatch on "
              << backend << ": got {" << actual[0u].x << ", " << actual[0u].y
              << ", " << actual[0u].z << ", " << actual[0u].w
              << "}, expected {" << expected.x << ", " << expected.y << ", "
              << expected.z << ", " << expected.w << "}\n";
    return false;
  }
  for (std::uint32_t lane = 0u; lane < scale; ++lane) {
    for (std::uint32_t probe = 0u; probe < 2u; ++probe) {
      const auto &v = actual[static_cast<std::size_t>(lane) * 2u + probe];
      if (!std::isfinite(v.x) || !std::isfinite(v.y) ||
          !std::isfinite(v.z) || !std::isfinite(v.w) ||
          v.x < -0.02f || v.x > 1.02f || v.y < -0.02f || v.y > 1.02f ||
          v.z < -0.02f || v.z > 1.02f || v.w < -0.02f || v.w > 1.02f) {
        std::cerr << "Cycles Noise benchmark bounds violation at lane "
                  << lane << " probe " << probe << " on " << backend
                  << ": {" << v.x << ", " << v.y << ", " << v.z << ", "
                  << v.w << "}\n";
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool run_benchmark(
    std::string_view backend, char **argv,
    const psycles_bench::BenchOptions &bench_opt) {
  constexpr std::string_view name = "svm_noise_3d_fbm";
  if (!psycles_bench::bench_kernel_selected(bench_opt, name)) {
    const std::vector<psycles_bench::BenchCaseResult> results{};
    psycles_bench::print_bench_summary(results);
    return bench_opt.json_path.empty() ||
           psycles_bench::write_bench_json(
               bench_opt.json_path, backend, "unknown",
               "psycles_luisa_cycles_svm_noise_tests", results);
  }
  const std::uint32_t scale =
      bench_opt.scale != 0u ? bench_opt.scale : bench_default_scale;
  Context context{argv[0]};
  const auto names = context.backend_device_names(backend);
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  auto words =
      device.create_buffer<std::uint32_t>(noise_word_count);
  auto output =
      device.create_buffer<luisa::float4>(static_cast<std::size_t>(scale) * 2u);
  auto kernel = noise_bench_kernel();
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
  const bool ok = verify_noise_bench(backend, scale, actual);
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
        "psycles_luisa_cycles_svm_noise_tests", results);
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
    std::cout << "svm_noise_3d_fbm\n";
    return EXIT_SUCCESS;
  }
  const auto backend = std::string_view{argc > 1 ? argv[1] : "hip"};
  if (bench_opt.enabled) {
    return run_benchmark(backend, argv, bench_opt) ? EXIT_SUCCESS
                                                   : EXIT_FAILURE;
  }
  const auto shape = module_shape(noise_kernel());
  if (std::getenv("PSYCLES_REPORT_SHADER_SHAPES") != nullptr) {
    std::cout << "Cycles SVM Noise XIR: instructions=" << shape.instructions
              << ", callables=" << shape.callable_definitions
              << ", loops=" << shape.loops << '\n';
  }
  if (shape.instructions > 36000u || shape.callable_definitions != 12u ||
      shape.loops != 20u) {
    std::cerr << "Cycles SVM Noise specialization regression: callables="
              << shape.callable_definitions << ", loops=" << shape.loops
              << ", instructions=" << shape.instructions << '\n';
    return EXIT_FAILURE;
  }

  Context context{argv[0]};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  return test_oracle(device, stream, backend) &&
                 test_specialized_shapes(device, stream, backend, shape) &&
                 test_clamp_and_output_validity(device, stream, backend) &&
                 test_interpreter_dispatch(device, stream, backend)
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
