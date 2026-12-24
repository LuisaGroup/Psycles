#include <psycles/render/shaders/context/shader.h>
#include <psycles/compiler/svm/bytecode.h>

#include "../src/render/shaders/context/evaluation.h"
#include "../src/render/shaders/context/transform.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
using namespace psycles::compiler::svm;
namespace shaders = psycles::render::shaders;
namespace shader_detail = psycles::render::shaders::detail;

constexpr auto input_offset = std::uint32_t{0u};
constexpr auto output_offset = std::uint32_t{16u};
constexpr auto mapping_word_count = static_cast<std::uint32_t>(
    sizeof(SVMNodeMapping) / sizeof(std::uint32_t));
constexpr auto texture_mapping_word_count = static_cast<std::uint32_t>(
    sizeof(SVMNodeTextureMapping) / sizeof(std::uint32_t));
constexpr auto min_max_word_count = static_cast<std::uint32_t>(
    sizeof(SVMNodeMinMax) / sizeof(std::uint32_t));
constexpr auto vector_math_word_count = static_cast<std::uint32_t>(
    sizeof(SVMNodeVectorMath) / sizeof(std::uint32_t));

template<typename T>
void append_payload(std::vector<std::uint32_t> &words,
                    const T &payload) {
  const auto encoded =
      std::bit_cast<std::array<std::uint32_t,
                               sizeof(T) / sizeof(std::uint32_t)>>(payload);
  words.insert(words.end(), encoded.begin(), encoded.end());
}

[[nodiscard]] bool is_near(float actual, float expected,
                        float tolerance = 8.0e-5f) noexcept {
  return std::abs(actual - expected) <= tolerance;
}

[[nodiscard]] bool is_near(luisa::float3 actual, luisa::float3 expected,
                        float tolerance = 8.0e-5f) noexcept {
  return is_near(actual.x, expected.x, tolerance) &&
         is_near(actual.y, expected.y, tolerance) &&
         is_near(actual.z, expected.z, tolerance);
}

[[nodiscard]] auto mapping_kernel() {
  return Kernel1D<Buffer<std::uint32_t>, Buffer<luisa::float3>,
                  Buffer<std::uint32_t>>{
      [](BufferUInt words, BufferFloat3 output,
         BufferUInt cursors) noexcept {
        const UInt index = dispatch_x();
        shader_detail::Stack plain_stack{SVM_STACK_SIZE};
        shader_detail::stack_store_float3(
            plain_stack, input_offset,
            make_float3(0.17f, 0.31f, 0.47f));
        UInt plain_cursor = index * mapping_word_count;
        shader_detail::Cursor plain_words{words, plain_cursor};
        shader_detail::node_mapping(plain_words, plain_stack, false);
        output.write(index * 4u,
                     shader_detail::stack_load_float3(plain_stack,
                                                   output_offset));

        shader_detail::Stack dual_stack{SVM_STACK_SIZE};
        shader_detail::stack_store_dual3(
            dual_stack, input_offset,
            {.val = make_float3(0.17f, 0.31f, 0.47f),
             .dx = make_float3(0.013f, -0.021f, 0.007f),
             .dy = make_float3(-0.017f, 0.009f, 0.023f)});
        UInt dual_cursor = index * mapping_word_count;
        shader_detail::Cursor dual_words{words, dual_cursor};
        shader_detail::node_mapping(dual_words, dual_stack, true);
        output.write(index * 4u + 1u,
                     shader_detail::stack_load_float3(dual_stack,
                                                   output_offset));
        output.write(index * 4u + 2u,
                     shader_detail::stack_load_float3(dual_stack,
                                                   output_offset + 3u));
        output.write(index * 4u + 3u,
                     shader_detail::stack_load_float3(dual_stack,
                                                   output_offset + 6u));
        cursors.write(index * 2u, plain_cursor - index * mapping_word_count);
        cursors.write(index * 2u + 1u,
                      dual_cursor - index * mapping_word_count);
      }};
}

[[nodiscard]] auto texture_mapping_kernel() {
  return Kernel1D<Buffer<std::uint32_t>, Buffer<luisa::float3>,
                  Buffer<std::uint32_t>>{
      [](BufferUInt words, BufferFloat3 output,
         BufferUInt cursors) noexcept {
        shader_detail::Stack stack{SVM_STACK_SIZE};
        shader_detail::stack_store_dual3(
            stack, input_offset,
            {.val = make_float3(0.17f, 0.31f, 0.47f),
             .dx = make_float3(0.013f, -0.021f, 0.007f),
             .dy = make_float3(-0.017f, 0.009f, 0.023f)});
        UInt cursor_offset = 0u;
        shader_detail::Cursor cursor{words, cursor_offset};
        // This probe exercises RGB mapping without a spectral illuminant slot.
        const auto identity = make_float4x4(1.0f);
        const auto zero = make_float3(0.0f);
        const auto normal = make_float3(0.0f, 0.0f, 1.0f);
        const shaders::ShaderData sd{
            zero, normal, normal, normal, shaders::primitive_triangle,
            0u, 0u, 0u, 0u, 0.f, 0.f, shaders::object_none,
            0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
            zero, zero, identity, identity};
        shader_detail::node_texture_mapping(cursor, stack, true, sd);
        output.write(0u, shader_detail::stack_load_float3(stack, output_offset));
        output.write(1u,
                     shader_detail::stack_load_float3(stack, output_offset + 3u));
        output.write(2u,
                     shader_detail::stack_load_float3(stack, output_offset + 6u));
        shader_detail::node_min_max(cursor, stack);
        output.write(3u, shader_detail::stack_load_float3(stack, output_offset));
        output.write(4u,
                     shader_detail::stack_load_float3(stack, output_offset + 3u));
        output.write(5u,
                     shader_detail::stack_load_float3(stack, output_offset + 6u));
        cursors.write(0u, cursor_offset);

        shader_detail::Stack normalize_stack{SVM_STACK_SIZE};
        shader_detail::stack_store_dual3(
            normalize_stack, input_offset,
            {.val = make_float3(3.0f, 4.0f, 0.0f),
             .dx = make_float3(1.0f, 0.0f, 0.0f),
             .dy = make_float3(0.0f, 1.0f, 0.0f)});
        UInt normalize_offset =
            texture_mapping_word_count + min_max_word_count;
        shader_detail::Cursor normalize_cursor{words, normalize_offset};
        shader_detail::node_vector_math(normalize_cursor, normalize_stack, true);
        output.write(6u,
                     shader_detail::stack_load_float3(normalize_stack,
                                                   output_offset));
        output.write(7u,
                     shader_detail::stack_load_float3(normalize_stack,
                                                   output_offset + 3u));
        output.write(8u,
                     shader_detail::stack_load_float3(normalize_stack,
                                                   output_offset + 6u));
        cursors.write(1u, normalize_offset);
      }};
}

[[nodiscard]] bool test_mapping(Device &device, Stream &stream,
                                std::string_view backend) {
  std::vector<std::uint32_t> words;
  for (const auto type : {NODE_MAPPING_TYPE_POINT, NODE_MAPPING_TYPE_TEXTURE,
                          NODE_MAPPING_TYPE_VECTOR,
                          NODE_MAPPING_TYPE_NORMAL}) {
    append_payload(
        words,
        SVMNodeMapping{
            .mapping_type = type,
            .vector = input_float3(
                static_cast<SVMStackOffset>(input_offset)),
            .location = input_float3(0.05f, 0.04f, 0.03f),
            .rotation = input_float3(0.27f, -0.19f, 0.33f),
            .scale = input_float3(1.1f, 0.8f, 1.3f),
            .result_offset = static_cast<SVMStackOffset>(output_offset),
            ._pad = {0u, 0u, 0u}});
  }
  static constexpr std::array expected{
      std::array{luisa::float3{0.0820550483f, 0.131359007f, 0.708542560f},
                 luisa::float3{0.0185518315f, -0.0133260583f, 0.0069127213f},
                 luisa::float3{-0.0225286543f, -0.00881183904f,
                               0.0266524151f}},
      std::array{luisa::float3{0.254997421f, 0.392280840f, 0.247753715f},
                 luisa::float3{0.00610617887f, -0.0270628653f,
                               0.00926753855f},
                 luisa::float3{-0.00780512707f, 0.0252534235f,
                               0.0157107007f}},
      std::array{luisa::float3{0.0320550483f, 0.0913590073f, 0.678542560f},
                 luisa::float3{0.0185518315f, -0.0133260583f, 0.0069127213f},
                 luisa::float3{-0.0225286543f, -0.00881183904f,
                               0.0266524151f}},
      std::array{luisa::float3{-0.0487564127f, 0.513744392f, 0.856556777f},
                 luisa::float3{0.0351446111f, -0.0280165197f, 0.0188041884f},
                 luisa::float3{-0.0347535541f, -0.0147433493f,
                               0.00686452386f}}};

  auto word_buffer = device.create_buffer<std::uint32_t>(words.size());
  auto output_buffer = device.create_buffer<luisa::float3>(16u);
  auto cursor_buffer = device.create_buffer<std::uint32_t>(8u);
  auto shader = device.compile(
      mapping_kernel(),
      ShaderOption{.enable_cache = false, .enable_fast_math = false});
  std::array<luisa::float3, 16u> output{};
  std::array<std::uint32_t, 8u> cursors{};
  stream << word_buffer.copy_from(luisa::span{words})
         << shader(word_buffer, output_buffer, cursor_buffer).dispatch(4u)
         << output_buffer.copy_to(luisa::span{output})
         << cursor_buffer.copy_to(luisa::span{cursors}) << synchronize();
  for (auto type = std::size_t{}; type < expected.size(); ++type) {
    if (!is_near(output[type * 4u], expected[type][0u]) ||
        !is_near(output[type * 4u + 1u], expected[type][0u]) ||
        !is_near(output[type * 4u + 2u], expected[type][1u]) ||
        !is_near(output[type * 4u + 3u], expected[type][2u]) ||
        cursors[type * 2u] != mapping_word_count ||
        cursors[type * 2u + 1u] != mapping_word_count) {
      std::cerr << "Cycles Mapping value/dual/cursor mismatch for type "
                << type << " on " << backend << '\n';
      return false;
    }
  }
  return true;
}

// All components differ, including the translation. The mixed cursor must
// fetch only the three dynamic words and start after the sentinel.
[[nodiscard]] bool test_affine_layout(Device &device, Stream &stream,
                                      std::string_view backend) {
  static constexpr PackedTransform packed{
      {1.f, 2.f, 3.f, 4.f}, {5.f, 6.f, 7.f, 8.f}, {9.f, 10.f, 11.f, 12.f}};
  static constexpr auto rows =
      std::bit_cast<std::array<std::uint32_t, 12u>>(packed);
  static constexpr auto mask = (1ull << 1u) | (1ull << 6u) | (1ull << 11u);
  std::array<std::uint32_t, 13u> payload{0xffffffffu};
  for (auto i = 1u; i < payload.size(); ++i) {
    payload[i] = std::bit_cast<std::uint32_t>(100.f + static_cast<float>(i));
  }
  const auto kernel =
      Kernel1D<Buffer<PackedTransform>, Buffer<std::uint32_t>, Buffer<luisa::float4>>{
          [](BufferVar<PackedTransform> objects, BufferUInt words, BufferFloat4 out) noexcept {
            const auto emit = [&](unsigned base, Expr<luisa::float4x4> m) noexcept {
              for (auto column = 0u; column < 4u; ++column) {
                out.write(base + column, m[column]);
              }
            };
            UInt offset = 1u;
            shader_detail::Cursor fixed{words, rows, 1u};
            shader_detail::Cursor dynamic{words, offset};
            shader_detail::Cursor mixed{words, rows, 1u, nullptr, nullptr, nullptr,
                                        std::nullopt, mask};
            emit(0u, shader_detail::unpack_transform(objects.read(0u)));
            emit(4u, shader_detail::packed_transform(fixed));
            emit(8u, shader_detail::packed_transform(dynamic));
            emit(12u, shader_detail::packed_transform(mixed));
            out.write(16u, make_float4(fixed.current_word_offset().cast<float>(),
                                       dynamic.current_word_offset().cast<float>(),
                                       mixed.current_word_offset().cast<float>(), 0.f));
          }};
  auto shader = device.compile(kernel, ShaderOption{.enable_cache = false});
  auto objects = device.create_buffer<PackedTransform>(1u);
  auto words = device.create_buffer<std::uint32_t>(payload.size());
  auto out = device.create_buffer<luisa::float4>(17u);
  std::array<luisa::float4, 17u> actual{};
  stream << objects.copy_from(&packed) << words.copy_from(luisa::span{payload})
         << shader(objects, words, out).dispatch(1u)
         << out.copy_to(luisa::span{actual}) << synchronize();
  for (auto variant = 0u; variant < 4u; ++variant) {
    for (auto column = 0u; column < 4u; ++column) {
      for (auto row = 0u; row < 4u; ++row) {
        const auto index = 4u * row + column;
        const auto dynamic = variant == 2u || (variant == 3u && (mask & (1ull << index)));
        const float expected = row == 3u ? static_cast<float>(column == 3u) :
            static_cast<float>(index + 1u) + (dynamic ? 100.f : 0.f);
        if (actual[variant * 4u + column][row] != expected) {
          std::cerr << "Affine variant " << variant << " row " << row << " column "
                    << column << " decoded incorrectly on " << backend << '\n';
          return false;
        }
      }
    }
  }
  if (actual[16].x != 13.f || actual[16].y != 13.f || actual[16].z != 13.f) {
    std::cerr << "Affine cursor did not consume exactly twelve words on " << backend << '\n';
    return false;
  }
  return true;
}

[[nodiscard]] bool test_texture_mapping(Device &device, Stream &stream,
                                        std::string_view backend) {
  std::vector<std::uint32_t> words;
  append_payload(
      words,
      SVMNodeTextureMapping{
          .vec_offset = static_cast<SVMStackOffset>(input_offset),
          .out_offset = static_cast<SVMStackOffset>(output_offset),
          ._pad = {0u, 0u},
          .tfm = {.x = {std::bit_cast<float>(0x3f1c1575u),
                        std::bit_cast<float>(0xbe916e85u),
                        std::bit_cast<float>(0x3d5d8cb2u),
                        std::bit_cast<float>(0x3e051eb8u)},
                  .y = {std::bit_cast<float>(0x3e122f18u),
                        std::bit_cast<float>(0x3f8f1488u),
                        std::bit_cast<float>(0x3e1d1728u),
                        std::bit_cast<float>(0xbe570a3du)},
                  .z = {std::bit_cast<float>(0x3d8da3eeu),
                        std::bit_cast<float>(0x3e49780bu),
                        std::bit_cast<float>(0xbf4b22bbu),
                        std::bit_cast<float>(0x3ebd70a4u)}}});
  append_payload(words,
                 SVMNodeMinMax{.vec_offset =
                                   static_cast<SVMStackOffset>(output_offset),
                               .out_offset =
                                   static_cast<SVMStackOffset>(output_offset),
                               ._pad = {0u, 0u},
                               .mn = {-0.1f, 0.2f, 0.0f},
                               .mx = {0.15f, 0.23f, 0.08f}});
  append_payload(
      words,
      SVMNodeVectorMath{
          .math_type = NODE_VECTOR_MATH_NORMALIZE,
          .a = input_float3(static_cast<SVMStackOffset>(input_offset)),
          .b = {},
          .c = {},
          .param1 = {},
          .value_offset = SVM_STACK_INVALID,
          .vector_offset = static_cast<SVMStackOffset>(output_offset),
          ._pad = {0u, 0u}});

  auto word_buffer = device.create_buffer<std::uint32_t>(words.size());
  auto output_buffer = device.create_buffer<luisa::float3>(9u);
  auto cursor_buffer = device.create_buffer<std::uint32_t>(2u);
  auto shader = device.compile(
      texture_mapping_kernel(),
      ShaderOption{.enable_cache = false, .enable_fast_math = false});
  std::array<luisa::float3, 9u> output{};
  std::array<std::uint32_t, 2u> cursors{};
  stream << word_buffer.copy_from(luisa::span{words})
         << shader(word_buffer, output_buffer, cursor_buffer).dispatch(1u)
         << output_buffer.copy_to(luisa::span{output})
         << cursor_buffer.copy_to(luisa::span{cursors}) << synchronize();
  static constexpr std::array expected{
      luisa::float3{0.171016995f, 0.232893252f, 0.0698044407f},
      luisa::float3{0.0142697289f, -0.0205443838f, -0.0087870934f},
      luisa::float3{-0.011677305f, 0.0111618433f, -0.0176554726f},
      luisa::float3{0.15f, 0.23f, 0.0698044407f},
      luisa::float3{0.0142697289f, -0.0205443838f, -0.0087870934f},
      luisa::float3{-0.011677305f, 0.0111618433f, -0.0176554726f},
      luisa::float3{0.6f, 0.8f, 0.0f},
      luisa::float3{0.128f, -0.096f, 0.0f},
      luisa::float3{-0.096f, 0.072f, 0.0f}};
  for (auto index = std::size_t{}; index < expected.size(); ++index) {
    if (!is_near(output[index], expected[index])) {
      std::cerr << "Cycles TextureMapping result " << index
                << " differs on " << backend << '\n';
      return false;
    }
  }
  const auto mapping_and_minmax_words =
      texture_mapping_word_count + min_max_word_count;
  const auto normalize_end =
      mapping_and_minmax_words + vector_math_word_count;
  if (cursors[0u] != mapping_and_minmax_words ||
      cursors[1u] != normalize_end) {
    std::cerr << "Cycles TextureMapping cursor mismatch on " << backend
              << '\n';
    return false;
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  const auto backend = std::string_view{argc > 1 ? argv[1] : "hip"};
  Context context{argv[0]};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  return test_affine_layout(device, stream, backend) &&
                 test_mapping(device, stream, backend) &&
                 test_texture_mapping(device, stream, backend)
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
