#include <psycles/render/shaders/context/shader.h>

#include "../src/render/shaders/context/evaluation.h"
#include "../src/render/surfaces/microfacet_scattering.h"
#include "../src/render/shaders/closures/principled.h"
#include "../src/render/surfaces/simple_closure.h"
#include "luisa_cycles_svm_test_kernel_globals.h"
#include "../src/render/world/bsdf_tables.h"
#include "psycles_kernel_bench_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
using namespace psycles::compiler::cycles_svm;
namespace device_svm = psycles::luisa_backend::cycles_svm;

/* Complete compact surface image from the unmodified Cycles 5.2.1
 * `principled_svm_oracle` default material. Only the global shader jump was
 * relocated to this compact buffer; the 176-byte typed Principled payload is
 * word-identical to the external dump whose SHA-256 is documented beside the
 * closure trace. */
constexpr std::array<std::uint32_t, 57u> principled_default_words{
    0x00000001u, 0x00000004u, 0x00000037u, 0x00000038u, 0x0000000bu,
    0x00000001u, 0x00000000u, 0x00000002u, 0x0000002bu, 0x000000ffu,
    0x0000001au, 0x3fc00000u, 0x3f000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x3f4ccccdu, 0x3f4ccccdu,
    0x3f4ccccdu, 0x3f800000u, 0x00000000u, 0x0000ff00u, 0x3f800000u,
    0x3f800000u, 0x3f800000u, 0x3f000000u, 0x00000000u, 0x00000000u,
    0x3f800000u, 0x3f800000u, 0x3f800000u, 0x00000000u, 0x3f800000u,
    0x3f800000u, 0x3f800000u, 0x3f000000u, 0x3f800000u, 0x3f800000u,
    0x3f800000u, 0x3cf5c28fu, 0x3fc00000u, 0x00000020u, 0x3f800000u,
    0x3e4ccccdu, 0x3dcccccdu, 0x3ba3d70au, 0x3fb33333u, 0x00000000u,
    0x00000000u, 0x3faa3d71u, 0x00000000u, 0x000000ffu, 0x00000000u,
    0x00000000u, 0x00000000u};

class TableKernelGlobals final
    : public psycles::test_support::DefaultCyclesSvmKernelGlobals {
private:
  const BufferFloat *_table;

public:
  explicit TableKernelGlobals(const BufferFloat &table) noexcept
      : _table{&table} {}

  [[nodiscard]] Float
  cycles_bsdf_data(Expr<std::uint32_t> index) const noexcept override {
    return _table->read(index);
  }
};

[[nodiscard]] device_svm::TransformState identity_transform_state() noexcept {
  const auto identity = make_float4x4(1.0f);
  return {identity, identity, identity, identity};
}

[[nodiscard]] device_svm::ShaderData
make_shader_data(device_svm::ClosurePool *closure) noexcept {
  const auto identity = make_float4x4(1.0f);
  return {make_float3(0.0f),
          make_float3(0.0f, 0.0f, 1.0f),
          make_float3(0.0f, 0.0f, 1.0f),
          make_float3(0.0f, 0.0f, 1.0f),
          device_svm::primitive_triangle,
          0u,
          device_svm::shader_data_use_bump_map_correction,
          0u,
          0u,
          0.25f,
          0.25f,
          0u,
          0.0f,
          1.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          make_float3(1.0f, 0.0f, 0.0f),
          make_float3(0.0f, 1.0f, 0.0f),
          identity,
          identity,
          0u,
          closure};
}

[[nodiscard]] std::array<bool, NODE_NUM> node_types() noexcept {
  std::array<bool, NODE_NUM> result{};
  result[NODE_END] = true;
  result[NODE_SHADER_JUMP] = true;
  result[NODE_GEOMETRY] = true;
  result[NODE_CLOSURE_BSDF] = true;
  return result;
}

[[nodiscard]] auto principled_kernel() {
  const auto used = node_types();
  return Kernel1D<Buffer<std::uint32_t>, Buffer<float>, Buffer<luisa::float4>,
                  Buffer<std::uint32_t>>{[used](BufferUInt words,
                                                BufferFloat table,
                                                BufferFloat4 output,
                                                BufferUInt meta) noexcept {
    const TableKernelGlobals kernel_globals{table};
    device_svm::ClosurePool closures{8u};
    auto shader_data = make_shader_data(&closures);
    const device_svm::PathState path_state{
        device_svm::path_ray_visibility_camera, 0u};
    device_svm::EvaluationResult result;
    device_svm::eval_nodes(kernel_globals, words, SHADER_TYPE_SURFACE, 0u,
                           device_svm::kernel_feature_node_bsdf |
                               device_svm::kernel_feature_node_emission,
                           used, identity_transform_state(), shader_data,
                           path_state, result);

    const auto closure0 = closures.common(0u);
    const auto closure1 = closures.common(1u);
    const auto microfacet = closures.microfacet(0u);
    const auto generalized_schlick = microfacet.load_generalized_schlick();
    output.write(0u, make_float4(closure0.weight, closure0.sample_weight));
    output.write(1u, make_float4(closure0.N, 0.0f));
    output.write(2u, make_float4(closure1.weight, closure1.sample_weight));
    output.write(3u, make_float4(closure1.N, 0.0f));
    output.write(4u, make_float4(microfacet.param.alpha_x,
                                 microfacet.param.alpha_y, microfacet.param.ior,
                                 microfacet.param.energy_scale));
    output.write(5u, make_float4(microfacet.param.T, 0.0f));
    output.write(6u,
                 make_float4(generalized_schlick.thin_film.thickness,
                             generalized_schlick.thin_film.ior,
                             generalized_schlick.exponent, 0.0f));
    output.write(
        7u, make_float4(generalized_schlick.reflection_tint, 0.0f));
    output.write(
        8u, make_float4(generalized_schlick.transmission_tint, 0.0f));
    output.write(9u, make_float4(generalized_schlick.f0, 0.0f));
    output.write(10u, make_float4(generalized_schlick.f90, 0.0f));
    output.write(11u,
                 make_float4(shader_data.closure_transparent_extinction, 0.0f));
    output.write(12u,
                 make_float4(shader_data.closure_emission_background, 0.0f));

    meta.write(0u, closures.count());
    meta.write(1u, closures.left());
    meta.write(2u, shader_data.flag);
    meta.write(3u, result.status);
    meta.write(4u, result.final_offset);
    meta.write(5u, closure0.type);
    meta.write(6u, closure1.type);
    meta.write(7u, microfacet.param.fresnel_type);
  }};
}

[[nodiscard]] bool is_near(float actual, float expected,
                        float tolerance = 4.0e-5f) noexcept {
  return std::isfinite(actual) &&
         std::abs(actual - expected) <=
             tolerance * std::max(1.0f, std::abs(expected));
}

[[nodiscard]] bool is_near(luisa::float3 actual, luisa::float3 expected,
                        float tolerance = 4.0e-5f) noexcept {
  return is_near(actual.x, expected.x, tolerance) &&
         is_near(actual.y, expected.y, tolerance) &&
         is_near(actual.z, expected.z, tolerance);
}

[[nodiscard]] bool run(std::string_view backend, int argc, char **argv) {
  Context context{argv[0]};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  const auto table_values =
      psycles::luisa_backend::detail::make_cycles_bsdf_table_values(
          psycles::contract::ShaderColorSpace{});
  auto table = device.create_buffer<float>(table_values.size());
  auto words =
      device.create_buffer<std::uint32_t>(principled_default_words.size());
  auto output = device.create_buffer<luisa::float4>(13u);
  auto meta = device.create_buffer<std::uint32_t>(8u);
  auto shader = device.compile(
      principled_kernel(),
      ShaderOption{.enable_cache = false, .enable_fast_math = false});

  std::array<luisa::float4, 13u> actual{};
  std::array<std::uint32_t, 8u> actual_meta{};
  stream << table.copy_from(luisa::span{table_values})
         << words.copy_from(principled_default_words.data())
         << shader(words, table, output, meta).dispatch(1u)
         << output.copy_to(actual.data()) << meta.copy_to(actual_meta.data())
         << synchronize();

  const auto zero = luisa::float3{0.0f};
  const auto up = luisa::float3{0.0f, 0.0f, 1.0f};
  auto valid =
      is_near(actual[0].xyz(), luisa::float3{0.9220424294471741f}) &&
      is_near(actual[0].w, 0.03738487884402275f) && is_near(actual[1].xyz(), up) &&
      is_near(actual[2].xyz(), luisa::float3{0.7700921297073364f}) &&
      is_near(actual[2].w, 0.7700921893119812f) && is_near(actual[3].xyz(), up) &&
      is_near(actual[4].x, 0.25f) && is_near(actual[4].y, 0.25f) &&
      is_near(actual[4].z, 1.5f) && actual[4].w > 1.0f &&
      is_near(actual[5].xyz(), zero) &&
      is_near(actual[6].xyz(), luisa::float3{0.0f, 0.0f, -1.5f}) &&
      is_near(actual[7].xyz(), luisa::float3{1.0f}) &&
      is_near(actual[8].xyz(), zero) &&
      is_near(actual[9].xyz(), luisa::float3{0.04f}) &&
      is_near(actual[10].xyz(), luisa::float3{1.0f}) &&
      is_near(actual[11].xyz(), zero) && is_near(actual[12].xyz(), zero) &&
      actual_meta[0] == 2u && actual_meta[1] == 5u &&
      actual_meta[2] == (device_svm::shader_data_use_bump_map_correction |
                         device_svm::shader_data_bsdf |
                         device_svm::shader_data_bsdf_has_eval) &&
      actual_meta[3] ==
          static_cast<std::uint32_t>(device_svm::EvaluationStatus::ended) &&
      actual_meta[4] == 55u &&
      actual_meta[5] ==
          static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID) &&
      actual_meta[6] == static_cast<std::uint32_t>(CLOSURE_BSDF_DIFFUSE_ID) &&
      actual_meta[7] == static_cast<std::uint32_t>(
                            device_svm::MicrofacetFresnel::generalized_schlick);

  if (!valid) {
    std::cerr << "Cycles default Principled closure oracle mismatch on "
              << backend << "\nclosure0=(" << actual[0].x << ", " << actual[0].y
              << ", " << actual[0].z << ", " << actual[0].w << "), closure1=("
              << actual[2].x << ", " << actual[2].y << ", " << actual[2].z
              << ", " << actual[2].w << ")\n"
              << "microfacet=(" << actual[4].x << ", " << actual[4].y << ", "
              << actual[4].z << ", " << actual[4].w << "), meta=("
              << actual_meta[0] << ", " << actual_meta[1] << ", "
              << actual_meta[2] << ", " << actual_meta[3] << ", "
              << actual_meta[4] << ", " << actual_meta[5] << ", "
              << actual_meta[6] << ", " << actual_meta[7] << ")\n";
  }
  static_cast<void>(argc);
  return valid;
}

namespace svm_detail = device_svm::detail;
namespace closure_type = psycles::luisa_backend::cycles_closure;

// Host/JIT reachability facts for the benchmark Principled image: only the
// dynamically linked layers (sheen, coat, metallic, transmission, subsurface)
// plus the static Multi-GGX generalized-Schlick lobe and Lambertian diffuse
// are reachable. Specializing these masks mirrors production DirectJit
// compilation (Cycles' node_feature_mask) and eliminates statically unlinked
// thin-film/anisotropic/hair/toon bodies from the shader.
[[nodiscard]] constexpr psycles::compiler::cycles_svm::ClosureUsage
principled_bench_closure_usage() noexcept {
  using Usage = psycles::compiler::cycles_svm::ClosureUsage;
  Usage usage = Usage::none();
  usage.principled_mask =
      Usage::principled_sheen | Usage::principled_coat |
      Usage::principled_metallic | Usage::principled_transmission |
      Usage::principled_subsurface | Usage::principled_multi_ggx |
      Usage::principled_generalized_specular;
  usage.surface_closure_mask =
      Usage::bit(closure_type::type_diffuse) |
      Usage::bit(closure_type::type_sheen) |
      Usage::bit(closure_type::type_microfacet_ggx) |
      Usage::bit(closure_type::type_microfacet_ggx_refraction) |
      Usage::bit(closure_type::type_thin_glass_transmission) |
      Usage::bit(closure_type::type_microfacet_ggx_glass) |
      Usage::bit(closure_type::type_microfacet_multi_ggx_glass) |
      Usage::bit(closure_type::type_bssrdf_burley) |
      Usage::bit(closure_type::type_bssrdf_random_walk) |
      Usage::bit(closure_type::type_bssrdf_random_walk_legacy) |
      Usage::bit(closure_type::type_bssrdf_random_walk_skin);
  usage.microfacet_fresnel_mask =
      Usage::fresnel_generalized_schlick | Usage::fresnel_dielectric;
  return usage;
}

class BenchPrincipledKernelGlobals final
    : public psycles::test_support::DefaultCyclesSvmKernelGlobals {
private:
  const BufferFloat *_table;

public:
  explicit BenchPrincipledKernelGlobals(const BufferFloat &table) noexcept
      : _table{&table} {}

  [[nodiscard]] Float
  cycles_bsdf_data(Expr<std::uint32_t> index) const noexcept override {
    return _table->read(index);
  }

  [[nodiscard]] psycles::compiler::cycles_svm::ClosureUsage
  closure_usage() const noexcept override {
    return principled_bench_closure_usage();
  }
};

inline constexpr std::uint32_t bench_block_size = 128u;
inline constexpr std::uint32_t bench_default_scale = 1048576u;
inline constexpr std::uint32_t bench_output_stride = 8u;
inline constexpr std::uint32_t bench_meta_stride = 4u;

// SVM stack slots linked to the Principled payload in the DirectJit benchmark
// (kept clear of slots 0..2, which hold the Geometry Normal in the image).
inline constexpr std::uint32_t bench_roughness_slot = 8u;
inline constexpr std::uint32_t bench_sheen_weight_slot = 9u;
inline constexpr std::uint32_t bench_coat_weight_slot = 10u;
inline constexpr std::uint32_t bench_metallic_slot = 11u;
inline constexpr std::uint32_t bench_transmission_weight_slot = 12u;
inline constexpr std::uint32_t bench_subsurface_weight_slot = 13u;
inline constexpr std::uint32_t bench_specular_ior_level_slot = 14u;

[[nodiscard]] auto principled_bench_payload() {
  constexpr std::size_t payload_begin = 10u;
  constexpr std::size_t payload_words =
      sizeof(SVMNodePrincipledBsdfData) / sizeof(std::uint32_t);
  static_assert(payload_begin + payload_words <=
                principled_default_words.size());
  auto words = std::array<std::uint32_t, payload_words>{};
  std::copy_n(principled_default_words.begin() + payload_begin, payload_words,
              words.begin());
  const auto link_input = [](std::uint32_t slot) noexcept {
    return SVM_INPUT_STACK_OFFSET_MASK | slot;
  };
  words[2u] = link_input(bench_roughness_slot);
  words[3u] = link_input(bench_sheen_weight_slot);
  words[4u] = link_input(bench_coat_weight_slot);
  words[5u] = link_input(bench_metallic_slot);
  words[6u] = link_input(bench_transmission_weight_slot);
  words[7u] = link_input(bench_subsurface_weight_slot);
  // Dynamic specular IOR level selects the generalized-Schlick lobe (as in
  // the Bytecode VM oracle) rather than the static pure-dielectric shortcut.
  words[17u] = link_input(bench_specular_ior_level_slot);
  // Normal, tangent, and coat normal default directly to ShaderData::N.
  words[13u] = 0x00ffffffu;
  return words;
}

[[nodiscard]] auto principled_bench_kernel() {
  const auto payload = principled_bench_payload();
  return Kernel1D<Buffer<std::uint32_t>, Buffer<float>, Buffer<luisa::float4>,
                  Buffer<std::uint32_t>, std::uint32_t>{
      [payload](BufferUInt words, BufferFloat table, BufferFloat4 output,
                BufferUInt meta, UInt count) noexcept {
        set_block_size(bench_block_size);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          const BenchPrincipledKernelGlobals kernel_globals{table};
          device_svm::ClosurePool closures{8u};
          auto shader_data = make_shader_data(&closures);
          const Bool is_reference = lane == 0u;
          const Float u = Float(lane % 256u) * (1.0f / 255.0f);
          const Float v = Float((lane / 256u) % 256u) * (1.0f / 255.0f);
          const Float azimuth =
              Float(lane % 1024u) * (6.28318530718f / 1024.0f);
          shader_data.wi = select(
              make_float3(0.0f, 0.0f, 1.0f),
              normalize(make_float3(0.35f * cos(azimuth), 0.35f * sin(azimuth),
                                    0.925f)),
              !is_reference);
          const device_svm::PathState path_state{
              device_svm::path_ray_visibility_camera |
                  device_svm::path_ray_visibility_diffuse |
                  device_svm::path_ray_visibility_glossy |
                  device_svm::path_ray_visibility_transmit,
              0u};

          // Production DirectJit stack: per-lane Principled socket values.
          auto stack = svm_detail::Stack::direct_jit(SVM_STACK_SIZE);
          svm_detail::stack_store_float(
              stack, bench_roughness_slot,
              select(0.5f, 0.04f + 0.92f * u, !is_reference));
          svm_detail::stack_store_float(
              stack, bench_sheen_weight_slot,
              select(0.0f, 0.35f * v, !is_reference));
          svm_detail::stack_store_float(
              stack, bench_coat_weight_slot,
              select(0.0f, 0.50f * u, !is_reference));
          svm_detail::stack_store_float(
              stack, bench_metallic_slot,
              select(0.0f, select(0.0f, v, (lane & 1u) != 0u),
                     !is_reference));
          svm_detail::stack_store_float(
              stack, bench_transmission_weight_slot,
              select(0.0f, select(0.0f, 0.65f * u, (lane & 2u) != 0u),
                     !is_reference));
          svm_detail::stack_store_float(
              stack, bench_subsurface_weight_slot,
              select(0.0f, select(0.0f, 0.45f * v, (lane & 4u) != 0u),
                     !is_reference));
          svm_detail::stack_store_float(
              stack, bench_specular_ior_level_slot,
              select(0.5f, 0.25f + 0.50f * u, !is_reference));

          svm_detail::Cursor cursor{words, payload, 0u};
          const svm_detail::EvaluationTransition transition{nullptr};
          svm_detail::node_principled_bsdf(
              kernel_globals, cursor, stack, 1.0f, 0u, true, true, shader_data,
              path_state, transition);

          // Production DirectJit GGX microfacet + diffuse eval/sample on the
          // retained Principled closures (static slots 0 and 1).
          const Float3 wo = normalize(make_float3(0.2f, 0.4f, 0.8944272f));
          const Float3 random =
              make_float3(0.11f + 0.77f * u, 0.19f + 0.71f * v,
                          0.23f + 0.67f * u);
          Float3 eval_value = make_float3(0.0f);
          Float eval_pdf = 0.0f;
          Float3 sample_value = make_float3(0.0f);
          Float sample_pdf = 0.0f;
          Float3 sample_wo = make_float3(0.0f);
          Float sample_eta = 0.0f;
          UInt sample_label = closure_type::label_none;
          Float sample_weight = 0.0f;

          // Coalesced SoA output: consecutive lanes write consecutive float4
          // slots (128 B per warp store) rather than 128 B-strided AoS records.
          output.write(lane + 0u * count, make_float4(0.0f));
          output.write(lane + 1u * count, make_float4(0.0f));
          output.write(lane + 2u * count, make_float4(0.0f));
          $if(closures.count() > 0u) {
            const auto closure0 = closures.common(0u);
            output.write(lane + 0u * count,
                         make_float4(closure0.weight, closure0.sample_weight));
            $if(closure0.type == closure_type::type_microfacet_ggx) {
              const auto microfacet = closures.microfacet(0u);
              output.write(lane + 2u * count,
                           make_float4(microfacet.param.alpha_x,
                                       microfacet.param.alpha_y,
                                       microfacet.param.ior,
                                       microfacet.param.energy_scale));
              const auto ev = svm_detail::bsdf_microfacet_ggx_eval(
                  kernel_globals, microfacet, shader_data.wi, wo);
              const auto sm = svm_detail::bsdf_microfacet_ggx_sample(
                  kernel_globals, microfacet, shader_data.Ng, shader_data.wi,
                  random);
              eval_value = ev.value;
              eval_pdf = ev.pdf;
              sample_value = sm.value;
              sample_pdf = sm.pdf;
              sample_wo = sm.wo;
              sample_eta = sm.eta;
              sample_label = sm.label;
              sample_weight = closure0.sample_weight;
            };
          };
          $if(closures.count() > 1u) {
            const auto closure1 = closures.common(1u);
            output.write(lane + 1u * count,
                         make_float4(closure1.weight, closure1.sample_weight));
            $if((closure1.type == closure_type::type_diffuse) &
                (sample_label == closure_type::label_none)) {
              const auto ev = svm_detail::bsdf_diffuse_eval(
                  closure1, shader_data.wi, wo);
              const auto sm = svm_detail::bsdf_diffuse_sample(
                  closure1, shader_data.Ng, shader_data.wi, random.xy());
              eval_value = ev.value;
              eval_pdf = ev.pdf;
              sample_value = sm.value;
              sample_pdf = sm.pdf;
              sample_wo = sm.wo;
              sample_eta = sm.eta;
              sample_label = sm.label;
              sample_weight = closure1.sample_weight;
            };
          };
          output.write(lane + 3u * count, make_float4(eval_value, eval_pdf));
          output.write(lane + 4u * count,
                       make_float4(sample_value * sample_weight, sample_pdf));
          output.write(lane + 5u * count, make_float4(sample_wo, sample_eta));
          output.write(lane + 6u * count, make_float4(eval_value, sample_weight));
          output.write(lane + 7u * count,
                       make_float4(sample_value, Float(closures.count())));

          meta.write(lane + 0u * count, closures.count());
          meta.write(lane + 1u * count, closures.left());
          meta.write(lane + 2u * count, sample_label);
          meta.write(lane + 3u * count, closures.closure_type(0u));
        };
      }};
}

[[nodiscard]] bool verify_principled_bench(
    std::string_view backend, std::uint32_t scale,
    const std::vector<luisa::float4> &actual,
    const std::vector<std::uint32_t> &meta) noexcept {
  const auto at = [&](std::uint32_t slot,
                      std::uint32_t lane) -> const luisa::float4 & {
    return actual[static_cast<std::size_t>(slot) * scale + lane];
  };
  const auto meta_at = [&](std::uint32_t slot,
                           std::uint32_t lane) -> std::uint32_t {
    return meta[static_cast<std::size_t>(slot) * scale + lane];
  };
  // Lane 0 replays the exact unmodified Cycles 5.2.1 default Principled probe.
  const auto &ref0 = at(0u, 0u);
  const auto &ref1 = at(1u, 0u);
  const auto &ref2 = at(2u, 0u);
  const auto &ref_eval = at(3u, 0u);
  const auto &ref_sampled = at(4u, 0u);
  const bool reference_ok =
      is_near(ref0.xyz(), luisa::float3{0.9220424294471741f}, 1.0e-4f) &&
      is_near(ref0.w, 0.03738487884402275f, 1.0e-4f) &&
      is_near(ref1.xyz(), luisa::float3{0.7700921297073364f}, 1.0e-4f) &&
      is_near(ref1.w, 0.7700921893119812f, 1.0e-4f) &&
      is_near(ref2.x, 0.25f, 1.0e-4f) && is_near(ref2.y, 0.25f, 1.0e-4f) &&
      is_near(ref2.z, 1.5f, 1.0e-4f) && ref2.w > 1.0f &&
      meta_at(0u, 0u) == 2u && meta_at(1u, 0u) == 5u &&
      meta_at(3u, 0u) == static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID) &&
      ref_eval.w >= 0.0f && ref_sampled.w > 0.0f;
  if (!reference_ok) {
    std::cerr << "Cycles Principled benchmark reference lane mismatch on "
              << backend << ": closure0=(" << ref0.x << ", " << ref0.y << ", "
              << ref0.z << ", " << ref0.w << "), closure1=(" << ref1.x << ", "
              << ref1.y << ", " << ref1.z << ", " << ref1.w << "), microfacet=("
              << ref2.x << ", " << ref2.y << ", " << ref2.z << ", " << ref2.w
              << "), count=" << meta_at(0u, 0u) << ", left=" << meta_at(1u, 0u)
              << ", eval_pdf=" << ref_eval.w
              << ", sample_pdf=" << ref_sampled.w << '\n';
    return false;
  }
  for (std::uint32_t lane = 0u; lane < scale; ++lane) {
    for (std::uint32_t slot = 0u; slot < bench_output_stride; ++slot) {
      const auto &v = at(slot, lane);
      if (!std::isfinite(v.x) || !std::isfinite(v.y) ||
          !std::isfinite(v.z) || !std::isfinite(v.w)) {
        std::cerr << "Non-finite Principled benchmark output at lane " << lane
                  << " slot " << slot << " on " << backend << '\n';
        return false;
      }
    }
    const auto &evaluation = at(3u, lane);
    const auto &sampled = at(4u, lane);
    const auto count = meta_at(0u, lane);
    const auto label = meta_at(2u, lane);
    if (count == 0u || count > 8u || evaluation.w < 0.0f ||
        sampled.w < 0.0f ||
        (label != closure_type::label_none && !(sampled.w > 0.0f))) {
      std::cerr << "Invalid Principled benchmark PDF/count at lane " << lane
                << " on " << backend << ": count=" << count
                << ", eval_pdf=" << evaluation.w
                << ", sample_pdf=" << sampled.w << ", label=" << label << '\n';
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool run_benchmark(
    std::string_view backend, char **argv,
    const psycles_bench::BenchOptions &bench_opt) {
  constexpr std::string_view name = "svm_principled_eval";
  if (!psycles_bench::bench_kernel_selected(bench_opt, name)) {
    const std::vector<psycles_bench::BenchCaseResult> results{};
    psycles_bench::print_bench_summary(results);
    return bench_opt.json_path.empty() ||
           psycles_bench::write_bench_json(
               bench_opt.json_path, backend, "unknown",
               "psycles_luisa_cycles_svm_principled_tests", results);
  }
  const std::uint32_t scale =
      bench_opt.scale != 0u ? bench_opt.scale : bench_default_scale;
  Context context{argv[0]};
  const auto names = context.backend_device_names(backend);
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  const auto table_values =
      psycles::luisa_backend::detail::make_cycles_bsdf_table_values(
          psycles::contract::ShaderColorSpace{});
  auto table = device.create_buffer<float>(table_values.size());
  auto words =
      device.create_buffer<std::uint32_t>(principled_default_words.size());
  auto output = device.create_buffer<luisa::float4>(
      static_cast<std::size_t>(scale) * bench_output_stride);
  auto meta = device.create_buffer<std::uint32_t>(
      static_cast<std::size_t>(scale) * bench_meta_stride);
  auto kernel = principled_bench_kernel();
#if defined(PSYCLES_COST_MODEL_ENABLE)
  kernel.function()->set_name(name);
#endif
  auto shader = psycles_bench::compile_bench_kernel(device, name, kernel);
  if (!shader.compile_ok()) {
    std::cerr << "Failed to compile " << name << " on " << backend << '\n';
    return false;
  }
  stream << table.copy_from(luisa::span{table_values})
         << words.copy_from(principled_default_words.data()) << synchronize();

  const auto dispatch = [&]() noexcept {
    stream << shader(words, table, output, meta, scale).dispatch(scale);
  };
  const auto timing =
      psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch);
  psycles_bench::run_profile_scope(device, stream, bench_opt, name, dispatch);

  std::vector<luisa::float4> actual(
      static_cast<std::size_t>(scale) * bench_output_stride);
  std::vector<std::uint32_t> actual_meta(
      static_cast<std::size_t>(scale) * bench_meta_stride);
  stream << output.copy_to(luisa::span{actual})
         << meta.copy_to(luisa::span{actual_meta}) << synchronize();
  const bool ok = verify_principled_bench(backend, scale, actual, actual_meta);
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
  result.unit = "Mshades/s";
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
        "psycles_luisa_cycles_svm_principled_tests", results);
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
    std::cout << "svm_principled_eval\n";
    return EXIT_SUCCESS;
  }
  const auto backend = std::string_view{argc > 1 ? argv[1] : "fallback"};
  if (bench_opt.enabled) {
    return run_benchmark(backend, argv, bench_opt) ? EXIT_SUCCESS
                                                   : EXIT_FAILURE;
  }
  return run(backend, argc, argv) ? EXIT_SUCCESS : EXIT_FAILURE;
}
