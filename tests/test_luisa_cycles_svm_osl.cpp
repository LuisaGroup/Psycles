#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/osl/script.h>
#include <psycles/render/spectra/cache.h>
#include <psycles/render/spectra/spectrum.h>
#include <psycles/compiler/svm/compiler.h>
#include <psycles/compiler/svm/scene.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/scene/shader_graph.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/compiler/translator.h>

#include "luisa_cycles_svm_test_kernel_globals.h"
#include "../src/render/world/bsdf_tables.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
namespace compiler = psycles::compiler;
namespace compiler_svm = psycles::compiler::svm;
namespace scene = psycles::scene;
namespace shaders = psycles::render::shaders;
namespace closure = psycles::render::shaders::closure;

void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error{std::string{message}};
  }
}

[[nodiscard]] bool near_f(float a, float b, float eps = 1.0e-4f) noexcept {
  return std::abs(a - b) <= eps;
}

[[nodiscard]] bool near_f3(luisa::float3 a, luisa::float3 b,
                           float eps = 1.0e-4f) noexcept {
  return near_f(a.x, b.x, eps) && near_f(a.y, b.y, eps) &&
         near_f(a.z, b.z, eps);
}

[[nodiscard]] compiler_svm::CompiledShaderTable compile_graph(
    const scene::ShaderGraph &graph, bool enable_derivatives = false, bool background = false) {
  const compiler::ShaderCompiler frontend{
      compiler::make_core_node_registry()};
  const auto compiled = frontend.compile(graph);
  if (!compiled.ok()) {
    std::string msg = "ShaderGraph validation failed:";
    for (const auto &d : compiled.diagnostics) {
      msg += " ";
      msg += d.message;
    }
    throw std::runtime_error{std::move(msg)};
  }
  const std::array units{
      compiler_svm::ShaderTableCompileUnit{
          .shader_index = 0u,
          .shader = compiled.program.get(),
          .context =
              {.background = background,
               .displacement_method = scene::DisplacementMethod::bump,
               .enable_texture_derivatives = enable_derivatives},
          .kernel = {.name = "osl_unit_shader"},
      },
  };
  auto result = compiler_svm::compile_shader_table(units);
  require(result.table.valid, result.table.diagnostic);
  return result;
}

scene::NodeId add_osl_node(scene::ShaderGraph &graph,
                              std::string_view name, std::string_view oso,
                              std::string_view input_types,
                              std::string_view output_types,
                              bool has_closure_output = false) {
  const auto node =
      graph.add_node(compiler::node_type::osl_script, std::string{name});
  require(graph.set_property(node, "ScriptName",
                             scene::SocketValue::string(std::string{name})) &&
              graph.set_property(
                  node, "Bytecode",
                  scene::SocketValue::string(std::string{oso})) &&
              graph.set_property(
                  node, "InputTypes",
                  scene::SocketValue::string(std::string{input_types})) &&
              graph.set_property(
                  node, "OutputTypes",
                  scene::SocketValue::string(std::string{output_types})) &&
              graph.set_property(
                  node, "HasClosureOutput",
                  scene::SocketValue::boolean(has_closure_output)),
          "failed to configure osl.script node");
  return node;
}

[[nodiscard]] shaders::ShaderData make_test_shader_data(
    Expr<luisa::float3> P, Expr<luisa::float3> N, Expr<luisa::float3> wi,
    Expr<std::uint32_t> shader_flag, Expr<std::uint32_t> object_id,
    Expr<float> u, Expr<float> v, Expr<float> du_dx, Expr<float> du_dy,
    Expr<float> dv_dx, Expr<float> dv_dy, Expr<luisa::float3> dPdu,
    Expr<luisa::float3> dPdv, shaders::ClosurePool *pool) noexcept {
  const auto id = make_float4x4(1.0f);
  return {P,
          N,
          N,
          wi,
          shaders::primitive_triangle,
          0u,
          shader_flag,
          0u,
          0u,
          u,
          v,
          object_id,
          0.0f,
          1.0f,
          0.0f,
          0.0f,
          du_dx,
          du_dy,
          dv_dx,
          dv_dy,
          dPdu,
          dPdv,
          id,
          id,
          0u,
          pool};
}

class BsdfTableKernelGlobals final
    : public psycles::test_support::DefaultKernelGlobals {
private:
  Expr<Buffer<float>> _table;

public:
  explicit BsdfTableKernelGlobals(Expr<Buffer<float>> table) noexcept
      : _table{table} {}

  [[nodiscard]] Float
  bsdf_lut_data(Expr<std::uint32_t> index) const noexcept override {
    return _table.read(index);
  }
};

class AttrKernelGlobals final
    : public psycles::test_support::DefaultKernelGlobals {
private:
  Expr<Buffer<compiler_svm::AttributeMap>> _maps;
  Expr<Buffer<luisa::float2>> _float2s;
  Expr<Buffer<compiler_svm::packed_float3>> _float3s;
  Expr<Buffer<luisa::uint3>> _tris;

public:
  AttrKernelGlobals(Expr<Buffer<compiler_svm::AttributeMap>> maps,
                    Expr<Buffer<luisa::float2>> float2s,
                    Expr<Buffer<compiler_svm::packed_float3>> float3s,
                    Expr<Buffer<luisa::uint3>> tris) noexcept
      : _maps{maps}, _float2s{float2s}, _float3s{float3s}, _tris{tris} {}

  [[nodiscard]] shaders::SurfaceAttributeSummary
  surface_attribute_summary() const noexcept override {
    return {.element_mask =
                static_cast<std::uint32_t>(compiler_svm::ATTR_ELEMENT_CORNER |
                                           compiler_svm::ATTR_ELEMENT_VERTEX),
            .type_mask = (1u << compiler_svm::NODE_ATTR_FLOAT2) |
                         (1u << compiler_svm::NODE_ATTR_FLOAT3),
            .has_curves = false,
            .has_points = false,
            .has_undisplaced_normal = false,
            .has_undisplaced_position = false,
            .has_float4 = false};
  }

  [[nodiscard]] UInt
  object_attribute_map_offset(Expr<std::uint32_t>) const noexcept override {
    return 0u;
  }

  [[nodiscard]] Var<compiler_svm::AttributeMap>
  attribute_map(Expr<std::uint32_t> offset) const noexcept override {
    return _maps.read(offset);
  }

  [[nodiscard]] Float2
  attribute_float2(Expr<std::int32_t> offset) const noexcept override {
    return _float2s.read(offset.cast<std::uint32_t>());
  }

  [[nodiscard]] Var<compiler_svm::packed_float3>
  attribute_float3(Expr<std::int32_t> offset) const noexcept override {
    return _float3s.read(offset.cast<std::uint32_t>());
  }

  [[nodiscard]] UInt3
  triangle_vertex_indices(Expr<std::uint32_t> prim) const noexcept override {
    return _tris.read(prim);
  }
};

namespace render = psycles::render;

class ClosureGlobals final : public psycles::test_support::DefaultKernelGlobals {
  const render::SpectrumInstance *_spectrum;

public:
  explicit ClosureGlobals(const render::SpectrumInstance *spectrum) noexcept
      : _spectrum{spectrum} {}

  const render::SpectrumInstance *spectrum() const noexcept override {
    return _spectrum;
  }
  std::optional<Float> object_volume_density(Expr<unsigned> object) const noexcept override {
    return select(2.0f, 1.0f, object == shaders::object_none);
  }
};

std::array<luisa::float4, 2> evaluate_emission(
    Device &device, Stream &stream, compiler::SvmBackendStrategy strategy,
    const scene::ShaderGraph &graph, const render::SpectrumInstance *spectrum = nullptr,
    bool background = false) {
  const auto compiled = compile_graph(graph, false, background);
  const auto usage = compiled.table.usage_for(compiler_svm::SHADER_TYPE_SURFACE);
  auto words_buf = device.create_buffer<std::uint32_t>(compiled.table.words.size());
  auto out_buf = device.create_buffer<luisa::float4>(2u);
  stream << words_buf.copy_from(compiled.table.words.data());

  const auto kernel = device.compile<1u>(
      [&](BufferUInt words, BufferFloat4 out) noexcept {
        const ClosureGlobals kg{spectrum};
        const auto id = make_float4x4(1.0f);
        const shaders::TransformState transforms{id, id, id, id};
        shaders::ClosurePool pool{4u, {.spectral_dim = spectrum ? spectrum->dimension() : 0u}};
        auto sd = make_test_shader_data(
            make_float3(1.25f, -0.5f, 2.0f), make_float3(0.0f, 0.0f, 1.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0u, shaders::object_none, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, make_float3(1.0f, 0.0f, 0.0f),
            make_float3(0.0f, 1.0f, 0.0f), &pool);
        if (spectrum) {
          sd.spectrum = spectrum;
          sd.wavelengths = spectrum->sample_wavelengths(0.375f);
          sd.spectral_emission_background.emplace(spectrum->zero());
        }
        const shaders::PathState path{shaders::path_ray_visibility_camera,
                                         0u};
        const psycles::compiler::SvmTranslationRequest req{
            .kernel_globals = kg,
            .table = compiled.table,
            .words = words,
            .shader_type = compiler_svm::SHADER_TYPE_SURFACE,
            .kernel_features = compiled.kernel_features,
            .node_feature_mask = shaders::kernel_feature_node_mask_surface,
            .node_types_used = usage.node_types_used,
            .transform_state = transforms,
            .shader_data = sd,
            .path_state = path,
            .stack_size = std::max(1u, usage.peak_stack_usage),
            .noise_usage = usage.noise_usage};
        psycles::compiler::translate_svm_nodes_assume_valid(req, strategy);
        out.write(0u, make_float4(sd.closure_emission_background,
                                  pool.count().cast<float>()));
        out.write(1u, spectrum ? sd.spectral_emission_background->vec4() : make_float4(0.0f));
      });

  std::array<luisa::float4, 2> result{};
  stream << kernel(words_buf, out_buf).dispatch(1u)
         << out_buf.copy_to(result.data()) << synchronize();
  return result;
}

void test_dynamic_inputs_init_and_isconnected(
    Device &device, Stream &stream, psycles::compiler::SvmBackendStrategy strategy) {
  static constexpr std::string_view oso = R"oso(
OpenShadingLanguage 1.00
shader test_dyn_init
param	float	in_f	0.0
param	color	in_c	0 0 0
param	float	unlinked_f	1.0
param	point	Pos	0 0 0	%initexpr
oparam	color	out_c	0 0 0
global	point	P
local	int	c_in
local	int	c_un
local	int	c_pos
local	float	r_v
local	float	g_v
local	float	b_v
local	float	tmp0
local	float	tmp1
local	float	pos0
local	float	pos1
const	float	$c10	10.0
const	float	$c100	100.0
const	float	$c1000	1000.0
const	int	$i0	0
const	int	$i1	1
const	int	$i2	2
code Pos
	assign		Pos P
code ___main___
	isconnected	c_in in_f
	isconnected	c_un unlinked_f
	isconnected	c_pos Pos
	mul		r_v in_f unlinked_f
	mul		tmp0 c_in $c10
	add		r_v r_v tmp0
	mul		tmp0 c_un $c100
	add		r_v r_v tmp0
	mul		tmp0 c_pos $c1000
	add		r_v r_v tmp0
	compref		tmp1 in_c $i1
	compref		pos0 Pos $i0
	compref		pos1 Pos $i1
	add		g_v tmp1 pos0
	add		g_v g_v pos1
	compref		b_v Pos $i2
	color		out_c r_v g_v b_v
end
)oso";

  scene::ShaderGraph graph;
  const auto c_f =
      graph.add_node(compiler::node_type::constant_float, "InF");
  const auto c_c =
      graph.add_node(compiler::node_type::constant_color, "InC");
  const auto osl = add_osl_node(graph, "dyn_init", oso,
                                "in_f=float;in_c=color;unlinked_f=float;Pos=point",
                                "out_c=color", false);
  const auto emit = graph.add_node(compiler::node_type::emission, "Emit");
  require(
      graph.set_input(c_f, "Value", scene::SocketValue::floating(3.0f)) &&
          graph.set_input(c_c, "Color",
                          scene::SocketValue::color({0.2f, 0.7f, 0.4f})) &&
          graph.set_input(osl, "unlinked_f",
                          scene::SocketValue::floating(2.5f)) &&
          graph.connect({c_f, "Value"}, osl, "in_f") &&
          graph.connect({c_c, "Color"}, osl, "in_c") &&
          graph.connect({osl, "out_c"}, emit, "Color") &&
          graph.set_input(emit, "Strength",
                          scene::SocketValue::floating(1.0f)),
      "failed to wire dyn_init graph");
  graph.set_root(scene::ShaderDomain::surface,
                 scene::OutputRef{emit, "Closure"});

  const auto host_out = evaluate_emission(device, stream, strategy, graph)[0];
  require(near_f3(host_out.xyz(), luisa::make_float3(17.5f, 1.45f, 2.0f)),
          "dynamic inputs / initexpr / isconnected mismatch");
}

scene::ShaderGraph emission_graph(bool scripted, bool background) {
  scene::ShaderGraph graph;
  const auto native = [&](psycles::Vec3f color) {
    const auto id = graph.add_node(background ? compiler::node_type::background
                                               : compiler::node_type::emission, "Light");
    require(graph.set_input(id, "Color", scene::SocketValue::color(color)) &&
                graph.set_input(id, "Strength", scene::SocketValue::floating(1.f)),
            "failed to set emission coefficients");
    return scene::OutputRef{id, "Closure"};
  };
  scene::OutputRef a;
  if (scripted) {
    const auto name = background ? "background" : "emission";
    const compiler::osl::ScriptNode script{
        .name = "lit",
        .bytecode = std::string{"OpenShadingLanguage 1.00\nshader lit\n"
                    "oparam\tclosure color\tLight\n"
                    "const\tstring\tkind\t\""} + name + "\"\n"
                    "const\tcolor\tvalue\t0.125 0.5 0.75\n"
                    "code ___main___\n"
                    "\tclosure\t\tLight kind\n"
                    "\tmul\t\tLight Light value\nend\n",
        .inputs = {},
        .outputs = {{"Light", scene::SocketType::closure}},
        .strings = {}};
    a = {script.add_to(graph, "OSL light"), "Light"};
  } else {
    a = native({0.125f, 0.5f, 0.75f});
  }
  const auto b = native({0.25f, 0.125f, 0.0625f});
  const auto mix = graph.add_node(compiler::node_type::mix_closure, "Light Mix");
  require(graph.set_input(mix, "Factor", scene::SocketValue::floating(.25f)) &&
              graph.connect(a, mix, "A") && graph.connect(b, mix, "B"),
          "cannot connect light Mix");
  graph.set_root(scene::ShaderDomain::surface, scene::OutputRef{mix, "Closure"});
  return graph;
}

void test_emission(Device &device, Stream &stream, compiler::SvmBackendStrategy strategy) {
  const scene::ShaderColorSpace cs{};
  render::SpectrumCache cache{device, stream, cs};
  const auto hero = render::SpectrumRegistry::instance().create(cache, {.plugin_name = "hero_4"});
  for (const bool background : {false, true}) {
    for (const bool spectral : {false, true}) {
      const auto *spectrum = spectral ? hero.get() : nullptr;
      const auto native = evaluate_emission(device, stream, strategy, emission_graph(false, background),
                                            spectrum, background);
      const auto actual = evaluate_emission(device, stream, strategy, emission_graph(true, background),
                                            spectrum, background);
      const auto label = std::string{background ? "background" : "emission"};
      require(near_f3(native[0].xyz(), {0.15625f, 0.40625f, 0.578125f}, 2.e-6f) &&
                  near_f3(actual[0].xyz(), native[0].xyz(), 2.e-6f) && actual[0].w == 0.f,
              label + " RGB or closure count mismatch");
      for (unsigned i = 0u; i < 4u; ++i) {
        if ((spectral && !(native[1][i] > 0.f)) || !near_f(actual[1][i], native[1][i], 2.e-6f)) {
          throw std::runtime_error{label + " spectral lane " + std::to_string(i) + " OSL " +
                                   std::to_string(actual[1][i]) + " native " + std::to_string(native[1][i])};
        }
      }
    }
  }
}

// Both graphs have the same medium. Keep the outer Mix non-trivial to catch
// missing weights and applying the OSL expression's multiplier twice.
scene::ShaderGraph volume_graph(bool scripted, bool emission_only = false) {
  using scene::SocketValue;
  scene::ShaderGraph graph;
  scene::OutputRef a;
  if (scripted) {
    const compiler::osl::ScriptNode script{
        .name = "medium",
        .bytecode = R"oso(OpenShadingLanguage 1.00
shader medium
oparam	closure color	Volume
local	closure color	s
local	closure color	a
local	closure color	e
const	string	hg	"henyey_greenstein"
const	string	absorb	"absorption"
const	string	emit	"emission"
const	color	sigma_s	0.25 0.125 0.5
const	color	sigma_a	0.125 0.25 0.25
const	color	radiance	0.5 0.25 0.125
const	float	g	-0.375
code ___main___
	closure		s hg g
	mul		s s sigma_s
	closure		a absorb
	mul		a a sigma_a
	closure		e emit
	mul		e e radiance
	add		Volume s a
	add		Volume Volume e
end
)oso",
        .inputs = {},
        .outputs = {{"Volume", scene::SocketType::volume_closure}},
        .strings = {}};
    a = {script.add_to(graph, "OSL medium"), "Volume"};
  } else {
    const auto node = graph.add_node(compiler::node_type::volume_coefficients, "Native");
    require(graph.set_input(node, "ScatterCoefficients", SocketValue::vector({0.25f, 0.125f, 0.5f})) &&
                graph.set_input(node, "AbsorptionCoefficients", SocketValue::vector({0.125f, 0.25f, 0.25f})) &&
                graph.set_input(node, "EmissionCoefficients", SocketValue::vector({0.5f, 0.25f, 0.125f})) &&
                graph.set_input(node, "Anisotropy", SocketValue::floating(-0.375f)),
            "could not configure native HG medium");
    a = {node, "Volume"};
  }
  if (emission_only) {
    graph.set_root(scene::ShaderDomain::volume, a);
    return graph;
  }
  const auto b = graph.add_node(compiler::node_type::volume_coefficients, "Other");
  const auto mix = graph.add_node(compiler::node_type::mix_volume, "Volume Mix");
  require(graph.set_input(b, "ScatterCoefficients", SocketValue::vector({0.0f, 0.0f, 0.0f})) &&
              graph.set_input(b, "AbsorptionCoefficients", SocketValue::vector({0.0625f, 0.125f, 0.25f})) &&
              graph.set_input(b, "EmissionCoefficients", SocketValue::vector({0.125f, 0.25f, 0.375f})) &&
              graph.set_input(mix, "Factor", SocketValue::floating(0.75f)) &&
              graph.connect(a, mix, "A") && graph.connect({b, "Volume"}, mix, "B"),
          "failed to wire volume Mix");
  graph.set_root(scene::ShaderDomain::volume, scene::OutputRef{mix, "Volume"});
  return graph;
}

using VolumeSamples = std::array<luisa::float4, 4u * 7u>;

VolumeSamples evaluate_volume(Device &device, Stream &stream,
                              compiler::SvmBackendStrategy strategy,
                              const scene::ShaderGraph &graph,
                              const render::SpectrumInstance *spectrum,
                              std::uint32_t mask = shaders::kernel_feature_node_mask_volume) {
  const auto compiled = compile_graph(graph);
  require((compiled.kernel_features & shaders::kernel_feature_volume) != 0u,
          "volume feature missing from the compiled graph");
  const auto usage = compiled.table.usage_for(compiler_svm::SHADER_TYPE_VOLUME);
  auto words = device.create_buffer<std::uint32_t>(compiled.table.words.size());
  stream << words.copy_from(compiled.table.words.data());
  VolumeSamples result{};
  auto values = device.create_buffer<luisa::float4>(result.size());
  const auto kernel = device.compile<1u>([&](BufferUInt word_buf, BufferFloat4 out) noexcept {
    // World, scaled object, same object without closure storage, shadow.
    const UInt lane = dispatch_x();
    const auto normal = make_float3(0.0f, 0.0f, 1.0f);
    const auto id = make_float4x4(1.0f);
    const ClosureGlobals kg{spectrum};
    shaders::ClosurePool pool{8u, {.spectral_dim = spectrum ? spectrum->dimension() : 0u}};
    $if(lane == 2u) { pool.set_left(0u); };
    auto sd = make_test_shader_data(
        make_float3(0.0f), normal, normal, shaders::shader_data_is_volume_shader_eval,
        select(1u, shaders::object_none, lane == 0u), 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, make_float3(1.0f, 0.0f, 0.0f), make_float3(0.0f, 1.0f, 0.0f), &pool);
    sd.type = static_cast<unsigned>(compiler_svm::PRIMITIVE_VOLUME);
    sd.prim = shaders::primitive_none;
    sd.flag = shaders::shader_data_is_volume_shader_eval;
    sd.closure_transparent_extinction = make_float3(0.0f);
    sd.closure_emission_background = make_float3(0.0f);
    if (spectrum) {
      sd.spectrum = spectrum;
      sd.wavelengths = spectrum->sample_wavelengths(0.375f);
      sd.spectral_extinction.emplace(spectrum->zero());
      sd.spectral_scatter.emplace(spectrum->zero());
      sd.spectral_emission_background.emplace(spectrum->zero());
    }
    const shaders::TransformState transforms{id, id, id, id};
    const shaders::PathState path{
        select(shaders::path_ray_visibility_camera, shaders::path_ray_visibility_shadow, lane == 3u),
        0u};
    compiler::translate_svm_nodes_assume_valid({
        .kernel_globals = kg,
        .table = compiled.table,
        .words = word_buf,
        .shader_type = compiler_svm::SHADER_TYPE_VOLUME,
        .kernel_features = compiled.kernel_features,
        .node_feature_mask = mask,
        .node_types_used = usage.node_types_used,
        .transform_state = transforms,
        .shader_data = sd,
        .path_state = path,
        .stack_size = std::max(1u, usage.peak_stack_usage),
        .noise_usage = usage.noise_usage}, strategy);

    const UInt offset = lane * 7u;
    out.write(offset, make_float4(sd.closure_transparent_extinction, pool.count().cast<float>()));
    out.write(offset + 1u, make_float4(sd.closure_emission_background,
                                     (sd.flag & (shaders::shader_data_emission |
                                                 shaders::shader_data_extinction |
                                                 shaders::shader_data_scatter)).cast<float>()));
    Float4 first = make_float4(0.0f);
    Float4 tags = make_float4(0.0f);
    $if(pool.count() > 0u) {
      const auto phase = pool.volume_common(0u);
      first = make_float4(phase.weight, 0.0f);
      tags.x = phase.type.cast<float>();
      $if(phase.type == static_cast<unsigned>(compiler_svm::CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID)) {
        first.w = pool.volume_henyey_greenstein_g(0u);
      }
      $elif(phase.type == static_cast<unsigned>(compiler_svm::CLOSURE_VOLUME_DRAINE_ID)) {
        const auto p = pool.volume_draine_parameters(0u);
        tags.y = p.x;
        tags.z = p.y;
      }
      $elif(phase.type == static_cast<unsigned>(compiler_svm::CLOSURE_VOLUME_FOURNIER_FORAND_ID)) {
        tags = make_float4(phase.type.cast<float>(), pool.volume_fournier_forand_coefficients(0u));
      };
    };
    out.write(offset + 2u, first);
    out.write(offset + 3u, tags);
    out.write(offset + 4u, spectrum ? sd.spectral_extinction->vec4() : make_float4(0.0f));
    out.write(offset + 5u, spectrum ? sd.spectral_scatter->vec4() : make_float4(0.0f));
    out.write(offset + 6u, spectrum ? sd.spectral_emission_background->vec4() : make_float4(0.0f));
  });
  stream << kernel(words, values).dispatch(4u)
         << values.copy_to(result.data()) << synchronize();
  return result;
}

void compare_medium(const VolumeSamples &actual, const VolumeSamples &reference,
                    std::string_view label) {
  for (std::size_t i = 0; i < actual.size(); ++i) {
    for (std::size_t c = 0; c < 4; ++c) {
      if (!near_f(actual[i][c], reference[i][c], 2.0e-6f)) {
        throw std::runtime_error{std::string{label} + " OSL volume differs from native row " + std::to_string(i) +
            " channel " + std::to_string(c) + ": " + std::to_string(actual[i][c]) +
            " vs " + std::to_string(reference[i][c])};
      }
    }
  }
}

struct PhaseCase {
  std::string name;
  std::string args;
  std::string native;
  compiler_svm::ClosureType type;
};

scene::ShaderGraph phase_graph(const PhaseCase &phase, bool scripted) {
  using scene::SocketValue;
  scene::ShaderGraph graph;
  const bool vdf = phase.name == "anisotropic_vdf";
  if (scripted) {
    const compiler::osl::ScriptNode script{
        .name = "phase",
        .bytecode = "OpenShadingLanguage 1.00\nshader phase\n"
                    "oparam\tclosure color\tVolume\n"
                    "local\tclosure color\ts\n"
                    "const\tstring\ttag\t\"" + phase.name + "\"\n"
                    "const\tfloat\tg\t-0.375\n"
                    "const\tfloat\talpha\t2.25\n"
                    "const\tfloat\tbackscatter\t0.125\n"
                    "const\tfloat\tior\t1.375\n"
                    "const\tcolor\talbedo\t0.25 0.5 0.75\n"
                    "const\tcolor\textinction\t0.5 0.5 0.5\n"
                    "const\tcolor\tweight\t0.25 0.125 0.5\n"
                    "code ___main___\n"
                    "\tclosure\t\ts tag" + phase.args + "\n"
                    "\tmul\t\tVolume s weight\nend\n",
        .inputs = {},
        .outputs = {{"Volume", scene::SocketType::volume_closure}},
        .strings = {}};
    graph.set_root(scene::ShaderDomain::volume, scene::OutputRef{script.add_to(graph, "OSL phase"), "Volume"});
  } else {
    const auto node = graph.add_node(compiler::node_type::volume_coefficients, "Native phase");
    // A VDF's weight scales extinction. Albedo splits it into scattering
    // and absorption, unlike the unit-albedo phase closures.
    const auto scatter = vdf ? SocketValue::vector({0.03125f, 0.03125f, 0.1875f})
                             : SocketValue::vector({0.25f, 0.125f, 0.5f});
    const auto absorb = vdf ? SocketValue::vector({0.09375f, 0.03125f, 0.0625f})
                            : SocketValue::vector({0.0f, 0.0f, 0.0f});
    require(graph.set_property(node, "Phase", SocketValue::string(phase.native)) &&
                graph.set_input(node, "ScatterCoefficients", scatter) &&
                graph.set_input(node, "AbsorptionCoefficients", absorb) &&
                graph.set_input(node, "Anisotropy", SocketValue::floating(-0.375f)) &&
                graph.set_input(node, "Alpha", SocketValue::floating(2.25f)) &&
                graph.set_input(node, "Backscatter", SocketValue::floating(0.125f)) &&
                graph.set_input(node, "IOR", SocketValue::floating(1.375f)),
            "failed to configure native phase");
    graph.set_root(scene::ShaderDomain::volume, scene::OutputRef{node, "Volume"});
  }
  return graph;
}

void test_phase_closures(Device &device, Stream &stream, compiler::SvmBackendStrategy strategy) {
  using namespace compiler_svm;
  const PhaseCase cases[]{
      {"rayleigh", "", "RAYLEIGH", CLOSURE_VOLUME_RAYLEIGH_ID},
      {"draine", " g alpha", "DRAINE", CLOSURE_VOLUME_DRAINE_ID},
      {"fournier_forand", " backscatter ior", "FOURNIER_FORAND", CLOSURE_VOLUME_FOURNIER_FORAND_ID},
      {"anisotropic_vdf", " albedo extinction g", "HENYEY_GREENSTEIN", CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID}};
  for (const auto &item : cases) {
    const auto actual = evaluate_volume(device, stream, strategy, phase_graph(item, true), nullptr);
    const auto reference = evaluate_volume(device, stream, strategy, phase_graph(item, false), nullptr);
    compare_medium(actual, reference, item.name);
    require(actual[0].w == 1.0f && actual[3].x == static_cast<float>(item.type),
            "incorrect phase type or count");
    if (item.type == CLOSURE_VOLUME_DRAINE_ID) {
      require(actual[3].y == -0.375f && actual[3].z == 2.25f, "incorrect Draine g or alpha");
    } else if (item.type == CLOSURE_VOLUME_FOURNIER_FORAND_ID) {
      require(actual[3].y == 1.375f && actual[3].z < 0.0f, "incorrect Fournier-Forand parameters");
    } else if (item.type == CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID) {
      require(actual[2].w == -0.375f &&
                  near_f3(actual[0].xyz(), {0.125f, 0.0625f, 0.25f}, 2.0e-6f) &&
                  near_f3(actual[2].xyz(), {0.03125f, 0.03125f, 0.1875f}, 2.0e-6f),
              "VDF extinction, albedo or anisotropy mismatch");
    }
  }
}

void test_named_volume_outputs(Device &device, Stream &stream, compiler::SvmBackendStrategy strategy) {
  // One numeric factor drives a Mix of two different closure outputs on
  // the same node. Neither the bright emission nor the surface is connected.
  scene::ShaderGraph graph;
  const compiler::osl::ScriptNode script{
      .name = "separate_media",
      .bytecode = R"oso(OpenShadingLanguage 1.00
shader separate_media
oparam	float	Factor	0
oparam	closure color	Fog
oparam	closure color	Absorb
oparam	closure color	Glow
oparam	closure color	Surface
const	float	ratio	0.75
const	float	anisotropy	0.25
const	string	hg	"henyey_greenstein"
const	string	a	"absorption"
const	string	e	"emission"
const	string	t	"transparent"
const	color	sigma_s	0.5 0.25 0.125
const	color	sigma_a	0.125 0.25 0.5
const	color	bright	8 4 2
code ___main___
	assign		Factor ratio
	closure		Fog hg anisotropy
	mul		Fog Fog sigma_s
	closure		Absorb a
	mul		Absorb Absorb sigma_a
	closure		Glow e
	mul		Glow Glow bright
	closure		Surface t
end
)oso",
      .inputs = {},
      .outputs = {{"Factor", scene::SocketType::floating},
                  {"Fog", scene::SocketType::volume_closure},
                  {"Absorb", scene::SocketType::volume_closure},
                  {"Glow", scene::SocketType::closure},
                  {"Surface", scene::SocketType::closure}},
      .strings = {}};
  const auto node = script.add_to(graph, "OSL");
  const auto mix = graph.add_node(compiler::node_type::mix_volume, "Weighted outputs");
  require(graph.connect({node, "Fog"}, mix, "A") &&
              graph.connect({node, "Absorb"}, mix, "B") &&
              graph.connect({node, "Factor"}, mix, "Factor"),
          "cannot connect named OSL outputs");
  graph.set_root(scene::ShaderDomain::volume, scene::OutputRef{mix, "Volume"});

  const auto result = evaluate_volume(device, stream, strategy, graph, nullptr);
  for (unsigned lane = 0; lane < 4u; ++lane) {
    const auto *v = result.data() + lane * 7u;
    const float density = lane == 0u ? 1.f : 2.f;
    const bool stored = lane != 2u;
    require(near_f3(v[0].xyz(), luisa::float3{0.21875f, 0.25f, 0.40625f} * density, 2.e-6f) &&
                v[0].w == (stored ? 1.f : 0.f),
            "each named output needs its own Mix weight");
    require(near_f3(v[1].xyz(), luisa::float3{0.f}, 2.e-6f) &&
                !(static_cast<unsigned>(v[1].w) & shaders::shader_data_emission),
            "unconnected OSL emission reached the volume");
    require(near_f3(v[2].xyz(), luisa::float3{0.125f, 0.0625f, 0.03125f} *
                    (stored ? density : 0.f), 2.e-6f) && v[2].w == (stored ? 0.25f : 0.f),
            "unconnected closure changed phase storage");
  }
}

void test_volume_closures(Device &device, Stream &stream, compiler::SvmBackendStrategy strategy) {
  const scene::ShaderColorSpace cs{};
  render::SpectrumCache cache{device, stream, cs};
  const auto hero = render::SpectrumRegistry::instance().create(cache, {.plugin_name = "hero_4"});
  for (const bool spectral : {false, true}) {
    const auto *spec = spectral ? hero.get() : nullptr;
    const auto actual = evaluate_volume(device, stream, strategy, volume_graph(true), spec);
    const auto reference = evaluate_volume(device, stream, strategy, volume_graph(false), spec);
    compare_medium(actual, reference, "mixed HG");
    for (unsigned lane = 0; lane < 4u; ++lane) {
      const auto *v = actual.data() + lane * 7u;
      const auto density = lane == 0u ? 1.0f : 2.0f;
      const bool retained = lane != 2u;
      const auto flags = shaders::shader_data_extinction |
          (retained ? shaders::shader_data_scatter : 0u) |
          (lane == 3u ? 0u : shaders::shader_data_emission);
      require(near_f3(v[0].xyz(), luisa::float3{0.140625f, 0.1875f, 0.375f} * density) &&
                  v[0].w == (retained ? 1.0f : 0.0f),
              "incorrect volume extinction or phase count");
      require(near_f3(v[1].xyz(), luisa::float3{0.21875f, 0.25f, 0.3125f} *
                      (lane == 3u ? 0.0f : density)) && v[1].w == static_cast<float>(flags),
              "incorrect volume emission or flags");
      require(near_f3(v[2].xyz(), luisa::float3{0.0625f, 0.03125f, 0.125f} *
                      (retained ? density : 0.0f)) &&
                  v[2].w == (retained ? -0.375f : 0.0f) &&
                  v[3].x == (retained ? static_cast<float>(compiler_svm::CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID) : 0.0f),
              "incorrect OSL HG parameters");
      if (spectral) {
        for (unsigned c = 0; c < 4u; ++c) {
          require(v[4][c] > 0.0f && (retained ? v[5][c] > 0.0f : v[5][c] == 0.0f) &&
                      (lane != 3u ? v[6][c] > 0.0f : v[6][c] == 0.0f),
                  "missing or leaked spectral contribution");
        }
      }
    }
  }
  const auto emission = evaluate_volume(device, stream, strategy, volume_graph(true, true),
                                        nullptr, shaders::kernel_feature_node_emission);
  require(emission[0].w == 0.0f && near_f3(emission[0].xyz(), luisa::float3{0.0f}) &&
              near_f3(emission[1].xyz(), {0.5f, 0.25f, 0.125f}) &&
              emission[1].w == static_cast<float>(shaders::shader_data_emission),
          "emission-only OSL evaluation wrote extinction or allocated phases");
}

void test_closures_and_mix_weight(Device &device, Stream &stream,
                                  psycles::compiler::SvmBackendStrategy strategy,
                                  bool mixed) {
  static constexpr std::string_view oso = R"oso(
OpenShadingLanguage 1.00
surface test_closures
param	float	alpha	0.1
oparam	closure color	BSDF
global	normal	N
local	closure color	c_diff
local	closure color	c_spec
local	closure color	c_emit
local	closure color	c_trans
const	string	$s_diff	"diffuse"
const	string	$s_micro	"microfacet"
const	string	$s_ggx	"ggx"
const	string	$s_emit	"emission"
const	string	$s_trans	"transparent"
const	color	$w_diff	0.2 0.3 0.4
const	color	$w_spec	0.5 0.5 0.5
const	color	$w_emit	0.8 0.4 0.2
const	color	$w_trans	0.1 0.2 0.3
const	float	$f_ior	1.5
const	int	$i0	0
code ___main___
	closure		c_diff $s_diff N
	mul		c_diff c_diff $w_diff
	closure		c_spec $s_micro $s_ggx N alpha $f_ior $i0
	mul		c_spec c_spec $w_spec
	closure		c_emit $s_emit
	mul		c_emit c_emit $w_emit
	closure		c_trans $s_trans
	mul		c_trans c_trans $w_trans
	add		BSDF c_diff c_spec
	add		BSDF BSDF c_emit
	add		BSDF BSDF c_trans
end
)oso";

  scene::ShaderGraph graph;
  const auto osl =
      add_osl_node(graph, "closure_node", oso, "alpha=float", "BSDF=closure",
                   true);
  require(graph.set_input(osl, "alpha", scene::SocketValue::floating(0.25f)),
          "failed to set OSL alpha");
  if (!mixed) {
    graph.set_root(scene::ShaderDomain::surface,
                   scene::OutputRef{osl, "BSDF"});
  } else {
    const auto emit2 =
        graph.add_node(compiler::node_type::emission, "SecondEmit");
    const auto mix = graph.add_node(compiler::node_type::mix_closure, "Mix");
    require(graph.set_input(emit2, "Color",
                            scene::SocketValue::color({4.0f, 8.0f, 12.0f})) &&
                graph.set_input(emit2, "Strength",
                                scene::SocketValue::floating(1.0f)) &&
                graph.set_input(mix, "Factor",
                                scene::SocketValue::floating(0.75f)) &&
                graph.connect({osl, "BSDF"}, mix, "A") &&
                graph.connect({emit2, "Closure"}, mix, "B"),
            "failed to wire Mix Shader closure graph");
    graph.set_root(scene::ShaderDomain::surface,
                   scene::OutputRef{mix, "Closure"});
  }

  const auto compiled = compile_graph(graph);
  const auto usage = compiled.table.usage_for(compiler_svm::SHADER_TYPE_SURFACE);
  const auto bsdf_host =
      psycles::render::detail::make_bsdf_lut(
          scene::ShaderColorSpace{});
  auto table_buf = device.create_buffer<float>(bsdf_host.size());
  auto words_buf = device.create_buffer<std::uint32_t>(compiled.table.words.size());
  auto f4_out = device.create_buffer<luisa::float4>(5u);
  auto u4_out = device.create_buffer<luisa::uint4>(2u);
  stream << table_buf.copy_from(bsdf_host.data())
         << words_buf.copy_from(compiled.table.words.data());

  const auto kernel = device.compile<1u>(
      [&](BufferUInt words, BufferFloat table, BufferFloat4 out_f4,
          BufferUInt4 out_u4) noexcept {
        const BsdfTableKernelGlobals kg{table};
        const auto id = make_float4x4(1.0f);
        const shaders::TransformState transforms{id, id, id, id};
        shaders::ClosurePool pool{8u};
        auto sd = make_test_shader_data(
            make_float3(0.0f), make_float3(0.0f, 0.0f, 1.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0u, shaders::object_none, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, make_float3(1.0f, 0.0f, 0.0f),
            make_float3(0.0f, 1.0f, 0.0f), &pool);
        const shaders::PathState path{shaders::path_ray_visibility_camera,
                                         0u};
        const psycles::compiler::SvmTranslationRequest req{
            .kernel_globals = kg,
            .table = compiled.table,
            .words = words,
            .shader_type = compiler_svm::SHADER_TYPE_SURFACE,
            .kernel_features = compiled.kernel_features,
            .node_feature_mask = shaders::kernel_feature_node_mask_surface,
            .node_types_used = usage.node_types_used,
            .transform_state = transforms,
            .shader_data = sd,
            .path_state = path,
            .stack_size = std::max(1u, usage.peak_stack_usage),
            .noise_usage = usage.noise_usage};
        psycles::compiler::translate_svm_nodes_assume_valid(req, strategy);

        const auto c0 = pool.common(0u);
        const auto c1 = pool.common(1u);
        const auto c2 = pool.common(2u);
        const auto m1 = pool.microfacet(1u);
        out_f4.write(0u, make_float4(c0.weight, c0.sample_weight));
        out_f4.write(1u, make_float4(c1.weight, m1.param.alpha_x));
        out_f4.write(2u, make_float4(m1.param.ior, c1.sample_weight, 0.0f, 0.0f));
        out_f4.write(3u, make_float4(c2.weight, c2.sample_weight));
        out_f4.write(4u, make_float4(sd.closure_emission_background,
                                     sd.flag.cast<float>()));
        out_u4.write(0u, make_uint4(pool.count(), c0.type, c1.type, c2.type));
        out_u4.write(1u, make_uint4(m1.param.fresnel_type, sd.flag, 0u, 0u));
      });

  std::array<luisa::float4, 5u> hf4{};
  std::array<luisa::uint4, 2u> hu4{};
  stream << kernel(words_buf, table_buf, f4_out, u4_out).dispatch(1u)
         << f4_out.copy_to(hf4.data()) << u4_out.copy_to(hu4.data())
         << synchronize();

  const float scale = mixed ? 0.25f : 1.0f;
  require(hu4[0].x == 3u, "expected 3 closure entries in ClosurePool");
  require(hu4[0].y == closure::type_diffuse, "slot 0 must be diffuse");
  require(hu4[0].z == closure::type_microfacet_ggx,
          "slot 1 must be microfacet ggx");
  require(hu4[0].w == closure::type_transparent,
          "slot 2 must be transparent");
  require(hu4[1].x ==
              static_cast<std::uint32_t>(shaders::MicrofacetFresnel::dielectric),
          "microfacet must retain dielectric fresnel");

  require(near_f3(hf4[0].xyz(),
                  luisa::make_float3(0.2f, 0.3f, 0.4f) * scale),
          "diffuse closure weight mismatch");
  require(near_f3(hf4[1].xyz(),
                  luisa::make_float3(0.5f, 0.5f, 0.5f) * scale),
          "microfacet closure weight mismatch");
  require(near_f(hf4[1].w, 0.25f), "microfacet alpha mismatch");
  require(near_f(hf4[2].x, 1.5f) && hf4[2].y > 0.0f,
          "microfacet ior or sample_weight invalid");
  require(near_f3(hf4[3].xyz(),
                  luisa::make_float3(0.1f, 0.2f, 0.3f) * scale),
          "transparent closure weight mismatch");
  const luisa::float3 expected_emit =
      mixed ? luisa::make_float3(0.8f, 0.4f, 0.2f) * 0.25f +
                  luisa::make_float3(4.0f, 8.0f, 12.0f) * 0.75f
            : luisa::make_float3(0.8f, 0.4f, 0.2f);
  require(near_f3(hf4[4].xyz(), expected_emit),
          "OSL emission closure background mismatch");
}

void test_transform_backfacing_raytype(
    Device &device, Stream &stream, psycles::compiler::SvmBackendStrategy strategy) {
  static constexpr std::string_view oso = R"oso(
OpenShadingLanguage 1.00
shader test_space_flags
oparam	color	out_c	0 0 0
global	point	P
local	point	tp
local	int	ibf
local	int	ircam
local	int	irshad
local	float	r_v
local	float	g_v
local	float	b_v
local	float	t
const	string	$s_world	"world"
const	string	$s_obj	"object"
const	string	$s_cam	"camera"
const	string	$s_shad	"shadow"
const	float	$c10	10.0
const	float	$c20	20.0
const	float	$c100	100.0
const	int	$i0	0
const	int	$i1	1
const	int	$i2	2
code ___main___
	transform	tp $s_world $s_obj P
	backfacing	ibf
	raytype		ircam $s_cam
	raytype		irshad $s_shad
	compref		r_v tp $i0
	mul		t ibf $c100
	add		r_v r_v t
	compref		g_v tp $i1
	mul		t ircam $c10
	add		g_v g_v t
	compref		b_v tp $i2
	mul		t irshad $c20
	add		b_v b_v t
	color		out_c r_v g_v b_v
end
)oso";

  scene::ShaderGraph graph;
  const auto osl =
      add_osl_node(graph, "space_flags", oso, "", "out_c=color", false);
  const auto emit = graph.add_node(compiler::node_type::emission, "Emit");
  require(graph.connect({osl, "out_c"}, emit, "Color") &&
              graph.set_input(emit, "Strength",
                              scene::SocketValue::floating(1.0f)),
          "failed to wire space_flags graph");
  graph.set_root(scene::ShaderDomain::surface,
                 scene::OutputRef{emit, "Closure"});

  const auto compiled = compile_graph(graph);
  const auto usage = compiled.table.usage_for(compiler_svm::SHADER_TYPE_SURFACE);
  auto words_buf = device.create_buffer<std::uint32_t>(compiled.table.words.size());
  auto out_buf = device.create_buffer<luisa::float4>(2u);
  stream << words_buf.copy_from(compiled.table.words.data());

  const auto kernel = device.compile<1u>(
      [&](BufferUInt words, BufferFloat4 out) noexcept {
        const UInt lane = dispatch_x();
        const psycles::test_support::DefaultKernelGlobals kg;
        const auto o2w = make_float4x4(2.0f, 0.0f, 0.0f, 0.0f,
                                       0.0f, 1.0f, 0.0f, 0.0f,
                                       0.0f, 0.0f, 1.0f, 0.0f,
                                       10.0f, 20.0f, 30.0f, 1.0f);
        const auto w2o = make_float4x4(0.5f, 0.0f, 0.0f, 0.0f,
                                       0.0f, 1.0f, 0.0f, 0.0f,
                                       0.0f, 0.0f, 1.0f, 0.0f,
                                       -5.0f, -20.0f, -30.0f, 1.0f);
        const auto id = make_float4x4(1.0f);
        const shaders::TransformState transforms{id, id, o2w, w2o};
        const Bool is_lane1 = lane == 1u;
        const UInt sd_flag =
            select(0u, shaders::shader_data_backfacing, is_lane1);
        const UInt vis =
            select(shaders::path_ray_visibility_camera,
                   shaders::path_ray_visibility_shadow, is_lane1);
        shaders::ClosurePool pool{4u};
        auto sd = make_test_shader_data(
            make_float3(14.0f, 23.0f, 35.0f), make_float3(0.0f, 0.0f, 1.0f),
            make_float3(0.0f, 0.0f, 1.0f), sd_flag, 0u, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, make_float3(1.0f, 0.0f, 0.0f),
            make_float3(0.0f, 1.0f, 0.0f), &pool);
        const shaders::PathState path{vis, 0u};
        const psycles::compiler::SvmTranslationRequest req{
            .kernel_globals = kg,
            .table = compiled.table,
            .words = words,
            .shader_type = compiler_svm::SHADER_TYPE_SURFACE,
            .kernel_features = compiled.kernel_features,
            .node_feature_mask = shaders::kernel_feature_node_mask_surface,
            .node_types_used = usage.node_types_used,
            .transform_state = transforms,
            .shader_data = sd,
            .path_state = path,
            .stack_size = std::max(1u, usage.peak_stack_usage),
            .noise_usage = usage.noise_usage};
        psycles::compiler::translate_svm_nodes_assume_valid(req, strategy);
        out.write(lane, make_float4(sd.closure_emission_background, 1.0f));
      });

  std::array<luisa::float4, 2u> host_out{};
  stream << kernel(words_buf, out_buf).dispatch(2u)
         << out_buf.copy_to(host_out.data()) << synchronize();
  require(near_f3(host_out[0].xyz(), luisa::make_float3(2.0f, 13.0f, 5.0f)),
          "lane 0 transform/backfacing/raytype mismatch");
  require(near_f3(host_out[1].xyz(), luisa::make_float3(102.0f, 3.0f, 25.0f)),
          "lane 1 transform/backfacing/raytype mismatch");
}

void test_getattribute_uv_and_custom(Device &device, Stream &stream,
                                     psycles::compiler::SvmBackendStrategy strategy) {
  static constexpr std::string_view oso = R"oso(
OpenShadingLanguage 1.00
shader test_attrs
oparam	color	out_c	0 0 0
oparam	float	out_f	0.0
local	point	uv_p
local	color	my_p
local	float	miss_f
local	int	ok_uv
local	int	ok_my
local	int	ok_miss
local	float	u_v
local	float	v_v
local	float	m0
local	float	r_v
local	float	g_v
local	float	b_v
local	float	t
const	string	$s_uv	"geom:uv"
const	string	$s_my	"my_attr"
const	string	$s_miss	"does_not_exist"
const	float	$c10	10.0
const	float	$c100	100.0
const	float	$c77	77.0
const	int	$i0	0
const	int	$i1	1
code ___main___
	assign		miss_f $c77
	getattribute	ok_uv $s_uv uv_p
	getattribute	ok_my $s_my my_p
	getattribute	ok_miss $s_miss miss_f
	compref		u_v uv_p $i0
	compref		v_v uv_p $i1
	compref		m0 my_p $i0
	mul		t ok_uv $c10
	add		r_v u_v t
	mul		t ok_my $c100
	add		g_v m0 t
	assign		b_v v_v
	color		out_c r_v g_v b_v
	mul		t ok_miss $c100
	add		out_f miss_f t
end
)oso";

  scene::ShaderGraph graph;
  const auto osl = add_osl_node(graph, "attrs_node", oso, "",
                                "out_c=color;out_f=float", false);
  const auto emit = graph.add_node(compiler::node_type::emission, "Emit");
  require(graph.connect({osl, "out_c"}, emit, "Color") &&
              graph.connect({osl, "out_f"}, emit, "Strength"),
          "failed to wire attr test graph");
  graph.set_root(scene::ShaderDomain::surface,
                 scene::OutputRef{emit, "Closure"});

  const auto compiled = compile_graph(graph);
  std::uint64_t my_attr_id = 0u;
  bool found_id = false;
  for (const auto &[name, id] : compiled.named_attributes) {
    if (name == "my_attr") {
      my_attr_id = id;
      found_id = true;
      break;
    }
  }
  require(found_id, "compile_shader_table did not register custom 'my_attr'");

  const std::array maps{
      compiler_svm::AttributeMap{
          .id = static_cast<std::uint64_t>(compiler_svm::ATTR_STD_UV),
          .offset = 0,
          .element = static_cast<std::uint16_t>(compiler_svm::ATTR_ELEMENT_CORNER),
          .type = static_cast<std::uint8_t>(compiler_svm::NODE_ATTR_FLOAT2),
          .pad = 0u},
      compiler_svm::AttributeMap{},
      compiler_svm::AttributeMap{
          .id = my_attr_id,
          .offset = 0,
          .element = static_cast<std::uint16_t>(compiler_svm::ATTR_ELEMENT_VERTEX),
          .type = static_cast<std::uint8_t>(compiler_svm::NODE_ATTR_FLOAT3),
          .pad = 0u},
      compiler_svm::AttributeMap{},
      compiler_svm::AttributeMap{
          .id = static_cast<std::uint64_t>(compiler_svm::ATTR_STD_NONE),
          .offset = 0,
          .element = 0u,
          .type = 0u,
          .pad = 0u},
      compiler_svm::AttributeMap{
          .id = static_cast<std::uint64_t>(compiler_svm::ATTR_STD_NONE),
          .offset = 0,
          .element = 0u,
          .type = 0u,
          .pad = 0u},
  };
  const std::array uv_corners{
      luisa::make_float2(0.1f, 0.2f),
      luisa::make_float2(0.5f, 0.2f),
      luisa::make_float2(0.1f, 0.8f),
  };
  const std::array custom_verts{
      compiler_svm::packed_float3{1.0f, 2.0f, 3.0f},
      compiler_svm::packed_float3{3.0f, 2.0f, 5.0f},
      compiler_svm::packed_float3{5.0f, 6.0f, 3.0f},
  };
  const std::array tris{luisa::make_uint3(0u, 1u, 2u)};

  auto map_buf = device.create_buffer<compiler_svm::AttributeMap>(maps.size());
  auto f2_buf = device.create_buffer<luisa::float2>(uv_corners.size());
  auto f3_buf = device.create_buffer<compiler_svm::packed_float3>(custom_verts.size());
  auto tri_buf = device.create_buffer<luisa::uint3>(tris.size());
  auto words_buf = device.create_buffer<std::uint32_t>(compiled.table.words.size());
  auto out_buf = device.create_buffer<luisa::float4>(1u);
  stream << map_buf.copy_from(maps.data()) << f2_buf.copy_from(uv_corners.data())
         << f3_buf.copy_from(custom_verts.data())
         << tri_buf.copy_from(tris.data())
         << words_buf.copy_from(compiled.table.words.data());

  const auto usage = compiled.table.usage_for(compiler_svm::SHADER_TYPE_SURFACE);
  const auto kernel = device.compile<1u>(
      [&](BufferUInt words, BufferVar<compiler_svm::AttributeMap> b_maps,
          BufferFloat2 b_f2, BufferVar<compiler_svm::packed_float3> b_f3,
          BufferVar<luisa::uint3> b_tris, BufferFloat4 out) noexcept {
        const AttrKernelGlobals kg{b_maps, b_f2, b_f3, b_tris};
        const auto id = make_float4x4(1.0f);
        const shaders::TransformState transforms{id, id, id, id};
        shaders::ClosurePool pool{4u};
        auto sd = make_test_shader_data(
            make_float3(0.0f), make_float3(0.0f, 0.0f, 1.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0u, 0u, 0.25f, 0.5f, 0.0f, 0.0f,
            0.0f, 0.0f, make_float3(1.0f, 0.0f, 0.0f),
            make_float3(0.0f, 1.0f, 0.0f), &pool);
        const shaders::PathState path{shaders::path_ray_visibility_camera,
                                         0u};
        const psycles::compiler::SvmTranslationRequest req{
            .kernel_globals = kg,
            .table = compiled.table,
            .words = words,
            .shader_type = compiler_svm::SHADER_TYPE_SURFACE,
            .kernel_features = compiled.kernel_features,
            .node_feature_mask = shaders::kernel_feature_node_mask_surface,
            .node_types_used = usage.node_types_used,
            .transform_state = transforms,
            .shader_data = sd,
            .path_state = path,
            .stack_size = std::max(1u, usage.peak_stack_usage),
            .noise_usage = usage.noise_usage};
        psycles::compiler::translate_svm_nodes_assume_valid(req, strategy);
        out.write(0u, make_float4(sd.closure_emission_background, 0.0f));
      });

  luisa::float4 host_out{};
  stream << kernel(words_buf, map_buf, f2_buf, f3_buf, tri_buf, out_buf)
                .dispatch(1u)
         << out_buf.copy_to(&host_out) << synchronize();
  // uv = (0.2, 0.5), my_attr.x = 3.5, out_f = 77.0 (miss unchanged, ok_miss = 0)
  // out_c * 77.0 = (10.2 * 77, 103.5 * 77, 0.5 * 77) = (785.4, 7969.5, 38.5)
  require(near_f3(host_out.xyz(), luisa::make_float3(785.4f, 7969.5f, 38.5f),
                  1.0e-2f),
          "getattribute uv/custom mismatch");
}

void test_derivatives(Device &device, Stream &stream,
                      psycles::compiler::SvmBackendStrategy strategy) {
  static constexpr std::string_view oso = R"oso(
OpenShadingLanguage 1.00
shader test_derivs
param	point	in_p	0 0 0
oparam	color	out_c	0 0 0
global	point	P
local	vector	dp
local	vector	dpy
local	vector	din
local	float	rx
local	float	gy
local	float	bz
const	int	$i0	0
const	int	$i1	1
const	int	$i2	2
code ___main___
	Dx		dp P
	Dy		dpy P
	Dx		din in_p
	compref		rx dp $i0
	compref		gy dpy $i1
	compref		bz din $i2
	color		out_c rx gy bz
end
)oso";

  scene::ShaderGraph graph;
  const auto geom = graph.add_node(compiler::node_type::geometry, "Geom");
  const auto osl =
      add_osl_node(graph, "deriv_node", oso, "in_p=point", "out_c=color", false);
  const auto emit = graph.add_node(compiler::node_type::emission, "Emit");
  require(graph.connect({geom, "Position"}, osl, "in_p") &&
              graph.connect({osl, "out_c"}, emit, "Color") &&
              graph.set_input(emit, "Strength",
                              scene::SocketValue::floating(1.0f)),
          "failed to wire derivative graph");
  graph.set_root(scene::ShaderDomain::surface,
                 scene::OutputRef{emit, "Closure"});

  const auto compiled = compile_graph(graph, true);
  require(!compiled.table.osl_scripts.empty() &&
              !compiled.table.osl_scripts[0].params.empty() &&
              compiled.table.osl_scripts[0].params[0].has_derivatives,
          "OSL Dx propagation failed to request derivatives on upstream input");

  const auto usage = compiled.table.usage_for(compiler_svm::SHADER_TYPE_SURFACE);
  auto words_buf = device.create_buffer<std::uint32_t>(compiled.table.words.size());
  auto out_buf = device.create_buffer<luisa::float4>(1u);
  stream << words_buf.copy_from(compiled.table.words.data());

  const auto kernel = device.compile<1u>(
      [&](BufferUInt words, BufferFloat4 out) noexcept {
        const psycles::test_support::DefaultKernelGlobals kg;
        const auto id = make_float4x4(1.0f);
        const shaders::TransformState transforms{id, id, id, id};
        shaders::ClosurePool pool{4u};
        // dPdx = 0.5*(2,0,1) + 0.25*(0,3,-1) = (1.0, 0.75, 0.25)
        // dPdy = 0.25*(2,0,1) + 0.5*(0,3,-1) = (0.5, 1.5, -0.25)
        auto sd = make_test_shader_data(
            make_float3(1.0f, 2.0f, 3.0f), make_float3(0.0f, 0.0f, 1.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0u, shaders::object_none, 0.0f,
            0.0f, 0.5f, 0.25f, 0.25f, 0.5f, make_float3(2.0f, 0.0f, 1.0f),
            make_float3(0.0f, 3.0f, -1.0f), &pool);
        const shaders::PathState path{shaders::path_ray_visibility_camera,
                                         0u};
        const psycles::compiler::SvmTranslationRequest req{
            .kernel_globals = kg,
            .table = compiled.table,
            .words = words,
            .shader_type = compiler_svm::SHADER_TYPE_SURFACE,
            .kernel_features = compiled.kernel_features,
            .node_feature_mask = shaders::kernel_feature_node_mask_surface,
            .node_types_used = usage.node_types_used,
            .transform_state = transforms,
            .shader_data = sd,
            .path_state = path,
            .stack_size = std::max(1u, usage.peak_stack_usage),
            .noise_usage = usage.noise_usage};
        psycles::compiler::translate_svm_nodes_assume_valid(req, strategy);
        out.write(0u, make_float4(sd.closure_emission_background, 0.0f));
      });

  luisa::float4 host_out{};
  stream << kernel(words_buf, out_buf).dispatch(1u)
         << out_buf.copy_to(&host_out) << synchronize();
  require(near_f3(host_out.xyz(), luisa::make_float3(1.0f, 1.5f, 0.25f)),
          "OSL screen-space derivative mismatch");
}

void test_cycles_i_sign_and_perlin_noise(
    Device &device, Stream &stream, psycles::compiler::SvmBackendStrategy strategy) {
  static constexpr std::string_view valid_oso = R"oso(
OpenShadingLanguage 1.00
shader test_noise_and_i
oparam	color	out_c	0 0 0
oparam	color	out_c2	0 0 0
global	normal	N
global	vector	I
local	float	ndoti
local	float	n1
local	float	n2
local	float	n4
local	color	nc3
local	float	nu3
local	float	c0
local	float	c1
local	float	c2
local	float	g_out
local	float	b_out
const	string	$s_perlin	"perlin"
const	string	$s_uperlin	"uperlin"
const	float	$f1	1.23
const	float	$f2	2.34
const	float	$f4	4.56
const	point	$p3	1.23 2.34 3.45
const	int	$i0	0
const	int	$i1	1
const	int	$i2	2
code ___main___
	dot		ndoti N I
	noise		n1 $s_perlin $f1
	noise		n2 $s_perlin $f1 $f2
	noise		n4 $s_perlin $p3 $f4
	noise		nc3 $s_perlin $p3
	noise		nu3 $s_uperlin $p3
	color		out_c ndoti n1 n2
	compref		c0 nc3 $i0
	compref		c1 nc3 $i1
	compref		c2 nc3 $i2
	add		g_out c1 n4
	add		b_out c2 nu3
	color		out_c2 c0 g_out b_out
end
)oso";

  scene::ShaderGraph graph;
  const auto osl = add_osl_node(graph, "test_noise.osl", valid_oso, "",
                                "out_c=color;out_c2=color", false);
  const auto emit_a = graph.add_node(compiler::node_type::emission, "EmitA");
  const auto emit_b = graph.add_node(compiler::node_type::emission, "EmitB");
  const auto add_c = graph.add_node(compiler::node_type::add_closure, "Add");
  require(graph.connect({osl, "out_c"}, emit_a, "Color") &&
              graph.set_input(emit_a, "Strength",
                              scene::SocketValue::floating(1.0f)) &&
              graph.connect({osl, "out_c2"}, emit_b, "Color") &&
              graph.set_input(emit_b, "Strength",
                              scene::SocketValue::floating(1000.0f)) &&
              graph.connect({emit_a, "Closure"}, add_c, "A") &&
              graph.connect({emit_b, "Closure"}, add_c, "B"),
          "failed to wire dual emission closure");
  graph.set_root(scene::ShaderDomain::surface,
                 scene::OutputRef{add_c, "Closure"});

  const auto compiled = compile_graph(graph);
  const auto usage = compiled.table.usage_for(compiler_svm::SHADER_TYPE_SURFACE);
  auto words_buf = device.create_buffer<std::uint32_t>(compiled.table.words.size());
  auto out_buf = device.create_buffer<luisa::float4>(1u);
  stream << words_buf.copy_from(compiled.table.words.data());

  const auto kernel = device.compile<1u>(
      [&](BufferUInt words, BufferFloat4 out) noexcept {
        const psycles::test_support::DefaultKernelGlobals kg;
        const auto id = make_float4x4(1.0f);
        const shaders::TransformState transforms{id, id, id, id};
        shaders::ClosurePool pool{4u};
        auto sd = make_test_shader_data(
            make_float3(0.0f), make_float3(0.0f, 0.0f, 1.0f),
            make_float3(0.0f, 0.0f, 1.0f), 0u, shaders::object_none, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, make_float3(1.0f, 0.0f, 0.0f),
            make_float3(0.0f, 1.0f, 0.0f), &pool);
        const shaders::PathState path{shaders::path_ray_visibility_camera,
                                         0u};
        const psycles::compiler::SvmTranslationRequest req{
            .kernel_globals = kg,
            .table = compiled.table,
            .words = words,
            .shader_type = compiler_svm::SHADER_TYPE_SURFACE,
            .kernel_features = compiled.kernel_features,
            .node_feature_mask = shaders::kernel_feature_node_mask_surface,
            .node_types_used = usage.node_types_used,
            .transform_state = transforms,
            .shader_data = sd,
            .path_state = path,
            .stack_size = std::max(1u, usage.peak_stack_usage),
            .noise_usage = usage.noise_usage};
        psycles::compiler::translate_svm_nodes_assume_valid(req, strategy);
        out.write(0u, make_float4(sd.closure_emission_background, 0.0f));
      });

  luisa::float4 host_out{};
  stream << kernel(words_buf, out_buf).dispatch(1u)
         << out_buf.copy_to(&host_out) << synchronize();
  const luisa::float3 expected_c1{1.0f, 0.1813715f, -0.1113906f};
  const luisa::float3 expected_c2{
      0.2050007f, -0.0061124f + (-0.1340143f), -0.0285183f + 0.6025003f};
  require(near_f3(host_out.xyz(), expected_c1 + expected_c2 * 1000.0f, 2.0e-2f),
          "OSL I sign or Cycles Perlin noise mismatch");
}

} // namespace

int main(int argc, char **argv) {
  try {
    const auto backend = std::string_view{argc > 1 ? argv[1] : "fallback"};
    Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();

    for (const auto strategy :
         {psycles::compiler::SvmBackendStrategy::direct_jit,
          psycles::compiler::SvmBackendStrategy::bytecode_vm}) {
      const char *sname = strategy == psycles::compiler::SvmBackendStrategy::direct_jit
                              ? "direct_jit"
                              : "bytecode_vm";
      test_dynamic_inputs_init_and_isconnected(device, stream, strategy);
      std::cout << "[" << backend << "/" << sname
                << "] dynamic_inputs_init_and_isconnected passed\n";
      test_closures_and_mix_weight(device, stream, strategy, false);
      test_closures_and_mix_weight(device, stream, strategy, true);
      std::cout << "[" << backend << "/" << sname
                << "] closures_and_mix_weight passed\n";
      test_emission(device, stream, strategy);
      test_volume_closures(device, stream, strategy);
      test_phase_closures(device, stream, strategy);
      test_named_volume_outputs(device, stream, strategy);
      std::cout << "[" << backend << "/" << sname
                << "] volume_closures RGB and hero_4 passed\n";
      test_transform_backfacing_raytype(device, stream, strategy);
      std::cout << "[" << backend << "/" << sname
                << "] transform_backfacing_raytype passed\n";
      test_getattribute_uv_and_custom(device, stream, strategy);
      std::cout << "[" << backend << "/" << sname
                << "] getattribute_uv_and_custom passed\n";
      test_derivatives(device, stream, strategy);
      std::cout << "[" << backend << "/" << sname
                << "] derivatives passed\n";
      test_cycles_i_sign_and_perlin_noise(device, stream, strategy);
      std::cout << "[" << backend << "/" << sname
                << "] cycles_i_sign_and_perlin_noise passed\n";
    }
    return EXIT_SUCCESS;
  } catch (const std::exception &err) {
    std::cerr << "FAIL: " << err.what() << '\n';
    return EXIT_FAILURE;
  }
}
