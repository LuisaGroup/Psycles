#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/osl/script.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/compiler/svm/scene.h>

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace scene = psycles::scene;
namespace compiler = psycles::compiler;
namespace osl = compiler::osl;
using scene::SocketType;

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error{std::string{message}};
}

void check_sockets() {
    constexpr std::string_view spec =
        "f=float;i=int;b=bool;u=uint;pair=float2;triple=float3;tint=color;s=spectrum;"
        "v=vector;p=point;n=normal;m=transform;name=string;first=closure;second=volume_closure";
    const auto sockets = scene::parse_dynamic_sockets(spec);
    require(sockets.size() == 15 && scene::encode_dynamic_sockets(sockets) == spec,
            "serialized socket types changed");
    for (const auto &socket : sockets) {
        require(scene::dynamic_socket_type(spec, socket.name) == socket.type,
                "validation disagrees with projection");
    }
    require(sockets[13].type == SocketType::closure &&
            sockets[14].type == SocketType::volume_closure, "closure domain lost");
    require(!scene::dynamic_socket_type("unknown=not_a_type", "unknown") &&
            !scene::dynamic_socket_type("input=float;output=color", "out"),
            "unknown socket accepted");
}

compiler::svm::CompiledShaderTable lower(const scene::ShaderGraph &graph) {
    const compiler::ShaderCompiler frontend{compiler::make_core_node_registry()};
    const auto compiled = frontend.compile(graph);
    require(compiled.ok(), "OSL graph validation failed");
    const std::array units{compiler::svm::ShaderTableCompileUnit{
        .shader_index = 0u, .shader = compiled.program.get(),
        .context = {}, .kernel = {.name = "script_node"}}};
    return compiler::svm::compile_shader_table(units);
}

compiler::svm::CompiledShaderTable compile(const scene::ShaderGraph &graph) {
    auto result = lower(graph);
    require(result.table.valid, result.table.diagnostic);
    return result;
}

void check_numeric_script() {
    scene::ShaderGraph graph;
    const osl::ScriptNode script{
        .name = "typed",
        .bytecode = R"oso(OpenShadingLanguage 1.00
shader typed
param color Tint 0.125 0.25 0.5
param point Pos 0 0 0 %initexpr
param string Label ""
oparam color Out 0 0 0
code ___main___
    assign Out Tint
end
)oso",
        .inputs = {{"Tint", SocketType::color}, {"Pos", SocketType::point}},
        .outputs = {{"Out", SocketType::color}},
        .strings = {{"Label", "a=b\nrow\\two\r"}}};
    const auto node = script.add_to(graph, "Value");
    const auto emit = graph.add_node(compiler::node_type::emission, "Emit");
    require(graph.set_input(node, "Tint", scene::SocketValue::color({0.125f, 0.25f, 0.5f})) &&
            graph.connect({node, "Out"}, emit, "Color"), "numeric script connection failed");
    graph.set_root(scene::ShaderDomain::surface, scene::OutputRef{emit, "Closure"});
    const auto compiled = compile(graph);
    const auto &scripts = compiled.table.osl_scripts;
    require(scripts.size() == 1u && !scripts[0].closure_output &&
            scripts[0].script_name == script.name && scripts[0].oso_bytecode == script.bytecode,
            "numeric script binding changed");
    const auto &params = scripts[0].params;
    require(params.size() == 4u, "lost a numeric or string parameter");
    require(params[0].kind == osl::ParamKind::color && !params[0].is_linked &&
            params[0].default_float3 == std::array{0.125f, 0.25f, 0.5f},
            "literal color changed");
    require(params[1].kind == osl::ParamKind::point && params[1].use_oso_init,
            "default expression lost");
    require(params[2].kind == osl::ParamKind::string &&
            params[2].default_string == script.strings.front().second, "string escape mismatch");
    require(params[3].name == "Out" && params[3].is_output && params[3].is_linked &&
            params[3].stack_offset != compiler::svm::SVM_STACK_INVALID, "output binding lost");
}

void check_script_analysis_lifetime() {
    // The same asset name can be recompiled with an edited body. Only the
    // attribute of this particular graph node belongs to the emitted binding.
    for (const auto *attr : {"Dye", "Mottle", "Dye"}) {
        scene::ShaderGraph graph;
        const osl::ScriptNode script{
            .name = "attribute",
            .bytecode = std::string{R"oso(OpenShadingLanguage 1.00
shader attribute
oparam color Out 0 0 0
temp int found
const string key ")oso"} + attr + R"oso("
code ___main___
    getattribute found key Out
    getattribute found key Out
end
)oso",
            .inputs = {},
            .outputs = {{"Out", SocketType::color}},
            .strings = {}};
        const auto script_id = script.add_to(graph, "Value");
        const auto emit = graph.add_node(compiler::node_type::emission, "Emit");
        require(graph.connect({script_id, "Out"}, emit, "Color"), "attribute link failed");
        graph.set_root(scene::ShaderDomain::surface, scene::OutputRef{emit, "Closure"});
        const auto compiled = compile(graph);
        const auto &bindings = compiled.table.osl_scripts;
        require(bindings.size() == 1u && bindings[0].attributes.size() == 1u &&
                    bindings[0].attributes[0].name == attr,
                "script metadata was duplicated or retained across bytecode edits");
    }
}

void check_closure_builtins() {
    const auto lower_closure = [](std::string_view builtin, scene::ShaderDomain domain) {
        scene::ShaderGraph graph;
        const osl::ScriptNode script{
            .name = "domain_test",
            .bytecode = std::string{R"oso(OpenShadingLanguage 1.00
shader domain_test
oparam closure color Result
const string name ")oso"} + std::string{builtin} + R"oso("
code ___main___
    closure Result name
end
)oso",
            .inputs = {},
            .outputs = {{"Result", SocketType::closure}},
            .strings = {}};
        const auto node = script.add_to(graph, "Script");
        graph.set_root(domain, scene::OutputRef{node, "Result"});
        return lower(graph);
    };
    for (const auto *name : {"absorption", "rayleigh"}) {
        const auto volume = lower_closure(name, scene::ShaderDomain::volume);
        require(volume.table.valid && volume.table.osl_scripts.size() == 1u &&
                    volume.table.osl_scripts.front().closure_output == compiler::svm::SHADER_TYPE_VOLUME,
                "volume script did not reach the volume entry");
        const auto &metadata = volume.shader_metadata.at(0u);
        require(!metadata.has_volume_spatial_varying,
                "a literal phase should use the homogeneous segment sampler");
        const auto slots = std::string_view{name} == "rayleigh" ? 32u : 0u;
        require(metadata.num_closures == slots && metadata.surface_num_closures == 0u,
                "OSL phase capacity was charged to the wrong domain");
        const auto surface = lower_closure(name, scene::ShaderDomain::surface);
        require(!surface.table.valid &&
                    surface.table.diagnostic.find("unsupported OSL surface closure") != std::string::npos &&
                    surface.table.diagnostic.find(name) != std::string::npos,
                "volume-only OSL constructor accepted at a surface root");
    }
    for (const auto *name : {"transparent", "background", "medium_vdf", "unknown_vdf"}) {
        const auto volume = lower_closure(name, scene::ShaderDomain::volume);
        require(!volume.table.valid &&
                    volume.table.diagnostic.find("unsupported OSL volume closure") != std::string::npos &&
                    volume.table.diagnostic.find(name) != std::string::npos,
                "unsupported OSL volume constructor failed without a diagnostic");
    }
}

void check_volume_variation() {
    for (const bool spatial : {false, true}) {
        scene::ShaderGraph graph;
        const osl::ScriptNode script{
            .name = "medium",
            .bytecode = std::string{R"oso(OpenShadingLanguage 1.00
shader medium
oparam closure color Volume
temp closure color scatter
temp closure color absorb
const string hg "henyey_greenstein"
const string a "absorption"
const float g -0.3
)oso"} + (spatial ? "global point P\n" : "const color P 0.25 0.5 0.375\n") + R"oso(code ___main___
    closure scatter hg g
    mul scatter scatter P
    closure absorb a
    add Volume scatter absorb
end
)oso",
            .inputs = {},
            .outputs = {{"Volume", SocketType::volume_closure}},
            .strings = {}};
        const auto node = script.add_to(graph, "Script");
        graph.set_root(scene::ShaderDomain::volume, scene::OutputRef{node, "Volume"});
        const auto result = compile(graph);
        const auto &metadata = result.shader_metadata.at(0u);
        require(metadata.has_volume_spatial_varying == spatial &&
                    metadata.num_closures == 32u && metadata.surface_num_closures == 0u,
                "OSL homogeneous and position-dependent volumes were not distinguished");
    }
}

void check_output_selection() {
    scene::ShaderGraph graph;
    const osl::ScriptNode script{
        .name = "choices",
        .bytecode = R"oso(OpenShadingLanguage 1.00
shader choices
oparam color Tint 0 0 0
oparam closure color Sheet
oparam closure color Fog
oparam closure color Glow
local closure color phase
const string clear "transparent"
const string ray "rayleigh"
const string emit "emission"
const color color_value 0.125 0.25 0.5
code ___main___
    assign Tint color_value
    closure Sheet clear
    closure phase ray
    mul Fog phase color_value
    closure Glow emit
end
)oso",
        .inputs = {},
        .outputs = {{"Tint", SocketType::color}, {"Sheet", SocketType::closure},
                    {"Fog", SocketType::volume_closure}, {"Glow", SocketType::closure}},
        .strings = {}};
    const auto node = script.add_to(graph, "Mixed outputs");
    const auto emission = graph.add_node(compiler::node_type::emission, "Emit");
    require(graph.connect({node, "Tint"}, emission, "Color"), "cannot route numeric output");
    graph.set_root(scene::ShaderDomain::surface, scene::OutputRef{emission, "Closure"});
    const auto numeric = compile(graph);
    require(numeric.table.osl_scripts.size() == 1u && !numeric.table.osl_scripts.front().closure_output &&
                numeric.shader_metadata.at(0u).num_closures == 0u,
            "unused OSL outputs must not allocate or emit closures");

    graph.set_root(scene::ShaderDomain::surface, scene::OutputRef{node, "Sheet"});
    graph.set_root(scene::ShaderDomain::volume, scene::OutputRef{node, "Fog"});
    const auto separate = compile(graph);
    const auto &meta = separate.shader_metadata.at(0u);
    require(meta.num_closures == 33u && meta.surface_num_closures == 1u,
            "surface and volume outputs did not get independent budgets");
    const auto &entries = separate.table.osl_scripts;
    require(entries.size() == 2u, "expected separate OSL entry points");
    for (const auto &entry : entries) {
        const auto name = entry.closure_output == compiler::svm::SHADER_TYPE_SURFACE ? "Sheet" : "Fog";
        require(entry.closure_output && entry.params.size() == 1u &&
                    entry.params.front().kind == osl::ParamKind::closure &&
                    entry.params.front().is_output && entry.params.front().name == name,
                "OSL entry selected another closure socket");
    }

    const auto mix = graph.add_node(compiler::node_type::mix_closure, "Mix");
    require(graph.connect({node, "Sheet"}, mix, "A") && graph.connect({node, "Glow"}, mix, "B") &&
                graph.set_input(mix, "Factor", scene::SocketValue::floating(0.25f)), "cannot mix OSL outputs");
    graph.set_root(scene::ShaderDomain::surface, scene::OutputRef{mix, "Closure"});
    const auto mixed = compile(graph);
    require(mixed.table.osl_scripts.size() == 3u && mixed.shader_metadata.at(0u).num_closures == 33u,
            "independently weighted OSL outputs collapsed into one node");
}

void check_closure_domain(scene::ShaderDomain domain, SocketType type) {
    scene::ShaderGraph graph;
    const osl::ScriptNode script{
        .name = "light",
        .bytecode = R"oso(OpenShadingLanguage 1.00
shader light
oparam closure color Result
const string name "emission"
code ___main___
    closure Result name
end
)oso",
        .inputs = {},
        .outputs = {{"Result", type}},
        .strings = {}};
    const auto node = script.add_to(graph, "Script");
    graph.set_root(domain, scene::OutputRef{node, "Result"});
    const auto compiled = compile(graph);
    const auto &scripts = compiled.table.osl_scripts;
    require(compiled.shader_metadata.at(0u).num_closures == 0u &&
                compiled.shader_metadata.at(0u).surface_num_closures == 0u,
            "OSL emission consumed a closure slot");
    require(scripts.size() == 1u && scripts.front().closure_output ==
                (domain == scene::ShaderDomain::surface ? compiler::svm::SHADER_TYPE_SURFACE
                                                        : compiler::svm::SHADER_TYPE_VOLUME),
            "missing closure binding");
    const auto other = domain == scene::ShaderDomain::surface
                         ? scene::ShaderDomain::volume : scene::ShaderDomain::surface;
    graph.set_root(domain, std::nullopt);
    graph.set_root(other, scene::OutputRef{node, "Result"});
    const compiler::ShaderCompiler frontend{compiler::make_core_node_registry()};
    const auto rerouted = frontend.compile(graph);
    if (type == SocketType::volume_closure) {
        require(!rerouted.ok() && !rerouted.diagnostics.empty() &&
                    rerouted.diagnostics.front().code == scene::GraphDiagnosticCode::invalid_root_type,
                "a volume-only output was accepted as a surface");
    } else {
        // Generic Shader sockets can carry emission on either material root.
        require(rerouted.ok(), "emission lost its legal volume destination");
        const auto volume = compile(graph);
        require(volume.table.osl_scripts.size() == 1u &&
                    volume.table.osl_scripts[0].closure_output == compiler::svm::SHADER_TYPE_VOLUME,
                "generic emission vanished during volume optimization");
        graph.set_root(domain, scene::OutputRef{node, "Result"});
        const auto shared = compile(graph);
        const auto &entries = shared.table.osl_scripts;
        require(entries.size() == 2u && entries[0].closure_output != entries[1].closure_output &&
                    entries[0].closure_output && entries[1].closure_output,
                "shared emission needs separate bindings for each entry");
    }
}

} // namespace

int main() {
    try {
        check_sockets();
        check_numeric_script();
        check_script_analysis_lifetime();
        check_closure_builtins();
        check_volume_variation();
        check_output_selection();
        check_closure_domain(scene::ShaderDomain::surface, SocketType::closure);
        check_closure_domain(scene::ShaderDomain::volume, SocketType::volume_closure);
        std::cout << "OSL graph sockets, defaults, strings and closure domains passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
