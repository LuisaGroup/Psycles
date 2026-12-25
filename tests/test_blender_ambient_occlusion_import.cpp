#include <psycles/bridge/blender/import/scene.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/svm/compiler.h>
#include <psycles/compiler/svm/node_types.h>
#include <psycles/compiler/svm/scene.h>
#include <psycles/compiler/graph/shader_program.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using psycles::adapter::blender::load_blender_scene_bundle;
using psycles::scene::feature_bit;
using psycles::scene::ShaderFeature;

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error{message};
  }
}

class TemporaryDirectory {

private:
  std::filesystem::path _path;

public:
  TemporaryDirectory() {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    _path = std::filesystem::temp_directory_path() /
            ("psycles-ao-import-" + std::to_string(nonce));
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

void write_scene_bundle(const std::filesystem::path &directory, std::string_view normal_socket) {
  const bool link_normal = !normal_socket.empty();
  const auto geometry_output = link_normal ? normal_socket : std::string_view{"Normal"};
  {
    std::ofstream geometry{directory / "geometry.bin", std::ios::binary};
    geometry.write("PSYGEO1\0", 8);
  }
  std::ofstream scene{directory / "scene.json"};
  scene << R"JSON({
  "schema":"psycles.blender-scene.v1",
  "images":[],
  "node_groups":[],
  "materials":[{
    "name":"AO Material",
    "cycles_sync":{"shader_index":3},
    "node_tree":{
      "name":"AO Material",
      "surface_root":{"node":"Emission","socket":"Emission"},
      "volume_root":null,
      "displacement_root":null,
      "links":[
)JSON";
  if (link_normal) {
    scene << R"JSON(        {"from_node":"Geometry","from_socket":")JSON"
          << normal_socket << R"JSON(","to_node":"AO","to_socket":"Normal"},
)JSON";
  }
  scene << R"JSON(        {"from_node":"AO","from_socket":"Color",
         "to_node":"Emission","to_socket":"Color"},
        {"from_node":"AO","from_socket":"AO",
         "to_node":"Emission","to_socket":"Strength"}
      ],
      "nodes":[
        {
          "name":"Geometry","type":"NEW_GEOMETRY","mute":false,
          "internal_links":[],"inputs":[],
          "outputs":[{"identifier":")JSON" << geometry_output
        << R"JSON(","name":")JSON" << geometry_output << R"JSON(",
            "type":"NodeSocketVector","linked":)JSON"
        << (link_normal ? "true" : "false") << R"JSON(,
            "default":[0.0,0.0,0.0]}],
          "properties":{},"special":{}
        },
        {
          "name":"AO","type":"AMBIENT_OCCLUSION","mute":false,
          "internal_links":[],
          "inputs":[
            {"identifier":"Color","name":"Color",
             "type":"NodeSocketColor","linked":false,
             "default":[0.25,0.5,0.75,1.0]},
            {"identifier":"Distance","name":"Distance",
             "type":"NodeSocketFloat","linked":false,"default":0.0},
            {"identifier":"Normal","name":"Normal",
             "type":"NodeSocketVector","linked":)JSON"
        << (link_normal ? "true" : "false") << R"JSON(,
             "default":[0.0,0.0,0.0]}
          ],
          "outputs":[
            {"identifier":"Color","name":"Color",
             "type":"NodeSocketColor","linked":true,
             "default":[0.0,0.0,0.0,1.0]},
            {"identifier":"AO","name":"AO",
             "type":"NodeSocketFloat","linked":true,"default":0.0}
          ],
          "properties":{"samples":273,"inside":true,"only_local":true},
          "special":{}
        },
        {
          "name":"Emission","type":"EMISSION","mute":false,
          "internal_links":[],
          "inputs":[
            {"identifier":"Color","name":"Color",
             "type":"NodeSocketColor","linked":true,
             "default":[1.0,1.0,1.0,1.0]},
            {"identifier":"Strength","name":"Strength",
             "type":"NodeSocketFloat","linked":true,"default":1.0}
          ],
          "outputs":[{"identifier":"Emission","name":"Emission",
            "type":"NodeSocketShader","linked":true}],
          "properties":{},"special":{}
        }
      ]
    }
  }],
  "render":{"width":16,"height":16,"percentage":100,"cycles":{}},
  "camera":{"name":"Camera","type":"PERSP",
    "transform":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],
    "clip_start":0.01,"clip_end":100.0},
  "geometries":[],"curve_geometries":[],"instances":[],"lights":[],
  "world":null,"world_environment":null
})JSON";
}

void test_ambient_occlusion_import(std::string_view normal_socket) {
  TemporaryDirectory temporary;
  write_scene_bundle(temporary.path(), normal_socket);

  const auto imported = load_blender_scene_bundle(temporary.path());
  require(imported.ok(), "Ambient Occlusion scene did not import");
  require(imported.scene->ambient_occlusion_distance == 10.0f,
          "old scene bundles did not retain Cycles' AO-distance default");
  const psycles::scene::MaterialDesc *material = nullptr;
  for (const auto &[id, candidate] : imported.scene->materials) {
    static_cast<void>(id);
    if (candidate.name == "AO Material") {
      material = &candidate;
      break;
    }
  }
  require(material != nullptr, "Ambient Occlusion material is missing");

  const psycles::scene::ShaderNode *ao_node = nullptr;
  auto ao_node_count = 0u;
  auto multiply_node_count = 0u;
  for (const auto &node : material->shader.nodes()) {
    if (node.type == psycles::compiler::node_type::ambient_occlusion) {
      ++ao_node_count;
      ao_node = &node;
    }
    multiply_node_count +=
        node.type == psycles::compiler::node_type::multiply_color;
  }
  require(ao_node_count == 1u && ao_node != nullptr,
          "AO Color and AO outputs did not share one semantic node");
  require(multiply_node_count == 1u,
          "AO Color output did not retain its raw color multiplication");

  const auto property_u64 = [&](const char *name) {
    return std::get<std::uint64_t>(ao_node->properties.at(name).value);
  };
  const auto property_bool = [&](const char *name) {
    return std::get<bool>(ao_node->properties.at(name).value);
  };
  require(property_u64("Samples") == 17u,
          "AO Samples did not preserve Cycles' uint8 SVM narrowing");
  const auto normal = ao_node->inputs.find("Normal");
  require((normal != ao_node->inputs.end() && normal->second.source.has_value()) == !normal_socket.empty(),
          "AO normal connection did not survive Blender import");
  require(property_bool("Inside") &&
              property_bool("OnlyLocal") && property_bool("GlobalRadius"),
          "AO immutable configuration was not preserved");

  psycles::compiler::ShaderCompiler compiler{
      psycles::compiler::make_core_node_registry()};
  const auto shader = compiler.compile(material->shader);
  require(shader.ok(), "Ambient Occlusion graph did not validate");
  require((shader.program->analysis().required_features &
           feature_bit(ShaderFeature::ambient_occlusion)) != 0u,
          "Ambient Occlusion graph lost its traversal capability");

  namespace abi = psycles::compiler::svm;
  const std::array units{
      abi::ShaderTableCompileUnit{.shader_index = 0u,
                                  .shader = shader.program.get()}};
  const auto table = abi::compile_shader_table(units);
  require(table.table.valid, "Ambient Occlusion SVM shader table failed to compile");
  require(table.table.node_types_used[abi::NODE_AMBIENT_OCCLUSION],
          "NODE_AMBIENT_OCCLUSION was not emitted into SVM bytecode");
  require((table.kernel_features & abi::kernel_feature_node_raytrace) != 0u,
          "NODE_AMBIENT_OCCLUSION did not request kernel_feature_node_raytrace");
  const auto &routine =
      table.table.ir.shaders.at(0u).routine_for(abi::SHADER_TYPE_SURFACE);
  // An empty socket receives the graph's default shading normal. A linked
  // True Normal must instead read the geometric normal's actual stack slot.
  const auto expected = normal_socket == "True Normal" ? abi::NODE_GEOM_Ng : abi::NODE_GEOM_N;
  unsigned source_offset = abi::SVM_STACK_INVALID;
  bool found_ao = false;
  for (const auto &op : routine) {
    if (op.is_conditional) continue;
    if (op.instruction.opcode == abi::NODE_GEOMETRY) {
      const auto packed = table.table.words.at(op.instruction.payload_offset);
      if ((packed & 0xffu) == expected) source_offset = (packed >> 24u) & 0xffu;
    }
    if (op.instruction.opcode == abi::NODE_AMBIENT_OCCLUSION) {
      found_ao = true;
      require(op.instruction.payload_word_count == 6u,
              "SVMNodeAmbientOcclusion payload size mismatch");
      const auto word4 = table.table.words.at(op.instruction.payload_offset + 4u);
      const auto flags = word4 & 0xffu;
      const auto samples = (word4 >> 8u) & 0xffu;
      require(flags == (abi::NODE_AO_ONLY_LOCAL | abi::NODE_AO_INSIDE |
                        abi::NODE_AO_GLOBAL_RADIUS),
              "NODE_AMBIENT_OCCLUSION flags mismatch");
      require(samples == 17u, "NODE_AMBIENT_OCCLUSION samples mismatch");
      const auto normal_offset = (word4 >> 16u) & 0xffu;
      require(normal_offset != abi::SVM_STACK_INVALID && normal_offset == source_offset,
              "AO bytecode does not read the expected geometry output");
    }
  }
  require(found_ao, "NODE_AMBIENT_OCCLUSION op missing from surface IR");
}

void write_closure_zone_bundle(const std::filesystem::path &directory) {
  {
    std::ofstream geometry{directory / "geometry.bin", std::ios::binary};
    geometry.write("PSYGEO1\0", 8);
  }
  std::ofstream scene{directory / "scene.json"};
  scene << R"JSON({
  "schema":"psycles.blender-scene.v1",
  "images":[],
  "node_groups":[{
    "name":"EvalClosureGroup",
    "nodes":[
      {
        "name":"Group Input","type":"GROUP_INPUT","mute":false,"internal_links":[],
        "inputs":[],
        "outputs":[{"identifier":"Socket_0","name":"Fn","type":"NodeSocketClosure","linked":true}],
        "properties":{},"special":{}
      },
      {
        "name":"Eval A","type":"NodeEvaluateClosure","mute":false,"internal_links":[],
        "inputs":[
          {"identifier":"Closure","name":"Closure","type":"NodeSocketClosure","linked":true},
          {"identifier":"Item_0","name":"Vector","type":"NodeSocketVector","linked":false,"default":[1.0,0.0,0.0]}
        ],
        "outputs":[
          {"identifier":"Item_0","name":"Color","type":"NodeSocketColor","linked":true,"default":[0.0,0.0,0.0,1.0]}
        ],
        "properties":{},"special":{}
      },
      {
        "name":"Eval B","type":"NodeEvaluateClosure","mute":false,"internal_links":[],
        "inputs":[
          {"identifier":"Closure","name":"Closure","type":"NodeSocketClosure","linked":true},
          {"identifier":"Item_0","name":"Vector","type":"NodeSocketVector","linked":false,"default":[0.0,1.0,0.0]}
        ],
        "outputs":[
          {"identifier":"Item_0","name":"Color","type":"NodeSocketColor","linked":true,"default":[0.0,0.0,0.0,1.0]}
        ],
        "properties":{},"special":{}
      },
      {
        "name":"Sum","type":"VECT_MATH","mute":false,"internal_links":[],
        "inputs":[
          {"identifier":"Vector","name":"Vector","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]},
          {"identifier":"Vector_001","name":"Vector","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}
        ],
        "outputs":[{"identifier":"Vector","name":"Vector","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}],
        "properties":{"operation":"ADD"},"special":{}
      },
      {
        "name":"Group Output","type":"GROUP_OUTPUT","mute":false,"internal_links":[],
        "inputs":[{"identifier":"Socket_1","name":"Out","type":"NodeSocketColor","linked":true,"default":[0.0,0.0,0.0,1.0]}],
        "outputs":[],
        "properties":{"is_active_output":true},"special":{}
      }
    ],
    "links":[
      {"from_node":"Group Input","from_socket":"Socket_0","to_node":"Eval A","to_socket":"Closure"},
      {"from_node":"Group Input","from_socket":"Socket_0","to_node":"Eval B","to_socket":"Closure"},
      {"from_node":"Eval A","from_socket":"Item_0","to_node":"Sum","to_socket":"Vector"},
      {"from_node":"Eval B","from_socket":"Item_0","to_node":"Sum","to_socket":"Vector_001"},
      {"from_node":"Sum","from_socket":"Vector","to_node":"Group Output","to_socket":"Socket_1"}
    ]
  }],
  "materials":[{
    "name":"Closure Zone Material",
    "cycles_sync":{"shader_index":4},
    "node_tree":{
      "name":"Closure Zone Material",
      "surface_root":{"node":"Emission","socket":"Emission"},
      "volume_root":null,
      "displacement_root":null,
      "links":[
        {"from_node":"Closure In","from_socket":"Item_0","to_node":"Offset","to_socket":"Vector"},
        {"from_node":"Offset","from_socket":"Vector","to_node":"Closure Out","to_socket":"Item_0"},
        {"from_node":"Closure Out","from_socket":"Closure","to_node":"EvalGroup","to_socket":"Socket_0"},
        {"from_node":"EvalGroup","from_socket":"Socket_1","to_node":"Emission","to_socket":"Color"}
      ],
      "nodes":[
        {
          "name":"Closure In","type":"NodeClosureInput","mute":false,"internal_links":[],
          "inputs":[],
          "outputs":[{"identifier":"Item_0","name":"Vector","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}],
          "properties":{},"special":{}
        },
        {
          "name":"Offset","type":"VECT_MATH","mute":false,"internal_links":[],
          "inputs":[
            {"identifier":"Vector","name":"Vector","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]},
            {"identifier":"Vector_001","name":"Vector","type":"NodeSocketVector","linked":false,"default":[0.1,0.2,0.3]}
          ],
          "outputs":[{"identifier":"Vector","name":"Vector","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}],
          "properties":{"operation":"ADD"},"special":{}
        },
        {
          "name":"Closure Out","type":"NodeClosureOutput","mute":false,"internal_links":[],
          "inputs":[{"identifier":"Item_0","name":"Color","type":"NodeSocketColor","linked":true,"default":[0.0,0.0,0.0,1.0]}],
          "outputs":[{"identifier":"Closure","name":"Closure","type":"NodeSocketClosure","linked":true}],
          "properties":{},"special":{}
        },
        {
          "name":"EvalGroup","type":"GROUP","node_tree":"EvalClosureGroup","mute":false,"internal_links":[],
          "inputs":[{"identifier":"Socket_0","name":"Fn","type":"NodeSocketClosure","linked":true}],
          "outputs":[{"identifier":"Socket_1","name":"Out","type":"NodeSocketColor","linked":true,"default":[0.0,0.0,0.0,1.0]}],
          "properties":{},"special":{}
        },
        {
          "name":"Emission","type":"EMISSION","mute":false,"internal_links":[],
          "inputs":[
            {"identifier":"Color","name":"Color","type":"NodeSocketColor","linked":true,"default":[1.0,1.0,1.0,1.0]},
            {"identifier":"Strength","name":"Strength","type":"NodeSocketFloat","linked":false,"default":1.0}
          ],
          "outputs":[{"identifier":"Emission","name":"Emission","type":"NodeSocketShader","linked":true}],
          "properties":{},"special":{}
        }
      ]
    }
  }],
  "render":{"width":16,"height":16,"percentage":100,"cycles":{}},
  "camera":{"name":"Camera","type":"PERSP",
    "transform":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],
    "clip_start":0.01,"clip_end":100.0},
  "geometries":[],"curve_geometries":[],"instances":[],"lights":[],
  "world":null,"world_environment":null
})JSON";
}

void test_closure_zone_import() {
  TemporaryDirectory temporary;
  write_closure_zone_bundle(temporary.path());

  const auto imported = load_blender_scene_bundle(temporary.path());
  require(imported.ok(), "Closure Zone scene did not import");
  require(imported.diagnostics.empty(),
          "Closure Zone import emitted unexpected diagnostics");
  const psycles::scene::MaterialDesc *material = nullptr;
  for (const auto &[id, candidate] : imported.scene->materials) {
    static_cast<void>(id);
    if (candidate.name == "Closure Zone Material") {
      material = &candidate;
      break;
    }
  }
  require(material != nullptr, "Closure Zone material is missing");

  std::size_t vec_math_count = 0u;
  for (const auto &node : material->shader.nodes()) {
    if (node.type == psycles::compiler::node_type::vector_math) {
      ++vec_math_count;
    }
  }
  require(vec_math_count == 3u,
          "Expected two lowered closure Offset nodes plus outer Sum node");

  psycles::compiler::ShaderCompiler compiler{
      psycles::compiler::make_core_node_registry()};
  const auto shader = compiler.compile(material->shader);
  require(shader.ok(), "Closure Zone graph did not validate");

  namespace abi = psycles::compiler::svm;
  const std::array units{
      abi::ShaderTableCompileUnit{.shader_index = 0u,
                                  .shader = shader.program.get()}};
  const auto table = abi::compile_shader_table(units);
  require(table.table.valid, "Closure Zone SVM shader table failed to compile");
}

void write_bevel_bundle(const std::filesystem::path &directory) {
  {
    std::ofstream geometry{directory / "geometry.bin", std::ios::binary};
    geometry.write("PSYGEO1\0", 8);
  }
  std::ofstream scene{directory / "scene.json"};
  scene << R"JSON({
  "schema":"psycles.blender-scene.v1",
  "images":[],
  "node_groups":[],
  "materials":[
    {
      "name":"Bevel Unlinked",
      "cycles_sync":{"shader_index":5},
      "node_tree":{
        "name":"Bevel Unlinked",
        "surface_root":{"node":"BSDF","socket":"BSDF"},
        "volume_root":null,
        "displacement_root":null,
        "links":[
          {"from_node":"Bevel","from_socket":"Normal","to_node":"BSDF","to_socket":"Normal"}
        ],
        "nodes":[
          {
            "name":"Bevel","type":"BEVEL","mute":false,"internal_links":[],
            "inputs":[
              {"identifier":"Radius","name":"Radius","type":"NodeSocketFloat","linked":false,"default":0.05},
              {"identifier":"Normal","name":"Normal","type":"NodeSocketVector","linked":false,"default":[0.0,0.0,0.0]}
            ],
            "outputs":[{"identifier":"Normal","name":"Normal","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}],
            "properties":{"samples":0},"special":{}
          },
          {
            "name":"BSDF","type":"BSDF_DIFFUSE","mute":false,"internal_links":[],
            "inputs":[
              {"identifier":"Color","name":"Color","type":"NodeSocketColor","linked":false,"default":[0.8,0.8,0.8,1.0]},
              {"identifier":"Roughness","name":"Roughness","type":"NodeSocketFloat","linked":false,"default":0.0},
              {"identifier":"Normal","name":"Normal","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}
            ],
            "outputs":[{"identifier":"BSDF","name":"BSDF","type":"NodeSocketShader","linked":true}],
            "properties":{},"special":{}
          }
        ]
      }
    },
    {
      "name":"Bevel Linked",
      "cycles_sync":{"shader_index":6},
      "node_tree":{
        "name":"Bevel Linked",
        "surface_root":{"node":"BSDF","socket":"BSDF"},
        "volume_root":null,
        "displacement_root":null,
        "links":[
          {"from_node":"Geometry","from_socket":"Normal","to_node":"Bevel","to_socket":"Normal"},
          {"from_node":"Bevel","from_socket":"Normal","to_node":"BSDF","to_socket":"Normal"}
        ],
        "nodes":[
          {
            "name":"Geometry","type":"NEW_GEOMETRY","mute":false,"internal_links":[],
            "inputs":[],
            "outputs":[{"identifier":"Normal","name":"Normal","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}],
            "properties":{},"special":{}
          },
          {
            "name":"Bevel","type":"BEVEL","mute":false,"internal_links":[],
            "inputs":[
              {"identifier":"Radius","name":"Radius","type":"NodeSocketFloat","linked":false,"default":0.02},
              {"identifier":"Normal","name":"Normal","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}
            ],
            "outputs":[{"identifier":"Normal","name":"Normal","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}],
            "properties":{"samples":200},"special":{}
          },
          {
            "name":"BSDF","type":"BSDF_DIFFUSE","mute":false,"internal_links":[],
            "inputs":[
              {"identifier":"Color","name":"Color","type":"NodeSocketColor","linked":false,"default":[0.8,0.8,0.8,1.0]},
              {"identifier":"Roughness","name":"Roughness","type":"NodeSocketFloat","linked":false,"default":0.0},
              {"identifier":"Normal","name":"Normal","type":"NodeSocketVector","linked":true,"default":[0.0,0.0,0.0]}
            ],
            "outputs":[{"identifier":"BSDF","name":"BSDF","type":"NodeSocketShader","linked":true}],
            "properties":{},"special":{}
          }
        ]
      }
    }
  ],
  "render":{"width":16,"height":16,"percentage":100,"cycles":{}},
  "camera":{"name":"Camera","type":"PERSP",
    "transform":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],
    "clip_start":0.01,"clip_end":100.0},
  "geometries":[],"curve_geometries":[],"instances":[],"lights":[],
  "world":null,"world_environment":null
})JSON";
}

void test_bevel_import() {
  TemporaryDirectory temporary;
  write_bevel_bundle(temporary.path());

  const auto imported = load_blender_scene_bundle(temporary.path());
  require(imported.ok(), "Bevel scene did not import");
  require(imported.diagnostics.empty(),
          "Bevel import emitted unexpected diagnostics");

  const psycles::scene::MaterialDesc *unlinked = nullptr;
  const psycles::scene::MaterialDesc *linked = nullptr;
  for (const auto &[id, candidate] : imported.scene->materials) {
    static_cast<void>(id);
    if (candidate.name == "Bevel Unlinked") {
      unlinked = &candidate;
    } else if (candidate.name == "Bevel Linked") {
      linked = &candidate;
    }
  }
  require(unlinked != nullptr && linked != nullptr,
          "Expected Bevel materials are missing");

  psycles::compiler::ShaderCompiler compiler{
      psycles::compiler::make_core_node_registry()};
  const auto shader_unlinked = compiler.compile(unlinked->shader);
  const auto shader_linked = compiler.compile(linked->shader);
  require(shader_unlinked.ok() && shader_linked.ok(),
          "Bevel shader graphs did not validate");

  namespace abi = psycles::compiler::svm;
  const std::array units{
      abi::ShaderTableCompileUnit{.shader_index = 0u,
                                  .shader = shader_unlinked.program.get()},
      abi::ShaderTableCompileUnit{.shader_index = 1u,
                                  .shader = shader_linked.program.get()}};
  const auto table = abi::compile_shader_table(units);
  require(table.table.valid, "Bevel SVM shader table failed to compile");
  require(table.table.node_types_used[abi::NODE_BEVEL],
          "NODE_BEVEL was not emitted into SVM bytecode");
  require((table.kernel_features & abi::kernel_feature_node_raytrace) != 0u,
          "NODE_BEVEL did not request kernel_feature_node_raytrace");

  const auto check_bevel_op = [&](std::uint32_t shader_index,
                                  std::uint32_t expected_samples,
                                  bool expected_linked) {
    const auto &routine =
        table.table.ir.shaders.at(shader_index).routine_for(abi::SHADER_TYPE_SURFACE);
    bool found = false;
    for (const auto &op : routine) {
      if (!op.is_conditional && op.instruction.opcode == abi::NODE_BEVEL) {
        found = true;
        require(op.instruction.payload_word_count == 2u,
                "SVMNodeBevel payload size mismatch");
        const auto word1 =
            table.table.words.at(op.instruction.payload_offset + 1u);
        const auto num_samples = word1 & 0xffu;
        const auto normal_offset = (word1 >> 8u) & 0xffu;
        const auto out_offset = (word1 >> 16u) & 0xffu;
        require(num_samples == expected_samples,
                "NODE_BEVEL samples clamping mismatch");
        require((normal_offset != abi::SVM_STACK_INVALID) == expected_linked,
                "NODE_BEVEL normal link mismatch");
        require(out_offset != abi::SVM_STACK_INVALID,
                "NODE_BEVEL out_offset must be valid");
      }
    }
    require(found, "NODE_BEVEL op missing from surface IR");
  };

  check_bevel_op(0u, 1u, false);
  check_bevel_op(1u, 128u, true);
}

} // namespace

int main() {
  try {
    test_ambient_occlusion_import("");
    test_ambient_occlusion_import("Normal");
    test_ambient_occlusion_import("True Normal");
    test_closure_zone_import();
    test_bevel_import();
  } catch (const std::exception &exception) {
    std::cerr << "test failure: " << exception.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
