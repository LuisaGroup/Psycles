#include "blender_bundle.h"
#include <psycles/bridge/blender/import/scene.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/svm/compiler.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/scene/pointiness.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace {

void expect(bool condition, const char *message) {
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
            ("psycles-attribute-import-" + std::to_string(nonce));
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

void write_scene(const std::filesystem::path &path) {
  psycles::test_support::write_empty_blender_geometry(path);
  std::ofstream scene{path / "scene.json"};
  scene << R"JSON({
  "schema":"psycles.blender-scene.v2",
  "images":[],"node_groups":[],
  "materials":[
    {
      "name":"SVM Vertex Color Import",
      "cycles_sync":{"shader_index":5},
      "node_tree":{
        "name":"SVM Vertex Color Import",
        "surface_root":{"node":"Emission","socket":"Emission"},
        "volume_root":null,"displacement_root":null,
        "links":[
          {"from_node":"Vertex Color","from_socket":"Color",
           "to_node":"Emission","to_socket":"Color"}
        ],
        "nodes":[
          {
            "name":"Emission","type":"EMISSION","mute":false,
            "internal_links":[],
            "inputs":[
              {"identifier":"Color","name":"Color",
               "type":"NodeSocketColor","linked":true,
               "default":[1.0,1.0,1.0,1.0]},
              {"identifier":"Strength","name":"Strength",
               "type":"NodeSocketFloat","linked":false,"default":1.0}
            ],
            "outputs":[
              {"identifier":"Emission","name":"Emission",
               "type":"NodeSocketShader","linked":true}
            ],
            "properties":{},"special":{}
          },
          {
            "name":"Vertex Color","type":"VERTEX_COLOR","mute":false,
            "internal_links":[],"inputs":[],
            "outputs":[
              {"identifier":"Color","name":"Color",
               "type":"NodeSocketColor","linked":true},
              {"identifier":"Alpha","name":"Alpha",
               "type":"NodeSocketFloat","linked":false}
            ],
            "properties":{"layer_name":""},"special":{}
          }
        ]
      }
    },
    {
      "name":"SVM Empty Attribute Import",
      "cycles_sync":{"shader_index":6},
      "node_tree":{
        "name":"SVM Empty Attribute Import",
        "surface_root":{"node":"Emission","socket":"Emission"},
        "volume_root":null,"displacement_root":null,
        "links":[
          {"from_node":"Attribute","from_socket":"Color",
           "to_node":"Emission","to_socket":"Color"}
        ],
        "nodes":[
          {
            "name":"Emission","type":"EMISSION","mute":false,
            "internal_links":[],
            "inputs":[
              {"identifier":"Color","name":"Color",
               "type":"NodeSocketColor","linked":true,
               "default":[1.0,1.0,1.0,1.0]},
              {"identifier":"Strength","name":"Strength",
               "type":"NodeSocketFloat","linked":false,"default":1.0}
            ],
            "outputs":[
              {"identifier":"Emission","name":"Emission",
               "type":"NodeSocketShader","linked":true}
            ],
            "properties":{},"special":{}
          },
          {
            "name":"Attribute","type":"ATTRIBUTE","mute":false,
            "internal_links":[],"inputs":[],
            "outputs":[
              {"identifier":"Color","name":"Color",
               "type":"NodeSocketColor","linked":true},
              {"identifier":"Vector","name":"Vector",
               "type":"NodeSocketVector","linked":false},
              {"identifier":"Fac","name":"Fac",
               "type":"NodeSocketFloat","linked":false},
              {"identifier":"Alpha","name":"Alpha",
               "type":"NodeSocketFloat","linked":false}
            ],
            "properties":{"attribute_name":"","attribute_type":"GEOMETRY"},
            "special":{}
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

[[nodiscard]] const psycles::scene::MaterialDesc &
find_material(const psycles::scene::SceneSnapshot &scene,
              const std::string &name) {
  for (const auto &[id, material] : scene.materials) {
    static_cast<void>(id);
    if (material.name == name) {
      return material;
    }
  }
  throw std::runtime_error{"imported material is absent: " + name};
}

[[nodiscard]] const psycles::scene::ShaderNode &
find_node(const psycles::scene::MaterialDesc &material,
          const std::string &label) {
  for (const auto &node : material.shader.nodes()) {
    if (node.label == label) {
      return node;
    }
  }
  throw std::runtime_error{"imported node is absent: " + label};
}

[[nodiscard]] psycles::compiler::svm::ShaderImage
compile_material(
    const psycles::scene::MaterialDesc &material,
    psycles::compiler::svm::ShaderBatchCompiler &batch) {
  const psycles::compiler::ShaderCompiler frontend{
      psycles::compiler::make_core_node_registry()};
  const auto shader = frontend.compile(material.shader);
  expect(shader.ok(), "imported attribute graph did not validate");
  const auto image =
      batch.compile(*shader.program, {.background = false});
  expect(image.valid, image.diagnostic.c_str());
  return image;
}

void test_attribute_import() {
  TemporaryDirectory temporary;
  write_scene(temporary.path());
  const auto imported =
      psycles::adapter::blender::load_blender_scene_bundle(temporary.path());
  expect(imported.ok(), "attribute scene did not import");

  const auto &vertex_material =
      find_material(*imported.scene, "SVM Vertex Color Import");
  const auto &vertex = find_node(vertex_material, "Vertex Color");
  expect(vertex.type == psycles::compiler::node_type::vertex_color,
         "Blender Vertex Color node type differs from Cycles projection");
  const auto layer = vertex.properties.find("Layer Name");
  expect(layer != vertex.properties.end() &&
             std::get<std::string>(layer->second.value).empty(),
         "Blender default Vertex Color layer was not preserved");

  const auto &attribute_material =
      find_material(*imported.scene, "SVM Empty Attribute Import");
  const auto &attribute = find_node(attribute_material, "Attribute");
  expect(attribute.type == psycles::compiler::node_type::attribute,
         "Blender Attribute was projected as another node family");
  const auto name = attribute.properties.find("Attribute");
  expect(name != attribute.properties.end() &&
             std::get<std::string>(name->second.value).empty(),
         "Blender empty Attribute name was discarded");

  static constexpr std::array<std::uint32_t, 17u> vertex_oracle{
      0x00000001u, 0x00000004u, 0x0000000fu, 0x00000010u, 0x00000017u,
      0x00ff000au, 0x00000000u, 0x00000007u, 0x7fc00000u, 0x00000000u,
      0x00000000u, 0x3f800000u, 0x00000003u, 0x000000ffu, 0x00000000u,
      0x00000000u, 0x00000000u};
  static constexpr std::array<std::uint32_t, 18u> attribute_oracle{
      0x00000001u, 0x00000004u, 0x00000010u, 0x00000011u, 0x00000015u,
      0x00000023u, 0x00000000u, 0x00000000u, 0x00000007u, 0x7fc00000u,
      0x00000000u, 0x00000000u, 0x3f800000u, 0x00000003u, 0x000000ffu,
      0x00000000u, 0x00000000u, 0x00000000u};
  psycles::compiler::svm::ShaderBatchCompiler batch;
  const auto vertex_image = compile_material(vertex_material, batch);
  const auto attribute_image =
      compile_material(attribute_material, batch);
  expect(vertex_image.words ==
             std::vector<std::uint32_t>(vertex_oracle.begin(),
                                        vertex_oracle.end()),
         "imported default Vertex Color stream differs from Cycles 5.2.1");
  expect(attribute_image.words ==
             std::vector<std::uint32_t>(attribute_oracle.begin(),
                                        attribute_oracle.end()),
         "imported empty Attribute stream differs from Cycles 5.2.1");
}

// The Blender-hosted fixtures run this executable on their actual export
// before removing the temporary scene and binary geometry.
void check_generated(const psycles::scene::TriangleMeshDesc &mesh) {
  expect(mesh.generated_transform.has_value(), "missing Generated transform");
  expect(mesh.generated.domain == psycles::scene::MeshAttributeDomain::point &&
             mesh.generated.values.size() == mesh.positions.size(),
         "invalid Generated point attribute");
  const auto &m = mesh.generated_transform->elements;
  const auto near = [](float a, float b) {
    return std::abs(a - b) <= 1.e-6f * std::max({1.f, std::abs(a), std::abs(b)});
  };
  for (std::size_t i = 0u; i < mesh.positions.size(); ++i) {
    const auto p = mesh.positions[i];
    const auto component = [&](unsigned row) {
      return m[row] * p.x + m[row + 4u] * p.y + m[row + 8u] * p.z + m[row + 12u];
    };
    const auto actual = mesh.generated.values[i];
    expect(near(actual.x, component(0u)) && near(actual.y, component(1u)) &&
               near(actual.z, component(2u)),
           "surface and volume Generated coordinates disagree");
  }
}

void check_export(int argc, char **argv) {
  namespace scene = psycles::scene;
  expect(argc >= 4, "expected a scene directory, material and export checks");
  const auto imported = psycles::adapter::blender::load_blender_scene_bundle(argv[1]);
  for (const auto &d : imported.diagnostics) { std::cerr << d.message << '\n'; }
  expect(imported.ok(), "Blender export did not round-trip");
  const auto &geometry = imported.scene->geometries;
  expect(!geometry.empty(), "export did not contain a mesh");
  for (int i = 3; i < argc; ++i) {
    const std::string_view option{argv[i]};
    if (option == "--require-generated-transform") {
      for (const auto &[id, mesh] : geometry) { check_generated(mesh); }
    } else if (option == "--require-no-uv" || option == "--require-zero-uv") {
      expect(geometry.size() == 1u, "expected a single quad for UV presence");
      const auto &mesh = geometry.begin()->second;
      if (option == "--require-no-uv") {
        expect(!mesh.has_default_uv() && mesh.uv.values.empty() && mesh.uv_layers.empty(),
               "absent UV allocated a layer");
      } else {
        expect(mesh.has_default_uv() && mesh.uv.values.size() == 6u &&
                   mesh.uv.values == mesh.uv_layers.at("Domain UV").values &&
                   std::all_of(mesh.uv.values.begin(), mesh.uv.values.end(),
                               [](const auto &v) { return v.x == 0.f && v.y == 0.f; }),
               "authored zero UVs were lost");
      }
    } else if (option == "--require-deferred-tangents" ||
               option == "--require-serialized-tangents") {
      expect(geometry.size() == 1u, "expected the multi-UV quad");
      const auto &mesh = geometry.begin()->second;
      const auto &uv = mesh.uv_layers.at("Domain UV");
      expect(mesh.has_default_uv() &&
                 uv.domain == scene::MeshAttributeDomain::corner &&
                 uv.values.size() == 6u && uv.values == mesh.uv.values &&
                 uv.values != mesh.uv_layers.at("Editing UV").values,
             "default UV does not follow the render layer");
      if (option == "--require-deferred-tangents") {
        expect(mesh.uv_tangents.values.empty() && mesh.uv_tangent_layers.empty(),
               "missing tangent frames must not allocate placeholders");
      } else {
        const auto &frame = mesh.uv_tangent_layers.at("Domain UV");
        expect(mesh.uv_tangents.domain == uv.domain && frame.domain == uv.domain &&
                   frame.values.size() == 6u && frame.values == mesh.uv_tangents.values &&
                   frame.values != mesh.uv_tangent_layers.at("Editing UV").values,
               "serialized tangent frame did not follow the render layer");
        for (const auto &v : frame.values) {
          expect(v.x == 1.f && v.y == 0.f && v.z == 0.f && v.w == 1.f,
                 "import changed the planar render frame");
        }
      }
    } else if (option == "--require-pointiness-source") {
      bool found = false;
      for (const auto &[id, mesh] : geometry) {
        if (!mesh.pointiness_source) { continue; }
        const auto &source = *mesh.pointiness_source;
        const auto values = scene::make_pointiness_attribute(
            mesh.positions, source.point_normals, source.edges);
        expect(values.size() == mesh.positions.size() && !values.empty() &&
                   std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
               "invalid Pointiness source");
        found = true;
      }
      expect(found, "missing Pointiness source");
    } else if (option == "--require-default-cycles-byte-color") {
      bool found = false;
      for (const auto &[id, mesh] : geometry) {
        const auto *raw = scene::source_byte_color_attributes_of(mesh);
        if (!raw) { continue; }
        for (const auto &[name, attr] : *raw) {
          const auto linear = mesh.color_attributes.find(name);
          expect(attr.domain == scene::MeshAttributeDomain::corner && !attr.values.empty() &&
                     linear != mesh.color_attributes.end() && linear->second.domain == attr.domain &&
                     linear->second.values.size() == attr.values.size(),
                 "lossless BYTE_COLOR and linear projections disagree");
        }
        if (mesh.default_color_attribute && raw->contains(*mesh.default_color_attribute)) {
          found = true;
        }
      }
      expect(found, "missing default BYTE_COLOR source");
    } else {
      throw std::invalid_argument{"unknown Blender export check: " + std::string{option}};
    }
  }
  psycles::compiler::svm::ShaderBatchCompiler batch;
  const auto image = compile_material(find_material(*imported.scene, argv[2]), batch);
  expect(!image.words.empty(), "empty material bytecode after Blender export");
}

} // namespace

int main(int argc, char **argv) try {
  if (argc == 1) {
    test_attribute_import();
  } else {
    check_export(argc, argv);
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
