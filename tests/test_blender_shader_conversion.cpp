#include "blender_import_fixture.h"

namespace psycles::test_support::blender_import {

void test_cycles_float_to_boolean_conversion() {
  TemporaryDirectory temporary;
  {
    std::ofstream geometry{temporary.path() / "geometry.bin",
                           std::ios::binary};
    geometry.write("PSYGEO1\0", 8);
  }
  {
    std::ofstream scene{temporary.path() / "scene.json"};
    scene << R"JSON({
  "schema":"psycles.blender-scene.v1",
  "images":[],
  "node_groups":[],
  "materials":[{
    "name":"Linked Thin Wall",
    "cycles_sync":{"shader_index":5},
    "node_tree":{
      "name":"Linked Thin Wall",
      "surface_root":{"node":"Principled","socket":"BSDF"},
      "volume_root":null,
      "displacement_root":null,
      "links":[
        {"from_node":"Value","from_socket":"Value",
         "to_node":"Principled","to_socket":"Thin Wall"}
      ],
      "nodes":[
        {
          "name":"Value","type":"VALUE","mute":false,
          "internal_links":[],"inputs":[],
          "outputs":[{"identifier":"Value","name":"Value",
            "type":"NodeSocketFloat","linked":true,"default":1.25}],
          "properties":{},"special":{}
        },
        {
          "name":"Principled","type":"BSDF_PRINCIPLED","mute":false,
          "internal_links":[],
          "inputs":[
            {"identifier":"Thin Wall","name":"Thin Wall",
             "type":"NodeSocketBool","linked":true,"default":false}
          ],
          "outputs":[{"identifier":"BSDF","name":"BSDF",
            "type":"NodeSocketShader","linked":true}],
          "properties":{"distribution":"GGX",
                        "subsurface_method":"RANDOM_WALK"},
          "special":{}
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

  const auto imported = load_blender_scene_bundle(temporary.path());
  expect(imported.ok(), "linked float Thin Wall scene did not import");
  expect(!::psycles::scene::cycles_uses_light_linking_of(*imported.scene),
         "absent light-linking capability did not default to false");
  const psycles::scene::MaterialDesc *material = nullptr;
  for (const auto &[id, candidate] : imported.scene->materials) {
    static_cast<void>(id);
    if (candidate.name == "Linked Thin Wall") {
      material = &candidate;
      break;
    }
  }
  expect(material != nullptr, "linked float Thin Wall material is missing");

  bool has_float_to_boolean = false;
  for (const auto &node : material->shader.nodes()) {
    has_float_to_boolean |=
        node.type ==
        psycles::compiler::node_type::scalar_to_boolean;
  }
  expect(has_float_to_boolean,
         "Cycles FLOAT-to-INT Boolean conversion was not materialized");
  for (const auto &diagnostic : imported.diagnostics) {
    expect(diagnostic.message.find("unsupported implicit socket conversion") ==
               std::string::npos,
           "supported FLOAT-to-Boolean conversion emitted a warning");
  }

  psycles::compiler::ShaderCompiler compiler{
      psycles::compiler::make_core_node_registry()};
  const auto shader = compiler.compile(material->shader);
  expect(shader.ok(), "linked float Thin Wall graph did not validate");
}

void test_cycles_default_microfacet_tangent_import() {
  TemporaryDirectory temporary;
  {
    std::ofstream geometry{temporary.path() / "geometry.bin",
                           std::ios::binary};
    geometry.write("PSYGEO1\0", 8);
  }
  {
    std::ofstream scene{temporary.path() / "scene.json"};
    scene << R"JSON({
  "schema":"psycles.blender-scene.v1",
  "images":[],
  "node_groups":[],
  "materials":[
    {
      "name":"Default Principled Tangent",
      "cycles_sync":{"shader_index":8},
      "node_tree":{
        "name":"Default Principled Tangent",
        "surface_root":{"node":"Principled","socket":"BSDF"},
        "volume_root":null,
        "displacement_root":null,
        "links":[],
        "nodes":[{
          "name":"Principled","type":"BSDF_PRINCIPLED","mute":false,
          "internal_links":[],
          "inputs":[
            {"identifier":"Metallic","name":"Metallic",
             "type":"NodeSocketFloat","linked":false,"default":1.0},
            {"identifier":"Roughness","name":"Roughness",
             "type":"NodeSocketFloat","linked":false,"default":0.5},
            {"identifier":"Anisotropic","name":"Anisotropic",
             "type":"NodeSocketFloat","linked":false,"default":0.6},
            {"identifier":"Anisotropic Rotation",
             "name":"Anisotropic Rotation","type":"NodeSocketFloat",
             "linked":false,"default":0.25},
            {"identifier":"Tangent","name":"Tangent",
             "type":"NodeSocketVector","linked":false,
             "default":[0.0,0.0,0.0]}
          ],
          "outputs":[{"identifier":"BSDF","name":"BSDF",
            "type":"NodeSocketShader","linked":true}],
          "properties":{"distribution":"GGX",
                        "subsurface_method":"RANDOM_WALK"},
          "special":{}
        }]
      }
    },
    {
      "name":"Default Glossy Tangent",
      "cycles_sync":{"shader_index":9},
      "node_tree":{
        "name":"Default Glossy Tangent",
        "surface_root":{"node":"Glossy","socket":"BSDF"},
        "volume_root":null,
        "displacement_root":null,
        "links":[],
        "nodes":[{
          "name":"Glossy","type":"BSDF_GLOSSY","mute":false,
          "internal_links":[],
          "inputs":[
            {"identifier":"Roughness","name":"Roughness",
             "type":"NodeSocketFloat","linked":false,"default":0.5},
            {"identifier":"Anisotropy","name":"Anisotropy",
             "type":"NodeSocketFloat","linked":false,"default":0.6},
            {"identifier":"Rotation","name":"Rotation",
             "type":"NodeSocketFloat","linked":false,"default":0.25},
            {"identifier":"Tangent","name":"Tangent",
             "type":"NodeSocketVector","linked":false,
             "default":[0.0,0.0,0.0]}
          ],
          "outputs":[{"identifier":"BSDF","name":"BSDF",
            "type":"NodeSocketShader","linked":true}],
          "properties":{"distribution":"GGX"},
          "special":{}
        }]
      }
    },
    {
      "name":"Default Metallic Tangent",
      "cycles_sync":{"shader_index":10},
      "node_tree":{
        "name":"Default Metallic Tangent",
        "surface_root":{"node":"Metallic","socket":"BSDF"},
        "volume_root":null,
        "displacement_root":null,
        "links":[],
        "nodes":[{
          "name":"Metallic","type":"BSDF_METALLIC","mute":false,
          "internal_links":[],
          "inputs":[
            {"identifier":"Base Color","name":"Base Color",
             "type":"NodeSocketColor","linked":false,
             "default":[0.17,0.31,0.73,1.0]},
            {"identifier":"Edge Tint","name":"Edge Tint",
             "type":"NodeSocketColor","linked":false,
             "default":[0.91,0.67,0.43,1.0]},
            {"identifier":"IOR","name":"IOR",
             "type":"NodeSocketVector","linked":false,
             "default":[1.9,2.7,3.4]},
            {"identifier":"Extinction","name":"Extinction",
             "type":"NodeSocketVector","linked":false,
             "default":[4.6,3.2,2.1]},
            {"identifier":"Roughness","name":"Roughness",
             "type":"NodeSocketFloat","linked":false,"default":0.38},
            {"identifier":"Anisotropy","name":"Anisotropy",
             "type":"NodeSocketFloat","linked":false,"default":0.63},
            {"identifier":"Rotation","name":"Rotation",
             "type":"NodeSocketFloat","linked":false,"default":0.2},
            {"identifier":"Normal","name":"Normal",
             "type":"NodeSocketVector","linked":false,
             "default":[0.0,0.0,0.0]},
            {"identifier":"Tangent","name":"Tangent",
             "type":"NodeSocketVector","linked":false,
             "default":[0.0,0.0,0.0]},
            {"identifier":"Weight","name":"Weight",
             "type":"NodeSocketFloat","linked":false,"default":0.0},
            {"identifier":"Thin Film Thickness",
             "name":"Thin Film Thickness","type":"NodeSocketFloat",
             "linked":false,"default":420.0},
            {"identifier":"Thin Film IOR","name":"Thin Film IOR",
             "type":"NodeSocketFloat","linked":false,"default":1.37}
          ],
          "outputs":[{"identifier":"BSDF","name":"BSDF",
            "type":"NodeSocketShader","linked":true}],
          "properties":{"distribution":"BECKMANN",
                        "fresnel_type":"PHYSICAL_CONDUCTOR"},
          "special":{}
        }]
      }
    },
    {
      "name":"Standalone Ashikhmin Sheen",
      "cycles_sync":{"shader_index":11},
      "node_tree":{
        "name":"Standalone Ashikhmin Sheen",
        "surface_root":{"node":"Sheen","socket":"BSDF"},
        "volume_root":null,
        "displacement_root":null,
        "links":[],
        "nodes":[{
          "name":"Sheen","type":"BSDF_SHEEN","mute":false,
          "internal_links":[],
          "inputs":[
            {"identifier":"Color","name":"Color",
             "type":"NodeSocketColor","linked":false,
             "default":[0.6,0.3,0.15,1.0]},
            {"identifier":"Roughness","name":"Roughness",
             "type":"NodeSocketFloat","linked":false,"default":0.37},
            {"identifier":"Normal","name":"Normal",
             "type":"NodeSocketVector","linked":false,
             "default":[0.0,0.0,0.0]},
            {"identifier":"Weight","name":"Weight",
             "type":"NodeSocketFloat","linked":false,"default":0.0}
          ],
          "outputs":[{"identifier":"BSDF","name":"BSDF",
            "type":"NodeSocketShader","linked":true}],
          "properties":{"distribution":"ASHIKHMIN"},
          "special":{}
        }]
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

  const auto imported = load_blender_scene_bundle(temporary.path());
  expect(imported.ok(), "unlinked microfacet tangent scene did not import");
  for (const auto &[material_name, expected_type] :
       std::array{
           std::pair{"Default Principled Tangent",
                     std::string_view{
                         psycles::compiler::node_type::principled_bsdf}},
           std::pair{"Default Glossy Tangent",
                     std::string_view{
                         psycles::compiler::node_type::glossy_bsdf}},
           std::pair{"Default Metallic Tangent",
                     std::string_view{
                         psycles::compiler::node_type::metallic_bsdf}},
           std::pair{"Standalone Ashikhmin Sheen",
                     std::string_view{
                         psycles::compiler::node_type::sheen_bsdf}}}) {
    const psycles::scene::MaterialDesc *material = nullptr;
    for (const auto &[id, candidate] : imported.scene->materials) {
      static_cast<void>(id);
      if (candidate.name == material_name) {
        material = &candidate;
        break;
      }
    }
    expect(material != nullptr,
           std::string{material_name} + " material is missing");
    const psycles::scene::ShaderNode *closure_node = nullptr;
    for (const auto &node : material->shader.nodes()) {
      if (node.type == expected_type) {
        closure_node = &node;
        break;
      }
    }
    expect(closure_node != nullptr,
           std::string{material_name} + " closure is missing");
    if (expected_type == psycles::compiler::node_type::metallic_bsdf) {
      expect(
          closure_node->properties.contains("FresnelType") &&
              closure_node->properties.at("FresnelType") ==
                  psycles::scene::SocketValue::string(
                      "PHYSICAL_CONDUCTOR") &&
              closure_node->properties.contains("Distribution") &&
              closure_node->properties.at("Distribution") ==
                  psycles::scene::SocketValue::string("BECKMANN") &&
              closure_node->inputs.contains("BaseColor") &&
              closure_node->inputs.contains("EdgeTint") &&
              closure_node->inputs.contains("IOR") &&
              closure_node->inputs.contains("Extinction") &&
              closure_node->inputs.contains("ThinFilmThickness") &&
              closure_node->inputs.contains("ThinFilmIOR") &&
              !closure_node->inputs.contains("Weight"),
          "Blender Metallic import did not preserve the original closure "
          "sockets and static model tags");
    }
    if (expected_type == psycles::compiler::node_type::sheen_bsdf) {
      expect(
          closure_node->properties.contains("Distribution") &&
              closure_node->properties.at("Distribution") ==
                  psycles::scene::SocketValue::string("ASHIKHMIN") &&
              closure_node->inputs.contains("Color") &&
              closure_node->inputs.contains("Roughness") &&
              closure_node->inputs.contains("Normal") &&
              !closure_node->inputs.contains("Weight"),
          "Blender Sheen import did not preserve the raw closure sockets "
          "and static distribution tag");
    } else {
      const auto tangent = closure_node->inputs.find("Tangent");
      expect(tangent != closure_node->inputs.end() &&
                 tangent->second.source.has_value(),
             std::string{material_name} +
                 " did not materialize Cycles' default tangent edge");
      const auto *geometry_node = material->shader.find(
          tangent->second.source->node);
      expect(geometry_node != nullptr &&
                 geometry_node->type ==
                     psycles::compiler::node_type::geometry &&
                 tangent->second.source->socket == "Tangent",
             std::string{material_name} +
                 " default tangent is not Geometry.Tangent");
    }

    psycles::compiler::ShaderCompiler compiler{
        psycles::compiler::make_core_node_registry()};
    const auto shader = compiler.compile(material->shader);
    expect(shader.ok(),
           std::string{material_name} + " graph did not validate");
  }
}

void test_cycles_boolean_and_closure_conversions() {
  TemporaryDirectory temporary;
  {
    std::ofstream geometry{temporary.path() / "geometry.bin",
                           std::ios::binary};
    geometry.write("PSYGEO1\0", 8);
  }
  {
    std::ofstream scene{temporary.path() / "scene.json"};
    scene << R"JSON({
  "schema":"psycles.blender-scene.v1",
  "images":[],
  "node_groups":[
    {
      "name": "IntPassGroup",
      "links": [
        {"from_node": "Object Info", "from_socket": "Object Index", "to_node": "Group Output", "to_socket": "IntOut"}
      ],
      "nodes": [
        {
          "name": "Object Info", "type": "OBJECT_INFO", "mute": false,
          "internal_links": [],
          "inputs": [],
          "outputs": [{"identifier": "Object Index", "name": "Object Index", "type": "NodeSocketFloat", "linked": true, "default": 0.0}],
          "properties": {}, "special": {}
        },
        {
          "name": "Group Output", "type": "GROUP_OUTPUT", "mute": false,
          "internal_links": [],
          "inputs": [{"identifier": "IntOut", "name": "IntOut", "type": "NodeSocketInt", "linked": true, "default": 0}],
          "outputs": [],
          "properties": {"is_active_output": true}, "special": {}
        }
      ]
    }
  ],
  "materials":[
    {
      "name":"Boolean And Color To Surface",
      "cycles_sync":{"shader_index":9},
      "node_tree":{
        "name":"Boolean And Color To Surface",
        "surface_root":{"node":"Math","socket":"Value"},
        "volume_root":null,
        "displacement_root":null,
        "links":[],
        "nodes":[{
          "name":"Math","type":"MATH","mute":false,
          "internal_links":[],
          "inputs":[
            {"identifier":"Value","name":"Value","type":"NodeSocketFloat","linked":false,"default":true},
            {"identifier":"Value_001","name":"Value","type":"NodeSocketFloat","linked":false,"default":1.0}
          ],
          "outputs":[{"identifier":"Value","name":"Value","type":"NodeSocketFloat","linked":true}],
          "properties":{"operation":"ADD","use_clamp":false},
          "special":{}
        }]
      }
    },
    {
      "name": "Integer Conversions",
      "cycles_sync": {"shader_index": 10},
      "node_tree": {
        "name": "Integer Conversions",
        "surface_root": {"node": "Mix Shader", "socket": "Shader"},
        "volume_root": null,
        "displacement_root": null,
        "links": [
          {"from_node": "IntGroup", "from_socket": "IntOut", "to_node": "Emission", "to_socket": "Strength"},
          {"from_node": "Emission", "from_socket": "Emission", "to_node": "Mix Shader", "to_socket": "Shader"}
        ],
        "nodes": [
          {
            "name": "IntGroup", "type": "GROUP", "node_tree": "IntPassGroup", "mute": false,
            "internal_links": [],
            "inputs": [],
            "outputs": [{"identifier": "IntOut", "name": "IntOut", "type": "NodeSocketInt", "linked": true, "default": 0}],
            "properties": {}, "special": {}
          },
          {
            "name": "Emission", "type": "EMISSION", "mute": false,
            "internal_links": [],
            "inputs": [
              {"identifier": "Color", "name": "Color", "type": "NodeSocketColor", "linked": false, "default": [1.0, 1.0, 1.0, 1.0]},
              {"identifier": "Strength", "name": "Strength", "type": "NodeSocketFloat", "linked": true, "default": 1.0}
            ],
            "outputs": [{"identifier": "Emission", "name": "Emission", "type": "NodeSocketShader", "linked": true}],
            "properties": {}, "special": {}
          },
          {
            "name": "Mix Shader", "type": "MIX_SHADER", "mute": false,
            "internal_links": [],
            "inputs": [
              {"identifier": "Fac", "name": "Fac", "type": "NodeSocketFloatFactor", "linked": false, "default": 0.5},
              {"identifier": "Shader", "name": "Shader", "type": "NodeSocketShader", "linked": true}
            ],
            "outputs": [{"identifier": "Shader", "name": "Shader", "type": "NodeSocketShader", "linked": true}],
            "properties": {}, "special": {}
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

  const auto imported = load_blender_scene_bundle(temporary.path());
  expect(imported.ok(), "boolean/color conversion scene did not import");
  const psycles::scene::MaterialDesc *material = nullptr;
  for (const auto &[id, candidate] : imported.scene->materials) {
    static_cast<void>(id);
    if (candidate.name == "Boolean And Color To Surface") {
      material = &candidate;
      break;
    }
  }
  expect(material != nullptr, "Boolean And Color To Surface material missing");
  bool has_one_input = false;
  bool has_emission = false;
  for (const auto &node : material->shader.nodes()) {
    if (node.type == psycles::compiler::node_type::math) {
      const auto it = node.inputs.find("A");
      if (it != node.inputs.end() && !it->second.source &&
          it->second.value &&
          it->second.value->type ==
              psycles::scene::SocketType::floating &&
          std::get<float>(it->second.value->value) == 1.0f) {
        has_one_input = true;
      }
    }
    has_emission |=
        node.type == psycles::compiler::node_type::emission;
  }
  expect(has_one_input, "JSON boolean true did not coerce to 1.0f");
  expect(has_emission, "implicit Emission wrap for non-closure Surface was not materialized");
  for (const auto &diagnostic : imported.diagnostics) {
    expect(diagnostic.message.find("unsupported implicit socket conversion") ==
               std::string::npos,
           "supported boolean/closure conversion emitted a warning: " +
               diagnostic.message);
  }
  const auto surface_root =
      material->shader.root(psycles::scene::ShaderDomain::surface);
  expect(surface_root.has_value(), "surface root missing");
  const auto *emission_node = material->shader.find(surface_root->node);
  expect(emission_node != nullptr &&
             emission_node->type == psycles::compiler::node_type::emission,
         "surface root is not wrapped in Emission");
  const auto color_input = emission_node->inputs.find("Color");
  expect(color_input != emission_node->inputs.end() &&
             color_input->second.source.has_value(),
         "Emission Color input is not linked");
  psycles::compiler::ShaderCompiler compiler{
      psycles::compiler::make_core_node_registry()};
  const auto shader = compiler.compile(material->shader);
  expect(shader.ok(), "boolean/closure converted graph did not validate");

  const psycles::scene::MaterialDesc *int_material = nullptr;
  for (const auto &[id, candidate] : imported.scene->materials) {
    static_cast<void>(id);
    if (candidate.name == "Integer Conversions") {
      int_material = &candidate;
      break;
    }
  }
  expect(int_material != nullptr, "Integer Conversions material missing");
  bool has_scalar_to_int = false;
  bool has_int_to_scalar = false;
  for (const auto &node : int_material->shader.nodes()) {
    has_scalar_to_int |=
        node.type == psycles::compiler::node_type::scalar_to_integer;
    has_int_to_scalar |=
        node.type == psycles::compiler::node_type::integer_to_scalar;
  }
  expect(has_scalar_to_int, "scalar_to_integer conversion node missing");
  expect(has_int_to_scalar, "integer_to_scalar conversion node missing");
  const auto int_shader = compiler.compile(int_material->shader);
  expect(int_shader.ok(), "integer conversion graph did not validate");
}

} // namespace psycles::test_support::blender_import
