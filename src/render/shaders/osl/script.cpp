#include "script.h"
#include "entries.h"

#include <psycles/core/device/vector_math.h>

#include <cstdint>
#include <luisa/ast/function_builder.h>

namespace psycles::render::shaders::detail {
namespace {

using namespace luisa::compute;
using namespace compiler::svm;

[[nodiscard]] Var<compiler::osl::AttrInput>
fetch_osl_attribute(const KernelGlobals &kernel_globals,
                    const ShaderData &shader_data, const compiler::osl::AttrBinding &attr,
                    bool want_derivs) noexcept {
  Var<compiler::osl::AttrInput> result;
  result.val = make_float4(0.0f);
  result.dx = make_float4(0.0f);
  result.dy = make_float4(0.0f);
  result.found = 0;

  const auto summary = kernel_globals.attribute_summary_for_id(attr.attr_id);
  const auto is_uv =
      attr.attr_id == static_cast<std::uint64_t>(ATTR_STD_UV) ||
      attr.name == "geom:uv" || attr.name == "uv";
  const auto is_generated =
      attr.attr_id == static_cast<std::uint64_t>(ATTR_STD_GENERATED) ||
      attr.name == "geom:generated";

  if (summary.element_mask == 0u) {
    if (is_uv) {
      $if(shader_data.type == primitive_lamp) {
        result.val = make_float4(1.0f - shader_data.u - shader_data.v,
                                 shader_data.u, 0.0f, 1.0f);
        if (want_derivs) {
          result.dx =
              make_float4(-shader_data.du.dx - shader_data.dv.dx,
                          shader_data.du.dx, 0.0f, 0.0f);
          result.dy =
              make_float4(-shader_data.du.dy - shader_data.dv.dy,
                          shader_data.du.dy, 0.0f, 0.0f);
        }
        result.found = 1;
      };
    } else if (is_generated) {
      if (want_derivs) {
        const auto dP = shading_position_dual(shader_data);
        const auto gen =
            kernel_globals.object_inverse_position_transform_if_object_derivative(
                shader_data, dP);
        result.val = make_float4(gen.val, 1.0f);
        result.dx = make_float4(gen.dx, 0.0f);
        result.dy = make_float4(gen.dy, 0.0f);
      } else {
        const auto gen =
            kernel_globals.object_inverse_position_transform_if_object(
                shader_data, shader_data.P);
        result.val = make_float4(gen, 1.0f);
      }
      result.found = 1;
    }
    return result;
  }

  const auto descriptor = find_attribute(
      kernel_globals, shader_data,
      Expr<luisa::ulong>{static_cast<luisa::ulong>(attr.attr_id)});
  const bool may_float = (summary.type_mask & (1u << NODE_ATTR_FLOAT)) != 0u;
  const bool may_float2 = (summary.type_mask & (1u << NODE_ATTR_FLOAT2)) != 0u;
  const bool may_float4 =
      (summary.type_mask & ((1u << NODE_ATTR_FLOAT4) | (1u << NODE_ATTR_RGBA))) !=
      0u;
  const bool may_float3 = (summary.type_mask & (1u << NODE_ATTR_FLOAT3)) != 0u;

  auto eval_found = [&]() noexcept {
    Bool handled = false;
    if (may_float) {
      $if(descriptor.type == static_cast<std::uint32_t>(NODE_ATTR_FLOAT)) {
        if (want_derivs) {
          const auto d = primitive_surface_attribute_float_derivative(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(d.val, 0.0f, 0.0f, 1.0f);
          result.dx = make_float4(d.dx, 0.0f, 0.0f, 0.0f);
          result.dy = make_float4(d.dy, 0.0f, 0.0f, 0.0f);
        } else {
          const auto v = primitive_surface_attribute_float(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(v, 0.0f, 0.0f, 1.0f);
        }
        handled = true;
      };
    }
    if (may_float2) {
      $if((!handled) &
          (descriptor.type == static_cast<std::uint32_t>(NODE_ATTR_FLOAT2))) {
        if (want_derivs) {
          const auto d = primitive_surface_attribute_float2_derivative(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(d.val, 0.0f, 1.0f);
          result.dx = make_float4(d.dx, 0.0f, 0.0f);
          result.dy = make_float4(d.dy, 0.0f, 0.0f);
        } else {
          const auto v = primitive_surface_attribute_float2(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(v, 0.0f, 1.0f);
        }
        handled = true;
      };
    }
    if (may_float4) {
      $if((!handled) &
          ((descriptor.type == static_cast<std::uint32_t>(NODE_ATTR_FLOAT4)) |
           (descriptor.type == static_cast<std::uint32_t>(NODE_ATTR_RGBA)))) {
        if (want_derivs) {
          const auto d = primitive_surface_attribute_float4_derivative(
              kernel_globals, shader_data, descriptor);
          result.val = d.val;
          result.dx = d.dx;
          result.dy = d.dy;
        } else {
          result.val = primitive_surface_attribute_float4(
              kernel_globals, shader_data, descriptor);
        }
        handled = true;
      };
    }
    if (may_float3) {
      $if(!handled) {
        if (want_derivs) {
          const auto d = primitive_surface_attribute_float3_derivative(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(d.val, 1.0f);
          result.dx = make_float4(d.dx, 0.0f);
          result.dy = make_float4(d.dy, 0.0f);
        } else {
          const auto v = primitive_surface_attribute_float3(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(v, 1.0f);
        }
      };
    }
  };

  $if(descriptor.offset != static_cast<std::int32_t>(ATTR_STD_NOT_FOUND)) {
    eval_found();
    result.found = 1;
  }
  $else {
    if (is_uv) {
      $if(shader_data.type == primitive_lamp) {
        result.val = make_float4(1.0f - shader_data.u - shader_data.v,
                                 shader_data.u, 0.0f, 1.0f);
        if (want_derivs) {
          result.dx =
              make_float4(-shader_data.du.dx - shader_data.dv.dx,
                          shader_data.du.dx, 0.0f, 0.0f);
          result.dy =
              make_float4(-shader_data.du.dy - shader_data.dv.dy,
                          shader_data.du.dy, 0.0f, 0.0f);
        }
        result.found = 1;
      };
    } else if (is_generated) {
      if (want_derivs) {
        const auto dP = shading_position_dual(shader_data);
        const auto gen =
            kernel_globals.object_inverse_position_transform_if_object_derivative(
                shader_data, dP);
        result.val = make_float4(gen.val, 1.0f);
        result.dx = make_float4(gen.dx, 0.0f);
        result.dy = make_float4(gen.dy, 0.0f);
      } else {
        const auto gen =
            kernel_globals.object_inverse_position_transform_if_object(
                shader_data, shader_data.P);
        result.val = make_float4(gen, 1.0f);
      }
      result.found = 1;
    }
  };
  return result;
}

void eval_one_osl_script(const compiler::osl::ScriptBinding &script, Stack &stack,
                         const KernelGlobals &kernel_globals,
                         const TransformState &transform_state,
                         ShaderData &shader_data, const PathState &path_state,
                         ShaderType shader_type, std::uint32_t kernel_features,
                         std::uint32_t node_feature_mask,
                         Expr<float> mix_weight,
                         const EvaluationTransition &transition) noexcept {
  const auto compiled = compiler::osl::compile_callable(script);

  Var<compiler::osl::EvalGlobals> globals;
  const auto dP = shading_position_dual(shader_data);
  const auto dI = differential_from_compact(shader_data.wi, shader_data.dI);
  globals.P = dP.val;
  globals.dPdx = dP.dx;
  globals.dPdy = dP.dy;
  // Blender/Cycles OSL sets I = sd->wi (from the shading point toward the
  // viewer), see node_geometry.osl and node_layer_weight.osl.
  globals.I = shader_data.wi;
  globals.dIdx = dI.dx;
  globals.dIdy = dI.dy;
  globals.N = shader_data.N;
  globals.Ng = shader_data.Ng;
  globals.dPdu = shader_data.dPdu;
  globals.dPdv = shader_data.dPdv;
  globals.u = shader_data.u;
  globals.dudx = shader_data.du.dx;
  globals.dudy = shader_data.du.dy;
  globals.v = shader_data.v;
  globals.dvdx = shader_data.dv.dx;
  globals.dvdy = shader_data.dv.dy;
  globals.time = shader_data.time;
  globals.dtime = 0.0f;
  globals.ray_length = shader_data.ray_length;
  globals.ray_visibility = path_state.visibility;
  globals.shader_raw = shader_data.shader;
  globals.sd_flag = shader_data.flag;
  globals.prim_type = shader_data.type;
  globals.bounce = path_state.bounce;
  globals.diffuse_bounce = path_state.diffuse_bounce;
  globals.glossy_bounce = path_state.glossy_bounce;
  globals.transmission_bounce = path_state.transmission_bounce;
  globals.transparent_bounce = path_state.transparent_bounce;
  globals.backfacing =
      select(Int{0}, Int{1}, (shader_data.flag & shader_data_backfacing) != 0u);
  if (compiled.uses_object_info) {
    if (const auto *info = kernel_globals.info_services()) {
      globals.object_index = info->object_pass_id(shader_data.object);
      globals.object_random = info->object_random_number(shader_data.object);
      globals.object_alpha = info->object_alpha(shader_data.object);
      globals.material_index = info->shader_pass_id(shader_data);
      globals.object_location = info->object_location(shader_data);
      globals.object_color = info->object_color(shader_data.object);
    } else {
      globals.object_index = 0.0f;
      globals.object_random = 0.0f;
      globals.object_alpha = 1.0f;
      globals.material_index = 0.0f;
      globals.object_location = make_float3(0.0f);
      globals.object_color = make_float3(1.0f);
    }
  } else {
    globals.object_index = 0.0f;
    globals.object_random = 0.0f;
    globals.object_alpha = 1.0f;
    globals.material_index = 0.0f;
    globals.object_location = make_float3(0.0f);
    globals.object_color = make_float3(1.0f);
  }

  Var<compiler::osl::TransformGlobals> transforms;
  if (compiled.uses_transforms) {
    Float4x4 o2w = make_float4x4(1.0f);
    Float4x4 w2o = make_float4x4(1.0f);
    $if(shader_data.object != object_none) {
      if ((kernel_features & kernel_feature_object_motion) != 0u) {
        $if((shader_data.object_flag & shader_data_object_motion) != 0u) {
          o2w = shader_data.ob_tfm_motion;
          w2o = shader_data.ob_itfm_motion;
        }
        $else {
          o2w = transform_state.fetch_object_to_world();
          w2o = transform_state.fetch_world_to_object();
        };
      } else {
        o2w = transform_state.fetch_object_to_world();
        w2o = transform_state.fetch_world_to_object();
      }
    };
    transforms.object_to_world = o2w;
    transforms.world_to_object = w2o;
    transforms.camera_to_world = transform_state.camera_to_world;
    transforms.world_to_camera = transform_state.world_to_camera;
  } else {
    const auto id = make_float4x4(1.0f);
    transforms.object_to_world = id;
    transforms.world_to_object = id;
    transforms.camera_to_world = id;
    transforms.world_to_camera = id;
  }

  luisa::vector<Var<compiler::osl::AttrInput>> attrs;
  attrs.reserve(script.attributes.size());
  for (const auto &attr : script.attributes) {
    attrs.emplace_back(fetch_osl_attribute(
        kernel_globals, shader_data, attr, shader_type != SHADER_TYPE_VOLUME));
  }

  struct OutputStorage {
    const compiler::osl::ParamBinding *param{nullptr};
    luisa::optional<Var<float>> f;
    luisa::optional<Var<float>> f_dx;
    luisa::optional<Var<float>> f_dy;
    luisa::optional<Var<std::int32_t>> i;
    luisa::optional<Var<luisa::float3>> v;
    luisa::optional<Var<luisa::float3>> v_dx;
    luisa::optional<Var<luisa::float3>> v_dy;
  };
  luisa::vector<OutputStorage> outputs;

  luisa::vector<const luisa::compute::Expression *> arg_exprs;
  arg_exprs.push_back(globals.expression());
  arg_exprs.push_back(transforms.expression());
  for (const auto &a : attrs) {
    arg_exprs.push_back(a.expression());
  }

  for (const auto &p : script.params) {
    if (p.is_output || !p.is_linked || p.kind == compiler::osl::ParamKind::string ||
        p.kind == compiler::osl::ParamKind::closure) {
      continue;
    }
    const auto off = static_cast<std::uint32_t>(p.stack_offset);
    switch (p.kind) {
      case compiler::osl::ParamKind::floating: {
        arg_exprs.push_back(stack_load_float(stack, off).expression());
        if (p.has_derivatives) {
          arg_exprs.push_back(stack_load_float(stack, off + 1u).expression());
          arg_exprs.push_back(stack_load_float(stack, off + 2u).expression());
        }
        break;
      }
      case compiler::osl::ParamKind::integer:
        arg_exprs.push_back(stack_load_int(stack, off).expression());
        break;
      case compiler::osl::ParamKind::color:
      case compiler::osl::ParamKind::vector:
      case compiler::osl::ParamKind::point:
      case compiler::osl::ParamKind::normal: {
        arg_exprs.push_back(stack_load_float3(stack, off).expression());
        if (p.has_derivatives) {
          arg_exprs.push_back(stack_load_float3(stack, off + 3u).expression());
          arg_exprs.push_back(stack_load_float3(stack, off + 6u).expression());
        }
        break;
      }
      case compiler::osl::ParamKind::closure:
      case compiler::osl::ParamKind::string:
        break;
    }
  }

  Var<compiler::osl::MutableState> mut_state;
  mut_state.N = shader_data.N;
  mut_state.wrote_N = 0u;
  arg_exprs.push_back(mut_state.expression());

  for (const auto &p : script.params) {
    if (!p.is_output || p.kind == compiler::osl::ParamKind::closure ||
        p.kind == compiler::osl::ParamKind::string) {
      continue;
    }
    auto &out = outputs.emplace_back();
    out.param = &p;
    switch (p.kind) {
      case compiler::osl::ParamKind::floating:
        out.f.emplace(0.0f);
        arg_exprs.push_back(out.f->expression());
        if (p.has_derivatives) {
          out.f_dx.emplace(0.0f);
          out.f_dy.emplace(0.0f);
          arg_exprs.push_back(out.f_dx->expression());
          arg_exprs.push_back(out.f_dy->expression());
        }
        break;
      case compiler::osl::ParamKind::integer:
        out.i.emplace(0);
        arg_exprs.push_back(out.i->expression());
        break;
      case compiler::osl::ParamKind::color:
      case compiler::osl::ParamKind::vector:
      case compiler::osl::ParamKind::point:
      case compiler::osl::ParamKind::normal:
        out.v.emplace(make_float3(0.0f));
        arg_exprs.push_back(out.v->expression());
        if (p.has_derivatives) {
          out.v_dx.emplace(make_float3(0.0f));
          out.v_dy.emplace(make_float3(0.0f));
          arg_exprs.push_back(out.v_dx->expression());
          arg_exprs.push_back(out.v_dy->expression());
        }
        break;
      case compiler::osl::ParamKind::closure:
      case compiler::osl::ParamKind::string:
        break;
    }
  }

  luisa::optional<Var<compiler::osl::ClosureList>> closures;
  if (script.closure_output) {
    closures.emplace();
    closures->count = 0u;
    arg_exprs.push_back(closures->expression());
  }

  luisa::compute::detail::FunctionBuilder::current()->call(
      compiled.ast->function(), arg_exprs);

  if (compiled.writes_N) {
    $if(mut_state.wrote_N != 0u) {
      shader_data.N = core::vector_math::normalize_with_length_floor(mut_state.N);
    };
  }

  for (const auto &out : outputs) {
    const auto off = static_cast<std::uint32_t>(out.param->stack_offset);
    if (off == static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      continue;
    }
    switch (out.param->kind) {
      case compiler::osl::ParamKind::floating:
        if (out.param->has_derivatives && out.f_dx && out.f_dy) {
          stack_store_dual1(
              stack, off,
              {.val = *out.f, .dx = *out.f_dx, .dy = *out.f_dy});
        } else {
          stack_store_float(stack, off, *out.f);
        }
        break;
      case compiler::osl::ParamKind::integer:
        stack_store_int(stack, off, *out.i);
        break;
      case compiler::osl::ParamKind::color:
      case compiler::osl::ParamKind::vector:
      case compiler::osl::ParamKind::point:
      case compiler::osl::ParamKind::normal:
        if (out.param->has_derivatives && out.v_dx && out.v_dy) {
          stack_store_dual3(
              stack, off,
              {.val = *out.v, .dx = *out.v_dx, .dy = *out.v_dy});
        } else {
          stack_store_float3(stack, off, *out.v);
        }
        break;
      case compiler::osl::ParamKind::closure:
      case compiler::osl::ParamKind::string:
        break;
    }
  }

  if (script.closure_output &&
      closures && compiled.emitted_closure_mask != 0ull &&
      compiled.max_emitted_closures != 0u) {
    $if(mix_weight != 0.0f) {
      if (shader_type == SHADER_TYPE_SURFACE) {
        emit_osl_surface(kernel_globals, shader_data, path_state,
                         node_feature_mask, mix_weight, *closures, compiled);
      } else if (shader_type == SHADER_TYPE_VOLUME &&
                 (kernel_features & kernel_feature_volume) != 0u) {
        emit_osl_volume(kernel_globals, shader_data, path_state, node_feature_mask,
                        mix_weight, *closures, compiled, transition);
      }
    };
  }
}

} // namespace

void node_osl_script(Cursor &cursor, Stack &stack,
                     const KernelGlobals &kernel_globals,
                     const TransformState &transform_state,
                     ShaderData &shader_data, const PathState &path_state,
                     ShaderType shader_type, std::uint32_t kernel_features,
                     std::uint32_t node_feature_mask,
                     const EvaluationTransition &transition) noexcept {
  const auto script_id = cursor.word();
  const auto packed = cursor.word();
  const auto mix_weight_offset = cursor.byte(packed, 0u);
  const auto scripts = kernel_globals.osl_scripts();
  if (scripts.empty()) {
    transition.unsupported();
    return;
  }

  auto run_script = [&](const compiler::osl::ScriptBinding &script) noexcept {
    // A VM table can contain both entries of the same OSL script. Avoid
    // recording the other domain's closure path for this shader invocation.
    if (script.closure_output && *script.closure_output != shader_type) {
      transition.unsupported();
      return;
    }
    const Float mix_weight =
        script.closure_output
            ? stack_load_float_default(stack, mix_weight_offset, 1.0f)
            : Float{1.0f};
    eval_one_osl_script(script, stack, kernel_globals, transform_state,
                        shader_data, path_state, shader_type, kernel_features,
                        node_feature_mask, mix_weight, transition);
  };

  if (const auto const_id = core::device::try_const_uint(script_id)) {
    if (*const_id >= scripts.size()) {
      transition.unsupported();
      return;
    }
    run_script(scripts[*const_id]);
    return;
  }

  $switch(script_id) {
    for (std::size_t i = 0u; i < scripts.size(); ++i) {
      $case(static_cast<std::uint32_t>(i)) { run_script(scripts[i]); };
    }
    $default { transition.unsupported(); };
  };
}

} // namespace psycles::render::shaders::detail
