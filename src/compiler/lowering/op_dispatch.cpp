#include "op_dispatch.h"
#if defined(PSYCLES_WITH_LUISA_OSL)
#include "../../render/shaders/osl/script.h"
#endif

#include "../../render/shaders/closures/volume.h"

#include <luisa/dsl/syntax.h>

namespace psycles::luisa_backend::cycles_svm::detail {

using namespace compiler::cycles_svm;

void dispatch_svm_node_op(const SvmNodeDispatchContext &ctx) noexcept {
  auto &cursor = ctx.cursor;
  auto &stack = ctx.stack;
  auto &closure_weight = ctx.closure_weight;
  auto *const spectral_weight = ctx.spectral_weight;
  auto &shader_data = ctx.shader_data;
  const auto &path_state = ctx.path_state;
  const auto &transform_state = ctx.transform_state;
  const auto &kernel_globals = ctx.kernel_globals;
  const auto shader_type = ctx.shader_type;
  const auto kernel_features = ctx.kernel_features;
  const auto node_feature_mask = ctx.node_feature_mask;
  const auto &transition = ctx.transition;
  const bool diagnose = ctx.diagnose_failures;
  const bool is_volume_mask =
      (node_feature_mask & kernel_feature_node_volume) != 0u;
  const bool object_motion =
      (kernel_features & kernel_feature_object_motion) != 0u;

  switch (ctx.opcode) {
    case NODE_CLOSURE_BSDF:
      if (ctx.shadow_eval_only) {
        node_closure_bsdf_shadow_only(
            kernel_globals, cursor, stack, closure_weight, shader_type,
            kernel_features, node_feature_mask, shader_data, path_state,
            transition);
      } else {
        node_closure_bsdf(
            kernel_globals, cursor, stack, closure_weight, shader_type,
            kernel_features, node_feature_mask, shader_data, path_state,
            transition, spectral_weight);
      }
      return;
    case NODE_CLOSURE_EMISSION:
      if ((node_feature_mask & kernel_feature_node_emission) != 0u) {
        node_closure_emission(kernel_globals, cursor, stack, closure_weight,
                              shader_data, transition, spectral_weight);
      }
      return;
    case NODE_CLOSURE_VOLUME:
      if (is_volume_mask) {
        if (shader_type == SHADER_TYPE_VOLUME &&
            (kernel_features & kernel_feature_volume) != 0u) {
          node_closure_volume(kernel_globals, cursor, stack, closure_weight,
                              shader_data, transition, spectral_weight);
        } else if (ctx.advance_inactive_cursor) {
          cursor.advance(static_cast<unsigned>(
              sizeof(SVMNodeClosureVolume) / sizeof(std::uint32_t)));
        }
      }
      return;
    case NODE_VOLUME_COEFFICIENTS:
      if (is_volume_mask) {
        if (shader_type == SHADER_TYPE_VOLUME &&
            (kernel_features & kernel_feature_volume) != 0u) {
          node_volume_coefficients(
              kernel_globals, cursor, stack, closure_weight, shader_data,
              path_state, transition, spectral_weight);
        } else if (ctx.advance_inactive_cursor) {
          cursor.advance(static_cast<unsigned>(
              sizeof(SVMNodeVolumeCoefficients) / sizeof(std::uint32_t)));
        }
      }
      return;
    case NODE_PRINCIPLED_VOLUME:
      if (is_volume_mask) {
        if (shader_type == SHADER_TYPE_VOLUME &&
            (kernel_features & kernel_feature_volume) != 0u) {
          node_principled_volume(kernel_globals, cursor, stack, closure_weight,
                                 shader_data, path_state, transition,
                                 spectral_weight);
        } else if (ctx.advance_inactive_cursor) {
          cursor.advance(static_cast<unsigned>(
              sizeof(SVMNodePrincipledVolume) / sizeof(std::uint32_t)));
        }
      }
      return;
    case NODE_CLOSURE_HOLDOUT:
      node_closure_holdout(cursor, stack, closure_weight, shader_data);
      return;
    case NODE_CLOSURE_BACKGROUND:
      if ((node_feature_mask & kernel_feature_node_emission) != 0u) {
        node_closure_background(cursor, stack, closure_weight, shader_data,
                                spectral_weight);
      }
      return;
    case NODE_CLOSURE_SET_WEIGHT:
      node_closure_set_weight(cursor, closure_weight, spectral_weight);
      return;
    case NODE_CLOSURE_WEIGHT:
      node_closure_weight(cursor, stack, closure_weight, spectral_weight);
      return;
    case NODE_EMISSION_WEIGHT:
      if ((node_feature_mask & kernel_feature_node_emission) != 0u) {
        node_emission_weight(cursor, stack, closure_weight, spectral_weight);
      }
      return;
    case NODE_MIX_CLOSURE:
      node_mix_closure(cursor, stack);
      return;
    case NODE_GEOMETRY:
      node_geometry(cursor, stack, kernel_globals, shader_data, false);
      return;
    case NODE_GEOMETRY_DERIVATIVE:
      if (!is_volume_mask) {
        node_geometry(cursor, stack, kernel_globals, shader_data, true);
      }
      return;
    case NODE_CAMERA:
      node_camera(cursor, stack, transform_state, shader_data);
      return;
    case NODE_FRESNEL:
      node_fresnel(cursor, stack, shader_data);
      return;
    case NODE_LAYER_WEIGHT:
      node_layer_weight(cursor, stack, shader_data);
      return;
    case NODE_TEX_COORD:
      node_tex_coord(cursor, stack, kernel_globals, transform_state, shader_data,
                     path_state, false, is_volume_mask, object_motion,
                     diagnose ? ~0u : kernel_globals.tex_coord_mask());
      return;
    case NODE_TEX_COORD_DERIVATIVE:
      if (!is_volume_mask) {
        node_tex_coord(cursor, stack, kernel_globals, transform_state,
                       shader_data, path_state, true, false, object_motion,
                       diagnose ? ~0u : kernel_globals.tex_coord_mask());
      }
      return;
    case NODE_TEX_IMAGE:
      node_tex_image(cursor, stack, kernel_globals, shader_data, path_state,
                     false, (kernel_features & kernel_feature_image_sobel) != 0u);
      return;
    case NODE_TEX_IMAGE_DERIVATIVE:
      if (!is_volume_mask) {
        node_tex_image(cursor, stack, kernel_globals, shader_data, path_state,
                       true, (kernel_features & kernel_feature_image_sobel) != 0u);
      }
      return;
    case NODE_TEX_IMAGE_BOX:
      node_tex_image_box(cursor, stack, kernel_globals, transform_state,
                         shader_data, path_state, false, object_motion);
      return;
    case NODE_TEX_IMAGE_BOX_DERIVATIVE:
      if (!is_volume_mask) {
        node_tex_image_box(cursor, stack, kernel_globals, transform_state,
                           shader_data, path_state, true, object_motion);
      }
      return;
    case NODE_TEX_NOISE:
      node_tex_noise(cursor, stack, ctx.noise_usage,
                     kernel_globals.noise_static_options());
      return;
    case NODE_TEX_WHITE_NOISE:
      node_tex_white_noise(cursor, stack);
      return;
    case NODE_TEX_GRADIENT:
      node_tex_gradient(cursor, stack);
      return;
    case NODE_TEX_VORONOI:
      node_tex_voronoi(
          cursor, stack,
          (node_feature_mask & kernel_feature_node_voronoi_extra) != 0u,
          diagnose ? VoronoiStaticOptions{}
                   : kernel_globals.voronoi_static_options());
      return;
    case NODE_TEX_GABOR:
      node_tex_gabor(cursor, stack);
      return;
    case NODE_RADIAL_TILING:
      node_radial_tiling(cursor, stack);
      return;
    case NODE_TEX_WAVE:
      node_tex_wave(cursor, stack,
                    diagnose ? WaveStaticOptions{}
                             : kernel_globals.wave_static_options());
      return;
    case NODE_TEX_MAGIC:
      node_tex_magic(cursor, stack);
      return;
    case NODE_TEX_CHECKER:
      node_tex_checker(cursor, stack);
      return;
    case NODE_TEX_BRICK:
      node_tex_brick(cursor, stack);
      return;
    case NODE_RGB_RAMP:
      node_rgb_ramp(cursor, stack);
      return;
    case NODE_CURVES:
      node_curves(cursor, stack,
                  diagnose || kernel_globals.curves_may_extrapolate());
      return;
    case NODE_FLOAT_CURVE:
      node_float_curve(cursor, stack);
      return;
    case NODE_TEX_ENVIRONMENT:
      node_tex_environment(cursor, stack, kernel_globals, shader_data, false);
      return;
    case NODE_TEX_ENVIRONMENT_DERIVATIVE:
      if (!is_volume_mask) {
        node_tex_environment(cursor, stack, kernel_globals, shader_data, true);
      }
      return;
    case NODE_TEX_SKY:
      node_tex_sky(cursor, stack, kernel_globals, shader_data, path_state);
      return;
    case NODE_ATTR:
      if (is_volume_mask) {
        node_attr_volume(cursor, stack, kernel_globals, shader_data);
      } else {
        node_attr_surface(cursor, stack, kernel_globals, shader_data);
      }
      return;
    case NODE_ATTR_DERIVATIVE:
      if (!is_volume_mask) {
        node_attr_derivative(cursor, stack, kernel_globals, shader_data,
                             transform_state, object_motion);
      }
      return;
    case NODE_VERTEX_COLOR:
      node_vertex_color(cursor, stack, kernel_globals, shader_data);
      return;
    case NODE_VERTEX_COLOR_DERIVATIVE:
      if (!is_volume_mask) {
        node_vertex_color_derivative(cursor, stack, kernel_globals, shader_data);
      }
      return;
    case NODE_CONVERT:
      node_convert(cursor, stack, kernel_globals, false);
      return;
    case NODE_CONVERT_DERIVATIVE:
      if (!is_volume_mask) {
        node_convert(cursor, stack, kernel_globals, true);
      }
      return;
    case NODE_VALUE_F:
      node_value_f(cursor, stack, false);
      return;
    case NODE_VALUE_F_DERIVATIVE:
      if (!is_volume_mask) {
        node_value_f(cursor, stack, true);
      }
      return;
    case NODE_VALUE_V:
      node_value_v(cursor, stack, false);
      return;
    case NODE_VALUE_V_DERIVATIVE:
      if (!is_volume_mask) {
        node_value_v(cursor, stack, true);
      }
      return;
    case NODE_MAPPING:
      node_mapping(cursor, stack, false,
                   diagnose ? MappingStaticOptions{}
                            : kernel_globals.mapping_static_options());
      return;
    case NODE_MAPPING_DERIVATIVE:
      if (!is_volume_mask) {
        node_mapping(cursor, stack, true,
                     diagnose ? MappingStaticOptions{}
                              : kernel_globals.mapping_static_options());
      }
      return;
    case NODE_TEXTURE_MAPPING:
      node_texture_mapping(cursor, stack, false, shader_data);
      return;
    case NODE_TEXTURE_MAPPING_DERIVATIVE:
      if (!is_volume_mask) {
        node_texture_mapping(cursor, stack, true, shader_data);
      }
      return;
    case NODE_MIN_MAX:
      node_min_max(cursor, stack);
      return;
    case NODE_VECTOR_MATH:
      node_vector_math(cursor, stack, false,
                       diagnose ? ~0ull : kernel_globals.vector_math_type_mask());
      return;
    case NODE_VECTOR_MATH_DERIVATIVE:
      if (!is_volume_mask) {
        node_vector_math(cursor, stack, true,
                         diagnose ? ~0ull
                                  : kernel_globals.vector_math_type_mask());
      }
      return;
    case NODE_SET_BUMP:
      node_set_bump(
          cursor, stack, transform_state, shader_data,
          (node_feature_mask & kernel_feature_node_bump) != 0u, object_motion,
          diagnose || (node_feature_mask & kernel_feature_node_bump_state) != 0u,
          diagnose || kernel_globals.bump_uses_object_space());
      return;
    case NODE_CLOSURE_SET_NORMAL:
      if ((node_feature_mask & kernel_feature_node_bump) != 0u) {
        node_set_normal(cursor, stack, shader_data);
      }
      return;
    case NODE_ENTER_BUMP_EVAL:
      if ((node_feature_mask & kernel_feature_node_bump_state) != 0u) {
        node_enter_bump_eval(
            cursor, stack, kernel_globals, transform_state, shader_data,
            object_motion,
            diagnose || kernel_globals.surface_attribute_summary()
                            .has_undisplaced_position);
      }
      return;
    case NODE_LEAVE_BUMP_EVAL:
      if ((node_feature_mask & kernel_feature_node_bump_state) != 0u) {
        node_leave_bump_eval(cursor, stack, shader_data);
      }
      return;
    case NODE_SET_DISPLACEMENT:
      node_set_displacement(
          cursor, stack, shader_data,
          (node_feature_mask & kernel_feature_node_bump) != 0u);
      return;
    case NODE_DISPLACEMENT:
      node_displacement(
          cursor, stack, transform_state, shader_data,
          (node_feature_mask & kernel_feature_node_bump) != 0u, object_motion);
      return;
    case NODE_VECTOR_DISPLACEMENT:
      node_vector_displacement(
          cursor, stack, kernel_globals, transform_state, shader_data,
          (node_feature_mask & kernel_feature_node_bump) != 0u, object_motion);
      return;
    case NODE_HSV:
      node_hsv(cursor, stack);
      return;
    case NODE_MATH:
      node_math(cursor, stack,
                diagnose ? ~0ull : kernel_globals.math_type_mask());
      return;
    case NODE_GAMMA:
      node_gamma(cursor, stack);
      return;
    case NODE_BRIGHTCONTRAST:
      node_brightness(cursor, stack);
      return;
    case NODE_WAVELENGTH:
      node_wavelength(cursor, stack, kernel_globals, &shader_data);
      return;
    case NODE_BLACKBODY:
      node_blackbody(cursor, stack, kernel_globals, &shader_data);
      return;
    case NODE_LIGHT_PATH:
      node_light_path(cursor, stack, shader_data, path_state,
                      node_feature_mask);
      return;
    case NODE_OBJECT_INFO:
      if (const auto *services = kernel_globals.info_services()) {
        node_object_info(cursor, stack, *services, shader_data);
      } else {
        if (ctx.advance_inactive_cursor) {
          cursor.advance(2u);
        }
        transition.unsupported();
      }
      return;
    case NODE_PARTICLE_INFO:
      if (const auto *services = kernel_globals.info_services()) {
        node_particle_info(cursor, stack, *services, shader_data);
      } else {
        if (ctx.advance_inactive_cursor) {
          cursor.advance(2u);
        }
        transition.unsupported();
      }
      return;
    case NODE_HAIR_INFO:
      if ((kernel_features & kernel_feature_hair) != 0u) {
        node_hair_info(cursor, stack, kernel_globals.info_services(),
                       shader_data, transition);
      }
      return;
    case NODE_POINT_INFO:
      if ((kernel_features & kernel_feature_pointcloud) != 0u) {
        if (const auto *services = kernel_globals.info_services()) {
          node_point_info(cursor, stack, *services, shader_data);
        } else {
          if (ctx.advance_inactive_cursor) {
            cursor.advance(2u);
          }
          transition.unsupported();
        }
      }
      return;
    case NODE_AMBIENT_OCCLUSION:
      if ((kernel_features & kernel_feature_node_raytrace) != 0u) {
        if ((node_feature_mask & kernel_feature_node_raytrace) == 0u) {
          if (ctx.advance_inactive_cursor) {
            cursor.advance(6u);
          }
        } else if (const auto *services =
                       kernel_globals.ambient_occlusion_services()) {
          node_ambient_occlusion(cursor, stack, *services, shader_data);
        } else {
          if (ctx.advance_inactive_cursor) {
            cursor.advance(6u);
          }
          transition.unsupported();
        }
      }
      return;
    case NODE_BEVEL:
      if ((kernel_features & kernel_feature_node_raytrace) != 0u) {
        if ((node_feature_mask & kernel_feature_node_raytrace) == 0u) {
          if (ctx.advance_inactive_cursor) {
            cursor.advance(2u);
          }
        } else if (const auto *services =
                       kernel_globals.ambient_occlusion_services()) {
          node_bevel(cursor, stack, kernel_globals, transform_state, *services,
                     shader_data, object_motion);
        } else {
          if (ctx.advance_inactive_cursor) {
            cursor.advance(2u);
          }
          transition.unsupported();
        }
      }
      return;
    case NODE_INVERT:
      node_invert(cursor, stack);
      return;
    case NODE_MIX:
      node_mix(cursor, stack, kernel_globals.mix_blend_mask());
      return;
    case NODE_SEPARATE_COLOR:
      node_separate_color(cursor, stack);
      return;
    case NODE_COMBINE_COLOR:
      node_combine_color(cursor, stack);
      return;
    case NODE_SEPARATE_VECTOR:
      node_separate_vector(cursor, stack, false);
      return;
    case NODE_SEPARATE_VECTOR_DERIVATIVE:
      if (!is_volume_mask) {
        node_separate_vector(cursor, stack, true);
      }
      return;
    case NODE_COMBINE_VECTOR:
      node_combine_vector(cursor, stack, false);
      return;
    case NODE_COMBINE_VECTOR_DERIVATIVE:
      if (!is_volume_mask) {
        node_combine_vector(cursor, stack, true);
      }
      return;
    case NODE_VECTOR_ROTATE:
      node_vector_rotate(cursor, stack);
      return;
    case NODE_VECTOR_TRANSFORM:
      node_vector_transform(cursor, stack, transform_state, shader_data,
                            object_motion);
      return;
    case NODE_NORMAL:
      node_normal(cursor, stack);
      return;
    case NODE_NORMAL_MAP:
      node_normal_map(cursor, stack, kernel_globals, transform_state,
                      shader_data, object_motion);
      return;
    case NODE_TANGENT:
      node_tangent(cursor, stack, kernel_globals, transform_state, shader_data,
                   false, object_motion);
      return;
    case NODE_TANGENT_DERIVATIVE:
      if (!is_volume_mask) {
        node_tangent(cursor, stack, kernel_globals, transform_state,
                     shader_data, true, object_motion);
      }
      return;
    case NODE_LIGHT_FALLOFF:
      node_light_falloff(cursor, stack, shader_data);
      return;
    case NODE_IES:
      node_ies(cursor, stack, kernel_globals);
      return;
    case NODE_WIREFRAME:
      node_wireframe(
          cursor, stack, kernel_globals, transform_state, shader_data,
          (kernel_features &
           (kernel_feature_hair | kernel_feature_pointcloud)) != 0u,
          object_motion);
      return;
    case NODE_MAP_RANGE:
      node_map_range(cursor, stack,
                     diagnose ? ~0u : kernel_globals.map_range_type_mask());
      return;
    case NODE_VECTOR_MAP_RANGE:
      node_vector_map_range(
          cursor, stack, diagnose ? ~0u : kernel_globals.map_range_type_mask());
      return;
    case NODE_CLAMP:
      node_clamp(cursor, stack);
      return;
    case NODE_MIX_COLOR:
      node_mix_color(cursor, stack, kernel_globals.mix_blend_mask());
      return;
    case NODE_MIX_FLOAT:
      node_mix_float(cursor, stack);
      return;
    case NODE_MIX_VECTOR:
      node_mix_vector(cursor, stack);
      return;
    case NODE_MIX_VECTOR_NON_UNIFORM:
      node_mix_vector_non_uniform(cursor, stack);
      return;
#if defined(PSYCLES_WITH_LUISA_OSL)
    case NODE_OSL_SCRIPT:
      node_osl_script(cursor, stack, kernel_globals, transform_state,
                      shader_data, path_state, shader_type, kernel_features,
                      node_feature_mask, transition);
      return;
#endif
    default:
      luisa::compute::dsl::unreachable(
          "invalid node in Cycles SVM op dispatcher");
      return;
  }
}

} // namespace psycles::luisa_backend::cycles_svm::detail
