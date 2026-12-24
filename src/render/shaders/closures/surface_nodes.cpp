/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-FileCopyrightText: 2023 Blender Authors
 * SPDX-License-Identifier: Apache-2.0 */

#include "surface_nodes.h"

#include "../../surfaces/bssrdf.h"
#include "../../surfaces/microfacet_closure.h"
#include "../../surfaces/sheen.h"
#include "../../surfaces/toon.h"

#include <psycles/platform/directions.h>
#include <psycles/platform/native_vector_math.h>
#include <psycles/render/integrators/transport/state.h>
#include <psycles/render/shaders/closures/closure.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::cycles_svm::detail {

using namespace luisa::compute;
using namespace compiler::cycles_svm;
using platform::vector_math::average;
using platform::vector_math::is_zero;
namespace tag = shaders::closure;

void node_bssrdf(Cursor &cursor, Stack &stack, Expr<std::uint32_t> type,
                 Expr<luisa::float3> closure_weight, Expr<float> mix_weight,
                 ShaderData &shader_data, const PathState &path_state) noexcept {
  const auto radius_x = cursor.word();
  const auto radius_y = cursor.word();
  const auto radius_z = cursor.word();
  const auto scale_input = cursor.word();
  const auto ior_input = cursor.word();
  const auto anisotropy_input = cursor.word();
  const auto roughness_input = cursor.word();
  const auto normal_packed = cursor.word();
  const auto normal_offset = cursor.byte(normal_packed, 0u);
  auto normal =
      stack_load_float3_default(stack, normal_offset, shader_data.N);
  normal = platform::vector_math::safe_normalize_nonzero_or(normal, shader_data.N);

  const auto radius = max(
      stack_load_input_float3(stack, radius_x, radius_y, radius_z) *
          stack_load_input_float(stack, scale_input),
      make_float3(0.0f));
  bssrdf_setup(
      shader_data, path_state, type, closure_weight * mix_weight, radius,
      closure_weight,
      maybe_ensure_valid_specular_reflection(shader_data, normal),
      clamp(stack_load_input_float(stack, roughness_input), 0.0f, 1.0f),
      stack_load_input_float(stack, ior_input),
      stack_load_input_float(stack, anisotropy_input));
}

void node_hair(Cursor &cursor, Stack &stack, Expr<std::uint32_t> type,
               Expr<luisa::float3> closure_weight, Expr<float> mix_weight,
               ShaderData &shader_data) noexcept {
  /* svm_node_get consumes the complete typed payload before bsdf_alloc. This
   * is observable when the weight is cut off or the closure pool is full. */
  const auto roughness1_input = cursor.word();
  const auto roughness2_input = cursor.word();
  const auto offset_input = cursor.word();
  const auto tangent_packed = cursor.word();
  if (shader_data.closure == nullptr) {
    return;
  }
  const auto tangent_offset = cursor.byte(tangent_packed, 0u);

  const auto allocated =
      bsdf_allocate(shader_data, closure_weight * mix_weight);
  $if(allocated.valid) {
    auto &pool = *shader_data.closure;
    const auto normal =
        maybe_ensure_valid_specular_reflection(shader_data, shader_data.N);
    const auto roughness1 = stack_load_input_float(stack, roughness1_input);
    const auto roughness2 = stack_load_input_float(stack, roughness2_input);
    Float offset = -stack_load_input_float(stack, offset_input);
    Float3 tangent;

    $if(tangent_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      tangent = platform::vector_math::normalize_unchecked(stack_load_float3(stack, tangent_offset));
    }
    $elif((shader_data.type & primitive_curve) == 0u) {
      tangent = platform::vector_math::normalize_unchecked(shader_data.dPdv);
      offset = 0.0f;
    }
    $else { tangent = platform::vector_math::normalize_unchecked(shader_data.dPdu); };

    pool.set_type(allocated.index, type);
    pool.set_normal(allocated.index, normal);
    pool.set_hair_param(allocated.index,
                        {.T = tangent,
                         .roughness1 = clamp(roughness1, 0.001f, 1.0f),
                         .roughness2 = clamp(roughness2, 0.001f, 1.0f),
                         .offset = offset});
    shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval;
    $if(type == static_cast<std::uint32_t>(CLOSURE_BSDF_HAIR_TRANSMISSION_ID)) {
      shader_data.flag |= shader_data_bsdf_has_transmission;
    };
  };
}

void node_measured(const KernelGlobals &globals, Cursor &cursor, Stack &stack,
                   Expr<luisa::float3> weight, Expr<float> mix_weight,
                   ShaderData &sd, const PathState &path) noexcept {
    const auto offset=cursor.word();
    const auto normal=cursor.word();
    if (sd.closure==nullptr) { return; }
    const Bool indirect_diffuse=(path.visibility & path_ray_visibility_diffuse)!=0u;
    $if(globals.caustics_reflective() | !indirect_diffuse) {
        const auto allocated=bsdf_allocate(sd,weight*mix_weight);
        $if(allocated.valid) {
            const auto n=stack_load_float3_default(stack,cursor.byte(normal,0u),sd.N);
            sd.closure->set_normal(allocated.index,platform::vector_math::safe_normalize_nonzero_or(n,sd.N));
            // A zero byte denotes an omitted tangent in the original table
            // layout. Keep the decoded slot literal in statically compiled
            // graphs so DirectJit never needs a dynamic stack read.
            const auto packed=cursor.byte(normal,1u);
            const auto tangent=[&]() -> Expr<std::uint32_t> {
                if (const auto value=platform::try_const_uint(packed)) { return (*value-1u)&255u; }
                return (packed-1u)&255u;
            }();
            sd.closure->set_measured(allocated.index,offset,
                stack_load_float3_default(stack,tangent,make_float3(0.f)));
            sd.closure->set_type(allocated.index,shaders::closure::type_measured);
            sd.flag|=shader_data_bsdf | shader_data_bsdf_has_eval;
        };
    };
}

void node_ray_portal(Cursor &cursor, Stack &stack,
                     Expr<luisa::float3> closure_weight, Expr<float> mix_weight,
                     ShaderData &shader_data) noexcept {
  const auto direction_x = cursor.word();
  const auto direction_y = cursor.word();
  const auto direction_z = cursor.word();
  const auto position_packed = cursor.word();
  const auto position_offset = cursor.byte(position_packed, 0u);

  const Float3 weight = closure_weight * mix_weight;
  const Float3 position =
      stack_load_float3_default(stack, position_offset, shader_data.P);
  Float3 direction =
      stack_load_input_float3(stack, direction_x, direction_y, direction_z);
  const Float sample_weight = abs(average(weight));

  /* bsdf_ray_portal_setup uses direct closure_alloc rather than bsdf_alloc:
   * signed weights remain intact, and extinction changes before a possible
   * capacity failure. Keep the source comparison form so NaN is rejected. */
  $if(sample_weight >= CLOSURE_WEIGHT_CUTOFF) {
    shader_data.closure_transparent_extinction += weight;
    if (shader_data.closure != nullptr) {
      auto &pool = *shader_data.closure;
      const auto allocated = pool.allocate(
          static_cast<std::uint32_t>(CLOSURE_BSDF_RAY_PORTAL_ID), weight);
      $if(allocated.valid) {
        $if(is_zero(direction)) { direction = -shader_data.wi; };
        pool.set_sample_weight_and_normal(allocated.index, sample_weight,
                                          shader_data.N);
        pool.set_ray_portal_param(
            allocated.index,
            {.P = position,
             .D = platform::vector_math::safe_normalize_nonzero(direction)});
        shader_data.flag |= shader_data_bsdf | shader_data_ray_portal;
      };
    }
  };
}

void node_scattering(Cursor &cursor,Stack &stack,Expr<unsigned> type,
                     Expr<luisa::float3> weight,Expr<float> mix,ShaderData &sd,
                     Expr<unsigned> path_flags) noexcept {
    auto read3=[&]() {
        const auto x=cursor.word(),y=cursor.word(),z=cursor.word();
        return stack_load_input_float3(stack,x,y,z);
    };
    auto read=[&](){return stack_load_input_float(stack,cursor.word());};
    const Float3 primary=read3(),secondary=read3(),albedo=read3();
    Float alpha_u=read(),alpha_v=read(),base_u=read(),base_v=read();
    const Float ior=read(),thickness=read(),phase_g=read(),tilt=read();
    const auto depth=cursor.word(),samples=cursor.word(),optical=cursor.word(),packed=cursor.word();
    if (!sd.closure) { return; }
    auto &pool=*sd.closure;
    const auto a=bsdf_allocate(sd,weight*mix);
    const Bool valid=pool.allocate_extra(a,1u);
    $if(valid) {
        const auto normal=stack_load_float3_default(stack,cursor.byte(packed,0u),sd.N);
        const auto tangent=stack_load_float3_default(stack,cursor.byte(packed,1u),sd.dPdu);
        const auto n=platform::vector_math::safe_normalize_nonzero_or(normal,sd.N);
        const auto t=platform::vector_math::safe_normalize_nonzero_or(
            tangent-dot(tangent,n)*n,platform::sampling::make_orthonormals(n).tangent);
        const Bool back=(sd.flag&shader_data_backfacing)!=0u;
        const Bool glass=(type==tag::type_scattering_dielectric)|(type==tag::type_scattering_subsurface);
        const Bool thin=type==tag::type_scattering_thin_dielectric;
        const Bool diffuse=type==tag::type_scattering_diffuse_transmission;
        const Float e=select(1.f,ior,ior>0.f);
        const Float eta=select(e,1.f/e,glass&back);
        const Bool from_reflectance=cursor.byte(packed,2u)!=0u;
        // Apply the integrator's optional regularization to the resolved
        // GGX axes before deciding whether this closure is delta. Evaluation,
        // sampling and PDFs all consume the same, once-adjusted values.
        const Bool regularize=(cursor.byte(packed,3u)!=0u) &
            ((path_flags & integrators::transport::state::flag_uncorrelated_footprint)!=0u);
        const auto adjusted=[](Float a) {
            return select(a,clamp(2.f*a,.1f,.3f),a<.3f);
        };
        $if(regularize) {
            alpha_u=adjusted(alpha_u);
            alpha_v=adjusted(alpha_v);
            $if(type==tag::type_scattering_coated_conductor) {
                base_u=adjusted(base_u);
                base_v=adjusted(base_v);
            };
        };
        pool.set_type(a.index,type);
        pool.set_normal(a.index,n);
        pool.set_scattering(a.index,{t,alpha_u,alpha_v,eta,tilt,primary,secondary,
            clamp(albedo,0.f,1.f),max(thickness,1.e-20f),clamp(phase_g,-1.f,1.f),
            base_u,base_v,depth,samples,optical,from_reflectance});
        sd.flag|=shader_data_bsdf;
        $if(type==tag::type_scattering_subsurface) { sd.flag|=unsigned(SD_BSSRDF); };
        const Bool smooth=luisa::compute::max(alpha_u,alpha_v)<1.e-3f;
        const Bool delta=thin | (glass&(smooth|(eta==1.f))) |
                         ((type==tag::type_scattering_conductor)&smooth);
        $if(!delta) { sd.flag|=shader_data_bsdf_has_eval; };
        $if(glass|thin|diffuse|(type==tag::type_scattering_fiber)) {
            sd.flag|=shader_data_bsdf_has_transmission;
        };
    };
}

void node_sheen(const KernelGlobals &kernel_globals, Cursor &cursor,
                Stack &stack, Expr<std::uint32_t> type,
                Expr<luisa::float3> closure_weight, Expr<float> mix_weight,
                ShaderData &shader_data) noexcept {
  const auto roughness_input = cursor.word();
  const auto normal_packed = cursor.word();
  if (shader_data.closure == nullptr) {
    return;
  }
  const auto const_type = platform::try_const_uint(type);
  const auto usage = kernel_globals.closure_usage();
  const bool may_sheen =
      (!const_type.has_value() ||
       *const_type == static_cast<std::uint32_t>(CLOSURE_BSDF_SHEEN_ID)) &&
      ((usage.surface_closure_mask &
        ClosureUsage::bit(CLOSURE_BSDF_SHEEN_ID)) != 0ull);
  const bool may_velvet =
      (!const_type.has_value() ||
       *const_type != static_cast<std::uint32_t>(CLOSURE_BSDF_SHEEN_ID)) &&
      ((usage.surface_closure_mask &
        ClosureUsage::bit(CLOSURE_BSDF_ASHIKHMIN_VELVET_ID)) != 0ull);
  if (!may_sheen && !may_velvet) {
    return;
  }
  const auto normal_offset = cursor.byte(normal_packed, 0u);
  auto normal =
      stack_load_float3_default(stack, normal_offset, shader_data.N);
  normal = platform::vector_math::safe_normalize_nonzero_or(normal, shader_data.N);

  const auto allocated =
      bsdf_allocate(shader_data, closure_weight * mix_weight);
  $if(allocated.valid) {
    const auto roughness =
        clamp(stack_load_input_float(stack, roughness_input), 0.0f, 1.0f);
    const auto emit_sheen = [&] noexcept {
      sheen_setup(kernel_globals, shader_data, allocated.index, normal, roughness);
    };
    const auto emit_velvet = [&] noexcept {
      velvet_setup(shader_data, allocated.index, normal, roughness);
    };
    if (may_sheen && may_velvet) {
      $if(type == static_cast<std::uint32_t>(CLOSURE_BSDF_SHEEN_ID)) {
        emit_sheen();
      }
      $else { emit_velvet(); };
    } else if (may_sheen) {
      emit_sheen();
    } else {
      emit_velvet();
    }
  };
}

void node_toon(const KernelGlobals &kernel_globals, Cursor &cursor,
               Stack &stack, Expr<std::uint32_t> type,
               Expr<luisa::float3> closure_weight, Expr<float> mix_weight,
               ShaderData &shader_data, const PathState &path_state) noexcept {
  /* svm_node_get advances over the complete typed record before Cycles tests
   * the Glossy-caustics branch. Preserve that cursor transition even when no
   * closure is allocated. */
  const auto size_input = cursor.word();
  const auto smooth_input = cursor.word();
  const auto normal_packed = cursor.word();
  if (shader_data.closure == nullptr) {
    return;
  }

  const Bool glossy =
      type == static_cast<std::uint32_t>(CLOSURE_BSDF_GLOSSY_TOON_ID);
  const Bool diffuse_visibility =
      (path_state.visibility & path_ray_visibility_diffuse) != 0u;
  const Bool active =
      !glossy | kernel_globals.caustics_reflective() | !diffuse_visibility;

  $if(active) {
    const auto normal_offset = cursor.byte(normal_packed, 0u);
    auto normal =
        stack_load_float3_default(stack, normal_offset, shader_data.N);
    normal =
        platform::vector_math::safe_normalize_nonzero_or(normal, shader_data.N);

    const auto allocated =
        bsdf_allocate(shader_data, closure_weight * mix_weight);
    $if(allocated.valid) {
      const auto size = stack_load_input_float(stack, size_input);
      const auto smooth = stack_load_input_float(stack, smooth_input);
      toon_setup(shader_data, allocated.index, type, normal, size, smooth);
    };
  };
}

} // namespace psycles::render::cycles_svm::detail
