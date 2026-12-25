/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */
#include "subsurface_exit.h"

#include "allocation.h"
#include "basic.h"

#include <psycles/core/device/directions.h>
#include <psycles/scene/beam_diffusion.h>
#include <psycles/render/shaders/closures/bsdf_tables.h>
#include <psycles/render/shaders/closures/closure.h>

namespace psycles::render::shaders::detail {
using namespace luisa::compute;
namespace abi = compiler::svm;
namespace closure = ::psycles::render::shaders::closure;

namespace {

void setup_diffusion_exit(ShaderData &sd,const KernelGlobals &kg,Expr<unsigned> table,
                          Expr<luisa::float3> normal) noexcept {
    namespace beam=scene::beam_diffusion;
    auto &pool=*sd.closure;
    const auto a=bsdf_allocate(sd,make_float3(1.f));
    const Bool valid=pool.allocate_extra(a,1u);
    $if(valid) {
        const UInt offset=shaders::closure::bsdf_lut::total_size+table-1u;
        const Float eta=kg.bsdf_lut_data(offset+unsigned(beam::ior));
        const Float norm=kg.bsdf_lut_data(offset+unsigned(beam::exit_normalization));
        const auto t=core::sampling::make_orthonormals(normal).tangent;
        pool.set_type(a.index,closure::type_scattering_fresnel_exit);
        pool.set_normal(a.index,normal);
        pool.set_scattering(a.index,{t,1.f,1.f,eta,0.f,make_float3(1.f),make_float3(0.f),
                                    make_float3(0.f),norm,0.f,0.f,0.f,0u,0u,0u});
        sd.flag|=shader_data_bsdf|shader_data_bsdf_has_eval;
    };
}

} // namespace

Bool surface_shader_material_eval_required(Expr<bool> subsurface_exit,
                                           Expr<std::uint32_t> flags) noexcept {
  return (!subsurface_exit) |
         ((flags & static_cast<std::uint32_t>(abi::SD_HAS_BSSRDF_BUMP)) != 0u);
}

void subsurface_shader_data_setup(ShaderData &sd,const KernelGlobals *kg,
                                  Expr<unsigned> diffusion_table) noexcept {
  auto &pool = *sd.closure;
  Float3 normal = sd.N;
  $if((sd.flag & static_cast<std::uint32_t>(abi::SD_HAS_BSSRDF_BUMP)) != 0u) {
    // Cycles surface_shader_bssrdf_normal: ordered weighted reduction over
    // BSSRDFs only. Use abs(average(weight)), not average(abs(weight)).
    Float3 sum = make_float3(0.0f);
    UInt index = 0u;
    $while(index < pool.count()) {
      const auto common = pool.common(index);
      $if(closure::is_bssrdf(common.type) | (common.type==closure::type_scattering_subsurface)) {
        sum += common.N * abs((common.weight.x + common.weight.y +
                               common.weight.z) / 3.0f);
      };
      index += 1u;
    };
    $if(any(sum != make_float3(0.0f))) { normal = normalize(sum); };
  };
  sd.flag &= ~static_cast<std::uint32_t>(abi::SD_CLOSURE_FLAGS);
  pool.reset();
  if (kg) {
    $if(diffusion_table!=0u) { setup_diffusion_exit(sd,*kg,diffusion_table,normal); }
    $else { diffuse_setup(sd, normal, make_float3(1.0f)); };
  } else {
    diffuse_setup(sd, normal, make_float3(1.0f));
  }
}
} // namespace psycles::render::shaders::detail
