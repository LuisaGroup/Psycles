// SPDX-License-Identifier: Apache-2.0

#include <psycles/render/shaders/closures/pool.h>
#include <psycles/compiler/svm/types.h>
#include <psycles/render/shaders/closures/closure.h>

namespace psycles::render::shaders {
using namespace luisa::compute;
namespace tag=shaders::closure;

using namespace compiler::svm;
static_assert(tag::type_scattering_dielectric==CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID);
static_assert(tag::type_scattering_subsurface==CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID);
static_assert(tag::type_scattering_fresnel_exit==CLOSURE_BSDF_SCATTERING_FRESNEL_EXIT_ID);
static_assert(tag::type_scattering_thin_dielectric==CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID);
static_assert(tag::type_scattering_conductor==CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID);
static_assert(tag::type_scattering_coated_diffuse==CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID);
static_assert(tag::type_scattering_coated_conductor==CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID);
static_assert(tag::type_scattering_fiber==CLOSURE_BSDF_SCATTERING_FIBER_ID);
static_assert(tag::type_scattering_diffuse_transmission==CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID);

// Both the compact (64-byte) and full (80-byte) layouts use two slots.
// Keep the roughness, IOR and auxiliary-slot index at the same offsets as
// the microfacet layout. No type-punning of other fields is required.
void ClosurePool::set_scattering(Expr<unsigned> i,const ScatteringParam &p) noexcept {
    const auto tail=load_word(i,56u);
    store_float(i,32u,p.alpha_u);
    store_float(i,36u,p.alpha_v);
    store_float(i,40u,p.ior);
    store_float3(i,44u,p.tangent);
    store_float(i,60u,p.tilt);
    store_float3(tail,0u,p.primary);
    store_float3(tail,12u,p.secondary);
    store_float3(tail,24u,p.albedo);
    store_float(tail,36u,p.thickness);
    store_float(tail,40u,p.phase_g);
    store_float(tail,44u,p.base_u);
    store_float(tail,48u,p.base_v);
    // The compiler bounds integration counts to positive int32 values.
    // Packing the source flag keeps the two-slot payload unchanged.
    store_word(tail,52u,p.depth|select(0u,0x80000000u,p.from_reflectance));
    store_word(tail,56u,p.samples);
    store_word(tail,60u,p.optical_table);
}
ScatteringParam ClosurePool::scattering(Expr<unsigned> i) const noexcept {
    const auto tail=load_word(i,56u);
    const auto source_depth=load_word(tail,52u);
    return {load_float3(i,44u),load_float(i,32u),load_float(i,36u),load_float(i,40u),load_float(i,60u),
            load_float3(tail,0u),load_float3(tail,12u),load_float3(tail,24u),
            load_float(tail,36u),load_float(tail,40u),load_float(tail,44u),load_float(tail,48u),
            source_depth&0x7fffffffu,load_word(tail,56u),load_word(tail,60u),
            (source_depth&0x80000000u)!=0u};
}

} // namespace psycles::render::shaders
