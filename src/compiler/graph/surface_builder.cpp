#include <psycles/compiler/graph/surface_builder.h>

#include <algorithm>
#include <utility>

namespace psycles::compiler {
namespace {

template<class Params>
scene::MaterialDesc material(const Params &params,
                             scene::OutputRef (*build)(scene::ShaderGraph &, const Params &),
                             float dispersion_abbe = 0.0f) {
    scene::ShaderGraph graph;
    graph.set_root(scene::ShaderDomain::surface, build(graph, params));
    return {.name = params.name,
            .shader = std::move(graph),
            .dispersion_abbe = std::max(dispersion_abbe, 0.0f)};
}

} // namespace

scene::MaterialDesc SurfaceBuilder::build_pbr(
    const PbrMaterialParams &params) const {
    return material(params, surfaces::principled, params.dispersion_abbe);
}

scene::MaterialDesc SurfaceBuilder::build_diffuse(
    const DiffuseMaterialParams &params) const {
    return material(params, surfaces::diffuse);
}

scene::MaterialDesc SurfaceBuilder::build_dispersive_glass(
    const DispersiveGlassParams &params) const {
    return material(params, surfaces::glass, params.abbe_number);
}

scene::MaterialDesc SurfaceBuilder::build_conductor(
    const ConductorMaterialParams &params) const {
    return material(params, surfaces::conductor);
}

scene::MaterialDesc SurfaceBuilder::build_thin_film(
    const ThinFilmMaterialParams &params) const {
    return material(params, surfaces::thin_film,
                    params.metallic_substrate ? 0.0f : params.dispersion_abbe);
}

scene::MaterialDesc SurfaceBuilder::build_random_walk_sss(
    const RandomWalkSssParams &params) const {
    return material(params, surfaces::random_walk);
}

} // namespace psycles::compiler
