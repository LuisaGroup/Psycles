#pragma once

#include <psycles/compiler/graph/surfaces/diffuse.h>
#include <psycles/compiler/graph/surfaces/interfaces.h>
#include <psycles/compiler/graph/surfaces/principled.h>
#include <psycles/scene/scene.h>

namespace psycles::compiler {

class SurfaceBuilder {
public:
    [[nodiscard]] scene::MaterialDesc build_pbr(
        const PbrMaterialParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_diffuse(
        const DiffuseMaterialParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_dispersive_glass(
        const DispersiveGlassParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_conductor(
        const ConductorMaterialParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_thin_film(
        const ThinFilmMaterialParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_random_walk_sss(
        const RandomWalkSssParams &params) const;
};

} // namespace psycles::compiler
