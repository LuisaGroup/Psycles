#pragma once

#include <psycles/compiler/graph/builders/emitters.h>
#include <psycles/compiler/graph/builders/surfaces.h>
#include <psycles/compiler/graph/builders/volumes.h>
#include <psycles/compiler/graph/shader_frontend.h>

#include <string_view>

namespace psycles::compiler {

class DirectMaterialBuilder final : public ShaderGraphFrontend {
public:
    [[nodiscard]] std::string_view frontend_name() const noexcept override {
        return "direct";
    }

    [[nodiscard]] std::string_view
    frontend_description() const noexcept override {
        return "Direct typed C++/Python material builders targeting canonical ShaderGraph";
    }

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

    [[nodiscard]] scene::MaterialDesc build_principled_volume(
        const PrincipledVolumeParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_random_walk_sss(
        const RandomWalkSssParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_emissive(
        const EmissiveMaterialParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_background(
        const BackgroundMaterialParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_dual_background(
        const BackgroundMaterialParams &env_params,
        const BackgroundMaterialParams &cam_params) const;
};

} // namespace psycles::compiler
