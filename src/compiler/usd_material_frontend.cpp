#include "usd_material_lowering.h"

namespace psycles::compiler {

UsdShaderNode *UsdShaderNetwork::find_node(std::string_view node_name) noexcept {
    for (auto &node : nodes) {
        if (node.name == node_name) {
            return &node;
        }
    }
    return nullptr;
}

const UsdShaderNode *UsdShaderNetwork::find_node(
    std::string_view node_name) const noexcept {
    for (const auto &node : nodes) {
        if (node.name == node_name) {
            return &node;
        }
    }
    return nullptr;
}

UsdShaderNode &UsdShaderNetwork::add_node(
    std::string name,
    std::string shader_id) {
    nodes.push_back(UsdShaderNode{
        .name = std::move(name),
        .shader_id = std::move(shader_id),
        .inputs = {}});
    return nodes.back();
}

using namespace usd_lowering;

ShaderFrontendResult UsdMaterialFrontend::lower(
    const UsdShaderNetwork &network,
    const UsdImageResolver &image_resolver) const {
    return lower(network, image_resolver, UsdMaterialLowerOptions{});
}

ShaderFrontendResult UsdMaterialFrontend::lower(
    const UsdShaderNetwork &network,
    const UsdImageResolver &image_resolver,
    const UsdMaterialLowerOptions &options) const {
    ShaderFrontendResult out;
    if (!network.surface_output && !network.volume_output) {
        out.diagnostics.push_back(ShaderFrontendDiagnostic{
            .message = "USD shader network has no surface_output or volume_output",
            .node_name = network.material_name,
            .input_name = "outputs:surface"});
        return out;
    }

    UsdLoweringContext ctx{network, image_resolver, options};
    bool has_surface = false;
    bool has_volume = false;

    if (network.surface_output) {
        const auto *surf_node = network.find_node(network.surface_output->node);
        if (surf_node == nullptr) {
            out.diagnostics.push_back(ShaderFrontendDiagnostic{
                .message = "USD surface_output references missing node '" +
                           network.surface_output->node + "'",
                .node_name = network.surface_output->node,
                .input_name = "outputs:surface"});
            return out;
        }
        const auto &sid = surf_node->shader_id;
        if (sid == "PxrVolume") {
            if (const auto vol_ref = ctx.lower_pxr_volume(*surf_node)) {
                ctx.graph.set_root(ShaderDomain::volume, *vol_ref);
                has_volume = true;
            }
        } else {
            std::optional<OutputRef> root_ref;
            if (sid == "UsdPreviewSurface") {
                root_ref = ctx.lower_preview_surface(*surf_node);
            } else if (sid == "PxrDisneyBsdf") {
                root_ref = ctx.lower_pxr_disney_bsdf(*surf_node);
            } else if (sid == "PxrSurface") {
                root_ref = ctx.lower_pxr_surface(*surf_node);
            } else if (is_materialx_surface(sid)) {
                root_ref = ctx.lower_materialx_terminal(*surf_node);
            } else if (sid == "ND_osl_script" || sid == "osl_script") {
                if (const auto osl_id = ctx.add_osl_script_node(*surf_node, true)) {
                    const std::string out_sock =
                        network.surface_output->output.empty()
                            ? std::string{"BSDF"}
                            : network.surface_output->output;
                    root_ref = OutputRef{.node = *osl_id, .socket = out_sock};
                }
            } else if (sid == "OmniPBR") {
                root_ref = ctx.lower_omni_pbr(*surf_node);
            } else if (sid == "OmniGlass" || sid == "OmniGlass_Opacity") {
                root_ref = ctx.lower_omni_glass(*surf_node, sid == "OmniGlass_Opacity");
            } else if (sid == "OmniSurface" || sid.starts_with("OmniSurface_")) {
                root_ref = ctx.lower_omni_surface(*surf_node);
            } else if (sid == "OmniProject_Environment" ||
                       sid == "OmniProject_Environment_SuperResolution") {
                root_ref = ctx.lower_omni_project_environment(*surf_node);
            } else {
                ctx.add_error(
                    "Unsupported USD surface shaderId '" + sid + "'",
                    surf_node->name,
                    "info:id");
            }
            if (root_ref) {
                ctx.graph.set_root(ShaderDomain::surface, *root_ref);
                has_surface = true;
            }
        }
    }

    if (network.volume_output && !has_volume) {
        const auto *vol_node = network.find_node(network.volume_output->node);
        if (vol_node == nullptr) {
            ctx.add_error(
                "USD volume_output references missing node '" +
                    network.volume_output->node + "'",
                network.volume_output->node,
                "outputs:volume");
        } else if (vol_node->shader_id == "PxrVolume") {
            if (const auto vol_ref = ctx.lower_pxr_volume(*vol_node)) {
                ctx.graph.set_root(ShaderDomain::volume, *vol_ref);
                has_volume = true;
            }
        } else {
            ctx.add_error(
                "Unsupported USD volume shaderId '" + vol_node->shader_id + "'",
                vol_node->name,
                "info:id");
        }
    }

    if (!ctx.diagnostics.empty() || (!has_surface && !has_volume)) {
        out.diagnostics = std::move(ctx.diagnostics);
        return out;
    }

    contract::MaterialDesc material;
    material.name = network.material_name;
    material.shader = std::move(ctx.graph);
    material.dispersion_abbe = ctx.dispersion_abbe;
    material.emission_sampling = ctx.emission_sampling;
    return validate_material_graph(std::move(material));
}

}// namespace psycles::compiler
