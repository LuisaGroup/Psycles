#pragma once

#include <cstdint>
#include <optional>

#include <psycles/core/device/types.h>
#include <psycles/scene/abi.h>
#include <psycles/scene/surface.h>
#include <psycles/render/spectra/spectrum.h>

namespace psycles::render {

using namespace core::device::types;

using scene::event_diffuse;
using scene::event_glossy;
using scene::event_none;
using scene::event_reflection;
using scene::event_singular;
using scene::event_subsurface;
using scene::event_transmission;
using scene::event_transparent;
using scene::SurfaceEvent;
using scene::TransportMode;

struct SurfacePoint {
    Float3 position;
    Float3 object_position;
    Float3 object_location;
    Float3 generated;
    Float3 geometric_normal;
    Float3 shading_normal;
    Float3 object_shading_normal;
    Float tangent_sign;
    Float3 dpdu;
    Float3 dpdv;
    Float3 dPdx;
    Float3 dPdy;
    Float3 object_dPdx;
    Float3 object_dPdy;
    Float3 incoming;
    Float2 uv;
    UInt geometry_index;
    Float2 barycentric;
    Float2 barycentric_dx;
    Float2 barycentric_dy;
    UInt instance_id;
    UInt primitive_id;
    UInt parameter_block;
    Float object_random;
    UInt particle_index;
    Float random_per_island;
    Bool triangle_smooth;
    Bool is_curve;
    UInt ray_visibility;
    UInt ray_events;
    UInt ray_depth;
    UInt diffuse_depth;
    UInt glossy_depth;
    UInt transparent_depth;
    UInt transmission_depth;
    Float ray_length;
    Float time;
    Bool use_bump_map_correction;
    Bool back_facing;
    UInt phasetree_phase_id{255u};
    UInt phasetree_inner_phase_id{255u};
    Float phasetree_phase_proximity{1.0f};
    Float3 phasetree_object_p{make_float3(0.0f)};
    Float phasetree_sculpt_depth{0.0f};
    Float phasetree_glaze_thickness{0.0f};
    Float phasetree_groove_depth{0.0f};
};

struct SurfaceQuery {
    UInt lobe_mask;
    UInt transport_mode;
    Float glossy_filter_roughness;
    Bool reflective_caustics{true};
    Bool refractive_caustics{true};
    Bool subsurface_exit{false};
    Float3 subsurface_normal{make_float3(0.0f, 0.0f, 1.0f)};
};

struct SurfaceLightQuery {
    SurfaceQuery surface;
    UInt shader_flags;
};

enum class SurfaceBssrdfMethod : std::uint32_t {
    burley,
    random_walk,
    random_walk_legacy,
    random_walk_skin,
    beam_diffusion
};

// Cycles kernel/types.h::MAX_CLOSURE.
inline constexpr std::uint32_t
    maximum_surface_closure_capacity = 64u;

struct SurfacePopulationQuery {
    Expr<bool> emission_reflective_caustics;
    Expr<bool> reflective_caustics;
    Expr<bool> refractive_caustics;
    Expr<float> glossy_filter_roughness;
    Expr<bool> include_runtime_flags;
    Expr<bool> include_aov;
};

struct SurfaceEvaluation {
    Float3 f;
    Float pdf;
    Float3 diffuse_f;
    Float3 glossy_f;
    Float diffuse_pdf;
    Float average_roughness_squared;
    UInt events;
    std::optional<SampledSpectrum> spectral_f{};
    std::optional<SampledSpectrum> spectral_diffuse_f{};
    std::optional<SampledSpectrum> spectral_glossy_f{};
    std::optional<SampledSpectrum> spectral_lane_pdf{};
    std::optional<Bool> spectral_terminated_secondary{};

    [[nodiscard]] static SurfaceEvaluation zero(
        const SpectrumInstance *spectrum = nullptr,
        bool scene_has_dispersive = false) noexcept {
        SurfaceEvaluation out{
            .f = make_float3(0.0f),
            .pdf = 0.0f,
            .diffuse_f = make_float3(0.0f),
            .glossy_f = make_float3(0.0f),
            .diffuse_pdf = 0.0f,
            .average_roughness_squared = 0.0f,
            .events = static_cast<std::uint32_t>(event_none)};
        if (spectrum != nullptr && spectrum->is_spectral()) {
            const auto dim = spectrum->dimension();
            out.spectral_f.emplace(SampledSpectrum::zero(dim));
            out.spectral_diffuse_f.emplace(SampledSpectrum::zero(dim));
            out.spectral_glossy_f.emplace(SampledSpectrum::zero(dim));
            out.spectral_terminated_secondary.emplace(false);
            if (spectrum->needs_rough_dispersion_lane_pdf(
                    scene_has_dispersive)) {
                out.spectral_lane_pdf.emplace(SampledSpectrum::zero(dim));
            }
        }
        return out;
    }
};

struct SurfaceSample {
    SurfaceEvaluation evaluation;
    Float3 wi;
    Float eta;
    Float2 roughness;
    UInt runtime_flags;
    UInt bssrdf_method;
    Float3 bssrdf_radius;
    Float3 bssrdf_albedo;
    Float3 bssrdf_normal;
    Float bssrdf_ior;
    Float bssrdf_roughness;
    Float bssrdf_anisotropy;
    UInt bssrdf_table{0u};
    Bool valid;

    [[nodiscard]] static SurfaceSample zero(
        const SpectrumInstance *spectrum = nullptr,
        bool scene_has_dispersive = false) noexcept {
        return {
            .evaluation =
                SurfaceEvaluation::zero(spectrum, scene_has_dispersive),
            .wi = make_float3(0.0f, 0.0f, 1.0f),
            .eta = 1.0f,
            .roughness = make_float2(0.0f),
            .runtime_flags = 0u,
            .bssrdf_method = static_cast<std::uint32_t>(
                SurfaceBssrdfMethod::random_walk),
            .bssrdf_radius = make_float3(0.0f),
            .bssrdf_albedo = make_float3(0.0f),
            .bssrdf_normal = make_float3(0.0f, 0.0f, 1.0f),
            .bssrdf_ior = 1.4f,
            .bssrdf_roughness = 1.0f,
            .bssrdf_anisotropy = 0.0f,
            .valid = false};
    }
};

struct SurfaceClosureTrace {
    UInt count;
    UInt runtime_flags;
    UInt index;
    UInt type;
    Float sample_weight;
    Float3 weight;
    Float3 normal;
    Bool valid;

    [[nodiscard]] static SurfaceClosureTrace zero(
        Expr<std::uint32_t> requested_index = 0u) noexcept {
        return {
            .count = 0u,
            .runtime_flags = 0u,
            .index = requested_index,
            .type = 0u,
            .sample_weight = 0.0f,
            .weight = make_float3(0.0f),
            .normal = make_float3(0.0f, 0.0f, 1.0f),
            .valid = false};
    }
};

struct SurfaceSampleTrace {
    SurfaceSample sample;
    UInt closure_index;
    UInt closure_type;
    Float closure_sample_weight;
    Float selection_rescaled;
    Float3 closure_weight;
    Float3 closure_normal;
    Bool closure_valid;

    [[nodiscard]] static SurfaceSampleTrace zero(
        const SpectrumInstance *spectrum = nullptr,
        bool scene_has_dispersive = false) noexcept {
        return {
            .sample = SurfaceSample::zero(spectrum, scene_has_dispersive),
            .closure_index = 0u,
            .closure_type = 0u,
            .closure_sample_weight = 0.0f,
            .selection_rescaled = 0.0f,
            .closure_weight = make_float3(0.0f),
            .closure_normal = make_float3(0.0f, 0.0f, 1.0f),
            .closure_valid = false};
    }
};

struct SurfaceAov {
    Float3 albedo;
    Float3 glossy_albedo;
    Float3 transmission_albedo;
    Float2 roughness;
    Float3 normal;
    Float3 transparency;
};

struct SurfacePreparation {
    Float3 emission;
    Float3 shading_normal;
    UInt runtime_flags;
    SurfaceAov aov;
    std::optional<SampledSpectrum> spectral_emission{};

    [[nodiscard]] static SurfacePreparation zero(
        const SurfacePoint &point,
        const SpectrumInstance *spectrum = nullptr) noexcept {
        SurfacePreparation out{
            .emission = make_float3(0.0f),
            .shading_normal = point.shading_normal,
            .runtime_flags = 0u,
            .aov = {
                .albedo = make_float3(0.0f),
                .glossy_albedo = make_float3(0.0f),
                .transmission_albedo = make_float3(0.0f),
                .roughness = make_float2(0.0f),
                .normal = point.shading_normal,
                .transparency = make_float3(0.0f)}};
        if (spectrum != nullptr && spectrum->is_spectral()) {
            out.spectral_emission.emplace(spectrum->zero());
        }
        return out;
    }
};

}// namespace psycles::render

LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::SurfacePoint)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::SurfaceQuery)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::SurfaceLightQuery)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::SurfaceEvaluation)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::SurfaceSample)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::SurfaceClosureTrace)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::SurfaceSampleTrace)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::SurfaceAov)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::SurfacePreparation)
