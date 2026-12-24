#pragma once

#include <psycles/scene/render.h>
#include "../transport/caustics/plugin.h"

#include <cstdint>

namespace psycles::luisa_backend::detail {

struct SessionKernelSignature {
    contract::CameraProjection camera_projection{contract::CameraProjection::perspective};
    contract::CameraModelKind camera_model{contract::CameraModelKind::standard};
    bool camera_dispersion{};
    bool piecewise_filter{};
    bool project_secondary_footprint{};
    bool medium_emission_requires_bounce{};
    bool camera_depth_of_field{false};
    std::uint32_t camera_aperture_blades{};
    float camera_aperture_rotation{};
    bool camera_may_be_inside_volume{false};
    bool next_event_estimation{false};
    bool use_light_tree{false};
    contract::DirectLightSampling direct_light_sampling{
        contract::DirectLightSampling::multiple_importance_sampling};
    bool nee_ris_enabled{false};
    bool nee_ris_adaptive{false};
    bool reflective_caustics{true};
    bool refractive_caustics{true};
    bool has_filter_glossy{false};
    std::uint32_t surface_reflection_limit{};
    bool ambient_occlusion_bounce_approximation{false};
    bool transparent_background{false};
    std::uint32_t transparent_max_bounces{8u};
    std::uint32_t wavefront_frame_capacity{1u};
    contract::SpectrumConfig spectrum{};
    bool xyz3_force_collapse{false};
    contract::SamplerConfig sampler{};
    contract::IntegratorConfig integrator_config{};
    std::shared_ptr<const CausticsSolverPlugin> caustics;
    bool sms_unbiased{true};
    std::uint32_t sms_max_trials{8u};
    contract::SppmConfig sppm{};
    std::uint32_t captured_query_pixels{};
    std::uint32_t sppm_pixels{};
    bool sppm_pass{};
    bool sppm_volume_pass{};
    bool diagnostic_aovs_enabled{false};
    bool camera_depth_pass{};
    bool camera_position_pass{};
    bool texture_lod_telemetry_enabled{false};
    bool valid{false};

    [[nodiscard]] bool operator==(
        const SessionKernelSignature &) const noexcept = default;
};

}// namespace psycles::luisa_backend::detail
