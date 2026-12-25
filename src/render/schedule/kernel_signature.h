#pragma once

#include <psycles/scene/render.h>
#include "../sensors/program.h"
#include "../integrators/transport/manifold/plugin.h"
#include "../sensors/film/auxiliary.h"

#include <cstdint>
#include <memory>

namespace psycles::render {
class PhotonProvider;
}

namespace psycles::render::detail {

struct SessionKernelSignature {
    CameraProgram camera{};
    bool project_secondary_footprint{};
    bool medium_emission_requires_bounce{};
    bool camera_may_be_inside_volume{false};
    bool next_event_estimation{false};
    bool use_light_tree{false};
    scene::DirectLightSampling direct_light_sampling{
        scene::DirectLightSampling::multiple_importance_sampling};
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
    scene::SpectrumConfig spectrum{};
    bool xyz3_force_collapse{false};
    scene::SamplerConfig sampler{};
    scene::IntegratorConfig integrator_config{};
    std::shared_ptr<const CausticsSolverPlugin> caustics;
    bool sms_unbiased{true};
    std::uint32_t sms_max_trials{8u};
    std::shared_ptr<const PhotonProvider> photon_provider{};
    scene::SppmConfig sppm{};
    std::uint32_t captured_query_pixels{};
    std::uint32_t sppm_pixels{};
    bool sppm_pass{};
    bool sppm_volume_pass{};
    DiagnosticPassStorage diagnostics{};
    bool texture_lod_telemetry_enabled{false};
    bool valid{false};

    [[nodiscard]] bool operator==(
        const SessionKernelSignature &) const noexcept = default;
};

}// namespace psycles::render::detail
