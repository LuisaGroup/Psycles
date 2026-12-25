#pragma once

#include <psycles/render/integrators/integrator.h>

namespace psycles::render::detail {

// Explicit references keep built-ins reachable in static archives.
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_path_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_sppm_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_direct_lighting_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_debug_albedo_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_debug_normal_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_debug_ao_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_bdpt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_pssmlt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_mmlt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_veach_mlt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_gdpt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_restir_pt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin> make_nrc_integrator_plugin() noexcept;
} // namespace psycles::render::detail
