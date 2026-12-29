include_guard(GLOBAL)

# Partition acceptance CTest suites into fast (default per-commit) and full
# (stage-completion) labels so routine iterations validate core contracts in
# minutes while still running every heavy multi-integrator suite at stage gates.
get_directory_property(_psycles_registered_tests TESTS)

set(_psycles_fast_test_regex
    "^(psycles_wavefront_step|psycles\\.(lint|lint_rules|source_size|luisa_shader_performance_policy|capi|blender_capi|(integrator_storage|vram_residency_planner|bidir_sensor|luisa_integrator_plugins|luisa_cycles_surface_queue|luisa_surface_bucket_and_sort|luisa_ooc_accel_cache|luisa_virtual_texture_cache|luisa_cycles_ray_portal_render|luisa_cycles_path_lifetime|luisa_restir_pt|luisa_nrc|luisa_gdpt)_(fallback|vk|cuda|dx|hip|metal|metal4|simd)))$")

set(_psycles_full_only_test_regex
    "^psycles\\.(luisa_custom_integrators_residency_replay|luisa_film_alpha_integrators|luisa_custom_integrators_environment|luisa_custom_integrators_analytic_lights|luisa_custom_integrators_light_tree_linking|luisa_custom_integrators_dof|luisa_custom_integrators_differentials_rng|luisa_custom_integrators_bssrdf|luisa_custom_integrators_limits_caustics_ao_portal|luisa_bidir_mlt)_(fallback|vk|cuda|dx|hip|metal|metal4|simd)$")

foreach(_t IN LISTS _psycles_registered_tests)
    if(_t MATCHES "${_psycles_fast_test_regex}")
        set_property(TEST "${_t}" APPEND PROPERTY LABELS "fast" "full")
    elseif(_t MATCHES "${_psycles_full_only_test_regex}")
        set_property(TEST "${_t}" APPEND PROPERTY LABELS "full")
    endif()
endforeach()
