include_guard(GLOBAL)

# Partition acceptance CTest suites into fast (default per-commit) and full
# (stage-completion) labels: heavy multi-integrator suites run in the full
# tier only, while every other registered CTest target defaults to both fast
# and full so newly added tests are never silently omitted from fast runs.
get_directory_property(_psycles_registered_tests TESTS)

set(_psycles_full_only_test_regex
    "^psycles\\.(luisa_custom_integrators_residency_replay|luisa_film_alpha_integrators|luisa_custom_integrators_environment|luisa_custom_integrators_analytic_lights|luisa_custom_integrators_light_tree_linking|luisa_custom_integrators_dof|luisa_custom_integrators_differentials_rng|luisa_custom_integrators_bssrdf|luisa_custom_integrators_limits_caustics_ao_portal|luisa_bidir_mlt)_(fallback|vk|cuda|dx|hip|metal|metal4|simd)$")

foreach(_t IN LISTS _psycles_registered_tests)
    if(_t MATCHES "${_psycles_full_only_test_regex}")
        set_property(TEST "${_t}" APPEND PROPERTY LABELS "full")
    else()
        set_property(TEST "${_t}" APPEND PROPERTY LABELS "fast" "full")
    endif()
endforeach()
