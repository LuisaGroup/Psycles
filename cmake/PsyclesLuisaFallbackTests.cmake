if(TARGET luisa-compute-backend-fallback)
    add_executable(
        psycles_luisa_sobol_fallback_tests
        tests/test_luisa_sobol_fallback.cpp)
    target_link_libraries(
        psycles_luisa_sobol_fallback_tests
        PRIVATE Psycles::luisa Psycles::host_samplers)
    target_compile_features(
        psycles_luisa_sobol_fallback_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_sobol_fallback_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_sobol_fallback_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_sobol_fallback
        COMMAND psycles_luisa_sobol_fallback_tests)
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_spherical_geometry_tests
    SOURCE tests/test_luisa_spherical_geometry.cpp
    TEST_STEM luisa_spherical_geometry
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_triangle_light_sampling_tests
    SOURCE tests/test_luisa_triangle_light_sampling.cpp
    TEST_STEM luisa_triangle_light_sampling
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_analytic_light_sampling_tests
    SOURCE tests/test_luisa_analytic_light_sampling.cpp
    TEST_STEM luisa_analytic_light_sampling
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_area_light_forward_tests
    SOURCE tests/test_luisa_area_light_forward.cpp
    TEST_STEM luisa_area_light_forward
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_emissive_triangle_forward_pdf_tests
    SOURCE tests/test_luisa_emissive_triangle_forward_pdf.cpp
    TEST_STEM luisa_emissive_triangle_forward_pdf
    LIBRARIES Psycles::engine)

add_executable(psycles_luisa_medium_edges_tests tests/test_luisa_medium_edges.cpp)
target_link_libraries(psycles_luisa_medium_edges_tests PRIVATE Psycles::engine)
target_compile_features(psycles_luisa_medium_edges_tests PRIVATE cxx_std_20)
set_target_properties(psycles_luisa_medium_edges_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
foreach(_backend IN LISTS _psycles_backends)
    add_dependencies(psycles_luisa_medium_edges_tests luisa-compute-backend-${_backend})
    foreach(_integrator IN ITEMS path direct_lighting bdpt pssmlt mmlt veach_mlt gdpt restir_pt nrc)
        set(_case "psycles.medium_edges_${_integrator}_${_backend}")
        add_test(NAME "${_case}" COMMAND psycles_luisa_medium_edges_tests ${_backend} ${_integrator})
        set_tests_properties("${_case}" PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
    endforeach()
endforeach()

add_executable(psycles_luisa_scattered_transport_tests tests/test_luisa_scattered_transport.cpp)
target_link_libraries(psycles_luisa_scattered_transport_tests PRIVATE Psycles::engine)
target_compile_features(psycles_luisa_scattered_transport_tests PRIVATE cxx_std_20)
set_target_properties(psycles_luisa_scattered_transport_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
foreach(_backend IN LISTS _psycles_backends)
    add_dependencies(psycles_luisa_scattered_transport_tests luisa-compute-backend-${_backend})
    foreach(_integrator IN ITEMS path bdpt pssmlt mmlt veach_mlt gdpt restir_pt nrc)
        set(_case "psycles.scattered_transport_${_integrator}_${_backend}")
        add_test(NAME "${_case}" COMMAND psycles_luisa_scattered_transport_tests ${_backend} ${_integrator})
        set_tests_properties("${_case}" PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
    endforeach()
endforeach()

add_executable(psycles_luisa_volume_path_tests tests/test_luisa_volume_path.cpp)
target_link_libraries(psycles_luisa_volume_path_tests PRIVATE Psycles::engine)
target_compile_features(psycles_luisa_volume_path_tests PRIVATE cxx_std_20)
set_target_properties(psycles_luisa_volume_path_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
foreach(_backend IN LISTS _psycles_backends)
    add_dependencies(psycles_luisa_volume_path_tests luisa-compute-backend-${_backend})
    if(_backend MATCHES "^(vk|dx|cuda)$")
        # Separate the three sessions so their cold compilation times stay visible.
        add_test(NAME psycles.luisa_volume_path_${_backend}
            COMMAND psycles_luisa_volume_path_tests ${_backend} --path-only)
        add_test(NAME psycles.luisa_volume_camera_update_${_backend}
            COMMAND psycles_luisa_volume_path_tests ${_backend} camera_update)
        add_test(NAME psycles.luisa_volume_tile_order_${_backend}
            COMMAND psycles_luisa_volume_path_tests ${_backend} tile_order)
    else()
        add_test(NAME psycles.luisa_volume_path_${_backend}
            COMMAND psycles_luisa_volume_path_tests ${_backend})
    endif()
    if(_backend MATCHES "^(hip|vk|dx|cuda)$")
        add_test(NAME psycles.luisa_volume_resume_${_backend}
            COMMAND psycles_luisa_volume_path_tests ${_backend} volume_resume)
        set_tests_properties(psycles.luisa_volume_resume_${_backend}
            PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_shadow_guard_tests
    SOURCE tests/test_luisa_volume_shadow_guard.cpp
    TEST_STEM luisa_volume_shadow_guard
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_triangle_tests
    SOURCE tests/test_luisa_volume_triangle.cpp
    TEST_STEM luisa_volume_triangle
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_environment_tests
    SOURCE tests/test_luisa_volume_environment.cpp
    TEST_STEM luisa_volume_environment
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_sample_mapping_tests
    SOURCE tests/test_luisa_cycles_sample_mapping.cpp
    TEST_STEM luisa_cycles_sample_mapping
    LIBRARIES Psycles::luisa)

include(cmake/PsyclesCurveTests.cmake)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_path_state_tests
    SOURCE tests/test_luisa_cycles_path_state.cpp
    TEST_STEM luisa_cycles_path_state
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_camera_sampling_tests
    SOURCE tests/test_luisa_camera_sampling.cpp
    TEST_STEM luisa_camera_sampling
    LIBRARIES Psycles::luisa Psycles::host_sensors)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_background_sampling_tests
    SOURCE tests/test_luisa_background_sampling.cpp
    TEST_STEM luisa_background_sampling
    LIBRARIES Psycles::engine Psycles::host_lights)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_surface_ray_tests
    SOURCE tests/test_luisa_surface_ray.cpp
    TEST_STEM luisa_surface_ray
    LIBRARIES Psycles::luisa)
