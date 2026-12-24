if(TARGET luisa-compute-backend-fallback)
    add_executable(
        psycles_luisa_sobol_fallback_tests
        tests/test_luisa_sobol_fallback.cpp)
    target_link_libraries(
        psycles_luisa_sobol_fallback_tests
        PRIVATE Psycles::luisa)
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

    add_executable(
        psycles_luisa_spherical_geometry_tests
        tests/test_luisa_spherical_geometry.cpp)
    target_link_libraries(
        psycles_luisa_spherical_geometry_tests
        PRIVATE Psycles::luisa)
    target_compile_features(
        psycles_luisa_spherical_geometry_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_spherical_geometry_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_spherical_geometry_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_spherical_geometry_fallback
        COMMAND
            psycles_luisa_spherical_geometry_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_spherical_geometry_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_spherical_geometry_hip
            COMMAND
                psycles_luisa_spherical_geometry_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_spherical_geometry_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_spherical_geometry_vk
            COMMAND
                psycles_luisa_spherical_geometry_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_triangle_light_sampling_tests
        tests/test_luisa_triangle_light_sampling.cpp)
    target_link_libraries(
        psycles_luisa_triangle_light_sampling_tests
        PRIVATE Psycles::luisa)
    target_compile_features(
        psycles_luisa_triangle_light_sampling_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_triangle_light_sampling_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_triangle_light_sampling_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_triangle_light_sampling_fallback
        COMMAND
            psycles_luisa_triangle_light_sampling_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_triangle_light_sampling_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_triangle_light_sampling_hip
            COMMAND
                psycles_luisa_triangle_light_sampling_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_triangle_light_sampling_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_triangle_light_sampling_vk
            COMMAND
                psycles_luisa_triangle_light_sampling_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_analytic_light_sampling_tests
        tests/test_luisa_analytic_light_sampling.cpp)
    target_link_libraries(
        psycles_luisa_analytic_light_sampling_tests
        PRIVATE Psycles::luisa)
    target_compile_features(
        psycles_luisa_analytic_light_sampling_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_analytic_light_sampling_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_analytic_light_sampling_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_analytic_light_sampling_fallback
        COMMAND
            psycles_luisa_analytic_light_sampling_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_analytic_light_sampling_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_analytic_light_sampling_hip
            COMMAND
                psycles_luisa_analytic_light_sampling_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_analytic_light_sampling_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_analytic_light_sampling_vk
            COMMAND
                psycles_luisa_analytic_light_sampling_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_area_light_forward_tests
        tests/test_luisa_area_light_forward.cpp)
    target_link_libraries(
        psycles_luisa_area_light_forward_tests
        PRIVATE Psycles::luisa_runtime)
    target_compile_features(
        psycles_luisa_area_light_forward_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_area_light_forward_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_area_light_forward_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_area_light_forward_fallback
        COMMAND
            psycles_luisa_area_light_forward_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_area_light_forward_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_area_light_forward_hip
            COMMAND
                psycles_luisa_area_light_forward_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_area_light_forward_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_area_light_forward_vk
            COMMAND
                psycles_luisa_area_light_forward_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_emissive_triangle_forward_pdf_tests
        tests/test_luisa_emissive_triangle_forward_pdf.cpp)
    target_link_libraries(
        psycles_luisa_emissive_triangle_forward_pdf_tests
        PRIVATE Psycles::luisa_runtime)
    target_compile_features(
        psycles_luisa_emissive_triangle_forward_pdf_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_emissive_triangle_forward_pdf_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_emissive_triangle_forward_pdf_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_emissive_triangle_forward_pdf_fallback
        COMMAND
            psycles_luisa_emissive_triangle_forward_pdf_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_emissive_triangle_forward_pdf_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_emissive_triangle_forward_pdf_hip
            COMMAND
                psycles_luisa_emissive_triangle_forward_pdf_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_emissive_triangle_forward_pdf_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_emissive_triangle_forward_pdf_vk
            COMMAND
                psycles_luisa_emissive_triangle_forward_pdf_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_volume_path_tests
        tests/test_luisa_volume_path.cpp)
    target_link_libraries(
        psycles_luisa_volume_path_tests
        PRIVATE Psycles::luisa_runtime)
    target_compile_features(
        psycles_luisa_volume_path_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_volume_path_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_volume_path_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_volume_path_fallback
        COMMAND
            psycles_luisa_volume_path_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_volume_path_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_volume_path_hip
            COMMAND
                psycles_luisa_volume_path_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_volume_path_tests
            luisa-compute-backend-vk)
        # These workloads compile different sessions. Keep each cold
        # compile measurable and leave the binary's aggregate mode intact.
        add_test(NAME psycles.luisa_volume_path_vk
                 COMMAND psycles_luisa_volume_path_tests vk --path-only)
        add_test(NAME psycles.luisa_volume_camera_update_vk
                 COMMAND psycles_luisa_volume_path_tests vk camera_update)
        add_test(NAME psycles.luisa_volume_tile_order_vk
                 COMMAND psycles_luisa_volume_path_tests vk tile_order)
    endif()

    foreach(_backend IN ITEMS hip vk dx)
        if(TARGET luisa-compute-backend-${_backend})
            add_dependencies(psycles_luisa_volume_path_tests luisa-compute-backend-${_backend})
            add_test(
                NAME psycles.luisa_volume_resume_${_backend}
                COMMAND psycles_luisa_volume_path_tests ${_backend} volume_resume)
            set_tests_properties(psycles.luisa_volume_resume_${_backend}
                PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
        endif()
    endforeach()

    add_executable(
        psycles_luisa_volume_shadow_guard_tests
        tests/test_luisa_volume_shadow_guard.cpp)
    target_link_libraries(
        psycles_luisa_volume_shadow_guard_tests
        PRIVATE Psycles::luisa_runtime)
    target_compile_features(
        psycles_luisa_volume_shadow_guard_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_volume_shadow_guard_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_volume_shadow_guard_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_volume_shadow_guard_fallback
        COMMAND
            psycles_luisa_volume_shadow_guard_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_volume_shadow_guard_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_volume_shadow_guard_hip
            COMMAND
                psycles_luisa_volume_shadow_guard_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_volume_shadow_guard_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_volume_shadow_guard_vk
            COMMAND
                psycles_luisa_volume_shadow_guard_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_volume_triangle_tests
        tests/test_luisa_volume_triangle.cpp)
    target_include_directories(
        psycles_luisa_volume_triangle_tests
        PRIVATE ${PROJECT_SOURCE_DIR}/src/luisa)
    target_link_libraries(
        psycles_luisa_volume_triangle_tests
        PRIVATE Psycles::luisa_runtime)
    target_compile_features(
        psycles_luisa_volume_triangle_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_volume_triangle_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_volume_triangle_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_volume_triangle_fallback
        COMMAND
            psycles_luisa_volume_triangle_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_volume_triangle_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_volume_triangle_hip
            COMMAND
                psycles_luisa_volume_triangle_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_volume_triangle_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_volume_triangle_vk
            COMMAND
                psycles_luisa_volume_triangle_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_volume_environment_tests
        tests/test_luisa_volume_environment.cpp)
    target_link_libraries(
        psycles_luisa_volume_environment_tests
        PRIVATE Psycles::luisa_runtime)
    target_compile_features(
        psycles_luisa_volume_environment_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_volume_environment_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_volume_environment_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_volume_environment_fallback
        COMMAND
            psycles_luisa_volume_environment_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_volume_environment_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_volume_environment_hip
            COMMAND
                psycles_luisa_volume_environment_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_volume_environment_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_volume_environment_vk
            COMMAND
                psycles_luisa_volume_environment_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_cycles_sample_mapping_tests
        tests/test_luisa_cycles_sample_mapping.cpp)
    target_link_libraries(
        psycles_luisa_cycles_sample_mapping_tests
        PRIVATE Psycles::luisa)
    target_compile_features(
        psycles_luisa_cycles_sample_mapping_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_cycles_sample_mapping_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_cycles_sample_mapping_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_cycles_sample_mapping_fallback
        COMMAND
            psycles_luisa_cycles_sample_mapping_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_cycles_sample_mapping_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_cycles_sample_mapping_hip
            COMMAND
                psycles_luisa_cycles_sample_mapping_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_cycles_sample_mapping_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_cycles_sample_mapping_vk
            COMMAND
                psycles_luisa_cycles_sample_mapping_tests
                vk)
    endif()

    include(cmake/PsyclesCurveTests.cmake)

    add_executable(
        psycles_luisa_cycles_path_state_tests
        tests/test_luisa_cycles_path_state.cpp)
    target_link_libraries(
        psycles_luisa_cycles_path_state_tests
        PRIVATE Psycles::luisa)
    target_compile_features(
        psycles_luisa_cycles_path_state_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_cycles_path_state_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_cycles_path_state_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_cycles_path_state_fallback
        COMMAND
            psycles_luisa_cycles_path_state_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_cycles_path_state_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_cycles_path_state_hip
            COMMAND
                psycles_luisa_cycles_path_state_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_cycles_path_state_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_cycles_path_state_vk
            COMMAND
                psycles_luisa_cycles_path_state_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_camera_sampling_tests
        tests/test_luisa_camera_sampling.cpp)
    target_link_libraries(
        psycles_luisa_camera_sampling_tests
        PRIVATE Psycles::luisa)
    target_compile_features(
        psycles_luisa_camera_sampling_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_camera_sampling_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_camera_sampling_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_camera_sampling_fallback
        COMMAND
            psycles_luisa_camera_sampling_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_camera_sampling_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_camera_sampling_hip
            COMMAND
                psycles_luisa_camera_sampling_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_camera_sampling_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_camera_sampling_vk
            COMMAND
                psycles_luisa_camera_sampling_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_background_sampling_tests
        tests/test_luisa_background_sampling.cpp)
    target_link_libraries(
        psycles_luisa_background_sampling_tests
        PRIVATE Psycles::luisa_runtime)
    target_compile_features(
        psycles_luisa_background_sampling_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_background_sampling_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_background_sampling_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_background_sampling_fallback
        COMMAND
            psycles_luisa_background_sampling_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_background_sampling_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_background_sampling_hip
            COMMAND
                psycles_luisa_background_sampling_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_background_sampling_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_background_sampling_vk
            COMMAND
                psycles_luisa_background_sampling_tests
                vk)
    endif()

    add_executable(
        psycles_luisa_surface_ray_tests
        tests/test_luisa_surface_ray.cpp)
    target_link_libraries(
        psycles_luisa_surface_ray_tests
        PRIVATE Psycles::luisa)
    target_compile_features(
        psycles_luisa_surface_ray_tests
        PRIVATE cxx_std_20)
    add_dependencies(
        psycles_luisa_surface_ray_tests
        luisa-compute-backend-fallback)
    set_target_properties(
        psycles_luisa_surface_ray_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")
    add_test(
        NAME psycles.luisa_surface_ray_fallback
        COMMAND
            psycles_luisa_surface_ray_tests
            fallback)
    if(TARGET luisa-compute-backend-hip)
        add_dependencies(
            psycles_luisa_surface_ray_tests
            luisa-compute-backend-hip)
        add_test(
            NAME psycles.luisa_surface_ray_hip
            COMMAND
                psycles_luisa_surface_ray_tests
                hip)
    endif()
    if(TARGET luisa-compute-backend-vk)
        add_dependencies(
            psycles_luisa_surface_ray_tests
            luisa-compute-backend-vk)
        add_test(
            NAME psycles.luisa_surface_ray_vk
            COMMAND
                psycles_luisa_surface_ray_tests
                vk)
    endif()
endif()
