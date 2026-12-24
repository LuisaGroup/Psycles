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
        add_test(
            NAME psycles.luisa_volume_path_vk
            COMMAND
                psycles_luisa_volume_path_tests
                vk)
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

# These fixtures register independently for every enabled Luisa
# backend. Keep them outside the fallback-only block so a native
# Metal/HIP/Vulkan build does not silently lose surface coverage.
include(cmake/PsyclesSurfaceBackendTests.cmake)
include(cmake/PsyclesBlenderImportTests.cmake)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_pointiness_scene_tests
    SOURCE
        tests/test_luisa_pointiness_scene.cpp
    TEST_STEM
        luisa_pointiness_scene
    LIBRARIES Psycles::luisa_runtime)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_displacement_scene_tests
    SOURCE
        tests/test_luisa_displacement_scene.cpp
    TEST_STEM
        luisa_displacement_scene
    LIBRARIES Psycles::luisa_runtime)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_surface_nee_normal_tests
    SOURCE
        tests/test_luisa_surface_nee_normal.cpp
    TEST_STEM
        luisa_surface_nee_normal
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_surface_nee_normal_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_surface_nee_normal_${_backend})
        set_tests_properties(
            psycles.luisa_surface_nee_normal_${_backend}
            PROPERTIES TIMEOUT 180)
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_curve_path_tests
    SOURCE
        tests/test_luisa_curve_path.cpp
    TEST_STEM
        luisa_curve_path
    LIBRARIES Psycles::luisa_runtime)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_cycles_svm_osl_tests
    SOURCE
        tests/test_luisa_cycles_svm_osl.cpp
    TEST_STEM
        luisa_cycles_svm_osl
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_cycles_svm_osl_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_cycles_svm_osl_${_backend})
        set_tests_properties(
            psycles.luisa_cycles_svm_osl_${_backend}
            PROPERTIES TIMEOUT 180)
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_caustics_mnee_tests
    SOURCE
        tests/test_luisa_caustics_mnee.cpp
    TEST_STEM
        luisa_caustics_mnee
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_caustics_mnee_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_caustics_mnee_${_backend})
        set_tests_properties(
            psycles.luisa_caustics_mnee_${_backend}
            PROPERTIES TIMEOUT 180)
    endif()
endforeach()
# The DX backend re-JITs the whole staged coroutine from HLSL for
# every session, which is several times slower than the
# SPIR-V/CUDA code generators on the same scene; the 180 s gate is
# sized for those backends.
if(TEST psycles.luisa_caustics_mnee_dx)
    set_tests_properties(
        psycles.luisa_caustics_mnee_dx
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_caustics_mnee_vk)
    set_tests_properties(
        psycles.luisa_caustics_mnee_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_caustics_sms_tests
    SOURCE
        tests/test_luisa_caustics_sms.cpp
    TEST_STEM
        luisa_caustics_sms
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_caustics_sms_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_caustics_sms_${_backend})
        set_tests_properties(
            psycles.luisa_caustics_sms_${_backend}
            PROPERTIES TIMEOUT 240)
    endif()
endforeach()
if(TEST psycles.luisa_caustics_sms_simd)
    set_tests_properties(
        psycles.luisa_caustics_sms_simd
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_caustics_sms_dx)
    set_tests_properties(
        psycles.luisa_caustics_sms_dx
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_caustics_sms_vk)
    set_tests_properties(
        psycles.luisa_caustics_sms_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_spectral_volume_sss_tests
    SOURCE
        tests/test_luisa_spectral_volume_sss.cpp
    TEST_STEM
        luisa_spectral_volume_sss
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_spectral_volume_sss_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_spectral_volume_sss_${_backend})
        set_tests_properties(
            psycles.luisa_spectral_volume_sss_${_backend}
            PROPERTIES TIMEOUT 240)
    endif()
endforeach()
if(TEST psycles.luisa_spectral_volume_sss_simd)
    set_tests_properties(
        psycles.luisa_spectral_volume_sss_simd
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_spectral_volume_sss_dx)
    set_tests_properties(
        psycles.luisa_spectral_volume_sss_dx
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_spectral_volume_sss_vk)
    set_tests_properties(
        psycles.luisa_spectral_volume_sss_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_spectral_caustics_kitchen_sink_tests
    SOURCE
        tests/test_luisa_spectral_caustics_kitchen_sink.cpp
    TEST_STEM
        luisa_spectral_caustics_kitchen_sink
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_spectral_caustics_kitchen_sink_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_spectral_caustics_kitchen_sink_${_backend})
        set_tests_properties(
            psycles.luisa_spectral_caustics_kitchen_sink_${_backend}
            PROPERTIES TIMEOUT 240)
    endif()
endforeach()
if(TEST psycles.luisa_spectral_caustics_kitchen_sink_simd)
    set_tests_properties(
        psycles.luisa_spectral_caustics_kitchen_sink_simd
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_spectral_caustics_kitchen_sink_dx)
    set_tests_properties(
        psycles.luisa_spectral_caustics_kitchen_sink_dx
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_spectral_caustics_kitchen_sink_vk)
    set_tests_properties(
        psycles.luisa_spectral_caustics_kitchen_sink_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_spectral_xyz3_tests
    SOURCE
        tests/test_luisa_spectral_xyz3.cpp
    TEST_STEM
        luisa_spectral_xyz3
    LIBRARIES Psycles::luisa_runtime)
if(TEST psycles.luisa_spectral_xyz3_fallback)
    add_test(NAME psycles.xyz3_detectors_fallback
             COMMAND psycles_luisa_spectral_xyz3_tests fallback --detectors-only)
endif()
target_include_directories(
    psycles_luisa_spectral_xyz3_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_spectral_xyz3_${_backend})
        set_tests_properties(
            psycles.luisa_spectral_xyz3_${_backend}
            PROPERTIES TIMEOUT 240)
    endif()
endforeach()
if(TEST psycles.luisa_spectral_xyz3_dx)
    set_tests_properties(
        psycles.luisa_spectral_xyz3_dx
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_spectral_xyz3_vk)
    set_tests_properties(
        psycles.luisa_spectral_xyz3_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_spectrum_plugins_tests
    SOURCE
        tests/test_luisa_spectrum_plugins.cpp
    TEST_STEM
        luisa_spectrum_plugins
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_spectrum_plugins_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_spectrum_plugins_${_backend})
        set_tests_properties(
            psycles.luisa_spectrum_plugins_${_backend}
            PROPERTIES TIMEOUT 240)
    endif()
endforeach()
if(TEST psycles.luisa_spectrum_plugins_dx)
    set_tests_properties(
        psycles.luisa_spectrum_plugins_dx
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_spectrum_plugins_vk)
    set_tests_properties(
        psycles.luisa_spectrum_plugins_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_sampler_plugins_tests
    SOURCE
        tests/test_luisa_sampler_plugins.cpp
    TEST_STEM
        luisa_sampler_plugins
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_sampler_plugins_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_sampler_plugins_${_backend})
        set_tests_properties(
            psycles.luisa_sampler_plugins_${_backend}
            PROPERTIES TIMEOUT 240)
    endif()
endforeach()
if(TEST psycles.luisa_sampler_plugins_dx)
    set_tests_properties(
        psycles.luisa_sampler_plugins_dx
        PROPERTIES TIMEOUT 900)
endif()
if(TEST psycles.luisa_sampler_plugins_vk)
    set_tests_properties(
        psycles.luisa_sampler_plugins_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_integrator_plugins_tests
    SOURCE
        tests/test_luisa_integrator_plugins.cpp
    TEST_STEM
        luisa_integrator_plugins
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_integrator_plugins_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_integrator_plugins_${_backend})
        set_tests_properties(
            psycles.luisa_integrator_plugins_${_backend}
            PROPERTIES TIMEOUT 240)
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_bidir_mlt_tests
    SOURCE
        tests/test_luisa_bidir_mlt.cpp
    TEST_STEM
        luisa_bidir_mlt
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_bidir_mlt_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_bidir_mlt_${_backend})
        set_tests_properties(
            psycles.luisa_bidir_mlt_${_backend}
            PROPERTIES TIMEOUT 300)
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_gdpt_tests
    SOURCE
        tests/test_luisa_gdpt.cpp
    TEST_STEM
        luisa_gdpt
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_gdpt_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_gdpt_${_backend})
        set_tests_properties(
            psycles.luisa_gdpt_${_backend}
            PROPERTIES TIMEOUT 300)
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_restir_pt_tests
    SOURCE
        tests/test_luisa_restir_pt.cpp
    TEST_STEM
        luisa_restir_pt
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_restir_pt_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_restir_pt_${_backend})
        set_tests_properties(
            psycles.luisa_restir_pt_${_backend}
            PROPERTIES TIMEOUT 300)
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_nrc_tests
    SOURCE
        tests/test_luisa_nrc.cpp
    TEST_STEM
        luisa_nrc
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_nrc_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_nrc_${_backend})
        set_tests_properties(
            psycles.luisa_nrc_${_backend}
            PROPERTIES TIMEOUT 300)
    endif()
endforeach()
foreach(_slow IN ITEMS dx simd)
    if(TEST psycles.luisa_integrator_plugins_${_slow})
        set_tests_properties(
            psycles.luisa_integrator_plugins_${_slow}
            PROPERTIES TIMEOUT 900)
    endif()
endforeach()
if(TEST psycles.luisa_integrator_plugins_vk)
    set_tests_properties(
        psycles.luisa_integrator_plugins_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_scheduler_tiling_tests
    SOURCE
        tests/test_luisa_scheduler_tiling.cpp
    TEST_STEM
        luisa_scheduler_tiling
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_scheduler_tiling_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_scheduler_tiling_${_backend})
        set_tests_properties(
            psycles.luisa_scheduler_tiling_${_backend}
            PROPERTIES TIMEOUT 240)
    endif()
endforeach()
foreach(_slow IN ITEMS dx simd)
    if(TEST psycles.luisa_scheduler_tiling_${_slow})
        set_tests_properties(
            psycles.luisa_scheduler_tiling_${_slow}
            PROPERTIES TIMEOUT 900)
    endif()
endforeach()
if(TEST psycles.luisa_scheduler_tiling_vk)
    set_tests_properties(
        psycles.luisa_scheduler_tiling_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

include(cmake/PsyclesLuisaVtTests.cmake)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_ooc_accel_cache_tests
    SOURCE
        tests/test_luisa_ooc_accel_cache.cpp
    TEST_STEM
        luisa_ooc_accel_cache
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_ooc_accel_cache_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
    if(TEST psycles.luisa_ooc_accel_cache_${_backend})
        set_tests_properties(
            psycles.luisa_ooc_accel_cache_${_backend}
            PROPERTIES TIMEOUT 300)
    endif()
endforeach()
foreach(_slow IN ITEMS dx simd)
    if(TEST psycles.luisa_ooc_accel_cache_${_slow})
        set_tests_properties(
            psycles.luisa_ooc_accel_cache_${_slow}
            PROPERTIES TIMEOUT 900)
    endif()
endforeach()
if(TEST psycles.luisa_ooc_accel_cache_vk)
    set_tests_properties(
        psycles.luisa_ooc_accel_cache_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_vram_residency_planner_tests
    SOURCE
        tests/test_luisa_vram_residency_planner.cpp
    TEST_STEM
        vram_residency_planner
    LIBRARIES Psycles::luisa_runtime)
target_include_directories(
    psycles_vram_residency_planner_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(TEST psycles.vram_residency_planner_vk)
    set_tests_properties(
        psycles.vram_residency_planner_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

add_executable(
    psycles_sample_dispatch_partition_tests
    tests/test_sample_dispatch_partition.cpp)
target_compile_features(
    psycles_sample_dispatch_partition_tests
    PRIVATE cxx_std_20)
add_test(
    NAME psycles.sample_dispatch_partition
    COMMAND psycles_sample_dispatch_partition_tests)

add_executable(
    psycles_persistent_mesh_budget_tests
    tests/test_persistent_mesh_budget.cpp)
target_compile_features(psycles_persistent_mesh_budget_tests PRIVATE cxx_std_20)
target_include_directories(
    psycles_persistent_mesh_budget_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
add_test(
    NAME psycles.persistent_mesh_budget
    COMMAND psycles_persistent_mesh_budget_tests)

add_executable(
    psycles_cycles_integrator_limits_tests
    tests/test_cycles_integrator_limits.cpp)
target_compile_features(
    psycles_cycles_integrator_limits_tests
    PRIVATE cxx_std_20)
add_test(
    NAME psycles.cycles_integrator_limits
    COMMAND psycles_cycles_integrator_limits_tests)

add_executable(
    psycles_cycles_filter_glossy_tests
    tests/test_cycles_filter_glossy.cpp)
target_compile_features(
    psycles_cycles_filter_glossy_tests
    PRIVATE cxx_std_20)
add_test(
    NAME psycles.cycles_filter_glossy
    COMMAND psycles_cycles_filter_glossy_tests)

add_executable(
    psycles_cycles_shader_identity_tests
    tests/test_cycles_shader_identity.cpp
    src/luisa/path_tracer_displacement_plan.cpp
    src/luisa/path_tracer_scene_geometry.cpp)
target_link_libraries(
    psycles_cycles_shader_identity_tests
    PRIVATE Psycles::core)
target_compile_features(
    psycles_cycles_shader_identity_tests
    PRIVATE cxx_std_20)
add_test(
    NAME psycles.cycles_shader_identity
    COMMAND psycles_cycles_shader_identity_tests)

add_executable(
    psycles_cycles_instance_support_tests
    tests/test_cycles_instance_support.cpp)
target_link_libraries(
    psycles_cycles_instance_support_tests
    PRIVATE Psycles::luisa_runtime)
target_compile_features(
    psycles_cycles_instance_support_tests
    PRIVATE cxx_std_20)
add_test(
    NAME psycles.cycles_instance_support
    COMMAND psycles_cycles_instance_support_tests)

add_executable(
    psycles_cycles_tangent_space_tests
    tests/test_cycles_tangent_space.cpp)
target_link_libraries(
    psycles_cycles_tangent_space_tests
    PRIVATE Psycles::luisa_runtime)
target_compile_features(
    psycles_cycles_tangent_space_tests
    PRIVATE cxx_std_20)
add_test(
    NAME psycles.cycles_tangent_space
    COMMAND psycles_cycles_tangent_space_tests)

add_executable(
    psycles_cycles_svm_attribute_residency_tests
    tests/test_cycles_svm_attribute_residency.cpp)
target_link_libraries(psycles_cycles_svm_attribute_residency_tests
    PRIVATE Psycles::luisa_runtime)
add_test(NAME psycles.cycles_svm_attribute_residency
    COMMAND psycles_cycles_svm_attribute_residency_tests)
