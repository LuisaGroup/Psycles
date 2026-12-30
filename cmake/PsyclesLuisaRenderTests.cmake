# These fixtures register independently for every enabled Luisa
# backend. Keep them outside the fallback-only block so a native
# Metal/HIP/Vulkan build does not silently lose surface coverage.
include(cmake/PsyclesSurfaceBackendTests.cmake)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_oidn3_tests
    SOURCE tests/test_luisa_oidn3.cpp
    TEST_STEM luisa_oidn3
    LIBRARIES Psycles::engine)

set(PSYCLES_OIDN3_TEST_WEIGHTS "" CACHE FILEPATH "Optional OIDN 3 spatial TZA for the full inference test")
if(PSYCLES_OIDN3_TEST_WEIGHTS)
    foreach(backend IN LISTS _psycles_backends)
        add_test(NAME psycles.luisa_oidn3_model_${backend}
            COMMAND psycles_luisa_oidn3_tests ${backend} "${PSYCLES_OIDN3_TEST_WEIGHTS}")
    endforeach()
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_pointiness_scene_tests
    SOURCE
        tests/test_luisa_pointiness_scene.cpp
    TEST_STEM
        luisa_pointiness_scene
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_displacement_scene_tests
    SOURCE
        tests/test_luisa_displacement_scene.cpp
    TEST_STEM
        luisa_displacement_scene
    LIBRARIES Psycles::engine Psycles::host_sensors)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_surface_nee_normal_tests
    SOURCE
        tests/test_luisa_surface_nee_normal.cpp
    TEST_STEM
        luisa_surface_nee_normal
    TIMEOUT 180
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_curve_path_tests
    SOURCE
        tests/test_luisa_curve_path.cpp
    TEST_STEM
        luisa_curve_path
    LIBRARIES Psycles::engine)

add_executable(psycles_shader_capabilities_tests tests/test_shader_capabilities.cpp)
target_link_libraries(psycles_shader_capabilities_tests PRIVATE Psycles::luisa)
add_test(NAME psycles.shader_capabilities COMMAND psycles_shader_capabilities_tests)

if(PSYCLES_ENABLE_OSL)
    psycles_add_luisa_backend_test(
        TARGET
            psycles_luisa_cycles_svm_osl_tests
        SOURCE
            tests/test_luisa_cycles_svm_osl.cpp
        TEST_STEM
            luisa_cycles_svm_osl
        TIMEOUT 180
        LIBRARIES Psycles::engine)
endif()

# Keep paired scheduler/energy assertions in one process.
# Independent scene families get their own cold JIT time budget.
# The backend-only CLI for each executable still runs all groups.
foreach(_method IN ITEMS mnee sms)
    set(_stem "luisa_caustics_${_method}")
    set(_target "psycles_${_stem}_tests")
    if(_method STREQUAL "mnee")
        set(_groups slab focus dispersion)
    else()
        set(_groups lens mirror dispersion)
    endif()
    psycles_add_luisa_backend_test(
        TARGET ${_target}
        SOURCE tests/test_${_stem}.cpp
        TEST_STEM ${_stem}
        VARIANTS ${_groups}
        LIBRARIES Psycles::engine)
    foreach(_backend IN LISTS _psycles_backends)
        if(_backend STREQUAL "dx" OR
           (_backend STREQUAL "simd" AND _method STREQUAL "sms"))
            set(_timeout 900)
        elseif(_method STREQUAL "mnee")
            set(_timeout 180)
        else()
            set(_timeout 240)
        endif()
        foreach(_group IN LISTS _groups)
            set(_case "psycles.${_stem}_${_group}_${_backend}")
            if(TEST "${_case}")
                set_tests_properties("${_case}" PROPERTIES
                    TIMEOUT ${_timeout} RUN_SERIAL TRUE)
                if(_backend STREQUAL "vk")
                    set_tests_properties("${_case}" PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
                endif()
            endif()
        endforeach()
    endforeach()
endforeach()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_spectral_volume_sss_tests
    SOURCE
        tests/test_luisa_spectral_volume_sss.cpp
    TEST_STEM
        luisa_spectral_volume_sss
    TIMEOUT 240
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_spectral_volume_sss_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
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

set(_spectral_pairs hero_4_mnee hero_4_sms xyz3_mnee xyz3_sms)
psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_spectral_caustics_kitchen_sink_tests
    SOURCE
        tests/test_luisa_spectral_caustics_kitchen_sink.cpp
    TEST_STEM
        luisa_spectral_caustics_kitchen_sink
    VARIANTS ${_spectral_pairs}
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_spectral_caustics_kitchen_sink_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN LISTS _psycles_backends)
    foreach(_pair IN LISTS _spectral_pairs)
        set(_case "psycles.luisa_spectral_caustics_kitchen_sink_${_pair}_${_backend}")
        if(TEST "${_case}")
            set_tests_properties("${_case}" PROPERTIES TIMEOUT 240 RUN_SERIAL TRUE)
            # Cold spectral caustics pipelines can take several minutes to compile.
            if(_backend MATCHES "^(simd|dx|cuda|vk)$")
                set_tests_properties("${_case}" PROPERTIES TIMEOUT 900)
            endif()
            if(_backend STREQUAL "vk")
                set_tests_properties("${_case}" PROPERTIES ENVIRONMENT
                    "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()
        endif()
    endforeach()
endforeach()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_spectral_xyz3_tests
    SOURCE
        tests/test_luisa_spectral_xyz3.cpp
    TEST_STEM
        luisa_spectral_xyz3
    TIMEOUT 240
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_spectral_xyz3_fallback)
    add_test(NAME psycles.xyz3_detectors_fallback
             COMMAND psycles_luisa_spectral_xyz3_tests fallback --detectors-only)
endif()
target_include_directories(
    psycles_luisa_spectral_xyz3_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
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
    TIMEOUT 240
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_spectrum_plugins_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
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
    TIMEOUT 240
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_sampler_plugins_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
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
    TIMEOUT 240
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_integrator_plugins_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_bidir_mlt_tests
    SOURCE
        tests/test_luisa_bidir_mlt.cpp
    TEST_STEM
        luisa_bidir_mlt
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_bidir_mlt_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN LISTS _psycles_backends)
    if(TEST psycles.luisa_bidir_mlt_${_backend})
        add_test(NAME psycles.bidir_visibility_rays_${_backend}
            COMMAND psycles_luisa_bidir_mlt_tests ${_backend} --visibility-rays)
        add_test(NAME psycles.mlt_chain_commit_${_backend}
            COMMAND psycles_luisa_bidir_mlt_tests ${_backend} --chain-commit)
        add_test(NAME psycles.veach_selection_${_backend}
            COMMAND psycles_luisa_bidir_mlt_tests ${_backend} --veach-selection)
        add_test(NAME psycles.mlt_stream_dimensions_${_backend}
            COMMAND psycles_luisa_bidir_mlt_tests ${_backend} --stream-dimensions)
        add_test(NAME psycles.bidir_sample_limits_${_backend}
            COMMAND psycles_luisa_bidir_mlt_tests ${_backend} sample_limits)
        set_tests_properties(psycles.bidir_sample_limits_${_backend} PROPERTIES TIMEOUT 600)
        add_test(NAME psycles.bidir_light_path_${_backend}
            COMMAND psycles_luisa_bidir_mlt_tests ${_backend} light_path)
        set_tests_properties(psycles.bidir_light_path_${_backend} PROPERTIES TIMEOUT 600)
        add_test(NAME psycles.bdpt_samples_${_backend}
            COMMAND psycles_luisa_bidir_mlt_tests ${_backend} --independent-samples)
        set_tests_properties(psycles.bdpt_samples_${_backend} PROPERTIES TIMEOUT 300)
        add_test(NAME psycles.bdpt_subpaths_${_backend}
                 COMMAND psycles_luisa_bidir_mlt_tests ${_backend} subpaths)
        foreach(_mlt IN ITEMS pssmlt mmlt veach_mlt)
            add_test(NAME psycles.${_mlt}_subpaths_${_backend}
                     COMMAND psycles_luisa_bidir_mlt_tests ${_backend} ${_mlt}_subpaths)
            set_tests_properties(psycles.${_mlt}_subpaths_${_backend} PROPERTIES TIMEOUT 300)
        endforeach()
        set_tests_properties(psycles.bdpt_subpaths_${_backend} PROPERTIES TIMEOUT 300)
        add_test(NAME psycles.veach_proposals_${_backend}
                 COMMAND psycles_luisa_bidir_mlt_tests ${_backend} veach_proposals)
        set_tests_properties(psycles.veach_proposals_${_backend} PROPERTIES TIMEOUT 300)
        # Cold GPU/SIMD compilation of the two scenes and five integrators
        # (including Veach manifold exploration) can exceed five minutes.
        if(_backend MATCHES "^(simd|dx|cuda|vk|hip)$")
            # Separate bootstrap and chain programs are compiled for the
            # diffuse and glass scenes, including the cropped replay.
            set_tests_properties(
                psycles.mmlt_subpaths_${_backend}
                psycles.veach_mlt_subpaths_${_backend}
                psycles.veach_proposals_${_backend}
                PROPERTIES TIMEOUT 900)
            set_tests_properties(psycles.luisa_bidir_mlt_${_backend}
                PROPERTIES TIMEOUT 900 RUN_SERIAL TRUE)
        else()
            set_tests_properties(psycles.luisa_bidir_mlt_${_backend} PROPERTIES TIMEOUT 300)
        endif()
        if(_backend STREQUAL "vk")
            set_tests_properties(
                psycles.luisa_bidir_mlt_vk
                PROPERTIES ENVIRONMENT
                    "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
        endif()
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET psycles_integrator_storage_tests
    SOURCE tests/test_integrator_storage.cpp
    TEST_STEM integrator_storage
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_gdpt_tests
    SOURCE
        tests/test_luisa_gdpt.cpp
    TEST_STEM
        luisa_gdpt
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_gdpt_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN LISTS _psycles_backends)
    if(TEST psycles.luisa_gdpt_${_backend})
        add_test(NAME psycles.gdpt_subpaths_${_backend}
            COMMAND psycles_luisa_gdpt_tests ${_backend} --subpaths)
        set_tests_properties(psycles.gdpt_subpaths_${_backend} PROPERTIES TIMEOUT 900)
        add_test(NAME psycles.gdpt_samples_${_backend}
            COMMAND psycles_luisa_gdpt_tests ${_backend} --independent-samples)
        set_tests_properties(psycles.gdpt_samples_${_backend} PROPERTIES TIMEOUT 300)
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
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_restir_pt_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN LISTS _psycles_backends)
    if(TEST psycles.luisa_restir_pt_${_backend})
        add_test(NAME psycles.restir_r2_${_backend}
            COMMAND psycles_luisa_restir_pt_tests ${_backend} --r2)
        add_test(NAME psycles.restir_samples_${_backend}
            COMMAND psycles_luisa_restir_pt_tests ${_backend} --independent-samples)
        add_test(NAME psycles.restir_subpaths_${_backend}
            COMMAND psycles_luisa_restir_pt_tests ${_backend} --subpaths)
        set_tests_properties(psycles.restir_samples_${_backend} psycles.restir_subpaths_${_backend}
            PROPERTIES TIMEOUT 300)
        set_tests_properties(
            psycles.luisa_restir_pt_${_backend}
            PROPERTIES TIMEOUT 300)
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET psycles_optical_camera_tests
    SOURCE tests/test_optical_camera.cpp
    TEST_STEM optical_camera
    LIBRARIES Psycles::engine Psycles::lens_io)
target_compile_definitions(psycles_optical_camera_tests PRIVATE
    PSYCLES_OPTICAL_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/optics")

psycles_add_luisa_backend_test(
    TARGET psycles_bidir_sensor_tests
    SOURCE tests/test_bidir_sensor.cpp
    TEST_STEM bidir_sensor
    LIBRARIES Psycles::engine Psycles::host_sensors)

psycles_add_luisa_backend_test(
    TARGET psycles_nrc_frozen_device_tests
    SOURCE tests/test_nrc_frozen_device.cpp
    TEST_STEM nrc_frozen_device
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_nrc_tests
    SOURCE
        tests/test_luisa_nrc.cpp
    TEST_STEM
        luisa_nrc
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_nrc_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN LISTS _psycles_backends)
    if(TEST psycles.luisa_nrc_${_backend})
        add_test(NAME psycles.nrc_transport_${_backend}
            COMMAND psycles_luisa_nrc_tests ${_backend} --transport)
        add_test(NAME psycles.nrc_attachment_${_backend}
            COMMAND psycles_luisa_nrc_tests ${_backend} --attachment)
        set_tests_properties(psycles.nrc_attachment_${_backend} PROPERTIES TIMEOUT 600)
        add_test(NAME psycles.nrc_delayed_${_backend}
            COMMAND psycles_luisa_nrc_tests ${_backend} --delayed)
        set_tests_properties(
            psycles.nrc_delayed_${_backend}
            psycles.luisa_nrc_${_backend}
            psycles.nrc_transport_${_backend}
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
    TIMEOUT 240
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_scheduler_tiling_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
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
    TIMEOUT 300
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_ooc_accel_cache_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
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
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_vram_residency_planner_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(TEST psycles.vram_residency_planner_vk)
    set_tests_properties(
        psycles.vram_residency_planner_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

add_executable(
    psycles_cycles_shader_identity_tests
    tests/test_cycles_shader_identity.cpp
    src/render/world/displacement_plan.cpp
    src/render/world/geometry.cpp)
target_link_libraries(
    psycles_cycles_shader_identity_tests
    PRIVATE Psycles::host_core Psycles::scene)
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
    PRIVATE Psycles::engine)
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
    PRIVATE Psycles::engine)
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
    PRIVATE Psycles::engine)
add_test(NAME psycles.cycles_svm_attribute_residency
    COMMAND psycles_cycles_svm_attribute_residency_tests)
