include_guard(GLOBAL)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_film_routing_tests
    SOURCE tests/test_luisa_cycles_film_routing.cpp
    TEST_STEM luisa_cycles_film_routing
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_film_routing_tests PRIVATE
    PSYCLES_FILM_ROUTING_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_film_routing.txt")
if(TEST psycles.luisa_cycles_film_routing_vk)
    set_tests_properties(psycles.luisa_cycles_film_routing_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_surface_emission_tests
    SOURCE tests/test_luisa_cycles_surface_emission.cpp
    TEST_STEM luisa_cycles_surface_emission
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_surface_emission_tests PRIVATE
    PSYCLES_SURFACE_EMISSION_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_surface_emission.txt")
if(TEST psycles.luisa_cycles_surface_emission_vk)
    set_tests_properties(psycles.luisa_cycles_surface_emission_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_light_parameters_tests
    SOURCE tests/test_luisa_cycles_light_parameters.cpp
    TEST_STEM luisa_cycles_light_parameters
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_light_parameters_tests PRIVATE
    PSYCLES_LIGHT_PARAMETERS="${PROJECT_SOURCE_DIR}/tests/data/cycles_light_parameters.txt"
    PSYCLES_LIGHT_PARAMETER_STATE="${PROJECT_SOURCE_DIR}/tests/data/cycles_light_parameters_state.txt"
    PSYCLES_LIGHT_PARAMETER_STATE_FTZ="${PROJECT_SOURCE_DIR}/tests/data/cycles_light_parameters_state_ftz.txt")
if(TEST psycles.luisa_cycles_light_parameters_vk)
    set_tests_properties(psycles.luisa_cycles_light_parameters_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_lamp_routing_tests
    SOURCE tests/test_luisa_cycles_lamp_routing.cpp
    TEST_STEM luisa_cycles_lamp_routing
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_lamp_routing_tests PRIVATE
    PSYCLES_LAMP_ROUTING_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_lamp_routing.txt")
if(TEST psycles.luisa_cycles_lamp_routing_vk)
    set_tests_properties(psycles.luisa_cycles_lamp_routing_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_light_endpoints_tests
    SOURCE tests/test_luisa_light_endpoints.cpp
    TEST_STEM luisa_light_endpoints
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_light_endpoints_tests PRIVATE
    PSYCLES_LIGHT_ENDPOINT_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_light_endpoints.txt")
if(TEST psycles.luisa_light_endpoints_vk)
    set_tests_properties(psycles.luisa_light_endpoints_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_image_binding_tests
    SOURCE tests/test_luisa_cycles_svm_image_binding.cpp
    TEST_STEM luisa_cycles_svm_image_binding
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_image_binding_tests PRIVATE
    PSYCLES_IMAGE_BINDING_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_image_binding.txt")
if(TEST psycles.luisa_cycles_svm_image_binding_vk)
    set_tests_properties(psycles.luisa_cycles_svm_image_binding_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_work_tests
    SOURCE tests/test_luisa_volume_work.cpp
    TEST_STEM luisa_volume_work
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_volume_work_vk)
    set_tests_properties(psycles.luisa_volume_work_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_surface_nee_work_tests
    SOURCE tests/test_luisa_surface_nee_work.cpp
    TEST_STEM luisa_surface_nee_work
    LIBRARIES Psycles::engine Psycles::host_samplers)
if(TEST psycles.luisa_surface_nee_work_vk)
    set_tests_properties(psycles.luisa_surface_nee_work_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_shared_closure_tests
    SOURCE tests/test_luisa_cycles_svm_shared_closure.cpp
    TEST_STEM luisa_cycles_svm_shared_closure
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_shared_closure_tests PRIVATE
    PSYCLES_SHARED_CLOSURE_STATE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_shared_closure_state.txt")
if(TEST psycles.luisa_cycles_svm_shared_closure_vk)
    set_tests_properties(psycles.luisa_cycles_svm_shared_closure_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_missing_image_tests
    SOURCE tests/test_luisa_cycles_svm_missing_image.cpp
    TEST_STEM luisa_cycles_svm_missing_image
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_missing_image_tests PRIVATE
    PSYCLES_MISSING_IMAGE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_missing_image.txt")
if(TEST psycles.luisa_cycles_svm_missing_image_vk)
    set_tests_properties(psycles.luisa_cycles_svm_missing_image_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_volume_density_tests
    SOURCE tests/test_luisa_cycles_svm_volume_density.cpp
    TEST_STEM luisa_cycles_svm_volume_density
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_volume_density_tests PRIVATE
    PSYCLES_VOLUME_DENSITY_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_volume_density.txt")
if(TEST psycles.luisa_cycles_svm_volume_density_vk)
    set_tests_properties(psycles.luisa_cycles_svm_volume_density_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_volume_stack_tests
    SOURCE tests/test_luisa_cycles_svm_volume_stack.cpp
    TEST_STEM luisa_cycles_svm_volume_stack
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_volume_stack_tests PRIVATE
    PSYCLES_VOLUME_STACK_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_volume_stack.txt")
if(TEST psycles.luisa_cycles_svm_volume_stack_vk)
    set_tests_properties(psycles.luisa_cycles_svm_volume_stack_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_background_tests
    SOURCE tests/test_luisa_cycles_svm_background.cpp
    TEST_STEM luisa_cycles_svm_background
    LIBRARIES Psycles::engine Psycles::host_lights)
target_compile_definitions(psycles_luisa_cycles_svm_background_tests PRIVATE
    PSYCLES_BACKGROUND_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_background.txt")
if(TEST psycles.luisa_cycles_svm_background_vk)
    set_tests_properties(psycles.luisa_cycles_svm_background_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

# Host-side AST regression: no device or backend optimizer is involved.
add_executable(psycles_luisa_cycles_svm_static_pruning_tests
    tests/test_luisa_cycles_svm_static_pruning.cpp)
target_link_libraries(psycles_luisa_cycles_svm_static_pruning_tests
    PRIVATE Psycles::engine)
add_test(NAME psycles.luisa_cycles_svm_static_pruning
    COMMAND psycles_luisa_cycles_svm_static_pruning_tests)

include("${CMAKE_CURRENT_LIST_DIR}/PsyclesShadingTerminatorTests.cmake")

if(TARGET psycles_bridge_blender_import)
    psycles_add_luisa_backend_test(
        TARGET psycles_luisa_cycles_zero_bsdf_tests
        SOURCE tests/test_luisa_cycles_zero_bsdf.cpp
        TEST_STEM luisa_cycles_zero_bsdf
        LIBRARIES Psycles::engine Psycles::bridge_blender_import)
    target_compile_definitions(psycles_luisa_cycles_zero_bsdf_tests PRIVATE
        PSYCLES_ZERO_BSDF_SCENE="${PROJECT_SOURCE_DIR}/tests/data/cycles_zero_bsdf_scene.json"
        PSYCLES_ZERO_BSDF_GEOMETRY="${PROJECT_SOURCE_DIR}/tests/data/cycles_zero_bsdf_geometry.txt"
        PSYCLES_ZERO_BSDF_TRACE="${PROJECT_SOURCE_DIR}/tests/data/cycles_zero_bsdf_trace.txt")
    if(TEST psycles.luisa_cycles_zero_bsdf_vk)
        set_tests_properties(psycles.luisa_cycles_zero_bsdf_vk PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
    endif()
endif()

if(PSYCLES_ENABLE_OPENIMAGEIO)
    add_executable(psycles_scene_jpeg_decode_tests tests/test_scene_jpeg_decode.cpp)
    target_link_libraries(psycles_scene_jpeg_decode_tests PRIVATE Psycles::engine)
    target_compile_definitions(psycles_scene_jpeg_decode_tests PRIVATE
        PSYCLES_JPEG_ORACLE_DIRECTORY="${PROJECT_SOURCE_DIR}/tests/data")
    add_test(NAME psycles.scene_jpeg_decode COMMAND psycles_scene_jpeg_decode_tests)
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_subsurface_schedule_tests
    SOURCE tests/test_luisa_cycles_subsurface_schedule.cpp
    TEST_STEM luisa_cycles_subsurface_schedule
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_subsurface_schedule_vk)
    set_tests_properties(psycles.luisa_cycles_subsurface_schedule_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_curve_setup_tests
    SOURCE tests/test_luisa_cycles_svm_curve_setup.cpp
    TEST_STEM luisa_cycles_svm_curve_setup
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_curve_setup_tests PRIVATE
    PSYCLES_CURVE_SETUP_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_curve_setup.txt")
if(TEST psycles.luisa_cycles_svm_curve_setup_vk)
    set_tests_properties(psycles.luisa_cycles_svm_curve_setup_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_surface_geometry_tests
    SOURCE tests/test_luisa_cycles_svm_surface_geometry.cpp
    TEST_STEM luisa_cycles_svm_surface_geometry
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_surface_geometry_tests PRIVATE
    PSYCLES_NATIVE_SHADOW_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_native_shadow.txt")
if(TEST psycles.luisa_cycles_svm_surface_geometry_vk)
    set_tests_properties(psycles.luisa_cycles_svm_surface_geometry_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_subsurface_exit_tests
    SOURCE tests/test_luisa_cycles_svm_subsurface_exit.cpp
    TEST_STEM luisa_cycles_svm_subsurface_exit
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_subsurface_exit_tests PRIVATE
    PSYCLES_SUBSURFACE_EXIT_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_subsurface_exit.txt")
if(TEST psycles.luisa_cycles_svm_subsurface_exit_vk)
    set_tests_properties(psycles.luisa_cycles_svm_subsurface_exit_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_map_range_tests
    SOURCE tests/test_luisa_cycles_svm_map_range.cpp
    TEST_STEM luisa_cycles_svm_map_range
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_map_range_tests PRIVATE
    PSYCLES_MAP_RANGE_WORDS="${PROJECT_SOURCE_DIR}/tests/data/cycles_map_range_words.txt"
    PSYCLES_MAP_RANGE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_map_range_runtime.txt"
    PSYCLES_MAP_RANGE_ROUNDING="${PROJECT_SOURCE_DIR}/tests/data/cycles_map_range_rounding.txt")
if(TEST psycles.luisa_cycles_svm_map_range_vk)
    set_tests_properties(psycles.luisa_cycles_svm_map_range_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_analytic_sky_tests
    SOURCE tests/test_luisa_cycles_svm_analytic_sky.cpp
    TEST_STEM luisa_cycles_svm_analytic_sky
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_analytic_sky_tests PRIVATE
    PSYCLES_HOSEK_WORDS="${PROJECT_SOURCE_DIR}/tests/data/cycles_hosek_sky_words.txt"
    PSYCLES_PREETHAM_WORDS="${PROJECT_SOURCE_DIR}/tests/data/cycles_preetham_sky_words.txt"
    PSYCLES_ANALYTIC_SKY_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_analytic_sky_runtime.txt")
target_compile_definitions(psycles_luisa_cycles_svm_analytic_sky_tests PRIVATE
    PSYCLES_ANALYTIC_SKY_ROUNDING="${PROJECT_SOURCE_DIR}/tests/data/cycles_analytic_sky_rounding.txt")
if(TEST psycles.luisa_cycles_svm_analytic_sky_vk)
    set_tests_properties(psycles.luisa_cycles_svm_analytic_sky_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_volume_boundary_tests
    SOURCE tests/test_luisa_cycles_volume_boundary.cpp
    TEST_STEM luisa_cycles_volume_boundary
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_volume_boundary_tests PRIVATE
    PSYCLES_VOLUME_BOUNDARY_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_volume_boundary.txt")
if(TARGET psycles_bridge_blender_import)
    psycles_add_luisa_backend_test(
        TARGET psycles_luisa_cycles_path_lifetime_tests
        SOURCE tests/test_luisa_cycles_path_lifetime.cpp
        TEST_STEM luisa_cycles_path_lifetime
        LIBRARIES Psycles::engine Psycles::bridge_blender_import)
    target_compile_definitions(psycles_luisa_cycles_path_lifetime_tests PRIVATE
        PSYCLES_PATH_LIFETIME_FIXTURES="${PROJECT_SOURCE_DIR}/tests/data/cycles_path_lifetime")
    if(TEST psycles.luisa_cycles_path_lifetime_vk)
        set_tests_properties(psycles.luisa_cycles_path_lifetime_vk PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
    endif()
endif()
psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_holdout_state_tests
    SOURCE tests/test_luisa_cycles_holdout_state.cpp
    TEST_STEM luisa_cycles_holdout_state
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_holdout_state_tests PRIVATE
    PSYCLES_HOLDOUT_STATE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_holdout_state.txt")
if(TEST psycles.luisa_cycles_holdout_state_vk)
    set_tests_properties(psycles.luisa_cycles_holdout_state_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()
if(TARGET psycles_bridge_blender_import)
    psycles_add_luisa_backend_test(
        TARGET psycles_luisa_cycles_holdout_render_tests
        SOURCE tests/test_luisa_cycles_holdout_render.cpp
        TEST_STEM luisa_cycles_holdout_render
        LIBRARIES Psycles::engine Psycles::bridge_blender_import)
    target_compile_definitions(psycles_luisa_cycles_holdout_render_tests PRIVATE
        PSYCLES_HOLDOUT_FIXTURES="${PROJECT_SOURCE_DIR}/tests/data/cycles_holdout")
    if(TEST psycles.luisa_cycles_holdout_render_vk)
        set_tests_properties(psycles.luisa_cycles_holdout_render_vk PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
    endif()
endif()
psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_ray_portal_state_tests
    SOURCE tests/test_luisa_cycles_ray_portal_state.cpp
    TEST_STEM luisa_cycles_ray_portal_state
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_ray_portal_state_tests PRIVATE
    PSYCLES_RAY_PORTAL_STATE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_ray_portal_state.txt")
if(TEST psycles.luisa_cycles_ray_portal_state_vk)
    set_tests_properties(psycles.luisa_cycles_ray_portal_state_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()
if(TARGET psycles_bridge_blender_import)
    psycles_add_luisa_backend_test(
        TARGET psycles_luisa_cycles_ray_portal_render_tests
        SOURCE tests/test_luisa_cycles_ray_portal_render.cpp
        TEST_STEM luisa_cycles_ray_portal_render
        LIBRARIES Psycles::engine Psycles::bridge_blender_import)
    target_compile_definitions(psycles_luisa_cycles_ray_portal_render_tests PRIVATE
        PSYCLES_RAY_PORTAL_RENDER_FIXTURES="${PROJECT_SOURCE_DIR}/tests/data/cycles_ray_portal_render")
    if(TEST psycles.luisa_cycles_ray_portal_render_vk)
        set_tests_properties(psycles.luisa_cycles_ray_portal_render_vk PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
    endif()
    psycles_add_luisa_backend_test(
        TARGET psycles_luisa_cycles_volume_emission_film_tests
        SOURCE tests/test_luisa_cycles_volume_emission_film.cpp
        TEST_STEM luisa_cycles_volume_emission_film
        LIBRARIES Psycles::engine Psycles::bridge_blender_import)
    target_compile_definitions(psycles_luisa_cycles_volume_emission_film_tests PRIVATE
        PSYCLES_VOLUME_FILM_SCENE="${PROJECT_SOURCE_DIR}/tests/data/cycles_volume_emission_transport_scene.json"
        PSYCLES_VOLUME_FILM_GEOMETRY="${PROJECT_SOURCE_DIR}/tests/data/cycles_volume_emission_geometry.txt"
        PSYCLES_VOLUME_FILM_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_volume_emission_film.txt")
endif()
foreach(_volume_test IN ITEMS boundary emission_film)
    if(TEST psycles.luisa_cycles_volume_${_volume_test}_vk)
        set_tests_properties(psycles.luisa_cycles_volume_${_volume_test}_vk PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_volume_emission_tests
    SOURCE tests/test_luisa_cycles_svm_volume_emission.cpp
    TEST_STEM luisa_cycles_svm_volume_emission
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_volume_emission_tests PRIVATE
    PSYCLES_VOLUME_EMISSION_WORDS="${PROJECT_SOURCE_DIR}/tests/data/cycles_volume_emission_words.txt"
    PSYCLES_VOLUME_EMISSION_RUNTIME="${PROJECT_SOURCE_DIR}/tests/data/cycles_volume_emission_runtime.txt")
if(TEST psycles.luisa_cycles_svm_volume_emission_vk)
    set_tests_properties(psycles.luisa_cycles_svm_volume_emission_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_volume_tests
    SOURCE tests/test_luisa_cycles_svm_volume.cpp
    TEST_STEM luisa_cycles_svm_volume
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_volume_tests PRIVATE
    PSYCLES_VOLUME_SVM_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_volume.txt")
if(TEST psycles.luisa_cycles_svm_volume_vk)
    set_tests_properties(psycles.luisa_cycles_svm_volume_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_shadow_pipeline_tests
    SOURCE tests/test_luisa_cycles_shadow_pipeline.cpp
    TEST_STEM luisa_cycles_shadow_pipeline
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_shadow_pipeline_tests PRIVATE
    PSYCLES_SHADOW_QUEUE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_shadow_queue.txt")
if(TEST psycles.luisa_cycles_shadow_pipeline_vk)
    set_tests_properties(psycles.luisa_cycles_shadow_pipeline_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_shadow_queue_tests
    SOURCE tests/test_luisa_cycles_shadow_queue.cpp
    TEST_STEM luisa_cycles_shadow_queue
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_shadow_queue_tests PRIVATE
    PSYCLES_SHADOW_QUEUE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_shadow_queue.txt")
if(TEST psycles.luisa_cycles_shadow_queue_vk)
    set_tests_properties(psycles.luisa_cycles_shadow_queue_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_native_shadow_tests
    SOURCE tests/test_luisa_cycles_svm_native_shadow.cpp
    TEST_STEM luisa_cycles_svm_native_shadow
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_native_shadow_tests PRIVATE
    PSYCLES_NATIVE_SHADOW_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_native_shadow.txt")
if(TEST psycles.luisa_cycles_svm_native_shadow_vk)
    set_tests_properties(psycles.luisa_cycles_svm_native_shadow_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_shadow_surface_tests
    SOURCE tests/test_luisa_cycles_svm_shadow_surface.cpp
    TEST_STEM luisa_cycles_svm_shadow_surface
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_shadow_surface_tests PRIVATE
    PSYCLES_SHADOW_SURFACE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_shadow_surface.txt")
if(TEST psycles.luisa_cycles_svm_shadow_surface_vk)
    set_tests_properties(psycles.luisa_cycles_svm_shadow_surface_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_closure_budget_tests
    SOURCE tests/test_luisa_cycles_svm_closure_budget.cpp
    TEST_STEM luisa_cycles_svm_closure_budget
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_closure_budget_vk)
    set_tests_properties(psycles.luisa_cycles_svm_closure_budget_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_stack_extent_tests
    SOURCE tests/test_luisa_cycles_svm_stack_extent.cpp
    TEST_STEM luisa_cycles_svm_stack_extent
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_stack_extent_vk)
    set_tests_properties(psycles.luisa_cycles_svm_stack_extent_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_scene_metadata_tests
    SOURCE tests/test_luisa_cycles_svm_scene_metadata.cpp
    TEST_STEM luisa_cycles_svm_scene_metadata
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_scene_metadata_vk)
    set_tests_properties(psycles.luisa_cycles_svm_scene_metadata_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_scene_admission_tests
    SOURCE tests/test_luisa_cycles_svm_scene_admission.cpp
    TEST_STEM luisa_cycles_svm_scene_admission
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_scene_admission_vk)
    set_tests_properties(psycles.luisa_cycles_svm_scene_admission_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

if(TARGET psycles_bridge_blender_import)
    psycles_add_luisa_backend_test(
        TARGET psycles_luisa_cycles_svm_scene_compilation_tests
        SOURCE tests/test_luisa_cycles_svm_scene_compilation.cpp
        TEST_STEM luisa_cycles_svm_scene_compilation
        LIBRARIES Psycles::engine Psycles::bridge_blender_import)
    target_compile_definitions(psycles_luisa_cycles_svm_scene_compilation_tests PRIVATE
        PSYCLES_CAMERA_SCENE="${PROJECT_SOURCE_DIR}/tests/data/cycles_camera_data_scene.json"
        PSYCLES_CAMERA_WORDS="${PROJECT_SOURCE_DIR}/tests/data/cycles_camera_data_words.txt")
    if(TEST psycles.luisa_cycles_svm_scene_compilation_vk)
        set_tests_properties(psycles.luisa_cycles_svm_scene_compilation_vk PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
    endif()
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_camera_transform_tests
    SOURCE tests/test_luisa_cycles_camera_transform.cpp
    TEST_STEM luisa_cycles_camera_transform
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_camera_transform_tests PRIVATE
    PSYCLES_CAMERA_TRANSFORM_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_camera_transform.txt")
if(TEST psycles.luisa_cycles_camera_transform_vk)
    set_tests_properties(psycles.luisa_cycles_camera_transform_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_camera_ray_tests
    SOURCE tests/test_luisa_cycles_camera_ray.cpp
    TEST_STEM luisa_cycles_camera_ray
    LIBRARIES Psycles::engine Psycles::host_sensors)
target_compile_definitions(psycles_luisa_cycles_camera_ray_tests PRIVATE
    PSYCLES_CAMERA_RAY_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_camera_ray.txt")
if(TEST psycles.luisa_cycles_camera_ray_vk)
    set_tests_properties(psycles.luisa_cycles_camera_ray_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_opencv_lens_tests
    SOURCE tests/test_luisa_opencv_lens.cpp
    TEST_STEM luisa_opencv_lens
    LIBRARIES Psycles::engine Psycles::host_sensors)
if(TARGET Psycles::bridge_usd_import)
    target_link_libraries(psycles_luisa_opencv_lens_tests PRIVATE Psycles::bridge_usd_import)
    target_compile_definitions(psycles_luisa_opencv_lens_tests PRIVATE PSYCLES_HAS_USD_IMPORT=1)
endif()
if(TEST psycles.luisa_opencv_lens_vk)
    set_tests_properties(psycles.luisa_opencv_lens_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_surface_queue_tests
    SOURCE tests/test_luisa_cycles_surface_queue.cpp
    TEST_STEM luisa_cycles_surface_queue
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_surface_queue_tests PRIVATE
    PSYCLES_SURFACE_QUEUE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_wavefront_sort.txt")
if(TEST psycles.luisa_cycles_surface_queue_vk)
    set_tests_properties(psycles.luisa_cycles_surface_queue_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_background_sun_sample_tests
    SOURCE tests/test_luisa_background_sun_sample.cpp
    TEST_STEM luisa_background_sun_sample
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_background_sun_sample_tests PRIVATE
    PSYCLES_BACKGROUND_SUN_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_background_sun_sample.txt")
if(TEST psycles.luisa_background_sun_sample_vk)
    set_tests_properties(psycles.luisa_background_sun_sample_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_nee_setup_tests
    SOURCE tests/test_luisa_cycles_svm_nee_setup.cpp
    TEST_STEM luisa_cycles_svm_nee_setup
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_nee_setup_tests PRIVATE
    PSYCLES_NEE_SETUP_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_nee_setup.txt")
if(TEST psycles.luisa_cycles_svm_nee_setup_vk)
    set_tests_properties(psycles.luisa_cycles_svm_nee_setup_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_nee_tests
    SOURCE tests/test_luisa_cycles_svm_nee.cpp
    TEST_STEM luisa_cycles_svm_nee
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_nee_tests PRIVATE
    PSYCLES_LIGHT_EMISSION_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_light_emission.txt")
if(TEST psycles.luisa_cycles_svm_nee_vk)
    set_tests_properties(psycles.luisa_cycles_svm_nee_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_light_emission_tests
    SOURCE tests/test_luisa_cycles_svm_light_emission.cpp
    TEST_STEM luisa_cycles_svm_light_emission
    LIBRARIES Psycles::engine)
target_compile_definitions(
    psycles_luisa_cycles_svm_light_emission_tests PRIVATE
    PSYCLES_LIGHT_EMISSION_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_light_emission.txt")
if(TEST psycles.luisa_cycles_svm_light_emission_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_light_emission_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

# Surface and closure fixtures share the same per-backend registration policy.
# Keep the inventory out of the project root so adding one semantic regression
# does not make the top-level build description grow without bound.
psycles_add_luisa_backend_test(
    TARGET psycles_luisa_ray_differential_tests
    SOURCE tests/test_luisa_ray_differential.cpp
    TEST_STEM luisa_ray_differential
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_film_light_tests
    SOURCE tests/test_luisa_cycles_film_light.cpp
    TEST_STEM luisa_cycles_film_light
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_random_walk_tests
    SOURCE tests/test_luisa_random_walk.cpp
    TEST_STEM luisa_random_walk
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_thin_film_fresnel_tests
    SOURCE tests/test_luisa_thin_film_fresnel.cpp
    TEST_STEM luisa_thin_film_fresnel
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_thin_film_fresnel_vk)
    set_tests_properties(
        psycles.luisa_thin_film_fresnel_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_spectrum_tests
    SOURCE tests/test_luisa_cycles_spectrum.cpp
    TEST_STEM luisa_cycles_spectrum
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_spectrum_vk)
    set_tests_properties(
        psycles.luisa_cycles_spectrum_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_spectral_furnace_tests
    SOURCE tests/test_luisa_spectral_furnace.cpp
    TEST_STEM luisa_spectral_furnace
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_spectral_furnace_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(TEST psycles.luisa_spectral_furnace_vk)
    set_tests_properties(
        psycles.luisa_spectral_furnace_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_noise_callable_tests
    SOURCE tests/test_luisa_noise_callable.cpp
    TEST_STEM luisa_noise_callable
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_tests
    SOURCE tests/test_luisa_cycles_svm.cpp
    TEST_STEM luisa_cycles_svm
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_wireframe_tests
    SOURCE tests/test_luisa_cycles_svm_wireframe.cpp
    TEST_STEM luisa_cycles_svm_wireframe
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_bump_state_tests
    SOURCE tests/test_luisa_cycles_svm_bump_state.cpp
    TEST_STEM luisa_cycles_svm_bump_state
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_bump_state_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_bump_state_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_vector_displacement_tests
    SOURCE tests/test_luisa_cycles_svm_vector_displacement.cpp
    TEST_STEM luisa_cycles_svm_vector_displacement
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_vector_displacement_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_vector_displacement_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_primitive_attribute_tests
    SOURCE tests/test_luisa_cycles_svm_primitive_attribute.cpp
    TEST_STEM luisa_cycles_svm_primitive_attribute
    LIBRARIES Psycles::luisa)

# This fixture validates the transactional host-side DeviceScene projection;
# it deliberately owns no device so one proof covers every backend upload.
add_executable(
    psycles_luisa_cycles_svm_geometry_scene_tests
    tests/test_luisa_cycles_svm_geometry_scene.cpp)
target_link_libraries(
    psycles_luisa_cycles_svm_geometry_scene_tests
    PRIVATE Psycles::engine)
target_compile_features(
    psycles_luisa_cycles_svm_geometry_scene_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_cycles_svm_geometry_scene_tests
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(
    NAME psycles.luisa_cycles_svm_geometry_scene
    COMMAND psycles_luisa_cycles_svm_geometry_scene_tests)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_geometry_runtime_tests
    SOURCE tests/test_luisa_cycles_svm_geometry_runtime.cpp
    TEST_STEM luisa_cycles_svm_geometry_runtime
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_geometry_runtime_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_geometry_runtime_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_texture_coordinate_tests
    SOURCE tests/test_luisa_cycles_svm_texture_coordinate.cpp
    TEST_STEM luisa_cycles_svm_texture_coordinate
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_texture_coordinate_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_texture_coordinate_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_image_tests
    SOURCE tests/test_luisa_cycles_svm_image.cpp
    TEST_STEM luisa_cycles_svm_image
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_image_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_image_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_sky_tests
    SOURCE tests/test_luisa_cycles_svm_sky.cpp
    TEST_STEM luisa_cycles_svm_sky
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_sky_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_sky_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_mapping_tests
    SOURCE tests/test_luisa_cycles_svm_mapping.cpp
    TEST_STEM luisa_cycles_svm_mapping
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_mapping_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_mapping_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_vector_math_tests
    SOURCE tests/test_luisa_cycles_svm_vector_math.cpp
    TEST_STEM luisa_cycles_svm_vector_math
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_vector_math_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_vector_math_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_noise_tests
    SOURCE tests/test_luisa_cycles_svm_noise.cpp
    TEST_STEM luisa_cycles_svm_noise
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_noise_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_noise_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_white_noise_tests
    SOURCE tests/test_luisa_cycles_svm_white_noise.cpp
    TEST_STEM luisa_cycles_svm_white_noise
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_white_noise_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_white_noise_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_gradient_tests
    SOURCE tests/test_luisa_cycles_svm_gradient.cpp
    TEST_STEM luisa_cycles_svm_gradient
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_gradient_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_gradient_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_voronoi_tests
    SOURCE tests/test_luisa_cycles_svm_voronoi.cpp
    TEST_STEM luisa_cycles_svm_voronoi
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_voronoi_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_voronoi_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_voronoi_octave_tests
    SOURCE tests/test_luisa_cycles_svm_voronoi_octave.cpp
    TEST_STEM luisa_cycles_svm_voronoi_octave
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_voronoi_octave_tests PRIVATE
    PSYCLES_VORONOI_OCTAVE_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_voronoi_octave_state.txt")
if(TEST psycles.luisa_cycles_svm_voronoi_octave_vk)
    set_tests_properties(psycles.luisa_cycles_svm_voronoi_octave_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_gabor_tests
    SOURCE tests/test_luisa_cycles_svm_gabor.cpp
    TEST_STEM luisa_cycles_svm_gabor
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_gabor_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_gabor_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_spectral_tests
    SOURCE tests/test_luisa_cycles_svm_spectral.cpp
    TEST_STEM luisa_cycles_svm_spectral
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_spectral_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_spectral_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_procedural_texture_tests
    SOURCE tests/test_luisa_cycles_svm_procedural_texture.cpp
    TEST_STEM luisa_cycles_svm_procedural_texture
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_procedural_texture_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_procedural_texture_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_rgb_ramp_tests
    SOURCE tests/test_luisa_cycles_svm_rgb_ramp.cpp
    TEST_STEM luisa_cycles_svm_rgb_ramp
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_rgb_ramp_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_rgb_ramp_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_rgb_curve_tests
    SOURCE tests/test_luisa_cycles_svm_rgb_curve.cpp
    TEST_STEM luisa_cycles_svm_rgb_curve
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_rgb_curve_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_rgb_curve_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_curve_family_tests
    SOURCE tests/test_luisa_cycles_svm_curve_family.cpp
    TEST_STEM luisa_cycles_svm_curve_family
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_curve_family_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_curve_family_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_camera_tests
    SOURCE tests/test_luisa_cycles_svm_camera.cpp
    TEST_STEM luisa_cycles_svm_camera
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_camera_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_camera_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_fresnel_tests
    SOURCE tests/test_luisa_cycles_svm_fresnel.cpp
    TEST_STEM luisa_cycles_svm_fresnel
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_fresnel_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_fresnel_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_light_path_tests
    SOURCE tests/test_luisa_cycles_svm_light_path.cpp
    TEST_STEM luisa_cycles_svm_light_path
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_light_path_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_light_path_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_info_tests
    SOURCE tests/test_luisa_cycles_svm_info.cpp
    TEST_STEM luisa_cycles_svm_info
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_info_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_info_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_normal_tests
    SOURCE tests/test_luisa_cycles_svm_normal.cpp
    TEST_STEM luisa_cycles_svm_normal
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_normal_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_normal_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_normal_map_tangent_tests
    SOURCE tests/test_luisa_cycles_svm_normal_map_tangent.cpp
    TEST_STEM luisa_cycles_svm_normal_map_tangent
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_normal_map_tangent_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_normal_map_tangent_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_closure_pool_tests
    SOURCE tests/test_luisa_cycles_svm_closure_pool.cpp
    TEST_STEM luisa_cycles_svm_closure_pool
    LIBRARIES Psycles::engine)
target_compile_definitions(
    psycles_luisa_cycles_svm_closure_pool_tests PRIVATE
    PSYCLES_CLOSURE_POOL_ORACLE_PATH="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_closure_pool.txt")
if(TEST psycles.luisa_cycles_svm_closure_pool_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_closure_pool_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_closure_tests
    SOURCE tests/test_luisa_cycles_svm_closure.cpp
    TEST_STEM luisa_cycles_svm_closure
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_closure_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_closure_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_closure_guards_tests
    SOURCE tests/test_luisa_cycles_svm_closure_guards.cpp
    TEST_STEM luisa_cycles_svm_closure_guards
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_cycles_svm_closure_guards_tests PRIVATE
    PSYCLES_CLOSURE_GUARDS_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_closure_guards_state.txt")
if(TEST psycles.luisa_cycles_svm_closure_guards_vk)
    set_tests_properties(psycles.luisa_cycles_svm_closure_guards_vk PROPERTIES ENVIRONMENT
        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_tests
    SOURCE tests/test_luisa_cycles_svm_principled.cpp
    TEST_STEM luisa_cycles_svm_principled
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_subsurface_tests
    SOURCE tests/test_luisa_cycles_svm_principled_subsurface.cpp
    TEST_STEM luisa_cycles_svm_principled_subsurface
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_subsurface_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_subsurface_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_standalone_bssrdf_tests
    SOURCE tests/test_luisa_cycles_svm_standalone_bssrdf.cpp
    TEST_STEM luisa_cycles_svm_standalone_bssrdf
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_standalone_bssrdf_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_standalone_bssrdf_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_standalone_sheen_tests
    SOURCE tests/test_luisa_cycles_svm_standalone_sheen.cpp
    TEST_STEM luisa_cycles_svm_standalone_sheen
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_standalone_sheen_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_standalone_sheen_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_standalone_toon_tests
    SOURCE tests/test_luisa_cycles_svm_standalone_toon.cpp
    TEST_STEM luisa_cycles_svm_standalone_toon
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_standalone_toon_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_standalone_toon_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_standalone_ray_portal_tests
    SOURCE tests/test_luisa_cycles_svm_standalone_ray_portal.cpp
    TEST_STEM luisa_cycles_svm_standalone_ray_portal
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_standalone_ray_portal_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_standalone_ray_portal_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_standalone_hair_tests
    SOURCE tests/test_luisa_cycles_svm_standalone_hair.cpp
    TEST_STEM luisa_cycles_svm_standalone_hair
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_standalone_hair_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_standalone_hair_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_hair_scattering_tests
    SOURCE tests/test_luisa_cycles_svm_hair_scattering.cpp
    TEST_STEM luisa_cycles_svm_hair_scattering
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_hair_scattering_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_hair_scattering_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_rough_diffuse_tests
    SOURCE tests/test_luisa_rough_diffuse.cpp
    TEST_STEM luisa_rough_diffuse
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_rough_diffuse_vk)
    set_tests_properties(
        psycles.luisa_rough_diffuse_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_simple_scattering_tests
    SOURCE tests/test_luisa_cycles_svm_simple_scattering.cpp
    TEST_STEM luisa_cycles_svm_simple_scattering
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_simple_scattering_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_simple_scattering_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_toon_scattering_tests
    SOURCE tests/test_luisa_cycles_svm_toon_scattering.cpp
    TEST_STEM luisa_cycles_svm_toon_scattering
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_toon_scattering_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_toon_scattering_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_sheen_scattering_tests
    SOURCE tests/test_luisa_cycles_svm_sheen_scattering.cpp
    TEST_STEM luisa_cycles_svm_sheen_scattering
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_sheen_scattering_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_sheen_scattering_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_microfacet_scattering_tests
    SOURCE tests/test_luisa_cycles_svm_microfacet_scattering.cpp
    TEST_STEM luisa_cycles_svm_microfacet_scattering
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_microfacet_scattering_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_microfacet_scattering_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_microfacet_union_tests
    SOURCE tests/test_luisa_cycles_svm_microfacet_union.cpp
    TEST_STEM luisa_cycles_svm_microfacet_union
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_microfacet_union_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_microfacet_union_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_ashikhmin_shirley_scattering_tests
    SOURCE tests/test_luisa_cycles_svm_ashikhmin_shirley_scattering.cpp
    TEST_STEM luisa_cycles_svm_ashikhmin_shirley_scattering
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_ashikhmin_shirley_scattering_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_ashikhmin_shirley_scattering_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_bsdf_dispatch_tests
    SOURCE tests/test_luisa_cycles_svm_bsdf_dispatch.cpp
    TEST_STEM luisa_cycles_svm_bsdf_dispatch
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_bsdf_dispatch_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_bsdf_dispatch_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_surface_shader_tests
    SOURCE tests/test_luisa_cycles_svm_surface_shader.cpp
    TEST_STEM luisa_cycles_svm_surface_shader
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_surface_shader_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_surface_shader_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_transport_tests
    SOURCE tests/test_luisa_cycles_svm_transport.cpp
    TEST_STEM luisa_cycles_svm_transport
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_transport_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_transport_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_hair_chiang_tests
    SOURCE tests/test_luisa_cycles_svm_principled_hair_chiang.cpp
    TEST_STEM luisa_cycles_svm_principled_hair_chiang
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_hair_chiang_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_hair_chiang_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_hair_chiang_scattering_tests
    SOURCE tests/test_luisa_cycles_svm_principled_hair_chiang_scattering.cpp
    TEST_STEM luisa_cycles_svm_principled_hair_chiang_scattering
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_hair_chiang_scattering_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_hair_chiang_scattering_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_hair_huang_tests
    SOURCE tests/test_luisa_cycles_svm_principled_hair_huang.cpp
    TEST_STEM luisa_cycles_svm_principled_hair_huang
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_hair_huang_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_hair_huang_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_hair_huang_scattering_tests
    SOURCE tests/test_luisa_cycles_svm_principled_hair_huang_scattering.cpp
    TEST_STEM luisa_cycles_svm_principled_hair_huang_scattering
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_hair_huang_scattering_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_hair_huang_scattering_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_sheen_tests
    SOURCE tests/test_luisa_cycles_svm_principled_sheen.cpp
    TEST_STEM luisa_cycles_svm_principled_sheen
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_sheen_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_sheen_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_coat_tests
    SOURCE tests/test_luisa_cycles_svm_principled_coat.cpp
    TEST_STEM luisa_cycles_svm_principled_coat
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_coat_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_coat_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_metallic_tests
    SOURCE tests/test_luisa_cycles_svm_principled_metallic.cpp
    TEST_STEM luisa_cycles_svm_principled_metallic
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_metallic_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_metallic_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_transmission_tests
    SOURCE tests/test_luisa_cycles_svm_principled_transmission.cpp
    TEST_STEM luisa_cycles_svm_principled_transmission
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_transmission_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_transmission_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_principled_thin_wall_tests
    SOURCE tests/test_luisa_cycles_svm_principled_thin_wall.cpp
    TEST_STEM luisa_cycles_svm_principled_thin_wall
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_cycles_svm_principled_thin_wall_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_principled_thin_wall_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_light_falloff_tests
    SOURCE tests/test_luisa_cycles_svm_light_falloff.cpp
    TEST_STEM luisa_cycles_svm_light_falloff
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_light_falloff_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_light_falloff_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_ies_tests
    SOURCE tests/test_luisa_cycles_svm_ies.cpp
    TEST_STEM luisa_cycles_svm_ies
    LIBRARIES Psycles::luisa)
if(TEST psycles.luisa_cycles_svm_ies_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_ies_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_direct_lighting_plan_tests
    SOURCE tests/test_luisa_direct_lighting_plan.cpp
    TEST_STEM luisa_direct_lighting_plan
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_fmod_tests
    SOURCE tests/test_luisa_fmod.cpp
    TEST_STEM luisa_fmod
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_magic_texture_tests
    SOURCE tests/test_luisa_magic_texture.cpp
    TEST_STEM luisa_magic_texture
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_light_tree_tests
    SOURCE tests/test_luisa_light_tree.cpp
    TEST_STEM luisa_light_tree
    LIBRARIES Psycles::engine Psycles::host_lights)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_direct_jit_stack_tests
    SOURCE tests/test_luisa_cycles_svm_direct_jit_stack.cpp
    TEST_STEM luisa_cycles_svm_direct_jit_stack
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_cycles_svm_direct_jit_stack_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_bsdf_chi2_tests
    SOURCE tests/test_luisa_cycles_svm_bsdf_chi2.cpp
    TEST_STEM luisa_cycles_svm_bsdf_chi2
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_cycles_svm_bsdf_chi2_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(TEST psycles.luisa_cycles_svm_bsdf_chi2_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_bsdf_chi2_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_cycles_svm_bsdf_invariants_tests
    SOURCE tests/test_luisa_cycles_svm_bsdf_invariants.cpp
    TEST_STEM luisa_cycles_svm_bsdf_invariants
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_cycles_svm_bsdf_invariants_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(TEST psycles.luisa_cycles_svm_bsdf_invariants_vk)
    set_tests_properties(
        psycles.luisa_cycles_svm_bsdf_invariants_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_bsdf_white_furnace_tests
    SOURCE tests/test_luisa_bsdf_white_furnace.cpp
    TEST_STEM luisa_bsdf_white_furnace
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_bsdf_white_furnace_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(TEST psycles.luisa_bsdf_white_furnace_vk)
    set_tests_properties(
        psycles.luisa_bsdf_white_furnace_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_surface_bucket_and_sort_tests
    SOURCE tests/test_luisa_surface_bucket_and_sort.cpp
    TEST_STEM luisa_surface_bucket_and_sort
    LIBRARIES Psycles::engine)
if(TEST psycles.luisa_surface_bucket_and_sort_vk)
    set_tests_properties(
        psycles.luisa_surface_bucket_and_sort_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_film_alpha_integrators_tests
    SOURCE tests/test_luisa_film_alpha_integrators.cpp
    TEST_STEM luisa_film_alpha_integrators
    TIMEOUT 900
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_film_alpha_integrators_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
foreach(_backend IN LISTS _psycles_backends)
    if(TEST psycles.luisa_film_alpha_integrators_${_backend})
        add_test(NAME psycles.restir_shift_addresses_${_backend}
            COMMAND psycles_luisa_film_alpha_integrators_tests ${_backend} --restir-shift-addresses)
    endif()
endforeach()
if(TEST psycles.luisa_film_alpha_integrators_vk)
    set_tests_properties(
        psycles.luisa_film_alpha_integrators_vk
        psycles.restir_shift_addresses_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_custom_integrators_residency_replay_tests
    SOURCE
        tests/test_luisa_custom_integrators_residency_replay.cpp
        tests/test_luisa_coro_spawn.cpp
        tests/test_luisa_restir_shadow_vt.cpp
        tests/test_luisa_small_budget_replay.cpp
        tests/test_luisa_runner_memory_quote.cpp
    TEST_STEM luisa_custom_integrators_residency_replay
    TIMEOUT 1200
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_custom_integrators_residency_replay_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(PSYCLES_ENABLE_OPENIMAGEIO)
    target_link_libraries(
        psycles_luisa_custom_integrators_residency_replay_tests
        PRIVATE OpenImageIO::OpenImageIO)
endif()
# Cold multi-integrator and cached-path-NRC coroutine pipelines compile dozens
# of specialized XIR/SPIR-V shaders; budget GPU backends explicitly and serialize.
foreach(_backend IN LISTS _psycles_backends)
    set(_replay_case "psycles.luisa_custom_integrators_residency_replay_${_backend}")
    if(TEST "${_replay_case}" AND _backend MATCHES "^(simd|dx|cuda|vk|hip)$")
        set_tests_properties("${_replay_case}" PROPERTIES TIMEOUT 2400 RUN_SERIAL TRUE)
    endif()
    # Independent checks share the replay binary, not the full integrator sweep.
    set(_replay_tests "${_replay_case}")
    foreach(_check IN ITEMS
            coro_spawn_writeback coro_async_tickets coro_async_slots coro_async_domain
            coro_auxiliary_memory coro_nrc_training
            restir_shadow_vt restir_reuse_vt restir_vt_only floor5tex runner_memory_quote
            bdpt_vt_only pssmlt_vt_only mmlt_vt_only veach_mlt_vt_only gdpt_vt_only)
        set(_fast_case "${_replay_case}_${_check}")
        add_test(NAME "${_fast_case}"
            COMMAND psycles_luisa_custom_integrators_residency_replay_tests
                    "${_backend}" "${_check}")
        set(_check_timeout 300)
        if(_check MATCHES "^(restir_reuse_vt|runner_memory_quote|(bdpt|pssmlt|mmlt|veach_mlt|gdpt)_vt_only)$"
           AND _backend MATCHES "^(simd|dx|cuda|vk|hip)$")
            set(_check_timeout 900)
            # A cold quote builds all three bidirectional programs in one
            # process. Allow the same wall clock as the parent replay suite.
            if(_check STREQUAL "runner_memory_quote")
                set(_check_timeout 1200)
            endif()
        endif()
        set_tests_properties("${_fast_case}" PROPERTIES TIMEOUT ${_check_timeout} RUN_SERIAL TRUE)
        if(_check MATCHES "^coro_async_")
            # These fixtures select the exact number of slots in the scheduler config.
            set_property(TEST "${_fast_case}" APPEND PROPERTY ENVIRONMENT_MODIFICATION
                "LUISA_CORO_ASYNC_MAX_SLOTS=unset:")
        endif()
        list(APPEND _replay_tests "${_fast_case}")
    endforeach()
    if(_backend STREQUAL "vk")
        set_tests_properties(${_replay_tests} PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
    endif()
endforeach()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_custom_integrators_environment_tests
    SOURCE tests/test_luisa_custom_integrators_environment.cpp
    TEST_STEM luisa_custom_integrators_environment
    TIMEOUT 1200
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_custom_integrators_environment_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(PSYCLES_ENABLE_OPENIMAGEIO)
    target_link_libraries(
        psycles_luisa_custom_integrators_environment_tests
        PRIVATE OpenImageIO::OpenImageIO)
endif()
foreach(_backend IN LISTS _psycles_backends)
    set(_env_case "psycles.luisa_custom_integrators_environment_${_backend}")
    if(TEST "${_env_case}" AND _backend MATCHES "^(simd|dx|cuda|vk|hip)$")
        set_tests_properties("${_env_case}" PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
    endif()
endforeach()
if(TEST psycles.luisa_custom_integrators_environment_vk)
    set_tests_properties(
        psycles.luisa_custom_integrators_environment_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_custom_integrators_analytic_lights_tests
    SOURCE tests/test_luisa_custom_integrators_analytic_lights.cpp
    TEST_STEM luisa_custom_integrators_analytic_lights
    TIMEOUT 1200
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_custom_integrators_analytic_lights_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(PSYCLES_ENABLE_OPENIMAGEIO)
    target_link_libraries(
        psycles_luisa_custom_integrators_analytic_lights_tests
        PRIVATE OpenImageIO::OpenImageIO)
endif()
foreach(_backend IN LISTS _psycles_backends)
    set(_analytic_case "psycles.luisa_custom_integrators_analytic_lights_${_backend}")
    if(TEST "${_analytic_case}" AND _backend MATCHES "^(simd|dx|cuda|vk|hip)$")
        set_tests_properties("${_analytic_case}" PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
    endif()
endforeach()
if(TEST psycles.luisa_custom_integrators_analytic_lights_vk)
    set_tests_properties(
        psycles.luisa_custom_integrators_analytic_lights_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_custom_integrators_light_tree_linking_tests
    SOURCE tests/test_luisa_custom_integrators_light_tree_linking.cpp
    TEST_STEM luisa_custom_integrators_light_tree_linking
    TIMEOUT 1200
    LIBRARIES Psycles::engine)
target_include_directories(
    psycles_luisa_custom_integrators_light_tree_linking_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(PSYCLES_ENABLE_OPENIMAGEIO)
    target_link_libraries(
        psycles_luisa_custom_integrators_light_tree_linking_tests
        PRIVATE OpenImageIO::OpenImageIO)
endif()
foreach(_backend IN LISTS _psycles_backends)
    set(_lt_link_case "psycles.luisa_custom_integrators_light_tree_linking_${_backend}")
    if(TEST "${_lt_link_case}" AND _backend MATCHES "^(simd|dx|cuda|vk|hip)$")
        set_tests_properties("${_lt_link_case}" PROPERTIES TIMEOUT 2400 RUN_SERIAL TRUE)
    endif()
endforeach()
if(TEST psycles.luisa_custom_integrators_light_tree_linking_vk)
    set_tests_properties(
        psycles.luisa_custom_integrators_light_tree_linking_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_custom_integrators_dof_tests
    SOURCE tests/test_luisa_custom_integrators_dof.cpp
    TEST_STEM luisa_custom_integrators_dof
    TIMEOUT 1200
    LIBRARIES Psycles::engine Psycles::lens_io)
target_include_directories(
    psycles_luisa_custom_integrators_dof_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(
    psycles_luisa_custom_integrators_dof_tests
    PRIVATE PSYCLES_OPTICAL_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures/optics")
if(PSYCLES_ENABLE_OPENIMAGEIO)
    target_link_libraries(
        psycles_luisa_custom_integrators_dof_tests
        PRIVATE OpenImageIO::OpenImageIO)
endif()
foreach(_backend IN LISTS _psycles_backends)
    set(_dof_case "psycles.luisa_custom_integrators_dof_${_backend}")
    if(TEST "${_dof_case}" AND _backend MATCHES "^(simd|dx|cuda|vk|hip)$")
        set_tests_properties("${_dof_case}" PROPERTIES TIMEOUT 2400 RUN_SERIAL TRUE)
    endif()
endforeach()
if(TEST psycles.luisa_custom_integrators_dof_vk)
    set_tests_properties(
        psycles.luisa_custom_integrators_dof_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_custom_integrators_differentials_rng_tests
    SOURCE tests/test_luisa_custom_integrators_differentials_rng.cpp
    TEST_STEM luisa_custom_integrators_differentials_rng
    TIMEOUT 1200
    LIBRARIES Psycles::engine Psycles::host_sensors)
target_include_directories(
    psycles_luisa_custom_integrators_differentials_rng_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(PSYCLES_ENABLE_OPENIMAGEIO)
    target_link_libraries(
        psycles_luisa_custom_integrators_differentials_rng_tests
        PRIVATE OpenImageIO::OpenImageIO)
endif()
foreach(_backend IN LISTS _psycles_backends)
    set(_diff_rng_case "psycles.luisa_custom_integrators_differentials_rng_${_backend}")
    if(TEST "${_diff_rng_case}" AND _backend MATCHES "^(simd|dx|cuda|vk|hip)$")
        set_tests_properties("${_diff_rng_case}" PROPERTIES TIMEOUT 3600 RUN_SERIAL TRUE)
    endif()
endforeach()
if(TEST psycles.luisa_custom_integrators_differentials_rng_vk)
    set_tests_properties(
        psycles.luisa_custom_integrators_differentials_rng_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_custom_integrators_bssrdf_tests
    SOURCE tests/test_luisa_custom_integrators_bssrdf.cpp
    TEST_STEM luisa_custom_integrators_bssrdf
    TIMEOUT 1200
    LIBRARIES Psycles::engine Psycles::scene)
target_include_directories(
    psycles_luisa_custom_integrators_bssrdf_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(PSYCLES_ENABLE_OPENIMAGEIO)
    target_link_libraries(
        psycles_luisa_custom_integrators_bssrdf_tests
        PRIVATE OpenImageIO::OpenImageIO)
endif()
foreach(_backend IN LISTS _psycles_backends)
    set(_bssrdf_case "psycles.luisa_custom_integrators_bssrdf_${_backend}")
    if(TEST "${_bssrdf_case}" AND _backend MATCHES "^(fallback|vk)$")
        set(_joined_case "psycles.luisa_joined_surface_${_backend}")
        add_test(NAME "${_joined_case}"
            COMMAND psycles_luisa_custom_integrators_bssrdf_tests
                "${_backend}" --joined-surface)
        set_tests_properties("${_joined_case}" PROPERTIES
            RUN_SERIAL TRUE TIMEOUT 360)
        if(_backend STREQUAL "vk")
            set_property(TEST "${_joined_case}" APPEND PROPERTY ENVIRONMENT
                "LUISA_VULKAN_USE_XIR=1" "LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1"
                "LUISA_VULKAN_DISABLE_DXC=1")
        endif()
    endif()
    if(TEST "${_bssrdf_case}" AND _backend MATCHES "^(simd|dx|cuda|vk|hip)$")
        set_tests_properties("${_bssrdf_case}" PROPERTIES TIMEOUT 3600 RUN_SERIAL TRUE)
    endif()
endforeach()
if(TEST psycles.luisa_custom_integrators_bssrdf_vk)
    set_tests_properties(
        psycles.luisa_custom_integrators_bssrdf_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

if(TARGET psycles_bridge_blender_import)
    psycles_add_luisa_backend_test(
        TARGET psycles_luisa_custom_integrators_limits_caustics_ao_portal_tests
        SOURCE tests/test_luisa_custom_integrators_limits_caustics_ao_portal.cpp
        TEST_STEM luisa_custom_integrators_limits_caustics_ao_portal
        TIMEOUT 1200
        LIBRARIES Psycles::engine Psycles::scene Psycles::bridge_blender_import)
    target_include_directories(
        psycles_luisa_custom_integrators_limits_caustics_ao_portal_tests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_compile_definitions(
        psycles_luisa_custom_integrators_limits_caustics_ao_portal_tests
        PRIVATE
            PSYCLES_RAY_PORTAL_RENDER_FIXTURES="${PROJECT_SOURCE_DIR}/tests/data/cycles_ray_portal_render")
    if(PSYCLES_ENABLE_OPENIMAGEIO)
        target_link_libraries(
            psycles_luisa_custom_integrators_limits_caustics_ao_portal_tests
            PRIVATE OpenImageIO::OpenImageIO)
    endif()
    foreach(_backend IN LISTS _psycles_backends)
        set(_c10_case "psycles.luisa_custom_integrators_limits_caustics_ao_portal_${_backend}")
        if(TEST "${_c10_case}" AND _backend MATCHES "^(simd|dx|cuda|vk|hip)$")
            set_tests_properties("${_c10_case}" PROPERTIES TIMEOUT 3600 RUN_SERIAL TRUE)
        endif()
    endforeach()
    if(TEST psycles.luisa_custom_integrators_limits_caustics_ao_portal_vk)
        set_tests_properties(
            psycles.luisa_custom_integrators_limits_caustics_ao_portal_vk
            PROPERTIES ENVIRONMENT
                "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
    endif()
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_scheduler_factory_tests
    SOURCE tests/test_scheduler_factory.cpp
    TEST_STEM scheduler_factory
    LIBRARIES Psycles::engine)
if(TEST psycles.scheduler_factory_vk)
    set_tests_properties(
        psycles.scheduler_factory_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_bidir_branch_pdf_tests
    SOURCE tests/test_luisa_bidir_branch_pdf.cpp
    TEST_STEM luisa_bidir_branch_pdf
    LIBRARIES Psycles::engine Psycles::host_sensors)
target_include_directories(
    psycles_luisa_bidir_branch_pdf_tests
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(TEST psycles.luisa_bidir_branch_pdf_vk)
    set_tests_properties(
        psycles.luisa_bidir_branch_pdf_vk
        PROPERTIES ENVIRONMENT
            "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
endif()
