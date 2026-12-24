add_executable(
    psycles_luisa_volume_phase_tests
    tests/test_luisa_volume_phase.cpp)
target_link_libraries(
    psycles_luisa_volume_phase_tests
    PRIVATE Psycles::luisa)
target_compile_features(
    psycles_luisa_volume_phase_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_volume_phase_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_volume_phase_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_volume_phase_fallback
        COMMAND
            psycles_luisa_volume_phase_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_volume_phase_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_volume_phase_hip
        COMMAND
            psycles_luisa_volume_phase_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_volume_phase_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_volume_phase_vk
        COMMAND
            psycles_luisa_volume_phase_tests
            vk)
endif()

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_phase_mis_tests
    SOURCE tests/test_luisa_volume_phase_mis.cpp
    TEST_STEM luisa_volume_phase_mis
    LIBRARIES Psycles::luisa)

add_executable(
    psycles_luisa_volume_stack_tests
    tests/test_luisa_volume_stack.cpp)
target_link_libraries(
    psycles_luisa_volume_stack_tests
    PRIVATE Psycles::luisa)
target_compile_features(
    psycles_luisa_volume_stack_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_volume_stack_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_volume_stack_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_volume_stack_fallback
        COMMAND
            psycles_luisa_volume_stack_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_volume_stack_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_volume_stack_hip
        COMMAND
            psycles_luisa_volume_stack_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_volume_stack_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_volume_stack_vk
        COMMAND
            psycles_luisa_volume_stack_tests
            vk)
endif()

add_executable(
    psycles_luisa_homogeneous_volume_tests
    tests/test_luisa_homogeneous_volume.cpp)
target_link_libraries(
    psycles_luisa_homogeneous_volume_tests
    PRIVATE Psycles::luisa)
target_compile_features(
    psycles_luisa_homogeneous_volume_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_homogeneous_volume_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_homogeneous_volume_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_homogeneous_volume_fallback
        COMMAND
            psycles_luisa_homogeneous_volume_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_homogeneous_volume_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_homogeneous_volume_hip
        COMMAND
            psycles_luisa_homogeneous_volume_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_homogeneous_volume_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_homogeneous_volume_vk
        COMMAND
            psycles_luisa_homogeneous_volume_tests
            vk)
endif()

add_executable(
    psycles_luisa_heterogeneous_volume_tests
    tests/test_luisa_heterogeneous_volume.cpp)
target_link_libraries(
    psycles_luisa_heterogeneous_volume_tests
    PRIVATE Psycles::luisa)
target_compile_features(
    psycles_luisa_heterogeneous_volume_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_heterogeneous_volume_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_heterogeneous_volume_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_heterogeneous_volume_fallback
        COMMAND
            psycles_luisa_heterogeneous_volume_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_heterogeneous_volume_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_heterogeneous_volume_hip
        COMMAND
            psycles_luisa_heterogeneous_volume_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_heterogeneous_volume_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_heterogeneous_volume_vk
        COMMAND
            psycles_luisa_heterogeneous_volume_tests
            vk)
endif()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_heterogeneous_volume_candidate_tests
    SOURCE
        tests/test_luisa_heterogeneous_volume_candidate.cpp
    TEST_STEM
        luisa_heterogeneous_volume_candidate
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_heterogeneous_volume_segment_tests
    SOURCE
        tests/test_luisa_heterogeneous_volume_segment.cpp
    TEST_STEM
        luisa_heterogeneous_volume_segment
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_heterogeneous_volume_transmittance_tests
    SOURCE
        tests/test_luisa_heterogeneous_volume_transmittance.cpp
    TEST_STEM
        luisa_heterogeneous_volume_transmittance
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_heterogeneous_volume_shadow_tests
    SOURCE
        tests/test_luisa_heterogeneous_volume_shadow.cpp
    TEST_STEM
        luisa_heterogeneous_volume_shadow
    LIBRARIES Psycles::luisa)

add_executable(psycles_volume_density_bounds_tests tests/test_volume_density_bounds.cpp)
target_compile_features(psycles_volume_density_bounds_tests PRIVATE cxx_std_20)
target_link_libraries(psycles_volume_density_bounds_tests PRIVATE Psycles::contract)
add_test(NAME psycles.volume_density_bounds COMMAND psycles_volume_density_bounds_tests)

add_executable(
    psycles_luisa_volume_majorant_tests
    tests/test_luisa_volume_majorant.cpp)
target_link_libraries(
    psycles_luisa_volume_majorant_tests
    PRIVATE Psycles::luisa)
target_compile_features(
    psycles_luisa_volume_majorant_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_volume_majorant_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_volume_majorant_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_volume_majorant_fallback
        COMMAND
            psycles_luisa_volume_majorant_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_volume_majorant_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_volume_majorant_hip
        COMMAND
            psycles_luisa_volume_majorant_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_volume_majorant_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_volume_majorant_vk
        COMMAND
            psycles_luisa_volume_majorant_tests
            vk)
endif()

add_executable(
    psycles_luisa_volume_majorant_overlap_tests
    tests/test_luisa_volume_majorant_overlap.cpp)
target_link_libraries(
    psycles_luisa_volume_majorant_overlap_tests
    PRIVATE Psycles::luisa)
target_compile_features(
    psycles_luisa_volume_majorant_overlap_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_volume_majorant_overlap_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_volume_majorant_overlap_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_volume_majorant_overlap_fallback
        COMMAND
            psycles_luisa_volume_majorant_overlap_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_volume_majorant_overlap_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_volume_majorant_overlap_hip
        COMMAND
            psycles_luisa_volume_majorant_overlap_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_volume_majorant_overlap_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_volume_majorant_overlap_vk
        COMMAND
            psycles_luisa_volume_majorant_overlap_tests
            vk)
endif()

add_executable(
    psycles_luisa_volume_majorant_prepass_tests
    tests/test_luisa_volume_majorant_prepass.cpp)
target_link_libraries(
    psycles_luisa_volume_majorant_prepass_tests
    PRIVATE Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_volume_majorant_prepass_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/src/luisa)
target_compile_features(
    psycles_luisa_volume_majorant_prepass_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_volume_majorant_prepass_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_volume_majorant_prepass_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_volume_majorant_prepass_fallback
        COMMAND
            psycles_luisa_volume_majorant_prepass_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_volume_majorant_prepass_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_volume_majorant_prepass_hip
        COMMAND
            psycles_luisa_volume_majorant_prepass_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_volume_majorant_prepass_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_volume_majorant_prepass_vk
        COMMAND
            psycles_luisa_volume_majorant_prepass_tests
            vk)
endif()

add_executable(
    psycles_luisa_volume_majorant_scene_tests
    tests/test_luisa_volume_majorant_scene.cpp)
target_link_libraries(
    psycles_luisa_volume_majorant_scene_tests
    PRIVATE Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_volume_majorant_scene_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
target_compile_features(
    psycles_luisa_volume_majorant_scene_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_volume_majorant_scene_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_volume_majorant_scene_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_volume_majorant_scene_fallback
        COMMAND
            psycles_luisa_volume_majorant_scene_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_volume_majorant_scene_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_volume_majorant_scene_hip
        COMMAND
            psycles_luisa_volume_majorant_scene_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_volume_majorant_scene_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_volume_majorant_scene_vk
        COMMAND
            psycles_luisa_volume_majorant_scene_tests
            vk)
endif()

add_executable(
    psycles_luisa_volume_guiding_tests
    tests/test_luisa_volume_guiding.cpp)
target_link_libraries(
    psycles_luisa_volume_guiding_tests
    PRIVATE Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_volume_guiding_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
target_compile_features(
    psycles_luisa_volume_guiding_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_volume_guiding_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_volume_guiding_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_volume_guiding_fallback
        COMMAND
            psycles_luisa_volume_guiding_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_volume_guiding_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_volume_guiding_hip
        COMMAND
            psycles_luisa_volume_guiding_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_volume_guiding_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_volume_guiding_vk
        COMMAND
            psycles_luisa_volume_guiding_tests
            vk)
endif()

add_executable(
    psycles_luisa_triangle_primitive_tests
    tests/test_luisa_triangle_primitive.cpp)
target_link_libraries(
    psycles_luisa_triangle_primitive_tests
    PRIVATE Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_triangle_primitive_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
target_compile_features(
    psycles_luisa_triangle_primitive_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_triangle_primitive_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_triangle_primitive_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_triangle_primitive_fallback
        COMMAND
            psycles_luisa_triangle_primitive_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_triangle_primitive_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_triangle_primitive_hip
        COMMAND
            psycles_luisa_triangle_primitive_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_triangle_primitive_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_triangle_primitive_vk
        COMMAND
            psycles_luisa_triangle_primitive_tests
            vk)
endif()

add_executable(
    psycles_luisa_camera_volume_stack_tests
    tests/test_luisa_camera_volume_stack.cpp)
target_link_libraries(
    psycles_luisa_camera_volume_stack_tests
    PRIVATE Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_camera_volume_stack_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
target_compile_features(
    psycles_luisa_camera_volume_stack_tests
    PRIVATE cxx_std_20)
set_target_properties(
    psycles_luisa_camera_volume_stack_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_camera_volume_stack_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_camera_volume_stack_fallback
        COMMAND
            psycles_luisa_camera_volume_stack_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_camera_volume_stack_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_camera_volume_stack_hip
        COMMAND
            psycles_luisa_camera_volume_stack_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_camera_volume_stack_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_camera_volume_stack_vk
        COMMAND
            psycles_luisa_camera_volume_stack_tests
            vk)
endif()

add_executable(
    psycles_luisa_volume_point_tests
    tests/test_luisa_volume_point.cpp)
target_link_libraries(
    psycles_luisa_volume_point_tests
    PRIVATE Psycles::luisa_runtime)
target_include_directories(
    psycles_luisa_volume_point_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
target_compile_features(
    psycles_luisa_volume_point_tests
    PRIVATE cxx_std_20)
target_compile_definitions(psycles_luisa_volume_point_tests PRIVATE
    PSYCLES_VOLUME_STACK_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_volume_stack.txt")
set_target_properties(
    psycles_luisa_volume_point_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            "${CMAKE_BINARY_DIR}/bin")
if(TARGET luisa-compute-backend-fallback)
    add_dependencies(
        psycles_luisa_volume_point_tests
        luisa-compute-backend-fallback)
    add_test(
        NAME psycles.luisa_volume_point_fallback
        COMMAND
            psycles_luisa_volume_point_tests
            fallback)
endif()
if(TARGET luisa-compute-backend-hip)
    add_dependencies(
        psycles_luisa_volume_point_tests
        luisa-compute-backend-hip)
    add_test(
        NAME psycles.luisa_volume_point_hip
        COMMAND
            psycles_luisa_volume_point_tests
            hip)
endif()
if(TARGET luisa-compute-backend-vk)
    add_dependencies(
        psycles_luisa_volume_point_tests
        luisa-compute-backend-vk)
    add_test(
        NAME psycles.luisa_volume_point_vk
        COMMAND
            psycles_luisa_volume_point_tests
            vk)
endif()
