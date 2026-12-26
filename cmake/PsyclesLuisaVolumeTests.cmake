psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_phase_tests
    SOURCE tests/test_luisa_volume_phase.cpp
    TEST_STEM luisa_volume_phase
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_phase_mis_tests
    SOURCE tests/test_luisa_volume_phase_mis.cpp
    TEST_STEM luisa_volume_phase_mis
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_stack_tests
    SOURCE tests/test_luisa_volume_stack.cpp
    TEST_STEM luisa_volume_stack
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_homogeneous_volume_tests
    SOURCE tests/test_luisa_homogeneous_volume.cpp
    TEST_STEM luisa_homogeneous_volume
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_heterogeneous_volume_tests
    SOURCE tests/test_luisa_heterogeneous_volume.cpp
    TEST_STEM luisa_heterogeneous_volume
    LIBRARIES Psycles::luisa)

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
target_link_libraries(psycles_volume_density_bounds_tests PRIVATE Psycles::compiler)
add_test(NAME psycles.volume_density_bounds COMMAND psycles_volume_density_bounds_tests)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_majorant_tests
    SOURCE tests/test_luisa_volume_majorant.cpp
    TEST_STEM luisa_volume_majorant
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_majorant_overlap_tests
    SOURCE tests/test_luisa_volume_majorant_overlap.cpp
    TEST_STEM luisa_volume_majorant_overlap
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_majorant_prepass_tests
    SOURCE tests/test_luisa_volume_majorant_prepass.cpp
    TEST_STEM luisa_volume_majorant_prepass
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_majorant_scene_tests
    SOURCE tests/test_luisa_volume_majorant_scene.cpp
    TEST_STEM luisa_volume_majorant_scene
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_guiding_tests
    SOURCE tests/test_luisa_volume_guiding.cpp
    TEST_STEM luisa_volume_guiding
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_triangle_primitive_tests
    SOURCE tests/test_luisa_triangle_primitive.cpp
    TEST_STEM luisa_triangle_primitive
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_camera_volume_stack_tests
    SOURCE tests/test_luisa_camera_volume_stack.cpp
    TEST_STEM luisa_camera_volume_stack
    LIBRARIES Psycles::engine)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_volume_point_tests
    SOURCE tests/test_luisa_volume_point.cpp
    TEST_STEM luisa_volume_point
    LIBRARIES Psycles::engine)
target_compile_definitions(psycles_luisa_volume_point_tests PRIVATE
    PSYCLES_VOLUME_STACK_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_volume_stack.txt")
