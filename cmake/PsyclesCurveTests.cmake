include_guard(GLOBAL)

psycles_add_luisa_backend_test(
    TARGET psycles_luisa_curve_round_tests
    SOURCE tests/test_luisa_curve_round.cpp
    TEST_STEM luisa_curve_round
    LIBRARIES Psycles::luisa)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_curve_ribbon_tests
    SOURCE
        tests/test_luisa_curve_ribbon.cpp
    TEST_STEM
        luisa_curve_ribbon
    LIBRARIES Psycles::luisa)

add_executable(
    psycles_curve_geometry_upload_tests
    tests/test_curve_geometry_upload.cpp)
target_link_libraries(
    psycles_curve_geometry_upload_tests
    PRIVATE Psycles::engine)
target_compile_features(
    psycles_curve_geometry_upload_tests
    PRIVATE cxx_std_20)
add_test(
    NAME psycles.curve_geometry_upload
    COMMAND psycles_curve_geometry_upload_tests)

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_scene_traversal_tests
    SOURCE
        tests/test_luisa_scene_traversal.cpp
    TEST_STEM
        luisa_scene_traversal
    LIBRARIES Psycles::engine)

# Repeat the reordered coroutine checks with a pool smaller than the
# dispatch so retained hit batches survive both compaction and refills.
foreach(_backend IN LISTS _psycles_backends)
    add_test(
        NAME psycles.luisa_scene_traversal_refill_${_backend}
        COMMAND psycles_luisa_scene_traversal_tests ${_backend} refill)
endforeach()

psycles_add_luisa_backend_test(
    TARGET
        psycles_luisa_transform_applied_surface_tests
    SOURCE
        tests/test_luisa_transform_applied_surface.cpp
    TEST_STEM
        luisa_transform_applied_surface
    LIBRARIES Psycles::luisa)
