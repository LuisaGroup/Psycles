# Both diagnostic tools can be built without the test suite. The FP64 probe
# depends only on the portable lens library and its file reader.
if(NOT PSYCLES_BUILD_TESTS AND NOT PSYCLES_BUILD_APPS)
    return()
endif()

add_executable(psycles_optical_ray_probe tools/optics/ray_probe.cpp)
target_link_libraries(psycles_optical_ray_probe PRIVATE Psycles::host_lenses psycles_lens_io)
set_target_properties(psycles_optical_ray_probe PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if(TARGET Psycles::engine)
    add_executable(psycles_optical_ray_bench tools/optics/ray_bench.cpp)
    target_link_libraries(psycles_optical_ray_bench PRIVATE Psycles::engine)
    target_include_directories(psycles_optical_ray_bench PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/render/lenses/optics/device")
    target_compile_features(psycles_optical_ray_bench PRIVATE cxx_std_20)
    set_target_properties(psycles_optical_ray_bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    if(TARGET luisa-compute-backend-fallback)
        add_dependencies(psycles_optical_ray_bench luisa-compute-backend-fallback)
    endif()
endif()

if(NOT PSYCLES_BUILD_TESTS)
    return()
endif()

if(Python3_Interpreter_FOUND)
    set(_optical_bench_args)
    if(TARGET psycles_optical_ray_bench AND TARGET luisa-compute-backend-fallback)
        list(APPEND _optical_bench_args "$<TARGET_FILE:psycles_optical_ray_bench>")
    endif()
    add_test(
        NAME psycles.optical_models
        COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_optical_models.py"
            "$<TARGET_FILE:psycles_optical_ray_probe>" ${_optical_bench_args})
    set_tests_properties(psycles.optical_models PROPERTIES
        SKIP_RETURN_CODE 77
        ENVIRONMENT "OPENBLAS_NUM_THREADS=2;MKL_NUM_THREADS=2;OMP_NUM_THREADS=2")
    unset(_optical_bench_args)
endif()
