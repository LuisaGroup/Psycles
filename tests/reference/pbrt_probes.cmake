# SPDX-License-Identifier: Apache-2.0
# Optional test-only hook for a separate, unmodified PBRT-v4 checkout.
# Configure PBRT with -DCMAKE_PROJECT_PBRT-V4_INCLUDE:FILEPATH=<absolute path to this file>.
# No PBRT headers or libraries are added to the Psycles build.
if(CMAKE_VERSION VERSION_LESS 3.22)
    message(FATAL_ERROR "The optional material probes require CMake 3.22 or newer")
endif()
include_guard(GLOBAL)

function(psycles_add_pbrt_probes)
    if(NOT TARGET pbrt_lib OR PBRT_FLOAT_AS_DOUBLE OR PBRT_CUDA_ENABLED)
        message(FATAL_ERROR "Material probes require the single-precision PBRT-v4 CPU reference")
    endif()
    find_package(Git REQUIRED)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_SOURCE_DIR}" rev-parse HEAD
        OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    if(NOT revision STREQUAL "b606ad9939ba076952c99e3a1a3e0a5d10f37fd9")
        message(FATAL_ERROR "Unexpected PBRT-v4 reference revision ${revision}")
    endif()

    set(here "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    get_filename_component(psycles "${here}/../.." ABSOLUTE)
    # Isolate the C++17 reference headers and flags from C++20 sampler code.
    add_library(psycles_pbrt_reference STATIC EXCLUDE_FROM_ALL
        "${here}/pbrt_surface_reference.cpp" "${here}/pbrt_beam_reference.cpp"
        "${here}/pbrt_measured_reference.cpp" "${here}/pbrt_layer_events.cpp")
    target_compile_definitions(psycles_pbrt_reference PRIVATE ${PBRT_DEFINITIONS})
    target_compile_options(psycles_pbrt_reference PRIVATE ${PBRT_CXX_FLAGS})
    target_include_directories(psycles_pbrt_reference PRIVATE src src/ext)
    target_link_libraries(psycles_pbrt_reference PRIVATE ${ALL_PBRT_LIBS} pbrt_opt pbrt_warnings)
    set_target_properties(psycles_pbrt_reference PROPERTIES CXX_STANDARD 17)

    add_custom_target(psycles_pbrt_probes)
    add_executable(pbrt_curve_probe EXCLUDE_FROM_ALL "${here}/pbrt_curve_probe.cpp")
    target_compile_definitions(pbrt_curve_probe PRIVATE ${PBRT_DEFINITIONS})
    target_compile_options(pbrt_curve_probe PRIVATE ${PBRT_CXX_FLAGS})
    target_include_directories(pbrt_curve_probe PRIVATE src src/ext)
    target_link_libraries(pbrt_curve_probe PRIVATE ${ALL_PBRT_LIBS} pbrt_opt pbrt_warnings)
    add_dependencies(psycles_pbrt_probes pbrt_curve_probe)
    foreach(kind IN ITEMS surface layer layer_events coating optical beam measured)
        set(name "pbrt_${kind}_probe")
        add_executable(${name} EXCLUDE_FROM_ALL "${here}/${name}.cpp")
        target_compile_features(${name} PRIVATE cxx_std_20)
        target_include_directories(${name} PRIVATE "${psycles}/include")
        target_link_libraries(${name} PRIVATE psycles_pbrt_reference)
        if(MSVC)
            target_compile_options(${name} PRIVATE /Zc:preprocessor /EHsc)
            target_compile_definitions(${name} PRIVATE NOMINMAX)
        endif()
        add_dependencies(psycles_pbrt_probes ${name})
    endforeach()
    target_sources(pbrt_measured_probe PRIVATE
        "${psycles}/src/frontend_pbrt/pbrt_measured.cpp")
endfunction()

# CMAKE_PROJECT_*_INCLUDE runs at project(), before PBRT defines its targets.
cmake_language(DEFER CALL psycles_add_pbrt_probes)
