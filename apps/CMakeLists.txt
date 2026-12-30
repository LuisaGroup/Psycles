# PBRT inspection is available even in a host-only build.
add_executable(psycles_pbrt_inspect pbrt/main.cpp)
target_link_libraries(psycles_pbrt_inspect PRIVATE Psycles::bridge_pbrt)
set_target_properties(psycles_pbrt_inspect PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# The probe JSON writers also work in host-only tools. Compile them in
# isolation from the device runtime and its yyjson import definitions.
if(TARGET Psycles::bridge_blender_import)
    add_library(psycles_blender_diagnostics STATIC blender/diagnostics.cpp)
    target_link_libraries(psycles_blender_diagnostics PRIVATE
        psycles_host_headers "${_psycles_json_target}")
endif()

if(NOT TARGET Psycles::engine)
    return()
endif()

function(psycles_render_app target bridge)
    add_executable(${target} ${ARGN})
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_link_libraries(${target} PRIVATE Psycles::engine ${bridge})
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    if(_psycles_backend_targets)
        add_dependencies(${target} ${_psycles_backend_targets})
    endif()
endfunction()

psycles_render_app(psycles_render_pbrt_scene Psycles::bridge_pbrt pbrt/main.cpp)
target_compile_definitions(psycles_render_pbrt_scene PRIVATE PSYCLES_PBRT_RENDER=1)
psycles_render_app(psycles_render_sms_scene Psycles::bridge_smaray smaray/main.cpp)
psycles_render_app(psycles_render_hf_scene "${_psycles_json_target}"
    hf_scene/ceramic_materials.cpp hf_scene/aged_glaze_material.cpp hf_scene/main.cpp)
target_link_libraries(psycles_render_hf_scene PRIVATE Psycles::host_sensors)

if(TARGET OpenImageIO::OpenImageIO)
    target_link_libraries(psycles_render_pbrt_scene PRIVATE OpenImageIO::OpenImageIO)
    target_link_libraries(psycles_render_sms_scene PRIVATE OpenImageIO::OpenImageIO)
    if(PSYCLES_BUILD_TESTS AND TARGET luisa-compute-backend-fallback)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME psycles.pbrt_material_runtime_fallback
                COMMAND "${Python3_EXECUTABLE}" -B
                    "${PROJECT_SOURCE_DIR}/tests/reference/check_pbrt_material_runtime.py"
                    "$<TARGET_FILE:psycles_render_pbrt_scene>")
            set_tests_properties(psycles.pbrt_material_runtime_fallback PROPERTIES
                ENVIRONMENT "LUISA_FALLBACK_THREADS=1")
        endif()
    endif()
endif()

if(TARGET Psycles::bridge_blender_import)
    psycles_render_app(psycles_render_blender_scene Psycles::bridge_blender_import
        blender/options.cpp blender/main.cpp)
    target_link_libraries(psycles_render_blender_scene PRIVATE psycles_blender_diagnostics)
    if(MSVC)
        target_link_options(psycles_render_blender_scene PRIVATE /STACK:8388608)
    endif()
endif()

if(TARGET Psycles::bridge_usd_import)
    psycles_render_app(psycles_render_usd_scene Psycles::bridge_usd_import
        usd/options.cpp usd/output.cpp usd/ptex.cpp usd/main.cpp)
    target_link_libraries(psycles_render_usd_scene PRIVATE Psycles::host_sensors)
    if(_psycles_usd_has_bfr)
        target_compile_definitions(psycles_render_usd_scene PRIVATE PSYCLES_USD_WITH_OPENSUBDIV=1)
    endif()
    if(TARGET OpenImageIO::OpenImageIO)
        target_compile_definitions(psycles_render_usd_scene PRIVATE PSYCLES_USD_HAS_OIIO=1)
        target_link_libraries(psycles_render_usd_scene PRIVATE OpenImageIO::OpenImageIO)
    endif()
    if(WIN32)
        target_link_libraries(psycles_render_usd_scene PRIVATE dxgi psapi)
    endif()
    if(MSVC)
        target_link_options(psycles_render_usd_scene PRIVATE /STACK:8388608)
    endif()
endif()
