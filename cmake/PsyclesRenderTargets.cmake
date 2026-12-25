# Share DSL definitions across all translation units, including optional OSL
# and Ptex types. Device components never link a frontend or the engine.
add_library(psycles_dsl_config INTERFACE)
target_link_libraries(psycles_dsl_config INTERFACE Psycles::compiler Psycles::io Psycles::host_core)
target_compile_features(psycles_dsl_config INTERFACE cxx_std_20)
set(_psycles_osl_default OFF)
if(TARGET luisa-compute-osl)
    set(_psycles_osl_default ON)
endif()
option(PSYCLES_ENABLE_OSL "Enable OSL shader translation and execution" ${_psycles_osl_default})
if(PSYCLES_ENABLE_OSL)
    if(NOT TARGET luisa-compute-osl)
        message(FATAL_ERROR "PSYCLES_ENABLE_OSL=ON requires the LuisaCompute OSL target")
    endif()
    target_link_libraries(psycles_dsl_config INTERFACE luisa::compute luisa-compute-osl)
    target_compile_definitions(psycles_dsl_config INTERFACE PSYCLES_WITH_LUISA_OSL=1)
else()
    # Luisa's compute alias also exports OSL. Select its other usage
    # requirements locally, leaving the upstream target unchanged.
    get_target_property(_psycles_compute_libs luisa::compute INTERFACE_LINK_LIBRARIES)
    list(REMOVE_ITEM _psycles_compute_libs luisa-compute-osl)
    target_link_libraries(psycles_dsl_config INTERFACE ${_psycles_compute_libs})
endif()
if(_psycles_ptex_target)
    target_compile_definitions(psycles_dsl_config INTERFACE PSYCLES_HAS_PTEX=1)
    target_link_libraries(psycles_dsl_config INTERFACE ${_psycles_ptex_target})
endif()

function(psycles_render_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
endfunction()

# A recording can span application, DSL and engine translation units.
# Link them to one platform owner even when the DSL is a static archive.
add_subdirectory(src/core/device)
add_subdirectory(src/platform)
target_link_libraries(psycles_dsl_config INTERFACE Psycles::platform)

# Only the engine needs the portable sensor, sampler and light implementations.
add_library(psycles_luisa STATIC)
add_library(Psycles::luisa ALIAS psycles_luisa)
target_link_libraries(psycles_luisa PUBLIC psycles_dsl_config)
set_target_properties(psycles_luisa PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(psycles_engine)
add_library(Psycles::engine ALIAS psycles_engine)
target_link_libraries(psycles_engine
    PUBLIC Psycles::luisa
    PRIVATE Psycles::host_sensors Psycles::host_lenses Psycles::host_lights Psycles::host_samplers)
if(WIN32)
    set_target_properties(psycles_engine PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

# Keep the PCH private to renderer translation units with the same flags.
# A separate producer avoids making the implementation of one category a
# build dependency of all the others. Public header checks never use it.
set(_psycles_pch_default OFF)
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(_psycles_pch_default ON)
endif()
option(PSYCLES_PRECOMPILE_DSL "Share a private Luisa DSL precompiled header" ${_psycles_pch_default})

function(psycles_render_component_options target role)
    psycles_render_warnings(${target})
    if(MSVC AND (TARGET psycles_dsl_pch OR role STREQUAL "DEVICE"))
        target_compile_options(${target} PRIVATE /bigobj)
    endif()
    if(BUILD_SHARED_LIBS OR TARGET psycles_dsl_pch OR role STREQUAL "DEVICE")
        set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    if(TARGET psycles_dsl_pch AND NOT target STREQUAL "psycles_dsl_pch")
        target_precompile_headers(${target} REUSE_FROM psycles_dsl_pch)
    endif()
endfunction()

if(PSYCLES_PRECOMPILE_DSL AND NOT CMAKE_DISABLE_PRECOMPILE_HEADERS)
    set(_psycles_pch_source "${CMAKE_CURRENT_BINARY_DIR}/psycles_dsl_pch.cpp")
    file(GENERATE OUTPUT "${_psycles_pch_source}" CONTENT "// Precompile the private DSL header.\n")
    add_library(psycles_dsl_pch OBJECT "${_psycles_pch_source}")
    target_link_libraries(psycles_dsl_pch PRIVATE psycles_dsl_config)
    psycles_render_component_options(psycles_dsl_pch DEVICE)
    target_precompile_headers(psycles_dsl_pch PRIVATE <luisa/dsl/syntax.h>)
endif()

function(psycles_device_component name)
    set(target psycles_${name}_objects)
    add_library(${target} OBJECT ${ARGN})
    target_link_libraries(${target} PRIVATE psycles_dsl_config)
    psycles_render_component_options(${target} DEVICE)
    target_sources(psycles_luisa PRIVATE $<TARGET_OBJECTS:${target}>)
endfunction()

function(psycles_engine_component name)
    set(target psycles_${name}_objects)
    add_library(${target} OBJECT ${ARGN})
    target_link_libraries(${target} PRIVATE Psycles::luisa)
    psycles_render_component_options(${target} ENGINE)
    target_sources(psycles_engine PRIVATE $<TARGET_OBJECTS:${target}>)
endfunction()

add_subdirectory(src/compiler)
add_subdirectory(src/render)
message(STATUS "Psycles Luisa DSL surface compiler enabled")
