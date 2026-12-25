# Share DSL definitions across all translation units, including optional OSL
# and Ptex types. Device components never link a frontend or the engine.
add_library(psycles_dsl_config INTERFACE)
target_link_libraries(psycles_dsl_config INTERFACE Psycles::contract)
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

# A leaf of the Luisa build. Nothing here needs a renderer, compiler,
# capability probe, storage backend or scene contract.
add_library(psycles_device_core_objects OBJECT
    src/core/device/expression.cpp
    src/core/device/recording.cpp
    src/core/transform_device.cpp
    src/core/vector_math.cpp)
target_link_libraries(psycles_device_core_objects PRIVATE psycles_host_headers luisa-compute-dsl)
target_compile_definitions(psycles_device_core_objects PRIVATE PSYCLES_WITH_LUISA=1)
set_target_properties(psycles_device_core_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
psycles_render_warnings(psycles_device_core_objects)
if(MSVC)
    target_compile_options(psycles_device_core_objects PRIVATE /bigobj)
endif()

# A recording can span application, DSL and engine translation units.
# Link them to one platform owner even when the DSL is a static archive.
add_subdirectory(src/platform)
target_link_libraries(psycles_dsl_config INTERFACE Psycles::platform)

# The public archives still collect the factories and retain DLL export
# behavior. Components only inherit usage requirements from lower layers.
add_library(psycles_luisa STATIC)
add_library(Psycles::luisa ALIAS psycles_luisa)
target_link_libraries(psycles_luisa PUBLIC psycles_dsl_config)
set_target_properties(psycles_luisa PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(psycles_engine)
add_library(Psycles::engine ALIAS psycles_engine)
target_link_libraries(psycles_engine PUBLIC Psycles::luisa)
if(WIN32)
    set_target_properties(psycles_engine PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

function(psycles_device_component name)
    set(target psycles_${name}_objects)
    add_library(${target} OBJECT ${ARGN})
    target_link_libraries(${target} PRIVATE psycles_dsl_config)
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    psycles_render_warnings(${target})
    if(MSVC)
        target_compile_options(${target} PRIVATE /bigobj)
    endif()
    target_sources(psycles_luisa PRIVATE $<TARGET_OBJECTS:${target}>)
endfunction()

function(psycles_engine_component name)
    set(target psycles_${name}_objects)
    add_library(${target} OBJECT ${ARGN})
    target_link_libraries(${target} PRIVATE Psycles::luisa)
    if(BUILD_SHARED_LIBS)
        set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    psycles_render_warnings(${target})
    target_sources(psycles_engine PRIVATE $<TARGET_OBJECTS:${target}>)
endfunction()

add_subdirectory(src/compiler)
add_subdirectory(src/render)
message(STATUS "Psycles Luisa DSL surface compiler enabled")
