# The normalized Cycles graph has no JSON or Luisa dependency. Retain the
# original Blender archive (including its graph symbols) in importer builds.
if(NOT PSYCLES_ENABLE_LUISA)
    find_package(yyjson CONFIG QUIET)
endif()
set(_psycles_import_default OFF)
if(PSYCLES_ENABLE_LUISA OR TARGET yyjson::yyjson)
    set(_psycles_import_default ON)
endif()
option(PSYCLES_ENABLE_BLENDER_IMPORT "Build Blender scene JSON import and its CLI"
    ${_psycles_import_default})

# Compile normalized graph conversion once. The dedicated archive has no
# JSON or device edge even if the Blender bridge is also built. Keep these
# symbols in the legacy Blender binary for existing consumers.
add_library(psycles_cycles_graph_objects OBJECT ${PSYCLES_CYCLES_GRAPH_SOURCES})
target_link_libraries(psycles_cycles_graph_objects PRIVATE Psycles::contract)
set_target_properties(psycles_cycles_graph_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(psycles_cycles_graph STATIC $<TARGET_OBJECTS:psycles_cycles_graph_objects>)
target_link_libraries(psycles_cycles_graph PUBLIC Psycles::contract)
add_library(Psycles::bridge_cycles ALIAS psycles_cycles_graph)
add_library(Psycles::cycles_graph ALIAS psycles_cycles_graph)

if(PSYCLES_ENABLE_BLENDER_IMPORT)
    add_library(psycles_frontend_blender
        $<TARGET_OBJECTS:psycles_cycles_graph_objects>
        ${PSYCLES_FRONTEND_BLENDER_SOURCES})
    add_library(Psycles::bridge_blender_import ALIAS psycles_frontend_blender)
    add_library(Psycles::frontend_blender ALIAS psycles_frontend_blender)
    if(WIN32)
        set_target_properties(
            psycles_frontend_blender
            PROPERTIES
                WINDOWS_EXPORT_ALL_SYMBOLS ON
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    endif()
    target_include_directories(psycles_frontend_blender
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>)
    target_compile_features(psycles_frontend_blender PUBLIC cxx_std_20)
    target_link_libraries(psycles_frontend_blender PUBLIC Psycles::contract)
    if(MSVC)
        target_compile_options(psycles_frontend_blender PRIVATE /W4 /permissive-)
    else()
        target_compile_options(psycles_frontend_blender PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
    if(NOT PSYCLES_ENABLE_LUISA)
        if(NOT TARGET yyjson::yyjson)
            message(FATAL_ERROR "Host-only Blender scene import requires the yyjson package.")
        endif()
        target_link_libraries(psycles_frontend_blender PRIVATE yyjson::yyjson)
    endif()
elseif(PSYCLES_BUILD_BLENDER_PLUGIN AND PSYCLES_ENABLE_LUISA)
    message(FATAL_ERROR "PSYCLES_BUILD_BLENDER_PLUGIN requires PSYCLES_ENABLE_BLENDER_IMPORT.")
endif()
