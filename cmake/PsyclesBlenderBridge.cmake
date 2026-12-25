set(_psycles_import_default OFF)
if(PSYCLES_ENABLE_LUISA OR _psycles_json_target)
    set(_psycles_import_default ON)
endif()
option(PSYCLES_ENABLE_BLENDER_IMPORT "Build Blender scene JSON import and its CLI"
    ${_psycles_import_default})

# The normalized Cycles adapter and Blender JSON reader are independent clients.
add_library(psycles_bridge_cycles STATIC
    src/bridge/blender/cycles/shader_frontend.cpp
    src/bridge/blender/cycles/shader_graph.cpp)
add_library(Psycles::bridge_cycles ALIAS psycles_bridge_cycles)
target_link_libraries(psycles_bridge_cycles PUBLIC Psycles::compiler)
set_target_properties(psycles_bridge_cycles PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(PSYCLES_BUILD_TESTS)
    add_executable(psycles_bridge_cycles_link_tests tests/test_bridge_cycles_link.cpp)
    target_link_libraries(psycles_bridge_cycles_link_tests PRIVATE Psycles::bridge_cycles)
    add_test(NAME psycles.bridge_cycles_link COMMAND psycles_bridge_cycles_link_tests)
endif()

if(PSYCLES_ENABLE_BLENDER_IMPORT)
    add_library(psycles_bridge_blender_import
        src/bridge/blender/import/graph_lower_closures.cpp
        src/bridge/blender/import/graph_lower_inputs.cpp
        src/bridge/blender/import/graph_lower_osl.cpp
        src/bridge/blender/import/graph_lower_procedural.cpp
        src/bridge/blender/import/graph_lower_values.cpp
        src/bridge/blender/import/graph_lowering_components.cpp
        src/bridge/blender/import/graph_normalizer.cpp
        src/bridge/blender/import/graph_texture_mapping.cpp
        src/bridge/blender/import/scene.cpp
        src/bridge/blender/import/scene_geometry.cpp
        src/bridge/blender/import/scene_json.cpp)
    add_library(Psycles::bridge_blender_import ALIAS psycles_bridge_blender_import)
    if(WIN32)
        set_target_properties(
            psycles_bridge_blender_import
            PROPERTIES
                WINDOWS_EXPORT_ALL_SYMBOLS ON
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    endif()
    target_link_libraries(psycles_bridge_blender_import PUBLIC Psycles::compiler PRIVATE Psycles::host_core)
    if(MSVC)
        target_compile_options(psycles_bridge_blender_import PRIVATE /W4 /permissive-)
    else()
        target_compile_options(psycles_bridge_blender_import PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
elseif(PSYCLES_BUILD_BLENDER_PLUGIN AND PSYCLES_ENABLE_LUISA)
    message(FATAL_ERROR "PSYCLES_BUILD_BLENDER_PLUGIN requires PSYCLES_ENABLE_BLENDER_IMPORT.")
endif()
