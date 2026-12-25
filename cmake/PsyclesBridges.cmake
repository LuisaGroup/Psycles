# Network conversion uses authored USD values and the canonical ShaderGraph.
# Stage I/O, Hydra and the USD SDK stay optional.
add_library(psycles_usd_graph STATIC
    src/bridge/usd/graph/builder.cpp
    src/bridge/usd/graph/mdl.cpp
    src/bridge/usd/graph/network.cpp
    src/bridge/usd/graph/openpbr.cpp
    src/bridge/usd/graph/osl.cpp
    src/bridge/usd/graph/preview.cpp
    src/bridge/usd/graph/pxr.cpp
    src/bridge/usd/graph/values.cpp)
add_library(Psycles::usd_graph ALIAS psycles_usd_graph)
target_link_libraries(psycles_usd_graph PUBLIC Psycles::contract)

add_library(psycles_bridge_registry STATIC src/bridge/registry.cpp)
add_library(Psycles::bridge_registry ALIAS psycles_bridge_registry)
target_link_libraries(psycles_bridge_registry PUBLIC Psycles::usd_graph)

foreach(_graph_target IN ITEMS psycles_usd_graph psycles_bridge_registry)
    set_target_properties(${_graph_target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(MSVC)
        target_compile_options(${_graph_target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${_graph_target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
endforeach()

set(PSYCLES_CYCLES_GRAPH_SOURCES
    src/bridge/blender/cycles/shader_frontend.cpp
    src/bridge/blender/cycles/shader_graph.cpp)

set(PSYCLES_FRONTEND_BLENDER_SOURCES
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

set(PSYCLES_OPENUSD_STAGE_SOURCES
    src/bridge/usd/import/geometry.cpp
    src/bridge/usd/import/materials.cpp
    src/bridge/usd/import/mesh.cpp
    src/bridge/usd/import/partitions.cpp
    src/bridge/usd/import/point_instances.cpp
    src/bridge/usd/import/point_prototypes.cpp
    src/bridge/usd/import/prototypes.cpp
    src/bridge/usd/import/traversal.cpp
    src/bridge/usd/import/stage_geometry.cpp
    src/bridge/usd/import/stage_images.cpp
    src/bridge/usd/import/stage_inspection.cpp
    src/bridge/usd/import/stage_scene.cpp
    src/bridge/usd/import/stage_shaders.cpp
    src/bridge/usd/import/stage_loader.cpp)

set(PSYCLES_FRONTEND_USD_SOURCES
    src/bridge/usd/import/catmull_clark_subdiv.cpp
    ${PSYCLES_OPENUSD_STAGE_SOURCES}
    src/bridge/usd/import/openvdb_dense_reader.cpp
    src/bridge/usd/import/scene_loader.cpp
    src/bridge/usd/import/space.cpp
    src/bridge/usd/import/usda_parser.cpp)

include(cmake/PsyclesBlenderFrontend.cmake)

add_library(psycles_frontend_pbrt
    src/bridge/pbrt/scene_loader.cpp
    src/bridge/pbrt/detector.cpp
    src/bridge/pbrt/parser.cpp
    src/bridge/pbrt/ply.cpp
    src/bridge/pbrt/geometry.cpp
    src/bridge/pbrt/loop.cpp
    src/bridge/pbrt/displace.cpp
    src/bridge/pbrt/color.cpp
    src/bridge/pbrt/textures.cpp
    src/bridge/pbrt/measured.cpp
    src/bridge/pbrt/material.cpp
    src/bridge/pbrt/media.cpp
    src/bridge/pbrt/lights.cpp)
add_library(Psycles::bridge_pbrt ALIAS psycles_frontend_pbrt)
add_library(Psycles::frontend_pbrt ALIAS psycles_frontend_pbrt)
target_compile_features(psycles_frontend_pbrt PUBLIC cxx_std_20)
target_link_libraries(psycles_frontend_pbrt PUBLIC Psycles::contract)
if(TARGET OpenImageIO::OpenImageIO)
    target_link_libraries(psycles_frontend_pbrt PRIVATE OpenImageIO::OpenImageIO)
endif()
find_package(ZLIB QUIET)
if(TARGET ZLIB::ZLIB)
    list(APPEND _psycles_image_libraries ZLIB::ZLIB)
    target_link_libraries(psycles_frontend_pbrt PRIVATE ZLIB::ZLIB)
    target_compile_definitions(psycles_frontend_pbrt PRIVATE PSYCLES_PBRT_WITH_ZLIB=1)
    find_path(PSYCLES_PBRT_NANOVDB_INCLUDE_DIR nanovdb/util/IO.h)
    if(PSYCLES_PBRT_NANOVDB_INCLUDE_DIR)
        target_include_directories(psycles_frontend_pbrt SYSTEM PRIVATE
            "${PSYCLES_PBRT_NANOVDB_INCLUDE_DIR}")
        target_compile_definitions(psycles_frontend_pbrt PRIVATE
            PSYCLES_PBRT_WITH_NANOVDB=1 NANOVDB_USE_ZIP=1)
    endif()
endif()
if(WIN32)
    set_target_properties(psycles_frontend_pbrt PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

if(PSYCLES_BUILD_TESTS)
    add_executable(psycles_linear_light_tests tests/test_linear_light.cpp)
    target_link_libraries(psycles_linear_light_tests PRIVATE Psycles::contract)
    set_target_properties(psycles_linear_light_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME psycles.linear_light COMMAND psycles_linear_light_tests
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_linear_light.ocio")
    add_executable(psycles_frontend_pbrt_tests tests/test_frontend_pbrt.cpp)
    target_link_libraries(psycles_frontend_pbrt_tests PRIVATE Psycles::bridge_pbrt)
    set_target_properties(psycles_frontend_pbrt_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME frontend_pbrt COMMAND psycles_frontend_pbrt_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/pbrt/nested/entry.pbrt")
    add_executable(psycles_scattering_tests tests/test_scattering_models.cpp)
    target_link_libraries(psycles_scattering_tests PRIVATE Psycles::contract)
    set_target_properties(psycles_scattering_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME scattering_models COMMAND psycles_scattering_tests)
    add_executable(psycles_pbrt_material_tests tests/test_pbrt_materials.cpp)
    target_link_libraries(psycles_pbrt_material_tests PRIVATE Psycles::bridge_pbrt)
    set_target_properties(psycles_pbrt_material_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME frontend_pbrt_materials COMMAND psycles_pbrt_material_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/pbrt/materials")
endif()

add_library(psycles_bridge_smaray
    src/bridge/smaray/scene_loader.cpp
    src/bridge/smaray/geometry.cpp
    src/bridge/smaray/subdivision.cpp
    src/bridge/smaray/texture.cpp
    src/bridge/smaray/material.cpp)
add_library(Psycles::bridge_smaray ALIAS psycles_bridge_smaray)
# Preserve the two published CMake link names for consumers of the SMS format.
add_library(Psycles::bridge_sms ALIAS psycles_bridge_smaray)
add_library(Psycles::frontend_sms ALIAS psycles_bridge_smaray)
target_compile_features(psycles_bridge_smaray PUBLIC cxx_std_20)
target_link_libraries(psycles_bridge_smaray PUBLIC Psycles::contract)
# The reader can inspect ordinary polygon and curve scenes without OpenSubdiv.
# Refined surfaces require the CPU evaluator. Do not silently load the cage.
option(PSYCLES_SMS_OPENSUBDIV "Evaluate authored SMS subdivision with OpenSubdiv" ON)
if(PSYCLES_SMS_OPENSUBDIV)
    find_package(OpenSubdiv CONFIG QUIET)
    foreach(_osd_cpu OpenSubdiv::osdCPU_static OpenSubdiv::osdCPU)
        if(TARGET ${_osd_cpu})
            # Some SDKs bundle a different OpenImageIO. Confine the SDK's
            # header search path to the translation unit using the evaluator.
            target_link_libraries(psycles_bridge_smaray PRIVATE "$<LINK_ONLY:${_osd_cpu}>")
            set_property(SOURCE src/bridge/smaray/subdivision.cpp APPEND PROPERTY
                INCLUDE_DIRECTORIES "$<TARGET_PROPERTY:${_osd_cpu},INTERFACE_INCLUDE_DIRECTORIES>")
            target_compile_definitions(psycles_bridge_smaray PRIVATE PSYCLES_SMARAY_WITH_OPENSUBDIV)
            break()
        endif()
    endforeach()
endif()
if(TARGET OpenImageIO::OpenImageIO)
    target_link_libraries(psycles_bridge_smaray PRIVATE OpenImageIO::OpenImageIO)
endif()
if(WIN32)
    set_target_properties(psycles_bridge_smaray PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
if(PSYCLES_BUILD_TESTS)
    add_executable(psycles_bridge_smaray_tests tests/test_bridge_smaray.cpp)
    target_link_libraries(psycles_bridge_smaray_tests PRIVATE Psycles::bridge_smaray)
    set_target_properties(psycles_bridge_smaray_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME psycles.bridge_smaray COMMAND psycles_bridge_smaray_tests)
endif()

if(PSYCLES_ENABLE_USD)
    include(cmake/PsyclesUsdBridge.cmake)
endif()

if(PSYCLES_BUILD_TESTS)
    add_executable(psycles_public_headers_tests tests/test_public_headers.cpp)
    target_link_libraries(psycles_public_headers_tests PRIVATE Psycles::contract)
    if(TARGET psycles_frontend_usd)
        target_link_libraries(psycles_public_headers_tests PRIVATE Psycles::frontend_usd)
    endif()
    target_compile_definitions(psycles_public_headers_tests PRIVATE
        EXPECT_HYDRA=$<TARGET_EXISTS:psycles_bridge_hydra>)
    add_test(NAME psycles.public_headers COMMAND psycles_public_headers_tests)
endif()
