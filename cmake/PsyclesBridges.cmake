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
target_link_libraries(psycles_usd_graph PUBLIC Psycles::compiler)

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

include(cmake/PsyclesBlenderBridge.cmake)

add_library(psycles_bridge_pbrt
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
add_library(Psycles::bridge_pbrt ALIAS psycles_bridge_pbrt)
target_compile_features(psycles_bridge_pbrt PUBLIC cxx_std_20)
target_link_libraries(psycles_bridge_pbrt
    PUBLIC Psycles::compiler
    PRIVATE Psycles::io Psycles::lens_io Psycles::host_sensors)
if(TARGET OpenImageIO::OpenImageIO)
    target_link_libraries(psycles_bridge_pbrt PRIVATE OpenImageIO::OpenImageIO)
endif()
find_package(ZLIB QUIET)
if(TARGET ZLIB::ZLIB)
    list(APPEND _psycles_image_libraries ZLIB::ZLIB)
    target_link_libraries(psycles_bridge_pbrt PRIVATE ZLIB::ZLIB)
    target_compile_definitions(psycles_bridge_pbrt PRIVATE PSYCLES_PBRT_WITH_ZLIB=1)
    find_path(PSYCLES_PBRT_NANOVDB_INCLUDE_DIR nanovdb/util/IO.h)
    if(PSYCLES_PBRT_NANOVDB_INCLUDE_DIR)
        target_include_directories(psycles_bridge_pbrt SYSTEM PRIVATE
            "${PSYCLES_PBRT_NANOVDB_INCLUDE_DIR}")
        target_compile_definitions(psycles_bridge_pbrt PRIVATE
            PSYCLES_PBRT_WITH_NANOVDB=1 NANOVDB_USE_ZIP=1)
    endif()
endif()
if(WIN32)
    set_target_properties(psycles_bridge_pbrt PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

if(PSYCLES_BUILD_TESTS)
    add_executable(psycles_linear_light_tests tests/test_linear_light.cpp)
    target_link_libraries(psycles_linear_light_tests PRIVATE Psycles::io)
    set_target_properties(psycles_linear_light_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME psycles.linear_light COMMAND psycles_linear_light_tests
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_linear_light.ocio")
    add_executable(psycles_bridge_pbrt_tests tests/test_bridge_pbrt.cpp)
    target_link_libraries(psycles_bridge_pbrt_tests PRIVATE
        Psycles::bridge_pbrt Psycles::host_lenses Psycles::host_sensors)
    set_target_properties(psycles_bridge_pbrt_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME psycles.bridge_pbrt COMMAND psycles_bridge_pbrt_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/pbrt/nested/entry.pbrt")
    add_executable(psycles_scattering_tests tests/test_scattering_models.cpp)
    target_link_libraries(psycles_scattering_tests PRIVATE Psycles::scene)
    set_target_properties(psycles_scattering_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME scattering_models COMMAND psycles_scattering_tests)
    add_executable(psycles_pbrt_material_tests tests/test_pbrt_materials.cpp)
    target_link_libraries(psycles_pbrt_material_tests PRIVATE Psycles::bridge_pbrt)
    set_target_properties(psycles_pbrt_material_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME psycles.bridge_pbrt_materials COMMAND psycles_pbrt_material_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/pbrt/materials")
    if(Python3_Interpreter_FOUND)
        add_test(NAME psycles.bridge_pbrt_material_charts
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pbrt_material_charts.py"
                "$<TARGET_FILE:psycles_pbrt_material_tests>")
    endif()
endif()

add_library(psycles_bridge_smaray
    src/bridge/smaray/scene_loader.cpp
    src/bridge/smaray/geometry.cpp
    src/bridge/smaray/subdivision.cpp
    src/bridge/smaray/texture.cpp
    src/bridge/smaray/material.cpp)
add_library(Psycles::bridge_smaray ALIAS psycles_bridge_smaray)
target_compile_features(psycles_bridge_smaray PUBLIC cxx_std_20)
target_link_libraries(psycles_bridge_smaray PUBLIC Psycles::compiler PRIVATE Psycles::io)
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
            set_property(SOURCE src/bridge/smaray/subdivision.cpp APPEND PROPERTY
                COMPILE_DEFINITIONS "$<TARGET_PROPERTY:${_osd_cpu},INTERFACE_COMPILE_DEFINITIONS>")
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
    target_link_libraries(psycles_public_headers_tests PRIVATE Psycles::scene)
    if(TARGET Psycles::bridge_hydra)
        target_link_libraries(psycles_public_headers_tests PRIVATE Psycles::bridge_hydra)
    endif()
    target_compile_definitions(psycles_public_headers_tests PRIVATE
        EXPECT_HYDRA=$<TARGET_EXISTS:psycles_bridge_hydra>)
    add_test(NAME psycles.public_headers COMMAND psycles_public_headers_tests)
endif()
