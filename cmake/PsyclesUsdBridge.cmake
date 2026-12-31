find_package(pxr QUIET)

if(PSYCLES_BUILD_TESTS)
    find_package(Threads REQUIRED)
    add_executable(psycles_usd_shader_assets_tests tests/test_usd_shader_assets.cpp)
    target_link_libraries(psycles_usd_shader_assets_tests PRIVATE psycles_host_headers Threads::Threads)
    add_test(NAME psycles.usd_shader_assets COMMAND psycles_usd_shader_assets_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/src/bridge/usd/import/shader_assets.h")
endif()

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

add_library(psycles_bridge_usd_import
    src/bridge/usd/import/catmull_clark_subdiv.cpp
    ${PSYCLES_OPENUSD_STAGE_SOURCES}
    src/bridge/usd/import/openvdb_dense_reader.cpp
    src/bridge/usd/import/scene_loader.cpp
    src/bridge/usd/import/space.cpp
    src/bridge/usd/import/usda_parser.cpp)

add_library(Psycles::bridge_usd_import ALIAS psycles_bridge_usd_import)
if(WIN32)
    set_target_properties(psycles_bridge_usd_import PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

# Link imaging only for consumers that explicitly select the delegate.
if(pxr_FOUND AND TARGET hd)
    add_library(psycles_bridge_hydra STATIC src/bridge/usd/hydra/render_delegate.cpp)
    add_library(Psycles::bridge_hydra ALIAS psycles_bridge_hydra)
    set_target_properties(psycles_bridge_hydra PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(psycles_bridge_hydra PUBLIC PSYCLES_HAS_HYDRA=1)
    target_link_libraries(psycles_bridge_hydra PUBLIC Psycles::scene hd)
    if(PXR_INCLUDE_DIRS)
        target_include_directories(psycles_bridge_hydra SYSTEM PUBLIC ${PXR_INCLUDE_DIRS})
    endif()
endif()

target_link_libraries(psycles_bridge_usd_import
    PUBLIC Psycles::usd_graph
    PRIVATE Psycles::io Psycles::lens_io Psycles::host_core)
if(TARGET OpenImageIO::OpenImageIO)
    target_compile_definitions(psycles_bridge_usd_import PRIVATE PSYCLES_USD_HAS_OIIO=1)
    target_link_libraries(psycles_bridge_usd_import PRIVATE OpenImageIO::OpenImageIO)
endif()
if(_psycles_ptex_target)
    target_compile_definitions(psycles_bridge_usd_import PUBLIC PSYCLES_HAS_PTEX=1)
    target_link_libraries(psycles_bridge_usd_import PRIVATE ${_psycles_ptex_target})
endif()
if(pxr_FOUND)
    target_compile_definitions(psycles_bridge_usd_import PUBLIC PSYCLES_HAS_OPENUSD=1)
    if(PSYCLES_BUILD_TESTS)
        add_executable(psycles_usd_face_bindings_tests tests/test_usd_face_bindings.cpp)
        target_link_libraries(psycles_usd_face_bindings_tests PRIVATE Psycles::bridge_usd_import)
        set_target_properties(psycles_usd_face_bindings_tests PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
        add_test(NAME usd_face_bindings COMMAND psycles_usd_face_bindings_tests)
    endif()
    option(PSYCLES_USD_OPENSUBDIV "Use OpenSubdiv Bfr for adaptive USD tessellation" ON)
    if(PSYCLES_USD_OPENSUBDIV)
        find_package(OpenSubdiv 3.5 CONFIG QUIET)
        foreach(_osd_cpu OpenSubdiv::osdCPU_static OpenSubdiv::osdCPU)
            if(OpenSubdiv_FOUND AND TARGET ${_osd_cpu})
                # Keep the SDK include path local, as it may provide its own OIIO.
                target_sources(psycles_bridge_usd_import PRIVATE src/bridge/usd/import/adaptive_subdivision.cpp)
                target_link_libraries(psycles_bridge_usd_import PRIVATE "$<LINK_ONLY:${_osd_cpu}>")
                set_property(SOURCE src/bridge/usd/import/adaptive_subdivision.cpp APPEND PROPERTY
                    INCLUDE_DIRECTORIES "$<TARGET_PROPERTY:${_osd_cpu},INTERFACE_INCLUDE_DIRECTORIES>")
                set_property(SOURCE src/bridge/usd/import/adaptive_subdivision.cpp APPEND PROPERTY
                    COMPILE_DEFINITIONS "$<TARGET_PROPERTY:${_osd_cpu},INTERFACE_COMPILE_DEFINITIONS>")
                target_compile_definitions(psycles_bridge_usd_import PRIVATE PSYCLES_USD_WITH_OPENSUBDIV=1)
                set(_psycles_usd_has_bfr TRUE)
                if(PSYCLES_BUILD_TESTS)
                    target_compile_definitions(psycles_usd_face_bindings_tests PRIVATE PSYCLES_TEST_ADAPTIVE=1)
                    add_executable(psycles_usd_adaptive_subdivision_tests tests/test_usd_adaptive_subdivision.cpp)
                    target_link_libraries(psycles_usd_adaptive_subdivision_tests PRIVATE Psycles::bridge_usd_import ${_psycles_ptex_target})
                    set_target_properties(psycles_usd_adaptive_subdivision_tests PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
                    add_test(NAME usd_adaptive_subdivision COMMAND psycles_usd_adaptive_subdivision_tests)
                endif()
                break()
            endif()
        endforeach()
    endif()
    if(PXR_INCLUDE_DIRS)
        target_include_directories(psycles_bridge_usd_import SYSTEM PRIVATE
            ${PXR_INCLUDE_DIRS})
    endif()
    target_link_libraries(psycles_bridge_usd_import PRIVATE
        usd usdGeom usdShade usdLux usdVol usdRender sdf gf tf vt ar plug work)
    if(UNIX AND NOT APPLE AND TARGET Python3::Python)
        # Python-enabled OpenUSD packages (e.g. conda-forge) omit DT_NEEDED for
        # libpython on libusd_python.so. Retain Python3::Python under --as-needed
        # linkers so standalone C++ executables and relocatable packages resolve it.
        target_link_libraries(psycles_bridge_usd_import PRIVATE
            -Wl,--push-state,--no-as-needed
            Python3::Python
            -Wl,--pop-state)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties(
            ${PSYCLES_OPENUSD_STAGE_SOURCES}
            PROPERTIES COMPILE_OPTIONS
                "-Wno-deprecated-declarations;-Wno-unused-parameter;-Wno-conversion;-Wno-sign-conversion")
    endif()
endif()
if(MSVC)
    target_compile_options(psycles_bridge_usd_import PRIVATE /W4 /permissive-)
else()
    target_compile_options(psycles_bridge_usd_import PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
endif()
