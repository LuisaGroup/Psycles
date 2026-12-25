find_package(pxr QUIET)

if(PSYCLES_BUILD_TESTS)
    find_package(Threads REQUIRED)
    add_executable(psycles_usd_shader_assets_tests tests/test_usd_shader_assets.cpp)
    target_link_libraries(psycles_usd_shader_assets_tests PRIVATE psycles_host_headers Threads::Threads)
    add_test(NAME psycles.usd_shader_assets COMMAND psycles_usd_shader_assets_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/src/bridge/usd/import/shader_assets.h")
endif()

# Compile import once. A build with the imaging SDK still offers a reader
# that does not link hd. Keep the original DLL's symbols for existing users.
add_library(psycles_usd_import_objects OBJECT ${PSYCLES_FRONTEND_USD_SOURCES})
set_target_properties(psycles_usd_import_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(psycles_frontend_usd)
add_library(Psycles::frontend_usd ALIAS psycles_frontend_usd)
target_link_libraries(psycles_frontend_usd PUBLIC psycles_usd_import_objects)
if(WIN32)
    set_target_properties(psycles_frontend_usd PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

if(pxr_FOUND AND TARGET hd)
    add_library(psycles_bridge_hydra OBJECT src/bridge/usd/hydra/render_delegate.cpp)
    add_library(Psycles::bridge_hydra ALIAS psycles_bridge_hydra)
    set_target_properties(psycles_bridge_hydra PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(psycles_bridge_hydra PUBLIC PSYCLES_HAS_OPENUSD=1 PSYCLES_HAS_HYDRA=1)
    target_link_libraries(psycles_bridge_hydra PUBLIC Psycles::contract hd)
    if(PXR_INCLUDE_DIRS)
        target_include_directories(psycles_bridge_hydra SYSTEM PUBLIC ${PXR_INCLUDE_DIRS})
    endif()
    target_link_libraries(psycles_frontend_usd PUBLIC psycles_bridge_hydra)
    add_library(psycles_bridge_usd_import STATIC)
    target_link_libraries(psycles_bridge_usd_import PUBLIC psycles_usd_import_objects)
    target_compile_definitions(psycles_bridge_usd_import INTERFACE PSYCLES_HAS_HYDRA=0)
    add_library(Psycles::bridge_usd_import ALIAS psycles_bridge_usd_import)
else()
    target_compile_definitions(psycles_frontend_usd INTERFACE PSYCLES_HAS_HYDRA=0)
    add_library(Psycles::bridge_usd_import ALIAS psycles_frontend_usd)
endif()

target_include_directories(psycles_usd_import_objects
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
target_compile_features(psycles_usd_import_objects PUBLIC cxx_std_20)
target_link_libraries(psycles_usd_import_objects PUBLIC Psycles::contract Psycles::usd_graph)
if(TARGET OpenImageIO::OpenImageIO)
    target_compile_definitions(psycles_usd_import_objects PRIVATE PSYCLES_USD_HAS_OIIO=1)
    target_link_libraries(psycles_usd_import_objects PRIVATE OpenImageIO::OpenImageIO)
endif()
if(_psycles_ptex_target)
    target_compile_definitions(psycles_usd_import_objects PUBLIC PSYCLES_HAS_PTEX=1)
    target_link_libraries(psycles_usd_import_objects PRIVATE ${_psycles_ptex_target})
endif()
if(pxr_FOUND)
    target_compile_definitions(psycles_usd_import_objects PUBLIC PSYCLES_HAS_OPENUSD=1)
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
                target_sources(psycles_usd_import_objects PRIVATE src/bridge/usd/import/adaptive_subdivision.cpp)
                target_link_libraries(psycles_usd_import_objects PRIVATE "$<LINK_ONLY:${_osd_cpu}>")
                set_property(SOURCE src/bridge/usd/import/adaptive_subdivision.cpp APPEND PROPERTY
                    INCLUDE_DIRECTORIES "$<TARGET_PROPERTY:${_osd_cpu},INTERFACE_INCLUDE_DIRECTORIES>")
                target_compile_definitions(psycles_usd_import_objects PRIVATE PSYCLES_USD_WITH_OPENSUBDIV=1)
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
        target_include_directories(psycles_usd_import_objects SYSTEM PRIVATE
            ${PXR_INCLUDE_DIRS})
    endif()
    target_link_libraries(psycles_usd_import_objects PRIVATE
        usd usdGeom usdShade usdLux usdVol usdRender sdf gf tf vt ar plug work)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties(
            ${PSYCLES_OPENUSD_STAGE_SOURCES}
            PROPERTIES COMPILE_OPTIONS
                "-Wno-deprecated-declarations;-Wno-unused-parameter;-Wno-conversion;-Wno-sign-conversion")
    endif()
endif()
if(MSVC)
    target_compile_options(psycles_usd_import_objects PRIVATE /W4 /permissive-)
else()
    target_compile_options(psycles_usd_import_objects PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
endif()
