cmake_minimum_required(VERSION 3.26)
project(Psycles
    VERSION 0.1.0
    DESCRIPTION "Cycles-compatible renderer contracts on LuisaCompute DSL/JIT"
    LANGUAGES C CXX)

if(WIN32)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

option(PSYCLES_BUILD_TESTS "Build Psycles contract tests" ON)
option(PSYCLES_BUILD_EXAMPLES "Build Psycles executable examples" ON)
option(PSYCLES_BUILD_BLENDER_PLUGIN
    "Build Psycles native Blender plugin bridge shared library" ON)
option(PSYCLES_ENABLE_USD
    "Build Psycles USD/Hydra frontend (Psycles::frontend_usd)" ON)
option(PSYCLES_ENABLE_OPENIMAGEIO
    "Use OpenImageIO for Cycles-compatible multilayer OpenEXR output" ON)
option(PSYCLES_ENABLE_LUISA "Build the LuisaCompute DSL interface when available" ON)
option(PSYCLES_COST_MODEL_ENABLE
    "Enable LuisaCompute shader cost model JSON output to cost_model/" OFF)
option(PSYCLES_ENABLE_LUISA_FALLBACK
    "Build LuisaCompute's fallback backend for machines without a GPU backend" ON)
option(PSYCLES_ENABLE_LUISA_SIMD
    "Build LuisaCompute's experimental SIMD CPU backend" OFF)
if(APPLE)
    set(_psycles_enable_luisa_metal_default ON)
    set(_psycles_enable_luisa_non_apple_gpu_default OFF)
else()
    set(_psycles_enable_luisa_metal_default OFF)
    set(_psycles_enable_luisa_non_apple_gpu_default ON)
endif()
if(WIN32)
    set(_psycles_enable_luisa_dx_default ON)
else()
    set(_psycles_enable_luisa_dx_default OFF)
endif()
if(DEFINED LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN)
    set(_psycles_enable_luisa_cuda_llvm_default
        ${LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN})
else()
    set(_psycles_enable_luisa_cuda_llvm_default OFF)
endif()
option(PSYCLES_ENABLE_LUISA_METAL
    "Build LuisaCompute's Metal backend on Apple platforms"
    ${_psycles_enable_luisa_metal_default})
option(PSYCLES_ENABLE_LUISA_METAL4
    "Build LuisaCompute's Metal 4 AIR backend on Apple platforms"
    OFF)
option(PSYCLES_ENABLE_LUISA_HIP
    "Build LuisaCompute's HIP backend"
    ${_psycles_enable_luisa_non_apple_gpu_default})
option(PSYCLES_ENABLE_LUISA_VULKAN
    "Build LuisaCompute's Vulkan backend"
    ${_psycles_enable_luisa_non_apple_gpu_default})
option(PSYCLES_ENABLE_LUISA_CUDA
    "Build LuisaCompute's CUDA backend"
    ${_psycles_enable_luisa_non_apple_gpu_default})
option(PSYCLES_ENABLE_LUISA_CUDA_LLVM_CODEGEN
    "Build LuisaCompute's experimental LLVM-based CUDA codegen"
    ${_psycles_enable_luisa_cuda_llvm_default})
option(PSYCLES_ENABLE_LUISA_DX
    "Build LuisaCompute's DirectX 12 backend on Windows"
    ${_psycles_enable_luisa_dx_default})
unset(_psycles_enable_luisa_metal_default)
unset(_psycles_enable_luisa_non_apple_gpu_default)
unset(_psycles_enable_luisa_dx_default)
unset(_psycles_enable_luisa_cuda_llvm_default)
option(PSYCLES_FETCH_LUISA_NEXT
    "Fetch LuisaCompute from its next branch when the bundled submodule is unavailable" OFF)
set(PSYCLES_LUISA_SUBMODULE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/LuisaCompute")
set(PSYCLES_LUISA_DIR "" CACHE PATH
    "LuisaCompute source directory (empty: search third_party/LuisaCompute, then ./LuisaCompute)")

if(PSYCLES_BUILD_TESTS)
    include(CTest)
    include(cmake/PsyclesBlenderTest.cmake)
    include(cmake/PsyclesLuisaBackendTest.cmake)
endif()
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/PsyclesLuisaSources.cmake")

add_library(psycles_contract
    src/contract/cycles_pointiness.cpp
    src/contract/scene.cpp
    src/contract/shader_graph.cpp
    src/compiler/core_nodes.cpp
    src/compiler/cycles_hash.cpp
    src/compiler/cycles_ies.cpp
    src/compiler/cycles_svm_attribute_nodes.cpp
    src/compiler/cycles_svm_attribute_request.cpp
    src/compiler/cycles_svm_bytecode.cpp
    src/compiler/cycles_svm_camera_nodes.cpp
    src/compiler/cycles_svm_closure_nodes.cpp
    src/compiler/cycles_svm_convert_nodes.cpp
    src/compiler/cycles_svm_blender_values.cpp
    src/compiler/cycles_svm_constant_fold.cpp
    src/compiler/cycles_svm_compiler.cpp
    src/compiler/cycles_svm_ir.cpp
    src/compiler/cycles_svm_scene.cpp
    src/compiler/cycles_svm_fresnel_nodes.cpp
    src/compiler/cycles_svm_geometry_nodes.cpp
    src/compiler/cycles_svm_geometry_scene.cpp
    src/compiler/cycles_svm_graph.cpp
    src/compiler/cycles_svm_graph_derivatives.cpp
    src/compiler/cycles_svm_image_nodes.cpp
    src/compiler/cycles_svm_info_nodes.cpp
    src/compiler/cycles_svm_ies_nodes.cpp
    src/compiler/cycles_svm_light_path_nodes.cpp
    src/compiler/cycles_svm_light_falloff_nodes.cpp
    src/compiler/cycles_svm_mapping_nodes.cpp
    src/compiler/cycles_svm_noise_nodes.cpp
    src/compiler/cycles_svm_normal_nodes.cpp
    src/compiler/cycles_svm_nodes.cpp
    src/compiler/cycles_svm_osl_nodes.cpp
    src/compiler/cycles_svm_object_scene.cpp
    src/compiler/cycles_svm_procedural_texture_nodes.cpp
    src/compiler/cycles_svm_ramp_nodes.cpp
    src/compiler/cycles_svm_sky_nodes.cpp
    src/compiler/cycles_svm_range_nodes.cpp
    src/compiler/cycles_svm_spectral_nodes.cpp
    src/compiler/cycles_svm_texture_coordinate_nodes.cpp
    src/compiler/cycles_svm_value_nodes.cpp
    src/compiler/cycles_svm_vector_nodes.cpp
    src/compiler/cycles_svm_volume_nodes.cpp
    src/compiler/cycles_nishita.cpp
    src/compiler/cycles_transform.cpp
    src/compiler/cycles_camera.cpp
    src/compiler/cycles_emission_sampling.cpp
    src/compiler/direct_material_builder.cpp
    src/compiler/shader_frontend.cpp
    src/compiler/shader_program.cpp
    src/compiler/usd_material_frontend.cpp
    src/io/image.cpp
    src/io/post_process.cpp
    src/io/progressive_pixel_probe.cpp
    src/sampling/background_distribution.cpp
    src/sampling/light_distribution.cpp
    src/sampling/light_tree.cpp
    src/sampling/pixel_filter.cpp
    src/sampling/tabulated_sobol.cpp
    third_party/sky_hosek/sky_hosek.cpp
    third_party/sky_nishita/sky_single_scattering.cpp
    third_party/sky_nishita/sky_multiple_scattering.cpp)
add_library(Psycles::contract ALIAS psycles_contract)
if(WIN32)
    set_target_properties(
        psycles_contract
        PROPERTIES
            WINDOWS_EXPORT_ALL_SYMBOLS ON
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

target_include_directories(psycles_contract
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sky_hosek
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sky_nishita)
target_compile_features(psycles_contract PUBLIC cxx_std_20)
target_sources(psycles_contract PRIVATE src/io/linear_light.cpp src/io/illuminant_lut.cpp)
option(PSYCLES_ENABLE_OCIO "Use OpenColorIO for affine shader color transforms when available" ON)
if(PSYCLES_ENABLE_OCIO)
    find_package(OpenColorIO CONFIG QUIET)
    if(TARGET OpenColorIO::OpenColorIO AND OpenColorIO_VERSION VERSION_GREATER_EQUAL 2.2)
        target_link_libraries(psycles_contract PRIVATE OpenColorIO::OpenColorIO)
        set_property(SOURCE src/io/linear_light.cpp APPEND PROPERTY
                     COMPILE_DEFINITIONS PSYCLES_WITH_OCIO=1)
    endif()
endif()


if(PSYCLES_ENABLE_OPENIMAGEIO)
    find_package(OpenImageIO CONFIG REQUIRED)
    target_sources(psycles_contract PRIVATE src/io/openexr.cpp)
    target_compile_definitions(
        psycles_contract PUBLIC PSYCLES_WITH_OPENIMAGEIO=1)
    target_link_libraries(
        psycles_contract PRIVATE OpenImageIO::OpenImageIO)
endif()

find_package(ptex CONFIG QUIET)
set(_psycles_ptex_target "")
if(TARGET Ptex::Ptex_dynamic)
    set(_psycles_ptex_target Ptex::Ptex_dynamic)
elseif(TARGET Ptex::Ptex_static)
    set(_psycles_ptex_target Ptex::Ptex_static)
endif()

if(MSVC)
    target_compile_options(psycles_contract PRIVATE /W4 /permissive-)
else()
    target_compile_options(psycles_contract PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
endif()

add_library(psycles_frontend_blender
    ${PSYCLES_FRONTEND_BLENDER_SOURCES})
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

add_library(psycles_frontend_pbrt
    src/frontend_pbrt/pbrt_scene_loader.cpp
    src/frontend_pbrt/pbrt_detector.cpp
    src/frontend_pbrt/pbrt_parser.cpp
    src/frontend_pbrt/pbrt_ply.cpp
    src/frontend_pbrt/pbrt_geometry.cpp
    src/frontend_pbrt/pbrt_loop.cpp
    src/frontend_pbrt/pbrt_displace.cpp
    src/frontend_pbrt/pbrt_color.cpp
    src/frontend_pbrt/pbrt_textures.cpp
    src/frontend_pbrt/pbrt_measured.cpp
    src/frontend_pbrt/pbrt_material.cpp
    src/frontend_pbrt/pbrt_media.cpp
    src/frontend_pbrt/pbrt_lights.cpp)
add_library(Psycles::frontend_pbrt ALIAS psycles_frontend_pbrt)
target_compile_features(psycles_frontend_pbrt PUBLIC cxx_std_20)
target_link_libraries(psycles_frontend_pbrt PUBLIC Psycles::contract)
if(TARGET OpenImageIO::OpenImageIO)
    target_link_libraries(psycles_frontend_pbrt PRIVATE OpenImageIO::OpenImageIO)
endif()
find_package(ZLIB QUIET)
if(TARGET ZLIB::ZLIB)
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
if(PSYCLES_BUILD_EXAMPLES)
    add_executable(psycles_pbrt_inspect examples/render_pbrt_scene.cpp)
    target_link_libraries(psycles_pbrt_inspect PRIVATE Psycles::frontend_pbrt)
    set_target_properties(psycles_pbrt_inspect PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

if(PSYCLES_BUILD_TESTS)
    add_executable(psycles_linear_light_tests tests/test_linear_light.cpp)
    target_link_libraries(psycles_linear_light_tests PRIVATE Psycles::contract)
    set_target_properties(psycles_linear_light_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME psycles.linear_light COMMAND psycles_linear_light_tests
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_linear_light.ocio")
    add_executable(psycles_frontend_pbrt_tests tests/test_frontend_pbrt.cpp)
    target_link_libraries(psycles_frontend_pbrt_tests PRIVATE Psycles::frontend_pbrt)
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
    target_link_libraries(psycles_pbrt_material_tests PRIVATE Psycles::frontend_pbrt)
    set_target_properties(psycles_pbrt_material_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME frontend_pbrt_materials COMMAND psycles_pbrt_material_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/pbrt/materials")
endif()

add_library(psycles_frontend_sms
    src/frontend_sms/sms_scene_loader.cpp
    src/frontend_sms/sms_geometry.cpp
    src/frontend_sms/sms_subdivision.cpp
    src/frontend_sms/sms_texture.cpp
    src/frontend_sms/sms_material.cpp)
add_library(Psycles::frontend_sms ALIAS psycles_frontend_sms)
target_compile_features(psycles_frontend_sms PUBLIC cxx_std_20)
target_link_libraries(psycles_frontend_sms PUBLIC Psycles::contract)
if(NOT PSYCLES_ENABLE_LUISA)
    find_package(yyjson CONFIG QUIET)
    if(TARGET yyjson::yyjson)
        target_link_libraries(psycles_frontend_sms PRIVATE yyjson::yyjson)
        target_compile_definitions(psycles_frontend_sms PRIVATE PSYCLES_SMS_HAS_YYJSON=1)
    endif()
endif()
# The reader can inspect ordinary polygon and curve scenes without OpenSubdiv.
# Refined surfaces require the CPU evaluator. Do not silently load the cage.
option(PSYCLES_SMS_OPENSUBDIV "Evaluate authored SMS subdivision with OpenSubdiv" ON)
if(PSYCLES_SMS_OPENSUBDIV)
    find_package(OpenSubdiv CONFIG QUIET)
    foreach(_osd_cpu OpenSubdiv::osdCPU_static OpenSubdiv::osdCPU)
        if(TARGET ${_osd_cpu})
            # Some SDKs bundle a different OpenImageIO. Confine the SDK's
            # header search path to the translation unit using the evaluator.
            target_link_libraries(psycles_frontend_sms PRIVATE "$<LINK_ONLY:${_osd_cpu}>")
            set_property(SOURCE src/frontend_sms/sms_subdivision.cpp APPEND PROPERTY
                INCLUDE_DIRECTORIES "$<TARGET_PROPERTY:${_osd_cpu},INTERFACE_INCLUDE_DIRECTORIES>")
            target_compile_definitions(psycles_frontend_sms PRIVATE PSYCLES_SMS_WITH_OPENSUBDIV)
            break()
        endif()
    endforeach()
endif()
if(TARGET OpenImageIO::OpenImageIO)
    target_link_libraries(psycles_frontend_sms PRIVATE OpenImageIO::OpenImageIO)
endif()
if(WIN32)
    set_target_properties(psycles_frontend_sms PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
if(PSYCLES_BUILD_TESTS)
    add_executable(psycles_frontend_sms_tests tests/test_frontend_sms.cpp)
    target_link_libraries(psycles_frontend_sms_tests PRIVATE Psycles::frontend_sms)
    set_target_properties(psycles_frontend_sms_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME frontend_sms COMMAND psycles_frontend_sms_tests)
endif()

add_library(psycles_core INTERFACE)
add_library(Psycles::core ALIAS psycles_core)
target_link_libraries(psycles_core
    INTERFACE
        Psycles::contract
        Psycles::frontend_blender)

if(PSYCLES_ENABLE_USD)
    find_package(pxr QUIET)
    add_library(psycles_frontend_usd
        ${PSYCLES_FRONTEND_USD_SOURCES})
    add_library(Psycles::frontend_usd ALIAS psycles_frontend_usd)
    if(WIN32)
        set_target_properties(
            psycles_frontend_usd
            PROPERTIES
                WINDOWS_EXPORT_ALL_SYMBOLS ON
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    endif()
    target_include_directories(psycles_frontend_usd
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>)
    target_compile_features(psycles_frontend_usd PUBLIC cxx_std_20)
    target_link_libraries(psycles_frontend_usd PUBLIC Psycles::contract)
    if(TARGET OpenImageIO::OpenImageIO)
        target_compile_definitions(psycles_frontend_usd PRIVATE PSYCLES_USD_HAS_OIIO=1)
        target_link_libraries(psycles_frontend_usd PRIVATE OpenImageIO::OpenImageIO)
    endif()
    if(_psycles_ptex_target)
        target_compile_definitions(psycles_frontend_usd PUBLIC PSYCLES_HAS_PTEX=1)
        target_link_libraries(psycles_frontend_usd PRIVATE ${_psycles_ptex_target})
    endif()
    if(pxr_FOUND)
        if(TARGET hd)
            target_sources(psycles_frontend_usd PRIVATE
                src/frontend_usd/hydra/hd_psycles_render_delegate.cpp)
            target_link_libraries(psycles_frontend_usd PRIVATE hd)
        endif()
        target_compile_definitions(psycles_frontend_usd PUBLIC PSYCLES_HAS_OPENUSD=1)
        if(PSYCLES_BUILD_TESTS)
            add_executable(psycles_usd_face_bindings_tests tests/test_usd_face_bindings.cpp)
            target_link_libraries(psycles_usd_face_bindings_tests PRIVATE Psycles::frontend_usd)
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
                    target_sources(psycles_frontend_usd PRIVATE src/frontend_usd/adaptive_subdivision.cpp)
                    target_link_libraries(psycles_frontend_usd PRIVATE "$<LINK_ONLY:${_osd_cpu}>")
                    set_property(SOURCE src/frontend_usd/adaptive_subdivision.cpp APPEND PROPERTY
                        INCLUDE_DIRECTORIES "$<TARGET_PROPERTY:${_osd_cpu},INTERFACE_INCLUDE_DIRECTORIES>")
                    target_compile_definitions(psycles_frontend_usd PRIVATE PSYCLES_USD_WITH_OPENSUBDIV=1)
                    set(_psycles_usd_has_bfr TRUE)
                    if(PSYCLES_BUILD_TESTS)
                        target_compile_definitions(psycles_usd_face_bindings_tests PRIVATE PSYCLES_TEST_ADAPTIVE=1)
                        add_executable(psycles_usd_adaptive_subdivision_tests tests/test_usd_adaptive_subdivision.cpp)
                        target_link_libraries(psycles_usd_adaptive_subdivision_tests PRIVATE Psycles::frontend_usd ${_psycles_ptex_target})
                        set_target_properties(psycles_usd_adaptive_subdivision_tests PROPERTIES
                            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
                        add_test(NAME usd_adaptive_subdivision COMMAND psycles_usd_adaptive_subdivision_tests)
                    endif()
                    break()
                endif()
            endforeach()
        endif()
        if(PXR_INCLUDE_DIRS)
            target_include_directories(psycles_frontend_usd SYSTEM PRIVATE
                ${PXR_INCLUDE_DIRS})
        endif()
        target_link_libraries(psycles_frontend_usd PRIVATE
            usd usdGeom usdShade usdLux usdVol usdRender sdf gf tf vt ar plug work)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            set_source_files_properties(
                src/frontend_usd/openusd_stage_loader.cpp
                PROPERTIES COMPILE_OPTIONS
                    "-Wno-deprecated-declarations;-Wno-unused-parameter;-Wno-conversion;-Wno-sign-conversion")
        endif()
    endif()
    if(MSVC)
        target_compile_options(psycles_frontend_usd PRIVATE /W4 /permissive-)
    else()
        target_compile_options(psycles_frontend_usd PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
endif()

if(PSYCLES_ENABLE_LUISA)
    # Psycles uses the platform C++20 library throughout its host-side graph
    # compiler. Keep the Luisa public ABI on the same STL implementation and
    # avoid exposing bundled EASTL types through Luisa headers.
    set(LUISA_COMPUTE_USE_SYSTEM_STL ON CACHE BOOL
        "Use system STL for Psycles' LuisaCompute dependency" FORCE)
    set(_psycles_luisa_source_dir "")
    if(NOT "${PSYCLES_LUISA_DIR}" STREQUAL "")
        get_filename_component(_psycles_luisa_source_dir
            "${PSYCLES_LUISA_DIR}" ABSOLUTE)
        if(NOT EXISTS "${_psycles_luisa_source_dir}/CMakeLists.txt")
            message(FATAL_ERROR
                "PSYCLES_LUISA_DIR='${PSYCLES_LUISA_DIR}' does not contain "
                "a LuisaCompute CMakeLists.txt. Point PSYCLES_LUISA_DIR to "
                "a valid LuisaCompute source tree or leave it empty to "
                "auto-detect third_party/LuisaCompute or ./LuisaCompute.")
        endif()
        message(STATUS
            "Using LuisaCompute from PSYCLES_LUISA_DIR: "
            "${_psycles_luisa_source_dir}")
    elseif(EXISTS "${PSYCLES_LUISA_SUBMODULE_DIR}/CMakeLists.txt")
        set(_psycles_luisa_source_dir "${PSYCLES_LUISA_SUBMODULE_DIR}")
        message(STATUS
            "Using bundled LuisaCompute submodule: "
            "${_psycles_luisa_source_dir}")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/LuisaCompute/CMakeLists.txt")
        get_filename_component(_psycles_luisa_source_dir
            "${CMAKE_CURRENT_SOURCE_DIR}/LuisaCompute" ABSOLUTE)
        message(STATUS
            "Using LuisaCompute from source-root LuisaCompute: "
            "${_psycles_luisa_source_dir}")
    endif()

    if(_psycles_luisa_source_dir)
        set(LUISA_COMPUTE_ENABLE_DSL ON CACHE BOOL "" FORCE)
        # LuisaCompute's legacy Rust CPU backend is retired. The supported
        # no-GPU execution path is the fallback backend, which consumes the
        # same Luisa DSL AST/JIT program as every other device backend.
        set(LUISA_COMPUTE_ENABLE_RUST OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_CPU OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_FALLBACK
            ${PSYCLES_ENABLE_LUISA_FALLBACK} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_SIMD
            ${PSYCLES_ENABLE_LUISA_SIMD} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_METAL
            ${PSYCLES_ENABLE_LUISA_METAL} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_METAL4
            ${PSYCLES_ENABLE_LUISA_METAL4} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_HIP
            ${PSYCLES_ENABLE_LUISA_HIP} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_CUDA
            ${PSYCLES_ENABLE_LUISA_CUDA} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN
            ${PSYCLES_ENABLE_LUISA_CUDA_LLVM_CODEGEN} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_DX
            ${PSYCLES_ENABLE_LUISA_DX} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_VULKAN
            ${PSYCLES_ENABLE_LUISA_VULKAN} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV
            ${PSYCLES_ENABLE_LUISA_VULKAN} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV
            OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_VULKAN_ENABLE_DXC_COMPATIBILITY
            OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_CLANG_CXX OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_GUI OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        add_subdirectory(
            "${_psycles_luisa_source_dir}"
            "${CMAKE_CURRENT_BINARY_DIR}/_deps/luisa-compute"
            EXCLUDE_FROM_ALL)
    elseif(PSYCLES_FETCH_LUISA_NEXT AND NOT TARGET luisa::compute)
        set(LUISA_COMPUTE_ENABLE_DSL ON CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_RUST OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_CPU OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_FALLBACK
            ${PSYCLES_ENABLE_LUISA_FALLBACK} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_SIMD
            ${PSYCLES_ENABLE_LUISA_SIMD} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_METAL
            ${PSYCLES_ENABLE_LUISA_METAL} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_METAL4
            ${PSYCLES_ENABLE_LUISA_METAL4} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_HIP
            ${PSYCLES_ENABLE_LUISA_HIP} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_CUDA
            ${PSYCLES_ENABLE_LUISA_CUDA} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN
            ${PSYCLES_ENABLE_LUISA_CUDA_LLVM_CODEGEN} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_DX
            ${PSYCLES_ENABLE_LUISA_DX} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_VULKAN
            ${PSYCLES_ENABLE_LUISA_VULKAN} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV
            ${PSYCLES_ENABLE_LUISA_VULKAN} CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV
            OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_VULKAN_ENABLE_DXC_COMPATIBILITY
            OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_CLANG_CXX OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_ENABLE_GUI OFF CACHE BOOL "" FORCE)
        set(LUISA_COMPUTE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        include(FetchContent)
        FetchContent_Declare(
            psycles_luisa_compute
            GIT_REPOSITORY https://github.com/LuisaGroup/LuisaCompute.git
            GIT_TAG next
            GIT_SHALLOW TRUE
            GIT_PROGRESS TRUE)
        FetchContent_MakeAvailable(psycles_luisa_compute)
    elseif(NOT TARGET luisa::compute AND
           EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.gitmodules")
        message(FATAL_ERROR
            "LuisaCompute was not found. Run "
            "'git submodule update --init --recursive', set "
            "-DPSYCLES_LUISA_DIR=/path/to/LuisaCompute (or place a "
            "LuisaCompute checkout/symlink in third_party/LuisaCompute or "
            "the source root), enable PSYCLES_FETCH_LUISA_NEXT, or "
            "configure with PSYCLES_ENABLE_LUISA=OFF for the contract core.")
    endif()

    if(PSYCLES_ENABLE_LUISA_FALLBACK AND
       NOT TARGET luisa-compute-backend-fallback)
        message(FATAL_ERROR
            "PSYCLES_ENABLE_LUISA_FALLBACK=ON requires a real Luisa fallback "
            "backend, but LuisaCompute did not create "
            "luisa-compute-backend-fallback. Install compatible LLVM and "
            "Embree development packages, set LLVM_DIR and embree_DIR when "
            "needed, and reconfigure.")
    endif()
    if(PSYCLES_ENABLE_LUISA_SIMD AND
       NOT TARGET luisa-compute-backend-simd)
        message(FATAL_ERROR
            "PSYCLES_ENABLE_LUISA_SIMD=ON requires LuisaCompute's SIMD "
            "backend, but LuisaCompute did not create "
            "luisa-compute-backend-simd. Install compatible LLVM and "
            "Embree development packages, set LLVM_DIR and embree_DIR when "
            "needed, and reconfigure.")
    endif()
    if(PSYCLES_ENABLE_LUISA_METAL AND
       NOT TARGET luisa-compute-backend-metal)
        message(FATAL_ERROR
            "PSYCLES_ENABLE_LUISA_METAL=ON requires LuisaCompute's Metal "
            "backend, but LuisaCompute did not create "
            "luisa-compute-backend-metal. Configure on an Apple platform "
            "with the Metal developer tools available, or configure with "
            "PSYCLES_ENABLE_LUISA_METAL=OFF.")
    endif()
    if(PSYCLES_ENABLE_LUISA_METAL4 AND
       NOT TARGET luisa-compute-backend-metal4)
        message(FATAL_ERROR
            "PSYCLES_ENABLE_LUISA_METAL4=ON requires LuisaCompute's Metal 4 "
            "AIR backend, but LuisaCompute did not create "
            "luisa-compute-backend-metal4. Configure on an Apple platform "
            "with macOS 26+ SDK and LLVM available, or configure with "
            "PSYCLES_ENABLE_LUISA_METAL4=OFF.")
    endif()
    if(PSYCLES_ENABLE_LUISA_HIP AND
       NOT TARGET luisa-compute-backend-hip)
        message(FATAL_ERROR
            "PSYCLES_ENABLE_LUISA_HIP=ON requires LuisaCompute's HIP "
            "backend, but LuisaCompute did not create "
            "luisa-compute-backend-hip. Install the HIP backend "
            "prerequisites or configure with "
            "PSYCLES_ENABLE_LUISA_HIP=OFF.")
    endif()
    if(PSYCLES_ENABLE_LUISA_VULKAN AND
       NOT TARGET luisa-compute-backend-vk)
        message(FATAL_ERROR
            "PSYCLES_ENABLE_LUISA_VULKAN=ON requires LuisaCompute's "
            "Vulkan backend, but LuisaCompute did not create "
            "luisa-compute-backend-vk. Install the Vulkan SDK/runtime "
            "prerequisites or configure with "
            "PSYCLES_ENABLE_LUISA_VULKAN=OFF.")
    endif()
    if(PSYCLES_ENABLE_LUISA_CUDA AND
       NOT TARGET luisa-compute-backend-cuda)
        message(FATAL_ERROR
            "PSYCLES_ENABLE_LUISA_CUDA=ON requires LuisaCompute's "
            "CUDA backend, but LuisaCompute did not create "
            "luisa-compute-backend-cuda. Install the CUDA toolkit or "
            "configure with PSYCLES_ENABLE_LUISA_CUDA=OFF.")
    endif()
    if(PSYCLES_ENABLE_LUISA_DX AND
       NOT TARGET luisa-compute-backend-dx)
        message(FATAL_ERROR
            "PSYCLES_ENABLE_LUISA_DX=ON requires LuisaCompute's "
            "DirectX 12 backend, but LuisaCompute did not create "
            "luisa-compute-backend-dx. Configure on Windows with the "
            "DirectX prerequisites or configure with "
            "PSYCLES_ENABLE_LUISA_DX=OFF.")
    endif()

    if(TARGET luisa::compute)
        target_link_libraries(psycles_frontend_blender
            PRIVATE luisa::compute)
        # Reuse the JSON reader already provided to the Blender frontend.
        target_link_libraries(psycles_frontend_sms PRIVATE luisa-compute-core)
        target_compile_definitions(psycles_frontend_sms PRIVATE PSYCLES_SMS_HAS_YYJSON=1)
        add_library(
            psycles_luisa
            STATIC
            ${PSYCLES_LUISA_SOURCES})
        target_sources(psycles_luisa PRIVATE src/luisa/device_features.cpp src/luisa/adapter_memory.cpp)
        if(WIN32)
            target_link_libraries(psycles_luisa PRIVATE pdh)
        endif()
        target_sources(psycles_luisa PRIVATE src/luisa/dstorage_support.cpp)
        # The Luisa DSL archive is linked exclusively into psycles_engine,
        # which is a shared library when BUILD_SHARED_LIBS is enabled. Keep
        # every object in the archive position-independent; in particular,
        # Type::of<T>() owns function-local TLS whose local-exec relocations
        # cannot be promoted by the shared-library link step.
        set_target_properties(
            psycles_luisa
            PROPERTIES POSITION_INDEPENDENT_CODE ON)
        add_library(Psycles::luisa ALIAS psycles_luisa)
        target_include_directories(psycles_luisa PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>)
        target_compile_features(psycles_luisa PUBLIC cxx_std_20)
        target_compile_definitions(psycles_luisa PUBLIC PSYCLES_WITH_LUISA=1)
        if(PSYCLES_COST_MODEL_ENABLE)
            target_compile_definitions(psycles_luisa PUBLIC PSYCLES_COST_MODEL_ENABLE=1)
            message(STATUS "Psycles shader cost model output ENABLED (PSYCLES_COST_MODEL_ENABLE=1)")
        endif()
        target_link_libraries(psycles_luisa PUBLIC
            Psycles::contract
            luisa::compute)
        if(TARGET luisa-compute-osl)
            target_link_libraries(psycles_luisa PUBLIC luisa-compute-osl)
            target_compile_definitions(psycles_luisa PUBLIC PSYCLES_WITH_LUISA_OSL=1)
        endif()
        if(_psycles_ptex_target)
            target_compile_definitions(psycles_luisa PUBLIC PSYCLES_HAS_PTEX=1)
            target_link_libraries(psycles_luisa PUBLIC ${_psycles_ptex_target})
        endif()
        message(STATUS "Psycles Luisa DSL surface compiler enabled")
        if(MSVC)
            target_compile_options(
                psycles_luisa
                PRIVATE /W4 /permissive- /bigobj)
        else()
            target_compile_options(
                psycles_luisa
                PRIVATE
                    -Wall -Wextra -Wpedantic
                    -Wconversion -Wsign-conversion)
        endif()
        add_library(
            psycles_engine
            ${PSYCLES_ENGINE_SOURCES})
        add_library(
            Psycles::engine
            ALIAS psycles_engine)
        if(WIN32)
            set_target_properties(
                psycles_engine
                PROPERTIES
                    WINDOWS_EXPORT_ALL_SYMBOLS ON
                    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
        endif()
        target_include_directories(psycles_engine
            PUBLIC
                $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                $<INSTALL_INTERFACE:include>)
        target_include_directories(psycles_engine
            SYSTEM PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/third_party/mikktspace)
        target_compile_features(
            psycles_engine
            PUBLIC cxx_std_20)
        target_link_libraries(
            psycles_engine
            PUBLIC Psycles::luisa)

        if(MSVC)
            target_compile_options(
                psycles_engine
                PRIVATE /W4 /permissive-)
        else()
            target_compile_options(
                psycles_engine
                PRIVATE
                    -Wall -Wextra -Wpedantic
                    -Wconversion -Wsign-conversion)
        endif()

        add_library(psycles_luisa_runtime INTERFACE)
        add_library(Psycles::luisa_runtime ALIAS psycles_luisa_runtime)
        target_link_libraries(psycles_luisa_runtime
            INTERFACE
                Psycles::engine
                Psycles::frontend_blender)

        add_library(psycles_capi SHARED
            src/capi/psycles_capi.cpp
            src/capi/psycles_capi_viewport.cpp)
        add_library(Psycles::capi ALIAS psycles_capi)
        target_compile_definitions(psycles_capi
            PRIVATE PSYCLES_CAPI_BUILD=1)
        target_include_directories(psycles_capi
            PUBLIC
                $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                $<INSTALL_INTERFACE:include>)
        target_link_libraries(psycles_capi
            PRIVATE Psycles::engine)
        target_compile_features(psycles_capi
            PUBLIC cxx_std_20)
        set_target_properties(
            psycles_capi
            PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
                LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
        if(MSVC)
            target_compile_options(psycles_capi PRIVATE /W4 /permissive-)
        else()
            target_compile_options(psycles_capi PRIVATE
                -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
        endif()
        set(_capi_test_backends)
        foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
            if(TARGET luisa-compute-backend-${_backend})
                list(APPEND _capi_test_backends ${_backend})
                add_dependencies(
                    psycles_capi
                    luisa-compute-backend-${_backend})
            endif()
        endforeach()

        if(PSYCLES_BUILD_TESTS)
            add_executable(psycles_indexed_quad_packing_tests tests/test_indexed_quad_packing.cpp)
            target_compile_features(psycles_indexed_quad_packing_tests PRIVATE cxx_std_20)
            target_include_directories(psycles_indexed_quad_packing_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            set_target_properties(psycles_indexed_quad_packing_tests PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
            add_test(NAME psycles.indexed_quad_packing COMMAND psycles_indexed_quad_packing_tests)

            add_executable(psycles_triangle_packing_tests tests/test_triangle_packing.cpp)
            target_compile_features(psycles_triangle_packing_tests PRIVATE cxx_std_20)
            target_include_directories(psycles_triangle_packing_tests PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa" "${CMAKE_CURRENT_SOURCE_DIR}/include")
            set_target_properties(psycles_triangle_packing_tests PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
            add_test(NAME psycles.triangle_packing COMMAND psycles_triangle_packing_tests)

            add_executable(
                psycles_luisa_path_scheduler_tests
                tests/test_luisa_path_scheduler.cpp)
            target_link_libraries(
                psycles_luisa_path_scheduler_tests
                PRIVATE Psycles::luisa_runtime)
            target_compile_features(
                psycles_luisa_path_scheduler_tests
                PRIVATE cxx_std_20)
            target_include_directories(
                psycles_luisa_path_scheduler_tests
                PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            add_test(
                NAME psycles.luisa_path_scheduler
                COMMAND psycles_luisa_path_scheduler_tests)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_coro_compile_cache_tests
                SOURCE
                    tests/test_luisa_coro_compile_cache.cpp
                TEST_STEM
                    luisa_coro_compile_cache
                LIBRARIES
                    Psycles::luisa_runtime
                    luisa-compute-xir)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_scene_delta_tests
                SOURCE
                    tests/test_luisa_scene_delta.cpp
                TEST_STEM
                    luisa_scene_delta
                LIBRARIES
                    Psycles::engine)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_multi_session_isolation_tests
                SOURCE
                    tests/test_luisa_multi_session_isolation.cpp
                TEST_STEM
                    luisa_multi_session_isolation
                LIBRARIES
                    Psycles::engine)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_device_features_tests
                SOURCE
                    tests/test_luisa_device_features.cpp
                TEST_STEM
                    luisa_device_features
                LIBRARIES
                    Psycles::luisa)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_fallback_parity_tests
                SOURCE
                    tests/test_luisa_fallback_parity.cpp
                TEST_STEM
                    luisa_fallback_parity
                LIBRARIES
                    Psycles::engine)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_dstorage_support_tests
                SOURCE
                    tests/test_luisa_dstorage_support.cpp
                TEST_STEM
                    luisa_dstorage_support
                LIBRARIES
                    Psycles::luisa)
            target_include_directories(
                psycles_luisa_fallback_parity_tests
                PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_scattering_tests
                SOURCE
                    tests/test_luisa_scattering.cpp
                TEST_STEM
                    luisa_scattering
                LIBRARIES
                    Psycles::luisa)
            target_include_directories(psycles_luisa_scattering_tests PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_scattering_packets_tests
                SOURCE
                    tests/test_luisa_scattering_packets.cpp
                TEST_STEM
                    luisa_scattering_packets
                LIBRARIES
                    Psycles::engine)
            target_include_directories(psycles_luisa_scattering_packets_tests PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_usd_material_frontend_tests
                SOURCE
                    tests/test_luisa_usd_material_frontend.cpp
                TEST_STEM
                    luisa_usd_material_frontend
                LIBRARIES
                    Psycles::engine)

            if(TARGET Psycles::frontend_usd)
                psycles_add_luisa_backend_test(
                    TARGET
                        psycles_luisa_frontend_usd_tests
                    SOURCE
                        tests/test_luisa_frontend_usd.cpp
                    TEST_STEM
                        luisa_frontend_usd
                    LIBRARIES
                        Psycles::engine
                        Psycles::frontend_usd)
                if(TARGET OpenImageIO::OpenImageIO)
                    target_link_libraries(psycles_luisa_frontend_usd_tests
                        PRIVATE OpenImageIO::OpenImageIO)
                endif()
            endif()

            if(TARGET psycles_capi)
                add_executable(psycles_capi_tests tests/test_psycles_capi.cpp)
                target_link_libraries(psycles_capi_tests PRIVATE Psycles::capi)
                target_compile_features(psycles_capi_tests PRIVATE cxx_std_20)
                set_target_properties(
                    psycles_capi_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
                if(TARGET luisa-compute-backend-fallback)
                    add_dependencies(psycles_capi_tests luisa-compute-backend-fallback)
                endif()
                if(TARGET luisa-compute-backend-dx)
                    add_dependencies(psycles_capi_tests luisa-compute-backend-dx)
                endif()
                add_test(NAME psycles.capi COMMAND psycles_capi_tests)

                find_package(Python3 COMPONENTS Interpreter QUIET)
                if(Python3_Interpreter_FOUND AND _capi_test_backends)
                    add_test(
                        NAME psycles.python_direct_material_builder
                        COMMAND
                            "${Python3_EXECUTABLE}"
                            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_direct_material_builder.py"
                            "$<TARGET_FILE_DIR:psycles_capi>"
                            ${_capi_test_backends})
                endif()
            endif()

            add_executable(
                psycles_luisa_sample_dispatch_film_tests
                tests/test_luisa_sample_dispatch_film.cpp)
            target_link_libraries(
                psycles_luisa_sample_dispatch_film_tests
                PRIVATE Psycles::luisa_runtime)
            target_compile_features(
                psycles_luisa_sample_dispatch_film_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_sample_dispatch_film_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_sample_dispatch_film_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_sample_dispatch_film_fallback
                    COMMAND
                        psycles_luisa_sample_dispatch_film_tests
                        fallback)
            endif()

            add_executable(
                psycles_luisa_volume_phase_tests
                tests/test_luisa_volume_phase.cpp)
            target_link_libraries(
                psycles_luisa_volume_phase_tests
                PRIVATE Psycles::luisa)
            target_compile_features(
                psycles_luisa_volume_phase_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_volume_phase_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_volume_phase_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_volume_phase_fallback
                    COMMAND
                        psycles_luisa_volume_phase_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_volume_phase_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_volume_phase_hip
                    COMMAND
                        psycles_luisa_volume_phase_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_volume_phase_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_volume_phase_vk
                    COMMAND
                        psycles_luisa_volume_phase_tests
                        vk)
            endif()

            psycles_add_luisa_backend_test(
                TARGET psycles_luisa_volume_phase_mis_tests
                SOURCE tests/test_luisa_volume_phase_mis.cpp
                TEST_STEM luisa_volume_phase_mis
                LIBRARIES Psycles::luisa)

            add_executable(
                psycles_luisa_volume_stack_tests
                tests/test_luisa_volume_stack.cpp)
            target_link_libraries(
                psycles_luisa_volume_stack_tests
                PRIVATE Psycles::luisa)
            target_compile_features(
                psycles_luisa_volume_stack_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_volume_stack_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_volume_stack_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_volume_stack_fallback
                    COMMAND
                        psycles_luisa_volume_stack_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_volume_stack_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_volume_stack_hip
                    COMMAND
                        psycles_luisa_volume_stack_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_volume_stack_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_volume_stack_vk
                    COMMAND
                        psycles_luisa_volume_stack_tests
                        vk)
            endif()

            add_executable(
                psycles_luisa_homogeneous_volume_tests
                tests/test_luisa_homogeneous_volume.cpp)
            target_link_libraries(
                psycles_luisa_homogeneous_volume_tests
                PRIVATE Psycles::luisa)
            target_compile_features(
                psycles_luisa_homogeneous_volume_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_homogeneous_volume_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_homogeneous_volume_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_homogeneous_volume_fallback
                    COMMAND
                        psycles_luisa_homogeneous_volume_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_homogeneous_volume_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_homogeneous_volume_hip
                    COMMAND
                        psycles_luisa_homogeneous_volume_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_homogeneous_volume_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_homogeneous_volume_vk
                    COMMAND
                        psycles_luisa_homogeneous_volume_tests
                        vk)
            endif()

            add_executable(
                psycles_luisa_heterogeneous_volume_tests
                tests/test_luisa_heterogeneous_volume.cpp)
            target_link_libraries(
                psycles_luisa_heterogeneous_volume_tests
                PRIVATE Psycles::luisa)
            target_compile_features(
                psycles_luisa_heterogeneous_volume_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_heterogeneous_volume_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_heterogeneous_volume_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_heterogeneous_volume_fallback
                    COMMAND
                        psycles_luisa_heterogeneous_volume_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_heterogeneous_volume_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_heterogeneous_volume_hip
                    COMMAND
                        psycles_luisa_heterogeneous_volume_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_heterogeneous_volume_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_heterogeneous_volume_vk
                    COMMAND
                        psycles_luisa_heterogeneous_volume_tests
                        vk)
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_heterogeneous_volume_candidate_tests
                SOURCE
                    tests/test_luisa_heterogeneous_volume_candidate.cpp
                TEST_STEM
                    luisa_heterogeneous_volume_candidate
                LIBRARIES Psycles::luisa)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_heterogeneous_volume_segment_tests
                SOURCE
                    tests/test_luisa_heterogeneous_volume_segment.cpp
                TEST_STEM
                    luisa_heterogeneous_volume_segment
                LIBRARIES Psycles::luisa)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_heterogeneous_volume_transmittance_tests
                SOURCE
                    tests/test_luisa_heterogeneous_volume_transmittance.cpp
                TEST_STEM
                    luisa_heterogeneous_volume_transmittance
                LIBRARIES Psycles::luisa)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_heterogeneous_volume_shadow_tests
                SOURCE
                    tests/test_luisa_heterogeneous_volume_shadow.cpp
                TEST_STEM
                    luisa_heterogeneous_volume_shadow
                LIBRARIES Psycles::luisa)

            add_executable(psycles_volume_density_bounds_tests tests/test_volume_density_bounds.cpp)
            target_compile_features(psycles_volume_density_bounds_tests PRIVATE cxx_std_20)
            target_link_libraries(psycles_volume_density_bounds_tests PRIVATE Psycles::contract)
            add_test(NAME psycles.volume_density_bounds COMMAND psycles_volume_density_bounds_tests)

            add_executable(
                psycles_luisa_volume_majorant_tests
                tests/test_luisa_volume_majorant.cpp)
            target_link_libraries(
                psycles_luisa_volume_majorant_tests
                PRIVATE Psycles::luisa)
            target_compile_features(
                psycles_luisa_volume_majorant_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_volume_majorant_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_volume_majorant_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_volume_majorant_fallback
                    COMMAND
                        psycles_luisa_volume_majorant_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_volume_majorant_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_volume_majorant_hip
                    COMMAND
                        psycles_luisa_volume_majorant_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_volume_majorant_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_volume_majorant_vk
                    COMMAND
                        psycles_luisa_volume_majorant_tests
                        vk)
            endif()

            add_executable(
                psycles_luisa_volume_majorant_overlap_tests
                tests/test_luisa_volume_majorant_overlap.cpp)
            target_link_libraries(
                psycles_luisa_volume_majorant_overlap_tests
                PRIVATE Psycles::luisa)
            target_compile_features(
                psycles_luisa_volume_majorant_overlap_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_volume_majorant_overlap_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_volume_majorant_overlap_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_volume_majorant_overlap_fallback
                    COMMAND
                        psycles_luisa_volume_majorant_overlap_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_volume_majorant_overlap_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_volume_majorant_overlap_hip
                    COMMAND
                        psycles_luisa_volume_majorant_overlap_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_volume_majorant_overlap_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_volume_majorant_overlap_vk
                    COMMAND
                        psycles_luisa_volume_majorant_overlap_tests
                        vk)
            endif()

            add_executable(
                psycles_luisa_volume_majorant_prepass_tests
                tests/test_luisa_volume_majorant_prepass.cpp)
            target_link_libraries(
                psycles_luisa_volume_majorant_prepass_tests
                PRIVATE Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_volume_majorant_prepass_tests
                PRIVATE ${PROJECT_SOURCE_DIR}/src/luisa)
            target_compile_features(
                psycles_luisa_volume_majorant_prepass_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_volume_majorant_prepass_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_volume_majorant_prepass_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_volume_majorant_prepass_fallback
                    COMMAND
                        psycles_luisa_volume_majorant_prepass_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_volume_majorant_prepass_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_volume_majorant_prepass_hip
                    COMMAND
                        psycles_luisa_volume_majorant_prepass_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_volume_majorant_prepass_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_volume_majorant_prepass_vk
                    COMMAND
                        psycles_luisa_volume_majorant_prepass_tests
                        vk)
            endif()

            add_executable(
                psycles_luisa_volume_majorant_scene_tests
                tests/test_luisa_volume_majorant_scene.cpp)
            target_link_libraries(
                psycles_luisa_volume_majorant_scene_tests
                PRIVATE Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_volume_majorant_scene_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            target_compile_features(
                psycles_luisa_volume_majorant_scene_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_volume_majorant_scene_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_volume_majorant_scene_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_volume_majorant_scene_fallback
                    COMMAND
                        psycles_luisa_volume_majorant_scene_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_volume_majorant_scene_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_volume_majorant_scene_hip
                    COMMAND
                        psycles_luisa_volume_majorant_scene_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_volume_majorant_scene_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_volume_majorant_scene_vk
                    COMMAND
                        psycles_luisa_volume_majorant_scene_tests
                        vk)
            endif()

            add_executable(
                psycles_luisa_volume_guiding_tests
                tests/test_luisa_volume_guiding.cpp)
            target_link_libraries(
                psycles_luisa_volume_guiding_tests
                PRIVATE Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_volume_guiding_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            target_compile_features(
                psycles_luisa_volume_guiding_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_volume_guiding_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_volume_guiding_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_volume_guiding_fallback
                    COMMAND
                        psycles_luisa_volume_guiding_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_volume_guiding_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_volume_guiding_hip
                    COMMAND
                        psycles_luisa_volume_guiding_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_volume_guiding_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_volume_guiding_vk
                    COMMAND
                        psycles_luisa_volume_guiding_tests
                        vk)
            endif()

            add_executable(
                psycles_luisa_triangle_primitive_tests
                tests/test_luisa_triangle_primitive.cpp)
            target_link_libraries(
                psycles_luisa_triangle_primitive_tests
                PRIVATE Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_triangle_primitive_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            target_compile_features(
                psycles_luisa_triangle_primitive_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_triangle_primitive_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_triangle_primitive_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_triangle_primitive_fallback
                    COMMAND
                        psycles_luisa_triangle_primitive_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_triangle_primitive_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_triangle_primitive_hip
                    COMMAND
                        psycles_luisa_triangle_primitive_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_triangle_primitive_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_triangle_primitive_vk
                    COMMAND
                        psycles_luisa_triangle_primitive_tests
                        vk)
            endif()

            add_executable(
                psycles_luisa_camera_volume_stack_tests
                tests/test_luisa_camera_volume_stack.cpp)
            target_link_libraries(
                psycles_luisa_camera_volume_stack_tests
                PRIVATE Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_camera_volume_stack_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            target_compile_features(
                psycles_luisa_camera_volume_stack_tests
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_camera_volume_stack_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_camera_volume_stack_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_camera_volume_stack_fallback
                    COMMAND
                        psycles_luisa_camera_volume_stack_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_camera_volume_stack_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_camera_volume_stack_hip
                    COMMAND
                        psycles_luisa_camera_volume_stack_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_camera_volume_stack_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_camera_volume_stack_vk
                    COMMAND
                        psycles_luisa_camera_volume_stack_tests
                        vk)
            endif()

            add_executable(
                psycles_luisa_volume_point_tests
                tests/test_luisa_volume_point.cpp)
            target_link_libraries(
                psycles_luisa_volume_point_tests
                PRIVATE Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_volume_point_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            target_compile_features(
                psycles_luisa_volume_point_tests
                PRIVATE cxx_std_20)
            target_compile_definitions(psycles_luisa_volume_point_tests PRIVATE
                PSYCLES_VOLUME_STACK_ORACLE="${PROJECT_SOURCE_DIR}/tests/data/cycles_svm_volume_stack.txt")
            set_target_properties(
                psycles_luisa_volume_point_tests
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(TARGET luisa-compute-backend-fallback)
                add_dependencies(
                    psycles_luisa_volume_point_tests
                    luisa-compute-backend-fallback)
                add_test(
                    NAME psycles.luisa_volume_point_fallback
                    COMMAND
                        psycles_luisa_volume_point_tests
                        fallback)
            endif()
            if(TARGET luisa-compute-backend-hip)
                add_dependencies(
                    psycles_luisa_volume_point_tests
                    luisa-compute-backend-hip)
                add_test(
                    NAME psycles.luisa_volume_point_hip
                    COMMAND
                        psycles_luisa_volume_point_tests
                        hip)
            endif()
            if(TARGET luisa-compute-backend-vk)
                add_dependencies(
                    psycles_luisa_volume_point_tests
                    luisa-compute-backend-vk)
                add_test(
                    NAME psycles.luisa_volume_point_vk
                    COMMAND
                        psycles_luisa_volume_point_tests
                        vk)
            endif()

            add_executable(
                psycles_volume_scene_metadata_tests
                tests/test_volume_scene_metadata.cpp)
            target_link_libraries(
                psycles_volume_scene_metadata_tests
                PRIVATE Psycles::luisa_runtime)
            target_include_directories(
                psycles_volume_scene_metadata_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            target_compile_features(
                psycles_volume_scene_metadata_tests
                PRIVATE cxx_std_20)
            add_test(
                NAME psycles.volume_scene_metadata
                COMMAND
                    psycles_volume_scene_metadata_tests)

            add_executable(
                psycles_generated_coordinates_tests
                tests/test_generated_coordinates.cpp)
            target_link_libraries(
                psycles_generated_coordinates_tests
                PRIVATE Psycles::luisa_runtime)
            target_include_directories(
                psycles_generated_coordinates_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            target_compile_features(
                psycles_generated_coordinates_tests
                PRIVATE cxx_std_20)
            add_test(
                NAME psycles.generated_coordinates
                COMMAND
                    psycles_generated_coordinates_tests)

            if(TARGET luisa-compute-backend-fallback)
                add_executable(
                    psycles_luisa_sobol_fallback_tests
                    tests/test_luisa_sobol_fallback.cpp)
                target_link_libraries(
                    psycles_luisa_sobol_fallback_tests
                    PRIVATE Psycles::luisa)
                target_compile_features(
                    psycles_luisa_sobol_fallback_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_sobol_fallback_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_sobol_fallback_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_sobol_fallback
                    COMMAND psycles_luisa_sobol_fallback_tests)

                add_executable(
                    psycles_luisa_spherical_geometry_tests
                    tests/test_luisa_spherical_geometry.cpp)
                target_link_libraries(
                    psycles_luisa_spherical_geometry_tests
                    PRIVATE Psycles::luisa)
                target_compile_features(
                    psycles_luisa_spherical_geometry_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_spherical_geometry_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_spherical_geometry_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_spherical_geometry_fallback
                    COMMAND
                        psycles_luisa_spherical_geometry_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_spherical_geometry_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_spherical_geometry_hip
                        COMMAND
                            psycles_luisa_spherical_geometry_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_spherical_geometry_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_spherical_geometry_vk
                        COMMAND
                            psycles_luisa_spherical_geometry_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_triangle_light_sampling_tests
                    tests/test_luisa_triangle_light_sampling.cpp)
                target_link_libraries(
                    psycles_luisa_triangle_light_sampling_tests
                    PRIVATE Psycles::luisa)
                target_compile_features(
                    psycles_luisa_triangle_light_sampling_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_triangle_light_sampling_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_triangle_light_sampling_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_triangle_light_sampling_fallback
                    COMMAND
                        psycles_luisa_triangle_light_sampling_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_triangle_light_sampling_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_triangle_light_sampling_hip
                        COMMAND
                            psycles_luisa_triangle_light_sampling_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_triangle_light_sampling_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_triangle_light_sampling_vk
                        COMMAND
                            psycles_luisa_triangle_light_sampling_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_analytic_light_sampling_tests
                    tests/test_luisa_analytic_light_sampling.cpp)
                target_link_libraries(
                    psycles_luisa_analytic_light_sampling_tests
                    PRIVATE Psycles::luisa)
                target_compile_features(
                    psycles_luisa_analytic_light_sampling_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_analytic_light_sampling_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_analytic_light_sampling_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_analytic_light_sampling_fallback
                    COMMAND
                        psycles_luisa_analytic_light_sampling_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_analytic_light_sampling_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_analytic_light_sampling_hip
                        COMMAND
                            psycles_luisa_analytic_light_sampling_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_analytic_light_sampling_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_analytic_light_sampling_vk
                        COMMAND
                            psycles_luisa_analytic_light_sampling_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_area_light_forward_tests
                    tests/test_luisa_area_light_forward.cpp)
                target_link_libraries(
                    psycles_luisa_area_light_forward_tests
                    PRIVATE Psycles::luisa_runtime)
                target_compile_features(
                    psycles_luisa_area_light_forward_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_area_light_forward_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_area_light_forward_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_area_light_forward_fallback
                    COMMAND
                        psycles_luisa_area_light_forward_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_area_light_forward_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_area_light_forward_hip
                        COMMAND
                            psycles_luisa_area_light_forward_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_area_light_forward_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_area_light_forward_vk
                        COMMAND
                            psycles_luisa_area_light_forward_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_emissive_triangle_forward_pdf_tests
                    tests/test_luisa_emissive_triangle_forward_pdf.cpp)
                target_link_libraries(
                    psycles_luisa_emissive_triangle_forward_pdf_tests
                    PRIVATE Psycles::luisa_runtime)
                target_compile_features(
                    psycles_luisa_emissive_triangle_forward_pdf_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_emissive_triangle_forward_pdf_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_emissive_triangle_forward_pdf_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_emissive_triangle_forward_pdf_fallback
                    COMMAND
                        psycles_luisa_emissive_triangle_forward_pdf_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_emissive_triangle_forward_pdf_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_emissive_triangle_forward_pdf_hip
                        COMMAND
                            psycles_luisa_emissive_triangle_forward_pdf_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_emissive_triangle_forward_pdf_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_emissive_triangle_forward_pdf_vk
                        COMMAND
                            psycles_luisa_emissive_triangle_forward_pdf_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_volume_path_tests
                    tests/test_luisa_volume_path.cpp)
                target_link_libraries(
                    psycles_luisa_volume_path_tests
                    PRIVATE Psycles::luisa_runtime)
                target_compile_features(
                    psycles_luisa_volume_path_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_volume_path_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_volume_path_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_volume_path_fallback
                    COMMAND
                        psycles_luisa_volume_path_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_volume_path_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_volume_path_hip
                        COMMAND
                            psycles_luisa_volume_path_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_volume_path_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_volume_path_vk
                        COMMAND
                            psycles_luisa_volume_path_tests
                            vk)
                endif()

                foreach(_backend IN ITEMS hip vk dx)
                    if(TARGET luisa-compute-backend-${_backend})
                        add_dependencies(psycles_luisa_volume_path_tests luisa-compute-backend-${_backend})
                        add_test(
                            NAME psycles.luisa_volume_resume_${_backend}
                            COMMAND psycles_luisa_volume_path_tests ${_backend} volume_resume)
                        set_tests_properties(psycles.luisa_volume_resume_${_backend}
                            PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
                    endif()
                endforeach()

                add_executable(
                    psycles_luisa_volume_shadow_guard_tests
                    tests/test_luisa_volume_shadow_guard.cpp)
                target_link_libraries(
                    psycles_luisa_volume_shadow_guard_tests
                    PRIVATE Psycles::luisa_runtime)
                target_compile_features(
                    psycles_luisa_volume_shadow_guard_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_volume_shadow_guard_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_volume_shadow_guard_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_volume_shadow_guard_fallback
                    COMMAND
                        psycles_luisa_volume_shadow_guard_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_volume_shadow_guard_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_volume_shadow_guard_hip
                        COMMAND
                            psycles_luisa_volume_shadow_guard_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_volume_shadow_guard_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_volume_shadow_guard_vk
                        COMMAND
                            psycles_luisa_volume_shadow_guard_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_volume_triangle_tests
                    tests/test_luisa_volume_triangle.cpp)
                target_include_directories(
                    psycles_luisa_volume_triangle_tests
                    PRIVATE ${PROJECT_SOURCE_DIR}/src/luisa)
                target_link_libraries(
                    psycles_luisa_volume_triangle_tests
                    PRIVATE Psycles::luisa_runtime)
                target_compile_features(
                    psycles_luisa_volume_triangle_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_volume_triangle_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_volume_triangle_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_volume_triangle_fallback
                    COMMAND
                        psycles_luisa_volume_triangle_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_volume_triangle_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_volume_triangle_hip
                        COMMAND
                            psycles_luisa_volume_triangle_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_volume_triangle_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_volume_triangle_vk
                        COMMAND
                            psycles_luisa_volume_triangle_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_volume_environment_tests
                    tests/test_luisa_volume_environment.cpp)
                target_link_libraries(
                    psycles_luisa_volume_environment_tests
                    PRIVATE Psycles::luisa_runtime)
                target_compile_features(
                    psycles_luisa_volume_environment_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_volume_environment_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_volume_environment_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_volume_environment_fallback
                    COMMAND
                        psycles_luisa_volume_environment_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_volume_environment_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_volume_environment_hip
                        COMMAND
                            psycles_luisa_volume_environment_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_volume_environment_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_volume_environment_vk
                        COMMAND
                            psycles_luisa_volume_environment_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_cycles_sample_mapping_tests
                    tests/test_luisa_cycles_sample_mapping.cpp)
                target_link_libraries(
                    psycles_luisa_cycles_sample_mapping_tests
                    PRIVATE Psycles::luisa)
                target_compile_features(
                    psycles_luisa_cycles_sample_mapping_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_cycles_sample_mapping_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_cycles_sample_mapping_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_cycles_sample_mapping_fallback
                    COMMAND
                        psycles_luisa_cycles_sample_mapping_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_cycles_sample_mapping_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_cycles_sample_mapping_hip
                        COMMAND
                            psycles_luisa_cycles_sample_mapping_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_cycles_sample_mapping_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_cycles_sample_mapping_vk
                        COMMAND
                            psycles_luisa_cycles_sample_mapping_tests
                            vk)
                endif()

                include(cmake/PsyclesCurveTests.cmake)

                add_executable(
                    psycles_luisa_cycles_path_state_tests
                    tests/test_luisa_cycles_path_state.cpp)
                target_link_libraries(
                    psycles_luisa_cycles_path_state_tests
                    PRIVATE Psycles::luisa)
                target_compile_features(
                    psycles_luisa_cycles_path_state_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_cycles_path_state_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_cycles_path_state_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_cycles_path_state_fallback
                    COMMAND
                        psycles_luisa_cycles_path_state_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_cycles_path_state_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_cycles_path_state_hip
                        COMMAND
                            psycles_luisa_cycles_path_state_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_cycles_path_state_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_cycles_path_state_vk
                        COMMAND
                            psycles_luisa_cycles_path_state_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_camera_sampling_tests
                    tests/test_luisa_camera_sampling.cpp)
                target_link_libraries(
                    psycles_luisa_camera_sampling_tests
                    PRIVATE Psycles::luisa)
                target_compile_features(
                    psycles_luisa_camera_sampling_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_camera_sampling_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_camera_sampling_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_camera_sampling_fallback
                    COMMAND
                        psycles_luisa_camera_sampling_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_camera_sampling_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_camera_sampling_hip
                        COMMAND
                            psycles_luisa_camera_sampling_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_camera_sampling_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_camera_sampling_vk
                        COMMAND
                            psycles_luisa_camera_sampling_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_background_sampling_tests
                    tests/test_luisa_background_sampling.cpp)
                target_link_libraries(
                    psycles_luisa_background_sampling_tests
                    PRIVATE Psycles::luisa_runtime)
                target_compile_features(
                    psycles_luisa_background_sampling_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_background_sampling_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_background_sampling_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_background_sampling_fallback
                    COMMAND
                        psycles_luisa_background_sampling_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_background_sampling_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_background_sampling_hip
                        COMMAND
                            psycles_luisa_background_sampling_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_background_sampling_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_background_sampling_vk
                        COMMAND
                            psycles_luisa_background_sampling_tests
                            vk)
                endif()

                add_executable(
                    psycles_luisa_surface_ray_tests
                    tests/test_luisa_surface_ray.cpp)
                target_link_libraries(
                    psycles_luisa_surface_ray_tests
                    PRIVATE Psycles::luisa)
                target_compile_features(
                    psycles_luisa_surface_ray_tests
                    PRIVATE cxx_std_20)
                add_dependencies(
                    psycles_luisa_surface_ray_tests
                    luisa-compute-backend-fallback)
                set_target_properties(
                    psycles_luisa_surface_ray_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.luisa_surface_ray_fallback
                    COMMAND
                        psycles_luisa_surface_ray_tests
                        fallback)
                if(TARGET luisa-compute-backend-hip)
                    add_dependencies(
                        psycles_luisa_surface_ray_tests
                        luisa-compute-backend-hip)
                    add_test(
                        NAME psycles.luisa_surface_ray_hip
                        COMMAND
                            psycles_luisa_surface_ray_tests
                            hip)
                endif()
                if(TARGET luisa-compute-backend-vk)
                    add_dependencies(
                        psycles_luisa_surface_ray_tests
                        luisa-compute-backend-vk)
                    add_test(
                        NAME psycles.luisa_surface_ray_vk
                        COMMAND
                            psycles_luisa_surface_ray_tests
                            vk)
                endif()
            endif()

            # These fixtures register independently for every enabled Luisa
            # backend. Keep them outside the fallback-only block so a native
            # Metal/HIP/Vulkan build does not silently lose surface coverage.
            include(cmake/PsyclesSurfaceBackendTests.cmake)
            include(cmake/PsyclesBlenderImportTests.cmake)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_pointiness_scene_tests
                SOURCE
                    tests/test_luisa_pointiness_scene.cpp
                TEST_STEM
                    luisa_pointiness_scene
                LIBRARIES Psycles::luisa_runtime)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_displacement_scene_tests
                SOURCE
                    tests/test_luisa_displacement_scene.cpp
                TEST_STEM
                    luisa_displacement_scene
                LIBRARIES Psycles::luisa_runtime)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_surface_nee_normal_tests
                SOURCE
                    tests/test_luisa_surface_nee_normal.cpp
                TEST_STEM
                    luisa_surface_nee_normal
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_surface_nee_normal_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_surface_nee_normal_${_backend})
                    set_tests_properties(
                        psycles.luisa_surface_nee_normal_${_backend}
                        PROPERTIES TIMEOUT 180)
                endif()
            endforeach()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_curve_path_tests
                SOURCE
                    tests/test_luisa_curve_path.cpp
                TEST_STEM
                    luisa_curve_path
                LIBRARIES Psycles::luisa_runtime)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_cycles_svm_osl_tests
                SOURCE
                    tests/test_luisa_cycles_svm_osl.cpp
                TEST_STEM
                    luisa_cycles_svm_osl
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_cycles_svm_osl_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_cycles_svm_osl_${_backend})
                    set_tests_properties(
                        psycles.luisa_cycles_svm_osl_${_backend}
                        PROPERTIES TIMEOUT 180)
                endif()
            endforeach()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_caustics_mnee_tests
                SOURCE
                    tests/test_luisa_caustics_mnee.cpp
                TEST_STEM
                    luisa_caustics_mnee
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_caustics_mnee_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_caustics_mnee_${_backend})
                    set_tests_properties(
                        psycles.luisa_caustics_mnee_${_backend}
                        PROPERTIES TIMEOUT 180)
                endif()
            endforeach()
            # The DX backend re-JITs the whole staged coroutine from HLSL for
            # every session, which is several times slower than the
            # SPIR-V/CUDA code generators on the same scene; the 180 s gate is
            # sized for those backends.
            if(TEST psycles.luisa_caustics_mnee_dx)
                set_tests_properties(
                    psycles.luisa_caustics_mnee_dx
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_caustics_mnee_vk)
                set_tests_properties(
                    psycles.luisa_caustics_mnee_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_caustics_sms_tests
                SOURCE
                    tests/test_luisa_caustics_sms.cpp
                TEST_STEM
                    luisa_caustics_sms
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_caustics_sms_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_caustics_sms_${_backend})
                    set_tests_properties(
                        psycles.luisa_caustics_sms_${_backend}
                        PROPERTIES TIMEOUT 240)
                endif()
            endforeach()
            if(TEST psycles.luisa_caustics_sms_simd)
                set_tests_properties(
                    psycles.luisa_caustics_sms_simd
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_caustics_sms_dx)
                set_tests_properties(
                    psycles.luisa_caustics_sms_dx
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_caustics_sms_vk)
                set_tests_properties(
                    psycles.luisa_caustics_sms_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_spectral_volume_sss_tests
                SOURCE
                    tests/test_luisa_spectral_volume_sss.cpp
                TEST_STEM
                    luisa_spectral_volume_sss
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_spectral_volume_sss_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_spectral_volume_sss_${_backend})
                    set_tests_properties(
                        psycles.luisa_spectral_volume_sss_${_backend}
                        PROPERTIES TIMEOUT 240)
                endif()
            endforeach()
            if(TEST psycles.luisa_spectral_volume_sss_simd)
                set_tests_properties(
                    psycles.luisa_spectral_volume_sss_simd
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_spectral_volume_sss_dx)
                set_tests_properties(
                    psycles.luisa_spectral_volume_sss_dx
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_spectral_volume_sss_vk)
                set_tests_properties(
                    psycles.luisa_spectral_volume_sss_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_spectral_caustics_kitchen_sink_tests
                SOURCE
                    tests/test_luisa_spectral_caustics_kitchen_sink.cpp
                TEST_STEM
                    luisa_spectral_caustics_kitchen_sink
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_spectral_caustics_kitchen_sink_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_spectral_caustics_kitchen_sink_${_backend})
                    set_tests_properties(
                        psycles.luisa_spectral_caustics_kitchen_sink_${_backend}
                        PROPERTIES TIMEOUT 240)
                endif()
            endforeach()
            if(TEST psycles.luisa_spectral_caustics_kitchen_sink_simd)
                set_tests_properties(
                    psycles.luisa_spectral_caustics_kitchen_sink_simd
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_spectral_caustics_kitchen_sink_dx)
                set_tests_properties(
                    psycles.luisa_spectral_caustics_kitchen_sink_dx
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_spectral_caustics_kitchen_sink_vk)
                set_tests_properties(
                    psycles.luisa_spectral_caustics_kitchen_sink_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_spectral_xyz3_tests
                SOURCE
                    tests/test_luisa_spectral_xyz3.cpp
                TEST_STEM
                    luisa_spectral_xyz3
                LIBRARIES Psycles::luisa_runtime)
            if(TEST psycles.luisa_spectral_xyz3_fallback)
                add_test(NAME psycles.xyz3_detectors_fallback
                         COMMAND psycles_luisa_spectral_xyz3_tests fallback --detectors-only)
            endif()
            target_include_directories(
                psycles_luisa_spectral_xyz3_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_spectral_xyz3_${_backend})
                    set_tests_properties(
                        psycles.luisa_spectral_xyz3_${_backend}
                        PROPERTIES TIMEOUT 240)
                endif()
            endforeach()
            if(TEST psycles.luisa_spectral_xyz3_dx)
                set_tests_properties(
                    psycles.luisa_spectral_xyz3_dx
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_spectral_xyz3_vk)
                set_tests_properties(
                    psycles.luisa_spectral_xyz3_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_spectrum_plugins_tests
                SOURCE
                    tests/test_luisa_spectrum_plugins.cpp
                TEST_STEM
                    luisa_spectrum_plugins
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_spectrum_plugins_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_spectrum_plugins_${_backend})
                    set_tests_properties(
                        psycles.luisa_spectrum_plugins_${_backend}
                        PROPERTIES TIMEOUT 240)
                endif()
            endforeach()
            if(TEST psycles.luisa_spectrum_plugins_dx)
                set_tests_properties(
                    psycles.luisa_spectrum_plugins_dx
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_spectrum_plugins_vk)
                set_tests_properties(
                    psycles.luisa_spectrum_plugins_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_sampler_plugins_tests
                SOURCE
                    tests/test_luisa_sampler_plugins.cpp
                TEST_STEM
                    luisa_sampler_plugins
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_sampler_plugins_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_sampler_plugins_${_backend})
                    set_tests_properties(
                        psycles.luisa_sampler_plugins_${_backend}
                        PROPERTIES TIMEOUT 240)
                endif()
            endforeach()
            if(TEST psycles.luisa_sampler_plugins_dx)
                set_tests_properties(
                    psycles.luisa_sampler_plugins_dx
                    PROPERTIES TIMEOUT 900)
            endif()
            if(TEST psycles.luisa_sampler_plugins_vk)
                set_tests_properties(
                    psycles.luisa_sampler_plugins_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_integrator_plugins_tests
                SOURCE
                    tests/test_luisa_integrator_plugins.cpp
                TEST_STEM
                    luisa_integrator_plugins
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_integrator_plugins_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_integrator_plugins_${_backend})
                    set_tests_properties(
                        psycles.luisa_integrator_plugins_${_backend}
                        PROPERTIES TIMEOUT 240)
                endif()
            endforeach()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_bidir_mlt_tests
                SOURCE
                    tests/test_luisa_bidir_mlt.cpp
                TEST_STEM
                    luisa_bidir_mlt
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_bidir_mlt_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_bidir_mlt_${_backend})
                    set_tests_properties(
                        psycles.luisa_bidir_mlt_${_backend}
                        PROPERTIES TIMEOUT 300)
                endif()
            endforeach()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_gdpt_tests
                SOURCE
                    tests/test_luisa_gdpt.cpp
                TEST_STEM
                    luisa_gdpt
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_gdpt_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_gdpt_${_backend})
                    set_tests_properties(
                        psycles.luisa_gdpt_${_backend}
                        PROPERTIES TIMEOUT 300)
                endif()
            endforeach()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_restir_pt_tests
                SOURCE
                    tests/test_luisa_restir_pt.cpp
                TEST_STEM
                    luisa_restir_pt
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_restir_pt_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_restir_pt_${_backend})
                    set_tests_properties(
                        psycles.luisa_restir_pt_${_backend}
                        PROPERTIES TIMEOUT 300)
                endif()
            endforeach()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_nrc_tests
                SOURCE
                    tests/test_luisa_nrc.cpp
                TEST_STEM
                    luisa_nrc
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_nrc_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_nrc_${_backend})
                    set_tests_properties(
                        psycles.luisa_nrc_${_backend}
                        PROPERTIES TIMEOUT 300)
                endif()
            endforeach()
            foreach(_slow IN ITEMS dx simd)
                if(TEST psycles.luisa_integrator_plugins_${_slow})
                    set_tests_properties(
                        psycles.luisa_integrator_plugins_${_slow}
                        PROPERTIES TIMEOUT 900)
                endif()
            endforeach()
            if(TEST psycles.luisa_integrator_plugins_vk)
                set_tests_properties(
                    psycles.luisa_integrator_plugins_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_scheduler_tiling_tests
                SOURCE
                    tests/test_luisa_scheduler_tiling.cpp
                TEST_STEM
                    luisa_scheduler_tiling
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_scheduler_tiling_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_scheduler_tiling_${_backend})
                    set_tests_properties(
                        psycles.luisa_scheduler_tiling_${_backend}
                        PROPERTIES TIMEOUT 240)
                endif()
            endforeach()
            foreach(_slow IN ITEMS dx simd)
                if(TEST psycles.luisa_scheduler_tiling_${_slow})
                    set_tests_properties(
                        psycles.luisa_scheduler_tiling_${_slow}
                        PROPERTIES TIMEOUT 900)
                endif()
            endforeach()
            if(TEST psycles.luisa_scheduler_tiling_vk)
                set_tests_properties(
                    psycles.luisa_scheduler_tiling_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            include(cmake/PsyclesLuisaVtTests.cmake)

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_luisa_ooc_accel_cache_tests
                SOURCE
                    tests/test_luisa_ooc_accel_cache.cpp
                TEST_STEM
                    luisa_ooc_accel_cache
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_luisa_ooc_accel_cache_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TEST psycles.luisa_ooc_accel_cache_${_backend})
                    set_tests_properties(
                        psycles.luisa_ooc_accel_cache_${_backend}
                        PROPERTIES TIMEOUT 300)
                endif()
            endforeach()
            foreach(_slow IN ITEMS dx simd)
                if(TEST psycles.luisa_ooc_accel_cache_${_slow})
                    set_tests_properties(
                        psycles.luisa_ooc_accel_cache_${_slow}
                        PROPERTIES TIMEOUT 900)
                endif()
            endforeach()
            if(TEST psycles.luisa_ooc_accel_cache_vk)
                set_tests_properties(
                    psycles.luisa_ooc_accel_cache_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            psycles_add_luisa_backend_test(
                TARGET
                    psycles_vram_residency_planner_tests
                SOURCE
                    tests/test_luisa_vram_residency_planner.cpp
                TEST_STEM
                    vram_residency_planner
                LIBRARIES Psycles::luisa_runtime)
            target_include_directories(
                psycles_vram_residency_planner_tests
                PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
            if(TEST psycles.vram_residency_planner_vk)
                set_tests_properties(
                    psycles.vram_residency_planner_vk
                    PROPERTIES ENVIRONMENT
                        "LUISA_VULKAN_USE_XIR=1;LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1;LUISA_VULKAN_DISABLE_DXC=1")
            endif()

            add_executable(
                psycles_sample_dispatch_partition_tests
                tests/test_sample_dispatch_partition.cpp)
            target_compile_features(
                psycles_sample_dispatch_partition_tests
                PRIVATE cxx_std_20)
            add_test(
                NAME psycles.sample_dispatch_partition
                COMMAND psycles_sample_dispatch_partition_tests)

            add_executable(
                psycles_persistent_mesh_budget_tests
                tests/test_persistent_mesh_budget.cpp)
            target_compile_features(psycles_persistent_mesh_budget_tests PRIVATE cxx_std_20)
            target_include_directories(
                psycles_persistent_mesh_budget_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
            add_test(
                NAME psycles.persistent_mesh_budget
                COMMAND psycles_persistent_mesh_budget_tests)

            add_executable(
                psycles_cycles_integrator_limits_tests
                tests/test_cycles_integrator_limits.cpp)
            target_compile_features(
                psycles_cycles_integrator_limits_tests
                PRIVATE cxx_std_20)
            add_test(
                NAME psycles.cycles_integrator_limits
                COMMAND psycles_cycles_integrator_limits_tests)

            add_executable(
                psycles_cycles_filter_glossy_tests
                tests/test_cycles_filter_glossy.cpp)
            target_compile_features(
                psycles_cycles_filter_glossy_tests
                PRIVATE cxx_std_20)
            add_test(
                NAME psycles.cycles_filter_glossy
                COMMAND psycles_cycles_filter_glossy_tests)

            add_executable(
                psycles_cycles_shader_identity_tests
                tests/test_cycles_shader_identity.cpp
                src/luisa/path_tracer_displacement_plan.cpp
                src/luisa/path_tracer_scene_geometry.cpp)
            target_link_libraries(
                psycles_cycles_shader_identity_tests
                PRIVATE Psycles::core)
            target_compile_features(
                psycles_cycles_shader_identity_tests
                PRIVATE cxx_std_20)
            add_test(
                NAME psycles.cycles_shader_identity
                COMMAND psycles_cycles_shader_identity_tests)

            add_executable(
                psycles_cycles_instance_support_tests
                tests/test_cycles_instance_support.cpp)
            target_link_libraries(
                psycles_cycles_instance_support_tests
                PRIVATE Psycles::luisa_runtime)
            target_compile_features(
                psycles_cycles_instance_support_tests
                PRIVATE cxx_std_20)
            add_test(
                NAME psycles.cycles_instance_support
                COMMAND psycles_cycles_instance_support_tests)

            add_executable(
                psycles_cycles_tangent_space_tests
                tests/test_cycles_tangent_space.cpp)
            target_link_libraries(
                psycles_cycles_tangent_space_tests
                PRIVATE Psycles::luisa_runtime)
            target_compile_features(
                psycles_cycles_tangent_space_tests
                PRIVATE cxx_std_20)
            add_test(
                NAME psycles.cycles_tangent_space
                COMMAND psycles_cycles_tangent_space_tests)

            add_executable(
                psycles_cycles_svm_attribute_residency_tests
                tests/test_cycles_svm_attribute_residency.cpp)
            target_link_libraries(psycles_cycles_svm_attribute_residency_tests
                PRIVATE Psycles::luisa_runtime)
            add_test(NAME psycles.cycles_svm_attribute_residency
                COMMAND psycles_cycles_svm_attribute_residency_tests)
        endif()

        if(PSYCLES_BUILD_EXAMPLES)
            add_executable(
                psycles_luisa_render_demo
                examples/render_luisa_demo.cpp)
            target_link_libraries(
                psycles_luisa_render_demo
                PRIVATE
                    Psycles::luisa_runtime)
            target_compile_features(
                psycles_luisa_render_demo
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_luisa_render_demo
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")

            add_executable(
                psycles_render_blender_scene
                examples/render_blender_scene.cpp)
            target_link_libraries(
                psycles_render_blender_scene
                PRIVATE
                    Psycles::luisa_runtime)
            target_compile_features(
                psycles_render_blender_scene
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_render_blender_scene
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(MSVC)
                target_link_options(
                    psycles_render_blender_scene
                    PRIVATE
                        /STACK:8388608)
            endif()
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TARGET luisa-compute-backend-${_backend})
                    add_dependencies(
                        psycles_luisa_render_demo
                        luisa-compute-backend-${_backend})
                    add_dependencies(
                        psycles_render_blender_scene
                        luisa-compute-backend-${_backend})
                endif()
            endforeach()

            add_executable(psycles_render_pbrt_scene examples/render_pbrt_scene.cpp)
            target_compile_definitions(psycles_render_pbrt_scene PRIVATE PSYCLES_PBRT_RENDER=1)
            target_link_libraries(psycles_render_pbrt_scene PRIVATE
                Psycles::luisa_runtime Psycles::frontend_pbrt)
            set_target_properties(psycles_render_pbrt_scene PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
            if(TARGET OpenImageIO::OpenImageIO)
                target_link_libraries(psycles_render_pbrt_scene PRIVATE OpenImageIO::OpenImageIO)
                if(PSYCLES_BUILD_TESTS AND TARGET luisa-compute-backend-fallback)
                    find_package(Python3 COMPONENTS Interpreter QUIET)
                    if(Python3_Interpreter_FOUND)
                        add_test(NAME psycles.pbrt_material_runtime_fallback
                            COMMAND "${Python3_EXECUTABLE}" -B
                                "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/check_pbrt_material_runtime.py"
                                "$<TARGET_FILE:psycles_render_pbrt_scene>")
                        set_tests_properties(psycles.pbrt_material_runtime_fallback PROPERTIES
                            ENVIRONMENT "LUISA_FALLBACK_THREADS=1")
                    endif()
                endif()
            endif()
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TARGET luisa-compute-backend-${_backend})
                    add_dependencies(psycles_render_pbrt_scene luisa-compute-backend-${_backend})
                endif()
            endforeach()

            add_executable(psycles_render_sms_scene examples/render_sms_scene.cpp)
            target_link_libraries(psycles_render_sms_scene PRIVATE
                Psycles::luisa_runtime Psycles::frontend_sms)
            set_target_properties(psycles_render_sms_scene PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
            if(TARGET OpenImageIO::OpenImageIO)
                target_link_libraries(psycles_render_sms_scene PRIVATE OpenImageIO::OpenImageIO)
            endif()
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TARGET luisa-compute-backend-${_backend})
                    add_dependencies(psycles_render_sms_scene luisa-compute-backend-${_backend})
                endif()
            endforeach()
            if(TARGET Psycles::frontend_usd)
                add_executable(
                    psycles_render_usd_scene
                    examples/render_usd_scene.cpp)
                if(_psycles_usd_has_bfr)
                    target_compile_definitions(psycles_render_usd_scene PRIVATE PSYCLES_USD_WITH_OPENSUBDIV=1)
                endif()
                target_link_libraries(
                    psycles_render_usd_scene
                    PRIVATE
                        Psycles::luisa_runtime
                        Psycles::frontend_usd)
                if(TARGET OpenImageIO::OpenImageIO)
                    target_compile_definitions(
                        psycles_render_usd_scene
                        PRIVATE PSYCLES_USD_HAS_OIIO=1)
                    target_link_libraries(
                        psycles_render_usd_scene
                        PRIVATE OpenImageIO::OpenImageIO)
                endif()
                if(WIN32)
                    target_link_libraries(
                        psycles_render_usd_scene
                        PRIVATE dxgi psapi)
                endif()
                target_compile_features(
                    psycles_render_usd_scene
                    PRIVATE cxx_std_20)
                set_target_properties(
                    psycles_render_usd_scene
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY
                            "${CMAKE_BINARY_DIR}/bin")
                if(MSVC)
                    target_link_options(
                        psycles_render_usd_scene
                        PRIVATE
                            /STACK:8388608)
                endif()
                foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                    if(TARGET luisa-compute-backend-${_backend})
                        add_dependencies(
                            psycles_render_usd_scene
                            luisa-compute-backend-${_backend})
                    endif()
                endforeach()
            endif()

            add_executable(
                psycles_probe_nishita
                examples/probe_nishita.cpp)
            target_link_libraries(
                psycles_probe_nishita
                PRIVATE
                    Psycles::luisa_runtime)
            target_compile_features(
                psycles_probe_nishita
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_probe_nishita
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")

            add_executable(
                psycles_render_core_minimal
                examples/render_core_minimal.cpp)
            target_link_libraries(
                psycles_render_core_minimal
                PRIVATE
                    Psycles::engine)
            target_compile_features(
                psycles_render_core_minimal
                PRIVATE cxx_std_20)
            set_target_properties(
                psycles_render_core_minimal
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY
                        "${CMAKE_BINARY_DIR}/bin")
            if(MSVC)
                target_link_options(
                    psycles_render_core_minimal
                    PRIVATE
                        /STACK:8388608)
            endif()
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TARGET luisa-compute-backend-${_backend})
                    add_dependencies(
                        psycles_render_core_minimal
                        luisa-compute-backend-${_backend})
                endif()
            endforeach()
        endif()

        if(PSYCLES_BUILD_BLENDER_PLUGIN)
            add_library(psycles_blender SHARED
                src/blender_bridge/psycles_blender_capi.cpp
                src/blender_bridge/psycles_blender_viewport.cpp)
            add_library(Psycles::blender ALIAS psycles_blender)
            target_compile_definitions(psycles_blender
                PRIVATE PSYCLES_BLENDER_BUILD=1)
            target_include_directories(psycles_blender
                PUBLIC
                    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                    $<INSTALL_INTERFACE:include>)
            target_link_libraries(psycles_blender
                PRIVATE
                    Psycles::engine
                    Psycles::frontend_blender)
            target_compile_features(psycles_blender
                PUBLIC cxx_std_20)
            set_target_properties(
                psycles_blender
                PROPERTIES
                    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
                    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
            if(MSVC)
                target_compile_options(psycles_blender PRIVATE /W4 /permissive-)
            else()
                target_compile_options(psycles_blender PRIVATE
                    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
            endif()
            foreach(_backend IN ITEMS fallback simd metal metal4 hip vk dx cuda)
                if(TARGET luisa-compute-backend-${_backend})
                    add_dependencies(
                        psycles_blender
                        luisa-compute-backend-${_backend})
                endif()
            endforeach()

            if(PSYCLES_BUILD_TESTS)
                add_executable(psycles_blender_capi_tests
                    tests/test_blender_capi.cpp)
                target_include_directories(psycles_blender_capi_tests
                    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
                target_link_libraries(psycles_blender_capi_tests
                    PRIVATE Psycles::blender)
                target_compile_features(psycles_blender_capi_tests
                    PRIVATE cxx_std_20)
                set_target_properties(
                    psycles_blender_capi_tests
                    PROPERTIES
                        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
                add_test(
                    NAME psycles.blender_capi
                    COMMAND psycles_blender_capi_tests)
            endif()
        endif()
    else()
        message(STATUS
            "LuisaCompute target luisa::compute is unavailable; "
            "building contract core only")
    endif()
endif()

include(cmake/PsyclesCoreTests.cmake)
