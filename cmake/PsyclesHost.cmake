# Host-only objects share a public header root. The layer test checks which
# subtrees each component can include. Keep the legacy archive for consumers.
add_library(psycles_host_headers INTERFACE)
target_include_directories(psycles_host_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(psycles_host_headers INTERFACE cxx_std_20)

add_subdirectory(src/core)

add_library(psycles_contract_objects OBJECT
    src/scene/dynamic_sockets.cpp
    src/scene/pointiness.cpp
    src/scene/scene.cpp
    src/scene/shader_graph.cpp)
target_link_libraries(psycles_contract_objects PRIVATE psycles_host_headers)

# Portable renderer code remains usable by host importers and tools with
# Luisa, USD, Blender and the device-side plugin factories disabled.
add_library(psycles_host_sensors OBJECT
    src/render/sensors/pixel_filter.cpp
    src/render/sensors/projection.cpp)
add_library(Psycles::host_sensors ALIAS psycles_host_sensors)
target_link_libraries(psycles_host_sensors PUBLIC psycles_host_headers INTERFACE Psycles::host_core)

add_library(psycles_host_lenses OBJECT
    src/render/lenses/calibration.cpp
    src/render/lenses/compile.cpp
    src/render/lenses/fit.cpp
    src/render/lenses/paths.cpp
    src/render/lenses/prescription.cpp
    src/render/lenses/trace.cpp
    src/render/lenses/transfer.cpp)
add_library(Psycles::host_lenses ALIAS psycles_host_lenses)
target_link_libraries(psycles_host_lenses PUBLIC psycles_host_headers)

add_library(psycles_lens_io OBJECT
    src/io/lens_prescription.cpp
    src/io/optical_prescription.cpp)
target_link_libraries(psycles_lens_io PRIVATE Psycles::host_lenses)

add_library(psycles_host_lights OBJECT
    src/render/world/lights/background_distribution.cpp
    src/render/world/lights/distribution.cpp
    src/render/world/lights/tree.cpp)
add_library(Psycles::host_lights ALIAS psycles_host_lights)
target_link_libraries(psycles_host_lights PUBLIC psycles_host_headers)

add_library(psycles_host_samplers OBJECT src/render/samplers/sobol_table.cpp)
add_library(Psycles::host_samplers ALIAS psycles_host_samplers)
target_link_libraries(psycles_host_samplers PUBLIC psycles_host_headers)

add_library(psycles_compiler_objects OBJECT
    src/compiler/graph/core_nodes.cpp
    src/compiler/graph/hash.cpp
    src/compiler/graph/ies.cpp
    src/compiler/svm/nodes/attribute_nodes.cpp
    src/compiler/svm/attribute_request.cpp
    src/compiler/svm/bytecode.cpp
    src/compiler/svm/nodes/camera_nodes.cpp
    src/compiler/svm/closure_options.cpp
    src/compiler/svm/nodes/closure_nodes.cpp
    src/compiler/svm/nodes/convert_nodes.cpp
    src/compiler/svm/blender_values.cpp
    src/compiler/graph/constant_fold.cpp
    src/compiler/graph/fold_color.cpp
    src/compiler/svm/compiler.cpp
    src/compiler/svm/ir.cpp
    src/compiler/svm/scene.cpp
    src/compiler/svm/nodes/fresnel_nodes.cpp
    src/compiler/svm/nodes/geometry_nodes.cpp
    src/compiler/svm/geometry_scene.cpp
    src/compiler/svm/projected_names.cpp
    src/compiler/graph/graph.cpp
    src/compiler/graph/graph_derivatives.cpp
    src/compiler/svm/nodes/image_nodes.cpp
    src/compiler/svm/nodes/info_nodes.cpp
    src/compiler/svm/nodes/ies_nodes.cpp
    src/compiler/svm/nodes/light_path_nodes.cpp
    src/compiler/svm/nodes/light_falloff_nodes.cpp
    src/compiler/svm/nodes/mapping_nodes.cpp
    src/compiler/svm/nodes/noise_nodes.cpp
    src/compiler/svm/nodes/normal_nodes.cpp
    src/compiler/svm/nodes/osl.cpp
    src/compiler/svm/nodes.cpp
    src/compiler/graph/osl/analysis.cpp
    src/compiler/graph/osl/node.cpp
    src/compiler/graph/osl/script.cpp
    src/compiler/svm/object_scene.cpp
    src/compiler/svm/nodes/procedural_texture_nodes.cpp
    src/compiler/svm/nodes/ramp_nodes.cpp
    src/compiler/svm/nodes/sky_nodes.cpp
    src/compiler/svm/nodes/range_nodes.cpp
    src/compiler/svm/nodes/spectral_nodes.cpp
    src/compiler/svm/nodes/texture_coordinate_nodes.cpp
    src/compiler/svm/nodes/value_nodes.cpp
    src/compiler/svm/nodes/vector_nodes.cpp
    src/compiler/svm/nodes/volume_nodes.cpp
    src/compiler/svm/nishita.cpp
    src/compiler/graph/closure_budget.cpp
    src/compiler/graph/closures.cpp
    src/compiler/graph/emitter_builder.cpp
    src/compiler/graph/shader_frontend.cpp
    src/compiler/graph/shader_program.cpp
    src/compiler/graph/signal.cpp
    src/compiler/graph/surface_builder.cpp
    src/compiler/graph/surfaces/dielectric.cpp
    src/compiler/graph/surfaces/diffuse.cpp
    src/compiler/graph/surfaces/interfaces.cpp
    src/compiler/graph/surfaces/layered_dielectric.cpp
    src/compiler/graph/surfaces/layers.cpp
    src/compiler/graph/surfaces/normal.cpp
    src/compiler/graph/surfaces/principled.cpp
    src/compiler/graph/texture_builder.cpp
    src/compiler/graph/values.cpp
    src/compiler/graph/volume_builder.cpp
    src/compiler/graph/volumes/interior.cpp
    third_party/sky_hosek/sky_hosek.cpp
    third_party/sky_nishita/sky_single_scattering.cpp
    third_party/sky_nishita/sky_multiple_scattering.cpp)
target_link_libraries(psycles_compiler_objects PRIVATE psycles_host_headers)

add_library(psycles_io_objects OBJECT
    src/io/image.cpp
    src/io/post_process.cpp
    src/io/progressive_pixel_probe.cpp
    src/io/linear_light.cpp
    src/io/illuminant_lut.cpp)
target_link_libraries(psycles_io_objects PRIVATE psycles_host_headers)

# Real leaf archives allow linking without the frontend aggregate. The legacy
# contract library keeps all objects (including the compiler) for ABI users.
add_library(psycles_scene STATIC $<TARGET_OBJECTS:psycles_contract_objects>)
add_library(Psycles::scene ALIAS psycles_scene)
target_link_libraries(psycles_scene PUBLIC psycles_host_headers)

add_library(psycles_compiler STATIC $<TARGET_OBJECTS:psycles_compiler_objects>)
add_library(Psycles::compiler ALIAS psycles_compiler)
target_link_libraries(psycles_compiler PUBLIC Psycles::scene PRIVATE Psycles::host_core psycles_io_objects)

add_library(psycles_contract
    $<TARGET_OBJECTS:psycles_core_objects>
    $<TARGET_OBJECTS:psycles_contract_objects>
    $<TARGET_OBJECTS:psycles_host_sensors>
    $<TARGET_OBJECTS:psycles_host_lenses>
    $<TARGET_OBJECTS:psycles_lens_io>
    $<TARGET_OBJECTS:psycles_host_lights>
    $<TARGET_OBJECTS:psycles_host_samplers>
    $<TARGET_OBJECTS:psycles_compiler_objects>
    $<TARGET_OBJECTS:psycles_io_objects>)
target_link_libraries(psycles_contract PUBLIC psycles_host_headers)
target_include_directories(psycles_compiler_objects PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sky_hosek
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sky_nishita)

foreach(_host_target IN ITEMS psycles_core_objects psycles_contract psycles_contract_objects
        psycles_host_sensors psycles_host_lenses psycles_lens_io
        psycles_host_lights psycles_host_samplers psycles_compiler_objects psycles_io_objects)
    if(BUILD_SHARED_LIBS)
        set_property(TARGET ${_host_target} PROPERTY POSITION_INDEPENDENT_CODE ON)
    endif()
    if(MSVC)
        target_compile_options(${_host_target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${_host_target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
endforeach()

if(PSYCLES_BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_custom_target(psycles_lint
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/lint.py"
                --build "${CMAKE_BINARY_DIR}" "--config=$<CONFIG>"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            VERBATIM)
        add_test(NAME psycles.lint
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/lint.py"
                --source-only)
        add_test(NAME psycles.lint_rules
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lint.py")
        add_test(NAME psycles_host_layers
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_host_layers.py")
        add_test(NAME psycles.runtime_layout
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_layout.py")
    endif()

    add_executable(psycles_core_math_tests tests/test_core_math.cpp)
    target_link_libraries(psycles_core_math_tests PRIVATE Psycles::host_core)
    add_test(NAME psycles.core_math COMMAND psycles_core_math_tests)

    add_executable(psycles_fold_math_tests tests/test_fold_math.cpp)
    target_link_libraries(psycles_fold_math_tests PRIVATE Psycles::compiler)
    add_test(NAME psycles.fold_math COMMAND psycles_fold_math_tests)

    add_executable(psycles_scene_link_tests tests/test_scene_link.cpp)
    target_link_libraries(psycles_scene_link_tests PRIVATE Psycles::scene)
    add_test(NAME psycles.scene_link COMMAND psycles_scene_link_tests)

    add_executable(psycles_path_scheduler_tests tests/test_path_scheduler.cpp)
    target_link_libraries(psycles_path_scheduler_tests PRIVATE psycles_host_headers)
    add_test(NAME psycles.path_scheduler COMMAND psycles_path_scheduler_tests)

    add_executable(psycles_path_shift_tests tests/test_path_shift.cpp)
    target_compile_features(psycles_path_shift_tests PRIVATE cxx_std_20)
    add_test(NAME psycles.path_shift COMMAND psycles_path_shift_tests)

    add_executable(psycles_ris_tests tests/test_ris.cpp)
    target_compile_features(psycles_ris_tests PRIVATE cxx_std_20)
    add_test(NAME psycles.ris COMMAND psycles_ris_tests)

    add_executable(psycles_wavefront_step_tests tests/test_wavefront_step.cpp)
    target_compile_features(psycles_wavefront_step_tests PRIVATE cxx_std_20)
    add_test(NAME psycles_wavefront_step COMMAND psycles_wavefront_step_tests)

    add_executable(psycles_nrc_transport_tests tests/test_nrc_transport.cpp)
    target_compile_features(psycles_nrc_transport_tests PRIVATE cxx_std_20)
    add_test(NAME psycles.nrc_transport COMMAND psycles_nrc_transport_tests)

    add_executable(psycles_lens_calibration_tests tests/test_lens_calibration.cpp)
    target_link_libraries(psycles_lens_calibration_tests PRIVATE
        Psycles::host_lenses psycles_lens_io)
    add_test(NAME psycles.lens_calibration COMMAND psycles_lens_calibration_tests
        "${PROJECT_SOURCE_DIR}/tests/fixtures/pbrt/biconvex.dat")

    add_executable(psycles_optical_prescription_tests tests/test_optical_prescription.cpp)
    target_link_libraries(psycles_optical_prescription_tests PRIVATE
        Psycles::host_lenses psycles_lens_io)
    add_test(NAME psycles.optical_prescription COMMAND psycles_optical_prescription_tests
        "${PROJECT_SOURCE_DIR}/tests/fixtures/optics")

    # These policy tests have no runtime or backend dependencies.
    add_executable(psycles_plugin_registry_tests tests/test_plugin_registry.cpp)
    target_link_libraries(psycles_plugin_registry_tests PRIVATE psycles_host_headers)
    add_test(NAME psycles.plugin_registry COMMAND psycles_plugin_registry_tests)

    add_executable(psycles_mlt_batch_tests tests/test_mlt_batch.cpp)
    target_link_libraries(psycles_mlt_batch_tests PRIVATE psycles_host_headers)
    add_test(NAME psycles.mlt_batch COMMAND psycles_mlt_batch_tests)

    foreach(_policy IN ITEMS sample_waves sample_dispatch_partition persistent_mesh_budget
            cycles_integrator_limits cycles_filter_glossy)
        add_executable(psycles_${_policy}_tests tests/test_${_policy}.cpp)
        target_compile_features(psycles_${_policy}_tests PRIVATE cxx_std_20)
        add_test(NAME psycles.${_policy} COMMAND psycles_${_policy}_tests)
    endforeach()
endif()
