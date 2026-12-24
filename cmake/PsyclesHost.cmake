# Host-only objects share a public header root. The layer test checks which
# subtrees each component can include. Keep the legacy archive for consumers.
add_library(psycles_host_headers INTERFACE)
target_include_directories(psycles_host_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(psycles_host_headers INTERFACE cxx_std_20)

add_library(psycles_contract_objects OBJECT
    src/scene/pointiness.cpp
    src/scene/scene.cpp
    src/scene/shader_graph.cpp)
target_link_libraries(psycles_contract_objects PRIVATE psycles_host_headers)

add_library(psycles_sampling_objects OBJECT
    src/sampling/background_distribution.cpp
    src/sampling/light_distribution.cpp
    src/sampling/light_tree.cpp
    src/sampling/pixel_filter.cpp
    src/sampling/tabulated_sobol.cpp)
target_link_libraries(psycles_sampling_objects PRIVATE psycles_host_headers)

add_library(psycles_compiler_objects OBJECT
    src/compiler/graph/core_nodes.cpp
    src/compiler/graph/hash.cpp
    src/compiler/graph/ies.cpp
    src/compiler/cycles_svm_attribute_nodes.cpp
    src/compiler/cycles_svm_attribute_request.cpp
    src/compiler/cycles_svm_bytecode.cpp
    src/compiler/cycles_svm_camera_nodes.cpp
    src/compiler/cycles_svm_closure_options.cpp
    src/compiler/cycles_svm_closure_nodes.cpp
    src/compiler/cycles_svm_convert_nodes.cpp
    src/compiler/cycles_svm_blender_values.cpp
    src/compiler/graph/constant_fold.cpp
    src/compiler/cycles_svm_compiler.cpp
    src/compiler/cycles_svm_ir.cpp
    src/compiler/cycles_svm_scene.cpp
    src/compiler/cycles_svm_fresnel_nodes.cpp
    src/compiler/cycles_svm_geometry_nodes.cpp
    src/compiler/cycles_svm_geometry_scene.cpp
    src/compiler/cycles_svm_projected_names.cpp
    src/compiler/graph/graph.cpp
    src/compiler/graph/graph_derivatives.cpp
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
    src/compiler/graph/nishita.cpp
    src/compiler/graph/transform.cpp
    src/compiler/graph/camera.cpp
    src/compiler/graph/emission_sampling.cpp
    src/compiler/graph/direct_material_builder.cpp
    src/compiler/graph/shader_frontend.cpp
    src/compiler/graph/shader_program.cpp
    src/compiler/graph/usd_material_values.cpp
    src/compiler/graph/usd_material_preview.cpp
    src/compiler/graph/usd_material_mdl.cpp
    src/compiler/graph/usd_material_openpbr.cpp
    src/compiler/graph/usd_material_pxr.cpp
    src/compiler/graph/usd_material_frontend.cpp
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
target_link_libraries(psycles_compiler PUBLIC Psycles::scene PRIVATE psycles_io_objects)

add_library(psycles_contract
    $<TARGET_OBJECTS:psycles_contract_objects>
    $<TARGET_OBJECTS:psycles_sampling_objects>
    $<TARGET_OBJECTS:psycles_compiler_objects>
    $<TARGET_OBJECTS:psycles_io_objects>)
target_link_libraries(psycles_contract PUBLIC psycles_host_headers)
target_include_directories(psycles_compiler_objects PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sky_hosek
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sky_nishita)

foreach(_host_target IN ITEMS psycles_contract psycles_contract_objects
        psycles_sampling_objects psycles_compiler_objects psycles_io_objects)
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
        add_test(NAME psycles_host_layers
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_host_layers.py")
    endif()

    add_executable(psycles_scene_link_tests tests/test_scene_link.cpp)
    target_link_libraries(psycles_scene_link_tests PRIVATE Psycles::scene)
    add_test(NAME psycles.scene_link COMMAND psycles_scene_link_tests)

    add_executable(psycles_wavefront_step_tests tests/test_wavefront_step.cpp)
    target_compile_features(psycles_wavefront_step_tests PRIVATE cxx_std_20)
    add_test(NAME psycles_wavefront_step COMMAND psycles_wavefront_step_tests)

    add_executable(psycles_nrc_transport_tests tests/test_nrc_transport.cpp)
    target_compile_features(psycles_nrc_transport_tests PRIVATE cxx_std_20)
    add_test(NAME psycles.nrc_transport COMMAND psycles_nrc_transport_tests)

    # These policy tests have no runtime or backend dependencies.
    foreach(_policy IN ITEMS sample_waves sample_dispatch_partition persistent_mesh_budget
            cycles_integrator_limits cycles_filter_glossy)
        add_executable(psycles_${_policy}_tests tests/test_${_policy}.cpp)
        target_compile_features(psycles_${_policy}_tests PRIVATE cxx_std_20)
        add_test(NAME psycles.${_policy} COMMAND psycles_${_policy}_tests)
    endforeach()
    target_include_directories(psycles_persistent_mesh_budget_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/luisa")
endif()
