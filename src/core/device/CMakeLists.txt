# A leaf of the Luisa build. Nothing here needs a renderer, compiler,
# capability probe, storage backend or scene contract.
add_library(psycles_device_core_objects OBJECT
    expression.cpp
    recording.cpp
    transform.cpp
    vector_math.cpp)
target_link_libraries(psycles_device_core_objects PRIVATE psycles_host_headers luisa-compute-dsl)
target_compile_definitions(psycles_device_core_objects PRIVATE PSYCLES_WITH_LUISA=1)
set_target_properties(psycles_device_core_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
psycles_render_warnings(psycles_device_core_objects)
if(MSVC)
    target_compile_options(psycles_device_core_objects PRIVATE /bigobj)
endif()
