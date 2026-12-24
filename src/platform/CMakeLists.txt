# Follow the engine's linkage. Putting a recording context in a static
# archive consumed by both an application and a shared engine duplicates
# its thread-local binding at the module boundary.
add_library(psycles_platform
    adapter_memory.cpp
    cost_model.cpp
    device_execution.cpp
    device_features.cpp
    dstorage_support.cpp
    expression.cpp
    recording.cpp
    transform.cpp
    vector_math.cpp)
add_library(Psycles::platform ALIAS psycles_platform)
target_link_libraries(psycles_platform PUBLIC psycles_host_headers luisa-compute-dsl)
target_compile_definitions(psycles_platform PUBLIC PSYCLES_WITH_LUISA=1)
if(PSYCLES_COST_MODEL_ENABLE)
    target_compile_definitions(psycles_platform PUBLIC PSYCLES_COST_MODEL_ENABLE=1)
    message(STATUS "Psycles shader cost model output enabled")
endif()
set_target_properties(psycles_platform PROPERTIES POSITION_INDEPENDENT_CODE ON)
psycles_render_warnings(psycles_platform)
if(MSVC)
    target_compile_options(psycles_platform PRIVATE /bigobj)
endif()
if(WIN32)
    target_link_libraries(psycles_platform PRIVATE pdh)
    set_target_properties(psycles_platform PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
