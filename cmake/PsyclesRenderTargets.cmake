# Share DSL definitions across all translation units, including optional OSL
# and Ptex types. Device components never link a frontend or the engine.
add_library(psycles_dsl_config INTERFACE)
target_link_libraries(psycles_dsl_config INTERFACE Psycles::contract luisa::compute)
target_compile_features(psycles_dsl_config INTERFACE cxx_std_20)
target_compile_definitions(psycles_dsl_config INTERFACE PSYCLES_WITH_LUISA=1)
if(PSYCLES_COST_MODEL_ENABLE)
    target_compile_definitions(psycles_dsl_config INTERFACE PSYCLES_COST_MODEL_ENABLE=1)
    message(STATUS "Psycles shader cost model output ENABLED (PSYCLES_COST_MODEL_ENABLE=1)")
endif()
if(TARGET luisa-compute-osl)
    target_link_libraries(psycles_dsl_config INTERFACE luisa-compute-osl)
    target_compile_definitions(psycles_dsl_config INTERFACE PSYCLES_WITH_LUISA_OSL=1)
endif()
if(_psycles_ptex_target)
    target_compile_definitions(psycles_dsl_config INTERFACE PSYCLES_HAS_PTEX=1)
    target_link_libraries(psycles_dsl_config INTERFACE ${_psycles_ptex_target})
endif()

function(psycles_render_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
endfunction()

# The DSL archive may feed a shared engine. Type::of<T>() has function-local
# TLS that requires position-independent objects on ELF platforms.
add_library(psycles_luisa STATIC ${PSYCLES_LUISA_SOURCES}
    src/platform/device_features.cpp src/platform/adapter_memory.cpp src/platform/dstorage_support.cpp)
add_library(Psycles::luisa ALIAS psycles_luisa)
target_link_libraries(psycles_luisa PUBLIC psycles_dsl_config)
if(WIN32)
    target_link_libraries(psycles_luisa PRIVATE pdh)
endif()
foreach(category IN ITEMS device_svm volume light)
    string(TOUPPER "${category}" key)
    set(component psycles_${category}_objects)
    add_library(${component} OBJECT ${PSYCLES_${key}_SOURCES})
    target_link_libraries(${component} PRIVATE psycles_dsl_config)
    target_sources(psycles_luisa PRIVATE $<TARGET_OBJECTS:${component}>)
endforeach()
foreach(component IN ITEMS psycles_luisa psycles_device_svm_objects
        psycles_volume_objects psycles_light_objects)
    set_target_properties(${component} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    psycles_render_warnings(${component})
    if(MSVC)
        target_compile_options(${component} PRIVATE /bigobj)
    endif()
endforeach()
message(STATUS "Psycles Luisa DSL surface compiler enabled")

# Keep the factory implementations in the same final library for static
# registration and DLL exports. Categories only consume DSL usage requirements.
add_library(psycles_engine ${PSYCLES_ENGINE_SOURCES})
add_library(Psycles::engine ALIAS psycles_engine)
if(WIN32)
    set_target_properties(psycles_engine PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
target_include_directories(psycles_engine SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/mikktspace)
target_link_libraries(psycles_engine PUBLIC Psycles::luisa)
psycles_render_warnings(psycles_engine)
foreach(category IN ITEMS spectrum sampler lens sensor integrator transport execution pass)
    string(TOUPPER "${category}" key)
    set(component psycles_${category}_objects)
    add_library(${component} OBJECT ${PSYCLES_ENGINE_${key}_SOURCES})
    target_link_libraries(${component} PRIVATE Psycles::luisa)
    if(BUILD_SHARED_LIBS)
        set_target_properties(${component} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    psycles_render_warnings(${component})
    target_sources(psycles_engine PRIVATE $<TARGET_OBJECTS:${component}>)
endforeach()
