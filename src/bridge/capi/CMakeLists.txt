add_library(psycles_capi SHARED
    api.cpp
    viewport.cpp)
add_library(Psycles::bridge_capi ALIAS psycles_capi)
add_library(Psycles::capi ALIAS psycles_capi)
target_compile_definitions(psycles_capi
    PRIVATE PSYCLES_CAPI_BUILD=1)
target_include_directories(psycles_capi
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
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
