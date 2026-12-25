include_guard(GLOBAL)

# Declare one Luisa device fixture and register it independently for every
# backend enabled in the current build. Keeping backend discovery here makes
# fallback/SIMD/Metal/HIP/Vulkan coverage uniform and prevents copy-pasted test
# blocks from silently drifting apart.
function(psycles_add_luisa_backend_test)
    cmake_parse_arguments(
        PARSE_ARGV 0
        PSYCLES_TEST
        ""
        "TARGET;TEST_STEM;TIMEOUT"
        "SOURCE;LIBRARIES;VARIANTS")

    foreach(_required IN ITEMS TARGET SOURCE TEST_STEM)
        if(NOT PSYCLES_TEST_${_required})
            message(FATAL_ERROR
                "psycles_add_luisa_backend_test requires ${_required}")
        endif()
    endforeach()

    add_executable(
        ${PSYCLES_TEST_TARGET}
        ${PSYCLES_TEST_SOURCE})
    target_link_libraries(
        ${PSYCLES_TEST_TARGET}
        PRIVATE ${PSYCLES_TEST_LIBRARIES})
    target_compile_features(
        ${PSYCLES_TEST_TARGET}
        PRIVATE cxx_std_20)
    set_target_properties(
        ${PSYCLES_TEST_TARGET}
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_BINARY_DIR}/bin")

    if(_psycles_backend_targets)
        add_dependencies(${PSYCLES_TEST_TARGET} ${_psycles_backend_targets})
    endif()
    set(registered)
    foreach(_backend IN LISTS _psycles_backends)
        if(PSYCLES_TEST_VARIANTS)
            foreach(_variant IN LISTS PSYCLES_TEST_VARIANTS)
                set(name "psycles.${PSYCLES_TEST_TEST_STEM}_${_variant}_${_backend}")
                add_test(NAME "${name}" COMMAND ${PSYCLES_TEST_TARGET} ${_backend} ${_variant})
                list(APPEND registered "${name}")
            endforeach()
        else()
            set(name "psycles.${PSYCLES_TEST_TEST_STEM}_${_backend}")
            add_test(NAME "${name}" COMMAND ${PSYCLES_TEST_TARGET} ${_backend})
            list(APPEND registered "${name}")
        endif()
    endforeach()
    if(registered AND PSYCLES_TEST_TIMEOUT)
        set_tests_properties(${registered} PROPERTIES TIMEOUT ${PSYCLES_TEST_TIMEOUT})
    endif()
endfunction()
