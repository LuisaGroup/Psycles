# Accept the first experimental spelling in existing CMake caches.
if(PSYCLES_WINDOWS_RUNTIME_DIRS)
    list(APPEND PSYCLES_RUNTIME_DIRS ${PSYCLES_WINDOWS_RUNTIME_DIRS})
endif()
find_program(PSYCLES_DUMPBIN NAMES dumpbin)
mark_as_advanced(PSYCLES_DUMPBIN)

# Image SDKs need their runtime dependency closure even for a program which
# only uses non-image symbols of psycles_contract.dll.
function(psycles_windows_runtime)
    set(dlls)
    set(expected)
    set(paths)
    set(zlib_import)
    foreach(library IN LISTS ARGN)
        if(NOT TARGET ${library})
            continue()
        endif()
        get_target_property(type ${library} TYPE)
        if(type STREQUAL "SHARED_LIBRARY")
            list(APPEND dlls "$<TARGET_FILE:${library}>")
            list(APPEND expected "--expected=$<TARGET_FILE_NAME:${library}>")
            list(APPEND paths "PATH=path_list_prepend:$<TARGET_FILE_DIR:${library}>")
        elseif(library STREQUAL "ZLIB::ZLIB" AND type STREQUAL "UNKNOWN_LIBRARY")
            # FindZLIB commonly exposes just the import library. The package
            # may have a separate bin directory for each configuration.
            set(zlib_import "$<TARGET_FILE:${library}>")
            list(APPEND paths "PATH=path_list_prepend:$<TARGET_FILE_DIR:${library}>/../bin")
        endif()
    endforeach()
    # Luisa discovers its backends at run time. Query each configured
    # plugin separately so even private imported targets (Embree, TBB)
    # resolve in the directory where the SDK was selected.
    set(consumers psycles_capi psycles_blender psycles_bridge_smaray psycles_bridge_usd_import
        psycles_render_sms_scene psycles_render_usd_scene psycles_usd_face_bindings_tests
        psycles_public_headers_tests psycles_usd_adaptive_subdivision_tests
        ${_psycles_backend_targets})
    set(linked)
    foreach(target IN LISTS consumers)
        if(TARGET ${target})
            get_target_property(kind ${target} TYPE)
            if(kind MATCHES "^(SHARED_LIBRARY|MODULE_LIBRARY|EXECUTABLE)$")
                list(APPEND linked "$<TARGET_RUNTIME_DLLS:${target}>")
            endif()
        endif()
    endforeach()
    if(NOT dlls AND NOT zlib_import AND NOT linked)
        return()
    endif()

    # vcpkg's toolchain already deploys dependencies. Plain CMAKE_PREFIX_PATH
    # builds need equivalent support, including static consumers of IO objects.
    set(stage_default ${PROJECT_IS_TOP_LEVEL})
    if(VCPKG_APPLOCAL_DEPS OR CMAKE_CROSSCOMPILING)
        set(stage_default OFF)
    endif()
    option(PSYCLES_STAGE_IMAGE_DLLS "Stage SDK DLLs in the Windows build tree" ${stage_default})
    if(PSYCLES_STAGE_IMAGE_DLLS)
        set(output "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
        get_property(multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        if(multi)
            string(APPEND output "/$<CONFIG>")
        endif()
        set(usd_dir)
        if(TARGET psycles_bridge_usd_import AND TARGET usd)
            get_target_property(kind usd TYPE)
            if(kind STREQUAL "SHARED_LIBRARY")
                set(usd_dir "$<TARGET_FILE_DIR:usd>")
            endif()
        endif()
        set(script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/StageWindowsRuntime.cmake")
        set(inputs "${CMAKE_CURRENT_BINARY_DIR}/psycles-runtime-inputs-$<CONFIG>.cmake")
        set(manifest "${CMAKE_CURRENT_BINARY_DIR}/psycles-runtime-$<CONFIG>.txt")
        # Generate data only. Depending on project DLLs here would create
        # a cycle through the very targets that need the SDK payload.
        set(content [=[
set(image_dlls [==[@dlls@]==])
set(linked_dlls [==[@linked@]==])
set(build_output [==[@output@]==])
set(usd_dir [==[@usd_dir@]==])
set(zlib_import [==[@zlib_import@]==])
set(extra_dirs [==[@PSYCLES_RUNTIME_DIRS@]==])
set(dumpbin [==[@PSYCLES_DUMPBIN@]==])
]=])
        string(CONFIGURE "${content}" content @ONLY)
        file(GENERATE OUTPUT "${inputs}" CONTENT "${content}")
        # A stamp alone cannot detect a missing DLL. Check the payload on
        # every dependent build while caching the expensive PE traversal.
        add_custom_target(psycles_windows_runtime
            COMMAND "${CMAKE_COMMAND}" "-DINPUTS=${inputs}"
                "-DDESTINATION=${output}" "-DMANIFEST=${manifest}" -P "${script}"
            BYPRODUCTS "${manifest}"
            DEPENDS "${script}" "${inputs}" ${dlls} ${zlib_import}
            COMMENT "Checking Windows SDK dependencies"
            VERBATIM)
        if(dlls)
            add_dependencies(psycles_io psycles_windows_runtime)
        endif()
        if(TARGET ZLIB::ZLIB)
            add_dependencies(psycles_bridge_pbrt psycles_windows_runtime)
        endif()
        if(TARGET psycles_public_headers_tests AND TARGET psycles_bridge_hydra)
            add_dependencies(psycles_public_headers_tests psycles_windows_runtime)
        endif()
        foreach(target IN ITEMS psycles_engine psycles_bridge_usd_import psycles_bridge_smaray)
            if(TARGET ${target})
                add_dependencies(${target} psycles_windows_runtime)
            endif()
        endforeach()

        if(PSYCLES_BUILD_TESTS AND Python3_Interpreter_FOUND)
            set(exr_test)
            if(TARGET psycles_openexr_tests)
                list(APPEND exr_test "--openexr=$<TARGET_FILE:psycles_openexr_tests>")
            endif()
            add_test(NAME psycles.windows_image_runtime
                COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/test_windows_runtime.py"
                    "--cmake=${CMAKE_COMMAND}" "--script=${script}" "--inputs=${inputs}"
                    "--usd-dir=${usd_dir}" ${expected}
                    "--library=$<TARGET_FILE:psycles_scene>"
                    "--library=$<TARGET_FILE:psycles_compiler>"
                    "--library=$<TARGET_FILE:psycles_io>"
                    "--library=$<TARGET_FILE:psycles_bridge_pbrt>"
                    "--pbrt=$<TARGET_FILE:psycles_bridge_pbrt_tests>"
                    "--linear=$<TARGET_FILE:psycles_linear_light_tests>" ${exr_test})
        endif()

        # Exercise actual entry points without the developer's SDK PATH.
        foreach(test IN ITEMS psycles.linear_light psycles.openexr psycles.bridge_pbrt psycles.bridge_pbrt_materials
                psycles.capi_exports psycles.python_direct_material_builder psycles.public_headers
                usd_face_bindings usd_adaptive_subdivision)
            if(TEST ${test})
                set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT_MODIFICATION "PATH=unset:")
            endif()
        endforeach()
    elseif(PSYCLES_BUILD_TESTS AND paths)
        # Restrict changes to our directory. An external Blender process
        # provides its own image library versions.
        get_property(tests DIRECTORY PROPERTY TESTS)
        foreach(test IN LISTS tests)
            get_property(external TEST "${test}" PROPERTY PSYCLES_EXTERNAL_HOST)
            if(NOT external)
                set_property(TEST "${test}" APPEND PROPERTY ENVIRONMENT_MODIFICATION
                    "$<REMOVE_DUPLICATES:${paths}>")
            endif()
        endforeach()
    endif()
endfunction()
