# Image SDKs need their runtime dependency closure even for a program which
# only uses non-image symbols of psycles_contract.dll.
function(psycles_windows_image_runtime)
    set(dlls)
    set(paths)
    set(zlib_import)
    foreach(library IN LISTS ARGN)
        if(NOT TARGET ${library})
            continue()
        endif()
        get_target_property(type ${library} TYPE)
        if(type STREQUAL "SHARED_LIBRARY")
            list(APPEND dlls "$<TARGET_FILE:${library}>")
            list(APPEND paths "PATH=path_list_prepend:$<TARGET_FILE_DIR:${library}>")
        elseif(library STREQUAL "ZLIB::ZLIB" AND type STREQUAL "UNKNOWN_LIBRARY")
            # FindZLIB commonly exposes just the import library. The package
            # may have a separate bin directory for each configuration.
            set(zlib_import "$<TARGET_FILE:${library}>")
            list(APPEND paths "PATH=path_list_prepend:$<TARGET_FILE_DIR:${library}>/../bin")
        endif()
    endforeach()
    if(NOT dlls AND NOT zlib_import)
        return()
    endif()

    # vcpkg's toolchain already deploys dependencies. Plain CMAKE_PREFIX_PATH
    # builds need equivalent support, including static consumers of IO objects.
    set(stage_default ${PROJECT_IS_TOP_LEVEL})
    if(VCPKG_APPLOCAL_DEPS OR CMAKE_CROSSCOMPILING)
        set(stage_default OFF)
    endif()
    option(PSYCLES_STAGE_IMAGE_DLLS "Stage image DLLs in the Windows build tree" ${stage_default})
    if(PSYCLES_STAGE_IMAGE_DLLS)
        set(output "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
        get_property(multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        if(multi)
            string(APPEND output "/$<CONFIG>")
        endif()
        set(script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/StageImageRuntime.cmake")
        set(stamp "${CMAKE_CURRENT_BINARY_DIR}/psycles-image-runtime-$<CONFIG>.stamp")
        add_custom_command(OUTPUT "${stamp}"
            COMMAND "${CMAKE_COMMAND}" "-DIMAGE_DLLS=${dlls}" "-DZLIB_IMPORT=${zlib_import}"
                "-DDESTINATION=${output}" -P "${script}"
            COMMAND "${CMAKE_COMMAND}" -E touch "${stamp}"
            DEPENDS "${script}" ${dlls} ${zlib_import}
            COMMENT "Staging the Windows image runtime"
            VERBATIM)
        if(dlls)
            target_sources(psycles_io_objects PRIVATE "${stamp}")
        else()
            target_sources(psycles_frontend_pbrt PRIVATE "${stamp}")
        endif()

        # Keep the real image tests independent of the developer's SDK PATH.
        foreach(test IN ITEMS psycles.linear_light psycles.openexr frontend_pbrt frontend_pbrt_materials)
            if(TEST ${test})
                set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT_MODIFICATION "PATH=unset:")
            endif()
        endforeach()
    elseif(PSYCLES_BUILD_TESTS)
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
