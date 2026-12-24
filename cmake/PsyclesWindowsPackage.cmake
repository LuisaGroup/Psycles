# Entry points and dynamically loaded backends must be explicit. The PE
# dependency resolver follows their imports, including transitive codecs.
function(psycles_windows_package component)
    set(executables)
    set(libraries)
    set(roots)
    set(names)
    set(directories)
    set(usd_dir)
    set(backend_dir)
    set(backends)
    foreach(backend IN ITEMS fallback simd vk dx hip cuda)
        if(TARGET luisa-compute-backend-${backend})
            list(APPEND backends luisa-compute-backend-${backend})
        endif()
    endforeach()
    foreach(target IN LISTS ARGN)
        if(TARGET ${target})
            list(APPEND roots ${target})
        endif()
    endforeach()
    if(NOT roots)
        return()
    endif()
    if(TARGET psycles_engine)
        list(APPEND roots ${backends})
        # Only HIP needs loose bitcode on Windows. Copying the entire
        # runtime directory tree would bring empty caches into archives.
        if(TARGET luisa-compute-backend-hip)
            set(backend_dir "$<TARGET_FILE_DIR:luisa-compute-backend-hip>")
        endif()
    endif()
    foreach(target IN LISTS roots)
        get_target_property(kind ${target} TYPE)
        if(kind STREQUAL "EXECUTABLE")
            list(APPEND executables "$<TARGET_FILE:${target}>")
        elseif(kind MATCHES "^(SHARED|MODULE)_LIBRARY$")
            list(APPEND libraries "$<TARGET_FILE:${target}>")
        else()
            continue()
        endif()
        list(APPEND directories "$<TARGET_FILE_DIR:${target}>")
        list(APPEND names "$<TARGET_FILE_NAME:${target}>")
    endforeach()
    # Prefer package targets over inferred prefix paths, especially when two
    # different SDKs provide a zlib import. Never search a developer's PATH.
    foreach(target IN ITEMS OpenImageIO::OpenImageIO OpenImageIO::OpenImageIO_Util
            OpenColorIO::OpenColorIO TBB::tbb Ptex::Ptex_dynamic ZLIB::ZLIB embree
            OpenSubdiv::osdCPU)
        if(TARGET ${target})
            get_target_property(kind ${target} TYPE)
            if(kind STREQUAL "SHARED_LIBRARY")
                list(APPEND directories "$<TARGET_FILE_DIR:${target}>")
            elseif(kind STREQUAL "UNKNOWN_LIBRARY")
                list(APPEND directories "$<TARGET_FILE_DIR:${target}>/../bin"
                    "$<TARGET_FILE_DIR:${target}>")
            endif()
        endif()
    endforeach()
    if("psycles_render_usd_scene" IN_LIST roots AND TARGET usd)
        set(usd_dir "$<TARGET_FILE_DIR:usd>")
        list(APPEND directories "${usd_dir}")
    endif()
    foreach(prefix IN LISTS CMAKE_PREFIX_PATH)
        file(TO_CMAKE_PATH "${prefix}" prefix)
        list(APPEND directories "${prefix}/bin")
    endforeach()
    list(APPEND directories ${PSYCLES_WINDOWS_RUNTIME_DIRS})
    list(REMOVE_DUPLICATES directories)

    # Generate a per-configuration install input. The Blender packager uses
    # this same component in an empty temporary directory for each archive.
    set(script "${CMAKE_CURRENT_BINARY_DIR}/${component}-$<CONFIG>.cmake")
    set(content [=[
set(runtime_programs [==[@executables@]==])
set(runtime_libraries [==[@libraries@]==])
set(runtime_directories [==[@directories@]==])
set(runtime_usd_dir [==[@usd_dir@]==])
set(runtime_backend_dir [==[@backend_dir@]==])
set(runtime_dumpbin [==[@PSYCLES_DUMPBIN@]==])
include([==[@CMAKE_CURRENT_FUNCTION_LIST_DIR@/InstallWindowsRuntime.cmake]==])
]=])
    string(CONFIGURE "${content}" content @ONLY)
    file(GENERATE OUTPUT "${script}" CONTENT "${content}")
    if(component STREQUAL "PsyclesBlenderRuntime")
        set(group windows_blender)
        install(SCRIPT "${script}" COMPONENT ${component} EXCLUDE_FROM_ALL)
    else()
        set(group windows_runtime)
        install(SCRIPT "${script}" COMPONENT ${component})
    endif()
    add_custom_target(psycles_${group} DEPENDS ${roots})
    if(PSYCLES_BUILD_TESTS AND Python3_Interpreter_FOUND)
        add_test(NAME psycles.${group}_package
            COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/test_windows_package.py"
                "--cmake=${CMAKE_COMMAND}" "--component=${component}"
                "--build=${CMAKE_BINARY_DIR}" "--config=$<CONFIG>" ${names})
        # Both components use CMake's install manifests in the build tree.
        set_tests_properties(psycles.${group}_package PROPERTIES
            LABELS "packaging" RESOURCE_LOCK psycles_install TIMEOUT 300)
    endif()
endfunction()

psycles_windows_package(PsyclesRuntime
    psycles_capi psycles_pbrt_inspect psycles_render_pbrt_scene
    psycles_render_sms_scene psycles_render_blender_scene psycles_render_usd_scene)
psycles_windows_package(PsyclesBlenderRuntime psycles_blender)
