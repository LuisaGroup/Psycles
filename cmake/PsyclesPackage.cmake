# Entry points and dynamically loaded backends must be explicit. Resolve
# transitive codecs from the resulting binaries, including optional backends.
function(psycles_runtime_package component)
    set(executables)
    set(libraries)
    set(roots)
    set(names)
    set(directories)
    set(usd_dir)
    set(backend_dir)
    foreach(target IN LISTS ARGN)
        if(TARGET ${target})
            list(APPEND roots ${target})
        endif()
    endforeach()
    if(NOT roots)
        return()
    endif()
    if(TARGET psycles_engine)
        list(APPEND roots ${_psycles_backend_targets})
        # The CUDA backend launches this helper from the runtime directory when
        # NVRTC is enabled. Shared-library dependency discovery cannot see a subprocess.
        if(TARGET luisa-cuda-nvrtc-standalone-compiler)
            list(APPEND roots luisa-cuda-nvrtc-standalone-compiler)
        endif()
        foreach(backend IN ITEMS hip metal metal4)
            if(TARGET luisa-compute-backend-${backend})
                list(APPEND backend_dir "$<TARGET_FILE_DIR:luisa-compute-backend-${backend}>")
            endif()
        endforeach()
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
    # Shared first-party libraries need not live in bin on Unix. Supply
    # their directories without forcing unrelated plugins into a package.
    foreach(target IN ITEMS psycles_scene psycles_compiler psycles_io
            psycles_platform psycles_engine psycles_bridge_pbrt
            psycles_bridge_smaray psycles_bridge_blender_import psycles_bridge_usd_import)
        if(TARGET ${target})
            list(APPEND directories "$<TARGET_FILE_DIR:${target}>")
        endif()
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
        get_target_property(usd_kind usd TYPE)
        if(usd_kind MATCHES "^(SHARED|UNKNOWN)_LIBRARY$")
            set(usd_dir "$<TARGET_FILE_DIR:usd>")
            list(APPEND directories "${usd_dir}")
        endif()
    endif()
    foreach(prefix IN LISTS CMAKE_PREFIX_PATH)
        file(TO_CMAKE_PATH "${prefix}" prefix)
        if(WIN32)
            list(APPEND directories "${prefix}/bin")
        else()
            list(APPEND directories "${prefix}/lib" "${prefix}/lib64")
        endif()
    endforeach()
    list(APPEND directories ${PSYCLES_RUNTIME_DIRS})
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
set(runtime_stage [==[@CMAKE_CURRENT_BINARY_DIR@/packaging/@component@-$<CONFIG>]==])
include([==[@CMAKE_CURRENT_FUNCTION_LIST_DIR@/InstallRuntime.cmake]==])
]=])
    string(CONFIGURE "${content}" content @ONLY)
    file(GENERATE OUTPUT "${script}" CONTENT "${content}")
    if(component STREQUAL "PsyclesBlenderRuntime")
        set(group blender)
        install(SCRIPT "${script}" COMPONENT ${component} EXCLUDE_FROM_ALL)
    else()
        set(group runtime)
        if(WIN32)
            install(SCRIPT "${script}" COMPONENT ${component})
        else()
            # Relocation tools are only needed by an explicit package build.
            install(SCRIPT "${script}" COMPONENT ${component} EXCLUDE_FROM_ALL)
        endif()
    endif()
    if("psycles_capi" IN_LIST roots)
        # The Python module resolves the adjacent platform library directly.
        # Keep the pair in the same install component on every platform.
        set(binding_options COMPONENT ${component})
        if(NOT WIN32)
            list(APPEND binding_options EXCLUDE_FROM_ALL)
        endif()
        install(FILES "${PROJECT_SOURCE_DIR}/src/bridge/capi/psycles_core.py"
            DESTINATION bin ${binding_options})
        install(FILES "${PROJECT_SOURCE_DIR}/include/psycles/bridge/capi/api.h"
            DESTINATION include/psycles/bridge/capi ${binding_options})
    endif()
    add_custom_target(psycles_${group}_bundle DEPENDS ${roots})
    if(PSYCLES_BUILD_TESTS AND Python3_Interpreter_FOUND)
        add_test(NAME psycles.${group}_package
            COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/test_runtime_package.py"
                "--cmake=${CMAKE_COMMAND}" "--component=${component}"
                "--build=${CMAKE_BINARY_DIR}" "--config=$<CONFIG>" ${names})
        # Both components use CMake's install manifests in the build tree.
        set_tests_properties(psycles.${group}_package PROPERTIES
            LABELS "packaging" RESOURCE_LOCK psycles_install TIMEOUT 300)
    endif()
endfunction()

psycles_runtime_package(PsyclesRuntime
    psycles_capi psycles_pbrt_inspect psycles_render_pbrt_scene
    psycles_render_sms_scene psycles_render_blender_scene psycles_render_usd_scene)
psycles_runtime_package(PsyclesBlenderRuntime psycles_blender)
