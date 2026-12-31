# Script mode. Inspect actual ELF / Mach-O binaries. Relocation operates
# on staging copies. Never rewrite a build product or the original SDK.
include_guard(GLOBAL)

function(psycles_unix_dependencies out)
    cmake_parse_arguments(PARSE_ARGV 1 input "" "" "PROGRAMS;LIBRARIES;DIRECTORIES")
    set(options)
    if(APPLE)
        # The dyld cache may be the only copy of these system libraries.
        list(APPEND options PRE_EXCLUDE_REGEXES "^/usr/lib/" "^/System/Library/")
    else()
        # The C runtime, toolchain ABI, display server and GPU driver belong
        # to the host. Codec libraries (including libz) are deployable even
        # when a distribution packages them under /usr/lib64.
        list(APPEND options PRE_EXCLUDE_REGEXES
            "^ld-(linux|musl).*\\.so"
            "^lib(c|m|mvec|dl|pthread|rt|resolv|util|anl|gcc_s|stdc\\+\\+)\\.so(\\.|$)"
            "^lib(cuda|nvidia-[^/]+|vulkan|GL|GLX|GLdispatch|EGL|OpenGL|drm)\\.so(\\.|$)"
            "^lib(X11|Xext|Xau|Xdmcp|xcb|wayland-client)\\.so(\\.|$)")
    endif()
    file(GET_RUNTIME_DEPENDENCIES
        EXECUTABLES ${input_PROGRAMS}
        LIBRARIES ${input_LIBRARIES}
        DIRECTORIES ${input_DIRECTORIES}
        RESOLVED_DEPENDENCIES_VAR resolved
        UNRESOLVED_DEPENDENCIES_VAR missing
        CONFLICTING_DEPENDENCIES_PREFIX clashes
        ${options})
    if(missing)
        message(FATAL_ERROR "Unresolved runtime dependencies: ${missing}")
    endif()
    foreach(name IN LISTS clashes_FILENAMES)
        set(sdk_providers)
        set(all_providers)
        set(sdk_path "")
        set(any_path "")
        foreach(file IN LISTS clashes_${name})
            file(REAL_PATH "${file}" actual)
            list(APPEND all_providers "${actual}")
            if(NOT any_path)
                set(any_path "${file}")
            endif()
            if(NOT actual MATCHES "^(/usr)?/lib(64)?/")
                list(APPEND sdk_providers "${actual}")
                if(NOT sdk_path)
                    set(sdk_path "${file}")
                endif()
            endif()
        endforeach()
        list(REMOVE_DUPLICATES all_providers)
        list(REMOVE_DUPLICATES sdk_providers)
        list(LENGTH all_providers all_count)
        list(LENGTH sdk_providers sdk_count)
        if(all_count EQUAL 1)
            list(APPEND resolved "${any_path}")
        elseif(sdk_count EQUAL 1)
            list(APPEND resolved "${sdk_path}")
        else()
            message(FATAL_ERROR "Conflicting providers of ${name}: ${clashes_${name}}")
        endif()
    endforeach()
    set(${out} "${resolved}" PARENT_SCOPE)
endfunction()

function(psycles_install_unix_runtime shaders)
    if(APPLE)
        include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/RelocateMachO.cmake")
    else()
        find_program(patchelf NAMES patchelf REQUIRED)
    endif()
    set(libraries ${runtime_libraries} ${shaders})
    psycles_unix_dependencies(dependencies
        PROGRAMS ${runtime_programs} LIBRARIES ${libraries} DIRECTORIES ${runtime_directories})

    # Preserve names used by the loader. Two aliases to one versioned .so
    # may be required. Only equal, case-sensitive names are duplicates.
    set(inputs ${runtime_programs} ${libraries} ${dependencies})
    set(names)
    set(files)
    foreach(source IN LISTS inputs)
        cmake_path(GET source FILENAME name)
        file(REAL_PATH "${source}" actual)
        list(FIND names "${name}" index)
        if(index GREATER_EQUAL 0)
            list(GET files ${index} prior)
            if(NOT prior STREQUAL actual)
                message(FATAL_ERROR "Package collision for ${name}: ${prior}, ${actual}")
            endif()
        else()
            list(APPEND files "${actual}")
            list(APPEND names "${name}")
        endif()
    endforeach()

    set(programs)
    set(modules)
    if(NOT runtime_stage)
        message(FATAL_ERROR "A private package staging directory is required")
    endif()
    file(MAKE_DIRECTORY "${runtime_stage}/bin")
    file(REAL_PATH "${runtime_stage}" runtime_stage)
    foreach(source name IN ZIP_LISTS files names)
        set(subdir bin)
        set(relative "")
        if(shaders AND source STREQUAL shaders)
            set(subdir plugin/usd)
            set(relative "/../../bin")
            file(MAKE_DIRECTORY "${runtime_stage}/${subdir}")
        endif()
        set(copy "${runtime_stage}/${subdir}/${name}")
        if(IS_SYMLINK "${copy}" OR source STREQUAL copy)
            message(FATAL_ERROR "Refusing to modify a non-private runtime file: ${copy}")
        endif()
        file(COPY_FILE "${source}" "${copy}")
        file(CHMOD "${copy}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
             GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
        if(APPLE)
            psycles_relocate_macho("${copy}" "${relative}")
        else()
            execute_process(COMMAND "${patchelf}" --set-rpath "$ORIGIN${relative}" "${copy}"
                COMMAND_ERROR_IS_FATAL ANY)
        endif()
        if(source IN_LIST runtime_programs)
            list(APPEND programs "${copy}")
        else()
            list(APPEND modules "${copy}")
        endif()
    endforeach()

    # Check a second time without SDK search directories. This also detects
    # an accidental absolute loader path into a machine-local installation.
    psycles_unix_dependencies(check PROGRAMS ${programs} LIBRARIES ${modules})
    foreach(file IN LISTS check)
        file(REAL_PATH "${file}" actual)
        cmake_path(IS_PREFIX runtime_stage "${actual}" NORMALIZE local)
        if(NOT local OR NOT actual IN_LIST modules)
            message(FATAL_ERROR "Runtime resolves outside this package's declared files: ${file}")
        endif()
    endforeach()
    foreach(copy IN LISTS programs modules)
        file(RELATIVE_PATH path "${runtime_stage}" "${copy}")
        cmake_path(GET path PARENT_PATH subdir)
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/${subdir}" TYPE PROGRAM FILES "${copy}")
    endforeach()
endfunction()
