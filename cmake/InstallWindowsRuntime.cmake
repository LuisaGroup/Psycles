# This file is included from an install component. Keep lookup paths local
# to resolution and fail before copying if a required import is missing.
cmake_minimum_required(VERSION 3.26)
function(psycles_install_runtime)
    if(POLICY CMP0207)
        cmake_policy(SET CMP0207 NEW)
    endif()
    set(search)
    set(allowed)
    foreach(path IN LISTS runtime_directories)
        if(IS_DIRECTORY "${path}")
            file(REAL_PATH "${path}" full)
            list(APPEND search "${full}")
            string(TOLOWER "${full}" normalized)
            list(APPEND allowed "${normalized}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES search)
    set(roots ${runtime_programs} ${runtime_libraries})
    foreach(path IN LISTS roots)
        if(NOT EXISTS "${path}")
            message(FATAL_ERROR "Missing runtime entry point '${path}'. Build the selected configuration first.")
        endif()
    endforeach()
    if(EXISTS "${runtime_dumpbin}")
        set(CMAKE_GET_RUNTIME_DEPENDENCIES_TOOL dumpbin)
        set(CMAKE_GET_RUNTIME_DEPENDENCIES_COMMAND "${runtime_dumpbin}")
    endif()

    file(TO_CMAKE_PATH "$ENV{SystemRoot}" windows)
    string(TOLOWER "${windows}/" os_prefix)
    set(saved_path "$ENV{PATH}")
    set(ENV{PATH} "${windows}/System32;${windows}")
    string(TOUPPER "${windows}" upper_windows)
    file(GET_RUNTIME_DEPENDENCIES
        EXECUTABLES ${runtime_programs}
        LIBRARIES ${runtime_libraries}
        DIRECTORIES ${search}
        PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-"
        POST_EXCLUDE_REGEXES "^${windows}/" "^${upper_windows}/" "^${os_prefix}"
        RESOLVED_DEPENDENCIES_VAR resolved
        UNRESOLVED_DEPENDENCIES_VAR missing
        CONFLICTING_DEPENDENCIES_PREFIX conflicts)
    set(ENV{PATH} "${saved_path}")
    if(missing OR conflicts_FILENAMES)
        message(FATAL_ERROR
            "Unresolved Windows runtime imports [${missing}], conflicting imports [${conflicts_FILENAMES}]. "
            "Check the selected SDKs and PSYCLES_WINDOWS_RUNTIME_DIRS.")
    endif()
    set(files ${roots})
    foreach(dll IN LISTS resolved)
        file(REAL_PATH "${dll}" full)
        string(TOLOWER "${full}" lower)
        string(FIND "${lower}" "${os_prefix}" system_index)
        if(system_index EQUAL 0)
            continue()
        endif()
        cmake_path(GET lower PARENT_PATH parent)
        if(NOT parent IN_LIST allowed)
            message(FATAL_ERROR "Resolved DLL outside configured package directories: ${full}")
        endif()
        list(APPEND files "${full}")
    endforeach()
    list(REMOVE_DUPLICATES files)
    file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE FILE FILES ${files})
    if(IS_DIRECTORY "${runtime_backend_dir}")
        # Backend companion assets are data, never source lists.
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE DIRECTORY
            FILES "${runtime_backend_dir}/" FILES_MATCHING
            PATTERN "*.hipfb" PATTERN "*.bc" PATTERN "*/.cache" EXCLUDE)
    endif()
    if(runtime_usd_dir AND EXISTS "${runtime_usd_dir}/usd/plugInfo.json")
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE DIRECTORY
            FILES "${runtime_usd_dir}/usd" PATTERN "*.pdb" EXCLUDE)
    endif()
endfunction()
psycles_install_runtime()
