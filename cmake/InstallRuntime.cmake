# This file is included from an install component. Keep lookup paths local
# to resolution and fail before copying if a required import is missing.
cmake_minimum_required(VERSION 3.26)
function(psycles_install_runtime)
    include("${CMAKE_CURRENT_LIST_DIR}/UsdRuntime.cmake")
    psycles_usd_shaders("${runtime_usd_dir}" shaders)
    if(shaders)
        cmake_path(GET shaders PARENT_PATH plugins)
        list(APPEND runtime_directories "${plugins}")
    endif()
    if(WIN32)
        include("${CMAKE_CURRENT_LIST_DIR}/ResolveWindowsImports.cmake")
        psycles_resolve_windows_imports(files
            PROGRAMS ${runtime_programs} LIBRARIES ${runtime_libraries} ${shaders}
            DIRECTORIES ${runtime_directories} DUMPBIN "${runtime_dumpbin}")
        if(shaders)
            list(REMOVE_ITEM files "${shaders}")
        endif()
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE FILE FILES ${files})
    else()
        include("${CMAKE_CURRENT_LIST_DIR}/InstallUnixRuntime.cmake")
        psycles_install_unix_runtime("${shaders}")
    endif()
    psycles_deploy_usd_resources(INSTALL "${CMAKE_INSTALL_PREFIX}/bin" "${runtime_usd_dir}" "${shaders}")
    list(REMOVE_DUPLICATES runtime_backend_dir)
    foreach(directory IN LISTS runtime_backend_dir)
        # Backend companion assets are data, never source lists.
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE DIRECTORY
            FILES "${directory}/" FILES_MATCHING
            PATTERN "*.hipfb" PATTERN "*.bc" PATTERN "*.metallib" PATTERN ".cache" EXCLUDE PATTERN ".data" EXCLUDE)
    endforeach()
endfunction()
psycles_install_runtime()
