# This file is included from an install component. Keep lookup paths local
# to resolution and fail before copying if a required import is missing.
cmake_minimum_required(VERSION 3.26)
function(psycles_install_runtime)
    # OpenUSD discovers shader definitions through a sibling plugin tree.
    # The discovery module is loaded by name, outside the import table.
    set(shaders)
    if(runtime_usd_dir)
        set(plugins "${runtime_usd_dir}/../plugin/usd")
        foreach(name IN ITEMS usdShaders.dll usdShaders.so libusdShaders.so
                usdShaders.dylib libusdShaders.dylib)
            if(EXISTS "${plugins}/${name}")
                file(REAL_PATH "${plugins}/${name}" shaders)
                list(APPEND runtime_directories "${plugins}")
                break()
            endif()
        endforeach()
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
    if(shaders)
        if(WIN32)
            file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/plugin/usd" TYPE FILE FILES "${shaders}")
        endif()
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/plugin/usd" TYPE FILE
            FILES "${plugins}/plugInfo.json")
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/plugin/usd" TYPE DIRECTORY
            FILES "${plugins}/usdShaders" PATTERN "*.pdb" EXCLUDE)
    endif()
    list(REMOVE_DUPLICATES runtime_backend_dir)
    foreach(directory IN LISTS runtime_backend_dir)
        # Backend companion assets are data, never source lists.
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE DIRECTORY
            FILES "${directory}/" FILES_MATCHING
            PATTERN "*.hipfb" PATTERN "*.bc" PATTERN "*.metallib" PATTERN ".cache" EXCLUDE PATTERN ".data" EXCLUDE)
    endforeach()
    if(runtime_usd_dir)
        if(EXISTS "${runtime_usd_dir}/usd/plugInfo.json")
            file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE DIRECTORY
                FILES "${runtime_usd_dir}/usd" PATTERN "*.pdb" EXCLUDE)
        else()
            message(FATAL_ERROR "Missing OpenUSD schema resources under ${runtime_usd_dir}/usd")
        endif()
    endif()
endfunction()
psycles_install_runtime()
