# This file is included from an install component. Keep lookup paths local
# to resolution and fail before copying if a required import is missing.
cmake_minimum_required(VERSION 3.26)
function(psycles_install_runtime)
    include("${CMAKE_CURRENT_LIST_DIR}/ResolveWindowsImports.cmake")
    # OpenUSD discovers shader definitions through a sibling plugin tree.
    # The discovery DLL is loaded by name, outside the import table.
    set(shaders)
    if(runtime_usd_dir)
        set(plugins "${runtime_usd_dir}/../plugin/usd")
        if(EXISTS "${plugins}/usdShaders.dll")
            file(REAL_PATH "${plugins}/usdShaders.dll" shaders)
            list(APPEND runtime_directories "${plugins}")
        endif()
    endif()
    psycles_resolve_windows_imports(files
        PROGRAMS ${runtime_programs} LIBRARIES ${runtime_libraries} ${shaders}
        DIRECTORIES ${runtime_directories} DUMPBIN "${runtime_dumpbin}")
    if(shaders)
        list(REMOVE_ITEM files "${shaders}")
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/plugin/usd" TYPE FILE
            FILES "${shaders}" "${plugins}/plugInfo.json")
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/plugin/usd" TYPE DIRECTORY
            FILES "${plugins}/usdShaders" PATTERN "*.pdb" EXCLUDE)
    endif()
    file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE FILE FILES ${files})
    if(IS_DIRECTORY "${runtime_backend_dir}")
        # Backend companion assets are data, never source lists.
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE DIRECTORY
            FILES "${runtime_backend_dir}/" FILES_MATCHING
            PATTERN "*.hipfb" PATTERN "*.bc" PATTERN ".cache" EXCLUDE PATTERN ".data" EXCLUDE)
    endif()
    if(runtime_usd_dir AND EXISTS "${runtime_usd_dir}/usd/plugInfo.json")
        file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE DIRECTORY
            FILES "${runtime_usd_dir}/usd" PATTERN "*.pdb" EXCLUDE)
    endif()
endfunction()
psycles_install_runtime()
