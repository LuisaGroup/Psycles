# The USD shader discovery module and schema data are located relative to
# the USD libraries. The loader finds the module by name, outside the import
# table. Keep these paths consistent in installed and build-tree runtimes.
function(psycles_usd_shaders sdk output)
    set(shaders)
    if(sdk)
        foreach(name IN ITEMS usdShaders.dll usdShaders.so libusdShaders.so
                usdShaders.dylib libusdShaders.dylib)
            set(path "${sdk}/../plugin/usd/${name}")
            if(EXISTS "${path}")
                file(REAL_PATH "${path}" shaders)
                break()
            endif()
        endforeach()
    endif()
    set(${output} "${shaders}" PARENT_SCOPE)
endfunction()

function(psycles_deploy_usd_resources action bin sdk shaders)
    if(NOT sdk)
        return()
    endif()
    if(NOT EXISTS "${sdk}/usd/plugInfo.json")
        message(FATAL_ERROR "Missing OpenUSD schema resources under ${sdk}/usd")
    endif()
    file(${action} "${sdk}/usd" DESTINATION "${bin}" PATTERN "*.pdb" EXCLUDE)
    if(shaders)
        cmake_path(GET bin PARENT_PATH prefix)
        set(plugins "${sdk}/../plugin/usd")
        set(destination "${prefix}/plugin/usd")
        # The Unix installer already relocated the module and its rpaths.
        if(WIN32)
            file(${action} "${shaders}" DESTINATION "${destination}")
        endif()
        file(${action} "${plugins}/plugInfo.json" "${plugins}/usdShaders"
            DESTINATION "${destination}" PATTERN "*.pdb" EXCLUDE)
    endif()
endfunction()
