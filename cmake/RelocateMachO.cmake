# All inputs are private copies in the staging directory. Change each load
# command independently. A dylib's own install name is not a dependency.
include_guard(GLOBAL)
find_program(psycles_otool otool REQUIRED)
find_program(psycles_install_name_tool install_name_tool REQUIRED)
find_program(psycles_codesign codesign REQUIRED)

function(psycles_relocate_macho copy relative)
    cmake_path(GET copy FILENAME name)
    set(changes)
    set(identity "")
    if(name MATCHES "\\.dylib$")
        execute_process(COMMAND "${psycles_otool}" -D "${copy}"
            OUTPUT_VARIABLE ids COMMAND_ERROR_IS_FATAL ANY)
        string(REGEX MATCH "\n([^\n]+)" first_id "${ids}")
        set(identity "${CMAKE_MATCH_1}")
        list(APPEND changes -id "@loader_path/${name}")
    endif()
    execute_process(COMMAND "${psycles_otool}" -L "${copy}"
        OUTPUT_VARIABLE loads COMMAND_ERROR_IS_FATAL ANY)
    string(REPLACE "\n" ";" lines "${loads}")
    set(rewritten)
    foreach(line IN LISTS lines)
        if(NOT line MATCHES "^[ \t]+(.+) \\(compatibility version ")
            continue()
        endif()
        set(old "${CMAKE_MATCH_1}")
        if(old STREQUAL identity OR old IN_LIST rewritten OR
                old MATCHES "^/(usr/lib|System/Library)/")
            continue()
        endif()
        if(old MATCHES "\\.framework/")
            message(FATAL_ERROR "Third-party framework requires a complete framework bundle: ${old}")
        endif()
        cmake_path(GET old FILENAME dep)
        set(new "@loader_path${relative}/${dep}")
        if(NOT old STREQUAL new)
            list(APPEND changes -change "${old}" "${new}")
            list(APPEND rewritten "${old}")
        endif()
    endforeach()

    # Remove non-relocatable SDK search paths even after all load commands
    # have been made relative to their own image.
    execute_process(COMMAND "${psycles_otool}" -l "${copy}"
        OUTPUT_VARIABLE commands COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCHALL "\n[ \t]*path [^\n]+ \\(offset [0-9]+\\)" rpaths "${commands}")
    list(REMOVE_DUPLICATES rpaths)
    foreach(line IN LISTS rpaths)
        string(REGEX REPLACE "^\n[ \t]*path (.+) \\(offset [0-9]+\\)$" "\\1" path "${line}")
        if(NOT path MATCHES "^@loader_path(/|$)")
            list(APPEND changes -delete_rpath "${path}")
        endif()
    endforeach()
    if(changes)
        execute_process(COMMAND "${psycles_install_name_tool}" ${changes} "${copy}"
            COMMAND_ERROR_IS_FATAL ANY)
    endif()
    # Ad-hoc signatures allow local loading after Mach-O edits. Release
    # signing and notarization remain the distributor's responsibility.
    execute_process(COMMAND "${psycles_codesign}" --force --sign - --timestamp=none "${copy}"
        COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${psycles_codesign}" --verify --strict "${copy}"
        COMMAND_ERROR_IS_FATAL ANY)
endfunction()
