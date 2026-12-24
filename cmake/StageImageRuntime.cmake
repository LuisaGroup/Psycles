# Script mode only. Imported targets describe direct DLLs, but the codec
# DLLs behind OpenImageIO often aren't exported as CMake link dependencies.
cmake_minimum_required(VERSION 3.26)
if(POLICY CMP0207)
    cmake_policy(SET CMP0207 NEW)
endif()

set(directories)
foreach(dll IN LISTS IMAGE_DLLS)
    cmake_path(GET dll PARENT_PATH directory)
    list(APPEND directories "${directory}")
endforeach()
list(REMOVE_DUPLICATES directories)

# Restrict resolution and copying to the selected packages. In particular,
# never deploy System32 libraries or unrelated files from a developer PATH.
# Resolve only the transitive imports in those directories. A package
# directory may contain hundreds of unrelated binaries, or literal regex
# metacharacters such as the parentheses in Program Files (x86).
set(package_paths)
foreach(directory IN LISTS directories)
    set(pattern "${directory}")
    foreach(meta IN ITEMS "." "+" "(" ")" "[" "]" "^" "$" "|")
        string(REPLACE "${meta}" "\\${meta}" pattern "${pattern}")
    endforeach()
    list(APPEND package_paths "^${pattern}/[^/]+$")
endforeach()
set(dependencies)
if(IMAGE_DLLS)
    file(GET_RUNTIME_DEPENDENCIES
        LIBRARIES ${IMAGE_DLLS}
        DIRECTORIES ${directories}
        RESOLVED_DEPENDENCIES_VAR dependencies
        UNRESOLVED_DEPENDENCIES_VAR missing
        PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-"
        POST_INCLUDE_REGEXES ${package_paths}
        POST_EXCLUDE_REGEXES ".*")
    if(missing)
        message(WARNING "Unresolved image DLL dependencies: ${missing}")
    endif()
    list(APPEND dependencies ${IMAGE_DLLS})
endif()

# Do not overwrite a codec already selected by OIIO in a different SDK.
# A static zlib installation normally has no DLL next to the import library.
if(ZLIB_IMPORT)
    cmake_path(GET ZLIB_IMPORT PARENT_PATH libdir)
    cmake_path(GET ZLIB_IMPORT STEM LAST_ONLY stem)
    find_file(zlib_dll NAMES "${stem}.dll" zlib1.dll
        PATHS "${libdir}/../bin" "${libdir}" NO_DEFAULT_PATH NO_CACHE)
    if(zlib_dll)
        cmake_path(GET zlib_dll FILENAME zlib_name)
        set(names ${dependencies})
        list(TRANSFORM names REPLACE "^.*/" "")
        if(NOT zlib_name IN_LIST names)
            list(APPEND dependencies "${zlib_dll}")
        endif()
    endif()
endif()
list(REMOVE_DUPLICATES dependencies)
file(MAKE_DIRECTORY "${DESTINATION}")
foreach(dll IN LISTS dependencies)
    cmake_path(GET dll FILENAME name)
    file(COPY_FILE "${dll}" "${DESTINATION}/${name}" ONLY_IF_DIFFERENT)
endforeach()
