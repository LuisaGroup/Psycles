# Script mode only. Cache the transitive import list, never the assumption
# that the destination still contains every one of those files.
cmake_minimum_required(VERSION 3.26)
include("${CMAKE_CURRENT_LIST_DIR}/ResolveWindowsImports.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/UsdRuntime.cmake")

if(NOT INPUTS OR NOT DESTINATION)
    message(FATAL_ERROR "StageWindowsRuntime requires generated inputs and a destination directory")
endif()
include("${INPUTS}")
set(dlls ${image_dlls})
foreach(dll IN LISTS linked_dlls)
    if(NOT dll)
        continue()
    endif()
    cmake_path(GET dll PARENT_PATH directory)
    # The consumer graph includes first-party outputs, which need not yet
    # exist. Never use the build tree as a source, even during a repair.
    cmake_path(COMPARE "${directory}" EQUAL "${build_output}" built_here)
    if(NOT built_here)
        list(APPEND dlls "${dll}")
    endif()
endforeach()
psycles_usd_shaders("${usd_dir}" shaders)
if(shaders)
    list(APPEND dlls "${shaders}")
endif()
list(REMOVE_DUPLICATES dlls)
string(SHA256 key "${dlls}|${zlib_import}|${extra_dirs}|${dumpbin}")
set(refresh TRUE)
if(MANIFEST AND EXISTS "${MANIFEST}")
    file(STRINGS "${MANIFEST}" dependencies ENCODING UTF-8)
    if(dependencies)
        list(POP_FRONT dependencies cached_key)
        if(cached_key STREQUAL key)
            set(refresh FALSE)
            foreach(input IN ITEMS "${CMAKE_CURRENT_LIST_FILE}"
                    "${CMAKE_CURRENT_LIST_DIR}/ResolveWindowsImports.cmake"
                    "${CMAKE_CURRENT_LIST_DIR}/UsdRuntime.cmake"
                    ${dlls} ${dependencies} ${zlib_import})
                if(NOT EXISTS "${input}" OR "${input}" IS_NEWER_THAN "${MANIFEST}")
                    set(refresh TRUE)
                    break()
                endif()
            endforeach()
        endif()
    endif()
endif()

if(refresh)
    set(directories)
    foreach(dll IN LISTS dlls)
        cmake_path(GET dll PARENT_PATH directory)
        list(APPEND directories "${directory}")
    endforeach()
    if(zlib_import)
        # FindZLIB's UNKNOWN target can be static or an import library.
        # Read the COFF member name, including debug and nonstandard names.
        # A static archive requires no deployment.
        file(STRINGS "${zlib_import}" zlib_name
            REGEX "^[A-Za-z0-9_.+-]+\\.[dD][lL][lL]$" LIMIT_COUNT 1)
        if(zlib_name)
            cmake_path(GET zlib_import PARENT_PATH libdir)
            list(APPEND directories "${libdir}/../bin" "${libdir}")
            # An image SDK can depend on this same DLL. Resolve it once,
            # using the same provider for image decoding and PBRT.
            find_file(zlib_dll NAMES "${zlib_name}"
                PATHS ${directories} ${extra_dirs} NO_DEFAULT_PATH NO_CACHE)
            if(NOT zlib_dll)
                message(FATAL_ERROR "Missing ${zlib_name} imported by ${zlib_import}. Check PSYCLES_RUNTIME_DIRS.")
            endif()
            list(APPEND dlls "${zlib_dll}")
        endif()
    endif()
    psycles_resolve_windows_imports(dependencies
        LIBRARIES ${dlls} DIRECTORIES ${directories} ${extra_dirs} DUMPBIN "${dumpbin}")
    if(shaders)
        list(REMOVE_ITEM dependencies "${shaders}")
    endif()
    if(MANIFEST)
        list(JOIN dependencies "\n" lines)
        file(WRITE "${MANIFEST}.tmp" "${key}\n${lines}\n")
        file(RENAME "${MANIFEST}.tmp" "${MANIFEST}")
    endif()
endif()

file(MAKE_DIRECTORY "${DESTINATION}")
foreach(dll IN LISTS dependencies)
    cmake_path(GET dll FILENAME name)
    file(COPY_FILE "${dll}" "${DESTINATION}/${name}" ONLY_IF_DIFFERENT)
endforeach()
psycles_deploy_usd_resources(COPY "${DESTINATION}" "${usd_dir}" "${shaders}")
