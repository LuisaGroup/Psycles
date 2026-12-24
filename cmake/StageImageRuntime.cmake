# Script mode only. Cache the transitive import list, never the assumption
# that the destination still contains every one of those files.
cmake_minimum_required(VERSION 3.26)
include("${CMAKE_CURRENT_LIST_DIR}/ResolveWindowsImports.cmake")

if(NOT DESTINATION)
    message(FATAL_ERROR "StageImageRuntime requires a destination directory")
endif()
string(SHA256 key "${IMAGE_DLLS}|${ZLIB_IMPORT}|${EXTRA_DIRS}|${DUMPBIN}")
set(refresh TRUE)
if(MANIFEST AND EXISTS "${MANIFEST}")
    file(STRINGS "${MANIFEST}" dependencies ENCODING UTF-8)
    if(dependencies)
        list(POP_FRONT dependencies cached_key)
        if(cached_key STREQUAL key)
            set(refresh FALSE)
            foreach(input IN ITEMS "${CMAKE_CURRENT_LIST_FILE}"
                    "${CMAKE_CURRENT_LIST_DIR}/ResolveWindowsImports.cmake"
                    ${dependencies} ${ZLIB_IMPORT})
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
    foreach(dll IN LISTS IMAGE_DLLS)
        cmake_path(GET dll PARENT_PATH directory)
        list(APPEND directories "${directory}")
    endforeach()
    if(ZLIB_IMPORT)
        # FindZLIB's UNKNOWN target can be static or an import library.
        # Read the COFF member name, including debug and nonstandard names.
        # A static archive requires no deployment.
        file(STRINGS "${ZLIB_IMPORT}" zlib_name
            REGEX "^[A-Za-z0-9_.+-]+\\.[dD][lL][lL]$" LIMIT_COUNT 1)
        if(zlib_name)
            cmake_path(GET ZLIB_IMPORT PARENT_PATH libdir)
            list(APPEND directories "${libdir}/../bin" "${libdir}")
            # An image SDK can depend on this same DLL. Resolve it once,
            # using the same provider for image decoding and PBRT.
            find_file(zlib_dll NAMES "${zlib_name}"
                PATHS ${directories} ${EXTRA_DIRS} NO_DEFAULT_PATH NO_CACHE)
            if(NOT zlib_dll)
                message(FATAL_ERROR "Missing ${zlib_name} imported by ${ZLIB_IMPORT}. Check PSYCLES_WINDOWS_RUNTIME_DIRS.")
            endif()
            list(APPEND IMAGE_DLLS "${zlib_dll}")
        endif()
    endif()
    psycles_resolve_windows_imports(dependencies
        LIBRARIES ${IMAGE_DLLS} DIRECTORIES ${directories} ${EXTRA_DIRS} DUMPBIN "${DUMPBIN}")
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
