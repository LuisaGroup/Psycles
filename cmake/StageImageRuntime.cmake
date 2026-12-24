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
set(available)
foreach(directory IN LISTS directories)
    file(GLOB dlls LIST_DIRECTORIES FALSE "${directory}/*.dll")
    list(APPEND available ${dlls})
endforeach()
file(GET_RUNTIME_DEPENDENCIES
    LIBRARIES ${IMAGE_DLLS}
    DIRECTORIES ${directories}
    RESOLVED_DEPENDENCIES_VAR dependencies
    UNRESOLVED_DEPENDENCIES_VAR missing
    PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-"
    POST_INCLUDE_FILES ${available}
    POST_EXCLUDE_REGEXES ".*")
if(missing)
    message(WARNING "Unresolved image DLL dependencies: ${missing}")
endif()
list(APPEND dependencies ${IMAGE_DLLS})
list(REMOVE_DUPLICATES dependencies)
file(MAKE_DIRECTORY "${DESTINATION}")
foreach(dll IN LISTS dependencies)
    cmake_path(GET dll FILENAME name)
    file(COPY_FILE "${dll}" "${DESTINATION}/${name}" ONLY_IF_DIFFERENT)
endforeach()
