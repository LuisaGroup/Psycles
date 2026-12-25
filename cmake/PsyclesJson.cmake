# Keep the scene readers usable without the device runtime. LuisaCompute
# may also build yyjson for its own use. Its exported ABI stays private to it.
set(PSYCLES_YYJSON_SOURCE_DIR "" CACHE PATH
    "Optional yyjson source tree or the directory containing yyjson.c and yyjson.h")

function(psycles_select_yyjson)
    if(PSYCLES_YYJSON_SOURCE_DIR)
        set(candidates "${PSYCLES_YYJSON_SOURCE_DIR}")
    else()
        # Respect an installed static package, including toolchain packages.
        if(NOT TARGET yyjson::yyjson)
            find_package(yyjson CONFIG QUIET)
        endif()
        if(TARGET yyjson::yyjson)
            get_target_property(kind yyjson::yyjson TYPE)
            if(kind STREQUAL "STATIC_LIBRARY")
                set(_psycles_json_target yyjson::yyjson PARENT_SCOPE)
                return()
            endif()
        endif()
        set(candidates)
        foreach(tree IN ITEMS
                "${_psycles_luisa_source_dir}" "${psycles_luisa_compute_SOURCE_DIR}"
                "${PSYCLES_LUISA_DIR}" "${PSYCLES_LUISA_SUBMODULE_DIR}"
                "${PROJECT_SOURCE_DIR}/LuisaCompute")
            if(tree)
                list(APPEND candidates "${tree}/src/ext/yyjson")
            endif()
        endforeach()
    endif()
    foreach(candidate IN LISTS candidates)
        if(EXISTS "${candidate}/src/yyjson.c")
            set(candidate "${candidate}/src")
        endif()
        if(EXISTS "${candidate}/yyjson.c" AND EXISTS "${candidate}/yyjson.h")
            # Compile the C source directly. This does not configure Luisa,
            # inherit YYJSON_IMPORTS, or change BUILD_SHARED_LIBS for the project.
            add_library(psycles_yyjson STATIC "${candidate}/yyjson.c" "${candidate}/yyjson.h")
            set_target_properties(psycles_yyjson PROPERTIES
                POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
            target_include_directories(psycles_yyjson SYSTEM PUBLIC "${candidate}")
            set(_psycles_json_target psycles_yyjson PARENT_SCOPE)
            return()
        endif()
    endforeach()
    if(PSYCLES_YYJSON_SOURCE_DIR)
        message(FATAL_ERROR "PSYCLES_YYJSON_SOURCE_DIR must provide yyjson.c and yyjson.h")
    endif()
endfunction()

function(psycles_link_json_readers)
    if(NOT _psycles_json_target)
        if(TARGET psycles_bridge_blender_import)
            message(FATAL_ERROR "Blender import needs static yyjson. Set yyjson_DIR to a "
                "static package or set PSYCLES_YYJSON_SOURCE_DIR to a yyjson checkout.")
        endif()
        message(STATUS "Static yyjson unavailable. Smaray curve render settings require "
            "a static yyjson package or PSYCLES_YYJSON_SOURCE_DIR.")
        return()
    endif()
    get_target_property(kind "${_psycles_json_target}" TYPE)
    if(NOT kind STREQUAL "STATIC_LIBRARY")
        message(FATAL_ERROR "The scene JSON reader must be statically linked")
    endif()
    message(STATUS "Psycles private static JSON reader: ${_psycles_json_target}")
    target_link_libraries(psycles_bridge_smaray PRIVATE "${_psycles_json_target}")
    target_compile_definitions(psycles_bridge_smaray PRIVATE PSYCLES_SMARAY_HAS_YYJSON=1)
    if(TARGET psycles_bridge_blender_import)
        target_link_libraries(psycles_bridge_blender_import PRIVATE "${_psycles_json_target}")
    endif()
endfunction()
