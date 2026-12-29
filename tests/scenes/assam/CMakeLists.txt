# Standalone geometry generator used only by generate_assam_scene.py.
cmake_minimum_required(VERSION 3.20)
project(AssamCitrus LANGUAGES CXX)

add_executable(pack_citrus pack.cpp)
target_compile_features(pack_citrus PRIVATE cxx_std_20)

add_custom_target(cells
    COMMAND pack_citrus "${CMAKE_CURRENT_BINARY_DIR}"
    BYPRODUCTS segments.cell whole.cell slab.cell
    VERBATIM)
