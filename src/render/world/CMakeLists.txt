psycles_device_component(geometry
    geometry/curve_intersection.cpp
    geometry/curve_ribbon_component.cpp
    geometry/phasetree_intersection.cpp
    geometry/triangle_surface_component.cpp)

psycles_engine_component(world_shaders
    shaders/geometry.cpp
    shaders/objects.cpp
    shaders/scene.cpp)

psycles_engine_component(world
    accel.cpp
    ambient_occlusion.cpp
    bindings.cpp
    bsdf_tables.cpp
    thin_film_table_5_2_1.cpp
    caustics_upload.cpp
    curve.cpp
    delta_sync.cpp
    displacement.cpp
    displacement_plan.cpp
    generated_coordinates.cpp
    geometry.cpp
    geometry/curve_access.cpp
    geometry_upload.cpp
    image_decode.cpp
    images_upload.cpp
    indexed_quads.cpp
    instances_upload.cpp
    lights/analytic.cpp
    lights/environment.cpp
    lights/mesh.cpp
    lights/sampling.cpp
    lights/tree_upload.cpp
    lights/upload.cpp
    phasetree.cpp
    scene.cpp
    subsurface.cpp
    tangent_space.cpp
    upload.cpp
    volume_majorant.cpp
    volume_majorant_prepass.cpp
    volume_metadata.cpp)

# Only the tangent generator consumes these non-DSL headers.
set_source_files_properties(tangent_space.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/third_party/mikktspace"
    SKIP_PRECOMPILE_HEADERS ON)
