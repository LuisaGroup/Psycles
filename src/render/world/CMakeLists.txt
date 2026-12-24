psycles_device_component(geometry
    geometry/curve_intersection.cpp
    geometry/curve_ribbon_component.cpp
    geometry/triangle_surface_component.cpp)

psycles_engine_component(world
    accel.cpp
    ambient_occlusion.cpp
    analytic_light.cpp
    bindings.cpp
    bsdf_tables.cpp
    caustics_upload.cpp
    curve.cpp
    delta_sync.cpp
    displacement.cpp
    displacement_plan.cpp
    generated_coordinates.cpp
    geometry.cpp
    geometry_upload.cpp
    image_decode.cpp
    images_upload.cpp
    indexed_quads.cpp
    instances_upload.cpp
    light_sampling.cpp
    light_tree.cpp
    lights_upload.cpp
    mesh_light.cpp
    scene.cpp
    shader_scene.cpp
    subsurface.cpp
    tangent_space.cpp
    upload.cpp
    volume_majorant.cpp
    volume_majorant_prepass.cpp
    volume_metadata.cpp)

target_include_directories(psycles_world_objects SYSTEM PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/mikktspace")
