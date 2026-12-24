add_subdirectory(sppm)

psycles_engine_component(caustics
    caustics/manifold.cpp
    caustics/manifold_walk_core.cpp
    caustics/registry.cpp
    caustics/mnee.cpp
    caustics/sms.cpp)

psycles_engine_component(direct_lighting
    direct/consumer.cpp
    direct/nee.cpp
    direct/nee_analytic.cpp
    direct/nee_emissive_mesh.cpp
    direct/nee_environment.cpp
    direct/task.cpp
    direct/trace.cpp
    direct/transport.cpp)

psycles_engine_component(nrc
    nrc/budget.cpp
    nrc/online.cpp
    nrc/surface.cpp
    nrc/training.cpp)

psycles_engine_component(surface_transport
    surface/curve_geometry.cpp
    surface/curve_primitive.cpp
    surface/geometry.cpp
    surface/primitive_material.cpp
    surface/shader_geometry.cpp
    surface/shader_scatter.cpp
    surface/subsurface.cpp
    surface/subsurface_intersection.cpp
    surface/subsurface_random_walk_component.cpp
    surface/subsurface_state.cpp
    surface/surface_emission.cpp
    surface/surface_geometry.cpp
    surface/surface_shading.cpp
    surface/triangle_geometry.cpp
    surface/triangle_primitive.cpp)

psycles_engine_component(transport
    background_event.cpp
    background_portal.cpp
    bidir_common.cpp
    bidir_light.cpp
    bidir_surface.cpp
    bidir_wavefront.cpp
    bounce_random.cpp
    bounce_setup.cpp
    closest_event.cpp
    emissive_triangle.cpp
    environment_light.cpp
    forward_light.cpp
    scene_traversal.cpp)

psycles_engine_component(volume_transport
    volume/boundary.cpp
    volume/direct_light.cpp
    volume/environment_light.cpp
    volume/heterogeneous_volume.cpp
    volume/majorant_provider.cpp
    volume/mesh_light.cpp
    volume/random.cpp
    volume/segment.cpp
    volume/shadow.cpp
    volume/state.cpp)
