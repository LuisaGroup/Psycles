add_subdirectory(bsdf)

psycles_engine_component(bidir
    bidir/common.cpp
    bidir/history.cpp
    bidir/connection_surface.cpp
    bidir/light.cpp
    bidir/shadow.cpp
    bidir/surface.cpp
    bidir/traversal.cpp
    bidir/wavefront.cpp)

psycles_engine_component(bssrdf
    bssrdf/intersection.cpp
    bssrdf/random_walk.cpp
    bssrdf/state.cpp
    bssrdf/transport.cpp)

psycles_engine_component(manifold
    manifold/mnee.cpp
    manifold/registry.cpp
    manifold/sms.cpp
    manifold/task.cpp
    manifold/walk.cpp)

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
    nrc/cooperative.cpp
    nrc/hash_optimizer.cpp
    nrc/online.cpp
    nrc/portable.cpp
    nrc/surface.cpp
    nrc/training.cpp)

psycles_engine_component(path_events
    events/background_event.cpp
    events/background_portal.cpp
    events/bounce_random.cpp
    events/bounce_setup.cpp
    events/closest_event.cpp
    events/emissive_triangle.cpp
    events/environment_light.cpp
    events/forward_light.cpp
    events/primary_closest.cpp)

psycles_engine_component(photon
    photon/buffers.cpp
    photon/emit.cpp
    photon/map.cpp
    photon/volume.cpp)

psycles_engine_component(surface_transport
    surface/curve_geometry.cpp
    surface/curve_primitive.cpp
    surface/geometry.cpp
    surface/partitioned_bsdf.cpp
    surface/population.cpp
    surface/primitive_material.cpp
    surface/ray_portal.cpp
    surface/shader_geometry.cpp
    surface/shader_scatter.cpp
    surface/surface_emission.cpp
    surface/surface_geometry.cpp
    surface/surface_shading.cpp
    surface/triangle_geometry.cpp
    surface/triangle_primitive.cpp)

psycles_engine_component(traversal
    traversal/scene.cpp)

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
