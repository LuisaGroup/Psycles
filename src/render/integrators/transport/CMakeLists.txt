add_subdirectory(lighting)
add_subdirectory(surface)
add_subdirectory(volume)

psycles_device_component(phase
    phase/mixture.cpp
    phase/projection.cpp)

psycles_engine_component(bidir
    bidir/common.cpp
    bidir/history.cpp
    bidir/connection_surface.cpp
    bidir/light.cpp
    bidir/light_analytic.cpp
    bidir/shadow.cpp
    bidir/subsurface.cpp
    bidir/surface.cpp
    bidir/traversal.cpp
    bidir/wavefront.cpp)

psycles_engine_component(subsurface
    subsurface/intersection.cpp
    subsurface/random_walk.cpp
    subsurface/state.cpp
    subsurface/transport.cpp)

psycles_engine_component(manifold
    manifold/mnee.cpp
    manifold/registry.cpp
    manifold/sms.cpp
    manifold/task.cpp
    manifold/walk.cpp)

psycles_engine_component(light_mis
    mis/light.cpp)

psycles_engine_component(direct_lighting
    direct/consumer.cpp
    direct/emission.cpp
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

psycles_engine_component(traversal
    traversal/scene.cpp
    traversal/shadow_intersection.cpp)
