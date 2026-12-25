add_subdirectory(transport)

psycles_engine_component(integrator
    registry/registry.cpp
    bdpt/plugin.cpp
    debug/plugin.cpp
    direct_lighting/plugin.cpp
    gdpt/plugin.cpp
    gdpt/poisson.cpp
    mmlt/plugin.cpp
    nrc/plugin.cpp
    path/cache.cpp
    path/plugin.cpp
    pssmlt/plugin.cpp
    restir_pt/candidates.cpp
    restir_pt/plugin.cpp
    sppm/plugin.cpp
    veach_mlt/plugin.cpp)
