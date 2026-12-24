psycles_device_component(light
    area_light.cpp
    area_light_sampling.cpp
    triangle_light_sampling.cpp)

psycles_engine_component(light_services
    environment.cpp
    light_distribution.cpp
    light_tree.cpp
    light_tree_importance.cpp
    lighting.cpp)
