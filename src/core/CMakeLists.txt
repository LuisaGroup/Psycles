# The portable core can be linked without scene readers or any render backend.
add_library(psycles_core_objects OBJECT transform.cpp)
target_link_libraries(psycles_core_objects PRIVATE psycles_host_headers)
add_library(psycles_host_core STATIC $<TARGET_OBJECTS:psycles_core_objects>)
add_library(Psycles::host_core ALIAS psycles_host_core)
target_link_libraries(psycles_host_core PUBLIC psycles_host_headers)
