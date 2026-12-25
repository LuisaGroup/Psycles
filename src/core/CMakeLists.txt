# The portable core can be linked without scene readers or any render backend.
add_library(psycles_host_core STATIC transform.cpp)
add_library(Psycles::host_core ALIAS psycles_host_core)
target_link_libraries(psycles_host_core PUBLIC psycles_host_headers)
