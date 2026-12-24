# Only these emitters require the device DSL. Host compilation is owned by PsyclesHost.
psycles_device_component(device_svm
    svm/device/interpreter.cpp
    svm/device/translator.cpp)

psycles_device_component(direct
    direct/jit_analysis.cpp
    direct/shadow_dce.cpp
    direct/structural_dedup.cpp
    direct/translator.cpp)

psycles_device_component(lowering
    lowering/op_dispatch.cpp
    lowering/translator.cpp)

if(PSYCLES_ENABLE_OSL)
    psycles_device_component(osl_compiler
        osl/device/compile.cpp)
endif()
