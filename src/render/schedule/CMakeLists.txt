psycles_engine_component(memory
    memory/attribute_residency.cpp
    memory/oidn3_readback.cpp
    memory/render_memory.cpp)

psycles_engine_component(ooc
    memory/ooc/accel_archive.cpp
    memory/ooc/accel_cache.cpp
    memory/ooc/instance_partition_cache.cpp
    memory/ooc/instance_trace.cpp)

psycles_engine_component(queues
    queues/buffer_clear.cpp
    queues/caustics_queue.cpp
    queues/direct_light_queue.cpp
    queues/shadow_storage.cpp
    queues/surface_buckets.cpp
    queues/surface_queue.cpp)

psycles_engine_component(schedule
    coro/frame_io.cpp
    env_config.cpp
    executor.cpp
    kernel.cpp
    path_program.cpp
    pipeline.cpp
    renderer.cpp
    session.cpp
    setup.cpp)

psycles_engine_component(vt
    memory/vt/cache.cpp
    memory/vt/cache_async.cpp
    memory/vt/cache_bc.cpp
    memory/vt/cache_decode.cpp
    memory/vt/cache_device.cpp
    memory/vt/cache_formats.cpp
    memory/vt/cache_gpu_bc.cpp
    memory/vt/cache_gpu_bc6h.cpp
    memory/vt/cache_gpu_bc7.cpp
    memory/vt/cache_mipmap.cpp
    memory/vt/cache_prepack.cpp
    memory/vt/cache_service.cpp
    memory/vt/cache_staging.cpp
    memory/vt/commit.cpp
    memory/vt/preflight.cpp
    memory/vt/prepare.cpp
    memory/vt/ptex_layout.cpp)
