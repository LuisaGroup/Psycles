#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(PSYCLES_CAPI_BUILD)
#    define PSYCLES_CAPI_EXPORT __declspec(dllexport)
#  else
#    define PSYCLES_CAPI_EXPORT __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define PSYCLES_CAPI_EXPORT __attribute__((visibility("default")))
#else
#  define PSYCLES_CAPI_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define PSYCLES_CORE_CAPI_VERSION 1u

#define PSYCLES_CORE_SCHEDULER_AUTO 0xFFFFFFFFu
#define PSYCLES_CORE_SCHEDULER_MEGAKERNEL 0u
#define PSYCLES_CORE_SCHEDULER_MEGAKERNEL_PER_SAMPLE 1u
#define PSYCLES_CORE_SCHEDULER_WAVEFRONT 2u
#define PSYCLES_CORE_SCHEDULER_WAVEFRONT_GRAPH 3u
#define PSYCLES_CORE_SCHEDULER_WAVEFRONT_STAGED 4u
#define PSYCLES_CORE_SCHEDULER_PERSISTENT 5u

#define PSYCLES_CORE_PROJECTION_PERSPECTIVE 0u
#define PSYCLES_CORE_PROJECTION_ORTHOGRAPHIC 1u
#define PSYCLES_CORE_PROJECTION_PANORAMA 2u

#define PSYCLES_CORE_SENSOR_FIT_AUTO 0u
#define PSYCLES_CORE_SENSOR_FIT_HORIZONTAL 1u
#define PSYCLES_CORE_SENSOR_FIT_VERTICAL 2u

#define PSYCLES_CORE_PIXEL_FILTER_BOX 0u
#define PSYCLES_CORE_PIXEL_FILTER_GAUSSIAN 1u
#define PSYCLES_CORE_PIXEL_FILTER_BLACKMAN_HARRIS 2u

#define PSYCLES_CORE_SPECTRUM_SRGB 0u
#define PSYCLES_CORE_SPECTRUM_XYZ3 1u
#define PSYCLES_CORE_SPECTRUM_HERO_4 2u
#define PSYCLES_CORE_SPECTRUM_HERO_8 3u
#define PSYCLES_CORE_SPECTRUM_ONE 4u

#define PSYCLES_CORE_SAMPLER_TABULATED_SOBOL 0u
#define PSYCLES_CORE_SAMPLER_SOBOL_BURLEY 1u
#define PSYCLES_CORE_SAMPLER_PMJ02BN 2u
#define PSYCLES_CORE_SAMPLER_INDEPENDENT 3u

#define PSYCLES_CORE_CAUSTICS_NONE 0u
#define PSYCLES_CORE_CAUSTICS_MNEE 1u
#define PSYCLES_CORE_CAUSTICS_SMS 2u

#define PSYCLES_CORE_VIEWPORT_STATE_IDLE 0u
#define PSYCLES_CORE_VIEWPORT_STATE_COMPILING 1u
#define PSYCLES_CORE_VIEWPORT_STATE_RENDERING 2u
#define PSYCLES_CORE_VIEWPORT_STATE_DONE 3u
#define PSYCLES_CORE_VIEWPORT_STATE_CANCELLED 4u
#define PSYCLES_CORE_VIEWPORT_STATE_FAILED 5u

typedef struct PsyclesCoreEngine PsyclesCoreEngine;
typedef struct PsyclesCoreSceneBuilder PsyclesCoreSceneBuilder;
typedef struct PsyclesCoreScene PsyclesCoreScene;
typedef struct PsyclesCoreSession PsyclesCoreSession;
typedef struct PsyclesCoreViewportTask PsyclesCoreViewportTask;

typedef struct PsyclesCoreEngineConfig {
    const char *cache_dir;
    uint32_t scheduler;
    uint32_t wavefront_frame_capacity;
    uint32_t wavefront_execution_block_size;
    uint8_t enable_fast_math;
    uint8_t staged_surface_sorting;
    uint8_t staged_direct_light_queue;
    uint8_t dynamic_material_parameters;
} PsyclesCoreEngineConfig;

typedef struct PsyclesCoreCameraDesc {
    uint32_t projection;
    uint32_t sensor_fit;
    float transform[16];
    float field_of_view;
    float horizontal_field_of_view;
    float orthographic_scale;
    float lens_shift_x;
    float lens_shift_y;
    float near_clip;
    float far_clip;
    float aperture_radius;
    float focal_distance;
    uint32_t aperture_blades;
    float aperture_rotation;
    float aperture_ratio;
} PsyclesCoreCameraDesc;

typedef struct PsyclesCoreMeshDesc {
    const char *name;
    const float *positions_xyz;
    size_t vertex_count;
    const float *normals_xyz;
    size_t normal_count;
    const float *uvs_xy;
    size_t uv_count;
    const uint32_t *triangles_u32;
    size_t triangle_count;
    const uint32_t *triangle_material_slots;
    const uint64_t *material_ids;
    size_t material_slot_count;
} PsyclesCoreMeshDesc;

typedef struct PsyclesCoreRenderParams {
    uint32_t width;
    uint32_t height;
    uint32_t window_x;
    uint32_t window_y;
    uint32_t window_width;
    uint32_t window_height;
    uint32_t seed;
    uint8_t transparent_background;
    uint8_t pixel_filter;
    float filter_width;
    uint8_t spectrum_model;
    uint8_t sampler_model;
    uint8_t caustics_method;
    uint8_t sms_unbiased;
    uint32_t sms_max_trials;
} PsyclesCoreRenderParams;

typedef struct PsyclesCoreSceneUpdateStats {
    uint8_t updated;
    uint8_t requires_session_reset;
    uint8_t blas_rebuilt;
    uint8_t tlas_rebuilt;
    uint8_t lights_rebuilt;
    uint8_t materials_rebuilt;
    uint64_t blas_build_count;
    uint64_t tlas_build_count;
    uint64_t new_revision;
} PsyclesCoreSceneUpdateStats;

typedef struct PsyclesCoreViewportStatus {
    uint32_t state;
    uint32_t rendered_samples;
    uint32_t target_samples;
    uint32_t width;
    uint32_t height;
    uint64_t frame_generation;
    uint8_t is_finished;
} PsyclesCoreViewportStatus;

PSYCLES_CAPI_EXPORT uint32_t psycles_core_capi_version(void);

PSYCLES_CAPI_EXPORT uint32_t psycles_core_probe_backends(
    const char *runtime_dir,
    char *out_csv,
    size_t out_cap);

PSYCLES_CAPI_EXPORT PsyclesCoreEngine *psycles_core_engine_create(
    const char *runtime_dir,
    const char *backend_name,
    const PsyclesCoreEngineConfig *cfg,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT void psycles_core_engine_destroy(
    PsyclesCoreEngine *engine);

PSYCLES_CAPI_EXPORT PsyclesCoreSceneBuilder *
psycles_core_scene_builder_create(void);

PSYCLES_CAPI_EXPORT void psycles_core_scene_builder_destroy(
    PsyclesCoreSceneBuilder *builder);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_add_diffuse_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float roughness);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_add_emissive_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float strength);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_set_background_color(
    PsyclesCoreSceneBuilder *builder,
    float r,
    float g,
    float b,
    float strength);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_add_pbr_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float metallic,
    float roughness,
    float ior,
    float transmission,
    float dispersion_abbe,
    float emission_r,
    float emission_g,
    float emission_b,
    float emission_strength);

PSYCLES_CAPI_EXPORT uint64_t
psycles_core_scene_builder_add_dispersive_glass_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float roughness,
    float ior,
    float abbe_number);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_add_conductor_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float base_r,
    float base_g,
    float base_b,
    float edge_r,
    float edge_g,
    float edge_b,
    float roughness);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_add_thin_film_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float roughness,
    float base_ior,
    float film_thickness_nm,
    float film_ior,
    uint8_t metallic_substrate);

PSYCLES_CAPI_EXPORT uint64_t
psycles_core_scene_builder_add_principled_volume_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float density,
    float anisotropy,
    float absorption_r,
    float absorption_g,
    float absorption_b);

PSYCLES_CAPI_EXPORT uint64_t
psycles_core_scene_builder_add_random_walk_sss_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float scale,
    float radius_r,
    float radius_g,
    float radius_b,
    float ior,
    float roughness);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_add_mesh(
    PsyclesCoreSceneBuilder *builder,
    const PsyclesCoreMeshDesc *mesh);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_add_instance(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    uint64_t geometry_id,
    const float *transform_col_major_16);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_add_point_light(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float x,
    float y,
    float z,
    float r,
    float g,
    float b,
    float power,
    float radius);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_add_area_light(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    const float *transform_col_major_16,
    float r,
    float g,
    float b,
    float power,
    float size_x,
    float size_y);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_builder_set_camera(
    PsyclesCoreSceneBuilder *builder,
    const PsyclesCoreCameraDesc *camera);

PSYCLES_CAPI_EXPORT PsyclesCoreScene *psycles_core_scene_compile(
    PsyclesCoreEngine *engine,
    PsyclesCoreSceneBuilder *builder,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_scene_set_camera(
    PsyclesCoreScene *scene,
    uint64_t camera_id,
    const PsyclesCoreCameraDesc *camera,
    PsyclesCoreSceneUpdateStats *out_stats,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_scene_set_instance_transform(
    PsyclesCoreScene *scene,
    uint64_t instance_id,
    const float *transform_col_major_16,
    PsyclesCoreSceneUpdateStats *out_stats,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_scene_set_diffuse_material_color(
    PsyclesCoreScene *scene,
    uint64_t material_id,
    float r,
    float g,
    float b,
    PsyclesCoreSceneUpdateStats *out_stats,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_scene_set_point_light(
    PsyclesCoreScene *scene,
    uint64_t light_id,
    float x,
    float y,
    float z,
    float r,
    float g,
    float b,
    float power,
    float radius,
    PsyclesCoreSceneUpdateStats *out_stats,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_blas_build_count(
    const PsyclesCoreScene *scene);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_scene_tlas_build_count(
    const PsyclesCoreScene *scene);

PSYCLES_CAPI_EXPORT void psycles_core_scene_destroy(PsyclesCoreScene *scene);

PSYCLES_CAPI_EXPORT PsyclesCoreSession *psycles_core_session_create(
    PsyclesCoreEngine *engine,
    PsyclesCoreScene *scene,
    const PsyclesCoreRenderParams *params,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_session_update_camera(
    PsyclesCoreSession *session,
    const PsyclesCoreCameraDesc *camera,
    const PsyclesCoreRenderParams *params,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_session_reset(
    PsyclesCoreSession *session,
    const PsyclesCoreRenderParams *params,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_session_render_samples(
    PsyclesCoreSession *session,
    uint32_t sample_first,
    uint32_t sample_count,
    uint32_t total_samples,
    uint8_t flip_y,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_session_get_combined_rgba(
    const PsyclesCoreSession *session,
    const float **out_ptr,
    uint32_t *out_width,
    uint32_t *out_height);

PSYCLES_CAPI_EXPORT uint64_t psycles_core_session_executor_build_count(
    const PsyclesCoreSession *session);

PSYCLES_CAPI_EXPORT void psycles_core_session_cancel(
    PsyclesCoreSession *session);

PSYCLES_CAPI_EXPORT void psycles_core_session_destroy(
    PsyclesCoreSession *session);

PSYCLES_CAPI_EXPORT PsyclesCoreViewportTask *psycles_core_viewport_start(
    PsyclesCoreSession *session,
    uint32_t target_samples,
    uint32_t start_samples,
    uint8_t flip_y,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_viewport_request_camera(
    PsyclesCoreViewportTask *task,
    const PsyclesCoreCameraDesc *camera,
    const PsyclesCoreRenderParams *params,
    uint32_t target_samples,
    uint32_t start_samples);

PSYCLES_CAPI_EXPORT int psycles_core_viewport_poll(
    const PsyclesCoreViewportTask *task,
    PsyclesCoreViewportStatus *out_status,
    char *err_buf,
    size_t err_cap);

PSYCLES_CAPI_EXPORT int psycles_core_viewport_copy_frame(
    const PsyclesCoreViewportTask *task,
    float *out_rgba,
    size_t out_float_cap,
    uint32_t *out_width,
    uint32_t *out_height,
    uint64_t *out_generation);

PSYCLES_CAPI_EXPORT void psycles_core_viewport_cancel(
    PsyclesCoreViewportTask *task);

PSYCLES_CAPI_EXPORT void psycles_core_viewport_wait(
    PsyclesCoreViewportTask *task);

PSYCLES_CAPI_EXPORT void psycles_core_viewport_destroy(
    PsyclesCoreViewportTask *task);

PSYCLES_CAPI_EXPORT void psycles_core_shutdown_runtime(void);

#ifdef __cplusplus
}
#endif
