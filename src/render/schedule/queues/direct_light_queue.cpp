#include "direct_light_queue_impl.h"

namespace psycles::render::detail {

DirectLightTaskQueueBinding
make_direct_light_task_queue_impl(
    luisa::compute::Device &device, DirectLightTaskEvaluator evaluator,
    std::uint32_t capacity, std::uint32_t execution_block_size,
    const luisa::compute::ShaderOption &shader_option,
    bool fuse_unoccluded_shadow,
    std::shared_ptr<const ShadowIntersectionBatchStorage> shadow_storage = {},
    bool may_have_shade_shadow = true,
    bool may_continue_shadow = true,
    std::span<const std::string_view> producer_continuations = {},
    std::shared_ptr<VirtualTextureCache> vt_cache = {},
    std::optional<std::uint32_t> shadow_chain_max_rounds = std::nullopt,
    std::shared_ptr<OocAccelCache> ooc_accel_cache = {},
    std::shared_ptr<OocInstancePartitionCache> ooc_instance_partition_cache = {},
    const core::device::FeatureSet &device_features = {}) noexcept {
  LUISA_ASSERT(capacity != 0u, "Direct-light task queue capacity must be positive.");
  auto queue = std::make_shared<direct_light_queue::DirectLightTaskQueue>(
      device, std::move(evaluator), capacity, execution_block_size,
      shader_option, fuse_unoccluded_shadow, std::move(shadow_storage),
      may_have_shade_shadow, may_continue_shadow, producer_continuations,
      std::move(vt_cache), shadow_chain_max_rounds,
      std::move(ooc_accel_cache), std::move(ooc_instance_partition_cache),
      device_features);
  const auto storage = queue->storage_plan();
  LUISA_INFO("Psycles direct-light shadow queue: capacity={} "
             "payload_fields={} payload_aos_bytes={} task_soa_bytes={} "
             "traversal_soa_bytes={} queue_bytes={} sort_bytes={} stages={} fused_unoccluded={}.",
             capacity, luisa::compute::Type::of<DirectLightTaskCall>()->members().size(),
             luisa::compute::Type::of<DirectLightTaskCall>()->size(),
             storage.tasks.current, queue->shadow_storage_bytes(),
             storage.queue.current, queue->sort_storage_bytes(),
             may_have_shade_shadow ? 3u : 2u, fuse_unoccluded_shadow);
  return {.sink = queue, .work = std::move(queue)};
}

DirectLightTaskQueueBinding
make_direct_light_task_queue(luisa::compute::Device &device,
                             DirectLightTaskEvaluator evaluator, std::uint32_t capacity,
                             std::uint32_t execution_block_size,
                             const luisa::compute::ShaderOption &shader_option) noexcept {
  return make_direct_light_task_queue_impl(
      device, std::move(evaluator), capacity, execution_block_size,
      shader_option, false);
}

DirectLightTaskQueueBinding
make_direct_light_task_queue(luisa::compute::Device &device,
                             const PathKernelConfig &config, std::uint32_t capacity,
                             std::uint32_t execution_block_size,
                             const luisa::compute::ShaderOption &shader_option) noexcept {
  LUISA_ASSERT(capacity != 0u, "Direct-light task queue capacity must be positive.");
  const bool fast_triangle_shadow_domain =
      !config.scene->geometries.empty() &&
      config.scene->curve_geometries.empty() &&
      config.scene->phasetree_geometries.empty() &&
      config.scene->traversal_object_instance_buffer.has_value() &&
      config.scene->traversal_shadow_opacity_buffer.has_value();
  const bool fast_opaque_triangle_shadow =
      fast_triangle_shadow_domain &&
      !config.scene->has_transparent_shadow_materials;
  const bool may_have_shade_shadow = !fast_opaque_triangle_shadow;
  const bool may_continue_shadow =
      !fast_triangle_shadow_domain ||
      config.transparent_max_bounces >= shadow_intersection_batch_capacity;
  auto ooc_accel_cache =
      (config.enable_ooc_accel_cache && config.scene &&
       config.scene->ooc_accel_cache &&
       config.scene->ooc_accel_cache->has_ooc_geometries())
          ? config.scene->ooc_accel_cache
          : std::shared_ptr<OocAccelCache>{};
  auto shadow_storage = std::make_shared<ShadowIntersectionBatchStorage>(
      device, (may_have_shade_shadow || ooc_accel_cache) ? capacity : 1u);
  auto evaluator = make_direct_light_task_evaluator(config);
  evaluator.intersect_shadow = make_shadow_intersection_component(
      config.scene, shadow_storage, config.transparent_max_bounces,
      ooc_accel_cache != nullptr);
  const auto bucket_plan = make_path_surface_bucket_plan(config);
  const auto producers = bucket_plan.producer_continuations();
  auto vt_cache =
      (config.enable_virtual_texture_cache && config.scene &&
       config.scene->virtual_texture_cache &&
       config.scene->virtual_texture_cache->has_virtual_images())
          ? config.scene->virtual_texture_cache
          : std::shared_ptr<VirtualTextureCache>{};
  auto ooc_instance_partition_cache =
      (config.scene && config.scene->ooc_instance_partition_cache)
          ? config.scene->ooc_instance_partition_cache
          : std::shared_ptr<OocInstancePartitionCache>{};
  return make_direct_light_task_queue_impl(
      device, std::move(evaluator), capacity, execution_block_size,
      shader_option, true, std::move(shadow_storage), may_have_shade_shadow,
      may_continue_shadow, producers, std::move(vt_cache),
      config.tuning.shadow_chain_max_rounds, std::move(ooc_accel_cache),
      std::move(ooc_instance_partition_cache), config.device_features);
}

} // namespace psycles::render::detail
