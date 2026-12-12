#pragma once

#include "partition_page_lifetimes.h"

#include <luisa/core/logging.h>
#include <luisa/runtime/device.h>
#include <algorithm>
#include <cstdint>

#ifdef PSYCLES_PARTITION_VK_SIZES
#include <luisa/core/dynamic_module.h>
#include <vulkan/vulkan_core.h>
#endif

namespace psycles::luisa_backend::detail {

struct PartitionPageBudget {
  std::uint32_t banks{}, slots{};
  bool allow_update{};
  std::uint64_t coarse_bytes{}, reserved_bytes{}, fixed_bytes{}, scratch_bytes{}, upload_bytes{};
};

// Query the same geometry and flags used by the native Vulkan backend. Each
// candidate includes the worst case where all physical banks rebuild in one
// submission, as can happen on preload. Upload reservations include their
// complete native modification stream and a copy of all uploaded identities.
[[nodiscard]] inline PartitionPageBudget plan_partition_pages(
    luisa::compute::Device &device, std::uint32_t coarse_cells,
    std::uint32_t coarse_records, std::uint32_t banks,
    std::uint32_t cells, std::uint32_t page_records, bool measure_page_lifetimes = false,
    std::uint64_t host_records = 0) {
#ifdef PSYCLES_PARTITION_VK_SIZES
  LUISA_ASSERT(device.backend_name() == "vk", "Partition subpage byte budgeting requires Vulkan.");
#if defined(_WIN32)
  const auto loader = luisa::DynamicModule::load_exact("vulkan-1.dll");
#elif defined(__APPLE__)
  const auto loader = luisa::DynamicModule::load_exact("libvulkan.1.dylib");
#else
  const auto loader = luisa::DynamicModule::load_exact("libvulkan.so.1");
#endif
  LUISA_ASSERT(loader, "Could not open the system Vulkan loader for partition size queries.");
  const auto vk_device = static_cast<VkDevice>(device.native_handle());
  const auto get_proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
      loader.address("vkGetDeviceProcAddr"));
  LUISA_ASSERT(get_proc && vk_device, "Vulkan partition size query requires a native device.");
  const auto get_sizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
      get_proc(vk_device, "vkGetAccelerationStructureBuildSizesKHR"));
  LUISA_ASSERT(get_sizes, "Vulkan acceleration structure size query unavailable.");

  const auto sizes = [&](std::uint32_t count, bool aabbs, VkBuildAccelerationStructureFlagsKHR flags) {
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    if (aabbs) {
      geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
      geometry.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
      geometry.geometry.aabbs.stride = sizeof(VkAabbPositionsKHR);
    } else {
      geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
      geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
      geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    }
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = aabbs ? VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    info.flags = flags;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geometry;
    VkAccelerationStructureBuildSizesInfoKHR out{};
    out.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    get_sizes(vk_device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count, &out);
    LUISA_ASSERT(out.accelerationStructureSize, "Vulkan returned an empty partition AS size.");
    return out;
  };
  const auto align = [](std::uint64_t n, std::uint64_t a) { return (n + a - 1) / a * a; };
  const auto footprint = [&](std::uint32_t page_count, std::uint32_t records,
                             std::uint32_t physical, std::uint32_t logical, bool update,
                             bool mapped = false) {
    PartitionPageBudget plan{physical, logical, update};
    // One proxy AABB per page; mapping, residency and two demand words per page.
    plan.fixed_bytes = (sizeof(VkAabbPositionsKHR) + 4 * sizeof(std::uint32_t)) *
        std::uint64_t{page_count} + sizeof(std::uint32_t) * std::uint64_t{logical};
    // Mapped TLAS use one tiny traversal binding per bank and a local
    // (bank, first, count, reserved) lookup per page. Account nonlocal AS,
    // build inputs, scratch and hit records separately in the runtime.
    if (mapped) { plan.fixed_bytes += std::uint64_t{page_count} * 16u; }
    if (measure_page_lifetimes) {
      // The old 256-shard page counters are already common to both arms.
      plan.fixed_bytes += PartitionPageLifetimes::extra_device_bytes(logical);
    }
    plan.upload_bytes = plan.fixed_bytes;
    const auto include_as = [&](const VkAccelerationStructureBuildSizesInfoKHR &s, bool bottom = false) {
      plan.fixed_bytes += bottom ? align(s.accelerationStructureSize, 65536) : s.accelerationStructureSize;
      plan.scratch_bytes += align(std::max(s.buildScratchSize, s.updateScratchSize), 256) + 256;
    };
    include_as(sizes(page_count, true, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR), true);
    include_as(sizes(1, false, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR));
    plan.fixed_bytes += 65536; // Native instance buffer of the single proxy TLAS.
    plan.upload_bytes += 64;
    for (std::uint32_t bank = 0; bank < physical; ++bank) {
      const auto ranges = (logical - 1 - bank) / physical + 1;
      const auto count64 = mapped ? std::uint64_t{1} : std::uint64_t{records} * ranges;
      // VulkanAccelUpdateInput packs its destination index into 24 bits.
      if (count64 > (1ull << 24)) {
        plan.reserved_bytes = UINT64_MAX;
        return plan;
      }
      const auto count = static_cast<std::uint32_t>(count64);
      VkBuildAccelerationStructureFlagsKHR flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
      if (update) { flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR; }
      include_as(sizes(count, false, flags));
      plan.fixed_bytes += align(std::uint64_t{count} * sizeof(VkAccelerationStructureInstanceKHR), 65536);
      const auto identities = std::uint64_t{count} * 2 * sizeof(std::uint32_t);
      plan.fixed_bytes += identities;
      plan.upload_bytes += std::uint64_t{count} * 64 + identities;
    }
    plan.reserved_bytes = plan.fixed_bytes + plan.scratch_bytes + plan.upload_bytes;
    return plan;
  };
  const auto baseline = footprint(coarse_cells, coarse_records, banks, banks, false);
  LUISA_ASSERT(baseline.reserved_bytes != UINT64_MAX, "Coarse bank exceeds native TLAS instance index range.");
  const auto max_slots = static_cast<std::uint32_t>(std::min<std::uint64_t>(
      cells, std::uint64_t{banks} * coarse_records / page_records));
  PartitionPageBudget best{};
  if (host_records) {
    // The full island lost the device on first traversal of six ~1.77 GB
    // nonlocal TLAS. Split only the nonlocal structures. The original local
    // six-slot footprint remains the budget, including all binding owners.
    // This is a conservative experimental envelope, not a Vulkan limit.
    const auto limit = std::min(cells, 16u);
    for (auto n = std::min(banks, limit); n; n = (n < limit ? std::min(n * 2u, limit) : 0u)) {
      const auto largest = (host_records + n - 1u) / n + page_records;
      if (largest > (1ull << 22u)) { continue; }
      const auto bytes = sizes(static_cast<std::uint32_t>(largest), false,
                               VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
      if (bytes.accelerationStructureSize > (1ull << 30u)) { continue; }
      auto p = footprint(cells, page_records, n, cells, false, true);
      if (p.reserved_bytes <= baseline.reserved_bytes && p.fixed_bytes <= baseline.fixed_bytes &&
          p.scratch_bytes <= baseline.scratch_bytes && p.upload_bytes <= baseline.upload_bytes) {
        p.coarse_bytes = baseline.reserved_bytes;
        return p;
      }
    }
    // A mapped plan is optional. Let the caller retry with the original
    // dynamic layout before any descriptor or page index is published.
    return {};
  }
  // Preserve the original bank count so an accepted page visits the same
  // sized hardware structure. Tiny fixtures can require fewer physical banks
  // simply to pay for the extra proxy bounds and mappings.
  for (std::uint32_t physical = std::min(banks, max_slots); physical; --physical) {
    for (const bool update : {false, true}) {
      std::uint32_t lo = physical, hi = max_slots;
      while (lo <= hi) {
        const auto mid = lo + (hi - lo) / 2;
        auto p = footprint(cells, page_records, physical, mid, update);
        if (p.reserved_bytes <= baseline.reserved_bytes &&
            p.fixed_bytes <= baseline.fixed_bytes && p.scratch_bytes <= baseline.scratch_bytes &&
            p.upload_bytes <= baseline.upload_bytes) {
          if (p.slots >= best.slots) {
            best = p;
          }
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
    }
    if (best.slots) { break; }
  }
  LUISA_ASSERT(best.slots, "No exact partition page fits the coarse cache budget ({} bytes).", baseline.reserved_bytes);
  best.coarse_bytes = baseline.reserved_bytes;
  return best;
#else
  LUISA_ERROR("Partition subpages require native Vulkan acceleration structure size queries.");
  return {};
#endif
}

} // namespace psycles::luisa_backend::detail
