#pragma once

#ifdef PSYCLES_PARTITION_VK_SIZES
#include "ooc_instance_partition_vk_direct.h"
#include <luisa/runtime/command_list.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

namespace psycles::luisa_backend::detail {

// The Vulkan instance inputs and hit metadata must use exactly the same
// permutation. Keep only page IDs on the CPU, never a second instance array.
template<typename F>
void for_each_bank_record(const contract::InstancedPartitionSet &set,
                          std::span<const std::uint32_t> order, std::uint32_t first,
                          std::uint32_t count, F emit) {
  if (order.empty()) {
    for (std::uint32_t i = 0; i < count; ++i) { emit(i, set.records[first + i]); }
    return;
  }
  std::uint32_t cursor = 0;
  for (const auto page : order) {
    const auto &c = set.cells[page];
    if (cursor >= first) {
      LUISA_ASSERT(c.record_count <= first + count - cursor, "Page crosses a bank boundary.");
      for (std::uint32_t i = 0; i < c.record_count; ++i) {
        emit(cursor - first + i, set.records[c.first_record + i]);
      }
    } else {
      LUISA_ASSERT(c.record_count <= first - cursor, "Bank starts inside a page.");
    }
    cursor += c.record_count;
    if (cursor == first + count) { return; }
  }
  LUISA_ERROR("Incomplete page permutation.");
}

// Immutable hardware TLASes on host or device heaps. Only the traversal
// descriptor is borrowed from each single-instance Luisa bank. Its count,
// instance buffer and resource tracking still describe the original dummy.
// Never issue an RHI build, instance read or size() query on a borrowed bank.
// This object must be destroyed before the owning banks and template meshes.
class PartitionVkHostAs final {
  using Instance = VkAccelerationStructureInstanceKHR;
  using Template = OocInstancePartitionTemplateInit;
  static_assert(sizeof(Instance) == 64 && sizeof(VkTransformMatrixKHR) == 48);
  static_assert(offsetof(Instance, accelerationStructureReference) == 56);

  struct Allocation {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDeviceSize bytes{};
    VkDeviceAddress address{};
    bool coherent{}, local{};
  };
  struct Bank {
    lc::vk::Tlas *owner{};
    VkAccelerationStructureKHR original{}, native{};
    Allocation storage;
    VkDeviceSize size{};
    std::uint32_t first{}, count{};
  };

  luisa::DynamicModule loader;
  VkDevice vk_device{};
  VkPhysicalDevice physical{};
  VkQueue queue{};
  PFN_vkGetDeviceProcAddr get_proc{};
  PFN_vkCmdBuildAccelerationStructuresKHR build{};
  PFN_vkCmdPipelineBarrier barrier{};
  PFN_vkDestroyAccelerationStructureKHR destroy_as{};
  PFN_vkDestroyBuffer destroy_buffer{};
  PFN_vkFreeMemory free_memory{};
  PFN_vkDeviceWaitIdle wait_idle{};
  VkPhysicalDeviceMemoryProperties memory{};
  std::array<VkDeviceSize, VK_MAX_MEMORY_HEAPS> available{};
  std::array<VkDeviceSize, VK_MAX_MEMORY_HEAPS> local_free{};
  VkDeviceSize max_allocation{}, max_buffer{}, scratch_alignment{};
  Allocation input, scratch;
  VkDeviceAddress scratch_address{};
  std::vector<Bank> banks;
  bool published{};

  PartitionVkHostAs() = default;

  static bool unavailable(const char *reason) {
    LUISA_WARNING("Host partition TLAS: {}.", reason);
    return false;
  }

  template<typename F>
  [[nodiscard]] F function(const char *name) const {
    const auto fn = reinterpret_cast<F>(get_proc(vk_device, name));
    LUISA_ASSERT(fn, "Host partition TLAS: missing device function {}.", name);
    return fn;
  }

  static void check(VkResult result, const char *action) {
    LUISA_ASSERT(result == VK_SUCCESS, "Host partition TLAS: {} failed (VkResult {}).",
                 action, static_cast<int>(result));
  }

  // Obtain the physical device from the exact hardware queue used to build
  // the anchors. Subsequent commands on that queue each build one bank.
  class Command final : public luisa::compute::VKCustomCmd {
    PartitionVkHostAs &path;
    const Bank *bank;

  public:
    Command(PartitionVkHostAs &p, const Bank *b) : path{p}, bank{b} {}
    luisa::compute::StreamTag stream_tag() const noexcept override {
      return luisa::compute::StreamTag::COMPUTE;
    }
    void execute(VkPhysicalDevice physical_device, VkDevice device, VkQueue q,
                 VkCommandBuffer cmd, VkDescriptorPool) const noexcept override {
      if (!bank) {
        if (device == path.vk_device && q == path.queue && cmd) { path.physical = physical_device; }
        return;
      }
      LUISA_ASSERT(device == path.vk_device && physical_device && path.physical == physical_device &&
                   q == path.queue && cmd, "Host partition TLAS: Vulkan device or queue changed.");
      path.record(cmd, *bank);
    }
  };

  bool load_driver() {
#if defined(_WIN32)
    loader = luisa::DynamicModule::load_exact("vulkan-1.dll");
#elif defined(__APPLE__)
    loader = luisa::DynamicModule::load_exact("libvulkan.1.dylib");
#else
    loader = luisa::DynamicModule::load_exact("libvulkan.so.1");
#endif
    if (!loader) { return false; }
    get_proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(loader.address("vkGetDeviceProcAddr"));
    return get_proc != nullptr;
  }

  // Custom commands expose the VkPhysicalDevice backing this RHI device,
  // without guessing a device index or looking up a default desktop adapter.
  bool attach(luisa::compute::Device &device) {
    if (device.backend_name() != "vk" || !device.native_handle()) { return false; }
    auto *pin = device.extension<luisa::compute::PinnedMemoryExt>();
    if (!pin || pin->device() != device.impl() || !load_driver()) { return false; }
    vk_device = static_cast<VkDevice>(device.native_handle());
    auto stream = device.create_stream();
    queue = static_cast<VkQueue>(stream.native_handle());
    if (!queue || stream.device() != device.impl()) { return false; }
    stream << luisa::make_unique<Command>(*this, nullptr) << luisa::compute::synchronize();
    return physical != nullptr;
  }

  bool load_functions() {
    for (const auto *name : {"vkCmdBuildAccelerationStructuresKHR", "vkCreateAccelerationStructureKHR",
                             "vkDestroyAccelerationStructureKHR", "vkGetAccelerationStructureBuildSizesKHR",
                             "vkGetBufferDeviceAddress", "vkCreateBuffer", "vkGetBufferMemoryRequirements",
                             "vkDestroyBuffer", "vkAllocateMemory", "vkFreeMemory", "vkBindBufferMemory",
                             "vkMapMemory", "vkUnmapMemory", "vkFlushMappedMemoryRanges",
                             "vkCmdPipelineBarrier", "vkDeviceWaitIdle"}) {
      if (!get_proc(vk_device, name)) {
        LUISA_WARNING("Host partition TLAS: missing device function {}.", name);
        return false;
      }
    }
    build = function<PFN_vkCmdBuildAccelerationStructuresKHR>("vkCmdBuildAccelerationStructuresKHR");
    barrier = function<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
    destroy_as = function<PFN_vkDestroyAccelerationStructureKHR>("vkDestroyAccelerationStructureKHR");
    destroy_buffer = function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
    free_memory = function<PFN_vkFreeMemory>("vkFreeMemory");
    wait_idle = function<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle");
    return true;
  }

  bool read_budget() {
    const auto heaps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
        loader.address("vkGetPhysicalDeviceMemoryProperties2"));
    const auto extensions = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        loader.address("vkEnumerateDeviceExtensionProperties"));
    std::uint32_t count{};
    if (!physical || !heaps || !extensions ||
        extensions(physical, nullptr, &count, nullptr) != VK_SUCCESS) { return false; }
    std::vector<VkExtensionProperties> list(count);
    if (extensions(physical, nullptr, &count, list.data()) != VK_SUCCESS ||
        std::none_of(list.begin(), list.end(), [](const auto &e) {
          return std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
        })) { return false; }
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mem{};
    mem.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mem.pNext = &budget;
    heaps(physical, &mem);
    memory = mem.memoryProperties;
    for (std::uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
      const auto limit = std::min(memory.memoryHeaps[i].size, budget.heapBudget[i]);
      available[i] = limit - std::min(limit, budget.heapUsage[i]);
    }
    return true;
  }

  bool query_limits() {
    const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        loader.address("vkGetPhysicalDeviceProperties2"));
    const auto features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        loader.address("vkGetPhysicalDeviceFeatures2"));
    if (!physical || !properties || !features) { return unavailable("missing Vulkan physical device queries"); }
    VkPhysicalDeviceBufferDeviceAddressFeatures address{};
    address.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    VkPhysicalDeviceRayQueryFeaturesKHR rays{};
    rays.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rays.pNext = &address;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR accel{};
    accel.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    accel.pNext = &rays;
    VkPhysicalDeviceFeatures2 caps{};
    caps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    caps.pNext = &accel;
    features(physical, &caps);
    if (!accel.accelerationStructure || !rays.rayQuery || !address.bufferDeviceAddress) {
      return unavailable("hardware AS, ray query or buffer device address unavailable");
    }
    VkPhysicalDeviceMaintenance3Properties m3{};
    m3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    VkPhysicalDeviceMaintenance4Properties m4{};
    m4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
    m4.pNext = &m3;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR as{};
    as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    as.pNext = &m4;
    VkPhysicalDeviceProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props.pNext = &as;
    properties(physical, &props);
    max_allocation = m3.maxMemoryAllocationSize;
    max_buffer = m4.maxBufferSize;
    scratch_alignment = as.minAccelerationStructureScratchOffsetAlignment;
    if (!max_allocation || !max_buffer || !scratch_alignment ||
        props.properties.limits.maxMemoryAllocationCount < banks.size() * 2u + 2u + 64u) {
      return unavailable("insufficient Vulkan allocation count or maintenance/AS limits");
    }
    // Leave bindings for regular traversal, partition proxy and other
    // scene acceleration structures sharing the intersection pipeline.
    const auto descriptors = banks.size() + 3u;
    if (as.maxPerStageDescriptorAccelerationStructures < descriptors ||
        as.maxDescriptorSetAccelerationStructures < descriptors) {
      LUISA_WARNING("Host partition TLAS: need {} AS descriptors, stage limit {} and set limit {}.",
                    descriptors, as.maxPerStageDescriptorAccelerationStructures,
                    as.maxDescriptorSetAccelerationStructures);
      return false;
    }
    for (const auto &b : banks) {
      if (!b.count || b.count > as.maxInstanceCount || b.count > (1u << 22u) ||
          b.count * 64ull > props.properties.limits.maxStorageBufferRange) {
        LUISA_WARNING("Host partition TLAS: {} records exceed bank, instance ({}) or hit buffer ({}) limits.",
                      b.count, as.maxInstanceCount, props.properties.limits.maxStorageBufferRange);
        return false;
      }
    }
    if (!read_budget()) { return unavailable("VK_EXT_memory_budget unavailable"); }
    for (std::uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
      const auto &heap = memory.memoryHeaps[i];
      if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
        local_free[i] = available[i];
        available[i] = 0;
      }
    }
    return true;
  }

  // In the dry run only unbound buffers are created. Use the same type
  // selection and driver-rounded allocation sizes as the actual build.
  bool allocate(Allocation &a, VkDeviceSize bytes, VkBufferUsageFlags usage,
                bool mapped, const char *purpose, bool probe, std::uint64_t local_cap = 0) {
    if (!bytes || bytes > max_buffer || bytes > max_allocation) {
      LUISA_WARNING("Host partition TLAS: {} buffer {} exceeds Vulkan limits {}/{}.",
                    purpose, bytes, max_buffer, max_allocation);
      return false;
    }
    VkBufferCreateInfo desc{};
    desc.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    desc.size = bytes;
    desc.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    desc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    const auto result_buffer = function<PFN_vkCreateBuffer>("vkCreateBuffer")(vk_device, &desc, nullptr, &a.buffer);
    if (result_buffer != VK_SUCCESS) {
      a.buffer = {};
      LUISA_WARNING("Host partition TLAS: {} buffer unsupported (VkResult {}).",
                    purpose, static_cast<int>(result_buffer));
      return false;
    }
    VkMemoryRequirements requirements{};
    function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(
        vk_device, a.buffer, &requirements);
    if (probe) { release(a); }
    std::uint32_t type = ~0u;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
      if (!(requirements.memoryTypeBits & (1u << i))) { continue; }
      const auto &candidate = memory.memoryTypes[i];
      const auto flags = candidate.propertyFlags;
      if (flags & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
                   VK_MEMORY_PROPERTY_PROTECTED_BIT)) { continue; }
      if (mapped && !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { continue; }
      if (available[candidate.heapIndex] < requirements.size) { continue; }
      type = i;
      if (!mapped || (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { break; }
    }
    if (type == ~0u || !requirements.size || requirements.size > max_allocation) {
      LUISA_WARNING("Host partition TLAS: no compatible nonlocal budget for {} ({} bytes, type mask {:#x}, mapped={}).",
                    purpose, requirements.size, requirements.memoryTypeBits, mapped);
      return false;
    }
    const auto &selected = memory.memoryTypes[type];
    if (probe) {
      available[selected.heapIndex] -= requirements.size;
      a.bytes = requirements.size;
      return true;
    }
    VkMemoryDedicatedAllocateInfo dedicated{};
    dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicated.buffer = a.buffer;
    VkMemoryAllocateFlagsInfo flags{};
    flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags.pNext = &dedicated;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.pNext = &flags;
    alloc.allocationSize = requirements.size;
    // Always preflight the full host fallback. Promote only storage that
    // fits both the software envelope and a quarter of current free VRAM.
    const auto allocate_memory = function<PFN_vkAllocateMemory>("vkAllocateMemory");
    const auto bind = function<PFN_vkBindBufferMemory>("vkBindBufferMemory");
    if (!mapped && requirements.size <= local_cap) {
      std::uint32_t local = ~0u;
      for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        const auto &candidate = memory.memoryTypes[i];
        const auto properties = candidate.propertyFlags;
        if (!(requirements.memoryTypeBits & (1u << i)) ||
            !(properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
            (properties & (VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT)) ||
            requirements.size > local_free[candidate.heapIndex] / 4u) { continue; }
        local = i;
        if (!(properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { break; }
      }
      if (local != ~0u) {
        alloc.memoryTypeIndex = local;
        VkDeviceMemory attempt{};
        auto result = allocate_memory(vk_device, &alloc, nullptr, &attempt);
        if (result == VK_SUCCESS) {
          result = bind(vk_device, a.buffer, attempt, 0);
          if (result == VK_SUCCESS) {
            a.local = true;
            a.memory = attempt;
            type = local;
          } else {
            free_memory(vk_device, attempt, nullptr);
            release(a);
            LUISA_WARNING("Device TLAS binding unavailable, retrying on host.");
            return allocate(a, bytes, usage, mapped, purpose, false);
          }
        } else {
          LUISA_WARNING("Device TLAS allocation unavailable ({}), using host.", static_cast<int>(result));
        }
      }
    }
    alloc.memoryTypeIndex = type;
    const auto result = a.local ? VK_SUCCESS : allocate_memory(vk_device, &alloc, nullptr, &a.memory);
    LUISA_ASSERT(result == VK_SUCCESS,
                 "Host partition TLAS: {} nonlocal allocation failed ({} bytes, type {}, VkResult {}).",
                 purpose, requirements.size, type, static_cast<int>(result));
    a.bytes = requirements.size;
    const auto &actual = memory.memoryTypes[type];
    a.coherent = (actual.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    if (a.local) {
      local_free[actual.heapIndex] -= a.bytes;
    } else {
      available[selected.heapIndex] -= a.bytes;
      check(bind(vk_device, a.buffer, a.memory, 0), "vkBindBufferMemory");
    }
    VkBufferDeviceAddressInfo address{};
    address.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address.buffer = a.buffer;
    a.address = function<PFN_vkGetBufferDeviceAddress>("vkGetBufferDeviceAddress")(vk_device, &address);
    LUISA_ASSERT(a.address && (a.address % 16u == 0u), "Host partition TLAS: invalid {} address.", purpose);
    LUISA_INFO("Host partition TLAS: {} bytes={} heap={} type={} flags={:#x}.",
               purpose, a.bytes, actual.heapIndex, type, actual.propertyFlags);
    return true;
  }

  [[nodiscard]] VkAccelerationStructureBuildGeometryInfoKHR geometry(
      VkAccelerationStructureGeometryKHR &g) const noexcept {
    g.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    g.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    g.geometry.instances.data.deviceAddress = input.address;
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    info.geometryCount = 1;
    info.pGeometries = &g;
    return info;
  }

  bool allocate_banks(bool probe, std::uint64_t local_cap = 0) {
    const auto sizes = function<PFN_vkGetAccelerationStructureBuildSizesKHR>(
        "vkGetAccelerationStructureBuildSizesKHR");
    const auto create = function<PFN_vkCreateAccelerationStructureKHR>("vkCreateAccelerationStructureKHR");
    VkDeviceSize max_input{}, max_scratch{};
    for (auto &b : banks) {
      VkAccelerationStructureGeometryKHR g{};
      const auto info = geometry(g);
      VkAccelerationStructureBuildSizesInfoKHR bytes{};
      bytes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
      sizes(vk_device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &b.count, &bytes);
      b.size = bytes.accelerationStructureSize;
      if (!b.size || b.size > (1ull << 30u)) { return unavailable("invalid or oversized mapped TLAS"); }
      storage_bytes += b.size;
      max_input = std::max<VkDeviceSize>(max_input, sizeof(Instance) * std::uint64_t{b.count});
      max_scratch = std::max(max_scratch, bytes.buildScratchSize);
    }
    if (!max_scratch || max_scratch > UINT64_MAX - scratch_alignment) {
      return unavailable("unsupported build scratch size");
    }
    if (!allocate(input, max_input, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                  true, "instance input", probe) ||
        !allocate(scratch, max_scratch + scratch_alignment - 1u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  false, "scratch", probe)) { return false; }
    scratch_address = scratch.address + (scratch_alignment - scratch.address % scratch_alignment) % scratch_alignment;
    input_bytes = input.bytes;
    scratch_bytes = scratch.bytes;
    for (auto &b : banks) {
      if (!allocate(b.storage, b.size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                    false, "AS storage", probe, &b == &banks.front() ? local_cap : 0)) { return false; }
      if (probe) { host_allocated_bytes += b.storage.bytes; continue; }
      VkAccelerationStructureCreateInfoKHR info{};
      info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
      info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
      info.buffer = b.storage.buffer;
      info.size = b.size;
      auto status = create(vk_device, &info, nullptr, &b.native);
      if (b.storage.local && (status == VK_ERROR_OUT_OF_DEVICE_MEMORY || status == VK_ERROR_OUT_OF_HOST_MEMORY)) {
        LUISA_WARNING("Device TLAS creation failed ({}), retrying on host.", static_cast<int>(status));
        b.native = {};
        release(b.storage);
        if (!allocate(b.storage, b.size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                      false, "AS storage", false)) { return false; }
        info.buffer = b.storage.buffer;
        status = create(vk_device, &info, nullptr, &b.native);
      }
      check(status, "vkCreateAccelerationStructureKHR");
      (b.storage.local ? local_allocated_bytes : host_allocated_bytes) += b.storage.bytes;
    }
    return true;
  }

  void record(VkCommandBuffer cmd, const Bank &bank) const noexcept {
    // Native buffers are outside the Luisa hazard tracker. Order host writes,
    // BLAS imports, scratch reuse and the first ray queries explicitly.
    constexpr auto stage = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    constexpr auto read = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    constexpr auto write = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    VkMemoryBarrier dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    dependency.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | write;
    dependency.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | read | write;
    barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | stage,
            stage, 0, 1, &dependency, 0, nullptr, 0, nullptr);
    VkAccelerationStructureGeometryKHR g{};
    auto info = geometry(g);
    info.dstAccelerationStructure = bank.native;
    info.scratchData.deviceAddress = scratch_address;
    VkAccelerationStructureBuildRangeInfoKHR range{bank.count, 0, 0, 0};
    const auto *ranges = &range;
    build(cmd, 1, &info, &ranges);
    dependency.srcAccessMask = write;
    dependency.dstAccessMask = read | VK_ACCESS_SHADER_READ_BIT;
    barrier(cmd, stage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &dependency, 0, nullptr, 0, nullptr);
  }

  void populate(luisa::compute::Stream &stream, const contract::InstancedPartitionSet &set,
                std::span<const Template> templates, std::span<const std::uint32_t> order) {
    std::vector<VkDeviceAddress> addresses;
    addresses.reserve(templates.size());
    for (const auto &t : templates) {
      LUISA_ASSERT(t.mesh_handle && t.mesh_handle != luisa::compute::invalid_resource_handle &&
                   t.template_object_index <= 0x00ffffffu, "Host partition TLAS: invalid template.");
      auto *mesh = reinterpret_cast<lc::vk::PrimitiveBase *>(t.mesh_handle);
      LUISA_ASSERT(mesh->device() == banks.front().owner->device() &&
                   mesh->prim_tag() == lc::vk::PrimitiveBase::PrimTag::BLAS && !mesh->has_motion(),
                   "Host partition TLAS: template must be a pinned static BLAS on this device.");
      addresses.push_back(mesh->get_accel_device_address());
      LUISA_ASSERT(addresses.back(), "Host partition TLAS: missing BLAS address.");
    }
    const auto map = function<PFN_vkMapMemory>("vkMapMemory");
    const auto unmap = function<PFN_vkUnmapMemory>("vkUnmapMemory");
    const auto flush = function<PFN_vkFlushMappedMemoryRanges>("vkFlushMappedMemoryRanges");
    for (const auto &b : banks) {
      void *mapped{};
      check(map(vk_device, input.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
      for_each_bank_record(set, order, b.first, b.count, [&](std::uint32_t i, const auto &r) {
        LUISA_ASSERT(r.template_index < templates.size(), "Host partition TLAS: template index out of range.");
        const auto &t = templates[r.template_index];
        Instance d{};
        std::memcpy(&d.transform, r.transform_3x4.data(), sizeof(d.transform));
        d.instanceCustomIndex = t.template_object_index;
        d.mask = t.ray_visibility;
        d.flags = VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
        d.accelerationStructureReference = addresses[r.template_index];
        std::memcpy(static_cast<std::byte *>(mapped) + i * sizeof(d), &d, sizeof(d));
      });
      if (!input.coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = input.memory;
        range.size = VK_WHOLE_SIZE;
        check(flush(vk_device, 1, &range), "vkFlushMappedMemoryRanges");
      }
      unmap(vk_device, input.memory);
      LUISA_INFO("Host partition TLAS: building first_record={} count={} storage_bytes={}.",
                 b.first, b.count, b.size);
      stream << luisa::make_unique<Command>(*this, &b) << luisa::compute::synchronize();
    }
  }

  void release(Allocation &a) noexcept {
    if (a.buffer) { destroy_buffer(vk_device, a.buffer, nullptr); }
    if (a.memory) { free_memory(vk_device, a.memory, nullptr); }
    a = {};
  }

  void destroy() noexcept {
    if (published) {
      // The rendering session has stopped submitting work. Drain every queue
      // before restoring the handles that ~Tlas owns and freeing native ASes.
      check(wait_idle(vk_device), "vkDeviceWaitIdle before TLAS restoration");
      for (auto &b : banks) {
        LUISA_ASSERT(b.owner->accel() == b.native && b.owner->last_instance_count() == 1u,
                     "Host partition TLAS: borrowed bank was mutated by the RHI.");
        const_cast<VkAccelerationStructureKHR &>(b.owner->accel()) = b.original;
      }
      published = false;
    }
    for (auto &b : banks) {
      if (b.native) { destroy_as(vk_device, b.native, nullptr); }
      release(b.storage);
    }
    release(input);
    release(scratch);
  }

public:
  std::uint64_t storage_bytes{}, scratch_bytes{}, input_bytes{}, host_allocated_bytes{};
  std::uint64_t local_allocated_bytes{};

  static bool query_budget(luisa::compute::Device &device, std::uint64_t &local_available,
                           std::uint64_t &nonlocal_available) {
    PartitionVkHostAs probe;
    if (!probe.attach(device) || !probe.read_budget()) { return false; }
    for (std::uint32_t i = 0; i < probe.memory.memoryTypeCount; ++i) {
      const auto &type = probe.memory.memoryTypes[i];
      const auto flags = type.propertyFlags;
      if (flags & (VK_MEMORY_PROPERTY_PROTECTED_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT)) { continue; }
      const auto bytes = probe.available[type.heapIndex];
      if (probe.memory.memoryHeaps[type.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
        if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { local_available = std::max(local_available, bytes); }
      } else if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        nonlocal_available = std::max(nonlocal_available, bytes);
      }
    }
    return local_available && nonlocal_available;
  }

  static bool preflight(luisa::compute::Device &device, std::span<const std::uint32_t> starts,
                        std::uint64_t *footprint = nullptr) {
    PartitionVkHostAs probe;
    if (!probe.attach(device)) { return unavailable("native Vulkan stream or pinned memory unavailable"); }
    auto *archive = device.extension<luisa::compute::AccelArchiveExt>();
    if (!archive || !archive->capabilities().supported) { return unavailable("hardware AS archive unavailable"); }
    for (std::size_t i = 1; i < starts.size(); ++i) {
      probe.banks.emplace_back().count = starts[i] - starts[i - 1u];
    }
    if (!probe.load_functions() || !probe.query_limits()) { return false; }
    for (std::uint32_t i = 0; i < probe.memory.memoryHeapCount; ++i) {
      if (!probe.available[i]) { continue; }
      // Allow for concurrent allocations and VMA block rounding without
      // relying on raw heap size when other applications use this heap.
      const auto margin = std::min<VkDeviceSize>(probe.memory.memoryHeaps[i].size / 20u, 512ull << 20u);
      LUISA_INFO("Host partition TLAS: nonlocal heap={} bytes={} available={} budget_reported=true margin={}.",
                 i, probe.memory.memoryHeaps[i].size, probe.available[i], margin);
      probe.available[i] -= std::min(probe.available[i], margin);
    }
    std::uint64_t hit_bytes{};
    // Match Luisa's pinned UploadBuffer usage. In the actual build these
    // allocations precede the native storage and are already in heapUsage.
    for (const auto &bank : probe.banks) {
      Allocation hits;
      if (!probe.allocate(hits, bank.count * 64ull, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          true, "pinned hit records", true)) { return false; }
      hit_bytes += hits.bytes;
    }
    if (!probe.allocate_banks(true)) { return false; }
    const auto total = hit_bytes + probe.host_allocated_bytes + probe.input_bytes + probe.scratch_bytes;
    if (const auto *env = std::getenv("PSYCLES_OOC_PART_HOST_LIMIT_MIB")) {
      const std::string_view text{env};
      std::uint64_t mib{};
      const auto end = text.data() + text.size();
      const auto result = std::from_chars(text.data(), end, mib);
      if (result.ec != std::errc{} || result.ptr != end || mib > (UINT64_MAX >> 20u)) {
        return unavailable("invalid PSYCLES_OOC_PART_HOST_LIMIT_MIB");
      }
      if (total > (mib << 20u)) {
        LUISA_WARNING("Host partition TLAS: {} bytes exceed PSYCLES_OOC_PART_HOST_LIMIT_MIB={}.", total, mib);
        return false;
      }
    }
    if (footprint) { *footprint = probe.host_allocated_bytes; }
    LUISA_INFO("Host partition TLAS preflight: {} banks, {} AS, {} hits, {} scratch, {} input, {} bytes total.",
               probe.banks.size(), probe.host_allocated_bytes, hit_bytes, probe.scratch_bytes, probe.input_bytes, total);
    return true;
  }

  PartitionVkHostAs(luisa::compute::Device &device, luisa::compute::Stream &stream,
                    std::span<const std::uint64_t> handles, const contract::InstancedPartitionSet &set,
                    std::span<const Template> templates, std::span<const std::uint32_t> starts,
                    std::span<const std::uint32_t> order, std::uint64_t local_cap)
      : vk_device{static_cast<VkDevice>(device.native_handle())},
        queue{static_cast<VkQueue>(stream.native_handle())} {
    LUISA_ASSERT(device.backend_name() == "vk" && vk_device && queue && stream.device() == device.impl(),
                 "Host partition TLAS requires a native Vulkan stream.");
    auto *pin = device.extension<luisa::compute::PinnedMemoryExt>();
    auto *archive = device.extension<luisa::compute::AccelArchiveExt>();
    LUISA_ASSERT(pin && pin->device() == device.impl() && archive && archive->capabilities().supported,
                 "Host partition TLAS requires unwrapped hardware Vulkan ray tracing.");
    LUISA_ASSERT(!handles.empty() && !templates.empty() && starts.size() == handles.size() + 1u &&
                 starts.front() == 0u && starts.back() == set.records.size(),
                 "Host partition TLAS: bank prefix must cover the entire record array.");
    stream << luisa::compute::synchronize();
    banks.reserve(handles.size());
    for (std::size_t i = 0; i < handles.size(); ++i) {
      const auto count = starts[i + 1u] - starts[i];
      LUISA_ASSERT(starts[i] < starts[i + 1u] && count <= (1u << 24) &&
                   handles[i] && handles[i] != luisa::compute::invalid_resource_handle,
                   "Host partition TLAS: invalid bank {}.", i);
      auto *owner = reinterpret_cast<lc::vk::Tlas *>(handles[i]);
      LUISA_ASSERT(static_cast<void *>(owner->device()) == static_cast<void *>(device.impl()) &&
                   owner->accel() && owner->accel_buffer() && owner->instance_buffer() &&
                   !owner->has_motion() && owner->last_instance_count() == 1u &&
                   std::none_of(banks.begin(), banks.end(), [&](const auto &b) { return b.owner == owner; }),
                   "Host partition TLAS: each anchor must be a unique, initialized single-instance TLAS.");
      auto &b = banks.emplace_back();
      b.owner = owner;
      b.original = owner->accel();
      b.first = starts[i];
      b.count = count;
    }
    const auto loaded = load_driver() && load_functions();
    LUISA_ASSERT(loaded, "Host partition TLAS: Vulkan functions unavailable after preflight.");
    stream << luisa::make_unique<Command>(*this, nullptr) << luisa::compute::synchronize();
    const auto valid = query_limits();
    LUISA_ASSERT(valid, "Host partition TLAS: Vulkan device limits changed after preflight.");
    try {
      const auto allocated = allocate_banks(false, local_cap);
      LUISA_ASSERT(allocated, "Host partition TLAS: insufficient memory after preflight.");
      populate(stream, set, templates, order);
      release(input);
      release(scratch);
    } catch (...) {
      destroy();
      throw;
    }
    // This pinned backend exposes a const reference to a non-const member of
    // the mutable owner. Publish only after all builds and descriptor inputs
    // are complete, before any renderer dispatch can cache a binding.
    for (auto &b : banks) {
      const_cast<VkAccelerationStructureKHR &>(b.owner->accel()) = b.native;
    }
    published = true;
  }

  PartitionVkHostAs(const PartitionVkHostAs &) = delete;
  PartitionVkHostAs &operator=(const PartitionVkHostAs &) = delete;
  ~PartitionVkHostAs() noexcept { destroy(); }
};

} // namespace psycles::luisa_backend::detail
#endif
