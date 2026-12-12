#pragma once

// This opt-in bridge is specific to the pinned Vulkan backend. Only use its
// inline accessors and virtual BLAS queries. No backend symbols are linked.
#include <vk/tlas.h>
#include <vk/primitive_base.h>
#include "detail/partition_page_budget.h"
#include "ooc_instance_partition_cache.h"

#include <luisa/backends/ext/accel_archive_ext_interface.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/backends/ext/vk_custom_cmd.h>
#include <luisa/runtime/byte_buffer.h>
#include <luisa/runtime/event.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <span>
#include <string_view>
#include <vector>

namespace psycles::luisa_backend::detail {

// The initial RHI build owns the fixed-size TLAS, instance buffer and all
// their lifetimes. After that build these banks are exclusively rebuilt here.
// No RHI mutation may consult the initial instance shadow again. All template
// BLAS are immutable, pinned scene resources and outlive this cache.
class PartitionVkDirect {
  using Instance = VkAccelerationStructureInstanceKHR;
  using Template = OocInstancePartitionTemplateInit;
  using Commands = luisa::compute::CommandList;
  using Argument = luisa::compute::Argument;
  static_assert(sizeof(Instance) == 64 && sizeof(VkTransformMatrixKHR) == 48);
  static_assert(offsetof(Instance, accelerationStructureReference) == 56);
  static_assert(sizeof(luisa::uint2) == 8);

  struct Bank {
    lc::vk::Tlas *owner{};
    VkAccelerationStructureKHR handle{};
    VkDeviceAddress input{};
    Argument::Buffer instances{}, destination{};
    std::uint32_t count{};
  };

  luisa::DynamicModule loader;
  VkDevice vk_device{};
  PFN_vkGetAccelerationStructureBuildSizesKHR sizes{};
  PFN_vkGetBufferDeviceAddress address{};
  PFN_vkCmdBuildAccelerationStructuresKHR build{};
  PFN_vkCmdPipelineBarrier barrier{};
  PFN_vkGetPhysicalDeviceProperties2 properties{};
  VkBuildAccelerationStructureFlagsKHR flags{VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR};
  luisa::compute::ByteBuffer scratch;
  VkDeviceAddress scratch_address{};
  VkDeviceSize scratch_required{};
  std::vector<Bank> banks;
  std::vector<VkDeviceAddress> template_addresses;
  std::vector<Instance> descriptors, hidden;
  std::vector<luisa::uint2> metadata;
  // Immutable transfer sources. Keep the largest allocation at 72 MiB and
  // split even a single page if it straddles a block boundary. No shader
  // binds these buffers. Traversal still uses the same local bank buffers.
  static constexpr std::size_t rows_per_block = 1u << 20u;
  struct SourceBlock {
    luisa::compute::Buffer<luisa::uint2> data;
    std::size_t rows;
  };
  std::vector<SourceBlock> pinned_sources;

  template<class F>
  void for_source_range(std::size_t first, std::size_t count, F visit) const {
    for (std::size_t copied = 0; copied < count;) {
      const auto row = first + copied;
      const auto offset = row % rows_per_block;
      LUISA_ASSERT(row / rows_per_block < pinned_sources.size(), "Missing transfer source block.");
      const auto &block = pinned_sources[row / rows_per_block];
      LUISA_ASSERT(offset < block.rows, "Invalid transfer source row.");
      const auto n = std::min(count - copied, block.rows - offset);
      visit(block, offset, n, copied);
      copied += n;
    }
  }
  std::uint32_t page_size{};
  VkQueue queue{};
  mutable VkPhysicalDevice checked_physical{};

  [[nodiscard]] VkDeviceAddress buffer_address(VkBuffer buffer) const {
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    const auto result = address(vk_device, &info);
    LUISA_ASSERT(result && !(result & 15u), "Invalid Vulkan partition buffer address.");
    return result;
  }

  [[nodiscard]] VkAccelerationStructureBuildGeometryInfoKHR geometry(
      const Bank &bank, VkAccelerationStructureGeometryKHR &g) const noexcept {
    g = {};
    g.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    g.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    g.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    g.geometry.instances.data.deviceAddress = bank.input;
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.flags = flags;
    info.geometryCount = 1;
    info.pGeometries = &g;
    return info;
  }

  class Rebuild final : public luisa::compute::VKCustomCmd {
    const PartitionVkDirect &path;
    const Bank &bank;
    std::array<ResourceUsage, 3> usages;

  public:
    Rebuild(const PartitionVkDirect &p, const Bank &b)
        : path{p}, bank{b}, usages{
              ResourceUsage{b.instances, ResourceUsageType::AccelInstanceBuffer},
              ResourceUsage{b.destination, ResourceUsageType::BuildAccel},
              ResourceUsage{Argument::Buffer{p.scratch.handle(), 0, p.scratch.size_bytes()},
                  VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR}} {}

    luisa::compute::StreamTag stream_tag() const noexcept override {
      return luisa::compute::StreamTag::COMPUTE;
    }
    luisa::span<ResourceUsage> get_resource_usages() noexcept override {
      return {usages.data(), usages.size()};
    }
    void execute(VkPhysicalDevice physical, VkDevice device, VkQueue queue,
                 VkCommandBuffer cmd, VkDescriptorPool) const noexcept override {
      LUISA_ASSERT(device == path.vk_device && queue == path.queue && physical && cmd, "Partition device changed.");
      if (!path.checked_physical) {
        VkPhysicalDeviceAccelerationStructurePropertiesKHR as{};
        as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &as;
        path.properties(physical, &props);
        LUISA_ASSERT(as.minAccelerationStructureScratchOffsetAlignment &&
                     path.scratch_address % as.minAccelerationStructureScratchOffsetAlignment == 0 &&
                     path.banks.front().count <= as.maxInstanceCount,
                     "Invalid Vulkan partition scratch alignment or instance count.");
        path.checked_physical = physical;
      }
      LUISA_ASSERT(physical == path.checked_physical, "Partition physical device changed.");
      // The usage declarations also put the upload and every scratch reuse
      // into separate reorder layers. Make native accesses explicit, including
      // the BLAS inputs and the independent shader reads of instance records.
      constexpr auto as_stage = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
      constexpr auto as_write = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
      constexpr auto as_read = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
      VkMemoryBarrier memory{};
      memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | as_write;
      memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | as_read | as_write;
      path.barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | as_stage, as_stage, 0,
                   1, &memory, 0, nullptr, 0, nullptr);
      VkAccelerationStructureGeometryKHR g{};
      auto info = path.geometry(bank, g);
      info.dstAccelerationStructure = bank.handle;
      info.scratchData.deviceAddress = path.scratch_address;
      VkAccelerationStructureBuildRangeInfoKHR range{bank.count, 0, 0, 0};
      const auto *ranges = &range;
      path.build(cmd, 1, &info, &ranges);
      memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | as_read;
      path.barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | as_stage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   0, 1, &memory, 0, nullptr, 0, nullptr);
    }
  };

  static VkDeviceAddress template_address(const Template &t, lc::vk::Device *device) {
    LUISA_ASSERT(t.mesh_handle && t.mesh_handle != luisa::compute::invalid_resource_handle &&
                 t.template_object_index <= 0x00ffffffu, "Invalid static partition template.");
    auto *mesh = reinterpret_cast<lc::vk::PrimitiveBase *>(t.mesh_handle);
    LUISA_ASSERT(mesh->device() == device &&
                 mesh->prim_tag() == lc::vk::PrimitiveBase::PrimTag::BLAS && !mesh->has_motion(),
                 "Direct partition builds require static BLAS on the same device.");
    const auto addr = mesh->get_accel_device_address();
    LUISA_ASSERT(addr, "Missing pinned partition BLAS address.");
    return addr;
  }

  void prepare_banks(luisa::compute::Device &device, std::span<const std::uint64_t> handles,
                     const PartitionPageBudget &budget) {
    LUISA_ASSERT(handles.size() == budget.banks && budget.banks && budget.slots >= budget.banks &&
                 budget.reserved_bytes <= budget.coarse_bytes && page_size,
                 "Invalid direct partition bank budget.");
    if (budget.allow_update) { flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR; }
    std::uint64_t fixed{}, uploads{};
    for (std::uint32_t b = 0; b < handles.size(); ++b) {
      const auto rows = std::uint64_t{page_size} * ((budget.slots - 1u - b) / budget.banks + 1u);
      LUISA_ASSERT(rows && rows <= (1ull << 24) && handles[b] &&
                   handles[b] != luisa::compute::invalid_resource_handle, "Invalid Vulkan partition bank.");
      auto *owner = reinterpret_cast<lc::vk::Tlas *>(handles[b]);
      LUISA_ASSERT(static_cast<void *>(owner->device()) == static_cast<void *>(device.impl()) &&
                   !owner->has_motion() && owner->last_instance_count() == rows && owner->accel(),
                   "Expected an initialized static Vulkan partition TLAS.");
      auto *instances = owner->instance_buffer();
      auto *destination = owner->accel_buffer();
      LUISA_ASSERT(instances && destination && instances->vk_buffer() && destination->vk_buffer() &&
                   instances->device_address_capable() && instances->byte_size() >= rows * sizeof(Instance),
                   "Missing Vulkan partition TLAS buffers.");
      const auto buffer = [](lc::vk::DefaultBuffer *buf) {
        return Argument::Buffer{reinterpret_cast<std::uint64_t>(buf), 0, buf->byte_size()};
      };
      auto &bank = banks.emplace_back(Bank{owner, owner->accel(), buffer_address(instances->vk_buffer()),
          buffer(instances), buffer(destination), static_cast<std::uint32_t>(rows)});
      VkAccelerationStructureGeometryKHR g{};
      const auto info = geometry(bank, g);
      VkAccelerationStructureBuildSizesInfoKHR bytes{};
      bytes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
      sizes(vk_device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &bank.count, &bytes);
      LUISA_ASSERT(bytes.accelerationStructureSize && bytes.accelerationStructureSize <= bank.destination.size,
                   "Partition TLAS exceeds its initial allocation.");
      scratch_required = std::max(scratch_required, bytes.buildScratchSize);
      fixed += bank.instances.size + bank.destination.size + rows * sizeof(luisa::uint2);
      uploads += rows * (sizeof(Instance) + sizeof(luisa::uint2));
    }
    LUISA_ASSERT(fixed <= budget.fixed_bytes && uploads <= budget.upload_bytes &&
                 scratch_required && scratch_required + 256u <= budget.scratch_bytes,
                 "Direct partition buffers exceed the page planner's reservation.");
  }

  void pack(const contract::InstancedPartitionSet &set, std::span<const Template> templates) {
    for (const auto &t : templates) {
      template_addresses.push_back(template_address(t, banks.front().owner->device()));
    }
    descriptors.resize(set.records.size());
    metadata.resize(set.records.size());
    for (std::size_t i = 0; i < set.records.size(); ++i) {
      const auto &r = set.records[i];
      LUISA_ASSERT(r.template_index < templates.size(), "Partition template index out of bounds.");
      const auto &t = templates[r.template_index];
      auto &d = descriptors[i];
      std::memcpy(&d.transform, r.transform_3x4.data(), sizeof(d.transform));
      d.instanceCustomIndex = t.template_object_index;
      d.mask = t.ray_visibility;
      d.instanceShaderBindingTableRecordOffset = 0;
      d.flags = VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
      d.accelerationStructureReference = template_addresses[r.template_index];
      metadata[i] = luisa::make_uint2(r.global_id, t.cycles_primitive_offset);
    }
    for (const auto &cell : set.cells) {
      LUISA_ASSERT(cell.record_count <= page_size &&
                   std::uint64_t{cell.first_record} + cell.record_count <= descriptors.size(),
                   "Invalid partition page range.");
    }
  }

public:
  PartitionVkDirect(luisa::compute::Device &device, luisa::compute::Stream &stream,
                    const PartitionPageBudget &budget, std::uint32_t maximum,
                    const contract::InstancedPartitionSet &set, std::span<const Template> templates,
                    std::span<const std::uint64_t> handles)
      : vk_device{static_cast<VkDevice>(device.native_handle())}, page_size{maximum},
        queue{static_cast<VkQueue>(stream.native_handle())} {
    LUISA_ASSERT(device.backend_name() == "vk" && vk_device && queue && stream.device() == device.impl(),
                 "Direct partitions require a native Vulkan stream.");
    // The validation wrapper forwards PinnedMemoryExt::device() to the inner
    // device. Archive capabilities require native ray tracing and exclude the
    // fallback handle format in this pinned backend. Check before any cast.
    auto *pin = device.extension<luisa::compute::PinnedMemoryExt>();
    auto *archive = device.extension<luisa::compute::AccelArchiveExt>();
    LUISA_ASSERT(pin && pin->device() == device.impl() && archive && archive->capabilities().supported,
                 "Direct partitions require unwrapped hardware Vulkan ray tracing.");
#if defined(_WIN32)
    loader = luisa::DynamicModule::load_exact("vulkan-1.dll");
#elif defined(__APPLE__)
    loader = luisa::DynamicModule::load_exact("libvulkan.1.dylib");
#else
    loader = luisa::DynamicModule::load_exact("libvulkan.so.1");
#endif
    LUISA_ASSERT(loader, "Missing Vulkan loader for direct partition builds.");
    const auto proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(loader.address("vkGetDeviceProcAddr"));
    properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(loader.address("vkGetPhysicalDeviceProperties2"));
    LUISA_ASSERT(proc && properties, "Missing Vulkan loader entry points.");
    sizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
        proc(vk_device, "vkGetAccelerationStructureBuildSizesKHR"));
    address = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(proc(vk_device, "vkGetBufferDeviceAddress"));
    build = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
        proc(vk_device, "vkCmdBuildAccelerationStructuresKHR"));
    barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(proc(vk_device, "vkCmdPipelineBarrier"));
    LUISA_ASSERT(sizes && address && build && barrier, "Missing direct Vulkan partition entry points.");
    prepare_banks(device, handles, budget);
    pack(set, templates);
    hidden.resize(std::size_t{budget.slots} * page_size);
    scratch = device.create_byte_buffer(scratch_required + 256u);
    const auto base = buffer_address(static_cast<VkBuffer>(scratch.native_handle()));
    scratch_address = (base + 255u) & ~VkDeviceAddress{255u};
    LUISA_ASSERT(scratch_address - base + scratch_required <= scratch.size_bytes(),
                 "Partition scratch exceeds allocation.");
    LUISA_INFO("PSYCLES_OOC_PART_VK_DIRECT=1: {} static templates, {} records, {} banks, "
               "{} scratch bytes shared, {} reserved; hardware traversal unchanged.",
               templates.size(), descriptors.size(), banks.size(), scratch.size_bytes(), budget.scratch_bytes);
  }

  void validate(luisa::compute::Stream &stream, std::span<const Template> templates) const {
    LUISA_ASSERT(stream.native_handle() == queue && templates.size() == template_addresses.size(),
                 "Partition queue or template count changed.");
    for (std::size_t i = 0; i < templates.size(); ++i) {
      LUISA_ASSERT(template_address(templates[i], banks.front().owner->device()) == template_addresses[i],
                   "Pinned partition BLAS moved after native descriptor packing.");
    }
    for (const auto &b : banks) {
      LUISA_ASSERT(b.owner->accel() == b.handle && !b.owner->has_motion() &&
                   b.owner->last_instance_count() == b.count &&
                   reinterpret_cast<std::uint64_t>(b.owner->instance_buffer()) == b.instances.handle &&
                   reinterpret_cast<std::uint64_t>(b.owner->accel_buffer()) == b.destination.handle,
                   "Pinned partition bank was replaced outside the direct path.");
    }
  }

  // Verify the private Vulkan descriptor ABI against Luisa's real first build,
  // including invisible padding. A mismatch is fatal before any direct update.
  [[nodiscard]] std::uint64_t verify_preload(
      luisa::compute::Stream &stream, std::uint32_t b,
      std::span<const contract::InstancedPartitionCell> cells,
      std::span<const std::uint32_t> loaded, const luisa::compute::Buffer<luisa::uint2> &identities) const {
    const auto &bank = banks[b];
    LUISA_ASSERT(identities.size() == bank.count && loaded.size() == hidden.size() / page_size,
                 "Invalid Vulkan partition preload sizes.");
    std::vector<Instance> host(bank.count);
    std::vector<luisa::uint2> ids(bank.count);
    stream << luisa::make_unique<luisa::compute::BufferDownloadCommand>(
        bank.instances.handle, 0, host.size() * sizeof(Instance), host.data())
           << identities.copy_to(ids.data())
           << luisa::compute::synchronize();
    Instance invisible{};
    for (unsigned k = 0; k < 3; ++k) { invisible.transform.matrix[k][k] = 1.f; }
    invisible.flags = VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
    invisible.accelerationStructureReference = template_addresses.front();
    std::uint64_t checked = 0;
    for (std::size_t slot = b, base = 0; slot < loaded.size(); slot += banks.size(), base += page_size) {
      const auto page = loaded[slot];
      LUISA_ASSERT((page == ooc_part_invalid_id || page < cells.size()) && base + page_size <= bank.count,
                   "Invalid Vulkan partition preload slot.");
      const auto cell = page == ooc_part_invalid_id ? contract::InstancedPartitionCell{} : cells[page];
      if (cell.record_count) {
        LUISA_ASSERT(std::memcmp(metadata.data() + cell.first_record, ids.data() + base,
                                 cell.record_count * sizeof(luisa::uint2)) == 0,
                     "Luisa/native partition identity mismatch in bank {} at slot {}.", b, slot);
        checked += cell.record_count;
      }
      for (std::uint32_t i = 0; i < page_size; ++i) {
        const auto &expected = i < cell.record_count ? descriptors[cell.first_record + i] : invisible;
        LUISA_ASSERT(std::memcmp(&expected, &host[base + i], sizeof(Instance)) == 0,
                     "Luisa/native partition descriptor mismatch in bank {} at index {}.", b, base + i);
      }
    }
    return checked;
  }

  // Only after the host representation has passed the independent preload
  // readback. Replace it with a cached host mapping of the same bytes, so
  // repeated page faults need no CPU memcpy into transient upload rings.
  void prepare_transfer_sources(luisa::compute::Device &device) {
    const char *mode = std::getenv("PSYCLES_OOC_PART_PINNED_COPY");
    if (!mode || std::string_view{mode} != "1") { return; }
    auto *pin = device.extension<luisa::compute::PinnedMemoryExt>();
    LUISA_ASSERT(pin && pinned_sources.empty() && !descriptors.empty() &&
                 descriptors.size() == metadata.size(), "Invalid partition transfer setup.");
    std::size_t total = 0;
    for (std::size_t begin = 0; begin < descriptors.size(); begin += rows_per_block) {
      const auto n = std::min(rows_per_block, descriptors.size() - begin);
      const auto bytes = n * (sizeof(Instance) + sizeof(luisa::uint2));
      auto data = pin->allocate_pinned_memory<luisa::uint2>(
          bytes / sizeof(luisa::uint2), {.host_cached_upload = true});
      auto *dst = static_cast<std::byte *>(data.native_handle());
      LUISA_ASSERT(dst && data.size_bytes() == bytes, "Invalid partition transfer mapping.");
      std::memcpy(dst, descriptors.data() + begin, n * sizeof(Instance));
      std::memcpy(dst + n * sizeof(Instance), metadata.data() + begin, n * sizeof(luisa::uint2));
      pin->flush_range(data.handle(), 0, bytes);
      pinned_sources.push_back({std::move(data), n});
      total += bytes;
    }
    std::vector<Instance>{}.swap(descriptors);
    std::vector<luisa::uint2>{}.swap(metadata);
    LUISA_INFO("PSYCLES_OOC_PART_PINNED_COPY=1: {} immutable transfer blocks, {} bytes.",
               pinned_sources.size(), total);
  }

  void upload(Commands &cmds, std::uint32_t slot, const contract::InstancedPartitionCell &cell,
              const contract::InstancedPartitionCell &previous,
              const luisa::compute::Buffer<luisa::uint2> &identities) {
    const auto &bank = banks[slot % banks.size()];
    const auto base = (slot / banks.size()) * page_size;
    LUISA_ASSERT(base + page_size <= bank.count && identities.size() == bank.count,
                 "Partition range exceeds its initial bank.");
    if (!pinned_sources.empty()) {
      for_source_range(cell.first_record, cell.record_count,
          [&](const SourceBlock &block, std::size_t row, std::size_t n, std::size_t copied) {
            cmds << luisa::make_unique<luisa::compute::BufferCopyCommand>(
                block.data.handle(), bank.instances.handle, row * sizeof(Instance),
                (base + copied) * sizeof(Instance), n * sizeof(Instance));
            cmds << luisa::make_unique<luisa::compute::BufferCopyCommand>(
                block.data.handle(), identities.handle(),
                block.rows * sizeof(Instance) + row * sizeof(luisa::uint2),
                (base + copied) * sizeof(luisa::uint2), n * sizeof(luisa::uint2));
          });
    } else if (cell.record_count) {
      cmds << luisa::make_unique<luisa::compute::BufferUploadCommand>(
          bank.instances.handle, base * sizeof(Instance), cell.record_count * sizeof(Instance),
          descriptors.data() + cell.first_record);
      cmds << identities.view(base, cell.record_count).copy_from(metadata.data() + cell.first_record);
    }
    if (previous.record_count > cell.record_count) {
      // Luisa's partial tail update preserves the previous transform, ID and
      // BLAS reference, changing only the high visibility byte. Keep separate
      // host ranges alive for every slot until the service fence.
      const auto tail = previous.record_count - cell.record_count;
      auto *out = hidden.data() + std::size_t{slot} * page_size;
      const auto first = previous.first_record + cell.record_count;
      if (!pinned_sources.empty()) {
        for_source_range(first, tail,
            [&](const SourceBlock &block, std::size_t row, std::size_t n, std::size_t copied) {
              const auto *src = static_cast<const std::byte *>(block.data.native_handle());
              std::memcpy(out + copied, src + row * sizeof(Instance), n * sizeof(Instance));
            });
      } else {
        std::memcpy(out, descriptors.data() + first, tail * sizeof(Instance));
      }
      for (std::uint32_t i = 0; i < tail; ++i) { out[i].mask = 0; }
      cmds << luisa::make_unique<luisa::compute::BufferUploadCommand>(
          bank.instances.handle, (base + cell.record_count) * sizeof(Instance), tail * sizeof(Instance), out);
    }
  }
  void rebuild(Commands &cmds, std::uint32_t bank) const {
    cmds << luisa::make_unique<Rebuild>(*this, banks[bank]);
  }
};

} // namespace psycles::luisa_backend::detail
