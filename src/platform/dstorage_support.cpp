/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/platform/dstorage_support.h>

#include <algorithm>
#include <cstring>
#include <limits>

#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/dstorage_command.h>

namespace psycles::luisa_backend {
namespace {

constexpr std::size_t kMaxReusableHostStagingBytes = 64ull << 20u;

[[nodiscard]] std::string
make_file_cache_key(const std::filesystem::path &path) noexcept {
  std::error_code ec;
  auto normalized = std::filesystem::weakly_canonical(path, ec);
  if (ec || normalized.empty()) {
    normalized = path.lexically_normal();
  }
  normalized.make_preferred();
  const auto u8 = normalized.u8string();
  return std::string{reinterpret_cast<const char *>(u8.data()), u8.size()};
}

[[nodiscard]] std::size_t
align_up(std::size_t value, std::size_t alignment) noexcept {
  if (alignment <= 1u) {
    return value;
  }
  const auto rem = value % alignment;
  return rem == 0u ? value : value + (alignment - rem);
}

} // namespace

DStorageRuntime::DStorageRuntime(luisa::compute::Device &device,
                                 const DeviceFeatureSet &features) noexcept
    : _device{device ? luisa::compute::Device{device.impl_shared()}
                     : luisa::compute::Device{}},
      _features{features} {}

DStorageRuntime::~DStorageRuntime() noexcept {
  drain_and_evict_all();
}

bool DStorageRuntime::ensure_file_upload_stream_locked() noexcept {
  if (!can_upload_file()) {
    return false;
  }
  if (_file_upload_stream) {
    return true;
  }
  luisa::compute::DStorageStreamOption opt{};
  opt.source = luisa::compute::DStorageStreamSource::FileSource;
  opt.type = luisa::compute::DStorageStreamType::Upload;
  _file_upload_stream = _device.create_dstorage_stream(opt);
  if (!_file_upload_stream) {
    return false;
  }
  _file_upload_stream.set_error_callback(
      [this](const luisa::compute::DStorageErrorRecord &record) noexcept {
        _file_upload_error_seen.store(true, std::memory_order_release);
        _recoverable_errors.fetch_add(1u, std::memory_order_relaxed);
        LUISA_WARNING(
            "Psycles DStorage file-upload recoverable error (code={}, count={}, native={}): {}",
            static_cast<std::uint32_t>(record.code), record.failure_count,
            record.native_error_code, record.message);
      });
  return true;
}

bool DStorageRuntime::ensure_memory_upload_stream_locked() noexcept {
  if (!can_upload_memory()) {
    return false;
  }
  if (_memory_upload_stream) {
    return true;
  }
  luisa::compute::DStorageStreamOption opt{};
  opt.source = luisa::compute::DStorageStreamSource::MemorySource;
  opt.type = luisa::compute::DStorageStreamType::Upload;
  _memory_upload_stream = _device.create_dstorage_stream(opt);
  if (!_memory_upload_stream) {
    return false;
  }
  _memory_upload_stream.set_error_callback(
      [this](const luisa::compute::DStorageErrorRecord &record) noexcept {
        _memory_upload_error_seen.store(true, std::memory_order_release);
        _recoverable_errors.fetch_add(1u, std::memory_order_relaxed);
        LUISA_WARNING(
            "Psycles DStorage memory-upload recoverable error (code={}, count={}, native={}): {}",
            static_cast<std::uint32_t>(record.code), record.failure_count,
            record.native_error_code, record.message);
      });
  return true;
}

bool DStorageRuntime::ensure_download_stream_locked() noexcept {
  // Fail closed when the backend does not report download support (e.g.
  // upload-only Metal or backends without DStorage).
  if (!can_download()) {
    return false;
  }
  if (_download_stream) {
    return true;
  }
  luisa::compute::DStorageStreamOption opt{};
  opt.source = luisa::compute::DStorageStreamSource::MemorySource;
  opt.type = luisa::compute::DStorageStreamType::Download;
  _download_stream = _device.create_dstorage_stream(opt);
  if (!_download_stream) {
    return false;
  }
  _download_stream.set_error_callback(
      [this](const luisa::compute::DStorageErrorRecord &record) noexcept {
        _download_error_seen.store(true, std::memory_order_release);
        _recoverable_errors.fetch_add(1u, std::memory_order_relaxed);
        LUISA_WARNING(
            "Psycles DStorage download recoverable error (code={}, count={}, native={}): {}",
            static_cast<std::uint32_t>(record.code), record.failure_count,
            record.native_error_code, record.message);
      });
  return true;
}

const luisa::compute::DStorageFile *
DStorageRuntime::acquire_file_locked(const std::filesystem::path &path,
                                     bool bypass_os_cache) noexcept {
  if (path.empty() || !_device) {
    return nullptr;
  }
  const std::string key = make_file_cache_key(path);
  if (const auto it = _open_files.find(key); it != _open_files.end()) {
    if (it->second.file && it->second.bypass_os_cache == bypass_os_cache) {
      ++_stats.file_cache_hits;
      return &it->second.file;
    }
    // Synchronize in-flight file reads before closing the old handle so
    // Windows releases it cleanly before reopening with a new cache mode.
    if (_file_upload_stream) {
      _file_upload_stream.synchronize();
    }
    _open_files.erase(it);
  }
  ++_stats.file_cache_misses;
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec) || ec) {
    return nullptr;
  }
  luisa::compute::DStorageFileOpenOption opt{};
  opt.sequential_access = true;
  opt.bypass_os_cache = bypass_os_cache;
  opt.allow_full_mmap = false;
  opt.access = luisa::compute::DStorageFileAccess::ReadOnly;
  auto opened = _device.open_dstorage_file(key, opt);
  if (!opened) {
    return nullptr;
  }
  auto [it, inserted] = _open_files.emplace(
      key, CachedOpenFile{std::move(opened), bypass_os_cache});
  return &it->second.file;
}

bool DStorageRuntime::ensure_file_host_memory_locked(std::size_t bytes) noexcept {
  if (bytes == 0u || !can_upload_file()) {
    return false;
  }
  if (_file_read_host_mem && *_file_read_host_mem &&
      _file_read_host_mem->size_bytes() >= bytes) {
    return true;
  }
  const std::size_t aligned = align_up(
      bytes, std::max<std::size_t>(_features.dstorage_host_memory_alignment, 1u));
  // CPU reads the slice bytes after DStorage completes: MUST NOT be
  // write_combined and MUST have gpu_read_only = false.
  luisa::compute::DStorageHostMemoryOption opt{};
  opt.write_combined = false;
  opt.gpu_read_only = false;
  opt.usage = luisa::compute::DStorageHostMemoryUsage::Bidirectional;
  _file_read_host_mem.emplace(
      _device.allocate_dstorage_host_memory(aligned, opt));
  if (!(*_file_read_host_mem)) {
    _file_read_host_mem.reset();
    return false;
  }
  record_host_memory_peak_locked(_file_read_host_mem->size_bytes());
  return true;
}

bool DStorageRuntime::ensure_upload_host_memory_locked(std::size_t bytes) noexcept {
  if (bytes == 0u || !can_upload_memory()) {
    return false;
  }
  if (_upload_host_mem && *_upload_host_mem &&
      _upload_host_mem->size_bytes() >= bytes) {
    return true;
  }
  const std::size_t aligned = align_up(
      bytes, std::max<std::size_t>(_features.dstorage_host_memory_alignment, 1u));
  // Write-once host source for DMA into device buffers.
  luisa::compute::DStorageHostMemoryOption opt{};
  opt.write_combined = true;
  opt.gpu_read_only = true;
  opt.usage = luisa::compute::DStorageHostMemoryUsage::Upload;
  _upload_host_mem.emplace(
      _device.allocate_dstorage_host_memory(aligned, opt));
  if (!(*_upload_host_mem)) {
    _upload_host_mem.reset();
    return false;
  }
  record_host_memory_peak_locked(_upload_host_mem->size_bytes());
  return true;
}

bool DStorageRuntime::ensure_download_host_memory_locked(std::size_t bytes) noexcept {
  if (bytes == 0u || !can_download()) {
    return false;
  }
  if (_download_host_mem && *_download_host_mem &&
      _download_host_mem->size_bytes() >= bytes) {
    return true;
  }
  const std::size_t aligned = align_up(
      bytes, std::max<std::size_t>(_features.dstorage_host_memory_alignment, 1u));
  // CPU reads downloaded device bytes: usage=Download, gpu_read_only=false,
  // write_combined=false.
  luisa::compute::DStorageHostMemoryOption opt{};
  opt.write_combined = false;
  opt.gpu_read_only = false;
  opt.usage = luisa::compute::DStorageHostMemoryUsage::Download;
  _download_host_mem.emplace(
      _device.allocate_dstorage_host_memory(aligned, opt));
  if (!(*_download_host_mem)) {
    _download_host_mem.reset();
    return false;
  }
  record_host_memory_peak_locked(_download_host_mem->size_bytes());
  return true;
}

bool DStorageRuntime::read_file_slices(
    const std::filesystem::path &path,
    luisa::span<const DStorageFileSliceRequest> slices,
    bool bypass_os_cache,
    luisa::vector<luisa::vector<std::byte>> &out_slices) noexcept {
  out_slices.clear();
  if (slices.empty()) {
    return true;
  }
  std::lock_guard lock{_mutex};
  if (!ensure_file_upload_stream_locked()) {
    ++_stats.fallbacks;
    return false;
  }
  const auto *file = acquire_file_locked(path, bypass_os_cache);
  if (file == nullptr || !(*file)) {
    ++_stats.fallbacks;
    return false;
  }
  const std::size_t file_size = file->size_bytes();
  const std::size_t offset_align =
      std::max<std::size_t>(_features.dstorage_upload_file_offset_alignment, 1u);
  std::size_t total_bytes = 0u;
  for (const auto &req : slices) {
    if (req.size_bytes == 0u) {
      continue;
    }
    if ((req.offset_bytes % offset_align) != 0u) {
      ++_stats.fallbacks;
      return false;
    }
    if (req.offset_bytes > file_size ||
        file_size - req.offset_bytes < req.size_bytes) {
      ++_stats.fallbacks;
      return false;
    }
    if (total_bytes > std::numeric_limits<std::size_t>::max() - req.size_bytes) {
      ++_stats.fallbacks;
      return false;
    }
    total_bytes += req.size_bytes;
  }
  if (total_bytes == 0u) {
    out_slices.resize(slices.size());
    return true;
  }
  if (!ensure_file_host_memory_locked(total_bytes)) {
    ++_stats.fallbacks;
    return false;
  }

  _file_upload_error_seen.store(false, std::memory_order_release);
  auto staging_span = _file_read_host_mem->span();
  luisa::compute::DStorageReadBatchBuilder batch;
  batch.set_unordered(true);
  batch.reserve(slices.size());
  std::size_t cursor = 0u;
  for (const auto &req : slices) {
    if (req.size_bytes == 0u) {
      continue;
    }
    batch.add(file->view(static_cast<std::size_t>(req.offset_bytes),
                         req.size_bytes),
              staging_span.data() + cursor, req.size_bytes);
    cursor += req.size_bytes;
  }

  luisa::compute::DStorageCommandList cmd_list;
  cmd_list << batch.build();
  _file_upload_stream << cmd_list.commit() << luisa::compute::synchronize();

  const auto last_err = _file_upload_stream.poll_last_error();
  if (_file_upload_error_seen.exchange(false, std::memory_order_acq_rel) ||
      static_cast<bool>(last_err)) {
    ++_stats.fallbacks;
    return false;
  }

  out_slices.resize(slices.size());
  cursor = 0u;
  for (std::size_t i = 0u; i < slices.size(); ++i) {
    const auto sz = slices[i].size_bytes;
    if (sz == 0u) {
      continue;
    }
    out_slices[i].resize(sz);
    std::memcpy(out_slices[i].data(), staging_span.data() + cursor, sz);
    cursor += sz;
  }

  if (total_bytes > kMaxReusableHostStagingBytes) {
    _file_read_host_mem.reset();
  }
  ++_stats.upload_batches;
  _stats.upload_bytes += total_bytes;
  return true;
}

bool DStorageRuntime::upload_host_bytes_to_buffer(
    luisa::compute::Stream &compute_stream,
    std::uint64_t dst_buffer_handle,
    std::size_t dst_offset_bytes,
    luisa::span<const std::byte> host_bytes) noexcept {
  if (host_bytes.empty()) {
    return true;
  }
  if (dst_buffer_handle == luisa::compute::invalid_resource_handle) {
    return false;
  }
  std::lock_guard lock{_mutex};
  if (!ensure_memory_upload_stream_locked()) {
    ++_stats.fallbacks;
    return false;
  }
  const std::size_t bytes = host_bytes.size();
  if (!ensure_upload_host_memory_locked(bytes)) {
    ++_stats.fallbacks;
    return false;
  }

  // Ensure any prior compute commands targeting this buffer complete before
  // DMA writes into it.
  if (compute_stream) {
    compute_stream << luisa::compute::synchronize();
  }

  std::memcpy(_upload_host_mem->span().data(), host_bytes.data(), bytes);
  _memory_upload_error_seen.store(false, std::memory_order_release);

  luisa::vector<luisa::compute::DStorageReadDesc> requests;
  requests.push_back(luisa::compute::DStorageReadDesc{
      .source = luisa::compute::DStorageReadCommand::MemorySource{
          .handle = _upload_host_mem->handle(),
          .offset_bytes = 0u,
          .size_bytes = bytes},
      .request = luisa::compute::DStorageReadCommand::BufferRequest{
          .handle = dst_buffer_handle,
          .offset_bytes = dst_offset_bytes,
          .size_bytes = bytes},
      .compression = luisa::compute::DStorageCompression::None});

  luisa::compute::DStorageCommandList cmd_list;
  cmd_list << luisa::make_unique<luisa::compute::DStorageReadBatchCommand>(
      std::move(requests), luisa::compute::DStorageBatchFlags::None);
  _memory_upload_stream << cmd_list.commit() << luisa::compute::synchronize();

  const auto last_err = _memory_upload_stream.poll_last_error();
  if (_memory_upload_error_seen.exchange(false, std::memory_order_acq_rel) ||
      static_cast<bool>(last_err)) {
    ++_stats.fallbacks;
    return false;
  }

  if (bytes > kMaxReusableHostStagingBytes) {
    _upload_host_mem.reset();
  }
  ++_stats.upload_batches;
  _stats.upload_bytes += bytes;
  return true;
}

bool DStorageRuntime::download_buffer_floats(
    luisa::compute::Stream &compute_stream,
    const luisa::compute::BufferView<float> &src_view,
    std::size_t float_count,
    luisa::span<float> dst_host) noexcept {
  if (float_count == 0u) {
    return true;
  }
  if (dst_host.size() < float_count || src_view.size() < float_count) {
    return false;
  }
  std::lock_guard lock{_mutex};
  const std::size_t offset_align = std::max<std::size_t>(
      _features.dstorage_download_device_offset_alignment, 1u);
  if ((src_view.offset_bytes() % offset_align) != 0u) {
    ++_stats.fallbacks;
    return false;
  }
  if (!ensure_download_stream_locked()) {
    ++_stats.fallbacks;
    return false;
  }
  const std::size_t bytes = float_count * sizeof(float);
  if (!ensure_download_host_memory_locked(bytes)) {
    ++_stats.fallbacks;
    return false;
  }

  if (compute_stream) {
    compute_stream << luisa::compute::synchronize();
  }
  _download_error_seen.store(false, std::memory_order_release);

  const auto sub_view = src_view.subview(0u, float_count);
  luisa::compute::DStorageDeviceView dev_view{sub_view};
  luisa::compute::DStorageCommandList cmd_list;
  cmd_list << dev_view.copy_to(*_download_host_mem);
  _download_stream << cmd_list.commit() << luisa::compute::synchronize();

  const auto last_err = _download_stream.poll_last_error();
  if (_download_error_seen.exchange(false, std::memory_order_acq_rel) ||
      static_cast<bool>(last_err)) {
    ++_stats.fallbacks;
    return false;
  }

  std::memcpy(dst_host.data(), _download_host_mem->span().data(), bytes);
  if (bytes > kMaxReusableHostStagingBytes) {
    _download_host_mem.reset();
  }
  record_download_success_locked(bytes);
  return true;
}

void DStorageRuntime::drain_and_evict(const std::filesystem::path &path) noexcept {
  std::lock_guard lock{_mutex};
  if (_file_upload_stream) {
    _file_upload_stream.synchronize();
  }
  if (path.empty()) {
    return;
  }
  const std::string key = make_file_cache_key(path);
  _open_files.erase(key);
}

void DStorageRuntime::drain_and_evict_all() noexcept {
  std::lock_guard lock{_mutex};
  if (_file_upload_stream) {
    _file_upload_stream.synchronize();
  }
  if (_memory_upload_stream) {
    _memory_upload_stream.synchronize();
  }
  if (_download_stream) {
    _download_stream.synchronize();
  }
  _open_files.clear();
  _file_read_host_mem.reset();
  _upload_host_mem.reset();
  _download_host_mem.reset();
}

DStorageRuntimeStats DStorageRuntime::stats() const noexcept {
  std::lock_guard lock{_mutex};
  auto copy = _stats;
  copy.recoverable_errors = _recoverable_errors.load(std::memory_order_relaxed);
  return copy;
}

void DStorageRuntime::record_download_success_locked(std::size_t bytes) noexcept {
  ++_stats.download_batches;
  _stats.download_bytes += bytes;
}

void DStorageRuntime::record_fallback_locked() noexcept {
  ++_stats.fallbacks;
}

void DStorageRuntime::record_host_memory_peak_locked(std::size_t bytes) noexcept {
  _stats.host_memory_bytes_peak =
      std::max(_stats.host_memory_bytes_peak, static_cast<std::uint64_t>(bytes));
}

DStorageDownloadRing::DStorageDownloadRing(
    DStorageRuntime &runtime, std::size_t max_chunk_bytes) noexcept
    : _runtime{&runtime} {
  if (max_chunk_bytes == 0u || !runtime.can_download()) {
    return;
  }
  std::lock_guard lock{runtime.mutex()};
  if (!runtime.ensure_download_stream_locked()) {
    return;
  }
  const std::size_t aligned = align_up(
      max_chunk_bytes,
      std::max<std::size_t>(runtime.features().dstorage_host_memory_alignment, 1u));
  luisa::compute::DStorageHostMemoryOption opt{};
  opt.write_combined = false;
  opt.gpu_read_only = false;
  opt.usage = luisa::compute::DStorageHostMemoryUsage::Download;
  for (std::size_t i = 0u; i < kSlotCount; ++i) {
    _slots[i].emplace(runtime.device().allocate_dstorage_host_memory(aligned, opt));
    if (!(*_slots[i])) {
      for (std::size_t j = 0u; j <= i; ++j) {
        _slots[j].reset();
      }
      return;
    }
  }
  _slot_bytes = aligned;
  runtime.record_host_memory_peak_locked(aligned * kSlotCount);
  _ready = true;
}

DStorageDownloadRing::~DStorageDownloadRing() noexcept {
  if (_runtime != nullptr && _ready) {
    static_cast<void>(finish());
  }
}

bool DStorageDownloadRing::retire_slot(std::size_t slot_index) noexcept {
  auto &slot = _pending[slot_index];
  if (!slot.in_flight) {
    return true;
  }
  std::lock_guard lock{_runtime->mutex()};
  auto &ds = _runtime->download_stream_locked();
  ds.synchronize();
  const auto last_err = ds.poll_last_error();
  const bool fresh_err = _runtime->consume_download_error_locked() ||
                         static_cast<bool>(last_err);
  if (fresh_err) {
    _stream_error_latched = true;
  }
  const bool had_err = _stream_error_latched;
  if (!had_err && slot.dst_host != nullptr && slot.byte_count > 0u) {
    std::memcpy(slot.dst_host, _slots[slot_index]->span().data(),
                slot.byte_count);
    _runtime->record_download_success_locked(slot.byte_count);
  } else if (had_err) {
    _runtime->record_fallback_locked();
  }
  slot = {};
  bool any_in_flight = false;
  for (std::size_t i = 0u; i < kSlotCount; ++i) {
    if (_pending[i].in_flight) {
      any_in_flight = true;
      break;
    }
  }
  if (!any_in_flight) {
    _stream_error_latched = false;
  }
  return !had_err;
}

bool DStorageDownloadRing::prepare_next_slot() noexcept {
  if (!_ready || _runtime == nullptr) {
    return false;
  }
  return retire_slot(_next_slot);
}

bool DStorageDownloadRing::enqueue_chunk(
    luisa::compute::Stream &compute_stream,
    const luisa::compute::BufferView<float> &src_view,
    std::size_t float_count,
    float *dst_host) noexcept {
  if (!_ready || _runtime == nullptr || dst_host == nullptr) {
    return false;
  }
  if (float_count == 0u) {
    return true;
  }
  const std::size_t bytes = float_count * sizeof(float);
  if (bytes > _slot_bytes || src_view.size() < float_count) {
    return false;
  }
  const std::size_t offset_align = std::max<std::size_t>(
      _runtime->features().dstorage_download_device_offset_alignment, 1u);
  if ((src_view.offset_bytes() % offset_align) != 0u) {
    std::lock_guard lock{_runtime->mutex()};
    _runtime->record_fallback_locked();
    return false;
  }
  const std::size_t slot_index = _next_slot;

  // Retire the slot we are about to reuse before submitting new DMA into it.
  if (!retire_slot(slot_index)) {
    return false;
  }
  // If any other in-flight slot is still reading an overlapping range of the
  // same source buffer, retire it too so no caller can race on a reused buffer.
  const std::uint64_t src_handle = src_view.handle();
  const std::size_t src_offset = src_view.offset_bytes();
  for (std::size_t i = 0u; i < kSlotCount; ++i) {
    if (i == slot_index || !_pending[i].in_flight) {
      continue;
    }
    if (_pending[i].src_handle == src_handle &&
        src_offset < _pending[i].src_offset_bytes + _pending[i].byte_count &&
        _pending[i].src_offset_bytes < src_offset + bytes) {
      if (!retire_slot(i)) {
        return false;
      }
    }
  }

  // Wait for the compute stream to finish producing this staging chunk before
  // kicking off the download stream DMA (degrades cleanly on CUDA without
  // Vulkan ICD cross-stream events).
  if (compute_stream) {
    compute_stream << luisa::compute::synchronize();
  }

  std::lock_guard lock{_runtime->mutex()};
  bool any_in_flight = false;
  for (std::size_t i = 0u; i < kSlotCount; ++i) {
    if (_pending[i].in_flight) {
      any_in_flight = true;
      break;
    }
  }
  if (!any_in_flight) {
    _runtime->reset_download_error_locked();
    _stream_error_latched = false;
  }
  const auto sub_view = src_view.subview(0u, float_count);
  luisa::compute::DStorageDeviceView dev_view{sub_view};
  luisa::compute::DStorageCommandList cmd_list;
  cmd_list << dev_view.copy_to(*_slots[slot_index]);
  _runtime->download_stream_locked() << cmd_list.commit();

  _pending[slot_index] = PendingSlot{
      .in_flight = true,
      .src_handle = src_handle,
      .src_offset_bytes = src_offset,
      .byte_count = bytes,
      .dst_host = dst_host};
  _next_slot = (_next_slot + 1u) % kSlotCount;
  return true;
}

bool DStorageDownloadRing::finish() noexcept {
  if (!_ready || _runtime == nullptr) {
    return true;
  }
  bool ok = true;
  for (std::size_t i = 0u; i < kSlotCount; ++i) {
    const std::size_t idx = (_next_slot + i) % kSlotCount;
    if (!retire_slot(idx)) {
      ok = false;
    }
  }
  return ok;
}

} // namespace psycles::luisa_backend
