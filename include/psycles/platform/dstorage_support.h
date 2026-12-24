/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/platform/dstorage_support.h> through the Psycles::luisa target."
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/dstorage.h>
#include <luisa/runtime/event.h>
#include <luisa/runtime/stream.h>

#include <psycles/platform/device_features.h>

namespace psycles::luisa_backend {

// Conservative opt-in switch for DirectStorage transport paths
// (psycles_plans/dstorage.md section 5.3). `Off` always uses the portable
// copy_from / copy_to / std::ifstream path; `Auto` enables DirectStorage only
// when runtime capability probes succeed and falls back transparently on any
// recoverable I/O error.
enum class DStoragePathMode : std::uint8_t {
  Off = 0,
  Auto = 1,
};

struct DStorageRuntimeStats {
  std::uint64_t upload_batches{0u};
  std::uint64_t upload_bytes{0u};
  std::uint64_t download_batches{0u};
  std::uint64_t download_bytes{0u};
  std::uint64_t fallbacks{0u};
  std::uint64_t recoverable_errors{0u};
  std::uint64_t file_cache_hits{0u};
  std::uint64_t file_cache_misses{0u};
  std::uint64_t host_memory_bytes_peak{0u};
};

struct DStorageFileSliceRequest {
  std::uint64_t offset_bytes{0u};
  std::size_t size_bytes{0u};
};

// Unified RAII DirectStorage helper shared by OOC pack reads (U1), scene
// large-buffer uploads (U2), and film pass readback (D1).
//
// Direction and capability contracts:
// - Streams are created lazily so `Off` paths incur zero runtime cost.
// - A `Download` stream is NEVER created when `!features.dstorage_download`
//   (upload-only backends like Metal and no-DStorage backends fail closed to
//   the portable path).
// - Recoverable asynchronous I/O errors are captured via `set_error_callback`,
//   logged as warnings, counted in `stats()`, and trigger fallback rather than
//   crashing.
// - `drain_and_evict()` synchronizes and closes cached file handles so Windows
//   file-sharing never blocks pack append/rewrite.
class DStorageRuntime final {
public:
  DStorageRuntime(luisa::compute::Device &device,
                  const DeviceFeatureSet &features) noexcept;
  ~DStorageRuntime() noexcept;

  DStorageRuntime(const DStorageRuntime &) = delete;
  DStorageRuntime &operator=(const DStorageRuntime &) = delete;

  [[nodiscard]] const DeviceFeatureSet &features() const noexcept {
    return _features;
  }

  [[nodiscard]] bool can_upload_file() const noexcept {
    return static_cast<bool>(_device) && _features.dstorage_upload &&
           _features.dstorage_host_allocation;
  }

  [[nodiscard]] bool can_upload_memory() const noexcept {
    return static_cast<bool>(_device) && _features.dstorage_upload &&
           _features.dstorage_host_allocation;
  }

  [[nodiscard]] bool can_download() const noexcept {
    return static_cast<bool>(_device) && _features.dstorage_download &&
           _features.dstorage_host_allocation;
  }

  // U1: Batch-read one or more slices from `path` into host byte vectors via
  // a `FileSource` Upload stream and a CPU-readable (`Bidirectional`,
  // `gpu_read_only=false`, `write_combined=false`) staging allocation.
  // Returns false (and increments `stats().fallbacks`) on any error so callers
  // fall back to `std::ifstream`.
  [[nodiscard]] bool read_file_slices(
      const std::filesystem::path &path,
      luisa::span<const DStorageFileSliceRequest> slices,
      bool bypass_os_cache,
      luisa::vector<luisa::vector<std::byte>> &out_slices) noexcept;

  // U2: Upload `host_bytes` into a device buffer view via a `MemorySource`
  // Upload stream and a write-combined `Upload` host memory allocation.
  // Synchronizes / orders before returning so `compute_stream` observes the
  // uploaded bytes and the caller's source span can be released immediately.
  // Returns false (and increments `stats().fallbacks`) on unsupported/error so
  // callers fall back to `stream << buffer.copy_from(span)`.
  [[nodiscard]] bool upload_host_bytes_to_buffer(
      luisa::compute::Stream &compute_stream,
      std::uint64_t dst_buffer_handle,
      std::size_t dst_offset_bytes,
      luisa::span<const std::byte> host_bytes) noexcept;

  // D1: Download `float_count` floats from `src_view` into `dst_host` via a
  // `Download` stream and a CPU-readable (`Download`, `gpu_read_only=false`,
  // `write_combined=false`) pinned allocation. `compute_stream` is synchronized
  // before the DMA so resolved pixels are visible on every backend (including
  // CUDA without Vulkan ICD cross-stream events).
  [[nodiscard]] bool download_buffer_floats(
      luisa::compute::Stream &compute_stream,
      const luisa::compute::BufferView<float> &src_view,
      std::size_t float_count,
      luisa::span<float> dst_host) noexcept;

  // Synchronize file-upload work and close any cached `DStorageFile` matching
  // `path` (required before appending/truncating/renaming a pack on Windows).
  void drain_and_evict(const std::filesystem::path &path) noexcept;

  // Synchronize all active DStorage streams and release cached files/staging.
  void drain_and_evict_all() noexcept;

  [[nodiscard]] DStorageRuntimeStats stats() const noexcept;

  // Internal helper used by `DStorageDownloadRing`.
  [[nodiscard]] luisa::compute::Device &device() noexcept { return _device; }
  [[nodiscard]] bool ensure_download_stream_locked() noexcept;
  [[nodiscard]] luisa::compute::DStorageStream &download_stream_locked() noexcept {
    return _download_stream;
  }
  [[nodiscard]] std::mutex &mutex() noexcept { return _mutex; }
  void reset_download_error_locked() noexcept {
    _download_error_seen.store(false, std::memory_order_release);
  }
  [[nodiscard]] bool consume_download_error_locked() noexcept {
    return _download_error_seen.exchange(false, std::memory_order_acq_rel);
  }
  void record_download_success_locked(std::size_t bytes) noexcept;
  void record_fallback_locked() noexcept;
  void record_host_memory_peak_locked(std::size_t bytes) noexcept;

private:
  [[nodiscard]] bool ensure_file_upload_stream_locked() noexcept;
  [[nodiscard]] bool ensure_memory_upload_stream_locked() noexcept;
  [[nodiscard]] const luisa::compute::DStorageFile *acquire_file_locked(
      const std::filesystem::path &path, bool bypass_os_cache) noexcept;
  [[nodiscard]] bool ensure_upload_host_memory_locked(std::size_t bytes) noexcept;
  [[nodiscard]] bool ensure_file_host_memory_locked(std::size_t bytes) noexcept;
  [[nodiscard]] bool ensure_download_host_memory_locked(std::size_t bytes) noexcept;

  struct CachedOpenFile {
    luisa::compute::DStorageFile file;
    bool bypass_os_cache{false};
  };

  luisa::compute::Device _device;
  DeviceFeatureSet _features{};

  mutable std::mutex _mutex;
  luisa::compute::DStorageStream _file_upload_stream;
  luisa::compute::DStorageStream _memory_upload_stream;
  luisa::compute::DStorageStream _download_stream;
  luisa::compute::Event _download_event;
  bool _download_event_attempted{false};

  std::unordered_map<std::string, CachedOpenFile> _open_files;
  std::optional<luisa::compute::DStorageHostMemory> _file_read_host_mem;
  std::optional<luisa::compute::DStorageHostMemory> _upload_host_mem;
  std::optional<luisa::compute::DStorageHostMemory> _download_host_mem;

  std::atomic<bool> _file_upload_error_seen{false};
  std::atomic<bool> _memory_upload_error_seen{false};
  std::atomic<bool> _download_error_seen{false};
  std::atomic<std::uint64_t> _recoverable_errors{0u};
  DStorageRuntimeStats _stats{};
};

// Double-buffered pinned download ring for D1 film pass readback.
// Holds up to 2 CPU-readable `DStorageHostMemory` buffers (`usage=Download`,
// `gpu_read_only=false`, `write_combined=false`) so chunk N can be resolved
// while chunk N-1's host copy completes, with clean fallback to `copy_to` when
// download DStorage is unavailable or reports a recoverable error.
class DStorageDownloadRing final {
public:
  static constexpr std::size_t kSlotCount = 2u;

  DStorageDownloadRing(DStorageRuntime &runtime,
                       std::size_t max_chunk_bytes) noexcept;
  ~DStorageDownloadRing() noexcept;

  DStorageDownloadRing(const DStorageDownloadRing &) = delete;
  DStorageDownloadRing &operator=(const DStorageDownloadRing &) = delete;

  [[nodiscard]] bool ready() const noexcept { return _ready; }
  [[nodiscard]] std::size_t next_slot_index() const noexcept { return _next_slot; }

  // Retire the slot that `enqueue_chunk` will use next, ensuring any prior DMA
  // reading from that slot's associated device staging view has finished before
  // the caller overwrites that device staging view.
  [[nodiscard]] bool prepare_next_slot() noexcept;

  // Enqueue a DStorage download of `float_count` floats from `src_view` into
  // the next ring slot, to be copied into `dst_host` once completed. Caller
  // must ensure `compute_stream` has produced `src_view` before calling.
  [[nodiscard]] bool enqueue_chunk(
      luisa::compute::Stream &compute_stream,
      const luisa::compute::BufferView<float> &src_view,
      std::size_t float_count,
      float *dst_host) noexcept;

  // Drain any in-flight ring slot(s) and copy completed bytes into their target
  // `dst_host` spans. Returns false if any recoverable DStorage error occurred.
  [[nodiscard]] bool finish() noexcept;

private:
  struct PendingSlot {
    bool in_flight{false};
    std::uint64_t src_handle{0u};
    std::size_t src_offset_bytes{0u};
    std::size_t byte_count{0u};
    float *dst_host{nullptr};
  };

  [[nodiscard]] bool retire_slot(std::size_t slot_index) noexcept;

  DStorageRuntime *_runtime{nullptr};
  std::size_t _slot_bytes{0u};
  std::optional<luisa::compute::DStorageHostMemory> _slots[kSlotCount];
  PendingSlot _pending[kSlotCount]{};
  std::size_t _next_slot{0u};
  bool _stream_error_latched{false};
  bool _ready{false};
};

// U2 convenience helper: uses DirectStorage when `mode == Auto`, runtime
// supports memory-source upload, and `src.size_bytes() >= min_bytes`; falls
// back transparently to `stream << dst.copy_from(src)`.
template<typename T, typename U>
inline void upload_buffer_span_maybe_dstorage(
    DStorageRuntime *runtime,
    luisa::compute::Stream &stream,
    luisa::compute::Buffer<T> &dst,
    luisa::span<U> src,
    DStoragePathMode mode,
    std::size_t min_bytes) noexcept {
  static_assert(std::is_same_v<std::remove_const_t<U>, T>,
                "upload_buffer_span_maybe_dstorage: element type mismatch");
  if (src.empty()) {
    return;
  }
  const std::size_t bytes = src.size_bytes();
  if (mode == DStoragePathMode::Auto && runtime != nullptr &&
      bytes >= min_bytes && runtime->can_upload_memory()) {
    const auto raw = luisa::span<const std::byte>{
        reinterpret_cast<const std::byte *>(src.data()), bytes};
    if (runtime->upload_host_bytes_to_buffer(stream, dst.handle(), 0u, raw)) {
      return;
    }
  }
  stream << dst.copy_from(src);
}

} // namespace psycles::luisa_backend
