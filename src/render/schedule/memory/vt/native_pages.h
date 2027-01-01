#pragma once

#include "cache_formats.h"
#include "cache_prepack.h"

#include <luisa/core/stl/hash.h>
#include <psycles/core/parallel.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>
#include <utility>

namespace psycles::render::detail {

// The device never sees this cache. Its keys include the source revision,
// transforms, exact mip, border convention, storage format and tile coordinates.
// Store only complete pages and never infer visibility from the pack contents.
using VtNativeKey = std::array<std::uint64_t, 6>;
inline VtNativeKey vt_native_key(const VtPrepackedPageKey &page) noexcept {
  const auto &i = page.image;
  const auto &s = i.source;
  using U = std::uint64_t;
  return {s.content_hash_lo, s.content_hash_hi, s.encoded_byte_size,
          U{s.width} << 32 | s.height,
          U{s.storage} | (U{s.alpha_type} << 8) | (U{s.color_space} << 16) |
          (U{i.extension} << 24) | (U{i.compression} << 32) |
          (U{i.physical_tile_size} << 40) | (U{i.tile_border} << 48) |
          (U{i.mip_level} << 56),
          U{page.tile_x} << 32 | page.tile_y};
}

struct VtNativeKeyHash {
  std::size_t operator()(const VtNativeKey &k) const noexcept {
    return static_cast<std::size_t>(luisa::hash64(k.data(), sizeof(k), 0x5f8d2c18a10f7943ull));
  }
};

// Files are immutable after publication. Never truncate an existing target.
// A failed or obsolete cache must not affect the original source asset.
class VtNativeOutput {
  std::filesystem::path _dest, _tmp;
  std::ifstream _reader;
  std::uint64_t _flushed{};
public:
  std::ofstream stream;
  ~VtNativeOutput() noexcept {
    if (!_tmp.empty()) {
      if (_reader.is_open()) _reader.close();
      stream.close();
      std::error_code ec;
      std::filesystem::remove(_tmp, ec);
    }
  }
  bool open(const std::filesystem::path &dest) {
    std::error_code ec;
    if (dest.empty() || std::filesystem::exists(dest, ec) || ec) return false;
    _dest = dest;
    auto tmp = dest;
    tmp += ".tmp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    if (std::filesystem::exists(tmp, ec) || ec) return false;
    stream.open(tmp, std::ios::binary);
    if (!stream) return false;
    _tmp = std::move(tmp);
    return true;
  }
  // Only this writer knows the temporary name. A separate cursor keeps
  // reads from moving the append position or poisoning the output stream.
  bool read_at(std::uint64_t start, std::span<std::uint8_t> dst, std::uint64_t written) {
    if (_tmp.empty() || !stream.is_open() || !stream || start > written ||
        dst.size() > written - start) return false;
    if (start + dst.size() > _flushed) {
      if (!stream.flush()) return false;
      _flushed = written;
    }
    if (!_reader.is_open()) {
      _reader.open(_tmp, std::ios::binary);
      if (!_reader) return false;
    }
    _reader.clear();
    _reader.seekg(static_cast<std::streamoff>(start));
    return static_cast<bool>(_reader.read(reinterpret_cast<char *>(dst.data()),
                                          static_cast<std::streamsize>(dst.size())));
  }
  bool publish() {
    if (_tmp.empty()) return false;
    if (_reader.is_open()) _reader.close();
    stream.close();
    std::error_code ec;
    if (!stream || std::filesystem::exists(_dest, ec) || ec) return false;
    // Publish atomically without replacing a pack made concurrently.
#ifdef _WIN32
    // The Windows CRT rename refuses an existing destination and works on
    // volumes without hard links (e.g. exFAT). The two names are siblings.
    if (::_wrename(_tmp.c_str(), _dest.c_str()) != 0) return false;
    _tmp.clear();
#else
    std::filesystem::create_hard_link(_tmp, _dest, ec);
    if (ec) return false;
    std::filesystem::remove(_tmp, ec);
    if (!ec) _tmp.clear();
#endif
    return true;
  }
};

// Host RAM, including the room for full-image fallback, remains independent
// of how many physical tile slots the GPU can afford.
inline std::uint64_t vt_native_reuse_limit(std::uint64_t host, std::uint64_t available,
                                           std::uint64_t maximum) noexcept {
  return std::min({host - host / 4u, available / 8u, maximum});
}

inline std::uint64_t vt_native_budget(std::uint64_t host, std::uint64_t available,
                                      std::uint64_t gpu, std::uint64_t maximum,
                                      bool oversubscribed) noexcept {
  if (!oversubscribed || !gpu) return 0u;
  return std::min(vt_native_reuse_limit(host, available, maximum),
                  std::min(gpu, UINT64_MAX / 4u) * 4u);
}

// Classification happens in shader input space, after color and alpha.
// A scan covers the complete chain before selecting one pool per image.
struct VtNativeRange {
  bool unit{true}, hdr{true}, opaque{true}, scalar{true};
  void inspect(std::span<const float> rgba) noexcept {
    unsigned bad_unit = 0u, bad_hdr = 0u, alpha = 0u, rgb = 0u;
    for (std::size_t i = 0u; i < rgba.size(); i += 4u) {
      const auto r = rgba[i], g = rgba[i + 1u], b = rgba[i + 2u], a = rgba[i + 3u];
      const auto nonnegative = (r >= 0.f) & (g >= 0.f) & (b >= 0.f);
      bad_unit |= !(nonnegative & (r <= 1.f) & (g <= 1.f) & (b <= 1.f) & (a >= 0.f) & (a <= 1.f));
      bad_hdr |= !(nonnegative & (r <= 65504.f) & (g <= 65504.f) & (b <= 65504.f));
      alpha |= a != 1.f;
      rgb |= (r != g) | (g != b);
    }
    unit &= !bad_unit;
    hdr &= !bad_hdr;
    opaque &= !alpha;
    scalar &= !rgb;
  }
  [[nodiscard]] VtTileFormat format() const noexcept {
    if (scalar && opaque) return unit ? VtTileFormat::bc4 : VtTileFormat::float1;
    if (unit) return VtTileFormat::bc7;
    if (hdr && opaque) return VtTileFormat::bc6h;
    return VtTileFormat::float4;
  }
};

// In the native pack, the high bit distinguishes an affine BC page from
// a fixed-format BC page. Its suffix is covered by the record checksum.
inline constexpr std::uint8_t vt_native_range_flag = 0x80u;
inline constexpr std::uint32_t vt_range_words = 8u;
inline constexpr std::uint32_t vt_range_bytes = vt_range_words * sizeof(float);
inline bool vt_native_has_range(const VtPrepackedPageKey &k) noexcept {
  return (k.image.compression & vt_native_range_flag) != 0;
}

[[nodiscard]] bool vt_encode_native_page(std::span<const float> rgba,
    std::uint32_t side, VtTileFormat fmt, std::span<std::uint8_t> dst,
    bool adaptive = false);

class VtNativePages {
  // Page IDs are unique inside one VT layout. Use them for the fast RAM path.
  struct Item {
    std::uint32_t id;
    bool reused;
    std::vector<std::uint8_t> data;
  };
  std::list<Item> _lru;
  std::unordered_map<std::uint32_t, std::list<Item>::iterator> _resident;
  std::uint64_t _bytes{}, _initial{}, _limit{}, _ceiling{};
  std::uint64_t _host_room{UINT64_MAX};
  struct Record {
    VtNativeKey key;
    std::uint64_t bytes;
    std::uint64_t checksum;
  };
  static_assert(sizeof(Record) == 64u);
  struct Offset {
    std::uint64_t start, bytes, checksum;
    unsigned file;
  };
  std::unordered_map<VtNativeKey, Offset, VtNativeKeyHash> _index;
  static constexpr std::uint64_t magic = 0x5053565445585201ull;
  static constexpr std::uint64_t max_page = 128u * 128u * 16u;
  static constexpr std::size_t scan_window = 256u << 10u;
  static constexpr std::size_t min_page = 2048u;
  std::size_t _scan_width{};
  std::uint64_t _disk_limit{}, _written{};
  std::vector<std::unique_ptr<VtPageInput>> _inputs;
  std::filesystem::path _pending;
  VtNativeOutput _out;
  static std::uint64_t hash(const VtNativeKey &key, std::span<const std::uint8_t> bytes) noexcept {
    return luisa::hash64(bytes.data(), bytes.size(), luisa::hash64(key.data(), sizeof(key), magic));
  }

public:
  enum class Hit { miss, memory, disk };
  std::uint64_t disk_writes{};
  std::uint64_t evictions{};
  [[nodiscard]] std::uint64_t bytes() const noexcept { return _bytes; }
  [[nodiscard]] std::uint64_t limit() const noexcept { return std::min(_limit, _host_room); }
  [[nodiscard]] std::size_t indexed() const noexcept { return _index.size(); }
  [[nodiscard]] std::size_t scan_width() const noexcept { return _scan_width; }

  explicit VtNativePages(std::uint64_t initial, std::uint64_t reuse_limit = 0) noexcept
      : _initial(initial), _limit(initial), _ceiling(initial ? std::max(initial, reuse_limit) : 0) {}
  [[nodiscard]] std::vector<std::pair<std::uint64_t, VtNativeKey>> ordered_pages() const {
    std::vector<std::pair<std::uint64_t, VtNativeKey>> pages;
    pages.reserve(_index.size());
    for (const auto &[key, loc] : _index) pages.emplace_back(loc.start, key);
    std::sort(pages.begin(), pages.end());
    return pages;
  }

  // Published files remain immutable. A replay can extend the pack with a
  // sibling containing only new keys. Read-only mode never creates files.
  bool open(const std::filesystem::path &filename, std::uint64_t disk_limit,
            bool read_only = false, bool extend = false, std::size_t workers = 1u,
            std::uint64_t extra_index_budget = UINT64_MAX) {
    if (filename.empty() || disk_limit < sizeof(magic) || writing() || reading()) return false;
    struct File {
      std::filesystem::path name;
      std::uint64_t bytes;
    };
    std::vector<File> files;
    std::filesystem::path pending;
    std::error_code ec;
    auto name = filename;
    std::uint64_t used = 0;
    // Discover a bounded prefix. Defer enabling writes until every file
    // in the prefix has been validated and published in order.
    constexpr unsigned max_files = 64u;
    for (unsigned i = 0; i < max_files; ++i) {
      if (i != 0) {
        name = filename;
        name += ".part-" + std::to_string(i);
      }
      if (!std::filesystem::exists(name, ec)) {
        if (!ec && !read_only && (!i || extend)) pending = name;
        break;
      }
      const auto bytes = std::filesystem::file_size(name, ec);
      if (ec || bytes < sizeof(magic) || bytes > disk_limit - used) break;
      files.push_back({name, bytes});
      used += bytes;
      if (!extend || used == disk_limit) break;
    }
    struct Part {
      std::unique_ptr<VtPageInput> file;
      decltype(_index) index;
      bool valid{};
    };
    const auto scan = [](const File &desc, unsigned i, Part &part) {
      part.file = std::make_unique<VtPageInput>();
      if (!part.file->open(desc.name)) return false;
      const auto bytes = desc.bytes;
      std::uint64_t from_disk{};
      if (!part.file->read_at(0, {reinterpret_cast<std::uint8_t *>(&from_disk), sizeof(magic)}) ||
          from_disk != magic) return false;
      // Small tiles put millions of headers a few KiB apart. After two
      // consecutive small records, read a window instead of issuing a
      // seek/read pair for every header. Skip large payloads as before.
      constexpr std::size_t small = scan_window / 32u;
      std::vector<std::uint8_t> buffer;
      std::uint64_t first = 0, end = 0;
      unsigned consecutive_small = 0;
      for (std::uint64_t pos = sizeof(magic); pos < bytes;) {
        Record r{};
        if (bytes - pos < sizeof(r)) return false;
        if (pos + sizeof(r) > end) {
          // Includes headers split across a window boundary. Restart
          // exactly at the record, never at a rounded tile offset.
          const auto limit = consecutive_small >= 2u ? scan_window : sizeof(r);
          const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(limit, bytes - pos));
          if (buffer.size() < count) buffer.resize(count);
          if (!part.file->read_at(pos, {buffer.data(), count})) return false;
          first = pos;
          end = first + count;
        }
        std::memcpy(&r, buffer.data() + (pos - first), sizeof(r));
        pos += sizeof(r);
        if (r.bytes < min_page || r.bytes > max_page || r.bytes > bytes - pos ||
            !part.index.emplace(r.key, Offset{pos, r.bytes, r.checksum, i}).second)
          return false;
        pos += r.bytes;
        consecutive_small = r.bytes <= small ? consecutive_small + 1u : 0u;
      }
      return true;
    };
    // Each worker owns a separate stream and map. Bound outstanding
    // maps by the number of workers, even for a long chain of parts.
    if (used < scan_window) workers = 1u;
    workers = std::clamp<std::size_t>(workers, 1u, default_parallel_threads());
    for (std::size_t first = 0; first < files.size();) {
      // Serial indexing needs one temporary map even on a small host.
      // Estimate additional maps from the maximum possible record count,
      // with space for nodes, buckets and temporary storage during growth.
      constexpr auto entry_cost = 2u * (sizeof(Record) + sizeof(Offset) + 4u * sizeof(void *));
      auto extra = extra_index_budget;
      std::size_t n = 1u;
      while (first + n < files.size() && n < workers) {
        const auto records = files[first + n].bytes / (sizeof(Record) + min_page);
        if (extra < scan_window || records > (extra - scan_window) / entry_cost) break;
        extra -= scan_window + records * entry_cost;
        ++n;
      }
      _scan_width = std::max(_scan_width, n);
      std::vector<Part> batch(n);
      const auto run = [&](std::size_t j) {
        const auto i = first + j;
        batch[j].valid = scan(files[i], static_cast<unsigned>(i), batch[j]);
      };
      if (n == 1u) run(0u);
      else parallel_for(n, run, n);
      for (auto &part : batch) {
        // Retain the valid prefix on error. A duplicate within one
        // file is invalid. Across files the earliest entry wins.
        if (!part.valid) return reading();
        _inputs.emplace_back(std::move(part.file));
        if (_index.empty()) _index.swap(part.index);
        else _index.merge(part.index);
      }
      first += n;
    }
    if (pending.empty()) return reading();
    auto parent = filename.parent_path();
    if (parent.empty()) parent = ".";
    const auto free = std::filesystem::space(parent, ec).available;
    if (ec) return reading();
    _disk_limit = std::min<std::uint64_t>(disk_limit - used, free / 4u);
    if (_disk_limit < sizeof(magic) + sizeof(Record) + min_page) return reading();
    _pending = std::move(pending);
    return true;
  }

  [[nodiscard]] bool reading() const noexcept {
    return !_inputs.empty() || (disk_writes && _out.stream.is_open());
  }
  [[nodiscard]] bool writing() const noexcept { return !_pending.empty() || _out.stream.is_open(); }
  bool publish() { return disk_writes && _out.publish(); }
  void shrink_to(std::uint64_t n) noexcept {
    while (_bytes > n && !_lru.empty()) {
      _resident.erase(_lru.back().id);
      _bytes -= _lru.back().data.size();
      _lru.pop_back();
      ++evictions;
    }
  }
  void set_host_room(std::uint64_t available) noexcept {
    _host_room = available;
    shrink_to(limit());
  }
  void clear_memory() noexcept {
    shrink_to(0);
    _limit = std::min(_initial, _ceiling);
    _host_room = UINT64_MAX;
  }
  void keep(std::uint32_t id, std::span<const std::uint8_t> data) {
    const auto cap = limit();
    if (data.empty() || data.size() > cap || _resident.contains(id)) return;
    shrink_to(cap - data.size());
    try {
      _lru.push_front({id, false, {data.begin(), data.end()}});
      try {
        _resident.emplace(id, _lru.begin());
      } catch (...) {
        _lru.pop_front();
        throw;
      }
      _bytes += data.size();
    } catch (const std::bad_alloc &) {
      _ceiling = _limit = _bytes / 2u;
      shrink_to(_limit);
    }
  }

  [[nodiscard]] bool has_record(const VtPrepackedPageKey &page, std::size_t bytes) const {
    const auto it = _index.find(vt_native_key(page));
    return it != _index.end() && it->second.bytes == bytes;
  }

  struct DiskBatchItem {
    VtPrepackedPageKey page;
    std::span<std::uint8_t> dst;
  };

  void get_batch_disk(std::span<const DiskBatchItem> items,
                      std::span<std::uint8_t> hits) {
    std::fill(hits.begin(), hits.end(), std::uint8_t{0u});
    if (!reading() || items.empty()) return;
    struct Job {
      std::size_t idx;
      VtNativeKey key;
      Offset record;
    };
    std::vector<Job> immutable_jobs;
    immutable_jobs.reserve(items.size());
    for (std::size_t i = 0u; i < items.size(); ++i) {
      if (items[i].dst.empty()) continue;
      const auto key = vt_native_key(items[i].page);
      const auto it = _index.find(key);
      if (it == _index.end() || it->second.bytes != items[i].dst.size()) continue;
      const auto &rec = it->second;
      if (rec.file < _inputs.size()) {
        immutable_jobs.push_back(Job{i, key, rec});
      } else {
        if (_out.read_at(rec.start, items[i].dst, _written) &&
            hash(key, items[i].dst) == rec.checksum) {
          hits[i] = 1u;
        }
      }
    }
    if (immutable_jobs.empty()) return;
    // Sort by (file, offset) so concurrent pread/overlapped ReadFile calls
    // issue ascending disk I/O with strong OS readahead and queue depth.
    std::sort(immutable_jobs.begin(), immutable_jobs.end(),
              [](const Job &a, const Job &b) noexcept {
                return std::tie(a.record.file, a.record.start) <
                       std::tie(b.record.file, b.record.start);
              });
    auto run_one = [&](std::size_t j) noexcept {
      const auto &job = immutable_jobs[j];
      const auto dst = items[job.idx].dst;
      if (_inputs[job.record.file]->read_at(job.record.start, dst) &&
          hash(job.key, dst) == job.record.checksum) {
        hits[job.idx] = 1u;
      }
    };
    if (immutable_jobs.size() >= 4u) {
      parallel_for(immutable_jobs.size(), run_one);
    } else {
      for (std::size_t j = 0u; j < immutable_jobs.size(); ++j) run_one(j);
    }
  }

  Hit get(std::uint32_t id, const VtPrepackedPageKey &page, std::span<std::uint8_t> dst,
          bool use_ram = true) {
    const auto slot = use_ram ? _resident.find(id) : _resident.end();
    if (slot != _resident.end() && slot->second->data.size() == dst.size()) {
      // A RAM hit signals an actual GPU reload. Admit one extra byte per
      // reused byte, once per residency. Neither a streaming scan nor a
      // single very hot tile can unlock the whole host budget.
      if (_limit < _ceiling && !slot->second->reused) {
        _limit += std::min<std::uint64_t>(dst.size(), _ceiling - _limit);
        slot->second->reused = true;
      }
      _lru.splice(_lru.begin(), _lru, slot->second);
      std::memcpy(dst.data(), _lru.front().data.data(), dst.size());
      return Hit::memory;
    }
    if (!reading()) return Hit::miss;
    const auto key = vt_native_key(page);
    const auto it = _index.find(key);
    if (it == _index.end() || it->second.bytes != dst.size()) return Hit::miss;
    const auto &record = it->second;
    const bool ok = record.file < _inputs.size()
                        ? _inputs[record.file]->read_at(record.start, dst)
                        : _out.read_at(record.start, dst, _written);
    if (!ok || hash(key, dst) != record.checksum) return Hit::miss;
    if (use_ram) keep(id, dst);
    return Hit::disk;
  }

  void put(std::uint32_t id, const VtPrepackedPageKey &page, std::span<const std::uint8_t> data,
           bool use_ram = true) {
    if (use_ram) keep(id, data);
    if (!writing() || data.size() < min_page || data.size() > max_page) return;
    const auto key = vt_native_key(page);
    if (!key[2] || _index.contains(key)) return;
    if (!_pending.empty()) {
      auto name = std::exchange(_pending, {});
      if (!_out.open(name)) return;
      _out.stream.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
      _written = sizeof(magic);
    }
    if (!_out.stream || sizeof(Record) + data.size() > _disk_limit - _written) return;
    const Record r{key, data.size(), hash(key, data)};
    _out.stream.write(reinterpret_cast<const char *>(&r), sizeof(r));
    _out.stream.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!_out.stream) return;
    // Published inputs are fixed for this session. The next file index
    // denotes our private segment until it is closed for publication.
    _index.emplace(key, Offset{_written + sizeof(r), r.bytes, r.checksum,
                               static_cast<unsigned>(_inputs.size())});
    _written += sizeof(r) + data.size();
    ++disk_writes;
  }
};

} // namespace psycles::render::detail
