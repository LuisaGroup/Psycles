/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "openvdb_dense_reader.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace psycles::frontend_usd {
namespace {

constexpr std::uint32_t kVdbCompressZlib = 0x1u;
constexpr std::uint32_t kVdbCompressActiveMask = 0x2u;
constexpr std::uint32_t kVdbCompressBlosc = 0x4u;

constexpr std::uint8_t kBloscFlagShuffle = 0x01u;
constexpr std::uint8_t kBloscFlagMemcpyed = 0x02u;

struct BinaryCursor {
    std::span<const std::uint8_t> data;
    std::size_t pos{0u};

    [[nodiscard]] bool has(std::size_t n) const noexcept {
        return n <= data.size() && pos <= data.size() - n;
    }

    [[nodiscard]] bool read_bytes(void *dst, std::size_t n) noexcept {
        if (!has(n)) {
            return false;
        }
        if (n > 0u) {
            std::memcpy(dst, data.data() + pos, n);
            pos += n;
        }
        return true;
    }

    [[nodiscard]] bool skip(std::size_t n) noexcept {
        if (!has(n)) {
            return false;
        }
        pos += n;
        return true;
    }

    template <typename T>
    [[nodiscard]] bool read_pod(T &out) noexcept {
        return read_bytes(&out, sizeof(T));
    }

    [[nodiscard]] bool read_string(std::string &out) {
        std::uint32_t len = 0u;
        if (!read_pod(len) || !has(len)) {
            return false;
        }
        out.resize(len);
        if (len > 0u) {
            std::memcpy(out.data(), data.data() + pos, len);
            pos += len;
        }
        return true;
    }

    [[nodiscard]] bool skip_string() {
        std::uint32_t len = 0u;
        if (!read_pod(len)) {
            return false;
        }
        return skip(len);
    }
};

[[nodiscard]] bool lz4_raw_decode(const std::uint8_t *src, std::size_t src_len,
                                  std::uint8_t *dst, std::size_t dst_cap,
                                  std::size_t &out_len) noexcept {
    std::size_t si = 0u;
    std::size_t di = 0u;
    while (si < src_len) {
        const std::uint8_t token = src[si++];
        std::size_t lit_len = static_cast<std::size_t>(token >> 4u);
        if (lit_len == 15u) {
            for (;;) {
                if (si >= src_len) {
                    return false;
                }
                const std::uint8_t b = src[si++];
                lit_len += b;
                if (b != 255u) {
                    break;
                }
            }
        }
        if (lit_len > src_len - si || lit_len > dst_cap - di) {
            return false;
        }
        if (lit_len > 0u) {
            std::memcpy(dst + di, src + si, lit_len);
            si += lit_len;
            di += lit_len;
        }
        if (si >= src_len) {
            break;
        }
        if (src_len - si < 2u) {
            return false;
        }
        const std::size_t offset =
            static_cast<std::size_t>(src[si]) |
            (static_cast<std::size_t>(src[si + 1u]) << 8u);
        si += 2u;
        if (offset == 0u || offset > di) {
            return false;
        }
        std::size_t match_len = static_cast<std::size_t>(token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            for (;;) {
                if (si >= src_len) {
                    return false;
                }
                const std::uint8_t b = src[si++];
                match_len += b;
                if (b != 255u) {
                    break;
                }
            }
        }
        if (match_len > dst_cap - di) {
            return false;
        }
        const std::size_t match_start = di - offset;
        for (std::size_t k = 0u; k < match_len; ++k) {
            dst[di + k] = dst[match_start + k];
        }
        di += match_len;
    }
    out_len = di;
    return true;
}

[[nodiscard]] bool blosc1_decompress(std::span<const std::uint8_t> blob,
                                     std::vector<std::uint8_t> &out,
                                     std::string &diag) {
    if (blob.size() < 16u) {
        diag = "Blosc1 chunk shorter than 16-byte header";
        return false;
    }
    const std::uint8_t version = blob[0u];
    const std::uint8_t flags = blob[2u];
    const std::size_t typesize = std::max<std::size_t>(1u, blob[3u]);
    std::uint32_t nbytes = 0u;
    std::uint32_t blocksize = 0u;
    std::uint32_t cbytes = 0u;
    std::memcpy(&nbytes, blob.data() + 4u, 4u);
    std::memcpy(&blocksize, blob.data() + 8u, 4u);
    std::memcpy(&cbytes, blob.data() + 12u, 4u);
    if (version != 2u || cbytes > blob.size()) {
        diag = "Unsupported Blosc1 version or truncated payload";
        return false;
    }
    out.resize(nbytes);
    if (nbytes == 0u) {
        return true;
    }
    if ((flags & kBloscFlagMemcpyed) != 0u) {
        if (16u + static_cast<std::size_t>(nbytes) > blob.size()) {
            diag = "Truncated memcpy Blosc1 block";
            return false;
        }
        std::memcpy(out.data(), blob.data() + 16u, nbytes);
        return true;
    }
    if (blocksize == 0u) {
        diag = "Invalid Blosc1 blocksize=0";
        return false;
    }
    const std::size_t nblocks =
        (static_cast<std::size_t>(nbytes) + blocksize - 1u) / blocksize;
    if (16u + nblocks * 4u > blob.size()) {
        diag = "Truncated Blosc1 bstarts table";
        return false;
    }
    std::vector<std::uint32_t> bstarts(nblocks);
    std::memcpy(bstarts.data(), blob.data() + 16u, nblocks * 4u);

    std::vector<std::uint8_t> scratch;
    std::size_t dst_off = 0u;
    for (std::size_t b = 0u; b < nblocks; ++b) {
        const std::size_t blen =
            std::min<std::size_t>(blocksize, static_cast<std::size_t>(nbytes) - dst_off);
        const std::size_t pos = bstarts[b];
        const std::size_t blk_end =
            (b + 1u < nblocks) ? static_cast<std::size_t>(bstarts[b + 1u])
                               : static_cast<std::size_t>(cbytes);
        if (pos + 4u > blk_end || blk_end > blob.size()) {
            diag = "Corrupt Blosc1 block offset";
            return false;
        }
        std::int32_t csz0 = 0;
        std::memcpy(&csz0, blob.data() + pos, 4u);
        const std::size_t abs0 =
            static_cast<std::size_t>(csz0 < 0 ? -static_cast<std::int64_t>(csz0)
                                              : static_cast<std::int64_t>(csz0));
        const bool single_stream = (pos + 4u + abs0 == blk_end);

        scratch.resize(blen);
        if (single_stream) {
            if (pos + 4u + abs0 > blk_end) {
                diag = "Corrupt single Blosc1 stream";
                return false;
            }
            if (csz0 < 0 || abs0 == blen) {
                if (abs0 != blen) {
                    diag = "Mismatched uncompressed Blosc1 stream size";
                    return false;
                }
                std::memcpy(scratch.data(), blob.data() + pos + 4u, blen);
            } else {
                std::size_t decoded = 0u;
                if (!lz4_raw_decode(blob.data() + pos + 4u, abs0,
                                    scratch.data(), blen, decoded) ||
                    decoded != blen) {
                    diag = "LZ4 single-stream decode failed inside Blosc1 chunk";
                    return false;
                }
            }
        } else {
            const std::size_t nelems = blen / typesize;
            if (nelems * typesize != blen) {
                diag = "Blosc1 shuffled block not divisible by typesize";
                return false;
            }
            std::size_t sp = pos;
            std::size_t out_s = 0u;
            for (std::size_t s = 0u; s < typesize; ++s) {
                if (sp + 4u > blk_end) {
                    diag = "Truncated split Blosc1 stream header";
                    return false;
                }
                std::int32_t csz = 0;
                std::memcpy(&csz, blob.data() + sp, 4u);
                sp += 4u;
                const std::size_t acsz = static_cast<std::size_t>(
                    csz < 0 ? -static_cast<std::int64_t>(csz)
                            : static_cast<std::int64_t>(csz));
                if (sp + acsz > blk_end) {
                    diag = "Truncated split Blosc1 stream payload";
                    return false;
                }
                if (csz < 0 || acsz == nelems) {
                    if (acsz != nelems) {
                        diag = "Mismatched split raw Blosc1 stream size";
                        return false;
                    }
                    std::memcpy(scratch.data() + out_s, blob.data() + sp, nelems);
                } else {
                    std::size_t decoded = 0u;
                    if (!lz4_raw_decode(blob.data() + sp, acsz,
                                        scratch.data() + out_s, nelems, decoded) ||
                        decoded != nelems) {
                        diag = "LZ4 split-stream decode failed inside Blosc1 chunk";
                        return false;
                    }
                }
                sp += acsz;
                out_s += nelems;
            }
        }

        if ((flags & kBloscFlagShuffle) != 0u && typesize > 1u) {
            const std::size_t nelems = blen / typesize;
            std::uint8_t *dst_blk = out.data() + dst_off;
            for (std::size_t j = 0u; j < typesize; ++j) {
                const std::size_t base = j * nelems;
                for (std::size_t i = 0u; i < nelems; ++i) {
                    dst_blk[i * typesize + j] = scratch[base + i];
                }
            }
        } else {
            std::memcpy(out.data() + dst_off, scratch.data(), blen);
        }
        dst_off += blen;
    }
    return true;
}

[[nodiscard]] bool read_compressed_float_values(BinaryCursor &c,
                                                std::size_t slot_count,
                                                std::uint32_t gcomp,
                                                std::vector<float> &out_vals,
                                                std::string &diag) {
    out_vals.clear();
    if ((gcomp & kVdbCompressActiveMask) != 0u) {
        std::uint8_t meta = 0u;
        if (!c.read_pod(meta)) {
            diag = "Unexpected EOF reading active-mask metadata byte";
            return false;
        }
        if (meta == 2u || meta == 4u) {
            if (!c.skip(4u)) {
                return false;
            }
        } else if (meta == 5u) {
            if (!c.skip(8u)) {
                return false;
            }
        }
        if (meta == 3u || meta == 4u || meta == 5u) {
            if (!c.skip(slot_count / 8u)) {
                return false;
            }
        }
    }

    if ((gcomp & (kVdbCompressBlosc | kVdbCompressZlib)) != 0u ||
        (gcomp & kVdbCompressActiveMask) != 0u) {
        std::int64_t num_bytes = 0;
        if (!c.read_pod(num_bytes)) {
            diag = "Unexpected EOF reading compressed value byte count";
            return false;
        }
        if (num_bytes == 0) {
            return true;
        }
        if (num_bytes < 0) {
            const std::size_t raw_bytes = static_cast<std::size_t>(-num_bytes);
            if (!c.has(raw_bytes) || (raw_bytes % sizeof(float)) != 0u) {
                diag = "Invalid negative raw value buffer size in OpenVDB";
                return false;
            }
            out_vals.resize(raw_bytes / sizeof(float));
            return c.read_bytes(out_vals.data(), raw_bytes);
        }
        const std::size_t blob_len = static_cast<std::size_t>(num_bytes);
        if (!c.has(blob_len)) {
            diag = "Truncated compressed OpenVDB buffer";
            return false;
        }
        const auto blob = c.data.subspan(c.pos, blob_len);
        c.pos += blob_len;
        if ((gcomp & kVdbCompressBlosc) != 0u && blob_len >= 16u && blob[0u] == 2u) {
            std::vector<std::uint8_t> raw;
            if (!blosc1_decompress(blob, raw, diag)) {
                return false;
            }
            if ((raw.size() % sizeof(float)) != 0u) {
                diag = "Decompressed Blosc1 buffer not float-aligned";
                return false;
            }
            out_vals.resize(raw.size() / sizeof(float));
            if (!raw.empty()) {
                std::memcpy(out_vals.data(), raw.data(), raw.size());
            }
            return true;
        }
        if ((gcomp & kVdbCompressZlib) != 0u && (gcomp & kVdbCompressBlosc) == 0u) {
            diag = "Zlib-only OpenVDB compression is not supported by built-in reader";
            return false;
        }
        if ((blob_len % sizeof(float)) != 0u) {
            diag = "Uncompressed OpenVDB value blob not float-aligned";
            return false;
        }
        out_vals.resize(blob_len / sizeof(float));
        std::memcpy(out_vals.data(), blob.data(), blob_len);
        return true;
    }

    const std::size_t bytes = slot_count * sizeof(float);
    out_vals.resize(slot_count);
    return c.read_bytes(out_vals.data(), bytes);
}

[[nodiscard]] bool skip_meta_map(BinaryCursor &c, std::string &diag) {
    std::uint32_t count = 0u;
    if (!c.read_pod(count)) {
        diag = "Unexpected EOF reading OpenVDB MetaMap count";
        return false;
    }
    for (std::uint32_t i = 0u; i < count; ++i) {
        if (!c.skip_string() || !c.skip_string()) {
            diag = "Unexpected EOF reading OpenVDB metadata entry";
            return false;
        }
        std::uint32_t val_len = 0u;
        if (!c.read_pod(val_len) || !c.skip(val_len)) {
            diag = "Unexpected EOF skipping OpenVDB metadata payload";
            return false;
        }
    }
    return true;
}

struct ActiveTile {
    std::int32_t ox{0};
    std::int32_t oy{0};
    std::int32_t oz{0};
    std::int32_t dim{1};
    float val{0.0f};
};

struct LeafTopology {
    std::int32_t ox{0};
    std::int32_t oy{0};
    std::int32_t oz{0};
    std::array<std::uint64_t, 8u> value_mask{};
};

[[nodiscard]] float resolve_indexed_value(
    std::span<const float> vals,
    std::span<const std::uint64_t> vmask,
    std::span<const std::uint32_t> prefix_pop,
    std::size_t slot_idx,
    std::size_t total_slots,
    float fallback) noexcept {
    if (vals.size() == total_slots) {
        return vals[slot_idx];
    }
    const std::size_t word = slot_idx >> 6u;
    const std::size_t bit = slot_idx & 63u;
    const std::uint64_t mask_below = (bit == 0u) ? 0ull : ((1ull << bit) - 1ull);
    const std::size_t rank =
        static_cast<std::size_t>(prefix_pop[word]) +
        static_cast<std::size_t>(std::popcount(vmask[word] & mask_below));
    if (rank < vals.size()) {
        return vals[rank];
    }
    return fallback;
}

void build_mask_prefix(std::span<const std::uint64_t> mask,
                       std::vector<std::uint32_t> &prefix) {
    prefix.resize(mask.size());
    std::uint32_t acc = 0u;
    for (std::size_t w = 0u; w < mask.size(); ++w) {
        prefix[w] = acc;
        acc += static_cast<std::uint32_t>(std::popcount(mask[w]));
    }
}

[[nodiscard]] Vec3f transform_point_mat4(const Mat4f &m, float x, float y, float z) noexcept {
    const auto &e = m.elements;
    return {
        e[0u] * x + e[4u] * y + e[8u] * z + e[12u],
        e[1u] * x + e[5u] * y + e[9u] * z + e[13u],
        e[2u] * x + e[6u] * y + e[10u] * z + e[14u]};
}

} // namespace

bool read_openvdb_dense_float32(
    const std::filesystem::path &vdb_path,
    std::string_view desired_field_name,
    const Mat4f &local_to_core_world,
    float meters_per_unit,
    std::uint32_t max_dim,
    contract::VolumeGridDesc &out_grid,
    std::uint64_t *out_active_voxel_count,
    float *out_max_density_per_m,
    std::string *out_diagnostic) {
    auto fail = [&](std::string msg) -> bool {
        if (out_diagnostic != nullptr) {
            *out_diagnostic = std::move(msg);
        }
        return false;
    };

    if (meters_per_unit <= 0.0f || !std::isfinite(meters_per_unit)) {
        return fail("Invalid meters_per_unit for OpenVDB reader");
    }
    const bool native = max_dim == 0u;
    const auto safe_max_dim = native ? std::numeric_limits<std::uint32_t>::max() :
                                      std::max<std::uint32_t>(max_dim, 8u);

    std::ifstream file(vdb_path, std::ios::binary | std::ios::ate);
    if (!file) {
        return fail("Failed to open OpenVDB file: " + vdb_path.string());
    }
    const std::streamsize file_size_s = file.tellg();
    if (file_size_s <= 0) {
        return fail("Empty OpenVDB file: " + vdb_path.string());
    }
    file.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(file_size_s));
    if (!file.read(reinterpret_cast<char *>(bytes.data()), file_size_s)) {
        return fail("Failed to read OpenVDB file: " + vdb_path.string());
    }

    BinaryCursor c{std::span<const std::uint8_t>{bytes}};
    constexpr std::array<std::uint8_t, 8u> kExpectedMagic{
        0x20u, 0x42u, 0x44u, 0x56u, 0x00u, 0x00u, 0x00u, 0x00u};
    std::array<std::uint8_t, 8u> magic{};
    if (!c.read_bytes(magic.data(), 8u) || magic != kExpectedMagic) {
        return fail("Not a valid binary OpenVDB file: " + vdb_path.string());
    }

    std::uint32_t file_version = 0u;
    std::uint32_t lib_major = 0u;
    std::uint32_t lib_minor = 0u;
    std::uint8_t has_grid_offsets = 0u;
    if (!c.read_pod(file_version) || !c.read_pod(lib_major) ||
        !c.read_pod(lib_minor) || !c.read_pod(has_grid_offsets) ||
        !c.skip(36u)) { // fixed 36-byte UUID string
        return fail("Truncated OpenVDB file header");
    }
    static_cast<void>(lib_major);
    static_cast<void>(lib_minor);

    std::string diag;
    if (!skip_meta_map(c, diag)) {
        return fail(std::move(diag));
    }

    std::uint32_t grid_count = 0u;
    if (!c.read_pod(grid_count) || grid_count == 0u) {
        return fail("OpenVDB file contains zero grids");
    }

    bool found_grid = false;
    std::string matched_grid_name;
    std::uint64_t grid_pos = 0ull;
    std::uint64_t block_pos = 0ull;
    std::uint64_t end_pos = 0ull;
    std::uint32_t gcomp = 0u;
    std::array<double, 3u> vdb_scale{1.0, 1.0, 1.0};
    std::array<double, 3u> vdb_trans{0.0, 0.0, 0.0};

    for (std::uint32_t gi = 0u; gi < grid_count; ++gi) {
        std::string gname;
        std::string gtype;
        if (!c.read_string(gname) || !c.read_string(gtype) || !c.skip_string()) {
            return fail("Truncated OpenVDB grid descriptor");
        }
        grid_pos = 0ull;
        block_pos = 0ull;
        end_pos = 0ull;
        if (has_grid_offsets != 0u) {
            if (!c.read_pod(grid_pos) || !c.read_pod(block_pos) || !c.read_pod(end_pos)) {
                return fail("Truncated OpenVDB grid stream offsets");
            }
        }
        if (file_version >= 222u && has_grid_offsets != 0u) {
            if (!c.read_pod(gcomp)) {
                return fail("Truncated OpenVDB grid compression flags");
            }
        } else {
            gcomp = 0u;
        }
        if (!skip_meta_map(c, diag)) {
            return fail(std::move(diag));
        }

        std::string map_type;
        if (!c.read_string(map_type)) {
            return fail("Truncated OpenVDB Transform type");
        }
        vdb_scale = {1.0, 1.0, 1.0};
        vdb_trans = {0.0, 0.0, 0.0};
        if (map_type == "UniformScaleMap" || map_type == "ScaleMap" ||
            map_type == "UniformScaleTranslateMap" || map_type == "ScaleTranslateMap") {
            // ScaleTranslateMap serializes the translation first, followed
            // by the same five Vec3d records as ScaleMap. The last record
            // is a cached inverse derivative, not the origin.
            if (map_type == "UniformScaleTranslateMap" ||
                map_type == "ScaleTranslateMap") {
                if (!c.read_bytes(vdb_trans.data(), sizeof(vdb_trans))) {
                    return fail("Truncated OpenVDB ScaleTranslateMap translation");
                }
            }
            std::array<double, 15u> smap{};
            if (!c.read_bytes(smap.data(), sizeof(smap))) {
                return fail("Truncated OpenVDB ScaleMap parameters");
            }
            vdb_scale = {smap[0u], smap[1u], smap[2u]};
        } else if (map_type == "TranslationMap") {
            if (!c.read_bytes(vdb_trans.data(), sizeof(vdb_trans))) {
                return fail("Truncated OpenVDB TranslationMap");
            }
        } else if (map_type == "UnitaryMap") {
            if (!c.skip(sizeof(double) * 16u)) {
                return fail("Truncated OpenVDB UnitaryMap");
            }
        } else {
            return fail("Unsupported OpenVDB Transform map type: " + map_type);
        }

        const bool name_match =
            desired_field_name.empty() || (gname == desired_field_name);
        if (name_match && gtype == "Tree_float_5_4_3") {
            found_grid = true;
            matched_grid_name = gname;
            break;
        }
        if (has_grid_offsets == 0u || end_pos > bytes.size()) {
            return fail("Cannot skip non-matching OpenVDB grid without valid end_pos");
        }
        c.pos = static_cast<std::size_t>(end_pos);
    }

    if (!found_grid) {
        return fail("No matching Tree_float_5_4_3 grid found in " + vdb_path.string());
    }

    std::uint32_t buf_cnt = 0u;
    float bg_val = 0.0f;
    std::uint32_t num_tiles = 0u;
    std::uint32_t num_children = 0u;
    if (!c.read_pod(buf_cnt) || !c.read_pod(bg_val) ||
        !c.read_pod(num_tiles) || !c.read_pod(num_children)) {
        return fail("Truncated OpenVDB Tree root header");
    }
    if (buf_cnt != 1u) {
        return fail("Unsupported OpenVDB buffer count != 1");
    }

    std::vector<ActiveTile> active_tiles;
    for (std::uint32_t t = 0u; t < num_tiles; ++t) {
        std::int32_t tx = 0, ty = 0, tz = 0;
        float tval = 0.0f;
        std::uint8_t state = 0u;
        if (!c.read_pod(tx) || !c.read_pod(ty) || !c.read_pod(tz) ||
            !c.read_pod(tval) || !c.read_pod(state)) {
            return fail("Truncated OpenVDB root tile");
        }
        static_cast<void>(tx);
        static_cast<void>(ty);
        static_cast<void>(tz);
        static_cast<void>(tval);
        static_cast<void>(state);
    }

    std::vector<LeafTopology> leaf_topos;
    std::vector<std::uint64_t> cm5(512u);
    std::vector<std::uint64_t> vm5(512u);
    std::vector<std::uint64_t> cm4(64u);
    std::vector<std::uint64_t> vm4(64u);
    std::vector<std::uint32_t> prefix5;
    std::vector<std::uint32_t> prefix4;
    std::vector<float> vals5;
    std::vector<float> vals4;

    for (std::uint32_t c5 = 0u; c5 < num_children; ++c5) {
        std::int32_t ox5 = 0, oy5 = 0, oz5 = 0;
        if (!c.read_pod(ox5) || !c.read_pod(oy5) || !c.read_pod(oz5) ||
            !c.read_bytes(cm5.data(), 4096u) ||
            !c.read_bytes(vm5.data(), 4096u) ||
            !read_compressed_float_values(c, 32768u, gcomp, vals5, diag)) {
            return fail(diag.empty() ? "Truncated OpenVDB Internal5 node" : diag);
        }
        build_mask_prefix(vm5, prefix5);
        for (std::size_t w5 = 0u; w5 < 512u; ++w5) {
            std::uint64_t tile_bits = vm5[w5] & ~cm5[w5];
            while (tile_bits != 0ull) {
                const unsigned bit = static_cast<unsigned>(std::countr_zero(tile_bits));
                tile_bits &= (tile_bits - 1ull);
                const std::size_t idx5 = (w5 << 6u) | bit;
                const float tv = resolve_indexed_value(vals5, vm5, prefix5, idx5, 32768u, bg_val);
                const std::int32_t cx5 = static_cast<std::int32_t>((idx5 >> 10u) & 31u);
                const std::int32_t cy5 = static_cast<std::int32_t>((idx5 >> 5u) & 31u);
                const std::int32_t cz5 = static_cast<std::int32_t>(idx5 & 31u);
                active_tiles.push_back(ActiveTile{
                    .ox = ox5 + cx5 * 128,
                    .oy = oy5 + cy5 * 128,
                    .oz = oz5 + cz5 * 128,
                    .dim = 128,
                    .val = tv});
            }
        }
        for (std::size_t w5 = 0u; w5 < 512u; ++w5) {
            std::uint64_t child_bits = cm5[w5];
            while (child_bits != 0ull) {
                const unsigned bit5 = static_cast<unsigned>(std::countr_zero(child_bits));
                child_bits &= (child_bits - 1ull);
                const std::size_t idx5 = (w5 << 6u) | bit5;
                const std::int32_t ox4 =
                    ox5 + static_cast<std::int32_t>((idx5 >> 10u) & 31u) * 128;
                const std::int32_t oy4 =
                    oy5 + static_cast<std::int32_t>((idx5 >> 5u) & 31u) * 128;
                const std::int32_t oz4 =
                    oz5 + static_cast<std::int32_t>(idx5 & 31u) * 128;

                if (!c.read_bytes(cm4.data(), 512u) ||
                    !c.read_bytes(vm4.data(), 512u) ||
                    !read_compressed_float_values(c, 4096u, gcomp, vals4, diag)) {
                    return fail(diag.empty() ? "Truncated OpenVDB Internal4 node" : diag);
                }
                build_mask_prefix(vm4, prefix4);
                for (std::size_t w4 = 0u; w4 < 64u; ++w4) {
                    std::uint64_t tile_bits4 = vm4[w4] & ~cm4[w4];
                    while (tile_bits4 != 0ull) {
                        const unsigned bit4 = static_cast<unsigned>(std::countr_zero(tile_bits4));
                        tile_bits4 &= (tile_bits4 - 1ull);
                        const std::size_t idx4 = (w4 << 6u) | bit4;
                        const float tv = resolve_indexed_value(vals4, vm4, prefix4, idx4, 4096u, bg_val);
                        const std::int32_t cx4 = static_cast<std::int32_t>((idx4 >> 8u) & 15u);
                        const std::int32_t cy4 = static_cast<std::int32_t>((idx4 >> 4u) & 15u);
                        const std::int32_t cz4 = static_cast<std::int32_t>(idx4 & 15u);
                        active_tiles.push_back(ActiveTile{
                            .ox = ox4 + cx4 * 8,
                            .oy = oy4 + cy4 * 8,
                            .oz = oz4 + cz4 * 8,
                            .dim = 8,
                            .val = tv});
                    }
                }
                for (std::size_t w4 = 0u; w4 < 64u; ++w4) {
                    std::uint64_t leaf_bits = cm4[w4];
                    while (leaf_bits != 0ull) {
                        const unsigned bit4 = static_cast<unsigned>(std::countr_zero(leaf_bits));
                        leaf_bits &= (leaf_bits - 1ull);
                        const std::size_t idx4 = (w4 << 6u) | bit4;
                        LeafTopology lt{};
                        lt.ox = ox4 + static_cast<std::int32_t>((idx4 >> 8u) & 15u) * 8;
                        lt.oy = oy4 + static_cast<std::int32_t>((idx4 >> 4u) & 15u) * 8;
                        lt.oz = oz4 + static_cast<std::int32_t>(idx4 & 15u) * 8;
                        if (!c.read_bytes(lt.value_mask.data(), 64u)) {
                            return fail("Truncated OpenVDB Leaf3 topology mask");
                        }
                        leaf_topos.push_back(lt);
                    }
                }
            }
        }
    }

    if (has_grid_offsets != 0u && block_pos != 0ull && c.pos != static_cast<std::size_t>(block_pos)) {
        return fail("OpenVDB topology parse offset mismatch before leaf buffers");
    }

    // Compute exact index-space active bounding box from leaf topology + active tiles.
    std::int32_t idx_min[3] = {
        std::numeric_limits<std::int32_t>::max(),
        std::numeric_limits<std::int32_t>::max(),
        std::numeric_limits<std::int32_t>::max()};
    std::int32_t idx_max[3] = {
        std::numeric_limits<std::int32_t>::min(),
        std::numeric_limits<std::int32_t>::min(),
        std::numeric_limits<std::int32_t>::min()};
    std::uint64_t total_active_voxels = 0ull;

    for (const auto &t : active_tiles) {
        idx_min[0] = std::min(idx_min[0], t.ox);
        idx_min[1] = std::min(idx_min[1], t.oy);
        idx_min[2] = std::min(idx_min[2], t.oz);
        idx_max[0] = std::max(idx_max[0], t.ox + t.dim - 1);
        idx_max[1] = std::max(idx_max[1], t.oy + t.dim - 1);
        idx_max[2] = std::max(idx_max[2], t.oz + t.dim - 1);
        const std::uint64_t td = static_cast<std::uint64_t>(t.dim);
        total_active_voxels += td * td * td;
    }
    for (const auto &lt : leaf_topos) {
        for (std::size_t w = 0u; w < 8u; ++w) {
            std::uint64_t bits = lt.value_mask[w];
            while (bits != 0ull) {
                const unsigned bit = static_cast<unsigned>(std::countr_zero(bits));
                bits &= (bits - 1ull);
                const std::size_t idx = (w << 6u) | bit;
                const std::int32_t vx = lt.ox + static_cast<std::int32_t>((idx >> 6u) & 7u);
                const std::int32_t vy = lt.oy + static_cast<std::int32_t>((idx >> 3u) & 7u);
                const std::int32_t vz = lt.oz + static_cast<std::int32_t>(idx & 7u);
                idx_min[0] = std::min(idx_min[0], vx);
                idx_min[1] = std::min(idx_min[1], vy);
                idx_min[2] = std::min(idx_min[2], vz);
                idx_max[0] = std::max(idx_max[0], vx);
                idx_max[1] = std::max(idx_max[1], vy);
                idx_max[2] = std::max(idx_max[2], vz);
                ++total_active_voxels;
            }
        }
    }

    if (total_active_voxels == 0ull || idx_min[0] > idx_max[0]) {
        return fail("OpenVDB grid contains zero active voxels: " + vdb_path.string());
    }

    auto index_to_core_pos = [&](double fx, double fy, double fz) noexcept -> Vec3f {
        const float ux = static_cast<float>(fx * vdb_scale[0] + vdb_trans[0]);
        const float uy = static_cast<float>(fy * vdb_scale[1] + vdb_trans[1]);
        const float uz = static_cast<float>(fz * vdb_scale[2] + vdb_trans[2]);
        return transform_point_mat4(local_to_core_world, ux, uy, uz);
    };

    Vec3f bounds_min{
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()};
    Vec3f bounds_max{
        -std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::max()};
    const double ix0 = static_cast<double>(idx_min[0]) - 0.5;
    const double ix1 = static_cast<double>(idx_max[0]) + 0.5;
    const double iy0 = static_cast<double>(idx_min[1]) - 0.5;
    const double iy1 = static_cast<double>(idx_max[1]) + 0.5;
    const double iz0 = static_cast<double>(idx_min[2]) - 0.5;
    const double iz1 = static_cast<double>(idx_max[2]) + 0.5;
    for (const double fx : {ix0, ix1}) {
        for (const double fy : {iy0, iy1}) {
            for (const double fz : {iz0, iz1}) {
                const Vec3f p = index_to_core_pos(fx, fy, fz);
                bounds_min.x = std::min(bounds_min.x, p.x);
                bounds_min.y = std::min(bounds_min.y, p.y);
                bounds_min.z = std::min(bounds_min.z, p.z);
                bounds_max.x = std::max(bounds_max.x, p.x);
                bounds_max.y = std::max(bounds_max.y, p.y);
                bounds_max.z = std::max(bounds_max.z, p.z);
            }
        }
    }

    // Determine axis permutation between VDB index axes (0,1,2) and core axes (X,Y,Z).
    const Vec3f origin_c = index_to_core_pos(0.0, 0.0, 0.0);
    const Vec3f axis_c[3] = {
        index_to_core_pos(1.0, 0.0, 0.0),
        index_to_core_pos(0.0, 1.0, 0.0),
        index_to_core_pos(0.0, 0.0, 1.0)};
    int vdb_to_core_axis[3] = {-1, -1, -1};
    bool reversed[3]{};
    bool is_axis_aligned = true;
    std::uint32_t src_core_dims[3] = {1u, 1u, 1u};
    for (int k = 0; k < 3; ++k) {
        const float dx = std::fabs(axis_c[k].x - origin_c.x);
        const float dy = std::fabs(axis_c[k].y - origin_c.y);
        const float dz = std::fabs(axis_c[k].z - origin_c.z);
        const float mx = std::max({dx, dy, dz});
        const float sum = dx + dy + dz;
        if (mx <= 1.0e-7f || (sum - mx) > 1.0e-4f * mx) {
            is_axis_aligned = false;
        }
        const int ca = (dx >= dy && dx >= dz) ? 0 : (dy >= dz ? 1 : 2);
        vdb_to_core_axis[k] = ca;
        reversed[k] = ca == 0 ? axis_c[k].x < origin_c.x :
                      ca == 1 ? axis_c[k].y < origin_c.y : axis_c[k].z < origin_c.z;
        const auto span = static_cast<std::int64_t>(idx_max[k]) - idx_min[k] + 1;
        if (span <= 0 || span > std::numeric_limits<std::int32_t>::max()) {
            return fail("OpenVDB source dimension exceeds the index range");
        }
        src_core_dims[ca] = static_cast<std::uint32_t>(span);
    }
    if (!is_axis_aligned ||
        vdb_to_core_axis[0] == vdb_to_core_axis[1] ||
        vdb_to_core_axis[0] == vdb_to_core_axis[2] ||
        vdb_to_core_axis[1] == vdb_to_core_axis[2]) {
        if (native) {
            return fail("Native dense VDB requires an axis-aligned transform up to permutation and sign");
        }
        is_axis_aligned = false;
        src_core_dims[0] = safe_max_dim;
        src_core_dims[1] = safe_max_dim;
        src_core_dims[2] = safe_max_dim;
    }

    std::uint32_t dims[3] = {src_core_dims[0], src_core_dims[1], src_core_dims[2]};
    const std::uint32_t xy_max = std::max(dims[0], dims[1]);
    if (xy_max > safe_max_dim) {
        const double scale_xy = static_cast<double>(safe_max_dim) / static_cast<double>(xy_max);
        dims[0] = std::max<std::uint32_t>(
            1u, static_cast<std::uint32_t>(std::llround(static_cast<double>(dims[0]) * scale_xy)));
        dims[1] = std::max<std::uint32_t>(
            1u, static_cast<std::uint32_t>(std::llround(static_cast<double>(dims[1]) * scale_xy)));
    }
    dims[2] = std::clamp<std::uint32_t>(dims[2], 1u, safe_max_dim);

    const float extent[3] = {
        std::max(bounds_max.x - bounds_min.x, 1.0e-5f),
        std::max(bounds_max.y - bounds_min.y, 1.0e-5f),
        std::max(bounds_max.z - bounds_min.z, 1.0e-5f)};
    const float inv_ext[3] = {1.0f / extent[0], 1.0f / extent[1], 1.0f / extent[2]};

    auto core_to_bin = [&](const Vec3f &p, std::uint32_t &bx, std::uint32_t &by, std::uint32_t &bz) noexcept {
        const float u = std::clamp((p.x - bounds_min.x) * inv_ext[0], 0.0f, 0.999999f);
        const float v = std::clamp((p.y - bounds_min.y) * inv_ext[1], 0.0f, 0.999999f);
        const float w = std::clamp((p.z - bounds_min.z) * inv_ext[2], 0.0f, 0.999999f);
        bx = std::min<std::uint32_t>(dims[0] - 1u, static_cast<std::uint32_t>(u * static_cast<float>(dims[0])));
        by = std::min<std::uint32_t>(dims[1] - 1u, static_cast<std::uint32_t>(v * static_cast<float>(dims[1])));
        bz = std::min<std::uint32_t>(dims[2] - 1u, static_cast<std::uint32_t>(w * static_cast<float>(dims[2])));
    };

    if (dims[0] > std::numeric_limits<std::uint32_t>::max() / dims[1] / dims[2]) {
        return fail("Dense OpenVDB grid exceeds the device voxel index range");
    }
    const std::size_t total_bins = static_cast<std::size_t>(dims[0]) * dims[1] * dims[2];
    const double unit_density_scale = 1.0 / static_cast<double>(meters_per_unit);
    std::vector<float> dense_vals(total_bins, 0.0f);
    float peak_density = 0.0f;
    std::vector<double> bin_sum(native ? 0u : total_bins, 0.0);
    std::vector<std::uint32_t> bin_hits(is_axis_aligned ? 0u : total_bins, 0u);

    std::array<std::vector<std::uint32_t>, 3u> axis_counts;
    if (is_axis_aligned && !native) {
        for (int ca = 0; ca < 3; ++ca) {
            axis_counts[static_cast<std::size_t>(ca)].assign(dims[ca], 0u);
        }
        for (int k = 0; k < 3; ++k) {
            const int ca = vdb_to_core_axis[k];
            for (std::int32_t iv = idx_min[k]; iv <= idx_max[k]; ++iv) {
                const Vec3f p = index_to_core_pos(
                    k == 0 ? static_cast<double>(iv) : static_cast<double>(idx_min[0]),
                    k == 1 ? static_cast<double>(iv) : static_cast<double>(idx_min[1]),
                    k == 2 ? static_cast<double>(iv) : static_cast<double>(idx_min[2]));
                std::uint32_t b[3]{};
                core_to_bin(p, b[0], b[1], b[2]);
                ++axis_counts[static_cast<std::size_t>(ca)][b[ca]];
            }
        }
    }

    auto accumulate_voxel = [&](std::int32_t vx, std::int32_t vy, std::int32_t vz, float val) noexcept {
        if (!std::isfinite(val) || val <= 0.0f) {
            return;
        }
        if (native) {
            // VDB tiles and active leaf voxels are disjoint. Place each sample
            // exactly once without a floating-point world-space round trip.
            const std::int32_t idx[3] = {vx, vy, vz};
            std::uint32_t coord[3]{};
            for (int k = 0; k < 3; ++k) {
                coord[vdb_to_core_axis[k]] = static_cast<std::uint32_t>(
                    reversed[k] ? idx_max[k] - idx[k] : idx[k] - idx_min[k]);
            }
            const auto lin = (static_cast<std::size_t>(coord[2]) * dims[1] + coord[1]) *
                             dims[0] + coord[0];
            const float density = static_cast<float>(static_cast<double>(val) * unit_density_scale);
            dense_vals[lin] = std::isfinite(density) ? density : 0.0f;
            peak_density = std::max(peak_density, dense_vals[lin]);
            return;
        }
        const Vec3f p = index_to_core_pos(
            static_cast<double>(vx), static_cast<double>(vy), static_cast<double>(vz));
        std::uint32_t bx = 0u, by = 0u, bz = 0u;
        core_to_bin(p, bx, by, bz);
        const std::size_t lin =
            (static_cast<std::size_t>(bz) * dims[1] + by) * dims[0] + bx;
        bin_sum[lin] += static_cast<double>(val);
        if (!is_axis_aligned) {
            ++bin_hits[lin];
        }
    };

    // Scatter active Internal4/Internal5 tiles.
    for (const auto &t : active_tiles) {
        if (!std::isfinite(t.val) || t.val <= 0.0f) {
            continue;
        }
        for (std::int32_t dz = 0; dz < t.dim; ++dz) {
            for (std::int32_t dy = 0; dy < t.dim; ++dy) {
                for (std::int32_t dx = 0; dx < t.dim; ++dx) {
                    accumulate_voxel(t.ox + dx, t.oy + dy, t.oz + dz, t.val);
                }
            }
        }
    }

    // Stream and scatter all Leaf3 voxel buffers.
    std::array<std::uint64_t, 8u> vm3{};
    std::vector<std::uint32_t> prefix3;
    std::vector<float> vals3;
    for (const auto &lt : leaf_topos) {
        if (!c.read_bytes(vm3.data(), 64u) ||
            !read_compressed_float_values(c, 512u, gcomp, vals3, diag)) {
            return fail(diag.empty() ? "Truncated OpenVDB Leaf3 voxel buffer" : diag);
        }
        build_mask_prefix(vm3, prefix3);
        for (std::size_t w = 0u; w < 8u; ++w) {
            std::uint64_t bits = vm3[w];
            while (bits != 0ull) {
                const unsigned bit = static_cast<unsigned>(std::countr_zero(bits));
                bits &= (bits - 1ull);
                const std::size_t idx = (w << 6u) | bit;
                const float v = resolve_indexed_value(vals3, vm3, prefix3, idx, 512u, bg_val);
                const std::int32_t vx = lt.ox + static_cast<std::int32_t>((idx >> 6u) & 7u);
                const std::int32_t vy = lt.oy + static_cast<std::int32_t>((idx >> 3u) & 7u);
                const std::int32_t vz = lt.oz + static_cast<std::int32_t>(idx & 7u);
                accumulate_voxel(vx, vy, vz, v);
            }
        }
    }

    for (std::uint32_t z = 0u; !native && z < dims[2]; ++z) {
        const std::size_t cz = is_axis_aligned ? axis_counts[2u][z] : 1u;
        for (std::uint32_t y = 0u; y < dims[1]; ++y) {
            const std::size_t cy = is_axis_aligned ? axis_counts[1u][y] : 1u;
            for (std::uint32_t x = 0u; x < dims[0]; ++x) {
                const std::size_t lin =
                    (static_cast<std::size_t>(z) * dims[1] + y) * dims[0] + x;
                const std::size_t denom = is_axis_aligned
                                              ? std::max<std::size_t>(1u, axis_counts[0u][x] * cy * cz)
                                              : std::max<std::size_t>(1u, bin_hits[lin]);
                const float v = static_cast<float>(
                    std::max(0.0, (bin_sum[lin] / static_cast<double>(denom)) * unit_density_scale));
                dense_vals[lin] = std::isfinite(v) ? v : 0.0f;
                peak_density = std::max(peak_density, dense_vals[lin]);
            }
        }
    }

    out_grid = contract::VolumeGridDesc{};
    out_grid.name = matched_grid_name;
    out_grid.format = contract::VolumeGridFormat::dense_float32;
    out_grid.channels = 1u;
    out_grid.index_to_object = Mat4f{};
    out_grid.bounds_min = bounds_min;
    out_grid.bounds_max = bounds_max;
    out_grid.source_path = vdb_path.string();
    const std::uint32_t header_u32[4] = {dims[0], dims[1], dims[2], 0u};
    out_grid.payload.resize(16u + total_bins * sizeof(float));
    std::memcpy(out_grid.payload.data(), header_u32, 16u);
    std::memcpy(out_grid.payload.data() + 16u, dense_vals.data(), total_bins * sizeof(float));

    if (out_active_voxel_count != nullptr) {
        *out_active_voxel_count = total_active_voxels;
    }
    if (out_max_density_per_m != nullptr) {
        *out_max_density_per_m = peak_density;
    }
    return true;
}

} // namespace psycles::frontend_usd
