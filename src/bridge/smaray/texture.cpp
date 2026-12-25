#include "import.h"
#include <psycles/io/image_path.h>

#include <algorithm>
#include <charconv>
#include <cstring>

#ifdef PSYCLES_WITH_OPENIMAGEIO
#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imageio.h>
#endif

namespace psycles::adapter::smaray::detail {
namespace {

using Bytes = std::vector<std::uint8_t>;

// Supply an in-memory DX10 header for the shared image decoder. BC blocks
// remain byte-for-byte identical, including the authored lower levels.
Bytes embedded_image(Import &job, const Texture &t, const std::string &key) {
    auto &r = job.r;
    r.seek(t.start);
    const auto w = t.width, h = t.height;
    if (!w || !h || std::uint64_t{w} * h > UINT32_MAX || t.mips > 31u) {
        r.fail("invalid image extent " + key);
    }
    const auto count = std::size_t{w} * h;
    if (t.format == 11u) {
#ifdef PSYCLES_WITH_OPENIMAGEIO
        if (t.size < count * 8ull) { r.fail("short RGBA16F image " + key); }
        std::vector<std::uint16_t> pixels(count * 4u);
        r.read(pixels.data(), count * 8u);
        // OIIO's DDS reader does not support DXGI R16G16B16A16_FLOAT.
        // The same lossless half data can be passed through its EXR reader.
        Bytes bytes;
        OIIO::Filesystem::IOVecOutput proxy{bytes};
        auto writer = OIIO::ImageOutput::create("memory.exr", &proxy);
        OIIO::ImageSpec spec(static_cast<int>(w), static_cast<int>(h), 4, OIIO::TypeDesc::HALF);
        spec.attribute("oiio:UnassociatedAlpha", 1);
        if (!writer || !writer->open("memory.exr", spec) ||
            !writer->write_image(OIIO::TypeDesc::HALF, pixels.data()) || !writer->close()) {
            r.fail("cannot encode in-memory half image " + key);
        }
        return bytes;
#else
        r.fail("RGBA16F image requires OpenImageIO");
#endif
    }
    const bool bc = t.format == 4 || t.format == 5;
    const bool single = t.format == 6;
    if (!bc && !single && t.format != 8) {
        r.fail("unsupported embedded format " + std::to_string(t.format) + " " + key);
    }
    const auto bc_size = [](std::uint64_t x, std::uint64_t y) {
        return ((x + 3u) / 4u) * ((y + 3u) / 4u) * 16u;
    };
    const auto levels = bc ? t.mips + 1u : 1u;
    std::uint64_t bytes = 0;
    for (unsigned i = 0; i < levels; ++i) {
        bytes += bc ? bc_size(std::max(w >> i, 1u), std::max(h >> i, 1u)) : count * 4ull;
    }
    if (bytes > UINT32_MAX || (single ? count : bytes) > t.size) { r.fail("short image " + key); }
    std::array<std::uint32_t, 37> header{};
    header[0] = 0x20534444u; // DDS
    header[1] = 124u;
    header[2] = (bc ? 0x81007u : 0x100fu) | (levels > 1u ? 0x20000u : 0u);
    header[3] = h;
    header[4] = w;
    header[5] = bc ? static_cast<std::uint32_t>(bc_size(w, h)) : w * 4u;
    header[7] = levels;
    header[19] = 32u;
    header[20] = 4u;
    header[21] = 0x30315844u; // DX10
    header[27] = levels > 1u ? 0x401008u : 0x1000u;
    header[32] = t.format == 4 ? 95u : t.format == 5 ? 98u : 28u; // BC6H_UF16, BC7_UNORM, RGBA8
    header[33] = 3u;
    header[35] = 1u;
    Bytes result(sizeof(header) + static_cast<std::size_t>(bytes));
    std::memcpy(result.data(), header.data(), sizeof(header));
    auto *dst = result.data() + sizeof(header);
    if (single) {
        Bytes values(count);
        r.read(values.data(), count);
        for (std::size_t i = 0; i < count; ++i) {
            std::fill_n(dst + 4u * i, 3u, values[i]);
            dst[4u * i + 3u] = 255u;
        }
    } else { r.read(dst, static_cast<std::size_t>(bytes)); }
    return result;
}

// A virtual key such as /project/maps/a.tx can be mirrored below a directory
// supplied by the caller. No basename searches, drive names or parent escapes.
template<typename Target>
bool external_image(Import &job, const std::string &key, Target &target, std::string &codec) {
    namespace fs = std::filesystem;
    if (job.options.texture_root.empty() || key.empty()) { return false; }
    std::string chars = key;
    std::replace(chars.begin(), chars.end(), '\\', '/');
    if (chars.starts_with("//") || chars.find(':') != std::string::npos ||
        chars.find('\0') != std::string::npos) { return false; }
    const auto relative = io::image_path_from_utf8(chars).relative_path();
    for (const auto &part : relative) {
        if (part == "..") { return false; }
    }
    const auto root = fs::canonical(job.options.texture_root);
    std::error_code ec;
    const auto path = fs::canonical(root / relative, ec);
    if (ec || !fs::is_regular_file(path, ec)) { return false; }
    const auto local = path.lexically_relative(root);
    if (local.empty() || *local.begin() == "..") { return false; }
#ifdef PSYCLES_WITH_OPENIMAGEIO
    const auto file = io::image_path_utf8(path);
    auto in = OIIO::ImageInput::open(file);
    if (!in || in->spec().width <= 0 || in->spec().height <= 0 ||
        in->spec().depth != 1 || in->spec().nchannels <= 0) {
        job.r.fail("cannot read external texture " + key);
    }
    target.source_path = file;
    target.width = static_cast<std::uint32_t>(in->spec().width);
    target.height = static_cast<std::uint32_t>(in->spec().height);
    codec = in->format_name();
    if (codec == "openexr") { codec = "exr"; }
    if (job.recovered_textures.insert(key).second) {
        job.result.diagnostics.emplace_back("SMS external texture " + key + " -> " + file + " (" +
            std::to_string(target.width) + "x" + std::to_string(target.height) + " " + codec + ")");
    }
    return true;
#else
    job.r.fail("external textures require OpenImageIO");
#endif
}

} // namespace

ImageId Import::image(const std::string &pattern, Vec4f fallback) {
    const auto key = std::make_pair(pattern, std::array{fallback.x, fallback.y, fallback.z, fallback.w});
    if (const auto found = images.find(key); found != images.end()) { return found->second; }
    ImageDesc desc;
    desc.name = pattern;
    desc.color_space = ImageColorSpace::data;
    desc.alpha_type = ImageAlphaType::channel_packed;
    desc.first_row_at_v_zero = true;
    auto udim = pattern.find("<UDIM>");
    if (udim == std::string::npos) { udim = pattern.find("<udim>"); }
    if (udim != std::string::npos) {
        const std::string_view prefix{pattern.data(), udim};
        const auto suffix = std::string_view{pattern}.substr(udim + 6);
        auto &tiles = desc.udim.emplace();
        tiles.missing_value = fallback;
        for (auto it = textures.lower_bound(prefix); it != textures.end(); ++it) {
            const auto &[name, t] = *it;
            if (!name.starts_with(prefix)) { break; }
            if (!name.ends_with(suffix) || name.size() <= prefix.size() + suffix.size()) { continue; }
            const auto *start = name.data() + prefix.size();
            const auto *end = name.data() + name.size() - suffix.size();
            std::uint32_t number{};
            const auto parsed = std::from_chars(start, end, number);
            if (parsed.ec != std::errc{} || parsed.ptr != end || number < 1001u) { continue; }
            ImageUdimTileDesc tile;
            tile.tile_id = number;
            if (t.loaded && t.format != 1023u) {
                tile.width = t.width;
                tile.height = t.height;
                tile.encoded_data = embedded_image(*this, t, name);
            } else {
                std::string codec;
                if (!external_image(*this, name, tile, codec)) { continue; }
                if (desc.source_format.empty()) { desc.source_format = codec; }
            }
            tiles.tiles.push_back(std::move(tile));
        }
        if (!tiles.empty()) {
            std::sort(tiles.tiles.begin(), tiles.tiles.end(),
                      [](const auto &a, const auto &b) { return a.tile_id < b.tile_id; });
            for (std::size_t i = 1; i < tiles.tiles.size(); ++i) {
                if (tiles.tiles[i-1].tile_id == tiles.tiles[i].tile_id) { r.fail("duplicate UDIM " + pattern); }
            }
            stats.udim_tiles += tiles.tiles.size();
            desc.width = tiles.tiles.front().width;
            desc.height = tiles.tiles.front().height;
        }
    } else if (auto it = textures.find(pattern); it != textures.end() &&
               it->second.loaded && it->second.format != 1023u) {
        const auto &t = it->second;
        desc.width = t.width;
        desc.height = t.height;
        desc.encoded_data = embedded_image(*this, t, pattern);
    } else {
        // SMS payloads have already been vertically flipped by the exporter.
        // External OIIO files still store row zero at the top. Let the normal
        // image sampler handle those rows, including environment map lookups.
        desc.first_row_at_v_zero = false;
        external_image(*this, pattern, desc, desc.source_format);
    }
    if (!desc.width) {
        warn("no embedded image, used authored tex2d fallback", pattern.empty() ? "(empty)" : pattern);
        return ImageId{};
    }
    // The extension is only a hint for the in-memory codec. Avoid probing a
    // virtual .tx key as TIFF for every tile.
    const auto &payload = desc.udim ? desc.udim->tiles.front().encoded_data : desc.encoded_data;
    if (!payload.empty()) {
        desc.source_format = payload.size() >= 4 && std::memcmp(payload.data(), "DDS ", 4) == 0
                                 ? "dds" : "exr";
    }
    desc.name += "." + desc.source_format;
    const auto id = ImageId{images.size() + 1u};
    images.emplace(key, id);
    delta.emplace<UpsertImage>(id, std::move(desc));
    return id;
}

} // namespace psycles::adapter::smaray::detail
