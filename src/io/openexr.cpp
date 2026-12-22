#include <psycles/io/image.h>
#include <psycles/io/image_path.h>

#include <OpenImageIO/imageio.h>
#include <OpenImageIO/filesystem.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace psycles::io {
namespace {

[[nodiscard]] bool fail(
    std::string message,
    std::string *error) {
    if (error != nullptr) {
        *error = std::move(message);
    }
    return false;
}

[[nodiscard]] std::string pass_name(
    const PassImage &image) {
    return image.pass.name;
}

[[nodiscard]] std::string component_name(
    const PassImage &image,
    std::uint32_t component) {
    constexpr std::array rgba{"R", "G", "B", "A"};
    constexpr std::array xyz{"X", "Y", "Z"};
    if ((image.pass.kind == contract::PassKind::normal ||
         image.pass.kind == contract::PassKind::position ||
         image.pass.kind == contract::PassKind::geometric_normal) &&
        component < xyz.size()) {
        return xyz[component];
    }
    if (image.pass.kind == contract::PassKind::depth &&
        component == 0u) {
        return "Z";
    }
    if (image.channels <= rgba.size()) {
        if (image.channels <= 2u) {
            return xyz[component];
        }
        return rgba[component];
    }
    return "C" + std::to_string(component);
}

[[nodiscard]] bool source_is_uint8(
    const OIIO::ImageSpec &specification,
    int channel_count) noexcept {
    for (auto channel = 0; channel < channel_count; ++channel) {
        const auto format =
            static_cast<std::size_t>(channel) >=
                    specification.channelformats.size()
                ? specification.format
                : specification.channelformats[
                      static_cast<std::size_t>(channel)];
        if (format != OIIO::TypeDesc::UINT8) {
            return false;
        }
    }
    return true;
}

template<typename Source, typename Destination>
void expand_rgba(
    std::span<const Source> source,
    int source_channels,
    std::span<Destination> destination,
    Destination alpha_one) noexcept {
    const auto pixel_count =
        destination.size() / 4u;
    const auto channels =
        static_cast<std::size_t>(source_channels);
    for (std::size_t pixel = 0u;
         pixel < pixel_count; ++pixel) {
        const auto source_offset = pixel * channels;
        const auto destination_offset = pixel * 4u;
        if (source_channels == 1) {
            destination[destination_offset] =
                source[source_offset];
            destination[destination_offset + 1u] =
                source[source_offset];
            destination[destination_offset + 2u] =
                source[source_offset];
            destination[destination_offset + 3u] =
                alpha_one;
        } else if (source_channels == 2) {
            destination[destination_offset] =
                source[source_offset];
            destination[destination_offset + 1u] =
                source[source_offset];
            destination[destination_offset + 2u] =
                source[source_offset];
            destination[destination_offset + 3u] =
                source[source_offset + 1u];
        } else {
            destination[destination_offset] =
                source[source_offset];
            destination[destination_offset + 1u] =
                source[source_offset + 1u];
            destination[destination_offset + 2u] =
                source[source_offset + 2u];
            destination[destination_offset + 3u] =
                source_channels == 4
                    ? source[source_offset + 3u]
                    : alpha_one;
        }
    }
}

bool probe_spec(const OIIO::ImageSpec &specification, ProbedImageInfo &info,
                std::string *error) {
    if (specification.width <= 0 ||
        specification.height <= 0 ||
        specification.nchannels <= 0) {
        return fail("the encoded image has an invalid extent", error);
    }
    const auto width =
        static_cast<std::size_t>(specification.width);
    const auto height =
        static_cast<std::size_t>(specification.height);
    if (width > std::numeric_limits<std::size_t>::max() / height ||
        width * height >
            std::numeric_limits<std::size_t>::max() / 4u) {
        return fail("the encoded image is too large", error);
    }
    const auto source_channels =
        std::min(specification.nchannels, 4);
    info.width = static_cast<std::uint32_t>(width);
    info.height = static_cast<std::uint32_t>(height);
    info.channels = static_cast<std::uint8_t>(std::clamp(source_channels, 1, 4));

    bool all_u8 = true;
    bool any_float = false;
    std::uint8_t max_bits = 8u;
    for (int channel = 0; channel < source_channels; ++channel) {
        const auto fmt =
            static_cast<std::size_t>(channel) >=
                    specification.channelformats.size()
                ? specification.format
                : specification.channelformats[
                      static_cast<std::size_t>(channel)];
        if (fmt != OIIO::TypeDesc::UINT8) {
            all_u8 = false;
        }
        if (fmt == OIIO::TypeDesc::HALF ||
            fmt == OIIO::TypeDesc::FLOAT ||
            fmt == OIIO::TypeDesc::DOUBLE) {
            any_float = true;
        }
        if (fmt == OIIO::TypeDesc::UINT8 || fmt == OIIO::TypeDesc::INT8) {
            max_bits = std::max<std::uint8_t>(max_bits, 8u);
        } else if (fmt == OIIO::TypeDesc::UINT16 ||
                   fmt == OIIO::TypeDesc::INT16 ||
                   fmt == OIIO::TypeDesc::HALF) {
            max_bits = std::max<std::uint8_t>(max_bits, 16u);
        } else {
            max_bits = 32u;
        }
    }
    info.storage = all_u8
                       ? DecodedImageStorage::unorm8
                       : DecodedImageStorage::float32;
    info.bit_depth = all_u8 ? 8u : (max_bits <= 16u ? 16u : 32u);
    info.is_floating_point = any_float;
    info.has_alpha =
        (specification.alpha_channel >= 0 &&
         specification.alpha_channel < source_channels) ||
        (source_channels == 2) || (source_channels == 4);
    return true;
}

bool decode_level(OIIO::ImageInput &input, int level,
                  const OIIO::ImageSpec &specification,
                  DecodedImageRgba &image, std::string *error) {
    if (specification.width <= 0 ||
        specification.height <= 0 ||
        specification.nchannels <= 0) {
        return fail("the encoded image has an invalid extent", error);
    }
    const auto width =
        static_cast<std::size_t>(specification.width);
    const auto height =
        static_cast<std::size_t>(specification.height);
    if (width > std::numeric_limits<std::size_t>::max() / height ||
        width * height >
            std::numeric_limits<std::size_t>::max() / 4u) {
        return fail("the encoded image is too large", error);
    }
    if (specification.deep || specification.depth != 1 ||
        width * height > std::numeric_limits<std::size_t>::max() / (4u * sizeof(float))) {
        return fail("expected a flat, addressable 2D texture", error);
    }
    const auto pixel_count = width * height;
    const auto source_channels =
        std::min(specification.nchannels, 4);
    image.width = static_cast<std::uint32_t>(width);
    image.height = static_cast<std::uint32_t>(height);
    if (source_is_uint8(
            specification,
            source_channels)) {
        image.storage =
            DecodedImageStorage::unorm8;
        std::vector<std::uint8_t> source_pixels(
            pixel_count *
            static_cast<std::size_t>(source_channels));
        if (!input.read_image(
                0, level, 0, source_channels,
                OIIO::TypeDesc::UINT8,
                source_pixels.data())) {
            auto message = input.geterror();
            return fail(
                message.empty()
                    ? "OpenImageIO could not read the encoded image"
                    : std::move(message),
                error);
        }
        image.unorm8_pixels.resize(
            pixel_count * 4u);
        expand_rgba<std::uint8_t, std::uint8_t>(
            std::span<const std::uint8_t>{source_pixels},
            source_channels,
            std::span<std::uint8_t>{image.unorm8_pixels},
            std::uint8_t{255u});
    } else {
        image.storage =
            DecodedImageStorage::float32;
        std::vector<float> source_pixels(
            pixel_count *
            static_cast<std::size_t>(source_channels));
        if (!input.read_image(
                0, level, 0, source_channels,
                OIIO::TypeDesc::FLOAT,
                source_pixels.data())) {
            auto message = input.geterror();
            return fail(
                message.empty()
                    ? "OpenImageIO could not read the encoded image"
                    : std::move(message),
                error);
        }
        image.float_pixels.resize(
            pixel_count * 4u);
        expand_rgba<float, float>(
            std::span<const float>{source_pixels},
            source_channels,
            std::span<float>{image.float_pixels},
            1.0f);
    }
    return true;
}

// No pixel reads here. An unsupported channel layout, ripmap, cropped data
// window or partial chain leaves the base image on the generated-mip path.
std::uint8_t native_level_count(OIIO::ImageInput &input, const OIIO::ImageSpec &base) {
    if (base.nchannels < 1 || base.nchannels > 4 ||
        base.tile_width <= 0 || base.tile_height <= 0 ||
        base.get_int_attribute("oiio:subimages", 1) != 1 ||
        base.get_int_attribute("openexr:levelmode", 1) != 1 ||
        base.alpha_channel != (base.nchannels == 4 || base.nchannels == 2 ? base.nchannels - 1 : -1)) {
        return 0;
    }
    for (int c = 0; c < base.nchannels; ++c) {
        const auto type = base.channelformat(c);
        if (type != OIIO::TypeDesc::HALF && type != OIIO::TypeDesc::FLOAT) return 0;
    }
    int w = base.width;
    int h = base.height;
    std::uint8_t count = 0;
    for (;;) {
        OIIO::ImageSpec level;
        if (!input.seek_subimage(0, count, level) ||
            level.deep || level.depth != 1 || level.width != w || level.height != h ||
            level.x != 0 || level.y != 0 || level.full_x != 0 || level.full_y != 0 ||
            level.full_width != w || level.full_height != h ||
            level.nchannels != base.nchannels || level.alpha_channel != base.alpha_channel ||
            level.channelnames != base.channelnames || level.format != base.format ||
            level.channelformats != base.channelformats) return 0;
        ++count;
        if (w == 1 && h == 1) break;
        w = std::max(w >> 1, 1);
        h = std::max(h >> 1, 1);
    }
    if (count < 2 || input.seek_subimage(0, count) || input.seek_subimage(1, 0)) return 0;
    return count;
}

bool probe_local_exr(OIIO::ImageInput &input, ProbedImageInfo &info, std::string *error) {
    if (std::string_view{input.format_name()} != "openexr")
        return fail("expected an OpenEXR file", error);
    const auto spec = input.spec();
    if (!probe_spec(spec, info, error)) return false;
    info.native_mip_count = native_level_count(input, spec);
    return true;
}

}// namespace

bool probe_image_info(
    std::span<const std::uint8_t> encoded,
    std::string_view filename_hint,
    ProbedImageInfo &info,
    std::string *error) {
    info = {};
    if (error != nullptr) {
        error->clear();
    }
    if (encoded.empty()) {
        return fail("the encoded image payload is empty", error);
    }

    OIIO::Filesystem::IOMemReader reader{
        encoded.data(), encoded.size()};
    auto input = OIIO::ImageInput::open(
        std::string{filename_hint}, nullptr, &reader);
    if (!input) {
        return fail(
            "OpenImageIO could not identify the encoded image",
            error);
    }
    return probe_spec(input->spec(), info, error);
}

bool probe_exr_file(const std::filesystem::path &path, ProbedImageInfo &info, std::string *error) {
    info = {};
    if (error) error->clear();
    auto input = OIIO::ImageInput::open(image_read_name(path));
    if (!input) return fail("cannot open EXR file " + image_path_utf8(path) + ": " + OIIO::geterror(), error);
    return probe_local_exr(*input, info, error);
}

static bool open_native_exr(
    const std::filesystem::path &path, const ProbedImageInfo &expected,
    OIIO::ImageInput::unique_ptr &input, std::string *error) {
    if (expected.native_mip_count < 2) return fail("no complete native mip chain", error);
    input = OIIO::ImageInput::open(image_read_name(path));
    if (!input) return fail("cannot open EXR file " + image_path_utf8(path) + ": " + OIIO::geterror(), error);
    ProbedImageInfo actual;
    if (!probe_local_exr(*input, actual, error)) return false;
    if (actual.native_mip_count != expected.native_mip_count ||
        actual.width != expected.width || actual.height != expected.height ||
        actual.channels != expected.channels || actual.bit_depth != expected.bit_depth ||
        actual.has_alpha != expected.has_alpha || actual.storage != DecodedImageStorage::float32 ||
        expected.storage != actual.storage || !actual.is_floating_point) {
        return fail("EXR layout changed after probe: " + image_path_utf8(path), error);
    }
    return true;
}

bool visit_exr_native_bands(
    const std::filesystem::path &path, const ProbedImageInfo &expected,
    const std::function<bool(DecodedImageRgba &)> &visit) {
    OIIO::ImageInput::unique_ptr input;
    if (!visit || !open_native_exr(path, expected, input, nullptr)) return false;
    DecodedImageRgba band{};
    band.storage = DecodedImageStorage::float32;
    std::vector<float> pixels;
    for (int level = 0; level < expected.native_mip_count; ++level) {
        OIIO::ImageSpec s;
        if (!input->seek_subimage(0, level, s) ||
            s.tile_width <= 0 || s.tile_height <= 0 || s.tile_depth != 1) return false;
        for (int y = 0; y < s.height;) {
            const int end = y + std::min(s.tile_height, s.height - y);
            const auto count = static_cast<std::size_t>(s.width) * (end - y);
            if (count > (4u << 20u)) return false;
            band.width = static_cast<std::uint32_t>(s.width);
            band.height = static_cast<std::uint32_t>(end - y);
            band.float_pixels.resize(count * 4u);
            if (s.nchannels != 4) pixels.resize(count * static_cast<std::size_t>(s.nchannels));
            auto *dest = s.nchannels == 4 ? band.float_pixels.data() : pixels.data();
            if (!input->read_tiles(0, level, 0, s.width, y, end, s.z, s.z + 1, 0, s.nchannels,
                                   OIIO::TypeDesc::FLOAT, dest)) return false;
            if (s.nchannels != 4)
                expand_rgba<float, float>(pixels, s.nchannels, band.float_pixels, 1.0f);
            if (!visit(band)) return false;
            y = end;
        }
    }
    return true;
}

struct NativeExrReader::Impl {
    OIIO::ImageInput::unique_ptr input;
    OIIO::ImageSpec spec;
    int last_level = -1;
    std::vector<float> tile, pixels;
};

NativeExrReader::NativeExrReader(const std::filesystem::path &path,
                                 const ProbedImageInfo &expected)
    : impl{std::make_unique<Impl>()}, info{expected} {
    if (!open_native_exr(path, expected, impl->input, nullptr)) impl.reset();
}
NativeExrReader::~NativeExrReader() = default;

bool NativeExrReader::read(
    std::uint32_t level, std::span<const std::int32_t> xs, std::span<const std::int32_t> ys,
    DecodedImageRgba &image) {
    if (!impl || level >= info.native_mip_count || xs.empty() || ys.empty() ||
        xs.size() > UINT32_MAX || ys.size() > UINT32_MAX ||
        xs.size() > std::vector<float>{}.max_size() / 4u / ys.size()) return false;
    const auto &input = impl->input;
    auto &spec = impl->spec;
    if (impl->last_level != static_cast<int>(level)) {
        impl->last_level = -1;
        if (!input->seek_subimage(0, static_cast<int>(level), spec) ||
            spec.tile_width <= 0 || spec.tile_height <= 0 || spec.tile_depth != 1) return false;
        impl->last_level = static_cast<int>(level);
    }

    // Group destination indices by tile, including disjoint wrap-around
    // footprints. A single scratch tile suffices for the entire request.
    using Groups = std::map<int, std::vector<std::size_t>>;
    const auto group = [](auto coords, int extent, int tile, Groups &groups) {
        for (std::size_t i = 0; i < coords.size(); ++i) {
            const auto c = coords[i];
            if (c < 0 || c >= extent) return false;
            groups[(c / tile) * tile].push_back(i);
        }
        return true;
    };
    Groups columns, rows;
    if (!group(xs, spec.width, spec.tile_width, columns) ||
        !group(ys, spec.height, spec.tile_height, rows)) return false;
    const auto channels = static_cast<std::size_t>(spec.nchannels);
    const auto tile_width = static_cast<std::size_t>(spec.tile_width);
    if (tile_width > std::vector<float>{}.max_size() / channels / spec.tile_height) return false;
    auto &tile = impl->tile;
    auto &pixels = impl->pixels;
    tile.resize(tile_width * spec.tile_height * channels);
    pixels.resize(xs.size() * ys.size() * channels);
    for (const auto &[y0, y_indices] : rows) {
        for (const auto &[x0, x_indices] : columns) {
            if (!input->read_tile(x0, y0, spec.z, OIIO::TypeDesc::FLOAT, tile.data())) return false;
            for (const auto y : y_indices) {
                const auto row = static_cast<std::size_t>(ys[y] - y0) * tile_width;
                for (const auto x : x_indices) {
                    const auto src = (row + static_cast<std::size_t>(xs[x] - x0)) * channels;
                    const auto dst = (y * xs.size() + x) * channels;
                    std::copy_n(tile.data() + src, channels, pixels.data() + dst);
                }
            }
        }
    }
    image = {};
    image.width = static_cast<std::uint32_t>(xs.size());
    image.height = static_cast<std::uint32_t>(ys.size());
    image.storage = DecodedImageStorage::float32;
    image.float_pixels.resize(xs.size() * ys.size() * 4u);
    expand_rgba<float, float>(pixels, spec.nchannels, image.float_pixels, 1.0f);
    return true;
}

bool read_exr_native_mips(
    const std::filesystem::path &path, const ProbedImageInfo &expected,
    std::vector<DecodedImageRgba> &levels, std::string *error) {
    return read_exr_native_mip_tail(path, expected, 0u, levels, error);
}

bool read_exr_native_mip_tail(
    const std::filesystem::path &path, const ProbedImageInfo &expected,
    std::uint32_t first_level, std::vector<DecodedImageRgba> &levels,
    std::string *error) {
    levels.clear();
    if (error) error->clear();
    OIIO::ImageInput::unique_ptr input;
    if (!open_native_exr(path, expected, input, error)) return false;
    if (first_level >= expected.native_mip_count) return fail("invalid first EXR mip", error);
    std::vector<DecodedImageRgba> decoded(expected.native_mip_count);
    for (int level = static_cast<int>(first_level); level < expected.native_mip_count; ++level) {
        OIIO::ImageSpec spec;
        if (!input->seek_subimage(0, level, spec)) return fail("missing EXR mip level", error);
        if (!decode_level(*input, level, spec, decoded[static_cast<std::size_t>(level)], error))
            return false;
    }
    levels = std::move(decoded);
    return true;
}

bool decode_image_mip_levels(
    std::span<const std::uint8_t> encoded, std::string_view filename_hint,
    std::span<DecodedImageRgba> levels, std::string *error) {
    if (levels.empty() || levels.size() > 32u) {
        return fail("invalid mip count", error);
    }
    if (error != nullptr) {
        error->clear();
    }
    if (encoded.empty()) {
        return fail("the encoded image payload is empty", error);
    }

    OIIO::Filesystem::IOMemReader reader{
        encoded.data(), encoded.size()};
    auto input = OIIO::ImageInput::open(
        std::string{filename_hint}, nullptr, &reader);
    if (!input) {
        return fail(
            "OpenImageIO could not identify the encoded image",
            error);
    }
    if (!decode_level(*input, 0, input->spec(), levels.front(), error)) { return false; }
    for (int i = 1; i < static_cast<int>(levels.size()); ++i) {
        OIIO::ImageSpec spec;
        if (!input->seek_subimage(0, i, spec)) {
            return fail("missing encoded mip level", error);
        }
        if (!decode_level(*input, i, spec, levels[static_cast<std::size_t>(i)], error)) {
            return false;
        }
    }
    return true;
}

bool decode_image_rgba(
    std::span<const std::uint8_t> encoded,
    std::string_view filename_hint,
    DecodedImageRgba &image,
    std::string *error) {
    image = {};
    return decode_image_mip_levels(encoded, filename_hint, {&image, 1u}, error);
}

bool decode_image_rgba8(
    std::span<const std::uint8_t> encoded,
    std::string_view filename_hint,
    DecodedImageRgba8 &image,
    std::string *error) {
    DecodedImageRgba decoded;
    if (!decode_image_rgba(
            encoded,
            filename_hint,
            decoded,
            error)) {
        image = {};
        return false;
    }
    image.width = decoded.width;
    image.height = decoded.height;
    if (decoded.storage ==
        DecodedImageStorage::unorm8) {
        image.pixels =
            std::move(decoded.unorm8_pixels);
        return true;
    }
    image.pixels.resize(
        decoded.float_pixels.size());
    std::transform(
        decoded.float_pixels.begin(),
        decoded.float_pixels.end(),
        image.pixels.begin(),
        [](float value) noexcept {
            const auto scaled =
                std::clamp(
                    value, 0.0f, 1.0f) *
                    255.0f;
            return static_cast<std::uint8_t>(
                scaled + 0.5f);
        });
    return true;
}

bool write_multilayer_exr(
    std::span<const PassImage> images,
    const std::filesystem::path &path,
    std::string_view view_layer,
    std::string *error) {
    if (error != nullptr) {
        error->clear();
    }
    if (images.empty()) {
        return fail("no render passes were supplied", error);
    }
    if (view_layer.empty()) {
        return fail("the OpenEXR view-layer name is empty", error);
    }
    if (path.extension() != ".exr" &&
        path.extension() != ".EXR") {
        return fail("the output path does not have an .exr extension", error);
    }

    const auto extent = images.front().extent;
    if (extent.width == 0u || extent.height == 0u ||
        extent.width >
            static_cast<std::uint32_t>(
                std::numeric_limits<int>::max()) ||
        extent.height >
            static_cast<std::uint32_t>(
                std::numeric_limits<int>::max())) {
        return fail("the render extent is invalid for OpenEXR", error);
    }

    std::size_t total_channels = 0u;
    std::unordered_set<std::string> channel_names;
    std::vector<std::string> ordered_channel_names;
    for (const auto &image : images) {
        if (image.extent.width != extent.width ||
            image.extent.height != extent.height) {
            return fail(
                "all OpenEXR passes must have the same extent",
                error);
        }
        if (image.channels == 0u) {
            return fail(
                "an OpenEXR pass has no channels",
                error);
        }
        const auto pixel_count =
            static_cast<std::size_t>(extent.width) *
            static_cast<std::size_t>(extent.height);
        if (image.channels >
                std::numeric_limits<std::size_t>::max() /
                    pixel_count ||
            image.pixels.size() !=
                pixel_count *
                    static_cast<std::size_t>(image.channels)) {
            return fail(
                "an OpenEXR pass has an invalid pixel buffer",
                error);
        }
        const auto name = pass_name(image);
        if (name.empty()) {
            return fail(
                "an OpenEXR pass has an empty name",
                error);
        }
        if (image.channels >
            std::numeric_limits<std::size_t>::max() -
                total_channels) {
            return fail(
                "the OpenEXR channel count overflows size_t",
                error);
        }
        total_channels += image.channels;
        for (std::uint32_t component = 0u;
             component < image.channels;
             ++component) {
            auto channel =
                std::string{view_layer} + "." + name + "." +
                component_name(image, component);
            if (!channel_names.emplace(channel).second) {
                return fail(
                    "duplicate OpenEXR channel name: " + channel,
                    error);
            }
            ordered_channel_names.emplace_back(std::move(channel));
        }
    }
    if (total_channels >
        static_cast<std::size_t>(
            std::numeric_limits<int>::max())) {
        return fail(
            "the OpenEXR channel count exceeds the format API limit",
            error);
    }

    OIIO::ImageSpec specification{
        static_cast<int>(extent.width),
        static_cast<int>(extent.height),
        static_cast<int>(total_channels),
        OIIO::TypeDesc::FLOAT};
    specification.channelnames = std::move(ordered_channel_names);
    specification.attribute("compression", "zip");
    // Render-pass RGB values use the same scene-linear Rec.709 primaries as
    // Cycles. "scene_linear" is an OCIO role, not a stable interchange
    // identity: with Blender's current config OpenImageIO resolves it to
    // lin_ap1_scene and would therefore mislabel unchanged Rec.709 values.
    specification.attribute(
        "oiio:ColorSpace",
        "lin_rec709_scene");
    specification.attribute(
        "Software",
        "Psycles (LuisaCompute)");

    const auto filename = path.string();
    auto output = OIIO::ImageOutput::create(filename);
    if (!output) {
        auto reason = OIIO::geterror();
        return fail(
            reason.empty()
                ? "OpenImageIO could not create an OpenEXR writer"
                : std::move(reason),
            error);
    }
    if (!output->open(filename, specification)) {
        auto reason = output->geterror();
        return fail(
            reason.empty()
                ? "OpenImageIO could not open the OpenEXR output"
                : std::move(reason),
            error);
    }

    const auto row_floats =
        static_cast<std::size_t>(extent.width) *
        total_channels;
    constexpr std::size_t target_buffer_bytes = 8u * 1024u * 1024u;
    const auto rows_per_batch = std::max<std::size_t>(
        1u,
        std::min<std::size_t>(
            extent.height,
            target_buffer_bytes /
                std::max<std::size_t>(
                    row_floats * sizeof(float), 1u)));
    std::vector<float> interleaved(
        row_floats * rows_per_batch);

    for (std::uint32_t y_begin = 0u;
         y_begin < extent.height;) {
        const auto row_count = std::min<std::size_t>(
            rows_per_batch,
            static_cast<std::size_t>(extent.height - y_begin));
        for (std::size_t local_y = 0u;
             local_y < row_count;
             ++local_y) {
            const auto y =
                static_cast<std::size_t>(y_begin) + local_y;
            for (std::size_t x = 0u; x < extent.width; ++x) {
                auto destination =
                    interleaved.begin() +
                    static_cast<std::ptrdiff_t>(
                        (local_y * extent.width + x) *
                        total_channels);
                for (const auto &image : images) {
                    const auto source =
                        image.pixels.begin() +
                        static_cast<std::ptrdiff_t>(
                            (y * extent.width + x) *
                            image.channels);
                    destination = std::copy_n(
                        source,
                        image.channels,
                        destination);
                }
            }
        }
        const auto y_end =
            y_begin + static_cast<std::uint32_t>(row_count);
        if (!output->write_scanlines(
                static_cast<int>(y_begin),
                static_cast<int>(y_end),
                0,
                OIIO::TypeDesc::FLOAT,
                interleaved.data())) {
            auto reason = output->geterror();
            output->close();
            return fail(
                reason.empty()
                    ? "OpenImageIO could not write OpenEXR scanlines"
                    : std::move(reason),
                error);
        }
        y_begin = y_end;
    }
    if (!output->close()) {
        auto reason = output->geterror();
        return fail(
            reason.empty()
                ? "OpenImageIO could not finalize the OpenEXR output"
                : std::move(reason),
            error);
    }
    return true;
}

}// namespace psycles::io
