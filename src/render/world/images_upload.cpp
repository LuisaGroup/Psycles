#include <psycles/platform/host_profiler.h>
#include "images_upload.h"

#include "image_decode.h"
#include "../schedule/memory/ooc/accel_cache.h"
#include "../schedule/memory/vt/cache.h"
#include "../schedule/memory/vt/cache_mipmap.h"

#include <psycles/compiler/svm/nishita.h>
#include <psycles/core/parallel.h>
#include <psycles/io/image_path.h>
#include <psycles/platform/cost_model.h>
#include <psycles/render/shaders/nodes/nishita.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <unordered_map>

namespace psycles::render::detail {

namespace {

[[nodiscard]] bool has_ptx_extension(std::string_view path) noexcept {
    if (path.empty()) {
        return false;
    }
    std::string ext = io::image_path_utf8(io::image_path_from_utf8(path).extension());
    for (char &ch : ext) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return ext == ".ptx";
}

} // namespace

bool upload_scene_images(SceneUploadBuildState &state,
                         const scene::SceneSnapshot &snapshot) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.scene.upload_images");
    auto &data = state.data;
    auto &stream = *state.stream;
    const auto &options = state.options;

    const auto &udim_tiles = data->shader_runtime->udim.physical;
    std::size_t texture_slot_count = 1u;
    for (const auto &[id, tile] : udim_tiles) {
        texture_slot_count = std::max(texture_slot_count,
                                      static_cast<std::size_t>(id.value) + 1u);
    }
    for (const auto &[image_id, image] : snapshot.images) {
        static_cast<void>(image);
        texture_slot_count = std::max(
            texture_slot_count,
            static_cast<std::size_t>(image_id.value) + 1u);
    }
    for (const auto &image : data->shader_runtime->image_bindings) {
        texture_slot_count = std::max(
            texture_slot_count,
            static_cast<std::size_t>(image.texture_slot) + 1u);
    }
    if (snapshot.environment) {
        const auto &environment = *snapshot.environment;
        if (environment.nishita) {
            const auto &sky = *environment.nishita;
            data->environment_width = shaders::nishita::lut_width;
            data->environment_height = shaders::nishita::lut_height;
            const auto cosine_elevation = std::cos(sky.sun_elevation);
            data->nishita_environment = NishitaEnvironmentRuntime{
                .parameters = sky,
                .pixel_bottom_xyz = {},
                .pixel_top_xyz = {},
                .sun_direction = luisa::make_float3(
                    -cosine_elevation * std::sin(sky.sun_rotation),
                    cosine_elevation * std::cos(sky.sun_rotation),
                    std::sin(sky.sun_elevation)),
                .angular_radius =
                    std::max(sky.angular_diameter * 0.5f, 0.0f)};
        } else {
            const auto expected_pixels =
                static_cast<std::size_t>(environment.width) *
                static_cast<std::size_t>(environment.height);
            if (environment.width == 0u ||
                environment.height == 0u ||
                environment.pixels.size() != expected_pixels) {
                diagnose(
                    state.diagnostics,
                    "Environment '" + environment.name +
                        "' has an invalid precomputed texture payload.");
                return false;
            }
            data->environment_width = environment.width;
            data->environment_height = environment.height;
        }
        data->environment_suns = environment.suns;
        if (data->background_shader_id == ~0u) {
            // Native world nodes own their image/SkyLoader resources.
            // EnvironmentDesc contributes sampling metadata only; do not
            // upload or precompute a second world texture or solar spectrum.
            data->environment_texture_slot =
                static_cast<std::uint32_t>(texture_slot_count);
            ++texture_slot_count;
        }
    }
    data->texture_heap =
        data->device.create_bindless_array(texture_slot_count);
    data->images.reserve(
        snapshot.images.size() +
        data->shader_runtime->nishita_images.size() +
        (snapshot.environment ? 2u : 1u));

    auto &compact_byte_uploads = state.image_scratch.compact_byte_uploads;
    auto &compact_float_uploads = state.image_scratch.compact_float_uploads;
    auto &float_texture_uploads = state.image_scratch.float_texture_uploads;
    auto &direct_mip_desc_upload = state.image_scratch.direct_mip_desc_upload;

    compact_byte_uploads.reserve(snapshot.images.size() + 1u);
    compact_float_uploads.reserve(snapshot.images.size());
    float_texture_uploads.reserve(
        data->shader_runtime->nishita_images.size() +
        (snapshot.environment ? 1u : 0u));

    auto &dummy_pixels = compact_byte_uploads.emplace_back(4u);
    dummy_pixels[0u] = 255u;
    dummy_pixels[1u] = 0u;
    dummy_pixels[2u] = 255u;
    dummy_pixels[3u] = 255u;
    auto &dummy_image = data->images.emplace_back(
        data->device.create_image<float>(
            luisa::compute::PixelStorage::BYTE4, 1u, 1u));
    data->texture_heap.emplace_on_update(
        0u,
        dummy_image,
        luisa::compute::Sampler::linear_point_repeat());
    stream << dummy_image.copy_from(luisa::span{dummy_pixels});

    const auto bind_scene_image = [&](scene::ImageId image_id,
                                      const Image<float> &resource) {
        // Retained only for the private displacement bridge. Native handles
        // have separate immutable sampler descriptors sharing this storage.
        data->texture_heap.emplace_on_update(
            static_cast<std::uint32_t>(image_id.value), resource,
            luisa::compute::Sampler::linear_point_repeat());
        const auto &handles = data->shader_runtime->compilation.images;
        for (auto i = std::size_t{}; i < handles.size(); ++i) {
            const auto &handle = handles[i];
            if (!handle.nishita && handle.resource_id == image_id.value) {
                data->texture_heap.emplace_on_update(
                    data->shader_runtime->image_bindings[i].texture_slot, resource,
                    texture_sampler(handle.interpolation,
                                               handle.extension));
            }
        }
    };

    data->direct_texture_mip_mode = options.direct_texture_mip_mode;
    const bool use_vt =
        options.virtual_texture_cache.enabled && !snapshot.images.empty();
    const bool build_direct_mips =
        texture_mip_mode_uses_mipmaps(options.direct_texture_mip_mode) ||
        (use_vt &&
         texture_mip_mode_uses_mipmaps(
             options.virtual_texture_cache.mip_mode));
    std::set<scene::ImageId> vt_force_direct_ids;
    if (use_vt && data->shader_runtime) {
        const auto shader_count = static_cast<std::uint32_t>(
            data->shader_runtime->compilation.table.ir.shaders.size());
        std::vector<std::uint32_t> all_shaders(shader_count);
        for (std::uint32_t s = 0u; s < shader_count; ++s) {
            all_shaders[s] = s;
        }
        vt_force_direct_ids = data->shader_runtime->compilation.image_ids(
            all_shaders, compiler::svm::SHADER_TYPE_VOLUME);
        // Volume evaluation cannot yield for VT misses. Apply this constraint
        // to every physical tile of a referenced logical image.
        for (const auto &[id, tile] : udim_tiles) {
            if (vt_force_direct_ids.contains(tile.parent)) {
                vt_force_direct_ids.insert(id);
            }
        }
    }

    struct DecodedImageSlot {
        scene::ImageId id{};
        bool skip{false};
        bool has_clip{false};
        std::optional<std::size_t> duplicate_of;
        std::uint64_t encoded_hash{};
        std::string diagnostic;
        bool is_unorm8{false};
        bool srgb_view{false};
        std::uint8_t channels{4u};
        DecodedImageChannelMode channel_mode{DecodedImageChannelMode::rgba};
        std::uint32_t width{};
        std::uint32_t height{};
        std::uint32_t mip_count{1u};
        std::vector<std::uint8_t> byte_pixels;
        std::vector<float> float_pixels;
        std::vector<VtUnorm8MipLevel> unorm8_mips;
        std::vector<VtFloat4MipLevel> float_mips;
        bool is_virtual{false};
        bool is_ptex{false};
        VtProbedSceneImage vt_probed{};
    };
    std::set<scene::ImageId> clip_extension_image_ids;
    if (data->shader_runtime) {
        for (const auto &handle : data->shader_runtime->compilation.images) {
            if (!handle.nishita &&
                handle.extension ==
                    compiler::svm::ImageExtension::clip) {
                clip_extension_image_ids.emplace(
                    scene::ImageId{handle.resource_id});
            }
        }
    }
    std::vector<std::pair<scene::ImageId, const scene::ImageDesc *>>
        image_entries;
    image_entries.reserve(snapshot.images.size() + udim_tiles.size());
    for (const auto &[image_id, image] : snapshot.images) {
        if (!image.udim) { image_entries.emplace_back(image_id, &image); }
    }
    for (const auto &[id, tile] : udim_tiles) {
        image_entries.emplace_back(id, &tile.image);
    }
    if (!udim_tiles.empty()) {
        std::sort(image_entries.begin(), image_entries.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
    }
    std::vector<DecodedImageSlot> decoded_images(image_entries.size());
    if (!use_vt) {
        psycles::parallel_for(image_entries.size(), [&](std::size_t i) {
            const auto [image_id, image_ptr] = image_entries[i];
            const auto &image = *image_ptr;
            auto &slot = decoded_images[i];
            slot.id = image_id;
            slot.has_clip = clip_extension_image_ids.contains(image_id);
            if (image.load_failed) {
                slot.skip = true;
                return;
            }
            const bool is_ptex =
                (image.source_format == "ptex") ||
                has_ptx_extension(image.source_path);
            if (is_ptex) {
                slot.is_ptex = true;
                return;
            }
            if (image.encoded_data.empty() && !image.source_path.empty()) {
                std::uint64_t h = 14695981039346656037ull;
                for (const char ch : image.source_path) {
                    h ^= static_cast<std::uint64_t>(static_cast<std::uint8_t>(ch));
                    h *= 1099511628211ull;
                }
                slot.encoded_hash = h;
                return;
            }
            if (image.encoded_data.empty() ||
                image.encoded_data.size() >
                    static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                slot.diagnostic =
                    "Image '" + image.name + "' has no decodable payload.";
                return;
            }
            std::uint64_t h = 14695981039346656037ull;
            for (const std::uint8_t b : image.encoded_data) {
                h ^= static_cast<std::uint64_t>(b);
                h *= 1099511628211ull;
            }
            slot.encoded_hash = h;
        });
        std::unordered_map<std::uint64_t, std::vector<std::size_t>> hash_buckets;
        hash_buckets.reserve(image_entries.size());
        for (std::size_t i = 0u; i < image_entries.size(); ++i) {
            auto &slot = decoded_images[i];
            if (slot.skip || slot.is_ptex || !slot.diagnostic.empty()) {
                continue;
            }
            const auto &img = *image_entries[i].second;
            auto &bucket = hash_buckets[slot.encoded_hash];
            for (const std::size_t canonical : bucket) {
                const auto &c_img = *image_entries[canonical].second;
                const bool payload_match =
                    (!c_img.encoded_data.empty() && !img.encoded_data.empty())
                        ? (c_img.encoded_data.size() == img.encoded_data.size() &&
                           std::memcmp(c_img.encoded_data.data(),
                                       img.encoded_data.data(),
                                       img.encoded_data.size()) == 0)
                        : (c_img.encoded_data.empty() && img.encoded_data.empty() &&
                           c_img.source_path == img.source_path);
                if (decoded_images[canonical].has_clip == slot.has_clip &&
                    c_img.alpha_type == img.alpha_type &&
                    c_img.color_space == img.color_space &&
                    payload_match) {
                    slot.duplicate_of = canonical;
                    break;
                }
            }
            if (!slot.duplicate_of) {
                bucket.push_back(i);
            }
        }
    }
    psycles::parallel_for(image_entries.size(), [&](std::size_t i) {
        const auto [image_id, image_ptr] = image_entries[i];
        const auto &image = *image_ptr;
        auto &slot = decoded_images[i];
        slot.id = image_id;
        if (slot.skip || !slot.diagnostic.empty() || slot.duplicate_of) {
            return;
        }
        const bool is_ptex =
            (image.source_format == "ptex") ||
            has_ptx_extension(image.source_path);
        if (image.load_failed) {
            slot.skip = true;
            if (use_vt || is_ptex) {
                slot.vt_probed.id = image_id;
                slot.vt_probed.name = image.name;
                slot.vt_probed.load_failed = true;
                slot.vt_probed.is_ptex = is_ptex;
                slot.vt_probed.source_path = image.source_path;
            }
            return;
        }
        if (is_ptex) {
            slot.is_ptex = true;
            if (image.source_path.empty() ||
                !std::filesystem::exists(std::filesystem::path{image.source_path})) {
                slot.diagnostic =
                    "Ptex image '" + image.name + "' has no valid file path ('" +
                    image.source_path + "').";
                return;
            }
            slot.is_virtual = use_vt;
            slot.vt_probed = VtProbedSceneImage{
                .id = image_id,
                .name = image.name,
                .alpha_type = image.alpha_type,
                .color_space = image.color_space,
                .load_failed = false,
                .force_direct = false,
                .texture_limit = snapshot.texture_limit,
                .source_path = image.source_path,
                .is_ptex = true};
            return;
        }
        std::optional<std::vector<std::uint8_t>> transient_bytes;
        std::span<const std::uint8_t> encoded_span = image.encoded_data;
        const bool is_path_only =
            encoded_span.empty() && !image.source_path.empty();
        if (encoded_span.empty() && !is_path_only) {
            slot.diagnostic =
                "Image '" + image.name + "' has no decodable payload.";
            return;
        }
        if (!encoded_span.empty() &&
            encoded_span.size() >
                static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            slot.diagnostic =
                "Image '" + image.name + "' has no decodable payload.";
            return;
        }
        const bool force_direct =
            !use_vt || vt_force_direct_ids.contains(image_id);
        if (use_vt) {
            auto probed = is_path_only
                              ? probe_scene_image_info_from_file(
                                    image.source_path, image.name)
                              : probe_scene_image_info(encoded_span, image.name);
            if (!probed) {
                slot.diagnostic =
                    "Failed to probe image '" + image.name + "'.";
                return;
            }
            const auto [lim_w, lim_h] = compute_texture_limit_extent(
                probed->width, probed->height, snapshot.texture_limit);
            if (lim_w != probed->width || lim_h != probed->height) {
                // A caller-selected downsize uses the existing box filter.
                probed->native_mip_count = 0;
            }
            probed->width = lim_w;
            probed->height = lim_h;
            slot.vt_probed = VtProbedSceneImage{
                .id = image_id,
                .name = image.name,
                .encoded_data = image.encoded_data,
                .alpha_type = image.alpha_type,
                .color_space = image.color_space,
                .load_failed = false,
                .force_direct = force_direct,
                .texture_limit = snapshot.texture_limit,
                .probed = *probed,
                .source_path = image.source_path,
                .is_ptex = false};
            if (!force_direct) {
                slot.is_virtual = true;
                return;
            }
        }
        if (!encoded_span.empty() && build_direct_mips) {
            const auto blocks = scene_image_blocks(encoded_span, image.alpha_type,
                                                   image.color_space, snapshot.texture_limit);
            if (blocks.levels) {
                if (!decode_scene_blocks(encoded_span, blocks, true, slot.byte_pixels,
                                         slot.float_pixels, slot.unorm8_mips, slot.float_mips)) {
                    slot.diagnostic = "Failed to read authored block mipmaps for " + image.name;
                    return;
                }
                slot.is_unorm8 = blocks.format == VtSourceBlocks::Format::bc7_unorm;
                slot.width = blocks.width;
                slot.height = blocks.height;
                slot.mip_count = blocks.levels;
                return;
            }
        }
        if (is_path_only && build_direct_mips && is_exr_path(image.source_path)) {
            const auto info = use_vt
                                  ? std::optional{slot.vt_probed.probed}
                                  : probe_scene_image_info_from_file(image.source_path, image.name);
            if (info && info->native_mip_count > 1u &&
                !compute_texture_limit_shift(info->width, info->height, snapshot.texture_limit)) {
                io::DecodedImageRgba base;
                if (!read_scene_native_mips(image.source_path, *info, image.alpha_type,
                                            image.color_space, base, slot.float_mips)) {
                    slot.diagnostic = "Cannot read native mip chain for " + image.source_path;
                    return;
                }
                slot.width = base.width;
                slot.height = base.height;
                slot.mip_count = info->native_mip_count;
                // Decide compact storage from every level. Authored coarser
                // mips need not have the same gray/opaque properties as mip 0.
                bool gray_tail = !use_vt;
                bool opaque_tail = true;
                for (const auto &level : slot.float_mips) {
                    if (!gray_tail) break;
                    for (std::size_t t = 0; t < level.rgba.size(); t += 4u) {
                        const auto *v = level.rgba.data() + t;
                        if (v[0] != v[1] || v[0] != v[2]) {
                            gray_tail = false;
                            break;
                        }
                        opaque_tail &= v[3] == 1.f;
                    }
                }
                if (!gray_tail) {
                    slot.float_pixels = std::move(base.float_pixels);
                    return;
                }
                auto compact = compact_decoded_scene_image(
                    std::move(base), opaque_tail && !slot.has_clip);
                slot.channel_mode = compact.channel_mode;
                slot.channels = compact.channels;
                slot.float_pixels = std::move(compact.float_pixels);
                if (slot.channels < 4u) {
                    for (auto &level : slot.float_mips) {
                        auto &v = level.rgba;
                        std::size_t n = 0;
                        for (std::size_t j = 0; j < v.size(); j += 4u) {
                            v[n++] = v[j];
                            if (slot.channels == 2u) v[n++] = v[j + 3u];
                        }
                        v.resize(n);
                    }
                }
                return;
            }
        }
        if (is_path_only) {
            transient_bytes = read_scene_image_file_bytes(image.source_path);
            if (!transient_bytes) {
                slot.diagnostic =
                    "Failed to read image file '" + image.source_path + "'.";
                return;
            }
            encoded_span = *transient_bytes;
        }
        CompactDecodedImage compacted;
        bool decoded_ok = false;
        // BYTE1/BYTE2 cannot expose an sRGB sample view. Preserve all
        // four byte channels for scalar as well as color input in this mode.
        const bool linear_filter =
            image.color_space == scene::ImageColorSpace::srgb_linear_filter;
        const bool allow_opaque_gray = !use_vt && !slot.has_clip;
        if (allow_opaque_gray && !linear_filter) {
            if (const auto probed =
                    probe_scene_image_info(encoded_span, image.name);
                probed && probed->storage == io::DecodedImageStorage::unorm8 &&
                probed->channels == 1u && !probed->has_alpha &&
                compute_texture_limit_shift(
                    probed->width, probed->height, snapshot.texture_limit) == 0u) {
                if (auto gray = decode_scene_image_gray8(
                        encoded_span, image.name)) {
                    compacted = std::move(*gray);
                    decoded_ok = true;
                }
            }
        }
        if (!decoded_ok) {
            auto decoded = decode_scene_image(encoded_span, image.name);
            if (!decoded) {
                slot.diagnostic =
                    "Failed to decode image '" + image.name + "'.";
                return;
            }
            apply_scene_image_alpha(
                *decoded, image.alpha_type, image.color_space);
            downscale_scene_image_to_limit(*decoded, snapshot.texture_limit, image.color_space);
            slot.srgb_view = linear_filter && decoded->storage == io::DecodedImageStorage::unorm8;
            if (!use_vt && !slot.srgb_view) {
                compacted = compact_decoded_scene_image(
                    std::move(*decoded), allow_opaque_gray);
            } else {
                compacted.width = decoded->width;
                compacted.height = decoded->height;
                compacted.is_unorm8 =
                    decoded->storage == io::DecodedImageStorage::unorm8;
                compacted.channels = 4u;
                compacted.channel_mode = DecodedImageChannelMode::rgba;
                if (compacted.is_unorm8) {
                    compacted.byte_pixels = std::move(decoded->unorm8_pixels);
                } else {
                    compacted.float_pixels = std::move(decoded->float_pixels);
                }
            }
        }
        slot.width = compacted.width;
        slot.height = compacted.height;
        slot.is_unorm8 = compacted.is_unorm8;
        slot.channels = compacted.channels;
        slot.channel_mode = compacted.channel_mode;
        if (slot.is_unorm8) {
            slot.byte_pixels = std::move(compacted.byte_pixels);
        } else {
            slot.float_pixels = std::move(compacted.float_pixels);
        }
        if (build_direct_mips) {
            slot.mip_count = vt_compute_mip_count(slot.width, slot.height);
            if (slot.is_unorm8) {
                slot.unorm8_mips = vt_build_unorm8_channel_tail_mips(
                    std::span<const std::uint8_t>{slot.byte_pixels},
                    slot.width,
                    slot.height,
                    slot.channels,
                    slot.srgb_view || image.color_space == scene::ImageColorSpace::srgb);
            } else {
                slot.float_mips = vt_build_float_channel_tail_mips(
                    std::span<const float>{slot.float_pixels},
                    slot.width,
                    slot.height,
                    slot.channels);
            }
        }
    });
    std::vector<VtProbedSceneImage> vt_entries;
    std::vector<VtProbedSceneImage> ptex_direct_entries;
    if (use_vt) {
        vt_entries.reserve(decoded_images.size());
    }
    std::vector<std::size_t> slot_image_index(
        decoded_images.size(), std::numeric_limits<std::size_t>::max());
    std::size_t dedup_count = 0u;
    std::size_t byte1_count = 0u;
    std::size_t byte2_count = 0u;
    std::size_t float1_count = 0u;
    std::size_t float2_count = 0u;
    std::size_t saved_base_bytes = 0u;
    for (std::size_t slot_idx = 0u; slot_idx < decoded_images.size();
         ++slot_idx) {
        auto &slot = decoded_images[slot_idx];
        if (!slot.diagnostic.empty()) {
            diagnose(state.diagnostics, std::move(slot.diagnostic));
            continue;
        }
        if (slot.skip) {
            if (use_vt) {
                vt_entries.push_back(std::move(slot.vt_probed));
            } else if (slot.vt_probed.is_ptex) {
                ptex_direct_entries.push_back(std::move(slot.vt_probed));
            }
            continue;
        }
        if (slot.is_ptex) {
            bind_scene_image(slot.id, dummy_image);
            if (use_vt) {
                vt_entries.push_back(std::move(slot.vt_probed));
            } else {
                ptex_direct_entries.push_back(std::move(slot.vt_probed));
            }
            continue;
        }
        if (use_vt && slot.is_virtual) {
            bind_scene_image(slot.id, dummy_image);
            vt_entries.push_back(std::move(slot.vt_probed));
            continue;
        }
        if (use_vt) {
            vt_entries.push_back(std::move(slot.vt_probed));
        }
        if (slot.duplicate_of) {
            const auto canonical_idx = *slot.duplicate_of;
            const auto img_idx = slot_image_index[canonical_idx];
            if (img_idx < data->images.size()) {
                const auto &c_slot = decoded_images[canonical_idx];
                slot.width = c_slot.width;
                slot.height = c_slot.height;
                slot.mip_count = c_slot.mip_count;
                slot.is_unorm8 = c_slot.is_unorm8;
                slot.channels = c_slot.channels;
                slot.channel_mode = c_slot.channel_mode;
                slot_image_index[slot_idx] = img_idx;
                bind_scene_image(slot.id, data->images[img_idx]);
                ++dedup_count;
                saved_base_bytes +=
                    static_cast<std::size_t>(slot.width) *
                    static_cast<std::size_t>(slot.height) *
                    (slot.is_unorm8 ? 4u : 16u);
            }
            continue;
        }
        const auto px_count =
            static_cast<std::size_t>(slot.width) *
            static_cast<std::size_t>(slot.height);
        if (slot.is_unorm8) {
            auto &pixels =
                compact_byte_uploads.emplace_back(std::move(slot.byte_pixels));
            const std::uint32_t mip_levels =
                static_cast<std::uint32_t>(1u + slot.unorm8_mips.size());
            using luisa::compute::PixelStorage;
            const auto storage =
                slot.channels == 1u ? PixelStorage::BYTE1 :
                slot.channels == 2u ? PixelStorage::BYTE2 :
                slot.srgb_view ? PixelStorage::BYTE4_SRGB : PixelStorage::BYTE4;
            if (slot.channels == 1u) {
                ++byte1_count;
                saved_base_bytes += px_count * 3u;
            } else if (slot.channels == 2u) {
                ++byte2_count;
                saved_base_bytes += px_count * 2u;
            }
            slot_image_index[slot_idx] = data->images.size();
            auto &resource = data->images.emplace_back(
                data->device.create_image<float>(
                    storage,
                    slot.width,
                    slot.height,
                    mip_levels));
            bind_scene_image(slot.id, resource);
            stream << resource.view(0u).copy_from(luisa::span{pixels});
            for (std::size_t m = 0u; m < slot.unorm8_mips.size(); ++m) {
                const auto &src_mip = slot.unorm8_mips[m];
                auto &mip_upload =
                    compact_byte_uploads.emplace_back(src_mip.rgba);
                stream << resource.view(static_cast<std::uint32_t>(m + 1u))
                              .copy_from(luisa::span{mip_upload});
            }
        } else {
            auto &pixels =
                compact_float_uploads.emplace_back(std::move(slot.float_pixels));
            const std::uint32_t mip_levels =
                static_cast<std::uint32_t>(1u + slot.float_mips.size());
            const auto storage =
                slot.channels == 1u
                    ? luisa::compute::PixelStorage::FLOAT1
                    : (slot.channels == 2u
                           ? luisa::compute::PixelStorage::FLOAT2
                           : luisa::compute::PixelStorage::FLOAT4);
            if (slot.channels == 1u) {
                ++float1_count;
                saved_base_bytes += px_count * 12u;
            } else if (slot.channels == 2u) {
                ++float2_count;
                saved_base_bytes += px_count * 8u;
            }
            slot_image_index[slot_idx] = data->images.size();
            auto &resource = data->images.emplace_back(
                data->device.create_image<float>(
                    storage,
                    slot.width,
                    slot.height,
                    mip_levels));
            bind_scene_image(slot.id, resource);
            stream << resource.view(0u).copy_from(luisa::span{pixels});
            for (std::size_t m = 0u; m < slot.float_mips.size(); ++m) {
                const auto &src_mip = slot.float_mips[m];
                auto &mip_upload =
                    compact_float_uploads.emplace_back(src_mip.rgba);
                stream << resource.view(static_cast<std::uint32_t>(m + 1u))
                              .copy_from(luisa::span{mip_upload});
            }
        }
    }
    if (dedup_count != 0u || byte1_count != 0u || byte2_count != 0u ||
        float1_count != 0u || float2_count != 0u) {
        LUISA_INFO(
            "Psycles scene images: byte1={}, byte2={}, float1={}, float2={}, "
            "dedup={}, saved_mip0_mb={:.1f}.",
            byte1_count, byte2_count, float1_count, float2_count,
            dedup_count, static_cast<double>(saved_base_bytes) / 1.0e6);
    }
    if (data->shader_runtime) {
        const auto &handles = data->shader_runtime->compilation.images;
        auto &bindings = data->shader_runtime->image_bindings;
        const std::size_t mip_desc_count =
            std::max<std::size_t>(handles.size(), 1u);
        direct_mip_desc_upload.assign(
            mip_desc_count, luisa::make_uint4(1u, 1u, 1u, 0u));
        std::vector<std::pair<std::uint64_t, std::size_t>> id_to_slot;
        id_to_slot.reserve(decoded_images.size());
        for (std::size_t si = 0u; si < decoded_images.size(); ++si) {
            id_to_slot.emplace_back(decoded_images[si].id.value, si);
        }
        std::sort(
            id_to_slot.begin(),
            id_to_slot.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
        bool updated_bindings = false;
        for (std::size_t i = 0u; i < handles.size(); ++i) {
            const auto &h = handles[i];
            if (h.nishita) {
                const std::uint32_t sampler_bits =
                    i < bindings.size() ? bindings[i].sampler : 0u;
                direct_mip_desc_upload[i] = luisa::make_uint4(
                    compiler::svm::nishita_texture_width,
                    compiler::svm::nishita_texture_height,
                    1u,
                    sampler_bits);
            } else {
                const auto it = std::lower_bound(
                    id_to_slot.begin(),
                    id_to_slot.end(),
                    h.resource_id,
                    [](const auto &entry, std::uint64_t key) {
                        return entry.first < key;
                    });
                if (it != id_to_slot.end() && it->first == h.resource_id) {
                    const auto &s = decoded_images[it->second];
                    if (i < bindings.size() && s.is_ptex) {
                        bindings[i].sampler |= image_ptex_flag;
                        updated_bindings = true;
                    }
                    if (i < bindings.size() &&
                        s.channel_mode != DecodedImageChannelMode::rgba) {
                        const auto mode_bits =
                            static_cast<std::uint32_t>(s.channel_mode)
                            << image_channel_mode_shift;
                        bindings[i].sampler =
                            (bindings[i].sampler &
                             ~image_channel_mode_mask) |
                            mode_bits;
                        updated_bindings = true;
                    }
                    const std::uint32_t sampler_bits =
                        i < bindings.size() ? bindings[i].sampler : 0u;
                    direct_mip_desc_upload[i] = luisa::make_uint4(
                        std::max(s.width, 1u),
                        std::max(s.height, 1u),
                        std::max(s.mip_count, 1u),
                        sampler_bits);
                }
            }
        }
        if (updated_bindings && data->shader_runtime->image_binding_buffer) {
            stream << data->shader_runtime->image_binding_buffer->copy_from(
                luisa::span{bindings});
        }
        data->direct_image_mip_descs =
            data->device.create_buffer<luisa::uint4>(mip_desc_count);
        stream << data->direct_image_mip_descs.copy_from(
            luisa::span{direct_mip_desc_upload});
    }
    if (use_vt && state.diagnostics.empty()) {
        // Both domes are sampled during rendering. Only non-camera branches
        // need temporary bindings while building the importance distribution.
        if (data->world_surface && data->shader_runtime) {
            using compiler::svm::ImageRayScope;
            const auto ids = world_surface_image_ids(*data, ImageRayScope::all);
            const auto bake = world_surface_image_ids(*data, ImageRayScope::non_camera);
            for (auto &entry : vt_entries) {
                entry.used_by_world = !entry.is_ptex && ids.contains(entry.id);
                entry.world_camera_only = entry.used_by_world && !bake.contains(entry.id);
            }
        }
        std::vector<std::string> vt_diagnostics;
        data->virtual_texture_cache = VirtualTextureCache::create(
            data->device,
            stream,
            options.virtual_texture_cache,
            vt_entries,
            data->shader_runtime->compilation.images,
            data->shader_runtime->image_bindings,
            &data->shader_runtime->compilation,
            data->tuning,
            &vt_diagnostics, true);
        for (auto &msg : vt_diagnostics) {
            diagnose(state.diagnostics, std::move(msg));
        }
    } else if (!use_vt && !ptex_direct_entries.empty() && state.diagnostics.empty()) {
        std::vector<std::string> ptex_diagnostics;
        data->direct_ptex_store = DirectPtexStore::create(
            data->device,
            stream,
            ptex_direct_entries,
            data->shader_runtime->compilation.images,
            data->shader_runtime->image_bindings,
            options.direct_texture_mip_mode,
            options.virtual_texture_cache.physical_tile_size,
            ptex_diagnostics,
            data->ptex_max_anisotropy);
        for (auto &msg : ptex_diagnostics) {
            diagnose(state.diagnostics, std::move(msg));
        }
    }
    trace_vram(data->device, data->virtual_texture_cache && data->virtual_texture_cache->storage_pending()
                                 ? "vt_layout_prepared" : "vt_or_direct_ptex_initialized", &stream);

    const auto &nishita_bindings = data->shader_runtime->nishita_images;
    std::vector<luisa::vector<luisa::float4>> nishita_uploads(
        nishita_bindings.size());
    psycles::parallel_for(nishita_bindings.size(), [&](std::size_t i) {
        const auto &binding = nishita_bindings[i];
        const auto source = compiler::svm::precompute_nishita_texture(
            binding.parameters);
        const auto pixel_count =
            compiler::svm::nishita_texture_width *
            compiler::svm::nishita_texture_height;
        auto &pixels = nishita_uploads[i];
        pixels.reserve(pixel_count);
        for (std::size_t pixel = 0u; pixel < pixel_count; ++pixel) {
            const auto offset =
                pixel * compiler::svm::nishita_texture_channels;
            pixels.emplace_back(luisa::make_float4(
                source[offset],
                source[offset + 1u],
                source[offset + 2u],
                source[offset + 3u]));
        }
    });
    for (std::size_t i = 0u; i < nishita_bindings.size(); ++i) {
        const auto &binding = nishita_bindings[i];
        auto &pixels = float_texture_uploads.emplace_back(
            std::move(nishita_uploads[i]));
        auto &resource = data->images.emplace_back(
            data->device.create_image<float>(
                luisa::compute::PixelStorage::FLOAT4,
                compiler::svm::nishita_texture_width,
                compiler::svm::nishita_texture_height));
        data->texture_heap.emplace_on_update(
            binding.texture_slot,
            resource,
            luisa::compute::Sampler::linear_point_edge());
        stream << resource.copy_from(luisa::span{pixels});
    }
    const auto has_nishita_environment =
        snapshot.environment &&
        snapshot.environment->nishita.has_value() &&
        data->environment_texture_slot.has_value();
    if (has_nishita_environment) {
        Kernel2D precompute_nishita =
            [](ImageFloat image,
               BufferFloat4 sun_pixels,
               Float sun_elevation,
               Float angular_diameter,
               Float altitude,
               Float air_density,
               Float dust_density,
               Float ozone_density) noexcept {
                set_block_size(8u, 8u, 1u);
                UInt2 coordinate = dispatch_id().xy();
                Float3 xyz = shaders::nishita::sky_lut_texel(
                    coordinate.x,
                    coordinate.y,
                    sun_elevation,
                    altitude,
                    air_density,
                    dust_density,
                    ozone_density);
                Float4 pixel = make_float4(xyz, 1.0f);
                image.write(coordinate, pixel);
                image.write(
                    make_uint2(
                        shaders::nishita::lut_width - coordinate.x - 1u,
                        coordinate.y),
                    pixel);
                $if ((coordinate.x == 0u) & (coordinate.y == 0u)) {
                    const auto diameter =
                        max(abs(angular_diameter), 1.0e-7f);
                    const auto values = shaders::nishita::sun_pixels(
                        sun_elevation,
                        diameter,
                        altitude,
                        air_density,
                        dust_density);
                    sun_pixels.write(0u, make_float4(values.bottom_xyz, 1.0f));
                    sun_pixels.write(1u, make_float4(values.top_xyz, 1.0f));
                };
            };
#ifdef PSYCLES_COST_MODEL_ENABLE
        precompute_nishita.function()->set_name("nishita_sky_precompute");
#endif
        auto precompute_shader = data->device.compile(
            precompute_nishita,
            platform::make_cost_model_option(data->device, "nishita_sky_precompute"));
        auto sun_output = data->device.create_buffer<luisa::float4>(2u);
        luisa::vector<luisa::float4> sun_readback(2u);
        const auto precompute =
            [&](std::uint32_t texture_slot,
                const scene::NishitaSkyDesc &sky,
                luisa::float3 &pixel_bottom,
                luisa::float3 &pixel_top) {
                auto &resource = data->images.emplace_back(
                    data->device.create_image<float>(
                        luisa::compute::PixelStorage::FLOAT4,
                        shaders::nishita::lut_width,
                        shaders::nishita::lut_height));
                data->texture_heap.emplace_on_update(
                    texture_slot,
                    resource,
                    luisa::compute::Sampler::linear_point_edge());
                stream
                    << precompute_shader(
                           resource,
                           sun_output,
                           sky.sun_elevation,
                           sky.angular_diameter,
                           sky.altitude,
                           sky.air_density,
                           sky.dust_density,
                           sky.ozone_density)
                           .dispatch(
                               shaders::nishita::half_lut_width,
                               shaders::nishita::lut_height)
                    << sun_output.copy_to(luisa::span{sun_readback})
                    << synchronize();
                pixel_bottom = sun_readback[0u].xyz();
                pixel_top = sun_readback[1u].xyz();
            };
        precompute(
            *data->environment_texture_slot,
            *snapshot.environment->nishita,
            data->nishita_environment->pixel_bottom_xyz,
            data->nishita_environment->pixel_top_xyz);
    }
    if (snapshot.environment &&
        data->environment_texture_slot &&
        !snapshot.environment->nishita) {
        const auto &environment = *snapshot.environment;
        auto &pixels = float_texture_uploads.emplace_back();
        pixels.reserve(environment.pixels.size());
        for (const auto value : environment.pixels) {
            pixels.emplace_back(
                luisa::make_float4(value.x, value.y, value.z, 1.0f));
        }
        auto &resource = data->images.emplace_back(
            data->device.create_image<float>(
                luisa::compute::PixelStorage::FLOAT4,
                environment.width,
                environment.height));
        data->texture_heap.emplace_on_update(
            *data->environment_texture_slot,
            resource,
            luisa::compute::Sampler::linear_point_repeat());
        stream << resource.copy_from(luisa::span{pixels});
    }
    if (!state.diagnostics.empty()) {
        return false;
    }

    // Every texture inserted into this scene's heap is created in the two
    // explicit branches above: BYTE4 for decoded UNORM8 and FLOAT4 for wider
    // or generated data.
    data->may_have_packed_textures = false;
    trace_vram(data->device, "images_upload_done", &stream);
    return true;
}

}// namespace psycles::render::detail
