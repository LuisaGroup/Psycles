#include <psycles/io/post_process.h>

#include <algorithm>
#include <cmath>

namespace psycles::io {

PassImage *FilmPostProcessContext::find(
    contract::PassKind kind,
    std::string_view name) noexcept {
    auto iter = std::find_if(
        passes.begin(),
        passes.end(),
        [&](const PassImage &image) {
            return image.pass.kind == kind &&
                   (name.empty() || image.pass.name == name);
        });
    return iter == passes.end() ? nullptr : &*iter;
}

float apply_display_transfer_scalar(
    float linear_value,
    float exposure_scale,
    const DisplayTransformOptions &options) noexcept {
    float value = std::max(linear_value * exposure_scale, 0.0f);
    if (options.apply_aces_tonemap) {
        value = std::clamp(
            value * (2.51f * value + 0.03f) /
                (value * (2.43f * value + 0.59f) + 0.14f),
            0.0f,
            1.0f);
    } else {
        value = std::clamp(value, 0.0f, 1.0f);
    }
    if (options.apply_srgb_transfer) {
        value = value <= 0.0031308f
                    ? 12.92f * value
                    : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f;
    }
    return value;
}

std::array<std::uint8_t, 3u> linear_rgb_to_srgb8(
    float r,
    float g,
    float b,
    float exposure_scale,
    const DisplayTransformOptions &options) noexcept {
    const auto to_u8 = [&](float channel) noexcept {
        const float mapped =
            apply_display_transfer_scalar(channel, exposure_scale, options);
        return static_cast<std::uint8_t>(
            std::clamp(static_cast<int>(std::lround(mapped * 255.0f)), 0, 255));
    };
    return {to_u8(r), to_u8(g), to_u8(b)};
}

bool DisplayTransformPostProcessor::process(
    FilmPostProcessContext &context) const {
    auto *combined = context.find(contract::PassKind::combined);
    if (combined == nullptr ||
        combined->extent.width == 0u ||
        combined->extent.height == 0u ||
        combined->channels < 3u) {
        return false;
    }
    const auto count =
        static_cast<std::size_t>(combined->extent.width) *
        static_cast<std::size_t>(combined->extent.height);
    if (combined->pixels.size() != count * combined->channels) {
        return false;
    }
    DisplayTransformOptions effective = _options;
    if (context.exposure_stops != 0.0f) {
        effective.exposure_stops += context.exposure_stops;
    }
    const float exposure_scale = std::exp2(effective.exposure_stops);
    for (std::size_t pixel = 0u; pixel < count; ++pixel) {
        const auto base = pixel * combined->channels;
        for (std::uint32_t c = 0u; c < 3u; ++c) {
            combined->pixels[base + c] = apply_display_transfer_scalar(
                combined->pixels[base + c], exposure_scale, effective);
        }
    }
    return true;
}

void FilmPostProcessPipeline::add_stage(
    std::unique_ptr<FilmPostProcessor> stage) {
    if (stage != nullptr) {
        _stages.emplace_back(std::move(stage));
    }
}

bool FilmPostProcessPipeline::run(FilmPostProcessContext &context) const {
    for (const auto &stage : _stages) {
        if (!stage->process(context)) {
            return false;
        }
    }
    return true;
}

}// namespace psycles::io
