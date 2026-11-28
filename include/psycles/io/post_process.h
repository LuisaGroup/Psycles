#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <psycles/io/image.h>

namespace psycles::io {

struct FilmPostProcessContext {
    std::span<PassImage> passes;
    float exposure_stops{0.0f};

    [[nodiscard]] PassImage *find(
        contract::PassKind kind,
        std::string_view name = {}) noexcept;
};

// Base hook for linear-HDR and display post-processing outside Psycles::engine
// (e.g., OIDN denoisers, OCIO display transforms, bloom, or custom filters).
class FilmPostProcessor {

public:
    virtual ~FilmPostProcessor() noexcept = default;
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual bool process(
        FilmPostProcessContext &context) const = 0;
};

struct DisplayTransformOptions {
    float exposure_stops{0.0f};
    bool apply_aces_tonemap{true};
    bool apply_srgb_transfer{true};
};

// Evaluates scene-linear RGB -> exposure -> optional Narkowicz ACES filmic
// tone-map -> optional sRGB OETF on a scalar channel or RGBA/RGB buffer.
[[nodiscard]] float apply_display_transfer_scalar(
    float linear_value,
    float exposure_scale,
    const DisplayTransformOptions &options) noexcept;

[[nodiscard]] std::array<std::uint8_t, 3u> linear_rgb_to_srgb8(
    float r,
    float g,
    float b,
    float exposure_scale,
    const DisplayTransformOptions &options) noexcept;

class DisplayTransformPostProcessor final : public FilmPostProcessor {

private:
    DisplayTransformOptions _options;

public:
    explicit DisplayTransformPostProcessor(
        DisplayTransformOptions options = {}) noexcept
        : _options{options} {}

    [[nodiscard]] std::string_view name() const noexcept override {
        return "display_transform";
    }
    [[nodiscard]] bool process(FilmPostProcessContext &context) const override;
};

class FilmPostProcessPipeline {

private:
    std::vector<std::unique_ptr<FilmPostProcessor>> _stages;

public:
    void clear() noexcept { _stages.clear(); }
    void add_stage(std::unique_ptr<FilmPostProcessor> stage);
    [[nodiscard]] bool empty() const noexcept { return _stages.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return _stages.size(); }
    [[nodiscard]] bool run(FilmPostProcessContext &context) const;
};

}// namespace psycles::io
