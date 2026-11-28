#include <psycles/io/post_process.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace psycles::io;
using namespace psycles::contract;

void expect(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error{message};
    }
}

class GainBiasPostProcessor final : public FilmPostProcessor {
private:
    float _gain{1.0f};
    float _bias{0.0f};
    bool _succeed{true};

public:
    GainBiasPostProcessor(float gain, float bias, bool succeed = true) noexcept
        : _gain{gain}, _bias{bias}, _succeed{succeed} {}

    [[nodiscard]] std::string_view name() const noexcept override {
        return "gain_bias";
    }

    [[nodiscard]] bool process(FilmPostProcessContext &context) const override {
        if (!_succeed) {
            return false;
        }
        auto *combined = context.find(PassKind::combined);
        if (combined == nullptr || combined->channels < 3u) {
            return false;
        }
        const auto count =
            static_cast<std::size_t>(combined->extent.width) *
            static_cast<std::size_t>(combined->extent.height);
        for (std::size_t i = 0u; i < count; ++i) {
            const auto base = i * combined->channels;
            for (std::size_t c = 0u; c < 3u; ++c) {
                combined->pixels[base + c] =
                    combined->pixels[base + c] * _gain + _bias;
            }
        }
        return true;
    }
};

void test_scalar_and_srgb8() {
    const DisplayTransformOptions linear_clamp{
        .exposure_stops = 0.0f,
        .apply_aces_tonemap = false,
        .apply_srgb_transfer = false};
    expect(std::abs(apply_display_transfer_scalar(0.25f, 2.0f, linear_clamp) -
                    0.5f) < 1e-6f,
           "linear exposure scale mismatch");
    expect(apply_display_transfer_scalar(-0.5f, 1.0f, linear_clamp) == 0.0f,
           "negative input should clamp to 0");
    expect(apply_display_transfer_scalar(5.0f, 1.0f, linear_clamp) == 1.0f,
           "HDR linear clamp should clamp to 1");

    const DisplayTransformOptions aces_srgb{
        .exposure_stops = 0.0f,
        .apply_aces_tonemap = true,
        .apply_srgb_transfer = true};
    const float mid = apply_display_transfer_scalar(0.18f, 1.0f, aces_srgb);
    const float bright = apply_display_transfer_scalar(10.0f, 1.0f, aces_srgb);
    expect(std::isfinite(mid) && mid > 0.0f && mid < 1.0f,
           "ACES sRGB mid-tone out of range");
    expect(std::isfinite(bright) && bright > mid && bright <= 1.0f,
           "ACES sRGB HDR value must stay monotonic and bounded");

    const auto px = linear_rgb_to_srgb8(-0.2f, 0.18f, 50.0f, 1.0f, aces_srgb);
    expect(px[0u] == 0u, "clamped black channel mismatch");
    expect(px[1u] > 0u && px[1u] < 255u, "mid sRGB8 mismatch");
    expect(px[2u] <= 255u && px[2u] > px[1u], "bright sRGB8 mismatch");
}

void test_pipeline_and_alpha_preservation() {
    PassImage combined{
        .pass = PassRequest{
            .kind = PassKind::combined, .name = "Combined", .channels = 4u},
        .extent = {.width = 2u, .height = 1u},
        .channels = 4u,
        .pixels = {0.25f, 0.50f, 2.00f, 0.375f, 0.0f, -0.25f, 0.10f, 1.0f}};

    FilmPostProcessPipeline pipeline;
    pipeline.add_stage(std::make_unique<DisplayTransformPostProcessor>(
        DisplayTransformOptions{
            .exposure_stops = 1.0f,
            .apply_aces_tonemap = false,
            .apply_srgb_transfer = false}));
    pipeline.add_stage(std::make_unique<GainBiasPostProcessor>(0.5f, 0.1f));
    expect(pipeline.size() == 2u, "pipeline stage count mismatch");

    std::vector<PassImage> passes{combined};
    FilmPostProcessContext ctx{.passes = passes, .exposure_stops = 0.0f};
    expect(pipeline.run(ctx), "pipeline run should succeed");

    // Pixel 0: (0.25, 0.50, 2.00) * 2 -> clamp(0.5, 1.0, 1.0) -> *0.5 + 0.1 = (0.35, 0.60, 0.60), alpha unchanged.
    expect(std::abs(passes[0u].pixels[0u] - 0.35f) < 1e-5f, "R0 mismatch");
    expect(std::abs(passes[0u].pixels[1u] - 0.60f) < 1e-5f, "G0 mismatch");
    expect(std::abs(passes[0u].pixels[2u] - 0.60f) < 1e-5f, "B0 mismatch");
    expect(std::abs(passes[0u].pixels[3u] - 0.375f) < 1e-6f,
           "Alpha0 must remain untouched");
    // Pixel 1: (0, -0.25, 0.10) * 2 -> clamp(0, 0, 0.2) -> *0.5 + 0.1 = (0.1, 0.1, 0.2), alpha unchanged.
    expect(std::abs(passes[0u].pixels[4u] - 0.10f) < 1e-5f, "R1 mismatch");
    expect(std::abs(passes[0u].pixels[5u] - 0.10f) < 1e-5f, "G1 mismatch");
    expect(std::abs(passes[0u].pixels[6u] - 0.20f) < 1e-5f, "B1 mismatch");
    expect(std::abs(passes[0u].pixels[7u] - 1.0f) < 1e-6f,
           "Alpha1 must remain untouched");

    pipeline.add_stage(
        std::make_unique<GainBiasPostProcessor>(1.0f, 0.0f, false));
    expect(!pipeline.run(ctx), "failing stage should propagate false");

    std::vector<PassImage> empty_passes;
    FilmPostProcessContext missing_ctx{.passes = empty_passes};
    expect(!pipeline.run(missing_ctx), "missing Combined pass must fail");
}

} // namespace

int main() {
    test_scalar_and_srgb8();
    test_pipeline_and_alpha_preservation();
    std::cout << "test_film_post_processor: PASS\n";
    return 0;
}
