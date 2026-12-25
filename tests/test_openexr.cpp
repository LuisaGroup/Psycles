#include <psycles/io/image.h>
#include "native_exr_fixture.h"

#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imageio.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace {

void require(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

}// namespace

int main() {
    using psycles::scene::PassKind;
    using psycles::io::PassImage;

    {
        const psycles::test_support::NativeExrFixture native;
        const psycles::test_support::NativeExrFixture single(false);
        psycles::io::ProbedImageInfo info{};
        std::vector<psycles::io::DecodedImageRgba> levels;
        std::string error;
        require(psycles::io::probe_exr_file(single.path, info, &error) &&
                    info.width == 64 && info.height == 64 && info.native_mip_count == 0,
                "single-level EXR must retain generated mip behavior");
        require(psycles::io::probe_exr_file(native.path, info, &error) &&
                    info.native_mip_count == 7 && info.bit_depth == 16 && info.has_alpha,
                "tiled EXR metadata probe missed native levels");
        require(psycles::io::read_exr_native_mips(native.path, info, levels, &error) &&
                    levels.size() == 7 && levels.front().float_pixels.front() == 0.f,
                "EXR base or native levels missing");
        for (std::size_t i = 1; i < levels.size(); ++i) {
            const auto &level = levels[i];
            require(level.width == (64u >> i) && level.height == (64u >> i) &&
                        level.float_pixels.size() == 4u * level.width * level.height &&
                        level.float_pixels.front() == 0.75f && level.float_pixels.back() == 0.5f,
                    "incorrect EXR mip, channel count or orientation");
        }
        require(!psycles::io::read_exr_native_mips(single.path, info, levels, &error) &&
                    levels.empty() && !error.empty(),
                "changed or partial EXR chain was published");
    }

    const std::vector images{
        PassImage{
            .pass = {
                .kind = PassKind::combined,
                .name = "Combined",
                .channels = 4u},
            .extent = {.width = 2u, .height = 2u},
            .channels = 4u,
            .pixels = {
                1.0f, 2.0f, 3.0f, 0.25f,
                4.0f, 5.0f, 6.0f, 0.50f,
                7.0f, 8.0f, 9.0f, 0.75f,
                10.0f, 11.0f, 12.0f, 1.0f}},
        PassImage{
            .pass = {
                .kind = PassKind::normal,
                .name = "Normal",
                .channels = 3u},
            .extent = {.width = 2u, .height = 2u},
            .channels = 3u,
            .pixels = {
                -1.0f, 0.0f, 1.0f,
                -0.5f, 0.5f, 1.0f,
                0.25f, 0.50f, 0.75f,
                1.0f, 0.0f, -1.0f}}};

    const auto nonce =
        std::chrono::steady_clock::now()
            .time_since_epoch()
            .count();
    const auto path =
        std::filesystem::temp_directory_path() /
        ("psycles-openexr-" + std::to_string(nonce) + ".exr");
    std::string error;
    require(
        psycles::io::write_multilayer_exr(
            images, path, "ViewLayer", &error),
        error);

    auto input = OIIO::ImageInput::open(path.string());
    require(
        static_cast<bool>(input),
        "OpenImageIO could not reopen the generated EXR");
    const auto specification = input->spec();
    require(
        specification.width == 2 &&
            specification.height == 2 &&
            specification.nchannels == 7,
        "generated EXR shape does not match the pass set");
    const std::vector<std::string> expected_names{
        "ViewLayer.Combined.R",
        "ViewLayer.Combined.G",
        "ViewLayer.Combined.B",
        "ViewLayer.Combined.A",
        "ViewLayer.Normal.X",
        "ViewLayer.Normal.Y",
        "ViewLayer.Normal.Z"};
    require(
        specification.channelnames == expected_names,
        "generated EXR channel names are not Cycles-compatible");
    require(
        specification.get_string_attribute(
            "oiio:ColorSpace") == "lin_rec709_scene",
        "generated EXR does not identify Cycles' scene-linear Rec.709 space");
    require(
        specification.get_string_attribute(
            "colorInteropID") == "lin_rec709_scene",
        "OpenEXR color interoperability metadata does not match Cycles");

    std::vector<float> actual(2u * 2u * 7u);
    require(
        input->read_image(
            0,
            0,
            0,
            specification.nchannels,
            OIIO::TypeDesc::FLOAT,
            actual.data()),
        input->geterror());
    require(input->close(), "could not close generated EXR");

    std::ifstream encoded_stream{path, std::ios::binary};
    const std::vector<std::uint8_t> encoded{
        std::istreambuf_iterator<char>{encoded_stream},
        std::istreambuf_iterator<char>{}};
    encoded_stream.close();
    // Eight-bit sources retain their bytes, including fractional alpha.
    // Use premultiplied primaries so PNG's alpha conversion is exact.
    const std::vector<std::uint8_t> rgba{
        64u, 0u, 0u, 64u, 0u, 128u, 0u, 128u,
        0u, 0u, 191u, 191u, 255u, 255u, 255u, 255u};
    std::vector<unsigned char> png;
    {
        OIIO::Filesystem::IOVecOutput buffer{png};
        auto writer = OIIO::ImageOutput::create("packed.png", &buffer);
        const OIIO::ImageSpec spec{2, 2, 4, OIIO::TypeDesc::UINT8};
        require(writer && writer->supports("ioproxy") && writer->open("packed.png", spec) &&
                    writer->write_image(OIIO::TypeDesc::UINT8, rgba.data()) && writer->close(),
                "could not construct the in-memory RGBA8 texture");
    }
    psycles::io::DecodedImageRgba compact;
    require(psycles::io::decode_image_rgba(png, "packed.png", compact, &error), error);
    require(compact.width == 2u && compact.height == 2u &&
                compact.storage == psycles::io::DecodedImageStorage::unorm8 &&
                compact.unorm8_pixels == rgba && compact.float_pixels.empty(),
            "in-memory PNG changed channel values, alpha or storage");

    psycles::io::DecodedImageRgba precise;
    require(
        psycles::io::decode_image_rgba(
            encoded, "packed-texture.exr", precise, &error),
        error);
    require(
        precise.width == 2u && precise.height == 2u &&
            precise.storage ==
                psycles::io::DecodedImageStorage::float32 &&
            precise.unorm8_pixels.empty() &&
            precise.float_pixels.size() == 16u,
        "float OpenEXR was not retained as an RGBA32F texture");
    const std::vector<float> expected_precise{
        1.0f, 2.0f, 3.0f, 0.25f,
        4.0f, 5.0f, 6.0f, 0.50f,
        7.0f, 8.0f, 9.0f, 0.75f,
        10.0f, 11.0f, 12.0f, 1.0f};
    require(
        precise.float_pixels == expected_precise,
        "precision-preserving OpenEXR decode clipped HDR radiance");

    const std::vector<float> expected{
        1.0f, 2.0f, 3.0f, 0.25f, -1.0f, 0.0f, 1.0f,
        4.0f, 5.0f, 6.0f, 0.50f, -0.5f, 0.5f, 1.0f,
        7.0f, 8.0f, 9.0f, 0.75f, 0.25f, 0.50f, 0.75f,
        10.0f, 11.0f, 12.0f, 1.0f, 1.0f, 0.0f, -1.0f};
    require(actual.size() == expected.size(), "EXR readback size mismatch");
    for (std::size_t index = 0u; index < actual.size(); ++index) {
        require(
            std::abs(actual[index] - expected[index]) <= 1.0e-7f,
            "EXR readback changed a float pass value");
    }

    std::error_code removal_error;
    std::filesystem::remove(path, removal_error);
    require(!removal_error, "could not remove the EXR regression artifact");

    std::cout << "Cycles-compatible multilayer OpenEXR test passed.\n";
    return EXIT_SUCCESS;
}
