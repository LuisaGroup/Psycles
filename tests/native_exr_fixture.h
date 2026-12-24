#pragma once

#include <OpenImageIO/imageio.h>

#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace psycles::test_support {

// A grayscale, opaque base would generate all-black mips. Instead the stored
// tail is colored and has an independent alpha, so regenerating cannot pass.
struct NativeExrFixture {
    std::filesystem::path path;

    explicit NativeExrFixture(bool mips = true, bool patterned = false, int extent = 64) {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
            ("psycles-native-mips-" + std::to_string(nonce) + ".exr");
        auto writer = OIIO::ImageOutput::create(path.string());
        if (!writer) throw std::runtime_error("cannot create OpenEXR fixture");
        for (int side = extent; side; side >>= 1) {
            OIIO::ImageSpec spec(side, side, 4, OIIO::TypeDesc::HALF);
            spec.tile_width = spec.tile_height = 16;
            spec.tile_depth = 1;
            spec.alpha_channel = 3;
            if (mips) spec.attribute("textureformat", "Plain Texture");
            const auto mode = side == extent ? OIIO::ImageOutput::Create : OIIO::ImageOutput::AppendMIPLevel;
            if (!writer->open(path.string(), spec, mode)) throw std::runtime_error(writer->geterror());
            std::vector<float> pixels(static_cast<std::size_t>(side * side) * 4u);
            for (std::size_t i = 0; i < pixels.size(); i += 4u) {
                pixels[i] = side == 64 ? 0.f : 0.75f;
                pixels[i + 1] = side == 64 ? 0.f : 0.25f;
                pixels[i + 2] = side == 64 ? 0.f : 0.125f;
                pixels[i + 3] = side == 64 ? 1.f : 0.5f;
                if (extent > 64) {
                    pixels[i] = 0.25f + 1.5f * static_cast<float>((i / 4u) % side) / side;
                    pixels[i+1] = 0.125f + 2.f * static_cast<float>((i / 4u) / side) / side;
                    pixels[i+2] = static_cast<float>(side) / extent;
                    pixels[i+3] = 0.75f;
                } else if (patterned) {
                    pixels[i] = static_cast<float>((i / 4u) % side) / 64.f;
                    pixels[i + 1] = static_cast<float>((i / 4u) / side) / 64.f;
                    pixels[i + 2] = static_cast<float>(side) / 64.f;
                    pixels[i + 3] = static_cast<float>(1u + (i / 4u) % 4u) / 4.f;
                }
            }
            if (!writer->write_image(OIIO::TypeDesc::FLOAT, pixels.data()))
                throw std::runtime_error(writer->geterror());
            if (!mips) break;
        }
        if (!writer->close()) throw std::runtime_error(writer->geterror());
    }
    NativeExrFixture(const NativeExrFixture &) = delete;
    NativeExrFixture &operator=(const NativeExrFixture &) = delete;
    ~NativeExrFixture() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

} // namespace psycles::test_support
