// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/scene/render.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace psycles::render::detail::oidn3 {

inline bool requested(const scene::RenderSettings &settings) noexcept {
    return std::any_of(settings.passes.begin(), settings.passes.end(),
                       [](const auto &pass) { return pass.kind == scene::PassKind::denoised; });
}

// Per session. All work and the consumer of the returned view must use
// the same stream. Finish the last read before resizing or destroying.
class Filter {
    struct Impl;
    std::unique_ptr<Impl> _impl;
public:
    Filter(luisa::compute::Device &device, luisa::compute::Stream &stream,
           const std::filesystem::path &path, bool enable_cache = true);
    ~Filter();

    [[nodiscard]] static std::uint64_t storage_bytes(unsigned width, unsigned height);
    void resize(unsigned width, unsigned height);

    using Image = luisa::compute::BufferView<luisa::float4>;
    // Film stores sums of RGB and transparency. The caller has already
    // verified that every pixel received exactly 'samples' contributions.
    [[nodiscard]] Image execute(luisa::compute::Stream &stream, Image combined, Image albedo,
                                Image normal, unsigned samples, float film_exposure);
};

} // namespace psycles::render::detail::oidn3
