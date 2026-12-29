#pragma once

#include "../../sensors/film/oidn3/filter.h"

#include <luisa/runtime/event.h>
#include <cstddef>
#include <span>
#include <vector>

namespace luisa::compute {
class PinnedMemoryExt;
}

namespace psycles::render::detail::scheduler {

// Session-owned. The film staging buffer is idle until the denoised pass
// has been delivered, so it can serve as two independent transfer slots.
class OidnReadback {
public:
    enum class Mode { pageable, pinned, overlap };
    static constexpr std::size_t chunk_floats = (8u << 20u) / sizeof(float);

    OidnReadback(luisa::compute::Device &device, std::size_t pixels, Mode preferred = Mode::overlap);
    [[nodiscard]] std::size_t pixels() const noexcept { return _pixels; }
    [[nodiscard]] std::size_t pinned_bytes() const noexcept { return _host ? _host.size_bytes() : 0u; }
    [[nodiscard]] Mode mode() const noexcept { return _mode; }

    // Returns a complete contiguous RGBA frame. The sink borrows it until
    // the next download, resize or reuse of the fallback vector.
    [[nodiscard]] std::span<const float> download(
        oidn3::Filter &filter, luisa::compute::Stream &stream,
        oidn3::Filter::Image combined, oidn3::Filter::Image albedo, oidn3::Filter::Image normal,
        unsigned samples, float exposure, luisa::compute::BufferView<float> staging,
        std::vector<float> &fallback);

private:
    std::size_t _pixels{};
    Mode _mode{Mode::pageable};
    luisa::compute::PinnedMemoryExt *_extension{};
    luisa::compute::Buffer<float> _host;
    luisa::compute::Stream _copy;
    luisa::compute::Event _ready, _released;
};

} // namespace psycles::render::detail::scheduler
