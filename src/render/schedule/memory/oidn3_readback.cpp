#include "oidn3_readback.h"

#include <psycles/platform/device_execution.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace psycles::render::detail::scheduler {
using namespace luisa::compute;

OidnReadback::OidnReadback(Device &device, std::size_t pixels, Mode preferred)
    : _pixels{pixels} {
    if (preferred == Mode::pageable || !platform::execution_policy(device).is_gpu()) return;
    _extension = device.extension<PinnedMemoryExt>();
    if (!_extension) return;
    _host = _extension->allocate_pinned_memory<float>(pixels * 4, {.write_combined = false});
    if (!_host) return;
    _mode = Mode::pinned;
    if (preferred == Mode::overlap && pixels * 4 >= 128u) {
        _copy = device.create_stream(StreamTag::COPY);
        _ready = device.create_event();
        _released = device.create_event();
        _mode = Mode::overlap;
    }
}

std::span<const float> OidnReadback::download(
    oidn3::Filter &filter, Stream &stream,
    oidn3::Filter::Image combined, oidn3::Filter::Image albedo, oidn3::Filter::Image normal,
    unsigned samples, float exposure, BufferView<float> staging, std::vector<float> &fallback) {
    if (!_host) fallback.resize(_pixels * 4);
    const auto capacity = (std::min(chunk_floats, staging.size()) / 2u) & ~std::size_t{63u};
    const bool overlap = _mode == Mode::overlap && capacity;
    std::array<std::uint64_t, 2> pending{};
    unsigned slot = 0;
    std::size_t cursor = 0;
    filter.execute(stream, combined, albedo, normal, samples, exposure,
                   [&](std::size_t pixel, oidn3::Filter::Image band) {
        const auto src = band.as<float>();
        if (pixel * 4 != cursor || src.size() > _pixels * 4 - cursor)
            throw std::logic_error{"Invalid OIDN 3 output interval"};
        const auto step = overlap ? capacity : chunk_floats;
        for (std::size_t i = 0; i < src.size(); i += step) {
            const auto count = std::min(step, src.size() - i);
            const auto part = src.subview(i, count);
            if (overlap) {
                const auto tile = staging.subview(slot * capacity, count);
                // Snapshot the filter's transient output on the compute
                // stream. Only a slot's next writer waits for its last DMA.
                if (pending[slot]) stream << _released.wait(pending[slot]);
                stream << part.copy_to(tile) << _ready.signal();
                _copy << _ready.wait() << tile.copy_to(_host.view(cursor, count)) << _released.signal();
                pending[slot] = _released.last_fence();
                slot ^= 1u;
            } else if (_host) {
                stream << part.copy_to(_host.view(cursor, count));
            } else {
                stream << part.copy_to(fallback.data() + cursor) << synchronize();
            }
            cursor += count;
        }
    });
    if (overlap) _copy.synchronize();
    else if (_host) stream.synchronize();
    if (cursor != _pixels * 4) throw std::logic_error{"Incomplete OIDN 3 output"};
    if (!_host) return fallback;
    // For a Vulkan readback allocation this invalidates non-coherent host
    // caches. The mapped frame itself is passed directly to the sink.
    _extension->flush_range(_host.handle(), 0, _host.size_bytes());
    return {static_cast<const float *>(_host.native_handle()), cursor};
}

} // namespace psycles::render::detail::scheduler
