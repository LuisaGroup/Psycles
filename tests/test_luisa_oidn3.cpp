// SPDX-License-Identifier: Apache-2.0
#include "../src/render/sensors/film/oidn3/filter.h"
#include "../src/render/sensors/film/oidn3/kernels.h"
#include "../src/render/sensors/film/optional_light_passes.h"
#include "../src/render/schedule/memory/oidn3_readback.h"
#include <psycles/render/schedule/engine_config.h>
#include <luisa/runtime/rhi/device_memory_info.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace luisa::compute;
using namespace psycles::render::detail::oidn3;
using psycles::render::detail::scheduler::OidnReadback;

void check(bool ok, const char *what) {
    if (!ok) throw std::runtime_error{what};
}

void download(Filter &filter, Stream &stream, Filter::Image film, Filter::Image albedo,
              Filter::Image normal, unsigned samples, std::span<luisa::float4> output) {
    std::size_t cursor = 0;
    filter.execute(stream, film, albedo, normal, samples, 1.f,
                   [&](std::size_t first, Filter::Image band) {
        check(first == cursor && first + band.size() <= output.size(), "gap or overlap in output");
        constexpr std::size_t chunk = (8u << 20u) / sizeof(luisa::float4);
        for (std::size_t i = 0; i < band.size(); i += chunk) {
            stream << band.subview(i, std::min(chunk, band.size() - i)).copy_to(output.data() + first + i)
                   << synchronize();
        }
        cursor += band.size();
    });
    check(cursor == output.size(), "incomplete output");
}

void test_storage() {
    using namespace psycles::scene;
    using psycles::render::detail::plan_film_storage;
    RenderSettings settings{};
    settings.passes = {{.kind = PassKind::combined, .channels = 4u}};
    const auto raw = plan_film_storage(35, settings.passes, true, false, 10);
    check(!requested(settings) && raw.attributes == 1, "raw preview requested guides");
    settings.passes.front().kind = PassKind::denoised;
    const auto filtered = plan_film_storage(35, settings.passes, true, false, 10);
    check(requested(settings) && filtered.attributes == 35 && filtered.lights == 1,
          "denoised preview needs guides but no light passes");
    check(Filter::storage_bytes(1920, 1080, 128) == Filter::storage_bytes(1920, 1088, 128),
          "inconsistent padded buffer reservation");
    bool rejected = false;
    try {
        (void)Filter::storage_bytes(8192, 4096, 128);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "accepted a grid exceeding the single-window dispatch limit");
    for (const unsigned rows : {0u, 31u, 65u}) {
        rejected = false;
        try {
            (void)Filter::storage_bytes(1920, 1080, rows);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "accepted an invalid stripe height");
    }
    check(Filter::storage_bytes(1920, 1080, 32) < Filter::storage_bytes(1920, 1080, 192) &&
          Filter::storage_bytes(1920, 1080, 192) < Filter::storage_bytes(1920, 1080, 1088),
          "stripe memory does not scale with height");
}

// Exercise signed weights, unsigned extremes, nonzero zero-point correction,
// rounding, padding and a tail of three pixels without external model files.
void test_conv(Device &device, Stream &stream) {
    constexpr unsigned w = 5, h = 3;
    std::array<luisa::uint4, w * h> pixels{};
    std::array<luisa::uint4, 9 * 4> weights{};
    for (unsigned i = 0; i < pixels.size(); ++i)
        pixels[i] = luisa::make_uint4(0x00ff0000u | (i * 17u), 0u, 0u, 0u);
    for (unsigned tap = 0; tap < 9; ++tap)
        weights[tap * 4] = luisa::make_uint4(1u, 0xffu, 0x10000u, 0u);
    const std::array params{
        luisa::make_float4(0.125f, 0.125f, 0.125f, 1.f),
        luisa::make_float4(0.f, 255.f, 0.f, 62.5f),
        luisa::make_float4(1152.f, -1152.f, 1152.f, 0.f)};
    auto src = device.create_buffer<luisa::uint4>(pixels.size());
    auto dst = device.create_buffer<unsigned>(pixels.size());
    auto kernel = compile_conv(device, Operation::spatial);
    auto weights_gpu = device.create_buffer<luisa::uint4>(weights.size());
    auto params_gpu = device.create_buffer<luisa::float4>(params.size());
    std::array<unsigned, w * h> result{};
    stream << src.copy_from(pixels.data()) << weights_gpu.copy_from(weights.data())
           << params_gpu.copy_from(params.data())
           << kernel(src, dst, weights_gpu, params_gpu,
                     luisa::make_uint4(w, h, 1u, 1u), luisa::make_uint2(0u),
                     luisa::make_uint4(0u, w * h, h, 0u))
                  .dispatch(1u, 4u)
           << dst.copy_to(result.data()) << synchronize();
    for (unsigned p = 0; p < pixels.size(); ++p) {
        int sum = 0, count = 0;
        for (unsigned q = 0; q < pixels.size(); ++q) {
            if (std::abs(int(p / w) - int(q / w)) <= 1 && std::abs(int(p % w) - int(q % w)) <= 1) {
                ++count;
                sum += int(pixels[q].x & 255u);
            }
        }
        const auto code = [](float x) { return unsigned(std::nearbyint(std::clamp(x, 0.f, 255.f))); };
        const auto expected = code(sum / 8.f) | (code(255.f - sum / 8.f) << 8) |
                              (code(count * 255.f / 8.f) << 16) | (62u << 24);
        check(expected == result[p], "packed spatial convolution mismatch");
    }
}

// Compare every bit, including alpha, with the single-dispatch-range case.
// Cross several ring wraps, the uneven last band and a partial 2x2 block.
void test_stripes(Device &device, Stream &stream, Filter &filter) {
    constexpr unsigned w = 65, h = 355, n = w * h;
    std::vector<luisa::float4> input(n), colors(n), normals(n), reference(n), result(n);
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            const auto p = y * w + x;
            const auto edge = (x + 3u * y) % 67u;
            const float bright = edge == 0 ? 32.f : float((x * 11 + y * 5) % 13) / 16.f;
            input[p] = luisa::make_float4(bright, y % 32u == 2u ? 8.f : 0.f,
                                           float(y * y % 11) / 8.f, float(p % 9) / 8.f);
            colors[p] = luisa::make_float4(float(x % 3) * .5f, float(y % 2), .75f, 0.f);
            normals[p] = edge < 32 ? luisa::make_float4(0.f, 0.f, 1.f, 0.f)
                                    : luisa::make_float4(0.f, -1.f, 0.f, 0.f);
        }
    }
    auto film = device.create_buffer<luisa::float4>(n);
    auto albedo = device.create_buffer<luisa::float4>(n);
    auto normal = device.create_buffer<luisa::float4>(n);
    stream << film.copy_from(input.data()) << albedo.copy_from(colors.data())
           << normal.copy_from(normals.data()) << synchronize();
    filter.resize(w, h, 384);
    download(filter, stream, film, albedo, normal, 1, reference);
    for (unsigned i = 0; i < n; ++i) {
        check(reference[i].w == 1.f - input[i].w, "stripe alpha mismatch");
        for (unsigned c = 0; c < 3; ++c)
            check(std::isfinite(reference[i][c]), "nonfinite stripe reference");
    }
    for (const unsigned rows : {32u, 96u, 192u}) {
        filter.resize(w, h, rows);
        download(filter, stream, film, albedo, normal, 1, result);
        check(std::memcmp(result.data(), reference.data(), n * sizeof(result[0])) == 0,
              "striped inference differs from full-frame inference");
    }
    // Force repeated transfers per band and uneven final chunks. Alternate
    // the frame content so stale reads from a previous slot are visible.
    auto staging = device.create_buffer<float>(8192u + 19u);
    std::vector<float> fallback;
    for (const auto mode : {OidnReadback::Mode::pageable, OidnReadback::Mode::pinned,
                            OidnReadback::Mode::overlap}) {
        OidnReadback reader{device, n, mode};
        for (unsigned frame = 0; frame < 3; ++frame) {
            const float exposure = frame == 1 ? 0.f : 1.f;
            const auto rgba = reader.download(filter, stream, film, albedo, normal, 1, exposure,
                                              staging.view(), fallback);
            check(rgba.size() == n * 4, "incomplete readback");
            if (exposure == 0.f) {
                for (unsigned i = 0; i < n; ++i) {
                    check(rgba[i * 4 + 3] == reference[i].w, "stale readback alpha");
                    for (unsigned c = 0; c < 3; ++c)
                        check(rgba[i * 4 + c] == 0.f, "readback contains a stale stripe");
                }
            } else {
                check(std::memcmp(rgba.data(), reference.data(), rgba.size_bytes()) == 0,
                      "readback differs from reference");
            }
        }
    }
}

void test_model(Device &device, Stream &stream, const char *weights) {
    Filter filter{device, stream, weights};
    // Accumulated film at 8 spp. The zero-padding, edge replication and
    // learned upsampling paths all contribute on this non-aligned image.
    constexpr unsigned width = 9, height = 7, count = width * height;
    std::array<luisa::float4, count> pixels{}, colors{}, normals{}, output{};
    for (unsigned i = 0; i < count; ++i) {
        pixels[i] = luisa::make_float4(float(i * 5 % 13), float(i * 7 % 17) * .5f,
                                       float(i % 5) * 2.f, 8.f - float(i % 9));
        colors[i] = luisa::make_float4(float(i % 3) * 4.f, float(i % 5) * 2.f, float(i % 2) * 8.f, 0.f);
        normals[i] = i % width < 4 ? luisa::make_float4(0.f, 0.f, 8.f, 0.f)
                                    : luisa::make_float4(0.f, -8.f, 0.f, 0.f);
    }
    auto film = device.create_buffer<luisa::float4>(count);
    auto albedo = device.create_buffer<luisa::float4>(count);
    auto normal = device.create_buffer<luisa::float4>(count);
    stream << film.copy_from(pixels.data()) << albedo.copy_from(colors.data())
           << normal.copy_from(normals.data()) << synchronize();
    filter.resize(width, height, 32);
    download(filter, stream, film, albedo, normal, 8, output);
    // NumPy reference evaluated on the same signed normals and linear RGB.
    constexpr unsigned sample[]{0, 8, 17, 28, 31, 43, 54, 62};
    constexpr float expected[][3]{
        {.28030407f, .10990512f, .08690020f}, {.59140300f, .38671532f, .52809650f},
        {.57509240f, .40869385f, .39918453f}, {.89889680f, .58915300f, .68713677f},
        {.88491434f, .47387612f, .43753937f}, {.85742784f, .52901137f, .59567577f},
        {.81133175f, .49906582f, .45838702f}, {.95435540f, .47022086f, .48295850f}};
    for (unsigned i = 0; i < count; ++i)
        check(output[i].w == float(i % 9) * .125f, "alpha mismatch");
    for (unsigned i = 0; i < std::size(sample); ++i)
        for (unsigned c = 0; c < 3; ++c)
            check(std::abs(output[sample[i]][c] - expected[i][c]) < 2.e-6f, "spatial RGB mismatch");
    filter.resize(1, 1, 32);
    download(filter, stream, film, albedo, normal, 8, std::span{output}.first(1));
    for (unsigned c = 0; c < 4; ++c) check(output[0][c] == 0.f, "black pixel resize mismatch");
    test_stripes(device, stream, filter);
}

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void memory(Device &device, const char *phase) {
    if (const auto info = device.query<DeviceMemoryInfo>()) {
        std::cout << phase;
        if (info->local_usage_bytes) std::cout << " local_bytes=" << *info->local_usage_bytes;
        if (info->free_bytes) std::cout << " free_bytes=" << *info->free_bytes;
        std::cout << std::endl;
    }
}

void benchmark(Device &device, Stream &stream, char **argv) {
    const auto width = std::stoul(argv[3]);
    const auto height = std::stoul(argv[4]);
    const auto repeats = std::stoul(argv[7]);
    check(width <= 65535 && height <= 65535 && repeats > 0 && repeats <= 10000, "invalid benchmark shape");
    const auto stripe = argv[8] ? std::stoul(argv[8]) : psycles::render::EngineConfig{}.oidn3_stripe_rows;
    using Mode = OidnReadback::Mode;
    const std::string_view mode = argv[8] && argv[9] ? argv[9] : "overlap";
    check(mode == "pageable" || mode == "pinned" || mode == "overlap", "unknown readback mode");
    check(stripe <= 65536u, "invalid stripe height");
    const auto bytes = Filter::storage_bytes(width, height, stripe);
    const auto n = width * height;
    std::vector<luisa::float4> pixels(3 * n);
    std::ifstream input{argv[5], std::ios::binary};
    check(bool(input.read(reinterpret_cast<char *>(pixels.data()), pixels.size() * sizeof(pixels[0]))) &&
              input.peek() == std::char_traits<char>::eof(), "expected three float4 planes");
    for (unsigned i = 0; i < n; ++i) pixels[i].w = 1.f - pixels[i].w;
    memory(device, "device");
    auto src = device.create_buffer<luisa::float4>(n);
    auto alb = device.create_buffer<luisa::float4>(n);
    auto nrm = device.create_buffer<luisa::float4>(n);
    stream << src.copy_from(pixels.data()) << alb.copy_from(pixels.data() + n)
           << nrm.copy_from(pixels.data() + 2 * n) << synchronize();
    memory(device, "inputs");
    const auto start = Clock::now();
    Filter filter{device, stream, argv[2]};
    filter.resize(width, height, stripe);
    // Include exactly the same film staging allocation in every variant.
    auto staging = device.create_buffer<float>(std::min<std::size_t>(n * 4, OidnReadback::chunk_floats));
    OidnReadback reader{device, n, mode == "pageable" ? Mode::pageable :
                                   mode == "pinned" ? Mode::pinned : Mode::overlap};
    stream << synchronize();
    std::cout << "setup_ms=" << elapsed(start) << " filter_bytes=" << bytes
              << " input_bytes=" << pixels.size() * sizeof(pixels[0])
              << " staging_bytes=" << staging.size_bytes() << " pinned_bytes=" << reader.pinned_bytes()
              << " readback_mode=" << (reader.mode() == Mode::overlap ? "overlap" :
                                       reader.mode() == Mode::pinned ? "pinned" : "pageable") << std::endl;
    memory(device, "allocated");
    const auto run = [&] {
        filter.execute(stream, src, alb, nrm, 1u, 1.f, {});
        stream << synchronize();
    };
    const auto first = Clock::now();
    run();
    std::cout << "first_ms=" << elapsed(first) << std::endl;
    memory(device, "first");
    std::vector<luisa::float4> cold(n), warm(n);
    download(filter, stream, src, alb, nrm, 1, cold);
    for (unsigned i = 0; i < 3; ++i) run();
    std::vector<double> times;
    for (unsigned i = 0; i < repeats; ++i) {
        const auto begin = Clock::now();
        run();
        times.push_back(elapsed(begin));
    }
    memory(device, "warm");
    download(filter, stream, src, alb, nrm, 1, warm);
    for (unsigned p = 0; p < n; ++p) {
        for (unsigned c = 0; c < 4; ++c)
            check(std::isfinite(warm[p][c]) && warm[p][c] == cold[p][c], "nonfinite or unstable output");
        check(warm[p].w == 1.f - pixels[p].w, "alpha changed");
    }
    std::sort(times.begin(), times.end());
    std::cout << "n=" << repeats << " min_ms=" << times.front() << " median_ms=" << times[repeats / 2]
              << " p95_ms=" << times[(repeats * 95 - 1) / 100] << " max_ms=" << times.back() << std::endl;
    std::vector<float> fallback;
    const auto resolve = [&] {
        return reader.download(filter, stream, src, alb, nrm, 1, 1.f, staging.view(), fallback);
    };
    auto rgba = resolve();
    check(rgba.size() == n * 4 && std::memcmp(rgba.data(), cold.data(), rgba.size_bytes()) == 0,
          "first readback differs from synchronous output");
    for (auto &time : times) {
        const auto begin = Clock::now();
        rgba = resolve();
        time = elapsed(begin);
    }
    std::sort(times.begin(), times.end());
    std::cout << "readback_included_ms=" << times[repeats / 2]
              << " readback_p95_ms=" << times[(repeats * 95 - 1) / 100] << std::endl;
    check(std::memcmp(rgba.data(), cold.data(), rgba.size_bytes()) == 0,
          "last readback differs from synchronous output");
    check(!std::filesystem::exists(argv[6]), "output path already exists");
    std::ofstream file{argv[6], std::ios::binary};
    check(bool(file.write(reinterpret_cast<const char *>(rgba.data()), rgba.size_bytes())),
          "output write failed");
}
} // namespace

int main(int argc, char **argv) try {
    check(argc == 2 || argc == 3 || (argc >= 8 && argc <= 10),
          "usage: backend [weights [width height input.f32 output.f32 repeats [stripe_rows [pageable|pinned|overlap]]]]");
    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    auto stream = device.create_stream();
    if (argc >= 8) benchmark(device, stream, argv);
    else if (argc == 3) test_model(device, stream, argv[2]);
    else {
        test_storage();
        test_conv(device, stream);
    }
    std::cout << "PASS\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
