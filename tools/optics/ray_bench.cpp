// Standalone kernel from the production ray generator with a fixed input
// stream. The second (untimed) kernel reports proposals for FP64 checks.
#include <psycles/render/lenses/compile.h>
#include <psycles/render/lenses/trace.h>
#include <psycles/render/lenses/paths.h>
#include "program.h"
#include <psycles/io/optical_prescription.h>
#include "transport.h"

#include <psycles/render/lenses/fit.h>
#include <psycles/render/lenses/prescription.h>
#include <psycles/render/lenses/table.h>
#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <string_view>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace luisa::compute;
namespace op = psycles::render::lenses::optics;
namespace opt = psycles::render::detail::optics;
namespace lens = psycles::render::lenses;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
double distance(op::V a, op::V b) {
    return std::sqrt(op::dot(a - b, a - b));
}
op::V vec(luisa::float4 v) {
    return {v.x, v.y, v.z};
}

struct Stats {
    std::vector<double> direction, position, relative;
    double total{}, reference{}, same{}, square{};
    unsigned accepted{}, mismatch{}, compared{}, invalid{};
    static double quantile(std::vector<double> &v, double f = .99) {
        if (v.empty()) {
            return 0.;
        }
        const auto i = size_t((v.size() - 1) * f);
        std::nth_element(v.begin(), v.begin() + i, v.end());
        return v[i];
    }
};

int run(int argc, char **argv) {
    const std::string_view profile = argc >= 10 ? std::string_view(argv[9]) : std::string_view{};
    const bool capture = profile == "stats";
    if (argc < 8 || argc > 11 || (argc >= 10 && profile != "edges" && profile != "rays" && !capture)) {
        throw std::runtime_error("usage: ray_bench lens.lensx backend diagonal_mm focus_m diameter_mm "
                                 "attempts repeats [seed [rays|edges|stats [raster_width]]]");
    }
    const auto diagonal = std::stod(argv[3]), focus = std::stod(argv[4]), stop = std::stod(argv[5]);
    const auto count = std::stoul(argv[6]), rounds = std::stoul(argv[7]);
    if (count < 64 || count > (1u << 23u) || rounds == 0 || rounds > 2048) {
        throw std::invalid_argument("bad extent");
    }
    const auto t0 = Clock::now();
    const auto p = psycles::io::read_prescription(argv[1], diagonal, focus, stop);
    auto compiled = op::compile(p);
    auto key = compiled.program->key;
    const auto width = argc > 10 ? std::stoul(argv[10]) : 4096ul;
    if (width == 0 || width > (1u << 23u)) {
        throw std::invalid_argument("bad sensor width");
    }
    key.shared_fit_fields =
        key.model == op::Model::fitted && op::fitted::share_fit_fields(double(width) * std::sqrt(13.) / 3.);
    // Exercise the relative table ABI without depending on the sensor crop
    // or filter size. A read using an absolute address will hit the guard.
    constexpr unsigned prefix = 149u;
    std::vector<float> data(prefix, -1.f);
    lens::append_calibration(compiled, data);
    const double prep = ms(t0);
    Context context{argv[0]};
    auto device = context.create_device(argv[2]);
    auto stream = device.create_stream();
    auto table = device.create_buffer<float>(data.size());
    auto input = device.create_buffer<luisa::float4>(2 * count);
    auto output = device.create_buffer<luisa::float4>(3 * count);
    std::vector<luisa::float4> sample(2 * count), results(3 * count);
    std::mt19937 gen{argc > 8 ? unsigned(std::stoul(argv[8])) : 337u};
    const auto uniform = [&]() { return float(gen() >> 8u) * 0x1p-24f; };
    const float unit = float(diagonal / std::sqrt(13.));
    for (size_t i = 0; i < count; ++i) {
        sample[2 * i] = luisa::float4{(uniform() - .5f) * 3 * unit, (uniform() - .5f) * 2 * unit,
                                      360.f + 470.f * uniform(), 0.f};
        if (profile == "edges") {
            constexpr std::array nm{360.f,   360.01f, 362.5f, 364.99f, 365.f,   825.f,
                                    825.01f, 826.25f, 827.5f, 828.75f, 829.99f, 830.f};
            sample[2 * i].z = nm[i % nm.size()];
        }
        sample[2 * i + 1] = luisa::float4{uniform(), uniform(), 0.f, 0.f};
    }
    stream << table.copy_from(data.data()) << input.copy_from(sample.data()) << synchronize();
    const bool physical = key.model == op::Model::physical;
    const bool ghost = key.transport == op::Transport::ghosts || key.transport == op::Transport::combined;
    const auto beam = [&](const BufferFloat4 &queries, UInt i) {
        const Float4 u = queries.read(2u * i);
        return opt::Gate{u.xy(), unit * 3.f / float(width), u.z, queries.read(2u * i + 1u).xy()};
    };
    const auto t1 = Clock::now();
    Kernel1D test = [&](BufferFloat words, BufferFloat4 queries, BufferFloat4 out) noexcept {
        const UInt i = dispatch_x();
        const opt::Data t{{words, prefix}, key};
        const auto g = beam(queries, i);
        const UInt seed = i * 0x9e3779b9u + 317u;
        const auto b = opt::propagate(t, g, seed, std::addressof(i));
        const auto ok = b.primary.ok & (b.weight > 0.f);
        out.write(3u * i, make_float4(b.position(), select(0.f, b.weight, ok)));
        out.write(3u * i + 1u, make_float4(b.primary.d, cast<float>(ok)));
        const auto delta = [&](const opt::Beam &v) {
            const auto d = make_float2(length(b.dp(v)), length(b.dd(v)));
            return select(make_float2(0.f), d, v.ok & ok);
        };
        out.write(3u * i + 2u, make_float4(delta(b.dx), delta(b.dy)));
    };
    const auto ast = ms(t1);
    const auto t2 = Clock::now();
    // A separate diagnostic run bypasses cached shader reads, and may
    // change the driver's compilation behavior. Never mix these timings
    // into the normal benchmark.
    ShaderOption option{};
    if (capture) {
        option.stats_file_path = "optical-cost.json";
    }
    auto shader = device.compile(test, option);
    const auto jit = ms(t2);
    const auto dispatch = [&]() { stream << shader(table, input, output).dispatch(unsigned(count)); };
    const auto t3 = Clock::now();
    dispatch();
    stream << synchronize();
    const auto first = ms(t3);
    std::vector<double> times;
    for (unsigned k = 0; k < 5; ++k) {
        const auto t = Clock::now();
        for (unsigned long i = 0; i < rounds; ++i) {
            dispatch();
        }
        stream << synchronize();
        times.push_back(ms(t) / rounds);
    }
    std::sort(times.begin(), times.end());
    stream << output.copy_to(results.data()) << synchronize();
    const auto checked = std::min<size_t>(count, 16384);
    std::vector<luisa::float4> proposals(2 * checked);
    if (physical) {
        Kernel1D debug = [&](BufferFloat words, BufferFloat4 queries, BufferFloat4 out) noexcept {
            const UInt i = dispatch_x();
            const opt::Data t{{words, prefix}, key};
            const auto q = opt::pupil_point(t, beam(queries, i));
            Int4 turns = make_int4(-1);
            Float inv = 1.f;
            if (ghost) {
                const auto path = opt::route(t, i * 0x9e3779b9u + 317u, i);
                turns = path.bounce;
                inv = path.reciprocal;
            }
            out.write(2u * i, make_float4(q.x, q.y, q.pdf, inv));
            out.write(2u * i + 1u, make_float4(turns));
        };
        auto probe = device.compile(debug);
        auto buf = device.create_buffer<luisa::float4>(2 * checked);
        stream << probe(table, input, buf).dispatch(unsigned(checked)) << buf.copy_to(proposals.data())
               << synchronize();
    }

    if (key.packet_attenuation) {
        // Exercise the same multi-wavelength transfer as the camera. Keep
        // the scalar benchmark above directly comparable to older builds.
        Kernel1D packet = [&](BufferFloat words, BufferFloat4 queries, BufferFloat4 out) noexcept {
            using psycles::render::SampledSpectrum;
            const UInt i = dispatch_x();
            const auto g = beam(queries, i);
            opt::Packet response{
                SampledSpectrum::from_vec4(make_float4(g.nm, 460.f, 550.f, 640.f)),
                SampledSpectrum::one(4u)};
            const opt::Data t{{words, prefix}, key, &response};
            const UInt seed = i * 0x9e3779b9u + 317u;
            const auto b = opt::propagate(t, g, seed, std::addressof(i));
            out.write(i, select(make_float4(0.f), b.weight * response.attenuation.vec4(), b.primary.ok));
        };
        auto probe = device.compile(packet);
        auto buf = device.create_buffer<luisa::float4>(checked);
        std::vector<luisa::float4> lanes(checked);
        stream << probe(table, input, buf).dispatch(unsigned(checked)) << buf.copy_to(lanes.data())
               << synchronize();
        std::ofstream weights("packet.f32", std::ios::binary);
        weights.write(reinterpret_cast<const char *>(lanes.data()), sizeof(luisa::float4) * checked);
        if (!weights) {
            throw std::runtime_error("Cannot write per-wavelength optical responses");
        }
    }

    Stats stats;
    const auto t4 = Clock::now();
    for (size_t i = 0; i < count; ++i) {
        const auto &a = results[3 * i], &b = results[3 * i + 1], &c = results[3 * i + 2];
        if (!std::isfinite(a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w + c.x + c.y + c.z + c.w) ||
            a.w < 0.f || std::abs(op::dot(vec(b), vec(b)) - 1.) > 1.e-4) {
            ++stats.invalid;
        }
        stats.total += a.w;
        stats.square += double(a.w) * a.w;
        stats.accepted += a.w > 0.f;
        if (!physical || i >= checked) {
            continue;
        }
        const auto &u = sample[2 * i], &z = proposals[2 * i], &j = proposals[2 * i + 1];
        const op::V o{u.x, u.y, 0.};
        const auto d = op::unit(op::V{z.x, z.y, p.rear_z} - o);
        op::Path path{int(j.x), int(j.y), int(j.z), int(j.w)};
        const auto ref = op::trace(p, {o, d}, u.z, path);
        const auto expect =
            ref.valid ? std::pow(d.z, 4) * z.w * ref.power / (p.rear_z * p.rear_z * z.z) : 0.;
        stats.reference += expect;
        stats.same += a.w;
        if ((a.w > 0.f) != (expect > 0.)) {
            ++stats.mismatch;
            continue;
        }
        if (expect > 0.) {
            stats.position.push_back(distance(ref.ray.o, vec(a)));
            stats.direction.push_back(distance(ref.ray.d, vec(b)));
            stats.relative.push_back(std::abs(a.w - expect) / std::max(1.e-12, expect));
            ++stats.compared;
        }
    }
    const auto oracle_ms = ms(t4);
    const auto fraction = double(stats.accepted) / count;
    const auto mean = stats.total / count;
    std::ofstream report("bench.json");
    report << std::setprecision(12) << "{\"rays\":" << count << ",\"batches\":" << rounds
           << ",\"accepted\":" << stats.accepted << ",\"fraction\":" << fraction << ",\"setup_ms\":" << prep
           << ",\"raster_width\":" << width
           << ",\"shared_fit_fields\":" << (key.shared_fit_fields ? "true" : "false")
           << ",\"capture_requested\":" << (capture ? "true" : "false") << ",\"words\":" << (data.size() - prefix)
           << ",\"ast_ms\":" << ast << ",\"compile_ms\":" << jit << ",\"first_ms\":" << first
           << ",\"dispatch_ms\":" << times[2] << ",\"minimum_ms\":" << times[0]
           << ",\"maximum_ms\":" << times[4] << ",\"attempt_ns\":" << times[2] * 1.e6 / count
           << ",\"accepted_ns\":" << times[2] * 1.e6 / std::max(1u, stats.accepted) << ",\"mean\":" << mean
           << ",\"mean_se\":" << std::sqrt(std::max(0., stats.square / count - mean * mean) / count)
           << ",\"nonfinite\":" << stats.invalid << ",\"oracle_ms\":" << oracle_ms
           << ",\"oracle_count\":" << (physical ? checked : 0) << ",\"joint\":" << stats.compared
           << ",\"mismatch\":" << stats.mismatch
           << ",\"direction_p99\":" << Stats::quantile(stats.direction)
           << ",\"position_p99_mm\":" << Stats::quantile(stats.position)
           << ",\"weight_rel_p99\":" << Stats::quantile(stats.relative)
           << ",\"reference_mean\":" << stats.reference / checked
           << ",\"subset_mean\":" << stats.same / checked << "}\n";
    report.close();
    if (!report) {
        throw std::runtime_error("cannot write benchmark results");
    }
    std::ofstream dump("sample.f32", std::ios::binary);
    for (unsigned i = 0; i < checked; ++i) {
        dump.write(reinterpret_cast<const char *>(&sample[2 * i]), sizeof(luisa::float4) * 2);
        dump.write(reinterpret_cast<const char *>(&results[3 * i]), sizeof(luisa::float4) * 3);
        dump.write(reinterpret_cast<const char *>(&proposals[2 * i]), sizeof(luisa::float4) * 2);
    }
    dump.close();
    if (!dump) {
        throw std::runtime_error("cannot write diagnostic ray set");
    }
    std::cout << "Optical trace + differentials: " << stats.accepted << "/" << count << " valid, "
              << times[2] * 1.e6 / count << " ns/attempt";
    if (physical) {
        std::cout << ", " << stats.mismatch << " FP64 disagreements in " << checked << "\n";
    } else {
        std::cout << ", use a separate sample.f32 reference check\n";
    }
    return stats.invalid == 0 && stats.accepted > 0 ? 0 : 1;
}
} // namespace
int main(int argc, char **argv) try { return run(argc, argv); } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
