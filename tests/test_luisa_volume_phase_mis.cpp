#include <psycles/render/volumes/volume_phase_set.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
using psycles::luisa_backend::VolumePhaseSet;
namespace phase = psycles::luisa_backend::cycles_volume_phase;

struct Case {
    unsigned count;
    float random;
    unsigned selected;
    float expected_pdf;
};

// Cycles #161678. Each nonempty case remaps the selection variate to 0.5.
// The 1:3 isotropic/Rayleigh mixture at cos(theta) = 0 has PDF 13/(64 pi).
// Adding HG(0.5) with weight 4 gives the last three reference densities
// at cos(theta) = 0, approximately 0, and 11/16 respectively.
constexpr float pair_pdf = 13.0f / (64.0f * phase::pi);
constexpr std::array cases{
    Case{0u, 0.5f, 0u, 0.0f},
    Case{1u, 0.5f, 0u, phase::inverse_four_pi},
    Case{2u, 0.875f, 0u, pair_pdf},
    Case{2u, 0.375f, 1u, pair_pdf},
    Case{3u, 0.9375f, 0u, 0.053681224f},
    Case{3u, 0.5625f, 1u, 0.053681224f},
    Case{3u, 0.1875f, 2u, 0.113642475f}};

bool close_enough(float a, float b) noexcept {
    return std::abs(a - b) < 2.0e-5f;
}

bool check_poles(Device &device, Stream &stream) {
    Kernel1D probe = [](BufferFloat4 out, UInt row, Float3 axis, Float g0, Float g1, Float u) {
        VolumePhaseSet phases{2u};
        const auto second = phase::henyey_greenstein(g1);
        phases.add(phase::henyey_greenstein(g0), make_float3(1.0f));
        phases.add(second, make_float3(1.0f));
        const auto sample = phases.sample(axis, make_float2(u, 0.25f));
        const auto eval = phases.evaluate(axis, sample.direction);
        const auto picked = phase::sample(second, axis, make_float2(2.0f * u, 0.25f));
        out.write(row, make_float4(sample.pdf, eval.pdf, picked.pdf,
                                   select(0.0f, 1.0f, sample.valid & eval.valid)));
    };
    auto shader = device.compile(probe);
    std::array<luisa::float4, 2u> results{};
    auto output = device.create_buffer<luisa::float4>(results.size());
    // A near-isotropic HG sample can round past -1. Evaluating the sharp
    // backward lobe there used to make the mixture infinite.
    stream << shader(output, 0u, luisa::float3{0, 0, 1}, -0.999f, -0.001f, 0.0f).dispatch(1u)
           << shader(output, 1u, normalize(luisa::float3{1, 2, 3}), 0.0f, 0.999f, 0.25f).dispatch(1u)
           << output.copy_to(luisa::span{results}) << synchronize();
    for (const auto &r : results) {
        if (r.w != 1.0f || !std::isfinite(r.x) || !std::isfinite(r.y) ||
            r.x <= 0.0f || r.y <= 0.0f) {
            std::cerr << "Invalid HG mixture density " << r.x << ", " << r.y << '\n';
            return false;
        }
    }
    // Near the forward peak, projecting the sampled direction back onto a
    // tilted axis can lose significant precision. Reuse the original PDF.
    const auto expected = 0.5f * (results[1].z + phase::inverse_four_pi);
    if (!close_enough(results[1].x / expected, 1.0f)) {
        std::cerr << "Expected HG mixture PDF " << expected << ", got " << results[1].x << '\n';
        return false;
    }
    return true;
}

bool check_layout(Device &device, Stream &stream, std::string_view backend,
                  unsigned capacity) {
    Kernel1D check = [capacity](BufferFloat4 out, UInt row, UInt count, Float u) noexcept {
        VolumePhaseSet phases{capacity};
        $if(count >= 1u) { phases.add(phase::henyey_greenstein(0.0f), make_float3(1.0f)); };
        $if(count >= 2u) { phases.add(phase::rayleigh(), make_float3(3.0f)); };
        $if(count >= 3u) { phases.add(phase::henyey_greenstein(0.5f), make_float3(4.0f)); };

        // An additional phase must not overwrite the last full slot.
        $if(count == capacity) {
            phases.add(phase::henyey_greenstein(-0.75f), make_float3(16.0f));
        };
        const auto axis = make_float3(0.0f, 0.0f, 1.0f);
        const auto sample = phases.sample(axis, make_float2(u, 0.25f));
        const auto eval = phases.evaluate(axis, sample.direction);
        out.write(2u * row, make_float4(sample.pdf, eval.pdf, eval.value,
                                       sample.closure_index.cast<float>()));
        out.write(2u * row + 1u, make_float4(sample.selection_rescaled, sample.sampled_roughness,
                                            select(0.0f, 1.0f, sample.valid),
                                            select(0.0f, 1.0f, eval.valid)));
    };
    auto shader = device.compile(check);
    std::array<luisa::float4, 2u * cases.size()> results{};
    auto output = device.create_buffer<luisa::float4>(results.size());
    for (unsigned i = 0; i < cases.size(); ++i) {
        if (cases[i].count <= capacity) {
            stream << shader(output, i, cases[i].count, cases[i].random).dispatch(1u);
        }
    }
    stream << output.copy_to(luisa::span{results}) << synchronize();

    for (unsigned i = 0; i < cases.size(); ++i) {
        const auto &c = cases[i];
        if (c.count > capacity) { continue; }
        const auto pdf = results[2u * i];
        const auto state = results[2u * i + 1u];
        const float valid = c.count == 0u ? 0.0f : 1.0f;
        if (state.z != valid || state.w != valid ||
            pdf.w != static_cast<float>(c.selected) ||
            !close_enough(state.x, 0.5f) ||
            !close_enough(state.y, c.selected == 2u ? 0.5f : 1.0f) ||
            !close_enough(pdf.x, c.expected_pdf) ||
            !close_enough(pdf.y, c.expected_pdf) ||
            !close_enough(pdf.z, c.expected_pdf)) {
            std::cerr << "Volume phase MIS failed on " << backend << " at capacity "
                      << capacity << " for case " << i
                      << " (selected " << pdf.w << ", sampled PDF " << pdf.x
                      << ", evaluated PDF " << pdf.y << ", expected " << c.expected_pdf << ")\n";
            return false;
        }
    }
    return true;
}

}// namespace

int main(int argc, char **argv) {
    const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
    Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    // Exercise the one-slot fast path, two-slot SSA and indexed storage
    // with the same analytic mixture PDFs and conditional samples.
    for (const unsigned capacity : {1u, 2u, 3u}) {
        if (!check_layout(device, stream, backend, capacity)) { return EXIT_FAILURE; }
    }
    return check_poles(device, stream) ? EXIT_SUCCESS : EXIT_FAILURE;
}
