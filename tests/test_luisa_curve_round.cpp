#include "../src/render/world/geometry/curve_intersection.h"
#include "../src/render/world/geometry/curve_bezier_controls.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {
using namespace luisa::compute;
using namespace psycles::luisa_backend::detail;
using V = luisa::float4;
using Keys = std::array<V, 4u>;

struct Case {
    const char *name;
    Keys keys;
    V origin;     // xyz, t_min
    V direction;  // xyz, t_max
    unsigned tag;
    float distance; // negative for miss
    float u{};
    float normal_z{};
    float v{};
    V orientation{0, 0, -1, 0};
    V exterior = orientation;
};

std::vector<Case> cases() {
    constexpr unsigned cubic = curve_round_flag;
    constexpr unsigned line = cubic | curve_linear_flag;
    constexpr unsigned spline = cubic | curve_basis_bspline_flag;
    constexpr Keys straight{V{-3, 0, 2, .2f}, V{-1, 0, 2, .2f},
                            V{1, 0, 2, .2f}, V{3, 0, 2, .2f}};
    constexpr V eye{0, 0, 0, 0};
    constexpr V forward{0, 0, 1, 10};
    std::vector<Case> out;
    for (const unsigned model : {line, cubic, spline}) {
        out.push_back({"front", straight, eye, forward, model, 1.8f, .5f, -1.f});
        out.push_back({"oblique normal", straight, {0, .12f, 0, 0}, forward, model,
                       1.84f, .5f, -.8f});
        out.push_back({"non-unit", straight, {.5f, 0, 0, 0}, {0, 0, .5f, 6.f}, model,
                       3.6f, .75f, -1.f});
        out.push_back({"clipped", straight, eye, {0, 0, 1, 1.79f}, model, -1.f});
        out.push_back({"no backface", straight, {0, 0, 0, 1.9f}, forward, model, -1.f});
        out.push_back({"outside", straight, {0, .20001f, 0, 0}, forward, model, -1.f});
        const float dz = std::sqrt(.2f * .2f - .1999f * .1999f);
        out.push_back({"grazing", straight, {0, .1999f, 0, 0}, forward, model,
                       2.f - dz, .5f, -dz / .2f});
        Keys thin = straight;
        for (auto &p : thin) { p.w = 1.e-5f; }
        out.push_back({"thin", thin, eye, forward, model, 2.f - 1.e-5f, .5f, -1.f});
        Keys taper = straight;
        for (auto &p : taper) { p.w += .05f * p.x; }
        const float factor = model == line ? 1.f - .05f * .05f : 1.f;
        out.push_back({"taper", taper, eye, forward, model,
                       2.f - .2f / std::sqrt(factor),
                       model == line ? 2.015f / 3.99f : .5f, -std::sqrt(factor)});
    }
    Keys joint = straight;
    joint[0] = joint[1];
    joint[3] = joint[2];
    const float dz = std::sqrt(.03f);
    out.push_back({"start ball", joint, {-1.1f, 0, 0, 0}, forward, line,
                   2.f - dz, 0.f, -dz / .2f});
    out.push_back({"end ball", joint, {1.1f, 0, 0, 0}, forward, line,
                   2.f - dz, 1.f, -dz / .2f});
    out.push_back({"axial cap", joint, {-2, 0, 2, 0}, {1, 0, 0, 9}, line,
                   .8f, 0.f, 0.f});
    out.push_back({"not a ball", joint, {1.1f, 0, 0, 0}, forward, cubic, -1.f});
    joint[3] = V{1, 0, 1, .2f};
    out.push_back({"joint clipped by successor", joint, {1.1f, 0, 0, 0}, forward, line, -1.f});
    Keys curved = straight;
    for (auto &p : curved) { p.y = .25f * p.x * p.x; }
    out.push_back({"Catmull-Rom bend", curved, eye, forward, cubic, 1.8f, .5f, -1.f});
    out.push_back({"B-spline bend", curved, {0, 1.f / 3.f, 0, 0}, forward,
                   spline, 1.8f, .5f, -1.f});
    out.push_back({"same keys, distinct basis", curved, eye, forward, spline, -1.f});
    out.push_back({"ribbon in mixed scene", straight, eye, forward, 2u, 2.f, .5f, -1.f});
    // Match the CPU reference's signed strip offset and t. A surface with
    // cylindrical shading still intersects the strip rather than a solid tube.
    for (float h : {-.99f, -.6f, -.125f, 0.f, .125f, .6f, .99f}) {
        constexpr unsigned flat = curve_profile_flag | 3u;
        constexpr unsigned angular = flat | curve_cylindrical_flag;
        const V origin{0.f, .2f * h, 0.f, 0.f};
        out.push_back({"flat strip", straight, origin, forward, flat, 2.f, .5f, -1.f, h});
        out.push_back({"cylindrical strip", straight, origin, forward, angular, 2.f, .5f,
                       -std::cos(1.5707963267948966f * h), h});
    }
    constexpr unsigned strip = curve_oriented_flag | curve_basis_bspline_flag;
    out.push_back({"front of leaf", straight, eye, forward, strip, 2.f, .5f, -1.f});
    out.push_back({"back of leaf", straight, {0, 0, 4, 0}, {0, 0, -1, 10},
                   strip, 2.f, .5f, -1.f});
    out.push_back({"edge-on leaf", straight, {0, -1, 2.05f, 0}, {0, 1, 0, 10}, strip, -1.f});
    out.push_back({"tilted leaf", straight, {0, .08f, 0, 0}, forward,
                   strip, 2.06f, .5f, -.8f, -.5f, {0, .6f, -.8f, 0}});
    out.push_back({"end of leaf", straight, {1, 0, 0, 0}, forward, strip, 2.f, 1.f, -1.f});
    out.push_back({"linear strip", straight, {.5f, .1f, 0, 0}, forward,
                   curve_oriented_flag | curve_linear_flag, 2.f, .75f, -1.f, -.5f});
    std::vector<V> bezier{{-.5f, .5f, 2, .25f}, {-1, 0, 2, .05f},
                          {1, 0, 2, .05f}, {.5f, .5f, 2, .25f}};
    bezier_to_cardinal(bezier);
    const Keys handles{bezier[0], bezier[1], bezier[2], bezier[3]};
    out.push_back({"Bezier bend", handles, {0, .375f, 0, 0}, forward, cubic, 1.8f, .5f, -1.f});
    out.push_back({"Bezier varying radius", handles, {0, .375f, 0, 0}, forward,
                   cubic | curve_linear_radii_flag, 1.95f, .5f, -1.f});
    out.push_back({"Bezier flat strip", handles, {0, .475f, 0, 0}, forward,
                   curve_oriented_flag, 2.f, .5f, -1.f, -.5f});
    out.push_back({"varying orientation", straight, {0, .1f, 0, 0}, forward,
                   strip | curve_linear_normals_flag, 2.f, .5f, -1.f, -.5f,
                   {0, 0, -1, 0}, {0, 1, 0, 0}});
    out.push_back({"vertex orientation", straight, {0, .1f, 0, 0}, forward,
                   strip, 2.f + .1f / 23.f, .5f, -23.f / std::sqrt(530.f),
                   -.5f * std::sqrt(530.f) / 23.f, {0, 0, -1, 0}, {0, 1, 0, 0}});
    return out;
}
} // namespace

int main(int argc, char **argv) {
    Context context{argv[0]};
    auto device = context.create_device(std::string_view{argc > 1 ? argv[1] : "fallback"});
    auto stream = device.create_stream();
    const auto basis = make_curve_ribbon_component();
    Kernel1D check = [basis](BufferFloat4 data, BufferUInt tags, BufferFloat4 results) noexcept {
        const UInt i = dispatch_x();
        const UInt base = i * 8u;
        const auto n = data.read(base + 6u);
        const auto e = data.read(base + 7u);
        const CurveControlPoints keys{data.read(base), data.read(base + 1u),
                                      data.read(base + 2u), data.read(base + 3u),
                                      CurveNormalKeys{e, n, n, e}};
        const auto o = data.read(base + 4u);
        const auto d = data.read(base + 5u);
        const auto ray = make_ray(o.xyz(), d.xyz(), o.w, d.w);
        const auto tag = tags.read(i);
        constexpr auto mask = curve_round_lines | curve_round_cubics | curve_ribbons |
                              curve_oriented_strips | curve_varying_widths | curve_profiled_ribbons;
        const auto hit = intersect_curve(*basis, mask, ray, keys, tag);
        const auto frame = curve_frame(*basis, mask, keys, tag, hit.u, hit.v,
                                       o.xyz() + hit.distance * d.xyz(), normalize(d.xyz()));
        results.write(2u * i, make_float4(select(-1.f, hit.distance, hit.valid),
                                          hit.u, hit.v, frame.normal.z));
        results.write(2u * i + 1u, make_float4(frame.normal, 0.f));
    };
    const auto samples = cases();
    std::vector<V> data, results(2u * samples.size());
    std::vector<unsigned> tags;
    for (const auto &c : samples) {
        data.insert(data.end(), c.keys.begin(), c.keys.end());
        data.push_back(c.origin);
        data.push_back(c.direction);
        data.push_back(c.orientation);
        data.push_back(c.exterior);
        tags.push_back(c.tag);
    }
    auto input = device.create_buffer<V>(data.size());
    auto models = device.create_buffer<unsigned>(tags.size());
    auto output = device.create_buffer<V>(results.size());
    auto kernel = device.compile(check);
    stream << input.copy_from(data.data()) << models.copy_from(tags.data())
           << kernel(input, models, output).dispatch(static_cast<unsigned>(samples.size()))
           << output.copy_to(results.data()) << synchronize();
    bool ok = true;
    for (unsigned i = 0; i < samples.size(); ++i) {
        const auto &c = samples[i];
        const auto &p = results[2u * i];
        if (c.tag & curve_profile_flag) {
            const auto &n = results[2u * i + 1u];
            const float angle = (c.tag & curve_cylindrical_flag) ?
                1.5707963267948966f * c.v : 0.f;
            if (!(std::abs(n.x) <= 1.e-5f && std::abs(n.y + std::sin(angle)) <= 1.e-4f)) {
                std::cerr << c.name << " v " << c.v << " got Nx/y " << n.x << '/' << n.y << '\n';
                ok = false;
            }
        }
        if (std::abs(p.x - c.distance) <= 2.e-6f &&
            (c.distance < 0.f || (std::abs(p.y - c.u) <= 2.e-5f &&
                                  std::abs(p.z - c.v) <= 1.e-5f &&
                                  std::abs(p.w - c.normal_z) <= 1.e-4f))) { continue; }
        std::cerr << c.name << " tag " << c.tag << " expected t/u/Nz " << c.distance
                  << '/' << c.u << '/' << c.normal_z << " got t/u/v/Nz " << p.x << '/'
                  << p.y << '/' << p.z << '/' << p.w << '\n';
        ok = false;
    }
    if (ok) { std::cout << samples.size() << " curve checks passed\n"; }
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
