#include "../src/bridge/usd/import/adaptive_subdivision.h"

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif

#include <chrono>
#include <filesystem>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace psycles;
using namespace psycles::adapter::usd;

namespace {

void check(bool b, const char *what) {
    if (!b) { throw std::runtime_error{what}; }
}

struct Cage {
    // Deliberately asymmetric, with a separate U tile per face.
    std::array<Vec3f, 8> points{{
        {-1,-1,-1}, {1,-1,-1}, {1,1,-1}, {-1,1,-1},
        {-.8f,-1,.6f}, {.6f,-1,1}, {.3f,1,1.2f}, {-1,1,.5f}}};
    std::array<int, 6> counts{4,4,4,4,4,4};
    std::array<int, 24> ids{
        3,2,1,0, 4,5,6,7, 0,1,5,4, 1,2,6,5, 2,3,7,6, 3,0,4,7};
    std::array<Vec2f, 24> uv{};
    std::array<int, 24> uv_ids{};
    std::array<unsigned, 6> faces{31,42,59,78,153,192};

    Cage() {
        for (std::size_t i = 0; i < uv.size(); ++i) {
            const auto j = i % 4;
            uv[i] = {static_cast<float>(2*(i/4) + (j == 1 || j == 2)), j > 1 ? 1.f : 0.f};
            uv_ids[i] = static_cast<int>(53 + i);
        }
    }
    CatmullClarkInput mesh() const {
        CatmullClarkInput in;
        in.positions = points;
        in.face_vertex_counts = counts;
        in.face_vertex_indices = ids;
        in.face_ptex_ids = faces;
        in.corner_uvs = uv;
        return in;
    }
};

CatmullClarkOutput evaluate(const CatmullClarkInput &mesh, const AdaptiveSubdivision &settings,
                            bool closed = true) {
    std::string error;
    CatmullClarkOutput out;
    AdaptiveSubdivisionStats stats;
    if (!tessellate_catmull_clark(mesh, settings, out, stats, error)) {
        throw std::runtime_error{error};
    }
    check(stats.meshes == 1 && stats.triangles > 0, "no surface");
    check(stats.triangles == out.face_source_indices.size() &&
          3 * stats.triangles == out.face_vertex_indices.size(), "invalid topology sizes");
    std::map<std::pair<unsigned, unsigned>, std::pair<int, int>> uses;
    for (std::size_t f = 0; f < out.face_source_indices.size(); ++f) {
        const auto parent = out.face_source_indices[f];
        check(parent < mesh.face_ptex_ids.size() && out.face_ptex_ids[f] == mesh.face_ptex_ids[parent],
              "lost face identity");
        for (int k : settings.holes) { check(parent != static_cast<unsigned>(k), "hole filled"); }
        for (std::size_t j = 0; j < 3; ++j) {
            const auto c = 3*f+j;
            const auto v = out.face_vertex_indices[c], w = out.face_vertex_indices[3*f+(j+1)%3];
            check(v < out.positions.size() && v != w, "invalid triangle");
            auto &u = uses[std::minmax(v,w)];
            ++u.first;
            u.second += v < w ? 1 : -1;
            const auto n = out.corner_normals.at(c);
            check(std::abs(n.x*n.x+n.y*n.y+n.z*n.z-1.f) < 1e-4f, "bad limit normal");
            if (!mesh.corner_uvs.empty()) {
                const auto uv = out.corner_uvs.at(c);
                const auto offset = static_cast<float>(parent * 2u);
                check(uv.x >= offset-1e-5f && uv.x <= offset+1.00001f &&
                      uv.y >= -1e-5f && uv.y <= 1.00001f, "crossed UV seam");
            }
        }
    }
    if (closed) {
        for (const auto &[edge, use] : uses) {
            check(use.first == 2 && !use.second, "crack, duplicate edge or winding error");
        }
        check(out.positions.size() + stats.triangles == uses.size() + 2, "Euler characteristic");
    }
    return out;
}

void test_inflected_edge() {
    // A regular B-spline span whose midpoint lies exactly on its chord. The
    // two opposite bends must both survive tessellation of the shared edge.
    std::vector<Vec3f> points;
    std::vector<int> ids;
    std::vector<int> counts;
    std::vector<unsigned> faces;
    for (int j = 0; j <= 4; ++j) {
        for (int i = 0; i <= 5; ++i) {
            points.push_back({float(i)-2.5f, (i & 1) ? -1.f : 1.f, float(j)-2.f});
            if (i < 5 && j < 4) {
                const int k = j*6+i;
                ids.insert(ids.end(), {k, k+1, k+7, k+6});
                counts.push_back(4);
                faces.push_back(static_cast<unsigned>(faces.size()));
            }
        }
    }
    CatmullClarkInput in;
    in.positions = points;
    in.face_vertex_counts = counts;
    in.face_vertex_indices = ids;
    in.face_ptex_ids = faces;
    Mat4f xf;
    xf.elements[14] = -5.f;
    AdaptiveSubdivision view;
    view.view = {Mat4f{}, 500.f, .001f, .7f};
    view.placements = std::span{&xf, 1u};
    view.pixel_error = .25f;
    const auto mesh = evaluate(in, view, false);
    std::map<float, float> samples;
    for (auto p : mesh.positions) {
        if (std::abs(p.z) < 1.e-5f && std::abs(p.x) <= .50001f) { samples[p.x] = p.y; }
    }
    check(samples.size() > 2, "inflected limit edge collapsed to a line");
    const auto exact = [](float t) { return (1.f - 6.f*t*t + 4.f*t*t*t) / 3.f; };
    for (auto a = samples.begin(), b = std::next(a); b != samples.end(); ++a, ++b) {
        const float t = (a->first + b->first)*.5f + .5f;
        const float error = exact(t) - .5f*(a->second+b->second);
        const float dx = b->first-a->first, dy = b->second-a->second;
        check(100.f*std::abs(error)*dx/std::hypot(dx, dy) < view.pixel_error + .001f,
              "inflected edge exceeds projected tolerance");
    }
}

void test_parallel_windows(bool clip = false) {
    // Multiple windows plus a partial tail. Vary the rate across shared
    // edges and exercise a large face next to a window boundary.
    constexpr int width = 97, height = 89;
    std::vector<Vec3f> points;
    std::vector<int> counts(width * height, 4), ids, uv_ids;
    std::vector<unsigned> faces;
    std::vector<Vec2f> uv;
    for (int y = 0; y <= height; ++y) {
        for (int x = 0; x <= width; ++x) {
            const int f = x + width * y;
            const float z = (f == 4095 || f == 8192) ? 2.f : 0.f;
            points.push_back({(x - width / 2) * .08f, (y - height / 2) * .08f, z});
        }
    }
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int f = y * width + x, i = y * (width + 1) + x;
            faces.push_back(static_cast<unsigned>(100 + f));
            ids.insert(ids.end(), {i, i+1, i+width+2, i+width+1});
            for (int k = 0; k < 4; ++k) {
                uv_ids.push_back(4*f + k);
                uv.push_back({static_cast<float>(f % 3 + (k == 1 || k == 2)), k > 1 ? 1.f : 0.f});
            }
        }
    }
    CatmullClarkInput mesh;
    mesh.positions = points;
    mesh.face_vertex_counts = counts;
    mesh.face_vertex_indices = ids;
    mesh.face_ptex_ids = faces;
    mesh.corner_uvs = uv;
    mesh.is_left_handed = true;
    const std::array holes{2, 4097, width * height - 2};
    Mat4f transform;
    transform.elements[0] = 1.7f;
    transform.elements[14] = -5.f;
    AdaptiveSubdivision settings;
    settings.view = {Mat4f{}, 1100.f, .001f, .7f};
    settings.pixel_error = .1f;
    settings.holes = holes;
    if (clip) {
        settings.outside_rate = 2;
        settings.view.tan_x = .12f;
        settings.view.tan_y = .28f;
    }
    settings.placements = std::span{&transform, 1u};
    settings.uv_indices = uv_ids;
    settings.face_varying_linear = "all";
    CatmullClarkOutput a, b;
    AdaptiveSubdivisionStats x, y;
    std::string error;
    check(tessellate_catmull_clark(mesh, settings, a, x, error), "serial mesh failed");
    settings.parallel_faces = true;
    check(tessellate_catmull_clark(mesh, settings, b, y, error), "parallel mesh failed");
    if (clip) {
        check(x.outside_faces && x.outside_faces < x.faces &&
              x.outside_faces == y.outside_faces, "parallel view classification");
    }
    check((clip || x.max_edge_rate > 8) && x.varying_rate_faces && x.faces == faces.size() &&
          x.meshes == y.meshes && x.faces == y.faces && x.triangles == y.triangles &&
          x.max_edge_rate == y.max_edge_rate && x.varying_rate_faces == y.varying_rate_faces,
          "lost adaptive edge rates");
    for (const auto hole : holes) {
        check(std::find(b.face_source_indices.begin(), b.face_source_indices.end(),
                        static_cast<unsigned>(hole)) == b.face_source_indices.end(), "hole filled");
    }
    check(a.positions == b.positions && a.face_vertex_counts == b.face_vertex_counts &&
          a.face_vertex_indices == b.face_vertex_indices && a.face_ptex_ids == b.face_ptex_ids &&
          a.face_source_indices == b.face_source_indices && a.face_smooth == b.face_smooth &&
          a.corner_parameters == b.corner_parameters && a.corner_normals == b.corner_normals &&
          a.corner_uvs == b.corner_uvs, "parallel mesh changed ordered output");
}

#ifdef PSYCLES_HAS_PTEX
void test_displaced_patches() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto file = std::filesystem::temp_directory_path() /
        ("psycles-adaptive-" + std::to_string(stamp) + ".ptx");
    struct Cleanup {
        std::filesystem::path name;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(name, ec); }
    } cleanup{file};

    // Differing tile resolutions and discontinuous values. G/B are sentinels
    // for an accidental color conversion or averaging instead of raw R.
    Ptex::String error;
    Ptex::PtexPtr<Ptex::PtexWriter> writer{Ptex::PtexWriter::open(
        file.string().c_str(), Ptex::mt_quad, Ptex::dt_uint8, 3, -1, 6, error, true)};
    check(writer != nullptr, "Ptex test writer");
    for (int tile = 0; tile < 6; ++tile) {
        const auto log = static_cast<std::int8_t>(tile == 0 ? 6 : 3);
        const int n = 1 << log;
        std::vector<unsigned char> rgb;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const auto r = tile == 1 ? 128 : (tile == 0 ? (255 * i / (n-1)) : 12 * tile);
                rgb.insert(rgb.end(), {static_cast<unsigned char>(r), 17, 239});
            }
        }
        check(writer->writeFace(tile, Ptex::FaceInfo{Ptex::Res{log, log}}, rgb.data()),
              "Ptex test face");
    }
    check(writer->close(error), "Ptex test close");
    writer.reset();

    Cage cage;
    cage.faces = {2, 0, 5, 3, 4, 1};
    auto mesh = cage.mesh();
    mesh.displacement.enabled = true;
    mesh.displacement.amount = .08f;
    mesh.displacement.multiply_terms.push_back({file});
    mesh.subdiv_level = 1;
    Mat4f near_xf, far_xf;
    near_xf.elements[14] = -10.f;
    far_xf.elements[14] = -45.f;
    far_xf.elements[0] = 14.f;
    AdaptiveSubdivision s;
    s.view = {Mat4f{}, 140.f, .001f, .7f};
    s.pixel_error = 1.f;
    s.uv_indices = cage.uv_ids;
    s.face_varying_linear = "all";
    s.placements = std::span{&near_xf, 1u};
    const auto nearby = evaluate(mesh, s);
    const std::array both{near_xf, far_xf};
    s.placements = both;
    const auto combined = evaluate(mesh, s);
    check(combined.positions.size() > nearby.positions.size(), "magnified distant instance ignored");
    const std::array reversed{far_xf, near_xf};
    s.placements = reversed;
    const auto other = evaluate(mesh, s);
    check(combined.positions == other.positions &&
          combined.face_vertex_indices == other.face_vertex_indices, "placement order changed tessellation");

    const std::array<Vec3f,4> quad{{{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0}}};
    const std::array count{4};
    const std::array indices{0,1,2,3};
    std::array tile{1u};
    CatmullClarkInput plane;
    plane.positions = quad;
    plane.face_vertex_counts = count;
    plane.face_vertex_indices = indices;
    plane.face_ptex_ids = tile;
    plane.displacement = mesh.displacement;
    plane.subdiv_level = 2;
    s.uv_indices = {};
    s.placements = std::span{&near_xf, 1u};
    const auto grey = evaluate(plane, s, false);
    for (const auto p : grey.positions) {
        check(std::abs(p.z - .08f*(2.f*128.f/255.f-1.f)) < 1.e-6f, "raw centered Ptex displacement");
    }
    tile[0] = 0;
    const auto ramp = evaluate(plane, s, false);
    check(ramp.positions.size() > grey.positions.size(), "no response to texture detail");
    auto border = near_xf;
    border.elements[12] = 6.01f;
    auto gate = s;
    gate.placements = std::span{&border, 1u};
    gate.outside_rate = 1 << plane.subdiv_level;
    gate.view.tan_x = gate.view.tan_y = .5f;
    check(evaluate(plane, gate, false).positions.size() > grey.positions.size(),
          "displacement not included in gate");
    border.elements[12] = 6.25f;
    const auto outside = evaluate(plane, gate, false);
    check(outside.positions.size() == grey.positions.size(), "offscreen displaced rate");
    check(std::abs(outside.positions.front().z) > .07f, "offscreen displacement dropped");
    for (std::size_t c = 0; c < ramp.face_vertex_indices.size(); ++c) {
        const auto p = ramp.positions[ramp.face_vertex_indices[c]];
        const auto uv = ramp.corner_parameters[c];
        if (uv.x < .0001f) { check(std::abs(p.z + .08f) < 1.e-6f, "ramp u0"); }
        if (uv.x > .9999f) { check(std::abs(p.z - .08f) < 1.e-6f, "ramp u1"); }
        if (std::abs(uv.x-.5f) < .2f && std::abs(uv.y-.5f) < .2f) {
            check(ramp.corner_normals[c].x < -.04f, "displaced normal unchanged");
        }
    }
    plane.transpose_ptex_uvs = true;
    plane.is_left_handed = true;
    const auto flip = evaluate(plane, s, false);
    for (std::size_t c = 0; c < flip.face_vertex_indices.size(); ++c) {
        const auto p = flip.positions[flip.face_vertex_indices[c]];
        const auto uv = flip.corner_parameters[c];
        if (uv.y < .0001f) { check(std::abs(p.z - .08f) < 1.e-6f, "left handed v0"); }
        if (uv.y > .9999f) { check(std::abs(p.z + .08f) < 1.e-6f, "left handed v1"); }
    }
    tile[0] = 6;
    std::string why;
    CatmullClarkOutput bad;
    AdaptiveSubdivisionStats stats;
    check(!tessellate_catmull_clark(plane, s, bad, stats, why) && !why.empty(),
          "out-of-range Ptex face silently ignored");
    std::cout << "Ptex displaced patches passed. Nearest-only vs all "
              << nearby.face_vertex_counts.size() << '/' << combined.face_vertex_counts.size() << '\n';
}
#endif

void test_gate_and_instances() {
    Cage cage;
    const auto mesh = cage.mesh();
    Mat4f front, side, behind;
    front.elements[14] = -15.f;
    side.elements[12] = 40.f;
    side.elements[14] = -3.f;
    side.elements[0] = -8.f;
    behind.elements[14] = 4.f;
    AdaptiveSubdivision s;
    s.view = {Mat4f{}, 600.f, .001f, .7f, .6f, .4f};
    s.uv_indices = cage.uv_ids;
    s.face_varying_linear = "all";
    s.pixel_error = .2f;
    s.outside_rate = 1;
    s.placements = std::span{&front, 1u};
    const auto a = evaluate(mesh, s);
    const std::array both{side, front};
    s.placements = both;
    const auto b = evaluate(mesh, s);
    check(a.positions == b.positions && a.face_vertex_indices == b.face_vertex_indices,
          "a magnified off-camera instance raised the visible rate");
    const std::array hidden{side, behind};
    s.placements = hidden;
    s.outside_rate = 2;
    const auto regular = evaluate(mesh, s);
    check(regular.face_source_indices.size() == 48u, "lost outside geometry or its regular rate");
    s.minimum_rate = 4;
    check(evaluate(mesh, s).face_source_indices.size() == 192u, "artist minimum lost");
    s.minimum_rate = 1;
    s.outside_rate = 0;
    check(evaluate(mesh, s).positions.size() > regular.positions.size(), "full adaptive override ignored");

    // At the film edge the control hull or a lens origin may reach the
    // frame even when the center of the limit patch is offscreen.
    Mat4f border;
    border.elements[14] = -5.f;
    border.elements[12] = 4.5f;
    s.placements = std::span{&border, 1u};
    s.outside_rate = 1;
    check(evaluate(mesh, s).positions.size() > 8u, "gate sliced a straddling patch");
    border.elements[12] = 4.7f;
    check(evaluate(mesh, s).positions.size() == 8u, "outside side plane ignored");
    s.view.lens_radius = .25f;
    check(evaluate(mesh, s).positions.size() > 8u, "lens radius ignored");

    // A small triangular patch needs no extra center fan. Its edges and
    // normals still come from the Catmull-Clark limit surface.
    const std::array<Vec3f,4> points{{{0,0,1},{0,1,0},{1,0,0},{0,0,0}}};
    const std::array counts{3,3,3,3};
    const std::array ids{0,1,2, 0,2,3, 0,3,1, 1,3,2};
    const std::array faces{0u,1u,2u,3u};
    CatmullClarkInput tri;
    tri.positions = points;
    tri.face_vertex_counts = counts;
    tri.face_vertex_indices = ids;
    tri.face_ptex_ids = faces;
    s.uv_indices = {};
    s.outside_rate = 0;
    s.placements = std::span{&front, 1u};
    front.elements[14] = -20000.f;
    const auto tetra = evaluate(tri, s);
    check(tetra.positions.size() == 4 && tetra.face_source_indices.size() == 4, "extra triangle fan");
    check(tetra.positions[0] != points[0], "returned a control point instead of a limit point");
    front.elements[14] = -2.f;
    check(evaluate(tri, s).positions.size() > 4u, "near triangles never refined");
}

void test_uv_channels() {
    Cage cage;
    auto mesh = cage.mesh();
    mesh.subdiv_level = 2;
    Mat4f xf;
    xf.elements[14] = -4.f;
    AdaptiveSubdivision settings;
    settings.view = {Mat4f{}, 270.f, .001f, .7f};
    settings.placements = std::span{&xf, 1u};
    settings.uv_indices = cage.uv_ids;
    const auto base = evaluate(mesh, settings);
    // A seamless chart has a different set of FVar indices than the
    // default per-face atlas. Also exercise vertex and varying UVs.
    auto chart = cage.uv;
    for (std::size_t i = 0; i < chart.size(); ++i) {
        const auto &p = cage.points[cage.ids[i]];
        chart[i] = {p.x + 3.f, p.y * .2f + p.z};
    }
    const std::array layers{
        SubdivisionUV{chart, cage.ids, AdaptiveSubdivision::UV::face_varying},
        SubdivisionUV{chart, {}, AdaptiveSubdivision::UV::vertex},
        SubdivisionUV{chart, {}, AdaptiveSubdivision::UV::varying}};
    mesh.additional_uvs = layers;
    const auto multi = evaluate(mesh, settings);
    check(multi.positions == base.positions && multi.corner_uvs == base.corner_uvs &&
          multi.face_vertex_indices == base.face_vertex_indices &&
          multi.additional_uvs.size() == layers.size(), "extra UV sets changed default surface");
    auto single = mesh;
    single.additional_uvs = {};
    single.corner_uvs = chart;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto cfg = settings;
        cfg.uv_indices = layers[i].indices;
        cfg.uv_domain = layers[i].domain;
        CatmullClarkOutput ref;
        AdaptiveSubdivisionStats stats;
        std::string reason;
        check(tessellate_catmull_clark(single, cfg, ref, stats, reason), "single UV surface failed");
        check(multi.additional_uvs[i] == ref.corner_uvs, "wrong UV channel values or seam indices");
    }
    CatmullClarkOutput uniform, reference;
    check(subdivide_catmull_clark(mesh, uniform) && subdivide_catmull_clark(single, reference),
          "uniform UV subdivision failed");
    check(uniform.positions == reference.positions && uniform.additional_uvs.size() == layers.size() &&
          uniform.additional_uvs[0] == reference.corner_uvs, "uniform UV layer misaligned");
    // Multiple explicit UV sets can also exist without a default UV.
    mesh.corner_uvs = {};
    const auto named_only = evaluate(mesh, settings);
    check(named_only.corner_uvs.empty() && named_only.additional_uvs == multi.additional_uvs,
          "named UVs require an unrelated default layer");
}

void test() {
    test_uv_channels();
    test_gate_and_instances();
    test_parallel_windows(true);
#ifdef PSYCLES_HAS_PTEX
    test_displaced_patches();
#endif
    test_inflected_edge();
    test_parallel_windows();
    Cage cage;
    auto mesh = cage.mesh();
    Mat4f near_xf, far_xf;
    near_xf.elements[14] = -3.5f;
    near_xf.elements[0] = 1.6f;
    far_xf.elements[14] = -150.f;
    const std::array placements{far_xf, near_xf};
    AdaptiveSubdivision s;
    s.view = {Mat4f{}, 450.f, 0.001f, .7f};
    s.placements = placements;
    s.pixel_error = .35f;
    s.uv_indices = cage.uv_ids;
    s.face_varying_linear = "all";
    const auto both = evaluate(mesh, s);
    s.placements = std::span{&far_xf, 1u};
    const auto far = evaluate(mesh, s);
    s.placements = std::span{&near_xf, 1u};
    const auto near = evaluate(mesh, s);
    check(far.positions.size() < near.positions.size(), "camera distance had no effect");
    check(near.positions == both.positions && near.face_vertex_indices == both.face_vertex_indices,
          "prototype did not take the highest required rate");
    s.view.focal_pixels *= 2;
    check(evaluate(mesh, s).positions.size() > near.positions.size(), "film size had no effect");
    s.view.focal_pixels *= .5f;
    mesh.is_left_handed = true;
    const auto reversed = evaluate(mesh, s);
    check(reversed.positions == near.positions, "handedness changed the surface");
    for (std::size_t i = 0; i < near.corner_normals.size(); ++i) {
        const auto a = near.corner_normals[i], b = reversed.corner_normals[i];
        check(a.x == -b.x && a.y == -b.y && a.z == -b.z, "incorrect left-handed normal");
    }
    mesh.is_left_handed = false;
    const std::array crease{4,5,6,7,4};
    const std::array length{5};
    const std::array weights{2.5f};
    const std::array segment_weights{2.5f,2.5f,2.5f,2.5f};
    mesh.crease_indices = crease;
    mesh.crease_lengths = length;
    mesh.crease_sharpnesses = weights;
    const auto sharp = evaluate(mesh, s);
    check(sharp.positions != near.positions, "crease ignored");
    mesh.crease_sharpnesses = segment_weights;
    check(evaluate(mesh, s).positions == sharp.positions, "per-edge sharpness mismatch");
    const std::array holes{2};
    s.holes = holes;
    evaluate(mesh, s, false);
    mesh.crease_lengths = holes;
    std::string why;
    CatmullClarkOutput bad;
    AdaptiveSubdivisionStats stats;
    check(!tessellate_catmull_clark(mesh, s, bad, stats, why) && !why.empty(),
          "invalid crease array accepted");
    std::cout << "OpenSubdiv adaptive tests passed. Near/far triangles "
              << near.face_vertex_counts.size() << '/' << far.face_vertex_counts.size() << '\n';
}

} // namespace

int main() try {
    test();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
