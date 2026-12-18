#include "adaptive_subdivision.h"

#include <opensubdiv/bfr/refinerSurfaceFactory.h>
#include <opensubdiv/bfr/surface.h>
#include <opensubdiv/bfr/tessellation.h>
#include <opensubdiv/far/topologyDescriptor.h>
#include <opensubdiv/far/topologyRefinerFactory.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <unordered_map>

namespace psycles::frontend_usd {
namespace {

namespace Bfr = OpenSubdiv::Bfr;
namespace Far = OpenSubdiv::Far;
namespace Sdc = OpenSubdiv::Sdc;
using Surface = Bfr::Surface<float>;
using Coord = std::array<float, 2>;
using Point = std::array<float, 3>;
using Index = std::uint32_t;
constexpr Index unassigned = std::numeric_limits<Index>::max();

Vec3f xyz(Point a) { return {a[0], a[1], a[2]}; }
Vec3f diff(Vec3f a, Vec3f b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
float dot(Vec3f a, Vec3f b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
Vec3f scaled(Vec3f a, float s) { return {a.x*s, a.y*s, a.z*s}; }
Vec3f cross(Vec3f a, Vec3f b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
Vec3f unit(Vec3f a) {
    const float d = dot(a, a);
    return d > 1.e-24f && std::isfinite(d) ? scaled(a, 1.f/std::sqrt(d)) : Vec3f{};
}
Vec3f transform(const Mat4f &m, Vec3f p, float w) {
    const auto &a = m.elements;
    return {a[0]*p.x + a[4]*p.y + a[8]*p.z + w*a[12],
            a[1]*p.x + a[5]*p.y + a[9]*p.z + w*a[13],
            a[2]*p.x + a[6]*p.y + a[10]*p.z + w*a[14]};
}

// Project a geometric deviation in all placements. Use a radial continuation of
// the camera gate for side and back directions: a point crossing the eye plane
// outside the gate neither generates infinite density nor disappears.
float projected_error(const AdaptiveSubdivision &settings, Vec3f p, Vec3f delta) {
    const auto &camera = settings.view;
    float maximum = 0.f;
    for (const auto &world : settings.placements) {
        const auto v = transform(camera.world_to_camera, transform(world, p, 1.f), 1.f);
        const auto d = transform(camera.world_to_camera, transform(world, delta, 0.f), 0.f);
        const float z = std::max({std::abs(v.z), camera.near_clip,
                                  std::sqrt(dot(v, v)) * camera.gate_cosine});
        maximum = std::max(maximum, camera.focal_pixels * std::sqrt(dot(d, d)) / z);
    }
    return maximum;
}

// The linear interpolation error scales with the square of the segment length.
// The interior test also detects saddle-shaped patches with straight edges.
int rate(float deviation, float tolerance) {
    const auto n = std::ceil(std::sqrt(deviation / tolerance));
    if (!std::isfinite(n) || n > std::sqrt(static_cast<float>(INT_MAX / 6))) { return 0; }
    return std::max(1, static_cast<int>(n));
}

struct Patches {
    Surface position;
    Surface uv;
    std::vector<float> points;
    std::vector<float> values;

    void prepare(const std::vector<float> &vertices) {
        points.resize(3u * static_cast<std::size_t>(position.GetNumPatchPoints()));
        position.PreparePatchPoints(vertices.data(), 3, points.data(), 3);
    }
    Vec3f evaluate(Coord st) const {
        Point p;
        position.Evaluate(st.data(), points.data(), 3, p.data());
        return xyz(p);
    }
};

bool scheme_options(const CatmullClarkInput &in, const AdaptiveSubdivision &s,
                    Sdc::Options &options) {
    using O = Sdc::Options;
    const auto b = in.interpolate_boundary;
    if (b == "edgeAndCorner") { options.SetVtxBoundaryInterpolation(O::VTX_BOUNDARY_EDGE_AND_CORNER); }
    else if (b == "edgeOnly") { options.SetVtxBoundaryInterpolation(O::VTX_BOUNDARY_EDGE_ONLY); }
    else if (b == "none") { options.SetVtxBoundaryInterpolation(O::VTX_BOUNDARY_NONE); }
    else { return false; }
    const auto mode = s.face_varying_linear;
    if (mode == "none") { options.SetFVarLinearInterpolation(O::FVAR_LINEAR_NONE); }
    else if (mode == "cornersOnly") { options.SetFVarLinearInterpolation(O::FVAR_LINEAR_CORNERS_ONLY); }
    else if (mode == "cornersPlus1") { options.SetFVarLinearInterpolation(O::FVAR_LINEAR_CORNERS_PLUS1); }
    else if (mode == "cornersPlus2") { options.SetFVarLinearInterpolation(O::FVAR_LINEAR_CORNERS_PLUS2); }
    else if (mode == "boundaries") { options.SetFVarLinearInterpolation(O::FVAR_LINEAR_BOUNDARIES); }
    else if (mode == "all") { options.SetFVarLinearInterpolation(O::FVAR_LINEAR_ALL); }
    else { return false; }
    if (s.smooth_triangles) { options.SetTriangleSubdivision(O::TRI_SUB_SMOOTH); }
    return true;
}

struct Topology {
    Far::TopologyDescriptor descriptor;
    Far::TopologyDescriptor::FVarChannel uv_channel;
    std::vector<int> pairs;
    std::vector<float> sharpness;
    std::vector<float> vertices;
    std::vector<float> texcoords;
    std::vector<int> uv_ids;

    bool init(const CatmullClarkInput &in, const AdaptiveSubdivision &settings) {
        auto &d = descriptor;
        const auto ids = in.face_vertex_indices;
        const auto counts = in.face_vertex_counts;
        if (in.positions.empty() || in.positions.size() > INT_MAX || counts.empty() ||
            ids.size() > INT_MAX || counts.size() > ids.size()/3 ||
            std::any_of(counts.begin(), counts.end(), [](int n) { return n < 3; }) ||
            std::accumulate(counts.begin(), counts.end(), std::uint64_t{0}) != ids.size() ||
            in.face_ptex_ids.size() != counts.size()) { return false; }
        d.numVertices = static_cast<int>(in.positions.size());
        d.numFaces = static_cast<int>(counts.size());
        d.numVertsPerFace = counts.data();
        d.vertIndicesPerFace = ids.data();
        // Keep face order in the surface parameterization. The USD exporter
        // of the triangle mesh flips winding once, after applying transforms.
        d.isLeftHanded = false;
        const auto outside = [&](int i) { return i < 0 || i >= d.numVertices; };
        if (std::any_of(ids.begin(), ids.end(), outside) ||
            std::any_of(in.crease_indices.begin(), in.crease_indices.end(), outside) ||
            std::any_of(in.corner_indices.begin(), in.corner_indices.end(), outside) ||
            std::any_of(settings.holes.begin(), settings.holes.end(),
                        [&](int i) { return i < 0 || i >= d.numFaces; }) ||
            in.corner_indices.size() != in.corner_sharpnesses.size()) { return false; }
        d.numHoles = static_cast<int>(settings.holes.size());
        d.holeIndices = settings.holes.data();
        d.numCorners = static_cast<int>(in.corner_indices.size());
        d.cornerVertexIndices = in.corner_indices.data();
        d.cornerWeights = in.corner_sharpnesses.data();
        const bool per_chain = in.crease_lengths.size() == in.crease_sharpnesses.size();
        std::size_t begin = 0u;
        for (std::size_t i = 0u; i < in.crease_lengths.size(); ++i) {
            const int n = in.crease_lengths[i];
            if (n < 2 || begin + static_cast<std::size_t>(n) > in.crease_indices.size()) { return false; }
            for (int j = 1; j < n; ++j) {
                const auto w = per_chain ? i : sharpness.size();
                if (w >= in.crease_sharpnesses.size()) { return false; }
                const auto end = begin + static_cast<std::size_t>(j);
                pairs.push_back(in.crease_indices[end - 1u]);
                pairs.push_back(in.crease_indices[end]);
                sharpness.push_back(in.crease_sharpnesses[w]);
            }
            begin += static_cast<std::size_t>(n);
        }
        if (begin != in.crease_indices.size() ||
            (!per_chain && sharpness.size() != in.crease_sharpnesses.size())) { return false; }
        d.numCreases = static_cast<int>(sharpness.size());
        d.creaseVertexIndexPairs = pairs.data();
        d.creaseWeights = sharpness.data();
        vertices.reserve(in.positions.size() * 3u);
        for (auto p : in.positions) {
            vertices.push_back(p.x);
            vertices.push_back(p.y);
            vertices.push_back(p.z);
        }
        if (in.corner_uvs.empty()) { return true; }
        if (in.corner_uvs.size() != ids.size()) { return false; }
        if (settings.uv_domain != AdaptiveSubdivision::UV::face_varying) {
            texcoords.resize(in.positions.size() * 2u);
            for (std::size_t i = 0u; i < ids.size(); ++i) {
                const auto j = 2u * static_cast<std::size_t>(ids[i]);
                texcoords[j] = in.corner_uvs[i].x;
                texcoords[j + 1u] = in.corner_uvs[i].y;
            }
            return true;
        }
        // Preserve discontinuities by authored index, including distinct
        // indices with equal values. Do not weld face-varying seams by value.
        const auto indices = settings.uv_indices;
        if (!indices.empty() && indices.size() != ids.size()) { return false; }
        std::unordered_map<int, int> remap;
        uv_ids.reserve(ids.size());
        for (std::size_t i = 0u; i < ids.size(); ++i) {
            const auto next = static_cast<int>(texcoords.size()/2u);
            int id = next;
            if (!indices.empty()) {
                if (indices[i] < 0) { return false; }
                id = remap.try_emplace(indices[i], next).first->second;
            }
            if (id == next) {
                texcoords.push_back(in.corner_uvs[i].x);
                texcoords.push_back(in.corner_uvs[i].y);
            }
            uv_ids.push_back(id);
        }
        uv_channel.numValues = static_cast<int>(texcoords.size() / 2u);
        uv_channel.valueIndices = uv_ids.data();
        d.numFVarChannels = 1;
        d.fvarChannels = &uv_channel;
        return true;
    }
};

struct Edge {
    int rate{1};
    bool measured{};
    std::size_t start{};
};

// The transverse deviation of a regular cubic span from its chord is
// D(t) = 4 t (1-t) [m + (2 t-1) w]. From the two quarter samples u,v,
// m = 2 (u+v)/3 and w = 4 (v-u)/3. The odd term reaches its largest
// magnitude at |2 t-1| = 1/sqrt(3). A midpoint-only test misses it entirely.
int edge_rate(const AdaptiveSubdivision &settings, const Patches &patches,
              const Bfr::Parameterization &map, int edge, Vec3f first, Vec3f last) {
    const auto at = [&](float t) {
        Coord uv;
        map.GetEdgeCoord(edge, t, uv.data());
        return patches.evaluate(uv);
    };
    const auto sum = [](Vec3f a, Vec3f b) -> Vec3f { return {a.x+b.x, a.y+b.y, a.z+b.z}; };
    int n = 1;
    for (;;) {
        float worst = 0.f;
        Vec3f a = first;
        const float step = 1.f / static_cast<float>(n);
        for (int i = 0; i < n; ++i) {
            const auto t = static_cast<float>(i);
            const auto b = i+1 == n ? last : at((t+1.f)*step);
            const auto chord = diff(b, a);
            auto tangent = unit(chord);
            const auto p = at((t+.25f)*step);
            const auto q = at((t+.75f)*step);
            // Do not project away a fold that extends past a chord endpoint.
            if (dot(diff(p, a), chord) < 0.f || dot(diff(b, q), chord) < 0.f) { tangent = {}; }
            const auto transverse = [&](Vec3f d) { return diff(d, scaled(tangent, dot(tangent, d))); };
            const auto u = diff(diff(p, a), scaled(chord, .25f));
            const auto v = diff(diff(q, a), scaled(chord, .75f));
            const auto m = scaled(sum(u, v), 2.f/3.f);
            const auto half = sum(a, scaled(chord, .5f));
            const auto mid = patches.position.IsRegular() ? sum(half, m) : at((t+.5f)*step);
            const auto odd = scaled(diff(v, u), 8.f/(9.f*std::sqrt(3.f)));
            float e = projected_error(settings, mid, transverse(m)) +
                      projected_error(settings, mid, transverse(odd));
            // Extraordinary and semi-sharp edges can be piecewise cubic.
            // Probe the join as well. Screen-space error is an estimate.
            if (!patches.position.IsRegular()) {
                e = std::max(e, projected_error(settings, mid, transverse(diff(mid, half))));
            }
            worst = std::max(worst, e);
            a = b;
        }
        if (worst <= settings.pixel_error) { return n; }
        // Check the resulting shorter chords in their own frames. Using
        // the original tangent for the entire edge underestimates S bends.
        const auto next = rate(worst*static_cast<float>(n*n), settings.pixel_error);
        if (next <= n) { return 0; }
        n = next;
    }
}

bool choose_rates(const AdaptiveSubdivision &settings, const Topology &topology,
                  Bfr::RefinerSurfaceFactory<> &factory, const Far::TopologyLevel &base,
                  std::vector<Edge> &edges, std::vector<int> &interior) {
    Patches patches;
    std::vector<Vec3f> corners;
    for (int f = 0; f < base.GetNumFaces(); ++f) {
        if (base.IsFaceHole(f)) { continue; }
        if (!factory.InitVertexSurface(f, &patches.position)) { return false; }
        patches.prepare(topology.vertices);
        const auto map = patches.position.GetParameterization();
        const int n = map.GetFaceSize();
        const auto face_edges = base.GetFaceEdges(f);
        Coord uv;
        map.GetCenterCoord(uv.data());
        const Vec3f center = patches.evaluate(uv);
        corners.resize(static_cast<std::size_t>(n));
        for (int j = 0; j < n; ++j) {
            map.GetVertexCoord(j, uv.data());
            corners[static_cast<std::size_t>(j)] = patches.evaluate(uv);
        }
        float inner = 0.f;
        int boundary_rate = 1;
        for (int j = 0; j < n; ++j) {
            const auto a = corners[static_cast<std::size_t>(j)];
            const auto b = corners[static_cast<std::size_t>((j+1) % n)];
            auto &edge = edges[static_cast<std::size_t>(face_edges[j])];
            if (!edge.measured) {
                edge.rate = edge_rate(settings, patches, map, j, a, b);
                if (!edge.rate) { return false; }
                edge.measured = true;
            }
            boundary_rate = std::max(boundary_rate, edge.rate);
            const auto c = corners[static_cast<std::size_t>((j+2) % n)];
            const auto normal = unit(cross(diff(b, a), diff(c, a)));
            const auto height = dot(diff(center, a), normal);
            inner = std::max(inner, projected_error(settings, center, scaled(normal, height)));
        }
        const auto wanted = rate(inner, settings.pixel_error);
        if (!wanted) { return false; }
        interior[static_cast<std::size_t>(f)] = std::max({n == 4 ? 1 : 2, boundary_rate, wanted});
    }
    return true;
}

struct FaceSamples {
    std::vector<int> rates;
    std::vector<float> coords;
    std::vector<int> facets;
    std::vector<Vec3f> normals;
    std::vector<Vec2f> uv;
    std::vector<Index> points;
};

} // namespace

bool tessellate_catmull_clark(const CatmullClarkInput &mesh, const AdaptiveSubdivision &settings,
                             CatmullClarkOutput &out, AdaptiveSubdivisionStats &stats,
                             std::string &error) {
    auto failed = [&](std::string message) {
        error = std::move(message);
        return false;
    };
    if (!(settings.pixel_error > 0.f) || !std::isfinite(settings.pixel_error) ||
        settings.placements.empty() || !(settings.view.focal_pixels > 0.f) ||
        !(settings.view.near_clip > 0.f) || mesh.displacement.enabled) {
        return failed("invalid view or unsupported displacement");
    }
    Sdc::Options rules;
    if (!scheme_options(mesh, settings, rules)) { return failed("unsupported interpolation rule"); }
    Topology topology;
    if (!topology.init(mesh, settings)) { return failed("invalid subdivision topology or UV indices"); }
    using Factory = Far::TopologyRefinerFactory<Far::TopologyDescriptor>;
    std::unique_ptr<Far::TopologyRefiner> refiner{
        Factory::Create(topology.descriptor, Factory::Options{Sdc::SCHEME_CATMARK, rules})};
    if (!refiner) { return failed("OpenSubdiv rejected the mesh topology"); }
    const auto &base = refiner->GetLevel(0);
    Bfr::RefinerSurfaceFactory<> factory{*refiner};
    std::vector<Edge> edges(static_cast<std::size_t>(base.GetNumEdges()));
    std::vector<int> interior(mesh.face_vertex_counts.size());
    if (!choose_rates(settings, topology, factory, base, edges, interior)) {
        return failed("could not evaluate the base faces or represent their tessellation rates");
    }
    // One global index per cage vertex and per shared edge sample. The two
    // orientations of an edge address the same sequence in reverse order.
    std::size_t count = mesh.positions.size();
    std::uint32_t max_rate = 0u;
    for (auto &edge : edges) {
        edge.start = count;
        count += static_cast<std::size_t>(edge.rate - 1);
        max_rate = std::max(max_rate, static_cast<unsigned>(edge.rate));
    }
    if (count >= unassigned) { return failed("boundary vertex index overflow"); }
    std::vector<Index> boundary(count, unassigned);
    Patches patches;
    FaceSamples face;
    const bool textured = !topology.texcoords.empty();
    const bool varying = settings.uv_domain == AdaptiveSubdivision::UV::varying;
    const bool fvar = settings.uv_domain == AdaptiveSubdivision::UV::face_varying;
    std::uint64_t differing = 0;
    for (int f = 0; f < base.GetNumFaces(); ++f) {
        const int inner = interior[static_cast<std::size_t>(f)];
        if (!inner) { continue; }
        if (!factory.InitVertexSurface(f, &patches.position)) {
            return failed("position patch evaluation failed");
        }
        patches.prepare(topology.vertices);
        const Surface *uv_surface = &patches.position;
        if (textured) {
            if (fvar || varying) {
                const bool valid = fvar ? factory.InitFaceVaryingSurface(f, &patches.uv, 0)
                                        : factory.InitVaryingSurface(f, &patches.uv);
                if (!valid) { return failed("texture coordinate patch evaluation failed"); }
                uv_surface = &patches.uv;
            }
            patches.values.resize(2u * static_cast<std::size_t>(uv_surface->GetNumPatchPoints()));
            uv_surface->PreparePatchPoints(topology.texcoords.data(), 2, patches.values.data(), 2);
        }
        const auto map = patches.position.GetParameterization();
        const int n = map.GetFaceSize();
        const auto face_edges = base.GetFaceEdges(f);
        const auto vertices = base.GetFaceVertices(f);
        face.rates.clear();
        for (int j = 0; j < n; ++j) {
            face.rates.push_back(edges[static_cast<std::size_t>(face_edges[j])].rate);
        }
        if (std::any_of(face.rates.begin(), face.rates.end(), [&](int r) { return r != inner; })) {
            ++differing;
        }
        face.rates.push_back(inner);
        Bfr::Tessellation tess{map, static_cast<int>(face.rates.size()), face.rates.data()};
        if (!tess.IsValid()) { return failed("invalid tessellation pattern"); }
        const auto ncoords = static_cast<std::size_t>(tess.GetNumCoords());
        const auto facets = static_cast<std::size_t>(tess.GetNumFacets());
        if (ncoords + out.positions.size() >= unassigned ||
            facets + out.face_vertex_counts.size() > INT_MAX) { return failed("triangle index overflow"); }
        face.coords.resize(2u * ncoords);
        face.facets.resize(3u * facets);
        if (tess.GetCoords(face.coords.data()) != tess.GetNumCoords() ||
            tess.GetFacets(face.facets.data()) != tess.GetNumFacets()) {
            return failed("incomplete tessellation pattern");
        }
        face.points.resize(ncoords);
        face.normals.resize(ncoords);
        if (textured) { face.uv.resize(ncoords); }
        // The boundary is emitted in face order, one vertex followed by
        // the interior samples of its outgoing edge.
        std::size_t index = 0u;
        const auto sample = [&](Index *shared) {
            const auto st = face.coords.data() + 2u * index;
            Point p, du, dv;
            patches.position.Evaluate(st, patches.points.data(), 3, p.data(), du.data(), dv.data());
            if (!shared || *shared == unassigned) {
                const auto id = static_cast<Index>(out.positions.size());
                out.positions.push_back(xyz(p));
                if (shared) { *shared = id; }
                face.points[index] = id;
            } else {
                face.points[index] = *shared;
            }
            auto normal = unit(cross(xyz(du), xyz(dv)));
            face.normals[index] = mesh.is_left_handed ? scaled(normal, -1.f) : normal;
            if (textured) {
                Coord uv;
                uv_surface->Evaluate(st, patches.values.data(), 2, uv.data());
                face.uv[index] = {uv[0], uv[1]};
            }
            ++index;
        };
        for (int j = 0; j < n; ++j) {
            const auto &edge = edges[static_cast<std::size_t>(face_edges[j])];
            const bool reversed = base.GetEdgeVertices(face_edges[j])[0] != vertices[j];
            if (index + static_cast<std::size_t>(edge.rate) > ncoords) {
                return failed("boundary sample count exceeds pattern");
            }
            sample(&boundary[static_cast<std::size_t>(vertices[j])]);
            for (int k = 1; k < edge.rate; ++k) {
                const int offset = (reversed ? edge.rate - k : k) - 1;
                sample(&boundary[edge.start + static_cast<std::size_t>(offset)]);
            }
        }
        if (index != static_cast<std::size_t>(tess.GetNumBoundaryCoords())) {
            return failed("inconsistent boundary rate");
        }
        while (index < ncoords) { sample(nullptr); }
        for (std::size_t i = 0; i < facets; ++i) {
            const auto *tri = face.facets.data() + i * 3u;
            std::size_t corners[3];
            for (int k = 0; k < 3; ++k) {
                corners[k] = static_cast<std::size_t>(tri[k]);
                if (corners[k] >= ncoords) { return failed("facet index out of bounds"); }
            }
            const auto a = out.positions[face.points[corners[0]]];
            const auto b = out.positions[face.points[corners[1]]];
            const auto c = out.positions[face.points[corners[2]]];
            const auto ng = unit(cross(diff(b, a), diff(c, a)));
            out.face_vertex_counts.push_back(3u);
            out.face_ptex_ids.push_back(mesh.face_ptex_ids[static_cast<std::size_t>(f)]);
            out.face_source_indices.push_back(static_cast<Index>(f));
            out.face_smooth.push_back(1u);
            for (const auto corner : corners) {
                out.face_vertex_indices.push_back(face.points[corner]);
                auto normal = face.normals[corner];
                if (dot(normal, normal) == 0.f) { normal = mesh.is_left_handed ? scaled(ng,-1.f) : ng; }
                out.corner_normals.push_back(normal);
                out.corner_parameters.push_back({face.coords[corner*2u], face.coords[corner*2u+1u]});
                if (textured) { out.corner_uvs.push_back(face.uv[corner]); }
            }
        }
    }
    ++stats.meshes;
    stats.faces += mesh.face_vertex_counts.size();
    stats.triangles += out.face_vertex_counts.size();
    stats.varying_rate_faces += differing;
    stats.max_edge_rate = std::max(stats.max_edge_rate, max_rate);
    return true;
}

} // namespace psycles::frontend_usd
