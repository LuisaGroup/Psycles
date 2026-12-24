#include "adaptive_subdivision.h"
#include "ptex_displacement.h"

#include <psycles/core/parallel.h>

#include <opensubdiv/bfr/refinerSurfaceFactory.h>
#include <opensubdiv/bfr/surface.h>
#include <opensubdiv/bfr/tessellation.h>
#include <opensubdiv/far/topologyDescriptor.h>
#include <opensubdiv/far/topologyRefinerFactory.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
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

// Object-space half-spaces of the full film gate, enlarged by the
// aperture, pixel filter, and the maximum object-space displacement.
// A failed bound can only keep a patch on the adaptive path.
struct CameraGate {
    struct Plane {
        std::array<double, 4> eq{};
        double margin{};

        bool misses(const Point &lo, const Point &hi) const {
            double support = eq[3], sum = std::abs(eq[3]);
            for (int k = 0; k != 3; ++k) {
                const double term = eq[k] * (eq[k] > 0. ? hi[k] : lo[k]);
                support += term;
                sum += std::abs(term);
            }
            return support + margin + 32. * std::numeric_limits<float>::epsilon() * sum < 0.;
        }
    };
    std::array<Plane, 5> planes{};

    CameraGate(const SubdivisionView &view, const Mat4f &world, float radius) {
        const auto &cam = view.world_to_camera.elements;
        const auto &obj = world.elements;
        // Pull each camera-space plane back through both transforms.
        // The norm of its linear part accounts for shear and nonuniform scale.
        auto plane = [&](int axis, int sign, double slope, double padding) {
            Plane p;
            double scale = 0.;
            for (int k = 0; k < 4; ++k) {
                const double coeff = sign * static_cast<double>(cam[4*k + axis]) -
                                     slope * cam[4*k + 2];
                for (int j = 0; j < 4; ++j) {
                    p.eq[j] += coeff * obj[4*j + k];
                    scale = std::max(scale, std::abs(coeff * obj[4*j + k]));
                }
            }
            p.margin = padding + radius * std::hypot(p.eq[0], p.eq[1], p.eq[2]) +
                       32. * std::numeric_limits<float>::epsilon() * scale;
            return p;
        };
        planes = {plane(0, 1, view.tan_x, view.lens_radius),
                  plane(0,-1, view.tan_x, view.lens_radius),
                  plane(1, 1, view.tan_y, view.lens_radius),
                  plane(1,-1, view.tan_y, view.lens_radius),
                  plane(2,-1, 0., 0.)};
    }

    bool overlaps(const Point &lo, const Point &hi) const {
        return std::none_of(planes.begin(), planes.end(),
                            [&](const Plane &p) { return p.misses(lo, hi); });
    }
};

struct PatchVisibility {
    std::vector<CameraGate> gates;
    std::vector<unsigned char> outside;

    PatchVisibility(const AdaptiveSubdivision &s, std::size_t count, float radius) {
        if (!s.outside_rate || !(s.view.tan_x > 0.f && s.view.tan_y > 0.f) ||
            !std::isfinite(radius)) { return; }
        gates.reserve(s.placements.size());
        for (const auto &world : s.placements) { gates.emplace_back(s.view, world, radius); }
        outside.resize(count);
    }
    bool enabled() const { return !gates.empty(); }

    // The four corners alone do not bound a Catmull-Clark limit surface.
    // Include every contributing control point, even on adjacent faces.
    std::span<const Mat4f> visible(const AdaptiveSubdivision &s, const Surface &surface,
                                    const std::vector<float> &vertices,
                                    std::vector<Mat4f> &scratch) const {
        if (!enabled()) { return s.placements; }
        Point lo, hi;
        surface.BoundControlPointsFromMesh(vertices.data(), 3, lo.data(), hi.data());
        if (gates.size() == 1u) {
            return gates[0].overlaps(lo, hi) ? s.placements : std::span<const Mat4f>{};
        }
        scratch.clear();
        for (std::size_t i = 0; i < gates.size(); ++i) {
            if (gates[i].overlaps(lo, hi)) { scratch.push_back(s.placements[i]); }
        }
        return scratch;
    }
};

// When neighboring faces see different subsets of a shared prototype's
// placements, both faces can raise the edge rate. Publish the maximum before
// generating any coordinates. No face owns the edge just because it came first.
void raise_edge(int &value, int wanted) {
    std::atomic_ref<int> shared{value};
    auto old = shared.load(std::memory_order_relaxed);
    while (old < wanted && !shared.compare_exchange_weak(old, wanted, std::memory_order_relaxed)) {}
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
    struct Coordinates {
        std::vector<float> values;
        std::vector<int> ids;
        AdaptiveSubdivision::UV domain;
        int channel{};
    };
    std::vector<Far::TopologyDescriptor::FVarChannel> channels;
    std::vector<Coordinates> textures;
    std::vector<int> pairs;
    std::vector<float> sharpness;
    std::vector<float> vertices;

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
        const auto count = in.additional_uvs.size() + (in.corner_uvs.empty() ? 0u : 1u);
        textures.reserve(count);
        channels.reserve(count);
        if (!in.corner_uvs.empty() &&
            !add_uv({in.corner_uvs, settings.uv_indices, settings.uv_domain}, ids, in.positions.size())) {
            return false;
        }
        for (const auto &uv : in.additional_uvs) {
            if (!add_uv(uv, ids, in.positions.size())) return false;
        }
        d.numFVarChannels = static_cast<int>(channels.size());
        d.fvarChannels = channels.data();
        return true;
    }

    bool add_uv(const SubdivisionUV &uv, std::span<const int> ids, std::size_t points) {
        auto &texture = textures.emplace_back();
        texture.domain = uv.domain;
        auto &texcoords = texture.values;
        auto &uv_ids = texture.ids;
        if (uv.corners.size() != ids.size()) { return false; }
        if (uv.domain != AdaptiveSubdivision::UV::face_varying) {
            texcoords.resize(points * 2u);
            for (std::size_t i = 0u; i < ids.size(); ++i) {
                const auto j = 2u * static_cast<std::size_t>(ids[i]);
                texcoords[j] = uv.corners[i].x;
                texcoords[j + 1u] = uv.corners[i].y;
            }
            return true;
        }
        // Preserve discontinuities by authored index, including distinct
        // indices with equal values. Do not weld face-varying seams by value.
        const auto indices = uv.indices;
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
                texcoords.push_back(uv.corners[i].x);
                texcoords.push_back(uv.corners[i].y);
            }
            uv_ids.push_back(id);
        }
        texture.channel = static_cast<int>(channels.size());
        auto &uv_channel = channels.emplace_back();
        uv_channel.numValues = static_cast<int>(texcoords.size() / 2u);
        uv_channel.valueIndices = uv_ids.data();
        return true;
    }
};

struct Edge {
    int rate{1};
    int owner{-1};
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

bool measure_faces(const AdaptiveSubdivision &all, PatchVisibility &visibility,
                   const Topology &topology,
                   Bfr::RefinerSurfaceFactory<> &factory, const Far::TopologyLevel &base,
                   std::vector<Edge> &edges, std::vector<int> &interior,
                   int first, int end, bool preassigned) {
    Patches patches;
    AdaptiveSubdivision settings = all;
    std::vector<Mat4f> visible;
    std::vector<Vec3f> corners;
    for (int f = first; f < end; ++f) {
        if (base.IsFaceHole(f)) { continue; }
        if (!factory.InitVertexSurface(f, &patches.position)) { return false; }
        const auto map = patches.position.GetParameterization();
        const int n = map.GetFaceSize();
        const auto face_edges = base.GetFaceEdges(f);
        settings.placements = visibility.visible(all, patches.position, topology.vertices, visible);
        const int baseline = settings.placements.size() < all.placements.size() ? all.outside_rate : 1;
        if (settings.placements.empty()) {
            visibility.outside[static_cast<std::size_t>(f)] = 1u;
            interior[static_cast<std::size_t>(f)] = std::max(n > 4 ? 2 : 1, baseline);
            for (int j = 0; j < n; ++j) {
                raise_edge(edges[static_cast<std::size_t>(face_edges[j])].rate, baseline);
            }
            continue;
        }
        patches.prepare(topology.vertices);
        Coord uv;
        map.GetCenterCoord(uv.data());
        const Vec3f center = patches.evaluate(uv);
        corners.resize(static_cast<std::size_t>(n));
        for (int j = 0; j < n; ++j) {
            map.GetVertexCoord(j, uv.data());
            corners[static_cast<std::size_t>(j)] = patches.evaluate(uv);
        }
        float inner = 0.f;
        for (int j = 0; j < n; ++j) {
            const auto a = corners[static_cast<std::size_t>(j)];
            const auto b = corners[static_cast<std::size_t>((j+1) % n)];
            auto &edge = edges[static_cast<std::size_t>(face_edges[j])];
            if (visibility.enabled()) {
                const int wanted = edge_rate(settings, patches, map, j, a, b);
                if (!wanted) { return false; }
                raise_edge(edge.rate, std::max(wanted, baseline));
            } else if (preassigned ? (edge.owner == f && edge.rate == 0) : edge.owner < 0) {
                if (!preassigned) { edge.owner = f; }
                edge.rate = edge_rate(settings, patches, map, j, a, b);
                if (!edge.rate) { return false; }
            }
            const auto c = corners[static_cast<std::size_t>((j+2) % n)];
            const auto normal = unit(cross(diff(b, a), diff(c, a)));
            const auto height = dot(diff(center, a), normal);
            inner = std::max(inner, projected_error(settings, center, scaled(normal, height)));
        }
        const auto wanted = rate(inner, settings.pixel_error);
        if (!wanted) { return false; }
        // A triangular Catmull-Clark patch can use just its three
        // limit corners if all three boundary chords and the interior
        // meet the target. Bfr's general QPoly pattern otherwise inserts
        // a center fan even for very small triangles.
        interior[static_cast<std::size_t>(f)] = std::max({n > 4 ? 2 : 1, baseline, wanted});
    }
    return true;
}

bool choose_rates(const AdaptiveSubdivision &settings, PatchVisibility &visibility,
                  const Topology &topology,
                  const Far::TopologyRefiner &refiner, Bfr::RefinerSurfaceFactory<> &factory,
                  std::vector<Edge> &edges, std::vector<int> &interior) {
    const auto &base = refiner.GetLevel(0);
    const int total = base.GetNumFaces();
    constexpr int grain = 4096;
    constexpr int max_ranges = 32;
    if (!settings.parallel_faces || total < grain * 2) {
        return measure_faces(settings, visibility, topology, factory, base, edges, interior, 0, total, false);
    }

    // The first non-hole face in authored order chooses the edge's rate,
    // including its direction and parameterization. No adjacent face reads
    // that rate until all workers join. Hole-only edges keep rate one.
    for (int f = 0; !visibility.enabled() && f < total; ++f) {
        if (base.IsFaceHole(f)) { continue; }
        const auto ids = base.GetFaceEdges(f);
        for (int j = 0; j < ids.size(); ++j) {
            auto &edge = edges[static_cast<std::size_t>(ids[j])];
            if (edge.owner < 0) {
                edge.owner = f;
                edge.rate = 0;
            }
        }
    }
    const int ranges = std::min(max_ranges, total / grain);
    std::array<bool, max_ranges> valid{};
    try {
        psycles::parallel_for(static_cast<std::size_t>(ranges), [&](std::size_t i) {
            // The default Bfr surface cache is mutable. Share just the refiner.
            Bfr::RefinerSurfaceFactory<> local{refiner};
            const auto offset = [=](std::size_t r) {
                return static_cast<int>(static_cast<std::uint64_t>(total) * r / static_cast<unsigned>(ranges));
            };
            valid[i] = measure_faces(settings, visibility, topology, local, base, edges, interior,
                                     offset(i), offset(i + 1u), true);
        });
    } catch (const std::bad_alloc &) {
        std::fill(edges.begin(), edges.end(), Edge{});
        return measure_faces(settings, visibility, topology, factory, base, edges, interior, 0, total, false);
    }
    return std::all_of(valid.begin(), valid.begin() + ranges, [](bool ok) { return ok; });
}

struct FaceSamples {
    std::vector<int> rates;
    std::vector<float> coords;
    std::vector<int> facets;
    std::vector<Vec3f> normals;
    std::vector<Vec2f> uv;
    std::vector<Index> points;
    std::vector<Vec3f> positions;
    std::size_t boundary_count{};
    bool different{};
    bool defer{};
    const char *error{};
};

#ifdef PSYCLES_HAS_PTEX
// An edge belongs to all of its incident faces. Increase each edge's rate
// in a deterministic pass, after measuring the undisplaced limit patches.
bool refine_displaced_faces(const CatmullClarkInput &mesh, const AdaptiveSubdivision &all,
                            const PatchVisibility &visibility,
                            const Topology &topology, const Far::TopologyLevel &base,
                            Bfr::RefinerSurfaceFactory<> &factory, PtexDisplacementSampler &sampler,
                            std::vector<Edge> &edges, std::vector<int> &interior) {
    const int floor = std::max(all.minimum_rate, 1 << std::clamp(mesh.subdiv_level, 0, 4));
    AdaptiveSubdivision settings = all;
    std::vector<Mat4f> visible;
    Patches patches;
    for (int f = 0; f < base.GetNumFaces(); ++f) {
        if (base.IsFaceHole(f)) { continue; }
        const auto face = static_cast<std::size_t>(f);
        const auto ids = base.GetFaceEdges(f);
        if (visibility.enabled() && visibility.outside[face]) { continue; }
        if (ids.size() != 4 || !factory.InitVertexSurface(f, &patches.position)) { return false; }
        settings.placements = visibility.visible(all, patches.position, topology.vertices, visible);
        patches.prepare(topology.vertices);
        const auto map = patches.position.GetParameterization();
        Coord st;
        std::array<Vec3f,4> p;
        for (int j = 0; j != 4; ++j) {
            map.GetVertexCoord(j, st.data());
            p[j] = patches.evaluate(st);
        }
        map.GetCenterCoord(st.data());
        const Vec3f center = patches.evaluate(st);
        // A projected edge spans at most a few pixels in a detailed
        // displacement field. Relative density follows the same inverse
        // square root of the error tolerance as the limit-surface test.
        const float target = std::sqrt(8.f * settings.pixel_error);
        std::array<float,4> spans{};
        float maximum = 0.f;
        for (int j = 0; j != 4; ++j) {
            const auto a = p[j], b = p[(j+1)%4];
            const auto chord = diff(b,a);
            const auto mid = diff(a, scaled(chord,-.5f));
            spans[j] = projected_error(settings, mid, chord);
            maximum = std::max(maximum, spans[j]);
        }
        float density = 0.f;
        int resolution = 1;
        if (maximum > target * floor) {
            float height_range = 0.f;
            if (!sampler.footprint(mesh.face_ptex_ids[face], resolution, height_range)) { return false; }
            // Bound the screen-space height under every object transform.
            // A zero range still retains the curvature and base grid.
            const auto n = unit(cross(diff(p[2],p[0]),diff(p[3],p[1])));
            const float amplitude = projected_error(settings, center, scaled(n, height_range));
            density = std::sqrt(std::min(amplitude, 1.f)) / target;
        }
        interior[face] = std::max(floor, interior[face]);
        for (int j = 0; j != 4; ++j) {
            const float needed = std::min(static_cast<float>(resolution), std::ceil(spans[j] * density));
            if (!std::isfinite(needed) || needed > std::sqrt(static_cast<float>(INT_MAX / 6))) {
                return false;
            }
            auto &edge = edges[static_cast<std::size_t>(ids[j])];
            edge.rate = std::max({floor, edge.rate, static_cast<int>(needed)});
        }
    }
    return true;
}

// Tessellation coordinates are per face. Each incident face contributes
// once per shared point, independently of its triangulation and valence.
struct DisplacedLimit {
    struct Sample {
        Vec3f normal{};
        float height{};
        Index count{};
    };
    std::vector<Sample> samples;

    static Vec3f add(Vec3f a, Vec3f b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }

    bool accumulate(PtexDisplacementSampler &sampler, Index id, bool transpose,
                    const FaceSamples &face, std::size_t size) {
        samples.resize(size);
        for (std::size_t i = 0; i < face.points.size(); ++i) {
            float u = face.coords[2*i], v = face.coords[2*i + 1];
            if (transpose) { std::swap(u, v); }
            float height;
            if (!sampler.evaluate(id,u,v,height)) { return false; }
            auto &s = samples[face.points[i]];
            s.normal = add(s.normal,face.normals[i]);
            s.height += height;
            ++s.count;
        }
        return true;
    }

    void apply(CatmullClarkOutput &out) {
        const auto n = out.positions.size();
        std::vector<Vec3f> moved(n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto &s = samples[i];
            const auto height = s.count ? s.height / static_cast<float>(s.count) : 0.f;
            moved[i] = add(out.positions[i], scaled(unit(s.normal), height));
        }
        std::vector<Sample>{}.swap(samples);
        // Transport the exact one-sided limit normals through the change
        // of the local tangent plane. A shared position can have a crease.
        std::vector<Vec3f> before(n), after(n);
        const auto &indices = out.face_vertex_indices;
        for (std::size_t c = 0; c < indices.size(); c += 3) {
            const auto a = indices[c], b = indices[c+1], d = indices[c+2];
            const auto area = [&](const auto &p) {
                return cross(diff(p[b],p[a]), diff(p[d],p[a]));
            };
            const auto u = area(out.positions), v = area(moved);
            for (auto id : {a,b,d}) {
                before[id] = add(before[id],u);
                after[id] = add(after[id],v);
            }
        }
        out.positions.swap(moved);
        for (std::size_t i = 0; i < n; ++i) {
            before[i] = unit(before[i]);
            after[i] = unit(after[i]);
        }
        for (std::size_t c = 0; c < indices.size(); ++c) {
            auto &normal = out.corner_normals[c];
            const auto a = before[indices[c]], b = after[indices[c]];
            if (dot(a,a) == 0.f || dot(b,b) == 0.f) { continue; }
            const float cosine = dot(a,b);
            const auto axis = cross(a,b);
            if (cosine < -0.99999f) {
                normal = scaled(b, dot(normal,a) < 0.f ? -1.f : 1.f);
            } else if (dot(axis,axis) > 0.f) {
                const auto t = cross(axis,normal);
                normal = unit(add(add(normal,t),scaled(cross(axis,t),1.f/(1.f+cosine))));
            }
        }
    }
};
#endif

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
        !(settings.view.near_clip > 0.f)) {
        return failed("invalid view");
    }
#ifndef PSYCLES_HAS_PTEX
    if (mesh.displacement.enabled) { return failed("Ptex displacement requires Ptex support"); }
#endif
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
    float displacement_radius = 0.f;
#ifdef PSYCLES_HAS_PTEX
    PtexDisplacementSampler sampler{mesh.displacement};
    DisplacedLimit displacement;
    if (mesh.displacement.enabled) {
        if (!sampler.open(mesh.ptex_cache)) { return failed("could not open Ptex displacement"); }
        displacement_radius = sampler.maximum_offset();
    }
#endif
    PatchVisibility visibility{settings, interior.size(), displacement_radius};
    if (!choose_rates(settings, visibility, topology, *refiner, factory, edges, interior)) {
        return failed("could not evaluate the base faces or represent their tessellation rates");
    }
    if (settings.minimum_rate > 1) {
        for (auto &edge : edges) { edge.rate = std::max(edge.rate, settings.minimum_rate); }
        for (auto &rate : interior) { rate = std::max(rate, settings.minimum_rate); }
    }
#ifdef PSYCLES_HAS_PTEX
    if (mesh.displacement.enabled) {
        if (!refine_displaced_faces(mesh, settings, visibility, topology, base, factory, sampler, edges, interior)) {
            return failed("could not determine Ptex displacement sampling rates");
        }
    }
#endif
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
    const bool has_default = !mesh.corner_uvs.empty();
    out.additional_uvs.resize(mesh.additional_uvs.size());
    std::uint64_t differing = 0;
    using SurfaceFactory = Bfr::RefinerSurfaceFactory<>;
    const auto evaluate = [&](int f, SurfaceFactory &surfaces, Patches &patches,
                              FaceSamples &face, bool buffered) -> const char * {
        int inner = interior[static_cast<std::size_t>(f)];
        if (!surfaces.InitVertexSurface(f, &patches.position)) {
            return "position patch evaluation failed";
        }
        patches.prepare(topology.vertices);
        const auto map = patches.position.GetParameterization();
        const int n = map.GetFaceSize();
        const auto face_edges = base.GetFaceEdges(f);
        face.rates.clear();
        // Two independent inner rates avoid oversampling narrow quads.
        const bool separate = mesh.displacement.enabled && n == 4;
        int u = inner, v = inner;
        for (int j = 0; j < n; ++j) {
            const int boundary_rate = edges[static_cast<std::size_t>(face_edges[j])].rate;
            face.rates.push_back(boundary_rate);
            auto &axis = separate && (j & 1) ? v : u;
            axis = std::max(axis, boundary_rate);
        }
        face.different = std::any_of(face.rates.begin(), face.rates.end(), [&](int r) { return r != u; });
        face.rates.push_back(u);
        if (separate) { face.rates.push_back(v); }
        Bfr::Tessellation tess{map, static_cast<int>(face.rates.size()), face.rates.data()};
        if (!tess.IsValid()) { return "invalid tessellation pattern"; }
        const bool single_triangle = n == 3 && u == 1;
        const auto ncoords = single_triangle ? 3u : static_cast<std::size_t>(tess.GetNumCoords());
        const auto facets = single_triangle ? 1u : static_cast<std::size_t>(tess.GetNumFacets());
        // Bound the extra per-face scratch, including for extreme rates.
        // Oversize faces take the unbounded serial route at publication.
        face.defer = buffered && (ncoords > 64u || facets > 128u);
        if (face.defer) { return nullptr; }
        if (ncoords >= unassigned - out.positions.size() ||
            facets > INT_MAX - out.face_vertex_counts.size()) { return "triangle index overflow"; }
        face.coords.resize(2u * ncoords);
        face.facets.resize(3u * facets);
        if (single_triangle) {
            for (int j = 0; j < 3; ++j) {
                map.GetVertexCoord(j, face.coords.data() + 2 * j);
                face.facets[j] = j;
            }
            face.boundary_count = 3u;
        } else {
            if (tess.GetCoords(face.coords.data()) != tess.GetNumCoords() ||
                tess.GetFacets(face.facets.data()) != tess.GetNumFacets()) {
                return "incomplete tessellation pattern";
            }
            face.boundary_count = static_cast<std::size_t>(tess.GetNumBoundaryCoords());
        }
        face.positions.resize(ncoords);
        face.normals.resize(ncoords);
        for (std::size_t index = 0; index < ncoords; ++index) {
            const auto st = face.coords.data() + 2u * index;
            Point p, du, dv;
            patches.position.Evaluate(st, patches.points.data(), 3, p.data(), du.data(), dv.data());
            face.positions[index] = xyz(p);
            auto normal = unit(cross(xyz(du), xyz(dv)));
            face.normals[index] = mesh.is_left_handed ? scaled(normal, -1.f) : normal;
        }

        // Evaluate every UV set at these same surface parameters. Each
        // channel has independent seams, but positions, rates and Ptex
        // displacement are computed once for the entire mesh.
        face.uv.resize(ncoords * topology.textures.size());
        for (std::size_t i = 0; i < topology.textures.size(); ++i) {
            const auto &texture = topology.textures[i];
            const Surface *surface = &patches.position;
            if (texture.domain != AdaptiveSubdivision::UV::vertex) {
                const bool valid = texture.domain == AdaptiveSubdivision::UV::face_varying
                    ? surfaces.InitFaceVaryingSurface(f, &patches.uv, texture.channel)
                    : surfaces.InitVaryingSurface(f, &patches.uv);
                if (!valid) return "texture coordinate patch evaluation failed";
                surface = &patches.uv;
            }
            patches.values.resize(2u * static_cast<std::size_t>(surface->GetNumPatchPoints()));
            surface->PreparePatchPoints(texture.values.data(), 2, patches.values.data(), 2);
            for (std::size_t index = 0; index < ncoords; ++index) {
                Coord uv;
                surface->Evaluate(face.coords.data() + 2u * index, patches.values.data(), 2, uv.data());
                face.uv[i * ncoords + index] = {uv[0], uv[1]};
            }
        }
        return nullptr;
    };

    // Consume in face order so the same side of each seam supplies the
    // position, while the two corner normals and UVs remain independent.
    const auto append = [&](int f, FaceSamples &face) {
        const auto face_edges = base.GetFaceEdges(f);
        const auto vertices = base.GetFaceVertices(f);
        const int n = face_edges.size();
        const auto ncoords = face.positions.size();
        const auto facets = face.facets.size() / 3u;
        if (ncoords + out.positions.size() >= unassigned ||
            facets + out.face_vertex_counts.size() > INT_MAX) { return failed("triangle index overflow"); }
        differing += face.different;
        face.points.resize(ncoords);
        // The boundary is emitted in face order, one vertex followed by
        // the interior samples of its outgoing edge.
        std::size_t index = 0u;
        const auto sample = [&](Index *shared) {
            if (!shared || *shared == unassigned) {
                const auto id = static_cast<Index>(out.positions.size());
                out.positions.push_back(face.positions[index]);
                if (shared) { *shared = id; }
                face.points[index] = id;
            } else {
                face.points[index] = *shared;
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
        if (index != face.boundary_count) {
            return failed("inconsistent boundary rate");
        }
        while (index < ncoords) { sample(nullptr); }
#ifdef PSYCLES_HAS_PTEX
        if (mesh.displacement.enabled &&
            !displacement.accumulate(sampler, mesh.face_ptex_ids[static_cast<std::size_t>(f)],
                                     mesh.transpose_ptex_uvs, face, out.positions.size())) {
            return failed("invalid displacement sample or Ptex face address");
        }
#endif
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
                if (has_default) out.corner_uvs.push_back(face.uv[corner]);
                for (std::size_t i = 0; i < out.additional_uvs.size(); ++i) {
                    out.additional_uvs[i].push_back(face.uv[(i + has_default) * face.positions.size() + corner]);
                }
            }
        }
        return true;
    };

    Patches patches;
    FaceSamples serial;
    const auto single = [&](int f) {
        if (const auto *message = evaluate(f, factory, patches, serial, false)) { return failed(message); }
        return append(f, serial);
    };
    // Bound peak staging independently of mesh size. A single face can
    // exceed the staging allowance but is never split or approximated.
    constexpr int window = 4096;
    const int total = base.GetNumFaces();
    int first = 0;
    if (settings.parallel_faces && total >= 2 * window) {
        constexpr int grains = 16;
        std::array<std::unique_ptr<SurfaceFactory>, grains> caches;
        std::array<Patches, grains> work;
        std::vector<FaceSamples> results;
        while (total - first >= window) {
            try {
                results.resize(window);
                psycles::parallel_for(grains, [&](std::size_t block) {
                    auto &cache = caches[block];
                    if (!cache) { cache = std::make_unique<SurfaceFactory>(*refiner); }
                    constexpr int stride = window / grains;
                    const int start = static_cast<int>(block) * stride;
                    for (int i = start; i < start + stride; ++i) {
                        const int f = first + i;
                        if (!interior[static_cast<std::size_t>(f)]) { continue; }
                        auto &face = results[static_cast<std::size_t>(i)];
                        face.error = evaluate(f, *cache, work[block], face, true);
                    }
                });
            } catch (const std::bad_alloc &) {
                // Nothing from this window has been published.
                break;
            }
            for (int i = 0; i < window; ++i) {
                const int f = first + i;
                if (!interior[static_cast<std::size_t>(f)]) { continue; }
                auto &face = results[static_cast<std::size_t>(i)];
                if (face.error) { return failed(face.error); }
                if (!(face.defer ? single(f) : append(f, face))) { return false; }
            }
            first += window;
        }
    }
    for (int f = first; f < total; ++f) {
        if (interior[static_cast<std::size_t>(f)] && !single(f)) { return false; }
    }
#ifdef PSYCLES_HAS_PTEX
    if (mesh.displacement.enabled) { displacement.apply(out); }
#endif
    ++stats.meshes;
    stats.faces += mesh.face_vertex_counts.size();
    stats.triangles += out.face_vertex_counts.size();
    stats.varying_rate_faces += differing;
    stats.outside_faces += std::count(visibility.outside.begin(), visibility.outside.end(), 1u);
    stats.max_edge_rate = std::max(stats.max_edge_rate, max_rate);
    return true;
}

} // namespace psycles::frontend_usd
