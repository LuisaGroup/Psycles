#if defined(_MSC_VER) && !defined(_USE_MATH_DEFINES)
#define _USE_MATH_DEFINES
#endif
#include "sms_subdivision.h"

#include <bit>
#include <climits>
#include <memory>
#include <cmath>
#include <unordered_map>
#include <stdexcept>

#ifdef PSYCLES_SMS_WITH_OPENSUBDIV
#include <opensubdiv/far/primvarRefiner.h>
#include <opensubdiv/far/topologyDescriptor.h>
#include <opensubdiv/far/topologyRefinerFactory.h>
#endif

namespace psycles::frontend_sms::detail {
#ifdef PSYCLES_SMS_WITH_OPENSUBDIV
namespace {
namespace Far = OpenSubdiv::Far;
namespace Sdc = OpenSubdiv::Sdc;

// OpenSubdiv writes through Clear/AddWithWeight and also reads face
// points back from the destination. A view avoids a second complete copy of
// the final primvar and does not alias vector storage as another type.
template<typename T>
struct PrimvarOutput {
    struct Element {
        T &value;
        void Clear() noexcept { value = {}; }
        void AddWithWeight(const T &source, float weight) noexcept {
            using Components = std::array<float, sizeof(T) / sizeof(float)>;
            auto dst = std::bit_cast<Components>(value);
            const auto src = std::bit_cast<Components>(source);
            for (std::size_t i = 0; i < dst.size(); ++i) { dst[i] += src[i] * weight; }
            value = std::bit_cast<T>(dst);
        }
        void AddWithWeight(Element source, float weight) noexcept {
            AddWithWeight(source.value, weight);
        }
    };
    T *data;
    Element operator[](int i) const noexcept { return {data[i]}; }
};

template<typename T>
void interpolate(const Far::TopologyRefiner &refiner, std::vector<T> &values, bool face_varying) {
    const auto count = [&](int level) {
        const auto &topology = refiner.GetLevel(level);
        return static_cast<std::size_t>(face_varying ? topology.GetNumFVarValues(0) :
                                                       topology.GetNumVertices());
    };
    if (values.size() != count(0)) { throw std::runtime_error{"invalid SMS subdivision attribute size"}; }
    Far::PrimvarRefiner evaluator{refiner};
    for (int i = 1; i <= refiner.GetMaxLevel(); ++i) {
        std::vector<T> result(count(i));
        PrimvarOutput<T> dst{result.data()};
        if (face_varying) { evaluator.InterpolateFaceVarying(i, values, dst, 0); }
        else { evaluator.Interpolate(i, values, dst); }
        values = std::move(result);
    }
}

} // namespace
#endif

RefinedQuads refine_mesh(contract::TriangleMeshDesc &mesh, SubdivisionCage cage) {
#ifndef PSYCLES_SMS_WITH_OPENSUBDIV
    (void)cage;
    throw std::runtime_error{"SMS subdivision requires OpenSubdiv or explicit control mode for " + mesh.name};
#else
    using Descriptor = Far::TopologyDescriptor;
    const auto fail = [&](const char *message) {
        throw std::runtime_error{std::string{message} + " " + mesh.name};
    };
    if (cage.scheme != 1u && cage.scheme != 2u) { fail("unsupported SMS subdivision scheme"); }
    if (!cage.level || cage.level > 15u || mesh.positions.size() > INT_MAX ||
        cage.coordinates.size() > INT_MAX ||
        cage.indices.size() > (std::size_t{INT_MAX} >> (2u * cage.level))) {
        fail("SMS topology exceeds uniform refinement index range");
    }
    Sdc::Options rules;
    rules.SetVtxBoundaryInterpolation(Sdc::Options::VTX_BOUNDARY_EDGE_AND_CORNER);
    rules.SetCreasingMethod(Sdc::Options::CREASE_CHAIKIN);
    rules.SetFVarLinearInterpolation(
        !cage.smooth ? Sdc::Options::FVAR_LINEAR_NONE :
        !cage.preserve_edge ? Sdc::Options::FVAR_LINEAR_ALL :
        cage.preserve_corner ? Sdc::Options::FVAR_LINEAR_BOUNDARIES :
                               Sdc::Options::FVAR_LINEAR_CORNERS_ONLY);
    const auto scheme = cage.scheme == 1u ? Sdc::SCHEME_CATMARK : Sdc::SCHEME_BILINEAR;
    std::vector<int> degrees(cage.degrees.begin(), cage.degrees.end());
    std::vector<int> indices(cage.indices.begin(), cage.indices.end());
    Descriptor desc;
    desc.numVertices = static_cast<int>(mesh.positions.size());
    desc.numFaces = static_cast<int>(degrees.size());
    desc.numVertsPerFace = degrees.data();
    desc.vertIndicesPerFace = indices.data();
    desc.isLeftHanded = false;
    const bool fvar = !cage.corner_values.empty();
    Descriptor::FVarChannel uv;
    if (fvar) {
        if (cage.corner_values.size() != indices.size()) { fail("SMS corner count mismatch"); }
        uv.numValues = static_cast<int>(cage.coordinates.size());
        uv.valueIndices = cage.corner_values.data();
        desc.numFVarChannels = 1;
        desc.fvarChannels = &uv;
    }
    using Factory = Far::TopologyRefinerFactory<Descriptor>;
    std::unique_ptr<Far::TopologyRefiner> refiner{Factory::Create(desc, Factory::Options{scheme, rules})};
    if (!refiner) { fail("OpenSubdiv rejected SMS control mesh"); }
    Far::TopologyRefiner::UniformOptions uniform(static_cast<int>(cage.level));
    uniform.fullTopologyInLastLevel = false;
    refiner->RefineUniform(uniform);
    if (refiner->GetMaxLevel() != static_cast<int>(cage.level)) { fail("incomplete SMS refinement"); }
    interpolate(*refiner, mesh.positions, false);
    for (auto &[_, attr] : mesh.float_attributes) { interpolate(*refiner, attr.values, false); }
    if (!cage.coordinates.empty()) { interpolate(*refiner, cage.coordinates, fvar); }
    const auto &last = refiner->GetLevel(refiner->GetMaxLevel());
    const auto faces = static_cast<std::size_t>(last.GetNumFaces());
    if (faces != (cage.indices.size() << (2u * (cage.level - 1u)))) { fail("SMS child count mismatch"); }
    RefinedQuads result;
    result.coordinates = std::move(cage.coordinates);
    result.faces.resize(faces);
    if (fvar) { result.uv_faces.resize(faces); }
    const auto quad = [&](auto corners, std::size_t limit) {
        if (corners.size() != 4) { fail("unexpected SMS refined face size"); }
        std::array<std::uint32_t, 4> out;
        for (int i = 0; i < 4; ++i) {
            auto k = static_cast<std::uint32_t>(corners[i]);
            if (k >= limit) { fail("invalid SMS refined vertex"); }
            out[i] = k;
        }
        return out;
    };
    for (int i = 0; i < last.GetNumFaces(); ++i) {
        const auto face = static_cast<std::size_t>(i);
        result.faces[face] = quad(last.GetFaceVertices(i), mesh.positions.size());
        if (fvar) { result.uv_faces[face] = quad(last.GetFaceFVarValues(i, 0), result.coordinates.size()); }
    }
    return result;
#endif
}
namespace {

using contract::RefinedQuadMesh;
using Quad = std::array<std::uint32_t, 4>;

Vec3f sub(Vec3f a, Vec3f b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3f mul(Vec3f a, float f) { return {a.x * f, a.y * f, a.z * f}; }
void add(Vec3f &a, Vec3f b) { a.x += b.x; a.y += b.y; a.z += b.z; }
Vec3f cross(Vec3f a, Vec3f b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
float length(Vec3f a) { return std::sqrt(a.x*a.x + a.y*a.y + a.z*a.z); }
Vec3f normalized(Vec3f v, Vec3f fallback, float threshold) {
    const float l = length(v);
    return l > threshold && std::isfinite(l) ? mul(v, 1.f/l) : fallback;
}

// Accumulate frames before expanding UV seams. SMS uses area-weighted unit
// tangents from triangle UV gradients, not angle-weighted corner frames.
void add_frame(RefinedQuadMesh &mesh, const std::vector<Vec2f> &uv, const Quad &q, const Quad &st,
               unsigned b, unsigned c) {
    const auto &pa = mesh.positions[q[0]], &pb = mesh.positions[q[b]], &pc = mesh.positions[q[c]];
    const Vec3f n = cross(sub(pb, pa), sub(pc, pa));
    const float area = length(n) * .5f;
    if (!(area > 0.f)) { return; }
    for (auto v : {q[0], q[b], q[c]}) { add(mesh.normals[v], n); }
    if (area < 1.e-20f) { return; }
    const auto a0 = uv[st[0]], a1 = uv[st[b]], a2 = uv[st[c]];
    const auto u0 = (a0.x - a2.x) * 10.f, v0 = (a0.y - a2.y) * 10.f;
    const auto u1 = (a1.x - a2.x) * 10.f, v1 = (a1.y - a2.y) * 10.f;
    const auto det = u0 * v1 - v0 * u1;
    Vec3f t;
    if (det != 0.f && std::isfinite(1.f / det)) {
        t = mul(sub(mul(sub(pa, pc), v1), mul(sub(pb, pc), v0)), 1.f / det);
    } else {
        const auto auxiliary = std::abs(n.x) > std::abs(n.z)
            ? Vec3f{-n.y, n.x, 0.f} : Vec3f{0.f, -n.z, n.y};
        t = cross(normalized(auxiliary, {1.f, 0.f, 0.f}, 1.e-8f), n);
    }
    t = mul(normalized(t, {1.f, 0.f, 0.f}, 1.e-8f), area);
    for (auto v : {q[0], q[b], q[c]}) { add(mesh.tangents[v], t); }
}

class UniformQuads final : public contract::QuadRefinement {
    std::vector<std::uint32_t> _degrees, _indices;
    SubdivisionCage _cage;
    bool _flip;
    std::string _label;
public:
    UniformQuads(SubdivisionCage cage, bool flip, std::string label)
        : _degrees(cage.degrees.begin(), cage.degrees.end()),
          _indices(cage.indices.begin(), cage.indices.end()),
          _cage{std::move(cage)}, _flip{flip}, _label{std::move(label)} {
        _cage.degrees = _degrees;
        _cage.indices = _indices;
    }

    std::uint64_t quad_count() const noexcept override {
        return std::uint64_t{_indices.size()} << (2u * (_cage.level - 1u));
    }

    std::uint64_t parallel_working_bytes(std::uint64_t points) const noexcept override {
        // Budget for topology and primvars, face-varying indices, welded frames,
        // seam expansion and spatial ordering. Include isolated cage points
        // separately since they need not contribute any quads.
        constexpr std::uint64_t per_face = 384u, per_point = 96u, overhead = 64u << 10u;
        if (points > (UINT64_MAX - overhead) / per_point) { return 0u; }
        const auto base = overhead + per_point * points;
        const auto faces = quad_count();
        if (faces > (UINT64_MAX - base) / per_face) { return 0u; }
        return base + per_face * faces;
    }

    RefinedQuadMesh evaluate(std::span<const Vec3f> points) const override {
        contract::TriangleMeshDesc mesh;
        mesh.name = _label;
        mesh.positions.assign(points.begin(), points.end());
        auto result = refine_mesh(mesh, _cage);
        const auto count = mesh.positions.size();
        RefinedQuadMesh out;
        out.positions = std::move(mesh.positions);
        out.quads = std::move(result.faces);
        out.tangents.resize(count);
        out.normals.resize(count);
        const bool fvar = !result.uv_faces.empty();
        for (std::size_t i = 0; i < out.quads.size(); ++i) {
            auto &q = out.quads[i];
            if (_flip) {
                std::swap(q[1], q[3]);
                if (fvar) { std::swap(result.uv_faces[i][1], result.uv_faces[i][3]); }
            }
            const auto &st = fvar ? result.uv_faces[i] : q;
            add_frame(out, result.coordinates, q, st, 1, 2);
            add_frame(out, result.coordinates, q, st, 2, 3);
        }
        for (std::size_t i = 0; i < count; ++i) {
            out.normals[i] = normalized(out.normals[i], {}, 0.f);
            out.tangents[i] = normalized(out.tangents[i], {1.f, 0.f, 0.f}, 1.e-8f);
        }
        if (!fvar) {
            out.uv = std::move(result.coordinates);
            return out;
        }
        // Keep a direct mapping for ordinary vertices. A secondary lookup is
        // needed only when one topological vertex has several UVs.
        std::vector<std::uint32_t> first(count, UINT32_MAX);
        std::unordered_map<std::uint64_t, std::uint32_t> split;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> extra;
        for (std::size_t i = 0; i < out.quads.size(); ++i) {
            for (unsigned j = 0; j < 4; ++j) {
                auto &v = out.quads[i][j];
                const auto uv = result.uv_faces[i][j];
                if (first[v] == UINT32_MAX) { first[v] = uv; }
                if (first[v] == uv || result.coordinates[first[v]] == result.coordinates[uv]) { continue; }
                const auto key = (std::uint64_t{v} << 32u) | uv;
                const auto [it, inserted] = split.try_emplace(key, static_cast<std::uint32_t>(count + extra.size()));
                if (inserted) { extra.emplace_back(v, uv); }
                v = it->second;
            }
        }
        std::vector<Quad>{}.swap(result.uv_faces);
        out.uv.resize(count + extra.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (first[i] != UINT32_MAX) { out.uv[i] = result.coordinates[first[i]]; }
        }
        if (!extra.empty()) {
            out.positions.resize(out.uv.size());
            out.normals.resize(out.uv.size());
            out.tangents.resize(out.uv.size());
            auto dst = count;
            for (auto [v, st] : extra) {
                out.positions[dst] = out.positions[v];
                out.normals[dst] = out.normals[v];
                out.tangents[dst] = out.tangents[v];
                out.uv[dst++] = result.coordinates[st];
            }
        }
        return out;
    }
};

} // namespace

std::shared_ptr<const contract::QuadRefinement>
defer_quads(SubdivisionCage cage, bool left_handed, std::string name) {
    return std::make_shared<UniformQuads>(std::move(cage), left_handed, std::move(name));
}

} // namespace psycles::frontend_sms::detail
