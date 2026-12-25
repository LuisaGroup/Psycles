#include "import.h"
#include "subdivision.h"

#include <algorithm>
#include <cstring>
#include <numeric>

namespace psycles::adapter::smaray {
bool subdivision_available() noexcept {
#ifdef PSYCLES_SMARAY_WITH_OPENSUBDIV
    return true;
#else
    return false;
#endif
}
} // namespace psycles::adapter::smaray

namespace psycles::adapter::smaray::detail {
namespace {

struct Primvar {
    std::uint32_t varying{};
    std::uint32_t type{};
    std::vector<std::uint8_t> data;
    std::vector<std::uint32_t> indices;
    std::uint32_t elements{};

    template<typename T>
    T get(Reader &r, std::size_t i) const {
        if (!indices.empty()) {
            if (i >= indices.size()) { r.fail("short primvar index array"); }
            i = indices[i];
        }
        if (i >= elements || i >= data.size() / sizeof(T)) { r.fail("invalid primvar index"); }
        T v;
        std::memcpy(&v, data.data() + sizeof(T) * i, sizeof(T));
        return v;
    }
};

// CurveShading.h stores these two flags in the common geometry header.
constexpr unsigned curve_ribbon_normals = 1u << 11u;
constexpr unsigned curve_catmull_rom = 1u << 12u;

struct Object {
    std::string name;
    std::string material;
    unsigned mask{};
    unsigned flags{};
    std::map<std::string, Primvar, std::less<>> primvars;
    Mat4f transform;
    std::vector<Mat4f> instances;

    explicit Object(Import &job, unsigned known_flags = 0u) {
        auto &r = job.r;
        name = r.string();
        material = r.string();
        const auto set = r.string();
        if (!set.empty() && set != "default") { job.warn("lighting set unsupported", name); }
        const auto min_lod = r.u32(), max_lod = r.u32();
        if (min_lod || max_lod) { job.warn("LOD metadata retained at full geometry", name); }
        flags = r.u32();
        if (const auto unknown = flags & ~known_flags) {
            job.warn("unsupported geometry flags " + std::to_string(unknown), name);
        }
        const auto source_mask = r.u8();
        if (source_mask & 1u) { mask |= visibility_bit(RayVisibility::camera); }
        if (source_mask & 2u) { mask |= visibility_bit(RayVisibility::shadow); }
        if (source_mask & 4u) {
            mask |= visibility_bit(RayVisibility::diffuse) | visibility_bit(RayVisibility::volume_scatter);
        }
        if (source_mask & 8u) { mask |= visibility_bit(RayVisibility::glossy); }
        if (source_mask & 16u) { mask |= visibility_bit(RayVisibility::transmission); }
        if ((source_mask & 224u) != 224u) { job.warn("specialized ray mask flags unsupported", name); }
        for (auto n = r.count(36); n; --n) {
            const auto key = r.string();
            Primvar a{r.u32(), r.u32(), r.array<std::uint8_t>(), r.array<std::uint32_t>(), r.u32()};
            static constexpr std::size_t strides[]{4, 8, 16, 16, 4};
            if (a.type >= std::size(strides) || a.varying > 4u ||
                a.data.size() != a.elements * strides[a.type]) {
                r.fail("invalid primvar layout " + name + " " + key);
            }
            if (!primvars.emplace(key, std::move(a)).second) { r.fail("duplicate primvar " + key); }
        }
    }

    static Mat4f matrix(Reader &r) {
        Mat4f m = r.scalar<Mat4f>();
        (void)r.scalar<std::array<float, 12>>(); // cached TRS, matrix is authoritative
        for (auto v : m.elements) {
            if (!std::isfinite(v)) { r.fail("invalid instance matrix"); }
        }
        return m;
    }

    void read_placements(Import &job, bool mesh) {
        auto &r = job.r;
        const auto samples = r.count(116);
        if (samples > 1u) { job.warn("geometry motion uses static sample", name); }
        for (std::size_t i = 0; i < samples; ++i) {
            auto time = r.f32();
            auto m = matrix(r);
            if (i == 0 || time == 0.f) { transform = m; }
        }
        if (mesh) {
            (void)r.f32();
            (void)r.f32();
        }
        const auto n = r.count(112);
        instances.reserve(n);
        for (std::size_t i = 0; i < n; ++i) { instances.push_back(matrix(r)); }
        if (mesh) {
            const auto motions = r.count(112);
            if (motions) { job.warn("instance motion unsupported", name); }
            r.skip(112ull * motions);
        }
    }

    bool visible(Import &job, bool authored) const {
        if (job.options.hidden_objects.contains(name)) {
            job.hidden.insert(name);
            return false;
        }
        return authored;
    }

    void place(Import &job, GeometryId id) const {
        const auto add = [&](const Mat4f &src, std::string label) {
            InstanceDesc value;
            value.name = std::move(label);
            value.geometry = id;
            value.visibility_mask = mask;
            for (unsigned j = 0; j < 4; ++j) {
                const auto *p = src.elements.data() + j * 4;
                Import::column(value.transform, j, Import::to_z_up({p[0], p[1], p[2]},
                                                                    job.options.meters_per_unit));
            }
            job.delta.emplace<UpsertInstance>(InstanceId{++job.instance_count}, std::move(value));
        };
        // The instance array contains world transforms, not offsets from sample 0.
        if (instances.empty()) { add(transform, name); }
        for (std::size_t i = 0; i < instances.size(); ++i) {
            add(instances[i], name + "[" + std::to_string(i) + "]");
        }
    }
};

void compute_normals(TriangleMeshDesc &mesh) {
    auto &normals = mesh.normals.values;
    normals.resize(mesh.positions.size());
    for (const auto &tri : mesh.triangles) {
        const auto &a = mesh.positions[tri[0]], &b = mesh.positions[tri[1]], &c = mesh.positions[tri[2]];
        const Vec3f u{b.x - a.x, b.y - a.y, b.z - a.z}, v{c.x - a.x, c.y - a.y, c.z - a.z};
        const Vec3f normal{u.y*v.z - u.z*v.y, u.z*v.x - u.x*v.z, u.x*v.y - u.y*v.x};
        for (auto j : tri) {
            normals[j].x += normal.x;
            normals[j].y += normal.y;
            normals[j].z += normal.z;
        }
    }
    for (auto &n : normals) {
        auto l = std::sqrt(n.x*n.x + n.y*n.y + n.z*n.z);
        if (l > 0.f) { n = {n.x/l, n.y/l, n.z/l}; }
    }
}

// The archive puts cameras after the geometry stream. Hold the original
// corner arrays until the selected view is known, without triangulating
// twice or changing command, material or instance ordering.
struct MeshInput {
    Object obj;
    std::size_t command, placement_count;
    std::vector<std::uint32_t> indices, degrees;
    std::uint32_t scheme;
    std::int32_t refinement;
    bool smooth, preserve_edge, preserve_corner, adaptive, volume, left_handed;

    void finish(Import &job, const CameraDesc *camera) const;
};

void MeshInput::finish(Import &job, const CameraDesc *camera) const {
    auto &mesh = std::get<UpsertGeometry>(job.delta.commands[command]).value;
    auto &r = job.r;
    auto &stats = job.stats;
    const auto &options = job.options;
    const auto triangle_count = indices.size() - 2u * degrees.size();
    const Primvar *uv = nullptr, *slots = nullptr;
    for (const auto &[name, a] : obj.primvars) {
        if (name == "uv" && a.type == 1u && a.varying != 1u) {
            uv = &a;
            stats.face_varying_uv_meshes += a.varying == 4u;
        } else if (name == "material_id" && a.type == 4u && a.varying == 2u) {
            slots = &a;
        } else if (a.type == 0u && a.varying == 3u) {
            auto &attr = mesh.float_attributes[name];
            attr.values.reserve(mesh.positions.size());
            for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
                attr.values.push_back(a.get<float>(r, i));
            }
        } else {
            job.warn("unsupported mesh primvar " + name, mesh.name);
        }
    }
    if (!slots && mesh.material_slots.size() > 1u) { r.fail("missing material_id " + mesh.name); }
    mesh.default_uv_available = uv != nullptr;
    mesh.uv.domain = MeshAttributeDomain::corner;
    if (scheme && refinement > 0 && !options.control_mesh_only) {
        SubdivisionCage cage{scheme, static_cast<unsigned>(refinement), smooth,
                             preserve_edge, preserve_corner, degrees, indices};
        if (camera) {
            std::vector<Mat4f> transforms;
            transforms.reserve(placement_count);
            for (std::size_t i = 0; i < placement_count; ++i) {
                const auto &instance = std::get<UpsertInstance>(job.delta.commands[command + 1 + i]);
                transforms.push_back(instance.value.transform);
            }
            cage.level = choose_level(mesh, cage, transforms, *camera, *options.adaptive, stats);
        }
        const auto level = cage.level;
        if (uv && (uv->varying == 3u || uv->varying == 4u)) {
            const bool fvar = uv->varying == 4u;
            const auto values = fvar ? std::size_t{uv->elements} : mesh.positions.size();
            cage.coordinates.resize(values);
            if (fvar) {
                if ((!uv->indices.empty() && uv->indices.size() != indices.size()) ||
                    (uv->indices.empty() && uv->elements != indices.size())) {
                    r.fail("SMS face-varying UV count mismatch " + mesh.name);
                }
                std::memcpy(cage.coordinates.data(), uv->data.data(), uv->data.size());
                cage.corner_values.reserve(indices.size());
                for (std::size_t i = 0; i < indices.size(); ++i) {
                    auto index = uv->indices.empty() ? i : uv->indices[i];
                    if (index >= values || index > INT32_MAX) { r.fail("invalid SMS UV index " + mesh.name); }
                    cage.corner_values.push_back(static_cast<int>(index));
                }
            } else {
                for (std::size_t i = 0; i < values; ++i) { cage.coordinates[i] = uv->get<Vec2f>(r, i); }
            }
            for (const auto &v : cage.coordinates) {
                if (!std::isfinite(v.x) || !std::isfinite(v.y)) { r.fail("invalid UV " + mesh.name); }
            }
        }
        if (options.defer_uniform_quads && mesh.material_slots.size() == 1 && smooth &&
            mesh.float_attributes.empty() && !cage.coordinates.empty() && !adaptive && !volume) {
            if (!subdivision_available()) { r.fail("uniform subdivision requires OpenSubdiv"); }
            mesh.refinement = defer_quads(std::move(cage), left_handed, mesh.name);
            ++stats.deferred_meshes;
            stats.deferred_triangles += mesh.refinement->quad_count() * 2u;
        } else {
            const auto refined = refine_mesh(mesh, std::move(cage));
            const auto n = refined.faces.size() * 2u;
            mesh.triangles.reserve(n);
            mesh.triangle_material_slots.reserve(n);
            if (uv) { mesh.uv.values.reserve(n * 3u); }
            const auto factor = std::size_t{1} << (2u * (level - 1u));
            std::size_t child = 0;
            // Uniform refinement emits children in coarse face order, with one
            // quad per initial corner, then four descendants per quad per level.
            for (std::size_t face = 0; face < degrees.size(); ++face) {
                const auto slot = slots ? slots->get<std::uint32_t>(r, face) : 0u;
                if (slot >= mesh.material_slots.size()) { r.fail("invalid face material " + mesh.name); }
                const auto end = child + factor * degrees[face];
                for (; child < end; ++child) {
                    const auto &f = refined.faces[child];
                    const auto &st = refined.uv_faces.empty() ? f : refined.uv_faces[child];
                    for (unsigned k = 1; k < 3; ++k) {
                        const unsigned b = left_handed ? k + 1 : k, c = left_handed ? k : k + 1;
                        mesh.triangles.push_back({f[0], f[b], f[c]});
                        mesh.triangle_material_slots.push_back(slot);
                        if (uv) {
                            for (auto v : {0u, b, c}) {
                                const auto value = refined.coordinates.empty() ?
                                    uv->get<Vec2f>(r, uv->varying == 2u ? face : 0u) : refined.coordinates[st[v]];
                                mesh.uv.values.push_back(value);
                            }
                        }
                    }
                }
            }
            ++stats.refined_meshes;
            mesh.triangle_smooth.assign(n, smooth);
            if (smooth) { compute_normals(mesh); }
            stats.triangles += n;
            return;
        }
    }
    if (uv) { mesh.uv.values.reserve(triangle_count * 3u); }
    mesh.triangles.reserve(triangle_count);
    mesh.triangle_material_slots.reserve(triangle_count);
    std::size_t corner = 0;
    for (std::size_t face = 0; face < degrees.size(); ++face) {
        const auto slot = slots ? slots->get<std::uint32_t>(r, face) : 0u;
        if (slot >= mesh.material_slots.size()) { r.fail("invalid face material " + mesh.name); }
        // SMS tessellates a fan in source corner order. Handedness must affect
        // the same corners in every face-varying attribute, including UV seams.
        for (std::size_t j = 1; j + 1 < degrees[face]; ++j) {
            std::array<std::size_t, 3> corners{corner, corner + j, corner + j + 1};
            if (left_handed) { std::swap(corners[1], corners[2]); }
            std::array<std::uint32_t, 3> tri;
            for (unsigned k = 0; k < 3; ++k) {
                const auto c = corners[k];
                tri[k] = indices[c];
                if (uv) {
                    const auto i = uv->varying == 4u ? c : uv->varying == 3u ? tri[k] :
                                   uv->varying == 2u ? face : 0u;
                    const auto v = uv->get<Vec2f>(r, i);
                    if (!std::isfinite(v.x) || !std::isfinite(v.y)) { r.fail("invalid UV " + mesh.name); }
                    mesh.uv.values.push_back(v);
                }
            }
            mesh.triangles.push_back(tri);
            mesh.triangle_material_slots.push_back(slot);
        }
        corner += degrees[face];
    }
    mesh.triangle_smooth.assign(triangle_count, smooth);
    if (smooth) { compute_normals(mesh); }
    stats.triangles += mesh.refinement ? mesh.refinement->quad_count() * 2u : mesh.triangles.size();
}

} // namespace

void Import::read_mesh(GeometryId id) {
    Object obj{*this};
    const bool adaptive = r.flag();
    (void)r.f32(); // dicing rate
    (void)r.f32(); // displacement scale
    const auto scheme = r.u32();
    const auto refinement = r.scalar<std::int32_t>();
    (void)r.u32(); // cached mesh hash
    const bool preserve_edge = r.flag(), preserve_corner = r.flag();
    const bool smooth = r.flag(), volume = r.flag();
    TriangleMeshDesc mesh;
    mesh.name = obj.name;
    for (auto count = r.count(8); count; --count) { mesh.material_slots.push_back(material(r.string())); }
    if (mesh.material_slots.size() < 2u && !obj.material.empty()) {
        mesh.material_slots = {material(obj.material)};
    }
    if (mesh.material_slots.empty()) { r.fail("missing mesh material " + mesh.name); }
    const auto positions = r.array<Vec4f>();
    auto indices = r.array<std::uint32_t>();
    auto degrees = r.array<std::uint32_t>();
    const auto visible = r.flag(), left_handed = r.flag();
    obj.read_placements(*this, true);
    const auto placements = std::max<std::size_t>(obj.instances.size(), 1u);
    stats.placements += placements;
    stats.vertices += positions.size();
    stats.polygons += degrees.size();
    stats.corners += indices.size();
    stats.left_handed_meshes += left_handed;
    if (std::accumulate(degrees.begin(), degrees.end(), std::uint64_t{}) != indices.size() ||
        std::any_of(degrees.begin(), degrees.end(), [](auto n) { return n < 3u; })) {
        r.fail("invalid polygon topology " + mesh.name);
    }
    if (!obj.visible(*this, visible)) {
        stats.hidden_placements += placements;
        return;
    }
    if (positions.empty() || indices.empty()) {
        stats.incomplete_placements += placements;
        warn("empty mesh payload, placements unavailable", mesh.name);
        return;
    }
    if (volume) { warn("volume mesh treated as surface", mesh.name); }
    if (adaptive) { warn("adaptive subdivision unsupported", mesh.name); }
    const auto triangle_count = indices.size() - 2u * degrees.size();
    if (scheme != 0 && refinement > 0) {
        ++stats.subdivision_meshes;
        if (refinement > 15) { r.fail("invalid subdivision depth " + mesh.name); }
        stats.authored_triangles += static_cast<std::uint64_t>(indices.size()) << (2 * refinement - 1);
        if (options.control_mesh_only) { warn("explicit control mesh mode", mesh.name); }
    } else {
        stats.authored_triangles += triangle_count;
    }
    mesh.positions.reserve(positions.size());
    for (const auto &v : positions) {
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
            r.fail("non-finite position " + mesh.name);
        }
        mesh.positions.push_back({v.x, v.y, v.z});
    }
    for (auto index : indices) {
        if (index >= positions.size()) { r.fail("vertex index out of range " + mesh.name); }
    }
    const auto command = delta.commands.size();
    delta.emplace<UpsertGeometry>(id, std::move(mesh));
    obj.place(*this, id);
    MeshInput input{std::move(obj), command, placements, std::move(indices), std::move(degrees),
                    scheme, refinement, smooth, preserve_edge, preserve_corner, adaptive, volume, left_handed};
    if (options.adaptive && scheme && refinement > 0) {
        pending_subdivision.emplace_back([this, input = std::move(input)](const CameraDesc &camera) {
            input.finish(*this, &camera);
        });
    } else {
        input.finish(*this, nullptr);
    }
}

void Import::read_curves(GeometryId id) {
    Object obj{*this, curve_ribbon_normals | curve_catmull_rom};
    const bool catmull = (obj.flags & curve_catmull_rom) != 0u;
    const auto points = r.array<Vec4f>();
    const auto motions = r.count(16);
    if (motions) { warn("curve deformation motion unsupported", obj.name); }
    r.skip(motions * 16ull);
    const auto sizes = r.array<std::uint32_t>();
    obj.read_placements(*this, false);
    stats.strands += sizes.size();
    stats.keys += points.size();
    if (std::accumulate(sizes.begin(), sizes.end(), std::uint64_t{}) != points.size() ||
        points.size() + 2ull * sizes.size() > UINT32_MAX) {
        r.fail("invalid curve topology " + obj.name);
    }
    if (!obj.visible(*this, true)) { return; }
    if (sizes.empty()) { warn("empty groom", obj.name); return; }
    CurveGeometryDesc g;
    g.name = obj.name;
    g.material_slots = {material(obj.material)};
    g.shape = CurveShape::thick;
    g.basis = catmull ? CurveBasis::catmull_rom : CurveBasis::bspline;
    g.ray_facing_normals = (obj.flags & curve_ribbon_normals) != 0u;
    g.linear_radii = catmull;
    // Smaray extrapolates B-spline positions and repeats the end radius.
    // Its Catmull-Rom mode duplicates the two end keys, already implicit
    // in the Cycles adjacent-key representation, with varying widths.
    g.keys.reserve(points.size() + (catmull ? 0u : 2u * sizes.size()));
    g.curve_first_key.reserve(sizes.size());
    g.curve_material_slots.resize(sizes.size(), 0u);
    std::size_t first = 0;
    const auto end_key = [](Vec4f a, Vec4f b) {
        return Vec4f{a.x + (a.x - b.x), a.y + (a.y - b.y), a.z + (a.z - b.z), a.w};
    };
    for (const auto n : sizes) {
        if (n < 2u) { r.fail("short curve " + g.name); }
        g.curve_first_key.push_back(static_cast<std::uint32_t>(g.keys.size()));
        if (!catmull) { g.keys.push_back(end_key(points[first], points[first + 1])); }
        for (std::size_t i = first; i < first + n; ++i) {
            const auto &p = points[i];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                !std::isfinite(p.w) || p.w < 0.f) { r.fail("invalid curve key " + g.name); }
            g.keys.push_back(p);
        }
        first += n;
        if (!catmull) { g.keys.push_back(end_key(points[first - 1], points[first - 2])); }
        stats.curve_segments += n - 1u;
    }
    for (const auto &[name, a] : obj.primvars) {
        if (name == "uv" && a.type == 1u && a.varying == 2u) {
            g.default_uv_layer = name;
            auto &values = g.uv_layers[name];
            values.reserve(sizes.size());
            for (std::size_t i = 0; i < sizes.size(); ++i) { values.push_back(a.get<Vec2f>(r, i)); }
        } else if (a.varying == 2u && a.type == 0u) {
            auto &values = g.color_attributes[name];
            values.reserve(sizes.size());
            for (std::size_t i = 0; i < sizes.size(); ++i) {
                const auto f = a.get<float>(r, i);
                values.push_back({f, f, f, 1.f});
            }
        } else { warn("unsupported curve primvar " + name, g.name); }
    }
    stats.curve_placements += std::max<std::size_t>(obj.instances.size(), 1u);
    delta.emplace<UpsertCurveGeometry>(id, std::move(g));
    obj.place(*this, id);
}

} // namespace psycles::adapter::smaray::detail
