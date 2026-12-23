#include "pbrt_import.h"
#include "pbrt_mesh_blocks.h"

#include <limits>
#include <numeric>

namespace psycles::frontend_pbrt::detail {
namespace {

Vec3f triple(const std::vector<float> &v, std::size_t i) {
    return {v[3*i],v[3*i+1],v[3*i+2]};
}
std::vector<Vec3f> vectors(const Value &value) {
    if (value.nums.empty() || value.nums.size()%3u) { throw std::runtime_error("invalid point array"); }
    std::vector<Vec3f> out;
    out.reserve(value.nums.size()/3u);
    for (std::size_t i=0;i<value.nums.size()/3u;++i) { out.push_back(triple(value.nums,i)); }
    return out;
}

TriangleMeshDesc mesh_from_params(const Params &p, bool patches) {
    TriangleMeshDesc m;
    m.positions = vectors(p.need("P"));
    if (const auto *n = p.get("N")) { m.normals.values = vectors(*n); }
    if (const auto *s = p.get("S")) {
        const auto tangents = vectors(*s);
        if (tangents.size() != m.positions.size()) { throw std::runtime_error("invalid tangent count"); }
        for (auto t : tangents) { m.uv_tangents.values.push_back({t.x,t.y,t.z,1.f}); }
    }
    if (const auto *t = p.get("uv")) {
        if (t->nums.size() != m.positions.size()*2u) { throw std::runtime_error("invalid UV count"); }
        for (std::size_t i=0;i<t->nums.size();i+=2u) {
            m.uv.values.push_back({t->nums[i],t->nums[i+1]});
        }
    }
    if (!m.normals.values.empty() && m.normals.values.size() != m.positions.size()) {
        throw std::runtime_error("invalid normal count");
    }
    const unsigned width = patches ? 4u : 3u;
    const auto *indices = p.get("indices");
    const auto *face = p.get("faceIndices");
    if (!indices && m.positions.size() != width) { throw std::runtime_error("missing mesh indices"); }
    const auto count = indices ? indices->indices.size() : width;
    if (!count || count%width) { throw std::runtime_error("invalid mesh index count"); }
    if (face && face->indices.size() != count/width) { throw std::runtime_error("invalid faceIndices count"); }
    const auto get = [&](std::size_t i) {
        const auto v = indices ? std::uint32_t(indices->indices[i]) : std::uint32_t(i);
        if (v >= m.positions.size()) { throw std::runtime_error("out-of-range mesh vertex index"); }
        return v;
    };
    const bool default_patch_uv = patches && m.uv.values.empty();
    for (std::size_t i=0;i<count;i+=width) {
        m.triangles.push_back({get(i),get(i+1),get(i+2)});
        if (patches) {
            m.triangles.push_back({get(i+1),get(i+3),get(i+2)});
            if (default_patch_uv) {
                m.uv.domain = MeshAttributeDomain::corner;
                m.uv.values.insert(m.uv.values.end(),{{0,0},{1,0},{0,1},{1,0},{1,1},{0,1}});
            }
        }
        if (face) {
            auto &ids = m.float_attributes["pbrt:faceIndices"];
            ids.domain = MeshAttributeDomain::face;
            ids.values.insert(ids.values.end(),patches ? 2u:1u,float(face->indices[i/width]));
        }
    }
    return m;
}

TriangleMeshDesc quadric(Import &job, const std::string &type, const Params &p) {
    TriangleMeshDesc m;
    const auto radius = p.number("radius",1.f);
    const auto phi_max = rad(std::clamp(p.number("phimax",360.f),0.f,360.f));
    const bool disk = type == "disk", sphere = type == "sphere";
    if (!(radius > 0.f && phi_max > 0.f)) { job.fail("empty quadric " + type); }
    const auto inner = disk ? p.number("innerradius",0.f) : 0.f;
    const auto height = disk ? p.number("height",0.f) : 0.f;
    auto z0 = disk ? 0.f : p.number("zmin",sphere ? -radius:-1.f);
    auto z1 = disk ? 1.f : p.number("zmax",sphere ? radius:1.f);
    if (z0 > z1) { std::swap(z0,z1); }
    if (sphere) {
        z0 = std::clamp(z0,-radius,radius);
        z1 = std::clamp(z1,-radius,radius);
    }
    if (z0 == z1 || inner < 0.f || inner >= radius) { job.fail("invalid quadric limits"); }
    const auto n = job.options.radial_segments, rows = sphere ? std::max(2u,n/2u) : 1u;
    const auto theta0 = sphere ? std::acos(z0/radius) : 0.f;
    const auto theta1 = sphere ? std::acos(z1/radius) : 0.f;
    for (unsigned j=0;j<=rows;++j) {
        const auto v = float(j)/float(rows);
        const auto theta = std::lerp(theta0,theta1,v);
        const bool pole = sphere && ((j == 0 && z0 == -radius) || (j == rows && z1 == radius));
        const auto r = disk ? std::lerp(radius,inner,v) : (sphere ? (pole ? 0.f : radius*std::sin(theta)) : radius);
        const auto z = disk ? height : (sphere ? radius*std::cos(theta) : std::lerp(z0,z1,v));
        for (unsigned i=0;i<=n;++i) {
            const auto u = float(i)/float(n);
            const auto phi = i == n && phi_max == 2.f*pi ? 0.f : phi_max*u;
            const auto c = std::cos(phi), s = std::sin(phi);
            const auto pos = Vec3f{r*c,r*s,z};
            m.positions.push_back(pos);
            m.normals.values.push_back(disk ? Vec3f{0,0,1} : (sphere ? unit(pos) : Vec3f{c,s,0}));
            m.uv.values.push_back({u,v});
            if (j && i) {
                const auto d = j*(n+1u)+i, a = d-n-2u;
                if (!(sphere && j==1u && z0 == -radius)) { m.triangles.push_back({a,a+1u,d}); }
                if (!pole && !(disk && inner == 0.f)) { m.triangles.push_back({a,d,d-1u}); }
            }
        }
    }
    job.approximate(type+" tessellated at " + std::to_string(n) + " angular segments");
    return m;
}

void append_curve(Import &job, const Params &p, MaterialId material) {
    const auto &points = p.need("P").nums;
    const unsigned degree = unsigned(p.number("degree",3.f));
    const auto type = p.text("type","flat"), basis = p.text("basis","bezier");
    const bool bspline = basis == "bspline", ribbon = type == "ribbon";
    if (!bspline && basis != "bezier") { job.fail("unknown curve basis " + basis); }
    if (type != "flat" && type != "cylinder" && !ribbon) { job.fail("unknown curve type " + type); }
    if ((degree != 2u && degree != 3u) || points.size()%3u) { job.fail("invalid Bezier or B-spline degree/points"); }
    const auto count = points.size()/3u;
    if (count < degree+1 || (!bspline && (count-1u)%degree)) { job.fail("invalid curve control count"); }
    const auto spans = bspline ? count-degree : (count-1u)/degree;
    const auto width = p.number("width",1.f);
    const float r0 = .5f*p.number("width0",width), r1 = .5f*p.number("width1",width);
    if (r0 < 0.f || r1 < 0.f) { job.fail("negative curve width"); }
    const auto *normals = p.get("N");
    if (ribbon && (!normals || normals->nums.size() != 3u*(spans+1u))) {
        job.fail("ribbon requires one normal per span endpoint");
    }
    if (!ribbon && normals) { job.warn("PBRT uses curve normals only on oriented ribbons"); }
    const int split = int(p.number("splitdepth",3.f));
    if (split < 0 || split > 10) { job.fail("invalid curve splitdepth"); }
    // A PBRT cylinder is intersected as a strip. Its v rotates the normal,
    // while the original surface point and signed hair offset stay fixed.
    const auto shape = CurveShape::ribbon;
    const auto profile = ribbon ? CurveRibbonProfile::standard :
        (type == "cylinder" ? CurveRibbonProfile::cylindrical : CurveRibbonProfile::flat);
    // Batch adjacent records with identical binding and placement. Each
    // record keeps its own strand start, radii, controls and material slot.
    auto *curves = job.last_curves ? &job.scene.curve_geometries.at(*job.last_curves) : nullptr;
    const auto &t = job.state.transform;
    if (!curves || curves->shape != shape || curves->ribbon_profile != profile ||
        curves->material_slots[0] != material ||
        curves->subdivisions != unsigned(split) || !curves->orientation_normals.empty() != ribbon ||
        job.last_curve_object != job.object || t.start != job.last_curve_transform.start ||
        t.end != job.last_curve_transform.end || job.state.reverse != job.last_curve_reverse ||
        curves->keys.size()+4u*spans > std::numeric_limits<std::uint32_t>::max()) {
        const auto id = GeometryId{job.next_geometry++};
        job.last_curves = id;
        job.last_curve_object = job.object;
        job.last_curve_transform = t;
        job.last_curve_reverse = job.state.reverse;
        curves = &job.scene.curve_geometries[id];
        curves->name = "curve-" + std::to_string(id.value);
        curves->shape = shape;
        curves->basis = CurveBasis::bezier_spans;
        curves->subdivisions = unsigned(split);
        curves->linear_radii = true;
        curves->linear_normals = ribbon;
        curves->ribbon_profile = profile;
        curves->material_slots.push_back(material);
        job.place(id);
    }
    curves->curve_first_key.push_back(unsigned(curves->keys.size()));
    for (std::size_t i=0;i<spans;++i) {
        const auto offset = bspline ? i : i*degree;
        auto a = triple(points,offset), b = triple(points,offset+1u), c = triple(points,offset+2u);
        Vec3f d;
        if (degree == 2u) {
            if (bspline) { a=(a+b)*.5f; c=(c+b)*.5f; }
            d=c;
            c=(d+b*2.f)*(1.f/3.f);
            b=(a+b*2.f)*(1.f/3.f);
        } else {
            d = triple(points,offset+3u);
            if (bspline) {
                a=(a+b*4.f+c)*(1.f/6.f);
                d=(b+c*4.f+d)*(1.f/6.f);
                const auto handle = (b*2.f+c)*(1.f/3.f);
                c=(b+c*2.f)*(1.f/3.f);
                b=handle;
            }
        }
        const float ra = std::lerp(r0,r1,float(i)/float(spans));
        const float rb = std::lerp(r0,r1,float(i+1u)/float(spans));
        // Shared Bezier spans store the two endpoint keys in slots 1 and 2.
        curves->keys.insert(curves->keys.end(),{{b.x,b.y,b.z,ra},{a.x,a.y,a.z,ra},
                                               {d.x,d.y,d.z,rb},{c.x,c.y,c.z,rb}});
        if (ribbon) {
            const auto sign = job.state.reverse ? -1.f : 1.f;
            const auto n0 = unit(triple(normals->nums,i))*sign, n1 = unit(triple(normals->nums,i+1u))*sign;
            curves->orientation_normals.insert(curves->orientation_normals.end(),{n0,n0,n1,n1});
        }
    }
    job.approximate("curve intersection and ribbon frames use Psycles cubic spans");
}

} // namespace

void Import::shape(const std::string &type, const Params &p) {
    Binding b{state.material,state.emitter,state.inside,state.outside};
    if (const auto *a = p.get("alpha")) {
        if (a->type == "texture") { b.alpha = a->text(); }
        else { b.opacity = std::clamp(a->scalar(),0.f,1.f); }
    }
    const auto material = bindings.try_emplace(b,MaterialId{bindings.size()+1u}).first->second;
    if (type == "curve") { append_curve(*this,p,material); return; }
    last_curves.reset();
    TriangleMeshDesc m;
    if (type == "plymesh") {
        bool quads{};
        const auto path = resolve(p.need("filename").text());
        m = read_ply(path,quads);
        if (quads) { approximate("PLY bilinear quads split into two triangles"); }
        const auto edge=p.number("edgelength",1.f);
        if (const auto *height=p.get("displacement")) { displace(*this,m,height->text(),edge); }
    } else if (type == "loopsubdiv") {
        m = mesh_from_params(p,false);
        const auto level=p.number("levels",3.f);
        if (level<0.f || level>15.f || std::floor(level)!=level) { fail("invalid Loop subdivision level"); }
        if (const auto count=loop_subdivide(m,unsigned(level))) {
            approximate("independent Loop limit evaluation of disconnected vertex fans (extra controls: "+
                        std::to_string(count)+")");
        }
    } else if (type == "trianglemesh" || type == "bilinearmesh") {
        m = mesh_from_params(p,type == "bilinearmesh");
        if (type == "bilinearmesh") { approximate("bilinear patch represented by two triangles per patch"); }
    } else if (type == "disk" || type == "cylinder" || type == "sphere") {
        m = quadric(*this,type,p);
    } else { fail("unsupported Shape " + type); }

    if (m.name.empty()) { m.name = type + "-" + std::to_string(next_geometry); }
    if (m.uv.values.empty()) {
        m.uv.domain = MeshAttributeDomain::corner;
        m.uv.values.reserve(3u*m.triangles.size());
        for (std::size_t i=0; i<m.triangles.size(); ++i) {
            m.uv.values.insert(m.uv.values.end(),{{0,0},{1,0},{1,1}});
        }
    }
    // A PBRT medium occupies the negative or the positive side. Psycles
    // pushes its material volume on a front-face transmission, so an outward
    // medium needs the reversed boundary orientation and reciprocal interface.
    const bool exterior=b.inside.empty() && !b.outside.empty();
    m.authoritative_vertex_normals=!m.normals.values.empty() &&
        (type=="plymesh" || type=="trianglemesh" || type=="bilinearmesh" ||
         type=="loopsubdiv");
    const bool reverse=state.reverse!=exterior;
    if (reverse || !m.normals.values.empty()) {
        // A supplied vertex normal is authoritative in PBRT. Match
        // Triangle::NormalBounds at the centroid for the primitive winding
        // used by traversal and area sampling. Keep each UV at its vertex.
        const auto &normals=m.normals.values;
        for (std::size_t i=0;i<m.triangles.size();++i) {
            auto &tri=m.triangles[i];
            bool flip=reverse;
            if (!normals.empty()) {
                const auto ia=tri[0],ib=tri[1],ic=tri[2];
                const auto ng=cross(m.positions[ib]-m.positions[ia],m.positions[ic]-m.positions[ia]);
                const auto ns=normals[ia]+normals[ib]+normals[ic];
                if (dot(ng,ns)<0.f) { flip=!flip; }
            }
            if (flip) {
                std::swap(tri[1],tri[2]);
                if (m.uv.domain==MeshAttributeDomain::corner) {
                    std::swap(m.uv.values[i*3u+1u],m.uv.values[i*3u+2u]);
                }
            }
        }
        if (reverse) {
            for (auto &n : m.normals.values) { n=n*-1.f; }
        }
    }
    if (!m.normals.values.empty()) { m.triangle_smooth.assign(m.triangles.size(),1u); }
    m.material_slots.push_back(material);
    const auto object_to_world = state.transform;
    if (!b.inside.empty() || !b.outside.empty()) {
        auto volume=b;
        if (exterior) { std::swap(volume.inside,volume.outside); }
        state.transform=build_media(m,volume,object_to_world);
    }
    auto &s=result.stats;
    s.source_vertices+=m.positions.size();
    s.source_largest_mesh_triangles=std::max<std::uint64_t>(
        s.source_largest_mesh_triangles,m.triangles.size());
    const auto limit=options.mesh_block_triangles;
    const bool divided=limit && m.triangles.size()>limit;
    if (divided) { ++s.split_shapes; }
    // These materials may require resident source geometry in addition
    // to the BLAS. Include arbitrary mixtures as a conservative upper bound.
    const auto declared=materials.find(b.material);
    const bool persistent=b.emitter || b.inside!=b.outside ||
                          declared==materials.end() || declared->second.type=="subsurface" ||
                          declared->second.type=="mix";
    // Preserve contiguous source order for area lights, medium boundaries
    // and materials that can use object-local subsurface lookup.
    const bool compact=options.spatial_mesh_blocks && !persistent;
    mesh_blocks::split(std::move(m),limit,compact,[&](TriangleMeshDesc &&part,PbrtMeshBlock range) {
        const GeometryId id{next_geometry++};
        if (persistent) {
            s.persistent_vertices+=part.positions.size();
            s.persistent_triangles+=part.triangles.size();
        }
        if (divided) {
            range.shape=s.shapes;
            range.geometry=id.value;
            result.mesh_blocks.push_back(std::move(range));
        }
        scene.geometries.emplace(id,std::move(part));
        place(id);
    });
    state.transform=object_to_world;
}

} // namespace psycles::frontend_pbrt::detail
