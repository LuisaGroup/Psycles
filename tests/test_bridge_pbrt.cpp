#include <psycles/bridge/pbrt/scene_loader.h>
#include <psycles/render/shaders/nodes/portal.h>
#include <psycles/render/sensors/pixel_filter.h>
#include <psycles/render/sensors/response.h>
#include <psycles/render/shaders/nodes/cloud.h>
#include <psycles/render/lenses/calibration.h>
#include "../src/bridge/pbrt/import.h"
#include "../src/bridge/pbrt/mesh_blocks.h"

#include "../src/bridge/pbrt/measured.h"
#include "reference/pbrt_measured_cpu.h"

#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>

namespace fs=std::filesystem;
using psycles::Vec3f;
using namespace psycles::adapter::pbrt;
using namespace psycles::scene;
namespace {

void expect(bool pass,const std::string &msg) {
    if (!pass) { throw std::runtime_error(msg); }
}
void expect_success(const PbrtLoadResult &r) {
    if (!r.ok) {
        for (const auto &msg:r.diagnostics) { std::cerr<<msg<<'\n'; }
        throw std::runtime_error("front-end load failed");
    }
}

void extended_lens(const fs::path &dir) {
    PbrtSceneSession session;
    const auto valid = session.load_pbrt_file(dir / "lensx.pbrt");
    expect_success(valid);
    const auto &camera = session.snapshot().cameras.begin()->second;
    const auto &lens = camera.model.compound_lens;
    expect(valid.dependencies.size() == 2 && lens && lens->valid() && lens->program &&
               lens->program->key.shapes.size() == 4 && lens->needs_wavelength() &&
               lens->program->key.coated && lens->program->key.absorption,
           "spectral prescription through the realistic camera");
    expect(std::abs(camera.aperture_radius - .006f) < 1.e-7f &&
               std::abs(lens->film_diagonal - .04327f) < 1.e-7f && camera.focal_distance == 2.f,
           "lensx film and focus units and aperture diameter");
    const auto missing = session.load_pbrt_file(dir / "missing-fit.pbrt", {.parse_only = true});
    const auto fit = dir.parent_path() / "optics" / "missing-plane.pfit";
    expect(missing.parsed && !missing.ok && !missing.assets_ok &&
               missing.dependencies.size() == 3 && missing.missing.size() == 1 &&
               missing.missing.front() == fit.generic_string(),
           "parse-only dependency closure must include the relative pupil map");
}

void compound_lens(const fs::path &path) {
    namespace lens=psycles::render::lenses;
    using Ops=lens::ScalarOps<float>;
    PbrtSceneSession session;
    const auto result=session.load_pbrt_file(path);
    expect_success(result);
    const auto &camera=session.snapshot().cameras.begin()->second;
    expect(result.dependencies.size()==2,"lens file dependency");
    expect(camera.model.kind==CameraModelKind::compound_lens &&
           camera.model.compound_lens && camera.model.compound_lens->valid(),"calibrated optical model");
    const auto &cal=*camera.model.compound_lens;
    const auto &rear=cal.surfaces.front();
    expect(cal.surfaces.size()==3 && rear.radius==0 && std::abs(rear.opening-.006f)<1.e-7f &&
           std::abs(cal.film_diagonal-.035f)<1.e-7f && camera.focal_distance==40.f,
           "prescription millimetres, diameter override and metre focus");
    // Thick-lens maker equation for this synthetic singlet in air.
    const float phi=.5f*(40.f-.5f*.005f/(1.5f*.05f*.05f));
    expect(std::abs(cal.effective_focal_length-1.f/phi)<1.e-6f,"paraxial focal length");
    const auto miss=lens::initial_ray<Ops>(0.f,0.f,.008f,0.f,rear.vertex_z);
    const auto a=lens::transmit<Ops>(cal,miss);
    expect(!a.valid && lens::sensor_weight<Ops>(miss.dz,rear.vertex_z,1.f,a.valid)==0.f,
           "vignetted samples must count as zero");
    const auto optical=lens::transmit<Ops>(cal,lens::initial_ray<Ops>(0.f,0.f,0.f,0.f,rear.vertex_z));
    expect(optical.valid && std::abs(optical.dz-1.f)<1.e-6f && std::abs(optical.z-cal.surfaces.back().vertex_z)<1.e-6f,
           "axial ray exits on object side");
    // Uniform radiance through an on-axis rear stop has a closed-form
    // sensor response: integral of cos^4(theta) dA / rear_z^2 over a disk.
    const auto &p=cal.pupil[0u];
    double sum=0.;
    constexpr unsigned grid=256;
    for (unsigned i=0;i<grid;++i) {
        for (unsigned j=0;j<grid;++j) {
            const auto q=lens::sample_pupil<Ops>(0.f,0.f,rear.opening,cal.pupil_scale,
                (i+.5f)/grid,(j+.5f)/grid,p[0],p[1],p[2],p[3]);
            expect(q.pdf>0.f,"sampled point without area-density support");
            const auto ray=lens::initial_ray<Ops>(0.f,0.f,q.x,q.y,rear.vertex_z);
            sum+=lens::sensor_weight<Ops>(ray.dz,rear.vertex_z,q.pdf,lens::transmit<Ops>(cal,ray).valid);
        }
    }
    const float r2=rear.opening*rear.opening;
    const double expected=std::numbers::pi*r2/(r2+rear.vertex_z*rear.vertex_z);
    expect(std::abs(sum/(grid*grid)/expected-1.)<.012,"unit-radiance rear-stop integral");
    bool invalid=false;
    try { (void)lens::calibrate({{.05f,.005f,1.5f,.022f},{-.05f,0.f,1.f,.022f}},.035f,.01f,.01f); }
    catch (const std::runtime_error &) { invalid=true; }
    expect(invalid,"impossible focal setting must fail");
}

void nested(const fs::path &entry) {
    PbrtSceneSession session;
    expect(fs::current_path()!=entry.parent_path(),"nested include test needs foreign cwd");
    auto parsed=session.load_pbrt_file(entry,{.parse_only=true});
    expect_success(parsed);
    expect(parsed.parsed && parsed.assets_ok && !parsed.built,"parse-only gate");
    expect(parsed.dependencies.size()==6,"nested includes, imports and asset closure");
    expect(parsed.stats.shapes==2 && parsed.stats.instance_uses==2,"shape and explicit instance count");
    auto r=session.load_pbrt_file(entry);
    expect_success(r);
    expect(r.built && r.stats.placements==3 && r.stats.meshes==2,"object definition and import");
    expect(r.stats.materials==3 && session.snapshot().world_shader && r.stats.lights==1 && r.stats.infinite_lights==1,"two bound materials, world shader and lights");
    expect(r.settings.width==96 && r.settings.height==64 && r.settings.samples==8,"film settings");
    const auto &s=session.snapshot();
    const auto &a=s.instances.at(InstanceId{1}),&b=s.instances.at(InstanceId{2}),&c=s.instances.at(InstanceId{3});
    expect(a.transform.elements[13]==.75f && b.transform.elements[13]==0.f,"Import state leakage");
    expect(b.geometry==c.geometry && b.geometry!=a.geometry,"source mesh sharing");
    expect(b.transform.elements[12]==-1 && c.transform.elements[12]==1,"nested world transforms");
    const auto &mesh=s.geometries.at(b.geometry);
    expect(mesh.triangles.size()==2 && mesh.uv.values.size()==4 && mesh.normals.values.size()==4,"PLY attributes");
    expect(mesh.uv.values[2].x==1 && mesh.uv.values[2].y==1 && mesh.normals.values[2].z==-1,"UV orientation and normals");
    expect(mesh.material_slots.front()!=s.geometries.at(a.geometry).material_slots.front(),"bound material slots");
    const auto &cam=s.cameras.begin()->second;
    expect(cam.transform.elements[14]==-4 && cam.transform.elements[10]==-1,"camera local +Z");
    expect(std::abs(cam.field_of_view-42*std::numbers::pi_v<float>/180.f)<1e-5f,"vertical FOV");
    auto missing=session.load_pbrt_file(entry.parent_path()/"missing-file.pbrt");
    expect(!missing.ok && session.snapshot().instances.size()==3,"failed imports must preserve the committed scene");
    expect(!fs::exists(entry.parent_path()/"do-not-create.exr"),"source film filename must not be written");
}

struct Scratch {
    fs::path path=fs::temp_directory_path()/("psycles-pbrt-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Scratch(){expect(fs::create_directory(path),"create fixture directory");}
    fs::path write(const char *name,const std::string &text) {
        std::ofstream f(path/name,std::ios::binary);
        f<<text;
        expect(bool(f),"write temporary fixture");
        return path/name;
    }
    ~Scratch(){
        std::error_code ec;
        for (const auto *name:{"grid.pbrt","data.pbrt","bad.pbrt","shape.pbrt","procedural.pbrt"}) { fs::remove(path/name,ec); }
        fs::remove(path,ec);
    }
};

// Check source IDs independently of the BLAS-local indices. In particular
// these tests do not use the floating point pbrt:faceIndices as a map.
using Mesh=TriangleMeshDesc;
namespace blocks=psycles::adapter::pbrt::detail::mesh_blocks;
struct BlockHit {
    std::uint64_t face=~std::uint64_t{};
    double t=1e30,u{},v{};
    bool operator==(const BlockHit &) const = default;
};

struct BlockCheck {
    const Mesh &source;
    std::vector<std::uint8_t> seen;
    std::vector<std::array<double,3>> origins;
    std::vector<BlockHit> hits;
    double cost{};
    std::uint64_t runs{};
    explicit BlockCheck(const Mesh &mesh):source(mesh),seen(mesh.triangles.size()) {
        // Axis-aligned probes through the interiors of selected triangles
        // as well as the rest of the mesh. Both faces are hittable.
        for (unsigned i=0;i<24;++i) {
            const auto &f=mesh.triangles[(2u*i+1u)*mesh.triangles.size()/48u];
            const auto &a=mesh.positions[f[0]],&b=mesh.positions[f[1]],&c=mesh.positions[f[2]];
            origins.push_back({a.x*.27+b.x*.31+c.x*.42,
                               a.y*.27+b.y*.31+c.y*.42,
                               a.z*.27+b.z*.31+c.z*.42});
        }
        origins.push_back({1e20,1e20,1e20});
        hits.resize(origins.size());
    }

    void intersect(const Mesh &m,const PbrtMeshBlock &part,const blocks::spatial::Bounds &box) {
        for (std::size_t k=0;k<hits.size();++k) {
            const auto axis=k%3u,x=(axis+1u)%3u,y=(axis+2u)%3u;
            const auto px=origins[k][x],py=origins[k][y];
            if (px<box.lo[x] || px>box.hi[x] || py<box.lo[y] || py>box.hi[y]) { continue; }
            const auto project=[&](std::uint32_t j) {
                const auto &p=m.positions[j];
                const double a[3]={p.x,p.y,p.z};
                return std::array{a[x],a[y],a[axis]};
            };
            for (std::size_t j=0;j<m.triangles.size();++j) {
                const auto &f=m.triangles[j];
                const auto a=project(f[0]),b=project(f[1]),c=project(f[2]);
                const auto ex=b[0]-a[0],ey=b[1]-a[1],fx=c[0]-a[0],fy=c[1]-a[1];
                const auto det=ex*fy-ey*fx;
                if (det==0) { continue; }
                const auto u=((px-a[0])*fy-(py-a[1])*fx)/det;
                if (u<0 || u>1) { continue; }
                const auto v=(ex*(py-a[1])-ey*(px-a[0]))/det;
                if (v<0 || u+v>1) { continue; }
                const double t=(a[2]+u*(b[2]-a[2])+v*(c[2]-a[2]))*((k%2u) ? -1.:1.);
                auto &h=hits[k];
                const auto id=part.source_triangle(j);
                if (t<h.t || (t==h.t && id<h.face)) { h={id,t,u,v}; }
            }
        }
    }

    void add(const Mesh &m,const PbrtMeshBlock &part) {
        const auto &s=source;
        expect(part.triangles==m.triangles.size() && s.material_slots==m.material_slots &&
               s.has_default_uv()==m.has_default_uv() && s.generated_transform==m.generated_transform &&
               s.default_color_attribute==m.default_color_attribute &&
               s.authoritative_vertex_normals==m.authoritative_vertex_normals,"split mesh metadata");
        std::vector<std::size_t> ids;
        ids.reserve(m.triangles.size());
        runs+=std::max<std::size_t>(part.source_runs.size(),1u);
        for (std::size_t j=0;j<m.triangles.size();++j) {
            const auto i=part.source_triangle(j);
            if (i>=seen.size() || seen[i]++) { throw std::runtime_error("duplicate or invalid source face"); }
            ids.push_back(i);
            for (int c=0;c<3;++c) {
                if (m.positions.at(m.triangles[j][c])!=s.positions.at(s.triangles[i][c])) {
                    throw std::runtime_error("changed position or winding");
                }
            }
        }
        auto faces=[&](const auto &a,const auto &b) {
            if (a.empty() && b.empty()) { return; }
            expect(b.size()==ids.size(),"lost face values");
            for (std::size_t j=0;j<ids.size();++j) {
                if (a.at(ids[j])!=b[j]) { throw std::runtime_error("face index mismatch"); }
            }
        };
        faces(s.triangle_material_slots,m.triangle_material_slots);
        faces(s.triangle_smooth,m.triangle_smooth);
        faces(s.triangle_ptex_face_id,m.triangle_ptex_face_id);
        faces(s.triangle_ptex_face_data,m.triangle_ptex_face_data);
        faces(s.triangle_random_per_island,m.triangle_random_per_island);
        const auto attr=[&](const auto &a,const auto &b) {
            expect(a.domain==b.domain,"changed attribute domain");
            if (a.values.empty() && b.values.empty()) { return; }
            if (a.domain==MeshAttributeDomain::face) { faces(a.values,b.values); return; }
            const bool point=a.domain==MeshAttributeDomain::point;
            for (std::size_t j=0;j<ids.size();++j) {
                for (std::size_t c=0;c<3;++c) {
                    const auto i=ids[j];
                    if (a.values.at(point ? s.triangles[i][c]:3u*i+c)!=
                        b.values.at(point ? m.triangles[j][c]:3u*j+c)) {
                        throw std::runtime_error("changed point or corner value");
                    }
                }
            }
        };
        const auto attrs=[&](const auto &a,const auto &b) {
            expect(a.size()==b.size(),"changed attribute names");
            for (const auto &[k,v]:a) { attr(v,b.at(k)); }
        };
        attr(s.normals,m.normals); attr(s.uv,m.uv); attr(s.uv_tangents,m.uv_tangents);
        attr(s.generated,m.generated); attr(s.ptex_uv,m.ptex_uv);
        attrs(s.uv_layers,m.uv_layers); attrs(s.uv_tangent_layers,m.uv_tangent_layers);
        attrs(s.color_attributes,m.color_attributes); attrs(s.float_attributes,m.float_attributes);
        attrs(s.float2_attributes,m.float2_attributes); attrs(s.float3_attributes,m.float3_attributes);
        blocks::spatial::Bounds bounds;
        for (auto p:m.positions) { bounds.include(p); }
        cost+=part.triangles*bounds.half_area();
        intersect(m,part,bounds);
    }
    void finish() const {
        expect(std::ranges::all_of(seen,[](auto n) { return n==1; }),"missing face");
        expect(hits.back().face==~std::uint64_t{},"unexpected outside hit");
        expect(std::ranges::any_of(hits,[](const auto &h) { return h.face!=~std::uint64_t{}; }),
               "no geometric control hits");
    }
};

// Optional one-shape PBRT fixture for comparing a real displaced asset.
void check_asset(const fs::path &entry,std::uint32_t limit) {
    PbrtSceneSession base;
    const auto r=base.load_pbrt_file(entry);
    expect_success(r);
    const auto &scene=base.snapshot();
    expect(scene.geometries.size()==1 && scene.instances.size()==1,"requires one placed mesh");
    const auto &ref=scene.geometries.begin()->second;
    const auto &instance=scene.instances.begin()->second;
    BlockCheck whole(ref);
    whole.add(ref,PbrtMeshBlock{.triangles=ref.triangles.size()});
    whole.finish();
    for (bool spatial:{false,true}) {
        PbrtSceneSession candidate;
        const auto b=candidate.load_pbrt_file(entry,{.mesh_block_triangles=limit,.spatial_mesh_blocks=spatial});
        expect_success(b);
        const auto &s=candidate.snapshot();
        BlockCheck check(ref);
        for (const auto &block:b.mesh_blocks) {
            expect(block.triangles<=limit && block.shape==1u,"oversized block or wrong source");
            check.add(s.geometries.at(GeometryId{block.geometry}),block);
        }
        for (const auto &[id,object]:s.instances) {
            expect(object.transform==instance.transform && object.visibility_mask==instance.visibility_mask &&
                   object.material_overrides==instance.material_overrides,"changed placement");
        }
        check.finish();
        expect(whole.hits==check.hits,"ray-hit mismatch");
        std::cout<<"spatial="<<spatial<<" triangles="<<ref.triangles.size()<<" blocks="<<b.mesh_blocks.size()
                 <<" runs="<<check.runs<<" cost="<<check.cost/whole.cost<<" vertices="<<b.stats.vertices
                 <<" hits="<<std::ranges::count_if(check.hits,[](const auto &h){return h.face!=~std::uint64_t{};})
                 <<"/"<<check.hits.size()<<"\n";
    }
}

void spatial_frame() {
    Scratch tmp;
    const auto entry=tmp.write("frame.pbrt",R"(WorldBegin
        ObjectBegin "panel"
            Material "dielectric" "float uroughness" .02 "float vroughness" .1
            Shape "trianglemesh"
                "point3 P" [0 0 0  1 0 0  1 1 0  0 1 0  51 0 0  52 0 0  52 1 0  51 1 0]
                "normal N" [0 0 1  0 1 2  0 0 1  0 0 1  1 0 2  0 0 1  0 0 1  0 0 1]
                "vector3 S" [0 0 0  2 0 0  3 0 0  4 0 0  5 0 0  6 0 0  7 0 0  8 0 0]
                "point2 uv" [0 0  1 0  1 1  0 1  1 0  0 0  0 1  1 1]
                "integer indices" [0 1 2 4 5 6 0 2 3 4 6 7]
                "integer faceIndices" [151 718 921 473]
        ObjectEnd
        ObjectInstance "panel"
        Translate 0 0 4
        ObjectInstance "panel"
    )");
    PbrtSceneSession full,spatial;
    const auto a=full.load_pbrt_file(entry);
    const auto b=spatial.load_pbrt_file(entry,{.mesh_block_triangles=2u,.spatial_mesh_blocks=true});
    expect_success(a); expect_success(b);
    const auto &source=full.snapshot().geometries.at(GeometryId{1u});
    expect(source.float3_attributes.contains("surface_dpdu_fallback") &&
           b.mesh_blocks.size()==2 && b.stats.placements==4,"spatial frame fixture");
    BlockCheck baseline(source),check(source);
    baseline.add(source,PbrtMeshBlock{.triangles=4});
    baseline.finish();
    for (const auto &part:b.mesh_blocks) {
        expect(!part.source_runs.empty(),"frame fixture did not reorder triangles");
        check.add(spatial.snapshot().geometries.at(GeometryId{part.geometry}),part);
    }
    check.finish();
    expect(check.hits==baseline.hits,"frame fixture primitive IDs and barycentrics");
    for (std::uint64_t i=0;i<2;++i) {
        const auto &original=full.snapshot().instances.at(InstanceId{i+1u});
        for (std::uint64_t j=0;j<2;++j) {
            const auto &placement=spatial.snapshot().instances.at(InstanceId{i*2u+j+1u});
            expect(placement.geometry.value==b.mesh_blocks[j].geometry &&
                   placement.transform==original.transform,"spatial instance transform");
        }
    }
}

void spatial_blocks() {
    Mesh src;
    src.authoritative_vertex_normals=true;
    src.default_color_attribute="color";
    src.material_slots={MaterialId{1u},MaterialId{2u}};
    src.uv.domain=MeshAttributeDomain::corner;
    src.ptex_uv.domain=MeshAttributeDomain::corner;
    src.uv_tangents.domain=MeshAttributeDomain::corner;
    src.float_attributes["face"].domain=MeshAttributeDomain::face;
    src.color_attributes["color"].domain=MeshAttributeDomain::corner;
    for (unsigned x=0;x<12u;++x) {
        const auto first=std::uint32_t(src.positions.size());
        const float p=float(x/2u)+(x%2 ? 50.f:0.f);
        src.triangles.push_back({first,first+1u,first+2u});
        src.triangle_material_slots.push_back(x%2u);
        src.triangle_smooth.push_back(x%3u==0u);
        src.triangle_ptex_face_data.push_back((x<<1u)|(x%2u));
        src.triangle_ptex_face_id.push_back(0x02000000u+x);
        src.triangle_random_per_island.push_back(float(x)/12);
        src.float_attributes.at("face").values.push_back(float(x));
        for (int i=0;i<3;++i) {
            const float v=float(first+i);
            src.positions.push_back({p+(i==1?.7f:0.f),i==2?.5f:0.f,float(x%3u)});
            src.normals.values.push_back({v,1,2});
            src.uv.values.push_back({v,2*v});
            src.ptex_uv.values.push_back({1.f-v,v});
            src.uv_tangents.values.push_back({1,0,v,i ? 1.f:-1.f});
            src.color_attributes.at("color").values.push_back({v,1,0,1});
        }
    }
    src.generated=src.normals;
    src.uv_layers["UV2"]=src.uv;
    src.uv_tangent_layers["UV2"]=src.uv_tangents;
    src.float2_attributes["pair"]=src.uv;
    src.float3_attributes["surface_dpdu"]=src.normals;
    BlockCheck ref(src);
    ref.add(src,PbrtMeshBlock{.triangles=src.triangles.size()});
    ref.finish();
    double cost[2]{};
    for (bool spatial:{false,true}) {
        BlockCheck compare(src);
        blocks::split(Mesh(src),6u,spatial,[&](Mesh &&piece,PbrtMeshBlock part) {
            compare.add(piece,part);
        });
        compare.finish();
        expect(compare.hits==ref.hits,"spatial primitive IDs and barycentrics");
        cost[spatial]=compare.cost;
    }
    expect(cost[1]<cost[0]*.25,"spatial split did not separate distant islands");
    const PbrtMeshBlock large{1,1,4,3,{{0,4},{1,0x02000001}}};
    expect(large.source_triangle(2)==0x02000002,"large source index precision");
}

void split_blocks() {
    Scratch tmp;
    const auto entry=tmp.write("shape.pbrt",R"(WorldBegin
        MakeNamedMedium "glass" "string type" "homogeneous"
            "rgb sigma_a" [.1 .1 .1] "rgb sigma_s" [0 0 0]
        ObjectBegin "pane"
            MediumInterface "glass" ""
            Material "dielectric" "float uroughness" .02 "float vroughness" .1
            Shape "trianglemesh"
                "point3 P" [0 0 0  1 0 0  1 1 0  0 1 0  9 9 9]
                "normal N" [0 0 1  0 0 1  0 0 1  0 0 1  1 0 0]
                "vector3 S" [1 0 0  2 0 0  3 0 0  4 0 0  5 0 0]
                "point2 uv" [0 0  1 0  1 1  0 1  4 5]
                "integer indices" [0 1 2 0 2 3]
                "integer faceIndices" [231 704]
        ObjectEnd
        AttributeBegin
            Translate -1 0 2
            ObjectInstance "pane"
        AttributeEnd
        AttributeBegin
            Translate 2 0 3
            ObjectInstance "pane"
        AttributeEnd
        AttributeBegin
            ReverseOrientation
            AreaLightSource "diffuse" "rgb L" [1 1 1]
            Material "diffuse"
            Shape "trianglemesh" "point3 P" [0 0 4  1 0 4  1 1 4  0 1 4]
                "integer indices" [0 1 2 0 2 3]
        AttributeEnd
    )");
    PbrtSceneSession whole, split;
    const auto a=whole.load_pbrt_file(entry);
    const auto b=split.load_pbrt_file(entry,{.mesh_block_triangles=1u});
    expect_success(a); expect_success(b);
    expect(a.stats.triangles==b.stats.triangles && b.stats.triangles==4 &&
           a.stats.shapes==b.stats.shapes && b.stats.split_shapes==2u &&
           a.stats.area_lights==b.stats.area_lights && b.stats.persistent_triangles==4u &&
           b.stats.meshes==4u && b.stats.placements==6u && b.mesh_blocks.size()==4u,
           "block split source and residency inventory");
    const auto &base=whole.snapshot();
    const auto &candidate=split.snapshot();
    expect(candidate.medium_boundary_policy==MediumBoundaryPolicy::outgoing_side &&
           SceneSnapshot{}.medium_boundary_policy==MediumBoundaryPolicy::closed_stack,
           "explicit interface opt-in");
    for (std::size_t k=0;k<b.mesh_blocks.size();++k) {
        const auto &range=b.mesh_blocks[k];
        const auto &m=base.geometries.at(GeometryId{range.shape});
        const auto &part=candidate.geometries.at(GeometryId{range.geometry});
        const auto f=range.first_triangle;
        expect(f==k%2 && range.triangles==1 && part.triangles.size()==1 &&
               part.material_slots==m.material_slots && part.normals.domain==m.normals.domain &&
               part.uv.domain==m.uv.domain,"face order, binding and attribute domains");
        auto material=part.material_slots.front();
        expect(bool(candidate.materials.at(material).shader.root(ShaderDomain::volume))==(k<2),
               "volume binding agrees with source");
        for (std::size_t j=0;j<3;++j) {
            const auto i=m.triangles[f][j],v=part.triangles[0][j];
            expect(m.positions[i]==part.positions[v],"split position");
            if (k<2) {
                expect(m.normals.values[i]==part.normals.values[v] &&
                       m.uv.values[i]==part.uv.values[v] &&
                       m.uv_tangents.values[i]==part.uv_tangents.values[v] &&
                       m.float3_attributes.at("surface_dpdu").values[i]==
                           part.float3_attributes.at("surface_dpdu").values[v] &&
                       m.float_attributes.at("pbrt:faceIndices").values[f]==
                           part.float_attributes.at("pbrt:faceIndices").values[0],"point, face and tangent data");
            } else {
                expect(m.uv.values[3*f+j]==part.uv.values[j],"corner UV order");
            }
        }
        if (k==1) { expect(part.positions.back()==Vec3f{9,9,9},"isolated source vertex"); }
    }
    for (std::uint64_t n=0;n<3u;++n) {
        const auto &source=base.instances.at(InstanceId{1u+n});
        for (std::uint64_t j=0;j<2u;++j) {
            const auto &piece=candidate.instances.at(InstanceId{1u+n*2u+j});
            expect(piece.transform==source.transform &&
                   piece.geometry.value==(source.geometry.value-1u)*2u+1u+j,"block placement and transform");
        }
    }
}

void volume() {
    Scratch tmp;
    PbrtSceneSession session;
    tmp.write("data.pbrt",R"(MakeNamedMedium "fog" "string type" "uniformgrid" "integer nx" 2 "float density" [0 1])");
    auto entry=tmp.write("grid.pbrt",R"(WorldBegin
        AttributeBegin
           Translate 1 2 3
           Include "data.pbrt"
               "rgb sigma_s" [.2 .3 .4] "rgb sigma_a" [0 0 0]
        AttributeEnd
        MediumInterface "fog" ""
        Material "interface"
        Translate 2 2 3
        Shape "sphere" "float radius" 2
        )");
    auto r=session.load_pbrt_file(entry,{.radial_segments=16});
    expect_success(r);
    const auto &s=session.snapshot();
    const auto &g=s.geometries.begin()->second;
    expect(g.volume_grids.size()==1 && g.volume_grids[0].name=="density","grid interface");
    expect(r.stats.volume_grids==1 && r.stats.volume_instances==1 && r.stats.volume_payload_bytes==24 &&
           r.stats.volume_instance_bytes==24,"dense volume planning inventory");
    expect(g.volume_grids[0].payload.size()==24 && g.volume_grids[0].index_to_object.elements[12]==.25f,"cell bounds");
    const auto &m=s.instances.begin()->second.transform;
    expect(m.elements[12]==1 && m.elements[13]==2 && m.elements[14]==3,"medium and shape transform separation");
    for (auto p:g.positions) {
        const auto d=detail::operator-(detail::point(m,p),Vec3f{2,2,3});
        expect(std::abs(detail::dot(d,d)-4.f)<1.e-4f,"medium changed world-space hull");
    }
    auto copies=tmp.write("shape.pbrt",R"(WorldBegin
        Include "data.pbrt"
        ObjectBegin "bubble"
            MediumInterface "fog" ""
            Material "interface"
            Shape "sphere"
        ObjectEnd
        ObjectInstance "bubble"
        Translate 0 3 0
        ObjectInstance "bubble"
        )");
    auto instances=session.load_pbrt_file(copies,{.radial_segments=16});
    expect_success(instances);
    expect(instances.stats.volume_grids==1 && instances.stats.volume_instances==2 &&
           instances.stats.volume_payload_bytes==24 && instances.stats.volume_instance_bytes==48,
           "volume payload storage and instance estimates must remain distinct");
}

void procedural_field() {
    namespace cloud=psycles::render::shaders::cloud;
    Scratch tmp;
    PbrtSceneSession session;
    auto entry=tmp.write("procedural.pbrt",R"(WorldBegin
        MakeNamedMedium "field" "string type" "cloud" "float density" 2
            "float frequency" 5 "float wispiness" 1
            "rgb sigma_a" [.01 .01 .01] "rgb sigma_s" [10 10 10]
        MediumInterface "field" ""
        Material "interface"
        Translate .5 .5 .5
        Shape "sphere"
        )");
    const auto r=session.load_pbrt_file(entry,{.radial_segments=16});
    expect_success(r);
    const auto &field=session.snapshot().geometries.begin()->second.volume_grids.at(0);
    expect(r.stats.volume_grids==1 && r.stats.volume_instances==1 && r.stats.volume_payload_bytes==12 &&
           r.stats.volume_instance_bytes==12,"procedural volume planning inventory");
    expect(field.format==VolumeGridFormat::procedural_cloud && field.name=="density" &&
           field.payload.size()==3*sizeof(float),"continuous field must not bake a grid");
    const cloud::Host ops{};
    expect(cloud::evaluate(ops,.2f,0.f,.3f,2.f,5.f,1.f)==1.f &&
           cloud::evaluate(ops,.3f,1.f,.5f,2.f,5.f,1.f)==0.f,"altitude clamp");
    expect(cloud::evaluate(ops,.2f,.25f,.3f,0.f,5.f,0.f)==.5f,"clear floor");
}

void film_chromaticity() {
    namespace film=psycles::render::sensors;
    const film::HostSelect pick;
    FilmSampleLimit policy{.max_component=1.f};
    expect(policy.mode==FilmSampleLimit::Mode::sensor && policy.scratch_planes()==1,
           "sensor mode uses one temporary plane");
    policy.mode=FilmSampleLimit::Mode::hue;
    expect(policy.scratch_planes()==2,"hue mode reserves its history");
    const auto y=[](Vec3f a) { return film::luminance(a.x,a.y,a.z); };
    const auto peak=[](Vec3f a) { return std::max({a.x,a.y,a.z}); };
    const auto test=[&](std::vector<Vec3f> samples,float cap) {
        Vec3f raw{},sensor{};
        float retained=-1.f;
        unsigned count=0;
        for (const auto c:samples) {
            const float s=peak(c)>cap ? cap/peak(c):1.f;
            expect(s==film::scale_to_limit(peak(c),cap,pick),"sensor response");
            const auto previous=y(raw);
            raw={raw.x+c.x,raw.y+c.y,raw.z+c.z};
            sensor={sensor.x+s*c.x,sensor.y+s*c.y,sensor.z+s*c.z};
            retained=film::retained_luminance(retained,previous,y(c),s,pick);
            const float bound=cap*float(++count);
            const float gain=film::pixel_gain(retained,y(raw),peak(raw),bound,pick);
            const float target=y(raw)>0 ? y(sensor)/y(raw):1.f;
            const auto reference=std::min(target,peak(raw)>bound ? bound/peak(raw):1.f);
            expect(std::isfinite(gain) && gain>=0.f && gain<=1.f &&
                   std::abs(gain-reference)<2.e-6f && gain*peak(raw)<=bound+2.e-5f,
                   "hue, energy and sensor ceiling at every prefix");
            if (retained<0.f) { expect(gain==1.f,"unlimited pixel changed"); }
        }
        return std::pair{raw,sensor};
    };
    // A bright red sample and a dim green sample lose different fractions
    // of power when capped separately. Preserve their joint hue instead.
    const auto [raw,limited]=test({{6,0,0},{0,1,0}},1);
    expect(raw.x==6 && raw.y==1 && limited.x==limited.y,
           "fixture must distinguish chromaticity from independent samples");
    test({{0,1,0},{6,0,0}},1);
    test({{0,0,0},{0,0,0}},0);
    test({{0,0,0},{2,1,1}},0);
    test({{.1f,.2f,.3f},{.2f,.2f,.2f},{10,1,1}},.5f);
    test({{-.1f,.5f,.25f},{1,2,-.3f},{.125f,.0625f,.25f}},.7f);
    test({{1,1,1},{1.e7f,0,0}},4);
}

void consistent_sample_limit() {
    namespace film=psycles::render::sensors;
    using S=film::Sensor<float>;
    const film::HostSelect pick;
    FilmSampleLimit limit{.max_component=1.f};
    limit.mode=FilmSampleLimit::Mode::consistent;
    expect(limit.scratch_planes()==2,"consistent mode needs one residual plane");
    const auto score=[&](const std::vector<S> &samples,float cap,unsigned batch) {
        S bounded{},mean{};
        float centered=0.f;
        double ref_q=0;
        double rx=0,ry=0,rz=0;
        const auto norm=[](S v){return double(v.x)*v.x+double(v.y)*v.y+double(v.z)*v.z;};
        const auto scale=[](S v,float a){return S{v.x*a,v.y*a,v.z*a};};
        const auto add=[](S a,S b){return S{a.x+b.x,a.y+b.y,a.z+b.z};};
        unsigned n=0;
        float w=0.f;
        for (const auto sample:samples) {
            ++n;
            const auto c=film::scale_to_limit(film::peak(sample,pick),cap,pick);
            bounded=add(bounded,scale(sample,c));
            const auto delta=scale(sample,1.f-c);
            const auto old=mean;
            mean=add(old,scale(add(delta,scale(old,-1.f)),1.f/float(n)));
            centered=film::add_moment(centered,old,delta,film::peak(mean,pick),float(n),pick);
            rx+=delta.x; ry+=delta.y; rz+=delta.z;
            ref_q+=norm(delta);
            if (n%batch!=0 && n!=samples.size()) { continue; }
            const auto s=rx*rx+ry*ry+rz*rz;
            const auto u=norm(bounded);
            double exact=0.;
            if (n>1 && s>0.) {
                const auto v=std::max(0.,(n*ref_q-s)/(n-1));
                if (u+v>0.) { exact=std::clamp(1.-v/s,0.,1.)*(u/(u+v)); }
            }
            w=film::recovery_weight(scale(bounded,1.f/float(n)),mean,centered,float(n),pick);
            expect(std::isfinite(w) && w>=0.f && w<=1.f &&
                   std::abs(w-exact)<2.e-5,"consistent weight differs from double oracle");
        }
        return w;
    };
    expect(score({{.5f,.2f,0},{.9f,.3f,.1f}},1,1)==0,"no excess");
    expect(score({{8,1,0}},1,1)==0,"one sample");
    expect(score({{0,0,0},{2,1,0},{0,0,0}},1,1)==0,"isolated excess");
    expect(score({{8,0,0},{0,8,0}},1,1)==0,"orthogonal excess");
    expect(score({{4,2,1},{4,2,1}},1,1)==1,"identical excess");
    expect(score({{1000,500,200},{1000,500,200},{1000,500,200}},1,1)==1,
           "constant high radiance must not acquire variance");
    expect(score({{1.e30f,5.e29f,0},{1.e30f,5.e29f,0}},1.e29f,1)==1,
           "large identical sensor values");
    expect(score({{.1f,.1f,.1f},{1.e30f,2.e30f,0},{.1f,.1f,.1f}},1,1)==0,
           "large isolated excess");
    const std::vector<S> mixed={{1,4,2},{0,0,0},{2,3,6},{7,2,1},{.2f,.9f,.8f},{0,0,0}};
    const auto w=score(mixed,1,1);
    expect(w>0 && w<1 && w==score(mixed,1,3) && w==score(mixed,1,6),
           "progressive resolve changed the sufficient statistics");
    expect(score({{4,2,1},{4,2,1},{0,0,0}},1,1)<1,"zero sample must count");
}

void reconstruction() {
    using psycles::render::sensors::make_pixel_filter_table;
    const auto table=make_pixel_filter_table(PixelFilter::edge_subtracted_gaussian,1.5f,.5f);
    using psycles::render::sensors::sample_piecewise_filter;
    using psycles::render::sensors::filter_cdf_begin;
    expect(table[0]==48.f && sample_piecewise_filter(table,0.f)==-1.f &&
           sample_piecewise_filter(table,1.f)==2.f,"Gaussian support or half-pixel shift");
    double second=0.;
    for (unsigned i=0;i<48;++i) {
        const float lo=table[filter_cdf_begin+i],hi=table[filter_cdf_begin+i+1];
        expect(lo<hi,"collapsed default Gaussian CDF interval");
        const double a=sample_piecewise_filter(table,lo)-.5;
        const double b=sample_piecewise_filter(table,hi)-.5;
        expect(std::abs(a-(i/16.-1.5))<1.e-6 && std::abs(b-((i+1.)/16.-1.5))<1.e-6,
               "piecewise sampling interpolated across a CDF boundary");
        second+=(hi-lo)*(a*a+a*b+b*b)/3.;
    }
    // Independent midpoint integration of 48 constant 1/16-pixel bins.
    // The support-edge subtraction is observable in the second moment.
    double norm=0.,target=0.;
    constexpr double dx=1./16.;
    for (int i=-24;i<24;++i) {
        const double p=(i+.5)*dx;
        const double m=std::exp(-2*p*p)-std::exp(-4.5);
        norm+=m;
        target+=m*(p*p+dx*dx/12.);
    }
    expect(std::abs(second-target/norm)<1.e-7,"Gaussian sample variance");
    const auto broad=make_pixel_filter_table(PixelFilter::edge_subtracted_gaussian,1.5f,.75f);
    expect(sample_piecewise_filter(broad,.25f)<sample_piecewise_filter(table,.25f) &&
           sample_piecewise_filter(broad,1.f)==sample_piecewise_filter(table,1.f),
           "filter radius and sigma conflated");
    const auto legacy=make_pixel_filter_table(PixelFilter::truncated_gaussian,1.5f);
    expect(legacy.front()==-.5f && legacy.back()==1.5f,"changed SMS reconstruction support");
    Scratch tmp;
    PbrtSceneSession session;
    const auto read=[&](const char *directive) {
        return session.load_pbrt_file(tmp.write("shape.pbrt",std::string{directive}+"\nWorldBegin\n"),
                                      {.parse_only=true});
    };
    const auto defaults=read("");
    expect_success(defaults);
    expect(!defaults.settings.sample_limit,"implicit sample limit");
    const auto capped=read(R"(Film "rgb" "float iso" 40 "float maxcomponentvalue" 20)");
    expect_success(capped);
    expect(capped.settings.sample_limit && capped.settings.sample_limit->max_component==20.f &&
           std::abs(capped.settings.sample_limit->green.y-.71515077f)<1.e-6f,
           "sensor max component must be resolved in exposed XYZ");
    expect(!read(R"(Film "rgb" "float maxcomponentvalue" -2)").ok,
           "negative sensor saturation");
    const auto nikon=read(R"(Film "rgb" "string sensor" "nikon_d850" "float whitebalance" 5000 "float maxcomponentvalue" 10)");
    expect_success(nikon);
    const auto &n=nikon.settings;
    expect(n.sensor=="nikon_d850" && n.white_balance==5000.f && !n.interpolated_calibration &&
           n.detector && n.detector->sensitivity.size()==471 && n.sample_limit &&
           std::abs(n.detector->to_rgb[0].x-3.572983265f)<1.e-6f,
           "pinned measured channel lookup");
    const Vec3f sensor{.1f,.23f,.05f};
    const auto &m=n.detector->to_rgb;
    const Vec3f rgb{detail::dot(m[0],sensor),detail::dot(m[1],sensor),detail::dot(m[2],sensor)};
    expect(std::abs(detail::dot(n.sample_limit->red,rgb)-sensor.x)<1.e-6f &&
           std::abs(detail::dot(n.sample_limit->green,rgb)-sensor.y)<1.e-6f &&
           std::abs(detail::dot(n.sample_limit->blue,rgb)-sensor.z)<1.e-6f,
           "recover the sensor response before applying saturation");
    const auto canon=read(R"(Film "gbuffer" "string sensor" "canon_eos_100d" "float iso" 150)");
    expect_success(canon);
    expect(canon.settings.detector && canon.settings.white_balance==6500.f &&
           canon.settings.exposure==1.5f && !canon.settings.interpolated_calibration &&
           std::abs(canon.settings.detector->to_rgb[0].x-4.72185564f)<1.e-6f,
           "physical sensor defaults to white balance at 6500K");
    const auto custom_cie=read(R"(Film "rgb" "float whitebalance" 5000)");
    expect_success(custom_cie);
    expect(custom_cie.settings.detector && custom_cie.settings.detector->sensitivity.empty() &&
           std::abs(custom_cie.settings.detector->to_rgb[0].x-3.133836508f)<1.e-6f,
           "white balanced CIE keeps its sensitivity functions");
    expect(!read(R"(Film "rgb" "string sensor" "missing-profile")").ok,"unknown sensor accepted");
    expect(!read(R"(Film "rgb" "float whitebalance" 28000)").ok,"temperature extrapolation");

    expect(defaults.settings.filter=="gaussian" && defaults.settings.filter_radius==1.5f &&
           defaults.settings.filter_sigma==.5f,"default filter semantics");
    const auto custom=read(R"(PixelFilter "gaussian" "float xradius" 1 "float yradius" 1 "float sigma" .35)");
    expect_success(custom);
    expect(custom.settings.filter_radius==1.f && custom.settings.filter_sigma==.35f,"custom sigma");
    const auto box=read(R"(PixelFilter "box")");
    expect_success(box);
    expect(box.settings.filter_radius==.5f,"box support");
    expect(!read(R"(PixelFilter "gaussian" "float xradius" 2)").ok,"unequal filter radii");
    expect(!read(R"(PixelFilter "gaussian" "float sigma" 0)").ok,"nonpositive sigma");
}

void errors() {
    Scratch tmp;
    PbrtSceneSession session;
    for (const char *body:{
             R"(Shape "plymesh" "string filename" "absent.ply")",
             R"(Include "bad.pbrt")",
             R"(ObjectInstance "undefined")",
             R"(NamedMaterial "undefined" Shape "disk")",
             R"(Material "unknown" Shape "disk")",
             R"(Material "diffuse" "float typo" .1 Shape "disk")",
             R"(AttributeBegin Shape "disk")",
             R"(Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0] "integer indices" [0 1 3])",
             R"(Texture "t" "float" "scale" "texture tex" "t" Material "dielectric" "texture roughness" "t" Shape "disk")"}) {
        auto f=tmp.write("bad.pbrt",std::string("WorldBegin\n")+body);
        const auto r=session.load_pbrt_file(f);
        expect(!r.ok && !r.diagnostics.empty(),std::string("missing error for ")+body);
    }
}

void geometry() {
    Scratch tmp;
    PbrtSceneSession session;
    auto f=tmp.write("shape.pbrt",R"(WorldBegin
        AttributeBegin NamedMaterial "unused" AttributeEnd
        AttributeBegin
            ReverseOrientation
            Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0] "integer indices" [0 1 2]
                "point2 uv" [0 0 1 0 0 1] "normal N" [0 0 1 0 0 1 0 0 1]
        AttributeEnd
        Material "hair"
        Shape "curve" "string basis" "bezier" "string type" "cylinder"
            "point3 P" [0 0 0 1 0 0 1 1 0 2 1 0] "float width0" .2 "float width1" .02
    )");
    auto r=session.load_pbrt_file(f);
    expect_success(r);
    const auto &mesh=session.snapshot().geometries.begin()->second;
    expect(mesh.triangles.front()[1]==2 && mesh.normals.values.front().z==-1,"reverse winding and normals");
    expect(r.stats.strands==1 && r.stats.spans==1 && r.stats.placements==2,"Bezier curve binding");
}

void shading_orientation() {
    Scratch tmp;
    PbrtSceneSession session;
    auto f=tmp.write("orientation.pbrt",R"(WorldBegin
        Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0]
            "normal N" [0 0 -1 0 0 -1 0 0 -1]
        ReverseOrientation
        Shape "trianglemesh" "point3 P" [0 0 1 1 0 1 0 1 1]
            "normal N" [0 0 -1 0 0 -1 0 0 -1]
        Shape "trianglemesh" "point3 P" [0 0 2 1 0 2 0 1 2]
    )");
    expect_success(session.load_pbrt_file(f));
    const auto &meshes=session.snapshot().geometries;
    expect(meshes.size()==3u,"orientation shape count");
    auto it=meshes.begin();
    const auto &a=(it++)->second;
    const auto &b=(it++)->second;
    const auto &c=it->second;
    expect(a.authoritative_vertex_normals && b.authoritative_vertex_normals &&
           !c.authoritative_vertex_normals, "vertex normal interpolation policy");
    expect(a.triangles[0][1]==2 && a.normals.values[0].z==-1.f &&
           a.uv.values[1].y==1.f && a.uv.values[2].y==0.f,
           "orient winding to vertex normals and preserve default corner UVs");
    expect(b.triangles[0][1]==1 && b.normals.values[0].z==1.f &&
           b.uv.values[1].y==0.f && b.uv.values[2].y==1.f,
           "ReverseOrientation applied twice on opposing normals");
    expect(c.triangles[0][1]==2 && c.normals.values.empty(),
           "face-only winding no longer follows ReverseOrientation");
}

void subdivision() {
    TriangleMeshDesc m;
    m.positions={{0,0,0},{1,0,0},{0,1,0}};
    m.triangles={{0,1,2}};
    detail::loop_subdivide(m,1u);
    expect(m.triangles.size()==4 && m.positions.size()==6,"Loop refinement size");
    expect(std::abs(m.positions[0].x-.175f)<1.e-6f && std::abs(m.normals.values.at(0).z+.148750007f)<1.e-6f,"Loop boundary limit");
    TriangleMeshDesc tet;
    tet.positions={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    tet.triangles={{0,2,1},{0,1,3},{1,2,3},{0,3,2}};
    detail::loop_subdivide(tet,1u);
    expect(tet.triangles.size()==16 && tet.positions.size()==10,"Loop shared closed edges");
    // Independent LoopSubdivide probe, pbrt-v4 b606ad9, level 1.
    const auto n=tet.normals.values.at(0);
    expect(std::abs(n.x-.018418087f)<1.e-6f &&
           std::abs(n.y-.018418081f)<1.e-6f &&
           std::abs(n.z-.018418077f)<1.e-6f,"Loop interior normal direction and magnitude");
    TriangleMeshDesc open;
    open.positions={{0,0,0},{2,0,0},{1,1,0},{0,1,1},{-1,1,0},{-2,0,0}};
    open.triangles={{0,1,2},{0,2,3},{0,3,4},{0,4,5}};
    detail::loop_subdivide(open,1u);
    const auto edge=open.normals.values[0];
    expect(std::abs(edge.x)<1.e-6f && std::abs(edge.y-.607314944f)<2.e-6f &&
           std::abs(edge.z+1.40078068f)<2.e-6f,"Loop open fan normal");
    TriangleMeshDesc fans;
    fans.positions={{0,0,0},{1,0,0},{0,1,0},{-1,0,0},{0,-1,0}};
    fans.triangles={{0,1,2},{0,3,4}};
    expect(detail::loop_subdivide(fans,1)==1 && fans.triangles.size()==8,"separate disconnected vertex fans");
}

void displacement() {
    TriangleMeshDesc m;
    m.positions={{0,0,0},{1,0,0},{0,1,0},{1,1,0}};
    m.uv.values={{0,0},{1,0},{0,1},{1,1}};
    m.triangles={{0,1,2},{2,1,3}};
    detail::Import job;
    detail::Entity tex{"constant"};
    tex.params.values["value"]={.type="float",.nums={.125f}};
    job.textures.emplace("float:height",std::move(tex));
    detail::displace(job,m,"height",1.1f);
    expect(m.triangles.size()==4 && m.positions.size()==5,"longest edge split shared by adjacent faces");
    expect(m.positions.back().z==.125f && m.uv.values.back().x==.5f && m.normals.values.back().z==1.f,
           "displacement, UV interpolation and normal reconstruction");
}

void bump_parameterization() {
    Scratch tmp;
    const auto entry=tmp.write("bump.pbrt",R"(Sampler "halton" "integer pixelsamples" 16
        WorldBegin
        Texture "h" "float" "checkerboard" "integer dimension" 2
        Material "diffuse" "texture displacement" "h"
        Shape "trianglemesh" "point3 P" [0 0 0  2 0 0  1 1 0]
            "point2 uv" [0 0  0 1  1 0] "normal N" [0 0 1  0 0 1  0 .6 .8]
    )");
    const auto check=[&](std::uint32_t spp,float step) {
        PbrtSceneSession session;
        expect_success(session.load_pbrt_file(entry,{.bump_samples=spp}));
        const auto &s=session.snapshot();
        const auto id=s.geometries.begin()->second.material_slots.front();
        const auto &graph=s.materials.at(id).shader;
        std::set<std::string> used;
        int scales=0;
        for (const auto &node:graph.nodes()) {
            expect(node.type!="psycles.bump","smooth triangles need the UV stencil");
            for (const auto &[name,input]:node.inputs) {
                if (input.source) { used.insert(input.source->socket); }
            }
            if (node.type=="psycles.math.cycles" &&
                std::get<std::string>(node.properties.at("Operation").value)=="MULTIPLY") {
                const auto &a=node.inputs.at("A").source;
                const auto &v=node.inputs.at("B").value;
                if (a && (a->socket=="X" || a->socket=="Y") && v &&
                    std::get<float>(v->value)==step) { ++scales; }
            }
        }
        for (auto name:{"Footprint","dPdu","dNdu","dNdv"}) {
            expect(used.contains(name),std::string("missing bump input ")+name);
        }
        expect(scales==2,"effective sample count should scale both bump directions");
    };
    check(0u,.25f);
    check(4u,.5f);
    check(1024u,.125f);
}

void reflectance() {
    Scratch tmp;
    auto entry=tmp.write("shape.pbrt",R"(WorldBegin
        Material "conductor" "rgb reflectance" [.4 .5 .6]
        Shape "sphere"
        Texture "board" "spectrum" "checkerboard" "integer dimension" 2
        Material "conductor" "texture reflectance" "board"
        Translate 3 0 0
        Shape "sphere")");
    PbrtSceneSession session;
    expect_success(session.load_pbrt_file(entry,{.radial_segments=8}));
}

void measured() {
    // Self-contained 2x2 tables. The conditional x densities are 2x and
    // 2(1-x), so their warps and the resulting proposal are analytic.
    struct Field {
        std::string key;
        std::vector<unsigned> shape;
        std::vector<float> values;
        unsigned type=10u;
    };
    const std::vector<Field> fields={
        {"description",{1},{65},1u}, {"jacobian",{1},{1},1u},
        {"phi_i",{1},{0}}, {"theta_i",{2},{0,1.571f}},
        {"wavelengths",{3},{460,550,610}},
        {"ndf",{2,2},{2,2,2,2}}, {"sigma",{2,2},{1,1,1,1}},
        {"vndf",{1,2,2,2},{0,2,0,2,0,2,0,2}},
        {"luminance",{1,2,2,2},{2,0,2,0,2,0,2,0}},
        {"spectra",{1,2,3,2,2},{.2f,.2f,.2f,.2f,.4f,.4f,.4f,.4f,.8f,.8f,.8f,.8f,
                                 .2f,.2f,.2f,.2f,.4f,.4f,.4f,.4f,.8f,.8f,.8f,.8f}}
    };
    const auto path=fs::temp_directory_path()/("psycles-brdf-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".bsdf");
    struct Cleanup { fs::path file; ~Cleanup(){std::error_code ec; fs::remove(file,ec);} } cleanup{path};
    std::ofstream f(path,std::ios::binary);
    auto emit=[&](std::uint64_t v,unsigned n){
        for (unsigned i=0;i<n;++i) { f.put(static_cast<char>((v>>(8*i))&255u)); }
    };
    f.write("tensor_file",12); emit(1,2); emit(fields.size(),4);
    std::size_t offset=18;
    for (const auto &a:fields) { offset+=13+a.key.size()+a.shape.size()*8; }
    for (const auto &a:fields) {
        emit(a.key.size(),2); f<<a.key; emit(a.shape.size(),2); emit(a.type,1); emit(offset,8);
        for (auto n:a.shape) { emit(n,8); }
        offset+=(a.type==1 ? 1:4)*a.values.size();
    }
    for (const auto &a:fields) {
        for (float v:a.values) {
            if (a.type==1u) { emit(static_cast<unsigned>(v),1); }
            else { emit(std::bit_cast<std::uint32_t>(v),4); }
        }
    }
    f.close();
    auto data=detail::read_measured(path);
    expect(measured_brdf::valid_table(data),"valid measured table");
    const auto old=data[measured_brdf::visible_width];
    data[measured_brdf::visible_width]=0.f;
    expect(!measured_brdf::valid_table(data),"reject invalid measured grid before upload");
    data[measured_brdf::visible_width]=old;
    Scratch tmp;
    auto entry=tmp.write("shape.pbrt","WorldBegin\nMaterial \"measured\" \"string filename\" \""+
                         path.generic_string()+"\"\nShape \"sphere\"\n");
    PbrtSceneSession session;
    expect_success(session.load_pbrt_file(entry,{.radial_segments=8}));
    expect(session.snapshot().measured_brdf_tables && *session.snapshot().measured_brdf_tables==data,
           "measured graph binds complete tensor");
    psycles::test_support::ScalarMeasured model({data},.4f);
    // A self-consistent RGB prefix still lacks the samples needed by spectral paths.
    auto incomplete=data;
    incomplete.resize(model.spectrum_offset());
    incomplete[measured_brdf::length]=float(incomplete.size());
    expect(!measured_brdf::valid_table(incomplete),"reject RGB-only measured records before upload");
    auto near=[](float a,float b){return std::abs(a-b)<1.e-5f;};
    for (int i=1;i<=64;++i) {
        const float x=float(i)/65.f;
        const auto d=model.draw({x,.6f});
        const float u=1.f-std::sqrt(1.f-x),h=std::sqrt(u);
        expect(near(u,d.parameter.x) && near(h,d.normal.x) && near(d.normal.y,.6f),"measured warp");
        expect(near(d.density,4.f*(1.f-u)*h),"measured product density");
        const auto a=model.sampled(d,{.25f,.5f},.5f,.8f);
        const auto b=model.eval(d.normal,{.25f,.5f},.5f,.8f);
        expect(near(a.pdf,b.pdf) && near(a.pdf,d.density/(4.f*.8f*19.739209f*h*.5f)),"measured Jacobian");
        expect(near(b.r,.4f) && near(b.g,.2f) && near(b.b,.1f),"measured f times cosine");
    }
    fs::resize_file(path,offset-1);
    bool rejected=false;
    try { static_cast<void>(detail::read_measured(path)); }
    catch (const std::runtime_error &) { rejected=true; }
    expect(rejected,"truncated measured BRDF must fail");
}

void emitter_color_spaces() {
    using Space=psycles::io::LinearLightSpace;
    Scratch tmp;
    const auto check=[&](const std::string &name,Space expected) {
        const auto file=tmp.write("rgb-source.pbrt",
            "WorldBegin\nColorSpace \""+name+"\"\n"
            "LightSource \"infinite\" \"rgb L\" [3 .18 .7]\n"
            "AreaLightSource \"diffuse\" \"rgb L\" [3 .18 .7]\n"
            "Shape \"trianglemesh\" \"point3 P\" [3 5 2 4 5 2 4 6 2] \"integer indices\" [0 1 2]\n");
        PbrtSceneSession session;
        expect_success(session.load_pbrt_file(file));
        const auto &s=session.snapshot();
        unsigned worlds=0, emitters=0;
        for (const auto &[id,m]:s.materials) {
            for (const auto &node:m.shader.nodes()) {
                if (node.type!="psycles.color.source_illuminant") { continue; }
                const auto profile=std::get<std::uint64_t>(node.properties.at("Space").value);
                const auto rgb=std::get<Vec3f>(node.inputs.at("Color").value.value().value);
                expect(profile==static_cast<std::uint64_t>(expected),"wrong source spectrum table");
                expect(rgb.x==3.f && rgb.y==.18f && rgb.z==.7f,"lost native HDR emitter colour");
                if (id==s.world_shader) { ++worlds; } else { ++emitters; }
            }
        }
        expect(worlds==1 && emitters==1,"both uniform and area lights require a native illuminant");
    };
    check("srgb",Space::rec709);
    check("rec2020",Space::rec2020);
    check("dci-p3",Space::display_p3);
    check("aces2065-1",Space::aces2065_1);
}

// A window turns constant optical radiance into one environment texel.
// Check the actual lowered background and mask inputs, before transport.
void portal_photometry() {
    Scratch tmp;
    const auto luminance = [&](const std::string &parameters, bool portal) {
        const auto file=tmp.write("emitter.pbrt",std::string{"WorldBegin\nLightSource \"infinite\" "}+
            parameters+(portal?" \"point3 portal\" [-5 -5 0 -5 5 0 5 5 0 5 -5 0]":"")+
            "\nShape \"trianglemesh\" \"point3 P\" [3 5 2 4 5 2 4 6 2] \"integer indices\" [0 1 2]\n");
        PbrtSceneSession session;
        expect_success(session.load_pbrt_file(file));
        const auto &s=session.snapshot();
        expect(s.world_shader.has_value(),"missing environment");
        std::optional<Vec3f> color;
        std::optional<float> strength;
        for (const auto &node:s.materials.at(*s.world_shader).shader.nodes()) {
            if (portal && node.type=="psycles.color.mix") {
                color=std::get<Vec3f>(node.inputs.at("A").value.value().value);
            }
            if (node.type=="psycles.closure.background") {
                strength=std::get<float>(node.inputs.at("Strength").value.value().value);
                if (!portal) { color=std::get<Vec3f>(node.inputs.at("Color").value.value().value); }
            }
        }
        expect(color && strength,"missing portal input or light strength");
        return *strength*(.2126736939f*color->x+.7151507735f*color->y+.0721748322f*color->z);
    };
    // PBRT-v4 b606ad99, central rays at 512 spp. The blackbody values
    // also follow from the 1 nm CIE integral of peak-normalized Planck radiance.
    const std::string day=R"("blackbody L" 6500 "float scale" 7.5)";
    expect(std::abs(luminance(day,false)-7.5f)<.004f,"uniform light normalized by photometric power");
    expect(std::abs(luminance(day,true)-6.6442f)<.003f,"portal must preserve blackbody radiance");
    expect(std::abs(luminance(R"("blackbody L" 3000)",true)-.41602f)<.0005f,"warm portal radiance");
    const std::string spd=R"("spectrum L" [360 .25 830 .25])";
    expect(std::abs(luminance(spd,true)-.25f)<.0001f &&
           std::abs(luminance(spd,false)-1.f)<.001f,"sampled power is independent of chromaticity");
    expect(std::abs(luminance(R"("rgb L" [.4 .4 .4])",true)-.4f)<.0001f,"preserve neutral RGB power");
    const std::string lux=R"("blackbody L" 6500 "float illuminance" 25)";
    expect(std::abs(luminance(lux,true)-3.97887f)<.001f &&
           std::abs(luminance(lux,false)-7.95775f)<.004f,"single-texel hemisphere quadrature");
}

void portals(const fs::path &entry) {
    using psycles::render::shaders::environment_portal_visible;
    const Vec3f o{.1f,.2f,-2.f};
    expect(environment_portal_visible(o,Vec3f{0,0,1}),"normal portal ray");
    expect(!environment_portal_visible(o,Vec3f{.5f,0,1}),"off-axis outside aperture");
    expect(!environment_portal_visible(o,Vec3f{1,0,0}),"parallel ray");
    expect(!environment_portal_visible(Vec3f{0,0,1},Vec3f{0,0,-1}),"wrong side");
    expect(environment_portal_visible(Vec3f{0,0,-2},Vec3f{1,1,2}),"inclusive portal edge");
    PbrtSceneSession session;
    expect_success(session.load_pbrt_file(entry));
    const auto &s=session.snapshot();
    expect(s.world_shader && s.lights.size()==2,"two sampling portals");
    unsigned masks=0;
    for (const auto &node:s.materials.at(*s.world_shader).shader.nodes()) {
        if (node.type=="psycles.environment.portal") { ++masks; }
    }
    expect(masks==2,"each environment closure has a separate support mask");
}

void direction() {
    using detail::equal_area_coordinates;
    const auto z=equal_area_coordinates({0,0,1});
    const auto x=equal_area_coordinates({1,0,0});
    const auto y=equal_area_coordinates({0,-1,0});
    expect(z.x==.5f && z.y==.5f && x.x==1 && x.y==.5f && y.x==.5f && y.y==0,"equal-area axes");
    auto uv=equal_area_coordinates(detail::unit({-3,1,-2}));
    expect(uv.x<.2f && uv.y>.5f,"equal-area reflected octant");
}
} // namespace

int main(int argc,char **argv) try {
    if (argc==4 && std::string_view(argv[1])=="--check-blocks") {
        check_asset(fs::absolute(argv[2]),std::uint32_t(std::stoul(argv[3])));
        return 0;
    }
    expect(argc==2,"usage: psycles_bridge_pbrt_tests <entry.pbrt>");
    nested(fs::absolute(argv[1]));
    compound_lens(fs::absolute(argv[1]).parent_path().parent_path()/"realistic.pbrt");
    extended_lens(fs::absolute(argv[1]).parent_path().parent_path());
    geometry();
    shading_orientation();
    split_blocks();
    spatial_blocks();
    spatial_frame();
    volume();
    procedural_field();
    errors();
    film_chromaticity();
    consistent_sample_limit();
    reconstruction();
    subdivision();
    displacement();
    bump_parameterization();
    reflectance();
    measured();
    portals(fs::absolute(argv[1]).parent_path().parent_path()/"portals.pbrt");
    emitter_color_spaces();
    portal_photometry();
    direction();
    std::cout<<"native PBRT-v4 contract checks passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
