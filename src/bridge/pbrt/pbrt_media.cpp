#include "pbrt_import.h"

#include <cstring>
#include <limits>
#include <span>

#ifdef PSYCLES_PBRT_WITH_NANOVDB
#include <nanovdb/util/IO.h>
#endif

namespace psycles::frontend_pbrt::detail {
namespace {

using Dims = std::array<unsigned,3>;

VolumeGridDesc volume_grid(std::string name, Dims size, Vec3f lo, Vec3f hi) {
    VolumeGridDesc d;
    d.name=std::move(name);
    d.format=VolumeGridFormat::dense_float32;
    d.bounds_min=lo;
    d.bounds_max=hi;
    if (!(hi.x>lo.x && hi.y>lo.y && hi.z>lo.z)) { throw std::runtime_error("empty volume bounds"); }
    std::size_t n=1;
    for (auto v : size) {
        if (!v || v>std::numeric_limits<std::uint32_t>::max()/n) {
            throw std::runtime_error("volume exceeds shared 32-bit voxel address range");
        }
        n*=v;
    }
    const std::array<unsigned,4> header{size[0],size[1],size[2],1u};
    d.payload.resize(16u+sizeof(float)*n);
    std::memcpy(d.payload.data(),header.data(),16u);
    const auto v=(hi-lo)*Vec3f{1.f/size[0],1.f/size[1],1.f/size[2]};
    d.index_to_object=frame({v.x,0,0},{0,v.y,0},{0,0,v.z},lo+v*.5f);
    return d;
}

void grid_medium(Import &job, TriangleMeshDesc &m, const Entity &e, const std::string &medium) {
    const auto &p=e.params;
    const auto lo=p.vec("p0"),hi=p.vec("p1",{1,1,1});
    if (e.type=="cloud") {
        if (!(hi.x>lo.x && hi.y>lo.y && hi.z>lo.z)) { job.fail("empty volume bounds"); }
        const std::array params{p.number("density",1),p.number("frequency",5),p.number("wispiness",1)};
        for (const auto x:params) {
            if (!std::isfinite(x)) { job.fail("nonfinite procedural cloud parameter"); }
        }
        VolumeGridDesc field;
        field.name="density";
        field.format=VolumeGridFormat::procedural_cloud;
        field.bounds_min=lo;
        field.bounds_max=hi;
        field.payload.resize(sizeof(params));
        std::memcpy(field.payload.data(),params.data(),sizeof(params));
        m.volume_grids.push_back(std::move(field));
        return;
    }
    auto dim=[&](const char *key){
        auto n=p.number(key,1);
        if (!(n>=1.f && n<=16777216.f && n==std::floor(n))) { job.fail("invalid grid dimension"); }
        return unsigned(n);
    };
    const Dims dims{dim("nx"),dim("ny"),dim("nz")};
    const auto add=[&](const Value &data,const std::string &name){
        if (data.nums.size()!=std::size_t(dims[0])*dims[1]*dims[2]) {
            job.fail("grid dimensions do not match " + name);
        }
        auto grid=volume_grid(name,dims,lo,hi);
        std::memcpy(grid.payload.data()+16u,data.nums.data(),data.nums.size()*sizeof(float));
        m.volume_grids.push_back(std::move(grid));
    };
    add(p.need("density"),"density");
    if (const auto *temperature=p.get("temperature")) {
        job.thermal_media.emplace(medium);
        add(*temperature,"temperature");
    }
    if (const auto *s=p.get("Lescale"); s && s->nums.size()>1u) {
        job.emissive_media.emplace(medium);
        add(*s,"emission_scale");
    }
}

#ifdef PSYCLES_PBRT_WITH_NANOVDB
void nanovdb_medium(Import &job, TriangleMeshDesc &m, const Entity &e, const std::string &medium) {
    const auto path=job.resolve(e.params.need("filename").text()).string();
    const auto add=[&](const std::string &source, const std::string &target){
        const auto handle=nanovdb::io::readGrid(path,source);
        const auto *g=handle.grid<float>();
        if (!g) { job.fail("missing or non-float NanoVDB grid: "+source); }
        const auto a=g->indexBBox().min(), b=g->indexBBox().max();
        const Dims dims{unsigned(b[0]-a[0]+1),unsigned(b[1]-a[1]+1),unsigned(b[2]-a[2]+1)};
        auto pos=[&](Vec3f p) {
            const auto q=g->indexToWorldF(nanovdb::Vec3<float>(p.x,p.y,p.z));
            return Vec3f{float(q[0]),float(q[1]),float(q[2])};
        };
        const auto base=pos({});
        const auto dx=pos({1,0,0})-base, dy=pos({0,1,0})-base, dz=pos({0,0,1})-base;
        if (dx.y || dx.z || dy.x || dy.z || dz.x || dz.y || dx.x<=0 || dy.y<=0 || dz.z<=0) {
            job.fail("NanoVDB grid with non-axis-aligned index transform");
        }
        const auto lo=pos(Vec3f{float(a[0]),float(a[1]),float(a[2])}-gray(.5f));
        const auto hi=pos(Vec3f{float(b[0]),float(b[1]),float(b[2])}+gray(.5f));
        auto grid=volume_grid(target,dims,lo,hi);
        grid.source_path=path;
        auto access=g->getAccessor();
        std::size_t offset=16u;
        for (int z=a[2];z<=b[2];++z) for(int y=a[1];y<=b[1];++y) for(int x=a[0];x<=b[0];++x) {
            const float v=access.getValue(nanovdb::Coord(x,y,z));
            std::memcpy(grid.payload.data()+offset,&v,sizeof(v));
            offset+=sizeof(v);
        }
        m.volume_grids.push_back(std::move(grid));
    };
    add(e.params.text("gridname","density"),"density");
    const auto temp=e.params.text("temperaturename","temperature");
    if (!temp.empty() && nanovdb::io::hasGrid(path,temp)) {
        add(temp,"temperature");
        job.thermal_media.emplace(medium);
    }
}
#endif

} // namespace

Transform Import::build_media(TriangleMeshDesc &m,const Binding &b,const Transform &shape) {
    if (b.inside==b.outside || b.inside.empty()) { return shape; }
    const auto it=media.find(b.inside);
    if (it==media.end()) { fail("unresolved medium "+b.inside); }
    const auto &e=it->second;
    if (e.type=="homogeneous") { return shape; }
    if (e.type=="uniformgrid" || e.type=="cloud") {
        grid_medium(*this,m,e,b.inside);
    } else if (e.type=="nanovdb") {
#ifdef PSYCLES_PBRT_WITH_NANOVDB
        nanovdb_medium(*this,m,e,b.inside);
#else
        fail("NanoVDB support requires nanovdb/util/IO.h and zlib at build time");
#endif
    } else { fail("unsupported medium "+e.type); }
    // The shared voxel sampler evaluates in object space. Express the boundary
    // in medium space so a transform on MakeNamedMedium is independent of Shape.
    const auto to_medium=e.transform.inverted()*shape;
    if (to_medium.animated()) { fail("relative motion between a grid and its boundary"); }
    const auto inv=inverse(to_medium.start);
    for (auto &p:m.positions) { p=point(to_medium.start,p); }
    for (auto &n:m.normals.values) {
        n=unit({dot(column(inv,0),n),dot(column(inv,1),n),dot(column(inv,2),n)});
    }
    return e.transform;
}

} // namespace psycles::frontend_pbrt::detail
