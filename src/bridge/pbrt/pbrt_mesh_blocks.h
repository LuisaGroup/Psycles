#pragma once

#include "pbrt_import.h"

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace psycles::frontend_pbrt::detail {
namespace mesh_blocks {

// Partition only finalized geometry. The grid is used to choose groups,
// never to quantize a position or to answer an intersection query. Count
// centroids in a fixed-size grid, recursively split occupied cells by
// surface area, and stream the original face IDs into each leaf in source
// order. No per-triangle sort, per-triangle key array or BVH is required.
namespace spatial {
struct Bounds {
    static constexpr float big=std::numeric_limits<float>::max();
    std::array<float,3> lo{big,big,big},hi{-big,-big,-big};
    void include(const Vec3f &v) {
        lo={std::min(lo[0],v.x),std::min(lo[1],v.y),std::min(lo[2],v.z)};
        hi={std::max(hi[0],v.x),std::max(hi[1],v.y),std::max(hi[2],v.z)};
    }
    void merge(const Bounds &b) {
        for (int i=0;i<3;++i) {
            lo[i]=std::min(lo[i],b.lo[i]);
            hi[i]=std::max(hi[i],b.hi[i]);
        }
    }
    double half_area() const {
        const double x=double(hi[0])-lo[0],y=double(hi[1])-lo[1],z=double(hi[2])-lo[2];
        return x*y+(x+y)*z;
    }
};

struct Bin {
    Bounds bounds;
    std::uint32_t count{};
    void merge(const Bin &b) {
        if (b.count) { bounds.merge(b.bounds); count+=b.count; }
    }
    double cost() const { return count ? bounds.half_area()*count:0.; }
};
struct Cell {
    Bin bin;
    std::uint32_t first_block{};
    std::uint32_t emitted{};
};

inline std::vector<PbrtMeshBlock> plan(const TriangleMeshDesc &mesh,std::uint32_t limit) {
    const auto total=mesh.triangles.size();
    if (limit<=1 || total<=limit) { return {}; }
    if (total>std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("spatial block primitive address overflow");
    }
    const auto &pos=mesh.positions;
    Bounds world;
    Bin sequential;
    double baseline=0;
    for (const auto &t:mesh.triangles) {
        for (const auto i:t) {
            if (i>=pos.size()) { throw std::runtime_error("invalid spatial mesh index"); }
            sequential.bounds.include(pos[i]);
        }
        if (++sequential.count==limit) {
            world.merge(sequential.bounds);
            baseline+=sequential.cost();
            sequential={};
        }
    }
    world.merge(sequential.bounds);
    baseline+=sequential.cost();
    if (!(baseline>0)) { return {}; }

    // Small meshes need only a few cells. Cap temporary grid storage at
    // 64^3 cells and reserve at most one occupied-cell index per cell.
    const unsigned bits=total<4096 ? 3u : total<65536 ? 4u : total<1048576 ? 5u:6u;
    const unsigned side=1u<<bits;
    std::vector<Cell> cells(side*side*side);
    std::vector<std::uint32_t> occupied;
    occupied.reserve(std::min(total,cells.size()));
    std::array<double,3> scale{};
    for (int k=0;k<3;++k) {
        const auto extent=double(world.hi[k])-world.lo[k];
        if (extent>0.) { scale[k]=side/(3.*extent); }
    }
    auto index=[&](const auto &t) {
        const auto &a=pos[t[0]],&b=pos[t[1]],&c=pos[t[2]];
        const auto bin=[&](int k,double sum) {
            const auto u=(sum-3.*world.lo[k])*scale[k];
            if (!std::isfinite(u)) { throw std::runtime_error("nonfinite spatial mesh point"); }
            return static_cast<unsigned>(std::clamp(u,0.,double(side-1u)));
        };
        return bin(0,double(a.x)+b.x+c.x) |
              (bin(1,double(a.y)+b.y+c.y)<<bits) |
              (bin(2,double(a.z)+b.z+c.z)<<(2*bits));
    };
    for (const auto &t:mesh.triangles) {
        const auto key=index(t);
        auto &b=cells[key].bin;
        if (b.count++==0u) { occupied.push_back(key); }
        for (const auto i:t) { b.bounds.include(pos[i]); }
    }

    std::vector<PbrtMeshBlock> result;
    double cost=0;
    const auto coord=[&](unsigned key,unsigned axis) { return (key>>(axis*bits))&(side-1u); };
    std::array<Bin,64> bins{},suffix{};
    auto visit=[&](auto &self,std::span<std::uint32_t> ids)->void {
        Bin group;
        for (const auto id:ids) { group.merge(cells[id].bin); }
        if (group.count<=limit || ids.size()==1u) {
            const auto first=std::uint32_t(result.size());
            for (auto id:ids) { cells[id].first_block=first; }
            // A single overfull cell is cut into contiguous chunks below.
            // Its full extent conservatively bounds all those chunks.
            const auto pieces=1u+(group.count-1u)/limit;
            result.resize(result.size()+pieces);
            cost+=group.cost();
            return;
        }
        // Deterministic tie break by axis then plane. Each division reduces
        // the integer grid extent of both subtrees along at least one axis.
        double best=std::numeric_limits<double>::infinity();
        unsigned normal=0,plane=0;
        for (unsigned axis=0;axis<3;++axis) {
            bins.fill({});
            for (auto id:ids) { bins[coord(id,axis)].merge(cells[id].bin); }
            suffix[side-1u]=bins[side-1u];
            for (unsigned k=side-1u;k>0;--k) {
                suffix[k-1u]=suffix[k];
                suffix[k-1u].merge(bins[k-1u]);
            }
            Bin left;
            for (unsigned k=1;k<side;++k) {
                left.merge(bins[k-1u]);
                if (!left.count || !suffix[k].count) { continue; }
                const auto score=left.cost()+suffix[k].cost();
                if (score<best) { normal=axis; plane=k; best=score; }
            }
        }
        const auto mid=std::partition(ids.begin(),ids.end(),
            [&](auto id) { return coord(id,normal)<plane; });
        if (mid==ids.begin() || mid==ids.end()) {
            throw std::runtime_error("invalid spatial cut");
        }
        const auto n=std::size_t(mid-ids.begin());
        self(self,ids.first(n));
        self(self,ids.subspan(n));
    };
    visit(visit,occupied);
    // Preserve the input order when its proxy area bound is already as
    // tight. Also limit run metadata for adversarially interleaved meshes.
    if (cost>=baseline) { return {}; }
    const std::size_t run_budget=std::max<std::size_t>(65536u,total/8u);
    std::size_t runs=0;
    for (std::uint32_t i=0;i<total;++i) {
        auto &cell=cells[index(mesh.triangles[i])];
        auto &block=result.at(cell.first_block+(cell.emitted++)/limit);
        if (block.triangles==0u) { block.first_triangle=i; }
        const auto local=std::uint32_t(block.triangles++);
        const auto &r=block.source_runs;
        if (r.empty() || std::uint64_t(r.back().source)+local-r.back().local!=i) {
            if (++runs>run_budget) { return {}; }
            block.source_runs.push_back({local,i});
        }
    }
    for (auto &b:result) {
        if (b.triangles==0u || b.triangles>limit) { throw std::runtime_error("invalid spatial block size"); }
        if (b.source_runs.size()==1u) { b.source_runs.clear(); }
    }
    return result;
}
} // namespace spatial

// Split after displacement and normal generation, before instancing.
// The same source ranges drive index remapping and every corner/face
// attribute. Point-domain values follow the source vertex indices.
template<class Visit>
void ranges(const PbrtMeshBlock &part,Visit visit) {
    if (part.source_runs.empty()) {
        visit(std::size_t(part.first_triangle),std::size_t(part.triangles));
        return;
    }
    for (std::size_t i=0;i<part.source_runs.size();++i) {
        const auto &r=part.source_runs[i];
        const auto next=i+1u<part.source_runs.size() ? part.source_runs[i+1u].local:part.triangles;
        visit(std::size_t(r.source),std::size_t(next-r.local));
    }
}

template<class T>
std::vector<T> slice(const std::vector<T> &v,const PbrtMeshBlock &part,
                     std::size_t total,std::size_t width=1u) {
    if (v.empty()) { return {}; }
    if (v.size()!=total*width) { throw std::runtime_error("mesh block attribute size mismatch"); }
    std::vector<T> out;
    out.reserve(part.triangles*width);
    ranges(part,[&](std::size_t first,std::size_t count) {
        if (count>total || first>total-count) { throw std::runtime_error("mesh block range overflow"); }
        out.insert(out.end(),v.begin()+first*width,v.begin()+(first+count)*width);
    });
    return out;
}

template<class T>
std::vector<T> gather(const std::vector<T> &v,std::span<const std::uint32_t> indices,
                      std::size_t expected) {
    std::vector<T> values;
    if (v.empty()) { return values; }
    if (v.size()!=expected) { throw std::runtime_error("mesh block point attribute size mismatch"); }
    values.reserve(indices.size());
    for (const auto i:indices) { values.push_back(v[i]); }
    return values;
}

template<class Emit>
void split(TriangleMeshDesc &&mesh,std::uint32_t block_size,bool compact,Emit emit) {
    const auto total=mesh.triangles.size();
    if (!block_size || total<=block_size) { emit(std::move(mesh),PbrtMeshBlock{.triangles=total}); return; }
    if (!mesh.volume_grids.empty() || mesh.refinement || mesh.pointiness_source ||
        mesh.cycles_compat || mesh.uses_adaptive_subdivision) {
        throw std::runtime_error("mesh block split requires a finalized triangle mesh without object-local grid data");
    }
    constexpr auto invalid=std::numeric_limits<std::uint32_t>::max();
    constexpr auto previously_seen=invalid-1u;
    if (mesh.positions.size()>=previously_seen) { throw std::runtime_error("mesh vertex address overflow"); }
    auto plan=compact ? spatial::plan(mesh,block_size):std::vector<PbrtMeshBlock>{};
    std::size_t next=0;
    std::vector<std::uint32_t> remap(mesh.positions.size(),invalid);
    std::vector<std::uint32_t> original;
    original.reserve(std::min(mesh.positions.size(),std::size_t{3u}*block_size));
    for (std::size_t emitted=0;emitted<total;) {
        auto part=plan.empty() ?
            PbrtMeshBlock{.first_triangle=emitted,.triangles=std::min<std::size_t>(block_size,total-emitted)} :
            std::move(plan.at(next++));
        const auto count=std::size_t(part.triangles);
        TriangleMeshDesc block;
        block.name=mesh.name;
        block.triangles.reserve(count);
        original.clear();
        ranges(part,[&](std::size_t first,std::size_t n) {
            for (auto i=first;i<first+n;++i) {
                auto tri=mesh.triangles[i];
                for (auto &vertex:tri) {
                    if (vertex>=remap.size()) { throw std::runtime_error("invalid mesh index in block"); }
                    auto &dst=remap[vertex];
                    if (dst>=previously_seen) {
                        if (original.size()>=previously_seen) { throw std::runtime_error("mesh block index overflow"); }
                        dst=std::uint32_t(original.size());
                        original.push_back(vertex);
                    }
                    vertex=dst;
                }
                block.triangles.push_back(tri);
            }
        });
        if (emitted+count==total) {
            // Retain isolated source points and their attributes as well.
            for (std::size_t i=0;i<remap.size();++i) {
                if (remap[i]==invalid) { original.push_back(std::uint32_t(i)); }
            }
        }
        block.positions=gather(mesh.positions,original,mesh.positions.size());
        for (auto index:original) { remap[index]=previously_seen; }
        auto attr=[&]<class T>(const MeshAttribute<T> &a) {
            MeshAttribute<T> out;
            out.domain=a.domain;
            switch (a.domain) {
                case MeshAttributeDomain::point:
                    out.values=gather(a.values,original,mesh.positions.size());
                    break;
                case MeshAttributeDomain::corner:
                    out.values=slice(a.values,part,total,3u);
                    break;
                case MeshAttributeDomain::face:
                    out.values=slice(a.values,part,total);
                    break;
            }
            return out;
        };
        auto map=[&](auto &dst,const auto &src){
            for (const auto &[name,a]:src) { dst.emplace(name,attr(a)); }
        };
        block.normals=attr(mesh.normals);
        block.authoritative_vertex_normals=mesh.authoritative_vertex_normals;
        block.uv=attr(mesh.uv);
        block.uv_tangents=attr(mesh.uv_tangents);
        block.default_uv_available=mesh.default_uv_available;
        block.generated=attr(mesh.generated);
        block.generated_transform=mesh.generated_transform;
        map(block.uv_layers,mesh.uv_layers);
        map(block.uv_tangent_layers,mesh.uv_tangent_layers);
        map(block.color_attributes,mesh.color_attributes);
        map(block.float_attributes,mesh.float_attributes);
        map(block.float2_attributes,mesh.float2_attributes);
        map(block.float3_attributes,mesh.float3_attributes);
        block.default_color_attribute=mesh.default_color_attribute;
        block.material_slots=mesh.material_slots;
        block.triangle_material_slots=slice(mesh.triangle_material_slots,part,total);
        block.triangle_smooth=slice(mesh.triangle_smooth,part,total);
        block.triangle_ptex_face_data=slice(mesh.triangle_ptex_face_data,part,total);
        block.triangle_ptex_face_id=slice(mesh.triangle_ptex_face_id,part,total);
        block.ptex_uv=attr(mesh.ptex_uv);
        block.triangle_random_per_island=slice(mesh.triangle_random_per_island,part,total);
        emit(std::move(block),std::move(part));
        emitted+=count;
    }
}

} // namespace mesh_blocks
} // namespace psycles::frontend_pbrt::detail
