#pragma once

#include "pbrt_import.h"

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace psycles::frontend_pbrt::detail {
namespace mesh_blocks {

// Split the finalized triangle stream, before instancing and shader lowering.
// Vertices shared across block boundaries are copied with all point values.
// Face and corner values remain in original triangle order.
template<class T>
std::vector<T> slice(const std::vector<T> &v,std::size_t first,std::size_t count,
                     std::size_t expected) {
    if (v.empty()) { return {}; }
    if (v.size()!=expected || count>v.size() || first>v.size()-count) {
        throw std::runtime_error("mesh block attribute size mismatch");
    }
    return {v.begin()+first,v.begin()+first+count};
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
void split(TriangleMeshDesc &&mesh,std::uint32_t block_size,Emit emit) {
    const auto total=mesh.triangles.size();
    if (!block_size || total<=block_size) { emit(std::move(mesh),0u); return; }
    if (!mesh.volume_grids.empty() || mesh.refinement || mesh.pointiness_source ||
        mesh.cycles_compat || mesh.uses_adaptive_subdivision) {
        throw std::runtime_error("mesh block split requires a finalized triangle mesh without object-local grid data");
    }
    constexpr auto invalid=std::numeric_limits<std::uint32_t>::max();
    constexpr auto previously_seen=invalid-1u;
    if (mesh.positions.size()>=previously_seen) { throw std::runtime_error("mesh vertex address overflow"); }
    std::vector<std::uint32_t> remap(mesh.positions.size(),invalid);
    std::vector<std::uint32_t> original;
    original.reserve(std::min(mesh.positions.size(),std::size_t{3u}*block_size));
    for (std::size_t first=0;first<total;) {
        const auto count=std::min<std::size_t>(block_size,total-first);
        TriangleMeshDesc block;
        block.name=mesh.name;
        block.triangles.reserve(count);
        original.clear();
        for (auto i=first;i<first+count;++i) {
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
        if (first+count==total) {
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
                    out.values=slice(a.values,first*3u,count*3u,total*3u);
                    break;
                case MeshAttributeDomain::face:
                    out.values=slice(a.values,first,count,total);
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
        block.triangle_material_slots=slice(mesh.triangle_material_slots,first,count,total);
        block.triangle_smooth=slice(mesh.triangle_smooth,first,count,total);
        block.triangle_ptex_face_data=slice(mesh.triangle_ptex_face_data,first,count,total);
        block.triangle_ptex_face_id=slice(mesh.triangle_ptex_face_id,first,count,total);
        block.ptex_uv=attr(mesh.ptex_uv);
        block.triangle_random_per_island=slice(mesh.triangle_random_per_island,first,count,total);
        emit(std::move(block),first);
        first+=count;
    }
}

} // namespace mesh_blocks
} // namespace psycles::frontend_pbrt::detail
