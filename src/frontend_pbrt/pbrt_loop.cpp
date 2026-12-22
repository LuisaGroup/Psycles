#include "pbrt_import.h"

#include <limits>

namespace psycles::frontend_pbrt::detail {
namespace {

using Index=std::uint32_t;
using Triangle=std::array<Index,3>;

// A directed triangle (a,b,c) gives the arc b -> c in a's one-ring. Order
// these arcs once per refinement level and reuse the list for edge splitting.
struct Neighbor {
    Index vertex{};
    Index next{};
};
struct Ring {
    std::vector<Neighbor> edges;
    bool boundary{};
    void order() {
        if (edges.empty()) { throw std::runtime_error("unreferenced Loop control point"); }
        auto begin=edges.begin();
        const auto end=edges.end();
        const auto first=std::find_if(begin,end,[&](Neighbor x){
            return std::none_of(begin,end,[&](Neighbor y){return x.vertex==y.next;});
        });
        boundary=first!=end;
        if (boundary) { std::iter_swap(begin,first); }
        for (auto it=begin+1;it!=end;++it) {
            const auto next=std::find_if(it,end,[&](Neighbor n){return n.vertex==it[-1].next;});
            if (next==end) { throw std::runtime_error("Loop topology has disconnected vertex fans"); }
            std::iter_swap(it,next);
        }
        if (boundary) { edges.push_back({edges.back().next,0u}); }
        else if (edges.back().next!=edges.front().vertex || edges.size()<3u) {
            throw std::runtime_error("invalid closed Loop vertex fan");
        }
    }
    const Vec3f &point(const std::vector<Vec3f> &points,std::size_t i) const {
        return points[edges[i].vertex];
    }
    Vec3f smooth(const std::vector<Vec3f> &p,Index id,bool limit) const {
        if (boundary) {
            const float w=limit ? .2f:.125f;
            return p[id]*(1-2*w)+(p[edges.front().vertex]+p[edges.back().vertex])*w;
        }
        const auto n=float(edges.size());
        const auto beta=n==3.f ? .1875f:.375f/n;
        const auto w=limit ? 1.f/(n+.375f/beta):beta;
        auto q=p[id]*(1-n*w);
        for (const auto &v:edges) { q=q+p[v.vertex]*w; }
        return q;
    }
    Vec3f normal(const std::vector<Vec3f> &p,Index id) const {
        const auto n=edges.size();
        auto at=[&](std::size_t i){return point(p,i)-p[id];};
        Vec3f u{},v{};
        if (boundary) {
            u=at(n-1)-at(0);
            if (n==2u) { v=at(0)+at(1); }
            else if (n==3u) { v=at(1); }
            else if (n==4u) { v=(at(1)+at(2))*2.f-at(0)-at(3); }
            else {
                const auto theta=pi/float(n-1);
                v=(at(0)+at(n-1))*-std::sin(theta);
                for (std::size_t i=1;i+1<n;++i) {
                    v=v+at(i)*((2.f-2.f*std::cos(theta))*std::sin(i*theta));
                }
            }
        } else {
            for (std::size_t i=0;i<n;++i) {
                const auto angle=2.f*pi*float(i)/float(n);
                u=u+at(i)*std::cos(angle);
                v=v+at(i)*std::sin(angle);
            }
        }
        // Closed fans here follow successive outgoing edges in triangle
        // order. PBRT walks across the outgoing edge, so its sine tangent
        // has the opposite sign. Open fans already start at the same end.
        // Preserve derivative lengths until the shading point. Flipping
        // to match the cage here would also exchange entry and exit IORs.
        return boundary ? cross(u,v) : cross(v,u);
    }
};

// An indexed vertex shared by disconnected face fans is not a manifold
// subdivision control point. Keep every face and refine each fan separately.
std::size_t separate_fans(TriangleMeshDesc &m) {
    const auto original=m.positions.size();
    std::vector<std::vector<Index>> adjacent(original);
    for (Index f=0;f<m.triangles.size();++f) {
        for (const auto v:m.triangles[f]) { adjacent[v].push_back(f); }
    }
    std::vector<unsigned> group;
    for (Index i=0;i<original;++i) {
        const auto &faces=adjacent[i];
        group.assign(faces.size(),0u);
        unsigned components=0;
        for (unsigned f=0;f<faces.size();++f) {
            if (group[f]) { continue; }
            group[f]=++components;
            // Grow the fan by shared edges, not position equality.
            for (bool changed=true;changed;) {
                changed=false;
                for (unsigned j=0;j<faces.size();++j) {
                    if (group[j]!=components) { continue; }
                    for (auto v:m.triangles[faces[j]]) {
                        if (v==i) { continue; }
                        for (unsigned k=f+1;k<faces.size();++k) {
                            const auto &tri=m.triangles[faces[k]];
                            if (!group[k] && std::find(tri.begin(),tri.end(),v)!=tri.end()) {
                                group[k]=components;
                                changed=true;
                            }
                        }
                    }
                }
            }
        }
        for (unsigned c=2;c<=components;++c) {
            const auto dup=Index(m.positions.size());
            m.positions.push_back(m.positions[i]);
            for (unsigned f=0;f<faces.size();++f) {
                if (group[f]!=c) { continue; }
                auto &tri=m.triangles[faces[f]];
                std::replace(tri.begin(),tri.end(),i,dup);
            }
        }
    }
    return m.positions.size()-original;
}

} // namespace

std::size_t loop_subdivide(TriangleMeshDesc &m,unsigned levels) {
    if (!m.uv.values.empty() || !m.normals.values.empty() || !m.uv_tangents.values.empty() ||
        !m.float_attributes.empty()) { throw std::runtime_error("Loop control mesh supports P and indices only"); }
    const auto disconnected=separate_fans(m);
    auto &p=m.positions;
    auto &tri=m.triangles;
    for (unsigned level=0;;++level) {
        const auto n=p.size();
        std::vector<Ring> rings(n);
        for (const auto &t : tri) {
            for (unsigned j=0;j<3u;++j) { rings[t[j]].edges.push_back({t[(j+1)%3u],t[(j+2)%3u]}); }
        }
        const bool limit=level==levels;
        std::vector<Vec3f> out(n);
        for (Index a=0;a<n;++a) {
            rings[a].order();
            out[a]=rings[a].smooth(p,a,limit);
        }
        if (limit) {
            p.swap(out);
            m.normals.values.reserve(n);
            for (Index a=0;a<n;++a) { m.normals.values.push_back(rings[a].normal(p,a)); }
            return disconnected;
        }
        if (tri.size()>std::numeric_limits<Index>::max()/4u) { throw std::runtime_error("too many Loop faces"); }
        out.reserve(n+3u*tri.size()/2u);
        for (Index a=0;a<n;++a) {
            auto &r=rings[a];
            const auto count=r.edges.size();
            for (std::size_t j=0;j<count;++j) {
                auto &edge=r.edges[j];
                const auto b=edge.vertex;
                if (a>b) { continue; }
                const auto pair=p[a]+p[b];
                edge.next=Index(out.size());
                if (r.boundary && (j==0 || j+1==count)) { out.push_back(pair*.5f); }
                else {
                    const auto opposite=r.point(p,(j+count-1)%count)+r.point(p,(j+1)%count);
                    out.push_back(pair*.375f+opposite*.125f);
                }
            }
        }
        auto mid=[&](Index a,Index b) {
            if (a>b) { std::swap(a,b); }
            for (const auto &e:rings[a].edges) { if (e.vertex==b) { return e.next; } }
            throw std::runtime_error("Loop mesh missing edge");
        };
        std::vector<Triangle> faces;
        faces.reserve(4u*tri.size());
        for (auto [a,b,c]:tri) {
            const auto ab=mid(a,b),bc=mid(b,c),ca=mid(c,a);
            faces.push_back({a,ab,ca}); faces.push_back({ab,b,bc});
            faces.push_back({ca,bc,c}); faces.push_back({ab,bc,ca});
        }
        tri.swap(faces);
        p.swap(out);
    }
}

} // namespace psycles::frontend_pbrt::detail
