#include "pbrt_import.h"

#include <bit>
#include <cctype>
#include <functional>
#include <limits>
#include <unordered_map>
#ifdef PSYCLES_WITH_OPENIMAGEIO
#include <OpenImageIO/imageio.h>
#endif

namespace psycles::frontend_pbrt::detail {
namespace {

using Height=std::function<float(Vec2f)>;
using Face=std::array<unsigned,3>;

struct Map {
    int w{},h{};
    std::vector<float> data;
    enum class Wrap { repeat, clamp, black } wrap{};
    bool closest{},invert{};
    float scale{},su{},sv{},du{},dv{};

    float texel(int x,int y) const {
        if (wrap==Wrap::repeat) { x=(x%w+w)%w; y=(y%h+h)%h; }
        else if (wrap==Wrap::clamp) { x=std::clamp(x,0,w-1); y=std::clamp(y,0,h-1); }
        else if (x<0 || y<0 || x>=w || y>=h) { return 0; }
        return data[std::size_t(y)*w+x];
    }
    float operator()(Vec2f uv) const {
        const float x=(uv.x*su+du)*w-.5f,y=(1.f-(uv.y*sv+dv))*h-.5f;
        const int i=int(std::floor(x)),j=int(std::floor(y));
        const auto a=std::lerp(texel(i,j),texel(i+1,j),x-i);
        const auto b=std::lerp(texel(i,j+1),texel(i+1,j+1),x-i);
        const auto d=scale*(closest ? texel(int(std::floor(x+.5f)),int(std::floor(y+.5f))):std::lerp(a,b,y-j));
        return invert ? std::max(0.f,1-d):d;
    }

    Map(Import &job,const Params &p) {
#ifdef PSYCLES_WITH_OPENIMAGEIO
        const auto file=p.need("filename").text();
        const auto asset=job.resolve(file);
        auto ext=asset.extension().string();
        for (auto &c:ext) { c=char(std::tolower(static_cast<unsigned char>(c))); }
        const auto encoding=p.text("encoding",ext==".png" ? "sRGB":"linear");
        float power=1.f;
        const bool srgb=encoding=="sRGB" || encoding=="srgb";
        if (encoding.starts_with("gamma ")) { power=std::stof(encoding.substr(6)); }
        else if (!srgb && encoding!="linear") { job.fail("unknown height field encoding "+encoding); }
        if (p.text("mapping","uv")!="uv") { job.fail("non-UV displacement mapping"); }
        const auto mode=p.text("wrap","repeat");
        if (mode=="black") { wrap=Wrap::black; }
        else if (mode=="clamp") { wrap=Wrap::clamp; }
        else if (mode!="repeat") { job.fail("unknown height field wrap "+mode); }
        scale=p.number("scale",1);
        su=p.number("uscale",1); sv=p.number("vscale",1);
        du=p.number("udelta",0); dv=p.number("vdelta",0);
        invert=p.flag("invert",false);
        const auto filter=p.text("filter","bilinear");
        if (filter!="point" && filter!="bilinear" && filter!="trilinear" && filter!="ewa") {
            job.fail("invalid height field filter "+filter);
        }
        closest=filter=="point";
        (void)p.get("maxanisotropy"); // PBRT displacement samples have zero differentials.
        OIIO::ImageSpec config;
        config.attribute("oiio:UnassociatedAlpha",1);
        auto in=OIIO::ImageInput::open(asset.string(),&config);
        if (!in) { job.fail("unable to read displacement "+file); }
        const auto spec=in->spec();
        w=spec.width; h=spec.height;
        if (w<=0 || h<=0 || spec.depth!=1 || (spec.nchannels!=1 && spec.nchannels<3)) {
            job.fail("unsupported displacement image layout "+file);
        }
        data.resize(std::size_t(w)*h);
        const auto alpha=spec.alpha_channel;
        std::vector<float> row(std::size_t(w)*spec.nchannels);
        auto decode=[=](float t){
            if (srgb) { return t<.04045f ? t/12.92f:std::pow((t+.055f)/1.055f,2.4f); }
            return power==1.f ? t:std::pow(std::max(0.f,t),power);
        };
        auto scan=[&](int y) {
            if (!in->read_scanlines(0,0,spec.y+y,spec.y+y+1,spec.z,0,spec.nchannels,
                                    OIIO::TypeDesc::FLOAT,row.data())) { job.fail("invalid height field "+file); }
        };
        bool opaque=true;
        if (alpha>=0) {
            for (int y=0;y<h;++y) {
                scan(y);
                for (int x=0;x<w;++x) {
                    const auto a=row[x*spec.nchannels+alpha];
                    opaque&=a==1.f;
                    data[std::size_t(y)*w+x]=a;
                }
            }
        }
        if (opaque) {
            for (int y=0;y<h;++y) {
                scan(y);
                for (int x=0;x<w;++x) {
                    const auto *rgb=row.data()+x*spec.nchannels;
                    data[std::size_t(y)*w+x]=spec.nchannels==1 ? decode(*rgb):
                                                (decode(rgb[0])+decode(rgb[1])+decode(rgb[2]))/3.f;
                }
            }
        }
        if (!std::has_single_bit(unsigned(w)) || !std::has_single_bit(unsigned(h))) {
            job.approximate("displacement uses native image resolution without PBRT power-of-two image resampling");
        }
#else
        job.fail("image-based geometric displacement requires OpenImageIO");
#endif
    }
};

Height evaluate(Import &job,const std::string &name,std::set<std::string> &stack) {
    auto it=job.textures.find("float:"+name);
    if (it==job.textures.end()) { job.fail("missing float displacement texture "+name); }
    if (!stack.emplace(name).second) { job.fail("cyclic displacement texture "+name); }
    auto &e=it->second;
    auto &p=e.params;
    auto get=[&](const char *key,float fallback)->Height {
        const auto *v=p.get(key);
        if (v && v->type=="texture") { return evaluate(job,v->text(),stack); }
        return [c=v ? v->scalar():fallback](Vec2f){return c;};
    };
    Height h;
    if (e.type=="imagemap") {
        h=[im=std::make_shared<Map>(job,p)](Vec2f uv){return (*im)(uv);};
    } else if (e.type=="constant") { h=get("value",1); }
    else if (e.type=="scale") {
        h=[a=get("tex",1),b=get("scale",1)](Vec2f uv){return a(uv)*b(uv);};
    } else if (e.type=="mix") {
        h=[a=get("tex1",0),b=get("tex2",1),t=get("amount",.5f)](Vec2f uv){return std::lerp(a(uv),b(uv),t(uv));};
    } else { job.fail("unsupported geometric displacement texture "+e.type); }
    job.check(p,"geometric displacement "+e.type);
    stack.erase(name);
    return h;
}

Vec3f normalized_or_zero(Vec3f x) { return dot(x,x)>0.f ? unit(x):Vec3f{}; }
void normals(TriangleMeshDesc &m) {
    auto &n=m.normals.values;
    n.assign(m.positions.size(),{});
    for (const auto &[a,b,c]:m.triangles) {
        const auto fn=normalized_or_zero(cross(m.positions[b]-m.positions[a],m.positions[c]-m.positions[b]));
        n[a]=n[a]+fn; n[b]=n[b]+fn; n[c]=n[c]+fn;
    }
    for (auto &v:n) { v=normalized_or_zero(v); }
}

} // namespace

void displace(Import &job,TriangleMeshDesc &m,const std::string &texture,float length) {
    if (!(length>0.f)) { job.fail("edgelength must be positive"); }
    if (m.uv.domain!=MeshAttributeDomain::point || m.uv.values.size()!=m.positions.size()) {
        job.fail("PLY geometric displacement requires point UV coordinates");
    }
    if (m.normals.values.empty()) { normals(m); }
    auto &norm=m.normals.values;
    auto &uv=m.uv.values;
    auto &pos=m.positions;
    std::set<std::string> stack;
    const auto height=evaluate(job,texture,stack);
    auto faces=std::move(m.triangles);
    m.triangles.clear();
    std::vector<std::pair<std::vector<float>*,std::vector<float>>> attrs;
    for (auto &[name,a]:m.float_attributes) {
        if (a.domain==MeshAttributeDomain::face) {
            attrs.emplace_back(&a.values,std::move(a.values));
            a.values.clear();
        } else if (a.domain!=MeshAttributeDomain::point) { job.fail("unsupported displacement attribute domain"); }
    }
    std::unordered_map<std::uint64_t,unsigned> split;
    const auto &world=job.state.transform.start;
    const auto refine=[&](auto &self,Face f,std::size_t source,unsigned depth)->void {
        if (depth>80) { job.fail("nonconvergent displacement edge refinement"); }
        auto edge_len=[&](unsigned i) {
            const auto d=point(world,pos[f[i]])-point(world,pos[f[(i+1u)%3u]]);
            return std::sqrt(dot(d,d));
        };
        const auto a=edge_len(0),b=edge_len(1),c=edge_len(2);
        if (std::max({a,b,c})<length) {
            m.triangles.push_back(f);
            for (auto &[dst,src]:attrs) { dst->push_back(src.at(source)); }
            return;
        }
        // Split longest transformed edge. PBRT resolves equal lengths in favor
        // of the last edge, which matters on axis-aligned tessellated planes.
        const unsigned i=c>=a && c>=b ? 2u:b>=a ? 1u:0u;
        const auto x=f[i],y=f[(i+1)%3],z=f[(i+2)%3];
        const auto key=(std::uint64_t(std::min(x,y))<<32u)|std::max(x,y);
        if (pos.size()>=std::numeric_limits<unsigned>::max()) { job.fail("too many displaced vertices"); }
        const auto [entry,fresh]=split.try_emplace(key,unsigned(pos.size()));
        const auto mid=entry->second;
        if (fresh) {
            pos.push_back((pos[x]+pos[y])*.5f);
            norm.push_back(normalized_or_zero(norm[x]+norm[y]));
            uv.push_back({.5f*(uv[x].x+uv[y].x),.5f*(uv[x].y+uv[y].y)});
            for (auto &[name,attr]:m.float_attributes) {
                if (attr.domain==MeshAttributeDomain::point) {
                    attr.values.push_back(.5f*(attr.values.at(x)+attr.values.at(y)));
                }
            }
        }
        self(self,{x,mid,z},source,depth+1);
        self(self,{mid,y,z},source,depth+1);
    };
    for (std::size_t i=0;i<faces.size();++i) { refine(refine,faces[i],i,0); }
    for (std::size_t i=0;i<pos.size();++i) { pos[i]=pos[i]+norm[i]*height(uv[i]); }
    normals(m);
}

} // namespace psycles::frontend_pbrt::detail
