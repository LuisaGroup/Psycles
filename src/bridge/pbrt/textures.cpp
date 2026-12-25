#include "textures.h"

#include <cctype>

#ifdef PSYCLES_WITH_OPENIMAGEIO
#include <OpenImageIO/imageio.h>
#endif

namespace psycles::adapter::pbrt::detail {

Signal Textures::parameter(const Params &params,const std::string &key,Signal fallback,bool spectral) {
    const auto *v=params.get(key);
    if (!v) { return fallback; }
    if (v->type=="texture") { return lookup(v->text(),spectral); }
    return spectral ? Signal(job.color(*v)):Signal(v->scalar());
}

Signal Textures::mapped_uv(const Params &p) {
    if (p.text("mapping","uv")!="uv") { job.fail("unsupported PBRT 2D mapping "+p.text("mapping")); }
    if (!uv) {
        const auto id=graph.add_node(nt::uv_map);
        uv=cast(nt::point_to_vector,"Point",{id,"UV"},"Vector");
    }
    // Both frontends use bottom-up UV. Image sampling flips V once in the kernel.
    return transformed(*uv,frame({p.number("uscale",1),0,0},{0,p.number("vscale",1),0},
                                 {0,0,1},{p.number("udelta",0),p.number("vdelta",0),0}));
}

static bool uses_alpha(Import &job,const std::string &file) {
#ifdef PSYCLES_WITH_OPENIMAGEIO
    // PBRT selects a non-opaque A from RGBA for a scalar texture.
    // Gray+alpha PNGs load as Y, so their alpha must not replace Y.
    const auto path=job.resolve(file);
    auto it=job.alpha_cache.find(path);
    if (it==job.alpha_cache.end()) {
        bool nonopaque=false;
        auto in=OIIO::ImageInput::open(path.string());
        if (!in) { job.fail("cannot inspect float image "+file); }
        const auto spec=in->spec();
        const auto ch=spec.alpha_channel;
        if (spec.nchannels>=4 && ch>=0) {
            std::vector<float> row(spec.width);
            for (int y=0;y<spec.height && !nonopaque;++y) {
                if (!in->read_scanlines(0,0,spec.y+y,spec.y+y+1,0,ch,ch+1,OIIO::TypeDesc::FLOAT,row.data())) {
                    job.fail("invalid alpha channel in "+file);
                }
                nonopaque=std::any_of(row.begin(),row.end(),[](float v){return v!=1.f;});
            }
        }
        it=job.alpha_cache.emplace(path,nonopaque).first;
    }
    return it->second;
#else
    return false;
#endif
}

Signal Textures::image(const std::string &file,Signal coords,ImageColorSpace space,bool spectral,
                       const std::string &wrap,const std::string &filter,bool illuminant) {
    const bool alpha=!spectral && !illuminant && uses_alpha(job,file);
    // PBRT's encoded float imagemaps also decode a selected alpha channel.
    // Hardware sRGB filtering leaves A linear, so use the color lanes for it.
    const bool scalar_color=alpha && space==ImageColorSpace::srgb_linear_filter;
    const auto image=job.image(file,space,scalar_color ? ImageAlphaType::alpha_as_color:
                                                        ImageAlphaType::channel_packed);
    const auto id=graph.add_node(nt::image_texture,file);
    property(id,"Image",Literal::unsigned_integer(image.value));
    // The sampler already returns linear texels, including sRGB imagemaps.
    property(id,"ColorSpace",Literal::string("Linear"));
    if (wrap!="repeat" && wrap!="clamp" && wrap!="black") { job.fail("unsupported imagemap wrap "+wrap); }
    property(id,"Extension",Literal::string(wrap=="black" ? "CLIP":wrap=="clamp" ? "EXTEND":"REPEAT"));
    if (filter!="bilinear" && filter!="point" && filter!="trilinear" && filter!="ewa") {
        job.fail("unsupported imagemap filter "+filter);
    }
    if (filter!="point") { job.approximate("PBRT "+filter+" texture uses the shared image footprint and mip filter"); }
    property(id,"Interpolation",Literal::string(filter=="point" ? "Closest":"Linear"));
    input(id,"Vector",coords);
    if (illuminant) { return light_color(image,{id,"Color"}); }
    if (spectral) { return {id,"Color"}; }
    if (alpha && !scalar_color) { return {id,"Alpha"}; }
    return cast(nt::vector_to_scalar,"Vector",as_vector({id,"Color"}),"Value");
}

Signal Textures::lookup(const std::string &name,bool spectral) {
    const auto key=(spectral ? "spectrum:":"float:")+name;
    const auto cached=values.find(key);
    if (cached!=values.end()) { return cached->second; }
    const auto it=job.textures.find(key);
    if (it==job.textures.end()) { job.fail("undefined texture "+key); }
    if (!stack.emplace(key).second) { job.fail("cyclic texture "+key); }
    auto prev=std::exchange(job.location,it->second.origin);
    auto value=evaluate(it->second,spectral);
    job.check(it->second.params,"Texture "+it->second.type);
    job.location=std::move(prev);
    stack.erase(key);
    values.emplace(key,value);
    return value;
}

Signal Textures::evaluate(const Entity &e,bool spectral) {
    const auto &p=e.params;
    auto convert=[&](float f){ return spectral ? Signal(gray(f)):Signal(f); };
    auto get=[&](const std::string &k,float f){ return parameter(p,k,convert(f),spectral); };
    auto interpolate=[&](Signal a,Signal b,Signal t) {
        return spectral ? blend("MIX",a,b,t):math("ADD",a,math("MULTIPLY",t,math("SUBTRACT",b,a)));
    };
    auto coordinates=[&]()->Signal {
        const auto map=p.text("mapping","uv");
        if (map=="uv") { return mapped_uv(p); }
        if (e.transform.animated()) { job.fail("animated texture mapping"); }
        auto pos=world_position();
        pos=transformed(pos,inverse(e.transform.start));
        if (map=="planar") {
            const auto u=p.vec("v1",{1,0,0}),v=p.vec("v2",{0,1,0});
            return transformed(pos,frame({u.x,v.x,0},{u.y,v.y,0},{u.z,v.z,0},
                                         {p.number("udelta",0),p.number("vdelta",0),0}));
        }
        if (map!="cylindrical" && map!="spherical") { job.fail("unknown texture mapping "+map); }
        if (map=="spherical") {
            const auto norm=graph.add_node(nt::vector_math);
            property(norm,"Operation",Literal::string("NORMALIZE"));
            input(norm,"A",pos);
            pos={norm,"Vector"};
        }
        const auto xyz=graph.add_node(nt::separate_xyz);
        input(xyz,"Vector",cast(nt::vector_to_color,"Vector",pos,"Color"));
        const auto v=graph.add_node(nt::combine_xyz);
        auto phi=scaled(math("ARCTAN2",{xyz,"Y"},{xyz,"X"}),.5f/pi,false);
        if (map=="cylindrical") {
            input(v,"X",math("ADD",.5f,phi));
            input(v,"Y",{xyz,"Z"});
        } else {
            input(v,"X",scaled(math("ARCCOSINE",{xyz,"Z"}),1.f/pi,false));
            input(v,"Y",math("FRACT",phi));
        }
        return {v,"Vector"};
    };
    if (!spectral && (e.type=="windy" || e.type=="wrinkled" || e.type=="fbm")) {
        auto world=world_position();
        auto position=transformed(world,inverse(e.transform.start));
        auto series=[&](float frequency,float amplitude,int count,bool turbulence) {
            if (count<1 || count>32) { job.fail("invalid procedural octave count"); }
            Signal sum=0.f;
            float weight=1.f;
            for (int n=0;n<count;++n) {
                const auto id=graph.add_node(nt::noise_texture);
                property(id,"Dimensions",Literal::unsigned_integer(3u));
                property(id,"Normalize",Literal::boolean(false));
                input(id,"Vector",position);
                input(id,"Scale",frequency);
                input(id,"Detail",0);
                Signal f{id,"Factor"};
                if (turbulence) { f=math("ABSOLUTE",f); }
                sum=math("ADD",sum,scaled(f,weight,false));
                frequency*=1.99f;
                weight*=amplitude;
            }
            return sum;
        };
        job.approximate(e.type+" uses Cycles 3D gradient noise with PBRT octave weights and no PBRT footprint filter");
        if (e.type=="windy") {
            return math("MULTIPLY",math("ABSOLUTE",series(.1f,.5f,3,false)),series(1.f,.5f,6,false));
        }
        return series(1.f,p.number("roughness",.5f),int(p.number("octaves",8)),e.type=="wrinkled");
    }
    if (e.type=="directionmix") {
        const auto n=cast(nt::normal_to_vector,"Normal",{graph.add_node(nt::geometry),"GeometricNormal"},"Vector");
        const auto dp=graph.add_node(nt::vector_math);
        property(dp,"Operation",Literal::string("DOT_PRODUCT"));
        input(dp,"A",n);
        input(dp,"B",Literal::vector(unit(vector(e.transform.start,p.vec("dir",{0,1,0})))));
        return interpolate(get("tex2",1),get("tex1",0),math("ABSOLUTE",{dp,"Value"}));
    }
    if (e.type=="constant") { return get("value",1); }
    if (e.type=="scale") { return scaled(get("tex",1),scalar(p,"scale",1),spectral); }
    if (e.type=="mix") { return interpolate(get("tex1",0),get("tex2",1),scalar(p,"amount",.5f)); }
    if (e.type=="bilerp") {
        const auto sep=graph.add_node(nt::separate_xyz);
        input(sep,"Vector",cast(nt::vector_to_color,"Vector",coordinates(),"Color"));
        const auto u=Signal{sep,"X"},v=Signal{sep,"Y"};
        return interpolate(interpolate(get("v00",0),get("v10",0),u),interpolate(get("v01",1),get("v11",1),u),v);
    }
    if (e.type=="checkerboard") {
        const auto dim=p.number("dimension",2);
        if (dim!=2 && dim!=3) { job.fail("invalid checkerboard dimension"); }
        auto coords=[&](){
            if (dim==2) { return coordinates(); }
            return transformed(world_position(),inverse(e.transform.start));
        }();
        const auto xyz=graph.add_node(nt::separate_xyz);
        input(xyz,"Vector",cast(nt::vector_to_color,"Vector",coords,"Color"));
        auto sum=math("ADD",math("FLOOR",{xyz,"X"}),math("FLOOR",{xyz,"Y"}));
        if (dim==3) { sum=math("ADD",sum,math("FLOOR",{xyz,"Z"})); }
        auto odd=math("MULTIPLY",2,math("FRACT",math("MULTIPLY",.5f,sum)));
        job.approximate("checker evaluates parity without the PBRT triangular edge filter");
        return interpolate(get("tex1",1),get("tex2",0),odd);
    }
    if (e.type=="imagemap") {
        const auto file=p.need("filename").text();
        auto ext=fs::path(file).extension().string();
        for (auto &c:ext) { c=char(std::tolower(static_cast<unsigned char>(c))); }
        auto encoding=p.text("encoding",ext==".png" ? "sRGB":"linear");
        if (encoding=="gamma 1" || encoding=="gamma 1.0") { encoding="linear"; }
        if (encoding!="sRGB" && encoding!="srgb" && encoding!="linear") {
            job.fail("unsupported texture encoding "+encoding);
        }
        const auto space=encoding=="linear" ? ImageColorSpace::linear:ImageColorSpace::srgb_linear_filter;
        auto data=image(file,coordinates(),space,spectral,p.text("wrap","repeat"),p.text("filter","bilinear"));
        if (p.get("maxanisotropy")) { job.approximate("PBRT maxanisotropy uses the shared texture sampler policy"); }
        data=scaled(data,scalar(p,"scale",1),spectral);
        if (p.flag("invert",false)) {
            if (spectral) { return blend("SUBTRACT",gray(1.f),data); }
            return math("MAXIMUM",0,math("SUBTRACT",1,data));
        }
        return data;
    }
    job.fail("unsupported PBRT texture "+e.type);
}

} // namespace psycles::adapter::pbrt::detail
