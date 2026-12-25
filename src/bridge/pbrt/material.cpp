#include "textures.h"
#include "measured.h"
#include "optical.h"
#include <psycles/scene/measured_brdf.h>

namespace psycles::adapter::pbrt::detail {
namespace {

enum class Frame { other, flat, smooth, authored };

class MaterialBuilder final : public Textures {
    Frame surface_frame{Frame::other};
    MaterialDesc &material;
    optics::TableCache &tables;
    bool exterior{};
    bool fallback_tangent{};
    std::set<std::string,std::less<>> stack;

    Signal root(Signal x) {
        if (const auto f=x.number()) { return std::sqrt(std::max(0.f,*f)); }
        return math("SQRT",x);
    }
    std::optional<Signal> tangent;
    Signal parameter_tangent() {
        if (tangent) { return *tangent; }
        const auto attr=[&](const char *name) {
            const auto value=graph.add_node(nt::attribute);
            property(value,"Attribute",Literal::string(name));
            property(value,"Stochastic",Literal::boolean(false));
            return Signal(value,"Vector");
        };
        auto axis=attr("surface_dpdu");
        if (fallback_tangent) {
            // PBRT uses S only when its interpolant has nonzero length.
            const auto squared=graph.add_node(nt::vector_math);
            property(squared,"Operation",Literal::string("DOT_PRODUCT"));
            input(squared,"A",axis); input(squared,"B",axis);
            const auto zero=math("SUBTRACT",1,math("GREATER_THAN",{squared,"Value"},0));
            axis=vector_op("ADD",axis,vector_op("SCALE",attr("surface_dpdu_fallback"),zero));
        }
        const auto transform=graph.add_node(nt::vector_transform);
        property(transform,"Type",Literal::string("VECTOR"));
        property(transform,"Convert From",Literal::string("OBJECT"));
        property(transform,"Convert To",Literal::string("WORLD"));
        input(transform,"Vector",axis);
        tangent=Signal(transform,"Vector");
        return *tangent;
    }
    Signal albedo(Signal x) {
        if (const auto *v=x.literal()) {
            const auto rgb=std::get<Vec3f>(v->value);
            return Vec3f{std::clamp(rgb.x,0.f,1.f),std::clamp(rgb.y,0.f,1.f),std::clamp(rgb.z,0.f,1.f)};
        }
        const auto s=blend("MIX",gray(0.f),x);
        property(s.output().node,"ClampResult",Literal::boolean(true));
        return s;
    }
    NodeId physical(const char *model,const Params *layer=nullptr) {
        const auto id=graph.add_node(nt::scattering_bsdf);
        property(id,"Model",Literal::string(model));
        // These material interfaces contain Trowbridge-Reitz distributions.
        // The per-hit test is deferred until the path history is available.
        const auto kind=std::string_view(model);
        if (job.regularize && (kind=="DIELECTRIC" || kind=="CONDUCTOR" ||
            kind=="COATED_DIFFUSE" || kind=="COATED_CONDUCTOR" || kind=="SUBSURFACE")) {
            property(id,"Regularize",Literal::boolean(true));
        }
        // Compensation is a renderer option. Coatings already run an
        // interface/substrate walk and subsurface has its own exit model.
        if (job.options.multi_ggx &&
            (std::string_view(model)=="DIELECTRIC" || std::string_view(model)=="CONDUCTOR")) {
            property(id,"MultiGGX",Literal::boolean(true));
        }
        const auto count=[&](const char *name,float fallback) {
            const auto n=layer ? layer->number(name,fallback):fallback;
            if (!(n>=1.f && n<2147483648.f && n==std::floor(n))) {
                job.fail(std::string("expected positive integer ")+name);
            }
            return Literal::unsigned_integer(static_cast<std::uint32_t>(n));
        };
        property(id,"MaxDepth",count("maxdepth",10));
        property(id,"Samples",count("nsamples",1));
        return id;
    }
    // Trowbridge-Reitz consumes independent alpha values, including the
    // effectively-smooth threshold and the degenerate single-axis limit.
    bool axes(NodeId id,const Params &p,const std::string &prefix={},bool base=false) {
        const auto iso=scalar(p,prefix+"roughness");
        auto u=scalar(p,prefix+"uroughness",iso);
        auto v=scalar(p,prefix+"vroughness",iso);
        const bool oriented=(p.get(prefix+"uroughness") || p.get(prefix+"vroughness")) &&
                            (!u.number() || u.number()!=v.number());
        if (p.flag("remaproughness",true)) { u=root(u); v=root(v); }
        input(id,base ? "BaseAlphaU":"AlphaU",u);
        input(id,base ? "BaseAlphaV":"AlphaV",v);
        return oriented;
    }
    Signal interface_ior(const Params &p,const std::string &key,scene::optical_table::Curves &curves) {
        const auto *value=p.get(key);
        if (!value || value->type!="spectrum") { return scalar(p,key,1.5f); }
        auto &eta=curves.interface_eta;
        eta=optics::load(job,*value);
        const auto d=optics::at(eta,587.5618f);
        const auto spread=optics::at(eta,486.1327f)-optics::at(eta,656.2725f);
        if (d>1 && spread>0) { material.dispersion_abbe=(d-1.f)/spread; }
        job.approximate("RGB dielectric uses the Fraunhofer d line; spectral modes preserve wavelength knots");
        return d>0.f ? d:1.f;
    }
    Signal conductor_spectrum(const Params &p,const std::string &key,const std::string &kind,
                              std::vector<float> &knots) {
        Value copper;
        copper.type="spectrum"; copper.strings={"metal-Cu-"+kind};
        const auto *value=p.get(key);
        if (value && value->type!="spectrum") { return spectrum(p,key); }
        knots=optics::load(job,value ? *value:copper);
        job.approximate("RGB conductors sample complex index at 610/550/460 nm; spectral modes preserve wavelength knots");
        return Vec3f{optics::at(knots,610.f),optics::at(knots,550.f),optics::at(knots,460.f)};
    }
    void optical_table(NodeId id,const scene::optical_table::Curves &curves) {
        if (!curves.empty()) { property(id,"OpticalTable",Literal::unsigned_integer(tables.store(job,curves))); }
    }
    OutputRef measured(const Params &p) {
        const auto path=job.resolve(p.need("filename").text());
        job.depend(path);
        auto [it,first]=job.measured_offsets.try_emplace(path,0u);
        if (first) {
            auto data=read_measured(path);
            if (!job.measured_tables) {
                job.measured_tables=std::make_shared<std::vector<float>>();
                job.scene.measured_brdf_tables=job.measured_tables;
            }
            auto &tables=*job.measured_tables;
            if (data.size()>UINT32_MAX-tables.size()) { job.fail("measured BRDF table buffer too large"); }
            it->second=static_cast<std::uint32_t>(tables.size());
            tables.insert(tables.end(),data.begin(),data.end());
        }
        const auto id=graph.add_node(nt::measured_bsdf);
        property(id,"TableOffset",Literal::unsigned_integer(it->second));
        namespace layout=scene::measured_brdf;
        const auto record=std::span<const float>(*job.measured_tables).subspan(it->second);
        if (layout::requires_frame(record)) {
            input(id,"Tangent",parameter_tangent());
        }
        job.approximate("RGB measured BRDF uses 610/550/460 nm; spectral modes retain measured samples");
        return {id,"Closure"};
    }
    void metal_params(NodeId id,const Params &p,scene::optical_table::Curves &curves,
                      const std::string &prefix={}) {
        if (p.get("reflectance")) {
            if (p.get(prefix+"eta") || p.get(prefix+"k")) {
                job.fail("conductor reflectance cannot be combined with eta or k");
            }
            // Perform the nonlinear conversion only after the active
            // wavelength(s) have been evaluated, including texture inputs.
            input(id,"Reflectance",spectrum(p,"reflectance"));
            property(id,"FromReflectance",Literal::boolean(true));
        } else {
            input(id,"ConductorEta",conductor_spectrum(p,prefix+"eta","eta",curves.metal_eta));
            input(id,"ConductorK",conductor_spectrum(p,prefix+"k","k",curves.metal_k));
        }
    }
    OutputRef conductor(const Params &p) {
        const auto id=physical("CONDUCTOR");
        scene::optical_table::Curves curves;
        metal_params(id,p,curves);
        optical_table(id,curves);
        if (axes(id,p)) { input(id,"Tangent",parameter_tangent()); }
        return {id,"Closure"};
    }
    OutputRef coated(const Params &p,bool metal) {
        const auto id=physical(metal ? "COATED_CONDUCTOR":"COATED_DIFFUSE",&p);
        scene::optical_table::Curves curves;
        input(id,"IOR",interface_ior(p,metal ? "interface.eta":"eta",curves));
        bool directional=axes(id,p,metal ? "interface.":"");
        if (metal) {
            metal_params(id,p,curves,"conductor.");
            directional=axes(id,p,"conductor.",true) || directional;
        } else {
            input(id,"Reflectance",spectrum(p,"reflectance",gray(.5f)));
        }
        optical_table(id,curves);
        if (directional) { input(id,"Tangent",parameter_tangent()); }
        input(id,"Thickness",scalar(p,"thickness",.01f));
        input(id,"PhaseG",scalar(p,"g"));
        input(id,"LayerAlbedo",spectrum(p,"albedo",gray(0)));
        return {id,"Closure"};
    }
    OutputRef hair(const Params &p) {
        const auto id=physical("FIBER");
        input(id,"AlphaU",scalar(p,"beta_m",.3f));
        input(id,"AlphaV",scalar(p,"beta_n",.3f));
        input(id,"Tilt",scalar(p,"alpha",2.f));
        input(id,"IOR",scalar(p,"eta",1.55f));
        const auto *sigma=p.get("sigma_a"),*reflectance=p.get("reflectance"),*color=p.get("color");
        const auto *eu=p.get("eumelanin"),*ph=p.get("pheomelanin");
        if (sigma) {
            input(id,"Absorption",spectrum(p,"sigma_a"));
            if (reflectance || color || eu || ph) { job.approximate("hair sigma_a takes priority over color and pigment inputs"); }
        } else if (reflectance || color) {
            input(id,"Reflectance",spectrum(p,reflectance ? "reflectance":"color"));
            property(id,"FromReflectance",Literal::boolean(true));
            if (eu || ph) { job.approximate("hair reflectance takes priority over pigment inputs"); }
        } else {
            const auto melanin=[&](const char *name,float fallback) {
                return math("MAXIMUM",0,scalar(p,name,fallback));
            };
            input(id,"Absorption",blend("ADD",
                scaled(Vec3f{.419f,.697f,1.37f},melanin("eumelanin",eu || ph ? 0.f:1.3f)),
                scaled(Vec3f{.187f,.4f,1.05f},melanin("pheomelanin",0.f))));
        }
        job.approximate("fiber color and pigment inputs use the shared RGB-to-spectrum conversion");
        return {id,"Closure"};
    }
    OutputRef subsurface(const Params &p) {
        const auto id=physical("SUBSURFACE");
        const auto name=p.text("name");
        const auto eta=p.number("eta",1.33f),scale=p.number("scale",1.f);
        auto g=p.number("g",0.f);
        bool by_reflectance=false;
        Signal primary=Vec3f{.0011f,.0024f,.014f},secondary=Vec3f{2.55f,3.21f,3.77f};
        if (!name.empty()) {
            const auto &data=optics::scattering_data;
            auto it=std::find_if(std::begin(data),std::end(data),[&](auto &s){return s.name==name;});
            if (it==std::end(data)) { job.fail("unknown subsurface preset "+name); }
            primary=it->sigma_a;
            secondary=it->sigma_s;
            if (g!=0.f) { job.approximate("named subsurface preset uses reduced scattering and forces g=0"); }
            g=0.f;
        } else if (p.get("sigma_a") || p.get("sigma_s")) {
            if (!p.get("sigma_a") || !p.get("sigma_s")) {
                job.fail("subsurface sigma_a and sigma_s are a required pair");
            }
            primary=spectrum(p,"sigma_a"); secondary=spectrum(p,"sigma_s");
        } else if (p.get("reflectance")) {
            by_reflectance=true;
            primary=spectrum(p,"reflectance"); secondary=spectrum(p,"mfp",gray(1));
        }
        if (axes(id,p)) { input(id,"Tangent",parameter_tangent()); }
        input(id,"IOR",eta);
        input(id,by_reflectance ? "Reflectance":"Absorption",by_reflectance ? primary:scaled(primary,scale));
        input(id,by_reflectance ? "MeanFreePath":"Scattering",scaled(secondary,scale));
        property(id,"FromReflectance",Literal::boolean(by_reflectance));
        property(id,"DiffusionTable",Literal::unsigned_integer(tables.beam(job,eta,g,by_reflectance)));
        return {id,"Closure"};
    }
    Signal vector_op(const char *op,Signal a,std::optional<Signal> b={}) {
        const auto id=graph.add_node(nt::vector_math);
        property(id,"Operation",Literal::string(op));
        input(id,"A",a);
        if (b) { input(id,std::string_view(op)=="SCALE" ? "Scale":"B",*b); }
        return {id,"Vector"};
    }
    Signal shading_normal(std::string file) {
        // PBRT normal maps use a right-handed frame built from N and the
        // parameter derivative. On a back hit the common geometry node has
        // already flipped N (and hence B), but not T.
        const auto xyz=graph.add_node(nt::separate_xyz),geometry=graph.add_node(nt::geometry);
        input(xyz,"Vector",image(file,mapped_uv(),ImageColorSpace::data,true));
        const auto channel=[&](const char *axis) {
            return math("SUBTRACT",math("MULTIPLY",2,{xyz,axis}),1);
        };
        const auto normal=cast(nt::normal_to_vector,"Normal",{geometry,"Normal"},"Vector");
        const auto t=parameter_tangent();
        const auto x=vector_op("NORMALIZE",vector_op("SUBTRACT",t,vector_op("PROJECT",t,normal)));
        const auto y=vector_op("CROSS_PRODUCT",normal,x);
        const auto sign=math("SUBTRACT",1,math("MULTIPLY",2,{geometry,"Backfacing"}));
        const auto tx=vector_op("SCALE",x,math("MULTIPLY",sign,channel("X")));
        const auto ty=vector_op("SCALE",y,channel("Y")),tz=vector_op("SCALE",normal,channel("Z"));
        const auto n=vector_op("NORMALIZE",vector_op("ADD",vector_op("ADD",tx,ty),tz));
        return cast(nt::vector_to_normal,"Vector",n,"Normal");
    }
    Signal bump_normal(const Params &p) {
        const auto geom=graph.add_node(nt::geometry),layer=graph.add_node(nt::uv_map);
        const auto components=graph.add_node(nt::separate_xyz);
        input(components,"Vector",cast(nt::vector_to_color,"Vector",{layer,"Footprint"},"Color"));
        const auto scale=std::max(.125f,1.f/std::sqrt(static_cast<float>(std::max(
            1u,job.options.bump_samples ? job.options.bump_samples:job.result.settings.samples))));
        const auto step=[&](const char *axis) {
            auto d=math("MULTIPLY",{components,axis},scale);
            auto zero=math("SUBTRACT",1.f,math("GREATER_THAN",d,0.f));
            return math("ADD",d,math("MULTIPLY",.0005f,zero));
        };
        const auto normal=cast(nt::normal_to_vector,"Normal",{geom,"Normal"},"Vector");
        const auto ng=cast(nt::normal_to_vector,"Normal",{geom,"GeometricNormal"},"Vector");
        const auto flip=[&](Signal mask) {
            return math("SUBTRACT",1.f,math("MULTIPLY",2.f,mask));
        };
        const auto times=[&](Signal a,Signal f) { return vector_op("SCALE",a,f); };
        const auto plus=[&](Signal a,Signal b) { return vector_op("ADD",a,b); };
        const auto cross=[&](Signal a,Signal b) { return vector_op("CROSS_PRODUCT",a,b); };
        const auto dp=[&](Signal a,Signal b) {
            const auto id=graph.add_node(nt::vector_math);
            property(id,"Operation",Literal::string("DOT_PRODUCT"));
            input(id,"A",a); input(id,"B",b);
            return Signal(id,"Value");
        };
        // Work in the authored frame. Back hits are face-forwarded once,
        // after both displacements, including their normal derivatives.
        const auto ns=times(normal,flip({geom,"Backfacing"}));
        Signal u{layer,"dPdu"},v{layer,"dPdv"};
        if (surface_frame!=Frame::flat) {
            // PBRT does not normalize S or the shading dpdu/dpdv pair.
            // Their lengths set the conversion from height to slope.
            v=cross(ns,surface_frame==Frame::authored ? parameter_tangent():u);
            u=cross(v,ns);
        }
        const auto height=scalar(p,"displacement");
        const auto offset=[&](const char *axis,Signal delta,Signal deriv,const char *dn) {
            Textures shifted{job,graph};
            const auto uv_step=graph.add_node(nt::combine_xyz);
            input(uv_step,axis,delta);
            shifted.uv=plus(mapped_uv(),{uv_step,"Vector"});
            shifted.position_override=plus(world_position(),times(deriv,delta));
            const auto h=shifted.scalar(p,"displacement");
            const auto slope=math("DIVIDE",math("SUBTRACT",h,height),delta);
            auto d=plus(deriv,times(ns,slope));
            if (surface_frame!=Frame::flat) { d=plus(d,times({layer,dn},height)); }
            return d;
        };
        const auto du=offset("X",step("X"),u,"dNdu");
        const auto dv=offset("Y",step("Y"),v,"dNdv");
        const auto raw=cross(du,dv);
        const auto degenerate=math("SUBTRACT",1.f,math("GREATER_THAN",dp(raw,raw),0.f));
        const auto bumped=vector_op("NORMALIZE",plus(raw,times(normal,degenerate)));
        const auto face=times(bumped,flip(math("LESS_THAN",dp(bumped,ng),0.f)));
        return cast(nt::vector_to_normal,"Vector",face,"Normal");
    }
    void normals(const Params &p,NodeId id) {
        if (auto *file=p.get("normalmap");file && !file->text().empty()) {
            input(id,"Normal",shading_normal(file->text()));
            if (p.get("displacement")) { job.approximate("normal map takes priority over material displacement"); }
        } else if (p.get("displacement") && surface_frame!=Frame::other) {
            input(id,"Normal",bump_normal(p));
        } else if (p.get("displacement")) {
            const auto n=graph.add_node(nt::bump);
            input(n,"Height",scalar(p,"displacement"));
            input(n,"Distance",1.f);
            input(n,"Strength",1.f);
            input(id,"Normal",{n,"Normal"});
            job.approximate("mixed-frame or curve displacement uses the shared differential bump filter");
        }
    }
    Signal choose(const std::vector<std::string> &pair,Signal amount) {
        if (auto x=amount.number(); x && (*x<=0 || *x>=1)) { return *x<=0 ? 0.f:1.f; }
        // A position, direction and material pair determine the whole
        // material. Stable names replace PBRT's process-local pointer IDs.
        std::uint32_t salt=2166136261u;
        for (const auto &part:pair) {
            for (unsigned char c:part) { salt=(salt^c)*16777619u; }
            salt*=16777619u;
        }
        const auto noise=[&](Signal xyz,Signal w) {
            const auto id=graph.add_node(nt::white_noise_texture);
            property(id,"Dimensions",Literal::unsigned_integer(4u));
            input(id,"Vector",xyz); input(id,"W",w);
            return Signal(id,"Value");
        };
        const auto geo=graph.add_node(nt::geometry);
        auto seed=noise({geo,"Incoming"},static_cast<float>(salt>>8u));
        const auto u=noise(cast(nt::point_to_vector,"Point",{geo,"Position"},"Vector"),seed);
        // Avoid selecting material 1 for amount==0 including the u==0 endpoint.
        const auto second=math("SUBTRACT",1,math("LESS_THAN",amount,u));
        return math("MULTIPLY",math("GREATER_THAN",amount,0),second);
    }
    static bool boundary_type(const std::string &type) {
        return type.empty() || type=="interface" || type=="none";
    }
    OutputRef simple(const char *type,Signal color) {
        const auto id=graph.add_node(type);
        input(id,"Color",color);
        return {id,"Closure"};
    }
    OutputRef surface(const std::string &name) {
        if (!stack.emplace(name).second) { job.fail("cyclic material "+name); }
        const auto found=job.materials.find(name);
        if (found==job.materials.end()) { job.fail("unresolved material "+name); }
        const auto &e=found->second;
        const auto &p=e.params;
        auto prev=std::exchange(job.location,e.origin);
        auto result=[&]()->OutputRef {
            if (e.type=="mix") {
                const auto &m=p.need("materials").strings;
                if (m.size()!=2) { job.fail("material mix requires two names"); }
                for (const auto &k:m) {
                    if (const auto it=job.materials.find(k); it!=job.materials.end() && boundary_type(it->second.type)) {
                        job.fail("mix cannot select an interface material");
                    }
                }
                const auto a=surface(m[0]),b=surface(m[1]);
                return compiler::graph::mix(graph, a, b, choose(m,scalar(p,"amount",.5f)));
            }
            if (boundary_type(e.type)) { return simple(nt::transparent_bsdf,gray(1)); }
            if (e.type=="diffuse") {
                // A PBRT Lambertian is supported on the hemisphere of Ns
                // containing the incident direction. Ng determines ray offsets.
                const auto result=simple(nt::diffuse_bsdf,albedo(spectrum(p,"reflectance",gray(.5f))));
                property(result.node,"ShadingFrame",Literal::boolean(true));
                return result;
            }
            if (e.type=="diffusetransmission") {
                const auto id=physical("DIFFUSE_TRANSMISSION");
                const auto s=scalar(p,"scale",1.f);
                input(id,"Reflectance",scaled(spectrum(p,"reflectance",gray(.25f)),s));
                input(id,"Transmittance",scaled(spectrum(p,"transmittance",gray(.25f)),s));
                return {id,"Closure"};
            }
            if (e.type=="dielectric") {
                const auto id=physical("DIELECTRIC");
                scene::optical_table::Curves curves;
                auto eta=interface_ior(p,"eta",curves);
                curves.invert=exterior;
                optical_table(id,curves);
                input(id,"IOR",exterior ? math("DIVIDE",1.f,eta):eta);
                if (axes(id,p)) { input(id,"Tangent",parameter_tangent()); }
                return {id,"Closure"};
            }
            if (e.type=="thindielectric") {
                const auto id=physical("THIN_DIELECTRIC");
                scene::optical_table::Curves curves;
                input(id,"IOR",interface_ior(p,"eta",curves));
                optical_table(id,curves);
                return {id,"Closure"};
            }
            if (e.type=="conductor") { return conductor(p); }
            if (e.type=="coateddiffuse" || e.type=="coatedconductor") { return coated(p,e.type=="coatedconductor"); }
            if (e.type=="hair") { return hair(p); }
            if (e.type=="subsurface") { return subsurface(p); }
            if (e.type=="measured") { return measured(p); }
            job.fail("unsupported PBRT material "+e.type);
        }();
        if (e.type!="mix" && e.type!="hair" && !boundary_type(e.type)) { normals(p,result.node); }
        job.check(p,"Material "+e.type);
        job.location=std::move(prev);
        stack.erase(name);
        return result;
    }
    OutputRef emission(const Entity &e) {
        const auto &p=e.params;
        auto prev=std::exchange(job.location,e.origin);
        if (e.type!="diffuse") { job.fail("unsupported area light "+e.type); }
        const auto id=graph.add_node(nt::emission);
        const bool both=p.flag("twosided",false);
        const auto *l=p.get("L");
        const auto *filename=p.get("filename");
        if (filename && l) { job.fail("area source cannot combine filename and L"); }
        Signal radiance=l ? emission_color(*l):Signal{gray(1)};
        if (filename) { radiance=image(filename->text(),mapped_uv(),ImageColorSpace::linear,true,"repeat","bilinear",true); }
        input(id,"Color",radiance);
        const auto scale=p.number("scale",1);
        Signal weight=scale;
        if (!both) { weight=scaled(exterior ? Signal{graph.add_node(nt::geometry),"Backfacing"}:
                                 math("SUBTRACT",1,{graph.add_node(nt::geometry),"Backfacing"}),scale,false); }
        input(id,"Strength",weight);
        material.emission_sampling=both ? EmissionSampling::front_back:
                                   exterior ? EmissionSampling::back:EmissionSampling::front;
        job.check(p,"AreaLightSource "+e.type);
        job.location=std::move(prev);
        return {id,"Closure"};
    }
    Signal voxel(const std::string &name) {
        const auto attr=graph.add_node(nt::attribute);
        property(attr,"Attribute",Literal::string(name));
        property(attr,"Stochastic",Literal::boolean(false));
        return {attr,"Fac"};
    }
    void volume(const std::string &name) {
        const auto &e=job.media.at(name);
        auto prev=std::exchange(job.location,e.origin);
        const auto &p=e.params;
        auto id=graph.add_node(nt::volume_coefficients);
        auto density=e.type=="homogeneous" ? Signal(1.f):voxel("density");
        density=scaled(density,p.number("scale",1),false);
        auto absorption=scaled(spectrum(p,"sigma_a"),density);
        input(id,"ScatterCoefficients",as_vector(scaled(spectrum(p,"sigma_s"),density)));
        input(id,"AbsorptionCoefficients",as_vector(absorption));
        input(id,"Anisotropy",scalar(p,"g"));
        const auto *s=p.get("Lescale");
        Signal le=job.emissive_media.contains(name) ? voxel("emission_scale"):Signal(s ? s->scalar():1.f);
        if (job.thermal_media.contains(name)) {
            const auto offset=p.number("temperatureoffset",p.number("temperaturecutoff",0));
            const auto t=scaled(math("SUBTRACT",voxel("temperature"),offset),p.number("temperaturescale",1),false);
            if (p.get("Le")) { job.fail("a temperature field and explicit Le are mutually exclusive"); }
            // PBRT's cutoff is in kelvin after offset and scale. Keep both
            // inputs scalar until the actual packet wavelengths are known.
            property(id,"EmissionModel",Literal::string("PEAK_BLACKBODY"));
            input(id,"EmissionTemperature",t);
            // Grid emission is radiance per nm in PBRT. Its pixel sensor
            // integrates that directly, whereas Psycles' spectral response
            // is normalized to the integral of CIE Y. Conventional lights
            // already apply their own photometric conversion.
            constexpr float cie_y_integral_nm=106.856895f;
            const auto radiance=scaled(le,cie_y_integral_nm,false);
            input(id,"EmissionScale",scaled(radiance,math("GREATER_THAN",t,100),false));
        } else if (const auto *v=p.get("Le")) {
            input(id,"EmissionCoefficients",as_vector(scaled(blend("MULTIPLY",absorption,job.color(*v,true)),le)));
        }
        graph.set_root(ShaderDomain::volume,OutputRef{id,"Volume"});
        job.check(p,"Medium "+e.type);
        job.location=std::move(prev);
    }
public:
    MaterialBuilder(Import &job,MaterialDesc &m,optics::TableCache &cache,bool fallback,
                    Frame frame=Frame::other)
        :Textures(job,m.shader),surface_frame(frame),material(m),tables(cache),fallback_tangent(fallback) {}
    void build_camera_medium(const std::string &name) {
        if (job.media.at(name).type!="homogeneous") {
            job.fail("camera medium requires a homogeneous world volume");
        }
        volume(name);
    }

    // PBRT-v4 DiffuseAreaLight treats a FloatConstantTexture of exactly
    // zero as a sampling-only emitter. Test the authored texture class:
    // an image or a procedural graph that evaluates to zero is a cutout.
    bool sampled_only(const Binding &b) {
        if (!b.emitter) { return false; }
        if (b.alpha.empty()) { return b.opacity==0.f; }
        const auto t=job.textures.find("float:"+b.alpha);
        return t!=job.textures.end() && t->second.type=="constant" &&
               lookup(b.alpha,false).number()==0.f;
    }
    void build(const Binding &b,bool sampled_only_emission) {
        const auto &e=job.materials.at(b.material);
        material.name=b.material.empty() || b.material.front()=='\1' ? e.type:b.material;
        if (material.name.empty()) { material.name="interface"; }
        const bool boundary=b.inside!=b.outside;
        if (boundary && !b.inside.empty() && !b.outside.empty()) {
            job.fail("two distinct non-vacuum media at a single boundary");
        }
        exterior=boundary && b.inside.empty();
        if (boundary) { volume(exterior ? b.outside:b.inside); }
        if (!boundary || !boundary_type(e.type) || b.emitter || !b.alpha.empty() || b.opacity<1.f) {
            auto s=surface(b.material);
            if (b.emitter) { s=compiler::graph::add(graph, s, emission(job.emitters.at(b.emitter))); }
            if (!sampled_only_emission && (b.opacity<1.f || !b.alpha.empty())) {
                s=compiler::graph::mix(graph, simple(nt::transparent_bsdf,gray(1)),s,b.alpha.empty() ? Signal(b.opacity):lookup(b.alpha,false));
            }
            graph.set_root(ShaderDomain::surface,s);
        }
    }
    bool has_surface_frame() const { return tangent.has_value(); }
};

// The regular UV tangent layer may be regenerated as MikkTSpace during
// upload. Keep the parametric derivative as a separate object-space attribute
// so that mirrored islands and explicit vertex S retain PBRT's orientation.
bool needs_tangent_fallback(const TriangleMeshDesc &mesh) {
    const auto &tangents=mesh.uv_tangents;
    if (tangents.values.empty()) { return false; }
    for (std::size_t i=0;i<mesh.triangles.size();++i) {
        const auto t=[&](unsigned j) {
            const auto &s=tangents.values[tangents.domain==MeshAttributeDomain::corner ?
                                          3*i+j:mesh.triangles[i][j]];
            return Vec3f{s.x,s.y,s.z};
        };
        // A positive projection of all three vectors on the first one
        // rules out a zero anywhere inside this triangle.
        const auto a=t(0);
        if (!(dot(a,a)>0.f && dot(a,t(1))>0.f && dot(a,t(2))>0.f)) { return true; }
    }
    return false;
}

// Compensate the rounded second product in a*b-c*d. Near-parallel UV
// columns otherwise lose the determinant or the derivative cross product.
float difference(float a,float b,float c,float d) {
    const float cd=c*d;
    return std::fma(a,b,-cd)+std::fma(-c,d,cd);
}
Vec3f difference(float a,Vec3f b,float c,Vec3f d) {
    return {difference(a,b.x,c,d.x),difference(a,b.y,c,d.y),difference(a,b.z,c,d.z)};
}
Vec3f frame_cross(Vec3f a,Vec3f b) {
    return {difference(a.y,b.z,a.z,b.y),difference(a.z,b.x,a.x,b.z),
            difference(a.x,b.y,a.y,b.x)};
}

void parameter_derivatives(TriangleMeshDesc &mesh,bool fallback) {
    auto &primary=mesh.float3_attributes["surface_dpdu"];
    const bool authored=!mesh.uv_tangents.values.empty();
    if (authored) {
        primary.domain=mesh.uv_tangents.domain;
        primary.values.reserve(mesh.uv_tangents.values.size());
        for (const auto &s:mesh.uv_tangents.values) { primary.values.push_back({s.x,s.y,s.z}); }
        if (!fallback) { return; }
    }
    auto &frame=authored ? mesh.float3_attributes["surface_dpdu_fallback"]:primary;
    frame.domain=MeshAttributeDomain::face;
    frame.values.reserve(mesh.triangles.size());
    for (std::size_t i=0;i<mesh.triangles.size();++i) {
        const auto &tri=mesh.triangles[i];
        const auto coord=[&](unsigned j) {
            return mesh.uv.values[mesh.uv.domain==MeshAttributeDomain::corner ? 3*i+j:tri[j]];
        };
        const auto a=coord(0),b=coord(1),c=coord(2);
        const auto e=mesh.positions[tri[0]]-mesh.positions[tri[2]];
        const auto f=mesh.positions[tri[1]]-mesh.positions[tri[2]];
        const auto det=difference(a.x-c.x,b.y-c.y,a.y-c.y,b.x-c.x);
        Vec3f u{},v{};
        if (std::abs(det)>=1.e-9f) {
            u=difference(b.y-c.y,e,a.y-c.y,f)*(1.f/det);
            v=difference(a.x-c.x,f,b.x-c.x,e)*(1.f/det);
        }
        const auto axis=frame_cross(u,v);
        if (!(dot(axis,axis)>0.f)) {
            // Duff et al.'s orthonormal basis for a singular parameterization.
            const auto n=frame_cross(f,e);
            if (dot(n,n)>0.f) {
                const auto z=unit(n);
                const float sign=std::copysign(1.f,z.z),k=-1.f/(sign+z.z);
                u={1.f+sign*z.x*z.x*k,sign*z.x*z.y*k,-sign*z.x};
            } else { u={1,0,0}; }
        }
        frame.values.push_back(u);
    }
}

} // namespace

void Import::build_materials() {
    std::set<MaterialId> oriented,with_fallback,sampled_only;
    std::set<MaterialId> interfaces,receivers;
    std::set<GeometryId> fallback_meshes;
    std::map<MaterialId,Frame> frames;
    const auto classify=[&](const auto &slots,Frame frame) {
        for (auto slot:slots) {
            auto [it,fresh]=frames.emplace(slot,frame);
            if (!fresh && it->second!=frame) { it->second=Frame::other; }
        }
    };
    for (const auto &[id,curve]:scene.curve_geometries) {
        classify(curve.material_slots,Frame::other);
    }
    for (const auto &[id,mesh]:scene.geometries) {
        classify(mesh.material_slots,!mesh.uv_tangents.values.empty() ? Frame::authored:
                 mesh.normals.values.empty() ? Frame::flat:Frame::smooth);
        if (needs_tangent_fallback(mesh)) {
            fallback_meshes.insert(id);
            with_fallback.insert(mesh.material_slots.begin(),mesh.material_slots.end());
        }
    }
    // A potentially zero interpolated S requests the derivative fallback
    // for the entire authored mesh. Partitioning must not change its layout.
    if (options.spatial_mesh_blocks && !fallback_meshes.empty()) {
        std::set<std::uint64_t> shapes;
        for (const auto &part:result.mesh_blocks) {
            if (fallback_meshes.contains(GeometryId{part.geometry})) { shapes.insert(part.shape); }
        }
        for (const auto &part:result.mesh_blocks) {
            if (shapes.contains(part.shape)) { fallback_meshes.insert(GeometryId{part.geometry}); }
        }
    }
    optics::TableCache cache;
    for (const auto &[binding,id] : bindings) {
        MaterialDesc m;
        MaterialBuilder builder(*this,m,cache,with_fallback.contains(id),frames[id]);
        const bool only=builder.sampled_only(binding);
        builder.build(binding,only);
        if (only) { sampled_only.insert(id); }
        if (options.mark_caustics) {
            const auto &type=materials.at(binding.material).type;
            if (type=="dielectric" || type=="thindielectric" || type=="conductor") {
                interfaces.insert(id);
            } else if (type=="diffuse" || type=="coateddiffuse" ||
                       type=="coatedconductor" || type=="diffusetransmission") {
                receivers.insert(id);
            }
        }
        if (builder.has_surface_frame()) { oriented.insert(id); }
        scene.materials.emplace(id,std::move(m));
    }
    // Imported triangle shapes have a single effective binding per mesh
    // block. Resolve it after instantiation, including every placement of
    // an object definition. A BSDF may be shared with visible objects.
    if (!sampled_only.empty()) {
        for (auto &[id,instance]:scene.instances) {
            const auto found=scene.geometries.find(instance.geometry);
            const bool curve=found==scene.geometries.end();
            const auto &slots=curve ? scene.curve_geometries.at(instance.geometry).material_slots:
                                      found->second.material_slots;
            const auto is_hidden=[&](MaterialId m) { return sampled_only.contains(m); };
            if (std::none_of(slots.begin(),slots.end(),is_hidden)) { continue; }
            if (curve || !instance.material_overrides.empty() ||
                !std::all_of(slots.begin(),slots.end(),is_hidden)) {
                fail("sampling-only area lights require a homogeneous triangle-mesh binding");
            }
            instance.visibility_mask=sampled_emission_only_visibility;
        }
    }
    if (!camera_medium.empty()) {
        if (!scene.world_shader) { scene.world_shader=MaterialId{bindings.size()+1u}; }
        auto &world=scene.materials[*scene.world_shader];
        if (world.name.empty()) { world.name="world"; }
        MaterialBuilder(*this,world,cache,false).build_camera_medium(camera_medium);
    }
    if (options.mark_caustics) {
        std::size_t caster_count=0,receiver_count=0;
        for (auto &[id,instance]:scene.instances) {
            const auto mesh=scene.geometries.find(instance.geometry);
            if (mesh==scene.geometries.end()) { continue; }
            const auto &slots=mesh->second.material_slots;
            // The frontend assigns one material per shape. Do not mark a
            // mixed interface as wholly specular.
            if (slots.size()!=1u || !instance.material_overrides.empty()) { continue; }
            instance.is_caustics_caster=interfaces.contains(slots.front());
            instance.is_caustics_receiver=receivers.contains(slots.front());
            caster_count+=instance.is_caustics_caster;
            receiver_count+=instance.is_caustics_receiver;
        }
        result.diagnostics.emplace_back("SPPM triangle placements: interfaces="+
            std::to_string(caster_count)+" receivers="+std::to_string(receiver_count));
    }
    if (oriented.empty()) { return; }
    for (auto &[id,mesh]:scene.geometries) {
        if (std::any_of(mesh.material_slots.begin(),mesh.material_slots.end(),
                        [&](MaterialId slot){return oriented.contains(slot);})) {
            parameter_derivatives(mesh,fallback_meshes.contains(id));
        }
    }
}

} // namespace psycles::adapter::pbrt::detail
