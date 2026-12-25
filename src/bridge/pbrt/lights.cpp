#include "graph.h"

#include <psycles/io/image.h>

namespace psycles::adapter::pbrt::detail {

Vec2f equal_area_coordinates(Vec3f d) {
    const float radius = std::sqrt(std::max(1.f-std::abs(d.z),0.f));
    const float y = radius * (2.f/pi) * std::atan2(std::abs(d.y),std::abs(d.x));
    const float x = radius-y;
    return {.5f+.5f*std::copysign(d.z<0 ? 1.f-y:x,d.x),
            .5f+.5f*std::copysign(d.z<0 ? 1.f-x:y,d.y)};
}

namespace {
float map_illuminance(Import &job, const ImageDesc &image, Vec3f luma) {
#ifdef PSYCLES_WITH_OPENIMAGEIO
    const auto bytes = read_file(image.source_path);
    const auto payload = std::span{reinterpret_cast<const std::uint8_t *>(bytes.data()),bytes.size()};
    io::DecodedImageRgba rgba;
    std::string error;
    if (!io::decode_image_rgba(payload,image.source_path,rgba,&error)) { job.fail(error); }
    const auto read = [&](std::size_t i) {
        return rgba.float_pixels.empty() ? float(rgba.unorm8_pixels.at(i))/255.f : rgba.float_pixels.at(i);
    };
    // The reference measures in the unrotated light frame. On the equal
    // area square z=1-r^2 for the upper hemisphere, r=|2u-1|+|2v-1|.
    double sum{};
    for (unsigned j=0;j<rgba.height;++j) {
        for (unsigned i=0;i<rgba.width;++i) {
            const auto r=std::abs((2.f*float(i)+1.f)/float(rgba.width)-1.f) +
                         std::abs((2.f*float(j)+1.f)/float(rgba.height)-1.f);
            if (r>=1.f) { continue; }
            const auto k=4u*(std::size_t(j)*rgba.width+i);
            sum += (1.f-r*r)*dot({read(k),read(k+1),read(k+2)},luma);
        }
    }
    const auto lux=float(sum*2.*pi/(double(rgba.width)*rgba.height));
    if (!(lux>0.f)) { job.fail("infinite light illuminance normalization divides by zero"); }
    return lux;
#else
    (void)image;
    (void)luma;
    job.fail("image illuminance normalization requires OpenImageIO");
#endif
}

OutputRef infinite(Import &job, Graph &builder, const Entity &e) {
    const auto &p=e.params;
    const auto *L=p.get("L");
    const auto file=p.text("filename");
    float scale=p.number("scale",1.f);
    const auto lux=p.number("illuminance",-1.f);
    if (!file.empty() && L) { job.fail("an infinite light may not have both L and filename"); }
    auto &g=builder.graph;
    const auto *portal=p.get("portal");
    Signal radiance = gray(1.f);
    std::optional<io::LinearLightSpace> source_space;
    if (!file.empty()) {
        const auto image=job.image(file,ImageColorSpace::linear);
        const auto &desc=job.scene.images.at(image);
        if (desc.width!=desc.height) { job.fail("PBRT-v4 environment maps must be square " + file); }
        if (lux>0.f) {
            const auto weights=io::linear_light_luminance(job.light_space(image));
            scale*=lux/map_illuminance(job,desc,weights);
        }
        auto from_world=inverse(e.transform.start);
        from_world.elements[12]=from_world.elements[13]=from_world.elements[14]=0.f;
        const auto tc=g.add_node(nt::texture_coordinate,"Environment direction");
        const auto v=builder.cast(nt::point_to_vector,"Point",{tc,"Generated"},"Vector");
        const auto env=g.add_node(nt::environment_texture,file);
        builder.property(env,"Image",Literal::unsigned_integer(image.value));
        builder.property(env,"Projection",Literal::string("EQUAL_AREA"));
        builder.property(env,"Interpolation",Literal::string("Closest"));
        builder.property(env,"ColorSpace",Literal::string("Linear"));
        builder.input(env,"Vector",builder.transformed(v,from_world));
        source_space=job.light_space(image);
        radiance={env,"Color"};
        job.scene.world_sample_map_resolution = desc.width;
        job.scene.world_equal_area_frame = e.transform.start;
    } else if (portal) {
        const Vec3f constant = L ? job.portal_texel(*L) : gray(1.f);
        if (lux>0.f) {
            // The same upper-hemisphere quadrature as map_illuminance.
            // A 1x1 equal-area image has its sole sample at the pole.
            const auto y=dot(constant,Vec3f{.2126736939f,.7151507735f,.07217483222f});
            if (!(y>0.f)) { job.fail("portal illuminance normalization divides by zero"); }
            scale*=lux/(2.f*pi*y);
        }
        radiance=Vec3f{std::max(0.f,constant.x),std::max(0.f,constant.y),std::max(0.f,constant.z)};
    } else {
        if (L) { radiance=builder.emission_color(*L); }
        if (lux>0.f) { scale*=lux/pi; }
    }
    if (portal) {
        if (portal->nums.size()!=12u) { job.fail("expected four vertices for a light portal"); }
        const auto v=[&](unsigned i) {
            return Vec3f{portal->nums[i*3],portal->nums[i*3+1],portal->nums[i*3+2]};
        };
        const auto x=v(3)-v(0), y=v(1)-v(0);
        LightDesc l{.name="portal",.type=LightType::area};
        l.size=std::sqrt(dot(x,x)); l.size_y=std::sqrt(dot(y,y));
        const auto n=unit(cross(x,y)), center=(v(0)+v(2))*.5f;
        const auto error=v(2)-(v(0)+x+y);
        if (std::abs(dot(unit(x),unit(y)))>.001f ||
            std::sqrt(dot(error,error))>.001f*std::max(l.size,l.size_y)) {
            job.fail("nonrectangular portal");
        }
        // The portal is authored in world space. The light transform only
        // orients the environment image and must not transform the opening.
        l.transform=frame(unit(x),unit(y),n,center);
        l.is_portal=true;
        job.scene.lights.emplace(LightId{job.scene.lights.size()+1u},l);
        const auto mask=g.add_node(nt::environment_portal);
        builder.property(mask,"PortalToWorld",Literal::transform(frame(x*.5f,y*.5f,n,center)));
        radiance=builder.blend("MULTIPLY",radiance,{mask,"Mask"});
        if (!file.empty()) {
            job.approximate("portal evaluates equal-area source texels directly without PBRT rectification resampling");
        }
    }
    if (source_space) { radiance=builder.light_color(*source_space,radiance); }
    const auto id=g.add_node(nt::background);
    builder.input(id,"Color",radiance);
    builder.input(id,"Strength",scale);
    return {id,"Closure"};
}
} // namespace

void Import::build_lights() {
    MaterialDesc world{.name="PBRT world"};
    Graph graph{*this,world.shader};
    std::optional<OutputRef> background;
    for (const auto &e : lights) {
        location=e.origin;
        if (e.transform.animated()) { fail("animated analytic light unsupported"); }
        const auto &p=e.params;
        if (e.type=="infinite") {
            const auto ref=infinite(*this,graph,e);
            // A sum of differently oriented worlds has no single source grid.
            if (background || e.params.get("portal")) {
                scene.world_equal_area_frame.reset();
            }
            background=background ? compiler::graph::add(world.shader, *background, ref) : ref;
        } else {
            const auto &m=e.transform.start;
            LightDesc light;
            light.name=e.type+"-"+std::to_string(scene.lights.size()+1u);
            const auto *v = p.get(e.type=="distant" ? "L":"I");
            light.color=v ? color(*v,true) : gray(1.f);
            light.power=p.number("scale",1.f);
            const auto pos=point(m,p.vec("from"));
            if (e.type=="point" || e.type=="spot") {
                light.type=e.type=="spot" ? LightType::spot : LightType::point;
                light.is_sphere=false;
                const auto power=p.number("power",-1.f);
                float integral=4.f*pi;
                if (light.type==LightType::spot) {
                    const float outer=rad(p.number("coneangle",30.f));
                    const float inner=outer-rad(p.number("conedeltaangle",5.f));
                    if (outer<=0.f || outer>=pi*.5f || inner<0.f || inner>outer) { fail("invalid spot cone"); }
                    light.spot_angle=2.f*outer;
                    light.spot_smooth=(std::cos(inner)-std::cos(outer))/(1.f-std::cos(outer));
                    integral=pi*(2.f-std::cos(inner)-std::cos(outer));
                }
                if (power>0.f) { light.power*=power/integral; }
                // PBRT I is intensity; the shared normalized delta uses flux.
                light.power*=4.f*pi;
            } else if (e.type=="distant") {
                light.type=LightType::distant;
                const float target=p.number("illuminance",-1.f);
                if (target>0.f) { light.power*=target; }
            } else { fail("unsupported LightSource " + e.type); }
            if (light.type==LightType::point) {
                light.transform=frame({1,0,0},{0,1,0},{0,0,1},pos);
            } else {
                const auto z=unit(pos-point(m,p.vec("to",{0,0,1})));
                const auto tangent=std::abs(z.y)>.9f ? Vec3f{1,0,0} : Vec3f{0,1,0};
                const auto x=unit(cross(tangent,z));
                light.transform=frame(x,cross(z,x),z,pos);
            }
            scene.lights.emplace(LightId{scene.lights.size()+1u},std::move(light));
        }
        check(p,"LightSource " + e.type);
    }
    if (background) {
        world.shader.set_root(ShaderDomain::surface,background);
        const auto id=MaterialId{bindings.size()+1u};
        scene.materials.emplace(id,std::move(world));
        scene.world_shader=id;
    }
}

} // namespace psycles::adapter::pbrt::detail
