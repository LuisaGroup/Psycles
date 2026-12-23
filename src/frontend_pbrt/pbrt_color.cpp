#include "pbrt_import.h"

#include <psycles/io/image.h>

#include <fstream>
#include <sstream>

#ifdef PSYCLES_WITH_OPENIMAGEIO
#include <OpenImageIO/imageio.h>
#endif

namespace psycles::frontend_pbrt::detail {
namespace {

struct NamedSpectrum {
    std::string_view name;
    Vec3f value;
    float abbe{};
};

#include "pbrt_named_colors.inl"

float interpolate(const std::vector<float> &v, float w) {
    if (w <= v.front()) { return v[1]; }
    for (std::size_t i=2;i<v.size();i+=2u) {
        if (w <= v[i]) { return std::lerp(v[i-1],v[i+1],(w-v[i-2])/(v[i]-v[i-2])); }
    }
    return v.back();
}

std::vector<float> spectrum_data(Import &job, const Value &v) {
    auto data = v.nums;
    if (!v.strings.empty()) {
        const auto path = job.resolve(v.text());
        job.depend(path);
        std::ifstream file(path);
        if (!file) { job.fail("unknown spectrum or SPD " + v.text()); }
        for (std::string line;std::getline(file,line);) {
            std::istringstream in(line.substr(0,line.find('#')));
            for (float x;in>>x;) { data.push_back(x); }
            if (!in.eof()) { job.fail("invalid spectral density file " + v.text()); }
        }
    }
    if (data.size()<2 || data.size()%2) { job.fail("expected wavelength/value spectral pairs"); }
    for (std::size_t i=2;i<data.size();i+=2u) {
        if (!(data[i]>data[i-2])) { job.fail("spectral wavelengths must increase"); }
    }
    return data;
}

// Smooth CIE 1931 fits by Wyman, Sloan and Shirley, JCGT 2013. For light
// spectra PBRT divides radiance by the integral against y-bar. Film's
// default CIE sensor integrates against the same functions, without another
// division by the CIE Y integral. RGB illuminants preserve their RGB scale.
Vec3f cie(float w) {
    const auto g = [w](float peak,float left,float right) {
        const float t=(w-peak)*(w<peak ? left:right);
        return std::exp(-.5f*t*t);
    };
    return { .362f*g(442.f,.0624f,.0374f)+1.056f*g(599.8f,.0264f,.0323f)-.065f*g(501.1f,.0490f,.0382f),
             .821f*g(568.8f,.0213f,.0247f)+.286f*g(530.9f,.0613f,.0322f),
            1.217f*g(437.f,.0845f,.0278f)+.681f*g(459.f,.0385f,.0725f)};
}

template<typename F>
Vec3f integrated_light(F value) {
    Vec3f xyz;
    for (int i=360;i<=830;++i) { xyz=xyz+cie(float(i))*float(value(float(i))); }
    if (!(xyz.y > 0.f)) { return {}; }
    xyz=xyz*(1.f/xyz.y);
    return {std::max(0.f,dot(xyz,{3.2404542f,-1.5371385f,-.4985314f})),
            std::max(0.f,dot(xyz,{-.969266f,1.8760108f,.041556f})),
            std::max(0.f,dot(xyz,{.0556434f,-.2040259f,1.0572252f}))};
}
} // namespace

Vec3f Import::rgb(Vec3f c, std::string_view space) {
    if (space == "srgb" || space.empty()) { return c; }
    const auto matrix = [&](Vec3f r,Vec3f g,Vec3f b) {
        return Vec3f{dot(r,c),dot(g,c),dot(b,c)};
    };
    if (space == "rec2020") {
        return matrix({1.660491f,-.587641f,-.072850f},{-.124550f,1.132900f,-.008349f},
                      {-.018151f,-.100579f,1.118730f});
    }
    if (space == "dci-p3" || space == "display-p3") {
        return matrix({1.22494f,-.22494f,0},{-.042057f,1.042057f,0},
                      {-.019638f,-.078636f,1.098274f});
    }
    if (space == "aces2065-1") {
        return matrix({2.52169f,-1.13413f,-.38756f},{-.27648f,1.37272f,-.09624f},
                      {-.01538f,-.15298f,1.16835f});
    }
    fail("unsupported ColorSpace " + std::string(space));
}

float Import::dispersion(const Value &v) {
    if (v.type != "spectrum") { return 0.f; }
    if (!v.strings.empty()) {
        for (const auto &s : named_spectra) { if (s.name == v.text()) { return s.abbe; } }
    }
    const auto data = spectrum_data(*this,v);
    const auto nd = interpolate(data,587.5618f);
    const auto spread = interpolate(data,486.1327f)-interpolate(data,656.2725f);
    return spread > 0.f && nd>1.f ? (nd-1.f)/spread : 0.f;
}

// An infinite light with a portal uses an image even when L is constant.
// Convert its original spectrum to a single texel. Normalizing to unit Y
// here would discard the spectrum's power before image-light scaling.
Vec3f Import::portal_texel(const Value &v) {
    const auto integrate=[](const auto &sample) {
        static_assert(std::size(spectrum_rgb_weights)==471);
        double r=0.,g=0.,b=0.;
        for (int nm=360;nm<=830;++nm) {
            const auto w=spectrum_rgb_weights[nm-360];
            const double power=sample(nm);
            r+=w.x*power; g+=w.y*power; b+=w.z*power;
        }
        return Vec3f{float(r),float(g),float(b)};
    };
    if (v.type=="blackbody") {
        const double kelvin=v.scalar();
        if (!(kelvin>0.)) { return {}; }
        // PBRT peak-normalizes Planck radiance at Wien's wavelength,
        // which can lie outside the visible interval.
        constexpr double c2=6.62606957e-34*299792458.*1.e9/1.3806488e-23;
        constexpr double wien_nm_k=2.8977721e6;
        const double peak=wien_nm_k/kelvin;
        return integrate([&](int nm) {
            const auto exponent=c2/(nm*kelvin);
            if (exponent>700.) { return 0.; }
            return std::pow(peak/nm,5.)*std::expm1(c2/wien_nm_k)/std::expm1(exponent);
        });
    }
    if (v.type=="spectrum") {
        if (!v.strings.empty()) {
            for (const auto &s:named_spectra) {
                if (s.name==v.text()) {
                    if (!s.name.starts_with("stdillum-")) {
                        approximate("named optical spectrum used as a portal light uses RGB samples");
                    }
                    return s.value;
                }
            }
        }
        const auto samples=spectrum_data(*this,v);
        return integrate([&](int nm) {
            // Files have finite support. Inline pairs extend their endpoints.
            if (!v.strings.empty() && (nm<samples.front() || nm>samples[samples.size()-2])) {
                return 0.f;
            }
            return interpolate(samples,float(nm));
        });
    }
    return color(v,true);
}

Vec3f Import::color(const Value &v, bool illuminant) {
    if (v.type == "rgb") {
        if (illuminant && v.space=="aces2065-1") {
            return io::evaluate_color_matrix(
                io::linear_light_matrix(io::LinearLightSpace::aces2065_1),v.triple());
        }
        return rgb(v.triple(),v.space);
    }
    if (v.type == "float" || v.type == "integer") { return gray(v.scalar()); }
    if (v.type == "blackbody") {
        const double t = v.scalar();
        if (t <= 0.) { return {}; }
        approximate("blackbody spectrum integrated against approximate CIE 1931 curves");
        return integrated_light([=](double w) {
            return std::pow(560./w,5.) / std::expm1(1.438776877e7/(w*t));
        });
    }
    if (v.type != "spectrum") { fail("expected RGB or spectrum, received " + v.type); }
    if (!v.strings.empty()) {
        const auto name = v.text();
        for (const auto &s : named_spectra) {
            if (s.name == name) {
                if (s.abbe > 0.f) { approximate("glass spectrum represented by nd and Abbe number"); }
                if (name.starts_with("metal-")) { approximate("complex metal spectrum sampled at 610/550/460 nm"); }
                return s.value;
            }
        }
    }
    const auto d = spectrum_data(*this,v);
    if (illuminant) {
        approximate("spectral light integrated against approximate CIE 1931 curves");
        return integrated_light([&](float w) { return interpolate(d,w); });
    }
    approximate("spectral material sampled at 610/550/460 nm");
    return {interpolate(d,610.f),interpolate(d,550.f),interpolate(d,460.f)};
}

ImageId Import::image(const std::string &file, ImageColorSpace encoding, ImageAlphaType alpha) {
    const auto path = resolve(file);
    depend(path);
    const auto key = path.generic_string() + "#" + std::to_string(int(encoding)) +
                     "/" + std::to_string(int(alpha));
    if (const auto it = image_cache.find(key); it != image_cache.end()) { return it->second; }
    const ImageId id{scene.images.size()+1u};
    ImageDesc image;
    image.name = file;
    image.color_space = encoding;
    image.source_path = path.string();
    image.alpha_type = alpha;
    image.source_format = path.extension().string().substr(1);
#ifdef PSYCLES_WITH_OPENIMAGEIO
    auto input = OIIO::ImageInput::open(image.source_path);
    if (!input || input->spec().width<1 || input->spec().height<1) {
        fail("invalid or unreadable image " + file + " " + OIIO::geterror());
    }
    image.width = unsigned(input->spec().width);
    image.height = unsigned(input->spec().height);
    if (encoding==ImageColorSpace::linear) {
        const auto *meta=input->spec().find_attribute("chromaticities");
        if (meta) {
            io::Chromaticities xy{};
            if (meta->type().basetype!=OIIO::TypeDesc::FLOAT ||
                meta->datasize()!=static_cast<int>(sizeof(xy))) {
                fail("invalid EXR chromaticities in "+file);
            }
            for (unsigned i=0;i<xy.size();++i) { xy[i]=meta->get_float_indexed(int(i)); }
            if (const auto space=io::linear_light_space(xy)) {
                light_spaces.emplace(id,*space);
            } else {
                approximate("unrecognised EXR chromaticities; assuming linear sRGB: "+file);
            }
        }
    }
#else
    fail("PBRT external images require OpenImageIO");
#endif
    scene.images.emplace(id,std::move(image));
    image_cache.emplace(key,id);
    return id;
}

} // namespace psycles::frontend_pbrt::detail
