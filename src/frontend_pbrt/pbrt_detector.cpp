#include "pbrt_detector.h"
#include "pbrt_import.h"

#include <iterator>

namespace psycles::frontend_pbrt::detail {
namespace {

struct DetectorProfile {
    std::string_view name;
    Vec3f sensitivity[48];
    float matrices[44][9];
};

#include "pbrt_detector_data.inl"

static_assert(std::size(detector_temperatures)==std::extent_v<decltype(DetectorProfile::matrices)>);

// Each knot is an upstream least-squares solution, including white balance.
// Interpolate in reciprocal kelvin, using a local stencil within one CIE
// daylight branch only. No interpolation through the Planckian transition.
std::array<Vec3f,3> calibration(const DetectorProfile &p, float temperature,
                                bool &interpolated) {
    const float cct = temperature * 1.4388f / 1.4380f;
    const auto day_begin = detector_planck_count;
    const auto hot_begin = day_begin + detector_day_count - 1;
    const auto first = cct < 4000.f ? 0u : temperature < 7000.f ? day_begin : hot_begin;
    const auto past = cct < 4000.f ? day_begin : temperature < 7000.f ?
                       hot_begin + 1 : std::size(detector_temperatures);
    const auto cell = std::lower_bound(detector_temperatures + first,
                                       detector_temperatures + past, temperature);
    const auto index = static_cast<std::size_t>(cell-detector_temperatures);
    interpolated = index == past || *cell != temperature;
    const auto start = std::clamp(index > 2 ? index-2 : 0, first, past-5);
    std::array<double,9> result{};
    for (size_t k=start; k<start+5; ++k) {
        const auto u = 1. / detector_temperatures[k];
        double w = 1.;
        for (size_t j=start; j<start+5; ++j) {
            if (j==k) { continue; }
            const auto v = 1. / detector_temperatures[j];
            w *= (1. / temperature - v) / (u-v);
        }
        for (size_t c=0;c<9;++c) { result[c] += p.matrices[k][c]*w; }
    }
    std::array<Vec3f,3> result_rows;
    for (size_t i=0;i<3;++i) {
        result_rows[i]={float(result[i*3]),float(result[i*3+1]),float(result[i*3+2])};
    }
    return result_rows;
}

contract::FilmSampleLimit inverse_response(const std::array<Vec3f,3> &rows, float limit) {
    const Vec3f a = cross(rows[1],rows[2]);
    const Vec3f b = cross(rows[2],rows[0]);
    const Vec3f c = cross(rows[0],rows[1]);
    const auto denom = dot(rows[0],a);
    if (!std::isfinite(denom) || std::abs(denom)<1.e-10f) {
        throw std::runtime_error("singular film detector calibration");
    }
    const auto inv = 1.f/denom;
    return {limit, Vec3f{a.x,b.x,c.x}*inv, Vec3f{a.y,b.y,c.y}*inv, Vec3f{a.z,b.z,c.z}*inv};
}

} // namespace

void configure_detector(PbrtFilmSettings &film, std::string sensor, float kelvin,
                        std::optional<float> max_component) {
    if (max_component && (!std::isfinite(*max_component) || *max_component<0.f)) {
        throw std::runtime_error("invalid Film maxcomponentvalue");
    }
    film.sensor=std::move(sensor);
    film.white_balance=kelvin;
    if (film.sensor=="cie1931" && kelvin==0.f) {
        // The default PixelSensor channels are CIE X/Y/Z. Match PBRT's
        // pinned sRGB XYZFromRGB as checked by the numeric sensor oracle.
        if (max_component) {
            film.sample_limit=contract::FilmSampleLimit{
                *max_component,
                {.4124580622f,.3575753868f,.1804371029f},
                {.2126736939f,.7151507735f,.07217483222f},
                {.01933397353f,.1191917434f,.9503020048f}};
        }
        return;
    }
    if (kelvin==0.f) { film.white_balance=kelvin=6500.f; }
    if (!std::isfinite(kelvin) || kelvin<detector_temperatures[0] ||
        kelvin>std::end(detector_temperatures)[-1]) {
        throw std::runtime_error("Film whitebalance requires a calibrated value from 2000 to 25000 K");
    }
    const auto *p=std::find_if(std::begin(detector_profiles),std::end(detector_profiles),
        [&](const auto &profile) { return profile.name==film.sensor; });
    if (p==std::end(detector_profiles)) {
        throw std::runtime_error("unsupported Film sensor "+film.sensor);
    }
    auto response=std::make_shared<contract::SpectralDetector>();
    response->to_rgb=calibration(*p,kelvin,film.interpolated_calibration);
    if (film.sensor!="cie1931") {
        response->sensitivity.reserve(471);
        for (size_t i=0;i<=470;++i) {
            const size_t index=std::min<size_t>(i/10,46);
            const auto t=float(i-10*index)/10.f;
            // Relative to the CIE-Y integral used to represent physical
            // radiance in the transport tables. Do not normalize each
            // camera channel separately, which would erase its gain.
            constexpr float inv_y_integral=1.f/106.856895f;
            response->sensitivity.emplace_back((p->sensitivity[index]*(1.f-t)+
                p->sensitivity[index+1]*t)*inv_y_integral);
        }
    }
    if (max_component) { film.sample_limit=inverse_response(response->to_rgb,*max_component); }
    film.detector=std::move(response);
}

} // namespace psycles::frontend_pbrt::detail
