#pragma once

#include "catmull_clark_subdiv.h"

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace psycles::adapter::usd {

struct PtexDispHandle {
    Ptex::PtexTexture *tex{nullptr};
    bool owned_tex{false};
    Ptex::PtexFilter *filter{nullptr};
};

[[nodiscard]] inline bool open_ptex_for_disp(
    const std::filesystem::path &path,
    Ptex::PtexCache *cache,
    PtexDispHandle &out) {
    if (path.empty() || !std::filesystem::exists(path)) return false;
    Ptex::String err;
    Ptex::PtexTexture *tex = cache != nullptr
                                 ? cache->get(path.string().c_str(), err)
                                 : Ptex::PtexTexture::open(path.string().c_str(), err, false);
    if (tex == nullptr) return false;
    Ptex::PtexFilter::Options opts(Ptex::PtexFilter::f_bilinear, false, 0.0f, false);
    Ptex::PtexFilter *flt = Ptex::PtexFilter::getFilter(tex, opts);
    if (flt == nullptr) {
        tex->release();
        return false;
    }
    out.tex = tex;
    out.owned_tex = true;
    out.filter = flt;
    return true;
}

inline void close_ptex_for_disp(PtexDispHandle &h) {
    if (h.filter != nullptr) {
        h.filter->release();
        h.filter = nullptr;
    }
    if (h.tex != nullptr && h.owned_tex) {
        h.tex->release();
    }
    h.tex = nullptr;
    h.owned_tex = false;
}

[[nodiscard]] inline float remap_pxr_displacement(
    float raw_val,
    const PtexDisplacementSpec &spec) noexcept {
    float remapped = raw_val;
    if (spec.remap_mode == 0) {
        remapped = raw_val * (raw_val >= 0.0f ? spec.height : spec.depth);
    } else if (spec.remap_mode == 1) {
        const float d = raw_val - spec.center;
        remapped = d * (d >= 0.0f ? spec.height : spec.depth);
    } else {
        const float d = raw_val - spec.center;
        if (d >= 0.0f) {
            remapped = (d / std::max(1.0f - spec.center, 1.0e-5f)) * spec.height;
        } else {
            remapped = (d / std::max(spec.center, 1.0e-5f)) * spec.depth;
        }
    }
    return spec.amount * remapped;
}

// A sampler is local to a single mesh evaluation. Limit-surface and uniform
// refinement use the same Ptex filters, channels and scalar remapping.
class PtexDisplacementSampler {
    const PtexDisplacementSpec &_spec;
    std::vector<PtexDispHandle> _handles;

    struct Interval {
        float low{std::numeric_limits<float>::infinity()};
        float high{-std::numeric_limits<float>::infinity()};

        void add(float v) {
            low = std::min(low, v);
            high = std::max(high, v);
        }
    };
    struct Layer {
        std::unordered_map<int, Interval> faces;
    };
    std::vector<Layer> _ranges;
    std::vector<unsigned char> _bytes;
    std::vector<float> _values;

    // Only the rate estimate uses extrema. Actual displacement always goes
    // through the full-resolution bilinear filter, including chart borders.
    bool read_range(std::size_t i, int face, Interval &result) {
        const auto &h = _handles[i];
        if (face < 0 || face >= h.tex->numFaces()) { return false; }
        auto &cache = _ranges[i].faces;
        if (const auto it = cache.find(face); it != cache.end()) {
            result = it->second;
            return true;
        }
        const auto &info = h.tex->getFaceInfo(face);
        const int nc = h.tex->numChannels();
        if (nc < 1) { return false; }
        if (info.isConstant()) {
            float value = 0.f;
            h.tex->getPixel(face, 0, 0, &value, 0, 1);
            if (!std::isfinite(value)) { return false; }
            result.add(value);
        } else {
            const auto n = static_cast<std::size_t>(info.res.u()) * info.res.v();
            if (!n || n > static_cast<std::size_t>(std::numeric_limits<int>::max()) / nc) { return false; }
            const auto size = n * nc;
            const auto type = h.tex->dataType();
            _bytes.resize(size * Ptex::DataSize(type));
            h.tex->getData(face, _bytes.data(), 0);
            if (type == Ptex::dt_uint8) {
                unsigned lo = 255u, hi = 0u;
                for (std::size_t k = 0; k < size; k += nc) {
                    const auto v = static_cast<unsigned>(_bytes[k]);
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
                result = {static_cast<float>(lo)/255.f, static_cast<float>(hi)/255.f};
            } else {
                _values.resize(size);
                Ptex::ConvertToFloat(_values.data(), _bytes.data(), type, static_cast<int>(size));
                for (std::size_t k = 0; k < size; k += nc) {
                    if (!std::isfinite(_values[k])) { return false; }
                    result.add(_values[k]);
                }
            }
        }
        cache.emplace(face, result);
        return true;
    }

public:
    explicit PtexDisplacementSampler(const PtexDisplacementSpec &spec) : _spec{spec} {}
    PtexDisplacementSampler(const PtexDisplacementSampler &) = delete;
    PtexDisplacementSampler &operator=(const PtexDisplacementSampler &) = delete;
    ~PtexDisplacementSampler() {
        for (auto &h : _handles) { close_ptex_for_disp(h); }
    }
    bool open(void *cache) {
        _handles.reserve(_spec.multiply_terms.size());
        _ranges.resize(_spec.multiply_terms.size());
        for (const auto &term : _spec.multiply_terms) {
            PtexDispHandle h;
            if (!open_ptex_for_disp(term.ptex_path, static_cast<Ptex::PtexCache *>(cache), h)) {
                return false;
            }
            _handles.push_back(h);
        }
        return !_handles.empty();
    }
    // Bilinear UNORM layers and their product stay in [0,1]. Float and
    // half maps can be unbounded, so retain full adaptive rates for them.
    float maximum_offset() const {
        for (const auto &h : _handles) {
            const auto type = h.tex->dataType();
            if (type != Ptex::dt_uint8 && type != Ptex::dt_uint16) {
                return std::numeric_limits<float>::infinity();
            }
        }
        return std::max(std::abs(remap_pxr_displacement(0.f, _spec)),
                        std::abs(remap_pxr_displacement(1.f, _spec)));
    }
    bool evaluate(std::uint32_t id, float u, float v, float &height) const {
        u = std::clamp(u, 0.f, 1.f);
        v = std::clamp(v, 0.f, 1.f);
        float value = 1.f;
        for (const auto &h : _handles) {
            if (id >= static_cast<std::uint32_t>(h.tex->numFaces())) { return false; }
            float sample = 0.f;
            h.filter->eval(&sample, 0, 1, static_cast<int>(id), u, v, 0.f, 0.f, 0.f, 0.f);
            if (!std::isfinite(sample)) { return false; }
            value *= sample;
        }
        height = remap_pxr_displacement(value, _spec);
        return std::isfinite(height);
    }
    bool footprint(std::uint32_t id, int &resolution, float &range) {
        Interval product{1.f, 1.f};
        resolution = 1;
        for (std::size_t i = 0; i < _handles.size(); ++i) {
            auto *tex = _handles[i].tex;
            if (id >= static_cast<std::uint32_t>(tex->numFaces())) { return false; }
            const auto &info = tex->getFaceInfo(static_cast<int>(id));
            Interval layer;
            if (!read_range(i, static_cast<int>(id), layer)) { return false; }
            if (!info.isNeighborhoodConstant()) {
                // The kernel straddles an edge at either end of the chart.
                resolution = std::max({resolution, info.res.u(), info.res.v()});
                for (int j = 0; j < 4; ++j) {
                    const int adjacent = info.adjfaces[j];
                    if (adjacent < 0) { continue; }
                    Interval other;
                    if (!read_range(i, adjacent, other)) { return false; }
                    layer.add(other.low);
                    layer.add(other.high);
                }
            }
            Interval next;
            next.add(product.low * layer.low);
            next.add(product.low * layer.high);
            next.add(product.high * layer.low);
            next.add(product.high * layer.high);
            product = next;
        }
        Interval mapped;
        mapped.add(remap_pxr_displacement(product.low, _spec));
        mapped.add(remap_pxr_displacement(product.high, _spec));
        if (product.low < _spec.center && product.high > _spec.center) { mapped.add(0.f); }
        range = mapped.high - mapped.low;
        return std::isfinite(range);
    }
};

} // namespace psycles::adapter::usd
#endif
