// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "pbrt_import.h"
#include <psycles/contract/optical_table.h>
#include <psycles/contract/beam_diffusion.h>

#include <fstream>
#include <sstream>

namespace psycles::frontend_pbrt::detail::optics {

struct OpticalData {
    std::string_view name;
    std::span<const float> knots;
};
struct ScatteringPreset {
    std::string_view name;
    Vec3f sigma_s, sigma_a;
};

#include "pbrt_optical_data.inl"

inline std::vector<float> load(Import &job,const Value &v) {
    std::vector<float> knots=v.nums;
    if (!v.strings.empty()) {
        const auto name=v.text();
        for (auto &curve:optical_data) {
            if (curve.name==name) { return {curve.knots.begin(),curve.knots.end()}; }
        }
        const auto path=job.resolve(name);
        job.depend(path);
        std::ifstream input(path);
        if (!input) { job.fail("unknown optical spectrum or SPD "+name); }
        for (std::string line;std::getline(input,line);) {
            std::istringstream row(line.substr(0,line.find('#')));
            for (float x;row>>x;) { knots.push_back(x); }
            if (!row.eof()) { job.fail("invalid optical SPD "+name); }
        }
    }
    if (knots.size()<2 || knots.size()%2) { job.fail("expected wavelength/value optical pairs"); }
    for (std::size_t i=0;i<knots.size();i+=2u) {
        if (!std::isfinite(knots[i]) || !std::isfinite(knots[i+1]) || knots[i+1]<0.f ||
            (i && !(knots[i]>knots[i-2]))) { job.fail("invalid optical wavelength or coefficient"); }
    }
    return knots;
}

inline float at(const std::vector<float> &v,float wavelength) {
    if (wavelength<v.front() || wavelength>v[v.size()-2]) { return 0.f; }
    for (std::size_t i=2;i<v.size();i+=2) {
        if (wavelength<=v[i]) {
            return std::lerp(v[i-1],v[i+1],(wavelength-v[i-2])/(v[i]-v[i-2]));
        }
    }
    return v.back();
}

// Keep one copy per distinct set of curves. Measured and optical records
// are appended to the same immutable scene buffer in any material order.
struct TableCache {
    std::map<std::vector<float>,std::uint32_t> handles;
    std::map<std::tuple<float,float,bool>,std::uint32_t> beams;
    std::uint32_t beam(Import &job,float eta,float g,bool reflectance) {
        const auto key=std::tuple(eta,g,reflectance);
        if (const auto it=beams.find(key);it!=beams.end()) { return it->second; }
        const auto words=contract::beam_diffusion::make_table(eta,g,reflectance);
        if (!contract::beam_diffusion::valid_table(words)) { job.fail("invalid beam diffusion parameters"); }
        const auto handle=append(job,words);
        beams.emplace(key,handle);
        return handle;
    }
    std::uint32_t store(Import &job,const contract::optical_table::Curves &c) {
        if (c.empty()) { return 0u; }
        auto words=c.pack();
        if (!contract::optical_table::valid_table(words)) { job.fail("invalid optical table"); }
        if (const auto it=handles.find(words);it!=handles.end()) { return it->second; }
        const auto handle=append(job,words);
        handles.emplace(std::move(words),handle);
        return handle;
    }
private:
    static std::uint32_t append(Import &job,const std::vector<float> &words) {
        if (!job.measured_tables) {
            job.measured_tables=std::make_shared<std::vector<float>>();
            job.scene.measured_brdf_tables=job.measured_tables;
        }
        auto &data=*job.measured_tables;
        if (words.size()>UINT32_MAX-data.size()) { job.fail("optical table buffer too large"); }
        const auto handle=static_cast<std::uint32_t>(data.size()+1u);
        data.insert(data.end(),words.begin(),words.end());
        return handle;
    }
};
} // namespace psycles::frontend_pbrt::detail::optics
