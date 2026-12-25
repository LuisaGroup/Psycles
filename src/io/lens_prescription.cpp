#include <psycles/render/lenses/compile.h>
#include <psycles/io/lens_prescription.h>
#include <psycles/io/optical_prescription.h>

#include <psycles/render/lenses/calibration.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <locale>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace psycles::io {
scene::CompoundLens load_pbrt_lens(const std::filesystem::path &file,float diagonal_mm,
                                                       float focus_m,float stop_mm,
                                                       std::span<const float> abbe_numbers) {
    std::ifstream stream(file);
    if (!stream) { throw std::runtime_error("cannot open lens prescription: "+file.string()); }
    stream.imbue(std::locale::classic());
    std::vector<psycles::render::lenses::Prescription> components;
    constexpr float mm=.001f;
    // PBRT permits whitespace-separated numbers and hash comments anywhere,
    // including across element boundaries.
    std::array<float,4> row{};
    size_t column=0;
    std::string line;
    while (std::getline(stream,line)) {
        if (const auto pos=line.find('#');pos!=std::string::npos) { line.resize(pos); }
        std::istringstream data(line);
        data.imbue(std::locale::classic());
        while (data>>std::ws && !data.eof()) {
            if (!(data>>row[column])) { throw std::runtime_error("invalid number in lens prescription"); }
            if (++column==4) {
                components.push_back({row[0]*mm,row[1]*mm,row[2],row[3]*mm});
                column=0;
            }
        }
    }
    if (stream.bad()||column!=0) { throw std::runtime_error("incomplete lens prescription"); }
    return psycles::render::lenses::calibrate(components,diagonal_mm*mm,focus_m,stop_mm*mm,abbe_numbers);
}

scene::CompoundLens
load_lens_prescription(const std::filesystem::path &file, float diagonal_mm, float focus_m, float stop_mm,
                       std::span<const float> abbe_numbers) {
    if (file.extension() != ".lensx") {
        return load_pbrt_lens(file, diagonal_mm, focus_m, stop_mm, abbe_numbers);
    }
    if (!abbe_numbers.empty()) {
        throw std::runtime_error("specify glass data in the .lensx prescription only");
    }
    try {
        return render::lenses::optics::compile(read_prescription(file, diagonal_mm, focus_m, stop_mm));
    } catch (const std::logic_error &e) {
        throw std::runtime_error(file.string() + ": " + e.what());
    }
}
} // namespace psycles::io
