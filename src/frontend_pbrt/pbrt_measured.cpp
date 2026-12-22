#include "pbrt_measured.h"

#include <psycles/contract/measured_brdf.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>

namespace psycles::frontend_pbrt::detail {
namespace {
namespace layout = contract::measured_brdf;

[[noreturn]] void invalid(std::string what) {
    throw std::runtime_error("measured BRDF: " + std::move(what));
}

// Tensor metadata is little-endian and unaligned. Validate all extents before
// reading or allocating. Files with additional descriptive fields are allowed.
class Tensor {
    struct Field {
        std::uint8_t type{};
        std::uint64_t offset{};
        std::vector<std::uint32_t> dims;
        std::size_t count{1};
    };
    std::ifstream input;
    std::map<std::string, Field, std::less<>> fields;
    std::uint64_t size{};

    void read(void *p, std::size_t bytes) {
        if (!input.read(static_cast<char *>(p),static_cast<std::streamsize>(bytes))) {
            invalid("truncated tensor");
        }
    }
    template<typename T> T read() {
        static_assert(std::is_unsigned_v<T>);
        std::array<std::uint8_t,sizeof(T)> buf;
        read(buf.data(),buf.size());
        std::uint64_t x{};
        for (std::size_t i=0;i<buf.size();++i) { x |= std::uint64_t(buf[i]) << (8*i); }
        return static_cast<T>(x);
    }
    const Field &get(std::string_view key,std::uint8_t type,std::size_t rank) const {
        auto it=fields.find(key);
        if (it==fields.end() || it->second.type!=type || it->second.dims.size()!=rank) {
            invalid("missing or malformed field " + std::string(key));
        }
        return it->second;
    }

public:
    explicit Tensor(const std::filesystem::path &path) : input(path,std::ios::binary|std::ios::ate) {
        if (!input) { invalid("cannot open "+path.string()); }
        size=static_cast<std::uint64_t>(input.tellg());
        input.seekg(0);
        char magic[12];
        read(magic,sizeof(magic));
        if (std::memcmp(magic,"tensor_file",sizeof(magic))!=0 || read<std::uint16_t>()!=1u) {
            invalid("unsupported header or tensor version");
        }
        const auto count=read<std::uint32_t>();
        if (count>1024u) { invalid("excessive field count"); }
        for (std::uint32_t i=0;i<count;++i) {
            std::string name(read<std::uint16_t>(),'\0');
            read(name.data(),name.size());
            const auto rank=read<std::uint16_t>();
            Field field;
            field.type=read<std::uint8_t>();
            field.offset=read<std::uint64_t>();
            if (rank>16u || field.offset>size) { invalid("invalid field header"); }
            for (unsigned j=0;j<rank;++j) {
                const auto dim=read<std::uint64_t>();
                if (!dim || dim>layout::max_table_size/field.count) { invalid("invalid " + name + " extent"); }
                field.dims.push_back(static_cast<std::uint32_t>(dim));
                field.count*=std::size_t(dim);
            }
            if (!fields.emplace(std::move(name),std::move(field)).second) { invalid("duplicate field"); }
        }
        const auto data=static_cast<std::uint64_t>(input.tellg());
        for (const auto &[name,field] : fields) {
            if (field.offset<data) { invalid("field overlaps header: "+name); }
        }
        static_cast<void>(get("description",1u,1u));
        const auto &jac=get("jacobian",1u,1u);
        input.seekg(static_cast<std::streamoff>(jac.offset));
        if (jac.count!=1 || read<std::uint8_t>()!=1u) { invalid("unsupported Jacobian convention"); }
    }

    struct Data {
        std::vector<std::uint32_t> shape;
        std::vector<float> values;
    };

    Data floats(std::string_view key,std::size_t rank) {
        const auto &field=get(key,10u,rank);
        if (field.count>(size-field.offset)/4) { invalid("truncated "+std::string(key)); }
        Data out{field.dims,std::vector<float>(field.count)};
        input.seekg(static_cast<std::streamoff>(field.offset));
        if constexpr (std::endian::native==std::endian::little) {
            read(out.values.data(),out.values.size()*sizeof(float));
        } else {
            for (auto &f : out.values) { f=std::bit_cast<float>(read<std::uint32_t>()); }
        }
        for (float f : out.values) {
            if (!std::isfinite(f)) { invalid("nonfinite "+std::string(key)); }
        }
        return out;
    }
};

void increasing(const std::vector<float> &values) {
    if (values.size()<2 || std::adjacent_find(values.begin(),values.end(),std::greater_equal<>())!=values.end()) {
        invalid("sample positions must increase");
    }
}

void append_warp(std::vector<float> &out, const Tensor::Data &field,
                 std::uint32_t theta_count, std::uint32_t phi_count) {
    const auto n=theta_count*phi_count;
    const auto &s=field.shape;
    if (s[0]!=phi_count || s[1]!=theta_count || s[2]<2u || s[3]<2u) { invalid("incompatible scattering distribution"); }
    const auto width=s[3],height=s[2],pixels=width*height;
    const std::size_t stride=2u*pixels+height;
    if (stride*n>layout::max_table_size-out.size()) { invalid("distribution too large"); }
    for (unsigned a=0;a<n;++a) {
        const auto offset=out.size();
        out.resize(offset+stride);
        auto *pdf=out.data()+offset;
        auto *rows=pdf+pixels;
        auto *cdf=rows+pixels;
        const float *values=field.values.data()+a*pixels;
        double mass=0.;
        for (std::uint32_t y=0;y<height;++y) {
            const auto k=y*width;
            double row=0.;
            for (std::uint32_t x=0;x<width;++x) {
                const float v=values[k+x];
                if (v<0.f) { invalid("negative sampling density"); }
                pdf[k+x]=v;
                if (x) { row+=.5*(double(values[k+x-1])+v); }
                rows[k+x]=static_cast<float>(row);
            }
            if (y) { mass+=.5*(double(rows[k-1])+rows[k+width-1]); }
            cdf[y]=static_cast<float>(mass);
        }
        if (!(cdf[height-1]>0.f && std::isfinite(cdf[height-1]))) { invalid("invalid distribution integral"); }
        const auto normalization=1.f/cdf[height-1];
        for (auto &v : std::span<float>(pdf,stride)) { v*=normalization; }
    }
}
} // namespace

std::vector<float> read_measured(const std::filesystem::path &path) {
    Tensor t(path);
    const auto phi=t.floats("phi_i",1);
    const auto azimuth_count=phi.shape[0];
    if (azimuth_count>1u) { increasing(phi.values); }
    if (azimuth_count>2u) {
        const float span=phi.values.back()-phi.values.front();
        if (std::nearbyint(6.28318530718f/span)!=1.f) {
            invalid("symmetry-reduced azimuth tensors are unsupported by PBRT-v4");
        }
    }
    const auto theta=t.floats("theta_i",1),waves=t.floats("wavelengths",1);
    increasing(theta.values);
    increasing(waves.values);
    const auto n=theta.shape[0];
    if (n>layout::max_table_size/azimuth_count) { invalid("excessive incident angle count"); }
    const auto slices=azimuth_count*n;
    std::vector<float> table(layout::header_size);
    table[layout::angle_count]=float(n);
    auto mark=[&](layout::Header key) { table[key]=float(table.size()); };
    auto append=[&](const std::vector<float> &v) {
        if (v.size()>layout::max_table_size-table.size()) { invalid("table too large"); }
        table.insert(table.end(),v.begin(),v.end());
    };
    mark(layout::angles);
    append(theta.values);
    if (azimuth_count>1u) { append(phi.values); }
    auto function=[&](const char *name,layout::Header key,layout::Header width) {
        const auto field=t.floats(name,2);
        if (field.shape[0]<2u || field.shape[1]<2u) { invalid("invalid function dimensions"); }
        table[width]=float(field.shape[1]);
        table[width+1]=float(field.shape[0]);
        mark(key);
        append(field.values);
    };
    function("ndf",layout::ndf,layout::ndf_width);
    function("sigma",layout::sigma,layout::sigma_width);
    auto distribution=[&](const char *name,layout::Header key,layout::Header width) {
        const auto field=t.floats(name,4);
        table[width]=float(field.shape[3]);
        table[width+1]=float(field.shape[2]);
        mark(key);
        append_warp(table,field,n,azimuth_count);
    };
    distribution("vndf",layout::visible,layout::visible_width);
    distribution("luminance",layout::luminance,layout::luminance_width);
    const auto spectra=t.floats("spectra",5);
    const auto &s=spectra.shape;
    if (s[0]!=azimuth_count || s[1]!=n || s[2]!=waves.shape[0] || float(s[3])!=table[layout::luminance_height]
            || float(s[4])!=table[layout::luminance_width]) { invalid("incompatible spectral grid"); }
    mark(layout::colors);
    const auto pixels=s[3]*s[4];
    if (std::size_t(pixels)*3u*slices>layout::max_table_size-table.size()) { invalid("spectral table too large"); }
    const auto &w=waves.values;
    for (std::uint32_t a=0;a<slices;++a) {
        // Keep the compact three-channel lookup for non-spectral kernels.
        for (const float lambda : {610.f,550.f,460.f}) {
            const auto it=std::lower_bound(w.begin()+1,w.end()-1,lambda);
            const auto j=static_cast<std::size_t>(it-w.begin());
            const auto weight=std::clamp((lambda-w[j-1])/(w[j]-w[j-1]),0.f,1.f);
            const auto first=(a*w.size()+j-1)*pixels;
            for (std::uint32_t i=0;i<pixels;++i) {
                table.push_back(std::lerp(spectra.values[first+i],spectra.values[first+i+pixels],weight));
            }
        }
    }
    // Preserve the measured values. Interpolate in angle, wavelength and
    // visible-normal coordinates at the actual wavelengths on spectral paths.
    if (1u+w.size()+spectra.values.size()>layout::max_table_size-table.size()) {
        invalid("spectral table exceeds the exact index range");
    }
    table.push_back(float(w.size()));
    append(w);
    append(spectra.values);
    table[layout::length]=float(table.size());
    if (!layout::valid_table(table)) { invalid("invalid angular or spectral record"); }
    return table;
}

} // namespace psycles::frontend_pbrt::detail
