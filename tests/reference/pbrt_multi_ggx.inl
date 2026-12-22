// SPDX-License-Identifier: Apache-2.0
// Included by test_luisa_scattering_packets.cpp inside the anonymous namespace.
// A real XYZ3 kernel uses one proposal per paired single/multi draw. Check its
// unmodified PDF and the directional value correction independently on CPU.
namespace energy_check {
namespace tables=backend::cycles45_tables;
namespace opt=psycles::compiler::cycles_svm::scattering_options;

struct Case {
    const char *name;
    unsigned type;
    float x,y,mu,eta;
    unsigned handle;
};
constexpr unsigned thin=tag::type_scattering_thin_dielectric;
constexpr auto bare=(1ull<<glass)|(1ull<<metal)|(1ull<<thin);

class Lookup final: public psycles::test_support::DefaultCyclesSvmKernelGlobals {
    const BufferFloat &t;
    const backend::SpectrumInstance &s;
public:
    Lookup(const BufferFloat &data,const backend::SpectrumInstance &spec):t(data),s(spec){}
    Float cycles_bsdf_data(Expr<unsigned> i) const noexcept override { return t.read(i); }
    const backend::SpectrumInstance *spectrum() const noexcept override { return &s; }
    bool has_dispersive_materials() const noexcept override { return true; }
    bool xyz3_rough_dispersion() const noexcept override { return true; }
};

// Interpolate the versioned tables independently of the shader table reader.
double lookup(const std::vector<float> &data,unsigned offset,unsigned resolution,
              std::initializer_list<double> coords) {
    double value=0.;
    for (unsigned mask=0;mask<(1u<<coords.size());++mask) {
        double weight=1.;
        unsigned stride=1,index=offset,k=0;
        for (auto u:coords) {
            const auto x=std::clamp(u,0.,1.)*(resolution-1u);
            const unsigned a=unsigned(x),upper=(mask>>k++)&1u;
            weight*=upper ? x-a:1.-(x-a);
            index+=stride*std::min(a+upper,resolution-1u);
            stride*=resolution;
        }
        value+=weight*data.at(index);
    }
    return value;
}

double gain(const std::vector<float> &data,const Case &c,double mu,double eta,double n,double k) {
    if (c.type==thin || std::max(c.x,c.y)<.001f || (c.type==glass && eta==1.)) { return 1.; }
    const double roughness=std::pow(double(c.x)*c.y,.25);
    if (c.type==glass) {
        const auto base=eta<1. ? tables::ggx_glass_inv_e_offset:tables::ggx_glass_e_offset;
        const auto z=std::sqrt(std::abs((eta-1.)/(eta+1.)));
        return 1./lookup(data,base,16,{roughness,mu,z});
    }
    const auto e=lookup(data,tables::ggx_e_offset,32,{roughness,mu});
    const auto average=lookup(data,tables::ggx_eavg_offset,32,{roughness});
    const auto f0=S::conductor_channel(1.f,float(n),float(k));
    const auto f82=S::conductor_channel(1.f/7.f,float(n),float(k));
    const double f=6./7.,b=7.*(f0+(1.-f0)*std::pow(f,5)-f82)/std::pow(f,6);
    const double fss=std::clamp(f0+(1.-f0)/21.-b/126.,0.,1.);
    return 1.+(1.-e)/e*fss*average/(1.-fss*(1.-average));
}

bool check(Device &device,bool radiance,unsigned trials) {
    auto stream=device.create_stream();
    backend::SpectrumTableCache cache(device,stream);
    const auto spec=cache.get_or_create({.kind=psycles::contract::SpectrumKind::xyz3},&stream);
    const auto stock=backend::detail::make_cycles_bsdf_table_values(psycles::contract::ShaderColorSpace{});
    std::vector<float> data(stock.begin(),stock.end());
    if (data.size()!=tables::total_size || spec->dimension()!=3u) { return false; }
    auto append=[&](const std::vector<float> &record) {
        const auto offset=unsigned(data.size()-tables::total_size+1u);
        data.insert(data.end(),record.begin(),record.end());
        return offset;
    };
    optical::Curves mirror;
    mirror.metal_eta={360,.01f,830,.01f};
    mirror.metal_k={360,20.f,830,20.f};
    const auto clear=table(),colored=conductor();
    const unsigned bright=append(mirror.pack()),varied=append(colored),dispersive=append(clear);
    const Case cases[]{
        {"conducting_furnace",metal,.8f,.8f,.8f,1.f,bright},
        {"glass_enter",glass,.72f,.72f,.8f,1.5f,0u},
        {"glass_leave",glass,.72f,.72f,.8f,1.f/1.5f,0u},
        {"metal_axes",metal,.2f,.68f,.55f,1.f,varied},
        {"metal_oblique",metal,.8f,.8f,.32f,1.f,varied},
        {"glass_dispersive",glass,.2f,.68f,.55f,1.5f,dispersive},
        {"thin",thin,.6f,.6f,.8f,1.5f,0u},
        {"perfect_metal",metal,.0008f,0.f,.8f,1.f,bright},
        {"perfect_glass",glass,0.f,0.f,.8f,1.5f,0u},
        {"unity_glass",glass,.6f,.6f,.8f,1.f,0u}
    };
    constexpr unsigned fields=8;
    const unsigned total=unsigned(std::size(cases))*trials*2u;
    std::vector<luisa::float4> args,randoms(trials),values(total*fields);
    for (auto &c:cases) {
        args.emplace_back(c.x,c.y,c.mu,c.eta);
        args.emplace_back(float(c.type),float(c.handle),0.f,0.f);
    }
    std::mt19937 rng(823916u);
    auto uniform=[&]{return (float(rng()>>9)+.5f)*0x1p-23f;};
    for (auto &x:randoms) { x={uniform(),uniform(),uniform(),uniform()}; }
    const auto mode=radiance ? backend::physical_radiance:backend::adjoint_importance;
    Kernel1D program=[&](BufferFloat lut,BufferFloat4 inputs,BufferFloat4 random,BufferFloat4 output) {
        const UInt i=dispatch_x(),j=i/2u,h=(j/trials)*2u;
        const auto p=inputs.read(h),m=inputs.read(h+1u),r=random.read(j%trials);
        const UInt type=cast<unsigned>(m.x),offset=cast<unsigned>(m.y);
        const auto wavelengths=spec->sample_wavelengths(r.w);
        const auto normal=make_float3(0.f,0.f,1.f),tangent=make_float3(1.f,0.f,0.f);
        const auto identity=make_float4x4(1.f);
        const auto wi=make_float3(sqrt(1.f-p.z*p.z),0.f,p.z);
        // PBRT axes live in ScatteringParam. Cycles' legacy anisotropic
        // payload requires a full slot. Exercise both valid pool layouts.
        svm::ClosurePool pool{2u,{.may_have_anisotropic_microfacet=!radiance,
                                 .compact_64b_slots=radiance}};
        svm::ShaderData sd{make_float3(0.f),normal,normal,wi,
            svm::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,tangent,make_float3(0.f,1.f,0.f),identity,identity,0u,&pool};
        const auto a=pool.allocate(type,make_float3(1.f));
        const auto ok=pool.allocate_extra(a,1u);
        $if(ok) {
            const auto zero=make_float3(0.f);
            const UInt flags=select(1u,1u|opt::multi_ggx,(i&1u)!=0u);
            pool.set_normal(a.index,normal);
            pool.set_sample_weight(a.index,1.f);
            pool.set_scattering(a.index,{tangent,p.x,p.y,p.w,2.f,zero,zero,zero,.1f,0.f,0.f,0.f,8u,flags,offset,false});
            const Lookup kg(lut,*spec);
            const auto s=shader::bsdf_sample_spectral(kg,sd,a.index,r.xyz(),*spec,wavelengths,bare,mode);
            const auto e=shader::bsdf_eval_spectral(kg,sd,a.index,s.wo,*spec,wavelengths,bare,mode);
            output.write(i*fields,s.value.chunk_at(0));
            output.write(i*fields+1u,make_float4(s.wo,s.pdf));
            output.write(i*fields+2u,e.value.chunk_at(0));
            output.write(i*fields+3u,make_float4(e.pdf,s.eta,select(0.f,1.f,s.terminated_secondary),cast<float>(s.label)));
            output.write(i*fields+4u,e.lane_pdf->chunk_at(0));
            output.write(i*fields+5u,wavelengths.lambdas.chunk_at(0));
            output.write(i*fields+6u,s.lane_pdf->chunk_at(0));
            output.write(i*fields+7u,make_float4(p.z,0.f,0.f,0.f));
        };
    };
    auto fn=device.compile(program,ShaderOption{.enable_cache=false,.enable_fast_math=true});
    auto lut=device.create_buffer<float>(data.size());
    auto inputs=device.create_buffer<luisa::float4>(args.size());
    auto random=device.create_buffer<luisa::float4>(trials);
    auto output=device.create_buffer<luisa::float4>(values.size());
    stream<<lut.copy_from(data.data())<<inputs.copy_from(args.data())<<random.copy_from(randoms.data())
          <<fn(lut,inputs,random,output).dispatch(total)<<output.copy_to(values.data())<<synchronize();
    bool ok=true;
    for (unsigned id=0;id<std::size(cases);++id) {
        const auto &c=cases[id];
        unsigned proposals=0,accepted=0,invalid=0;
        Error sample_gain,eval_gain,sample_eval,pdf;
        double single=0.,multi=0.,physical=0.;
        for (unsigned i=0;i<trials;++i) {
            const auto *a=&values[(id*trials+i)*2*fields];
            const auto *b=a+fields;
            for (unsigned index:{1u,3u,4u,5u,6u,7u}) {
                const unsigned dimensions=index==1u||index==3u ? 4u:3u;
                for (unsigned j=0;j<dimensions;++j) {
                    if (!std::isfinite(a[index][j]) || a[index][j]!=b[index][j]) { ++proposals; }
                }
            }
            if (!(a[1].w>0.f)) { continue; }
            ++accepted;
            const bool delta=c.type==thin || std::max(c.x,c.y)<.001f || (c.type==glass && c.eta==1.f);
            if (!delta) {
                pdf.add(b[1].w,b[3].x);
            } else if (b[3].x!=0.f) { ++invalid; }
            for (unsigned l=0;l<3u;++l) {
                const auto at=[&](const std::vector<float> &record,optical::Header h) {
                    return optical::sample(optical::HostTable{record},unsigned(record[h]),a[5][l]);
                };
                const float n=c.handle==varied ? at(colored,optical::conductor_eta):.01f;
                const float k=c.handle==varied ? at(colored,optical::conductor_k):20.f;
                const float eta=c.handle==dispersive ? at(clear,optical::eta):c.eta;
                const float mu=radiance ? c.mu:std::abs(a[1].z);
                const float oriented=!radiance && a[1].z<0.f ? 1.f/eta:eta;
                const double weight=gain(data,c,mu,oriented,n,k);
                if (!delta) { eval_gain.add(b[2][l],weight*a[2][l]); }
                if (l && c.handle==dispersive) { continue; } // The sample only retains the hero.
                sample_gain.add(b[0][l],weight*a[0][l]);
                if (!delta) { sample_eval.add(b[0][l]/b[1].w,b[2][l]/b[3].x); }
                if (delta && (a[0][l]!=b[0][l] || b[2][l]!=0.f)) { ++invalid; }
            }
            const double unweighted=double(b[0].x)/b[1].w;
            single+=double(a[0].x)/a[1].w;
            multi+=unweighted;
            // Radiance refraction includes the change of measure. Remove
            // precisely that factor to test a lossless interface's energy.
            physical+=unweighted*(radiance ? double(b[3].y)*b[3].y:1.);
        }
        const auto corrected=physical/trials;
        std::cout<<c.name<<','<<(radiance ? "radiance":"importance")<<','<<trials<<','<<accepted<<','
                 <<proposals<<','<<invalid<<','<<sample_gain.relative()<<','<<eval_gain.relative()<<','
                 <<sample_eval.relative()<<','<<pdf.relative()<<','<<single/trials<<','<<multi/trials<<','
                 <<corrected<<'\n';
        const bool furnace=radiance && id<=2u;
        ok&=accepted>0 && proposals==0 && invalid==0 && sample_gain.relative()<2.e-5 &&
            eval_gain.relative()<2.e-5 && sample_eval.relative()<1.e-3 && pdf.relative()<1.e-3 &&
            (!furnace || std::abs(corrected-1.)<.04);
    }
    return ok;
}
bool run(Device &device) {
    std::cout<<"case,mode,trials,accepted,proposal_differences,delta_differences,sample_gain_rel,"
                "eval_gain_rel,weight_rel,pdf_rel,single,multi,eta_corrected\n";
    const bool r=check(device,true,16384u);
    const bool i=check(device,false,16384u);
    return r && i;
}
} // namespace energy_check
