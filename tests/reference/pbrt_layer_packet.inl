// SPDX-License-Identifier: Apache-2.0
// Consume compiler words, not a serialized replacement scene. Tests use the
// original material's literal input words and optical curves. For a texture
// input, the caller supplies an explicit post-texture endpoint for the stack.
// Neither the image filter nor geometry intersection is exercised here.
namespace layer_packet {
// Trace the 0.99999 VNDF tangent switch for incidence near the local pole.
// A one-ULP change in normalisation can rotate the entire random azimuth.
// Replay one crossed comparison in a copy of the host test, while keeping
// the unmodified device and host residuals in the evidence.
struct TangentAudit : pbrt_oracle::ScalarOps {
    static inline thread_local unsigned choice=0,steps=0;
    static inline thread_local float z=0.f,switched=0.f;
    static V unit(V v) {
        const auto w=pbrt_oracle::ScalarOps::unit(v);
        if (v.z!=0.f) z=std::abs(w.z);
        return w;
    }
    static V pick3(bool yes,V a,V b) {
        if (b.x==1.f && b.y==0.f && b.z==0.f && a.z==0.f &&
            std::abs(z-.99999f)<=4.f*0x1p-24f && ++steps==choice) {
            switched=z;
            yes=!yes;
        }
        return yes ? a:b;
    }
};
using Replay=psycles::sampling::LayeredSurface<TangentAudit>;

bool run(Device &device,const char *path,float endpoint,bool angular=false,bool tilted=false) {
    constexpr unsigned fields=10,angles=3u;
    std::ifstream f(path,std::ios::binary);
    std::uint32_t info[4]{};
    f.read(reinterpret_cast<char *>(info),sizeof(info));
    if (!f || info[0]!=0x534d5631u || (info[1]!=painted && info[1]!=plated && !(angular && info[1]==glass)) ||
        info[2]!=21u || info[3]>1048576u) throw std::runtime_error("invalid SVM fixture");
    std::vector<unsigned> code(info[2]);
    std::vector<float> tables(info[3]);
    f.read(reinterpret_cast<char *>(code.data()),code.size()*sizeof(unsigned));
    if (!tables.empty()) f.read(reinterpret_cast<char *>(tables.data()),tables.size()*sizeof(float));
    if (!f || f.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("bad SVM record length");
    const bool mapped=(code[0]>>8u)==(SVM_INPUT_STACK_OFFSET_MASK>>8u);
    const auto type=info[1];
    const bool coated_metal=type==plated;
    const bool bare=type==glass;
    namespace direct=pbrt_oracle::direct;
    const auto sets=direct::sets(bare);
    const unsigned trials=angular?8192u:32768u;
    const unsigned total=trials*(angular?unsigned(sets.size()):angles);
    const auto handle=code[19],normal_slot=code[20]&255u,texture_slot=code[0]&255u;
    if (mapped!=(endpoint>=0.f) || endpoint>1.f ||
        (normal_slot>252u && normal_slot!=255u) || (mapped && texture_slot>252u) ||
        (code[20]>>8u)!=255u || code[17]!=10u || code[18]!=1u ||
        (coated_metal && (handle!=1u || !optical::valid_table(tables))) ||
        (!coated_metal && handle!=0u)) throw std::runtime_error("unsupported SVM test input");
    for (unsigned i=unsigned(mapped);i<17u;++i) {
        if (!std::isfinite(std::bit_cast<float>(code[i]))) throw std::runtime_error("need literal layer input");
    }
    auto stream=device.create_stream();
    backend::SpectrumTableCache cache(device,stream);
    const auto spec=cache.get_or_create({.kind=psycles::contract::SpectrumKind::xyz3},&stream);
    std::vector<luisa::float4> in(total*(angular?3u:2u)),values(total*fields);
    if (angular) {
        for (unsigned k=0;k<sets.size();++k) {
            direct::Draw proposals,independent;
            independent.state.seed(701731u);
            for (unsigned j=0;j<trials;++j) {
                const auto i=k*trials+j;
                const auto ray=proposals.next(sets[k]);
                in[2u*i]={independent.uniform(),independent.uniform(),independent.uniform(),.43f/3.f};
                in[2u*i+1u]={ray.v.x,ray.v.y,ray.v.z,ray.back?1.f:0.f};
                in[2u*total+i]={ray.d.x,ray.d.y,ray.d.z,ray.q};
            }
        }
    } else
    for (unsigned a=0;a<angles;++a) {
        std::mt19937 gen(711025);
        auto u=[&]{return (float(gen()>>9)+.5f)*0x1p-23f;};
        const float theta=std::array{0.f,40.f,65.f}[a]*S::pi/180.f;
        for (unsigned j=0;j<trials;++j) {
            const auto i=a*trials+j;
            // Decode hero 0 and .43 within its stratum, as in the host XYZ3 oracle.
            in[2u*i]={u(),u(),u(),.43f/3.f};
            const float z=u(),phi=2.f*S::pi*u();
            in[2u*i+1u]={std::sin(theta),std::cos(theta),z,phi};
        }
    }
    const auto model_mask=1ull<<type;
    Kernel1D program=[&](BufferUInt words,BufferFloat lut,BufferFloat4 inputs,BufferFloat4 out) {
        const UInt i=dispatch_x();
        const auto r=inputs.read(i*2u),u=inputs.read(i*2u+1u);
        const auto wavelengths=spec->sample_wavelengths(r.w);
        const Float3 normal=tilted ? make_float3(.36f,.48f,.8f):make_float3(0.f,0.f,1.f);
        const Float3 tangent=tilted ? make_float3(.8f,-.6f,0.f):make_float3(1.f,0.f,0.f);
        const auto binormal=cross(normal,tangent);
        const auto world=[&](Float3 v)->Float3 {
            if (!tilted) return v;
            return v.x*tangent+v.y*binormal+v.z*normal;
        };
        const auto identity=make_float4x4(1.f);
        const Float3 wi=angular?world(u.xyz()):make_float3(u.x,0.f,u.y);
        svm::ClosurePool pool{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        svm::ShaderData sd{make_float3(0.f),normal,normal,wi,
            svm::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,tangent,binormal,identity,identity,0u,&pool};
        if (angular) {
            $if(u.w>0.f) { sd.flag|=svm::shader_data_backfacing; };
        }
        UInt cursor_offset=0u;
        shader::Cursor reader{words,cursor_offset};
        shader::Stack stack{SVM_STACK_SIZE,3u};
        if (normal_slot!=255u) shader::stack_store_float3(stack,normal_slot,normal);
        if (mapped) shader::stack_store_float3(stack,texture_slot,make_float3(endpoint));
        shader::node_scattering(reader,stack,type,make_float3(1.f),1.f,sd);
        const auto p=pool.scattering(0u);
        const auto spectral=spec->decode_reflectance_eval(p.primary,wavelengths);
        const Globals kg(lut,*spec);
        const auto s=shader::bsdf_sample_spectral(kg,sd,0u,r.xyz(),*spec,wavelengths,
                                                  model_mask,backend::physical_radiance);
        const Float3 d=angular?world(inputs.read(2u*total+i).xyz()):
            make_float3(sqrt(1.f-u.z*u.z)*cos(u.w),sqrt(1.f-u.z*u.z)*sin(u.w),u.z);
        const auto e=shader::bsdf_eval_spectral(kg,sd,0u,d,*spec,wavelengths,model_mask,
                                                backend::physical_radiance);
        out.write(i*fields,s.value.chunk_at(0));
        const Float3 local=tilted ? make_float3(dot(s.wo,tangent),dot(s.wo,binormal),dot(s.wo,normal)):s.wo;
        out.write(i*fields+1u,make_float4(local,s.pdf));
        out.write(i*fields+2u,e.value.chunk_at(0));
        out.write(i*fields+3u,make_float4(e.pdf,p.ior,p.thickness,cast<float>(pool.common(0u).type)));
        out.write(i*fields+4u,make_float4(p.alpha_u,p.alpha_v,p.base_u,p.base_v));
        out.write(i*fields+5u,wavelengths.lambdas.chunk_at(0));
        out.write(i*fields+6u,spectral.chunk_at(0));
        out.write(i*fields+7u,make_float4(p.primary,cast<float>(p.optical_table)));
        out.write(i*fields+8u,make_float4(p.secondary,cast<float>(p.samples)));
        if (angular) {
            Float again=0.f;
            $if(s.pdf>0.f) {
                const auto replay=shader::bsdf_eval_spectral(kg,sd,0u,s.wo,*spec,wavelengths,model_mask,
                                                               backend::physical_radiance);
                again=replay.pdf;
            };
            out.write(i*fields+9u,make_float4(again,0.f,0.f,0.f));
        }
    };
    auto fn=device.compile(program,ShaderOption{.enable_cache=false,.enable_fast_math=true});
    if (tables.empty()) tables.push_back(0.f);
    auto lut=device.create_buffer<float>(tables.size());
    auto words=device.create_buffer<unsigned>(code.size());
    auto input=device.create_buffer<luisa::float4>(in.size());
    auto output=device.create_buffer<luisa::float4>(values.size());
    stream<<words.copy_from(code.data())<<lut.copy_from(tables.data())<<input.copy_from(in.data())
          <<fn(words,lut,input,output).dispatch(total)<<output.copy_to(values.data())<<synchronize();
    auto xyz=[](auto v){return V{v.x,v.y,v.z};};
    auto get=[&](unsigned index){return std::bit_cast<float>(code.at(index));};
    const auto alpha=values[4],nm=values[5];
    const auto spectrum=[&](optical::Header h) {
        const auto offset=unsigned(tables.at(h));
        const auto query=[&](float w){return optical::sample(optical::HostTable{tables},offset,w);};
        return V{query(nm.x),query(nm.y),query(nm.z)};
    };
    const auto primary=coated_metal?spectrum(optical::conductor_eta):xyz(values[6]);
    const auto secondary=coated_metal?spectrum(optical::conductor_k):V{};
    const Layer reference({S::ggx(get(9),get(10)),S::ggx(get(11),get(12)),get(13),coated_metal,
        primary,secondary,{},get(14),get(15),code[17],code[18]},true);
    std::cout<<std::setprecision(9)<<"params,"<<type<<','<<alpha.x<<','<<alpha.y<<','<<alpha.z<<','
             <<alpha.w<<','<<values[3].y<<','<<values[3].z<<','<<values[7].w<<','<<values[8].w
             <<"\nnm,"<<nm.x<<','<<nm.y<<','<<nm.z<<"\nprimary,"<<primary.x<<','<<primary.y<<','
             <<primary.z<<"\nsecondary,"<<secondary.x<<','<<secondary.y<<','<<secondary.z<<'\n';
    if (angular) {
        std::ofstream rows("direct.csv"),pairs("directions.csv");
        if (!rows || !pairs) throw std::runtime_error("cannot write direct evidence");
        direct::Stats::header(rows);
        std::ofstream result("combined.csv");
        if (!result) throw std::runtime_error("cannot write combined estimator");
        direct::Complement::header(result);
        pairs<<std::setprecision(9)<<"set,i,vx,vy,vz,dx,dy,dz,q,device0,device1,device2,pdf,host0,host1,host2,host_pdf\n";
        bool pass=true;
        std::cout<<"set,eval_rel,pdf_rel,sample_weight_rel,sample_pdf_rel,accepted,disagree,branches\n";
        for (unsigned k=0;k<sets.size();++k) {
            direct::Stats observed,host;
            direct::Complement hit;
            Error eval,pdf,weight,sampled_pdf;
            unsigned accepted=0,disagree=0,branches=0;
            const float eta=sets[k].back ? 1.f/get(13):get(13);
            for (unsigned j=0;j<trials;++j) {
                const auto i=k*trials+j;
                const auto *p=&values[i*fields];
                const auto r=in[2*i],u=in[2*i+1],d=in[2*total+i];
                const direct::Ray ray{xyz(u),xyz(d),d.w,u.w>0.f};
                const S::Random variates{r.z,r.x,r.y};
                if (p[4].x!=get(9) || p[4].y!=get(10) || p[4].z!=get(11) || p[4].w!=get(12) ||
                    std::abs(p[3].y-eta)>2.e-6f || p[3].z!=get(14) || p[3].w!=float(type) ||
                    p[7].w!=float(handle) || p[8].w!=float(code[18])) throw std::runtime_error("bad material route");
                const auto e=bare ? S::glass_eval(ray.v,ray.d,S::ggx(get(9),get(10)),eta,true):
                                    reference.eval(ray.v,ray.d);
                const auto s=bare ? S::glass_sample(ray.v,S::ggx(get(9),get(10)),eta,variates,true):
                                    reference.sample(ray.v,variates);
                observed.add(ray,xyz(p[2]),p[3].x);
                hit.add(sets[k],ray,xyz(p[2]),p[3].x,xyz(p[1]),xyz(p[0]),p[1].w,p[1].w,p[9].x);
                host.add(ray,e.value,e.pdf);
                const auto w1=p[1].w>0.f ? xyz(p[0])/p[1].w:V{};
                const auto w2=s.pdf>0.f ? s.value/s.pdf:V{};
                for (const auto c : {&V::x,&V::y,&V::z}) {
                    eval.add(xyz(p[2]).*c,e.value.*c);
                    weight.add(w1.*c,w2.*c);
                }
                pdf.add(p[3].x,e.pdf);
                sampled_pdf.add(p[1].w,s.pdf);
                accepted+=p[1].w>0.f;
                disagree+=(p[1].w>0.f)!=(s.pdf>0.f);
                branches+=p[1].w>0.f && s.pdf>0.f && (p[1].z>0.f)!=(s.next.z>0.f);
                if (j<32u) pairs<<sets[k].tag<<','<<j<<','<<u.x<<','<<u.y<<','<<u.z<<','
                    <<d.x<<','<<d.y<<','<<d.z<<','<<d.w<<','<<p[2].x<<','<<p[2].y<<','
                    <<p[2].z<<','<<p[3].x<<','<<e.value.x<<','<<e.value.y<<','<<e.value.z<<','<<e.pdf<<'\n';
            }
            observed.write(rows,sets[k].tag,"device");
            hit.write(result,sets[k].tag,tilted?"tilted":"identity",observed);
            host.write(rows,sets[k].tag,"host");
            std::cout<<sets[k].tag<<','<<eval.relative()<<','<<pdf.relative()<<','<<weight.relative()
                     <<','<<sampled_pdf.relative()<<','<<accepted<<','<<disagree<<','<<branches<<'\n';
            // A full frame rotation changes the bit-wise walk sequence of
            // layered paths. Compare their statistics and the on-device
            // recomputation. The analytic glass has no such sequence.
            if (!tilted || bare) pass&=disagree<4u && branches<4u;
            if (bare) pass&=eval.relative()<.001 && pdf.relative()<.001;
        }
        return pass;
    }
    using Sweep=psycles::sampling::SurfaceScattering<TangentAudit>;
    const Replay counterfactual({Sweep::ggx(get(9),get(10)),Sweep::ggx(get(11),get(12)),get(13),coated_metal,
        primary,secondary,{},get(14),get(15),code[17],code[18]},true);
    std::cout<<"angle,accepted,disagree,weight_rel,direction_rms,direction_outliers,pole_switch,device,host,eval,pdf,median,p90\n";
    bool valid=true;
    for (unsigned a=0;a<angles;++a) {
        double host=0,device_sum=0,projected=0,density=0;
        unsigned accepted=0,disagree=0,outliers=0,near_pole=0;
        Error weight;
        double rms_sum=0;
        std::array<double,180> bins{};
        for (unsigned j=0;j<trials;++j) {
            const auto i=a*trials+j;
            const auto *p=&values[i*fields];
            const auto r=in[2*i],u=in[2*i+1];
            const V view{u.x,0.f,u.y};
            if (p[4].x!=get(9) || p[4].y!=get(10) || p[4].z!=get(11) || p[4].w!=get(12) ||
                p[3].y!=get(13) || p[3].z!=get(14) || p[3].w!=float(type) ||
                p[7].w!=float(handle) || p[8].w!=float(code[18])) throw std::runtime_error("SVM mismatch");
            const auto s=reference.sample(view,{r.z,r.x,r.y});
            const float pdf=p[1].w;
            const auto w=pdf>0.f ? xyz(p[0])/pdf:V{};
            const auto expected=s.pdf>0.f ? s.value/s.pdf:V{};
            weight.add(w.x,expected.x);weight.add(w.y,expected.y);weight.add(w.z,expected.z);
            disagree+=(s.pdf>0.f)!=(pdf>0.f);
            if (pdf>0.f && s.pdf>0.f) {
                const auto dv=s.next-xyz(p[1]);
                const double delta=pbrt_oracle::dot(dv,dv);
                rms_sum+=delta;
                if (delta>1.e-4) {
                    ++outliers;
                    for (unsigned which=1;which<=code[17]+1u;++which) {
                        TangentAudit::choice=which;
                        TangentAudit::steps=0;
                        const auto alternate=counterfactual.sample(view,{r.z,r.x,r.y});
                        if (TangentAudit::steps<which) break;
                        const auto drift=alternate.next-xyz(p[1]);
                        if (alternate.pdf>0.f && pbrt_oracle::dot(drift,drift)<1.e-8f) {
                            ++near_pole;
                            std::cout<<"pole,"<<a<<','<<j<<','<<TangentAudit::switched<<','
                                     <<std::sqrt(delta)<<','<<pbrt_oracle::length(drift)<<'\n';
                            break;
                        }
                    }
                }
            }
            accepted+=pdf>0.f;
            auto avg=[](V x){return (double(x.x)+x.y+x.z)/3.;};
            host+=avg(expected);
            device_sum+=avg(w);
            projected+=avg(xyz(p[2]))*(2.*S::pi);
            density+=p[3].x*(2.*S::pi);
            const auto cosine=std::clamp(double(dot(xyz(p[1]),V{-u.x,0.f,u.y})),-1.,1.);
            bins[unsigned(std::min(179.,std::acos(cosine)*180./S::pi))]+=avg(w);
        }
        auto quantile=[&](double q) {
            double sum=0.;
            for (unsigned k=0;k<bins.size();++k) {
                sum+=bins[k]; if (sum>=q*device_sum) return k+1u;
            }
            return 180u;
        };
        const double rms=std::sqrt(rms_sum/std::max(1u,accepted));
        std::cout<<std::array{0,40,65}[a]<<','<<accepted<<','<<disagree<<','<<weight.relative()
                 <<','<<rms<<','<<outliers<<','<<near_pole<<','<<device_sum/trials<<','<<host/trials<<','<<projected/trials
                 <<','<<density/trials<<','<<quantile(.5)<<','<<quantile(.9)<<'\n';
        valid&=std::isfinite(projected+density+device_sum) &&
               std::abs(device_sum-host)/trials<.003 && disagree<8u &&
               weight.relative()<.001 && outliers-near_pole<8u;
    }
    return valid;
}
} // namespace layer_packet
