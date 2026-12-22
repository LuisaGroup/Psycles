// SPDX-License-Identifier: Apache-2.0
#include <psycles/compiler/core_nodes.h>
#include <psycles/compiler/cycles_svm_compiler.h>
#include <psycles/compiler/cycles_svm_types.h>
#include <psycles/compiler/cycles_svm_node_types.h>
#include <bit>
#include <cstring>
#include <psycles/contract/beam_diffusion.h>
#include <psycles/contract/optical_table.h>
#include <psycles/contract/measured_brdf.h>
#include <psycles/frontend_pbrt/pbrt_scene_loader.h>

#include <algorithm>
#include <chrono>
#include "../src/frontend_pbrt/pbrt_import.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

namespace {
using namespace psycles::compiler;
using namespace psycles::compiler::cycles_svm;
using namespace psycles::contract;
using psycles::frontend_pbrt::PbrtSceneSession;
namespace fs = std::filesystem;

void check(bool ok, const std::string &what) {
    if (!ok) { throw std::runtime_error(what); }
}
bool close(float a, float b) { return std::abs(a-b)<1.e-6f; }

std::uint64_t number(const ShaderNode &n, const char *key) {
    return std::get<std::uint64_t>(n.properties.at(key).value);
}
float scalar(const ShaderNode &n, const char *key) {
    return std::get<float>(n.inputs.at(key).value.value().value);
}
std::span<const float> table(const SceneSnapshot &scene, std::uint64_t handle) {
    check(scene.measured_brdf_tables && handle && handle<=scene.measured_brdf_tables->size(),
          "typed table handle missing or out of bounds");
    auto data=std::span<const float>(*scene.measured_brdf_tables).subspan(handle-1);
    check(data[0]>0 && data[0]<=data.size(),"typed table length out of bounds");
    return data.first(static_cast<std::size_t>(data[0]));
}

void chart(const fs::path &directory, const std::string &chart_name) {
    static const std::map<std::string,ClosureType> closures{
        {"DIELECTRIC", CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID},
        {"THIN_DIELECTRIC", CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID},
        {"CONDUCTOR", CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID},
        {"COATED_DIFFUSE", CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID},
        {"COATED_CONDUCTOR", CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID},
        {"FIBER", CLOSURE_BSDF_SCATTERING_FIBER_ID},
        {"SUBSURFACE", CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID},
        {"DIFFUSE_TRANSMISSION", CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID}};
    PbrtSceneSession session;
    const auto result=session.load_pbrt_file(directory/(chart_name+".pbrt"));
    if (!result.ok) { for (const auto &s:result.diagnostics) { std::cerr<<s<<'\n'; } }
    check(result.ok && result.assets_ok && result.built,"could not load "+chart_name);
    const auto &scene=session.snapshot();
    const ShaderCompiler frontend{make_core_node_registry()};
    AttributeIDMap attributes;
    ImageIDMap images;
    std::set<std::string> models;
    std::set<std::uint64_t> handles;
    bool stochastic=false, explicit_axis=false, parametric_axis=false, anisotropic=false;
    std::set<unsigned> measured_azimuths;
    std::set<std::pair<std::string,bool>> interfaces;
    bool boundary=false, by_reflectance=false, texture_roughness=false, texture_reflectance=false;
    bool fallback_link=false, fallback_value=false, compensated=false, singular=false;
    for (const auto &[id,material]:scene.materials) {
        if (scene.world_shader && *scene.world_shader==id) { continue; }
        const auto shader=frontend.compile(material.shader);
        if (!shader.ok()) {
            for (const auto &s:shader.diagnostics) { std::cerr<<s.message<<" ("<<s.socket<<")\n"; }
            throw std::runtime_error("material graph validation failed in "+chart_name);
        }
        const auto image=compile_shader(*shader.program,attributes,images,
                                        ShaderCompileContext{.background=false});
        check(image.valid,chart_name+" SVM compile failed: "+image.diagnostic);
        const auto &meta=image.metadata;
        for (const auto &node:material.shader.nodes()) {
            check(node.type!=node_type::principled_bsdf,"unexpected Principled fallback");
            stochastic |= node.type==node_type::white_noise_texture;
            if (node.type==node_type::diffuse_bsdf) {
                check(std::get<bool>(node.properties.at("ShadingFrame").value),
                      "PBRT Lambertian lacks shading-frame support");
            }
            if (node.type==node_type::attribute && node.properties.contains("Attribute")) {
                fallback_link |= std::get<std::string>(node.properties.at("Attribute").value)=="surface_dpdu_fallback";
            }
            boundary |= meta.has_surface_transparent && node.type==node_type::transparent_bsdf;
            if (node.type==node_type::measured_bsdf) {
                const auto handle=number(node,"TableOffset")+1u;
                handles.insert(handle);
                const auto record=table(scene,handle);
                check(measured_brdf::valid_table(record),"invalid measured table");
                const auto np=static_cast<unsigned>(record[measured_brdf::ndf]-
                    record[measured_brdf::angle_count]-float(measured_brdf::header_size));
                measured_azimuths.insert(np);
                check(measured_brdf::requires_frame(record)==(node.inputs.contains("Tangent") &&
                     node.inputs.at("Tangent").source.has_value()),
                     "missing measured material frame or redundant tangent");
            }
            if (node.type!=node_type::scattering_bsdf) { continue; }
            if (chart_name=="normalmaps") {
                texture_roughness |= node.inputs.at("AlphaU").source.has_value();
                texture_reflectance |= node.inputs.at("Reflectance").source.has_value() &&
                    std::get<bool>(node.properties.at("FromReflectance").value);
            }
            const auto &model=std::get<std::string>(node.properties.at("Model").value);
            models.insert(model);
            const auto bit=ClosureUsage::bit(closures.at(model));
            check(meta.has_surface && meta.surface_num_closures>=2,model+" needs two pool slots");
            check((meta.surface_closure_usage.surface_closure_mask&bit) &&
                  (meta.surface_closure_usage.svm_bsdf_node_mask&bit),model+" not reachable");
            if (model=="SUBSURFACE") {
                check(meta.has_surface_bssrdf && (meta.kernel_features&kernel_feature_subsurface) &&
                      (meta.surface_closure_usage.surface_closure_mask&
                       ClosureUsage::bit(CLOSURE_BSDF_SCATTERING_FRESNEL_EXIT_ID)),"missing BSSRDF exit");
                const auto handle=number(node,"DiffusionTable");
                const auto record=table(scene,handle);
                handles.insert(handle);
                check(beam_diffusion::valid_table(record),"invalid diffusion table");
                check(close(scalar(node,"IOR"),record[beam_diffusion::ior]),"interface/table IOR mismatch");
                by_reflectance |= record[beam_diffusion::from_reflectance]==1;
            } else if (node.properties.contains("OpticalTable")) {
                const auto handle=number(node,"OpticalTable");
                handles.insert(handle);
                check(optical_table::valid_table(table(scene,handle)),"invalid spectral curve record");
            }
            if (chart_name=="boundary" && model=="DIELECTRIC") {
                const auto &input=node.inputs.at("IOR");
                const bool inverse=input.source.has_value();
                float eta=0.f;
                if (inverse) {
                    const auto *op=material.shader.find(input.source->node);
                    check(op && op->type==node_type::math &&
                          std::get<std::string>(op->properties.at("Operation").value)=="DIVIDE" &&
                          close(scalar(*op,"A"),1.f),"exterior IOR must be reciprocal");
                    eta=scalar(*op,"B");
                } else { eta=scalar(node,"IOR"); }
                if (material.name=="scalar") {
                    check(close(eta,3.f) && !node.properties.contains("OpticalTable"),
                          "scalar external medium changed the refractive index");
                } else {
                    const auto record=table(scene,number(node,"OpticalTable"));
                    check(material.name=="spectral" && eta>1.7f && eta<1.9f &&
                          (record[optical_table::reciprocal]!=0.f)==inverse,
                          "wavelength and scalar interface orientations must agree");
                }
                interfaces.emplace(material.name,inverse);
            }
            if (chart_name=="uniform" && model=="COATED_CONDUCTOR") {
                check(close(scalar(node,"BaseAlphaU"),.03f) && close(scalar(node,"BaseAlphaV"),.17f)
                      && close(scalar(node,"AlphaU"),.15f) && close(scalar(node,"AlphaV"),.15f),
                      "remaproughness=false or conductor namespace lost");
            }
            if (model=="COATED_DIFFUSE") {
                check(number(node,"MaxDepth")==16 && number(node,"Samples")==2,
                      "layer integration controls lost");
                check(close(scalar(node,"AlphaV"),.4f),"coating alpha not sqrt(roughness)");
            }
            if (chart_name=="spectra" && model=="CONDUCTOR" && node.inputs.contains("Tangent")) {
                check(close(scalar(node,"AlphaU"),.2f) && close(scalar(node,"AlphaV"),.4f),
                      "anisotropic GGX axes swapped or remapped twice");
                anisotropic=true;
            }
        }
    }
    for (const auto &[id,mesh]:scene.geometries) {
        const auto it=mesh.float3_attributes.find("surface_dpdu");
        if (it==mesh.float3_attributes.end()) { continue; }
        if (chart_name=="frames") {
            if (const auto a=mesh.float3_attributes.find("surface_dpdu_fallback");
                a!=mesh.float3_attributes.end()) {
                const auto d=a->second.values.at(0);
                fallback_value=a->second.domain==MeshAttributeDomain::face &&
                               close(d.x,2) && close(d.y,0) && close(d.z,0);
            }
            if (it->second.domain==MeshAttributeDomain::face) {
                const auto d=it->second.values.at(0);
                compensated |= close(d.x,4096) && close(d.y,-4095) && close(d.z,0);
                singular |= close(d.x,0) && close(d.y,0) && close(std::abs(d.z),1);
            }
        }
        for (auto d:it->second.values) {
            explicit_axis |= it->second.domain==MeshAttributeDomain::point &&
                             close(d.x,0) && close(d.y,1) && close(d.z,0);
            parametric_axis |= it->second.domain==MeshAttributeDomain::face &&
                               close(d.x,1.6f) && close(d.y,0) && close(d.z,0);
        }
    }
    if (chart_name=="uniform") {
        check(stochastic,"mix must choose an entire material");
        check(models==std::set<std::string>{"COATED_DIFFUSE","COATED_CONDUCTOR","CONDUCTOR",
              "DIELECTRIC","THIN_DIELECTRIC","DIFFUSE_TRANSMISSION"},"incomplete uniform chart");
    } else if (chart_name=="frames") {
        check(explicit_axis && fallback_link && fallback_value && compensated && singular,
              "invalid authored S fallback, compensated derivative or singular basis");
    } else if (chart_name=="mixture") {
        check(stochastic && models.empty(),"mixture must use whole diffuse materials");
    } else if (chart_name=="spectra") {
        check(models.contains("COATED_CONDUCTOR") && handles.size()==6,"incomplete spectral bindings");
        check(explicit_axis && parametric_axis && anisotropic,"UV derivative or authored S missing");
    } else if (chart_name=="boundary") {
        check(interfaces.size()==4 && handles.size()==2,
              "scalar and spectral interfaces require two medium orientations");
    } else if (chart_name=="diffusion") {
        check(models.contains("SUBSURFACE") && boundary && by_reflectance && handles.size()==4,
              "missing interface or incorrect diffusion table sharing");
    } else if (chart_name=="normalmaps") {
        check(texture_roughness && texture_reflectance && explicit_axis && parametric_axis,
              "texture to BSDF connection or normal-map tangent lost");
        check(scene.images.size()==5,"expected five normal/roughness/color images");
        for (const auto &[id,image]:scene.images) {
            const auto file=fs::path(image.source_path).filename();
            if (file=="color.png") { check(image.color_space==ImageColorSpace::srgb,"missing sRGB"); }
            else if (file=="roughness.png") {
                check(image.color_space==ImageColorSpace::linear,"roughness should be linear");
            } else { check(image.color_space==ImageColorSpace::data,"normal map must be raw data"); }
        }
    } else if (chart_name=="measured") {
        check(handles.size()==8 && models.empty(),"incorrect measured bindings");
    } else if (chart_name=="angular") {
        check(handles.size()==3 && models.empty() && measured_azimuths==std::set<unsigned>{0,2,5}
              && parametric_axis,"azimuth tensor not bound in its parameter frame");
        PbrtSceneSession reduced;
        const auto failure=reduced.load_pbrt_file(directory/"reduced.pbrt");
        check(!failure.ok && std::ranges::any_of(failure.diagnostics,[](const auto &s) {
            return s.find("symmetry-reduced azimuth")!=std::string::npos;
        }),"reduced tensor should be explicitly rejected");
    } else if (chart_name=="fiber") {
        check(models.contains("FIBER") && !scene.curve_geometries.empty(),"missing curve fiber");
        unsigned flat=0,round=0;
        for (const auto &[id,curve]:scene.curve_geometries) {
            check(curve.shape==CurveShape::ribbon && !curve.ray_facing_normals,
                  "PBRT flat and cylindrical curves share a ribbon intersection");
            if (curve.ribbon_profile==CurveRibbonProfile::flat) { ++flat; }
            if (curve.ribbon_profile==CurveRibbonProfile::cylindrical) { ++round; }
        }
        check(flat && round,"flat and round fibers must use distinct shading frames");
    }
    std::cout<<chart_name<<" compiled, "<<models.size()<<" physical models, "
             <<handles.size()<<" unique spectral/diffusion records\n";
}


void sampled_emitter_visibility() {
    static_assert(!sampled_emission_only(~0u) && instance_ray_visibility(~0u)==all_ray_visibility);
    static_assert(!sampled_emission_only(0xffu) && instance_ray_visibility(0xffu)==0xffu);
    static_assert(!sampled_emission_only(all_ray_visibility));
    static_assert(instance_ray_visibility(all_ray_visibility)==all_ray_visibility);
    static_assert(!sampled_emission_only(0u) && instance_ray_visibility(0u)==0u);
    static_assert(instance_ray_visibility(sampled_emission_only_visibility)==0u);

    const auto path=fs::temp_directory_path()/("psycles-emitter-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".pbrt");
    struct Cleanup {
        fs::path file;
        ~Cleanup() { std::error_code ec; fs::remove(file,ec); }
    } cleanup{path};
    // Share a single material and light declaration across six shapes. Only
    // literal zero and a named zero FloatConstantTexture are sampling-only.
    {
        std::ofstream f(path);
        f<<R"(WorldBegin
Texture "zero" "float" "constant" "float value" [0]
Texture "folded" "float" "mix" "float tex1" [0] "float tex2" [0] "float amount" [.5]
Texture "spatial" "float" "checkerboard" "float tex1" [0] "float tex2" [1]
MakeNamedMaterial "shared" "string type" "diffuse" "rgb reflectance" [.2 .2 .2]
NamedMaterial "shared"
AttributeBegin
AreaLightSource "diffuse" "rgb L" [1 1 1]
)";
        const auto card=[&](int x,const char *alpha) {
            f<<"AttributeBegin\nTranslate "<<x<<" 0 0\n"
                R"(Shape "trianglemesh" "point3 P" [0 0 1 1 0 1 0 1 1] "integer indices" [0 1 2] )"
             <<alpha<<"\nAttributeEnd\n";
        };
        card(0,R"("float alpha" 0)");
        card(1,R"("texture alpha" "zero")");
        card(2,R"("float alpha" 1)");
        card(3,R"("texture alpha" "folded")");
        card(4,R"("texture alpha" "spatial")");
        card(5,R"("float alpha" .5)");
        f<<"AttributeEnd\n";
        card(6,R"("float alpha" 0)");
        card(7,R"("texture alpha" "zero")");
    }
    PbrtSceneSession session;
    const auto r=session.load_pbrt_file(path);
    if (!r.ok) { for (const auto &s:r.diagnostics) { std::cerr<<s<<'\n'; } }
    check(r.ok && r.assets_ok && r.built,"area emitter fixture failed to load");
    const auto &scene=session.snapshot();
    std::set<int> seen;
    for (const auto &[id,instance]:scene.instances) {
        const int x=int(std::round(instance.transform.elements[12]));
        check(x>=0 && x<=7 && seen.insert(x).second,"unexpected area emitter instance");
        check(sampled_emission_only(instance.visibility_mask)==(x<2),
              "emitter visibility leaked across shape bindings at "+std::to_string(x));
        const auto &mesh=scene.geometries.at(instance.geometry);
        check(mesh.material_slots.size()==1 && mesh.triangles.size()==1,"lost emitter shape");
    }
    check(seen.size()==8,"emitter fixture dropped a binding");
    std::cout<<"sampling-only emitter visibility and shared bindings verified\n";
}

double declaration_peak_mib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS p{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p))) {
        return double(p.PeakWorkingSetSize)/(1024.*1024.);
    }
#else
    rusage r{};
    if (getrusage(RUSAGE_SELF,&r)==0) {
#ifdef __APPLE__
        return double(r.ru_maxrss)/(1024.*1024.);
#else
        return double(r.ru_maxrss)/1024.;
#endif
    }
#endif
    return -1;
}

// Test-only traversal of the native frontend. Compile every material
// declaration, even unused named materials, without building the meshes.
// This checks declarations, maps and lowering separately from the corpus
// smoke suite's actual per-shape bindings, emitter and volume state.
// Material-only transfer for exact device checks. Use compiler-produced
// SVM words and the same optical-table addresses as the loaded declaration.
// This is private test data, not a renderer ingestion path.
void dump_coating(const fs::path &folder,const std::string &name,const std::string &model,
                  const ShaderImage &image,const std::vector<float> *tables,unsigned index) {
    constexpr unsigned n=sizeof(SVMNodeScatteringBsdfData)/sizeof(std::uint32_t);
    constexpr unsigned header=sizeof(SVMNodeClosureBsdf)/sizeof(std::uint32_t);
    const unsigned type=model=="DIELECTRIC" ? CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID:
                        model=="COATED_CONDUCTOR" ? CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID:
                                                  CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID;
    std::size_t base=0;
    for (std::size_t i=0;i+1+header+n<=image.words.size();++i) {
        if (image.words[i]==NODE_CLOSURE_BSDF && image.words[i+1]==type) {
            check(base==0,"capture requires one unambiguous instance per model");
            base=i+1+header;
        }
    }
    check(base!=0,"missing scattering payload");
    const auto *words=image.words.data()+base;
    SVMNodeScatteringBsdfData p{};
    std::memcpy(&p,words,sizeof(p));
    const auto scalar=[](SVMInputFloat f){return std::bit_cast<float>(f.bits);};
    const bool map=(p.primary.x.bits>>8u)==(SVM_INPUT_STACK_OFFSET_MASK>>8u);
    const auto path=folder/("layer_"+std::to_string(index)+".bin");
    check(!fs::exists(path),"new capture directory required");
    fs::create_directories(folder);
    std::ofstream stream(path,std::ios::binary);
    const std::uint32_t count=tables ? std::uint32_t(tables->size()):0u;
    const std::uint32_t description[]{0x534d5631u,type,n,count};
    stream.write(reinterpret_cast<const char *>(description),sizeof(description));
    stream.write(reinterpret_cast<const char *>(words),sizeof(p));
    if (count) stream.write(reinterpret_cast<const char *>(tables->data()),count*sizeof(float));
    check(stream.good(),"failed to capture scattering");
    std::cout<<"capture\t"<<index<<'\t'<<name<<'\t'<<model<<'\t'<<scalar(p.alpha_u)<<'\t'
             <<scalar(p.alpha_v)<<'\t'<<scalar(p.base_u)<<'\t'<<scalar(p.base_v)<<'\t'<<scalar(p.ior)
             <<'\t'<<scalar(p.thickness)<<'\t'<<p.max_depth<<'\t'<<p.samples<<'\t'<<p.optical_table
             <<'\t'<<map<<'\t'<<count<<'\n';
}

void declarations(const fs::path &input,const fs::path &output={}) {
    namespace source=psycles::frontend_pbrt::detail;
    source::Import job;
    job.options.parse_only=true;
    const auto entry=fs::absolute(input).lexically_normal();
    job.directory=entry.parent_path();
    job.location=entry.generic_string();
    job.materials.emplace("",source::Entity{"diffuse"});
    const auto t0=std::chrono::steady_clock::now();
    try {
        job.parse(entry);
        job.finish();
        check(job.result.parsed && job.result.assets_ok,"reference dependencies unavailable");
        const auto t1=std::chrono::steady_clock::now();
        check(job.materials.size()==1u+job.result.stats.authored_materials,
              "incomplete declaration inventory");
        std::map<std::string,unsigned> declared;
        for (const auto &[key,m]:job.materials) {
            if (key.empty()) { continue; }
            const auto id=MaterialId{job.bindings.size()+1u};
            job.bindings.emplace(source::Binding{.material=key},id);
            ++declared[m.type.empty()?"<empty>":m.type];
        }
        job.build_materials();
        check(job.bindings.size()==job.scene.materials.size(),"incomplete material build");
        check(job.result.missing.empty(),"missing material dependency");
        const auto t2=std::chrono::steady_clock::now();
        const ShaderCompiler frontend{make_core_node_registry()};
        AttributeIDMap attributes;
        ImageIDMap images;
        std::map<std::string,unsigned> nodes;
        unsigned captured=0;
        for (const auto &[binding,id]:job.bindings) {
            const auto &entity=job.materials.at(binding.material);
            job.location=entity.origin;
            const auto &mat=job.scene.materials.at(id);
            const auto shader=frontend.compile(mat.shader);
            if (!shader.ok()) {
                for (const auto &d:shader.diagnostics) { std::cerr<<d.message<<" ("<<d.socket<<")\n"; }
                throw std::runtime_error("invalid shader for "+mat.name);
            }
            const auto image=compile_shader(*shader.program,attributes,images,
                                            ShaderCompileContext{.background=false});
            check(image.valid,mat.name+" SVM compile failed: "+image.diagnostic);
            for (const auto &node:mat.shader.nodes()) {
                check(node.type!=node_type::principled_bsdf,"unexpected Principled fallback");
                if (node.type==node_type::scattering_bsdf) {
                    const auto &model=std::get<std::string>(node.properties.at("Model").value);
                    ++nodes[model];
                    if (!output.empty() && (model=="COATED_DIFFUSE" || model=="COATED_CONDUCTOR" ||
                                            model=="DIELECTRIC")) {
                        dump_coating(output,mat.name,model,image,job.measured_tables.get(),captured++);
                    }
                } else if (node.type==node_type::measured_bsdf) { ++nodes["MEASURED"]; }
                else if (node.type==node_type::diffuse_bsdf) { ++nodes["DIFFUSE"]; }
                else if (node.type==node_type::transparent_bsdf) { ++nodes["INTERFACE"]; }
            }
        }
        const auto t3=std::chrono::steady_clock::now();
        for (const auto &[name,n]:declared) { std::cout<<"declared\t"<<name<<'\t'<<n<<'\n'; }
        for (const auto &[name,n]:nodes) { std::cout<<"nodes\t"<<name<<'\t'<<n<<'\n'; }
        std::cout<<"metrics\tauthored\t"<<job.result.stats.authored_materials
                 <<"\nmetrics\tcompiled\t"<<job.scene.materials.size()
                 <<"\nmetrics\timages\t"<<job.scene.images.size()
                 <<"\nmetrics\ttable_words\t"<<(job.measured_tables?job.measured_tables->size():0u)
                 <<"\nmetrics\tpeak_rss_mib\t"<<declaration_peak_mib()
                 <<"\nmetrics\tparse_s\t"<<std::chrono::duration<double>(t1-t0).count()
                 <<"\nmetrics\tmaterials_s\t"<<std::chrono::duration<double>(t2-t1).count()
                 <<"\nmetrics\tcompile_s\t"<<std::chrono::duration<double>(t3-t2).count()<<'\n';
        for (const auto &msg:job.result.approximations) { std::cout<<"approximation\t"<<msg<<'\n'; }
        for (const auto &msg:job.result.diagnostics) { std::cout<<"diagnostic\t"<<msg<<'\n'; }
    } catch (...) {
        std::cerr<<job.location<<'\n';
        for (const auto &s:job.result.missing) { std::cerr<<"missing "<<s<<'\n'; }
        throw;
    }
}

// A Lambertian tagged by the PBRT frontend changes the post-setup closure,
// while the SVM opcode stream and ordinary Cycles diffuse remain compatible.
void diffuse_frames() {
    const ShaderCompiler frontend{make_core_node_registry()};
    const auto compile=[&](const ShaderGraph &graph) {
        const auto shader=frontend.compile(graph);
        check(shader.ok(),"diffuse graph validation");
        AttributeIDMap attributes;
        ImageIDMap images;
        return compile_shader(*shader.program,attributes,images,ShaderCompileContext{.background=false});
    };
    ShaderGraph graph;
    const auto a=graph.add_node(node_type::diffuse_bsdf);
    graph.set_root(ShaderDomain::surface,OutputRef{a,"Closure"});
    const auto plain=compile(graph);
    const auto legacy=ClosureUsage::bit(CLOSURE_BSDF_DIFFUSE_ID);
    const auto shading=ClosureUsage::bit(CLOSURE_BSDF_FRAME_DIFFUSE_ID);
    check(plain.valid && plain.metadata.surface_closure_usage.surface_closure_mask==legacy,
          "diffuse default must retain Cycles hemisphere");
    check(graph.set_property(a,"ShadingFrame",SocketValue::boolean(false)),"cannot disable shading frame");
    const auto disabled=compile(graph);
    check(disabled.valid && disabled.words==plain.words,"default diffuse SVM stream changed");
    check(graph.set_property(a,"ShadingFrame",SocketValue::boolean(true)),"cannot enable shading frame");
    const auto frame=compile(graph);
    const auto &usage=frame.metadata.surface_closure_usage;
    check(frame.valid && usage.svm_bsdf_node_mask==legacy && usage.surface_closure_mask==shading &&
          frame.words.size()==plain.words.size(),"frame closure masks or instruction size");
    unsigned changed{};
    for (std::size_t i=0;i<plain.words.size();++i) {
        const auto delta=plain.words[i]^frame.words[i];
        if (delta) { ++changed;check(delta==0x100u,"frame bit escaped its allocated byte"); }
    }
    check(changed==1,"missing shading-frame payload");
    auto rough=graph;
    check(rough.set_input(a,"Roughness",SocketValue::floating(.1f)),"cannot set roughness");
    check(!compile(rough).valid,"unimplemented rough Lambertian must not use frame tag");

    const auto b=graph.add_node(node_type::diffuse_bsdf);
    const auto add=graph.add_node(node_type::add_closure);
    check(graph.connect({a,"Closure"},add,"A") && graph.connect({b,"Closure"},add,"B"),
          "cannot create diffuse closure mixture");
    graph.set_root(ShaderDomain::surface,OutputRef{add,"Closure"});
    const auto both=compile(graph);
    check(both.valid && both.metadata.surface_closure_usage.surface_closure_mask==(shading|legacy) &&
          both.metadata.surface_num_closures>=2,
          "differently supported diffuse lobes were folded together");
}

void regularization() {
    const auto path=fs::temp_directory_path()/("psycles-regularize-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".pbrt");
    struct Cleanup {
        fs::path file;
        ~Cleanup() { std::error_code ec; fs::remove(file,ec); }
    } cleanup{path};
    const ShaderCompiler compiler{make_core_node_registry()};
    for (int mode=0;mode!=4;++mode) {
        std::ofstream src(path);
        if (mode) {
            src<<"Integrator \""<<(mode==3 ? "path":"volpath")
               <<"\" \"bool regularize\" "<<(mode==1 ? "false":"true")<<"\n";
        }
        src<<R"(WorldBegin
Material "dielectric" "float roughness" .01
Shape "sphere"
Translate 3 0 0
Material "coatedconductor" "float interface.roughness" .2
Shape "sphere"
Translate 3 0 0
Material "thindielectric"
Shape "sphere"
)";
        src.close();
        PbrtSceneSession session;
        const auto r=session.load_pbrt_file(path);
        check(r.ok && r.built && r.assets_ok,"regularized input failed");
        check(std::ranges::none_of(r.approximations,[](const auto &s) {
            return s.find("integrator option regularize")!=std::string::npos;
        }),"regularize was not consumed");
        unsigned hits=0;
        for (const auto &[id,material]:session.snapshot().materials) {
            const auto result=compiler.compile(material.shader);
            check(result.ok(),"regularization graph failed");
            AttributeIDMap attributes;
            ImageIDMap images;
            const auto image=compile_shader(*result.program,attributes,images,ShaderCompileContext{});
            check(image.valid,"regularization SVM failed");
            constexpr auto width=sizeof(SVMNodeScatteringBsdfData)/sizeof(std::uint32_t);
            constexpr auto h=sizeof(SVMNodeClosureBsdf)/sizeof(std::uint32_t);
            for (std::size_t i=0;i+1+h+width<=image.words.size();++i) {
                if (image.words[i]!=NODE_CLOSURE_BSDF) { continue; }
                const auto type=image.words[i+1];
                const bool ggx=type==CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID ||
                               type==CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID;
                if (!ggx && type!=CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID) { continue; }
                SVMNodeScatteringBsdfData payload{};
                std::memcpy(&payload,image.words.data()+i+1+h,sizeof(payload));
                check(payload.regularize==static_cast<unsigned>(ggx && mode>=2),
                      "incorrect scattering regularization flag");
                ++hits;
            }
        }
        check(hits==3u,"regularization did not reach all three interfaces");
    }
}

void invalid_inputs() {
    const auto path=fs::temp_directory_path()/("psycles-material-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".pbrt");
    struct Cleanup {
        fs::path file;
        ~Cleanup() { std::error_code ec; fs::remove(file,ec); }
    } cleanup{path};
    const char *diagnostics[]={"sigma_a and sigma_s are a required pair",
        "unknown subsurface preset","cannot be combined with eta or k",
        "expected positive integer nsamples","mix cannot select an interface"};
    unsigned i=0;
    for (const auto *body:{
            R"(Material "subsurface" "rgb sigma_a" [.1 .2 .3])",
            R"(Material "subsurface" "string name" "unknown")",
            R"(Material "conductor" "rgb reflectance" [.1 .2 .3] "spectrum eta" "metal-Cu-eta")",
            R"(Material "coateddiffuse" "integer nsamples" 0)",
            R"(MakeNamedMaterial "a" "string type" "interface"
               MakeNamedMaterial "b" "string type" "diffuse"
               Material "mix" "string materials" ["a" "b"])"}) {
        std::ofstream(path)<<"WorldBegin\n"<<body<<"\nShape \"sphere\"\n";
        PbrtSceneSession session;
        const auto r=session.load_pbrt_file(path);
        const std::string expected=diagnostics[i++];
        check(!r.ok && std::ranges::any_of(r.diagnostics,[&](const auto &s) {
            return s.find(expected)!=std::string::npos;
        }),std::string("expected '")+expected+"' for "+body);
    }
}
} // namespace

int main(int argc,char **argv) {
    try {
        if (argc==4 && std::string_view(argv[1])=="--dump-coated-svm") {
            declarations(argv[2],argv[3]);
            return 0;
        }
        if (argc==3 && std::string_view(argv[1])=="--declarations") {
            declarations(argv[2]);
            return 0;
        }
        check(argc>=2 && argc<=4,"supply PBRT fixtures and optionally generated charts and angular charts");
        sampled_emitter_visibility();
        for (const char *name:{"uniform","mixture","spectra","diffusion","fiber","frames","boundary"}) { chart(argv[1],name); }
        if (argc>=3) {
            chart(argv[2],"normalmaps");
            if (fs::exists(fs::path(argv[2])/"measured.pbrt")) { chart(argv[2],"measured"); }
        }
        if (argc==4) { chart(argv[3],"angular"); }
        diffuse_frames();
        regularization();
        invalid_inputs();
        return 0;
    } catch (const std::exception &e) {
        std::cerr<<e.what()<<'\n'; return 1;
    }
}
