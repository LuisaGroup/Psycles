#include "usd_frontend_fixture.h"

namespace psycles::test_support::usd_import {

#ifdef PSYCLES_HAS_OPENUSD
void test_usd_compound_lens(const std::filesystem::path &dir) {
    // Spherical biconvex singlet. File dimensions are mm, independent of USD stage units.
    const auto path = dir / "optical_camera.usda";
    {
        std::ofstream modes(dir / "shift.lensx");
        modes << "psycles-optics 1 wavefront\nthin 50 20 24\npose 0 0 0 3\n"
                 "wavelength 550\nmode 2 0 0 0 0 220 0 -20\n";
        std::ofstream dat(dir / "test_lens.dat");
        dat << "50 5 1.5 22   -50 2 1 22 # two surfaces\n0 0\n0 18\n";
        std::ofstream out(path);
        out << R"usd(#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
    startTimeCode = -5
    endTimeCode = 6
)
def Camera "Eye" {
    float horizontalAperture = 0.24
    float verticalAperture = 0.16
    float focalLength = 0.5
    float focusDistance = 0.887
    float fStop = 2
    custom float[] psycles:lens:abbeNumbers.timeSamples = {
        -5: [60,0,8], -4: [60,10,0], -3: [45], -2: [-45,0,0], -1: [50,0,0], 0: [0,0,0],
        4: [], 5: [], 6: [50]
    }
    custom asset psycles:lens:file.timeSamples = {
        0: @./test_lens.dat@,
        3: @./missing_lens.dat@,
        4: @./shift.lensx@
    }
    custom float psycles:lens:stopDiameterMm.timeSamples = {
        0: 8, 1: 12, 2: 0, 3: 8, 4: 10, 5: 14, 6: 14
    }
}
def Mesh "Card" {
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-1,-1,-1),(1,-1,-1),(0,1,-1)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
}
)usd";
    }

    UsdLoadOptions opts;
    opts.time_code = 0.;
    opts.enable_depth_of_field = true;
    UsdSceneSession ordinary;
    expect(ordinary.load_usd_file(path, opts).ok &&
               ordinary.snapshot().cameras.begin()->second.model.effective_kind() == CameraModelKind::standard,
           "compound lens must be opt-in");
    opts.use_authored_camera_model = true;
    opts.enable_depth_of_field = false;
    UsdSceneSession pinhole;
    expect(pinhole.load_usd_file(path, opts).ok &&
               pinhole.snapshot().cameras.begin()->second.model.effective_kind() == CameraModelKind::standard &&
               pinhole.snapshot().cameras.begin()->second.aperture_radius == 0.f,
           "disabled depth of field must not enable a physical pupil");
    opts.enable_depth_of_field = true;
    opts.retain_stage_for_animation = true;
    UsdSceneSession session;
    expect(session.load_usd_file(path, opts).ok, "failed to load relative optical prescription");
    const auto eye = session.find_camera("/Eye").value();
    const auto &cam = session.snapshot().cameras.at(eye);
    const auto lens = cam.model.compound_lens;
    expect(cam.model.effective_kind() == CameraModelKind::compound_lens &&
               lens && lens->valid() && lens->surfaces.size() == 3u,
           "sampled optical prescription must reach the camera contract");
    expect(cam.sensor && std::abs(cam.sensor->width_mm - 24.f) < 1.e-5f &&
               std::abs(cam.sensor->height_mm - 16.f) < 1.e-5f &&
               std::abs(cam.focal_distance - .887f) < 1.e-6f &&
               std::abs(lens->film_diagonal - std::hypot(.024f, .016f)) < 1.e-6f &&
               std::abs(lens->surfaces.front().opening - .004f) < 1.e-7f,
           "gate, focus or stop diameter was not converted to physical units");
    expect(lens->dispersion.empty(), "zero Abbe numbers must keep the achromatic layout");
    const auto revision = session.snapshot().revision;
    expect(session.advance_frame(0.).committed && session.snapshot().revision == revision,
           "reloading equal lens values must not invalidate the camera");
    expect(session.advance_frame(1.).committed && session.snapshot().revision > revision &&
               std::abs(session.snapshot().cameras.at(eye).model.compound_lens->surfaces.front().opening -
                        .006f) < 1.e-7f,
           "iris-only update must reach the calibrated surfaces");
    expect(session.advance_frame(0.).committed, "restore the aperture");
    const auto before_dispersion = session.snapshot().revision;
    expect(session.advance_frame(-1.).committed && session.snapshot().revision > before_dispersion,
           "an Abbe-only edit must invalidate the camera");
    const auto &optics = *session.snapshot().cameras.at(eye).model.compound_lens;
    expect(optics.valid() && optics.dispersion.size() == 3u && optics.pupil == lens->pupil &&
               optics.effective_focal_length == lens->effective_focal_length,
           "chromatic offsets must not refocus the lens or move the physical pupil");
    namespace optical = psycles::render::lenses;
    const auto eta = [&](size_t i, float wavelength_nm) {
        const auto &c = optics.dispersion.at(i);
        return optical::relative_ior(optics.surfaces.at(i).incident_over_exit,
                                     c[0], c[1], optical::dispersion_coordinate(wavelength_nm));
    };
    for (float nm : {486.1327f, 587.5618f, 656.2725f}) {
        expect(eta(0,nm) == 1.f && std::abs(eta(1,nm)*eta(2,nm)-1.f) < 2.e-6f,
               "stop is neutral and the two singlet interface ratios must be reciprocal");
    }
    expect(std::abs(eta(2,587.5618f)-1.5f) < 2.e-6f &&
               std::abs(eta(2,486.1327f)-eta(2,656.2725f)-.01f) < 2.e-6f,
           "Cauchy interpolation must preserve n_d and the F-C Abbe interval");
    // Lens calibration has no fixed dependency on the sensor's filter extent.
    constexpr size_t prefix = 13u;
    std::vector<float> table(prefix, -1.f);
    optical::append_calibration(optics,table);
    expect(table[prefix-1u]==-1.f && table[prefix]==float(optics.surfaces.size()),
           "calibration must preserve an existing sensor prefix");
    const size_t slope = prefix + optical::surface_base + 4u*optics.surfaces.size();
    expect(table.size()==slope+6u && table[slope+3u]==table[slope+4u] && table[slope+3u]>0.f,
           "pupil table must preserve the film-to-scene interface order");
    expect(session.advance_frame(4.).committed, "switch from a legacy singlet to wavefront optics");
    const auto &extended = session.snapshot().cameras.at(eye);
    const auto wave = extended.model.compound_lens;
    expect(wave && wave->valid() && wave->program && wave->program->key.posed &&
               wave->needs_wavelength() && wave->program->key.modes.size() == 1 &&
               std::abs(extended.aperture_radius - .005f) < 1.e-7f,
           "an authored optical program must retain its pose, wavelength and aperture");
    const auto extended_revision = session.snapshot().revision;
    expect(session.advance_frame(4.).committed && session.snapshot().revision == extended_revision,
           "identical calibration data must reuse the camera");
    expect(session.advance_frame(5.).committed && session.snapshot().revision > extended_revision &&
               std::abs(session.snapshot().cameras.at(eye).aperture_radius - .007f) < 1.e-7f,
           "a changed prescription parameter must invalidate the camera");
    const auto good_revision = session.snapshot().revision;
    for (double frame : {2., 3., -2., -3., -4., -5., 6.}) {
        const auto change = session.advance_frame(frame);
        expect(!change.committed && !change.diagnostics.empty() &&
                   session.snapshot().revision == good_revision,
               "invalid optical input must leave the prior camera intact");
        UsdSceneSession invalid;
        opts.time_code = frame;
        expect(!invalid.load_usd_file(path, opts).ok, "invalid optics must not fall back silently");
    }
}

void test_ptex_face_primvars(const std::filesystem::path &dir) {
    const auto layer = dir / "face_index_domains.usda";
    {
        std::ofstream out(layer);
        out << R"usd(#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "World" {
    def Camera "Camera" {}
    def Xform "Group" {
        int primvars:glimpse:userData:ptexFaceIndexOffset = 141
)usd";
        auto mesh = [&](const char *name, const char *attributes) {
            out << "        def Mesh \"" << name << "\" {\n"
                << attributes << R"usd(
            uniform token subdivisionScheme = "none"
            point3f[] points = [(0,0,0),(1,0,0),(2,0,0),(0,1,0),(1,1,0),(2,1,0)]
            int[] faceVertexCounts = [4,4]
            int[] faceVertexIndices = [0,1,4,3,1,2,5,4]
        }
)usd";
        };
        mesh("Inherited", "");
        mesh("Scalar", "int primvars:glimpse:userData:ptexFaceIndexOffset = 304");
        mesh("Indexed", R"usd(int[] primvars:glimpse:userData:ptexFaceIndexOffset = [0,176]
            int[] primvars:glimpse:userData:ptexFaceIndexOffset:indices = [1])usd");
        mesh("PerFace", R"usd(int[] primvars:glimpse:userData:ptexFaceIndexOffset = [12,6] (interpolation = "uniform")
            int[] primvars:glimpse:userData:ptexFaceIndexOffset:indices = [1,0])usd");
        mesh("Canonical", R"usd(int primvars:ptexFaceOffset = 8
            int primvars:glimpse:userData:ptexFaceIndexOffset = 8)usd");
        mesh("Explicit", R"usd(int[] primvars:ptexFaceIndex = [4,7] (interpolation = "uniform")
            int[] primvars:ptexFaceIndex:indices = [1,0]
            int primvars:glimpse:userData:ptexFaceIndexOffset = 4)usd");
        out << "    }\n}\n";
        expect(out.good(), "could not write Ptex face index test");
    }
    UsdLoadOptions opts;
    opts.camera_name = "Camera";
    opts.merge_static_meshes = false;
    UsdSceneSession scene;
    expect(scene.load_usd_file(layer, opts).ok, "Ptex face index test did not load");
    const auto check = [&](std::string name, unsigned a, unsigned b) {
        const auto id = scene.find_instance("/World/Group/" + name);
        expect(id.has_value(), "missing face index test mesh " + name);
        const auto &data = scene.snapshot();
        const auto &mesh = data.geometries.at(data.instances.at(*id).geometry);
        expect(mesh.triangle_ptex_face_id == std::vector<std::uint32_t>{a, a, b, b} &&
                   mesh.triangle_ptex_face_data ==
                       std::vector<std::uint32_t>{2*a, 2*a+1, 2*b, 2*b+1},
               "incorrect Ptex face index or packed triangle ID for " + name);
    };
    check("Scalar", 304, 305);
    check("Inherited", 141, 142);
    check("Indexed", 176, 177);
    check("PerFace", 6, 12);
    check("Canonical", 8, 9);
    check("Explicit", 7, 4);
}
#endif

#if defined(PSYCLES_HAS_PTEX)
void test_dense_displaced_cage(const std::filesystem::path &dir) {
    // A dense, planar YZ cage separates displacement from tessellation
    // and makes an accidental world-Z displacement easy to detect.
    constexpr int width = 400, height = 251, faces = width * height;
    static_assert(faces > 100000);
    Ptex::String error;
    auto *writer = Ptex::PtexWriter::open((dir / "height.ptx").string().c_str(),
        Ptex::mt_quad, Ptex::dt_float, 1, -1, faces, error, true);
    expect(writer != nullptr, "Ptex displacement writer failed");
    const float texel = 0.75f;
    for (int i = 0; i < faces; ++i) {
        expect(writer->writeConstantFace(i, Ptex::FaceInfo{Ptex::Res{0, 0}}, &texel),
               "Ptex displacement face write failed");
    }
    const bool closed = writer->close(error);
    writer->release();
    expect(closed, "Ptex displacement close failed");
    const auto path = dir / "dense.usda";
    {
        std::ofstream out(path);
        out << R"usd(#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Material "Stone" {
    token outputs:ri:surface.connect = </Stone/Base.outputs:bxdf_out>
    token outputs:ri:displacement.connect = </Stone/Displace.outputs:displace>
    def Shader "Base" {
        uniform token info:id = "PxrDisneyBsdf"
        color3f inputs:baseColor = (1,1,1)
        token outputs:bxdf_out
    }
    def Shader "Displace" {
        uniform token info:id = "PxrDisplace"
        float inputs:dispAmount = 0.5
        float inputs:dispScalar.connect = </Stone/Remap.outputs:resultF>
        token outputs:displace
    }
    def Shader "Remap" {
        uniform token info:id = "PxrDispTransform"
        float inputs:dispCenter = 0.5
        int inputs:dispRemapMode = 2
        float inputs:dispScalar.connect = </Stone/Texture.outputs:resultR>
        float outputs:resultF
    }
    def Shader "Texture" {
        uniform token info:id = "PxrPtexture"
        asset inputs:filename = @height.ptx@
        float outputs:resultR
    }
}
def Mesh "Grid" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    uniform token subdivisionScheme = "catmullClark"
    rel material:binding = </Stone>
    point3f[] points = [)usd";
        for (int y = 0; y <= height; ++y) {
            for (int x = 0; x <= width; ++x) {
                out << (x + y == 0 ? "" : ",") << "(0," << x << ',' << y << ')';
            }
        }
        out << "]\n    int[] faceVertexCounts = [4";
        for (int i = 1; i < faces; ++i) { out << ",4"; }
        out << "]\n    int[] faceVertexIndices = [";
        for (int i = 0; i < faces; ++i) {
            const int p = i + i / width;
            out << (i ? "," : "") << p << ',' << p + 1 << ',' << p + width + 2
                << ',' << p + width + 1;
        }
        out << "]\n}\n";
        expect(out.good(), "dense USD write failed");
    }
    const auto check = [&](bool enabled, int level, bool flat) {
        UsdSceneSession usd;
        UsdLoadOptions opts;
        opts.merge_static_meshes = false;
        opts.enable_ptex_textures = true;
        opts.enable_displacement = enabled;
        opts.subdiv_level = level;
        opts.flat_cage = flat;
        const auto loaded = usd.load_usd_file(path, opts);
        expect(loaded.ok && usd.snapshot().geometries.size() == 1u, "dense USD import failed");
        const auto &mesh = usd.snapshot().geometries.begin()->second;
        expect(mesh.triangles.size() == faces * (level == 1 ? 8u : 2u),
               "dense cage ignored requested tessellation");
        expect(!mesh.positions.empty(), "dense cage has no positions");
        for (const auto &v : mesh.positions) {
            expect(std::abs(v.x - (enabled ? 0.25f : 0.0f)) < 1.0e-5f,
                   "dense cage missing Ptex displacement or used the wrong direction");
        }
        if (flat) { expect(mesh.normals.values.empty(), "flat cage generated shading normals"); }
    };
    check(false, -1, false);
    check(true, -1, false);
    check(true, 0, true);
    check(true, 1, false);
    std::cout << "[PASS] Dense Ptex displacement and explicit tessellation\n";
}

void test_partitioned_ptex_face_offsets(const std::filesystem::path &dir,
                                        luisa::compute::Device &device) {
    // The local file has exactly the two coarse faces of one prototype.
    // The shared atlas contains another prototype's two faces before these.
    const std::array<std::array<std::uint8_t, 3u>, 4u> colors{{
        {255u, 0u, 0u}, {0u, 255u, 0u}, {0u, 0u, 255u}, {255u, 255u, 0u}}};
    const auto write_texture = [&](const char *name, int faces) {
        Ptex::String error;
        auto *writer = Ptex::PtexWriter::open((dir / name).string().c_str(),
            Ptex::mt_quad, Ptex::dt_uint8, 3, -1, faces, error, true);
        expect(writer != nullptr, "Ptex face regression writer failed");
        for (int i = 0; i < faces; ++i) {
            expect(writer->writeConstantFace(i, Ptex::FaceInfo{Ptex::Res{2, 2}}, colors[i].data()),
                   "Ptex face regression write failed");
        }
        if (faces == 2) {
            const std::int32_t physical_corners[]{0, 1, 4, 3, 1, 2, 5, 4};
            writer->writeMeta("PtexFaceVertIndices", physical_corners, 8);
        }
        const bool closed = writer->close(error);
        writer->release();
        expect(closed, "Ptex face regression close failed");
    };
    write_texture("local.ptx", 2);
    write_texture("shared.ptx", 4);
    const auto layer = dir / "prototype_ptex_offsets.usda";
    {
        std::ofstream out(layer);
        out << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "World" {
    def Camera "Cam" {
        float focalLength = 24
        float horizontalAperture = 24
        float verticalAperture = 12
        double3 xformOp:translate = (0, 0, 6)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
)usda";
        for (const std::string name : {"local", "shared"}) {
            out << "    def Material \"" << name << "\" {\n"
                << "        token outputs:ri:surface.connect = </World/" << name << "/PBR.outputs:bxdf_out>\n"
                << "        def Shader \"PBR\" {\n"
                << "            uniform token info:id = \"PxrDisneyBsdf\"\n"
                << "            color3f inputs:baseColor.connect = </World/" << name << "/Tex.outputs:resultRGB>\n"
                << "            float inputs:roughness = 1\n            token outputs:bxdf_out\n        }\n"
                << "        def Shader \"Tex\" {\n            uniform token info:id = \"PxrPtexture\"\n"
                << "            asset inputs:filename = @" << name << ".ptx@\n"
                << "            int inputs:linearize = 0\n            color3f outputs:resultRGB\n        }\n    }\n";
        }
        out << R"usda(    def PointInstancer "PI" {
        rel prototypes = [</World/PI/Local>, </World/PI/Shared>, </World/PI/Zero>, </World/PI/Explicit>, </World/PI/SmallOffset>, </World/PI/Atlas>, </World/PI/LocalAlias>]
        int[] protoIndices = [0, 1, 2, 3, 4, 5, 6, 3]
        point3f[] positions = [(-2.25,-0.65,0), (-0.75,-0.65,0), (0.75,-0.65,0), (2.25,-0.65,0),
                               (-2.25, 0.65,0), (-0.75, 0.65,0), (0.75, 0.65,0), (2.25, 0.65,0)]
)usda";
        const std::array<const char *, 7u> names{"Local", "Shared", "Zero", "Explicit", "SmallOffset", "Atlas", "LocalAlias"};
        const std::array<const char *, 7u> face_ids{
            "int primvars:ptexFaceOffset = 37", "int primvars:ptexFaceOffset = 2",
            "int primvars:ptexFaceOffset = 0", "int[] primvars:ptexFaceIndex = [1,0]",
            R"usd(int[] primvars:ptexFaceOffset = [1] (interpolation = "constant"))usd",
            "int primvars:glimpse:userData:ptexFaceIndexOffset = 2",
            "int primvars:glimpse:userData:ptexFaceIndexOffset = 141"};
        for (std::size_t i = 0; i < names.size(); ++i) {
            out << "        def Mesh \"" << names[i] << "\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
                << "            rel material:binding = </World/" << (i == 1u || i == 5u ? "shared" : "local") << ">\n"
                << "            " << face_ids[i] << '\n'
                << R"usda(            uniform token subdivisionScheme = "none"
            point3f[] points = [(-0.7,-0.45,0), (0,-0.45,0), (0.7,-0.45,0),
                                (-0.7,0.45,0), (0,0.45,0), (0.7,0.45,0)]
            int[] faceVertexCounts = [4, 4]
)usda";
            if (i == 4u) {
                out << "            uniform token orientation = \"leftHanded\"\n"
                    << "            int[] faceVertexIndices = [0,3,4,1, 1,4,5,2]\n";
            } else {
                out << "            int[] faceVertexIndices = [0,1,4,3, 1,2,5,4]\n";
            }
            out << "        }\n";
        }
        out << "    }\n}\n";
        expect(out.good(), "Ptex face regression USD write failed");
    }
    const auto evaluate = [&](bool partitioned) {
        UsdLoadOptions opts;
        opts.camera_name = "Cam";
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.enable_ptex_textures = true;
        opts.pi_spatial_batch = false;
        opts.lossless_pi_partition = partitioned;
        opts.pi_partition_threshold = 1u;
        opts.pi_partition_max_cells = 8u;
        opts.pi_partition_max_insts_per_cell = 2u;
        UsdSceneSession usd;
        const auto loaded = usd.load_usd_file(layer, opts);
        expect(loaded.ok && (partitioned ? loaded.stats.partitioned_pi_instances : loaded.stats.emitted_pi_instances) == 8u,
               "Ptex face regression lost prototype instances");
        // Both cards have the same physical Ptex corner order. SmallOffset
        // authors reversed quad loops and leftHanded orientation. Check the
        // physical UV of each generated triangle corner by source point ID.
        unsigned orientation_cases = 0;
        for (const auto &[gid, mesh] : usd.snapshot().geometries) {
            if (!mesh.name.ends_with("/SmallOffset") && !mesh.name.ends_with("/Local")) continue;
            ++orientation_cases;
            expect(mesh.triangles.size() == 4u && mesh.ptex_uv.values.size() == 12u,
                   "Ptex UV regression lost quad corners");
            for (std::size_t t = 0; t < mesh.triangles.size(); ++t) {
                const auto face = static_cast<unsigned>(t / 2u);
                for (unsigned k = 0; k < 3u; ++k) {
                    const auto point = mesh.triangles[t][k];
                    const auto uv = mesh.ptex_uv.values[t * 3u + k];
                    expect(point < 6u && uv.x == static_cast<float>(point % 3u - face) &&
                               uv.y == static_cast<float>(point / 3u),
                           "Ptex physical corner UV differs on " + mesh.name);
                }
            }
        }
        expect(orientation_cases == 2u, "Ptex UV regression lost local prototype meshes");
        EngineConfig options;
        options.scheduler = PathScheduler::wavefront_staged;
        options.virtual_texture_cache.enabled = true;
        options.virtual_texture_cache.gpu_cache_budget_bytes = 4ull * 1024ull * 1024ull;
        options.ooc_instance_partition.enabled = partitioned;
        options.ooc_instance_partition.max_resident_slots = 1u;
        options.ooc_instance_partition.report_stats = true;
        Engine renderer{luisa::compute::Device{device.impl_shared()}, options};
        auto compiled = renderer.compile_scene(usd.snapshot());
        expect(compiled.ok() && compiled.scene, "Ptex face regression compile failed");
        RenderSettings settings{
            .full_extent = {.width = 72u, .height = 36u},
            .seed = 31u, .pixel_filter = PixelFilter::box, .filter_width = 1.0f,
            .passes = {{.kind = PassKind::albedo, .name = "Albedo", .channels = 4u}}};
        auto session = renderer.create_session(*compiled.scene, settings);
        psycles::io::MemoryOutputSink sink;
        expect(session && session->render_samples({.count = 1u, .total = 1u}, sink),
               "Ptex face regression render failed");
        const auto *pass = sink.find(PassKind::albedo);
        expect(pass && pass->channels == 4u && pass->pixels.size() == 72u * 36u * 4u,
               "Ptex face regression albedo missing");
        if (partitioned) {
            const auto stats = compiled_scene_ooc_partition_stats_json(*compiled.scene);
            expect(stats && parse_json_u64_field(*stats, "evictions") > 0u, "Ptex face regression did not evict");
        }
        // Each card spans the two halves of its screen band. Explicit face
        // IDs deliberately swap the local colors. A shared atlas starts at 2.
        const std::array<std::array<unsigned, 2u>, 4u> face_colors{{
            {0u, 1u}, {2u, 3u}, {0u, 1u}, {1u, 0u}}};
        std::array<std::array<std::array<unsigned, 2u>, 4u>, 2u> counts{};
        for (unsigned y = 0; y < 36u; ++y) {
            for (unsigned x = 0; x < 72u; ++x) {
                const float *rgb = &pass->pixels[(y * 72u + x) * 4u];
                const unsigned band = x / 18u;
                const unsigned face = (x % 18u) / 9u;
                const auto &target = colors[face_colors[band][face]];
                bool matches = true;
                for (unsigned c = 0; c < 3u; ++c) {
                    expect(std::isfinite(rgb[c]), "nonfinite Ptex face albedo");
                    matches &= target[c] ? rgb[c] > 0.75f : rgb[c] < 0.1f;
                }
                counts[y / 18u][band][face] += matches;
            }
        }
        // Each row has its own oracle. The two local cards in band zero
        // exercise scalar 37 and a constant singleton array [1] independently.
        bool valid = true;
        for (const auto &row : counts) {
            for (const auto &pair : row) valid &= pair[0] >= 12u && pair[1] >= 12u;
        }
        if (!valid) {
            const auto image_path = dir / (partitioned ? "ptex_offsets_cold.pfm" : "ptex_offsets_eager.pfm");
            std::ofstream image(image_path, std::ios::binary);
            image << "PF\n72 36\n-1.0\n";
            for (int y = 35; y >= 0; --y) for (unsigned x = 0; x < 72u; ++x) {
                const auto offset = (static_cast<unsigned>(y) * 72u + x) * 4u;
                image.write(reinterpret_cast<const char *>(&pass->pixels[offset]), 3 * sizeof(float));
            }
            image.close();
            std::cerr << "Ptex albedo failure image " << image_path << '\n';
            for (unsigned row = 0; row < 2u; ++row) for (unsigned band = 0; band < 4u; ++band) {
                std::array<float, 3u> lo{1e30f,1e30f,1e30f}, hi{-1e30f,-1e30f,-1e30f};
                std::map<std::array<unsigned, 3u>, unsigned> histogram;
                for (unsigned y = row * 18u; y < (row + 1u) * 18u; ++y) {
                    for (unsigned x = band * 18u; x < (band + 1u) * 18u; ++x) {
                        std::array<unsigned, 3u> color{};
                        for (unsigned c = 0; c < 3u; ++c) {
                            const float v = pass->pixels[(y * 72u + x) * 4u + c];
                            lo[c] = std::min(lo[c], v);
                            hi[c] = std::max(hi[c], v);
                            color[c] = static_cast<unsigned>(std::lround(std::clamp(v,0.f,1.f)*255.f));
                        }
                        ++histogram[color];
                    }
                }
                std::cerr << "Ptex row " << row << " band " << band << " counts " << counts[row][band][0]
                          << "," << counts[row][band][1] << " range (" << lo[0] << "," << lo[1] << "," << lo[2]
                          << ")..(" << hi[0] << "," << hi[1] << "," << hi[2] << ") dominant";
                for (unsigned i = 0; i < 4u && !histogram.empty(); ++i) {
                    const auto it = std::max_element(histogram.begin(), histogram.end(),
                        [](const auto &a, const auto &b) { return a.second < b.second; });
                    std::cerr << " (" << it->first[0] << "," << it->first[1] << "," << it->first[2]
                              << ")x" << it->second;
                    histogram.erase(it);
                }
                std::cerr << '\n';
            }
        }
        expect(valid, "Ptex face colors disagree");
        return pass->pixels;
    };
    const auto eager = evaluate(false);
    const auto paged = evaluate(true);
    const auto difference = rgb_max_abs_diff(eager, paged);
    expect(difference < 1.0e-6, "Ptex face offset eviction parity failed");
    std::cout << "[PASS] Ptex scalar and singleton local offsets, shared, zero-offset and explicit face colors, 2592 pixel pairs, max="
              << difference << std::endl;
}
#endif

#ifdef PSYCLES_HAS_OPENUSD
void check_generated_cage_normals(const std::filesystem::path &dir) {
    // Both corners subtend 90 degrees. Their cross products have lengths
    // 8 and 1, so the two averaging rules give very different results.
    for (const bool left : {false, true}) {
        for (const bool authored : {false, true}) {
            const auto path = dir / ("cage_" + std::to_string(left) +
                                     std::to_string(authored) + ".usda");
            std::ofstream file(path);
            file << R"usda(#usda 1.0
(
    defaultPrim = "Stage"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "Faces" {
        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 3, 1]
        point3f[] points = [(0,0,0), (1,0,0), (0,8,0), (0,0,1)]
)usda";
            if (left) file << "        uniform token orientation = \"leftHanded\"\n";
            if (authored) {
                file << "        normal3f[] normals = [(1,0,0), (1,0,0), (1,0,0), (1,0,0)]"
                        " (interpolation = \"vertex\")\n";
            }
            file << "    }\n}\n";
            file.close();
            UsdLoadOptions options;
            options.merge_static_meshes = false;
            UsdSceneSession session;
            expect(session.load_usd_file(path, options).ok, "cage normal fixture load failed");
            const auto &geom = session.snapshot().geometries.begin()->second;
            expect(geom.positions.size() == 4u && geom.triangles.size() == 2u &&
                       geom.normals.values.size() == 6u,
                   "smoothing changed geometry or corner count");
            const float scale = (left ? -1.f : 1.f) / std::sqrt(65.f);
            for (const auto i : {0u, 3u}) {
                const auto n = geom.normals.values[i];
                if (authored) {
                    expect(std::abs(n.x - 1.f) < 1.e-6f && n.y == 0.f && n.z == 0.f,
                           "authored normals must override generated normals");
                } else {
                    expect(n.x == 0.f && std::abs(n.y - scale) < 1.e-6f &&
                               std::abs(n.z - 8.f * scale) < 1.e-6f,
                           "smooth cage normals must accumulate oriented corner cross products");
                }
            }
        }
    }
    std::cout << "[PASS] smooth USD cage normals and authored orientation\n";
}

void check_sampled_import(const std::filesystem::path &dir) {
    const auto layer = dir / "shading";
    std::filesystem::create_directories(layer / "tiles");
    for (const auto *name : {"full.1009.ppm", "full.1008.ppm", "reduced.1001.ppm",
                             "full.0999.ppm", "full.1008.ppm.bak"}) {
        std::ofstream tile(layer / "tiles" / name, std::ios::binary);
        tile << "P6\n2 1\n255\n" << "abcdef";
        expect(tile.good(), "failed to write test tile");
    }
    const auto path = dir / "sampled.usda";
    std::ofstream{path} << "#usda 1.0\n(\n    defaultPrim = \"Stage\"\n"
                           "    metersPerUnit = 0.1\n    upAxis = \"Z\"\n"
                           "    subLayers = [@./shading/surface.usda@]\n)\n";
    std::ofstream{layer / "surface.usda"} << R"usda(#usda 1.0
def Xform "Stage" {
    def Camera "View" {
        float focalLength.timeSamples = { 1: 20, 3: 40 }
        custom bool al_distort_enabled = true
        custom token al_distort_model = "AL_3DE_Classic_LD_Model"
        custom float al_distort_distortion.timeSamples = {1: 0.03, 3: 0.07}
        custom float al_distort_anamorphic_squeeze = 1.25
        custom float al_distort_curvature_x = -0.01
        custom float al_distort_curvature_y = 0.02
        custom float al_distort_quartic_distortion = 0.005
        float horizontalAperture = 36
        float verticalAperture = 24
        float fStop = 2
        float focusDistance = 15
    }
    def RectLight "Emitter" {
        custom bool visibleInPrimaryRay.timeSamples = { 1: 0, 2: 1 }
    }
    def RectLight "Unmarked" {}
    def Xform "Parent" {
        token visibility.timeSamples = { 1: "invisible", 2: "inherited" }
        def RectLight "Child" {}
    }
    def Material "Full" {
        token outputs:surface.connect = </Stage/Full/Surface.outputs:surface>
        def Shader "Reader" {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "Tex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./tiles/full.%3CUDIM%3E.ppm@
            float2 inputs:st.connect = </Stage/Full/Reader.outputs:result>
            float3 outputs:rgb
        }
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/Full/Tex.outputs:rgb>
            token outputs:surface
        }
    }
    def Material "Reduced" {
        token outputs:surface.connect = </Stage/Reduced/Surface.outputs:surface>
        def Shader "Tex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./tiles/reduced.<UDIM>.ppm@
            float3 outputs:rgb
        }
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/Reduced/Tex.outputs:rgb>
            token outputs:surface
        }
    }
    def Mesh "Plane" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        rel material:binding:full = </Stage/Full>
        rel material:binding:preview = </Stage/Reduced>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3,3]
        int[] faceVertexIndices = [0,1,2,0,2,3]
        point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        texCoord2f[] primvars:st = [(7,0),(8,0),(8,1),(9,1)] (interpolation = "faceVarying")
        int[] primvars:st:indices = [0,1,2,1,3,2]
    }
}
)usda";
    for (const auto purpose : {UsdMaterialPurpose::full, UsdMaterialPurpose::preview}) {
        for (const int frame : {1, 2}) {
            const bool full = purpose == UsdMaterialPurpose::full;
            UsdLoadOptions opts;
            opts.time_code = static_cast<double>(frame);
            opts.material_purpose = purpose;
            opts.texture_limit = 0u;
            opts.default_light_camera_visibility = !full;
            opts.enable_depth_of_field = full;
            opts.use_authored_camera_model = full;
            if (full) { opts.camera_fit_aspect = frame == 1 ? 2.0 : 1.0; }
            opts.merge_static_meshes = frame == 1;
            UsdSceneSession session;
            expect(session.load_usd_file(path, opts).ok, "sampled USD fixture failed to load");
            const auto &scene = session.snapshot();
            expect(scene.cameras.size() == 1u, "expected one sampled camera");
            const auto &camera = scene.cameras.begin()->second;
            const float lens = frame == 1 ? 20.f : 30.f;
            expect(camera.sensor && camera.sensor->lens_mm == lens,
                   "camera lens was not interpolated at the requested frame");
            expect(camera.model.effective_kind() ==
                       (full ? CameraModelKind::classic_3de : CameraModelKind::standard),
                   "authored camera model must be opt-in");
            if (full) {
                const auto &model = camera.model.classic_3de;
                expect(std::abs(model.focal_over_radius - lens / std::hypot(18.f, 12.f)) < 1.e-6f &&
                           std::abs(model.distortion - (frame == 1 ? .03f : .05f)) < 1.e-6f &&
                           model.anamorphic_squeeze == 1.25f && model.curvature_x == -.01f &&
                           model.curvature_y == .02f && model.quartic == .005f,
                       "distortion must sample the original physical gate before fitting");
            }
            expect(camera.sensor->width_mm == (full && frame == 1 ? 48.f : 36.f) &&
                       camera.sensor->height_mm == (full && frame == 2 ? 36.f : 24.f),
                   "fit policy must retain the entire authored camera gate");
            expect(std::abs(camera.aperture_radius - (full ? .0025f * lens : 0.f)) < 1.e-6f &&
                       (!full || std::abs(camera.focal_distance - 1.5f) < 1.e-6f),
                   "bad aperture radius or focus distance in meters");
            const auto &light = scene.lights.at(session.find_light("/Stage/Emitter").value());
            const auto &implicit = scene.lights.at(session.find_light("/Stage/Unmarked").value());
            constexpr auto camera_bit = visibility_bit(RayVisibility::camera);
            expect(((light.visibility_mask & camera_bit) != 0u) == (frame == 2) &&
                       light.opaque_to_camera == (frame == 2) &&
                       (light.visibility_mask & visibility_bit(RayVisibility::glossy)) != 0u,
                   "authored primary visibility must be sampled separately from reflection");
            expect(((implicit.visibility_mask & camera_bit) != 0u) == !full &&
                       !implicit.opaque_to_camera,
                   "camera default changed the unmarked emitter's occlusion behavior");
            expect(session.find_light("/Stage/Parent/Child").has_value() == (frame == 2),
                   "inherited invisibility must exclude the light at the requested frame");
            expect(scene.geometries.size() == 1u, "lost the test mesh");
            const auto &uv = scene.geometries.begin()->second.uv.values;
            expect(uv.size() == 6u && uv[0].x == 7.f && uv[3].x == 8.f,
                   "indexed face-varying UV seam was flattened");
#if defined(PSYCLES_WITH_OPENIMAGEIO)
            expect(scene.images.size() == 1u, "unexpected material network");
            const auto &image = scene.images.begin()->second;
            expect(image.udim && image.udim->tiles.size() == (full ? 2u : 1u),
                   "UDIM discovery must be relative to the layer defining the asset");
            const auto &tiles = image.udim->tiles;
            expect(tiles.front().tile_id == (full ? 1008u : 1001u) &&
                       tiles.back().tile_id == (full ? 1009u : 1001u),
                   "UDIM ordering or purpose selection failed for sparse tiles");
            for (const auto &tile : tiles) {
                expect(tile.width == 2u && tile.height == 1u && !tile.load_failed &&
                           std::filesystem::is_regular_file(tile.source_path),
                       "missing UDIM dimensions or resource");
            }
#endif
        }
    }
    std::cout << "[PASS] sampled USD bindings, camera, lights and UV seams\n";
}

void check_light_link_membership(const std::filesystem::path &dir) {
    const auto path = dir / "light_membership.usda";
    std::ofstream{path} << R"usda(#usda 1.0
(
    defaultPrim = "Stage"
    metersPerUnit = 1
    upAxis = "Z"
)
class Xform "Pair" {
    def Mesh "Panel" {
        uniform token subdivisionScheme = "none"
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0,1,2]
    }
    def Mesh "Sibling" {
        uniform token subdivisionScheme = "none"
        point3f[] points = [(4,0,0), (5,0,0), (5,1,0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0,1,2]
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Xform "Left" (
        instanceable = true
        prepend references = </Pair>
    ) {}
    def Xform "Right" (
        instanceable = true
        prepend references = </Pair>
    ) {
        double3 xformOp:translate = (10,0,0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Rig" {
        int primvars:ri:attributes:visibility:camera = 0 (interpolation = "constant")
        def RectLight "Lamp" {
            float inputs:diffuse = 0.25
            float inputs:specular = 0.5
            rel collection:lightLink:excludes = </Stage/Left/Panel>
            rel collection:shadowLink:excludes = </Stage/Right/Panel>
        }
        def DomeLight "Sky" {
            float inputs:specular = 0.125
            rel collection:shadowLink:excludes = </Stage/Left/Panel>
        }
    }
}
)usda";
    for (const bool merge : {false, true}) {
        UsdLoadOptions options;
        options.merge_static_meshes = merge;
        UsdSceneSession session;
        expect(session.load_usd_file(path, options).ok, "light collection fixture failed to load");
        const auto &scene = session.snapshot();
        const auto key = session.find_light("/Stage/Rig/Lamp").value();
        const auto &light = scene.lights.at(key);
        const auto camera = visibility_bit(RayVisibility::camera);
        expect((light.visibility_mask & camera) == 0u &&
               (scene.world_visibility_mask & camera) == 0u &&
               light.diffuse == 0.25f && light.specular == 0.5f &&
               scene.world_specular == 0.125f, "inherited visibility or UsdLux weights lost");
        const auto get = [&](const char *name) -> const InstanceDesc & {
            const auto id = session.find_instance(name);
            expect(id.has_value(), std::string{"missing composed instance "} + name);
            return scene.instances.at(*id);
        };
        const auto &a = get("/Stage/Left/Panel");
        const auto &b = get("/Stage/Right/Panel");
        expect(a.light_links && b.light_links &&
               a.light_links->excluded_lights == std::vector<LightId>{key} &&
               a.light_links->excluded_shadow_lights.empty() &&
               a.light_links->exclude_world_shadow && !a.light_links->exclude_world &&
               b.light_links->excluded_lights.empty() &&
               b.light_links->excluded_shadow_lights == std::vector<LightId>{key} &&
               !b.light_links->exclude_world_shadow && !b.light_links->exclude_world,
               "receiver and blocker membership must be resolved per placement");
        expect(!get(merge ? "/Stage/Left" : "/Stage/Left/Sibling").light_links &&
               !get(merge ? "/Stage/Right" : "/Stage/Right/Sibling").light_links,
               "a light exclusion leaked to a sibling mesh");
        if (merge) {
            expect(a.geometry == b.geometry,
                   "per-placement light links must preserve shared prototype geometry");
        }
    }
    std::cout << "[PASS] USD receiver, shadow and world links on shared prototypes\n";
}

void check_dome_visibility(const std::filesystem::path &dir) {
    for (const bool hidden : {false, true}) {
        for (const bool excluded : {false, true}) {
            const auto path = dir / ("dome_" + std::to_string(hidden) +
                                     std::to_string(excluded) + ".usda");
            std::ofstream file(path);
            file << R"(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "Eye" {}
    def DomeLight "Sky" (prepend apiSchemas = ["CollectionAPI:lightLink"]) {
        float inputs:intensity = 3
        asset inputs:texture:file = @./sky_env.ppm@
)";
            if (hidden) { file << "        int primvars:ri:attributes:visibility:camera = 0\n"; }
            if (excluded) { file << "        rel collection:lightLink:excludes = </Stage>\n"; }
            file << "    }\n}\n";
            file.close();
            expect(file.good(), "failed to write dome visibility fixture");
            UsdSceneSession session;
            expect(session.load_usd_file(path).ok, "single dome fixture failed to load");
            const auto &scene = session.snapshot();
            expect(scene.environment.has_value() == !excluded,
                   "lighting preview must follow the root light link");
            const auto &world = scene.materials.at(scene.world_shader.value()).shader;
            float lighting = -1.0f, camera = -1.0f;
            for (const auto &node : world.nodes()) {
                if (node.type != psycles::compiler::node_type::background) { continue; }
                const float strength = std::get<float>(node.inputs.at("Strength").value.value().value);
                if (node.label == "Background" || node.label == "Env_Background") {
                    lighting = strength;
                }
                if (node.label == "Background" || node.label == "Cam_Background") {
                    camera = strength;
                }
            }
            expect(lighting == (excluded ? 0.0f : 3.0f) && camera == (hidden ? 0.0f : 3.0f),
                   "single dome leaked into or was lost from a world branch");
        }
    }
}

void check_orthographic_units(const std::filesystem::path &dir) {
    for (const bool centimeters : {false, true}) {
        const auto path = dir / (centimeters ? "ortho_cm.usda" : "ortho_m.usda");
        std::ofstream file(path);
        file << "#usda 1.0\n(\n    metersPerUnit = " << (centimeters ? 0.01 : 1.)
             << "\n    upAxis = \"Y\"\n)\n"
             << "def Camera \"Eye\" {\n"
             << "    token projection = \"orthographic\"\n"
             << "    float horizontalAperture = " << (centimeters ? 4000 : 40) << "\n"
             << "    float verticalAperture = " << (centimeters ? 2000 : 20) << "\n}\n";
        file.close();
        for (const bool native : {false, true}) {
            UsdSceneSession session;
            const auto result = native ? session.load_usd_file(path) : session.load_usda_file(path);
            const auto eye = session.find_camera("/Eye");
            expect(result.ok && eye.has_value(), "orthographic camera failed to load");
            const auto &camera = session.snapshot().cameras.at(*eye);
            expect(camera.projection == CameraProjection::orthographic &&
                       std::abs(camera.orthographic_scale - 4.f) < 1.e-5f,
                   "orthographic width must be in meters for both USD readers");
        }
    }
}

void check_dome_basis(const std::filesystem::path &dir) {
    struct Case {
        const char *type;
        const char *up;
        const char *pole;
        bool north_z;
        int turn;
        bool houdini_api{false};
    };
    constexpr Case cases[]{
        {"DomeLight", "Y", "", false, 0, false},
        {"DomeLight", "Z", "", false, 0, false},
        {"DomeLight", "Z", "scene", false, 0, false},
        {"DomeLight", "Z", "", false, 90, false},
        {"DomeLight", "Z", "", false, -90, false},
        {"DomeLight", "Z", "scene", true, 0, true},
        {"DomeLight_1", "Z", "", true, 0, false},
        {"DomeLight_1", "Y", "scene", false, 0, false},
        {"DomeLight_1", "Z", "Y", false, 27, false},
        {"DomeLight_1", "Y", "Z", true, 33, false}};
    unsigned index = 0;
    for (const auto &test : cases) {
        const auto path = dir / ("dome_basis_" + std::to_string(index++) + ".usda");
        std::ofstream file(path);
        file << "#usda 1.0\n(upAxis = \"" << test.up << "\")\n"
             << "def Camera \"Eye\" {}\ndef " << test.type << " \"Sky\"";
        if (test.houdini_api) {
            file << " (prepend apiSchemas = [\"HoudiniViewportGuideAPI\"])";
        }
        file << " {\n    asset inputs:texture:file = @./sky_env.ppm@\n";
        if (*test.pole) { file << "    uniform token poleAxis = \"" << test.pole << "\"\n"; }
        file << "    float xformOp:rotateZ = " << test.turn << "\n"
             << "    uniform token[] xformOpOrder = [\"xformOp:rotateZ\"]\n}\n";
        file.close();
        expect(file.good(), "failed to write dome axes fixture");
        UsdSceneSession session;
        expect(session.load_usd_file(path, {.element_filter = "Selected"}).ok,
               "failed to load " + path.string());
        const auto &scene = session.snapshot();
        expect(scene.world_shader && scene.environment, "lost dome " + path.string());
        const auto &shader = scene.materials.at(*scene.world_shader).shader;
        psycles::Mat4f mapping{};
        for (const auto &node : shader.nodes()) {
            if (node.type != psycles::compiler::node_type::mapping) { continue; }
            const auto r = std::get<psycles::Vec3f>(node.inputs.at("Rotation").value.value().value);
            mapping = multiply_mat4(make_rotation_z_mat4(r.z),
                multiply_mat4(make_rotation_y_mat4(r.y), make_rotation_x_mat4(r.x)));
        }
        // In local dome coordinates, the meridian (u=0.5), u=0.25 and
        // north pole must respectively land on the Cycles +X, +Y, +Z axes.
        psycles::Mat4f axes{};
        axes.elements = test.north_z
            ? std::array<float, 16>{0,-1,0,0, 1,0,0,0, 0,0,1,0, 0,0,0,1}
            : std::array<float, 16>{0,0,1,0, 1,0,0,0, 0,1,0,0, 0,0,0,1};
        const auto dome = usd_transform_to_core(
            {session.stage_space().up_axis, 1.0f},
            make_rotation_xyz_deg_mat4({0, 0, static_cast<float>(test.turn)}));
        const auto result = multiply_mat4(mapping, multiply_mat4(dome, axes));
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r) {
                expect(std::abs(result.elements[4*c + r] - (r == c ? 1.0f : 0.0f)) < 1e-4f,
                       "incorrect dome orientation " + path.string());
            }
        }
    }
    std::cout << "[PASS] USD legacy and versioned dome orientation\n";
}

void check_stage_selection(const std::filesystem::path &dir) {
    const auto path = dir / "selection.usda";
    {
        std::ofstream file(path);
        file << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Paint" {
    float inputs:finish = 0.125
    token outputs:ri:surface.connect = </Paint/Surface.outputs:bxdf_out>
    def Shader "Texture" {
        uniform token info:id = "PxrPtexture"
        color3f outputs:resultRGB
    }
    def Shader "Surface" {
        uniform token info:id = "PxrDisneyBsdf"
        color3f inputs:baseColor.connect = </Paint/Texture.outputs:resultRGB>
        float inputs:roughness.connect = </Paint.inputs:finish>
        token outputs:bxdf_out
    }
}
class Mesh "_Panel" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    rel material:binding = </Paint>
}
def Xform "Stage" {
    def Xform "Rig" {
        def Camera "Eye" {}
        def RectLight "Key" {}
        def DomeLight "Environment" {}
        def DomeLight "Camera" {
            int primvars:ri:attributes:visibility:camera = 0
            asset inputs:texture:file = @./sky_env.ppm@
        }
    }
    def Xform "lights" {
        def Mesh "Unselected" (prepend inherits = </_Panel>) {}
    }
    def Xform "Container" {
        def Xform "Subset" {
            def Mesh "Original" (prepend inherits = </_Panel>) {
                float primvars:finish = 0.125
            }
            def Mesh "Leaf" (prepend inherits = </_Panel>) {
                float primvars:finish = 0.125
                color3f primvars:baseColor = (0.1, 0.3, 0.6)
            }
            def Mesh "Third" (prepend inherits = </_Panel>) {
                # Distinct from 0.125 but identical at six significant digits.
                float primvars:finish = 0.1250001
            }
        }
    }
}
)";
        expect(file.good(), "failed to write selection fixture");
    }
    UsdLoadOptions opts{.merge_static_meshes = false, .element_filter = "Subset",
                        .pi_spatial_batch = false,
                        .reconcile_json_path = (dir / "selection.json").string()};
    UsdSceneSession session;
    const auto result = session.load_usd_file(path, opts);
    expect(result.ok && result.stats.logical_meshes == 3u &&
               !session.find_instance("/Stage/lights/Unselected"),
           "element filtering must select nested geometry independent of ancestor names");
    expect(session.find_camera("/Stage/Rig/Eye") && session.find_light("/Stage/Rig/Key"),
           "element filtering lost camera or light in an arbitrary branch");
    const auto &snap = session.snapshot();
    expect(snap.environment && snap.environment->name == "Camera",
           "authored camera visibility must override dome names and stage order");
    const auto material = [](const UsdSceneSession &stage, const std::string &name) {
        const auto iid = stage.find_instance("/Stage/Container/Subset/" + name);
        expect(iid.has_value(), "missing selected mesh " + name);
        const auto &s = stage.snapshot();
        return s.geometries.at(s.instances.at(*iid).geometry).material_slots.at(0);
    };
    expect(material(session, "Leaf") == material(session, "Original") &&
               material(session, "Third") != material(session, "Original"),
           "only declared material inputs should receive mesh primvar overrides");
    std::string error;
    const bool reconciled = verify_usd_reconciliation(path, opts.reconcile_json_path, opts, &error);
    expect(reconciled, "filtered stage did not reconcile: " + error);

    opts.reconcile_json_path.clear();
    opts.debug_material_color = psycles::Vec3f{1.0f, 0.25f, 0.0f};
    UsdSceneSession debug;
    expect(!debug.load_usd_file(path, opts).ok, "debug color requires an explicit match");
    opts.debug_material_match = "tHiRd";
    expect(debug.load_usd_file(path, opts).ok, "debug material selection failed");
    expect(debug.snapshot().materials.at(material(debug, "Third")).name == "UsdDebugMaterial" &&
               debug.snapshot().materials.at(material(debug, "Leaf")).name != "UsdDebugMaterial",
           "debug override must match only the selected path");
}

void check_nodegraph_lux_and_dof(const std::filesystem::path &dir) {
    // Write a tiny 1x1 PPM texture alongside the USD test file.
    const auto ppm = dir / "ng_albedo.ppm";
    {
        std::ofstream pf(ppm, std::ios::binary);
        pf << "P6\n1 1\n255\n\x40\xc0\x80";
    }
    const auto path = dir / "nodegraph_lux_dof.usda";
    {
        std::ofstream f(path);
        f << R"(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
)
def Scope "Render" {
    def RenderSettings "rendersettings" {
        bool karma:global:enable_dof = 0
    }
}
def Material "NgMat" {
    color3f inputs:tint = (1, 1, 1)
    token outputs:ri:surface.connect = </NgMat/Surf.outputs:bxdf_out>
    def NodeGraph "Substance" {
        color3f inputs:tint.connect = </NgMat.inputs:tint>
        color3f outputs:base.connect = </NgMat/Substance/Tex.outputs:rgb>
        color3f outputs:tint_out.connect = </NgMat/Substance.inputs:tint>
        def Shader "Uv" {
            uniform token info:id = "UsdPrimvarReader_float2"
            string inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "Tex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./ng_albedo.ppm@
            float2 inputs:st.connect = </NgMat/Substance/Uv.outputs:result>
            color3f outputs:rgb
        }
    }
    def Shader "Surf" {
        uniform token info:id = "PxrDisneyBsdf"
        color3f inputs:baseColor.connect = </NgMat/Substance.outputs:base>
        float inputs:diffTrans = 0.5
        color3f inputs:transColor.connect = </NgMat/Substance.outputs:tint_out>
        token outputs:bxdf_out
    }
}
def Xform "Stage" {
    def Camera "Eye" {
        float focalLength = 50
        float fStop = 2.8
        float focusDistance = 4
    }
    def DistantLight "WarmSun" {
        bool karma:light:renderlightgeo = 0
        color3f inputs:color = (1, 1, 1)
        bool enableColorTemperature = 1
        float colorTemperature = 3200
    }
    def DiskLight "KeySpot" (prepend apiSchemas = ["ShapingAPI"]) {
        bool karma:light:renderlightgeo = 1
        bool karma:light:singlesided = 1
        float inputs:radius = 0.5
        float inputs:intensity = 10
        bool inputs:normalize = 1
        float shaping:cone:angle = 35
        float shaping:cone:softness = 0.5
    }
    def RectLight "SoftBox" (prepend apiSchemas = ["ShapingAPI"]) {
        bool karma:light:singlesided = 0
        bool karma:light:renderlightgeo = 1
        bool primvars:glimpse:visibility:primary = 0
        float inputs:shaping:cone:angle = 45
        float inputs:shaping:cone:softness = 0
        float inputs:intensity = 1
    }
    def SphereLight "PlainSphere" {
        bool karma:light:singlesided = 0
        bool inputs:karma:light:renderlightgeo = 0
        bool visibleInPrimaryRay = 1
        float inputs:intensity = 1
    }
    def SphereLight "Hemisphere" (prepend apiSchemas = ["ShapingAPI"]) {
        float inputs:shaping:cone:angle = 90
        float inputs:intensity = 1
    }
    def SphereLight "SpotSphere" (prepend apiSchemas = ["ShapingAPI"]) {
        float inputs:shaping:cone:angle = 30
        float inputs:shaping:cone:softness = 1
        float inputs:radius = 0.2
        float inputs:intensity = 1
    }
    def Mesh "A" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </NgMat>
        color3f primvars:tint = (0.2, 0.4, 0.8)
    }
    def Mesh "B" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(2,0,0), (3,0,0), (2,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </NgMat>
    }
}
)";
        expect(f.good(), "failed to write nodegraph/lux/dof fixture");
    }
    UsdSceneSession session;
    UsdLoadOptions opts;
    opts.merge_static_meshes = false;
    opts.strict = true;
    const auto res = session.load_usd_file(path, opts);
    expect(res.ok && res.stats.unknown_shader_ids.empty() && res.stats.emitted_images >= 1u,
           "NodeGraph + strict fixture should succeed");
    const auto &snap = session.snapshot();
    // Respect karma:global:enable_dof = 0 unless explicitly overridden.
    const auto cam_id = session.find_camera("/Stage/Eye");
    expect(cam_id && snap.cameras.at(*cam_id).aperture_radius == 0.0f,
           "RenderSettings karma:global:enable_dof = 0 must disable DOF aperture");
    // Blackbody color temperature on WarmSun should shift red > blue.
    const auto sun_id = session.find_light("/Stage/WarmSun");
    expect(sun_id && snap.lights.at(*sun_id).color.x > snap.lights.at(*sun_id).color.z * 2.0f,
           "UsdLux colorTemperature 3200K must warm light color");
    // Both legacy attributes and ShapingAPI use angular falloff.
    // A camera-facing spot would lose the disk's projected area.
    const auto spot_id = session.find_light("/Stage/KeySpot");
    expect(spot_id &&
               snap.lights.at(*spot_id).type == psycles::scene::LightType::area &&
               snap.lights.at(*spot_id).ellipse && snap.lights.at(*spot_id).normalize &&
               snap.lights.at(*spot_id).angular_cone &&
               std::abs(snap.lights.at(*spot_id).spot_angle - 70.0f * (3.14159265f / 180.0f)) < 1e-4f &&
               std::abs(snap.lights.at(*spot_id).spot_smooth - 0.5f) < 1e-4f,
           "shaped DiskLight must retain the normalized ellipse and angle");
    const auto rect_id = session.find_light("/Stage/SoftBox");
    expect(rect_id && snap.lights.at(*rect_id).angular_cone &&
               snap.lights.at(*rect_id).type == psycles::scene::LightType::area &&
               !snap.lights.at(*rect_id).ellipse && snap.lights.at(*rect_id).spot_smooth == 0.f,
           "a rectangular emitter must honor a hard USD cutoff");
    const auto plain = session.find_light("/Stage/PlainSphere");
    const auto hemi = session.find_light("/Stage/Hemisphere");
    expect(plain && hemi && snap.lights.at(*plain).type == psycles::scene::LightType::point &&
               !snap.lights.at(*plain).angular_cone && snap.lights.at(*hemi).angular_cone &&
               std::abs(snap.lights.at(*hemi).spot_angle - 3.14159265f) < 1.e-5f &&
               snap.lights.at(*hemi).spot_smooth == 0.f,
           "an explicit hemisphere must differ from an unrestricted sphere");
    constexpr auto cam_bit = psycles::scene::visibility_bit(psycles::scene::RayVisibility::camera);
    expect(sun_id && spot_id && rect_id && plain &&
               !(snap.lights.at(*sun_id).visibility_mask & cam_bit) &&
               (snap.lights.at(*spot_id).visibility_mask & cam_bit) &&
               !snap.lights.at(*spot_id).two_sided && snap.lights.at(*rect_id).two_sided &&
               !(snap.lights.at(*rect_id).visibility_mask & cam_bit) &&
               snap.lights.at(*rect_id).power > 0.f &&
               !snap.lights.at(*plain).two_sided && (snap.lights.at(*plain).visibility_mask & cam_bit),
           "planar sidedness, camera-only visibility and ray-specific precedence");
    const auto sphere_id = session.find_light("/Stage/SpotSphere");
    expect(sphere_id && snap.lights.at(*sphere_id).angular_cone &&
               snap.lights.at(*sphere_id).type == psycles::scene::LightType::spot &&
               snap.lights.at(*sphere_id).is_sphere && snap.lights.at(*sphere_id).spot_smooth == 1.f,
           "a shaped sphere must retain its finite surface and angular softness");
    // Per-mesh primvars:tint through NodeGraph keeps A and B distinct materials.
    const auto mat_a = snap.geometries.at(snap.instances.at(*session.find_instance("/Stage/A")).geometry).material_slots.at(0);
    const auto mat_b = snap.geometries.at(snap.instances.at(*session.find_instance("/Stage/B")).geometry).material_slots.at(0);
    expect(mat_a != mat_b, "NodeGraph input forwarding must preserve per-mesh primvar overrides");

    // Explicit DOF enable overrides RenderSettings karma:global:enable_dof = 0.
    UsdLoadOptions explicit_dof = opts;
    explicit_dof.explicit_depth_of_field = true;
    explicit_dof.enable_depth_of_field = true;
    UsdSceneSession dof_sess;
    expect(dof_sess.load_usd_file(path, explicit_dof).ok, "explicit DOF reload failed");
    expect(dof_sess.snapshot().cameras.at(*dof_sess.find_camera("/Stage/Eye")).aperture_radius > 0.0f,
           "explicit_depth_of_field must enable DOF despite stage enable_dof = 0");
    std::cout << "[PASS] USD NodeGraph unwrapping, UsdLux temperature/shaping, and RenderSettings DOF\n";
}
#endif

} // namespace psycles::test_support::usd_import
