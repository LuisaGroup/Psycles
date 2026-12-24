# Cycles Compatibility Specification

Psycles targets semantic parity with **Blender Cycles 5.2.1 / 5.3.0** across shader compilation (including OSL scripts), closure evaluation, RGB and spectral path transport, MNEE/SMS caustics, sampling, and linear render passes. All execution goes through native Cycles SVM — there is no legacy shader fallback.

For post-merge benchmark verification across `hip`, `dx`, `vk-xir`, `fallback`, and `simd` on all 5 canonical scenes, see [optimization.md](optimization.md).

---

## 1. Supported Execution Domains & Features

### Shader & Material Domains

- **Surface & Bump/Displacement:** Full native Cycles SVM `surface` and `displacement` execution (`TRUE`, `BUMP`, and `BOTH` methods with native displacement prepass and bump fallthrough), including Open Shading Language scripts (`NODE_OSL_SCRIPT` compiled via Luisa OSL `PSYCLES_WITH_LUISA_OSL=1` and verified by `psycles.luisa_cycles_svm_osl_*`) and shader raytracing nodes (`NODE_AMBIENT_OCCLUSION`, `NODE_BEVEL`).
- **World Background & Importance Baking:** Native SVM world shader evaluation and camera-conditioned environment importance map construction.
- **Lights & Emission:** Emissive triangles, analytic lamps (`point`, `spot`, `area`, `distant`/sun), MIS with LightTree or flat light distributions, and portal lights (`use_mis`, portal continuation, persistent `portal_depth`).
- **Volumes:** Homogeneous and heterogeneous SVM volumes, `Volume Absorption`, `Volume Scatter`, `Principled Volume`, ordered volume stacks (up to 8 merged phases), majorant prepass/hierarchy, and shadow volume transmittance.
- **Closures, Spectral Dispersion & Caustics:**
  - Principled BSDF (metallic, transmission, coat, sheen, subsurface, thin-film iridescence tables, thin wall, Abbe dispersive refraction), Diffuse, Glossy/Conductor, Glass, Refraction, Translucent, Transparent, Emission, Background, Holdout (object & node), Hair (Chiang/Huang), Toon, Ashikhmin-Shirley, Ray Portal BSDF, Burley & Random-Walk BSSRDF.
  - Selectable `Spectrum` transport (`srgb`, `xyz3` 3-channel CIE-XYZ importance sampling + dispersion collapse, `hero_4`, `hero_8`, `one`), `Sampler` (`tabulated_sobol` Cycles 5.3 parity default, `sobol_burley`, `pmj02bn`, `independent`), MNEE (`--caustics=mnee`), and Specular Manifold Sampling (`--caustics=sms`, biased or multi-trial unbiased).
  - Direct-light MIS, Russian roulette, sample clamping (`sample_clamp_direct` / `sample_clamp_indirect`), caustic visibility suppression (`caustics_reflective` / `caustics_refractive`), glossy filter (`filter_glossy`), shading/shadow terminator geometry offsets.

### Geometry & Textures

- Static triangle meshes with corner/point/face attributes, explicit tangent/normal spaces, and displaced mesh generation ([`displacement.cpp`](../src/render/world/displacement.cpp)).
- Static ribbon, round cubic and round linear curves with per-strand attributes.
- The USD frontend supports linear, cubic Bezier, B-spline and Catmull-Rom BasisCurves with open and periodic topology. Bezier segments retain the authored handles in the scene and use equivalent cardinal controls at upload. Vertex attributes follow the basis. Varying widths, UVs and normals interpolate between segment boundaries and reuse the first sample at a periodic seam. Widths are diameters, including zero tips. A valid authored orientation selects the ribbon path. Pinned wrap and general rational NURBS remain unsupported.
  The USD frontend can also supply orientation normals for ribbons.
- **Procedural & Image Textures:** Noise, Voronoi F1/Smooth F1/Distance-to-Edge/N-Sphere, Wave, Gradient, Checker, Brick, Magic, Gabor, White Noise, Radial Tiling (`NODE_RADIAL_TILING`), Nishita & Hosek-Wilkie sky nodes, IES profiles, color ramps, RGB/vector/float curves, bump/normal maps, packed/external images (including Cycles missing-image error color vs unassigned socket distinction).

### Passes, Sampling & EXR Output

- Exact **Tabulated Sobol** sequence keyed by full `SampleRange.total` and scene scrambling/seed contract.
- **15 common linear render passes** (46 channels total including Combined alpha) exported as single-part 32-bit float multilayer OpenEXR (`ViewLayer.<pass>.<component>`, `oiio:ColorSpace = lin_rec709_scene`) plus per-pass PFMs.

---

## 2. Specialization & Precision Contracts

1. **Immutable Compile-Time Specialization Only:**
   - Opcode switches, `ClosureUsage` bitmasks, `Stack` capacities, closure pool caps, attribute buffer residency, and shadow-terminator paths specialize strictly from compiled scene/session metadata at host recording time — never from scene names, heuristics, or warmup runs.
2. **Native Fast Math & Hardware Filtering:**
   - Production shaders compile with `enable_fast_math = true`. Nearest, linear, and 4-tap Cycles bicubic textures use hardware texture instructions; normalizations use native `rsqrt`.
   - CPU backends preserve IEEE edge-case predicates (`ISNAN`, `ISINF`, `FMOD`, `exp` overflow selects) by omitting unsafe `nnan`/`ninf` fast-math flags in LLVM.
3. **Explicit Diagnostics Over Silent Fallbacks:**
   - Unimplemented nodes, malformed graphs, missing attributes, or unsupported geometry produce explicit compiler/session diagnostics rather than silently rendering incorrect defaults.

---

## 3. Known Compatibility Gaps & Platform Caveats

- **Unimplemented SVM Opcodes (`5` active opcodes + `2` non-executable markers):**
  - `NODE_RAYCAST`
  - `NODE_AOV_START`, `NODE_AOV_COLOR`, `NODE_AOV_VALUE`
  - `NODE_SCENE_TIME`
  - Non-executable markers: `NODE_NONE`, `NODE_PAD1`
  *(All 104 other opcodes in `src/render/shaders/svm/interpreter.cpp` — including `NODE_OSL_SCRIPT`, `NODE_BEVEL`, `NODE_AMBIENT_OCCLUSION`, and `NODE_RADIAL_TILING` — have AST/device handlers.)*
- **Unadmitted Features:**
  - OpenVDB / `VolumeGridDesc` sparse external volume grids (volumes currently admit procedural/SVM density fields)
  - Deforming / rigid object motion blur and point clouds

---

## 4. Compatibility Verification Policy

1. **External Cycles Oracles:** Node and render acceptance compares against official Blender Cycles outputs or versioned oracle fixtures (such as the Blender 4.5.10 baseline JSONs in `docs/cycles-*-4.5.10.json` and 5.2/5.3 binary/pass captures under `tests/data/`). On Windows (`LuisaCompute next@d260a3eaa`), all `76/76` post-merge core/plugin/spectral/caustics/USD/OSL/CAPI/Blender tests plus all `6/6` previously tracked `fallback`-only volume/portal/background/hair tests pass sequentially across `fallback`, `simd`, `hip`, `vk`, and `dx`.
2. **Pass-Level & Per-Path Differential Testing:** Full scenes are compared across all 15 linear EXR passes via [scene-benchmark.md](scene-benchmark.md); first-divergence path investigations use the 344-AOV per-path tracer in [cycles-path-trace.md](cycles-path-trace.md).
3. **Structural Determinism Within Hardware Precision:** RNG hashes, bounce counters, SVM cursor transitions, visibility masks, and object/primitive identities are checked structurally; floating-point continuous values allow documented fast-math tolerances without sacrificing GPU/CPU speed.
