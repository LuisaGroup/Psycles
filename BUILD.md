# Building & Running Psycles

Psycles builds the pinned `third_party/LuisaCompute` submodule as a CMake subdirectory. Run `git ls-tree HEAD third_party/LuisaCompute` to check the exact revision for your checkout. Alternatively, pass `-DPSYCLES_LUISA_DIR=/path/to/LuisaCompute` or place a `LuisaCompute` checkout/symlink in the repository root when `third_party/LuisaCompute` is absent.

---

## Prerequisites

- **Git** with submodule support
- **CMake 3.26+** and **Ninja** (or another CMake generator)
- **C++20 compiler** (`clang-cl` + `lld-link` / MSVC on Windows; GCC 13+ or Clang on Linux; Xcode Clang on macOS)
- **OpenImageIO & OpenEXR** development packages (for full-float Cycles-compatible multilayer EXR pass output)
- **Python 3** (required for binding/policy/source-size checks and differential tools)

For Blender Cycles comparison/benchmark tools (`tools/run_scene_benchmark.py`, `tools/compare_cycles.py`), install the host Python dependencies:

```bash
python -m pip install -r requirements-validation.txt
```

### Platform Toolchains

- **Windows:**
  - Validated with ROCm 10.1.0 (`clang-cl` / LLVM 24 + HIPRT 3.0), Windows 11 D3D12 SDK (`dxil.dll` / `dxcompiler.dll`), Vulkan API 1.4, Embree 4.4.1, and oneTBB 2023.1.0.
  - Top-level native Windows builds stage SDK dependencies beside the executables.
    CMake reads the configured image and zlib targets, the C API, scene adapters
    and each selected Luisa backend. This includes Ptex for the engine, Embree
    and TBB for the fallback backend, and the schema and shader data used
    by a shared OpenUSD SDK. The import scan uses configured SDK directories.
    No change to the system `PATH` is needed.
  - Run `cmake --build build --config Release --target psycles_windows_runtime`
    to restore missing or damaged DLLs without recompiling. Dependent builds
    run the same check. The source paths are listed in
    `build/psycles-runtime-Release.txt` for that configuration.
  - If vcpkg deploys dependencies, the staging step defaults to off. Set
    `-DPSYCLES_STAGE_IMAGE_DLLS=OFF` to manage the build tree yourself.
    In that mode CTest can supply image library directories for native tests.
    Python extensions still need their dependencies adjacent to the loaded
    library or in explicitly registered DLL directories. Use a fresh build
    directory when switching SDKs or deployment modes to avoid stale files.
- **Linux (Fedora / Arch / Ubuntu 24.04+):**
  - CPU backends (`fallback`, `simd`) require LLVM development headers, Embree 4.x, oneTBB, plus `libx11-dev` and `uuid-dev`:

    ```bash
    # Fedora host build, packaging and Python EXR tests
    sudo dnf install gcc-c++ cmake ninja-build yyjson-devel OpenImageIO-devel \
        OpenColorIO-devel zlib-ng-compat-devel patchelf python3-openimageio \
        python3-pillow python3-numpy

    # Arch Linux
    sudo pacman -S --needed blender python-cattrs python-numpy python-pillow openimageio openexr

    # Ubuntu 24.04 LTS example (LLVM 22 + Embree + X11/UUID)
    sudo apt-get update && sudo apt-get install -y \
      cmake ninja-build wget gnupg lsb-release software-properties-common \
      libembree-dev libx11-dev uuid-dev
    wget https://apt.llvm.org/llvm.sh && chmod +x llvm.sh
    sudo ./llvm.sh 22 && sudo apt-get install -y llvm-22-dev
    ```

- **macOS (Apple Silicon):**
  - Uses Apple Clang + Metal (`PSYCLES_ENABLE_LUISA_METAL=ON`, optional `PSYCLES_ENABLE_LUISA_METAL4=ON`), OpenImageIO, and Embree/LLVM when CPU backends are enabled.

---

## Clone & Configure

```bash
git clone --recurse-submodules https://github.com/LuisaGroup/Psycles.git
cd Psycles
cmake -S . -B build -G Ninja
cmake --build build --parallel 32
```

If cloned without submodules:

```bash
git submodule update --init --recursive
```

To use an external LuisaCompute checkout (or a symlink, e.g. `./LuisaCompute` -> another drive):

```bash
cmake -S . -B build -G Ninja -DPSYCLES_LUISA_DIR=/path/to/LuisaCompute
# Or, with a root ./LuisaCompute symlink and no third_party/LuisaCompute:
cmake -S . -B build -G Ninja
```

### CMake Options

| Option | Default | Purpose |
| --- | --- | --- |
| `PSYCLES_ENABLE_OPENIMAGEIO` | `ON` | Multilayer OpenEXR output support (`ViewLayer.<pass>.<component>`) |
| `PSYCLES_PRECOMPILE_DSL` | `ON` with clang-cl | Share one private Luisa syntax header across renderer object libraries. Host-only targets and standalone header checks stay independent. Set `CMAKE_DISABLE_PRECOMPILE_HEADERS=ON` to disable all PCH use. |
| `PSYCLES_ENABLE_LUISA_FALLBACK` | `ON` | Build LLVM/Embree scalar CPU backend (`fallback`) |
| `PSYCLES_ENABLE_LUISA_SIMD` | `OFF` | Build LLVM/Embree W8 packet-vectorized CPU backend (`simd`) |
| `PSYCLES_ENABLE_LUISA_HIP` | `ON` *(non-Apple)* | Build AMD ROCm HIP/HIPRT backend (`hip`) |
| `PSYCLES_ENABLE_LUISA_VULKAN` | `ON` *(non-Apple)* | Build Vulkan backend (`vk`, defaults to native XIR-to-SPIR-V) |
| `LUISA_COMPUTE_ENABLE_DX` | `ON` on Windows | Build DirectX 12 SM 6.6+ backend (`dx`) |
| `LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV` | `ON` | Use LuisaCompute native XIR-to-SPIR-V instead of DXC for `vk` |
| `PSYCLES_ENABLE_LUISA_METAL` | `ON` on Apple | Build Apple Metal backend |
| `PSYCLES_ENABLE_LUISA_METAL4` | `OFF` | Build Apple Metal 4 AIR backend |
| `PSYCLES_ENABLE_USD` | `ON` | Build the USD reader and, when the imaging SDK provides `hd`, the Hydra delegate |
| `PSYCLES_ENABLE_BLENDER_IMPORT` | `ON` | Build the Blender JSON scene importer and allow the Blender scene CLI and extension bridge |
| `PSYCLES_BUILD_BLENDER_PLUGIN` | `ON` | Build `psycles_blender` C ABI v2 shared library for the Blender extension |
| `PSYCLES_BUILD_TESTS` | `ON` | Build C++ test targets and register CTest gates |
| `PSYCLES_BUILD_APPS` | `ON` | Build the host PBRT inspector and available scene renderers |
| `PSYCLES_LUISA_DIR` | *(empty)* | Explicit path to a LuisaCompute source tree; when empty, CMake checks `third_party/LuisaCompute`, then `./LuisaCompute` |
| `PSYCLES_FETCH_LUISA_NEXT` | `OFF` | Fetch Luisa `next` only when neither `third_party/LuisaCompute` nor `./LuisaCompute` is available |

CMake enforces strict backend postconditions: if an enabled `PSYCLES_ENABLE_LUISA_*` backend target cannot be created by LuisaCompute, configuration fails explicitly rather than silently dropping the backend.

### Common Configure Presets

```bash
# Host scene and compiler targets
cmake -S . -B build-core -G Ninja \
  -DPSYCLES_ENABLE_USD=OFF -DPSYCLES_ENABLE_BLENDER_IMPORT=OFF \
  -DPSYCLES_BUILD_BLENDER_PLUGIN=OFF -DPSYCLES_ENABLE_OPENIMAGEIO=OFF -DPSYCLES_ENABLE_OCIO=OFF
cmake --build build-core --target psycles_scene_link_tests psycles_cycles_svm_compiler_color_tests psycles_path_scheduler_tests
ctest --test-dir build-core -R 'psycles[._](scene_link|cycles_svm_compiler_color|path_scheduler|host_layers|link_graph)$'

# Headless engine and C API with the usual Luisa backend options
cmake -S . -B build-headless -G Ninja -DBUILD_SHARED_LIBS=ON -DPSYCLES_ENABLE_USD=OFF \
  -DPSYCLES_BUILD_BLENDER_PLUGIN=OFF -DPSYCLES_ENABLE_BLENDER_IMPORT=OFF
cmake --build build-headless --target psycles_capi psycles_bridge_cycles_link_tests
ctest --test-dir build-headless -R 'psycles[._](capi_exports|bridge_cycles_link|host_layers|link_graph)$'

# Workstation GPU + CPU SIMD build
cmake -S . -B build -G Ninja -DPSYCLES_ENABLE_LUISA_SIMD=ON

# Vulkan DXC control build (vk-dxc instead of default vk-xir)
cmake -S . -B build-vk-dxc -G Ninja -DLUISA_COMPUTE_ENABLE_VK_XIR_SPIRV=OFF

# Explicit LLVM/Embree prefixes
cmake -S . -B build -G Ninja \
  -DLLVM_DIR=/path/to/llvm/lib/cmake/llvm \
  -Dembree_DIR=/path/to/embree/lib/cmake/embree
```

---

## Build Targets & Module Layout

The Blender JSON importer and Smaray curve settings use a private static yyjson
library. CMake accepts a static `yyjson::yyjson` package from `yyjson_DIR`.
It can also compile `yyjson.c` from the checked-out LuisaCompute dependencies
without configuring a device backend. Set `PSYCLES_YYJSON_SOURCE_DIR` to a
standalone yyjson source tree to select it explicitly, including for
`BUILD_SHARED_LIBS=ON`. A source-only host checkout needs one of these
providers for the complete Smaray test suite. Scene and compiler checks can run
without either.

With CMake 3.26, create an empty `.cmake/api/v1/query/codemodel-v2` file inside the build directory before configure to enable the link graph check. Newer versions request the model automatically.

- `Psycles::scene` provides the scene database and shader graph contracts. `Psycles::compiler` adds shader translation, IR, bytecode and color IO. Neither target requires a renderer or DCC.
- `Psycles::host_core` supplies transforms. `Psycles::io` provides color and image IO. `Psycles::lens_io` links the lens implementation independently of the image libraries.
- `Psycles::bridge_cycles` adapts normalized graphs. `Psycles::bridge_blender_import` reads Blender JSON when enabled. Importers link independently from the engine.
- `Psycles::bridge_usd_import` provides the USD scene loader and delta session. Link `Psycles::bridge_hydra` for `HdPsyclesRenderDelegate` when the imaging SDK is available.
- `Psycles::luisa` groups device translators, shader nodes and scattering functions. Link `Psycles::engine` for rendering and select each required bridge explicitly. See the [module map](docs/module-layout.md) and [extension guide](docs/render-architecture.md#adding-and-testing-a-component).
- `psycles_capi` (`Psycles::bridge_capi`) & `src/bridge/capi/psycles_core.py`: Blender-free C API shared library (`include/psycles/bridge/capi/api.h`, `PSYCLES_CORE_CAPI_VERSION == 1`) with synchronous/asynchronous viewport sessions (`PsyclesCoreEngine`, `PsyclesCoreSceneBuilder`, `PsyclesCoreSession`, `PsyclesCoreViewportTask`) and Python `ctypes` bindings (`DirectMaterialBuilder`).
- `psycles_blender` (`src/bridge/blender/plugin/`) & `src/bridge/blender/addon/psycles/`: in-process C ABI v2 bridge (`PsyclesRenderParams`, `psycles_session_update_camera`) and official Blender 4.2+ / 5.x Render Engine extension (`SceneSync`, Spectrum/Sampler/Caustics UI, Cycles panel reuse, F12/border/multi-pass output, interactive 3D viewport rendering).
- Scene applications in `apps/` share argument handling, film output and memory reporting in `apps/common/`.
  - `psycles_pbrt_inspect` reads PBRT files without loading a renderer.
  - `psycles_render_pbrt_scene` and `psycles_render_sms_scene` render PBRT and Smaray scenes.
  - `psycles_render_blender_scene` and `psycles_render_usd_scene` are enabled by their respective import bridges.

---

## Checking public headers

The [module map](docs/module-layout.md) mirrors the new source paths.
Old forwarding headers have been removed. For example, include
`<psycles/scene/scene.h>`, `<psycles/compiler/svm/compiler.h>`,
`<psycles/bridge/capi/api.h>` and `<psycles/render/schedule/renderer.h>`.
Add each new public header to `cmake/PsyclesHeaders.cmake` in the host or
device set. With `PSYCLES_BUILD_TESTS=ON`, CMake can [verify each header
independently](https://cmake.org/cmake/help/latest/prop_tgt/VERIFY_INTERFACE_HEADER_SETS.html).
These checks are separate from the default build.

```bash
cmake --build build-core --target psycles_host_headers_verify_interface_header_sets
cmake --build build-headless --target psycles_dsl_config_verify_interface_header_sets
```

## Relocatable runtime packages

Use an empty output prefix for each configuration. The bundle target builds
the selected executables, C API and runtime backends. The install component
then resolves their actual imports, including codec dependencies such as zlib.

```bash
cmake --build build --config Release --target psycles_runtime_bundle
cmake --install build --config Release --component PsyclesRuntime --prefix dist/cli
ctest --test-dir build -C Release -R '^psycles\.runtime_package$' --output-on-failure
```

Use `psycles_blender_bundle` and `PsyclesBlenderRuntime` for the in-process
Blender bridge. The ZIP tool below invokes this install step in isolation.
On Unix the runtime components require explicit selection. Windows includes
the CLI component in a normal install. Dependencies are resolved separately
for each package. Missing imports or conflicting providers fail the install.
CUDA packages include the standalone `luisa_nvrtc` compiler beside the
backend. On Linux the Blender extension restores its owner execute bit
after ZIP extraction. A custom runtime directory must supply an executable
compiler.

* Windows uses `dumpbin` and configured SDK directories. Use
  `PSYCLES_RUNTIME_DIRS` for additional redistributable directories.
  `PSYCLES_STAGE_IMAGE_DLLS` controls build-tree convenience copies only.
* Linux uses CMake [runtime dependency inspection](https://cmake.org/cmake/help/latest/command/file.html#handling-runtime-binaries)
  and [patchelf](https://github.com/NixOS/patchelf) on staged files. It keeps
  SONAMEs case-sensitive and resolves private libraries relative to `$ORIGIN`.
  The target machine supplies its system C runtime, display and GPU drivers.
* The macOS packaging path uses `otool`, `install_name_tool` and `codesign`
  to relocate staged Mach-O files. Verify the result with the native package
  tests before distribution. The build tree and SDK files stay untouched.

## Building & Packaging the Blender Extension

1. Build `psycles_blender` and the runtime backends:

   ```bash
   cmake --build build --config Release --target psycles_blender_bundle
   ```

2. Package the add-on with the CMake `PsyclesBlenderRuntime` component from that build. Pass the configured build root to `--build-dir` and use `--config Release` for a multi-configuration generator. The packager checks the archive against a fresh install and loads its native bridge before publishing the ZIP. Use `--install` to install it into Blender's `user_default` extension repository and enable it.

   ```bash
   python tools/package_blender_addon.py \
     --build-dir build \
     --blender /path/to/blender \
     --output psycles.zip \
     --install
   ```

   Or install an already-built archive manually via Blender CLI or **Preferences → Get Extensions → Install from Disk**:

   ```bash
   blender --command extension install-file -r user_default -e psycles.zip
   ```

### Importing hair from USD

Enable the extension before importing the USD file. In Blender's USD import
dialog, enable **Curves**, **Materials** and **Import All Materials**. Blender
5.3 can omit materials referenced only by hair unless it imports all
materials. The extension can then attach the imported materials to empty
native hair slots. An earlier import with empty slots needs a fresh import
or an explicit material assignment.

The USD hook runs during import, independently of the active render engine.
It uses the importer's ID map and leaves existing slots, missing materials,
subsets and ambiguous bindings alone. Rendering a saved blend file does
not need the original USD stage.

### Runtime settings

- **Shader cache location:** Inside Blender, Psycles stores compiled Luisa caches in Blender's writable user config directory (`user_resource('CONFIG', 'psycles_cache')`), configurable in **Edit → Preferences → Add-ons → Psycles**.
- **Runtime override / dev workflow:** Without bundling `bin/`, `PSYCLES_BLENDER_LIB_DIR` or the add-on's **Runtime Library Directory** preference can point directly to `build/bin`.
- **Headless / E2E plugin test suite:** `blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_plugin.py -- --suite all --out-dir /tmp/psycles_test --bmw27 /path/to/bmw27_gpu.blend` (plus C++ CTest target `psycles.blender_capi`).

---

## Render CLIs

### Blender Export Package Renderer

```bash
./build/bin/psycles_render_blender_scene /path/to/export-package output.ppm \
    --backend vk --width 1920 --height 1080 --spp 256
```

The two paths select an exported Blender scene (`scene.json` and `geometry.bin`)
and the output stem. The renderer writes a preview, linear per-pass PFMs and,
with OpenImageIO, a multilayer EXR. All remaining arguments are named.

- `--backend` selects `cuda`, `hip`, `dx`, `vk`, `metal`, `metal4`, `fallback` (default) or `simd`.
- `--width`, `--height` and `--spp` override scene values. The total `--spp`
  fixes the sample sequence even when `--sample-first` and `--sample-count`
  request only part of it. `--progressive-chunk` limits samples per host submission.
  The scheduler still controls device tiling.
- `--path-trace FILE` records `--trace-x`, `--trace-y` and `--trace-sample`.
  Coordinates default to the center pixel and the sample defaults to the first
  in the requested range. `--sample-chunks FILE` uses the same pixel with
  `--probe-chunk-size N` and `--probe-full-frame 0|1`.
- `--surface-closure-count-histogram FILE` writes closure counts.
- `--scheduler` selects `megakernel` (default), `megakernel-per-sample`, `wavefront`,
  `wavefront-graph`, `wavefront-staged` or `persistent`. The default
  `--wavefront-execution-block-size` is 32. Use a multiple of 32 up to 1024.
  Run `--help` for capacity, sorting and worker options.
- **Spectrum:** `--spectrum=srgb|xyz3|hero_4|hero_8|one|<custom>`
- **Sampler:** `--sampler=tabulated_sobol|sobol_burley|pmj02bn|independent|<custom>`
- **Integrator:** `--integrator=path|direct_lighting|debug_albedo|debug_normal|debug_ao|sppm|bdpt|pssmlt|mmlt|veach_mlt|gdpt|restir_pt|nrc|<custom>`, `--ao-samples=<n>`
- **Caustics:** `--caustics=none|mnee|sms`, `--sms-unbiased` / `--sms-biased`, `--sms-max-trials=<n>`

Note that `psycles_render_blender_scene` aggregates `integration_seconds`, `pass_output_seconds`, and `render_call_seconds` across progressive chunks when `--progressive-chunk` is positive. When running `vk`, `psycles_render_blender_scene` enforces `LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1` unless already set in the environment. On multi-GPU AMD systems (APU iGPU + discrete Radeon GPU), set `HIP_VISIBLE_DEVICES=1` before running `hip`.

### OIDN 3 spatial denoising

This opt-in pass runs the OIDN 3.0.0-alpha viewport spatial model in LuisaCompute.
It needs the [pinned spatial weights](https://github.com/RenderKit/oidn-weights/blob/8dbb37d77409ddc85afe581898600b2d6e175358/rtvsd_col_alb_nrm_i8.tza)
once per session. The weights stay outside the source tree. There is no OIDN
runtime dependency. Download the binary Git LFS object and check its SHA-256.

```bash
model="$HOME/rtvsd_col_alb_nrm_i8.tza"
curl --fail --location --output "$model" \
    https://media.githubusercontent.com/media/RenderKit/oidn-weights/8dbb37d77409ddc85afe581898600b2d6e175358/rtvsd_col_alb_nrm_i8.tza
echo "a0dc560f45f87058b53ec29e93d1a2ea6a36c150a1402788f332817a80ce0e4e  $model" | sha256sum --check
./build/bin/psycles_render_blender_scene /path/to/export-package output.ppm \
    --backend cuda --width 1920 --height 1080 --spp 4 --oidn3-weights "$model" \
    --oidn3-stripe-rows 192
```

The preview uses the filtered image. The renderer writes `output-denoised.pfm`
and, with OpenImageIO, `ViewLayer.Denoised.RGBA` alongside the original passes.
Blender users can set `PSYCLES_VIEWPORT_OIDN3_WEIGHTS` to the absolute model
path before starting Blender. This affects the interactive viewport only.
Final-frame denoising settings are unchanged.

The filter streams full-width stripes within one film window. Set
`--oidn3-stripe-rows`, `PSYCLES_VIEWPORT_OIDN3_STRIPE_ROWS` in Blender, or
`EngineConfig::oidn3_stripe_rows` to a positive multiple of 32. The default
is 192. At 1920×1080 the filter requests 54.55 MiB with 192 rows and
20.11 MiB with 32 rows, excluding film inputs and driver allocations.
Smaller stripes reduce memory use and increase submission overhead. A value
at least as large as the padded height processes the window in one stripe.
The model uses one global exposure, retains neighboring rows at every scale,
and delivers each pixel once. The host receives the same full RGBA window.

On GPUs with Luisa's pinned-memory extension the session keeps a host-visible
float32 RGBA frame (31.64 MiB at 1080p). A separate copy stream transfers
completed chunks while inference continues. The two transfer slots share
the existing 8 MiB film staging buffer. The driver and backend can allocate
additional memory for streams and events. CPU sessions and devices without
usable pinned memory use synchronous downloads. Only the denoised pass
uses this transfer path.

For C++ callers, set `EngineConfig::oidn3_weights` and request the four-channel
`PassKind::denoised` when compiling the scene and creating the session. The
filter uses linear Combined, albedo and signed normals, preserving Combined
alpha. It runs once per output update without temporal history. Path, direct
lighting, SPPM and NRC provide guides. Each crop is filtered independently.
Use one film window with no light group on the denoised pass. Each dimension
is limited to 65,535 pixels and the padded window to 16,776,960 pixels
(multiples of 32, minimum width 64).

To include the model regression, configure with
`-DPSYCLES_OIDN3_TEST_WEIGHTS="$model"`, build `psycles_luisa_oidn3_tests`
and run `ctest --test-dir build -j1 -R luisa_oidn3 --output-on-failure`.
The convolution test also runs without weights. For an isolated benchmark,
use three consecutive row-major float32 planes of four components each,
in the order Combined RGBA, albedo RGB0 and normal XYZ0. Choose a new output
file for the resulting float32 RGBA. Optional arguments after the repeat
count select stripe height and readback mode. Use `pageable` for synchronous
host downloads, `pinned` for a mapped host frame on the compute stream or
`overlap` (default) for double buffering with a separate copy stream.
Check `readback_mode` for the actual path. All modes reserve the same
film staging capacity. Timings include stream synchronization and exclude
setup, transfers and three warm-up iterations. The separate
`readback_included_ms` and `readback_p95_ms` include the transfer until the
whole frame is CPU-readable. The test checks the first and last downloaded
frames against a synchronous reference.

```bash
./build/bin/psycles_luisa_oidn3_tests cuda "$model" 1920 1080 input.f32 cuda.f32 51 192 overlap
./build/bin/psycles_luisa_oidn3_tests vk "$model" 1920 1080 input.f32 vk.f32 51 192 overlap
```

### Shader Cache Behavior

LuisaCompute stores compiled kernel objects in the runtime `.cache` directory,
typically `build/bin/.cache`. Kernel keys include structure, argument ABI,
backend target, native includes and compiler options. A new range of samples,
seed, camera transform or resource binding can reuse a compatible program.

A re-import can change the shader graph. For example, the [PBRT importer](src/bridge/pbrt/material.cpp)
sets the bump stencil scale to `max(0.125, 1 / sqrt(spp))`. Changing the
total from 64 to 1 on a scene with displacement changes the two scale nodes.
A separate 1 spp preview can therefore need its own shaders. Measure the
first completed batch at the original settings as well as the preview.

- Start with separate empty runtime directories for a cold comparison.
  Repeat each command in its own directory to measure persistent cache hits.
  `PSYCLES_DISABLE_SHADER_CACHE=1` disables shader caching for that run.
- Separate `vk-xir` and `vk-dxc` artifacts. Keep a record of the Luisa
  revision and options, shader files and pipeline cache seed size.
- Track [USD document reuse](docs/render-architecture.md#material-reloads-and-cache-lifetime),
  scene residency and shader compilation separately.

---

## Testing & Verification Gates

```bash
# Run full CTest suite
ctest --test-dir build --output-on-failure -j16

# CPU-only CTest (exclude GPU targets on headless hosts)
ctest --test-dir build --output-on-failure -j16 -E "_(hip|dx|vk|metal|metal4)$"

# Repository policy & structure checks
python tools/check_source_size.py
python tests/test_luisa_shader_performance_policy.py
python -m unittest discover -s tests -p "test_cycles_binding_oracle.py"
```

When validating Vulkan's native XIR-to-SPIR-V path explicitly:

```bash
LUISA_VULKAN_USE_XIR=1 \
LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1 \
LUISA_VULKAN_DISABLE_DXC=1 \
ctest --test-dir build --output-on-failure --parallel 1 -R '<vulkan-test-regex>'
```

Keep GPU CTest runs sequential (`-j1`) on a single GPU to avoid device-queue contention. All six previously failing `fallback`-only volume/portal/background/hair tests (`luisa_homogeneous_volume_fallback`, `luisa_volume_triangle_fallback`, `luisa_volume_environment_fallback`, `luisa_background_sampling_fallback`, `luisa_cycles_ray_portal_render_fallback`, and `luisa_cycles_svm_hair_scattering_fallback`) pass (`6/6`), and post-merge (`LuisaCompute next@d260a3eaa`, `972` registered CTests) core/plugin/spectral/caustics/USD/CAPI/Blender suites (`76/76`) and policy/binding oracle scripts pass cleanly across `fallback`, `simd`, `hip`, `vk`, and `dx`. *(Note: `tools/check_source_size.py` flags 6 pre-existing legacy files over 2,000 lines after `DEBT_BUDGETS` was cleared.)*

---

## Troubleshooting

- **`LuisaCompute submodule is not initialized`:** Run `git submodule update --init --recursive`.
- **HIP selects integrated APU graphics instead of discrete Radeon GPU:** Export `HIP_VISIBLE_DEVICES=1`.
- **LLVM / Embree / OpenImageIO not found:** Pass `-DLLVM_DIR=...`, `-Dembree_DIR=...`, or `-DOpenImageIO_DIR=...` explicitly.
- **Linux fallback fails with missing `X11/Xlib.h`:** Install `libx11-dev` (required by Luisa's fallback/swapchain support module even when GUI is disabled).
- **Deleted or moved CMake source files leave stale `.obj` link errors on Windows Ninja:** Clean `CMakeFiles/psycles*.dir` and `bin/psycles_*` artifacts, then reconfigure and rebuild.
