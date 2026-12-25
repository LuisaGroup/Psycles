# Automatic VT budget measurements

[VT performance summary](using-psycles.md#measured-vt-performance) · [Allocation algorithm and overrides](partition-residency.md#global-vt-admission)

## Experiment

One Radeon RX 9070 XT (16 GiB), Windows x64, Vulkan with XIR, Release build, staged wavefront execution. The benchmark used development build `b680cbf2339512cd77c6e035bd0273030a2fc45d` and LuisaCompute `ddb39f3c6e985d9b32024c6b3f6d67ade68c1ce2`. The [published VT change](https://github.com/LuisaGroup/Psycles/commit/7169bd4972f6a4f46fdc4882f3b409db0a309a57) has the same Git patch ID. All rows for a scene use one executable and identical full-frame camera, geometry and shading settings. The separate PBRT light change, film tiling and gallery renders are outside this measurement.

The original [pbrt-v4-scenes tree](https://github.com/mmp/pbrt-v4-scenes/tree/30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572) supplies the data. Use a private copy of the dataset. For each test, keep a sibling entry beside the source so all relative paths resolve. Change only the sampler name to `independent` and the two film dimensions to those in the table, leaving commented declarations alone. The CLI supplies 64 spp. The camera, lights and geometry are identical across arms. Depth includes direct lighting.

| Entry in the scene tree | Film | Depth | Fixed caps in MiB | Additional option |
| --- | --- | ---: | --- | --- |
| [bistro/bistro_cafe.pbrt](https://github.com/mmp/pbrt-v4-scenes/blob/30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572/bistro/bistro_cafe.pbrt) | 2048 × 1152 | 5 | 1024, 4096 | |
| [watercolor/camera-1.pbrt](https://github.com/mmp/pbrt-v4-scenes/blob/30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572/watercolor/camera-1.pbrt) | 2048 × 1536 | 15 | 1024, 2688 | `--gbuffer` |
| [bmw-m6/bmw-m6.pbrt](https://github.com/mmp/pbrt-v4-scenes/blob/30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572/bmw-m6/bmw-m6.pbrt) | 2048 × 1463 | 8 | 1024 | |

## Reproduction

In a new PowerShell process with the Vulkan runtime on PATH, remove inherited `PSYCLES_*` and `LUISA_*` overrides. Build `psycles_render_pbrt_scene` with Vulkan and OpenImageIO. The following run assumes the adapter is device zero. Use a fresh output directory for each run, including separate disk archives. Repeat with `auto` and the specified caps.

```powershell
$exe = (Resolve-Path ./build/bin/psycles_render_pbrt_scene.exe).Path
$scene = (Resolve-Path ./pbrt-v4-scenes/bistro/bistro_cafe-independent.pbrt).Path
$w = 2048
$h = 1152
$cap = 'auto'
$out = (New-Item -ItemType Directory -Path "./bistro-$cap-run1").FullName
$env:LUISA_VULKAN_USE_XIR = '1'
$env:LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV = '1'
$env:LUISA_VULKAN_DISABLE_DXC = '1'
$env:PSYCLES_SAMPLE_AUDIT = '1'
$env:PSYCLES_SPECTRUM_AUDIT = '1'
$env:PSYCLES_VOLUME_SHADOW_AUDIT = '1'
$env:PSYCLES_PRINT_RENDER_UTILIZATION = '1'
$env:PSYCLES_VT_CACHE = '1'
$env:PSYCLES_VT_STATS = '1'
$env:PSYCLES_VT_HOST_CACHE_MB = '4096'
$env:PSYCLES_VT_COMPRESSION = 'off'
$env:PSYCLES_VT_PREPACK_DIR = Join-Path $out 'vt'
$env:PSYCLES_OOC_ACCEL = '1'
$env:PSYCLES_OOC_ACCEL_STORAGE = 'disk'
$env:PSYCLES_OOC_ACCEL_DIR = Join-Path $out 'blas'
$env:PSYCLES_OOC_ACCEL_BUILD_BATCH = '2'
$env:PSYCLES_OOC_ACCEL_STATS = '1'
$env:PSYCLES_OOC_HOST_GEOMETRY = '1'
$env:PSYCLES_OOC_LOCAL_GEOMETRY_LIMIT_MIB = '256'
$env:PSYCLES_VRAM_TRACE = '1'
$clock = [Diagnostics.Stopwatch]::StartNew()
& $exe $scene --backend vk --device-index 0 --scheduler wavefront-staged `
  --spectrum hero_4 --width $w --height $h --spp 64 --seed 17 `
  --vt-mib $cap --ooc-mib 4096 --exr "$out/linear.exr" `
  --png "$out/preview.png" --report "$out/report.json" `
  --pixelbounds "0,$w,0,$h" --frame-capacity 262144 --adaptive-capacity `
  > "$out/run.log" 2>&1
$clock.Stop()
if ($LASTEXITCODE -ne 0) { throw 'render failed' }
$clock.Elapsed.TotalSeconds
Get-Content -Raw "$out/report.json" | ConvertFrom-Json |
  Select-Object complete, finite, min_spp, max_spp, compile_s, render_s
```

All three tests use the Hero4 spectral estimator, Independent sampling, seed 17 and Gaussian filtering with the PBRT frontend’s default single-scattering GGX. Leave `--multi-ggx` off. The acceleration cache has a fixed 4 GiB budget. For Watercolor, append `--gbuffer` before the output redirection.

## Results

The first pass starts with the 1 GiB cap. The second pass reverses the order. Rows below are in execution order within each scene. The second pass also records when the whole PNG became readable.

| Scene and pass | VT cap (MiB) | Load (s) | Compile (s) | Sample (s) | Readable PNG (s) | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bistro 1 | 1024 | 4.484 | 69.631 | 89.492 | — | 164.683 |
| Bistro 1 | auto | 0.991 | 4.622 | 12.579 | — | 19.232 |
| Bistro 1 | 4096 | 0.998 | 4.385 | 12.598 | — | 19.034 |
| Bistro 2 | 4096 | 1.467 | 61.800 | 13.192 | 77.277 | 77.559 |
| Bistro 2 | auto | 1.015 | 4.462 | 12.600 | 18.836 | 19.112 |
| Bistro 2 | 1024 | 1.006 | 4.620 | 88.593 | 94.973 | 95.181 |
| Watercolor 1 | 1024 | 14.996 | 50.278 | 33.015 | — | 100.302 |
| Watercolor 1 | auto | 15.089 | 12.567 | 12.565 | — | 42.149 |
| Watercolor 1 | 2688 | 15.126 | 12.371 | 13.415 | — | 42.838 |
| Watercolor 2 | 2688 | 14.992 | 46.034 | 12.689 | 75.433 | 75.838 |
| Watercolor 2 | auto | 15.068 | 14.729 | 13.042 | 44.473 | 44.795 |
| Watercolor 2 | 1024 | 15.017 | 15.770 | 33.119 | 65.618 | 65.945 |
| BMW M6 1 | 1024 | 0.930 | 20.823 | 2.404 | — | 24.947 |
| BMW M6 1 | auto | 0.172 | 0.978 | 2.254 | — | 4.235 |
| BMW M6 2 | auto | 0.177 | 0.917 | 2.276 | 3.959 | 4.162 |
| BMW M6 2 | 1024 | 0.178 | 0.964 | 2.277 | 4.012 | 4.146 |

| Scene and pass | VT cap (MiB) | Atlas (MiB) | Device VT (MiB) | Process VRAM (MiB) | Board (MiB) | RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bistro 1 | 1024 | 1024.0 | 1027.5 | 2815 | 6653 | 5793 |
| Bistro 1 | auto | 4332.0 | 4336.3 | 6303 | 10089 | 5155 |
| Bistro 1 | 4096 | 4096.0 | 4100.2 | 6003 | 9732 | 5157 |
| Bistro 2 | 4096 | 4096.0 | 4100.2 | 6005 | 9970 | 5231 |
| Bistro 2 | auto | 4332.0 | 4336.3 | 6303 | 10267 | 5129 |
| Bistro 2 | 1024 | 1024.0 | 1027.5 | 2815 | 6765 | 5125 |
| Watercolor 1 | 1024 | 1024.0 | 1025.9 | 8187 | 11871 | 14094 |
| Watercolor 1 | auto | 2602.0 | 2604.3 | 8641 | 12349 | 13782 |
| Watercolor 1 | 2688 | 2602.0 | 2604.3 | 9891 | 13578 | 13781 |
| Watercolor 2 | 2688 | 2602.0 | 2604.3 | 9891 | 13739 | 13839 |
| Watercolor 2 | auto | 2602.0 | 2604.3 | 8644 | 12477 | 13774 |
| Watercolor 2 | 1024 | 1024.0 | 1025.9 | 8444 | 12271 | 13773 |
| BMW M6 1 | 1024 | 80.0 | 80.0 | 1579 | 5273 | 822 |
| BMW M6 1 | auto | 80.0 | 80.0 | 1643 | 5328 | 571 |
| BMW M6 2 | auto | 80.0 | 80.0 | 1643 | 5468 | 560 |
| BMW M6 2 | 1024 | 80.0 | 80.0 | 1579 | 5453 | 560 |

| Scene and pass | VT cap (MiB) | Unique pages | Reloads | Evictions | Upload (GiB) | RMSE vs auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bistro 1 | 1024 | 197,741 | 32,070,270 | 32,203,591 | 492.386 | 1.49e-09 |
| Bistro 1 | auto | 197,741 | 0 | 0 | 3.032 | — |
| Bistro 1 | 4096 | 197,741 | 0 | 0 | 3.032 | 4.54e-10 |
| Bistro 2 | 4096 | 197,741 | 0 | 0 | 3.032 | 4.81e-10 |
| Bistro 2 | auto | 197,741 | 0 | 0 | 3.032 | — |
| Bistro 2 | 1024 | 197,741 | 32,070,270 | 32,203,591 | 492.386 | 1.47e-09 |
| Watercolor 1 | 1024 | 114,027 | 5,271,258 | 5,335,422 | 82.399 | 1.85e-07 |
| Watercolor 1 | auto | 113,729 | 0 | 0 | 1.961 | — |
| Watercolor 1 | 2688 | 113,729 | 0 | 0 | 1.961 | 1.79e-07 |
| Watercolor 2 | 2688 | 113,729 | 0 | 0 | 1.961 | 1.75e-07 |
| Watercolor 2 | auto | 113,729 | 0 | 0 | 1.961 | — |
| Watercolor 2 | 1024 | 114,027 | 5,271,258 | 5,335,422 | 82.399 | 1.84e-07 |
| BMW M6 1 | 1024 | 1,225 | 0 | 0 | 0.075 | 8.15e-08 |
| BMW M6 1 | auto | 1,225 | 0 | 0 | 0.075 | — |
| BMW M6 2 | auto | 1,225 | 0 | 0 | 0.075 | — |
| BMW M6 2 | 1024 | 1,225 | 0 | 0 | 0.075 | 5.92e-08 |

## How to read the results

* **Sampling** is `render_s`, including VT service and waits during rendering. **Wall** is process launch through exit, including input, setup, compilation, rendering and files. A new process can reuse the file system and driver cache. Compilation time can dominate the first run in either order. Compare the sampling columns directly and inspect compilation before attributing any wall-time change to VT.
* **Readable PNG** is elapsed time to the first observation of the PNG signature and final IEND chunk. The CLI emits a completed image at the end. This measure includes rendering and writing and is distinct from the first sample in the log.
* **Atlas** is the physical allocation reported by VT. The budget is a ceiling. The allocation may be lower because of pool layout and finite texture demand. The device VT total includes auxiliary allocations. Process and board figures are independently sampled peaks. System activity affects board totals, and very short peaks can be missed.
* Reloads count total page loads minus distinct pages in each pool. An eviction need not cause a reload. An adequate fixed cap can match automatic performance. Reducing the reserved bytes on a small scene does not imply greater throughput.
* RMSE compares linear Combined RGB in matched fixed and automatic runs, using all pixels and channels. Independent acceleration builds, path ordering and accumulation can introduce floating-point differences. Bit-identical output across devices is not a requirement of this test.

The planner uses the declared page layout and current memory pressure when it chooses the budget. It does not train on the measured page counts or resize a live atlas. These results cover one graphics card and a finite set of views.

## Integration check

The same 64 spp protocol was repeated after integrating film tiling and the compound camera. All four runs used one executable (SHA-256 `3d01c8e5bd282c0d969d225b33ba6987cb6218f47c40e729b81ccee3cc39667e`). Each pixel received all 64 samples. Both generous fixed caps and automatic budgets avoided every page eviction and reload.

| Scene | Budget (MiB) | Compile (s) | Sampling (s) | Wall (s) | Peak local (MiB) | RGB RMSE vs. fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bistro | auto 4332 | 71.549 | 13.243 | 91.381 | 6228 | 4.53e-10 |
| Bistro | fixed 4096 | 4.563 | 12.803 | 19.471 | 5928 | — |
| Watercolor | fixed 2688 | 80.094 | 13.395 | 115.823 | 10598 | — |
| Watercolor | auto 2602 | 16.373 | 12.731 | 46.427 | 8556 | 1.79e-07 |

The table follows execution order. The first invocation for each scene incurred a larger compilation cost. Use these runs to check image agreement and page residency. The repeated runs above are the basis for the performance comparison.
