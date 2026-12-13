# Large instance sets

The USD renderer can keep authored prototype meshes and page their placements independently. Use
~~~
--include-pi --lossless-pi-partition --no-pi-spatial-batch
--pi-cull-frustum-margin-deg -1 --pi-max-instances-per-pi 0 --pi-nested-bake-max-tris 0
~~~
to disable camera culling, per-instancer caps and nested prototype baking. Keep application-specific geometry, shading, texture and sampling options unchanged when comparing runs. Use separate acceleration archive directories for each backend and device.

The dynamic path supports at most 256 coarse cells. Each ray tracks completed cells and can resume after a miss. A slot count smaller than the number of cells exercises eviction. Set the cell size and count for the input before tuning the number of slots. The cache can exceed its requested mesh working set for required dependencies, so record actual peaks.

## Selecting a device

Run either renderer with `--list-devices hip` or `--list-devices dx` to list the devices visible to that backend without loading a scene. Supply `--backend hip` or `--backend dx` to render. The Blender renderer also accepts its original positional backend name. Use only one form per invocation.

Both renderers accept `--device-index N` for an explicit zero-based choice from the list. A HIP visibility mask changes those indices. With the index omitted, HIP prefers a processor supported by LLVM with a compiled HIPRT traversal wrapper, then a discrete GPU and more memory. Specify `HIPRT_GPU_ARCHS` at configure time if you need to limit the HIP build. Include each deployment processor in that list. DX selects a usable DXR 1.1 adapter with the most dedicated memory when available. Hardware ray tracing requires a compatible driver and backend build.

## Instance subpages

Set a positive `--pi-partition-page-records` to split coarse cells into spatial pages. A page cursor replaces the fixed coarse cell mask. Omitting the option keeps the coarse path.

HIP and DX use one dynamic page per requested `--pi-partition-slots` slot, capped by the coarse cell count. Only the actual records of that page enter its TLAS. `portable_record_capacity` bounds the number of resident placement records. The native TLAS and scratch byte estimates are unavailable and reported as zero. Use measured device peaks for memory comparisons. Vulkan-only host banks, direct updates and bank masks fall back to ordinary dynamic builds on these backends.

On Windows x64, `PSYCLES_OOC_HOST_GEOMETRY=1` also enables optional host placement of read-only geometry on HIP and DX. This requires a discrete adapter with a matching DXGI identity, mapped memory support and sufficient local and shared headroom. `PSYCLES_OOC_LOCAL_CURVE_KEYS=1` prioritizes local storage of frequently accessed control points. If the budget cannot be verified, the renderer keeps ordinary mesh paging. Compare `total_charged_blas_bytes` with `resident_blas_bytes` when checking residency. DX charges each imported BLAS at its allocation alignment. `total_unpacked_blas_bytes` still describes the archive contents.

### Vulkan residency

The Vulkan planner queries native acceleration structure sizes and can fit multiple page ranges into a bank within its coarse byte allowance.

With `PSYCLES_OOC_PART_HOST_AS=1`, the renderer can keep all logical pages in immutable hardware TLASes on a nonlocal heap. It checks the full host footprint, including hit records and build scratch. Unsupported configurations retain the dynamic path. `PSYCLES_OOC_PART_BANK_MASK=1` combines intersected pages by hardware TLAS before traversal. This requires all pages to be resident and at most 32 banks. Logical IDs remain independent of the physical layout.

## Optional placement experiment

1. Capture a representative render of the same scene with the mapped bank mask and `PSYCLES_OOC_PART_TELEMETRY=1`, `PSYCLES_OOC_PART_PAGE_LIFETIMES=1`, `PSYCLES_OOC_PART_HEAT_OUT=1`. Save the renderer log.
2. Run `python tools/partition_heat.py render.log pages.txt` and disable heat capture and lifetime profiling for timing.
3. With the same mask settings, time the original layout, then `PSYCLES_OOC_PART_HEAT_IN` set to the absolute path of the hint. The second run groups complete pages by proxy queries per placement record. It preserves spatial order among the remaining pages.
4. Keep the same hint and add `PSYCLES_OOC_PART_HOT_LOCAL=1` to try device-local memory for the first bank. The planner uses native AS sizes and half the unused partition allowance. The allocation must also fit within a quarter of the reported free local heap. Unavailable or oversized allocations use host storage. Check actual bytes in `PSYCLES_PART_PLACEMENT_JSON`.

The hint can only change page order. A directory signature, dimensions and counts reject incompatible input. Camera changes can make a valid hint unhelpful. The query counts measure intersections with page proxies, so speedups depend on traversal cost and memory pressure. All placement changes are opt-in.

## Verification

Run `psycles_luisa_frontend_usd_tests` with the backend name. Set `PSYCLES_TEST_PORTABLE_PARTITIONS=1` to include coarse and subpage eviction, off-camera shadow, stable placement and Ptex offset tests on DX and HIP. Vulkan includes these tests by default. For the optional external volume fixture, set `PSYCLES_TEST_MOANA_VDB` to a local copy of the original deep-water VDB. Run `psycles_luisa_ooc_accel_cache_tests --partition-heat-only` for the CPU planning tests.
