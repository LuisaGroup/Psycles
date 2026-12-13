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

All backends use the same residency planner. The planner asks Luisa for storage sizes and available local and host memory. The original coarse slots set the local allowance. Multiple pages can share a dynamic TLAS when the backend supplies dynamic size estimates. If that estimate is missing, each dynamic slot holds one actual page. In that case `portable_record_capacity` bounds the resident records and unavailable size estimates are reported as zero.

On Windows x64, `PSYCLES_OOC_HOST_GEOMETRY=1` also enables optional host placement of read-only geometry on HIP and DX. This requires a discrete adapter with a matching DXGI identity, mapped memory support and sufficient local and shared headroom. `PSYCLES_OOC_LOCAL_CURVE_KEYS=1` prioritizes local storage of frequently accessed control points. If the budget cannot be verified, the renderer keeps ordinary mesh paging. Compare `total_charged_blas_bytes` with `resident_blas_bytes` when checking residency. DX charges each imported BLAS at its allocation alignment. `total_unpacked_blas_bytes` still describes the archive contents.

### Static hardware acceleration structures

Use `PSYCLES_OOC_PART_HOST_AS=1` to request full residency on GPU-accessible host memory. The planner sets `AccelOption::storage` at creation and submits the usual `accel.build()` command on HIP, DX and Vulkan. Explicit placement is for build-once triangle TLASes with fixed BLAS addresses and no shader instance-buffer access. Ordinary acceleration structures keep the default storage policy. It groups complete pages, retaining the original 3×4 transforms and mesh references. All backends use the same hit table with full-width placement IDs. The hardware structure count depends on actual driver requirements and can exceed the dynamic slot count. BLAS archive imports remain a separate operation.

The planner checks the local and nonlocal budgets, including the largest temporary build and all hit tables. It verifies the storage reported by each completed build and rechecks available memory on both heaps. Process-wide growth includes driver pools and is logged separately. `PSYCLES_OOC_PART_HOST_LIMIT_MIB` can further limit host storage. An unavailable placement mode, insufficient headroom or a rejected build causes a retry with the dynamic layout before scene publication. Set the host limit to zero to exercise the fallback. For timing runs that must use full residency, set `PSYCLES_OOC_PART_REQUIRE_STATIC=1` to stop before tracing if a fallback would change the test. Check `active_slots == cells`, `loads == cells`, positive `host_as_bytes` and zero evictions before comparing static runs. The requested setting alone does not establish residency.

Use `PSYCLES_OOC_PART_BANK_MASK=1` to combine intersected pages by hardware TLAS before traversal. This requires full residency and at most 32 banks. The original proxy bounds select the structures to visit. Logical page identities remain independent of the physical layout.

## Optional placement experiment

1. Capture a representative render of the same scene with the mapped bank mask and `PSYCLES_OOC_PART_TELEMETRY=1`, `PSYCLES_OOC_PART_PAGE_LIFETIMES=1`, `PSYCLES_OOC_PART_HEAT_OUT=1`. Save the renderer log.
2. Run `python tools/partition_heat.py render.log pages.txt` and disable heat capture and lifetime profiling for timing.
3. With the same mask settings, time the original layout, then `PSYCLES_OOC_PART_HEAT_IN` set to the absolute path of the hint. The second run groups complete pages by proxy queries per placement record. It preserves spatial order among the remaining pages.
4. Keep the same hint and add `PSYCLES_OOC_PART_HOT_LOCAL=1` to try device-local memory for the first bank. The planner uses native AS sizes and half the unused partition allowance. The backend may decline local placement. Unavailable or oversized allocations use host storage. Check actual bytes in `PSYCLES_PART_PLACEMENT_JSON`.

The hint can only change page order. A directory signature, dimensions and counts reject incompatible input. Camera changes can make a valid hint unhelpful. The query counts measure intersections with page proxies, so speedups depend on traversal cost and memory pressure. All placement changes are opt-in.

## Verification

Run `psycles_luisa_frontend_usd_tests` with the backend name. Set `PSYCLES_TEST_PORTABLE_PARTITIONS=1` to include coarse and subpage eviction, off-camera shadow, stable placement and Ptex offset tests on DX and HIP. Vulkan includes these tests by default. For the optional external volume fixture, set `PSYCLES_TEST_MOANA_VDB` to a local copy of the original deep-water VDB. Run `psycles_luisa_ooc_accel_cache_tests --partition-heat-only` for the CPU planning tests.
