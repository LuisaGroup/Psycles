# Large instance sets

The USD renderer can keep authored prototype meshes and page their placements independently. Use
~~~
--include-pi --lossless-pi-partition --no-pi-spatial-batch
--pi-cull-frustum-margin-deg -1 --pi-max-instances-per-pi 0 --pi-nested-bake-max-tris 0
~~~
to disable camera culling, per-instancer caps and nested prototype baking. Keep application-specific geometry, shading, texture and sampling options unchanged when comparing runs. Use separate acceleration archive directories for each backend and device.

The dynamic path supports at most 256 coarse cells. Each ray tracks completed cells and can resume after a miss. A slot count smaller than the number of cells exercises eviction. Set the cell size and count for the input before tuning the number of slots. The cache can exceed its requested mesh working set for required dependencies, so record actual peaks.

## Vulkan subpages

Set a positive `--pi-partition-page-records` to split coarse cells into spatial pages. This option requires Vulkan geometry size queries. A page cursor replaces the fixed coarse cell mask. Other backends use the coarse path with the option omitted.

With `PSYCLES_OOC_PART_HOST_AS=1`, the renderer can keep all logical pages in immutable hardware TLASes on a nonlocal heap. It checks the full host footprint, including hit records and build scratch. Unsupported configurations retain the dynamic path. `PSYCLES_OOC_PART_BANK_MASK=1` combines intersected pages by hardware TLAS before traversal. This requires all pages to be resident and at most 32 banks. Logical IDs remain independent of the physical layout.

## Optional placement experiment

1. Capture a representative render of the same scene with the mapped bank mask and `PSYCLES_OOC_PART_TELEMETRY=1`, `PSYCLES_OOC_PART_PAGE_LIFETIMES=1`, `PSYCLES_OOC_PART_HEAT_OUT=1`. Save the renderer log.
2. Run `python tools/partition_heat.py render.log pages.txt` and disable heat capture and lifetime profiling for timing.
3. With the same mask settings, time the original layout, then `PSYCLES_OOC_PART_HEAT_IN` set to the absolute path of the hint. The second run groups complete pages by proxy queries per placement record. It preserves spatial order among the remaining pages.
4. Keep the same hint and add `PSYCLES_OOC_PART_HOT_LOCAL=1` to try device-local memory for the first bank. The planner uses native AS sizes and half the unused partition allowance. The allocation must also fit within a quarter of the reported free local heap. Unavailable or oversized allocations use host storage. Check actual bytes in `PSYCLES_PART_PLACEMENT_JSON`.

The hint can only change page order. A directory signature, dimensions and counts reject incompatible input. Camera changes can make a valid hint unhelpful. The query counts measure intersections with page proxies, so speedups depend on traversal cost and memory pressure. All placement changes are opt-in.

## Verification

Run `psycles_luisa_frontend_usd_tests` with the backend name. Set `PSYCLES_TEST_PORTABLE_PARTITIONS=1` to include the coarse partition, off-camera shadow and Ptex offset tests on DX and HIP. Vulkan includes these tests and subpage eviction. For the optional external volume fixture, set `PSYCLES_TEST_MOANA_VDB` to a local copy of the original deep-water VDB. Run `psycles_luisa_ooc_accel_cache_tests --partition-heat-only` for the CPU planning tests.
