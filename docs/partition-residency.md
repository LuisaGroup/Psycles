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

The Blender add-on chooses from the plugins discovered in the configured runtime directory. Automatic selection prefers GPU plugins, then vector and scalar CPU plugins, then unclassified plugins. Ties use alphabetical order. A manual choice takes precedence. After device creation, scheduler and shader policies use the device's reported execution model, vector width and capabilities. `PSYCLES_ENABLE_DRIVER_OPTIMIZATION` selects driver pipeline optimization on devices supporting that option.

For a diagnostic material override, pass both `--debug-material-match <substring>` and `--debug-material-color <r,g,b>`. The match is explicit and applies to prim or material paths. The old `--debug-foliage-color` spelling also requires a match. Normal USD loads derive material overrides from the bound network, and select cameras and lights by schema and authored visibility.

## Film allocation

With `PSYCLES_OPTIONAL_LIGHT_PASSES=1`, the staged wavefront scheduler sizes film storage for the requested passes. A request limited to Combined, sample count, normals, albedo, object ID or depth can omit the full light buffers. With depth but no geometric normal or object ID, each pixel needs one scalar for Z. Explicit light passes and empty pass lists retain full light storage. Other schedulers keep their original film layout. The residency planner uses the same film sizing as the allocator.

## Geometry storage

The instance and BLAS caches have separate budgets from the immutable shading tables. A byte threshold first selects the arrays to map. When the remaining local heap cannot hold the tables and no threshold fits the host budget, the planner searches combinations of whole arrays. The upload retains that choice per table, including equal-sized arrays. A zero threshold with a nonzero `mapped_tables` mask identifies this case.

The following switches select experimental, lossless layouts. Leave them unset for direct access. Compare memory and timing at the same settings. Compressed tables may take longer to build and read. Host-mapped bytes and device-local bytes have different costs.

| Switch | Scope | Representation |
|---|---|---|
| `PSYCLES_TRIANGLE_PACKING=1` | SVM triangle indices and shader IDs | Pairs of 16-bit offsets with a per-block base or extra high halves, plus shared shader IDs where possible. Keeps the original layout unless the pair of tables shrinks by at least 25%. |
| `PSYCLES_SVM_ATTRIBUTE_PACKING=1` | SVM float, float2 and float3 attributes | Sign masks or local dictionaries. Each array is evaluated independently. |
| `PSYCLES_INDEXED_QUAD_PACKING=1` | Refined quad indices | Shared centers and spoke indices for matching groups of four child quads. General blocks retain four indices per face. |
| `PSYCLES_INDEXED_QUAD_PACKING=bounds` | Refined leaf bounds | Six coordinate words per leaf. The block descriptor supplies the optional link to the original faces. Use `all` for both indices and bounds. |
| `PSYCLES_INDEXED_QUAD_PACKING=delta` | Refined leaf bounds | Encode the original coordinate bits relative to a shared block base. `all-delta` includes index packing. |
| `PSYCLES_INDEXED_QUAD_PACKING=auto` | Refined leaf bounds | Choose the smaller of the two packed representations per logical page. `all-auto` includes index packing. |
| `PSYCLES_INDEXED_FRAME_PACKING=1` | Refined tangents and owner IDs | One prototype ID per aligned group of 64 vertices. |
| `PSYCLES_INDEXED_FRAME_PACKING=split` | Refined tangents and owner IDs | Try 64, 80 or 96 bits per tangent. Keep the whole XYZ page if the extra headers and overflow records erase the savings. |
| `PSYCLES_INDEXED_VERTEX_PACKING=split` | Refined positions and UVs | Same position layout as `1`, plus a 48-bit UV option between the 32-bit and 64-bit cases. |
| `PSYCLES_INDEXED_VERTEX_PACKING=1` | Refined positions and UVs | Reversible bit packing with full-precision overflow records. Use `position` or `uv` to test a single field. |

The indexed layout stores the refined positions and packed normals in one 16-byte array, tangents and owner IDs in another, and UVs in a separate 8-byte stream. Direct indices use 16 bytes per quad. A block holds up to 64 quads in eight leaves. Spatial reordering preserves the original triangle identities. Packing operates on these buffers after refinement. It keeps subdivision levels, shader bindings and UV seams intact. The optional index directory uses 8 additional local bytes per block. Check the packing logs and `Cycles geometry placement` together when budgeting memory.

A direct leaf stores its padded bounds in two 16-byte words. The `bounds` layout takes 192 bytes for eight leaves. The `delta` layout uses a 16-byte header and 128 bytes of endpoint pairs for those same leaves. When a block requires more bits, its third coordinates consume another 64 bytes. All coordinates round-trip bit for bit. The `auto` layout compares the actual encoded sizes, including the overflow stream and the partially filled last page. It chooses `bounds` on ties. A page covers up to 64 MiB of raw data. A 32-bit mask covers the full virtual address space. Only a field containing both formats needs a format check in the generated shader.

For UVs and tangents the `split` options keep intermediate high bits in groups of eight 16-bit integers. The bit counts above describe the payload per vertex. Each group of 64 vertices also needs one 16-byte header. A tangent group has a separate 16-byte owner record. Use the logged byte totals for comparisons, including the padding at the start of the overflow stream. Generated coordinate lookups can retrieve the owner without decoding a tangent. The fast position reader does no extra work for these options.

Run `tests/test_smaray_indexed_packing.py` with the Smaray renderer to compare a subdivided strip, UV seam, primary depth and lighting passes. `cycles_svm_geometry_runtime` checks the raw words and spatial links on device. For numerical comparisons, pass `--no-fast-math` to `psycles_render_sms_scene` in both runs. The default enables shader fast math. Compiler changes to reassociation and contraction can affect reflected and transmitted paths even with identical decoded data.

## Global VT admission

Enable VT on a supported wavefront scheduler. In the C++ API leave
`virtual_texture_cache.gpu_cache_budget_bytes` at zero to negotiate, or
supply an explicit byte count. VT itself remains opt-in. A fixed budget
covers padded atlas rows and per-slot decode ranges. Other device tables,
transfer buffers and the decoded host cache are accounted separately.
The cache still needs enough slots for a simultaneous sample in every
active format. A smaller fixed value produces a warning.

| Entry | Enable with automatic budget | Fixed example |
| --- | --- | --- |
| PBRT and Smaray | `--vt-mib auto` | `--vt-mib 1024` |
| USD | `--vt-budget-mb auto` | `--vt-budget-mb 1024` |
| Blender | `--virtual-texture-cache` | `--virtual-texture-cache --vt-cache-mb 1024` |

The CLI applies environment overrides after argument parsing. With only
`PSYCLES_VT_CACHE=1`, a previously unspecified budget stays automatic.
Both VT and OOC accept a device budget in bytes or MiB. A positive byte
count takes precedence over MiB. Zero, invalid input and overflow leave
the next valid setting or the API budget in effect. Host budgets accept
zero so a cache can be explicitly disabled.

| Setting | Environment |
| --- | --- |
| VT device budget | `PSYCLES_VT_CACHE_BYTES` or `PSYCLES_VT_CACHE_MB` |
| OOC device budget | `PSYCLES_OOC_ACCEL_BUDGET_BYTES` or `PSYCLES_OOC_ACCEL_BUDGET_MB` |
| Host budgets in MiB | `PSYCLES_VT_HOST_CACHE_MB`, `PSYCLES_VT_PREPACK_MB`, `PSYCLES_OOC_ACCEL_HOST_MB` |
| Physical tile size and statistics | `PSYCLES_VT_TILE_SIZE` and `PSYCLES_VT_STATS` |
| Prepack and PSO overlap | `PSYCLES_VT_PREPACK_MODE` (`off`, `memory`, `disk`) and `PSYCLES_VT_PREFLIGHT_OVERLAP_PSO` |
| Texture filtering | `PSYCLES_TEXTURE_MIP_MODE` sets both stores. `PSYCLES_DIRECT_MIP_MODE` and `PSYCLES_VT_MIP_MODE` override one store. Use `mip0`, `isotropic` or `anisotropic`. |
| Shader execution | `PSYCLES_SVM_BACKEND` accepts `auto`, `bytecode_vm` or `direct_jit` |

Embedders choose whether to call `apply_psycles_env_overrides`. To
reproduce fixed runs keep host cache, format, resolution, queue and OOC
limits constant as well.

1. Probe the actual formats and page layout. Reserve tables, staging,
   minimum concurrent mip slots and a bounded initial share for VT while
   admitting optional geometry. Include build scratch in its own stage.
2. After the TLAS fence, query memory again. Take the tighter of runtime
   free memory and the planner's guarded OS headroom. If the projected
   allocations would consume half or more of this headroom, also check
   whole-adapter dedicated usage where available. On Windows the one-shot
   PDH survey matches the exact adapter LUID, ignoring missing or ambiguous
   counters. This can only reduce available bytes. Already allocated
   geometry and retained build allocations are included in live usage.
   Deduct the pending film, light tables, caustics and scheduler allocations,
   peak scratch, a driver margin, and VT overhead. The additional margin
   targets 10% of physical capacity (at least the planner hysteresis band),
   capped at a third of the headroom. Unavailable telemetry
   falls back to a demand-capped 256 MiB. An explicit zero free reading
   counts as pressure.
3. Fit the complete padded page layout when possible. Under pressure split
   the available bytes across formats, checking the slot-dependent cost
   before allocating. Full capacity still uses on-demand uploads. No mip,
   filtering, compression, visibility or geometry settings change.
   Storage is immutable for the lifetime of the compiled scene. Recompile
   after major budget or film changes to negotiate again.

Inspect `PSYCLES_VT_CACHE_STATS_JSON` with `PSYCLES_VT_STATS=1`.
`gpu_budget_bytes` is the selected cap. `full_residency_bytes` counts all
virtual pages at their actual physical sizes. Compare these to
`gpu_allocated_atlas_bytes`, `device_allocated_vt_bytes` and
`pool_lifetime` (unique, reloads, evictions). Device memory budgets and
whole-adapter usage are distinct. An external launch guard can still be
useful on a shared machine.

## Virtual texture feedback

A suspended wavefront frame reports one primary page. If the frame count is at most one sixty-fourth of the virtual page count, the renderer copies a page ID per frame into the beginning of the existing demand buffer. The host groups equal IDs and merges secondary misses in ascending page order. Larger batches use the per-page histogram. A dense batch clears the histogram before counting, including when the previous batch used page IDs. The asynchronous worker keeps the format of each outstanding readback with its slot.

Use `PSYCLES_VT_DEMAND_IDS=0` to measure the histogram alone or `PSYCLES_VT_DEMAND_IDS=1` to use IDs whenever the existing allocation can store them. With the variable unset, the renderer makes the decision separately for every batch. The atlas budget, image formats, auxiliary requests and page replacement policy stay the same.

The VT JSON reports `wf_collects`, `wf_id_collects`, `wf_collect_frames`, `wf_dense_bytes` and `wf_demand_bytes`. The last two count the hypothetical histogram transfers and the recorded primary demand transfers. They exclude the shared miss bits, slot epochs and texture data. `fault_batches` counts updates to the page table, including auxiliary updates. A collection can complete without an update.

## USD surface subdivision

Enable `PSYCLES_USD_OPENSUBDIV` and provide OpenSubdiv 3.5 or newer with the CPU library for adaptive tessellation. Select `--subdiv-level adaptive --subdiv-pixel-error 0.25` for a quarter-pixel error target. `auto` retains the original size and face-count rules. Adaptive tessellation uses the projected size of eligible Catmull-Clark patches and shares boundary samples. Point-instancer prototypes, PTex bindings and surfaces with active displacement keep their existing evaluator. The log reports protected meshes.

## Instance subpages

Set a positive `--pi-partition-page-records` to split coarse cells into spatial pages. A page cursor replaces the fixed coarse cell mask. Omitting the option keeps the coarse path.

All backends use the same residency planner. The planner asks Luisa for storage sizes and available local and host memory. The original coarse slots set the local allowance. Multiple pages can share a dynamic TLAS when the backend supplies dynamic size estimates. If that estimate is missing, each dynamic slot holds one actual page. In that case `portable_record_capacity` bounds the resident records and unavailable size estimates are reported as zero.

The default OOC policy allows mapped read-only geometry on discrete adapters with sufficient local and shared headroom. `PSYCLES_OOC_HOST_GEOMETRY=1` selects the same policy explicitly. Set it to `0` to disable placement. Only bytes saved by actual allocations count toward full BLAS residency. Admission rechecks live headroom after reserving space for remaining scene allocations. Windows uses the bound adapter identity for DXGI budget queries. The default `PSYCLES_OOC_LOCAL_CURVE_KEYS=1` prioritizes local storage of frequently accessed control points. If the budget cannot be verified, the renderer keeps ordinary mesh paging. Compare `total_charged_blas_bytes` with `resident_blas_bytes` when checking residency. DX charges each imported BLAS at its allocation alignment. `total_unpacked_blas_bytes` still describes the archive contents.

### Static hardware acceleration structures

Use `PSYCLES_OOC_PART_HOST_AS=1` to request full residency on GPU-accessible host memory. The planner sets `AccelOption::storage` at creation and submits the usual `accel.build()` command on HIP, DX and Vulkan. Explicit placement is for build-once triangle TLASes with fixed BLAS addresses and no shader instance-buffer access. Ordinary acceleration structures keep the default storage policy. It groups complete pages, retaining the original 3×4 transforms and mesh references. All backends use the same hit table with full-width placement IDs. The hardware structure count depends on actual driver requirements and can exceed the dynamic slot count. BLAS archive imports remain a separate operation.

The planner tests each candidate bank count against the actual page boundaries. It checks the local and nonlocal budgets, including the largest temporary build and all hit tables. It verifies the storage reported by each completed build and rechecks available memory on both heaps. Process-wide growth includes driver pools and is logged separately. `PSYCLES_OOC_PART_HOST_LIMIT_MIB` can further limit host storage. An unavailable placement mode, insufficient headroom or a rejected build causes a retry with the dynamic layout before scene publication. Set the host limit to zero to exercise the fallback. For timing runs that must use full residency, set `PSYCLES_OOC_PART_REQUIRE_STATIC=1` to stop before tracing if a fallback would change the test. Check `active_slots == cells`, `loads == cells`, positive `host_as_bytes` and zero evictions before comparing static runs. The requested setting alone does not establish residency.

Use `PSYCLES_OOC_PART_BANK_MASK=1` to combine intersected pages by hardware TLAS before traversal. This requires full residency and at most 32 banks. The original proxy bounds select the structures to visit. Logical page identities remain independent of the physical layout.

## Optional placement experiment

1. Capture a representative render of the same scene with the mapped bank mask and `PSYCLES_OOC_PART_TELEMETRY=1`, `PSYCLES_OOC_PART_PAGE_LIFETIMES=1`, `PSYCLES_OOC_PART_HEAT_OUT=1`. Save the renderer log.
2. Run `python tools/diagnostics/partition_heat.py render.log pages.txt` and disable heat capture and lifetime profiling for timing.
3. With the same mask settings, time the original layout, then `PSYCLES_OOC_PART_HEAT_IN` set to the absolute path of the hint. The second run groups complete pages by proxy queries per placement record. It preserves spatial order among the remaining pages.
4. Keep the same hint and add `PSYCLES_OOC_PART_HOT_LOCAL=1` to try device-local memory for the first bank. The planner uses native AS sizes and at most half the unused partition allowance. Before building the first bank it also checks current local headroom after mandatory bindings, transient storage and a safety margin. The backend may decline local placement. Unavailable or oversized allocations use host storage. Check actual bytes in `PSYCLES_PART_PLACEMENT_JSON`.

The hint can only change page order. A directory signature, dimensions and counts reject incompatible input. Camera changes can make a valid hint unhelpful. The query counts measure intersections with page proxies, so speedups depend on traversal cost and memory pressure. All placement changes are opt-in.

## Verification

Run `psycles_luisa_usd_import_tests` with the backend name. GPU devices reporting static or dynamic TLAS sizes run the coarse and subpage eviction, off-camera shadow, stable placement and Ptex offset tests by default. Set `PSYCLES_TEST_PORTABLE_PARTITIONS=1` to exercise these tests on GPU devices without size estimates. For the optional external volume fixture, set `PSYCLES_TEST_MOANA_VDB` to a local copy of the original deep-water VDB. Run `psycles_luisa_ooc_accel_cache_tests --partition-heat-only` for the CPU planning tests.
