# Agent instructions for Psycles

Read [DEVELOP.md](DEVELOP.md) and the relevant section of
[the module map](docs/module-layout.md) before editing. Use [BUILD.md](BUILD.md)
for supported configurations and [the transport guide](docs/render-architecture.md)
when changing rendering behavior.

## Start from an identified revision

- Check the branch, working tree, upstream SHA and LuisaCompute gitlink. Preserve
  unrelated edits and other worktrees, including their submodules. Use an
  isolated worktree and build tree for concurrent changes or comparisons.
- Treat `third_party/` as pinned source and fix renderer-specific problems in
  Psycles. When a failure is confirmed to be a LuisaCompute bug, fix it at the
  root in LuisaCompute with a generic regression test, push the fix to
  LuisaCompute upstream first, and then advance the Psycles gitlink—never pile
  up host- or shader-side workarounds in Psycles to paper over a Luisa bug.
- Establish the reproducer or behavior to preserve. Keep file moves, numerical
  changes and performance changes in separately reviewable commits. Avoid a
  whole-tree reformat. Recheck upstream before integration and preserve every
  accepted change. Push only to the destination the user authorized.

## Place code with its owner

- Keep the existing project structure by default. Create, rename, move or
  split directories, CMake targets, namespaces and public include paths only
  when the user explicitly requests the change or the task requires it.
  First check whether an existing owner can take the code. If a structural
  change is necessary, state the concrete dependency, build or ownership
  problem, why the existing location cannot solve it, and which callers
  will move. Make the smallest change that solves that problem.
- Avoid temporary categories and catch-all directories. Keep experiments
  outside the tracked source layout. Review the final tree for unrelated
  moves, aliases and temporary files before publishing.
- Pair public declarations under `include/psycles/<module>/` with
  `src/<module>/`. Keep private implementation headers in `src/`. Use a
  direct include of the owner. Remove obsolete paths and forwarding headers.
- Keep dependency direction in both CMake and C++. List sources, public
  headers and tests explicitly. A new category needs an ownership check and
  an independent test. Keep first-party files within 2,000 lines.
- Add plugins through the host registry and the category CMake target.
  Keep the C ABI and external format semantics intact during internal moves.
  Keep format-specific mappings in adapters. When retiring a project API,
  CLI option or configuration key, migrate callers, docs and tests together.
  Remove the old aliases, wrappers and link targets in the same change.
- Keep local scattering models, their sampling and their densities together in
  `render/shaders/lobes` and `render/shaders/phases`. Build typed closures in
  `render/shaders/closures`. Use these responses from transport when updating
  a path or combining strategies.
- Put shared path behavior in `render/integrators/transport`. Give scheduling,
  tiling, queues, replay and allocation policy to `render/schedule`. Use the
  same typed buffer list for planning and allocation. Count retained buffers
  and the peak during replacement. Do not charge a private queue for unused
  Coro frames.
- Bind device features and tuning at recording time. Keep shader callables
  within their recording scope and session resources with their owner.
  Include all structural inputs in specialization keys. Disabled features
  must add no device work or storage.
- Keep data and physical conventions explicit. Preserve full-raster random
  addresses, absolute sample indices, wavelengths, visibility, transport
  mode, PDFs, MIS, clamping and sample counts. Replay after a fault before
  writing film, training samples or estimator state.
- Never special-case a scene, reference image or device name to pass a test.
  Use capabilities. Diagnose unsupported inputs explicitly. Preserve native
  fast math, hardware texture filtering and the scalar fallback.

## Verify and report

1. Run `python -B tools/lint.py` as described in
   [DEVELOP.md](DEVELOP.md#verification). Add a regression for the actual
   failure. Never loosen tolerances, remove adversarial inputs, update
   baselines or disable a test to conceal a discrepancy.
2. Exercise affected CMake targets in clean configurations, compile public
   headers on their own and check the link graph. For an adapter change,
   test the installed or packaged entry point with its real runtime.
3. Use the assigned resource broker on managed workstations. Follow the
   local Luigi CLI help, use your own enrolled agent and pass its credential
   only through `--token-file`. Submit heavy builds to CPU and renders to
   GPU, reserving both when needed. Honor active handoffs. Never bypass a
   queue or change the service to get a test running. Keep receipts and logs.
4. For transport or scheduling changes, compare a pinned reference and
   candidate under identical settings. Include a scalar reference and a
   supported staged device. Check per-channel EXRs, sample counts, outliers,
   cold and warm timing, peak memory and cache behavior. Trace the first
   divergent event before changing the estimator.
5. Inspect the staged diff and run `git diff --cached --check`. Report tested
   revisions, commands, results, failures and unverified platforms. Distinguish
   queued, built and executed work. Keep machine paths, tokens, private data,
   large assets, image outputs, build products and generated caches out of Git.
