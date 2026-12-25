# Cycles references

These programs reproduce the external evidence used by the Cycles tests.
They require a compatible Blender or Cycles build. Ordinary builds and tests
consume the checked-in fixtures under `tests/data`.

* `scenes/` authors Blender input graphs. Pass the destination to Blender
  after `--`. The OSL benchmark requires an explicit output file.
* `capture/` contains the observers, patches and extraction scripts. Run
  capture into a separate directory. For example, run
  `python tests/reference/cycles/capture/capture_cycles_holdout.py --help`
  for the required Blender and observer arguments.
* `kernels/` contains small programs that call original Cycles functions.
  Compile from the repository root with `-I tests` in addition to the
  matching upstream include paths and flags. The holdout, ray portal and
  shading terminator observers retain their exact recorded source bytes.
  Use the source here even when a historical capture command names its
  original location.

Preserve the external source revision, compiler flags, input hashes and
output hashes. Review a new capture separately from changes to the renderer.
Do not regenerate fixtures as part of normal validation.
