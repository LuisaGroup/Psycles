# RGB illuminant data

Generated from mmp/pbrt-v4 b606ad9939ba076952c99e3a1a3e0a5d10f37fd9, using
its default single-precision build and the generator in
tests/reference/pbrt_illuminant_export.cpp. See LICENSE.txt.
The file contains the two adjacent reachable RGB-to-spectrum coefficient
planes per dominant channel and samples of the matching illuminant, indexed
in the order of LinearLightSpace. The GPU upload only includes the colour
spaces requested by the compiled scene.

Only illuminants normalize the maximum component to 0.5 before lookup.
Do not use these data for bounded surface albedo (variable brightness).
CPU comparison against the same PBRT library is in
tests/reference/pbrt_lut_crosscheck.cpp. No PBRT library is needed at runtime.
