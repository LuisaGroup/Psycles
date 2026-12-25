#pragma once

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace psycles::test_support {

// Use the inline-instance header written by the interactive exporter.
inline void write_empty_blender_geometry(const std::filesystem::path &directory) {
  constexpr char header[] = "PSYGEO2\0" "\x02\0\0\0" "\0\0\0\0";
  static_assert(sizeof(header) - 1u == 16u);
  std::ofstream geometry{directory / "geometry.bin", std::ios::binary};
  if (!geometry.write(header, 16)) {
    throw std::runtime_error{"Cannot write empty Blender geometry"};
  }
}

} // namespace psycles::test_support
