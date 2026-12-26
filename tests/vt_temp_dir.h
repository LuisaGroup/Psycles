#pragma once

#include <chrono>
#include <filesystem>
#include <string>

namespace psycles::test_support::vt_cache {

// Concurrent backends must never read or clean up each other's cold cache.
struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(const char *prefix) {
    const auto root = std::filesystem::temp_directory_path();
    auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    do {
      dir = root / (std::string{prefix} + "_" + std::to_string(id++));
    } while (!std::filesystem::create_directory(dir));
  }
  TempDirGuard(const TempDirGuard &) = delete;
  TempDirGuard &operator=(const TempDirGuard &) = delete;
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

} // namespace psycles::test_support::vt_cache
