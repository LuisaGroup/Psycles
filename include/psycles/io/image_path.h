#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

namespace psycles::io {

// USD and OpenImageIO exchange UTF-8, whereas Windows filesystem::path's
// narrow constructor and string() use the process code page.
[[nodiscard]] inline std::filesystem::path image_path_from_utf8(std::string_view name) {
#ifdef _WIN32
    try {
        return std::filesystem::path{std::u8string{name.begin(), name.end()}};
    } catch (const std::system_error &) {
        // Existing non-USD clients may still provide a native narrow name.
        return std::filesystem::path{name};
    }
#else
    return std::filesystem::path{name};
#endif
}

[[nodiscard]] inline std::string image_path_utf8(const std::filesystem::path &path) {
#ifdef _WIN32
    const auto utf8 = path.u8string();
    return {reinterpret_cast<const char *>(utf8.data()), utf8.size()};
#else
    return path.native();
#endif
}

// Use only at the I/O boundary. Keep authored names and cache keys unchanged.
// Extended paths must be absolute, native-separated and free of dot segments.
[[nodiscard]] inline std::filesystem::path image_read_path(
    std::filesystem::path path, std::size_t suffix_chars = 0u) {
#ifdef _WIN32
    path.make_preferred();
    if (path.empty() || path.native().starts_with(LR"(\\?\)") ||
        path.native().starts_with(LR"(\\.\)")) return path;
    std::error_code ec;
    auto absolute = path.is_absolute() ? path : std::filesystem::absolute(path, ec);
    if (ec || !absolute.is_absolute() || absolute.native().size() + suffix_chars < 260u)
        return path;
    absolute = absolute.lexically_normal().make_preferred();
    const auto &s = absolute.native();
    if (s.starts_with(LR"(\\)")) return std::filesystem::path{LR"(\\?\UNC\)" + s.substr(2)};
    if (s.size() >= 3u && s[1] == L':' && s[2] == L'\\')
        return std::filesystem::path{LR"(\\?\)" + s};
#else
    (void)suffix_chars;
#endif
    return path;
}

[[nodiscard]] inline std::string image_read_name(const std::filesystem::path &path) {
    return image_path_utf8(image_read_path(path));
}

} // namespace psycles::io
